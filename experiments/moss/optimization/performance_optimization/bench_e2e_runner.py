import argparse
import gc
import hashlib
import json
import mmap
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP2 = ROOT / "experiments/moss_m_exp2"
BRIDGE = str(EXP2 / "bridge/libbackbone_bridge.so")
GGUF = str(EXP2 / "weights_v15/MOSS_TTS_v15_backbone_q4km.gguf")
EXTRACTED = EXP2 / "weights_v15/extracted"
OPT_DIR = ROOT / "experiments/moss_performance_optimization"

sys.path.insert(0, str(EXP2 / "MOSS-TTS"))
sys.path.insert(0, str(ROOT / "experiments/moss_tokenizer_gpu/phase8_e2e_opt"))

import moss_tts_delay.llama_cpp.backbone as backbone_module
backbone_module._find_bridge_lib = lambda: BRIDGE
from moss_tts_delay.llama_cpp.backbone import LlamaCppBackbone
from moss_tts_delay.llama_cpp.delay_state import (
    SamplingConfig,
    init_delay_state,
    step as delay_step,
    extract_audio_segments,
    INT64_MAX,
)
from moss_tts_delay.llama_cpp._constants import (
    N_VQ,
    AUDIO_ASSISTANT_GEN_SLOT_TOKEN_ID,
    AUDIO_ASSISTANT_DELAY_SLOT_TOKEN_ID,
)
from moss_tts_delay.llama_cpp.processor import Tokenizer, build_generation_prompt
from fast_tokenizer_loader import FastGPUTokenizerDecoder, DEFAULT_TOK_DIR
from run_moss_e2e_optimized import MmapEmbeddingLookup


def get_gpu_telemetry():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [int(x.strip()) for x in out.splitlines()[0].split(",")]
    return {
        "vram_used_mib": parts[0],
        "vram_free_mib": parts[1],
        "gpu_util_pct": parts[2],
        "gpu_temp_c": parts[3],
    }


def get_swap_mib() -> float:
    with open("/proc/meminfo") as f:
        info = {}
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])
    return (info["SwapTotal"] - info["SwapFree"]) / 1024.0


def madvise_willneed(path: Path):
    """Issue MADV_WILLNEED on a file in a background thread."""
    try:
        sz = path.stat().st_size
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), sz, access=mmap.ACCESS_READ)
            mm.madvise(mmap.MADV_WILLNEED)
            mm.close()
    except Exception:
        pass


def load_tokenizer_pinned_stream(model_dir: str = DEFAULT_TOK_DIR):
    """Track B: Meta-init + dedicated CUDA copy stream + reusable pinned staging buffer."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModel.from_config(cfg, trust_remote_code=True)
    model.eval()
    if hasattr(model, "encoder"):
        del model.encoder

    with open(Path(model_dir) / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]
    shards = {}
    for k, fn in weight_map.items():
        if k.startswith("quantizer.") or k.startswith("decoder."):
            shards.setdefault(fn, []).append(k)

    copy_stream = torch.cuda.Stream()
    # Measure async copy overlap via CUDA events
    ev_copy_start = torch.cuda.Event(enable_timing=True)
    ev_copy_end = torch.cuda.Event(enable_timing=True)

    # Allocate two small reusable pinned staging buffers (16 MiB each) for large tensors
    pinned_pool = [
        torch.empty(8 * 1024 * 1024, dtype=torch.float16, pin_memory=True),
        torch.empty(8 * 1024 * 1024, dtype=torch.float16, pin_memory=True),
    ]
    pool_idx = 0
    state = {}
    h2d_bytes = 0

    ev_copy_start.record(copy_stream)
    for fn, keys in shards.items():
        with safe_open(str(Path(model_dir) / fn), framework="pt", device="cpu") as sf_obj:
            for k in keys:
                t = sf_obj.get_tensor(k)
                if k.startswith("decoder."):
                    t_cast = t.to(dtype=torch.float16)
                    numel = t_cast.numel()
                    h2d_bytes += numel * 2
                    if numel <= pinned_pool[0].numel():
                        buf = pinned_pool[pool_idx % 2][:numel].view(t_cast.shape)
                        # Sync stream before reusing same slot if needed
                        if pool_idx >= 2:
                            copy_stream.synchronize()
                        buf.copy_(t_cast)
                        with torch.cuda.stream(copy_stream):
                            dst = torch.empty(t_cast.shape, dtype=torch.float16, device="cuda")
                            dst.copy_(buf, non_blocking=True)
                        state[k] = dst
                        pool_idx += 1
                    else:
                        with torch.cuda.stream(copy_stream):
                            state[k] = t_cast.to(device="cuda", non_blocking=True)
                else:
                    h2d_bytes += t.numel() * 4
                    with torch.cuda.stream(copy_stream):
                        state[k] = t.to(device="cuda", dtype=torch.float32, non_blocking=True)
    ev_copy_end.record(copy_stream)
    copy_stream.synchronize()
    del pinned_pool

    model.load_state_dict(state, strict=False, assign=True)
    del state

    h = model.decoder[0].register_forward_pre_hook(
        lambda m, inp: (inp[0].to(torch.float16), *inp[1:])
    )
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    stream_ms = ev_copy_start.elapsed_time(ev_copy_end)
    return model, h, int(getattr(cfg, "sampling_rate", 24000)), {
        "load_setup_s": round(total_s, 4),
        "copy_stream_ms": round(stream_ms, 2),
        "h2d_mib": round(h2d_bytes / (1024 ** 2), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngl", type=int, default=24)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--kv-type", type=str, default="f16")
    ap.add_argument("--affinity", type=str, default="")
    ap.add_argument("--madvise", action="store_true")
    ap.add_argument("--text-head-mode", type=str, default="chunked_np", choices=["chunked_np", "torch_fp16", "torch_fp32_chunked"])
    ap.add_argument("--tok-pinned-stream", action="store_true")
    ap.add_argument("--tag", type=str, default="baseline")
    ap.add_argument("--save-wav", action="store_true")
    args = ap.parse_args()

    if args.affinity:
        cpus = {int(x) for x in args.affinity.split(",")}
        os.sched_setaffinity(0, cpus)
    torch.set_num_threads(args.threads)

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    swap_before = get_swap_mib()
    gpu_before = get_gpu_telemetry()

    prefetch_threads = []
    if args.madvise:
        for p in [
            EXTRACTED / "lm_heads/lm_head_text.npy",
            Path(DEFAULT_TOK_DIR) / "model-00001-of-00002.safetensors",
            Path(DEFAULT_TOK_DIR) / "model-00002-of-00002.safetensors",
        ]:
            th = threading.Thread(target=madvise_willneed, args=(p,), daemon=True)
            th.start()
            prefetch_threads.append(th)

    np.random.seed(20261211)
    t_e2e0 = time.perf_counter()

    t0 = time.perf_counter()
    backbone = LlamaCppBackbone(
        GGUF,
        n_ctx=1024,
        n_batch=64,
        n_threads=args.threads,
        n_gpu_layers=args.ngl,
        type_k=args.kv_type,
        type_v=args.kv_type,
        flash_attn=True,
    )
    ar_load_s = time.perf_counter() - t0
    gpu_ar_loaded = get_gpu_telemetry()

    t0 = time.perf_counter()
    text_head_mmap = np.load(EXTRACTED / "lm_heads/lm_head_text.npy", mmap_mode="r")
    audio_slot_ids = np.array(
        [AUDIO_ASSISTANT_GEN_SLOT_TOKEN_ID, AUDIO_ASSISTANT_DELAY_SLOT_TOKEN_ID],
        dtype=np.int64,
    )
    text_two_rows = np.array(text_head_mmap[audio_slot_ids], dtype=np.float32, copy=True)

    audio_heads = np.empty((N_VQ, 1025, 4096), dtype=np.float32)
    for i in range(N_VQ):
        audio_heads[i] = np.load(EXTRACTED / f"lm_heads/lm_head_audio_{i:02d}.npy", mmap_mode="r")
    embedder = MmapEmbeddingLookup(EXTRACTED / "embeddings")
    tokenizer = Tokenizer(str(EXTRACTED / "qwen3_backbone"))
    heads_load_s = time.perf_counter() - t0

    prompt = build_generation_prompt(tokenizer, text="Hello world.", language="English")
    state = init_delay_state(prompt)
    sampling = SamplingConfig(
        text_temperature=1.5, text_top_p=1.0, text_top_k=50,
        audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25,
        audio_repetition_penalty=1.0,
    )

    backbone.clear_kv()
    t0 = time.perf_counter()
    prompt_embeds = embedder.lookup_batch(prompt)
    backbone.decode_batch(prompt_embeds, pos_start=0, output_last=True)
    prefill_s = time.perf_counter() - t0
    del prompt_embeds

    text_logits_sparse = np.full(155648, -np.inf, dtype=np.float32)
    text_logits_full = np.empty(155648, dtype=np.float32)
    audio_logits_buf = np.zeros((N_VQ, 1025), dtype=np.float32)
    rows = []
    pos = int(prompt.shape[0])

    text_proj_s = 0.0
    audio_proj_s = 0.0
    sample_s = 0.0
    backbone_step_s = 0.0
    step_ms_list = []

    t_gen0 = time.perf_counter()
    for _ in range(256):
        ts_loop = time.perf_counter()
        hidden = backbone.get_hidden_state(-1)

        tt0 = time.perf_counter()
        if state.delayed_length <= N_VQ:
            cur_text_logits = text_logits_sparse
        elif state.is_audio:
            text_logits_sparse[audio_slot_ids] = text_two_rows @ hidden
            cur_text_logits = text_logits_sparse
        else:
            if args.text_head_mode == "chunked_np":
                for start in range(0, 155648, 16384):
                    end = min(start + 16384, 155648)
                    text_logits_full[start:end] = text_head_mmap[start:end].astype(np.float32) @ hidden
            elif args.text_head_mode == "torch_fp16":
                h_t = torch.from_numpy(hidden)
                for start in range(0, 155648, 16384):
                    end = min(start + 16384, 155648)
                    w_t = torch.from_numpy(np.array(text_head_mmap[start:end], copy=False)).float()
                    text_logits_full[start:end] = torch.mv(w_t, h_t).numpy()
            elif args.text_head_mode == "torch_fp32_chunked":
                # Keep fp16 chunk converted on GPU? Wait: backbone holds ~3.2 GiB VRAM, 16384x4096 fp16 = 128 MiB -> fits in GPU!
                h_gpu = torch.from_numpy(hidden).to(device="cuda", dtype=torch.float16)
                for start in range(0, 155648, 16384):
                    end = min(start + 16384, 155648)
                    w_gpu = torch.from_numpy(np.array(text_head_mmap[start:end], copy=False)).to(device="cuda", dtype=torch.float16)
                    text_logits_full[start:end] = torch.mv(w_gpu, h_gpu).float().cpu().numpy()
                del h_gpu, w_gpu
                torch.cuda.empty_cache()
            cur_text_logits = text_logits_full
        text_proj_s += time.perf_counter() - tt0

        ta0 = time.perf_counter()
        pre_mask = np.arange(N_VQ) < state.audio_length
        post_mask = (
            np.ones(N_VQ, dtype=bool)
            if state.delayed_length == INT64_MAX
            else np.arange(N_VQ) > (state.delayed_length - 1)
        )
        active = np.where(pre_mask & post_mask)[0]
        if len(active) > 0:
            lo, hi = int(active[0]), int(active[-1]) + 1
            audio_logits_buf[lo:hi] = (
                audio_heads[lo:hi].reshape(-1, 4096) @ hidden
            ).reshape(hi - lo, 1025)
        audio_proj_s += time.perf_counter() - ta0

        ts0 = time.perf_counter()
        next_ids = delay_step(state, cur_text_logits, audio_logits_buf, sampling)
        sample_s += time.perf_counter() - ts0
        rows.append(next_ids.copy())

        if state.is_stopping:
            step_ms_list.append((time.perf_counter() - ts_loop) * 1000.0)
            break

        tb0 = time.perf_counter()
        embd = embedder.lookup_row(next_ids)
        backbone.decode_single(embd, pos=pos, output=True)
        backbone_step_s += time.perf_counter() - tb0
        pos += 1
        step_ms_list.append((time.perf_counter() - ts_loop) * 1000.0)

    ar_gen_s = time.perf_counter() - t_gen0
    gpu_ar_peak = get_gpu_telemetry()

    for th in prefetch_threads:
        th.join(timeout=2.0)

    t_rel0 = time.perf_counter()
    del backbone, embedder, audio_heads, text_head_mmap, text_two_rows
    gc.collect()
    ar_release_s = time.perf_counter() - t_rel0
    gpu_after_ar = get_gpu_telemetry()

    token_matrix = np.stack(rows, axis=0)
    audio_segments = extract_audio_segments(token_matrix[:, 1:])
    audio_codes = np.concatenate(audio_segments, axis=0)

    tok_extra = {}
    if args.tok_pinned_stream:
        tok_model, tok_hook, sr, tok_extra = load_tokenizer_pinned_stream()
        codes_t = torch.from_numpy(audio_codes.T.copy()).unsqueeze(1).long().to("cuda")
        t_dec0 = time.perf_counter()
        with torch.no_grad():
            dec = tok_model.decode(codes_t, return_dict=True)
            torch.cuda.synchronize()
        tok_decode_s = time.perf_counter() - t_dec0
        wav = dec.audio.squeeze().detach().cpu().float().numpy()
        tok_load_setup_s = tok_extra["load_setup_s"]
        tok_max_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        gpu_tok = get_gpu_telemetry()
        tok_hook.remove()
        del tok_model, codes_t, dec
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    else:
        adapter = FastGPUTokenizerDecoder()
        tok_load = adapter.load()
        wav, sr, tok_dec = adapter.decode(audio_codes)
        tok_load_setup_s = tok_load["load_setup_s"]
        tok_decode_s = tok_dec["decode_s"]
        tok_max_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        gpu_tok = get_gpu_telemetry()
        adapter.unload()

    total_e2e_s = time.perf_counter() - t_e2e0
    gpu_after_tok = get_gpu_telemetry()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    swap_after = get_swap_mib()

    wav_sha = ""
    if args.save_wav:
        wav_path = OPT_DIR / f"{args.tag}.wav"
        sf.write(wav_path, wav, sr)
        with open(wav_path, "rb") as f:
            wav_sha = hashlib.sha256(f.read()).hexdigest()

    out = {
        "tag": args.tag,
        "config": vars(args),
        "status": "PASS" if state.is_stopping else "FAIL",
        "stop_reason": "official_im_end_token" if state.is_stopping else "max_steps",
        "ar_steps": len(rows),
        "audio_frames": int(audio_codes.shape[0]),
        "timings_s": {
            "ar_load_s": round(ar_load_s, 3),
            "heads_embed_load_s": round(heads_load_s, 3),
            "prefill_s": round(prefill_s, 3),
            "ar_gen_s": round(ar_gen_s, 3),
            "text_proj_s": round(text_proj_s, 4),
            "audio_proj_s": round(audio_proj_s, 4),
            "sample_s": round(sample_s, 4),
            "backbone_embed_step_s": round(backbone_step_s, 4),
            "ar_release_s": round(ar_release_s, 3),
            "tok_load_setup_s": round(tok_load_setup_s, 4),
            "tok_decode_s": round(tok_decode_s, 4),
            "total_e2e_s": round(total_e2e_s, 3),
        },
        "step_ms": {
            "median": round(float(np.median(step_ms_list)), 2),
            "p90": round(float(np.percentile(step_ms_list, 90)), 2),
            "mean": round(float(np.mean(step_ms_list)), 2),
            "std": round(float(np.std(step_ms_list)), 2),
        },
        "tok_extra": tok_extra,
        "vram_mib": {
            "before": gpu_before["vram_used_mib"],
            "ar_loaded": gpu_ar_loaded["vram_used_mib"],
            "ar_peak": gpu_ar_peak["vram_used_mib"],
            "after_ar": gpu_after_ar["vram_used_mib"],
            "tok_active": gpu_tok["vram_used_mib"],
            "tok_torch_max_alloc": tok_max_vram,
            "after_tok": gpu_after_tok["vram_used_mib"],
        },
        "gpu_util_ar_peak_pct": gpu_ar_peak["gpu_util_pct"],
        "gpu_temp_ar_peak_c": gpu_ar_peak["gpu_temp_c"],
        "peak_rss_mib": round(ru1.ru_maxrss / 1024.0, 1),
        "minflt_delta": ru1.ru_minflt - ru0.ru_minflt,
        "majflt_delta": ru1.ru_majflt - ru0.ru_majflt,
        "swap_delta_mib": round(swap_after - swap_before, 2),
        "audio": {
            "sample_rate": sr,
            "duration_s": round(len(wav) / sr, 3),
            "rms": round(float(np.sqrt(np.mean(wav ** 2))), 5),
            "peak": round(float(np.max(np.abs(wav))), 5),
            "finite": bool(np.all(np.isfinite(wav))),
            "wav_sha256": wav_sha,
        },
    }
    print("BENCH_RESULT=" + json.dumps(out))


if __name__ == "__main__":
    main()
