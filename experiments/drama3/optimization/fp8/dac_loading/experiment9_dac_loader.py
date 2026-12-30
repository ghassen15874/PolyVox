"""Experiment 9: Isolated Meta-Initialized & Encoder-Pruned Modded-DAC Loader.

Optimizes `load_drama3_codec()` cleanly inside an isolated module without
modifying `src/dac_codec.py`, `src/inference.py`, `vram_expert_cache_engine.py`,
or `exp6_sync_free_engines.py`:
  1. Instantiates `WindowLimitedTransformer`, `DownsampleResidualVectorQuantize`,
     and `DAC` inside `with torch.device("meta"):` to eliminate ~2.87-3.01 s of
     disposable CPU FP32 weight allocation and random initialization.
  2. Replaces verified-unused `codec.encoder` (`158` tensors, `551.16 MiB`, incl.
     `256 MiB` `[16384, 16384]` bool `causal_mask`) with `nn.Identity()`.
  3. Loads `codec.pth` via `torch.load(..., mmap=True, weights_only=True)`,
     filters out `encoder.*`, assigns checkpoint tensors (`assign=True`), and
     explicitly checks `missing == []` and expected 4 non-persistent keys.
  4. Materializes non-persistent `freqs_cis` buffers on `quantizer.pre_module`
     and `quantizer.post_module` (`precompute_freqs_cis`), verifies zero `meta`
     tensors remain, runs `eval()` + `fold_weight_norm()`, and transfers only
     `quantizer` + `decoder` to target device.
"""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn as nn

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import _load_sglang_dac_modules, load_drama3_codec
from src.inference import Drama3State, RAS_WINDOW_FRAMES

MODEL_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
CODEC_PATH = MODEL_DIR / "codec.pth"
DATA_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
EXP9_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading")

EXPECTED_QUANTIZER_UNEXPECTED = {
    "quantizer.pre_module.causal_mask",
    "quantizer.pre_module.freqs_cis",
    "quantizer.post_module.causal_mask",
    "quantizer.post_module.freqs_cis",
}


def read_nvme_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads": int(parts[3]),
                "sectors_read": int(parts[5]),
                "io_time_ms": int(parts[12]),
            }
    return {"reads": 0, "sectors_read": 0, "io_time_ms": 0}


def load_drama3_codec_exp9(
    codec_path: str | Path,
    device: str | torch.device = "cpu",
    return_timings: bool = False,
):
    """Isolated Experiment 9 loader: meta-device construction + encoder pruning."""
    t_start = time.perf_counter()
    dac_mod, rvq_mod = _load_sglang_dac_modules()
    DAC = dac_mod.DAC
    ModelArgs = dac_mod.ModelArgs
    WindowLimitedTransformer = dac_mod.WindowLimitedTransformer
    precompute_freqs_cis = dac_mod.precompute_freqs_cis
    DownsampleResidualVectorQuantize = rvq_mod.DownsampleResidualVectorQuantize
    t_import = time.perf_counter()

    # 1. Construct full DAC skeleton on PyTorch meta device (0-byte dummy tensors)
    with torch.device("meta"):
        transformer_cfg = ModelArgs(
            block_size=2048,
            n_layer=8,
            n_head=16,
            dim=1024,
            intermediate_size=3072,
            n_local_heads=-1,
            head_dim=64,
            rope_base=10000,
            norm_eps=1e-5,
            dropout_rate=0.1,
            attn_dropout_rate=0.1,
            channels_first=True,
        )
        pre_module = WindowLimitedTransformer(
            config=transformer_cfg,
            input_dim=1024,
            window_size=128,
            causal=True,
        )
        post_module = WindowLimitedTransformer(
            config=transformer_cfg,
            input_dim=1024,
            window_size=128,
            causal=True,
        )
        quantizer = DownsampleResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=9,
            codebook_size=1024,
            codebook_dim=8,
            quantizer_dropout=0.5,
            downsample_factor=(2, 2),
            pre_module=pre_module,
            post_module=post_module,
            semantic_codebook_size=4096,
        )
        general_cfg = functools.partial(
            ModelArgs,
            block_size=8192,
            n_local_heads=-1,
            head_dim=64,
            rope_base=10000,
            norm_eps=1e-5,
            dropout_rate=0.1,
            attn_dropout_rate=0.1,
            channels_first=True,
        )
        codec = DAC(
            sample_rate=44100,
            encoder_dim=64,
            encoder_rates=[2, 4, 8, 8],
            decoder_dim=1536,
            decoder_rates=[8, 8, 4, 2],
            encoder_transformer_layers=[0, 0, 0, 4],
            decoder_transformer_layers=[4, 0, 0, 0],
            quantizer=quantizer,
            transformer_general_config=general_cfg,
        )
    # Remove verified-unused encoder module (all 158 encoder tensors unused in from_indices())
    codec.encoder = nn.Identity()
    t_construct = time.perf_counter()

    # 2. Lazy mmap checkpoint load & filter out encoder.*
    state_dict = torch.load(str(codec_path), map_location="cpu", mmap=True, weights_only=True)
    t_mmap = time.perf_counter()

    filtered_sd = {k: v for k, v in state_dict.items() if not k.startswith("encoder.")}
    del state_dict

    # 3. Assign checkpoint weights/buffers cleanly without allocating intermediate FP32 copies
    missing, unexpected = codec.load_state_dict(filtered_sd, strict=False, assign=True)
    del filtered_sd
    if missing:
        raise RuntimeError(f"Unexpected missing keys in quantizer+decoder: {missing}")
    if set(unexpected) != EXPECTED_QUANTIZER_UNEXPECTED:
        raise RuntimeError(f"Unexpected non-standard keys in filtered state_dict: {unexpected}")
    t_assign = time.perf_counter()

    # 4. Materialize non-persistent RoPE `freqs_cis` buffers (exact CPU bit-match to Transformer.__init__)
    shared_freqs = precompute_freqs_cis(327680, transformer_cfg.head_dim, transformer_cfg.rope_base)
    for tr_mod in (codec.quantizer.pre_module, codec.quantizer.post_module):
        tr_mod.register_buffer("freqs_cis", shared_freqs.clone(), persistent=False)
    del shared_freqs
    t_freqs = time.perf_counter()

    # 5. Verify zero remaining meta parameters or buffers
    leftover_meta = [
        n for n, t in [*codec.named_parameters(), *codec.named_buffers()] if t.device.type == "meta"
    ]
    if leftover_meta:
        raise RuntimeError(f"Leftover meta tensors after Exp9 load: {leftover_meta}")

    # 6. Eval + weight-norm folding + transfer required components (`quantizer` + `decoder`) to device
    codec.eval()
    codec.fold_weight_norm()
    t_fold = time.perf_counter()

    target_dev = torch.device(device)
    h2d_bytes = sum(
        t.numel() * t.element_size() for t in [*codec.parameters(), *codec.buffers()]
    )
    codec = codec.to(target_dev)
    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    t_to_dev = time.perf_counter()

    if return_timings:
        timings = {
            "import_modules_s": t_import - t_start,
            "construct_meta_s": t_construct - t_import,
            "torch_load_mmap_s": t_mmap - t_construct,
            "filter_and_assign_s": t_assign - t_mmap,
            "materialize_freqs_s": t_freqs - t_assign,
            "eval_fold_weight_norm_s": t_fold - t_freqs,
            "to_cuda_s": t_to_dev - t_fold,
            "total_codec_load_s": t_to_dev - t_start,
            "h2d_model_mib": h2d_bytes / (1024 ** 2),
        }
        return codec, missing, unexpected, timings
    return codec, missing, unexpected


def run_correctness_validation() -> dict:
    """Part C: Exact parameter, buffer, tensor waveform, WAV SHA256, and Hello E2E validation."""
    dev = torch.device("cuda:0")
    frames_t = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    codes_hello = frames_t[:, 1:].T.unsqueeze(0).to(dev)
    torch.manual_seed(123)
    codes_synth = torch.cat(
        [
            torch.randint(0, 4096, (1, 1, 50), device=dev),
            torch.randint(0, 1024, (1, 9, 50), device=dev),
        ],
        dim=1,
    )

    # Load reference on CPU to compare all quantizer + decoder tensors bit-for-bit first
    c_ref_cpu, ref_miss, ref_unexp = load_drama3_codec(CODEC_PATH, device="cpu")
    c_exp_cpu, exp_miss, exp_unexp = load_drama3_codec_exp9(CODEC_PATH, device="cpu")

    ref_qd_params = {n: p for n, p in c_ref_cpu.named_parameters() if not n.startswith("encoder.")}
    exp_qd_params = dict(c_exp_cpu.named_parameters())
    ref_qd_bufs = {n: b for n, b in c_ref_cpu.named_buffers() if not n.startswith("encoder.")}
    exp_qd_bufs = dict(c_exp_cpu.named_buffers())

    assert set(ref_qd_params.keys()) == set(exp_qd_params.keys()), "Parameter key mismatch!"
    assert set(ref_qd_bufs.keys()) == set(exp_qd_bufs.keys()), "Buffer key mismatch!"

    param_bit_exact = sum(1 for k in ref_qd_params if torch.equal(ref_qd_params[k], exp_qd_params[k]))
    buf_bit_exact = sum(1 for k in ref_qd_bufs if torch.equal(ref_qd_bufs[k], exp_qd_bufs[k]))
    enc_params_remaining = sum(1 for n, _ in c_exp_cpu.named_parameters() if n.startswith("encoder."))
    enc_bufs_remaining = sum(1 for n, _ in c_exp_cpu.named_buffers() if n.startswith("encoder."))

    n_qd_params = len(exp_qd_params)
    n_qd_bufs = len(exp_qd_bufs)
    del c_ref_cpu, c_exp_cpu, ref_qd_params, exp_qd_params, ref_qd_bufs, exp_qd_bufs
    gc.collect()

    # Load on CUDA and compare from_indices() on Hello codes & synthetic 50-frame codes
    c_ref, _, _ = load_drama3_codec(CODEC_PATH, device=dev)
    with torch.no_grad():
        wav_ref_hello = c_ref.from_indices(codes_hello)[0, 0].detach().float().cpu()
        wav_ref_synth = c_ref.from_indices(codes_synth)[0, 0].detach().float().cpu()
    torch.cuda.synchronize(dev)
    ref_vram_mib = torch.cuda.memory_allocated(dev) / (1024 ** 2)
    del c_ref
    gc.collect()
    torch.cuda.empty_cache()

    c_exp, _, _ = load_drama3_codec_exp9(CODEC_PATH, device=dev)
    with torch.no_grad():
        wav_exp_hello = c_exp.from_indices(codes_hello)[0, 0].detach().float().cpu()
        wav_exp_synth = c_exp.from_indices(codes_synth)[0, 0].detach().float().cpu()
    torch.cuda.synchronize(dev)
    exp_vram_mib = torch.cuda.memory_allocated(dev) / (1024 ** 2)
    del c_exp
    gc.collect()
    torch.cuda.empty_cache()

    diff_hello = (wav_ref_hello - wav_exp_hello).abs()
    diff_synth = (wav_ref_synth - wav_exp_synth).abs()

    ref_wav_path = EXP9_DIR / "exp9_ref_hello.wav"
    exp_wav_path = EXP9_DIR / "exp9_opt_hello.wav"
    sf.write(str(ref_wav_path), wav_ref_hello.numpy(), 44100)
    sf.write(str(exp_wav_path), wav_exp_hello.numpy(), 44100)
    ref_sha = hashlib.sha256(ref_wav_path.read_bytes()).hexdigest()
    exp_sha = hashlib.sha256(exp_wav_path.read_bytes()).hexdigest()

    # Full E2E synthesis test using accepted Experiment 6 CandidateCEngine
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    eng = CandidateCEngine(MODEL_DIR, audit_events=False)
    prompt_rows = eng.build_prompt_rows("Hello world!").to(eng.device)
    n_prompt = prompt_rows.shape[0]
    st = Drama3State(eng.config, eng.device)
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=eng.device)
    h_all = eng.forward_backbone_profiled(prompt_rows, pos_all, st)
    eng.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], st)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=eng.device)
    cur_frame = eng.decode_frame_profiled(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, st, 0.85, 0, 0.9)
    del h_all
    pos = n_prompt
    gen = []
    for fidx in range(80):
        if int(cur_frame[0, 0].item()) == eng.eos_token_id:
            break
        eng.vram_cache.maybe_decay_frame(fidx)
        gen.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        p_t = torch.tensor([pos], dtype=torch.int64, device=eng.device)
        h_t = eng.forward_backbone_profiled(cur_frame, p_t, st, pos_int=pos)
        cur_frame = eng.decode_frame_profiled(h_t, p_t, cur_frame, ras_window, st, 0.85, 0, 0.9, pos_int=pos)
        pos += 1
    torch.cuda.synchronize(eng.device)
    gen_t = torch.stack(gen, dim=0)
    e2e_parity = int((frames_t == gen_t).sum().item())
    del st, eng.lm_head_cand, eng.codebook_embeddings_gpu, eng.codebook_embeddings_cpu
    eng.close()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    c_e2e, _, _, e2e_load_timings = load_drama3_codec_exp9(CODEC_PATH, device=dev, return_timings=True)
    t_voc0 = time.perf_counter()
    with torch.no_grad():
        e2e_audio = c_e2e.from_indices(gen_t[:, 1:].T.unsqueeze(0).to(dev))[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(dev)
    e2e_voc_s = time.perf_counter() - t_voc0
    e2e_wav_path = EXP9_DIR / "exp9_e2e_hello.wav"
    sf.write(str(e2e_wav_path), e2e_audio, 44100)
    e2e_sha = hashlib.sha256(e2e_wav_path.read_bytes()).hexdigest()
    del c_e2e
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "quantizer_decoder_param_count": n_qd_params,
        "quantizer_decoder_buf_count": n_qd_bufs,
        "param_bit_exact_count": param_bit_exact,
        "buf_bit_exact_count": buf_bit_exact,
        "encoder_params_remaining_in_exp9": enc_params_remaining,
        "encoder_bufs_remaining_in_exp9": enc_bufs_remaining,
        "hello_waveform_shape": list(wav_exp_hello.shape),
        "hello_tensor_bit_exact": bool(torch.equal(wav_ref_hello, wav_exp_hello)),
        "hello_max_abs_diff": float(diff_hello.max().item()),
        "synth50_tensor_bit_exact": bool(torch.equal(wav_ref_synth, wav_exp_synth)),
        "synth50_max_abs_diff": float(diff_synth.max().item()),
        "hello_rms": float(torch.sqrt(torch.mean(wav_exp_hello ** 2)).item()),
        "hello_peak_abs": float(wav_exp_hello.abs().max().item()),
        "hello_has_nan_or_inf": bool(not torch.all(torch.isfinite(wav_exp_hello))),
        "hello_duration_s": len(wav_exp_hello) / 44100.0,
        "ref_wav_sha256": ref_sha,
        "exp9_wav_sha256": exp_sha,
        "wav_files_byte_identical": ref_sha == exp_sha,
        "ref_codec_vram_allocated_mib": ref_vram_mib,
        "exp9_codec_vram_allocated_mib": exp_vram_mib,
        "vram_reduction_mib": ref_vram_mib - exp_vram_mib,
        "e2e_candidate_c_codebook_parity": f"{e2e_parity}/{frames_t.numel()}",
        "e2e_exp9_load_s": e2e_load_timings["total_codec_load_s"],
        "e2e_exp9_vocode_s": e2e_voc_s,
        "e2e_wav_sha256": e2e_sha,
        "e2e_wav_matches_ref_byte_for_byte": e2e_sha == ref_sha,
    }


def single_worker_bench(mode: str) -> dict:
    """Runs inside a fresh isolated subprocess so import, RSS, VRAM, and mmap start clean."""
    dev = torch.device("cuda:0")
    torch.cuda.init()
    proc = psutil.Process()
    frames_t = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    codes_cpu = frames_t[:, 1:].T.unsqueeze(0)

    torch.cuda.reset_peak_memory_stats(dev)
    rss0 = proc.memory_info().rss / (1024 ** 2)
    ds0 = read_nvme_diskstats()

    if mode == "ref":
        t_start = time.perf_counter()
        dac_mod, rvq_mod = _load_sglang_dac_modules()
        t_imp = time.perf_counter()
        transformer_cfg = dac_mod.ModelArgs(
            block_size=2048, n_layer=8, n_head=16, dim=1024, intermediate_size=3072,
            n_local_heads=-1, head_dim=64, rope_base=10000, norm_eps=1e-5,
            dropout_rate=0.1, attn_dropout_rate=0.1, channels_first=True,
        )
        pre_module = dac_mod.WindowLimitedTransformer(config=transformer_cfg, input_dim=1024, window_size=128, causal=True)
        post_module = dac_mod.WindowLimitedTransformer(config=transformer_cfg, input_dim=1024, window_size=128, causal=True)
        quantizer = rvq_mod.DownsampleResidualVectorQuantize(
            input_dim=1024, n_codebooks=9, codebook_size=1024, codebook_dim=8,
            quantizer_dropout=0.5, downsample_factor=(2, 2),
            pre_module=pre_module, post_module=post_module, semantic_codebook_size=4096,
        )
        general_cfg = functools.partial(
            dac_mod.ModelArgs, block_size=8192, n_local_heads=-1, head_dim=64, rope_base=10000,
            norm_eps=1e-5, dropout_rate=0.1, attn_dropout_rate=0.1, channels_first=True,
        )
        codec = dac_mod.DAC(
            sample_rate=44100, encoder_dim=64, encoder_rates=[2, 4, 8, 8],
            decoder_dim=1536, decoder_rates=[8, 8, 4, 2],
            encoder_transformer_layers=[0, 0, 0, 4], decoder_transformer_layers=[4, 0, 0, 0],
            quantizer=quantizer, transformer_general_config=general_cfg,
        )
        t_cons = time.perf_counter()
        state_dict = torch.load(str(CODEC_PATH), map_location="cpu", mmap=True, weights_only=True)
        t_mmap = time.perf_counter()
        codec.load_state_dict(state_dict, strict=False, assign=True)
        del state_dict
        t_assign = time.perf_counter()
        t_freqs = t_assign
        codec.eval()
        codec.fold_weight_norm()
        t_fold = time.perf_counter()
        h2d_bytes = sum(t.numel() * t.element_size() for t in [*codec.parameters(), *codec.buffers()])
        codec = codec.to(dev)
        torch.cuda.synchronize(dev)
        t_to = time.perf_counter()
        timings = {
            "import_modules_s": t_imp - t_start,
            "construct_meta_s": t_cons - t_imp,
            "torch_load_mmap_s": t_mmap - t_cons,
            "filter_and_assign_s": t_assign - t_mmap,
            "materialize_freqs_s": 0.0,
            "eval_fold_weight_norm_s": t_fold - t_assign,
            "to_cuda_s": t_to - t_fold,
            "total_codec_load_s": t_to - t_start,
            "h2d_model_mib": h2d_bytes / (1024 ** 2),
        }
    else:
        codec, _, _, timings = load_drama3_codec_exp9(CODEC_PATH, device=dev, return_timings=True)

    ds1 = read_nvme_diskstats()
    rss_post_load = proc.memory_info().rss / (1024 ** 2)
    vram_load_alloc = torch.cuda.memory_allocated(dev) / (1024 ** 2)
    vram_load_res = torch.cuda.memory_reserved(dev) / (1024 ** 2)

    codes_gpu = codes_cpu.to(dev)
    t_v0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes_gpu)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(dev)
    voc_s = time.perf_counter() - t_v0

    return {
        "mode": mode,
        **timings,
        "vocode_from_indices_s": voc_s,
        "nvme_read_mib": (ds1["sectors_read"] - ds0["sectors_read"]) * 512.0 / (1024 ** 2),
        "nvme_reads": ds1["reads"] - ds0["reads"],
        "rss_start_mib": rss0,
        "rss_post_load_mib": rss_post_load,
        "peak_rss_mib": proc.memory_info().rss / (1024 ** 2),
        "vram_load_alloc_mib": vram_load_alloc,
        "vram_load_res_mib": vram_load_res,
        "peak_vram_alloc_mib": torch.cuda.max_memory_allocated(dev) / (1024 ** 2),
        "peak_vram_res_mib": torch.cuda.max_memory_reserved(dev) / (1024 ** 2),
        "audio_samples": int(len(audio)),
    }


def evict_page_cache_via_long90_workload() -> float:
    """Streams ~10.5 GiB of model shards sequentially to naturally displace codec.pth from OS LRU."""
    t0 = time.perf_counter()
    buf = bytearray(4 * 1024 * 1024)
    mv = memoryview(buf)
    total_bytes = 0
    target_bytes = int(10.5 * 1024 ** 3)
    for shard in sorted(MODEL_DIR.glob("model-*.safetensors")):
        fd = os.open(shard, os.O_RDONLY)
        try:
            off = 0
            while total_bytes < target_bytes:
                n = os.preadv(fd, [mv], off)
                if n <= 0:
                    break
                off += n
                total_bytes += n
        finally:
            os.close(fd)
        if total_bytes >= target_bytes:
            break
    del buf
    return time.perf_counter() - t0


def run_benchmark_suite() -> dict:
    py = sys.executable
    script = str(Path(__file__).resolve())

    def call_sub(mode: str) -> dict:
        r = subprocess.run([py, script, "--worker", mode], capture_output=True, text=True, check=True)
        for line in reversed(r.stdout.strip().splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"Worker output missing JSON: {r.stdout}\n{r.stderr}")

    # Natural cold-cache pair (after shard workload pushes codec.pth out of file cache)
    cold_runs = {}
    for m in ("ref", "exp9"):
        _ = evict_page_cache_via_long90_workload()
        cold_runs[m] = call_sub(m)
        print(f"[Cold {m}] total={cold_runs[m]['total_codec_load_s']:.3f}s nvme={cold_runs[m]['nvme_read_mib']:.1f}MiB", flush=True)

    # Warm-cache interleaved repetitions (3x ref, 3x exp9)
    # First warm call ensures codec.pth is hot in OS cache before 3 measured pairs
    _ = call_sub("ref")
    warm_ref, warm_exp9 = [], []
    for i in range(3):
        r_ref = call_sub("ref")
        r_exp = call_sub("exp9")
        warm_ref.append(r_ref)
        warm_exp9.append(r_exp)
        print(
            f"[Warm iter {i+1}] Ref={r_ref['total_codec_load_s']:.3f}s (voc={r_ref['vocode_from_indices_s']:.3f}s, vram={r_ref['peak_vram_alloc_mib']:.1f}MiB) "
            f"| Exp9={r_exp['total_codec_load_s']:.3f}s (voc={r_exp['vocode_from_indices_s']:.3f}s, vram={r_exp['peak_vram_alloc_mib']:.1f}MiB)",
            flush=True,
        )

    def summarize(lst: list[dict]) -> dict:
        keys = [
            "import_modules_s", "construct_meta_s", "torch_load_mmap_s", "filter_and_assign_s",
            "materialize_freqs_s", "eval_fold_weight_norm_s", "to_cuda_s", "total_codec_load_s",
            "vocode_from_indices_s", "h2d_model_mib", "nvme_read_mib", "peak_rss_mib",
            "vram_load_alloc_mib", "peak_vram_alloc_mib", "peak_vram_res_mib",
        ]
        out = {}
        for k in keys:
            arr = [x[k] for x in lst]
            out[k] = {"mean": float(np.mean(arr)), "median": float(np.median(arr)), "runs": arr}
        return out

    return {
        "cold_cache_pair": cold_runs,
        "warm_ref_runs": warm_ref,
        "warm_exp9_runs": warm_exp9,
        "warm_ref_summary": summarize(warm_ref),
        "warm_exp9_summary": summarize(warm_exp9),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["ref", "exp9"], default=None)
    args = p.parse_args()
    if args.worker is not None:
        print(json.dumps(single_worker_bench(args.worker)), flush=True)
        return

    EXP9_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Experiment 9 Part C: Correctness & Bit-Exact Parity Validation ===", flush=True)
    val = run_correctness_validation()
    print(f"[Validation] {json.dumps(val, indent=2)}", flush=True)
    assert val["hello_tensor_bit_exact"] and val["synth50_tensor_bit_exact"], "Waveform tensor parity failed!"
    assert val["wav_files_byte_identical"] and val["e2e_wav_matches_ref_byte_for_byte"], "WAV byte parity failed!"
    assert val["encoder_params_remaining_in_exp9"] == 0 and val["encoder_bufs_remaining_in_exp9"] == 0

    print("=== Experiment 9 Part D & E: Cold & Warm Subprocess Benchmarks ===", flush=True)
    bench = run_benchmark_suite()

    out = {"validation": val, "benchmarks": bench}
    out_p = EXP9_DIR / "exp9_measurements.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved Experiment 9 measurements to {out_p}", flush=True)


if __name__ == "__main__":
    main()
