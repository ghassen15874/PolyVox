import gc
import hashlib
import json
import resource
import subprocess
import sys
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
OUT_DIR = ROOT / "experiments/moss_tokenizer_gpu/phase8_e2e_opt"

sys.path.insert(0, str(EXP2 / "MOSS-TTS"))
sys.path.insert(0, str(OUT_DIR))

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
from fast_tokenizer_loader import FastGPUTokenizerDecoder
from run_moss_e2e_optimized import MmapEmbeddingLookup, nvidia_smi_used_mib, get_swap_mib

ARABIC_TEXT = "مرحبا بالعالم."


def main():
    np.random.seed(20261211)
    swap_before = get_swap_mib()
    t_e2e0 = time.perf_counter()

    t0 = time.perf_counter()
    backbone = LlamaCppBackbone(
        GGUF, n_ctx=1024, n_batch=64, n_threads=6, n_gpu_layers=24,
        type_k="f16", type_v="f16", flash_attn=True,
    )
    ar_load_s = time.perf_counter() - t0
    vram_ar_loaded = nvidia_smi_used_mib()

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

    prompt = build_generation_prompt(tokenizer, text=ARABIC_TEXT, language="Arabic")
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

    t_gen0 = time.perf_counter()
    for _ in range(300):
        hidden = backbone.get_hidden_state(-1)

        if state.delayed_length <= N_VQ:
            cur_text_logits = text_logits_sparse
        elif state.is_audio:
            text_logits_sparse[audio_slot_ids] = text_two_rows @ hidden
            cur_text_logits = text_logits_sparse
        else:
            for start in range(0, 155648, 16384):
                end = min(start + 16384, 155648)
                text_logits_full[start:end] = text_head_mmap[start:end].astype(np.float32) @ hidden
            cur_text_logits = text_logits_full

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

        next_ids = delay_step(state, cur_text_logits, audio_logits_buf, sampling)
        rows.append(next_ids.copy())
        if state.is_stopping:
            break

        embd = embedder.lookup_row(next_ids)
        backbone.decode_single(embd, pos=pos, output=True)
        pos += 1

    ar_gen_s = time.perf_counter() - t_gen0
    vram_ar_peak = nvidia_smi_used_mib()

    del backbone, embedder, audio_heads, text_head_mmap, text_two_rows
    gc.collect()
    vram_after_ar = nvidia_smi_used_mib()

    token_matrix = np.stack(rows, axis=0)
    audio_segments = extract_audio_segments(token_matrix[:, 1:])
    audio_codes = np.concatenate(audio_segments, axis=0)
    np.save(OUT_DIR / "arabic_audio_codes.npy", audio_codes)

    adapter = FastGPUTokenizerDecoder()
    tok_load = adapter.load()
    wav, sr, tok_dec = adapter.decode(audio_codes)
    tok_max_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    adapter.unload()
    vram_after_tok = nvidia_smi_used_mib()

    total_e2e_s = time.perf_counter() - t_e2e0
    out_wav = OUT_DIR / "arabic_hello_world.wav"
    sf.write(out_wav, wav, sr)
    with open(out_wav, "rb") as f:
        wav_sha = hashlib.sha256(f.read()).hexdigest()

    res = {
        "text": ARABIC_TEXT,
        "language": "Arabic",
        "status": "PASS" if state.is_stopping else "MAX_STEPS",
        "stop_reason": "official_im_end_token" if state.is_stopping else "max_steps",
        "prompt_rows": int(prompt.shape[0]),
        "ar_steps": len(rows),
        "audio_frames": int(audio_codes.shape[0]),
        "timings_s": {
            "ar_load_s": round(ar_load_s, 3),
            "heads_embed_load_s": round(heads_load_s, 3),
            "prefill_s": round(prefill_s, 3),
            "ar_gen_s": round(ar_gen_s, 3),
            "tok_load_setup_s": tok_load["load_setup_s"],
            "tok_decode_s": tok_dec["decode_s"],
            "total_e2e_s": round(total_e2e_s, 3),
        },
        "vram_mib": {
            "ar_loaded": vram_ar_loaded,
            "ar_peak": vram_ar_peak,
            "after_ar_release": vram_after_ar,
            "tok_torch_max_alloc": tok_max_vram,
            "after_tok_unload": vram_after_tok,
        },
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "swap_delta_mib": round(get_swap_mib() - swap_before, 2),
        "audio": {
            "sample_rate": sr,
            "duration_s": round(len(wav) / sr, 3),
            "rms": round(float(np.sqrt(np.mean(wav ** 2))), 5),
            "peak": round(float(np.max(np.abs(wav))), 5),
            "wav_sha256": wav_sha,
        },
    }
    print("ARABIC_TEST_RESULT=" + json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
