import ctypes
import gc
import hashlib
import json
import resource
import subprocess
import time
import numpy as np
import soundfile as sf
import torch
from gpu_tokenizer_adapter import GPUTokenizerAdapter

GGUF_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf"
BRIDGE_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/bridge/libbackbone_bridge.so"
EXT_DIR = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted"
PROMPT_IDS_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/hello_world_test/prompt_input_ids.npy"
OUT_DIR = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_tokenizer_gpu/integration"


def sample_logits(logits: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    if temp <= 0.0:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / temp
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    return int(rng.choice(len(probs), p=probs))


def nvidia_smi_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def main():
    rng = np.random.default_rng(20261211)
    prompt_ids = np.load(PROMPT_IDS_PATH)  # (L, 33) or (L,)
    if prompt_ids.ndim == 1:
        prompt_ids = np.column_stack([prompt_ids, np.full((len(prompt_ids), 32), 1024, dtype=np.int64)])

    lib = ctypes.CDLL(BRIDGE_PATH)
    lib.bridge_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.bridge_create.restype = ctypes.c_void_p
    lib.bridge_decode_embd.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int8]
    lib.bridge_decode_embd.restype = ctypes.c_int32
    lib.bridge_decode_embd_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int8]
    lib.bridge_decode_embd_batch.restype = ctypes.c_int32
    lib.bridge_get_embeddings.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.bridge_get_embeddings.restype = ctypes.POINTER(ctypes.c_float)
    lib.bridge_free.argtypes = [ctypes.c_void_p]
    lib.bridge_free.restype = None

    t_ar_load0 = time.perf_counter()
    h = lib.bridge_create(GGUF_PATH.encode(), 512, 64, 4, 16, -1, -1, 1)
    assert h, "bridge_create failed"
    ar_load_s = time.perf_counter() - t_ar_load0
    vram_ar_peak = nvidia_smi_used_mib()

    embed_tokens = np.load(f"{EXT_DIR}/embeddings/embed_tokens.npy", mmap_mode="r")
    emb_exts = [np.load(f"{EXT_DIR}/embeddings/emb_ext_{q:02d}.npy", mmap_mode="r") for q in range(32)]
    audio_heads = [np.load(f"{EXT_DIR}/lm_heads/lm_head_audio_{q:02d}.npy", mmap_mode="r") for q in range(32)]
    text_head = np.load(f"{EXT_DIR}/lm_heads/lm_head_text.npy").astype(np.float32, copy=False)

    n_embd = 4096
    prefill_emb = np.zeros((len(prompt_ids), n_embd), dtype=np.float32)
    for i in range(len(prompt_ids)):
        v = embed_tokens[int(prompt_ids[i, 0])].astype(np.float32, copy=True)
        for q in range(32):
            v += emb_exts[q][int(prompt_ids[i, 1 + q])]
        prefill_emb[i] = v

    t_pre0 = time.perf_counter()
    rc = lib.bridge_decode_embd_batch(
        h, prefill_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(prompt_ids), 0, 1
    )
    assert rc == 0
    prefill_s = time.perf_counter() - t_pre0
    cur_hidden = np.ctypeslib.as_array(lib.bridge_get_embeddings(h, -1), shape=(n_embd,)).copy()

    t_gen0 = time.perf_counter()
    pos = len(prompt_ids)
    rows = []
    stop_reason = "max_steps"
    for step in range(120):
        t_tok = sample_logits(text_head @ cur_hidden, 1.5, rng)
        a_toks = [sample_logits(audio_heads[q] @ cur_hidden, 1.7, rng) for q in range(32)]
        rows.append([t_tok] + a_toks)
        if t_tok == 151645:  # EOS / im_end
            stop_reason = "official_im_end_token"
            break
        nxt = embed_tokens[t_tok].astype(np.float32, copy=True)
        for q in range(32):
            nxt += emb_exts[q][a_toks[q]]
        rc = lib.bridge_decode_embd(h, nxt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pos, 1)
        assert rc == 0
        cur_hidden = np.ctypeslib.as_array(lib.bridge_get_embeddings(h, -1), shape=(n_embd,)).copy()
        pos += 1
    ar_gen_s = time.perf_counter() - t_gen0

    lib.bridge_free(h)
    del text_head, audio_heads, emb_exts, embed_tokens
    gc.collect()
    torch.cuda.empty_cache()
    vram_after_ar = nvidia_smi_used_mib()

    token_matrix = np.array(rows, dtype=np.int64)
    n_frames = max(0, len(token_matrix) - 32 - 1)
    audio_codes = np.zeros((n_frames, 32), dtype=np.int64)
    for t in range(n_frames):
        for q in range(32):
            audio_codes[t, q] = token_matrix[t + q, 1 + q]
    audio_codes = np.clip(audio_codes, 0, 1023)
    np.save(f"{OUT_DIR}/e2e_audio_codes.npy", audio_codes)

    adapter = GPUTokenizerAdapter()
    tok_load = adapter.load(device="cuda", precision="fp16")
    wav, sr, tok_dec = adapter.decode(audio_codes)
    tok_mem = adapter.get_memory_stats()
    adapter.unload()

    out_wav = f"{OUT_DIR}/e2e_hello_world_gpu_fp16.wav"
    sf.write(out_wav, wav, sr)
    with open(out_wav, "rb") as f:
        wav_sha = hashlib.sha256(f.read()).hexdigest()

    total_e2e = ar_load_s + prefill_s + ar_gen_s + tok_load["load_s"] + tok_load["setup_s"] + tok_dec["decode_s"]
    res = {
        "status": "PASS" if n_frames > 0 else "FAIL",
        "stop_reason": stop_reason,
        "ar_steps": len(rows),
        "audio_frames": n_frames,
        "ar_load_s": round(ar_load_s, 3),
        "ar_prefill_s": round(prefill_s, 3),
        "ar_gen_s": round(ar_gen_s, 3),
        "tok_load_s": tok_load["load_s"],
        "tok_setup_s": tok_load["setup_s"],
        "tok_decode_s": tok_dec["decode_s"],
        "total_e2e_s": round(total_e2e, 3),
        "vram_ar_peak_mib": vram_ar_peak,
        "vram_after_ar_mib": vram_after_ar,
        "tok_mem": tok_mem,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "duration_s": round(len(wav) / sr, 3),
        "rms": round(float(np.sqrt(np.mean(wav**2))), 5),
        "peak": round(float(np.max(np.abs(wav))), 5),
        "wav_sha256": wav_sha,
    }
    print("PHASE_C_RESULT=" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
