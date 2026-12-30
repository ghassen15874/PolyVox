import ctypes
import json
import os
import resource
import subprocess
import sys
import time
import numpy as np
from tokenizers import Tokenizer

BASE = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2"
GGUF_PATH = f"{BASE}/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf"
BRIDGE_PATH = f"{BASE}/bridge/libbackbone_bridge.so"
EXT_DIR = f"{BASE}/weights_v15/extracted"
TOK_PATH = f"{BASE}/models/MOSS-TTS-v1.5/tokenizer.json"

def get_gpu_mem_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used, free = [int(x.strip()) for x in out.split(",")]
    return used, free

def get_swap_mib():
    with open("/proc/meminfo") as f:
        info = {}
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])
    return (info["SwapTotal"] - info["SwapFree"]) / 1024.0, info["MemAvailable"] / 1024.0

def main():
    ngl = int(sys.argv[1])
    n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12

    vram_before, vram_free_before = get_gpu_mem_mib()
    swap_before, avail_before = get_swap_mib()

    lib = ctypes.CDLL(BRIDGE_PATH)
    lib.bridge_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
    ]
    lib.bridge_create.restype = ctypes.c_void_p
    lib.bridge_decode_embd.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int8]
    lib.bridge_decode_embd.restype = ctypes.c_int32
    lib.bridge_decode_embd_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int8]
    lib.bridge_decode_embd_batch.restype = ctypes.c_int32
    lib.bridge_get_embeddings.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.bridge_get_embeddings.restype = ctypes.POINTER(ctypes.c_float)
    lib.bridge_n_embd.argtypes = [ctypes.c_void_p]
    lib.bridge_n_embd.restype = ctypes.c_int32
    lib.bridge_n_vocab.argtypes = [ctypes.c_void_p]
    lib.bridge_n_vocab.restype = ctypes.c_int32
    lib.bridge_free.argtypes = [ctypes.c_void_p]
    lib.bridge_free.restype = None

    t0 = time.perf_counter()
    h = lib.bridge_create(GGUF_PATH.encode(), 512, 64, n_threads, ngl, -1, -1, 1)
    load_s = time.perf_counter() - t0
    if not h:
        print(json.dumps({"ngl": ngl, "error": "bridge_create returned NULL"}))
        sys.exit(1)

    n_embd = lib.bridge_n_embd(h)
    n_vocab = lib.bridge_n_vocab(h)
    vram_loaded, _ = get_gpu_mem_mib()

    tok = Tokenizer.from_file(TOK_PATH)
    prompt_ids = tok.encode("Hello world!").ids

    embed_tokens = np.load(f"{EXT_DIR}/embeddings/embed_tokens.npy", mmap_mode="r")
    emb_exts = [np.load(f"{EXT_DIR}/embeddings/emb_ext_{q:02d}.npy", mmap_mode="r") for q in range(32)]
    audio_heads = [np.load(f"{EXT_DIR}/lm_heads/lm_head_audio_{q:02d}.npy", mmap_mode="r") for q in range(32)]
    text_head = np.load(f"{EXT_DIR}/lm_heads/lm_head_text.npy", mmap_mode="r")

    # Build prefill embeddings (text + pad audio token 1024 for each codebook)
    audio_pad = np.zeros((n_embd,), dtype=np.float32)
    for q in range(32):
        audio_pad += emb_exts[q][1024]

    prefill_emb = np.empty((len(prompt_ids), n_embd), dtype=np.float32)
    for i, tid in enumerate(prompt_ids):
        prefill_emb[i] = embed_tokens[tid] + audio_pad

    t_pre0 = time.perf_counter()
    rc = lib.bridge_decode_embd_batch(
        h, prefill_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(prompt_ids), 0, 1
    )
    prefill_s = time.perf_counter() - t_pre0
    assert rc == 0, f"prefill failed rc={rc}"

    ptr = lib.bridge_get_embeddings(h, -1)
    hidden = np.ctypeslib.as_array(ptr, shape=(n_embd,)).copy()
    assert np.all(np.isfinite(hidden)), "NaN/Inf in prefill hidden state!"

    # Autoregressive loop
    backbone_times = []
    head_times = []
    vram_peak = vram_loaded
    pos = len(prompt_ids)
    cur_hidden = hidden
    nan_count = 0

    for step in range(n_steps):
        th0 = time.perf_counter()
        # Sample greedy next text token & 32 audio tokens
        text_logits = text_head @ cur_hidden
        next_tok = int(np.argmax(text_logits))
        audio_toks = [int(np.argmax(audio_heads[q] @ cur_hidden)) for q in range(32)]
        if not np.all(np.isfinite(text_logits)):
            nan_count += 1
        head_times.append(time.perf_counter() - th0)

        # Build next input embedding
        nxt_emb = embed_tokens[next_tok].astype(np.float32, copy=True)
        for q in range(32):
            nxt_emb += emb_exts[q][audio_toks[q]]

        tb0 = time.perf_counter()
        rc = lib.bridge_decode_embd(h, nxt_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pos, 1)
        backbone_times.append(time.perf_counter() - tb0)
        assert rc == 0, f"decode step {step} failed rc={rc}"

        ptr = lib.bridge_get_embeddings(h, -1)
        cur_hidden = np.ctypeslib.as_array(ptr, shape=(n_embd,)).copy()
        if not np.all(np.isfinite(cur_hidden)):
            nan_count += 1
        pos += 1

        vu, _ = get_gpu_mem_mib()
        if vu > vram_peak:
            vram_peak = vu

    t_free0 = time.perf_counter()
    lib.bridge_free(h)
    free_s = time.perf_counter() - t_free0

    vram_after, _ = get_gpu_mem_mib()
    swap_after, avail_after = get_swap_mib()
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Drop warmup step 0 from steady-state stats
    steady_bb = backbone_times[1:]
    steady_hd = head_times[1:]
    res = {
        "ngl": ngl,
        "n_threads": n_threads,
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "prompt_tokens": len(prompt_ids),
        "n_steps": n_steps,
        "nan_count": nan_count,
        "load_s": round(load_s, 3),
        "prefill_s": round(prefill_s, 3),
        "backbone_step_ms_median": round(float(np.median(steady_bb)) * 1000.0, 2),
        "backbone_step_ms_mean": round(float(np.mean(steady_bb)) * 1000.0, 2),
        "heads_step_ms_median": round(float(np.median(steady_hd)) * 1000.0, 2),
        "teardown_s": round(free_s, 3),
        "vram_before_mib": vram_before,
        "vram_loaded_mib": vram_loaded,
        "vram_peak_mib": vram_peak,
        "vram_after_free_mib": vram_after,
        "peak_rss_mib": round(peak_rss_mib, 1),
        "swap_before_mib": round(swap_before, 1),
        "swap_after_mib": round(swap_after, 1),
        "avail_before_mib": round(avail_before, 1),
        "avail_after_mib": round(avail_after, 1),
    }
    print("AR_SMOKE_RESULT=" + json.dumps(res))

if __name__ == "__main__":
    main()
