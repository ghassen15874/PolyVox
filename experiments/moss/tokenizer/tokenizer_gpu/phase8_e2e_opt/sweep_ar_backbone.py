import ctypes
import json
import resource
import subprocess
import sys
import time
import numpy as np

GGUF_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf"
BRIDGE_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/bridge/libbackbone_bridge.so"


def get_vram_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def main():
    ngl = int(sys.argv[1])
    n_threads = int(sys.argv[2])
    n_ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    kv_type = int(sys.argv[4]) if len(sys.argv) > 4 else 1  # 1=F16, 8=Q8_0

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
    lib.bridge_free.argtypes = [ctypes.c_void_p]
    lib.bridge_free.restype = None

    t0 = time.perf_counter()
    h = lib.bridge_create(GGUF_PATH.encode(), n_ctx, 64, n_threads, ngl, kv_type, kv_type, 1)
    load_s = time.perf_counter() - t0
    if not h:
        print(json.dumps({"ngl": ngl, "n_threads": n_threads, "error": "bridge_create failed"}))
        sys.exit(1)

    vram_peak = get_vram_mib()
    rng = np.random.default_rng(42)
    prefill = rng.standard_normal((24, 4096), dtype=np.float32) * 0.02
    t1 = time.perf_counter()
    rc = lib.bridge_decode_embd_batch(h, prefill.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 24, 0, 1)
    prefill_s = time.perf_counter() - t1
    assert rc == 0

    step_vec = rng.standard_normal(4096, dtype=np.float32) * 0.02
    times = []
    for i in range(16):
        ts = time.perf_counter()
        rc = lib.bridge_decode_embd(h, step_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 24 + i, 1)
        times.append((time.perf_counter() - ts) * 1000.0)
        assert rc == 0
        v = get_vram_mib()
        if v > vram_peak:
            vram_peak = v

    lib.bridge_free(h)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("SWEEP=" + json.dumps({
        "ngl": ngl,
        "n_threads": n_threads,
        "n_ctx": n_ctx,
        "kv_type": kv_type,
        "load_s": round(load_s, 3),
        "prefill_s": round(prefill_s, 3),
        "step_median_ms": round(float(np.median(times[2:])), 2),
        "step_mean_ms": round(float(np.mean(times[2:])), 2),
        "vram_peak_mib": vram_peak,
        "rss_mib": round(rss, 1),
    }))


if __name__ == "__main__":
    main()
