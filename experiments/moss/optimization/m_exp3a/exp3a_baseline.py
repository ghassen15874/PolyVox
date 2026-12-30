import json
import os
import resource
import time
import numpy as np

LM_HEAD_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy"


def get_mem_info():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])
    swap_used_mib = (info["SwapTotal"] - info["SwapFree"]) / 1024.0
    avail_mib = info["MemAvailable"] / 1024.0
    return swap_used_mib, avail_mib


def main():
    swap_before, avail_before = get_mem_info()
    file_size = os.path.getsize(LM_HEAD_PATH)

    t_mmap0 = time.perf_counter()
    text_head = np.load(LM_HEAD_PATH, mmap_mode="r")
    mmap_open_ms = (time.perf_counter() - t_mmap0) * 1000.0

    rng = np.random.default_rng(42)
    x_f32 = rng.standard_normal(text_head.shape[1], dtype=np.float32)

    # First-touch / warmup (3 iterations)
    t_warm0 = time.perf_counter()
    for _ in range(3):
        logits = text_head @ x_f32
        _ = int(np.argmax(logits))
    first_touch_ms = (time.perf_counter() - t_warm0) * 1000.0

    n_iters = 30
    matvec_ms = []
    argmax_ms = []
    cpu_times = []

    for _ in range(n_iters):
        t0 = time.perf_counter()
        c0 = time.process_time()
        logits = text_head @ x_f32
        t1 = time.perf_counter()
        tok = int(np.argmax(logits))
        t2 = time.perf_counter()
        c1 = time.process_time()

        matvec_ms.append((t1 - t0) * 1000.0)
        argmax_ms.append((t2 - t1) * 1000.0)
        cpu_times.append((c1 - c0) * 1000.0)

    total_ms = [m + a for m, a in zip(matvec_ms, argmax_ms)]
    swap_after, avail_after = get_mem_info()
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    res = {
        "file_path": LM_HEAD_PATH,
        "file_size_bytes": file_size,
        "shape": list(text_head.shape),
        "dtype": str(text_head.dtype),
        "c_contiguous": bool(text_head.flags["C_CONTIGUOUS"]),
        "input_dtype": str(x_f32.dtype),
        "output_dtype": str(logits.dtype),
        "n_iters": n_iters,
        "mmap_open_ms": round(mmap_open_ms, 3),
        "first_touch_3iters_ms": round(first_touch_ms, 2),
        "matvec_median_ms": round(float(np.median(matvec_ms)), 2),
        "matvec_mean_ms": round(float(np.mean(matvec_ms)), 2),
        "matvec_p90_ms": round(float(np.percentile(matvec_ms, 90)), 2),
        "matvec_std_ms": round(float(np.std(matvec_ms)), 2),
        "argmax_median_ms": round(float(np.median(argmax_ms)), 3),
        "total_median_ms": round(float(np.median(total_ms)), 2),
        "cpu_time_median_ms": round(float(np.median(cpu_times)), 2),
        "peak_rss_mib": round(peak_rss_mib, 1),
        "swap_before_mib": round(swap_before, 1),
        "swap_after_mib": round(swap_after, 1),
        "swap_delta_mib": round(swap_after - swap_before, 2),
        "avail_before_mib": round(avail_before, 1),
        "avail_after_mib": round(avail_after, 1),
    }
    print("EXP3A_BASELINE=" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
