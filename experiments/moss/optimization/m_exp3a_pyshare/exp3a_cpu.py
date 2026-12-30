#!/usr/bin/env python3
"""
M-Exp 3A controlled CPU LM-head experiments.
Uses only NumPy + Python standard library. No package installation.
Run each thread configuration in a fresh process because BLAS thread settings
must be set before NumPy import.

Examples:
  python exp3a_cpu.py --mode baseline --weights /path/lm_head_text.npy
  python exp3a_cpu.py --mode threads --weights /path/lm_head_text.npy
  python exp3a_cpu.py --mode precision --weights /path/lm_head_text.npy
  python exp3a_cpu.py --mode blocked --weights /path/lm_head_text.npy
"""
import argparse, json, os, sys, time, statistics, subprocess, platform, resource
from pathlib import Path

def rss_mib():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)

def mem_snapshot():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            d = {x.split(":")[0]: x.split(":")[1].strip() for x in f if ":" in x}
        for k in ("MemAvailable", "SwapFree", "SwapTotal"):
            if k in d:
                out[k + "_MiB"] = round(int(d[k].split()[0]) / 1024, 2)
    except OSError:
        pass
    try:
        with open("/proc/vmstat") as f:
            d = {x.split()[0]: int(x.split()[1]) for x in f if len(x.split()) == 2}
        out["pswpin"] = d.get("pswpin")
        out["pswpout"] = d.get("pswpout")
    except OSError:
        pass
    return out

def percentile(values, p):
    s = sorted(values)
    if not s:
        return None
    idx = (len(s)-1)*p
    lo, hi = int(idx), min(int(idx)+1, len(s)-1)
    return s[lo] + (s[hi]-s[lo])*(idx-lo)

def stats_ms(values):
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values), 3),
        "mean_ms": round(statistics.mean(values), 3),
        "p90_ms": round(percentile(values, .90), 3),
        "std_ms": round(statistics.pstdev(values), 3) if len(values) > 1 else 0.0,
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }

def timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return (time.perf_counter()-t0)*1000.0, result

def load_weights(path):
    import numpy as np
    w = np.load(path, mmap_mode="r", allow_pickle=False)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {w.shape}")
    return w

def deterministic_hidden(width):
    import numpy as np
    rng = np.random.default_rng(20261210)
    return rng.standard_normal(width).astype(np.float32)

def baseline_worker(args):
    import numpy as np
    w = load_weights(args.weights)
    x = deterministic_hidden(w.shape[1])
    # Warm-up; do not count cold page-in as steady-state.
    for _ in range(args.warmup):
        y = w @ x
        _ = int(np.argmax(y))
    times, arg_times = [], []
    for _ in range(args.iterations):
        t, y = timed(lambda: w @ x)
        times.append(t)
        ta, _ = timed(lambda: np.argmax(y))
        arg_times.append(ta)
        if args.max_rss_mib and rss_mib() > args.max_rss_mib:
            raise MemoryError(f"RSS limit exceeded: {rss_mib()} MiB")
    result = {
        "candidate": "numpy_mmap_fp16_weights_fp32_input",
        "weights_shape": list(w.shape),
        "weights_dtype": str(w.dtype),
        "weights_nbytes": int(w.nbytes),
        "input_dtype": str(x.dtype),
        "output_dtype": str(y.dtype),
        "matvec": stats_ms(times),
        "argmax": stats_ms(arg_times),
        "peak_rss_mib": rss_mib(),
        "memory_before": args.memory_before,
        "memory_after": mem_snapshot(),
    }
    return result

def thread_child(args, nthreads):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(nthreads)
    cmd = [sys.executable, __file__, "--mode", "baseline",
           "--weights", args.weights, "--iterations", str(args.iterations),
           "--warmup", str(args.warmup), "--max-rss-mib", str(args.max_rss_mib),
           "--child-thread-count", str(nthreads)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{nthreads}-thread child failed:\n{p.stdout}\n{p.stderr}")
    return json.loads(p.stdout)

def precision_worker(args):
    import numpy as np
    w = load_weights(args.weights)
    x32 = deterministic_hidden(w.shape[1])
    rng = np.random.default_rng(12345)
    # Same vector for all candidates.
    candidates = []

    # Reference path: existing mixed-dtype NumPy expression.
    y_ref = w @ x32
    ref_ms, ref_y = timed(lambda: w @ x32)
    candidates.append(("baseline_fp16_mmap_fp32_input", lambda: w @ x32, None))

    # FP16 input path: no full matrix copy; output dtype follows NumPy semantics.
    x16 = x32.astype(np.float16)
    candidates.append(("fp16_input_fp16_weights", lambda: w @ x16, None))

    # FP32 materialization is bounded and measured separately; reject if RSS budget
    # would be exceeded before making the copy.
    current = rss_mib()
    estimated_extra = w.nbytes / (1024**2) * 2  # conservative conversion/temp allowance
    if current + estimated_extra < args.max_rss_mib:
        w32 = np.asarray(w, dtype=np.float32, order="C")
        candidates.append(("fp32_materialized_weights", lambda: w32 @ x32, w32))
    else:
        w32 = None

    records = []
    for name, fn, keepalive in candidates:
        # warmup
        for _ in range(args.warmup):
            yy = fn()
        ts = []
        for _ in range(args.iterations):
            t, yy = timed(fn)
            ts.append(t)
            if rss_mib() > args.max_rss_mib:
                raise MemoryError(f"RSS limit exceeded during {name}: {rss_mib()} MiB")
        yy32 = np.asarray(yy, dtype=np.float32)
        diff = yy32 - np.asarray(y_ref, dtype=np.float32)
        denom = float(np.linalg.norm(y_ref)) + 1e-12
        cos = float(np.dot(yy32, y_ref) / ((np.linalg.norm(yy32)*np.linalg.norm(y_ref))+1e-12))
        top1 = int(np.argmax(yy32) == np.argmax(y_ref))
        top5_ref = set(np.argpartition(y_ref, -5)[-5:].tolist())
        top5_cand = set(np.argpartition(yy32, -5)[-5:].tolist())
        records.append({
            "candidate": name,
            "latency": stats_ms(ts),
            "output_dtype": str(yy.dtype),
            "max_abs_error": float(np.max(np.abs(diff))),
            "mean_abs_error": float(np.mean(np.abs(diff))),
            "cosine_similarity": cos,
            "top1_agreement": bool(top1),
            "top5_overlap": len(top5_ref & top5_cand),
            "peak_rss_mib": rss_mib(),
        })
        del yy
    return {
        "reference": "numpy_mmap_fp16_weights_fp32_input",
        "reference_latency_single_ms": round(ref_ms, 3),
        "reference_shape": list(w.shape),
        "candidates": records,
        "fp32_materialization_skipped": w32 is None,
        "memory_after": mem_snapshot(),
    }

def blocked_worker(args):
    import numpy as np
    w = load_weights(args.weights)
    x = deterministic_hidden(w.shape[1])
    y_ref = w @ x
    ref_idx = int(np.argmax(y_ref))
    records = []
    for block in args.block_sizes:
        times = []
        def blocked():
            best_val = -np.inf
            best_idx = -1
            for start in range(0, w.shape[0], block):
                stop = min(start + block, w.shape[0])
                # Preserve exact full-vocabulary argmax semantics.
                part = w[start:stop] @ x
                local = int(np.argmax(part))
                val = float(part[local])
                if val > best_val:
                    best_val, best_idx = val, start + local
            return best_idx, best_val
        for _ in range(args.warmup):
            blocked()
        for _ in range(args.iterations):
            t, out = timed(blocked)
            times.append(t)
            if rss_mib() > args.max_rss_mib:
                raise MemoryError(f"RSS limit exceeded for block={block}")
        idx, val = blocked()
        records.append({
            "block_rows": block,
            "latency": stats_ms(times),
            "top1_agreement": idx == ref_idx,
            "reference_top1": ref_idx,
            "candidate_top1": idx,
            "peak_rss_mib": rss_mib(),
        })
    return {"reference": "full_numpy_matvec_then_argmax", "blocked_candidates": records}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "threads", "precision", "blocked"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-rss-mib", type=float, default=11264)
    ap.add_argument("--block-sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--child-thread-count", type=int, default=None)
    args = ap.parse_args()
    if not os.path.isfile(args.weights):
        raise FileNotFoundError(args.weights)
    args.memory_before = mem_snapshot()
    if args.mode == "baseline":
        out = baseline_worker(args)
        out["thread_env"] = {k: os.environ.get(k) for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")}
        out["child_thread_count"] = args.child_thread_count
    elif args.mode == "threads":
        out = {"mode": "thread_sweep", "results": []}
        for n in (1, 2, 4, 8):
            out["results"].append(thread_child(args, n))
    elif args.mode == "precision":
        out = precision_worker(args)
    else:
        out = blocked_worker(args)
    out["python"] = sys.version
    out["platform"] = platform.platform()
    print(json.dumps(out, indent=2, default=str))

if __name__ == "__main__":
    main()
