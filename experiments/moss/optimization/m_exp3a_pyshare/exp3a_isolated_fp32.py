#!/usr/bin/env python3
"""Isolated M-Exp 3A FP16-mmap vs FP32-materialized LM-head benchmark.

Uses only the existing PyShare environment and installed packages. Every
candidate/thread pair runs in a fresh sequential subprocess. No source or
production file is modified. See --help for audit and reproduction options.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
EXPECTED_PROTECTED = {
    "src/drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
    "src/inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    "src/dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
    "experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py": "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157",
}
MIB = 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def meminfo() -> dict:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "SwapTotal", "SwapFree"):
                out[k + "_MiB"] = round(int(v.strip().split()[0]) / 1024, 2)
    except (OSError, ValueError):
        pass
    try:
        vm = {p[0]: int(p[1]) for p in (x.split() for x in Path("/proc/vmstat").read_text().splitlines()) if len(p) == 2}
        out["pswpin_pages"] = vm.get("pswpin")
        out["pswpout_pages"] = vm.get("pswpout")
    except (OSError, ValueError):
        pass
    return out


def proc_status() -> dict:
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "Threads:")):
                k, v = line.split(":", 1)
                out[k] = round(int(v.strip().split()[0]) / 1024, 2) if k != "Threads" else int(v.strip())
    except (OSError, ValueError):
        pass
    return out


def source_mapping_rss(path: Path) -> dict:
    """Read RSS/PSS of the mapped source file from this process's smaps."""
    out = {"rss_mib": 0.0, "pss_mib": 0.0, "mapping_count": 0}
    try:
        lines = Path("/proc/self/smaps").read_text(errors="replace").splitlines()
        active = False
        for line in lines:
            if line and not line[0].isspace() and "-" in line.split()[0]:
                active = str(path) in line
                if active:
                    out["mapping_count"] += 1
            elif active and (line.startswith("Rss:") or line.startswith("Pss:")):
                k, v = line.split(":", 1)
                out[k.lower() + "_mib"] = round(out.get(k.lower() + "_mib", 0) + int(v.strip().split()[0]) / 1024, 2)
    except OSError:
        pass
    return out


def thermal_frequency() -> dict:
    out = {"cpu0_scaling_cur_freq_khz": None, "thermal_zones_c": {}}
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    try:
        out["cpu0_scaling_cur_freq_khz"] = int(p.read_text().strip())
    except (OSError, ValueError):
        pass
    for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            out["thermal_zones_c"][str(p.parent.name)] = round(int(p.read_text().strip()) / 1000, 2)
        except (OSError, ValueError):
            pass
    return out


def openblas_runtime() -> dict:
    """Query NumPy's bundled OpenBLAS directly without adding dependencies."""
    try:
        import numpy as np
        libs = Path(np.__file__).parent.parent / "numpy.libs"
        candidates = list(libs.glob("libscipy_openblas64_*.so"))
        if not candidates:
            return {"available": False, "reason": "NumPy bundled OpenBLAS shared library not found"}
        lib = ctypes.CDLL(str(candidates[0]))
        get_threads = getattr(lib, "scipy_openblas_get_num_threads64_")
        get_threads.restype = ctypes.c_int
        get_config = getattr(lib, "scipy_openblas_get_config64_")
        get_config.restype = ctypes.c_char_p
        return {"available": True, "library": str(candidates[0]),
                "effective_threads": int(get_threads()),
                "configuration": get_config().decode("utf-8", "replace")}
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def percentile(values, p):
    s = sorted(values)
    x = (len(s) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (x - lo)


def stats(values):
    return {"n": len(values), "median_ms": round(statistics.median(values), 4),
            "mean_ms": round(statistics.mean(values), 4), "p90_ms": round(percentile(values, .9), 4),
            "std_ms": round(statistics.pstdev(values), 4), "min_ms": round(min(values), 4),
            "max_ms": round(max(values), 4)}


def audit(args):
    import numpy as np
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = [{"note": "threadpoolctl is not installed; NumPy build configuration identifies scipy-openblas."}]
    try:
        config = np.show_config(mode="dicts")
    except TypeError:
        config = "See numpy.show_config() output from audit invocation."
    weights = Path(args.weights).resolve()
    protected = {k: {"expected": v, "actual": sha256(Path(k)), "match": sha256(Path(k)) == v}
                 for k, v in EXPECTED_PROTECTED.items()}
    out = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version, "python_executable": sys.executable, "numpy": np.__version__,
        "numpy_config": config, "runtime_threadpools": pools,
        "thread_environment": {k: os.environ.get(k) for k in THREAD_VARS},
        "openblas_runtime": openblas_runtime(),
        "cpu": {"platform": platform.platform(), "processor": platform.processor(),
                "logical_cpus": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "memory": meminfo(), "frequency_temperature": thermal_frequency(),
        "weights": {"path": str(weights), "exists": weights.is_file(), "size_bytes": weights.stat().st_size,
                    "sha256": sha256(weights)},
        "protected_files": protected,
    }
    return out


def child(args):
    import numpy as np
    weights_path = Path(args.weights).resolve()
    before = meminfo()
    available = before.get("MemAvailable_MiB", 0)
    if available < args.min_available_mib:
        raise MemoryError(f"Pre-load memory guard: MemAvailable={available} MiB < {args.min_available_mib} MiB")
    t0 = time.perf_counter()
    w = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    load_ms = (time.perf_counter() - t0) * 1000
    if w.shape != (155648, 4096) or w.dtype != np.float16:
        raise ValueError(f"Unexpected source matrix: shape={w.shape}, dtype={w.dtype}")
    rng = np.random.default_rng(20261210)
    x = rng.standard_normal(w.shape[1]).astype(np.float32)
    after_map = proc_status()
    map_rss = source_mapping_rss(weights_path)
    conversion_ms = None
    if args.candidate == "fp32_materialized":
        # Leave a configurable system-wide reserve after allocating the 2.37 GiB matrix.
        projected = available - (w.nbytes / MIB) - args.conversion_reserve_mib
        if projected < args.min_available_mib:
            raise MemoryError(f"FP32 guard: projected MemAvailable={projected:.1f} MiB after conversion, threshold={args.min_available_mib} MiB")
        t0 = time.perf_counter()
        w_run = np.asarray(w, dtype=np.float32, order="C")
        conversion_ms = (time.perf_counter() - t0) * 1000
        if not w_run.flags.c_contiguous or w_run.dtype != np.float32:
            raise RuntimeError("FP32 conversion did not produce a contiguous float32 matrix")
    else:
        w_run = w
    after_conversion = meminfo()
    status_after_conversion = proc_status()
    mapping_after_conversion = source_mapping_rss(weights_path)
    if status_after_conversion.get("VmHWM", 0) > args.max_rss_mib:
        raise MemoryError(f"RSS guard after load/conversion: VmHWM={status_after_conversion.get('VmHWM')} MiB")
    if after_conversion.get("MemAvailable_MiB", 0) < args.min_available_mib:
        raise MemoryError(f"Available-memory guard after conversion: {after_conversion.get('MemAvailable_MiB')} MiB")

    # First projection is recorded as cold/first-touch latency; then warmups.
    wall0, cpu0 = time.perf_counter(), time.process_time()
    y_first = w_run @ x
    first_wall_ms = (time.perf_counter() - wall0) * 1000
    first_cpu_ms = (time.process_time() - cpu0) * 1000
    for _ in range(args.warmup):
        y = w_run @ x
    reference = np.asarray(w @ x, dtype=np.float32)
    # Complete-vector comparison against this process's FP16 mmap reference.
    y32 = np.asarray(y, dtype=np.float32)
    diff = y32 - reference
    denom = float(np.linalg.norm(reference))
    cosine = float(np.dot(y32, reference) / (float(np.linalg.norm(y32)) * denom)) if denom else 1.0
    top5_ref = set(np.argpartition(reference, -5)[-5:].tolist())
    top5_run = set(np.argpartition(y32, -5)[-5:].tolist())
    repeat = w_run @ x
    repeatable = bool(np.array_equal(y, repeat))

    frequency_temperature_before = thermal_frequency()
    wall_times, cpu_times, arg_wall, arg_cpu = [], [], [], []
    for _ in range(args.iterations):
        tw, tc = time.perf_counter(), time.process_time()
        y = w_run @ x
        wall_times.append((time.perf_counter() - tw) * 1000)
        cpu_times.append((time.process_time() - tc) * 1000)
        tw, tc = time.perf_counter(), time.process_time()
        idx = int(np.argmax(y))
        arg_wall.append((time.perf_counter() - tw) * 1000)
        arg_cpu.append((time.process_time() - tc) * 1000)
        st = proc_status()
        if st.get("VmHWM", 0) > args.max_rss_mib:
            raise MemoryError(f"RSS guard during measurement: VmHWM={st.get('VmHWM')} MiB")
        if meminfo().get("MemAvailable_MiB", 0) < args.min_available_mib:
            raise MemoryError("Available-memory guard tripped during measurement")

    try:
        from threadpoolctl import threadpool_info
        runtime_pools = threadpool_info()
    except ImportError:
        runtime_pools = [{"note": "threadpoolctl unavailable; NumPy OpenBLAS build configuration recorded in audit."}]
    ru = resource.getrusage(resource.RUSAGE_SELF)
    after = meminfo()
    mapping_after_benchmark = source_mapping_rss(weights_path)
    return {
        "candidate": args.candidate, "threads_requested": args.threads,
        "thread_environment": {k: os.environ.get(k) for k in THREAD_VARS},
        "runtime_threadpools": runtime_pools, "openblas_runtime": openblas_runtime(),
        "weights_shape": list(w.shape), "source_dtype": str(w.dtype),
        "compute_dtype": str(w_run.dtype), "input_dtype": str(x.dtype), "output_dtype": str(y.dtype),
        "cold_start": {"subprocess_elapsed_ms": args.parent_elapsed_ms, "matrix_map_load_ms": round(load_ms, 4),
                       "first_matvec_wall_ms": round(first_wall_ms, 4), "first_matvec_cpu_ms": round(first_cpu_ms, 4)},
        "conversion_ms": round(conversion_ms, 4) if conversion_ms is not None else None,
        "matvec_wall": stats(wall_times), "matvec_process_cpu": stats(cpu_times),
        "argmax_wall": stats(arg_wall), "argmax_process_cpu": stats(arg_cpu),
        "correctness_vs_fp16_mmap": {"max_abs_error": float(np.max(np.abs(diff))),
            "mean_abs_error": float(np.mean(np.abs(diff))), "cosine_similarity": cosine,
            "top1_agreement": bool(int(np.argmax(y32)) == int(np.argmax(reference))),
            "top5_overlap": len(top5_ref & top5_run), "deterministic_repeatability": repeatable,
            "reference_top1": int(np.argmax(reference)), "candidate_top1": int(np.argmax(y32))},
        "memory": {"before": before, "after_map": after_map, "after_conversion": after_conversion,
            "after": after, "status_after_map": after_map, "status_after_conversion": status_after_conversion,
            "status_peak": proc_status(), "source_mapping_rss_after_map": map_rss,
            "source_mapping_rss_after_conversion": mapping_after_conversion,
            "source_mapping_rss_after_benchmark": mapping_after_benchmark,
            "minor_page_faults": ru.ru_minflt, "major_page_faults": ru.ru_majflt,
            "swap_in_pages_delta": (after.get("pswpin_pages", 0) - before.get("pswpin_pages", 0)),
            "swap_out_pages_delta": (after.get("pswpout_pages", 0) - before.get("pswpout_pages", 0))},
        "cpu_frequency_temperature": {"before": frequency_temperature_before, "after": thermal_frequency()},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }


def orchestrate(args):
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    audit_data = audit(args)
    (outdir / "environment_audit.json").write_text(json.dumps(audit_data, indent=2) + "\n")
    if not all(x["match"] for x in audit_data["protected_files"].values()):
        raise RuntimeError("Protected-file hash mismatch; refusing to benchmark")
    if not audit_data["weights"].get("exists"):
        raise FileNotFoundError(args.weights)
    source_hash_before = audit_data["weights"]["sha256"]
    if audit_data["memory"].get("MemAvailable_MiB", 0) < args.min_available_mib:
        raise MemoryError("Initial available RAM is below the configured safety threshold")

    configs = [(c, n) for n in (1, 2, 4) for c in ("fp16_mmap", "fp32_materialized")]
    # Deterministic alternating order balances which candidate goes first at each thread count.
    ordered = []
    for i, n in enumerate((1, 2, 4)):
        pair = [("fp16_mmap", n), ("fp32_materialized", n)]
        ordered.extend(pair if i % 2 == 0 else pair[::-1])
    manifest = {"requested_configs": configs, "execution_order": ordered,
                "warmup_iterations": args.warmup, "measured_iterations": args.iterations,
                "source_sha256_before": source_hash_before, "safety": {
                    "min_available_mib": args.min_available_mib, "max_rss_mib": args.max_rss_mib,
                    "conversion_reserve_mib": args.conversion_reserve_mib}}
    (outdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for candidate, threads in ordered:
        env = os.environ.copy()
        for key in THREAD_VARS:
            env[key] = str(threads)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--candidate", candidate,
               "--threads", str(threads), "--weights", args.weights, "--warmup", str(args.warmup),
               "--iterations", str(args.iterations), "--min-available-mib", str(args.min_available_mib),
               "--max-rss-mib", str(args.max_rss_mib), "--conversion-reserve-mib", str(args.conversion_reserve_mib)]
        started = time.perf_counter()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        elapsed = (time.perf_counter() - started) * 1000
        if p.returncode:
            failure = {"candidate": candidate, "threads": threads, "returncode": p.returncode,
                       "stdout": p.stdout[-4000:], "stderr": p.stderr[-8000:], "subprocess_elapsed_ms": round(elapsed, 3)}
            (outdir / f"{candidate}_threads{threads}_FAILED.json").write_text(json.dumps(failure, indent=2) + "\n")
            raise RuntimeError(f"Benchmark failed for {candidate} threads={threads}: {p.stderr[-2000:]}")
        result = json.loads(p.stdout)
        result["subprocess_total_elapsed_ms"] = round(elapsed, 3)
        result["source_sha256"] = source_hash_before
        dest = outdir / f"{candidate}_threads{threads}.json"
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(f"completed {candidate} threads={threads}: median={result['matvec_wall']['median_ms']:.3f} ms, peak RSS={result['memory']['status_peak'].get('VmHWM')} MiB", flush=True)

    source_hash_after = sha256(Path(args.weights))
    protected_after = {k: {"expected": v, "actual": sha256(Path(k)), "match": sha256(Path(k)) == v}
                       for k, v in EXPECTED_PROTECTED.items()}
    verification = {"source_sha256_before": source_hash_before, "source_sha256_after": source_hash_after,
                    "source_unchanged": source_hash_before == source_hash_after,
                    "protected_files_after": protected_after,
                    "protected_files_unchanged": all(x["match"] for x in protected_after.values())}
    (outdir / "hash_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    if not verification["source_unchanged"] or not verification["protected_files_unchanged"]:
        raise RuntimeError("Source or protected-file hash changed during experiment")
    print(json.dumps({"status": "complete", "output_dir": str(outdir), "hash_verification": verification}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy")
    ap.add_argument("--output-dir", default="experiments/moss_m_exp3a/results/isolated_fp32")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--min-available-mib", type=float, default=5120,
                    help="Abort when system MemAvailable falls below this reserve (default 5 GiB).")
    ap.add_argument("--conversion-reserve-mib", type=float, default=2048,
                    help="Require this much projected RAM remaining after the FP32 allocation, in addition to min-available-mib.")
    ap.add_argument("--max-rss-mib", type=float, default=8192)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--candidate", choices=("fp16_mmap", "fp32_materialized"))
    ap.add_argument("--threads", type=int, choices=(1, 2, 4))
    ap.add_argument("--parent-elapsed-ms", type=float, default=None)
    args = ap.parse_args()
    if args.worker:
        if not args.candidate or not args.threads:
            ap.error("--worker requires --candidate and --threads")
        print(json.dumps(child(args), indent=2))
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
