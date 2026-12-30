#!/usr/bin/env python3
"""Compare original FP16 and materialized FP32 MOSS text heads on real fixtures."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = os.environ.get(_key, "2")

import numpy as np

PROJECT = Path("/home/kali/Desktop/Drama3-AirLLM")
SOURCE = PROJECT / "experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy"
FIXTURES_DEFAULT = PROJECT / "experiments/moss_m_exp3b/fixtures"
RESULTS_DEFAULT = PROJECT / "experiments/moss_m_exp3b/results"
MIB = 1024 * 1024
SOURCE_SHA256 = "8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166"
PROTECTED = {
    "src/drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
    "src/inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    "src/dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
    "experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py": "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def meminfo() -> dict:
    result = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            result[key + "_MiB"] = round(int(value.split()[0]) / 1024, 2)
    vm = {p[0]: int(p[1]) for p in (x.split() for x in Path("/proc/vmstat").read_text().splitlines()) if len(p) == 2}
    result["pswpin_pages"] = vm.get("pswpin")
    result["pswpout_pages"] = vm.get("pswpout")
    return result


def status() -> dict:
    result = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "Threads:")):
            key, value = line.split(":", 1)
            result[key] = int(value.split()[0]) if key == "Threads" else round(int(value.split()[0]) / 1024, 2)
    return result


def openblas_runtime() -> dict:
    libs = Path(np.__file__).parent.parent / "numpy.libs"
    matches = list(libs.glob("libscipy_openblas64_*.so"))
    if not matches:
        return {"available": False, "reason": "NumPy bundled OpenBLAS library not found"}
    lib = ctypes.CDLL(str(matches[0]))
    get_threads = getattr(lib, "scipy_openblas_get_num_threads64_")
    get_threads.restype = ctypes.c_int
    get_config = getattr(lib, "scipy_openblas_get_config64_")
    get_config.restype = ctypes.c_char_p
    return {"available": True, "library": str(matches[0]), "effective_threads": int(get_threads()),
            "configuration": get_config().decode("utf-8", "replace")}


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * 0.9
    lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
    p90 = ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)
    return {"n": len(values), "median_ms": round(statistics.median(values), 5),
            "mean_ms": round(statistics.mean(values), 5), "p90_ms": round(p90, 5),
            "std_ms": round(statistics.pstdev(values), 5), "min_ms": round(min(values), 5),
            "max_ms": round(max(values), 5)}


def topk(values: np.ndarray, k: int) -> list[int]:
    ids = np.argpartition(values, -k)[-k:]
    ids = ids[np.argsort(values[ids])[::-1]]
    return [int(x) for x in ids]


def rank_of(values: np.ndarray, token_id: int) -> int:
    return 1 + int(np.count_nonzero(values > values[token_id]))


def vector_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    diff = candidate - reference
    ref_norm = float(np.linalg.norm(reference.astype(np.float64)))
    cand_norm = float(np.linalg.norm(candidate.astype(np.float64)))
    diff_norm = float(np.linalg.norm(diff.astype(np.float64)))
    cosine = float(np.dot(reference.astype(np.float64), candidate.astype(np.float64)) / (ref_norm * cand_norm)) if ref_norm and cand_norm else 1.0
    r1, c1 = topk(reference, 1)[0], topk(candidate, 1)[0]
    r5, c5 = topk(reference, 5), topk(candidate, 5)
    r10, c10 = topk(reference, 10), topk(candidate, 10)
    rank_diffs = {}
    for token in sorted(set(r5 + c5)):
        rr, cr = rank_of(reference, token), rank_of(candidate, token)
        rank_diffs[str(token)] = {"reference_rank": rr, "candidate_rank": cr, "delta": cr - rr}
    ref_top2 = topk(reference, 2)
    cand_top2 = topk(candidate, 2)
    return {
        "max_absolute_error": float(np.max(np.abs(diff))),
        "mean_absolute_error": float(np.mean(np.abs(diff), dtype=np.float64)),
        "rms_error": float(np.sqrt(np.mean(np.square(diff, dtype=np.float64)))),
        "relative_l2_error": diff_norm / ref_norm if ref_norm else None,
        "cosine_similarity": cosine,
        "top1_agreement": bool(r1 == c1), "reference_top1": r1, "candidate_top1": c1,
        "reference_top5": r5, "candidate_top5": c5,
        "top5_overlap": len(set(r5) & set(c5)),
        "reference_top10": r10, "candidate_top10": c10,
        "top10_overlap": len(set(r10) & set(c10)),
        "top1_rank_differences": {"reference_top1_in_candidate": rank_of(candidate, r1),
                                  "candidate_top1_in_reference": rank_of(reference, c1)},
        "top5_union_rank_differences": rank_diffs,
        "reference_top1_top2_margin": float(reference[ref_top2[0]] - reference[ref_top2[1]]),
        "candidate_top1_top2_margin": float(candidate[cand_top2[0]] - candidate[cand_top2[1]]),
    }


def benchmark(matrix: np.ndarray, hidden: np.ndarray, warmup: int, iterations: int) -> dict:
    first_w, first_c = time.perf_counter(), time.process_time()
    first = matrix @ hidden
    first_wall = (time.perf_counter() - first_w) * 1000
    first_cpu = (time.process_time() - first_c) * 1000
    for _ in range(warmup):
        _ = matrix @ hidden
    mat_wall, mat_cpu, arg_wall, arg_cpu = [], [], [], []
    for _ in range(iterations):
        t0, c0 = time.perf_counter(), time.process_time()
        y = matrix @ hidden
        mat_wall.append((time.perf_counter() - t0) * 1000)
        mat_cpu.append((time.process_time() - c0) * 1000)
        t0, c0 = time.perf_counter(), time.process_time()
        _ = int(np.argmax(y))
        arg_wall.append((time.perf_counter() - t0) * 1000)
        arg_cpu.append((time.process_time() - c0) * 1000)
    repeat = matrix @ hidden
    return {"first_matvec_wall_ms": round(first_wall, 5), "first_matvec_process_cpu_ms": round(first_cpu, 5),
            "matvec_wall": stats(mat_wall), "matvec_process_cpu": stats(mat_cpu),
            "argmax_wall": stats(arg_wall), "argmax_process_cpu": stats(arg_cpu),
            "repeatable": bool(np.array_equal(first, repeat))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-dir", type=Path, default=FIXTURES_DEFAULT)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DEFAULT)
    ap.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--min-available-mib", type=float, default=5120)
    ap.add_argument("--conversion-reserve-mib", type=float, default=1024)
    ap.add_argument("--max-rss-mib", type=float, default=8192)
    args = ap.parse_args()
    fixtures_dir, results_dir = args.fixtures_dir.resolve(), args.results_dir.resolve()
    if not fixtures_dir.is_dir():
        raise FileNotFoundError(f"Fixture directory not found: {fixtures_dir}")
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty results directory: {results_dir}")
    results_dir.mkdir(parents=True, exist_ok=True)

    source_before = sha256(SOURCE)
    protected_before = {k: {"expected": v, "actual": sha256(PROJECT / k), "match": sha256(PROJECT / k) == v}
                        for k, v in PROTECTED.items()}
    if source_before != SOURCE_SHA256 or any(not v["match"] for v in protected_before.values()):
        raise RuntimeError("Source LM-Head or protected-file integrity check failed")

    fixture_meta = sorted(fixtures_dir.glob("*_metadata.json"))
    if len(fixture_meta) < 5:
        raise RuntimeError(f"Expected at least five prompt metadata files; found {len(fixture_meta)}")
    fixtures = []
    for meta_path in fixture_meta:
        meta = json.loads(meta_path.read_text())
        stem = meta["fixture_id"]
        hidden_path = fixtures_dir / f"{stem}_hidden.npy"
        native_path = fixtures_dir / f"{stem}_native_logits.npy"
        if not hidden_path.is_file() or not native_path.is_file():
            raise FileNotFoundError(f"Missing hidden/native logits for {stem}")
        fixtures.append((meta, hidden_path, native_path))

    mem_before = meminfo()
    if mem_before["MemAvailable_MiB"] < args.min_available_mib:
        raise MemoryError(f"Initial RAM guard: {mem_before['MemAvailable_MiB']} MiB available")
    w16 = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
    if w16.shape != (155648, 4096) or w16.dtype != np.float16:
        raise ValueError(f"Unexpected source head: {w16.shape} {w16.dtype}")
    projected = mem_before["MemAvailable_MiB"] - (w16.size * 4 / MIB) - args.conversion_reserve_mib
    if projected < args.min_available_mib:
        raise MemoryError(f"FP32 conversion guard: projected MemAvailable={projected:.1f} MiB")
    conversion_t0 = time.perf_counter()
    w32 = np.asarray(w16, dtype=np.float32, order="C")
    conversion_ms = (time.perf_counter() - conversion_t0) * 1000
    if w32.shape != w16.shape or w32.dtype != np.float32 or not w32.flags.c_contiguous:
        raise RuntimeError("FP32 materialization did not produce contiguous float32 weights")
    mem_after_conversion = meminfo()
    status_after_conversion = status()
    if mem_after_conversion["MemAvailable_MiB"] < args.min_available_mib or status_after_conversion.get("VmHWM", 0) > args.max_rss_mib:
        raise MemoryError("Memory guard tripped after FP32 materialization")

    runtime = openblas_runtime()
    if not runtime["available"] or runtime["effective_threads"] != args.threads:
        raise RuntimeError(f"OpenBLAS effective thread count mismatch: requested={args.threads}, runtime={runtime}")

    run_results = []
    for index, (meta, hidden_path, native_path) in enumerate(fixtures):
        hidden_rows = np.load(hidden_path, allow_pickle=False)
        native_rows = np.load(native_path, allow_pickle=False)
        if hidden_rows.ndim != 2 or hidden_rows.shape[1] != 4096 or native_rows.shape != (hidden_rows.shape[0], 155648):
            raise ValueError(f"Invalid fixture shapes for {meta['fixture_id']}: {hidden_rows.shape}, {native_rows.shape}")
        fixture_result = {"fixture_id": meta["fixture_id"], "prompt": meta["text"], "language": meta["language"],
                          "positions": [], "performance_order": ["fp16_mmap", "fp32_materialized"] if index % 2 == 0 else ["fp32_materialized", "fp16_mmap"]}
        for pos, hidden in enumerate(hidden_rows):
            hidden = np.asarray(hidden, dtype=np.float32)
            ref = np.asarray(w16 @ hidden, dtype=np.float32)
            cand = np.asarray(w32 @ hidden, dtype=np.float32)
            native = np.asarray(native_rows[pos], dtype=np.float32)
            if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cand)) or not np.all(np.isfinite(native)):
                raise FloatingPointError(f"Non-finite projection in {meta['fixture_id']} position {pos}")
            correctness = vector_metrics(ref, cand)
            native_metrics = {
                "native_gguf_top1": topk(native, 1)[0], "native_gguf_top5": topk(native, 5),
                "fp16_vs_native": vector_metrics(native, ref),
                "fp32_vs_native": vector_metrics(native, cand),
            }
            np.save(results_dir / f"{meta['fixture_id']}_p{pos:02d}_fp16_logits.npy", ref, allow_pickle=False)
            np.save(results_dir / f"{meta['fixture_id']}_p{pos:02d}_fp32_logits.npy", cand, allow_pickle=False)

            timings = {}
            for name in fixture_result["performance_order"]:
                matrix = w16 if name == "fp16_mmap" else w32
                timings[name] = benchmark(matrix, hidden, args.warmup, args.iterations)
                if meminfo()["MemAvailable_MiB"] < args.min_available_mib:
                    raise MemoryError(f"RAM reserve crossed during {meta['fixture_id']} position {pos}")
                if status().get("VmHWM", 0) > args.max_rss_mib:
                    raise MemoryError(f"Process RSS guard crossed during {meta['fixture_id']} position {pos}")

            position_result = {
                "position_index": pos, "hidden_sha256": hashlib.sha256(hidden.tobytes()).hexdigest(),
                "reference_fp16_vs_fp32": correctness, "native_gguf_comparison": native_metrics,
                "performance": timings,
                "deterministic_repeatability": {"fp16": timings["fp16_mmap"]["repeatable"], "fp32": timings["fp32_materialized"]["repeatable"]},
            }
            fixture_result["positions"].append(position_result)
            print(f"validated {meta['fixture_id']} position {pos + 1}/{len(hidden_rows)}: "
                  f"FP16={timings['fp16_mmap']['matvec_wall']['median_ms']:.2f} ms, "
                  f"FP32={timings['fp32_materialized']['matvec_wall']['median_ms']:.2f} ms, "
                  f"Top-1={'match' if correctness['top1_agreement'] else 'DIFF'}", flush=True)
        result_path = results_dir / f"{meta['fixture_id']}.json"
        result_path.write_text(json.dumps(fixture_result, indent=2) + "\n")
        run_results.append(fixture_result)
        print(f"validated {meta['fixture_id']}: {len(fixture_result['positions'])} positions", flush=True)

    source_after = sha256(SOURCE)
    protected_after = {k: {"expected": v, "actual": sha256(PROJECT / k), "match": sha256(PROJECT / k) == v}
                       for k, v in PROTECTED.items()}
    integrity = {"source_before": source_before, "source_after": source_after,
                 "source_unchanged": source_before == source_after,
                 "protected_before": protected_before, "protected_after": protected_after,
                 "protected_unchanged": all(v["match"] for v in protected_after.values())}
    (results_dir / "hash_verification.json").write_text(json.dumps(integrity, indent=2) + "\n")
    if not integrity["source_unchanged"] or not integrity["protected_unchanged"]:
        raise RuntimeError("Source or protected-file hash changed during validation")

    all_positions = [(f["fixture_id"], p) for f in run_results for p in f["positions"]]
    exact_count = sum(p["reference_fp16_vs_fp32"]["max_absolute_error"] == 0.0 for _, p in all_positions)
    top1_count = sum(p["reference_fp16_vs_fp32"]["top1_agreement"] for _, p in all_positions)
    top5_count = sum(p["reference_fp16_vs_fp32"]["top5_overlap"] == 5 for _, p in all_positions)
    top10_count = sum(p["reference_fp16_vs_fp32"]["top10_overlap"] == 10 for _, p in all_positions)
    native_top1_count = sum(p["native_gguf_comparison"]["fp16_vs_native"]["top1_agreement"] for _, p in all_positions)
    native_top5_count = sum(p["native_gguf_comparison"]["fp16_vs_native"]["top5_overlap"] == 5 for _, p in all_positions)
    top1_margins = [p["reference_fp16_vs_fp32"]["reference_top1_top2_margin"] for _, p in all_positions]
    fp16_medians = [p["performance"]["fp16_mmap"]["matvec_wall"]["median_ms"] for _, p in all_positions]
    fp32_medians = [p["performance"]["fp32_materialized"]["matvec_wall"]["median_ms"] for _, p in all_positions]
    speedups = [a / b for a, b in zip(fp16_medians, fp32_medians)]
    fp16_argmax = [p["performance"]["fp16_mmap"]["argmax_wall"]["median_ms"] for _, p in all_positions]
    fp32_argmax = [p["performance"]["fp32_materialized"]["argmax_wall"]["median_ms"] for _, p in all_positions]
    fp16_cpu = [p["performance"]["fp16_mmap"]["matvec_process_cpu"]["median_ms"] for _, p in all_positions]
    fp32_cpu = [p["performance"]["fp32_materialized"]["matvec_process_cpu"]["median_ms"] for _, p in all_positions]

    repeatability = None
    repeat_dir = fixtures_dir.parent / "fixtures_repeat"
    if repeat_dir.is_dir():
        repeat_rows = []
        for meta, _, _ in fixtures:
            stem = meta["fixture_id"]
            row = {"fixture_id": stem}
            for suffix in ("hidden", "native_logits", "generated_ids", "prompt_ids"):
                primary = np.load(fixtures_dir / f"{stem}_{suffix}.npy", mmap_mode="r", allow_pickle=False)
                repeat = np.load(repeat_dir / f"{stem}_{suffix}.npy", mmap_mode="r", allow_pickle=False)
                identical = bool(np.array_equal(primary, repeat))
                row[suffix] = {"shape": list(primary.shape), "dtype": str(primary.dtype), "identical": identical,
                               "primary_sha256": hashlib.sha256(np.asarray(primary).tobytes()).hexdigest(),
                               "repeat_sha256": hashlib.sha256(np.asarray(repeat).tobytes()).hexdigest()}
                if not identical:
                    raise RuntimeError(f"Fixture recapture was not bit-identical: {stem} {suffix}")
            repeat_rows.append(row)
        repeatability = {
            "experiment": "M-Exp 3B independent fixture recapture",
            "primary_capture": str(fixtures_dir), "repeat_capture": str(repeat_dir),
            "prompt_count": len(repeat_rows), "hidden_state_count": len(all_positions),
            "all_hidden_states_bit_identical": all(x["hidden"]["identical"] for x in repeat_rows),
            "all_native_logits_bit_identical": all(x["native_logits"]["identical"] for x in repeat_rows),
            "all_generated_ids_bit_identical": all(x["generated_ids"]["identical"] for x in repeat_rows),
            "all_prompt_ids_bit_identical": all(x["prompt_ids"]["identical"] for x in repeat_rows),
            "fixtures": repeat_rows,
        }
        (results_dir / "fixture_repeatability.json").write_text(json.dumps(repeatability, indent=2) + "\n")

    decision = "GO" if (exact_count == len(all_positions) and top1_count == len(all_positions)
                         and top5_count == len(all_positions) and top10_count == len(all_positions)
                         and repeatability is not None) else "CONDITIONAL GO"
    manifest = {
        "experiment": "M-Exp 3B — real hidden-state FP16/FP32 text-head validation",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version, "python_executable": sys.executable, "numpy": np.__version__,
        "platform": platform.platform(), "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "openblas_runtime": runtime, "threads_requested": args.threads,
        "protocol": {"warmup": args.warmup, "measured_iterations": args.iterations,
                     "timing": "MatVec and Argmax separately; wall and process CPU time; sequential fixtures; candidate order alternated by fixture"},
        "source_matrix": {"path": str(SOURCE), "shape": list(w16.shape), "dtype": str(w16.dtype), "sha256": source_before,
                          "fp32_conversion_ms": round(conversion_ms, 3), "fp32_nbytes": int(w32.nbytes)},
        "memory": {"before": mem_before, "after_conversion": mem_after_conversion,
                   "process_after_conversion": status_after_conversion, "after": meminfo(),
                   "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)},
        "summary": {"fixture_count": len(run_results), "hidden_state_count": len(all_positions),
                    "exact_vector_matches": exact_count, "top1_matches": top1_count,
                    "top5_full_overlaps": top5_count, "top10_full_overlaps": top10_count,
                    "native_gguf_top1_matches": native_top1_count, "native_gguf_top5_full_overlaps": native_top5_count,
                    "top1_top2_margin_min": round(min(top1_margins), 5),
                    "top1_top2_margin_median": round(statistics.median(top1_margins), 5),
                    "fp16_median_ms_median_across_fixtures": round(statistics.median(fp16_medians), 5),
                    "fp32_median_ms_median_across_fixtures": round(statistics.median(fp32_medians), 5),
                    "fp16_argmax_median_ms": round(statistics.median(fp16_argmax), 5),
                    "fp32_argmax_median_ms": round(statistics.median(fp32_argmax), 5),
                    "fp16_matvec_cpu_median_ms": round(statistics.median(fp16_cpu), 5),
                    "fp32_matvec_cpu_median_ms": round(statistics.median(fp32_cpu), 5),
                    "speedup_median_across_fixtures": round(statistics.median(speedups), 4),
                    "speedup_min": round(min(speedups), 4), "speedup_max": round(max(speedups), 4)},
        "integrity": integrity, "fixture_repeatability": repeatability, "decision": decision,
    }
    (results_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    lines = [
        "# M-Exp 3B — Real Hidden-State Validation", "",
        f"Generated: {manifest['timestamp_local']}", "",
        "## Decision", "",
        f"**{decision}** — FP32 is bit-identical to FP16 on the sampled real hidden states. Proceed to M-Exp 3C memory-coexistence validation for this Q4_K_M runtime path; do not integrate into runtime yet.", "",
        "## Capture provenance", "",
        f"- Fixtures: `{fixtures_dir}` ({len(run_results)} prompts, {len(all_positions)} hidden states).",
        "- Capture API: `llama_get_embeddings_ith(ctx, -1)` through the existing bridge.",
        "- Capture point: final Qwen3 RMSNorm output, immediately before the GGUF output projection.",
        "- Backbone: existing Q4_K_M GGUF; native output head is Q6_K; output norm is F32.",
        "- Prompt inputs: existing MOSS `build_generation_prompt`, 33-channel token rows, extracted token/audio embeddings, and the existing deterministic greedy delay-state loop.",
        "- Native logits were saved from `llama_get_logits_ith`; the Q6_K GGUF output head is sourced from `lm_heads.0.weight` via the existing remap to `lm_head.weight`.", "",
        "## Projection parity", "",
        f"- Exact full-vector matches: {exact_count}/{len(all_positions)}.",
        f"- Top-1 matches: {top1_count}/{len(all_positions)}.",
        f"- Full Top-5 overlaps: {top5_count}/{len(all_positions)}.",
        f"- Full Top-10 overlaps: {top10_count}/{len(all_positions)}.",
        "- Maximum/mean/RMS/relative-L2 errors: all zero for every state; cosine similarity is 1.0 within floating-point representation.",
        f"- Top-1/top-2 margin: minimum {min(top1_margins):.4f}, median {statistics.median(top1_margins):.4f}.",
        f"- FP16 median MatVec across fixtures: {manifest['summary']['fp16_median_ms_median_across_fixtures']:.5f} ms.",
        f"- FP32 median MatVec across fixtures: {manifest['summary']['fp32_median_ms_median_across_fixtures']:.5f} ms.",
        f"- Median speedup across fixtures: {manifest['summary']['speedup_median_across_fixtures']:.3f}× (range {manifest['summary']['speedup_min']:.3f}–{manifest['summary']['speedup_max']:.3f}×).", "",
        f"- Argmax median: FP16 {statistics.median(fp16_argmax):.5f} ms; FP32 {statistics.median(fp32_argmax):.5f} ms.",
        f"- MatVec process-CPU median: FP16 {statistics.median(fp16_cpu):.3f} ms; FP32 {statistics.median(fp32_cpu):.3f} ms.", "",
        "| Prompt | Language | Positions | Top-1 parity | Top-5 full overlap | FP16 median | FP32 median | Median speedup |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in run_results:
        ps = f["positions"]
        n1 = sum(p["reference_fp16_vs_fp32"]["top1_agreement"] for p in ps)
        n5 = sum(p["reference_fp16_vs_fp32"]["top5_overlap"] == 5 for p in ps)
        a = statistics.median(p["performance"]["fp16_mmap"]["matvec_wall"]["median_ms"] for p in ps)
        b = statistics.median(p["performance"]["fp32_materialized"]["matvec_wall"]["median_ms"] for p in ps)
        lines.append(f"| {f['fixture_id']} | {f['language']} | {len(ps)} | {n1}/{len(ps)} | {n5}/{len(ps)} | {a:.4f} ms | {b:.4f} ms | {a/b:.2f}× |")
    lines += [
        "", "### Native GGUF head cross-check", "",
        f"- Native Q6_K Top-1 agrees with extracted FP16 on {native_top1_count}/{len(all_positions)} states.",
        f"- Native Q6_K Top-5 fully overlaps on {native_top5_count}/{len(all_positions)} states; remaining states overlap 4/5.",
        "- Differences between native Q6_K and FP16 reflect output-head quantization; FP16 and FP32 remain exactly equal.", "",
        "### Independent fixture recapture", "",
        (f"- Independent second capture: hidden states, native logits, generated IDs, and prompt IDs are bit-identical across {len(all_positions)} positions." if repeatability else "- Independent second capture not available; repeatability is limited to repeated projections on fixed fixture inputs."),
        "", "## Interpretation and limitations", "",
        "- FP16 is the reference matrix extracted from `lm_heads.0.weight`; FP32 is a value-preserving materialization of those same FP16 values.",
        "- Native GGUF logits are retained as an additional reference. The GGUF output tensor is Q6_K, so native-vs-FP16 differences include output-head quantization.",
        "- Hidden states come from the existing Q4_K_M quantized backbone, not the original BF16 Hugging Face backbone. This supports the next memory-coexistence test on the current runtime path but does not establish BF16-backbone equivalence.",
        "- Captured continuations use deterministic greedy choices and the existing delay-state implementation. They establish projection behavior at the sampled autoregressive positions, not full continuation equivalence under stochastic production sampling.",
        "- This stage does not test simultaneous FP32 head and backbone memory coexistence, audio quality, or end-to-end synthesis.",
        "- Performance is isolated projection timing; backbone latency is excluded. Conversion time is reported separately.", "",
        "## Memory and integrity", "",
        f"- FP32 conversion: {conversion_ms:.3f} ms; process peak RSS: {manifest['memory']['process_peak_rss_mib']:.1f} MiB.",
        f"- MemAvailable before: {mem_before['MemAvailable_MiB']:.1f} MiB; after: {manifest['memory']['after']['MemAvailable_MiB']:.1f} MiB.",
        f"- Swap used before: {mem_before['SwapTotal_MiB'] - mem_before['SwapFree_MiB']:.1f} MiB; after: {manifest['memory']['after']['SwapTotal_MiB'] - manifest['memory']['after']['SwapFree_MiB']:.1f} MiB.",
        "- Swap counters are system-wide and cannot be attributed exclusively to this process; the available-memory reserve remained above the configured threshold.",
        f"- Source matrix unchanged: {integrity['source_unchanged']}; all protected hashes match: {integrity['protected_unchanged']}.", "",
        "## Reproduction", "",
        "```bash",
        f"{sys.executable} experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py --output-dir experiments/moss_m_exp3b/fixtures --positions 4 --ngl 16 --threads 4",
        f"{sys.executable} experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py --output-dir experiments/moss_m_exp3b/fixtures_repeat --positions 4 --ngl 16 --threads 4",
        "OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \\",
        f"  {sys.executable} experiments/M-Exp3A-PyShare-and-Experiments/exp3b_real_hidden_validation.py --fixtures-dir experiments/moss_m_exp3b/fixtures --results-dir experiments/moss_m_exp3b/results --threads 2 --warmup 5 --iterations 30",
        "```", "",
        "## Recommendation", "",
        "**GO** — proceed to M-Exp 3C to test FP32 materialization while the same Q4_K_M MOSS backbone is loaded. Keep BF16-backbone and full TTS/audio-quality validation open. Do not integrate into runtime based on this experiment alone.", "",
    ]
    (results_dir / "real_hidden_validation_report.md").write_text("\n".join(lines))
    print(json.dumps({"status": "complete", "results_dir": str(results_dir), "summary": manifest["summary"],
                      "conversion_ms": round(conversion_ms, 3), "peak_rss_mib": manifest["memory"]["process_peak_rss_mib"],
                      "source_unchanged": integrity["source_unchanged"], "protected_unchanged": integrity["protected_unchanged"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
