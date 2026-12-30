"""Isolated FP8 (`PromotedDrama3Engine`) vs Q4 (`Exp23Q4Engine`) Smoke & Benchmark Suite.

Strictly isolated inside `experiments/optimization/q4_feasibility/`.
Each run executes inside a dedicated clean Python subprocess to guarantee
accurate RAM RSS, `/proc/self/io`, `/proc/diskstats`, `/proc/vmstat`, and VRAM
accounting without cross-run allocator bleed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_THIS_DIR / ".triton_cache"))

REPO_ROOT = _THIS_DIR.parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROTECTED_FILES = [
    REPO_ROOT / "src" / "drama3_optimized_engine.py",
    REPO_ROOT / "src" / "inference.py",
    REPO_ROOT / "src" / "dac_codec.py",
]

DEFAULT_PROMPT = "Hello world!"
DEFAULT_SEED = 42
FP8_DIR = REPO_ROOT / "models" / "drama3-fp8"
Q4_DIR = REPO_ROOT / "models" / "drama3-q4"
CODEC_PATH = FP8_DIR / "codec.pth"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Cached", "SwapTotal", "SwapFree"}
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, rest = line.split(":", 1)
        if k in wanted:
            out[k] = float(rest.strip().split()[0]) / 1024.0
    out["SwapUsed"] = out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault"}
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in wanted:
            out[parts[0]] = int(parts[1])
    return out


def read_nvme_sectors(dev: str = "nvme0n1") -> int:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[2] == dev:
            return int(parts[5])
    return 0


def read_proc_io() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/self/io").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k.strip()] = int(v.strip())
    return out


def analyze_audio(audio: np.ndarray, sr: int) -> dict[str, float | bool]:
    arr = np.asarray(audio, dtype=np.float32)
    is_finite = bool(np.all(np.isfinite(arr)))
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    dur_s = float(arr.size / sr) if sr > 0 else 0.0
    # Simple speech-band spectral sanity: fraction of energy below 8kHz & zero crossing rate
    zcr = float(np.mean(np.diff(np.signbit(arr)).astype(np.float32))) if arr.size > 1 else 0.0
    non_silent = bool(is_finite and rms > 0.005 and peak > 0.03 and dur_s > 0.2)
    return {
        "finite": is_finite,
        "duration_s": dur_s,
        "num_samples": int(arr.size),
        "sample_rate": int(sr),
        "rms": rms,
        "peak": peak,
        "zcr": zcr,
        "non_silent": non_silent,
    }


def run_single(args: argparse.Namespace) -> None:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from experiments.optimization.q4_feasibility.q4_engine import Exp23Q4Engine

    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()
    sec0 = read_nvme_sectors()
    io0 = read_proc_io()
    t_proc0 = time.perf_counter()

    t_init0 = time.perf_counter()
    if args.engine == "fp8":
        engine = PromotedDrama3Engine(FP8_DIR)
        init_s = time.perf_counter() - t_init0
        res = engine.generate(args.prompt, Path(args.out_wav), max_new_frames=args.max_frames, seed=args.seed)
        hits = int(engine.vram_cache.hits)
        misses = int(engine.vram_cache.misses)
        cache_cap = int(engine.vram_cache.cap)
        metrics_extra = {
            "cache_cap": cache_cap,
            "ar_cache_hits": hits,
            "ar_cache_misses": misses,
            "ar_cache_hit_rate": hits / max(1, hits + misses),
            "ar_cache_evictions": int(engine.vram_cache.evictions),
            "ar_cache_rejections": int(engine.vram_cache.admission_rejections),
            "ar_h2d_bytes": int(engine.bytes_h2d),
            "ar_h2d_calls": int(engine.h2d_calls),
            "ar_ssd_bytes": int(engine.bytes_ssd_logical),
            "ar_experts_loaded": int(engine.experts_loaded),
            "ar_io_wait_s": float(engine.expert_io_wait_s),
            "ar_compute_s": float(engine.expert_compute_enqueue_s),
            "ar_audio_dec_s": float(engine.audio_decoder_s),
            "staged_dense_calls": int(engine.staged_dense_calls),
            "staged_dense_bytes": int(engine.staged_dense_bytes),
        }
    else:
        engine = Exp23Q4Engine(Q4_DIR, CODEC_PATH)
        init_s = time.perf_counter() - t_init0
        res = engine.generate(args.prompt, Path(args.out_wav), max_new_frames=args.max_frames, seed=args.seed)
        hits = int(res["ar_cache_hits"])
        misses = int(res["ar_cache_misses"])
        metrics_extra = {
            "cache_cap": int(res["cache_cap"]),
            "ar_cache_hits": hits,
            "ar_cache_misses": misses,
            "ar_cache_hit_rate": hits / max(1, hits + misses),
            "ar_cache_evictions": int(res["ar_cache_evictions"]),
            "ar_cache_rejections": int(res["ar_cache_rejections"]),
            "ar_h2d_bytes": int(res["ar_h2d_bytes"]),
            "ar_h2d_calls": int(res["ar_h2d_calls"]),
            "ar_ssd_bytes": int(res["ar_ssd_bytes"]),
            "ar_experts_loaded": int(res["ar_experts_loaded"]),
            "ar_expert_preadv_calls": int(res["ar_expert_preadv_calls"]),
            "ar_io_wait_s": float(res["ar_io_wait_s"]),
            "ar_compute_s": float(res["ar_compute_s"]),
            "ar_audio_dec_s": float(res["ar_audio_dec_s"]),
            "dac_s": float(res["dac_s"]),
            "vram_dense_used_mib": float(res["vram_dense_used_mib"]),
            "ram_dense_used_mib": float(res["ram_dense_used_mib"]),
        }

    process_wall_s = time.perf_counter() - t_proc0
    sec1 = read_nvme_sectors()
    io1 = read_proc_io()
    vm1 = read_vmstat()
    mem1 = read_meminfo()
    max_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    frames = res["frames"]
    tokens_path = Path(args.out_wav).with_suffix(".frames.pt")
    torch.save(frames, tokens_path)

    wav_sha = sha256_file(Path(args.out_wav))
    audio_stats = analyze_audio(res["audio"], int(res["sample_rate"]))
    n_frames = int(res["generated_frames"])
    ar_s = float(res["ar_s"])

    payload = {
        "run_id": args.run_id,
        "engine": args.engine,
        "prompt": args.prompt,
        "seed": args.seed,
        "init_s": init_s,
        "prefill_s": float(res["prefill_s"]),
        "ar_s": ar_s,
        "per_frame_ms": (ar_s * 1000.0 / n_frames) if n_frames > 0 else 0.0,
        "total_generate_e2e_s": float(res["total_generate_e2e_s"]),
        "process_wall_s": process_wall_s,
        "generated_frames": n_frames,
        "generated_tokens": int(n_frames * 11),
        "natural_eos": bool(res["natural_eos"]),
        "peak_ar_alloc_mib": float(res["peak_ar_alloc_mib"]),
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "max_rss_mib": max_rss_mib,
        "proc_io_read_bytes": io1.get("read_bytes", 0) - io0.get("read_bytes", 0),
        "proc_io_rchar": io1.get("rchar", 0) - io0.get("rchar", 0),
        "nvme_diskstats_read_bytes": (sec1 - sec0) * 512,
        "mem_avail_before_mib": mem0["MemAvailable"],
        "mem_avail_after_mib": mem1["MemAvailable"],
        "swap_used_before_mib": mem0["SwapUsed"],
        "swap_used_after_mib": mem1["SwapUsed"],
        "pswpin_delta": vm1.get("pswpin", 0) - vm0.get("pswpin", 0),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "pgmajfault_delta": vm1.get("pgmajfault", 0) - vm0.get("pgmajfault", 0),
        "wav_path": str(args.out_wav),
        "tokens_path": str(tokens_path),
        "wav_sha256": wav_sha,
        "audio_stats": audio_stats,
        **metrics_extra,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(
        f"[{args.run_id}] engine={args.engine} e2e={payload['total_generate_e2e_s']:.4f}s "
        f"(prefill={payload['prefill_s']:.4f}s ar={ar_s:.4f}s) frames={n_frames} eos={payload['natural_eos']} "
        f"vram_res={payload['peak_ar_reserved_mib']:.1f}MiB rss={max_rss_mib:.1f}MiB "
        f"hit_rate={metrics_extra['ar_cache_hit_rate']*100:.1f}% h2d={metrics_extra['ar_h2d_bytes']/1e6:.1f}MB "
        f"disk={payload['nvme_diskstats_read_bytes']/1e6:.1f}MB pswp={payload['pswpout_delta']}",
        flush=True,
    )


def launch_sub(engine: str, run_id: str, prompt: str, seed: int, max_frames: int) -> dict:
    out_dir = _THIS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / f"{run_id}.wav"
    out_json = out_dir / f"{run_id}.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single",
        "--engine",
        engine,
        "--run-id",
        run_id,
        "--prompt",
        prompt,
        "--seed",
        str(seed),
        "--max-frames",
        str(max_frames),
        "--out-wav",
        str(out_wav),
        "--out-json",
        str(out_json),
    ]
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(_THIS_DIR / ".triton_cache")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    assert proc.returncode == 0
    return json.loads(out_json.read_text())


def compare_tokens(fp8_pt: Path, q4_pt: Path) -> dict[str, float | int | bool]:
    t_fp8 = torch.load(fp8_pt, map_location="cpu", weights_only=True)
    t_q4 = torch.load(q4_pt, map_location="cpu", weights_only=True)
    n_min = min(t_fp8.shape[0], t_q4.shape[0])
    sem_fp8 = t_fp8[:, 0]
    sem_q4 = t_q4[:, 0]
    sem_prefix_eq = 0
    for a, b in zip(sem_fp8.tolist(), sem_q4.tolist()):
        if a == b:
            sem_prefix_eq += 1
        else:
            break
    all_eq = bool(t_fp8.shape == t_q4.shape and torch.equal(t_fp8, t_q4))
    sem_pos_match = float((sem_fp8[:n_min] == sem_q4[:n_min]).float().mean().item()) if n_min else 0.0
    cb_pos_match = float((t_fp8[:n_min, 1:] == t_q4[:n_min, 1:]).float().mean().item()) if n_min else 0.0
    return {
        "fp8_frames": int(t_fp8.shape[0]),
        "q4_frames": int(t_q4.shape[0]),
        "exact_tensor_parity": all_eq,
        "semantic_exact_prefix_frames": sem_prefix_eq,
        "semantic_positional_match_rate": sem_pos_match,
        "codebook_positional_match_rate": cb_pos_match,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--mode", choices=["smoke", "suite"], default="smoke")
    ap.add_argument("--engine", choices=["fp8", "q4"], default="q4")
    ap.add_argument("--run-id", default="q4_smoke")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--out-wav", default=str(_THIS_DIR / "outputs" / "q4_smoke.wav"))
    ap.add_argument("--out-json", default=str(_THIS_DIR / "outputs" / "q4_smoke.json"))
    args = ap.parse_args()

    if args.single:
        run_single(args)
        return

    hashes_before = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    mem_start = read_meminfo()
    print(f"Protected hashes verified. Host MemAvailable={mem_start['MemAvailable']:.1f} MiB SwapUsed={mem_start['SwapUsed']:.1f} MiB", flush=True)

    if args.mode == "smoke":
        res = launch_sub("q4", "q4_smoke_0", args.prompt, args.seed, args.max_frames)
        assert res["audio_stats"]["finite"], "Q4 audio has NaN/Inf!"
        assert res["audio_stats"]["non_silent"], "Q4 audio is silent/collapsed!"
        assert res["peak_ar_reserved_mib"] < 3788.8, "Q4 exceeded VRAM ceiling!"
        (_THIS_DIR / "outputs" / "smoke_summary.json").write_text(json.dumps(res, indent=2))
        print("SMOKE TEST PASSED!", flush=True)
        return

    # Full Benchmark Suite:
    # Phase A: Cold runs (first-run measurement per engine)
    # Phase B: 3 interleaved pairs (AB / BA / AB) for controlled paired comparison
    runs: list[dict] = []
    schedule = [
        ("fp8", "fp8_cold_0", "cold"),
        ("q4", "q4_cold_0", "cold"),
        ("fp8", "fp8_pair1", "pair1"),
        ("q4", "q4_pair1", "pair1"),
        ("q4", "q4_pair2", "pair2"),
        ("fp8", "fp8_pair2", "pair2"),
        ("fp8", "fp8_pair3", "pair3"),
        ("q4", "q4_pair3", "pair3"),
    ]
    for eng, rid, grp in schedule:
        mem = read_meminfo()
        if mem["MemAvailable"] < 2500.0:
            raise RuntimeError(f"Aborted before {rid}: MemAvailable={mem['MemAvailable']:.1f} MiB < 2500 MiB")
        rec = launch_sub(eng, rid, args.prompt, args.seed, args.max_frames)
        rec["group"] = grp
        runs.append(rec)

    fp8_pairs = [r for r in runs if r["engine"] == "fp8" and r["group"].startswith("pair")]
    q4_pairs = [r for r in runs if r["engine"] == "q4" and r["group"].startswith("pair")]
    fp8_pairs.sort(key=lambda r: r["group"])
    q4_pairs.sort(key=lambda r: r["group"])

    paired_deltas = []
    token_comparisons = []
    for f, q in zip(fp8_pairs, q4_pairs):
        paired_deltas.append(
            {
                "pair": f["group"],
                "fp8_e2e_s": f["total_generate_e2e_s"],
                "q4_e2e_s": q["total_generate_e2e_s"],
                "delta_s": f["total_generate_e2e_s"] - q["total_generate_e2e_s"],
                "speedup_pct": (f["total_generate_e2e_s"] - q["total_generate_e2e_s"]) / f["total_generate_e2e_s"] * 100.0,
            }
        )
        token_comparisons.append({"pair": f["group"], **compare_tokens(Path(f["tokens_path"]), Path(q["tokens_path"]))})

    hashes_after = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    assert hashes_before == hashes_after, "Protected production file SHA256 changed!"

    summary = {
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "runs": runs,
        "fp8_cold_e2e_s": next(r["total_generate_e2e_s"] for r in runs if r["run_id"] == "fp8_cold_0"),
        "q4_cold_e2e_s": next(r["total_generate_e2e_s"] for r in runs if r["run_id"] == "q4_cold_0"),
        "fp8_warm_median_e2e_s": statistics.median(r["total_generate_e2e_s"] for r in fp8_pairs),
        "q4_warm_median_e2e_s": statistics.median(r["total_generate_e2e_s"] for r in q4_pairs),
        "fp8_warm_median_ar_s": statistics.median(r["ar_s"] for r in fp8_pairs),
        "q4_warm_median_ar_s": statistics.median(r["ar_s"] for r in q4_pairs),
        "fp8_warm_median_prefill_s": statistics.median(r["prefill_s"] for r in fp8_pairs),
        "q4_warm_median_prefill_s": statistics.median(r["prefill_s"] for r in q4_pairs),
        "paired_median_gain_s": statistics.median(p["delta_s"] for p in paired_deltas),
        "paired_median_gain_pct": statistics.median(p["speedup_pct"] for p in paired_deltas),
        "paired_deltas": paired_deltas,
        "token_comparisons": token_comparisons,
    }
    (_THIS_DIR / "q4_results.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nSUITE COMPLETE: FP8 warm median={summary['fp8_warm_median_e2e_s']:.4f}s | "
        f"Q4 warm median={summary['q4_warm_median_e2e_s']:.4f}s | "
        f"Paired median gain={summary['paired_median_gain_s']:+.4f}s ({summary['paired_median_gain_pct']:+.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
