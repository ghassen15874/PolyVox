"""Experiment E1 — Adaptive Expert Cache Sweep inside `experiments/optimization/q4_feasibility/vram_campaign/`.

Tests progressive cache configurations:
  - 310 slots (existing Q4 baseline)
  - 400 slots
  - 500 slots
  - 564 slots (adding L0..L7=8 slots on top of 500)
  - 750 slots
  - 1000 slots

Performs explicit free-VRAM pre-check before every allocation and preserves >= 450 MiB headroom.
Does NOT modify `q4_engine.py` or any production file.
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
import threading
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import torch

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.q4_engine import (
    Q4_COMB17_QUOTAS,
    Q4_EXPERT_TOTAL_BYTES,
    Exp23Q4Engine,
)
from experiments.optimization.q4_feasibility.run_q4_benchmark import (
    CODEC_PATH,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    Q4_DIR,
    read_meminfo,
    read_nvme_sectors,
    read_proc_io,
    read_vmstat,
    sha256_file,
)
from src.drama3_optimized_engine import apply_accepted_cpu_runtime

QUOTA_PRESETS: dict[str, tuple[int, ...]] = {
    "cap310": Q4_COMB17_QUOTAS,
    "cap400": tuple([0] * 8 + [5] * 8 + [10] * 8 + [16] * 8 + [19] * 8),
    "cap500": tuple([0] * 8 + [6] * 8 + [13] * 8 + [20] * 8 + [23] * 4 + [24] * 4),
    "cap564_l0": tuple([8] * 8 + [6] * 8 + [13] * 8 + [20] * 8 + [23] * 4 + [24] * 4),
    "cap750": tuple([10] * 8 + [12] * 8 + [18] * 8 + [24] * 8 + [30] * 6 + [29] * 2),
    "cap1000": tuple([16] * 8 + [18] * 8 + [24] * 8 + [32] * 8 + [35] * 8),
}

BASE_NON_CACHE_RESERVED_MIB = 1246.5  # measured: 1726.0 - 479.53
SAFE_VRAM_RESERVE_MIB = 450.0


def sample_gpu_util(stop_ev: threading.Event, samples: list[int]) -> None:
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=1.0,
            ).strip()
            samples.append(int(out.splitlines()[0]))
        except Exception:
            pass
        stop_ev.wait(0.25)


def run_single(preset: str, rep: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    quotas = QUOTA_PRESETS[preset]
    cap = sum(quotas)
    cache_mib = cap * Q4_EXPERT_TOTAL_BYTES / (1024.0 ** 2)

    torch.cuda.init()
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_mib = free_b / (1024.0 ** 2)
    est_peak_mib = BASE_NON_CACHE_RESERVED_MIB + cache_mib
    headroom_mib = free_mib - est_peak_mib
    if headroom_mib < SAFE_VRAM_RESERVE_MIB:
        raise RuntimeError(
            f"OOM risk guard rejected {preset} ({cap} slots, {cache_mib:.1f} MiB): "
            f"est_peak={est_peak_mib:.1f} MiB leaves only {headroom_mib:.1f} MiB < {SAFE_VRAM_RESERVE_MIB} MiB"
        )

    mem0 = read_meminfo()
    vm0 = read_vmstat()
    sec0 = read_nvme_sectors()
    io0 = read_proc_io()
    gpu_utils: list[int] = []
    stop_ev = threading.Event()
    sampler = threading.Thread(target=sample_gpu_util, args=(stop_ev, gpu_utils), daemon=True)
    sampler.start()

    try:
        t0 = time.perf_counter()
        engine = Exp23Q4Engine(Q4_DIR, CODEC_PATH, cache_quotas=quotas)
        init_s = time.perf_counter() - t0
        res = engine.generate(DEFAULT_PROMPT, out_wav, max_new_frames=200, seed=DEFAULT_SEED)
        wall_s = time.perf_counter() - t0
    finally:
        stop_ev.set()
        sampler.join(timeout=2.0)

    sec1 = read_nvme_sectors()
    io1 = read_proc_io()
    vm1 = read_vmstat()
    mem1 = read_meminfo()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    hits = int(res["ar_cache_hits"])
    misses = int(res["ar_cache_misses"])
    n_fr = int(res["generated_frames"])
    ar_s = float(res["ar_s"])

    rec = {
        "preset": preset,
        "rep": rep,
        "cap": cap,
        "cache_pool_mib": round(cache_mib, 2),
        "free_vram_before_mib": round(free_mib, 1),
        "est_peak_vram_mib": round(est_peak_mib, 1),
        "init_s": init_s,
        "prefill_s": float(res["prefill_s"]),
        "ar_s": ar_s,
        "dac_s": float(res["dac_s"]),
        "e2e_s": float(res["total_generate_e2e_s"]),
        "wall_s": wall_s,
        "per_frame_ms": (ar_s * 1000.0 / n_fr) if n_fr else 0.0,
        "generated_frames": n_fr,
        "natural_eos": bool(res["natural_eos"]),
        "peak_ar_alloc_mib": float(res["peak_ar_alloc_mib"]),
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "max_rss_mib": rss_mib,
        "cache_hits": hits,
        "cache_misses": misses,
        "cache_hit_rate": hits / max(1, hits + misses),
        "h2d_mb": float(res["ar_h2d_bytes"]) / 1e6,
        "nvme_disk_mb": (sec1 - sec0) * 512 / 1e6,
        "proc_io_read_mb": (io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 1e6,
        "io_wait_s": float(res["ar_io_wait_s"]),
        "compute_s": float(res["ar_compute_s"]),
        "audio_dec_s": float(res["ar_audio_dec_s"]),
        "gpu_util_mean_pct": round(statistics.mean(gpu_utils), 1) if gpu_utils else 0.0,
        "gpu_util_max_pct": max(gpu_utils) if gpu_utils else 0,
        "swap_delta_mib": round(mem1["SwapUsed"] - mem0["SwapUsed"], 2),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "wav_sha256": sha256_file(out_wav),
    }
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{preset}#r{rep}] cap={cap:4d} ({cache_mib:6.1f}MiB) | "
        f"e2e={rec['e2e_s']:.4f}s prefill={rec['prefill_s']:.3f}s ar={ar_s:.3f}s ({rec['per_frame_ms']:.1f}ms/fr) | "
        f"hit={rec['cache_hit_rate']*100:.1f}% h2d={rec['h2d_mb']:.0f}MB disk={rec['nvme_disk_mb']:.0f}MB "
        f"vram_res={rec['peak_ar_reserved_mib']:.0f}MiB gpu_util={rec['gpu_util_mean_pct']:.0f}% pswp={rec['pswpout_delta']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--preset", default="cap310")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()

    if args.single:
        run_single(args.preset, args.rep, Path(args.out_json), Path(args.out_wav))
        return

    out_dir = _THIS_DIR / "e1_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1 warmup on cap310 to stabilize page cache, then 2 reps per preset cleanly interleaved
    presets = ["cap310", "cap400", "cap500", "cap564_l0", "cap750", "cap1000"]
    all_runs: list[dict] = []

    # Check free VRAM upfront
    torch.cuda.init()
    free_mib = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
    print(f"E1 Preflight CUDA free={free_mib:.1f} MiB", flush=True)

    # Warmup (discarded from comparison)
    w_json = out_dir / "warmup.json"
    w_wav = out_dir / "warmup.wav"
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--single", "--preset", "cap310", "--rep", "0", "--out-json", str(w_json), "--out-wav", str(w_wav)],
        cwd=str(REPO_ROOT), check=True,
    )

    # Run round 1 forward, round 2 reverse to balance order/page-cache drift
    for rep, order in [(1, presets), (2, list(reversed(presets)))]:
        for preset in order:
            oj = out_dir / f"{preset}_r{rep}.json"
            ow = out_dir / f"{preset}_r{rep}.wav"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", "--preset", preset, "--rep", str(rep), "--out-json", str(oj), "--out-wav", str(ow)],
                cwd=str(REPO_ROOT), check=True,
            )
            all_runs.append(json.loads(oj.read_text()))

    summary = {}
    for p in presets:
        rs = [r for r in all_runs if r["preset"] == p]
        summary[p] = {
            "cap": rs[0]["cap"],
            "cache_pool_mib": rs[0]["cache_pool_mib"],
            "mean_e2e_s": round(statistics.mean(r["e2e_s"] for r in rs), 4),
            "mean_ar_s": round(statistics.mean(r["ar_s"] for r in rs), 4),
            "mean_prefill_s": round(statistics.mean(r["prefill_s"] for r in rs), 4),
            "mean_per_frame_ms": round(statistics.mean(r["per_frame_ms"] for r in rs), 2),
            "hit_rate_pct": round(rs[0]["cache_hit_rate"] * 100, 2),
            "h2d_mb": round(rs[0]["h2d_mb"], 1),
            "mean_nvme_disk_mb": round(statistics.mean(r["nvme_disk_mb"] for r in rs), 1),
            "peak_ar_reserved_mib": rs[0]["peak_ar_reserved_mib"],
            "mean_gpu_util_pct": round(statistics.mean(r["gpu_util_mean_pct"] for r in rs), 1),
            "wav_sha256": rs[0]["wav_sha256"],
        }

    (_THIS_DIR / "e1_results.json").write_text(json.dumps({"runs": all_runs, "summary": summary}, indent=2))
    print("\n=== E1 SUMMARY ===", flush=True)
    for p in presets:
        s = summary[p]
        print(
            f"{p:10s} cap={s['cap']:4d} ({s['cache_pool_mib']:6.1f}MiB) | "
            f"mean_e2e={s['mean_e2e_s']:.4f}s mean_ar={s['mean_ar_s']:.4f}s ({s['mean_per_frame_ms']:.1f}ms/fr) | "
            f"hit={s['hit_rate_pct']:.2f}% h2d={s['h2d_mb']:.1f}MB disk={s['mean_nvme_disk_mb']:.1f}MB "
            f"vram={s['peak_ar_reserved_mib']:.0f}MiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
