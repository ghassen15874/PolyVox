"""Experiment 21A Phase 3/4 Benchmark Runner.

Runs clean uninstrumented paired E2E benchmarks in fresh isolated subprocesses:
  Balanced interleaved sequence per candidate:
    `S4_A -> Cand -> Cand -> S4_A -> Cand -> S4_A` (3 balanced pairs = 6 runs).
Plus a separate instrumented audit comparison (`160`, `200`, `216`) for exact
`prefill_bb_s`, `ar_io_wait`, and `h2d_dma_ms` breakdown (kept strictly apart
from clean uninstrumented timings).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

EXP21A_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21A_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = EXP21A_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_PROD_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
HARD_VRAM_GUARD_MIB = 3788.8

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp21a.exp21a_cache_cap_engine import Exp21ACacheCapEngine  # noqa: E402
from experiments.optimization.async_io.direct_pread_async_engine import read_nvme_sectors  # noqa: E402
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Cached", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgscan_kswapd"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def read_nvme_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "sectors_read": int(parts[5]),
                "rd_ticks_ms": int(parts[6]),
                "io_ticks_ms": int(parts[12]),
            }
    return {}


def run_single(cap: int, kind: str, tag: str, out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()
    ds0 = read_nvme_diskstats()

    t_init0 = time.perf_counter()
    if kind == "clean":
        if cap == 160:
            engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
        else:
            engine = Exp21ACacheCapEngine(MODEL_DIR, cache_cap=cap, audit_events=False, audit_invariants=False)
    else:
        base_cls = PromotedDrama3Engine if cap == 160 else Exp21ACacheCapEngine

        class AuditSub(base_cls):
            def __init__(self, mdir):
                if cap == 160:
                    super().__init__(mdir, audit_events=True, audit_invariants=True)
                else:
                    super().__init__(mdir, cache_cap=cap, audit_events=True, audit_invariants=True)
                self.pf_bb_s = 0.0
                self.pf_tower_s = 0.0
                self.pf_bb_io_wait_s = 0.0

            @torch.no_grad()
            def forward_backbone(self, frames, positions, state, pos_int=None):
                if frames.shape[0] > 1:
                    t0 = time.perf_counter()
                    out = super().forward_backbone(frames, positions, state, pos_int=pos_int)
                    torch.cuda.synchronize(self.device)
                    self.pf_bb_s = time.perf_counter() - t0
                    self.pf_bb_io_wait_s = float(self.expert_io_wait_s)
                    return out
                return super().forward_backbone(frames, positions, state, pos_int=pos_int)

            @torch.no_grad()
            def prefill_tower(self, h, pos, inf, nf, st):
                t0 = time.perf_counter()
                out = super().prefill_tower(h, pos, inf, nf, st)
                self.pf_tower_s = time.perf_counter() - t0
                return out

        engine = AuditSub(MODEL_DIR)
    init_s = time.perf_counter() - t_init0

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    mem1 = read_meminfo()
    vm1 = read_vmstat()
    ds1 = read_nvme_diskstats()
    wav_sha = sha256_file(out_wav)
    torch.save(res["frames"].cpu(), frames_pt)

    assert int(res["frames"].shape[0]) == 29 and int(res["frames"].numel()) == 319
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert int(engine.vram_cache.step_counter) == 12011
    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    assert HARD_VRAM_GUARD_MIB - peak_res >= 64.0

    extra_audit = {}
    if kind == "audit":
        ar_dma = [float(e0.elapsed_time(e1)) for e0, e1 in engine.copy_dma_events]
        extra_audit = {
            "prefill_bb_s": round(engine.pf_bb_s, 4),
            "prefill_tower_s": round(engine.pf_tower_s, 4),
            "prefill_io_wait_s": round(engine.pf_bb_io_wait_s, 4),
            "ar_h2d_dma_sum_ms": round(sum(ar_dma), 3),
            "ar_h2d_dma_count": len(ar_dma),
        }

    phys_bytes = (ds1["sectors_read"] - ds0["sectors_read"]) * 512
    io_ms = ds1["io_ticks_ms"] - ds0["io_ticks_ms"]
    payload = {
        "kind": kind,
        "cap": cap,
        "tag": tag,
        "parity": {"tokens": 319, "frames": 29, "eos": True, "wav_sha256": wav_sha},
        "timings": {
            "init_s": round(init_s, 4),
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "ar_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            "ar_top_idx_sync_s": round(float(engine.top_idx_sync_s), 4),
            "ar_audio_decoder_s": round(float(engine.audio_decoder_s), 4),
            **extra_audit,
        },
        "ar_cache": {
            "step_counter": int(engine.vram_cache.step_counter),
            "hits": int(engine.vram_cache.hits),
            "misses": int(engine.vram_cache.misses),
            "hit_ratio_pct": round(100.0 * engine.vram_cache.hits / 9280.0, 2),
            "admissions": int(engine.vram_cache.admissions),
            "evictions": int(engine.vram_cache.evictions),
            "admission_rejections": int(engine.vram_cache.admission_rejections),
            "bytes_h2d_gb": round(engine.bytes_h2d / 1e9, 4),
            "bytes_ssd_logical_gb": round(engine.bytes_ssd_logical / 1e9, 4),
        },
        "nvme_phys": {
            "phys_read_gb": round(phys_bytes / 1e9, 4),
            "phys_read_mib": round(phys_bytes / (1024.0 ** 2), 2),
            "io_ticks_ms": io_ms,
            "bw_gbps": round((phys_bytes / 1e9) / (io_ms / 1000.0), 4) if io_ms > 0 else 0.0,
        },
        "memory": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - peak_res, 2),
            "rss_mib": round(psutil.Process().memory_info().rss / (1024.0 ** 2), 2),
            "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
            "mem_before": mem0,
            "mem_after": mem1,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))


def summarize_pairs(runs_list: list[tuple[int, dict]], cand_cap: int) -> dict:
    # runs_list is ordered [S4_A_1, Cand_1, Cand_2, S4_A_2, Cand_3, S4_A_3] -> 3 pairs
    s4a_runs = [r for c, r in runs_list if c == 160]
    cand_runs = [r for c, r in runs_list if c == cand_cap]
    pairs = []
    for i in range(min(len(s4a_runs), len(cand_runs))):
        a = s4a_runs[i]
        b = cand_runs[i]
        pairs.append({
            "pair": i + 1,
            "s4a_e2e_s": a["timings"]["e2e_s"],
            "cand_e2e_s": b["timings"]["e2e_s"],
            "e2e_gain_s": round(a["timings"]["e2e_s"] - b["timings"]["e2e_s"], 4),
            "s4a_ar_s": a["timings"]["ar_s"],
            "cand_ar_s": b["timings"]["ar_s"],
            "ar_gain_s": round(a["timings"]["ar_s"] - b["timings"]["ar_s"], 4),
            "s4a_prefill_s": a["timings"]["prefill_total_s"],
            "cand_prefill_s": b["timings"]["prefill_total_s"],
            "s4a_pswpout": a["memory"]["vmstat_deltas"]["pswpout"],
            "cand_pswpout": b["memory"]["vmstat_deltas"]["pswpout"],
        })

    def med(rows, k):
        return round(statistics.median(r["timings"][k] for r in rows), 4)

    def mean(rows, k):
        return round(statistics.mean(r["timings"][k] for r in rows), 4)

    # Also summarize strictly swap-free (pswpout == 0) pairs if any swap occurred
    clean_pairs = [p for p in pairs if p["s4a_pswpout"] == 0 and p["cand_pswpout"] == 0]
    return {
        "candidate_cap": cand_cap,
        "pairs": pairs,
        "s4a_e2e_median_s": med(s4a_runs, "e2e_s"),
        "cand_e2e_median_s": med(cand_runs, "e2e_s"),
        "paired_e2e_median_gain_s": round(med(s4a_runs, "e2e_s") - med(cand_runs, "e2e_s"), 4),
        "paired_e2e_mean_gain_s": round(mean(s4a_runs, "e2e_s") - mean(cand_runs, "e2e_s"), 4),
        "s4a_ar_median_s": med(s4a_runs, "ar_s"),
        "cand_ar_median_s": med(cand_runs, "ar_s"),
        "ar_median_gain_s": round(med(s4a_runs, "ar_s") - med(cand_runs, "ar_s"), 4),
        "s4a_prefill_median_s": med(s4a_runs, "prefill_total_s"),
        "cand_prefill_median_s": med(cand_runs, "prefill_total_s"),
        "s4a_dac_median_s": med(s4a_runs, "dac_plus_tail_s"),
        "cand_dac_median_s": med(cand_runs, "dac_plus_tail_s"),
        "swap_free_pair_count": len(clean_pairs),
        "swap_free_e2e_median_gain_s": round(statistics.median(p["e2e_gain_s"] for p in clean_pairs), 4) if clean_pairs else None,
        "swap_free_ar_median_gain_s": round(statistics.median(p["ar_gain_s"] for p in clean_pairs), 4) if clean_pairs else None,
    }


def run_suite(which: str) -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    res_path = EXP21A_DIR / "experiment21a_results.json"
    all_data = json.loads(res_path.read_text()) if res_path.exists() else {"prod_sha256": EXPECTED_PROD_SHA256, "runs": {}}

    jobs: list[tuple[int, str, str]] = []
    if which in ("200", "all"):
        # S4_A -> C200 -> C200 -> S4_A -> C200 -> S4_A
        jobs += [
            (160, "clean", "c200_p1_s4a"),
            (200, "clean", "c200_p1_cand"),
            (200, "clean", "c200_p2_cand"),
            (160, "clean", "c200_p2_s4a"),
            (200, "clean", "c200_p3_cand"),
            (160, "clean", "c200_p3_s4a"),
        ]
    if which in ("216", "all"):
        # S4_A -> C216 -> C216 -> S4_A -> C216 -> S4_A
        jobs += [
            (160, "clean", "c216_p1_s4a"),
            (216, "clean", "c216_p1_cand"),
            (216, "clean", "c216_p2_cand"),
            (160, "clean", "c216_p2_s4a"),
            (216, "clean", "c216_p3_cand"),
            (160, "clean", "c216_p3_s4a"),
        ]
    if which in ("audit", "all"):
        jobs += [
            (160, "audit", "audit_cap160"),
            (200, "audit", "audit_cap200"),
            (216, "audit", "audit_cap216"),
        ]

    for cap, kind, tag in jobs:
        jp = RUNS_DIR / f"{tag}.json"
        wp = RUNS_DIR / f"{tag}.wav"
        fp = RUNS_DIR / f"{tag}_frames.pt"
        print(f"[Exp21A Bench] Running {kind} cap={cap} ({tag}) ...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, __file__, "--worker", "--cap", str(cap), "--kind", kind, "--tag", tag, "--out-json", str(jp), "--out-wav", str(wp), "--frames-pt", str(fp)],
            check=True,
        )
        print(f"[Exp21A Bench] Finished {tag} in {time.perf_counter() - t0:.2f}s", flush=True)
        all_data["runs"][tag] = json.loads(jp.read_text())

    # Recompute summaries for whichever candidate batches exist
    runs_dict = all_data["runs"]
    if all(f"c200_p{i}_{w}" in runs_dict for i in (1, 2, 3) for w in ("s4a", "cand")):
        seq200 = [
            (160, runs_dict["c200_p1_s4a"]),
            (200, runs_dict["c200_p1_cand"]),
            (200, runs_dict["c200_p2_cand"]),
            (160, runs_dict["c200_p2_s4a"]),
            (200, runs_dict["c200_p3_cand"]),
            (160, runs_dict["c200_p3_s4a"]),
        ]
        all_data["summary_cap200"] = summarize_pairs(seq200, 200)
    if all(f"c216_p{i}_{w}" in runs_dict for i in (1, 2, 3) for w in ("s4a", "cand")):
        seq216 = [
            (160, runs_dict["c216_p1_s4a"]),
            (216, runs_dict["c216_p1_cand"]),
            (216, runs_dict["c216_p2_cand"]),
            (160, runs_dict["c216_p2_s4a"]),
            (216, runs_dict["c216_p3_cand"]),
            (160, runs_dict["c216_p3_s4a"]),
        ]
        all_data["summary_cap216"] = summarize_pairs(seq216, 216)
    if (RUNS_DIR / "phase2_gates_summary.json").exists():
        all_data["phase2_gates"] = json.loads((RUNS_DIR / "phase2_gates_summary.json").read_text())

    res_path.write_text(json.dumps(all_data, indent=2))
    print(f"[Exp21A Bench] Saved {res_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--which", choices=["200", "216", "audit", "all"], default="all")
    p.add_argument("--cap", type=int)
    p.add_argument("--kind", choices=["clean", "audit"])
    p.add_argument("--tag", default="run")
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-wav", type=Path)
    p.add_argument("--frames-pt", type=Path)
    args = p.parse_args()
    if not args.worker:
        run_suite(args.which)
    else:
        run_single(args.cap, args.kind, args.tag, args.out_json, args.out_wav, args.frames_pt)


if __name__ == "__main__":
    main()
