"""Experiment 19 Benchmark & Final Correctness/Component Audit Runner.

Executes in isolated subprocesses:
  1. Smoke test (`Exp19PrefillNonblockingEngine`, also warms page cache identically).
  2. Three clean, balanced, interleaved `S4_A` vs `Exp19` pairs (`P1: S4_A->Exp19`,
     `P2: Exp19->S4_A`, `P3: S4_A->Exp19`) using untouched `PromotedDrama3Engine`
     vs untouched `Exp19PrefillNonblockingEngine` (zero runtime hooks or polling).
  3. One final instrumented audit pair (`audit_s4a` vs `audit_exp19`) recording
     `prefill_bb_s`, `prefill_tower_s`, per-layer indexing/sync time, Prefill H2D
     DMA & overlap %, worker thread timing (`_exp6_thread_records`), CPU/GPU util,
     memory/swap counters, and `audit_invariants=True`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import numpy as np
import psutil
import torch

EXP19_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP19_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = EXP19_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_PROD_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp19.exp19_prefill_nonblocking_engine import Exp19PrefillNonblockingEngine  # noqa: E402
from experiments.optimization.async_io.direct_pread_async_engine import (  # noqa: E402
    EXPERT_TOTAL_BYTES,
    read_nvme_sectors,
)
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_meminfo() -> dict[str, float]:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("MemAvailable", "Cached", "SwapTotal", "SwapFree"):
            d[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    d["SwapUsed"] = round(max(0.0, d["SwapTotal"] - d["SwapFree"]), 2)
    return d


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def probe_gpu() -> dict:
    q = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.gr",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gu, mu, vu, pw, tc, cg = [float(x.strip()) for x in q.split(",")]
    return {"gpu_util": gu, "mem_util": mu, "vram_used_mib": vu, "power_w": pw, "temp_c": tc, "sm_mhz": cg}


def verify_parity(res: dict, wav_path: Path, engine: PromotedDrama3Engine) -> dict:
    wav_sha = sha256_file(wav_path)
    frames = res["frames"]
    codes = frames[:, 1:]
    ok = (
        int(frames.shape[0]) == 29
        and int(frames.numel()) == 319
        and bool(res["natural_eos"])
        and wav_sha == EXPECTED_WAV_SHA256
        and bool(np.isfinite(res["audio"]).all())
        and int(codes.min()) >= 0
        and int(codes.max()) <= 4048
        and int(engine.vram_cache.step_counter) == 12011
        and int(engine.vram_cache.hits) == 1742
        and int(engine.vram_cache.misses) == 7538
    )
    if not ok:
        raise RuntimeError(f"Parity check failed: frames={frames.shape}, eos={res['natural_eos']}, sha={wav_sha}")
    return {
        "parity_ok": True,
        "frames": int(frames.shape[0]),
        "tokens": int(frames.numel()),
        "natural_eos": bool(res["natural_eos"]),
        "wav_sha256": wav_sha,
        "ar_cache_step": int(engine.vram_cache.step_counter),
        "ar_cache_hits": int(engine.vram_cache.hits),
        "ar_cache_misses": int(engine.vram_cache.misses),
    }


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    clean = sorted((s, e) for s, e in intervals if e > s)
    if not clean:
        return []
    merged = [clean[0]]
    for s, e in clean[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def run_clean_single(variant: str, tag: str, out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()
    nvme0 = read_nvme_sectors()
    gpu0 = probe_gpu()
    proc = psutil.Process()

    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR) if variant == "s4a" else Exp19PrefillNonblockingEngine(MODEL_DIR)
    init_s = time.perf_counter() - t_init0

    cpu_t0 = proc.cpu_times()
    sys_cpu0 = psutil.cpu_times()
    t_gen0 = time.perf_counter()
    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    gen_wall_s = time.perf_counter() - t_gen0
    cpu_t1 = proc.cpu_times()
    sys_cpu1 = psutil.cpu_times()

    mem1 = read_meminfo()
    vm1 = read_vmstat()
    nvme1 = read_nvme_sectors()
    gpu1 = probe_gpu()
    parity = verify_parity(res, out_wav, engine)
    torch.save(res["frames"].cpu(), frames_pt)

    proc_cpu_s = (cpu_t1.user - cpu_t0.user) + (cpu_t1.system - cpu_t0.system)
    sys_busy_s = (
        (sys_cpu1.user - sys_cpu0.user)
        + (sys_cpu1.system - sys_cpu0.system)
        + (sys_cpu1.nice - sys_cpu0.nice)
    )
    sys_total_s = sum(sys_cpu1) - sum(sys_cpu0)
    sys_iowait_s = sys_cpu1.iowait - sys_cpu0.iowait

    payload = {
        "kind": "clean_uninstrumented",
        "variant": variant,
        "tag": tag,
        "prod_sha256": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "parity": parity,
        "timings": {
            "init_s": round(init_s, 4),
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "ar_expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            "ar_top_idx_sync_s": round(float(engine.top_idx_sync_s), 4),
            "ar_audio_decoder_s": round(float(engine.audio_decoder_s), 4),
            "prefill_index_prep_s": round(float(getattr(engine, "prefill_index_prep_s", 0.0)), 4),
        },
        "resources": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "rss_mib": round(proc.memory_info().rss / (1024.0 ** 2), 2),
            "proc_cpu_cores_avg": round(proc_cpu_s / max(1e-6, gen_wall_s), 3),
            "sys_cpu_util_pct": round(100.0 * sys_busy_s / max(1e-6, sys_total_s), 2),
            "sys_iowait_pct": round(100.0 * sys_iowait_s / max(1e-6, sys_total_s), 2),
            "nvme_read_mib": round((nvme1 - nvme0) * 512 / (1024.0 ** 2), 2),
            "pswpin_delta": vm1["pswpin"] - vm0["pswpin"],
            "pswpout_delta": vm1["pswpout"] - vm0["pswpout"],
            "pgmajfault_delta": vm1["pgmajfault"] - vm0["pgmajfault"],
            "mem_before": mem0,
            "mem_after": mem1,
            "gpu_before": gpu0,
            "gpu_after": gpu1,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))


def run_audit_single(variant: str, tag: str, out_json: Path, out_wav: Path) -> None:
    """Instrumented correctness & Prefill component audit (kept strictly separate from clean runs)."""
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()
    nvme0 = read_nvme_sectors()

    stop_mon = threading.Event()
    gpu_samples = []

    def _poll():
        while not stop_mon.is_set():
            try:
                gpu_samples.append(probe_gpu())
            except Exception:
                pass
            stop_mon.wait(0.10)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()

    if variant == "s4a":
        class AuditS4A(PromotedDrama3Engine):
            def __init__(self, mdir):
                super().__init__(mdir, audit_events=True, audit_invariants=True)
                self.pf_bb_s = 0.0
                self.pf_tower_s = 0.0
                self.pf_where_s = 0.0
                self.pf_where_calls = 0
                self.pf_bb_io_wait_s = 0.0
                self.pf_worker_exec_ms = 0.0
                self.pf_worker_queue_ms = 0.0

            @torch.no_grad()
            def forward_backbone(self, frames, positions, state, pos_int=None):
                if frames.shape[0] > 1:
                    orig_where = torch.where

                    def _tw(*a, **kw):
                        ts = time.perf_counter()
                        r = orig_where(*a, **kw)
                        self.pf_where_s += time.perf_counter() - ts
                        self.pf_where_calls += 1
                        return r

                    torch.where = _tw
                    try:
                        t0 = time.perf_counter()
                        out = super().forward_backbone(frames, positions, state, pos_int=pos_int)
                        torch.cuda.synchronize(self.device)
                        self.pf_bb_s = time.perf_counter() - t0
                    finally:
                        torch.where = orig_where
                    self.pf_bb_io_wait_s = float(self.expert_io_wait_s)
                    recs = [item for lst in getattr(self, "_exp6_thread_records", {}).values() for item in lst]
                    self.pf_worker_queue_ms = sum(q for q, _ in recs)
                    self.pf_worker_exec_ms = sum(ex for _, ex in recs)
                    return out
                return super().forward_backbone(frames, positions, state, pos_int=pos_int)

            @torch.no_grad()
            def prefill_tower(self, h, pos, inf, nf, st):
                t0 = time.perf_counter()
                r = super().prefill_tower(h, pos, inf, nf, st)
                self.pf_tower_s = time.perf_counter() - t0
                return r

        engine = AuditS4A(MODEL_DIR)
    else:
        class AuditExp19(Exp19PrefillNonblockingEngine):
            def __init__(self, mdir):
                super().__init__(mdir, audit_events=True, audit_invariants=True)
                self.pf_bb_s = 0.0
                self.pf_tower_s = 0.0
                self.pf_where_s = 0.0
                self.pf_where_calls = 0
                self.pf_bb_io_wait_s = 0.0
                self.pf_worker_exec_ms = 0.0
                self.pf_worker_queue_ms = 0.0

            @torch.no_grad()
            def forward_backbone(self, frames, positions, state, pos_int=None):
                if frames.shape[0] > 1:
                    t0 = time.perf_counter()
                    out = super().forward_backbone(frames, positions, state, pos_int=pos_int)
                    torch.cuda.synchronize(self.device)
                    self.pf_bb_s = time.perf_counter() - t0
                    self.pf_bb_io_wait_s = float(self.expert_io_wait_s)
                    recs = [item for lst in getattr(self, "_exp6_thread_records", {}).values() for item in lst]
                    self.pf_worker_queue_ms = sum(q for q, _ in recs)
                    self.pf_worker_exec_ms = sum(ex for _, ex in recs)
                    return out
                return super().forward_backbone(frames, positions, state, pos_int=pos_int)

            @torch.no_grad()
            def prefill_tower(self, h, pos, inf, nf, st):
                t0 = time.perf_counter()
                r = super().prefill_tower(h, pos, inf, nf, st)
                self.pf_tower_s = time.perf_counter() - t0
                return r

        engine = AuditExp19(MODEL_DIR)

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    stop_mon.set()
    th.join(timeout=1.0)
    mem1 = read_meminfo()
    vm1 = read_vmstat()
    nvme1 = read_nvme_sectors()
    parity = verify_parity(res, out_wav, engine)

    pf_dma_durs = [float(e0.elapsed_time(e1)) for e0, e1 in engine.prefill_copy_dma_events]
    ar_recs = [item for lst in getattr(engine, "_exp6_thread_records", {}).values() for item in lst]

    payload = {
        "kind": "instrumented_audit",
        "variant": variant,
        "tag": tag,
        "parity": parity,
        "timings": {
            "prefill_bb_s": round(engine.pf_bb_s, 4),
            "prefill_tower_s": round(engine.pf_tower_s, 4),
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "prefill_where_s": round(engine.pf_where_s, 4),
            "prefill_where_calls": engine.pf_where_calls,
            "prefill_index_prep_s": round(float(getattr(engine, "prefill_index_prep_s", 0.0)), 4),
            "prefill_index_sync_calls": int(getattr(engine, "prefill_index_sync_calls", 0)),
            "prefill_io_wait_s": round(engine.pf_bb_io_wait_s, 4),
            "prefill_h2d_dma_sum_s": round(sum(pf_dma_durs) / 1000.0, 4),
            "prefill_h2d_dma_count": len(pf_dma_durs),
            "prefill_h2d_dma_mean_ms": round(float(np.mean(pf_dma_durs)), 4) if pf_dma_durs else 0.0,
            "prefill_worker_queue_ms_sum": round(engine.pf_worker_queue_ms, 2),
            "prefill_worker_exec_ms_sum": round(engine.pf_worker_exec_ms, 2),
            "ar_worker_queue_ms_sum": round(sum(q for q, _ in ar_recs), 2),
            "ar_worker_exec_ms_sum": round(sum(ex for _, ex in ar_recs), 2),
            "ar_io_wait_s": round(float(engine.expert_io_wait_s), 4),
        },
        "resources": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "nvme_read_mib": round((nvme1 - nvme0) * 512 / (1024.0 ** 2), 2),
            "pswpin_delta": vm1["pswpin"] - vm0["pswpin"],
            "pswpout_delta": vm1["pswpout"] - vm0["pswpout"],
            "gpu_util_mean_pct": round(float(np.mean([s["gpu_util"] for s in gpu_samples])), 2) if gpu_samples else 0.0,
            "gpu_util_max_pct": max((s["gpu_util"] for s in gpu_samples), default=0.0),
            "mem_before": mem0,
            "mem_after": mem1,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))


def run_suite() -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    schedule = [
        # Smoke / page-cache stabilization run
        ("clean", "exp19", "smoke_exp19"),
        # 3 clean balanced interleaved pairs: S4_A vs Exp19
        ("clean", "s4a", "pair1_s4a"),
        ("clean", "exp19", "pair1_exp19"),
        ("clean", "exp19", "pair2_exp19"),
        ("clean", "s4a", "pair2_s4a"),
        ("clean", "s4a", "pair3_s4a"),
        ("clean", "exp19", "pair3_exp19"),
        # Final instrumented component & invariant audit pair
        ("audit", "s4a", "audit_s4a"),
        ("audit", "exp19", "audit_exp19"),
    ]

    all_runs = {}
    for kind, variant, tag in schedule:
        jp = RUNS_DIR / f"{tag}.json"
        wp = RUNS_DIR / f"{tag}.wav"
        fp = RUNS_DIR / f"{tag}_frames.pt"
        print(f"[Exp19 Bench] Running {kind} {variant} ({tag}) ...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "--kind",
                kind,
                "--variant",
                variant,
                "--tag",
                tag,
                "--out-json",
                str(jp),
                "--out-wav",
                str(wp),
                "--frames-pt",
                str(fp),
            ],
            check=True,
        )
        print(f"[Exp19 Bench] Finished {tag} in {time.perf_counter() - t0:.2f}s", flush=True)
        all_runs[tag] = json.loads(jp.read_text())

    s4a_clean = [all_runs[f"pair{i}_s4a"] for i in (1, 2, 3)]
    exp19_clean = [all_runs[f"pair{i}_exp19"] for i in (1, 2, 3)]

    def med(rows, key):
        return round(statistics.median(r["timings"][key] for r in rows), 4)

    def mean(rows, key):
        return round(statistics.mean(r["timings"][key] for r in rows), 4)

    pairs_summary = []
    for i in (1, 2, 3):
        a = all_runs[f"pair{i}_s4a"]
        b = all_runs[f"pair{i}_exp19"]
        pairs_summary.append({
            "pair": i,
            "s4a_prefill_s": a["timings"]["prefill_total_s"],
            "exp19_prefill_s": b["timings"]["prefill_total_s"],
            "prefill_delta_s": round(a["timings"]["prefill_total_s"] - b["timings"]["prefill_total_s"], 4),
            "s4a_ar_s": a["timings"]["ar_s"],
            "exp19_ar_s": b["timings"]["ar_s"],
            "s4a_e2e_s": a["timings"]["e2e_s"],
            "exp19_e2e_s": b["timings"]["e2e_s"],
            "e2e_delta_s": round(a["timings"]["e2e_s"] - b["timings"]["e2e_s"], 4),
        })

    # Verify exact frame tensor equality across all clean runs
    ref_f = torch.load(RUNS_DIR / "pair1_s4a_frames.pt", map_location="cpu", weights_only=True)
    for tag in ["smoke_exp19", "pair1_exp19", "pair2_s4a", "pair2_exp19", "pair3_s4a", "pair3_exp19"]:
        tf = torch.load(RUNS_DIR / f"{tag}_frames.pt", map_location="cpu", weights_only=True)
        assert torch.equal(ref_f, tf), f"Frame parity mismatch in {tag}!"

    gates_summary = json.loads((RUNS_DIR / "gates_summary.json").read_text()) if (RUNS_DIR / "gates_summary.json").exists() else {}
    gates_summary["gate_c"] = json.loads((RUNS_DIR / "gate_c.json").read_text()) if (RUNS_DIR / "gate_c.json").exists() else gates_summary.get("gate_c", {})

    summary = {
        "prod_sha256": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "gates": gates_summary,
        "clean_paired_summary": {
            "pairs": pairs_summary,
            "s4a_prefill_median_s": med(s4a_clean, "prefill_total_s"),
            "exp19_prefill_median_s": med(exp19_clean, "prefill_total_s"),
            "prefill_median_gain_s": round(med(s4a_clean, "prefill_total_s") - med(exp19_clean, "prefill_total_s"), 4),
            "s4a_prefill_mean_s": mean(s4a_clean, "prefill_total_s"),
            "exp19_prefill_mean_s": mean(exp19_clean, "prefill_total_s"),
            "prefill_mean_gain_s": round(mean(s4a_clean, "prefill_total_s") - mean(exp19_clean, "prefill_total_s"), 4),
            "s4a_ar_median_s": med(s4a_clean, "ar_s"),
            "exp19_ar_median_s": med(exp19_clean, "ar_s"),
            "s4a_dac_median_s": med(s4a_clean, "dac_plus_tail_s"),
            "exp19_dac_median_s": med(exp19_clean, "dac_plus_tail_s"),
            "s4a_e2e_median_s": med(s4a_clean, "e2e_s"),
            "exp19_e2e_median_s": med(exp19_clean, "e2e_s"),
            "e2e_median_gain_s": round(med(s4a_clean, "e2e_s") - med(exp19_clean, "e2e_s"), 4),
            "s4a_e2e_mean_s": mean(s4a_clean, "e2e_s"),
            "exp19_e2e_mean_s": mean(exp19_clean, "e2e_s"),
            "e2e_mean_gain_s": round(mean(s4a_clean, "e2e_s") - mean(exp19_clean, "e2e_s"), 4),
        },
        "instrumented_audit_comparison": {
            "s4a": all_runs["audit_s4a"],
            "exp19": all_runs["audit_exp19"],
            "prefill_bb_delta_s": round(all_runs["audit_s4a"]["timings"]["prefill_bb_s"] - all_runs["audit_exp19"]["timings"]["prefill_bb_s"], 4),
            "indexing_sync_delta_s": round(all_runs["audit_s4a"]["timings"]["prefill_where_s"] - all_runs["audit_exp19"]["timings"]["prefill_index_prep_s"], 4),
        },
        "runs": all_runs,
    }
    out_p = EXP19_DIR / "experiment19_results.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("[Exp19 Bench] Summary:", json.dumps(summary["clean_paired_summary"], indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--kind", choices=["clean", "audit"])
    p.add_argument("--variant", choices=["s4a", "exp19"])
    p.add_argument("--tag", default="run")
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-wav", type=Path)
    p.add_argument("--frames-pt", type=Path)
    args = p.parse_args()

    if not args.worker:
        run_suite()
    elif args.kind == "clean":
        run_clean_single(args.variant, args.tag, args.out_json, args.out_wav, args.frames_pt)
    else:
        run_audit_single(args.variant, args.tag, args.out_json, args.out_wav)


if __name__ == "__main__":
    main()
