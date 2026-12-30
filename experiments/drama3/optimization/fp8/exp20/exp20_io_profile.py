"""Experiment 20 — Strictly Read-Only NVMe Expert I/O Bottleneck Profiler.

Runs isolated subprocesses under the untouched `PromotedDrama3Engine` (`S4_A`)
configuration (`io_workers=4`, `pinned_pool_size=24`, `cache_cap=160`, `40` dense GPU
layers, CPU AudioDecoder, `prefetch_k=0`):
  - `clean`: Pure untouched `PromotedDrama3Engine` E2E reference runs with pre/post
             `/proc/diskstats`, `/proc/vmstat`, `/proc/meminfo`, `hwmon`, and `nvidia-smi`.
  - `audit_io`: Subclass `Exp20IoAuditEngine(PromotedDrama3Engine)` instrumenting every
                `os.preadv` syscall, worker queue/exec/completion timeline, active worker
                concurrency (`0..4`), queue depth over time, `FIRST_COMPLETED` wait,
                pinned-slot occupancy, H2D/GPU/NVMe overlap, checkpoint offset/region
                access pattern, and OS page-cache vs physical NVMe `/proc/diskstats` ratio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch

EXP20_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP20_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = EXP20_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_PROD_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.async_io.direct_pread_async_engine import (  # noqa: E402
    EXPERT_TOTAL_BYTES,
)
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def dist_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "sum": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "sum": round(float(arr.sum()), 4),
        "min": round(float(arr.min()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "mean": round(float(arr.mean()), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Cached", "SReclaimable", "SwapTotal", "SwapFree", "Dirty", "Writeback"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgscan_kswapd", "pgsteal_kswapd", "pgscan_direct", "pgsteal_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def read_proc_status_mib() -> dict[str, float]:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmSwap", "VmPin"):
            out[k + "_MiB"] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    return out


def read_nvme_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "reads_merged": int(parts[4]),
                "sectors_read": int(parts[5]),
                "rd_ticks_ms": int(parts[6]),
                "writes_completed": int(parts[7]),
                "sectors_written": int(parts[9]),
                "in_flight": int(parts[11]),
                "io_ticks_ms": int(parts[12]),
                "time_in_queue_ms": int(parts[13]),
            }
    return {}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict:
    reads = b["reads_completed"] - a["reads_completed"]
    merged = b["reads_merged"] - a["reads_merged"]
    sec = b["sectors_read"] - a["sectors_read"]
    rd_ms = b["rd_ticks_ms"] - a["rd_ticks_ms"]
    io_ms = b["io_ticks_ms"] - a["io_ticks_ms"]
    q_ms = b["time_in_queue_ms"] - a["time_in_queue_ms"]
    phys_bytes = sec * 512
    return {
        "phys_reads_completed": reads,
        "phys_reads_merged": merged,
        "phys_read_mib": round(phys_bytes / (1024.0 ** 2), 2),
        "phys_read_gb": round(phys_bytes / 1e9, 4),
        "avg_phys_req_kib": round((phys_bytes / 1024.0) / max(1, reads), 2),
        "rd_ticks_ms": rd_ms,
        "io_ticks_ms": io_ms,
        "time_in_queue_ms": q_ms,
        "phys_bw_gbps_over_io_ticks": round((phys_bytes / 1e9) / (io_ms / 1000.0), 4) if io_ms > 0 else 0.0,
        "avg_qd_approx": round(q_ms / max(1, io_ms), 2) if io_ms > 0 else 0.0,
    }


def read_nvme_temp_c() -> float | None:
    for p in Path("/sys/class/nvme/nvme0").glob("hwmon*/temp1_input"):
        try:
            return round(int(p.read_text().strip()) / 1000.0, 2)
        except Exception:
            pass
    return None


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


def interval_union_len(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in merge_intervals(intervals))


def interval_intersection_len(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    i = j = 0
    tot = 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            tot += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return tot


def analyze_worker_concurrency(tasks: list[dict], window_s: float | None = None) -> dict:
    """Compute exact sweep-line concurrency occupancy (0..4 active workers & queued depth)."""
    if not tasks:
        return {"makespan_ms": 0.0}
    exec_events: list[tuple[float, int]] = []
    out_events: list[tuple[float, int]] = []
    min_s = min(t["t_submit_ms"] for t in tasks)
    max_e = max(t["t_end_ms"] for t in tasks)
    for t in tasks:
        exec_events.append((t["t_start_ms"], 1))
        exec_events.append((t["t_end_ms"], -1))
        out_events.append((t["t_submit_ms"], 1))
        out_events.append((t["t_end_ms"], -1))

    exec_events.sort(key=lambda x: (x[0], x[1]))
    out_events.sort(key=lambda x: (x[0], x[1]))

    active_hist = Counter()
    cur = 0
    prev_t = exec_events[0][0]
    for t, d in exec_events:
        if t > prev_t:
            active_hist[cur] += t - prev_t
            prev_t = t
        cur += d

    makespan_busy_ms = sum(v for k, v in active_hist.items() if k > 0)
    cum_exec_ms = sum(t["exec_ms"] for t in tasks)

    qd_hist = Counter()
    qcur = 0
    prev_qt = out_events[0][0]
    max_qd = 0
    for t, d in out_events:
        if t > prev_qt:
            qd_hist[qcur] += t - prev_qt
            prev_qt = t
        qcur += d
        max_qd = max(max_qd, qcur)

    total_span_ms = window_s * 1000.0 if window_s is not None else max(1e-6, max_e - min_s)
    idle_ms = max(0.0, total_span_ms - makespan_busy_ms)

    return {
        "task_count": len(tasks),
        "phase_wall_ms": round(total_span_ms, 3),
        "io_makespan_busy_ms": round(makespan_busy_ms, 3),
        "io_idle_ms": round(idle_ms, 3),
        "cum_worker_exec_ms": round(cum_exec_ms, 3),
        "effective_concurrency_during_busy": round(cum_exec_ms / max(1e-6, makespan_busy_ms), 3),
        "effective_concurrency_over_phase": round(cum_exec_ms / max(1e-6, total_span_ms), 3),
        "busy_concurrency_breakdown_pct": {
            f"active_{k}": round(100.0 * active_hist[k] / max(1e-6, makespan_busy_ms), 2)
            for k in sorted(k for k in active_hist if k > 0)
        },
        "max_outstanding_requests": int(max_qd),
        "mean_outstanding_during_active_span": round(
            sum(k * v for k, v in qd_hist.items() if k > 0) / max(1e-6, sum(v for k, v in qd_hist.items() if k > 0)),
            2,
        ),
    }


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
        raise RuntimeError(f"Parity verification failed: frames={frames.shape}, eos={res['natural_eos']}, sha={wav_sha}")
    return {
        "parity_ok": True,
        "frames": 29,
        "tokens": 319,
        "natural_eos": True,
        "wav_sha256": wav_sha,
        "ar_cache_step": 12011,
    }


def run_clean_baseline(tag: str, out_json: Path, out_wav: Path) -> dict:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()
    ds0 = read_nvme_diskstats()
    temp0 = read_nvme_temp_c()
    gpu0 = probe_gpu()

    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR)
    init_s = time.perf_counter() - t_init0

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    parity = verify_parity(res, out_wav, engine)

    mem1 = read_meminfo()
    vm1 = read_vmstat()
    ds1 = read_nvme_diskstats()
    temp1 = read_nvme_temp_c()
    gpu1 = probe_gpu()

    payload = {
        "mode": "clean",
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
            "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits),
        },
        "nvme_diskstats": diff_diskstats(ds0, ds1),
        "nvme_temp_c": {"before": temp0, "after": temp1},
        "memory": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "proc_status": read_proc_status_mib(),
            "pinned_pool_mib": round(engine._total_pinned_pool * EXPERT_TOTAL_BYTES / (1024.0 ** 2), 2),
            "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
            "mem_before": mem0,
            "mem_after": mem1,
        },
        "gpu": {"before": gpu0, "after": gpu1},
    }
    out_json.write_text(json.dumps(payload, indent=2))
    return payload


class Exp20IoAuditEngine(PromotedDrama3Engine):
    """Strictly read-only instrumented subclass profiling every preadv, worker, and overlap event."""

    def __init__(self, model_dir: Path) -> None:
        self._phase = "init"
        self._syscall_recs: list[dict] = []
        self._worker_tasks: list[dict] = []
        self._io_lock = threading.Lock()
        self._t0_global = time.perf_counter_ns()
        self._fd_to_shard: dict[int, str] = {}
        self._pin_acquire_ts: dict[int, float] = {}
        self._pin_occupancy_ms: list[float] = []

        # Wrap os.preadv BEFORE super().__init__ so init dense reads are captured cleanly
        self._orig_preadv = os.preadv

        def _wrapped_preadv(fd, buffers, offset, *args, **kwargs):
            nbytes = sum(len(b) for b in buffers)
            t0 = time.perf_counter_ns()
            got = self._orig_preadv(fd, buffers, offset, *args, **kwargs)
            t1 = time.perf_counter_ns()
            with self._io_lock:
                self._syscall_recs.append({
                    "phase": self._phase,
                    "fd": int(fd),
                    "off": int(offset),
                    "nbytes": int(nbytes),
                    "aligned_4k": (int(offset) % 4096) == 0,
                    "aligned_512": (int(offset) % 512) == 0,
                    "lat_ms": (t1 - t0) / 1e6,
                    "t0_ms": (t0 - self._t0_global) / 1e6,
                    "t1_ms": (t1 - self._t0_global) / 1e6,
                })
            return got

        os.preadv = _wrapped_preadv  # type: ignore[assignment]
        super().__init__(model_dir, audit_events=True, audit_invariants=True)
        for sh, fd in self.reader.fds.items():
            self._fd_to_shard[fd] = sh

        # Intercept worker submissions directly on ThreadPoolExecutor to avoid bypassing telemetry
        self._orig_read_expert = self.reader.read_expert_into_slot

        def _audited_submit(fn, ep: str, slot):
            t_sub_ns = time.perf_counter_ns()
            phase_snap = self._phase
            parts = ep.split(".")
            lid = int(parts[3])
            eid = int(parts[6])

            def _worker_run():
                t_w0 = time.perf_counter_ns()
                tid = threading.get_ident()
                self._orig_read_expert(ep, slot)
                t_w1 = time.perf_counter_ns()
                locs = self.reader.expert_locs[ep]
                # locs[2] is down_proj.weight (lowest offset of the contiguous 3MiB weight block)
                dw_fd, dw_off, _ = locs[2]
                with self._io_lock:
                    self._worker_tasks.append({
                        "phase": phase_snap,
                        "lid": lid,
                        "eid": eid,
                        "shard": self._fd_to_shard.get(dw_fd, str(dw_fd)),
                        "dw_off": int(dw_off),
                        "tid": int(tid),
                        "t_submit_ms": (t_sub_ns - self._t0_global) / 1e6,
                        "t_start_ms": (t_w0 - self._t0_global) / 1e6,
                        "t_end_ms": (t_w1 - self._t0_global) / 1e6,
                        "queue_ms": (t_w0 - t_sub_ns) / 1e6,
                        "exec_ms": (t_w1 - t_w0) / 1e6,
                        "completion_ms": (t_w1 - t_sub_ns) / 1e6,
                    })

            return ThreadPoolExecutor.submit(self.executor, _worker_run)

        self.executor.submit = _audited_submit  # type: ignore[assignment]

        self._phase_metrics: dict[str, dict] = {}
        self._cur_ev_origin: torch.cuda.Event | None = None
        self._cur_gpu_compute_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._cur_gpu_h2d_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._cur_phase_t0_ms = 0.0
        self._ar_bb_intervals_ms: list[tuple[float, float]] = []
        self._ar_h2d_intervals_ms: list[tuple[float, float]] = []
        self._ar_gpu_intervals_ms: list[tuple[float, float]] = []
        self._pf_wait_intervals_ms: list[tuple[float, float]] = []
        self._ar_wait_intervals_ms: list[tuple[float, float]] = []

    def _acquire_pinned_slot_syncfree(self):
        slot = super()._acquire_pinned_slot_syncfree()
        self._pin_acquire_ts[id(slot)] = time.perf_counter_ns()
        return slot

    def _try_acquire_ready_pinned_nonblocking(self):
        slot = super()._try_acquire_ready_pinned_nonblocking()
        if slot is not None:
            self._pin_acquire_ts[id(slot)] = time.perf_counter_ns()
        return slot

    def _mark_pinned_slot_pending_copy(self, slot) -> None:
        super()._mark_pinned_slot_pending_copy(slot)
        t_acq = self._pin_acquire_ts.pop(id(slot), None)
        if t_acq is not None:
            self._pin_occupancy_ms.append((time.perf_counter_ns() - t_acq) / 1e6)

    @torch.no_grad()
    def forward_backbone(self, frames, positions, state, pos_int=None):
        is_pf = frames.shape[0] > 1
        self._phase = "prefill_backbone" if is_pf else "ar_backbone"
        ds0 = read_nvme_diskstats()
        vm0 = read_vmstat()
        mem0 = read_meminfo()
        t0 = time.perf_counter()
        t0_rel_ms = (time.perf_counter_ns() - self._t0_global) / 1e6

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(torch.cuda.current_stream(self.device))
        self._cur_ev_origin = ev0
        self._cur_gpu_compute_evs = []
        idx_h2d_start = len(self.prefill_copy_dma_events) if is_pf else len(self.copy_dma_events)

        import src.drama3_optimized_engine as d3m
        orig_wait = d3m.wait
        wait_list = self._pf_wait_intervals_ms if is_pf else self._ar_wait_intervals_ms

        def _timed_wait(*a, **kw):
            w0 = time.perf_counter_ns()
            res_w = orig_wait(*a, **kw)
            w1 = time.perf_counter_ns()
            wait_list.append(((w0 - self._t0_global) / 1e6, (w1 - self._t0_global) / 1e6))
            return res_w

        d3m.wait = _timed_wait  # type: ignore[assignment]
        try:
            out = super().forward_backbone(frames, positions, state, pos_int=pos_int)
        finally:
            d3m.wait = orig_wait  # type: ignore[assignment]
        torch.cuda.synchronize(self.device)
        ev1.record(torch.cuda.current_stream(self.device))
        ev1.synchronize()

        wall_s = time.perf_counter() - t0
        ds1 = read_nvme_diskstats()
        vm1 = read_vmstat()
        mem1 = read_meminfo()

        # Reconstruct GPU busy vs H2D intervals on unified timeline relative to t0_rel_ms
        comp_ints = [(t0_rel_ms + float(ev0.elapsed_time(a)), t0_rel_ms + float(ev0.elapsed_time(b))) for a, b in self._cur_gpu_compute_evs]
        h2d_list = self.prefill_copy_dma_events[idx_h2d_start:] if is_pf else self.copy_dma_events[idx_h2d_start:]
        h2d_ints = [(t0_rel_ms + float(ev0.elapsed_time(a)), t0_rel_ms + float(ev0.elapsed_time(b))) for a, b in h2d_list]

        if is_pf:
            self._phase_metrics["prefill_backbone"] = {
                "wall_s": round(wall_s, 4),
                "io_wait_s": round(float(self.expert_io_wait_s), 4),
                "diskstats": diff_diskstats(ds0, ds1),
                "vmstat": {k: vm1[k] - vm0[k] for k in vm0},
                "mem_before": mem0,
                "mem_after": mem1,
                "gpu_busy_ms": round(interval_union_len(comp_ints), 3),
                "h2d_busy_ms": round(interval_union_len(h2d_ints), 3),
                "t_start_ms": round(t0_rel_ms, 3),
                "t_end_ms": round(t0_rel_ms + wall_s * 1000.0, 3),
                "gpu_intervals": comp_ints,
                "h2d_intervals": h2d_ints,
            }
        else:
            self._ar_bb_intervals_ms.append((t0_rel_ms, t0_rel_ms + wall_s * 1000.0))
            self._ar_gpu_intervals_ms.extend(comp_ints)
            self._ar_h2d_intervals_ms.extend(h2d_ints)
        return out

    @torch.no_grad()
    def _run_backbone_layer(self, lid, x, positions, state):
        ds = torch.cuda.current_stream(self.device)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(ds)
        r = super()._run_backbone_layer(lid, x, positions, state)
        e1.record(ds)
        self._cur_gpu_compute_evs.append((e0, e1))
        return r

    @torch.no_grad()
    def prefill_tower(self, h, pos, inf, nf, st):
        self._phase = "prefill_tower"
        ds0 = read_nvme_diskstats()
        vm0 = read_vmstat()
        t0 = time.perf_counter()
        out = super().prefill_tower(h, pos, inf, nf, st)
        wall_s = time.perf_counter() - t0
        self._phase_metrics["prefill_tower"] = {
            "wall_s": round(wall_s, 4),
            "diskstats": diff_diskstats(ds0, read_nvme_diskstats()),
            "vmstat": {k: read_vmstat()[k] - vm0[k] for k in vm0},
        }
        return out

    @torch.no_grad()
    def decode_frame(self, *args, **kwargs):
        prev_phase = self._phase
        self._phase = "ar_decode_other"
        try:
            return super().decode_frame(*args, **kwargs)
        finally:
            self._phase = prev_phase

    def close(self) -> None:
        if hasattr(self, "_orig_preadv"):
            os.preadv = self._orig_preadv  # type: ignore[assignment]
        super().close()


def analyze_access_pattern(tasks: list[dict], shard_sizes: dict[str, int]) -> dict:
    """Inspect offsets, distinct/repeated reads, sequentiality, and shard jumps."""
    if not tasks:
        return {}
    by_shard: dict[str, list[dict]] = {}
    unique_experts = set()
    repeat_counts = Counter()
    seq_weight_jumps = 0
    same_shard_consec = 0
    backward_jumps = 0
    abs_jumps_mib = []

    prev = None
    for t in tasks:
        key = (t["lid"], t["eid"])
        unique_experts.add(key)
        repeat_counts[key] += 1
        by_shard.setdefault(t["shard"], []).append(t)
        if prev is not None:
            if t["shard"] == prev["shard"]:
                same_shard_consec += 1
                delta = t["dw_off"] - prev["dw_off"]
                abs_jumps_mib.append(abs(delta) / (1024.0 ** 2))
                if delta == 3145728:  # immediately adjacent weight block!
                    seq_weight_jumps += 1
                if delta < 0:
                    backward_jumps += 1
        prev = t

    # Check within each layer how many experts are within <= 16 MiB or contiguous (even sorted by offset!)
    coalesceable_pairs_if_sorted = 0
    layers_seen: dict[int, list[int]] = {}
    for t in tasks:
        layers_seen.setdefault(t["lid"], []).append(t["dw_off"])
    for lid, offs in layers_seen.items():
        s_offs = sorted(offs)
        for i in range(1, len(s_offs)):
            if s_offs[i] - s_offs[i - 1] == 3145728:
                coalesceable_pairs_if_sorted += 1

    repeats = sum(c - 1 for c in repeat_counts.values() if c > 1)
    return {
        "total_expert_reads": len(tasks),
        "unique_expert_keys": len(unique_experts),
        "repeated_reads_same_phase": repeats,
        "shards_accessed": len(by_shard),
        "consecutive_same_shard_pct": round(100.0 * same_shard_consec / max(1, len(tasks) - 1), 2),
        "consecutive_exact_adjacent_3mib_reads": seq_weight_jumps,
        "consecutive_backward_seeks_within_shard": backward_jumps,
        "within_shard_jump_mib": dist_stats(abs_jumps_mib),
        "coalesceable_adjacent_expert_pairs_per_layer_if_sorted": coalesceable_pairs_if_sorted,
    }


def run_audit_io(out_json: Path, out_wav: Path) -> dict:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    ds0 = read_nvme_diskstats()
    vm0 = read_vmstat()
    mem0 = read_meminfo()
    temp0 = read_nvme_temp_c()

    t_init0 = time.perf_counter()
    engine = Exp20IoAuditEngine(MODEL_DIR)
    init_s = time.perf_counter() - t_init0

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    parity = verify_parity(res, out_wav, engine)

    ds1 = read_nvme_diskstats()
    vm1 = read_vmstat()
    mem1 = read_meminfo()
    temp1 = read_nvme_temp_c()

    # Breakdown syscalls by phase and tensor size (weights ~1 MiB vs scales 256 B vs dense)
    sc = engine._syscall_recs
    by_phase = {}
    for ph in ("init", "prefill_backbone", "prefill_tower", "ar_backbone", "ar_decode_other"):
        sub = [x for x in sc if x["phase"] == ph]
        if not sub:
            continue
        w_sub = [x["lat_ms"] for x in sub if x["nbytes"] == 1048576]
        s_sub = [x["lat_ms"] for x in sub if x["nbytes"] == 256]
        all_lats = [x["lat_ms"] for x in sub]
        # Page cache vs NVMe heuristic latency buckets (ms)
        buckets = {
            "lt_0_05ms": sum(1 for v in all_lats if v < 0.05),
            "0_05_to_0_20ms": sum(1 for v in all_lats if 0.05 <= v < 0.20),
            "0_20_to_1_00ms": sum(1 for v in all_lats if 0.20 <= v < 1.00),
            "1_00_to_5_00ms": sum(1 for v in all_lats if 1.00 <= v < 5.00),
            "5_00_to_20_0ms": sum(1 for v in all_lats if 5.00 <= v < 20.00),
            "gt_20_0ms": sum(1 for v in all_lats if v >= 20.00),
        }
        w_buckets = {
            "lt_0_05ms": sum(1 for v in w_sub if v < 0.05),
            "0_05_to_0_20ms": sum(1 for v in w_sub if 0.05 <= v < 0.20),
            "0_20_to_1_00ms": sum(1 for v in w_sub if 0.20 <= v < 1.00),
            "1_00_to_5_00ms": sum(1 for v in w_sub if 1.00 <= v < 5.00),
            "5_00_to_20_0ms": sum(1 for v in w_sub if 5.00 <= v < 20.00),
            "gt_20_0ms": sum(1 for v in w_sub if v >= 20.00),
        }
        s_buckets = {
            "lt_0_05ms": sum(1 for v in s_sub if v < 0.05),
            "0_05_to_0_20ms": sum(1 for v in s_sub if 0.05 <= v < 0.20),
            "0_20_to_1_00ms": sum(1 for v in s_sub if 0.20 <= v < 1.00),
            "ge_1_00ms": sum(1 for v in s_sub if v >= 1.00),
        }
        by_phase[ph] = {
            "total_calls": len(sub),
            "total_mib": round(sum(x["nbytes"] for x in sub) / (1024.0 ** 2), 2),
            "total_gb": round(sum(x["nbytes"] for x in sub) / 1e9, 4),
            "aligned_4k_pct": round(100.0 * sum(1 for x in sub if x["aligned_4k"]) / len(sub), 2),
            "aligned_512_pct": round(100.0 * sum(1 for x in sub if x["aligned_512"]) / len(sub), 2),
            "all_lat_ms": dist_stats(all_lats),
            "weight_1mib_lat_ms": dist_stats(w_sub),
            "scale_256b_lat_ms": dist_stats(s_sub),
            "all_buckets": buckets,
            "weight_1mib_buckets": w_buckets,
            "scale_256b_buckets": s_buckets,
        }

    # Worker analysis for Prefill BB & AR BB
    pf_tasks = [t for t in engine._worker_tasks if t["phase"] == "prefill_backbone"]
    ar_tasks = [t for t in engine._worker_tasks if t["phase"] == "ar_backbone"]

    pf_m = engine._phase_metrics["prefill_backbone"]
    pf_worker_ints = [(t["t_start_ms"], t["t_end_ms"]) for t in pf_tasks]
    ar_worker_ints = [(t["t_start_ms"], t["t_end_ms"]) for t in ar_tasks]

    # Careful! In `_run_backbone_layer`, `e0 -> e1` wraps BOTH GPU ops AND CPU io_wait!
    # So `interval_union_len(pf_gpu_ints)` equals layer span unless we measure actual `wait(FIRST_COMPLETED)` gaps!
    # Wait: better measure pure NVMe overlap using H2D intervals (`copy_stream`!) AND non-io_wait CPU/GPU span!
    pf_ov_nvme_h2d_ms = interval_intersection_len(pf_worker_ints, pf_m["h2d_intervals"])
    ar_ov_nvme_h2d_ms = interval_intersection_len(ar_worker_ints, engine._ar_h2d_intervals_ms)
    pf_ov_nvme_wait_ms = interval_intersection_len(pf_worker_ints, engine._pf_wait_intervals_ms)
    ar_ov_nvme_wait_ms = interval_intersection_len(ar_worker_ints, engine._ar_wait_intervals_ms)
    pf_wait_union_ms = interval_union_len(engine._pf_wait_intervals_ms)
    ar_wait_union_ms = interval_union_len(engine._ar_wait_intervals_ms)
    pf_makespan_ms = interval_union_len(pf_worker_ints)
    ar_makespan_ms = interval_union_len(ar_worker_ints)

    # Compare cumulative `preadv` syscall time inside worker vs total worker exec time (Python scheduling/loop overhead)
    pf_sc_ms = sum(x["lat_ms"] for x in sc if x["phase"] == "prefill_backbone" and x["nbytes"] in (1048576, 256))
    ar_sc_ms = sum(x["lat_ms"] for x in sc if x["phase"] == "ar_backbone" and x["nbytes"] in (1048576, 256))
    pf_exec_ms = sum(t["exec_ms"] for t in pf_tasks)
    ar_exec_ms = sum(t["exec_ms"] for t in ar_tasks)

    # Access pattern checks (including cross-phase overlap between Prefill and AR reads!)
    pf_keys = {(t["lid"], t["eid"]) for t in pf_tasks}
    ar_keys = {(t["lid"], t["eid"]) for t in ar_tasks}

    payload = {
        "mode": "audit_io",
        "prod_sha256": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "parity": parity,
        "timings": {
            "init_s": round(init_s, 4),
            "prefill_bb_s": pf_m["wall_s"],
            "prefill_tower_s": engine._phase_metrics["prefill_tower"]["wall_s"],
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "prefill_io_wait_s": pf_m["io_wait_s"],
            "ar_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits),
            "pinned_slot_wait_s": round(float(engine.pinned_slot_wait_s), 6),
        },
        "syscalls_by_phase": by_phase,
        "prefill_workers": {
            "concurrency": analyze_worker_concurrency(pf_tasks, window_s=pf_m["wall_s"]),
            "queue_wait_ms": dist_stats([t["queue_ms"] for t in pf_tasks]),
            "exec_ms": dist_stats([t["exec_ms"] for t in pf_tasks]),
            "completion_ms": dist_stats([t["completion_ms"] for t in pf_tasks]),
            "cum_preadv_syscall_ms": round(pf_sc_ms, 3),
            "cum_worker_python_overhead_ms": round(max(0.0, pf_exec_ms - pf_sc_ms), 3),
            "nvme_makespan_overlap_with_h2d_ms": round(pf_ov_nvme_h2d_ms, 3),
            "nvme_makespan_exposed_in_io_wait_ms": round(pf_ov_nvme_wait_ms, 3),
            "nvme_makespan_hidden_behind_cpu_gpu_h2d_ms": round(max(0.0, pf_makespan_ms - pf_ov_nvme_wait_ms), 3),
            "io_wait_union_ms": round(pf_wait_union_ms, 3),
            "io_wait_calls": len(engine._pf_wait_intervals_ms),
            "h2d_total_union_ms": round(interval_union_len(pf_m["h2d_intervals"]), 3),
            "diskstats": pf_m["diskstats"],
        },
        "ar_workers": {
            "concurrency": analyze_worker_concurrency(
                ar_tasks,
                window_s=sum(e - s for s, e in engine._ar_bb_intervals_ms) / 1000.0,
            ),
            "queue_wait_ms": dist_stats([t["queue_ms"] for t in ar_tasks]),
            "exec_ms": dist_stats([t["exec_ms"] for t in ar_tasks]),
            "completion_ms": dist_stats([t["completion_ms"] for t in ar_tasks]),
            "cum_preadv_syscall_ms": round(ar_sc_ms, 3),
            "cum_worker_python_overhead_ms": round(max(0.0, ar_exec_ms - ar_sc_ms), 3),
            "nvme_makespan_overlap_with_h2d_ms": round(ar_ov_nvme_h2d_ms, 3),
            "nvme_makespan_exposed_in_io_wait_ms": round(ar_ov_nvme_wait_ms, 3),
            "nvme_makespan_hidden_behind_cpu_gpu_h2d_ms": round(max(0.0, ar_makespan_ms - ar_ov_nvme_wait_ms), 3),
            "io_wait_union_ms": round(ar_wait_union_ms, 3),
            "io_wait_calls": len(engine._ar_wait_intervals_ms),
            "ooo_dispatched_before_idx0": int(engine.ooo_dispatched_before_idx0),
            "layers_with_ooo": int(engine.layers_with_ooo),
            "h2d_total_union_ms": round(interval_union_len(engine._ar_h2d_intervals_ms), 3),
            "ar_backbone_wall_ms_sum": round(sum(e - s for s, e in engine._ar_bb_intervals_ms), 3),
        },
        "pinned_pool_occupancy_ms": dist_stats(engine._pin_occupancy_ms),
        "access_pattern": {
            "prefill": analyze_access_pattern(pf_tasks, {}),
            "ar": analyze_access_pattern(ar_tasks, {}),
            "prefill_and_ar_shared_expert_keys": len(pf_keys & ar_keys),
            "ar_total_expert_reads": len(ar_tasks),
            "ar_unique_expert_keys": len(ar_keys),
            "ar_repeated_reads": len(ar_tasks) - len(ar_keys),
        },
        "nvme_diskstats_full": diff_diskstats(ds0, ds1),
        "prefill_tower_diskstats": engine._phase_metrics["prefill_tower"]["diskstats"],
        "nvme_temp_c": {"before": temp0, "after": temp1},
        "memory": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "proc_status": read_proc_status_mib(),
            "vmstat_full": {k: vm1[k] - vm0[k] for k in vm0},
            "mem_before": mem0,
            "mem_after": mem1,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))
    return payload


def run_all() -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("clean", "clean_run1", RUNS_DIR / "clean_run1.json", RUNS_DIR / "clean_run1.wav"),
        ("clean", "clean_run2", RUNS_DIR / "clean_run2.json", RUNS_DIR / "clean_run2.wav"),
        ("clean", "clean_run3", RUNS_DIR / "clean_run3.json", RUNS_DIR / "clean_run3.wav"),
        ("audit_io", "audit_io", RUNS_DIR / "audit_io.json", RUNS_DIR / "audit_io.wav"),
    ]
    results = {}
    for mode, tag, jp, wp in jobs:
        print(f"[Exp20] Running subprocess mode={mode} tag={tag} ...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, __file__, "--worker", "--mode", mode, "--tag", tag, "--out-json", str(jp), "--out-wav", str(wp)],
            check=True,
        )
        print(f"[Exp20] Finished {tag} in {time.perf_counter() - t0:.2f}s", flush=True)
        results[tag] = json.loads(jp.read_text())

    clean_rows = [results[f"clean_run{i}"] for i in (1, 2, 3)]
    summary = {
        "prod_sha256": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "clean_s4a_summary": {
            "e2e_s": [r["timings"]["e2e_s"] for r in clean_rows],
            "e2e_median_s": round(statistics.median(r["timings"]["e2e_s"] for r in clean_rows), 4),
            "prefill_total_median_s": round(statistics.median(r["timings"]["prefill_total_s"] for r in clean_rows), 4),
            "ar_median_s": round(statistics.median(r["timings"]["ar_s"] for r in clean_rows), 4),
            "dac_plus_tail_median_s": round(statistics.median(r["timings"]["dac_plus_tail_s"] for r in clean_rows), 4),
            "nvme_phys_read_gib": [r["nvme_diskstats"]["phys_read_gb"] for r in clean_rows],
        },
        "runs": results,
    }
    out_p = EXP20_DIR / "experiment20_results.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("[Exp20] Wrote", out_p)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--mode", choices=["clean", "audit_io"])
    p.add_argument("--tag", default="run")
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-wav", type=Path)
    args = p.parse_args()
    if not args.worker:
        run_all()
    elif args.mode == "clean":
        run_clean_baseline(args.tag, args.out_json, args.out_wav)
    else:
        run_audit_io(args.out_json, args.out_wav)


if __name__ == "__main__":
    main()
