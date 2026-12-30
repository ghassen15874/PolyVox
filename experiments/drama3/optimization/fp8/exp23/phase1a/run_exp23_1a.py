"""Experiment 23.1A — Read-Only Deep Hardware, NVMe, CPU, H2D, & CUDA Kernel Profiling.

Strictly read-only against Production (`src/drama3_optimized_engine.py`, `src/inference.py`,
`src/dac_codec.py`) and `S4_A` backup (`experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py`).
All artifacts are written under `experiments/exp23/phase1a/`.
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import hashlib
import json
import os
import pstats
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PHASE1A_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE1A_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"
S4A_BACKUP_PATH = REPO_ROOT / "experiments" / "exp22" / "phase9_isolated" / "promotion" / "drama3_optimized_engine.s4a_backup.py"
PROD_ENGINE_PATH = REPO_ROOT / "src" / "drama3_optimized_engine.py"
RAW_DIR = PHASE1A_DIR / "raw"

EXPECTED_PROD_SHA = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_S4A_SHA = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
PROMPT_TEXT = "Hello world!"
SEED = 42

_LIBC = ctypes.CDLL("libc.so.6")


def get_cur_cpu() -> int:
    try:
        return int(_LIBC.sched_getcpu())
    except Exception:
        return -1

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_hashes() -> dict[str, str]:
    h = {
        "src_drama3_optimized_engine.py": sha256_file(PROD_ENGINE_PATH),
        "s4a_immutable_backup.py": sha256_file(S4A_BACKUP_PATH),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
    }
    assert h["src_drama3_optimized_engine.py"] == EXPECTED_PROD_SHA, h
    assert h["s4a_immutable_backup.py"] == EXPECTED_S4A_SHA, h
    assert h["src_inference.py"] == EXPECTED_INF_SHA, h
    assert h["src_dac_codec.py"] == EXPECTED_DAC_SHA, h
    return h


def read_per_core_stat() -> dict[str, tuple[int, int]]:
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        k = parts[0]
        if k == "cpu" or (k.startswith("cpu") and k[3:].isdigit()):
            vals = [int(x) for x in parts[1:9]]
            out[k] = (vals[3] + vals[4], sum(vals))
    return out


def core_util_pct(pre: dict[str, tuple[int, int]], post: dict[str, tuple[int, int]]) -> dict[str, float]:
    res = {}
    for k in pre:
        if k in post:
            di = post[k][0] - pre[k][0]
            dt = max(1, post[k][1] - pre[k][1])
            res[k] = round(100.0 * (1.0 - di / dt), 2)
    return res


def read_self_status() -> dict:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        v = rest.strip()
        if k in ("VmRSS", "VmHWM", "VmSwap", "VmPin"):
            out[k + "_MiB"] = round(int(v.split()[0]) / 1024.0, 2)
        elif k in ("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches", "Threads"):
            out[k] = int(v)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgsteal_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def read_meminfo() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "AnonPages", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "reads_merged": int(parts[4]),
                "read_sectors": int(parts[5]),
                "read_ticks_ms": int(parts[6]),
                "writes_completed": int(parts[7]),
                "write_sectors": int(parts[9]),
                "io_ticks_ms": int(parts[12]),
                "time_in_queue_ms": int(parts[13]),
            }
    raise RuntimeError(f"diskstats {dev} not found")


def probe_gpu_full() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in raw.split(",")]
    return {
        "util_gpu_pct": float(p[0]),
        "util_mem_pct": float(p[1]),
        "vram_used_mib": float(p[2]),
        "temp_c": float(p[4]),
        "power_w": float(p[5]),
        "sm_clock_mhz": float(p[6]),
        "mem_clock_mhz": float(p[7]),
        "pcie_gen_cur": int(p[8]),
        "pcie_width_cur": int(p[9]),
        "throttle_reasons": p[10],
    }


def pcts(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "sum": round(float(arr.sum()), 3),
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(arr.max()), 3),
    }


def run_mode(mode: str, out_json: Path) -> None:
    verify_hashes()
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    ds_pre = read_diskstats()
    cpu_pre = read_per_core_stat()
    st_pre = read_self_status()
    t_cpu_proc_pre = time.process_time()

    apply_accepted_cpu_runtime()
    audit_events = mode == "cuda_events"

    # Setup mode-specific read-only wrappers
    io_records: list[dict] = []
    worker_intervals: list[tuple[str, float, float, int]] = []  # (phase, t0, t1, cpu_id)
    io_lock = threading.Lock()
    current_phase = {"name": "init"}
    dense_calls: list[dict] = []
    admit_d2d_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
    admit_cpu_s = {"pf": 0.0, "ar": 0.0}
    lookup_cpu_s = {"pf": 0.0, "ar": 0.0}

    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=audit_events, audit_invariants=False)
    init_s = time.perf_counter() - t_init0

    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160

    snap = {"pf": None, "ar": None, "res_after_close": -1}
    orig_reset = engine.reset_stats
    orig_close = engine.close
    orig_forward_bb = engine.forward_backbone
    orig_prefill_tower = engine.prefill_tower
    orig_decode_frame = engine.decode_frame

    def _on_reset() -> None:
        if vc.step_counter > 0 and snap["pf"] is None:
            snap["pf"] = {
                "hits": int(vc.hits), "misses": int(vc.misses), "admissions": int(vc.admissions),
                "evictions": int(vc.evictions), "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
                "audio_decoder_s": round(float(engine.audio_decoder_s), 4),
                "bytes_h2d": int(engine.bytes_h2d), "h2d_calls": int(engine.h2d_calls),
                "bytes_ssd_logical": int(engine.bytes_ssd_logical),
                "pinned_acquires": int(engine.pinned_slot_acquires),
                "pinned_ready_imm": int(engine.pinned_slot_ready_immediately),
                "pinned_sync_waits": int(engine.pinned_slot_sync_waits),
                "pinned_wait_s": round(float(engine.pinned_slot_wait_s), 5),
                "s4a_max_pinned_in_use": int(engine.s4a_max_pinned_in_use),
                "s4a_prefill_lookahead_submitted": int(engine.s4a_prefill_lookahead_submitted),
                "s4a_prefill_chunks": int(engine.s4a_prefill_chunks),
                "s4a_prefill_miss_units": int(engine.s4a_prefill_miss_units),
            }
            current_phase["name"] = "ar_bb"
        orig_reset()

    def _on_close() -> None:
        if snap["ar"] is None:
            snap["ar"] = {
                "hits": int(vc.hits), "misses": int(vc.misses), "admissions": int(vc.admissions),
                "evictions": int(vc.evictions), "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
                "audio_decoder_s": round(float(engine.audio_decoder_s), 4),
                "positions_sync_s": round(float(engine.positions_sync_s), 5),
                "top_idx_sync_s": round(float(engine.top_idx_sync_s), 5),
                "bytes_h2d": int(engine.bytes_h2d), "h2d_calls": int(engine.h2d_calls),
                "bytes_ssd_logical": int(engine.bytes_ssd_logical),
                "pinned_acquires": int(engine.pinned_slot_acquires),
                "pinned_ready_imm": int(engine.pinned_slot_ready_immediately),
                "pinned_sync_waits": int(engine.pinned_slot_sync_waits),
                "pinned_wait_s": round(float(engine.pinned_slot_wait_s), 5),
                "ooo_dispatched_before_idx0": int(engine.ooo_dispatched_before_idx0),
                "layers_with_ooo": int(engine.layers_with_ooo),
                "resident_end": int(vc.resident_count()),
            }
        orig_close()
        snap["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _on_reset  # type: ignore[method-assign]
    engine.close = _on_close  # type: ignore[method-assign]

    # Phase tracking wrappers (frames shape is [seq_len, 11])
    def _wrap_fb(frames, positions, state, pos_int=None):
        prev = current_phase["name"]
        current_phase["name"] = "ar_bb" if int(frames.shape[0]) == 1 else "pf_bb"
        try:
            return orig_forward_bb(frames, positions, state, pos_int=pos_int)
        finally:
            current_phase["name"] = prev

    def _wrap_pt(*a, **kw):
        prev = current_phase["name"]
        current_phase["name"] = "pf_tower"
        try:
            return orig_prefill_tower(*a, **kw)
        finally:
            current_phase["name"] = prev

    def _wrap_df(*a, **kw):
        prev = current_phase["name"]
        current_phase["name"] = "ar_decode"
        try:
            return orig_decode_frame(*a, **kw)
        finally:
            current_phase["name"] = prev

    engine.forward_backbone = _wrap_fb  # type: ignore[method-assign]
    engine.prefill_tower = _wrap_pt  # type: ignore[method-assign]
    engine.decode_frame = _wrap_df  # type: ignore[method-assign]

    if mode == "io_trace":
        rdr = engine.reader
        orig_read_tensor_cpu = rdr.read_tensor_cpu
        orig_read_rows_cpu = rdr.read_rows_cpu
        orig_read_expert = rdr.read_expert_into_slot

        def _w_tensor_cpu(name: str):
            fd, off, nb, dt, shape = rdr.tensor_locs[name]
            t0 = time.perf_counter()
            out = orig_read_tensor_cpu(name)
            dt_us = (time.perf_counter() - t0) * 1e6
            with io_lock:
                io_records.append({
                    "phase": current_phase["name"], "kind": "dense", "fd": fd, "off": off,
                    "nb": nb, "dur_us": dt_us, "cpu": get_cur_cpu(),
                })
                dense_calls.append({"phase": current_phase["name"], "name": name, "nb": nb, "dur_us": round(dt_us, 2)})
            return out

        def _w_rows_cpu(name: str, row_ids: list[int]):
            t0 = time.perf_counter()
            out = orig_read_rows_cpu(name, row_ids)
            dt_us = (time.perf_counter() - t0) * 1e6
            with io_lock:
                io_records.append({
                    "phase": current_phase["name"], "kind": "rows", "fd": rdr.tensor_locs[name][0],
                    "off": rdr.tensor_locs[name][1], "nb": int(out.numel() * out.element_size()),
                    "dur_us": dt_us, "cpu": get_cur_cpu(),
                })
            return out

        def _w_expert(ep: str, slot):
            ph = current_phase["name"]
            locs = rdr.expert_locs[ep]
            w_t0 = time.perf_counter()
            c_t0 = time.thread_time_ns()
            cpu_start = get_cur_cpu()
            recs = []
            for idx, ((fd, off, nb), mv) in enumerate(zip(locs, slot.mvs)):
                st = time.perf_counter()
                got = os.preadv(fd, [mv], off)
                du = (time.perf_counter() - st) * 1e6
                if got != nb:
                    raise IOError(f"Short expert preadv for {ep}: {got} != {nb}")
                recs.append({
                    "phase": ph, "kind": "expert_w" if idx < 3 else "expert_s",
                    "fd": fd, "off": off, "nb": nb, "dur_us": du, "cpu": get_cur_cpu(),
                })
            c_t1 = time.thread_time_ns()
            w_t1 = time.perf_counter()
            with io_lock:
                io_records.extend(recs)
                worker_intervals.append((ph, w_t0, w_t1, cpu_start, (c_t1 - c_t0) / 1e6))

        rdr.read_tensor_cpu = _w_tensor_cpu  # type: ignore[method-assign]
        rdr.read_rows_cpu = _w_rows_cpu  # type: ignore[method-assign]
        rdr.read_expert_into_slot = _w_expert  # type: ignore[method-assign]
        # Note: PromotedDrama3Engine.__init__ installs lockless telemetry binding orig_read,
        # so wrap engine.executor.submit as well to route expert reads through _w_expert.
        if hasattr(engine, "_exp6_thread_records") and engine.executor is not None:
            from concurrent.futures import ThreadPoolExecutor
            orig_submit_method = ThreadPoolExecutor.submit

            def _submit_traced(fn, ep: str, slot):
                return orig_submit_method(engine.executor, _w_expert, ep, slot)

            engine.executor.submit = _submit_traced  # type: ignore[assignment]

    if mode == "cuda_events":
        orig_lookup = vc.lookup
        orig_admit = vc.maybe_admit
        orig_ev_copy = vc._record_copy if hasattr(vc, "_record_copy") else None

        def _w_lookup(key):
            t0 = time.perf_counter()
            res = orig_lookup(key)
            dt = time.perf_counter() - t0
            ph = "pf" if current_phase["name"] == "pf_bb" else "ar"
            lookup_cpu_s[ph] += dt
            return res

        def _w_admit(key, buf):
            t0 = time.perf_counter()
            prev_adm = vc.admissions
            stream = torch.cuda.current_stream(engine.device)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(stream)
            orig_admit(key, buf)
            e1.record(stream)
            dt = time.perf_counter() - t0
            ph = "pf" if current_phase["name"] == "pf_bb" else "ar"
            admit_cpu_s[ph] += dt
            if vc.admissions > prev_adm:
                admit_d2d_events.append((ph, e0, e1))

        vc.lookup = _w_lookup  # type: ignore[method-assign]
        vc.maybe_admit = _w_admit  # type: ignore[method-assign]

    # Periodic lightweight mid-run GPU/PCIe probe (every 5s)
    mid_gpu_samples = []
    stop_ev = threading.Event()

    def _sampler() -> None:
        t0 = time.perf_counter()
        while not stop_ev.wait(4.0):
            try:
                gp = probe_gpu_full()
                gp["elapsed_s"] = round(time.perf_counter() - t0, 2)
                mid_gpu_samples.append(gp)
            except Exception:
                pass

    sth = threading.Thread(target=_sampler, daemon=True)
    sth.start()

    tmp_wav = RAW_DIR / f"{mode}.wav"
    extra_prof = {}
    try:
        if mode == "cpu_profile":
            pr = cProfile.Profile()
            pr.enable()
            res = engine.generate(PROMPT_TEXT, out_wav=tmp_wav, seed=SEED)
            pr.disable()
            ps = pstats.Stats(pr).sort_stats("tottime")
            top_self = []
            for fn, (cc, nc, tt, ct, callers) in sorted(ps.stats.items(), key=lambda kv: -kv[1][2])[:35]:
                top_self.append({
                    "func": f"{fn[0]}:{fn[1]}:{fn[2]}", "ncalls": nc, "tottime_s": round(tt, 4), "cumtime_s": round(ct, 4),
                })
            top_cum = []
            for fn, (cc, nc, tt, ct, callers) in sorted(ps.stats.items(), key=lambda kv: -kv[1][3])[:35]:
                top_cum.append({
                    "func": f"{fn[0]}:{fn[1]}:{fn[2]}", "ncalls": nc, "tottime_s": round(tt, 4), "cumtime_s": round(ct, 4),
                })
            extra_prof = {"cprofile_top_self": top_self, "cprofile_top_cum": top_cum}
        elif mode == "torch_profile":
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as prof:
                res = engine.generate(PROMPT_TEXT, out_wav=tmp_wav, seed=SEED)
            ka = prof.key_averages()
            top_cuda = []
            total_cuda_us = 0.0
            total_cpu_us = 0.0
            total_cuda_launches = 0
            for evt in sorted(ka, key=lambda e: -getattr(e, "self_device_time_total", 0.0)):
                dt = float(getattr(evt, "self_device_time_total", 0.0))
                ct = float(getattr(evt, "self_cpu_time_total", 0.0))
                total_cuda_us += dt
                total_cpu_us += ct
                if dt > 0:
                    total_cuda_launches += int(evt.count)
                    if len(top_cuda) < 35:
                        top_cuda.append({
                            "name": evt.key[:90],
                            "count": int(evt.count),
                            "self_cuda_ms": round(dt / 1000.0, 3),
                            "avg_cuda_us": round(dt / max(1, evt.count), 2),
                            "self_cpu_ms": round(ct / 1000.0, 3),
                        })
            top_cpu_ops = []
            for evt in sorted(ka, key=lambda e: -getattr(e, "self_cpu_time_total", 0.0))[:25]:
                top_cpu_ops.append({
                    "name": evt.key[:90],
                    "count": int(evt.count),
                    "self_cpu_ms": round(float(evt.self_cpu_time_total) / 1000.0, 3),
                    "cuda_ms": round(float(getattr(evt, "device_time_total", 0.0)) / 1000.0, 3),
                })
            extra_prof = {
                "total_cuda_kernel_self_ms": round(total_cuda_us / 1000.0, 3),
                "total_cpu_op_self_ms": round(total_cpu_us / 1000.0, 3),
                "total_cuda_kernel_launches": total_cuda_launches,
                "top_cuda_kernels": top_cuda,
                "top_cpu_ops": top_cpu_ops,
            }
        else:
            res = engine.generate(PROMPT_TEXT, out_wav=tmp_wav, seed=SEED)
    finally:
        stop_ev.set()
        sth.join(timeout=2.0)

    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)
    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and wav_sha == EXPECTED_WAV_SHA
    assert snap["res_after_close"] == 0

    t_cpu_proc_post = time.process_time()
    st_post = read_self_status()
    cpu_post = read_per_core_stat()
    ds_post = read_diskstats()
    vm_post = read_vmstat()
    mem_post = read_meminfo()
    verify_hashes()

    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_tail_s = e2e_s - prefill_s - ar_s
    nvme_read_sectors = ds_post["read_sectors"] - ds_pre["read_sectors"]
    nvme_read_mib = round((nvme_read_sectors * 512.0) / (1024.0 ** 2), 2)
    nvme_io_ticks_ms = int(ds_post["io_ticks_ms"] - ds_pre["io_ticks_ms"])
    nvme_reqs = int(ds_post["reads_completed"] - ds_pre["reads_completed"])

    # Aggregate io_trace metrics if collected
    if mode == "io_trace":
        by_bucket = defaultdict(list)
        align_4k = Counter()
        align_512 = Counter()
        shard_jumps = defaultdict(list)
        last_off = {}
        back_jumps = defaultdict(int)
        for r in io_records:
            by_bucket[(r["phase"], r["kind"])].append(r["dur_us"])
            if r["off"] % 4096 == 0:
                align_4k[r["kind"]] += 1
            if r["off"] % 512 == 0:
                align_512[r["kind"]] += 1
            key = (r["phase"], r["fd"])
            if key in last_off:
                d = r["off"] - last_off[key]
                shard_jumps[r["phase"]].append(abs(d))
                if d < 0:
                    back_jumps[r["phase"]] += 1
            last_off[key] = r["off"] + r["nb"]

        # Worker concurrency stats per phase
        worker_stats = {}
        for ph in ("pf_bb", "ar_bb"):
            ivs = [(t0, t1, c, cpu_ms) for (p, t0, t1, c, cpu_ms) in worker_intervals if p == ph]
            if not ivs:
                continue
            cpu_counts = Counter(c for _, _, c, _ in ivs)
            events = []
            for t0, t1, _, _ in ivs:
                events.append((t0, 1))
                events.append((t1, -1))
            events.sort()
            active = 0
            prev_t = events[0][0]
            busy_t = 0.0
            hist = defaultdict(float)
            for t, delta in events:
                if active > 0:
                    dt = t - prev_t
                    busy_t += dt
                    hist[min(4, active)] += dt
                active += delta
                prev_t = t
            cum_worker_s = sum(t1 - t0 for t0, t1, _, _ in ivs)
            cum_worker_cpu_s = sum(cpu_ms for _, _, _, cpu_ms in ivs) / 1000.0
            worker_stats[ph] = {
                "tasks": len(ivs),
                "cum_worker_exec_s": round(cum_worker_s, 4),
                "cum_worker_cpu_s": round(cum_worker_cpu_s, 4),
                "makespan_busy_s": round(busy_t, 4),
                "effective_concurrency": round(cum_worker_s / max(1e-6, busy_t), 3),
                "pct_active_4": round(100.0 * hist[4] / max(1e-6, busy_t), 2),
                "pct_active_3": round(100.0 * hist[3] / max(1e-6, busy_t), 2),
                "pct_active_2": round(100.0 * hist[2] / max(1e-6, busy_t), 2),
                "pct_active_1": round(100.0 * hist[1] / max(1e-6, busy_t), 2),
                "worker_cpu_dist": {str(k): int(v) for k, v in sorted(cpu_counts.items())},
            }

        extra_prof = {
            "total_syscalls": len(io_records),
            "align_4k_counts": dict(align_4k),
            "align_512_counts": dict(align_512),
            "latency_us_by_phase_kind": {f"{k[0]}:{k[1]}": pcts(v) for k, v in sorted(by_bucket.items())},
            "latency_buckets_1MiB_ar_bb": {
                "lt_50us": sum(1 for r in io_records if r["phase"] == "ar_bb" and r["kind"] == "expert_w" and r["dur_us"] < 50),
                "50us_1ms": sum(1 for r in io_records if r["phase"] == "ar_bb" and r["kind"] == "expert_w" and 50 <= r["dur_us"] < 1000),
                "1ms_5ms": sum(1 for r in io_records if r["phase"] == "ar_bb" and r["kind"] == "expert_w" and 1000 <= r["dur_us"] < 5000),
                "ge_5ms": sum(1 for r in io_records if r["phase"] == "ar_bb" and r["kind"] == "expert_w" and r["dur_us"] >= 5000),
            },
            "latency_buckets_1MiB_pf_bb": {
                "lt_50us": sum(1 for r in io_records if r["phase"] == "pf_bb" and r["kind"] == "expert_w" and r["dur_us"] < 50),
                "50us_1ms": sum(1 for r in io_records if r["phase"] == "pf_bb" and r["kind"] == "expert_w" and 50 <= r["dur_us"] < 1000),
                "1ms_5ms": sum(1 for r in io_records if r["phase"] == "pf_bb" and r["kind"] == "expert_w" and 1000 <= r["dur_us"] < 5000),
                "ge_5ms": sum(1 for r in io_records if r["phase"] == "pf_bb" and r["kind"] == "expert_w" and r["dur_us"] >= 5000),
            },
            "within_shard_jump_mib": {
                ph: pcts([x / (1024.0 ** 2) for x in vals]) for ph, vals in shard_jumps.items()
            },
            "backward_jumps": dict(back_jumps),
            "worker_concurrency": worker_stats,
            "top_dense_phases": {
                ph: round(sum(d["dur_us"] for d in dense_calls if d["phase"] == ph) / 1e6, 4)
                for ph in ("init", "pf_bb", "pf_tower", "ar_bb", "ar_decode")
            },
        }

    if mode == "cuda_events":
        torch.cuda.synchronize(engine.device)
        pf_h2d_ms = [e0.elapsed_time(e1) for (e0, e1) in engine.prefill_copy_dma_events]
        ar_h2d_ms = [e0.elapsed_time(e1) for (e0, e1) in engine.copy_dma_events]
        pf_d2d_ms = [e0.elapsed_time(e1) for (ph, e0, e1) in admit_d2d_events if ph == "pf"]
        ar_d2d_ms = [e0.elapsed_time(e1) for (ph, e0, e1) in admit_d2d_events if ph == "ar"]
        extra_prof = {
            "prefill_h2d_dma_ms": pcts(pf_h2d_ms),
            "ar_h2d_dma_ms": pcts(ar_h2d_ms),
            "ar_h2d_effective_gbps": round(
                (len(ar_h2d_ms) * 3146496 / 1e9) / max(1e-6, sum(ar_h2d_ms) / 1000.0), 3
            ),
            "pf_d2d_dma_ms": pcts(pf_d2d_ms),
            "ar_d2d_dma_ms": pcts(ar_d2d_ms),
            "lookup_cpu_s": {k: round(v, 4) for k, v in lookup_cpu_s.items()},
            "admit_cpu_s": {k: round(v, 4) for k, v in admit_cpu_s.items()},
        }

    payload = {
        "mode": mode,
        "hashes": verify_hashes(),
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_tail_s, 4),
            "e2e_s": round(e2e_s, 4),
            "proc_cpu_time_s": round(t_cpu_proc_post - t_cpu_proc_pre, 4),
            "pf_expert_io_wait_s": snap["pf"]["expert_io_wait_s"],
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
            "ar_expert_compute_enqueue_s": snap["ar"]["expert_compute_enqueue_s"],
            "ar_audio_decoder_s": snap["ar"]["audio_decoder_s"],
            "ar_top_idx_sync_s": snap["ar"]["top_idx_sync_s"],
            "ar_positions_sync_s": snap["ar"]["positions_sync_s"],
        },
        "cache": {"pf": snap["pf"], "ar": snap["ar"]},
        "nvme": {
            "read_mib": nvme_read_mib,
            "reads_completed": nvme_reqs,
            "avg_req_kib": round((nvme_read_sectors * 0.5) / max(1, nvme_reqs), 2),
            "io_ticks_ms": nvme_io_ticks_ms,
            "rd_ticks_ms": int(ds_post["read_ticks_ms"] - ds_pre["read_ticks_ms"]),
            "bw_over_io_ticks_mbs": round(nvme_read_mib / max(0.001, nvme_io_ticks_ms / 1000.0), 2),
            "avg_qd_approx": round((ds_post["time_in_queue_ms"] - ds_pre["time_in_queue_ms"]) / max(1, nvme_io_ticks_ms), 2),
        },
        "cpu_core_util_pct": core_util_pct(cpu_pre, cpu_post),
        "context_switches": {
            "voluntary": st_post["voluntary_ctxt_switches"] - st_pre["voluntary_ctxt_switches"],
            "nonvoluntary": st_post["nonvoluntary_ctxt_switches"] - st_pre["nonvoluntary_ctxt_switches"],
        },
        "vram": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - float(res["peak_ar_reserved_mib"]), 2),
        },
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "vmstat_deltas": {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre},
        "mid_gpu_samples": mid_gpu_samples,
        "profile": extra_prof,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[{mode}] e2e={e2e_s:.4f}s pf={prefill_s:.4f}s ar={ar_s:.4f}s dac={dac_tail_s:.4f}s "
        f"ar_io={snap['ar']['expert_io_wait_s']:.4f}s nvme={nvme_read_mib:.1f}MiB "
        f"pswpout={payload['vmstat_deltas']['pswpout']} pgmaj={payload['vmstat_deltas']['pgmajfault']}",
        flush=True,
    )


def run_suite() -> None:
    verify_hashes()
    script = str(Path(__file__).resolve())
    for m in ("uninstrumented", "io_trace", "cuda_events", "cpu_profile", "torch_profile"):
        subprocess.run([sys.executable, script, "--mode", m], check=True)
        time.sleep(2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--mode")
    args = ap.parse_args()
    if args.mode:
        run_mode(args.mode, RAW_DIR / f"mode_{args.mode}.json")
    elif args.suite:
        run_suite()
    else:
        ap.error("Specify --suite or --mode")


if __name__ == "__main__":
    main()
