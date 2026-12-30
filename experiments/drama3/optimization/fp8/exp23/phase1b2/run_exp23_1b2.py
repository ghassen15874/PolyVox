"""Experiment 23.1B-2 — Phase 3 Correctness/Safety & Phase 4 Controlled Benchmark."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PHASE1B2_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE1B2_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"
PROD_PATH = REPO_ROOT / "src" / "drama3_optimized_engine.py"
S4A_BACKUP_PATH = REPO_ROOT / "experiments" / "exp22" / "phase9_isolated" / "promotion" / "drama3_optimized_engine.s4a_backup.py"
CAND_PATH = PHASE1B2_DIR / "exp23_1b2_candidate.py"
RAW_DIR = PHASE1B2_DIR / "raw_runs"

EXPECTED_PROD_SHA = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_S4A_SHA = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
PROMPT_TEXT = "Hello world!"
SEED = 42
PAIR_ORDERS = ["AB", "BA", "BA", "AB", "AB", "BA"]  # A = Comb17, B = Coalesced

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
        "src_drama3_optimized_engine.py": sha256_file(PROD_PATH),
        "s4a_immutable_backup.py": sha256_file(S4A_BACKUP_PATH),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
        "candidate_exp23_1b2.py": sha256_file(CAND_PATH),
    }
    assert h["src_drama3_optimized_engine.py"] == EXPECTED_PROD_SHA, h
    assert h["s4a_immutable_backup.py"] == EXPECTED_S4A_SHA, h
    assert h["src_inference.py"] == EXPECTED_INF_SHA, h
    assert h["src_dac_codec.py"] == EXPECTED_DAC_SHA, h
    return h


def read_meminfo() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "AnonPages", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgsteal_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def read_vm_status_mib() -> dict[str, float]:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmSwap"):
            out[k + "_MiB"] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    return out


def read_self_ctxt() -> dict[str, int]:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches"):
            out[k] = int(rest.strip())
    return out


def read_cpu_stat() -> tuple[int, int]:
    parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in parts[:8]]
    return vals[3] + vals[4], sum(vals)


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "read_sectors": int(parts[5]),
                "read_ticks_ms": int(parts[6]),
                "io_ticks_ms": int(parts[12]),
                "time_in_queue_ms": int(parts[13]),
            }
    raise RuntimeError(f"diskstats {dev} not found")


def probe_gpu() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in raw.split(",")]
    return {
        "util_gpu_pct": float(p[0]),
        "util_mem_pct": float(p[1]),
        "vram_used_mib": float(p[2]),
        "temp_c": float(p[3]),
        "power_w": float(p[4]),
        "sm_clock_mhz": float(p[5]),
        "throttle_reasons": p[6],
    }


def worker_phase3_bytes_and_faults() -> None:
    """Validate byte-for-byte tensor equality across all shards + partial-read/exception/cleanup safety."""
    verify_hashes()
    from src.drama3_optimized_engine import apply_accepted_cpu_runtime
    from experiments.optimization.async_io.direct_pread_async_engine import DirectSafetensorsReader, ExpertPinnedSlot
    from experiments.exp23.phase1b2.exp23_1b2_candidate import Exp23CoalescedExpertEngine

    apply_accepted_cpu_runtime()
    orig_rdr = DirectSafetensorsReader(MODEL_DIR)
    cand_eng = Exp23CoalescedExpertEngine(MODEL_DIR, audit_events=False, audit_invariants=False)
    slot_orig = ExpertPinnedSlot()
    slot_cand = ExpertPinnedSlot()

    # Sample 40 experts spanning all 40 layers and multiple expert IDs (verified across shards)
    sample_eps = [f"model.language_model.layers.{lid}.mlp.experts.{(lid * 37) % 256}" for lid in range(40)]
    for ep in sample_eps:
        slot_orig.buf.zero_()
        slot_cand.buf.fill_(0xA5)
        orig_rdr.read_expert_into_slot(ep, slot_orig)
        cand_eng.reader.read_expert_into_slot(ep, slot_cand)
        assert torch.equal(slot_orig.buf, slot_cand.buf), f"Byte mismatch on {ep}"

    # Verify partial-read / short preadv error handling (weights and scales separately)
    orig_preadv = os.preadv
    caught_short_w = False
    try:
        def _short_w_preadv(fd, buffers, offset):
            return 128 if len(buffers) == 3 and sum(len(b) for b in buffers) > 10000 else orig_preadv(fd, buffers, offset)
        os.preadv = _short_w_preadv  # type: ignore[assignment]
        cand_eng.reader.read_expert_into_slot(sample_eps[0], slot_cand)
    except IOError as exc:
        caught_short_w = "Short coalesced expert weight preadv" in str(exc)
    finally:
        os.preadv = orig_preadv

    caught_short_s = False
    try:
        def _short_s_preadv(fd, buffers, offset):
            return 64 if len(buffers) == 3 and sum(len(b) for b in buffers) == 768 else orig_preadv(fd, buffers, offset)
        os.preadv = _short_s_preadv  # type: ignore[assignment]
        cand_eng.reader.read_expert_into_slot(sample_eps[0], slot_cand)
    except IOError as exc:
        caught_short_s = "Short coalesced expert scale preadv" in str(exc)
    finally:
        os.preadv = orig_preadv

    assert caught_short_w and caught_short_s
    orig_rdr.close()
    cand_eng.close()
    del cand_eng
    gc.collect()
    torch.cuda.empty_cache()

    # Worker exception propagation & pinned/cache cleanup during generate() fault
    eng_fault = Exp23CoalescedExpertEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
    orig_re = eng_fault.reader.read_expert_into_slot
    orig_exec_submit = eng_fault.executor.submit
    calls = {"n": 0}

    def _fault_read(ep, sl):
        calls["n"] += 1
        if calls["n"] == 15:
            raise IOError("Injected Phase 3 coalesced worker fault!")
        return orig_re(ep, sl)

    eng_fault.reader.read_expert_into_slot = _fault_read  # type: ignore[method-assign]
    # Note timed_worker captured orig_re earlier, so wrap _exp6 or executor.submit cleanly
    from concurrent.futures import ThreadPoolExecutor
    def _wrap_submit(fn, ep, sl):
        return ThreadPoolExecutor.submit(eng_fault.executor, _fault_read, ep, sl)
    eng_fault.executor.submit = _wrap_submit  # type: ignore[method-assign]

    pinned_before_close = -1
    orig_close = eng_fault.close
    def _snap_close():
        nonlocal pinned_before_close
        pinned_before_close = len(eng_fault.free_pinned)
        orig_close()
    eng_fault.close = _snap_close  # type: ignore[method-assign]

    caught_worker = False
    try:
        eng_fault.generate(PROMPT_TEXT, out_wav=RAW_DIR / "tmp_fault.wav", seed=SEED)
    except IOError as exc:
        caught_worker = "Injected Phase 3 coalesced worker fault" in str(exc)
    finally:
        eng_fault.close()
        torch.cuda.empty_cache()

    assert caught_worker and pinned_before_close == 24 and eng_fault.vram_cache.resident_count() == 0
    payload = {
        "sampled_experts_byte_exact": len(sample_eps),
        "short_weight_preadv_caught": caught_short_w,
        "short_scale_preadv_caught": caught_short_s,
        "worker_fault_propagated": caught_worker,
        "pinned_restored_before_close": pinned_before_close,
        "cache_resident_after_close": eng_fault.vram_cache.resident_count(),
        "hashes": verify_hashes(),
    }
    (PHASE1B2_DIR / "phase3_fault_and_bytes.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[PHASE3 BYTES & FAULT] PASSED:", json.dumps(payload))


def worker_phase3_repeat() -> None:
    """Validate repeated E2E parity, thread cleanup, and zero memory growth."""
    verify_hashes()
    from src.drama3_optimized_engine import apply_accepted_cpu_runtime
    from experiments.exp23.phase1b2.exp23_1b2_candidate import Exp23CoalescedExpertEngine

    apply_accepted_cpu_runtime()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    threads_before = threading.active_count()
    runs = []
    for r_idx in range(1, 3):
        wav = RAW_DIR / f"phase3_cand_repeat_{r_idx}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        eng = Exp23CoalescedExpertEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
        res = eng.generate(PROMPT_TEXT, out_wav=wav, seed=SEED)
        wav_sha = sha256_file(wav)
        wav.unlink(missing_ok=True)
        frames_t = res["frames"].cpu()
        assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
        assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA
        assert eng.vram_cache.resident_count() == 0
        torch.cuda.synchronize(eng.device)
        runs.append({
            "repeat_idx": r_idx,
            "tokens": 319,
            "frames": 29,
            "natural_eos": True,
            "wav_sha256": wav_sha,
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "post_close_alloc_mib": round(torch.cuda.memory_allocated(eng.device) / (1024.0 ** 2), 3),
            "post_close_reserved_mib": round(torch.cuda.memory_reserved(eng.device) / (1024.0 ** 2), 3),
            "active_threads": threading.active_count(),
        })
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    threads_after = threading.active_count()
    assert runs[0]["post_close_alloc_mib"] == runs[1]["post_close_alloc_mib"]
    assert threads_after <= threads_before + 1
    out = {"threads_before": threads_before, "threads_after": threads_after, "runs": runs, "hashes": verify_hashes()}
    (PHASE1B2_DIR / "phase3_parity_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("[PHASE3 PARITY] PASSED:", json.dumps(out))


def worker_trace_syscalls(variant: str) -> None:
    """Separate labeled diagnostic run measuring preadv syscall count, latency buckets & worker QD."""
    verify_hashes()
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from experiments.exp23.phase1b2.exp23_1b2_candidate import Exp23CoalescedExpertEngine
    from concurrent.futures import ThreadPoolExecutor

    Cls = PromotedDrama3Engine if variant == "Comb17" else Exp23CoalescedExpertEngine
    apply_accepted_cpu_runtime()
    eng = Cls(MODEL_DIR, audit_events=False, audit_invariants=False)

    orig_read_ex = eng.reader.read_expert_into_slot
    orig_preadv = os.preadv
    lock = threading.Lock()
    w_durs_us = []
    s_durs_us = []
    task_ivs = []
    phase = {"p": "pf"}
    orig_reset = eng.reset_stats
    def _on_res():
        if eng.vram_cache.step_counter > 0:
            phase["p"] = "ar"
        orig_reset()
    eng.reset_stats = _on_res  # type: ignore[method-assign]

    def _traced_re(ep, slot):
        t0 = time.perf_counter()
        cur_p = phase["p"]
        # Measure inner os.preadv durations via thread-local or per-call wrapper
        orig_read_ex(ep, slot)
        t1 = time.perf_counter()
        with lock:
            task_ivs.append((cur_p, t0, t1))

    def _traced_preadv(fd, iovs, off):
        st = time.perf_counter()
        got = orig_preadv(fd, iovs, off)
        du = (time.perf_counter() - st) * 1e6
        tot = sum(len(x) for x in iovs)
        with lock:
            if tot >= 1048576:
                w_durs_us.append((phase["p"], du))
            else:
                s_durs_us.append((phase["p"], du))
        return got

    os.preadv = _traced_preadv  # type: ignore[assignment]
    eng.executor.submit = lambda fn, ep, sl: ThreadPoolExecutor.submit(eng.executor, _traced_re, ep, sl)  # type: ignore[method-assign]
    ds0 = read_diskstats()
    try:
        res = eng.generate(PROMPT_TEXT, out_wav=RAW_DIR / f"diag_{variant}.wav", seed=SEED)
    finally:
        os.preadv = orig_preadv
        (RAW_DIR / f"diag_{variant}.wav").unlink(missing_ok=True)
    ds1 = read_diskstats()

    def pct(xs):
        arr = np.asarray(xs, dtype=np.float64)
        return {"n": len(xs), "sum_s": round(float(arr.sum()/1e6), 4), "p50_us": round(float(np.percentile(arr, 50)), 2),
                "mean_us": round(float(arr.mean()), 2), "p95_us": round(float(np.percentile(arr, 95)), 2), "p99_us": round(float(np.percentile(arr, 99)), 2)} if len(xs) else {"n": 0}

    out = {
        "variant": variant,
        "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        "expert_weight_preadv_pf": pct([d for p, d in w_durs_us if p == "pf"]),
        "expert_weight_preadv_ar": pct([d for p, d in w_durs_us if p == "ar"]),
        "expert_scale_preadv_all": pct([d for _, d in s_durs_us]),
        "nvme_read_mib": round(((ds1["read_sectors"] - ds0["read_sectors"]) * 512.0) / (1024.0 ** 2), 2),
        "avg_qd": round((ds1["time_in_queue_ms"] - ds0["time_in_queue_ms"]) / max(1, ds1["io_ticks_ms"] - ds0["io_ticks_ms"]), 2),
    }
    (PHASE1B2_DIR / f"diag_syscall_{variant}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[DIAG {variant}]", json.dumps(out))


def worker_bench(variant: str, run_tag: str, mode: str, out_json: Path) -> None:
    verify_hashes()
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from experiments.exp23.phase1b2.exp23_1b2_candidate import Exp23CoalescedExpertEngine

    Cls = PromotedDrama3Engine if variant == "Comb17" else Exp23CoalescedExpertEngine
    apply_accepted_cpu_runtime()

    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    ds_pre = read_diskstats()
    idle0, tot0 = read_cpu_stat()
    ctx0 = read_self_ctxt()
    cpu_proc0 = time.process_time()
    gpu_pre = probe_gpu()

    t_init0 = time.perf_counter()
    engine = Cls(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0
    assert engine.vram_cache.policy == "hybrid_comb17" and engine.vram_cache.cap == 160

    snap = {"pf": None, "ar": None, "res_after_close": -1}
    orig_reset, orig_close = engine.reset_stats, engine.close
    def _on_res():
        if engine.vram_cache.step_counter > 0 and snap["pf"] is None:
            snap["pf"] = {"hits": int(engine.vram_cache.hits), "misses": int(engine.vram_cache.misses), "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4)}
        orig_reset()
    def _on_cls():
        if snap["ar"] is None:
            snap["ar"] = {"hits": int(engine.vram_cache.hits), "misses": int(engine.vram_cache.misses), "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4)}
        orig_close()
        snap["res_after_close"] = int(engine.vram_cache.resident_count())
    engine.reset_stats, engine.close = _on_res, _on_cls  # type: ignore[method-assign]

    gpu_samples = []
    stop_ev = threading.Event()
    def _gs():
        while not stop_ev.wait(5.0):
            try:
                gpu_samples.append(probe_gpu())
            except Exception:
                pass
    gth = threading.Thread(target=_gs, daemon=True)
    gth.start()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wav = RAW_DIR / f"{run_tag}.wav"
    try:
        res = engine.generate(PROMPT_TEXT, out_wav=wav, seed=SEED)
    finally:
        stop_ev.set()
        gth.join(timeout=2.0)

    wav_sha = sha256_file(wav)
    wav.unlink(missing_ok=True)
    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA and snap["res_after_close"] == 0

    cpu_proc1 = time.process_time()
    ctx1 = read_self_ctxt()
    vm_proc = read_vm_status_mib()
    mem_post = read_meminfo()
    vm_post = read_vmstat()
    ds_post = read_diskstats()
    idle1, tot1 = read_cpu_stat()
    gpu_post = probe_gpu()
    verify_hashes()

    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s, ar_s, e2e_s = float(res["prefill_s"]), float(res["ar_s"]), float(res["total_generate_e2e_s"])
    dac_s = e2e_s - prefill_s - ar_s
    nvme_read_mib = round(((ds_post["read_sectors"] - ds_pre["read_sectors"]) * 512.0) / (1024.0 ** 2), 2)
    io_ticks_ms = int(ds_post["io_ticks_ms"] - ds_pre["io_ticks_ms"])
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    assert HARD_VRAM_GUARD_MIB - peak_res >= 0.0

    payload = {
        "variant": variant,
        "mode": mode,
        "run_tag": run_tag,
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_s, 4),
            "e2e_s": round(e2e_s, 4),
            "proc_cpu_time_s": round(cpu_proc1 - cpu_proc0, 4),
            "pf_expert_io_wait_s": snap["pf"]["expert_io_wait_s"],
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
        },
        "cache": {"pf": snap["pf"], "ar": snap["ar"]},
        "nvme": {
            "read_mib": nvme_read_mib,
            "reads_completed": int(ds_post["reads_completed"] - ds_pre["reads_completed"]),
            "io_ticks_ms": io_ticks_ms,
            "bw_over_io_ticks_mbs": round(nvme_read_mib / max(0.001, io_ticks_ms / 1000.0), 2),
            "avg_qd_approx": round((ds_post["time_in_queue_ms"] - ds_pre["time_in_queue_ms"]) / max(1, io_ticks_ms), 2),
        },
        "cpu_util_pct": round(100.0 * (1.0 - (idle1 - idle0) / max(1, tot1 - tot0)), 2),
        "context_switches": {k: int(ctx1[k] - ctx0[k]) for k in ctx0},
        "gpu": {"pre": gpu_pre, "post": gpu_post, "max_util_gpu_pct": max([s["util_gpu_pct"] for s in gpu_samples] + [gpu_post["util_gpu_pct"]])},
        "vram": {"peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2), "peak_ar_reserved_mib": peak_res, "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - peak_res, 2)},
        "parity": {"tokens": 319, "frames": 29, "natural_eos": True, "wav_sha256": wav_sha, "resident_after_close": 0},
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "proc_vm": vm_proc,
        "vmstat_deltas": vm_delta,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[RUN] {run_tag} ({variant}): e2e={e2e_s:.4f}s (pf={prefill_s:.4f}, ar={ar_s:.4f}, dac={dac_s:.4f}, ar_io={snap['ar']['expert_io_wait_s']:.4f}) "
        f"nvme={nvme_read_mib:.1f}MiB@{payload['nvme']['bw_over_io_ticks_mbs']:.1f}MB/s pswpout={vm_delta['pswpout']} pgmaj={vm_delta['pgmajfault']} VmSwap={vm_proc.get('VmSwap_MiB',0.0):.1f}",
        flush=True,
    )
    if mode == "measured":
        assert vm_delta["pswpout"] == 0, f"STOP: pswpout={vm_delta['pswpout']} > 0"
        assert vm_proc.get("VmSwap_MiB", 0.0) == 0.0, f"STOP: VmSwap={vm_proc.get('VmSwap_MiB')} > 0"


def bootstrap_ci(vals: list[float], n_resamp: int = 10000, seed: int = 42) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamp, len(arr)))
    return {
        "mean_ci95": [round(float(np.percentile(arr[idx].mean(axis=1), 2.5)), 4), round(float(np.percentile(arr[idx].mean(axis=1), 97.5)), 4)],
        "median_ci95": [round(float(np.percentile(np.median(arr[idx], axis=1), 2.5)), 4), round(float(np.percentile(np.median(arr[idx], axis=1), 97.5)), 4)],
    }


def phase3_run() -> None:
    verify_hashes()
    s = str(Path(__file__).resolve())
    subprocess.run([sys.executable, s, "--worker-bytes"], check=True)
    time.sleep(1.0)
    subprocess.run([sys.executable, s, "--worker-repeat"], check=True)


def phase4_run() -> None:
    verify_hashes()
    vm0, m0 = read_vmstat(), read_meminfo()
    time.sleep(15.0)
    vm1, m1 = read_vmstat(), read_meminfo()
    assert (vm1["pswpout"] - vm0["pswpout"]) == 0 and m1["MemAvailable"] >= 10000.0
    print(f"[READINESS 15s] MemAvailable={m0['MemAvailable']}->{m1['MemAvailable']} MiB, pswpout=0", flush=True)

    s = str(Path(__file__).resolve())
    warmups = []
    for w_idx, var in enumerate(["Comb17", "Coalesced", "Comb17", "Coalesced"], 1):
        out_p = RAW_DIR / f"warmup_{w_idx:02d}_{var}.json"
        subprocess.run([sys.executable, s, "--worker-bench", var, f"warmup_{w_idx:02d}_{var}", "warmup", str(out_p)], check=True)
        warmups.append(json.loads(out_p.read_text()))
        time.sleep(2.0)

    pairs = []
    for p_idx, order in enumerate(PAIR_ORDERS, 1):
        pmap = {}
        for ch in order:
            var = "Comb17" if ch == "A" else "Coalesced"
            tag = f"pair{p_idx:02d}_{order}_{var}"
            out_p = RAW_DIR / f"{tag}.json"
            subprocess.run([sys.executable, s, "--worker-bench", var, tag, "measured", str(out_p)], check=True)
            pmap[var] = json.loads(out_p.read_text())
            time.sleep(2.0)
        pairs.append(pmap)

    # Separate labeled syscall diagnostic pair AFTER uninstrumented benchmark completes
    for var in ("Comb17", "Coalesced"):
        subprocess.run([sys.executable, s, "--worker-diag", var], check=True)
        time.sleep(2.0)

    a_runs = [p["Comb17"] for p in pairs]
    b_runs = [p["Coalesced"] for p in pairs]
    de = [round(a["timings_s"]["e2e_s"] - b["timings_s"]["e2e_s"], 4) for a, b in zip(a_runs, b_runs)]
    dpf = [round(a["timings_s"]["prefill_s"] - b["timings_s"]["prefill_s"], 4) for a, b in zip(a_runs, b_runs)]
    dar = [round(a["timings_s"]["ar_s"] - b["timings_s"]["ar_s"], 4) for a, b in zip(a_runs, b_runs)]
    ddac = [round(a["timings_s"]["dac_plus_tail_s"] - b["timings_s"]["dac_plus_tail_s"], 4) for a, b in zip(a_runs, b_runs)]
    dario = [round(a["timings_s"]["ar_expert_io_wait_s"] - b["timings_s"]["ar_expert_io_wait_s"], 4) for a, b in zip(a_runs, b_runs)]

    def _agg(rs):
        return {
            "e2e_median_s": round(statistics.median(r["timings_s"]["e2e_s"] for r in rs), 4),
            "e2e_mean_s": round(statistics.mean(r["timings_s"]["e2e_s"] for r in rs), 4),
            "e2e_std_s": round(statistics.stdev(r["timings_s"]["e2e_s"] for r in rs), 4),
            "prefill_median_s": round(statistics.median(r["timings_s"]["prefill_s"] for r in rs), 4),
            "ar_median_s": round(statistics.median(r["timings_s"]["ar_s"] for r in rs), 4),
            "dac_plus_tail_median_s": round(statistics.median(r["timings_s"]["dac_plus_tail_s"] for r in rs), 4),
            "pf_io_wait_median_s": round(statistics.median(r["timings_s"]["pf_expert_io_wait_s"] for r in rs), 4),
            "ar_io_wait_median_s": round(statistics.median(r["timings_s"]["ar_expert_io_wait_s"] for r in rs), 4),
            "nvme_read_mib_median": round(statistics.median(r["nvme"]["read_mib"] for r in rs), 2),
            "nvme_bw_median_mbs": round(statistics.median(r["nvme"]["bw_over_io_ticks_mbs"] for r in rs), 2),
            "proc_cpu_median_s": round(statistics.median(r["timings_s"]["proc_cpu_time_s"] for r in rs), 4),
        }

    summary = {
        "n_pairs": len(pairs),
        "wins_coalesced": sum(1 for x in de if x > 0),
        "Comb17": _agg(a_runs),
        "Coalesced": _agg(b_runs),
        "paired_deltas_Comb17_minus_Coalesced": {
            "e2e_s": de,
            "e2e_median_gain_s": round(statistics.median(de), 4),
            "e2e_mean_gain_s": round(statistics.mean(de), 4),
            "e2e_std_s": round(statistics.stdev(de), 4),
            "e2e_ci95": bootstrap_ci(de),
            "prefill_median_gain_s": round(statistics.median(dpf), 4),
            "prefill_ci95": bootstrap_ci(dpf),
            "ar_median_gain_s": round(statistics.median(dar), 4),
            "ar_ci95": bootstrap_ci(dar),
            "dac_median_gain_s": round(statistics.median(ddac), 4),
            "ar_io_wait_median_gain_s": round(statistics.median(dario), 4),
        },
        "diag_syscalls": {
            "Comb17": json.loads((PHASE1B2_DIR / "diag_syscall_Comb17.json").read_text()),
            "Coalesced": json.loads((PHASE1B2_DIR / "diag_syscall_Coalesced.json").read_text()),
        },
    }
    res_all = {
        "hashes": verify_hashes(),
        "warmups": warmups,
        "pairs": [
            {
                "pair_idx": i + 1, "order": PAIR_ORDERS[i],
                "Comb17_e2e_s": a_runs[i]["timings_s"]["e2e_s"], "Coalesced_e2e_s": b_runs[i]["timings_s"]["e2e_s"],
                "delta_e2e_s": de[i], "delta_pf_s": dpf[i], "delta_ar_s": dar[i], "delta_dac_s": ddac[i], "delta_ar_io_s": dario[i],
                "Comb17_nvme_mib": a_runs[i]["nvme"]["read_mib"], "Coalesced_nvme_mib": b_runs[i]["nvme"]["read_mib"],
            }
            for i in range(len(pairs))
        ],
        "summary": summary,
    }
    (PHASE1B2_DIR / "experiment23_1b2_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--phase4", action="store_true")
    ap.add_argument("--worker-bytes", action="store_true")
    ap.add_argument("--worker-repeat", action="store_true")
    ap.add_argument("--worker-diag")
    ap.add_argument("--worker-bench", nargs=4, metavar=("VARIANT", "TAG", "MODE", "OUT_JSON"))
    args = ap.parse_args()
    if args.worker_bytes:
        worker_phase3_bytes_and_faults()
    elif args.worker_repeat:
        worker_phase3_repeat()
    elif args.worker_diag:
        worker_trace_syscalls(args.worker_diag)
    elif args.worker_bench:
        worker_bench(args.worker_bench[0], args.worker_bench[1], args.worker_bench[2], Path(args.worker_bench[3]))
    elif args.phase3:
        phase3_run()
    elif args.phase4:
        phase4_run()
    else:
        ap.error("Specify --phase3 or --phase4")


if __name__ == "__main__":
    main()
