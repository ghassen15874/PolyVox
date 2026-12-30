"""Experiment 23.1B-1 — Correctness Validation & Controlled Paired E2E Benchmark.

Compares Production `Comb17` (`PromotedDrama3Engine`) against isolated
`Exp23AsyncPrefillEngine`. Never modifies production, S4_A backup, inference.py, or dac_codec.py.
"""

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
from pathlib import Path

import numpy as np
import torch

PHASE1B1_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE1B1_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"
PROD_PATH = REPO_ROOT / "src" / "drama3_optimized_engine.py"
S4A_BACKUP_PATH = REPO_ROOT / "experiments" / "exp22" / "phase9_isolated" / "promotion" / "drama3_optimized_engine.s4a_backup.py"
CAND_PATH = PHASE1B1_DIR / "exp23_1b1_candidate.py"
RAW_DIR = PHASE1B1_DIR / "raw_runs"

EXPECTED_PROD_SHA = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_S4A_SHA = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
PROMPT_TEXT = "Hello world!"
SEED = 42
PAIR_ORDERS = ["AB", "BA", "BA", "AB", "AB", "BA"]  # A = Comb17, B = AsyncPrefill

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
        "candidate_exp23_1b1.py": sha256_file(CAND_PATH),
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


def worker_phase3_fault() -> None:
    """Validate exception propagation & buffer/worker cleanup during prefill_tower."""
    verify_hashes()
    from src.drama3_optimized_engine import apply_accepted_cpu_runtime
    from src.inference import Drama3State
    from experiments.exp23.phase1b1.exp23_1b1_candidate import Exp23AsyncPrefillEngine

    apply_accepted_cpu_runtime()
    results = {}

    # Case A: Exception raised in _run_tower_layer(layer 3) while layer 4 async futures are pending
    eng = Exp23AsyncPrefillEngine(MODEL_DIR, audit_events=False, audit_invariants=False)
    orig_rtl = eng._run_tower_layer
    calls = {"n": 0}

    def _fault_rtl(layer_idx, *a, **kw):
        calls["n"] += 1
        if layer_idx == 3:
            raise RuntimeError("Injected fault in _run_tower_layer layer 3")
        return orig_rtl(layer_idx, *a, **kw)

    eng._run_tower_layer = _fault_rtl  # type: ignore[method-assign]
    caught_a = False
    try:
        prompt_rows = eng.build_prompt_rows(PROMPT_TEXT).to(eng.device)
        st = Drama3State(eng.config, eng.device)
        pos_all = torch.arange(int(prompt_rows.shape[0]), dtype=torch.int64, device=eng.device)
        h_all = eng.forward_backbone(prompt_rows, pos_all, st)
        eng.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], st)
    except RuntimeError as exc:
        caught_a = "Injected fault in _run_tower_layer" in str(exc)
    finally:
        eng.close()
        torch.cuda.empty_cache()

    assert caught_a, "Layer-3 fault did not propagate!"
    assert eng.vram_cache.resident_count() == 0
    results["case_a_compute_fault_caught"] = True
    results["case_a_layers_executed"] = calls["n"]
    results["case_a_async_submitted"] = eng.prefill_tower_async_submitted

    # Case B: Exception raised inside background worker read_tensor_cpu (simulated short preadv OSError)
    eng2 = Exp23AsyncPrefillEngine(MODEL_DIR, audit_events=False, audit_invariants=False)
    orig_rtc = eng2.reader.read_tensor_cpu

    def _fault_rtc(name: str):
        if "audio_decoder_mtp_shared.layers.2." in name:
            raise IOError(f"Injected worker IOError for {name}")
        return orig_rtc(name)

    eng2.reader.read_tensor_cpu = _fault_rtc  # type: ignore[method-assign]
    caught_b = False
    try:
        prompt_rows = eng2.build_prompt_rows(PROMPT_TEXT).to(eng2.device)
        st2 = Drama3State(eng2.config, eng2.device)
        pos_all = torch.arange(int(prompt_rows.shape[0]), dtype=torch.int64, device=eng2.device)
        h_all = eng2.forward_backbone(prompt_rows, pos_all, st2)
        eng2.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], st2)
    except IOError as exc:
        caught_b = "Injected worker IOError" in str(exc)
    finally:
        eng2.close()
        torch.cuda.empty_cache()

    assert caught_b, "Worker IOError did not propagate!"
    assert eng2.vram_cache.resident_count() == 0
    results["case_b_worker_ioerror_caught"] = True
    results["hashes_after_faults"] = verify_hashes()

    (PHASE1B1_DIR / "phase3_fault_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("[PHASE3 FAULT] PASSED:", json.dumps(results))


def worker_phase3_parity_and_repeat() -> None:
    """Validate exact parity and zero resource growth across repeated candidate runs."""
    verify_hashes()
    from src.drama3_optimized_engine import apply_accepted_cpu_runtime
    from experiments.exp23.phase1b1.exp23_1b1_candidate import Exp23AsyncPrefillEngine

    apply_accepted_cpu_runtime()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    runs = []
    threads_before = threading.active_count()
    for r_idx in range(1, 3):
        out_wav = RAW_DIR / f"phase3_cand_repeat_{r_idx}.wav"
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        eng = Exp23AsyncPrefillEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
        assert eng.vram_cache.policy == "hybrid_comb17" and eng.vram_cache.cap == 160
        res = eng.generate(PROMPT_TEXT, out_wav=out_wav, seed=SEED)
        wav_sha = sha256_file(out_wav)
        out_wav.unlink(missing_ok=True)
        frames_t = res["frames"].cpu()
        assert torch.equal(frames_t, ref_frames), "Frames parity mismatch!"
        assert int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
        assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA
        assert eng.vram_cache.resident_count() == 0
        assert len(eng.free_pinned) == 0  # cleared in super().close()
        assert eng.prefill_tower_async_submitted == 168  # 12 layers (1..12) * 14 tensors = 168!
        torch.cuda.synchronize(eng.device)
        post_alloc = round(torch.cuda.memory_allocated(eng.device) / (1024.0 ** 2), 3)
        post_res = round(torch.cuda.memory_reserved(eng.device) / (1024.0 ** 2), 3)
        runs.append({
            "repeat_idx": r_idx,
            "tokens": int(frames_t.numel()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": bool(res["natural_eos"]),
            "wav_sha256": wav_sha,
            "prefill_s": round(float(res["prefill_s"]), 4),
            "prefill_tower_s": round(float(eng.prefill_tower_s), 4),
            "prefill_tower_async_submitted": eng.prefill_tower_async_submitted,
            "prefill_tower_async_wait_s": round(float(eng.prefill_tower_async_wait_s), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "post_close_alloc_mib": post_alloc,
            "post_close_reserved_mib": post_res,
            "ram_dense_count": len(eng.ram_dense),
            "ram_dense_mib": round(eng.ram_dense_used_bytes / (1024.0 ** 2), 2),
            "active_threads": threading.active_count(),
            "proc_vm": read_vm_status_mib(),
        })
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    threads_after = threading.active_count()
    assert runs[0]["post_close_alloc_mib"] == runs[1]["post_close_alloc_mib"]
    assert threads_after <= threads_before + 1  # PyTorch CUDA/threading baseline
    payload = {"threads_before": threads_before, "threads_after": threads_after, "runs": runs, "hashes": verify_hashes()}
    (PHASE1B1_DIR / "phase3_parity_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[PHASE3 PARITY] PASSED:", json.dumps(payload))


def phase3_run() -> None:
    verify_hashes()
    script = str(Path(__file__).resolve())
    subprocess.run([sys.executable, script, "--worker-parity"], check=True)
    time.sleep(1.0)
    subprocess.run([sys.executable, script, "--worker-fault"], check=True)


def run_benchmark_worker(variant: str, run_tag: str, mode: str, out_json: Path) -> None:
    verify_hashes()
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from experiments.exp23.phase1b1.exp23_1b1_candidate import Exp23AsyncPrefillEngine

    Cls = PromotedDrama3Engine if variant == "Comb17" else Exp23AsyncPrefillEngine
    apply_accepted_cpu_runtime()

    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    ds_pre = read_diskstats()
    idle0, tot0 = read_cpu_stat()
    gpu_pre = probe_gpu()

    t_init0 = time.perf_counter()
    engine = Cls(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0
    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160

    snap = {"pf": None, "ar": None, "res_after_close": -1}
    orig_reset = engine.reset_stats
    orig_close = engine.close

    def _on_reset() -> None:
        if vc.step_counter > 0 and snap["pf"] is None:
            snap["pf"] = {
                "hits": int(vc.hits), "misses": int(vc.misses), "admissions": int(vc.admissions),
                "evictions": int(vc.evictions), "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            }
        orig_reset()

    def _on_close() -> None:
        if snap["ar"] is None:
            snap["ar"] = {
                "hits": int(vc.hits), "misses": int(vc.misses), "admissions": int(vc.admissions),
                "evictions": int(vc.evictions), "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "resident_end": int(vc.resident_count()),
            }
        orig_close()
        snap["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _on_reset  # type: ignore[method-assign]
    engine.close = _on_close  # type: ignore[method-assign]

    gpu_samples = []
    stop_ev = threading.Event()

    def _gsamp():
        while not stop_ev.wait(5.0):
            try:
                gpu_samples.append(probe_gpu())
            except Exception:
                pass

    gth = threading.Thread(target=_gsamp, daemon=True)
    gth.start()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wav = RAW_DIR / f"{run_tag}.wav"
    try:
        res = engine.generate(PROMPT_TEXT, out_wav=tmp_wav, seed=SEED)
    finally:
        stop_ev.set()
        gth.join(timeout=2.0)

    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)
    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA
    assert snap["res_after_close"] == 0

    vm_proc = read_vm_status_mib()
    mem_post = read_meminfo()
    vm_post = read_vmstat()
    ds_post = read_diskstats()
    idle1, tot1 = read_cpu_stat()
    gpu_post = probe_gpu()
    verify_hashes()

    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_tail_s = e2e_s - prefill_s - ar_s
    nvme_read_mib = round(((ds_post["read_sectors"] - ds_pre["read_sectors"]) * 512.0) / (1024.0 ** 2), 2)
    nvme_io_ticks_ms = int(ds_post["io_ticks_ms"] - ds_pre["io_ticks_ms"])

    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    guard_headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)
    assert guard_headroom >= 0.0

    payload = {
        "variant": variant,
        "mode": mode,
        "run_tag": run_tag,
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_tail_s, 4),
            "e2e_s": round(e2e_s, 4),
            "pf_expert_io_wait_s": snap["pf"]["expert_io_wait_s"],
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
            "prefill_tower_s": round(float(getattr(engine, "prefill_tower_s", -1.0)), 4) if variant == "AsyncPrefill" else None,
            "prefill_tower_async_wait_s": round(float(getattr(engine, "prefill_tower_async_wait_s", -1.0)), 4) if variant == "AsyncPrefill" else None,
        },
        "cache": {"pf": snap["pf"], "ar": snap["ar"]},
        "nvme": {
            "read_mib": nvme_read_mib,
            "io_ticks_ms": nvme_io_ticks_ms,
            "bw_over_io_ticks_mbs": round(nvme_read_mib / max(0.001, nvme_io_ticks_ms / 1000.0), 2),
        },
        "cpu_util_pct": round(100.0 * (1.0 - (idle1 - idle0) / max(1, tot1 - tot0)), 2),
        "gpu": {
            "pre": gpu_pre,
            "post": gpu_post,
            "max_util_gpu_pct": max([s["util_gpu_pct"] for s in gpu_samples] + [gpu_post["util_gpu_pct"]]),
        },
        "vram": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": guard_headroom,
        },
        "parity": {"tokens": 319, "frames": 29, "natural_eos": True, "wav_sha256": wav_sha, "resident_after_close": 0},
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "proc_vm": vm_proc,
        "vmstat_deltas": vm_delta,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[RUN] {run_tag} ({variant}): e2e={e2e_s:.4f}s (pf={prefill_s:.4f}, ar={ar_s:.4f}, dac={dac_tail_s:.4f}, "
        f"pf_io={snap['pf']['expert_io_wait_s']:.4f}, ar_io={snap['ar']['expert_io_wait_s']:.4f}) "
        f"nvme={nvme_read_mib:.1f}MiB pswpout={vm_delta['pswpout']} pgmaj={vm_delta['pgmajfault']} VmSwap={vm_proc.get('VmSwap_MiB',0.0):.1f}",
        flush=True,
    )
    if mode == "measured":
        assert vm_delta["pswpout"] == 0, f"STOP CONDITION: pswpout={vm_delta['pswpout']} > 0"
        assert vm_proc.get("VmSwap_MiB", 0.0) == 0.0, f"STOP CONDITION: VmSwap={vm_proc.get('VmSwap_MiB')} > 0"


def bootstrap_ci(vals: list[float], n_resamp: int = 10000, seed: int = 42) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamp, len(arr)))
    return {
        "mean_ci95": [round(float(np.percentile(arr[idx].mean(axis=1), 2.5)), 4), round(float(np.percentile(arr[idx].mean(axis=1), 97.5)), 4)],
        "median_ci95": [round(float(np.percentile(np.median(arr[idx], axis=1), 2.5)), 4), round(float(np.percentile(np.median(arr[idx], axis=1), 97.5)), 4)],
    }


def phase4_benchmark() -> None:
    verify_hashes()
    # Brief 15s passive host check before launching benchmark
    vm0 = read_vmstat()
    mem0 = read_meminfo()
    time.sleep(15.0)
    vm1 = read_vmstat()
    mem1 = read_meminfo()
    pswp15 = vm1["pswpout"] - vm0["pswpout"]
    print(f"[READINESS 15s] MemAvailable={mem0['MemAvailable']}->{mem1['MemAvailable']} MiB, pswpout={pswp15}, kswapd={vm1['pgsteal_kswapd']-vm0['pgsteal_kswapd']}", flush=True)
    assert pswp15 == 0 and mem1["MemAvailable"] >= 9500.0

    script = str(Path(__file__).resolve())
    warmups = []
    for w_idx, var in enumerate(["Comb17", "AsyncPrefill", "Comb17", "AsyncPrefill"], 1):
        out_p = RAW_DIR / f"warmup_{w_idx:02d}_{var}.json"
        subprocess.run([sys.executable, script, "--worker-bench", var, f"warmup_{w_idx:02d}_{var}", "warmup", str(out_p)], check=True)
        warmups.append(json.loads(out_p.read_text()))
        time.sleep(2.0)

    pairs = []
    for p_idx, order in enumerate(PAIR_ORDERS, 1):
        pmap = {}
        for ch in order:
            var = "Comb17" if ch == "A" else "AsyncPrefill"
            tag = f"pair{p_idx:02d}_{order}_{var}"
            out_p = RAW_DIR / f"{tag}.json"
            subprocess.run([sys.executable, script, "--worker-bench", var, tag, "measured", str(out_p)], check=True)
            pmap[var] = json.loads(out_p.read_text())
            time.sleep(2.0)
        pairs.append(pmap)

    a_runs = [p["Comb17"] for p in pairs]
    b_runs = [p["AsyncPrefill"] for p in pairs]
    de = [round(a["timings_s"]["e2e_s"] - b["timings_s"]["e2e_s"], 4) for a, b in zip(a_runs, b_runs)]
    dpf = [round(a["timings_s"]["prefill_s"] - b["timings_s"]["prefill_s"], 4) for a, b in zip(a_runs, b_runs)]
    dar = [round(a["timings_s"]["ar_s"] - b["timings_s"]["ar_s"], 4) for a, b in zip(a_runs, b_runs)]
    ddac = [round(a["timings_s"]["dac_plus_tail_s"] - b["timings_s"]["dac_plus_tail_s"], 4) for a, b in zip(a_runs, b_runs)]
    dpfio = [round(a["timings_s"]["pf_expert_io_wait_s"] - b["timings_s"]["pf_expert_io_wait_s"], 4) for a, b in zip(a_runs, b_runs)]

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
        }

    summary = {
        "n_pairs": len(pairs),
        "wins_async_prefill": sum(1 for x in de if x > 0),
        "Comb17": _agg(a_runs),
        "AsyncPrefill": _agg(b_runs),
        "paired_deltas_Comb17_minus_AsyncPrefill": {
            "e2e_s": de,
            "e2e_median_gain_s": round(statistics.median(de), 4),
            "e2e_mean_gain_s": round(statistics.mean(de), 4),
            "e2e_std_s": round(statistics.stdev(de), 4),
            "e2e_ci95": bootstrap_ci(de),
            "prefill_s": dpf,
            "prefill_median_gain_s": round(statistics.median(dpf), 4),
            "prefill_mean_gain_s": round(statistics.mean(dpf), 4),
            "prefill_ci95": bootstrap_ci(dpf),
            "ar_median_gain_s": round(statistics.median(dar), 4),
            "dac_median_gain_s": round(statistics.median(ddac), 4),
            "pf_io_wait_median_delta_s": round(statistics.median(dpfio), 4),
        },
    }
    res_all = {
        "hashes": verify_hashes(),
        "warmups": warmups,
        "pairs": [
            {
                "pair_idx": i + 1,
                "order": PAIR_ORDERS[i],
                "Comb17_e2e_s": a_runs[i]["timings_s"]["e2e_s"],
                "AsyncPrefill_e2e_s": b_runs[i]["timings_s"]["e2e_s"],
                "delta_e2e_s": de[i],
                "delta_pf_s": dpf[i],
                "delta_ar_s": dar[i],
                "delta_dac_s": ddac[i],
                "Comb17_pf_s": a_runs[i]["timings_s"]["prefill_s"],
                "AsyncPrefill_pf_s": b_runs[i]["timings_s"]["prefill_s"],
                "AsyncPrefill_tower_s": b_runs[i]["timings_s"]["prefill_tower_s"],
                "AsyncPrefill_tower_wait_s": b_runs[i]["timings_s"]["prefill_tower_async_wait_s"],
            }
            for i in range(len(pairs))
        ],
        "summary": summary,
    }
    (PHASE1B1_DIR / "experiment23_1b1_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--phase4", action="store_true")
    ap.add_argument("--worker-parity", action="store_true")
    ap.add_argument("--worker-fault", action="store_true")
    ap.add_argument("--worker-bench", nargs=4, metavar=("VARIANT", "TAG", "MODE", "OUT_JSON"))
    args = ap.parse_args()
    if args.worker_parity:
        worker_phase3_parity_and_repeat()
    elif args.worker_fault:
        worker_phase3_fault()
    elif args.worker_bench:
        run_benchmark_worker(args.worker_bench[0], args.worker_bench[1], args.worker_bench[2], Path(args.worker_bench[3]))
    elif args.phase3:
        phase3_run()
    elif args.phase4:
        phase4_benchmark()
    else:
        ap.error("Specify --phase3 or --phase4")


if __name__ == "__main__":
    main()
