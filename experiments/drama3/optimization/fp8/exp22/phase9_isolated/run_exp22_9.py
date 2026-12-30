"""Experiment 22.9 — Isolated Host Readiness, Phase 1 Audit, Phase 3 Correctness/Fault, & Phase 4 Smoke.

Strictly keeps all temporary/experiment files under `experiments/exp22/phase9_isolated/`,
reuses the shared Python environment and `models/drama-3` checkpoint without copying,
and monitors host/GPU/NVMe/swap telemetry throughout execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

PHASE9_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE9_DIR.parent
REPO_ROOT = PHASE9_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

AUDIT_DIR = PHASE9_DIR / "audit"
TELEM_DIR = PHASE9_DIR / "telemetry"
PROMO_DIR = PHASE9_DIR / "promotion"
CORR_DIR = PHASE9_DIR / "correctness"
SMOKE_DIR = PHASE9_DIR / "smoke"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_CAND_SHA256 = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_PROMOTED_SHA256 = EXPECTED_CAND_SHA256
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
EXPECTED_QUOTAS = tuple([0] * 8 + [2] * 8 + [4] * 8 + [6] * 8 + [8] * 8)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protected(expected_engine_sha: str) -> dict[str, str]:
    h = {
        "src_drama3_optimized_engine.py": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
        "comb17_candidate": sha256_file(EXP22_DIR / "phase6" / "promotion" / "drama3_optimized_engine.comb17_candidate.py"),
    }
    assert h["src_drama3_optimized_engine.py"] == expected_engine_sha, h
    assert h["src_inference.py"] == EXPECTED_INF_SHA256, h
    assert h["src_dac_codec.py"] == EXPECTED_DAC_SHA256, h
    assert h["comb17_candidate"] == EXPECTED_CAND_SHA256, h
    return h


def read_meminfo() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "SwapFree"}
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgsteal_direct"}
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def read_cpu_stat() -> tuple[int, int]:
    line = Path("/proc/stat").read_text().splitlines()[0]
    nums = [int(x) for x in line.split()[1:]]
    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
    total = sum(nums)
    return idle, total


def read_nvme_sectors() -> tuple[int, int]:
    r_sec, w_sec = 0, 0
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) < 10:
            continue
        dev = parts[2]
        if dev.startswith("nvme") and "p" not in dev:
            r_sec += int(parts[5])
            w_sec += int(parts[9])
    return r_sec, w_sec


def read_cpu_freq_load() -> dict:
    freqs = []
    for p in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq")):
        try:
            freqs.append(int(p.read_text().strip()))
        except OSError:
            pass
    load_s = Path("/proc/loadavg").read_text().strip()
    gov_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    epp_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    return {
        "loadavg": load_s,
        "load_1m": float(load_s.split()[0]),
        "cpu_freq_mhz_mean": round(statistics.mean(freqs) / 1000.0, 1) if freqs else None,
        "governor": gov_p.read_text().strip() if gov_p.exists() else "unknown",
        "epp": epp_p.read_text().strip() if epp_p.exists() else "unknown",
    }


def probe_gpu() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [x.strip() for x in raw.split(",")]
    return {
        "util_gpu_pct": float(parts[0]),
        "util_mem_pct": float(parts[1]),
        "vram_used_mib": float(parts[2]),
        "vram_total_mib": float(parts[3]),
        "temp_c": float(parts[4]),
        "power_w": float(parts[5]),
        "sm_clock_mhz": float(parts[6]),
        "throttle_reasons": parts[7],
    }


def read_vm_status_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmSwap"):
            out[k + "_MiB"] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    return out


def top_nonsystem_rss() -> list[dict]:
    raw = subprocess.check_output(["ps", "-eo", "pid,user,rss,pcpu,comm", "--sort=-rss"], text=True)
    out = []
    for line in raw.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, user, rss_kb, cpu, comm = int(parts[0]), parts[1], int(parts[2]), float(parts[3]), parts[4]
        if user == "kali" and rss_kb >= 20000:
            out.append({"pid": pid, "rss_mib": round(rss_kb / 1024.0, 1), "cpu_pct": cpu, "comm": comm})
    return out[:12]


def phase0_and_phase1() -> None:
    from src.drama3_optimized_engine import apply_accepted_cpu_runtime

    # 0.4 Verify CPU scheduling inspection (without changing governors/clocks)
    apply_accepted_cpu_runtime()
    sched_info = {
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "sched_affinity": sorted(os.sched_getaffinity(0)),
    }
    assert sched_info == {"torch_num_threads": 4, "torch_num_interop_threads": 1, "sched_affinity": [0, 1, 2, 3]}, sched_info

    # Check zero browsers / competing inference
    raw_ps = subprocess.check_output(["ps", "-eo", "pid,user,rss,pcpu,comm,args"], text=True)
    browsers = [l for l in raw_ps.splitlines() if "firefox" in l.lower() or "chromium" in l.lower()]
    assert not browsers, f"Browser processes still running: {browsers}"

    # 0.5 Observe 60 seconds, sampling every 5 seconds (12 intervals)
    samples = []
    prev_vm = read_vmstat()
    prev_idle, prev_tot = read_cpu_stat()
    prev_r, prev_w = read_nvme_sectors()
    t0 = time.perf_counter()

    for idx in range(1, 13):
        time.sleep(5.0)
        cur_vm = read_vmstat()
        cur_idle, cur_tot = read_cpu_stat()
        cur_r, cur_w = read_nvme_sectors()
        mem = read_meminfo()
        cpu = read_cpu_freq_load()
        gpu = probe_gpu()

        dt = 5.0
        dt_tot = max(1, cur_tot - prev_tot)
        cpu_util = round(100.0 * (1.0 - (cur_idle - prev_idle) / dt_tot), 2)
        nvme_read_mbs = round(((cur_r - prev_r) * 512.0) / (1024.0 ** 2) / dt, 3)
        nvme_write_mbs = round(((cur_w - prev_w) * 512.0) / (1024.0 ** 2) / dt, 3)

        samples.append({
            "sample_idx": idx,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "MemAvailable_MiB": mem["MemAvailable"],
            "SwapUsed_MiB": mem["SwapUsed"],
            "pswpin_delta": cur_vm["pswpin"] - prev_vm["pswpin"],
            "pswpout_delta": cur_vm["pswpout"] - prev_vm["pswpout"],
            "pgmajfault_delta": cur_vm["pgmajfault"] - prev_vm["pgmajfault"],
            "pgsteal_kswapd_delta": cur_vm["pgsteal_kswapd"] - prev_vm["pgsteal_kswapd"],
            "cpu_util_pct": cpu_util,
            "cpu_freq_mhz_mean": cpu["cpu_freq_mhz_mean"],
            "load_1m": cpu["load_1m"],
            "gpu_util_pct": gpu["util_gpu_pct"],
            "gpu_temp_c": gpu["temp_c"],
            "gpu_sm_clock_mhz": gpu["sm_clock_mhz"],
            "nvme_read_mbs": nvme_read_mbs,
            "nvme_write_mbs": nvme_write_mbs,
            "top_kali_rss": top_nonsystem_rss()[:6],
        })
        prev_vm, prev_idle, prev_tot, prev_r, prev_w = cur_vm, cur_idle, cur_tot, cur_r, cur_w

    total_pswpout = sum(s["pswpout_delta"] for s in samples)
    total_kswapd = sum(s["pgsteal_kswapd_delta"] for s in samples)
    mem_vals = [s["MemAvailable_MiB"] for s in samples]
    mem_spread = round(max(mem_vals) - min(mem_vals), 2)
    max_gpu_util = max(s["gpu_util_pct"] for s in samples)
    mean_cpu_util = round(statistics.mean(s["cpu_util_pct"] for s in samples), 2)
    mean_nvme_r = round(statistics.mean(s["nvme_read_mbs"] for s in samples), 3)

    ready = (
        len(browsers) == 0
        and total_pswpout == 0
        and min(mem_vals) >= 11000.0
        and mem_spread <= 500.0
        and max_gpu_util <= 5.0
        and mean_cpu_util <= 25.0
        and mean_nvme_r <= 5.0
        and total_kswapd <= 50000
    )

    readiness = {
        "cpu_scheduling_verified": sched_info,
        "browser_processes_present": browsers,
        "total_60s_pswpout": total_pswpout,
        "total_60s_pgsteal_kswapd": total_kswapd,
        "min_MemAvailable_MiB": min(mem_vals),
        "max_MemAvailable_MiB": max(mem_vals),
        "MemAvailable_spread_MiB": mem_spread,
        "mean_cpu_util_pct": mean_cpu_util,
        "max_gpu_util_pct": max_gpu_util,
        "mean_nvme_read_mbs": mean_nvme_r,
        "host_ready": ready,
        "samples_5s": samples,
    }
    TELEM_DIR.mkdir(parents=True, exist_ok=True)
    (TELEM_DIR / "host_readiness_60s.json").write_text(json.dumps(readiness, indent=2) + "\n")

    if not ready:
        print(json.dumps({"decision": "PROMOTION BLOCKED — HOST NOT READY", "readiness_summary": {k: v for k, v in readiness.items() if k != "samples_5s"}}, indent=2))
        sys.exit(2)

    # Phase 1 — Immutable Integrity Audit & S4_A backup
    hashes = verify_protected(EXPECTED_S4A_SHA256)
    PROMO_DIR.mkdir(parents=True, exist_ok=True)
    backup_p = PROMO_DIR / "drama3_optimized_engine.s4a_backup.py"
    if backup_p.exists():
        os.chmod(backup_p, 0o644)
    shutil.copy2(REPO_ROOT / "src" / "drama3_optimized_engine.py", backup_p)
    os.chmod(backup_p, 0o444)
    backup_sha = sha256_file(backup_p)
    assert backup_sha == EXPECTED_S4A_SHA256

    audit = {
        "phase": "Phase 1 — Immutable Integrity Audit",
        "hashes": hashes,
        "backup_path": str(backup_p.relative_to(REPO_ROOT)),
        "backup_sha256": backup_sha,
        "backup_byte_identical": backup_p.read_bytes() == (REPO_ROOT / "src" / "drama3_optimized_engine.py").read_bytes(),
        "ready_for_phase2": True,
    }
    (PROMO_DIR / "phase1_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"status": "READY_FOR_PHASE2", "readiness_summary": {k: v for k, v in readiness.items() if k != "samples_5s"}, "audit": audit}, indent=2))


def start_sampler(vm_pre: dict[str, int]):
    samples = []
    stop_ev = threading.Event()
    t0 = time.perf_counter()
    prev_r, prev_w = read_nvme_sectors()
    prev_idle, prev_tot = read_cpu_stat()

    def _run():
        nonlocal prev_r, prev_w, prev_idle, prev_tot
        while not stop_ev.wait(5.0):
            try:
                m = read_meminfo()
                vm = read_vmstat()
                cp = read_cpu_freq_load()
                gp = probe_gpu()
                pvm = read_vm_status_mib()
                cr, cw = read_nvme_sectors()
                ci, ct = read_cpu_stat()
                samples.append({
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "MemAvailable_MiB": m["MemAvailable"],
                    "SwapUsed_MiB": m["SwapUsed"],
                    "proc_VmSwap_MiB": pvm.get("VmSwap_MiB", 0.0),
                    "pswpout_delta": vm["pswpout"] - vm_pre["pswpout"],
                    "pgsteal_kswapd_delta": vm["pgsteal_kswapd"] - vm_pre["pgsteal_kswapd"],
                    "cpu_util_pct": round(100.0 * (1.0 - (ci - prev_idle) / max(1, ct - prev_tot)), 2),
                    "cpu_freq_mhz": cp["cpu_freq_mhz_mean"],
                    "nvme_read_mbs": round(((cr - prev_r) * 512.0) / (1024.0 ** 2) / 5.0, 2),
                    "gpu_temp_c": gp["temp_c"],
                    "gpu_sm_clock_mhz": gp["sm_clock_mhz"],
                    "gpu_throttle": gp["throttle_reasons"],
                })
                prev_r, prev_w, prev_idle, prev_tot = cr, cw, ci, ct
            except Exception:
                pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return stop_ev, th, samples


def worker_correctness() -> None:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

    verify_protected(EXPECTED_PROMOTED_SHA256)
    mem_pre, vm_pre = read_meminfo(), read_vmstat()
    gpu_pre, cpu_pre = probe_gpu(), read_cpu_freq_load()
    r0, w0 = read_nvme_sectors()

    apply_accepted_cpu_runtime()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=True)
    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160 and tuple(vc.quotas) == EXPECTED_QUOTAS
    assert int(vc.pool.numel()) == 503439360

    max_occ = 0
    quota_violations = 0
    orig_admit = vc.maybe_admit
    orig_close = engine.close
    pinned_before_close = {"count": -1}
    end_res = {"resident": -1, "scales_finite": False, "band_counts": None, "ar_stats": None}

    def _inv_admit(key, buf):
        nonlocal max_occ, quota_violations
        orig_admit(key, buf)
        occ = vc.resident_count()
        if occ > max_occ:
            max_occ = occ
        if occ > 160:
            quota_violations += 1
        lid = key[0]
        lc = vc.layers[lid]
        if lc is None:
            if any(k[0] == lid for k in vc.lfu_map):
                quota_violations += 1
        else:
            cnt = len(lc.lfu_map) if hasattr(lc, "lfu_map") else len(lc.lru)
            if cnt > lc.cap:
                quota_violations += 1

    def _check_close():
        pinned_before_close["count"] = len(engine.free_pinned)
        end_res["resident"] = vc.resident_count()
        scales_ok = True
        for sid in vc.lfu_map.values():
            v = vc.views[sid]
            if not (torch.isfinite(v.gs).all().item() and torch.isfinite(v.us).all().item() and torch.isfinite(v.ds).all().item()):
                scales_ok = False
                break
        end_res["scales_finite"] = scales_ok
        bands = [(0, 8, "L00_07"), (8, 16, "L08_15"), (16, 24, "L16_23"), (24, 32, "L24_31"), (32, 40, "L32_39")]
        end_res["band_counts"] = {lbl: sum(1 for k in vc.lfu_map if s <= k[0] < e) for s, e, lbl in bands}
        end_res["ar_stats"] = {
            "hits": int(vc.hits), "misses": int(vc.misses),
            "admissions": int(vc.admissions), "evictions": int(vc.evictions), "rejections": int(vc.admission_rejections),
        }
        orig_close()
        end_res["resident_after_close"] = vc.resident_count()

    vc.maybe_admit = _inv_admit  # type: ignore[method-assign]
    engine.close = _check_close  # type: ignore[method-assign]

    stop_ev, th, during_samples = start_sampler(vm_pre)
    CORR_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = CORR_DIR / "phase3_hello29.wav"
    try:
        res = engine.generate("Hello world!", out_wav=out_wav, seed=42)
    finally:
        stop_ev.set()
        th.join(timeout=2.0)

    torch.cuda.synchronize(engine.device)
    post_alloc = round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3)
    post_res = round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3)
    lookup_blocked = False
    try:
        vc.lookup((10, 0))
    except RuntimeError:
        lookup_blocked = True
    admit_blocked = False
    try:
        vc.maybe_admit((10, 0), torch.empty(1, dtype=torch.uint8))
    except RuntimeError:
        admit_blocked = True

    wav_sha = sha256_file(out_wav)
    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    tokens_exact = bool(torch.equal(frames_t, ref_frames))
    n_tokens, n_frames = int(frames_t.numel()), int(frames_t.shape[0])
    natural_eos = bool(res["natural_eos"])
    audio_finite = bool(np.isfinite(res["audio"]).all())

    mem_post, vm_post = read_meminfo(), read_vmstat()
    vm_proc = read_vm_status_mib()
    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    r1, w1 = read_nvme_sectors()
    nvme_read_mib = round(((r1 - r0) * 512.0) / (1024.0 ** 2), 2)
    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)

    payload = {
        "mode": "phase3_correctness",
        "protected_hashes": verify_protected(EXPECTED_PROMOTED_SHA256),
        "policy": vc.policy,
        "cache_cap": vc.cap,
        "parity": {
            "tokens_exact": tokens_exact, "tokens": n_tokens, "frames": n_frames,
            "natural_eos": natural_eos, "eos_token_id": 248046,
            "wav_sha256": wav_sha, "wav_exact": wav_sha == EXPECTED_WAV_SHA256, "audio_finite": audio_finite,
        },
        "invariants": {
            "max_global_occupancy": max_occ, "quota_violations": quota_violations,
            "end_resident_count": end_res["resident"], "end_scales_finite": end_res["scales_finite"],
            "end_band_counts": end_res["band_counts"], "pinned_restored_before_close": pinned_before_close["count"],
            "resident_after_close": end_res["resident_after_close"],
            "post_release_lookup_blocked": lookup_blocked, "post_release_admit_blocked": admit_blocked,
        },
        "ar_stats": end_res["ar_stats"],
        "vram": {
            "peak_ar_alloc_mib": peak_alloc, "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom, "post_cleanup_alloc_mib": post_alloc, "post_cleanup_reserved_mib": post_res,
        },
        "host": {
            "mem_pre": mem_pre, "mem_post": mem_post, "proc_vm": vm_proc,
            "vmstat_deltas": vm_delta, "nvme_read_mib": nvme_read_mib,
            "gpu_pre": gpu_pre, "cpu_pre": cpu_pre, "during_samples": during_samples,
        },
        "timings_s": {
            "prefill_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        },
    }
    (CORR_DIR / "phase3_correctness.json").write_text(json.dumps(payload, indent=2) + "\n")

    assert tokens_exact and n_tokens == 319 and n_frames == 29
    assert natural_eos and wav_sha == EXPECTED_WAV_SHA256 and audio_finite
    assert max_occ <= 160 and quota_violations == 0 and end_res["scales_finite"]
    assert pinned_before_close["count"] == 24 and end_res["resident_after_close"] == 0
    assert lookup_blocked and admit_blocked and end_res["ar_stats"]["hits"] == 2371
    assert headroom >= 64.0 and vm_delta["pswpout"] == 0 and vm_proc.get("VmSwap_MiB", 0.0) == 0.0


def worker_fault() -> None:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from src.inference import Drama3State, RAS_WINDOW_FRAMES

    verify_protected(EXPECTED_PROMOTED_SHA256)
    vm_pre = read_vmstat()
    apply_accepted_cpu_runtime()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160

    fault_caught = False
    ar_steps = 0
    pinned_before_close = -1
    orig_decode_frame = engine.decode_frame
    orig_close = engine.close

    def _fault_decode(*args, **kwargs):
        nonlocal ar_steps
        ar_steps += 1
        if ar_steps >= 4:
            raise RuntimeError("Injected Phase 3 fault during AR decode!")
        return orig_decode_frame(*args, **kwargs)

    def _snap_close():
        nonlocal pinned_before_close
        pinned_before_close = len(engine.free_pinned)
        orig_close()

    engine.decode_frame = _fault_decode  # type: ignore[method-assign]
    engine.close = _snap_close  # type: ignore[method-assign]

    try:
        prompt_rows = engine.build_prompt_rows("Hello world!").to(engine.device)
        n_prompt = int(prompt_rows.shape[0])
        state = Drama3State(engine.config, engine.device)
        pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
        h_all = engine.forward_backbone(prompt_rows, pos_all, state)
        engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
        ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
        cur_frame = engine.decode_frame(
            h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
        )
        vc.reset_stats()
        pos = n_prompt
        for fidx in range(10):
            vc.maybe_decay_frame(fidx)
            p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
            h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
            cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
            pos += 1
    except RuntimeError as exc:
        if "Injected Phase 3 fault" in str(exc):
            fault_caught = True
        else:
            raise
    finally:
        engine.close()
        torch.cuda.empty_cache()

    torch.cuda.synchronize(engine.device)
    post_alloc = round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3)
    post_res = round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3)
    lookup_blocked = False
    try:
        vc.lookup((10, 0))
    except RuntimeError:
        lookup_blocked = True
    admit_blocked = False
    try:
        vc.maybe_admit((10, 0), torch.empty(1, dtype=torch.uint8))
    except RuntimeError:
        admit_blocked = True

    vm_post = read_vmstat()
    vm_proc = read_vm_status_mib()
    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    payload = {
        "mode": "phase3_fault_injection",
        "fault_caught": fault_caught, "ar_step_at_fault": ar_steps,
        "pinned_restored_before_close": pinned_before_close,
        "cache_resident_after_close": vc.resident_count(),
        "post_release_lookup_blocked": lookup_blocked, "post_release_admit_blocked": admit_blocked,
        "post_cleanup_alloc_mib": post_alloc, "post_cleanup_reserved_mib": post_res,
        "proc_vm": vm_proc, "vmstat_deltas": vm_delta,
    }
    (CORR_DIR / "phase3_fault.json").write_text(json.dumps(payload, indent=2) + "\n")
    assert fault_caught and ar_steps == 4 and pinned_before_close == 24 and vc.resident_count() == 0
    assert lookup_blocked and admit_blocked and vm_delta["pswpout"] == 0 and vm_proc.get("VmSwap_MiB", 0.0) == 0.0


def worker_smoke(run_tag: str, mode: str, out_json: Path) -> None:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

    verify_protected(EXPECTED_PROMOTED_SHA256)
    gpu_pre, cpu_pre = probe_gpu(), read_cpu_freq_load()
    mem_pre, vm_pre = read_meminfo(), read_vmstat()
    r0, w0 = read_nvme_sectors()

    apply_accepted_cpu_runtime()
    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0
    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160

    snap = {"ar": None, "res_after_close": -1}
    orig_close = engine.close

    def _on_close():
        if snap["ar"] is None:
            snap["ar"] = {
                "hits": int(vc.hits), "misses": int(vc.misses), "admissions": int(vc.admissions),
                "evictions": int(vc.evictions), "rejections": int(vc.admission_rejections),
                "ar_expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            }
        orig_close()
        snap["res_after_close"] = int(vc.resident_count())

    engine.close = _on_close  # type: ignore[method-assign]

    stop_ev, th, during_samples = start_sampler(vm_pre)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wav = SMOKE_DIR / f"{run_tag}.wav"
    try:
        res = engine.generate("Hello world!", out_wav=tmp_wav, seed=42)
    finally:
        stop_ev.set()
        th.join(timeout=2.0)

    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert snap["res_after_close"] == 0 and snap["ar"]["hits"] == 2371

    mem_post, vm_post = read_meminfo(), read_vmstat()
    vm_proc = read_vm_status_mib()
    gpu_post, cpu_post = probe_gpu(), read_cpu_freq_load()
    r1, w1 = read_nvme_sectors()
    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s, ar_s, e2e_s = float(res["prefill_s"]), float(res["ar_s"]), float(res["total_generate_e2e_s"])
    dac_tail_s = e2e_s - prefill_s - ar_s
    nvme_read_mib = round(((r1 - r0) * 512.0) / (1024.0 ** 2), 2)
    nvme_write_mib = round(((w1 - w0) * 512.0) / (1024.0 ** 2), 2)

    payload = {
        "run_tag": run_tag, "mode": mode, "policy": "hybrid_comb17", "cache_cap": 160,
        "timings_s": {
            "init_s": round(init_s, 4), "prefill_s": round(prefill_s, 4), "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_tail_s, 4), "e2e_s": round(e2e_s, 4),
            "ar_expert_io_wait_s": snap["ar"]["ar_expert_io_wait_s"],
        },
        "cache": snap["ar"],
        "vram": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - float(res["peak_ar_reserved_mib"]), 2),
        },
        "parity": {"tokens": 319, "frames": 29, "natural_eos": True, "wav_sha256": wav_sha, "resident_after_close": 0},
        "nvme": {
            "read_mib": nvme_read_mib,
            "write_mib": nvme_write_mib,
            "avg_read_mbs": round(nvme_read_mib / e2e_s, 2),
        },
        "system_pre": {"gpu": gpu_pre, "cpu": cpu_pre, "mem": mem_pre},
        "system_during_samples": during_samples,
        "system_post": {"gpu": gpu_post, "cpu": cpu_post, "mem": mem_post, "proc_vm": vm_proc, "vmstat_deltas": vm_delta},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def phase3_and_phase4() -> None:
    verify_protected(EXPECTED_PROMOTED_SHA256)

    # Phase 3
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "correctness"], check=True)
    time.sleep(2.0)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "fault"], check=True)
    time.sleep(2.0)

    p3 = {
        "protected_hashes": verify_protected(EXPECTED_PROMOTED_SHA256),
        "correctness": json.loads((CORR_DIR / "phase3_correctness.json").read_text()),
        "fault_injection": json.loads((CORR_DIR / "phase3_fault.json").read_text()),
    }
    (PHASE9_DIR / "phase3_results.json").write_text(json.dumps(p3, indent=2) + "\n")

    # Phase 4: 2 warm-ups + 3 uninstrumented E2E runs
    warmups = []
    for i in (1, 2):
        out_j = SMOKE_DIR / f"warmup_{i:02d}.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "smoke", "--run-tag", f"warmup_{i:02d}", "--mode", "warmup", "--out-json", str(out_j)], check=True)
        warmups.append(json.loads(out_j.read_text()))
        time.sleep(2.0)

    measured = []
    for i in (1, 2, 3):
        out_j = SMOKE_DIR / f"smoke_{i:02d}.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "smoke", "--run-tag", f"smoke_{i:02d}", "--mode", "clean_smoke", "--out-json", str(out_j)], check=True)
        measured.append(json.loads(out_j.read_text()))
        time.sleep(2.0)

    hashes_post = verify_protected(EXPECTED_PROMOTED_SHA256)
    e2es = [r["timings_s"]["e2e_s"] for r in measured]
    ars = [r["timings_s"]["ar_s"] for r in measured]
    pfs = [r["timings_s"]["prefill_s"] for r in measured]
    dacs = [r["timings_s"]["dac_plus_tail_s"] for r in measured]

    p4 = {
        "protected_hashes": hashes_post,
        "warmups": warmups,
        "measured_runs": measured,
        "smoke_summary": {
            "e2e_runs_s": e2es,
            "e2e_median_s": round(statistics.median(e2es), 4),
            "e2e_mean_s": round(statistics.mean(e2es), 4),
            "e2e_std_s": round(statistics.stdev(e2es), 4),
            "ar_median_s": round(statistics.median(ars), 4),
            "prefill_median_s": round(statistics.median(pfs), 4),
            "dac_plus_tail_median_s": round(statistics.median(dacs), 4),
            "max_pswpout": max(r["system_post"]["vmstat_deltas"]["pswpout"] for r in measured),
            "max_pgmajfault": max(r["system_post"]["vmstat_deltas"]["pgmajfault"] for r in measured),
            "max_proc_vmswap_mib": max(r["system_post"]["proc_vm"]["VmSwap_MiB"] for r in measured),
            "peak_vram_alloc_mib": max(r["vram"]["peak_ar_alloc_mib"] for r in measured),
            "peak_vram_reserved_mib": max(r["vram"]["peak_ar_reserved_mib"] for r in measured),
            "min_guard_headroom_mib": min(r["vram"]["guard_headroom_mib"] for r in measured),
        },
        "contextual_exp22_7_ref": {
            "exp22_7_s4a_med_e2e_s": 33.6316,
            "exp22_7_comb17_med_e2e_s": 32.7331,
            "exp22_7_comb17_range_s": [32.6137, 32.9042],
        },
    }
    (PHASE9_DIR / "phase4_smoke_results.json").write_text(json.dumps(p4, indent=2) + "\n")
    print(json.dumps({"phase3_ok": True, "phase4_smoke_summary": p4["smoke_summary"]}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase0-and-phase1", action="store_true")
    ap.add_argument("--phase3-and-phase4", action="store_true")
    ap.add_argument("--worker", choices=["correctness", "fault", "smoke"])
    ap.add_argument("--run-tag")
    ap.add_argument("--mode")
    ap.add_argument("--out-json")
    args = ap.parse_args()

    if args.phase0_and_phase1:
        phase0_and_phase1()
    elif args.phase3_and_phase4:
        phase3_and_phase4()
    elif args.worker == "correctness":
        worker_correctness()
    elif args.worker == "fault":
        worker_fault()
    elif args.worker == "smoke":
        worker_smoke(args.run_tag, args.mode, Path(args.out_json))
    else:
        raise SystemExit("Specify --phase0-and-phase1 or --phase3-and-phase4")


if __name__ == "__main__":
    main()
