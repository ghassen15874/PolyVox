"""Experiment 23.0 — Performance Regression Investigation Harness.

Strictly read-only against Production (`src/drama3_optimized_engine.py`, `src/inference.py`,
`src/dac_codec.py`) and the immutable `S4_A` backup (`experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py`).
Writes all telemetry, raw run JSONs, and analysis outputs under `experiments/exp23/phase0/`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

PHASE0_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE0_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"
S4A_BACKUP_PATH = REPO_ROOT / "experiments" / "exp22" / "phase9_isolated" / "promotion" / "drama3_optimized_engine.s4a_backup.py"
PROD_ENGINE_PATH = REPO_ROOT / "src" / "drama3_optimized_engine.py"

TELEM_DIR = PHASE0_DIR / "telemetry"
RAW_DIR = PHASE0_DIR / "raw_runs"

EXPECTED_PROD_COMB17_SHA256 = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_S4A_BACKUP_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
PROMPT_TEXT = "Hello world!"
SEED = 42
PAIR_ORDERS = ["AB", "BA", "BA", "AB", "AB", "BA"]  # A = S4_A, B = Comb17

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_all_hashes() -> dict[str, str]:
    hashes = {
        "src_drama3_optimized_engine.py": sha256_file(PROD_ENGINE_PATH),
        "s4a_immutable_backup.py": sha256_file(S4A_BACKUP_PATH),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
    }
    assert hashes["src_drama3_optimized_engine.py"] == EXPECTED_PROD_COMB17_SHA256, f"Production SHA mismatch: {hashes}"
    assert hashes["s4a_immutable_backup.py"] == EXPECTED_S4A_BACKUP_SHA256, f"S4_A backup SHA mismatch: {hashes}"
    assert hashes["src_inference.py"] == EXPECTED_INF_SHA256, f"inference.py SHA mismatch: {hashes}"
    assert hashes["src_dac_codec.py"] == EXPECTED_DAC_SHA256, f"dac_codec.py SHA mismatch: {hashes}"
    return hashes


def check_no_other_inference() -> None:
    raw = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True)
    ppid_map: dict[int, int] = {}
    rows: list[tuple[int, str]] = []
    for line in raw.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        ppid_map[pid] = ppid
        rows.append((pid, cmd))
    ignore: set[int] = set()
    cur = os.getpid()
    while cur and cur not in ignore:
        ignore.add(cur)
        cur = ppid_map.get(cur, 0)
    markers = ("drama3_optimized_engine", "run_exp22_", "run_exp23_", "src/inference.py")
    conflicts = [
        f"{pid} {cmd}"
        for pid, cmd in rows
        if pid not in ignore and not cmd.startswith("tee ") and any(m in cmd for m in markers)
    ]
    assert not conflicts, f"Concurrent inference/benchmark process active: {conflicts}"


def read_meminfo() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "AnonPages", "Active(anon)", "Inactive(anon)", "SwapCached", "SwapTotal", "SwapFree"}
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


def read_vm_status_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmSwap"):
            out[k + "_MiB"] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    return out


def read_nvme_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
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
    raise RuntimeError(f"diskstats device not found: {dev}")


def read_cpu_stat() -> tuple[int, int]:
    parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in parts[:8]]
    return vals[3] + vals[4], sum(vals)


def read_cpu_and_power() -> dict:
    freqs_khz = []
    for p in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq")):
        try:
            freqs_khz.append(int(p.read_text().strip()))
        except OSError:
            pass
    ac_online = "unknown"
    for cand in (Path("/sys/class/power_supply/ACAD/online"), Path("/sys/class/power_supply/AC0/online")):
        if cand.exists():
            ac_online = cand.read_text().strip()
            break
    gov_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    epp_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    load_str = Path("/proc/loadavg").read_text().strip()
    return {
        "loadavg": load_str,
        "load_1m": float(load_str.split()[0]),
        "cpu_freq_mhz_mean": round(statistics.mean(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "cpu_freq_mhz_min": round(min(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "cpu_freq_mhz_max": round(max(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "governor": gov_p.read_text().strip() if gov_p.exists() else "unknown",
        "epp": epp_p.read_text().strip() if epp_p.exists() else "unknown",
        "ac_online": ac_online,
    }


def probe_gpu() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in raw.split(",")]
    return {
        "util_gpu_pct": float(p[0]),
        "util_mem_pct": float(p[1]),
        "vram_used_mib": float(p[2]),
        "vram_total_mib": float(p[3]),
        "temp_c": float(p[4]),
        "power_w": float(p[5]),
        "sm_clock_mhz": float(p[6]),
        "throttle_reasons": p[7],
    }


def read_model_fincore() -> dict:
    files = sorted(MODEL_DIR.glob("*.safetensors")) + [MODEL_DIR / "codec.pth"]
    res_bytes = 0
    tot_bytes = 0
    codec_res = 0
    codec_tot = 0
    if files:
        out = subprocess.check_output(["fincore", "--raw", "--bytes"] + [str(f) for f in files], text=True)
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4:
                continue
            r_b, size_b, fname = int(parts[0]), int(parts[2]), parts[3]
            res_bytes += r_b
            tot_bytes += size_b
            if fname.endswith("codec.pth"):
                codec_res, codec_tot = r_b, size_b
    return {
        "total_res_mib": round(res_bytes / (1024.0 ** 2), 2),
        "total_size_mib": round(tot_bytes / (1024.0 ** 2), 2),
        "total_pct": round(100.0 * res_bytes / max(1, tot_bytes), 2),
        "codec_res_mib": round(codec_res / (1024.0 ** 2), 2),
        "codec_size_mib": round(codec_tot / (1024.0 ** 2), 2),
        "codec_pct": round(100.0 * codec_res / max(1, codec_tot), 2),
    }


def top_processes_summary() -> dict:
    raw = subprocess.check_output(["ps", "-eo", "pid,user,rss,pcpu,comm", "--sort=-rss"], text=True)
    kali_rss = []
    browsers = []
    for line in raw.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, user, rss_kb, cpu, comm = int(parts[0]), parts[1], int(parts[2]), float(parts[3]), parts[4]
        low = comm.lower()
        if any(b in low for b in ("firefox", "chromium", "chrome", "web content", "isolated web")):
            browsers.append({"pid": pid, "user": user, "rss_mib": round(rss_kb / 1024.0, 1), "cpu_pct": cpu, "comm": comm})
        if user == "kali" and rss_kb >= 20000:
            kali_rss.append({"pid": pid, "rss_mib": round(rss_kb / 1024.0, 1), "cpu_pct": cpu, "comm": comm})
    return {"browsers": browsers, "top_kali_rss": kali_rss[:12]}


def load_engine_module(variant: str):
    verify_all_hashes()
    if variant == "Comb17":
        from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
        return PromotedDrama3Engine, apply_accepted_cpu_runtime
    if variant == "S4_A":
        spec = importlib.util.spec_from_file_location("exp23_s4a_backup", str(S4A_BACKUP_PATH))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["exp23_s4a_backup"] = mod
        spec.loader.exec_module(mod)
        return mod.PromotedDrama3Engine, mod.apply_accepted_cpu_runtime
    raise ValueError(f"Unknown variant: {variant}")


def phase2_readiness() -> None:
    TELEM_DIR.mkdir(parents=True, exist_ok=True)
    hashes = verify_all_hashes()
    check_no_other_inference()
    fincore_pre = read_model_fincore()
    ps_pre = top_processes_summary()

    samples = []
    prev_vm = read_vmstat()
    prev_idle, prev_tot = read_cpu_stat()
    prev_ds = read_nvme_diskstats()
    t0 = time.perf_counter()

    for idx in range(1, 13):
        time.sleep(5.0)
        cur_vm = read_vmstat()
        cur_idle, cur_tot = read_cpu_stat()
        cur_ds = read_nvme_diskstats()
        mem = read_meminfo()
        cpu = read_cpu_and_power()
        gpu = probe_gpu()
        ps_cur = top_processes_summary()

        dt = 5.0
        dt_tot = max(1, cur_tot - prev_tot)
        cpu_util = round(100.0 * (1.0 - (cur_idle - prev_idle) / dt_tot), 2)
        nvme_read_mbs = round(((cur_ds["read_sectors"] - prev_ds["read_sectors"]) * 512.0) / (1024.0 ** 2) / dt, 3)
        nvme_write_mbs = round(((cur_ds["write_sectors"] - prev_ds["write_sectors"]) * 512.0) / (1024.0 ** 2) / dt, 3)

        samples.append({
            "sample_idx": idx,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "MemAvailable_MiB": mem["MemAvailable"],
            "Cached_MiB": mem["Cached"],
            "AnonPages_MiB": mem["AnonPages"],
            "SwapUsed_MiB": mem["SwapUsed"],
            "pswpin_delta": cur_vm["pswpin"] - prev_vm["pswpin"],
            "pswpout_delta": cur_vm["pswpout"] - prev_vm["pswpout"],
            "pgmajfault_delta": cur_vm["pgmajfault"] - prev_vm["pgmajfault"],
            "pgsteal_kswapd_delta": cur_vm["pgsteal_kswapd"] - prev_vm["pgsteal_kswapd"],
            "cpu_util_pct": cpu_util,
            "cpu_freq_mhz_mean": cpu["cpu_freq_mhz_mean"],
            "load_1m": cpu["load_1m"],
            "gpu_util_pct": gpu["util_gpu_pct"],
            "gpu_vram_used_mib": gpu["vram_used_mib"],
            "gpu_temp_c": gpu["temp_c"],
            "gpu_sm_clock_mhz": gpu["sm_clock_mhz"],
            "nvme_read_mbs": nvme_read_mbs,
            "nvme_write_mbs": nvme_write_mbs,
            "browsers_present": ps_cur["browsers"],
            "top_kali_rss": ps_cur["top_kali_rss"][:6],
        })
        prev_vm, prev_idle, prev_tot, prev_ds = cur_vm, cur_idle, cur_tot, cur_ds

    mem_vals = [s["MemAvailable_MiB"] for s in samples]
    total_pswpout = sum(s["pswpout_delta"] for s in samples)
    total_kswapd = sum(s["pgsteal_kswapd_delta"] for s in samples)
    total_pgmaj = sum(s["pgmajfault_delta"] for s in samples)
    mem_spread = round(max(mem_vals) - min(mem_vals), 2)
    max_gpu_util = max(s["gpu_util_pct"] for s in samples)
    mean_cpu_util = round(statistics.mean(s["cpu_util_pct"] for s in samples), 2)
    mean_nvme_r = round(statistics.mean(s["nvme_read_mbs"] for s in samples), 3)
    fincore_post = read_model_fincore()

    host_stable = (
        total_pswpout == 0
        and total_kswapd <= 50000
        and min(mem_vals) >= 11000.0
        and mem_spread <= 500.0
        and max_gpu_util <= 5.0
        and mean_cpu_util <= 25.0
        and mean_nvme_r <= 10.0
    )

    out = {
        "hashes": hashes,
        "fincore_pre": fincore_pre,
        "fincore_post": fincore_post,
        "initial_processes": ps_pre,
        "total_60s_pswpout": total_pswpout,
        "total_60s_pgmajfault": total_pgmaj,
        "total_60s_pgsteal_kswapd": total_kswapd,
        "min_MemAvailable_MiB": min(mem_vals),
        "max_MemAvailable_MiB": max(mem_vals),
        "MemAvailable_spread_MiB": mem_spread,
        "mean_cpu_util_pct": mean_cpu_util,
        "max_gpu_util_pct": max_gpu_util,
        "mean_nvme_read_mbs": mean_nvme_r,
        "host_stable": host_stable,
        "samples_5s": samples,
    }
    (TELEM_DIR / "phase2_readiness_60s.json").write_text(json.dumps(out, indent=2) + "\n")
    summary = {k: v for k, v in out.items() if k != "samples_5s" and k != "initial_processes"}
    print(json.dumps(summary, indent=2))
    assert host_stable, f"Host readiness failed: {summary}"


def run_worker(variant: str, run_tag: str, mode: str, out_json: Path) -> None:
    verify_all_hashes()
    check_no_other_inference()

    gpu_pre = probe_gpu()
    cpu_pre = read_cpu_and_power()
    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    ds_pre = read_nvme_diskstats()
    fincore_pre = read_model_fincore()

    EngineCls, apply_cpu = load_engine_module(variant)
    apply_cpu()

    t_init0 = time.perf_counter()
    engine = EngineCls(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0

    vc = engine.vram_cache
    expected_policy = "adaptive_lfu" if variant == "S4_A" else "hybrid_comb17"
    assert vc.policy == expected_policy and vc.cap == 160, (vc.policy, vc.cap)

    snap = {"pf": None, "ar": None, "res_after_close": -1}
    orig_reset = engine.reset_stats
    orig_close = engine.close

    def _on_reset() -> None:
        if vc.step_counter > 0 and snap["pf"] is None:
            snap["pf"] = {
                "hits": int(vc.hits),
                "misses": int(vc.misses),
                "admissions": int(vc.admissions),
                "evictions": int(vc.evictions),
                "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
                "bytes_h2d": int(engine.bytes_h2d),
                "h2d_calls": int(engine.h2d_calls),
                "bytes_ssd_logical": int(engine.bytes_ssd_logical),
            }
        orig_reset()

    def _on_close() -> None:
        if snap["ar"] is None:
            snap["ar"] = {
                "hits": int(vc.hits),
                "misses": int(vc.misses),
                "admissions": int(vc.admissions),
                "evictions": int(vc.evictions),
                "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
                "audio_decoder_s": round(float(engine.audio_decoder_s), 4),
                "bytes_h2d": int(engine.bytes_h2d),
                "h2d_calls": int(engine.h2d_calls),
                "bytes_ssd_logical": int(engine.bytes_ssd_logical),
                "resident_end": int(vc.resident_count()),
            }
        orig_close()
        snap["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _on_reset  # type: ignore[method-assign]
    engine.close = _on_close  # type: ignore[method-assign]

    during_samples = []
    stop_ev = threading.Event()
    prev_ds = ds_pre

    def _sampler() -> None:
        nonlocal prev_ds
        t0 = time.perf_counter()
        while not stop_ev.wait(5.0):
            try:
                m = read_meminfo()
                vm = read_vmstat()
                cp = read_cpu_and_power()
                gp = probe_gpu()
                pvm = read_vm_status_mib()
                ds = read_nvme_diskstats()
                during_samples.append({
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "MemAvailable_MiB": m["MemAvailable"],
                    "Cached_MiB": m["Cached"],
                    "SwapUsed_MiB": m["SwapUsed"],
                    "proc_VmSwap_MiB": pvm.get("VmSwap_MiB", 0.0),
                    "pswpout_delta": int(vm["pswpout"] - vm_pre["pswpout"]),
                    "pgmajfault_delta": int(vm["pgmajfault"] - vm_pre["pgmajfault"]),
                    "pgsteal_kswapd_delta": int(vm["pgsteal_kswapd"] - vm_pre["pgsteal_kswapd"]),
                    "nvme_read_mbs": round(((ds["read_sectors"] - prev_ds["read_sectors"]) * 512.0) / (1024.0 ** 2) / 5.0, 2),
                    "cpu_freq_mhz_mean": cp["cpu_freq_mhz_mean"],
                    "load_1m": cp["load_1m"],
                    "gpu_util_pct": gp["util_gpu_pct"],
                    "gpu_temp_c": gp["temp_c"],
                    "gpu_throttle": gp["throttle_reasons"],
                })
                prev_ds = ds
            except Exception:
                pass

    sampler_th = threading.Thread(target=_sampler, daemon=True)
    sampler_th.start()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wav = RAW_DIR / f"{run_tag}.wav"
    try:
        res = engine.generate(PROMPT_TEXT, out_wav=tmp_wav, seed=SEED)
    finally:
        stop_ev.set()
        sampler_th.join(timeout=2.0)

    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames), "Token parity mismatch!"
    assert int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert snap["res_after_close"] == 0

    vm_proc = read_vm_status_mib()
    mem_post = read_meminfo()
    vm_post = read_vmstat()
    ds_post = read_nvme_diskstats()
    cpu_post = read_cpu_and_power()
    gpu_post = probe_gpu()
    fincore_post = read_model_fincore()
    verify_all_hashes()

    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_tail_s = e2e_s - prefill_s - ar_s

    nvme_read_sectors = ds_post["read_sectors"] - ds_pre["read_sectors"]
    nvme_read_mib = round((nvme_read_sectors * 512.0) / (1024.0 ** 2), 2)
    nvme_io_ticks_ms = int(ds_post["io_ticks_ms"] - ds_pre["io_ticks_ms"])
    nvme_rd_ticks_ms = int(ds_post["read_ticks_ms"] - ds_pre["read_ticks_ms"])
    nvme_reqs = int(ds_post["reads_completed"] - ds_pre["reads_completed"])

    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    guard_headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)
    assert guard_headroom >= 0.0, f"VRAM guard violated: {peak_res}"

    payload = {
        "variant": variant,
        "mode": mode,
        "run_tag": run_tag,
        "policy": expected_policy,
        "cache_cap": 160,
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_tail_s, 4),
            "e2e_s": round(e2e_s, 4),
            "pf_expert_io_wait_s": snap["pf"]["expert_io_wait_s"],
            "pf_expert_compute_enqueue_s": snap["pf"]["expert_compute_enqueue_s"],
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
            "ar_expert_compute_enqueue_s": snap["ar"]["expert_compute_enqueue_s"],
            "ar_audio_decoder_s": snap["ar"]["audio_decoder_s"],
        },
        "cache": {"pf": snap["pf"], "ar": snap["ar"]},
        "data_movement": {
            "pf_bytes_h2d": snap["pf"]["bytes_h2d"],
            "pf_h2d_mib": round(snap["pf"]["bytes_h2d"] / (1024.0 ** 2), 2),
            "pf_h2d_calls": snap["pf"]["h2d_calls"],
            "ar_bytes_h2d": snap["ar"]["bytes_h2d"],
            "ar_h2d_mib": round(snap["ar"]["bytes_h2d"] / (1024.0 ** 2), 2),
            "ar_h2d_calls": snap["ar"]["h2d_calls"],
            "ar_ssd_logical_mib": round(snap["ar"]["bytes_ssd_logical"] / (1024.0 ** 2), 2),
        },
        "nvme": {
            "read_mib": nvme_read_mib,
            "reads_completed": nvme_reqs,
            "avg_req_kib": round((nvme_read_sectors * 0.5) / max(1, nvme_reqs), 2),
            "io_ticks_ms": nvme_io_ticks_ms,
            "rd_ticks_ms": nvme_rd_ticks_ms,
            "bw_over_io_ticks_mbs": round(nvme_read_mib / max(0.001, nvme_io_ticks_ms / 1000.0), 2),
            "bw_over_e2e_mbs": round(nvme_read_mib / e2e_s, 2),
            "avg_qd_approx": round((ds_post["time_in_queue_ms"] - ds_pre["time_in_queue_ms"]) / max(1, nvme_io_ticks_ms), 2),
        },
        "vram": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": guard_headroom,
        },
        "parity": {
            "tokens": 319,
            "frames": 29,
            "natural_eos": True,
            "eos_token_id": int(frames_t[-1, 0].item()),
            "last_token_pos": int(frames_t.shape[0] - 1),
            "wav_sha256": wav_sha,
            "resident_after_close": snap["res_after_close"],
        },
        "fincore_pre": fincore_pre,
        "fincore_post": fincore_post,
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "cpu_pre": cpu_pre,
        "cpu_post": cpu_post,
        "gpu_pre": gpu_pre,
        "gpu_post": gpu_post,
        "proc_vm": vm_proc,
        "vmstat_deltas": vm_delta,
        "during_samples": during_samples,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[RUN] {run_tag} ({variant}): e2e={e2e_s:.4f}s (pf={prefill_s:.4f}, ar={ar_s:.4f}, dac={dac_tail_s:.4f}, "
        f"ar_io={snap['ar']['expert_io_wait_s']:.4f}) nvme={nvme_read_mib:.1f}MiB@{payload['nvme']['bw_over_io_ticks_mbs']:.1f}MB/s "
        f"pgsteal={vm_delta['pgsteal_kswapd']} pswpout={vm_delta['pswpout']} pgmaj={vm_delta['pgmajfault']} VmSwap={vm_proc.get('VmSwap_MiB',0.0):.1f}",
        flush=True,
    )
    if mode == "measured":
        assert vm_delta["pswpout"] == 0, f"STOP CONDITION: measured pswpout={vm_delta['pswpout']} > 0"
    assert vm_proc.get("VmSwap_MiB", 0.0) == 0.0, f"STOP CONDITION: VmSwap={vm_proc.get('VmSwap_MiB')} > 0"


def bootstrap_ci(vals: list[float], n_resamp: int = 10000, seed: int = 42) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamp, len(arr)))
    means = arr[idx].mean(axis=1)
    meds = np.median(arr[idx], axis=1)
    return {
        "mean_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "median_ci95": [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)],
    }


def summarize_results(warmups: list[dict], pairs: list[dict], p2: dict) -> dict:
    s4a_runs = [p["S4_A"] for p in pairs]
    c17_runs = [p["Comb17"] for p in pairs]
    deltas_e2e = [round(a["timings_s"]["e2e_s"] - b["timings_s"]["e2e_s"], 4) for a, b in zip(s4a_runs, c17_runs)]
    deltas_pf = [round(a["timings_s"]["prefill_s"] - b["timings_s"]["prefill_s"], 4) for a, b in zip(s4a_runs, c17_runs)]
    deltas_ar = [round(a["timings_s"]["ar_s"] - b["timings_s"]["ar_s"], 4) for a, b in zip(s4a_runs, c17_runs)]
    deltas_dac = [round(a["timings_s"]["dac_plus_tail_s"] - b["timings_s"]["dac_plus_tail_s"], 4) for a, b in zip(s4a_runs, c17_runs)]
    deltas_ario = [round(a["timings_s"]["ar_expert_io_wait_s"] - b["timings_s"]["ar_expert_io_wait_s"], 4) for a, b in zip(s4a_runs, c17_runs)]
    deltas_nvme = [round(a["nvme"]["read_mib"] - b["nvme"]["read_mib"], 2) for a, b in zip(s4a_runs, c17_runs)]

    def _agg(rs: list[dict]) -> dict:
        e2es = [r["timings_s"]["e2e_s"] for r in rs]
        pfs = [r["timings_s"]["prefill_s"] for r in rs]
        ars = [r["timings_s"]["ar_s"] for r in rs]
        dacs = [r["timings_s"]["dac_plus_tail_s"] for r in rs]
        arios = [r["timings_s"]["ar_expert_io_wait_s"] for r in rs]
        nvmes = [r["nvme"]["read_mib"] for r in rs]
        return {
            "e2e_median_s": round(statistics.median(e2es), 4),
            "e2e_mean_s": round(statistics.mean(e2es), 4),
            "e2e_std_s": round(statistics.stdev(e2es), 4),
            "prefill_median_s": round(statistics.median(pfs), 4),
            "ar_median_s": round(statistics.median(ars), 4),
            "dac_plus_tail_median_s": round(statistics.median(dacs), 4),
            "ar_expert_io_wait_median_s": round(statistics.median(arios), 4),
            "nvme_read_mib_median": round(statistics.median(nvmes), 2),
        }

    s4a_agg = _agg(s4a_runs)
    c17_agg = _agg(c17_runs)
    wins = sum(1 for d in deltas_e2e if d > 0)
    summary = {
        "n_pairs": len(pairs),
        "wins_comb17": wins,
        "losses_comb17": len(pairs) - wins,
        "S4_A": s4a_agg,
        "Comb17": c17_agg,
        "paired_deltas_S4A_minus_Comb17": {
            "e2e_s": deltas_e2e,
            "e2e_median_gain_s": round(statistics.median(deltas_e2e), 4),
            "e2e_mean_gain_s": round(statistics.mean(deltas_e2e), 4),
            "e2e_std_s": round(statistics.stdev(deltas_e2e), 4),
            "e2e_median_gain_pct": round(100.0 * statistics.median(deltas_e2e) / s4a_agg["e2e_median_s"], 2),
            "e2e_ci95": bootstrap_ci(deltas_e2e),
            "prefill_median_gain_s": round(statistics.median(deltas_pf), 4),
            "ar_median_gain_s": round(statistics.median(deltas_ar), 4),
            "ar_mean_gain_s": round(statistics.mean(deltas_ar), 4),
            "ar_ci95": bootstrap_ci(deltas_ar),
            "dac_plus_tail_median_gain_s": round(statistics.median(deltas_dac), 4),
            "ar_io_wait_median_gain_s": round(statistics.median(deltas_ario), 4),
            "nvme_read_mib_deltas": deltas_nvme,
        },
    }
    return {
        "hashes": verify_all_hashes(),
        "phase2_readiness_summary": {k: v for k, v in p2.items() if k not in ("samples_5s", "initial_processes")},
        "warmups": warmups,
        "pairs": [
            {
                "pair_idx": i + 1,
                "order": PAIR_ORDERS[i],
                "S4_A_e2e_s": p["S4_A"]["timings_s"]["e2e_s"],
                "Comb17_e2e_s": p["Comb17"]["timings_s"]["e2e_s"],
                "delta_e2e_s": deltas_e2e[i],
                "delta_pf_s": deltas_pf[i],
                "delta_ar_s": deltas_ar[i],
                "delta_dac_s": deltas_dac[i],
                "delta_ar_io_s": deltas_ario[i],
                "S4_A_pswpout": p["S4_A"]["vmstat_deltas"]["pswpout"],
                "Comb17_pswpout": p["Comb17"]["vmstat_deltas"]["pswpout"],
                "S4_A_pgmaj": p["S4_A"]["vmstat_deltas"]["pgmajfault"],
                "Comb17_pgmaj": p["Comb17"]["vmstat_deltas"]["pgmajfault"],
            }
            for i, p in enumerate(pairs)
        ],
        "summary": summary,
    }


def phase3_paired() -> None:
    p2_path = TELEM_DIR / "phase2_readiness_60s.json"
    assert p2_path.exists(), "Run --phase2 first!"
    p2 = json.loads(p2_path.read_text())
    assert p2["host_stable"], "Host readiness did not pass!"

    script = str(Path(__file__).resolve())
    warmups = []
    for w_idx, var in enumerate(["S4_A", "Comb17", "S4_A", "Comb17"], 1):
        out_p = RAW_DIR / f"warmup_{w_idx:02d}_{var}.json"
        subprocess.run([sys.executable, script, "--worker", var, f"warmup_{w_idx:02d}_{var}", "warmup", str(out_p)], check=True)
        warmups.append(json.loads(out_p.read_text()))
        time.sleep(2.0)

    pairs = []
    for p_idx, order in enumerate(PAIR_ORDERS, 1):
        pair_map = {}
        for pos, ch in enumerate(order):
            var = "S4_A" if ch == "A" else "Comb17"
            tag = f"pair{p_idx:02d}_{order}_{var}"
            out_p = RAW_DIR / f"{tag}.json"
            subprocess.run([sys.executable, script, "--worker", var, tag, "measured", str(out_p)], check=True)
            pair_map[var] = json.loads(out_p.read_text())
            time.sleep(2.0)
        pairs.append(pair_map)

    results = summarize_results(warmups, pairs, p2)
    (PHASE0_DIR / "experiment23_0_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["summary"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase2", action="store_true")
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--worker", nargs=4, metavar=("VARIANT", "TAG", "MODE", "OUT_JSON"))
    args = ap.parse_args()
    if args.worker:
        run_worker(args.worker[0], args.worker[1], args.worker[2], Path(args.worker[3]))
    elif args.phase2:
        phase2_readiness()
    elif args.phase3:
        phase3_paired()
    else:
        ap.error("Specify --phase2, --phase3, or --worker")


if __name__ == "__main__":
    main()
