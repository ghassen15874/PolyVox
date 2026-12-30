"""Experiment 22.7 — Clean Paired Performance Revalidation (`S4_A` vs. `Comb17`).

Read-only performance-only revalidation on `ref_hello29` ("Hello world!", seed=42):
  - `A = S4_A` (`src/drama3_optimized_engine.py`, SHA256 `48cd0b...`)
  - `B = Comb17` (`experiments/exp22/phase6/promotion/drama3_optimized_engine.comb17_candidate.py`,
                  SHA256 `047b1be...`, loaded via importlib without touching production!)
  - Warm-up: 1 S4_A + 1 Comb17 (excluded from measured statistics)
  - Measured: 6 balanced interleaved pairs `AB / BA / BA / AB / AB / BA` (12 runs)
  - `audit_d2d=False`, `audit_events=False`, `audit_invariants=False`
  - Captures before, during (5s lightweight sampler), and after host/GPU telemetry.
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

PHASE7_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE7_DIR.parent
REPO_ROOT = PHASE7_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
CODEC_PATH = MODEL_DIR / "codec.pth"
CANDIDATE_PATH = EXP22_DIR / "phase6" / "promotion" / "drama3_optimized_engine.comb17_candidate.py"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

RAW_DIR = PHASE7_DIR / "raw_runs"
TELEM_DIR = PHASE7_DIR / "host_telemetry"
LOGS_DIR = PHASE7_DIR / "logs"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_CAND_SHA256 = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"

PROMPT_TEXT = "Hello world!"
SEED = 42
PAIR_ORDERS = ["AB", "BA", "BA", "AB", "AB", "BA"]
HARD_VRAM_GUARD_MIB = 3788.8
EXPERT_BYTES = 3_146_496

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
        "src_drama3_optimized_engine.py": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
        "comb17_candidate": sha256_file(CANDIDATE_PATH),
    }
    assert hashes["src_drama3_optimized_engine.py"] == EXPECTED_S4A_SHA256, hashes
    assert hashes["src_inference.py"] == EXPECTED_INF_SHA256, hashes
    assert hashes["src_dac_codec.py"] == EXPECTED_DAC_SHA256, hashes
    assert hashes["comb17_candidate"] == EXPECTED_CAND_SHA256, hashes
    return hashes


def check_no_other_inference() -> None:
    raw = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True)
    ppid_map: dict[int, int] = {}
    rows: list[tuple[int, str]] = []
    for line in raw.splitlines()[1:]:
        line_s = line.strip()
        if not line_s:
            continue
        parts = line_s.split(None, 2)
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
    markers = ("drama3_optimized_engine", "run_exp22_", "test_exp22_", "run_exp21a_r.py", "src/inference.py")
    conflicts = [f"{pid} {cmd}" for pid, cmd in rows if pid not in ignore and not cmd.startswith("tee ") and any(m in cmd for m in markers)]
    assert not conflicts, f"Concurrent inference process active: {conflicts}"


def read_meminfo() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "SwapCached", "SwapTotal", "SwapFree"}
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
        "governor": gov_p.read_text().strip() if gov_p.exists() else "unknown",
        "epp": epp_p.read_text().strip() if epp_p.exists() else "unknown",
        "ac_online": ac_online,
    }


def probe_gpu() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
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
    }


def check_host_readiness() -> dict:
    hashes = verify_all_hashes()
    check_no_other_inference()
    m0, v0 = read_meminfo(), read_vmstat()
    time.sleep(4.0)
    m1, v1 = read_meminfo(), read_vmstat()
    vm_d = {k: int(v1[k] - v0[k]) for k in v0}
    gpu = probe_gpu()
    cpu = read_cpu_and_power()
    top_rss = subprocess.check_output(["ps", "-eo", "pid,rss,pmem,pcpu,comm", "--sort=-rss"], text=True).splitlines()[:12]
    ready = (m1["MemAvailable"] >= 10500.0 and vm_d["pswpout"] == 0 and gpu["util_gpu_pct"] <= 5.0)
    info = {
        "hashes": hashes,
        "mem_t0": m0,
        "mem_t1": m1,
        "delta_4s_vmstat": vm_d,
        "gpu": gpu,
        "cpu": cpu,
        "top_rss": top_rss,
        "host_ready": ready,
    }
    TELEM_DIR.mkdir(parents=True, exist_ok=True)
    (TELEM_DIR / "readiness_gate.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def load_engine_module(variant: str):
    if variant == "S4_A":
        from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
        return PromotedDrama3Engine, apply_accepted_cpu_runtime
    # Load exact validated Comb17 candidate module without modifying src/ or promotion/
    spec = importlib.util.spec_from_file_location("exp22_7_comb17_candidate", str(CANDIDATE_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp22_7_comb17_candidate"] = mod
    spec.loader.exec_module(mod)
    return mod.PromotedDrama3Engine, mod.apply_accepted_cpu_runtime


def run_worker(variant: str, run_tag: str, mode: str, out_json: Path) -> None:
    verify_all_hashes()
    check_no_other_inference()

    gpu_pre = probe_gpu()
    cpu_pre = read_cpu_and_power()
    mem_pre = read_meminfo()
    vm_pre = read_vmstat()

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
                "bytes_h2d": int(engine.bytes_h2d),
                "h2d_calls": int(engine.h2d_calls),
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
                "bytes_h2d": int(engine.bytes_h2d),
                "h2d_calls": int(engine.h2d_calls),
                "resident_end": int(vc.resident_count()),
            }
        orig_close()
        snap["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _on_reset  # type: ignore[method-assign]
    engine.close = _on_close  # type: ignore[method-assign]

    # Lightweight 5s telemetry sampler during execution (reads /proc only + nvidia-smi)
    during_samples: list[dict] = []
    stop_ev = threading.Event()

    def _sampler() -> None:
        t_start = time.perf_counter()
        while not stop_ev.wait(5.0):
            try:
                m = read_meminfo()
                vm = read_vmstat()
                cp = read_cpu_and_power()
                gp = probe_gpu()
                pvm = read_vm_status_mib()
                during_samples.append({
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                    "MemAvailable_MiB": m["MemAvailable"],
                    "SwapUsed_MiB": m["SwapUsed"],
                    "proc_VmSwap_MiB": pvm.get("VmSwap_MiB", 0.0),
                    "pswpout_delta": int(vm["pswpout"] - vm_pre["pswpout"]),
                    "pswpin_delta": int(vm["pswpin"] - vm_pre["pswpin"]),
                    "pgmajfault_delta": int(vm["pgmajfault"] - vm_pre["pgmajfault"]),
                    "load_1m": cp["load_1m"],
                    "cpu_freq_mhz_mean": cp["cpu_freq_mhz_mean"],
                    "gpu_util_pct": gp["util_gpu_pct"],
                    "gpu_temp_c": gp["temp_c"],
                })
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
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert snap["res_after_close"] == 0

    vm_proc = read_vm_status_mib()
    mem_post = read_meminfo()
    vm_post = read_vmstat()
    cpu_post = read_cpu_and_power()
    gpu_post = probe_gpu()
    verify_all_hashes()

    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_tail_s = e2e_s - prefill_s - ar_s

    during_summary = {
        "n_samples": len(during_samples),
        "min_MemAvailable_MiB": min([s["MemAvailable_MiB"] for s in during_samples] + [mem_pre["MemAvailable"], mem_post["MemAvailable"]]),
        "max_SwapUsed_MiB": max([s["SwapUsed_MiB"] for s in during_samples] + [mem_pre["SwapUsed"], mem_post["SwapUsed"]]),
        "max_proc_VmSwap_MiB": max([s["proc_VmSwap_MiB"] for s in during_samples] + [vm_proc.get("VmSwap_MiB", 0.0)]),
        "max_gpu_temp_c": max([s["gpu_temp_c"] for s in during_samples] + [gpu_pre["temp_c"], gpu_post["temp_c"]]),
        "samples": during_samples,
    }
    (TELEM_DIR / f"{run_tag}_during.json").write_text(json.dumps(during_summary, indent=2) + "\n")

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
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
        },
        "cache": {
            "pf": snap["pf"],
            "ar": snap["ar"],
        },
        "vram": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - float(res["peak_ar_reserved_mib"]), 2),
        },
        "parity": {
            "tokens": int(frames_t.numel()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": bool(res["natural_eos"]),
            "wav_sha256": wav_sha,
            "resident_after_close": snap["res_after_close"],
        },
        "system_pre": {"gpu": gpu_pre, "cpu": cpu_pre, "mem": mem_pre},
        "system_during_summary": {k: v for k, v in during_summary.items() if k != "samples"},
        "system_post": {
            "gpu": gpu_post,
            "cpu": cpu_post,
            "mem": mem_post,
            "proc_vm": vm_proc,
            "vmstat_deltas": vm_delta,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def spawn(variant: str, run_tag: str, mode: str) -> dict:
    out_json = RAW_DIR / f"{run_tag}.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--variant",
            variant,
            "--run-tag",
            run_tag,
            "--mode",
            mode,
            "--out-json",
            str(out_json),
        ],
        check=True,
    )
    return json.loads(out_json.read_text())


def bootstrap_ci(vals: np.ndarray, stat_fn, n_boot: int = 10000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = stat_fn(vals[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_pairs(pairs: list[dict]) -> dict:
    a_e2e = np.array([p["A"]["timings_s"]["e2e_s"] for p in pairs], dtype=np.float64)
    b_e2e = np.array([p["B"]["timings_s"]["e2e_s"] for p in pairs], dtype=np.float64)
    gains = a_e2e - b_e2e
    a_ar = np.array([p["A"]["timings_s"]["ar_s"] for p in pairs], dtype=np.float64)
    b_ar = np.array([p["B"]["timings_s"]["ar_s"] for p in pairs], dtype=np.float64)
    a_pf = np.array([p["A"]["timings_s"]["prefill_s"] for p in pairs], dtype=np.float64)
    b_pf = np.array([p["B"]["timings_s"]["prefill_s"] for p in pairs], dtype=np.float64)
    a_dac = np.array([p["A"]["timings_s"]["dac_plus_tail_s"] for p in pairs], dtype=np.float64)
    b_dac = np.array([p["B"]["timings_s"]["dac_plus_tail_s"] for p in pairs], dtype=np.float64)

    def _s(arr: np.ndarray) -> dict:
        return {
            "n": int(len(arr)),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    return {
        "n_pairs": len(pairs),
        "S4_A_e2e_s": _s(a_e2e),
        "Comb17_e2e_s": _s(b_e2e),
        "paired_gain_s_A_minus_B": {
            **_s(gains),
            "median_pct": round(100.0 * float(np.median(gains)) / float(np.median(a_e2e)), 2),
            "mean_pct": round(100.0 * float(np.mean(gains)) / float(np.mean(a_e2e)), 2),
            "bootstrap_95ci_mean_s": bootstrap_ci(gains, np.mean),
            "bootstrap_95ci_median_s": bootstrap_ci(gains, np.median),
            "comb17_wins": int(np.sum(gains > 0)),
            "s4a_wins": int(np.sum(gains < 0)),
        },
        "stage_gains_A_minus_B": {
            "ar_s": _s(a_ar - b_ar),
            "ar_bootstrap_95ci_mean_s": bootstrap_ci(a_ar - b_ar, np.mean),
            "prefill_s": _s(a_pf - b_pf),
            "dac_plus_tail_s": _s(a_dac - b_dac),
        },
    }


def safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def evaluate_pair_contamination(a: dict, b: dict) -> list[str]:
    """Objective per-pair check: flags swap pressure, GPU anomalies, or asymmetric fault pressure."""
    flags = []
    for lbl, rec in (("S4_A", a), ("Comb17", b)):
        vmd = rec["system_post"]["vmstat_deltas"]
        if vmd["pswpout"] > 0:
            flags.append(f"{lbl}:pswpout={vmd['pswpout']}")
        if rec["system_during_summary"]["max_proc_VmSwap_MiB"] > 0.0:
            flags.append(f"{lbl}:proc_vmswap={rec['system_during_summary']['max_proc_VmSwap_MiB']}")
        if rec["system_pre"]["gpu"]["util_gpu_pct"] > 5.0 or rec["system_during_summary"]["max_gpu_temp_c"] >= 85.0:
            flags.append(f"{lbl}:gpu_anomaly")
    maj_a = a["system_post"]["vmstat_deltas"]["pgmajfault"]
    maj_b = b["system_post"]["vmstat_deltas"]["pgmajfault"]
    if abs(maj_a - maj_b) > 1000:
        flags.append(f"asymmetric_pgmajfault:{maj_a}_vs_{maj_b}")
    mem_a = a["system_during_summary"]["min_MemAvailable_MiB"]
    mem_b = b["system_during_summary"]["min_MemAvailable_MiB"]
    if abs(mem_a - mem_b) > 250.0:
        flags.append(f"asymmetric_memAvail:{mem_a}_vs_{mem_b}")
    return flags


def analyze_from_disk() -> None:
    readiness = json.loads((TELEM_DIR / "readiness_gate.json").read_text())
    w_a = json.loads((RAW_DIR / "warmup_01_S4_A.json").read_text())
    w_b = json.loads((RAW_DIR / "warmup_02_Comb17.json").read_text())
    pairs = []
    for pidx, order in enumerate(PAIR_ORDERS, start=1):
        a = json.loads((RAW_DIR / f"pair{pidx:02d}_{order}_S4_A.json").read_text())
        b = json.loads((RAW_DIR / f"pair{pidx:02d}_{order}_Comb17.json").read_text())
        flags = evaluate_pair_contamination(a, b)
        pairs.append({
            "pair_index": pidx,
            "order": order,
            "gain_e2e_s": round(a["timings_s"]["e2e_s"] - b["timings_s"]["e2e_s"], 4),
            "gain_ar_s": round(a["timings_s"]["ar_s"] - b["timings_s"]["ar_s"], 4),
            "gain_prefill_s": round(a["timings_s"]["prefill_s"] - b["timings_s"]["prefill_s"], 4),
            "gain_dac_s": round(a["timings_s"]["dac_plus_tail_s"] - b["timings_s"]["dac_plus_tail_s"], 4),
            "clean": len(flags) == 0,
            "contamination_flags": flags,
            "A": a,
            "B": b,
        })
    finalize_results(readiness, w_a, w_b, pairs)


def finalize_results(readiness: dict, w_a: dict, w_b: dict, pairs: list[dict]) -> None:
    hashes_post = verify_all_hashes()
    all_stats = summarize_pairs(pairs)
    clean_pairs = [p for p in pairs if p["clean"]]
    clean_stats = summarize_pairs(clean_pairs) if len(clean_pairs) >= 2 else None

    all_runs = [p[k] for p in pairs for k in ("A", "B")]
    e2e_v = np.array([r["timings_s"]["e2e_s"] for r in all_runs])
    ar_v = np.array([r["timings_s"]["ar_s"] for r in all_runs])
    dac_v = np.array([r["timings_s"]["dac_plus_tail_s"] for r in all_runs])
    maj_v = np.array([r["system_post"]["vmstat_deltas"]["pgmajfault"] for r in all_runs])
    swp_v = np.array([r["system_post"]["vmstat_deltas"]["pswpout"] for r in all_runs])
    mem_min_v = np.array([r["system_during_summary"]["min_MemAvailable_MiB"] for r in all_runs])
    load_v = np.array([r["system_pre"]["cpu"]["load_1m"] for r in all_runs])
    freq_v = np.array([r["system_pre"]["cpu"]["cpu_freq_mhz_mean"] or 0.0 for r in all_runs])
    temp_v = np.array([r["system_during_summary"]["max_gpu_temp_c"] for r in all_runs])

    correlations = {
        "n_runs": len(all_runs),
        "e2e_vs_pgmajfault": safe_corr(e2e_v, maj_v),
        "e2e_vs_pswpout": safe_corr(e2e_v, swp_v),
        "e2e_vs_min_MemAvailable": safe_corr(e2e_v, mem_min_v),
        "e2e_vs_pre_load1m": safe_corr(e2e_v, load_v),
        "e2e_vs_pre_cpu_freq": safe_corr(e2e_v, freq_v),
        "e2e_vs_max_gpu_temp": safe_corr(e2e_v, temp_v),
        "dac_vs_pgmajfault": safe_corr(dac_v, maj_v),
        "dac_vs_pswpout": safe_corr(dac_v, swp_v),
        "ar_vs_pgmajfault": safe_corr(ar_v, maj_v),
    }

    wins_all = all_stats["paired_gain_s_A_minus_B"]["comb17_wins"]
    if len(clean_pairs) < 3:
        verdict = "HOST CONTAMINATION"
    elif (
        wins_all >= 5
        and clean_stats is not None
        and clean_stats["paired_gain_s_A_minus_B"]["median"] > 0.0
        and clean_stats["paired_gain_s_A_minus_B"]["min"] >= -0.05
    ):
        verdict = "COMB17 REVALIDATED"
    elif all_stats["paired_gain_s_A_minus_B"]["median"] <= 0.0:
        verdict = "NO REPRODUCIBLE IMPROVEMENT"
    else:
        verdict = "INSUFFICIENT EVIDENCE"

    out = {
        "verdict": verdict,
        "hashes_pre": readiness["hashes"],
        "hashes_post": hashes_post,
        "readiness_gate": readiness,
        "warmup_runs": [w_a, w_b],
        "n_clean_pairs": len(clean_pairs),
        "all_pairs_statistics": all_stats,
        "clean_pairs_statistics": clean_stats,
        "host_pressure_correlations": correlations,
        "pairs": pairs,
    }
    (PHASE7_DIR / "exp22_7_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "verdict": verdict,
        "n_clean_pairs": len(clean_pairs),
        "clean_pair_indices": [p["pair_index"] for p in clean_pairs],
        "flagged_pairs": [{"pair_index": p["pair_index"], "flags": p["contamination_flags"]} for p in pairs if not p["clean"]],
        "all_pairs_statistics": all_stats,
        "clean_pairs_statistics": clean_stats,
        "correlations": correlations,
    }, indent=2))


def run_benchmark() -> None:
    readiness = check_host_readiness()
    if not readiness["host_ready"]:
        out = {"verdict": "HOST NOT READY", "readiness": readiness}
        (PHASE7_DIR / "exp22_7_results.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        return

    w_a = spawn("S4_A", "warmup_01_S4_A", "warmup")
    time.sleep(2.0)
    w_b = spawn("Comb17", "warmup_02_Comb17", "warmup")
    time.sleep(2.0)

    pairs = []
    for pidx, order in enumerate(PAIR_ORDERS, start=1):
        first = "S4_A" if order == "AB" else "Comb17"
        second = "Comb17" if order == "AB" else "S4_A"
        r1 = spawn(first, f"pair{pidx:02d}_{order}_{first}", "measured")
        time.sleep(2.0)
        r2 = spawn(second, f"pair{pidx:02d}_{order}_{second}", "measured")
        time.sleep(2.0)
        a, b = (r1, r2) if order == "AB" else (r2, r1)
        flags = evaluate_pair_contamination(a, b)
        pairs.append({
            "pair_index": pidx,
            "order": order,
            "gain_e2e_s": round(a["timings_s"]["e2e_s"] - b["timings_s"]["e2e_s"], 4),
            "gain_ar_s": round(a["timings_s"]["ar_s"] - b["timings_s"]["ar_s"], 4),
            "gain_prefill_s": round(a["timings_s"]["prefill_s"] - b["timings_s"]["prefill_s"], 4),
            "gain_dac_s": round(a["timings_s"]["dac_plus_tail_s"] - b["timings_s"]["dac_plus_tail_s"], 4),
            "clean": len(flags) == 0,
            "contamination_flags": flags,
            "A": a,
            "B": b,
        })

    finalize_results(readiness, w_a, w_b, pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--variant", choices=["S4_A", "Comb17"])
    ap.add_argument("--run-tag")
    ap.add_argument("--mode", default="measured")
    ap.add_argument("--out-json")
    ap.add_argument("--reanalyze", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_worker(args.variant, args.run_tag, args.mode, Path(args.out_json))
    elif args.reanalyze:
        analyze_from_disk()
    else:
        run_benchmark()


if __name__ == "__main__":
    main()
