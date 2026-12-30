"""Experiment 22.5 Phase B — Controlled Multi-Workload E2E Benchmark.

Evaluates each verified workload independently using isolated subprocesses:
  - Warm-up: 1 S4_A + 1 Comb17 (excluded from measurements)
  - Primary E2E: 6 balanced interleaved pairs (AB, BA, BA, AB, AB, BA) with
    `audit_d2d=False`, `audit_events=False`, `audit_invariants=False`.
  - Separate labeled diagnostics: 1 pair (`audit_events=True`, `audit_d2d=True`)
    per workload for GPU H2D/D2D and CPU cache-management breakdown.

Usage:
  python run_exp22_5_phase_b.py --workload ref_hello29
  python run_exp22_5_phase_b.py --workload short_prompt
  python run_exp22_5_phase_b.py --workload long90
  python run_exp22_5_phase_b.py --aggregate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PHASE5_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE5_DIR.parent
REPO_ROOT = PHASE5_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
CODEC_PATH = MODEL_DIR / "codec.pth"
REFS_DIR = PHASE5_DIR / "references"
PHASE_B_DIR = PHASE5_DIR / "phase_b_runs"

REF_HELLO_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_HELLO_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
EXPERT_BYTES = 3_146_496

PAIR_ORDERS = ["AB", "BA", "BA", "AB", "AB", "BA"]

WORKLOADS = {
    "ref_hello29": {
        "prompt": "Hello world!",
        "seed": 42,
        "max_new_frames": 200,
        "temperature": 0.85,
        "top_k": 0,
        "top_p": 0.9,
    },
    "short_prompt": {
        "prompt": "Good morning, system test ready.",
        "seed": 42,
        "max_new_frames": 200,
        "temperature": 0.85,
        "top_k": 0,
        "top_p": 0.9,
    },
    "long90": {
        "prompt": (
            "Hello! Today we are profiling Fish Audio Drama 3 streaming across forty "
            "mixture of experts layers on a four gigabyte graphics card, measuring expert "
            "reuse and NVMe page cache behavior across a long speech clip."
        ),
        "seed": 42,
        "max_new_frames": 90,
        "temperature": 0.85,
        "top_k": 0,
        "top_p": 0.9,
    },
}

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp22.phase4.exp22_hybrid_cache_engine import Exp22HybridCacheEngine  # noqa: E402
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protected() -> dict[str, str]:
    hashes = {
        "src_drama3_optimized_engine.py": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
    }
    assert hashes["src_drama3_optimized_engine.py"] == EXPECTED_S4A_SHA256
    assert hashes["src_inference.py"] == EXPECTED_INF_SHA256
    assert hashes["src_dac_codec.py"] == EXPECTED_DAC_SHA256
    return hashes


def check_no_other_inference() -> None:
    ignore = {os.getpid(), os.getppid()}
    raw = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    markers = ("drama3_optimized_engine", "run_exp22_", "test_exp22_", "run_exp21a_r.py", "src/inference.py")
    conflicts = []
    for line in raw.splitlines()[1:]:
        line_s = line.strip()
        if not line_s:
            continue
        parts = line_s.split(None, 1)
        pid = int(parts[0])
        cmd = parts[1] if len(parts) > 1 else ""
        if pid in ignore:
            continue
        if any(m in cmd for m in markers):
            conflicts.append(line_s)
    assert not conflicts, f"Concurrent inference process detected: {conflicts}"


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
    bat_status = "unknown"
    for bat in sorted(Path("/sys/class/power_supply").glob("BAT*/status")):
        bat_status = bat.read_text().strip()
        break
    gov_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    epp_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    return {
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "cpu_freq_mhz_mean": round(statistics.mean(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "cpu_freq_mhz_min": round(min(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "cpu_freq_mhz_max": round(max(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "governor": gov_p.read_text().strip() if gov_p.exists() else "unknown",
        "epp": epp_p.read_text().strip() if epp_p.exists() else "unknown",
        "ac_online": ac_online,
        "battery_status": bat_status,
    }


def read_codec_fincore() -> dict:
    try:
        raw = subprocess.check_output(["fincore", "-b", "--json", str(CODEC_PATH)], text=True)
        entry = json.loads(raw)["fincore"][0]
        res_b = int(entry["res"])
        size_b = int(entry["size"])
        return {
            "res_mib": round(res_b / (1024.0 ** 2), 2),
            "size_mib": round(size_b / (1024.0 ** 2), 2),
            "res_pct": round(100.0 * res_b / size_b, 2) if size_b > 0 else 0.0,
        }
    except Exception as exc:
        return {"error": str(exc)}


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


def load_workload_ref(workload_id: str) -> tuple[torch.Tensor, dict]:
    if workload_id == "ref_hello29":
        frames = torch.load(REF_HELLO_FRAMES_PT, map_location="cpu", weights_only=True)
        meta = {
            "tokens": 319,
            "frames": 29,
            "natural_eos": True,
            "wav_sha256": EXPECTED_HELLO_WAV_SHA256,
        }
        return frames, meta
    frames = torch.load(REFS_DIR / f"{workload_id}_s4a_frames.pt", map_location="cpu", weights_only=True)
    meta = json.loads((REFS_DIR / f"{workload_id}_ref.json").read_text())
    return frames, meta


def run_worker(
    workload_id: str,
    variant: str,
    run_tag: str,
    mode: str,
    out_json: Path,
    diag_instrumented: bool = False,
) -> None:
    verify_protected()
    check_no_other_inference()
    cfg = WORKLOADS[workload_id]
    ref_frames, ref_meta = load_workload_ref(workload_id)

    gpu_pre = probe_gpu()
    cpu_power_pre = read_cpu_and_power()
    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    fincore_pre = read_codec_fincore()

    apply_accepted_cpu_runtime()
    t_init0 = time.perf_counter()
    if variant == "S4_A":
        engine = PromotedDrama3Engine(
            MODEL_DIR,
            io_workers=4,
            pinned_pool_size=24,
            cache_cap=160,
            audit_events=diag_instrumented,
            audit_invariants=False,
        )
    else:
        engine = Exp22HybridCacheEngine(
            MODEL_DIR,
            audit_events=diag_instrumented,
            audit_invariants=False,
            audit_d2d=diag_instrumented,
        )
    init_s = time.perf_counter() - t_init0

    vc = engine.vram_cache
    boundary = {
        "pf_captured": False,
        "pf_expert_io_wait_s": 0.0,
        "pf_bytes_h2d": 0,
        "pf_h2d_calls": 0,
        "pf_hits": 0,
        "pf_misses": 0,
        "pf_admissions": 0,
        "pf_evictions": 0,
        "pf_rejections": 0,
        "ar_captured": False,
        "t_ar_end": None,
        "ar_expert_io_wait_s": 0.0,
        "ar_bytes_h2d": 0,
        "ar_h2d_calls": 0,
        "ar_pinned_slot_wait_s": 0.0,
        "ar_expert_compute_enqueue_s": 0.0,
        "ar_hits": 0,
        "ar_misses": 0,
        "ar_admissions": 0,
        "ar_evictions": 0,
        "ar_rejections": 0,
        "cache_resident_after_close": -1,
    }

    orig_engine_reset = engine.reset_stats
    orig_close = engine.close

    def _snap_engine_reset() -> None:
        if vc.step_counter > 0 and not boundary["pf_captured"]:
            boundary["pf_captured"] = True
            boundary["pf_expert_io_wait_s"] = float(engine.expert_io_wait_s)
            boundary["pf_bytes_h2d"] = int(engine.bytes_h2d)
            boundary["pf_h2d_calls"] = int(engine.h2d_calls)
            boundary["pf_hits"] = int(vc.hits)
            boundary["pf_misses"] = int(vc.misses)
            boundary["pf_admissions"] = int(vc.admissions)
            boundary["pf_evictions"] = int(vc.evictions)
            boundary["pf_rejections"] = int(vc.admission_rejections)
        orig_engine_reset()

    def _snap_close() -> None:
        if not boundary["ar_captured"]:
            boundary["t_ar_end"] = time.perf_counter()
            boundary["ar_captured"] = True
            boundary["ar_expert_io_wait_s"] = float(engine.expert_io_wait_s)
            boundary["ar_bytes_h2d"] = int(engine.bytes_h2d)
            boundary["ar_h2d_calls"] = int(engine.h2d_calls)
            boundary["ar_pinned_slot_wait_s"] = float(engine.pinned_slot_wait_s)
            boundary["ar_expert_compute_enqueue_s"] = float(getattr(engine, "expert_compute_enqueue_s", 0.0))
            boundary["ar_hits"] = int(vc.hits)
            boundary["ar_misses"] = int(vc.misses)
            boundary["ar_admissions"] = int(vc.admissions)
            boundary["ar_evictions"] = int(vc.evictions)
            boundary["ar_rejections"] = int(vc.admission_rejections)
        orig_close()
        boundary["cache_resident_after_close"] = int(vc.resident_count())

    engine.reset_stats = _snap_engine_reset  # type: ignore[method-assign]
    engine.close = _snap_close  # type: ignore[method-assign]

    s4a_diag = None
    if diag_instrumented and variant == "S4_A":
        s4a_diag = {
            "cpu_lookup_s": 0.0,
            "cpu_admit_policy_s": 0.0,
            "cpu_d2d_dispatch_s": 0.0,
            "d2d_events": [],
            "in_ar": False,
        }
        orig_lookup = vc.lookup
        orig_vc_r = vc.reset_stats

        def _diag_r() -> None:
            if vc.step_counter > 0:
                s4a_diag["in_ar"] = True
            orig_vc_r()

        def _diag_lookup(key):
            t0 = time.perf_counter()
            out = orig_lookup(key)
            s4a_diag["cpu_lookup_s"] += time.perf_counter() - t0
            return out

        def _diag_admit(key, buf):
            t0 = time.perf_counter()
            if key in vc.lfu_map:
                s4a_diag["cpu_admit_policy_s"] += time.perf_counter() - t0
                return
            if vc.free_slots:
                sid = vc.free_slots.pop()
                vc._min_victim = None
            else:
                if vc._min_victim is None:
                    v_key = min(vc.lfu_map.keys(), key=lambda k: (vc.freq.get(k, 0), vc.last_used.get(k, 0)))
                    vc._min_victim = (v_key, vc.freq.get(v_key, 0))
                v_key, v_freq = vc._min_victim
                if vc.freq.get(key, 0) < v_freq:
                    vc.admission_rejections += 1
                    s4a_diag["cpu_admit_policy_s"] += time.perf_counter() - t0
                    return
                sid = vc.lfu_map.pop(v_key)
                vc._min_victim = None
                vc.evictions += 1

            t_pol = time.perf_counter()
            s4a_diag["cpu_admit_policy_s"] += t_pol - t0
            ph = "ar" if s4a_diag["in_ar"] else "prefill"
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            cur_s = torch.cuda.current_stream(vc.device)
            ev0.record(cur_s)
            vc.views[sid].buf.copy_(buf, non_blocking=True)
            ev1.record(cur_s)
            s4a_diag["cpu_d2d_dispatch_s"] += time.perf_counter() - t_pol
            s4a_diag["d2d_events"].append((ph, ev0, ev1))

            vc.lfu_map[key] = sid
            vc.last_used[key] = vc.step_counter
            vc.admissions += 1

        vc.reset_stats = _diag_r  # type: ignore[method-assign]
        vc.lookup = _diag_lookup  # type: ignore[method-assign]
        vc.maybe_admit = _diag_admit  # type: ignore[method-assign]

    w_dir = PHASE_B_DIR / workload_id
    w_dir.mkdir(parents=True, exist_ok=True)
    tmp_wav = w_dir / f"{run_tag}.wav"

    res = engine.generate(
        cfg["prompt"],
        out_wav=tmp_wav,
        max_new_frames=cfg["max_new_frames"],
        temperature=cfg["temperature"],
        top_k=cfg["top_k"],
        top_p=cfg["top_p"],
        seed=cfg["seed"],
    )
    t_gen_done = time.perf_counter()
    torch.cuda.synchronize(engine.device)
    post_cleanup_alloc_mib = round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3)
    post_cleanup_reserved_mib = round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3)

    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    frames_t = res["frames"].cpu()
    tokens_exact = bool(torch.equal(frames_t, ref_frames))
    wav_exact = (wav_sha == ref_meta["wav_sha256"])
    natural_eos = bool(res["natural_eos"])
    audio_finite = bool(np.isfinite(res["audio"]).all())

    assert tokens_exact and wav_exact and audio_finite
    assert natural_eos == bool(ref_meta["natural_eos"])
    assert boundary["cache_resident_after_close"] == 0

    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)
    assert headroom >= 64.0, f"Low VRAM headroom: {headroom}"

    mem_post = read_meminfo()
    vm_post = read_vmstat()
    vm_proc = read_vm_status_mib()
    cpu_power_post = read_cpu_and_power()
    gpu_post = probe_gpu()
    fincore_post = read_codec_fincore()
    verify_protected()

    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_plus_tail_s = e2e_s - prefill_s - ar_s
    post_ar_close_dac_write_s = float(t_gen_done - boundary["t_ar_end"]) if boundary["t_ar_end"] else dac_plus_tail_s

    pf_d2d_copies = boundary["pf_admissions"]
    ar_d2d_copies = boundary["ar_admissions"]
    tot_d2d_copies = pf_d2d_copies + ar_d2d_copies

    diag_details = None
    if diag_instrumented:
        torch.cuda.synchronize(engine.device)
        pf_h2d_ms = [float(a.elapsed_time(b)) for a, b in engine.prefill_copy_dma_events]
        ar_h2d_ms = [float(a.elapsed_time(b)) for a, b in engine.copy_dma_events]
        if variant == "S4_A":
            assert s4a_diag is not None
            d2d_evs = s4a_diag["d2d_events"]
            cpu_lookup_ms = s4a_diag["cpu_lookup_s"] * 1000.0
            cpu_pol_ms = s4a_diag["cpu_admit_policy_s"] * 1000.0
            cpu_disp_ms = s4a_diag["cpu_d2d_dispatch_s"] * 1000.0
        else:
            d2d_evs = vc.d2d_events
            cpu_lookup_ms = vc.cpu_lookup_s * 1000.0
            cpu_pol_ms = vc.cpu_admit_policy_s * 1000.0
            cpu_disp_ms = vc.cpu_d2d_dispatch_s * 1000.0
        pf_d2d_ms = [float(a.elapsed_time(b)) for ph, a, b in d2d_evs if ph == "prefill"]
        ar_d2d_ms = [float(a.elapsed_time(b)) for ph, a, b in d2d_evs if ph == "ar"]
        diag_details = {
            "h2d_gpu_dma": {
                "pf_count": len(pf_h2d_ms),
                "pf_total_ms": round(sum(pf_h2d_ms), 3),
                "ar_count": len(ar_h2d_ms),
                "ar_total_ms": round(sum(ar_h2d_ms), 3),
                "ar_mean_us": round(statistics.mean(ar_h2d_ms) * 1000.0, 2) if ar_h2d_ms else 0.0,
                "total_pf_plus_ar_ms": round(sum(pf_h2d_ms) + sum(ar_h2d_ms), 3),
            },
            "d2d_gpu": {
                "pf_count": len(pf_d2d_ms),
                "pf_total_ms": round(sum(pf_d2d_ms), 3),
                "ar_count": len(ar_d2d_ms),
                "ar_total_ms": round(sum(ar_d2d_ms), 3),
                "ar_mean_us": round(statistics.mean(ar_d2d_ms) * 1000.0, 2) if ar_d2d_ms else 0.0,
                "total_pf_plus_ar_ms": round(sum(pf_d2d_ms) + sum(ar_d2d_ms), 3),
            },
            "cpu_cache_mgmt_ms": {
                "lookup_ms": round(cpu_lookup_ms, 3),
                "admit_policy_ms": round(cpu_pol_ms, 3),
                "d2d_dispatch_with_events_ms": round(cpu_disp_ms, 3),
                "total_ms": round(cpu_lookup_ms + cpu_pol_ms + cpu_disp_ms, 3),
            },
        }

    payload = {
        "workload_id": workload_id,
        "mode": mode,
        "run_tag": run_tag,
        "variant": variant,
        "audit_events": diag_instrumented,
        "audit_d2d": diag_instrumented,
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_plus_tail_s, 4),
            "post_ar_close_dac_write_s": round(post_ar_close_dac_write_s, 4),
            "e2e_s": round(e2e_s, 4),
            "pf_expert_io_wait_s": round(boundary["pf_expert_io_wait_s"], 4),
            "ar_expert_io_wait_s": round(boundary["ar_expert_io_wait_s"], 4),
            "total_expert_io_wait_s": round(boundary["pf_expert_io_wait_s"] + boundary["ar_expert_io_wait_s"], 4),
            "ar_pinned_slot_wait_s": round(boundary["ar_pinned_slot_wait_s"], 4),
            "ar_expert_compute_enqueue_s": round(boundary["ar_expert_compute_enqueue_s"], 4),
        },
        "data_movement": {
            "pf_h2d_calls": boundary["pf_h2d_calls"],
            "pf_h2d_mib": round(boundary["pf_bytes_h2d"] / (1024.0 ** 2), 2),
            "ar_h2d_calls": boundary["ar_h2d_calls"],
            "ar_h2d_mib": round(boundary["ar_bytes_h2d"] / (1024.0 ** 2), 2),
            "total_h2d_calls": boundary["pf_h2d_calls"] + boundary["ar_h2d_calls"],
            "total_h2d_mib": round((boundary["pf_bytes_h2d"] + boundary["ar_bytes_h2d"]) / (1024.0 ** 2), 2),
            "pf_d2d_copies": pf_d2d_copies,
            "pf_d2d_bytes": pf_d2d_copies * EXPERT_BYTES,
            "pf_d2d_mib": round((pf_d2d_copies * EXPERT_BYTES) / (1024.0 ** 2), 2),
            "ar_d2d_copies": ar_d2d_copies,
            "ar_d2d_bytes": ar_d2d_copies * EXPERT_BYTES,
            "ar_d2d_mib": round((ar_d2d_copies * EXPERT_BYTES) / (1024.0 ** 2), 2),
            "total_d2d_copies": tot_d2d_copies,
            "total_d2d_bytes": tot_d2d_copies * EXPERT_BYTES,
            "total_d2d_mib": round((tot_d2d_copies * EXPERT_BYTES) / (1024.0 ** 2), 2),
        },
        "cache": {
            "pf_hits": boundary["pf_hits"],
            "pf_misses": boundary["pf_misses"],
            "pf_admissions": boundary["pf_admissions"],
            "pf_evictions": boundary["pf_evictions"],
            "pf_rejections": boundary["pf_rejections"],
            "ar_hits": boundary["ar_hits"],
            "ar_misses": boundary["ar_misses"],
            "ar_hit_rate_pct": round(100.0 * boundary["ar_hits"] / (boundary["ar_hits"] + boundary["ar_misses"]), 2),
            "ar_admissions": boundary["ar_admissions"],
            "ar_evictions": boundary["ar_evictions"],
            "ar_rejections": boundary["ar_rejections"],
        },
        "correctness": {
            "tokens_exact": tokens_exact,
            "tokens": int(frames_t.numel()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": natural_eos,
            "wav_sha256": wav_sha,
            "wav_exact": wav_exact,
            "audio_finite": audio_finite,
            "cache_resident_after_close": boundary["cache_resident_after_close"],
            "post_cleanup_alloc_mib": post_cleanup_alloc_mib,
            "post_cleanup_reserved_mib": post_cleanup_reserved_mib,
        },
        "vram": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
        },
        "system_pre": {
            "gpu": gpu_pre,
            "cpu_power": cpu_power_pre,
            "mem": mem_pre,
            "codec_fincore": fincore_pre,
        },
        "system_post": {
            "gpu": gpu_post,
            "cpu_power": cpu_power_post,
            "mem": mem_post,
            "codec_fincore": fincore_post,
            "proc_vm": vm_proc,
            "vmstat_deltas": vm_delta,
        },
        "instrumented_diagnostics": diag_details,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def spawn_worker(workload_id: str, variant: str, run_tag: str, mode: str, diag: bool = False) -> dict:
    out_json = PHASE_B_DIR / workload_id / f"{run_tag}.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--workload",
        workload_id,
        "--variant",
        variant,
        "--run-tag",
        run_tag,
        "--mode",
        mode,
        "--out-json",
        str(out_json),
    ]
    if diag:
        cmd.append("--diag-instrumented")
    subprocess.run(cmd, check=True)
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
    diff_e2e = a_e2e - b_e2e

    a_pf = np.array([p["A"]["timings_s"]["prefill_s"] for p in pairs], dtype=np.float64)
    b_pf = np.array([p["B"]["timings_s"]["prefill_s"] for p in pairs], dtype=np.float64)
    a_ar = np.array([p["A"]["timings_s"]["ar_s"] for p in pairs], dtype=np.float64)
    b_ar = np.array([p["B"]["timings_s"]["ar_s"] for p in pairs], dtype=np.float64)
    a_dac = np.array([p["A"]["timings_s"]["dac_plus_tail_s"] for p in pairs], dtype=np.float64)
    b_dac = np.array([p["B"]["timings_s"]["dac_plus_tail_s"] for p in pairs], dtype=np.float64)
    a_io = np.array([p["A"]["timings_s"]["ar_expert_io_wait_s"] for p in pairs], dtype=np.float64)
    b_io = np.array([p["B"]["timings_s"]["ar_expert_io_wait_s"] for p in pairs], dtype=np.float64)
    a_enq = np.array([p["A"]["timings_s"]["ar_expert_compute_enqueue_s"] for p in pairs], dtype=np.float64)
    b_enq = np.array([p["B"]["timings_s"]["ar_expert_compute_enqueue_s"] for p in pairs], dtype=np.float64)

    def _stats(arr: np.ndarray) -> dict:
        q25, q75 = np.percentile(arr, [25, 75])
        return {
            "n": int(len(arr)),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
            "iqr": round(float(q75 - q25), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    mean_imp = float(np.mean(diff_e2e))
    med_imp = float(np.median(diff_e2e))
    return {
        "n_pairs": len(pairs),
        "S4_A_e2e_s": _stats(a_e2e),
        "Comb17_e2e_s": _stats(b_e2e),
        "paired_e2e_improvement_s_A_minus_B": {
            **_stats(diff_e2e),
            "mean_rel_pct": round(100.0 * mean_imp / float(np.mean(a_e2e)), 2),
            "median_rel_pct": round(100.0 * med_imp / float(np.median(a_e2e)), 2),
            "diff_of_medians_s": round(float(np.median(a_e2e) - np.median(b_e2e)), 4),
            "bootstrap_95ci_mean_s": bootstrap_ci(diff_e2e, np.mean),
            "bootstrap_95ci_median_s": bootstrap_ci(diff_e2e, np.median),
            "comb17_faster_pairs": int(np.sum(diff_e2e > 0)),
            "s4a_faster_pairs": int(np.sum(diff_e2e < 0)),
        },
        "stage_stats": {
            "prefill_s": {"S4_A": _stats(a_pf), "Comb17": _stats(b_pf), "paired_diff_A_minus_B": _stats(a_pf - b_pf)},
            "ar_s": {
                "S4_A": _stats(a_ar),
                "Comb17": _stats(b_ar),
                "paired_diff_A_minus_B": _stats(a_ar - b_ar),
                "mean_rel_pct": round(100.0 * float(np.mean(a_ar - b_ar)) / float(np.mean(a_ar)), 2),
                "median_rel_pct": round(100.0 * float(np.median(a_ar - b_ar)) / float(np.median(a_ar)), 2),
                "bootstrap_95ci_mean_s": bootstrap_ci(a_ar - b_ar, np.mean),
                "bootstrap_95ci_median_s": bootstrap_ci(a_ar - b_ar, np.median),
            },
            "dac_plus_tail_s": {"S4_A": _stats(a_dac), "Comb17": _stats(b_dac), "paired_diff_A_minus_B": _stats(a_dac - b_dac)},
            "ar_expert_io_wait_s": {"S4_A": _stats(a_io), "Comb17": _stats(b_io), "paired_diff_A_minus_B": _stats(a_io - b_io)},
            "ar_expert_compute_enqueue_s": {"S4_A": _stats(a_enq), "Comb17": _stats(b_enq), "paired_diff_A_minus_B": _stats(a_enq - b_enq)},
        },
    }


def run_workload_suite(workload_id: str) -> None:
    verify_protected()
    check_no_other_inference()

    # Warm-up pair (excluded)
    spawn_worker(workload_id, "S4_A", "warmup_01_S4_A", "warmup", diag=False)
    time.sleep(2.0)
    spawn_worker(workload_id, "Comb17", "warmup_02_Comb17", "warmup", diag=False)
    time.sleep(2.0)

    # 6 balanced interleaved pairs
    for pidx, order in enumerate(PAIR_ORDERS, start=1):
        first = "S4_A" if order == "AB" else "Comb17"
        second = "Comb17" if order == "AB" else "S4_A"
        spawn_worker(workload_id, first, f"pair{pidx:02d}_{order}_{first}", "measured", diag=False)
        time.sleep(2.0)
        spawn_worker(workload_id, second, f"pair{pidx:02d}_{order}_{second}", "measured", diag=False)
        time.sleep(2.0)

    # Separate labeled diagnostic pair
    spawn_worker(workload_id, "S4_A", "diag_instrumented_S4_A", "diag_instrumented", diag=True)
    time.sleep(2.0)
    spawn_worker(workload_id, "Comb17", "diag_instrumented_Comb17", "diag_instrumented", diag=True)

    summary = aggregate_workload(workload_id)
    print(json.dumps({
        "workload_id": workload_id,
        "all_pairs_statistics": summary["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"],
        "ar_stats": summary["all_pairs_statistics"]["stage_stats"]["ar_s"]["paired_diff_A_minus_B"],
        "no_swapout_e2e": summary["no_swapout_subset_statistics"]["paired_e2e_improvement_s_A_minus_B"]
        if summary["no_swapout_subset_statistics"] else None,
    }, indent=2))


def aggregate_workload(workload_id: str) -> dict:
    w_dir = PHASE_B_DIR / workload_id
    warmup = [
        json.loads((w_dir / "warmup_01_S4_A.json").read_text()),
        json.loads((w_dir / "warmup_02_Comb17.json").read_text()),
    ]
    pairs = []
    for pidx, order in enumerate(PAIR_ORDERS, start=1):
        a = json.loads((w_dir / f"pair{pidx:02d}_{order}_S4_A.json").read_text())
        b = json.loads((w_dir / f"pair{pidx:02d}_{order}_Comb17.json").read_text())
        flags = []
        for lbl, rec in (("S4_A", a), ("Comb17", b)):
            vmd = rec["system_post"]["vmstat_deltas"]
            if vmd.get("pswpout", 0) > 0:
                flags.append(f"{lbl}:pswpout={vmd['pswpout']}")
            if vmd.get("pgmajfault", 0) >= 2000:
                flags.append(f"{lbl}:pgmajfault={vmd['pgmajfault']}")
        pairs.append({
            "pair_index": pidx,
            "order": order,
            "A": a,
            "B": b,
            "delta_A_minus_B": {
                "e2e_s": round(a["timings_s"]["e2e_s"] - b["timings_s"]["e2e_s"], 4),
                "prefill_s": round(a["timings_s"]["prefill_s"] - b["timings_s"]["prefill_s"], 4),
                "ar_s": round(a["timings_s"]["ar_s"] - b["timings_s"]["ar_s"], 4),
                "dac_plus_tail_s": round(a["timings_s"]["dac_plus_tail_s"] - b["timings_s"]["dac_plus_tail_s"], 4),
                "ar_expert_io_wait_s": round(a["timings_s"]["ar_expert_io_wait_s"] - b["timings_s"]["ar_expert_io_wait_s"], 4),
            },
            "pressure_flags": flags,
        })

    diag_runs = {
        "S4_A": json.loads((w_dir / "diag_instrumented_S4_A.json").read_text()),
        "Comb17": json.loads((w_dir / "diag_instrumented_Comb17.json").read_text()),
    }
    all_stats = summarize_pairs(pairs)
    no_swap_pairs = [
        p for p in pairs
        if p["A"]["system_post"]["vmstat_deltas"].get("pswpout", 0) == 0
        and p["B"]["system_post"]["vmstat_deltas"].get("pswpout", 0) == 0
    ]
    no_swap_stats = summarize_pairs(no_swap_pairs) if len(no_swap_pairs) >= 2 else None
    low_maj_pairs = [
        p for p in pairs
        if p["A"]["system_post"]["vmstat_deltas"].get("pgmajfault", 0) < 2000
        and p["B"]["system_post"]["vmstat_deltas"].get("pgmajfault", 0) < 2000
    ]
    low_maj_stats = summarize_pairs(low_maj_pairs) if len(low_maj_pairs) >= 2 else None

    out = {
        "workload_id": workload_id,
        "all_pairs_statistics": all_stats,
        "no_swapout_subset_statistics": no_swap_stats,
        "low_pgmajfault_subset_statistics": low_maj_stats,
        "pressure_flagged_pairs": [
            {"pair_index": p["pair_index"], "order": p["order"], "flags": p["pressure_flags"]}
            for p in pairs if p["pressure_flags"]
        ],
        "warmup_runs": warmup,
        "paired_runs": pairs,
        "separate_instrumented_diagnostics": diag_runs,
    }
    (PHASE_B_DIR / f"{workload_id}_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def aggregate_all() -> None:
    hashes_pre = verify_protected()
    phase_a = json.loads((PHASE5_DIR / "exp22_5_phase_a_results.json").read_text())
    per_workload = {}
    for wid in ("ref_hello29", "short_prompt", "long90"):
        per_workload[wid] = aggregate_workload(wid)

    hashes_post = verify_protected()
    assert hashes_pre == hashes_post

    out = {
        "protected_hashes_pre": hashes_pre,
        "protected_hashes_post": hashes_post,
        "protocol": {
            "pair_orders": PAIR_ORDERS,
            "n_warmup_per_workload": 2,
            "n_measured_pairs_per_workload": len(PAIR_ORDERS),
            "n_diag_runs_per_workload": 2,
            "primary_audit_d2d": False,
            "primary_audit_events": False,
            "bootstrap_method": "10,000 paired resamples with replacement, percentile 95% CI, seed=42",
        },
        "phase_a_correctness_and_traces": phase_a,
        "phase_b_per_workload": per_workload,
        "sequential_multi_prompt": phase_a["sequential_multi_prompt_check"],
    }
    (PHASE5_DIR / "exp22_5_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        wid: {
            "e2e_A_med": w["all_pairs_statistics"]["S4_A_e2e_s"]["median"],
            "e2e_B_med": w["all_pairs_statistics"]["Comb17_e2e_s"]["median"],
            "dE2E_med": w["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"]["median"],
            "dE2E_mean": w["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"]["mean"],
            "rel_med_pct": w["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"]["median_rel_pct"],
            "ci95_mean": w["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"]["bootstrap_95ci_mean_s"],
            "ci95_med": w["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"]["bootstrap_95ci_median_s"],
            "wins": w["all_pairs_statistics"]["paired_e2e_improvement_s_A_minus_B"]["comb17_faster_pairs"],
            "dAR_med": w["all_pairs_statistics"]["stage_stats"]["ar_s"]["paired_diff_A_minus_B"]["median"],
            "dAR_mean": w["all_pairs_statistics"]["stage_stats"]["ar_s"]["paired_diff_A_minus_B"]["mean"],
        }
        for wid, w in per_workload.items()
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--workload", choices=list(WORKLOADS.keys()))
    ap.add_argument("--variant", choices=["S4_A", "Comb17"])
    ap.add_argument("--run-tag")
    ap.add_argument("--mode", default="measured")
    ap.add_argument("--out-json")
    ap.add_argument("--diag-instrumented", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_worker(args.workload, args.variant, args.run_tag, args.mode, Path(args.out_json), args.diag_instrumented)
    elif args.aggregate:
        aggregate_all()
    elif args.workload:
        run_workload_suite(args.workload)
    else:
        raise SystemExit("Pass --workload <id> or --aggregate")


if __name__ == "__main__":
    main()
