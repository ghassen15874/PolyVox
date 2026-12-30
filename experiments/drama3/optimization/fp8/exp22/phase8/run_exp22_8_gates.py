"""Experiment 22.8 Phases 3 & 4 — Post-Promotion Correctness, Fault Cleanup, & Smoke Benchmark.

Tests promoted production `PromotedDrama3Engine` (`Comb17`, SHA256 `047b1be...`):
  - Phase 3 (`--phase3`):
    1. `correctness`: Full invariant/parity gate on `Hello29` checking 319/319 tokens,
       29 frames, natural EOS 248046, WAV SHA-256 `4b5391...`, occupancy <= 160,
       0 quota violations, finite resident scales, 24/24 pinned restored,
       0 cache residency after close(), RuntimeError on post-release lookup/admit,
       peak VRAM headroom >= 64 MiB, and `pswpout == 0`.
    2. `fault`: Exception/fault-injection test directly on promoted `PromotedDrama3Engine`
       at AR step 4 verifying deterministic close(), 24/24 pinned restored,
       resident_count == 0, post-release writes blocked, and GPU VRAM cleanup.
  - Phase 4 (`--phase4`):
    2 warm-up runs (excluded) + 3 clean uninstrumented E2E runs (`audit_d2d=False`,
    `audit_events=False`, `audit_invariants=False`) recording stage timings,
    host telemetry, cache counts, and contextual comparison with Exp 22.7.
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

PHASE8_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE8_DIR.parent
REPO_ROOT = PHASE8_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

CORR_DIR = PHASE8_DIR / "correctness"
RAW_DIR = PHASE8_DIR / "raw_runs"

EXPECTED_PROMOTED_SHA256 = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS_ID = 248046
HARD_VRAM_GUARD_MIB = 3788.8
EXPECTED_QUOTAS = tuple([0] * 8 + [2] * 8 + [4] * 8 + [6] * 8 + [8] * 8)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402
from src.inference import Drama3State, RAS_WINDOW_FRAMES  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_promoted_hashes() -> dict[str, str]:
    h = {
        "src_drama3_optimized_engine.py": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
    }
    assert h["src_drama3_optimized_engine.py"] == EXPECTED_PROMOTED_SHA256, h
    assert h["src_inference.py"] == EXPECTED_INF_SHA256, h
    assert h["src_dac_codec.py"] == EXPECTED_DAC_SHA256, h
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
    load_str = Path("/proc/loadavg").read_text().strip()
    return {
        "loadavg": load_str,
        "load_1m": float(load_str.split()[0]),
        "cpu_freq_mhz_mean": round(statistics.mean(freqs_khz) / 1000.0, 1) if freqs_khz else None,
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


def worker_correctness() -> None:
    verify_promoted_hashes()
    mem_pre, vm_pre = read_meminfo(), read_vmstat()
    gpu_pre, cpu_pre = probe_gpu(), read_cpu_and_power()

    apply_accepted_cpu_runtime()
    alloc0 = torch.cuda.memory_allocated(0)
    res0 = torch.cuda.memory_reserved(0)
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=True)
    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160
    assert tuple(vc.quotas) == EXPECTED_QUOTAS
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
        for k, sid in vc.lfu_map.items():
            v = vc.views[sid]
            if not (
                torch.isfinite(v.gs).all().item()
                and torch.isfinite(v.us).all().item()
                and torch.isfinite(v.ds).all().item()
            ):
                scales_ok = False
                break
        end_res["scales_finite"] = scales_ok
        bands = [(0, 8, "L00_07"), (8, 16, "L08_15"), (16, 24, "L16_23"), (24, 32, "L24_31"), (32, 40, "L32_39")]
        end_res["band_counts"] = {
            lbl: sum(1 for k in vc.lfu_map if s <= k[0] < e) for s, e, lbl in bands
        }
        end_res["ar_stats"] = {
            "hits": int(vc.hits),
            "misses": int(vc.misses),
            "admissions": int(vc.admissions),
            "evictions": int(vc.evictions),
            "rejections": int(vc.admission_rejections),
        }
        orig_close()
        end_res["resident_after_close"] = vc.resident_count()

    vc.maybe_admit = _inv_admit  # type: ignore[method-assign]
    engine.close = _check_close  # type: ignore[method-assign]

    CORR_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = CORR_DIR / "phase3_hello29.wav"
    res = engine.generate("Hello world!", out_wav=out_wav, seed=42)
    torch.cuda.synchronize(engine.device)
    post_alloc = round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3)
    post_res = round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3)

    # Verify post-release writes raise RuntimeError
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
    n_tokens = int(frames_t.numel())
    n_frames = int(frames_t.shape[0])
    natural_eos = bool(res["natural_eos"])
    audio_finite = bool(np.isfinite(res["audio"]).all())

    mem_post, vm_post = read_meminfo(), read_vmstat()
    vm_proc = read_vm_status_mib()
    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)

    assert tokens_exact and n_tokens == 319 and n_frames == 29
    assert natural_eos and wav_sha == EXPECTED_WAV_SHA256 and audio_finite
    assert max_occ <= 160 and quota_violations == 0 and end_res["scales_finite"]
    assert pinned_before_close["count"] == 24
    assert end_res["resident_after_close"] == 0 and lookup_blocked and admit_blocked
    assert headroom >= 64.0 and vm_delta["pswpout"] == 0 and vm_proc.get("VmSwap_MiB", 0.0) == 0.0
    assert end_res["ar_stats"]["hits"] == 2371 and end_res["ar_stats"]["misses"] == 6909

    payload = {
        "mode": "phase3_correctness",
        "protected_hashes": verify_promoted_hashes(),
        "policy": vc.policy,
        "cache_cap": vc.cap,
        "quotas": list(vc.quotas),
        "parity": {
            "tokens_exact": tokens_exact,
            "tokens": n_tokens,
            "frames": n_frames,
            "natural_eos": natural_eos,
            "eos_token_id": EXPECTED_EOS_ID,
            "wav_sha256": wav_sha,
            "wav_exact": wav_sha == EXPECTED_WAV_SHA256,
            "audio_finite": audio_finite,
        },
        "invariants": {
            "max_global_occupancy": max_occ,
            "quota_violations": quota_violations,
            "end_resident_count": end_res["resident"],
            "end_scales_finite": end_res["scales_finite"],
            "end_band_counts": end_res["band_counts"],
            "pinned_restored_before_close": pinned_before_close["count"],
            "resident_after_close": end_res["resident_after_close"],
            "post_release_lookup_blocked": lookup_blocked,
            "post_release_admit_blocked": admit_blocked,
        },
        "ar_stats": end_res["ar_stats"],
        "vram": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
            "post_cleanup_alloc_mib": post_alloc,
            "post_cleanup_reserved_mib": post_res,
        },
        "host": {
            "mem_pre": mem_pre,
            "mem_post": mem_post,
            "proc_vm": vm_proc,
            "vmstat_deltas": vm_delta,
            "gpu_pre": gpu_pre,
            "cpu_pre": cpu_pre,
        },
        "timings_s": {
            "prefill_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        },
    }
    (CORR_DIR / "phase3_correctness.json").write_text(json.dumps(payload, indent=2) + "\n")


def worker_fault() -> None:
    verify_promoted_hashes()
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

    assert fault_caught and ar_steps == 4
    assert pinned_before_close == 24 and vc.resident_count() == 0
    assert lookup_blocked and admit_blocked

    payload = {
        "mode": "phase3_fault_injection",
        "protected_hashes": verify_promoted_hashes(),
        "fault_caught": fault_caught,
        "ar_step_at_fault": ar_steps,
        "pinned_restored_before_close": pinned_before_close,
        "cache_resident_after_close": vc.resident_count(),
        "post_release_lookup_blocked": lookup_blocked,
        "post_release_admit_blocked": admit_blocked,
        "post_cleanup_alloc_mib": post_alloc,
        "post_cleanup_reserved_mib": post_res,
    }
    (CORR_DIR / "phase3_fault.json").write_text(json.dumps(payload, indent=2) + "\n")


def worker_smoke(run_tag: str, mode: str, out_json: Path) -> None:
    verify_promoted_hashes()
    gpu_pre, cpu_pre = probe_gpu(), read_cpu_and_power()
    mem_pre, vm_pre = read_meminfo(), read_vmstat()

    apply_accepted_cpu_runtime()
    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0
    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160

    snap = {"pf": None, "ar": None, "res_after_close": -1}
    orig_reset = engine.reset_stats
    orig_close = engine.close

    def _on_reset():
        if vc.step_counter > 0 and snap["pf"] is None:
            snap["pf"] = {"hits": int(vc.hits), "misses": int(vc.misses), "admissions": int(vc.admissions)}
        orig_reset()

    def _on_close():
        if snap["ar"] is None:
            snap["ar"] = {
                "hits": int(vc.hits),
                "misses": int(vc.misses),
                "admissions": int(vc.admissions),
                "evictions": int(vc.evictions),
                "rejections": int(vc.admission_rejections),
                "ar_expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "resident_end": int(vc.resident_count()),
            }
        orig_close()
        snap["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _on_reset  # type: ignore[method-assign]
    engine.close = _on_close  # type: ignore[method-assign]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wav = RAW_DIR / f"{run_tag}.wav"
    res = engine.generate("Hello world!", out_wav=tmp_wav, seed=42)
    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert snap["res_after_close"] == 0 and snap["ar"]["hits"] == 2371

    mem_post, vm_post = read_meminfo(), read_vmstat()
    vm_proc = read_vm_status_mib()
    gpu_post, cpu_post = probe_gpu(), read_cpu_and_power()
    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_tail_s = e2e_s - prefill_s - ar_s

    payload = {
        "run_tag": run_tag,
        "mode": mode,
        "policy": "hybrid_comb17",
        "cache_cap": 160,
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_tail_s, 4),
            "e2e_s": round(e2e_s, 4),
            "ar_expert_io_wait_s": snap["ar"]["ar_expert_io_wait_s"],
        },
        "cache": snap["ar"],
        "vram": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - float(res["peak_ar_reserved_mib"]), 2),
        },
        "parity": {"tokens": 319, "frames": 29, "natural_eos": True, "wav_sha256": wav_sha, "resident_after_close": 0},
        "system_pre": {"gpu": gpu_pre, "cpu": cpu_pre, "mem": mem_pre},
        "system_post": {"gpu": gpu_post, "cpu": cpu_post, "mem": mem_post, "proc_vm": vm_proc, "vmstat_deltas": vm_delta},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["correctness", "fault", "smoke"])
    ap.add_argument("--run-tag")
    ap.add_argument("--mode")
    ap.add_argument("--out-json")
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--phase4", action="store_true")
    args = ap.parse_args()

    if args.worker == "correctness":
        worker_correctness()
    elif args.worker == "fault":
        worker_fault()
    elif args.worker == "smoke":
        worker_smoke(args.run_tag, args.mode, Path(args.out_json))
    elif args.phase3:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "correctness"], check=True)
        time.sleep(2.0)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "fault"], check=True)
        p3 = {
            "protected_hashes": verify_promoted_hashes(),
            "correctness": json.loads((CORR_DIR / "phase3_correctness.json").read_text()),
            "fault_injection": json.loads((CORR_DIR / "phase3_fault.json").read_text()),
        }
        (PHASE8_DIR / "exp22_8_phase3_results.json").write_text(json.dumps(p3, indent=2) + "\n")
        print(json.dumps(p3, indent=2))
    elif args.phase4:
        hashes_pre = verify_promoted_hashes()
        warmups = []
        for idx in (1, 2):
            out_j = RAW_DIR / f"warmup_{idx:02d}.json"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", "smoke", "--run-tag", f"warmup_{idx:02d}", "--mode", "warmup", "--out-json", str(out_j)],
                check=True,
            )
            warmups.append(json.loads(out_j.read_text()))
            time.sleep(2.0)

        measured = []
        for idx in (1, 2, 3):
            out_j = RAW_DIR / f"smoke_{idx:02d}.json"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", "smoke", "--run-tag", f"smoke_{idx:02d}", "--mode", "clean_smoke", "--out-json", str(out_j)],
                check=True,
            )
            measured.append(json.loads(out_j.read_text()))
            time.sleep(2.0)

        hashes_post = verify_promoted_hashes()
        assert hashes_pre == hashes_post

        e2es = [r["timings_s"]["e2e_s"] for r in measured]
        ars = [r["timings_s"]["ar_s"] for r in measured]
        pfs = [r["timings_s"]["prefill_s"] for r in measured]
        dacs = [r["timings_s"]["dac_plus_tail_s"] for r in measured]
        summary = {
            "protected_hashes": hashes_post,
            "n_warmups": len(warmups),
            "n_measured": len(measured),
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
                "note": "Contextual reference only (separate session).",
                "exp22_7_s4a_med_e2e_s": 33.6316,
                "exp22_7_comb17_med_e2e_s": 32.7331,
                "exp22_7_s4a_range_s": [33.5614, 33.8549],
                "exp22_7_comb17_range_s": [32.6137, 32.9042],
            },
            "warmups": warmups,
            "measured_runs": measured,
        }
        (PHASE8_DIR / "exp22_8_phase4_results.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k not in ("warmups", "measured_runs")}, indent=2))
    else:
        raise SystemExit("Pass --phase3 or --phase4")


if __name__ == "__main__":
    main()
