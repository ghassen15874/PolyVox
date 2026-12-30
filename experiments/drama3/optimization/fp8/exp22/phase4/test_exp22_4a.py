"""Experiment 22.4A — Isolated Comb17 Runtime Validation & D2D Copy Diagnostics.

Runs three separate isolated subprocess suites:
  1. `gate`: Live `Exp22HybridCacheEngine` run checking 100% step-by-step runtime
     vs. offline `Comb17` equivalence (12,011 lookups, 10,269 admits/evictions),
     invariants (<=160 slots, finite scales, 24/24 pinned), token/WAV parity,
     and memory/VRAM guard safety.
  2. `fault`: Exception-injection cleanup test during AR (fidx=3) verifying
     clean stream sync, 24/24 pinned restoration, zero leaked pool refs, and
     RuntimeError enforcement preventing any write/copy after `release()`.
  3. `diag_d2d`: Controlled comparison of D2D copy counts/bytes, CUDA-event GPU
     execution time, and host CPU cache-management overhead between `S4_A`
     control and `Exp22HybridCacheEngine` (`Comb17`), plus standalone D2D microbench.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import torch

PHASE4_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE4_DIR.parent
REPO_ROOT = EXP22_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = PHASE4_DIR / "runs"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8
EXPERT_BYTES = 3_146_496

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp22.phase2.run_offline_sim import (  # noqa: E402
    AdaptiveLFUCache,
    LRUCache,
    PerLayerPartitionedCache,
    load_trace_batches,
)
from experiments.exp22.phase4.exp22_hybrid_cache_engine import (  # noqa: E402
    COMB17_LAYER_QUOTAS,
    Exp22HybridCacheEngine,
    HybridComb17VramCache,
)
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protected() -> dict[str, str]:
    h = {
        "src_drama3_optimized_engine.py": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
    }
    assert h["src_drama3_optimized_engine.py"] == EXPECTED_S4A_SHA256
    assert h["src_inference.py"] == EXPECTED_INF_SHA256
    assert h["src_dac_codec.py"] == EXPECTED_DAC_SHA256
    return h


def read_meminfo() -> dict[str, float]:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in {"MemAvailable", "Cached", "SwapTotal", "SwapFree"}:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd"}:
            out[k] = int(v.strip())
    return out


def read_vm_status_mib() -> dict[str, float]:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmSwap"):
            out[k + "_MiB"] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    return out


def offline_comb17_reference() -> tuple[list[tuple], list[tuple], dict]:
    _, batches, _ = load_trace_batches()
    q_band = list(COMB17_LAYER_QUOTAS)
    sim = PerLayerPartitionedCache(
        q_band,
        lambda q: (LRUCache(cap=q) if q >= 8 else AdaptiveLFUCache(cap=q, freq_cap=4, clear_all_on_ar=True)),
    )
    lookups = []
    admits = []
    in_ar = False
    last_f = -1
    ar_start_res = None
    for b in batches:
        if b.phase == "ar" and not in_ar:
            in_ar = True
            sim.on_enter_ar()
            rk = sim.resident_keys()
            ar_start_res = {"total": len(rk), "L0_31": sum(1 for k in rk if k[0] < 32), "L32_39": sum(1 for k in rk if k[0] >= 32)}
        if in_ar and b.frame_idx != last_f:
            last_f = b.frame_idx
            sim.on_frame_start(b.frame_idx)
        misses = []
        for k in b.keys:
            hit = sim.lookup(k)
            lookups.append((sim.step_counter, k[0], k[1], "hit" if hit else "miss"))
            if not hit:
                misses.append(k)
        for k in misses:
            a0, e0, r0 = sim.admissions, sim.evictions, sim.admission_rejections
            sim.maybe_admit(k)
            dec = "evict" if sim.evictions > e0 else ("reject" if sim.admission_rejections > r0 else ("admit" if sim.admissions > a0 else "already"))
            admits.append((sim.step_counter, k[0], k[1], dec))
    return lookups, admits, {
        "ar_start_res": ar_start_res,
        "ar_hits": sim.hits,
        "ar_misses": sim.misses,
        "ar_admissions": sim.admissions,
        "ar_evictions": sim.evictions,
        "ar_rejections": sim.admission_rejections,
    }


def worker_gate(out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    verify_protected()
    apply_accepted_cpu_runtime()
    mem0, vm0 = read_meminfo(), read_vmstat()

    # Check pool memory delta inside HybridComb17VramCache.from_existing (must be 0 B new VRAM)
    orig_from_existing = HybridComb17VramCache.from_existing
    pool_wrap_delta = {}

    def _wrapped_from_existing(cls, orig_cache, audit_d2d=False):
        torch.cuda.synchronize(orig_cache.device)
        a0 = torch.cuda.memory_allocated(orig_cache.device)
        r0 = torch.cuda.memory_reserved(orig_cache.device)
        res = orig_from_existing(orig_cache, audit_d2d=audit_d2d)
        torch.cuda.synchronize(res.device)
        a1 = torch.cuda.memory_allocated(res.device)
        r1 = torch.cuda.memory_reserved(res.device)
        pool_wrap_delta["alloc_delta_bytes"] = int(a1 - a0)
        pool_wrap_delta["reserved_delta_bytes"] = int(r1 - r0)
        pool_wrap_delta["pool_bytes"] = int(res.pool.numel()) if res.pool is not None else 0
        return res

    HybridComb17VramCache.from_existing = classmethod(_wrapped_from_existing)  # type: ignore[method-assign]
    try:
        engine = Exp22HybridCacheEngine(MODEL_DIR, audit_invariants=True, audit_d2d=False)
    finally:
        HybridComb17VramCache.from_existing = orig_from_existing  # type: ignore[assignment]

    vc = engine.vram_cache
    initial_pinned = sorted(id(s) for s in engine.free_pinned)
    assert len(initial_pinned) == 24
    assert vc.cap == 160 and pool_wrap_delta["alloc_delta_bytes"] == 0 and pool_wrap_delta["pool_bytes"] == 160 * EXPERT_BYTES

    runtime_lookups = []
    runtime_admits = []
    max_global_res = [0]
    max_layer_excess = [0]
    ar_start_snap = {}
    end_integrity = {}
    pinned_integrity = {}
    pf_scalars = {}

    orig_reset = vc.reset_stats
    orig_lookup = vc.lookup
    orig_admit = vc.maybe_admit
    orig_release = vc.release
    orig_close = engine.close

    def _w_reset():
        if vc.step_counter > 0 and not vc._ar_entered:
            pf_scalars.update({
                "pf_hits": int(vc.hits), "pf_misses": int(vc.misses),
                "pf_admissions": int(vc.admissions), "pf_evictions": int(vc.evictions),
                "pf_rejections": int(vc.admission_rejections),
            })
        out = orig_reset()
        if vc._ar_entered and not ar_start_snap:
            res_k = vc.lfu_map.keys()
            ar_start_snap.update({
                "total": len(res_k),
                "L0_31": sum(1 for k in res_k if k[0] < 32),
                "L32_39": sum(1 for k in res_k if k[0] >= 32),
            })
        return out

    def _w_lookup(key):
        view = orig_lookup(key)
        runtime_lookups.append((int(vc.step_counter), int(key[0]), int(key[1]), "hit" if view is not None else "miss"))
        rc = len(vc.lfu_map)
        if rc > max_global_res[0]:
            max_global_res[0] = rc
        return view

    def _w_admit(key, buf):
        a0, e0, r0 = vc.admissions, vc.evictions, vc.admission_rejections
        orig_admit(key, buf)
        dec = "evict" if vc.evictions > e0 else ("reject" if vc.admission_rejections > r0 else ("admit" if vc.admissions > a0 else "already"))
        runtime_admits.append((int(vc.step_counter), int(key[0]), int(key[1]), dec))
        rc = len(vc.lfu_map)
        if rc > max_global_res[0]:
            max_global_res[0] = rc
        lid = key[0]
        lc = vc.layers[lid]
        if lc is not None:
            lcnt = len(lc.lfu_map) if hasattr(lc, "lfu_map") else len(lc.lru)
            if lcnt > COMB17_LAYER_QUOTAS[lid]:
                max_layer_excess[0] += 1

    def _w_release():
        lfu = vc.lfu_map
        valid_keys = all(isinstance(k, tuple) and len(k) == 2 and 0 <= k[0] < 40 and 0 <= k[1] < 256 for k in lfu)
        valid_sids = len(set(lfu.values())) == len(lfu) and all(0 <= sid < 160 for sid in lfu.values())
        per_l = Counter(k[0] for k in lfu)
        quota_ok = all(per_l[l] <= COMB17_LAYER_QUOTAS[l] for l in range(40))
        finite_ok = all(
            torch.isfinite(vc.views[sid].gs).all() and torch.isfinite(vc.views[sid].us).all() and torch.isfinite(vc.views[sid].ds).all()
            for sid in lfu.values()
        )
        end_integrity.update({
            "valid_keys": valid_keys,
            "unique_valid_sids": valid_sids,
            "per_layer_quota_ok": quota_ok,
            "all_resident_scales_finite": finite_ok,
            "resident_count": len(lfu),
            "per_band": {
                "L00_L07": sum(per_l[l] for l in range(8)),
                "L08_L15": sum(per_l[l] for l in range(8, 16)),
                "L16_L23": sum(per_l[l] for l in range(16, 24)),
                "L24_L31": sum(per_l[l] for l in range(24, 32)),
                "L32_L39": sum(per_l[l] for l in range(32, 40)),
            },
        })
        assert valid_keys and valid_sids and quota_ok and finite_ok
        out = orig_release()
        assert vc._released and len(vc.lfu_map) == 0 and vc.pool is None
        return out

    def _w_close():
        cur_p = sorted(id(s) for s in engine.free_pinned)
        pinned_integrity.update({
            "pinned_restored_count": len(cur_p),
            "pinned_exact_set_restored": cur_p == initial_pinned,
            "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits),
        })
        assert pinned_integrity["pinned_exact_set_restored"]
        return orig_close()

    vc.reset_stats = _w_reset  # type: ignore[method-assign]
    vc.lookup = _w_lookup  # type: ignore[method-assign]
    vc.maybe_admit = _w_admit  # type: ignore[method-assign]
    vc.release = _w_release  # type: ignore[method-assign]
    engine.close = _w_close  # type: ignore[method-assign]

    res = engine.generate("Hello world!", out_wav=out_wav, seed=42)
    mem1, vm1, vm_proc = read_meminfo(), read_vmstat(), read_vm_status_mib()
    wav_sha = sha256_file(out_wav)
    frames_t = res["frames"].cpu()
    torch.save(frames_t, frames_pt)
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)

    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and int(engine.eos_token_id) == 248046
    assert wav_sha == EXPECTED_WAV_SHA256
    assert int(vc.step_counter) == 12011

    # Compare step-by-step against offline Comb17 reference
    off_lookups, off_admits, off_summary = offline_comb17_reference()
    first_lookup_div = next(((i, runtime_lookups[i], off_lookups[i]) for i in range(len(off_lookups)) if runtime_lookups[i] != off_lookups[i]), None)
    first_admit_div = next(((i, runtime_admits[i], off_admits[i]) for i in range(len(off_admits)) if runtime_admits[i] != off_admits[i]), None)

    assert first_lookup_div is None, f"Lookup divergence: {first_lookup_div}"
    assert first_admit_div is None, f"Admit divergence: {first_admit_div}"
    assert ar_start_snap == off_summary["ar_start_res"]
    assert max_global_res[0] <= 160 and max_layer_excess[0] == 0

    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)
    assert headroom >= 64.0

    # Verify post-release guard raises cleanly
    post_rel_blocked = {"lookup": False, "admit": False}
    try:
        vc.lookup((10, 1))
    except RuntimeError:
        post_rel_blocked["lookup"] = True
    try:
        vc.maybe_admit((10, 1), torch.empty(1))
    except RuntimeError:
        post_rel_blocked["admit"] = True
    assert all(post_rel_blocked.values())

    payload = {
        "mode": "gate",
        "protected_hashes": verify_protected(),
        "pool_wrap_delta": pool_wrap_delta,
        "parity": {
            "tokens_exact": True, "tokens": 319, "frames": 29,
            "natural_eos": True, "eos_token_id": 248046,
            "wav_sha256": wav_sha, "wav_exact": True,
            "audio_finite": bool(np.isfinite(res["audio"]).all()),
        },
        "runtime_vs_offline_equivalence": {
            "total_lookups_compared": len(off_lookups),
            "lookup_divergences": 0,
            "total_admits_compared": len(off_admits),
            "admit_divergences": 0,
            "ar_start_residency_exact": ar_start_snap == off_summary["ar_start_res"],
            "ar_start_residency": ar_start_snap,
            "pf_scalars": pf_scalars,
            "ar_scalars": {
                "step_counter": int(vc.step_counter),
                "hits": int(vc.hits), "misses": int(vc.misses),
                "admissions": int(vc.admissions), "evictions": int(vc.evictions),
                "admission_rejections": int(vc.admission_rejections),
            },
            "offline_ref_summary": off_summary,
        },
        "invariants": {
            "max_global_occupancy": max_global_res[0],
            "max_layer_quota_violations": max_layer_excess[0],
            "end_integrity": end_integrity,
            "pinned_integrity": pinned_integrity,
            "post_release_writes_blocked": post_rel_blocked,
        },
        "memory": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
            **vm_proc,
            "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
            "mem_before": mem0,
            "mem_after": mem1,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def worker_fault(out_json: Path) -> None:
    verify_protected()
    apply_accepted_cpu_runtime()
    engine = Exp22HybridCacheEngine(MODEL_DIR, audit_invariants=True, audit_d2d=False)
    vc = engine.vram_cache
    orig_fb = engine.forward_backbone
    ar_calls = [0]

    def _fault_fb(frames, positions, state, pos_int=None):
        if frames.shape[0] == 1:
            ar_calls[0] += 1
            if ar_calls[0] == 4:
                raise RuntimeError("Injected Exp22.4A fault at AR frame 3")
        return orig_fb(frames, positions, state, pos_int=pos_int)

    engine.forward_backbone = _fault_fb  # type: ignore[method-assign]
    caught = False
    try:
        prompt_rows = engine.build_prompt_rows("Hello world!").to(engine.device)
        from experiments.optimization.data_movement.vram_expert_cache_engine import Drama3State, RAS_WINDOW_FRAMES
        n_prompt = int(prompt_rows.shape[0])
        state = Drama3State(engine.config, engine.device)
        pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
        h_all = engine.forward_backbone(prompt_rows, pos_all, state)
        engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
        ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
        cur_frame = engine.decode_frame(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1)
        engine.reset_stats()
        vc.reset_stats()
        for fidx in range(10):
            vc.maybe_decay_frame(fidx)
            p_t = torch.tensor([n_prompt + fidx], dtype=torch.int64, device=engine.device)
            h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=n_prompt + fidx)
            cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt + fidx)
    except RuntimeError as exc:
        caught = "Injected Exp22.4A fault" in str(exc)
    finally:
        pinned_before_close = len(engine.free_pinned)
        engine.close()
        gc.collect()
        torch.cuda.empty_cache()

    assert caught
    assert pinned_before_close == 24
    assert vc._released and len(vc.lfu_map) == 0 and vc.pool is None
    blocked_lookup = blocked_admit = False
    try:
        vc.lookup((32, 1))
    except RuntimeError:
        blocked_lookup = True
    try:
        vc.maybe_admit((32, 1), torch.empty(1))
    except RuntimeError:
        blocked_admit = True
    assert blocked_lookup and blocked_admit

    torch.cuda.synchronize(engine.device)
    payload = {
        "mode": "fault_injection",
        "fault_caught": caught,
        "ar_step_at_fault": ar_calls[0],
        "pinned_restored_before_close": pinned_before_close,
        "cache_released": vc._released,
        "cache_resident_after_close": len(vc.lfu_map),
        "post_release_lookup_blocked": blocked_lookup,
        "post_release_admit_blocked": blocked_admit,
        "post_cleanup_alloc_mib": round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3),
        "post_cleanup_reserved_mib": round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def standalone_d2d_microbench(device: torch.device, iters: int = 100) -> dict:
    src = torch.empty((EXPERT_BYTES,), dtype=torch.uint8, device=device)
    dst = torch.empty((EXPERT_BYTES,), dtype=torch.uint8, device=device)
    stream = torch.cuda.current_stream(device)
    for _ in range(10):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize(device)

    evs = []
    t_cpu0 = time.perf_counter()
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(stream)
        dst.copy_(src, non_blocking=True)
        e1.record(stream)
        evs.append((e0, e1))
    t_dispatch_ms = (time.perf_counter() - t_cpu0) * 1000.0
    torch.cuda.synchronize(device)
    t_wall_ms = (time.perf_counter() - t_cpu0) * 1000.0
    gpu_ms = [float(e0.elapsed_time(e1)) for e0, e1 in evs]
    del src, dst
    torch.cuda.empty_cache()
    return {
        "iters": iters,
        "bytes_per_copy": EXPERT_BYTES,
        "gpu_per_copy_mean_us": round(1000.0 * statistics.mean(gpu_ms), 2),
        "gpu_per_copy_median_us": round(1000.0 * statistics.median(gpu_ms), 2),
        "gpu_per_copy_p95_us": round(1000.0 * sorted(gpu_ms)[int(0.95 * (len(gpu_ms) - 1))], 2),
        "effective_d2d_gbps": round((EXPERT_BYTES / 1e9) / (statistics.median(gpu_ms) / 1000.0), 2),
        "cpu_dispatch_per_copy_us": round(1000.0 * t_dispatch_ms / iters, 2),
        "synced_total_ms": round(t_wall_ms, 3),
    }


def worker_diag_d2d(variant: str, out_json: Path) -> None:
    verify_protected()
    apply_accepted_cpu_runtime()
    micro = standalone_d2d_microbench(torch.device("cuda:0")) if variant == "comb17" else None

    if variant == "s4a":
        engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
        vc = engine.vram_cache
        # Wrap S4_A OnlineVramExpertCache with identical D2D CUDA-event & CPU timing instrumentation
        diag = {
            "cpu_lookup_s": 0.0, "cpu_admit_policy_s": 0.0, "cpu_d2d_dispatch_s": 0.0,
            "d2d_events": [], "d2d_pf": 0, "d2d_ar": 0, "in_ar": False,
            "pf_admissions": 0, "pf_evictions": 0, "pf_rejections": 0,
        }
        orig_lookup = vc.lookup
        orig_admit = vc.maybe_admit
        orig_reset = vc.reset_stats

        def _s4a_reset():
            if vc.step_counter > 0 and not diag["in_ar"]:
                diag["pf_admissions"] = int(vc.admissions)
                diag["pf_evictions"] = int(vc.evictions)
                diag["pf_rejections"] = int(vc.admission_rejections)
                diag["in_ar"] = True
            return orig_reset()

        def _s4a_lookup(key):
            t0 = time.perf_counter()
            out = orig_lookup(key)
            diag["cpu_lookup_s"] += time.perf_counter() - t0
            return out

        def _s4a_admit(key, buf):
            t0 = time.perf_counter()
            already = key in vc.lfu_map
            if already:
                diag["cpu_admit_policy_s"] += time.perf_counter() - t0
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
                    diag["cpu_admit_policy_s"] += time.perf_counter() - t0
                    return
                sid = vc.lfu_map.pop(v_key)
                vc._min_victim = None
                vc.evictions += 1

            t_pol = time.perf_counter()
            diag["cpu_admit_policy_s"] += t_pol - t0
            ph = "ar" if diag["in_ar"] else "prefill"
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            cur_s = torch.cuda.current_stream(vc.device)
            ev0.record(cur_s)
            vc.views[sid].buf.copy_(buf, non_blocking=True)
            ev1.record(cur_s)
            diag["cpu_d2d_dispatch_s"] += time.perf_counter() - t_pol
            diag["d2d_events"].append((ph, ev0, ev1))
            if ph == "ar":
                diag["d2d_ar"] += 1
            else:
                diag["d2d_pf"] += 1

            vc.lfu_map[key] = sid
            vc.last_used[key] = vc.step_counter
            vc.admissions += 1

        vc.reset_stats = _s4a_reset  # type: ignore[method-assign]
        vc.lookup = _s4a_lookup  # type: ignore[method-assign]
        vc.maybe_admit = _s4a_admit  # type: ignore[method-assign]
    else:
        engine = Exp22HybridCacheEngine(MODEL_DIR, audit_events=False, audit_invariants=False, audit_d2d=True)
        vc = engine.vram_cache
        pf_snap = {}
        orig_r = vc.reset_stats

        def _c17_reset():
            if vc.step_counter > 0 and not vc._ar_entered:
                pf_snap.update({"pf_adm": int(vc.admissions), "pf_ev": int(vc.evictions), "pf_rej": int(vc.admission_rejections)})
            return orig_r()

        vc.reset_stats = _c17_reset  # type: ignore[method-assign]

    tmp_wav = RUNS_DIR / f"_tmp_{variant}.wav"
    res = engine.generate("Hello world!", out_wav=tmp_wav, seed=42)
    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)
    assert wav_sha == EXPECTED_WAV_SHA256

    if variant == "s4a":
        d2d_evs = diag["d2d_events"]
        cpu_lookup_ms = diag["cpu_lookup_s"] * 1000.0
        cpu_pol_ms = diag["cpu_admit_policy_s"] * 1000.0
        cpu_disp_ms = diag["cpu_d2d_dispatch_s"] * 1000.0
        pf_adm, pf_ev, pf_rej = diag["pf_admissions"], diag["pf_evictions"], diag["pf_rejections"]
    else:
        d2d_evs = vc.d2d_events
        cpu_lookup_ms = vc.cpu_lookup_s * 1000.0
        cpu_pol_ms = vc.cpu_admit_policy_s * 1000.0
        cpu_disp_ms = vc.cpu_d2d_dispatch_s * 1000.0
        pf_adm, pf_ev, pf_rej = pf_snap["pf_adm"], pf_snap["pf_ev"], pf_snap["pf_rej"]

    pf_ms = [float(e0.elapsed_time(e1)) for ph, e0, e1 in d2d_evs if ph == "prefill"]
    ar_ms = [float(e0.elapsed_time(e1)) for ph, e0, e1 in d2d_evs if ph == "ar"]
    ar_adm = int(vc.admissions)
    ar_ev = int(vc.evictions)

    payload = {
        "mode": "diag_d2d",
        "variant": variant,
        "microbench_standalone_d2d": micro,
        "prefill": {
            "admissions_d2d_copies": pf_adm,
            "evictions": pf_ev,
            "rejections": pf_rej,
            "d2d_copied_mib": round(pf_adm * EXPERT_BYTES / (1024.0 ** 2), 2),
            "d2d_gpu_total_ms": round(sum(pf_ms), 3),
            "d2d_gpu_per_copy_mean_us": round(1000.0 * statistics.mean(pf_ms), 2) if pf_ms else 0.0,
        },
        "ar": {
            "hits": int(vc.hits),
            "misses": int(vc.misses),
            "admissions_d2d_copies": ar_adm,
            "evictions": ar_ev,
            "rejections": int(vc.admission_rejections),
            "d2d_copied_mib": round(ar_adm * EXPERT_BYTES / (1024.0 ** 2), 2),
            "d2d_gpu_total_ms": round(sum(ar_ms), 3),
            "d2d_gpu_per_copy_mean_us": round(1000.0 * statistics.mean(ar_ms), 2) if ar_ms else 0.0,
            "d2d_gpu_per_copy_median_us": round(1000.0 * statistics.median(ar_ms), 2) if ar_ms else 0.0,
            "d2d_gpu_per_copy_p95_us": round(1000.0 * sorted(ar_ms)[int(0.95 * (len(ar_ms) - 1))], 2) if ar_ms else 0.0,
        },
        "total_pf_plus_ar": {
            "d2d_copies": len(d2d_evs),
            "d2d_copied_mib": round(len(d2d_evs) * EXPERT_BYTES / (1024.0 ** 2), 2),
            "d2d_gpu_total_ms": round(sum(pf_ms) + sum(ar_ms), 3),
            "cpu_lookup_total_ms": round(cpu_lookup_ms, 3),
            "cpu_admit_policy_total_ms": round(cpu_pol_ms, 3),
            "cpu_d2d_dispatch_total_ms": round(cpu_disp_ms, 3),
            "cpu_cache_mgmt_total_ms": round(cpu_lookup_ms + cpu_pol_ms + cpu_disp_ms, 3),
        },
        "stream_context_note": "In PromotedDrama3Engine, vram_cache.maybe_admit runs on default_stream (NOT copy_stream), pipelined after Miss Dequant/SwiGLU and before slot_compute_done.record(default_stream).",
        "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
        "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def spawn(args_list: list[str]) -> dict:
    subprocess.run([sys.executable, __file__, *args_list], cwd=str(REPO_ROOT), check=True)
    idx = args_list.index("--out_json") + 1
    return json.loads(Path(args_list[idx]).read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["gate", "fault", "diag_d2d"])
    parser.add_argument("--variant", choices=["s4a", "comb17"])
    parser.add_argument("--out_json", type=Path)
    parser.add_argument("--out_wav", type=Path)
    parser.add_argument("--frames_pt", type=Path)
    args = parser.parse_args()

    if args.worker == "gate":
        worker_gate(args.out_json, args.out_wav, args.frames_pt)
        return
    if args.worker == "fault":
        worker_fault(args.out_json)
        return
    if args.worker == "diag_d2d":
        worker_diag_d2d(args.variant, args.out_json)
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    gate_res = spawn([
        "--worker", "gate",
        "--out_json", str(RUNS_DIR / "comb17_gate.json"),
        "--out_wav", str(RUNS_DIR / "comb17_gate.wav"),
        "--frames_pt", str(RUNS_DIR / "comb17_gate_frames.pt"),
    ])
    fault_res = spawn([
        "--worker", "fault",
        "--out_json", str(RUNS_DIR / "comb17_fault.json"),
    ])
    diag_s4a = spawn([
        "--worker", "diag_d2d", "--variant", "s4a",
        "--out_json", str(RUNS_DIR / "diag_d2d_s4a.json"),
    ])
    diag_comb17 = spawn([
        "--worker", "diag_d2d", "--variant", "comb17",
        "--out_json", str(RUNS_DIR / "diag_d2d_comb17.json"),
    ])

    summary = {
        "protected_hashes": verify_protected(),
        "gate": gate_res,
        "fault_injection": fault_res,
        "d2d_diagnostics": {
            "s4a": diag_s4a,
            "comb17": diag_comb17,
            "delta_comb17_vs_s4a": {
                "ar_evictions_delta": diag_comb17["ar"]["evictions"] - diag_s4a["ar"]["evictions"],
                "ar_d2d_copies_delta": diag_comb17["ar"]["admissions_d2d_copies"] - diag_s4a["ar"]["admissions_d2d_copies"],
                "ar_d2d_copied_mib_delta": round(diag_comb17["ar"]["d2d_copied_mib"] - diag_s4a["ar"]["d2d_copied_mib"], 2),
                "ar_d2d_gpu_ms_delta": round(diag_comb17["ar"]["d2d_gpu_total_ms"] - diag_s4a["ar"]["d2d_gpu_total_ms"], 3),
                "pf_d2d_copies_delta": diag_comb17["prefill"]["admissions_d2d_copies"] - diag_s4a["prefill"]["admissions_d2d_copies"],
                "pf_d2d_gpu_ms_delta": round(diag_comb17["prefill"]["d2d_gpu_total_ms"] - diag_s4a["prefill"]["d2d_gpu_total_ms"], 3),
                "total_pf_plus_ar_d2d_copies_delta": diag_comb17["total_pf_plus_ar"]["d2d_copies"] - diag_s4a["total_pf_plus_ar"]["d2d_copies"],
                "total_pf_plus_ar_d2d_gpu_ms_delta": round(diag_comb17["total_pf_plus_ar"]["d2d_gpu_total_ms"] - diag_s4a["total_pf_plus_ar"]["d2d_gpu_total_ms"], 3),
                "total_cpu_cache_mgmt_ms_delta": round(diag_comb17["total_pf_plus_ar"]["cpu_cache_mgmt_total_ms"] - diag_s4a["total_pf_plus_ar"]["cpu_cache_mgmt_total_ms"], 3),
            },
        },
    }
    (PHASE4_DIR / "exp22_4a_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "gate_parity": gate_res["parity"],
        "gate_equiv": gate_res["runtime_vs_offline_equivalence"],
        "fault": fault_res,
        "d2d_delta": summary["d2d_diagnostics"]["delta_comb17_vs_s4a"],
    }, indent=2))


if __name__ == "__main__":
    main()
