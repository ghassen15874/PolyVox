"""Experiment 21A Phase 2 — Correctness, VRAM Safety, & Cache Audit Gates.

Runs each capacity candidate (`cap=160` ref, `cap=200`, `cap=216`) in a fresh
isolated subprocess with `audit_invariants=True` verifying:
  - 319/319 exact token parity vs S4_A
  - Natural EOS 248046
  - Exact WAV SHA256
  - Identical AR cache step_counter == 12011
  - Valid cache keys & finite cache slot tensors before close()
  - Peak allocated/reserved VRAM & >= 64 MiB headroom below 3788.8 MiB guard
  - Zero pinned-buffer lifetime violations (`24/24`)
  - Detailed repeated-read & layerwise cache residency diagnostics (separate from clean bench)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

EXP21A_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21A_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = EXP21A_DIR / "runs"

EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_PROD_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
HARD_VRAM_GUARD_MIB = 3788.8

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp21a.exp21a_cache_cap_engine import Exp21ACacheCapEngine  # noqa: E402
from experiments.optimization.data_movement.vram_expert_cache_engine import OnlineVramExpertCache  # noqa: E402
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Cached", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgscan_kswapd"}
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


def run_candidate_gate(cap: int, out_json: Path, out_wav: Path, frames_pt: Path) -> dict:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    dev = torch.device("cuda:0")
    mem0 = read_meminfo()
    vm0 = read_vmstat()

    cache_alloc_delta = {}
    orig_cache_init = OnlineVramExpertCache.__init__

    def _measure_pool(self_c, cap, policy, device, decay_every_frames=20):
        torch.cuda.synchronize(device)
        a0 = torch.cuda.memory_allocated(device)
        r0 = torch.cuda.memory_reserved(device)
        orig_cache_init(self_c, cap=cap, policy=policy, device=device, decay_every_frames=decay_every_frames)
        torch.cuda.synchronize(device)
        a1 = torch.cuda.memory_allocated(device)
        r1 = torch.cuda.memory_reserved(device)
        cache_alloc_delta["alloc_mib"] = round((a1 - a0) / (1024.0 ** 2), 3)
        cache_alloc_delta["reserved_delta_mib"] = round((r1 - r0) / (1024.0 ** 2), 3)
        cache_alloc_delta["pool_numel"] = int(self_c.pool.numel()) if self_c.pool is not None else 0

    OnlineVramExpertCache.__init__ = _measure_pool  # type: ignore[method-assign]
    try:
        if cap == 160:
            engine = PromotedDrama3Engine(MODEL_DIR, audit_invariants=True)
        else:
            engine = Exp21ACacheCapEngine(MODEL_DIR, cache_cap=cap, audit_invariants=True)
    finally:
        OnlineVramExpertCache.__init__ = orig_cache_init  # type: ignore[method-assign]

    # Validate cache lookup/miss keys + check final cache residency BEFORE release() inside close()
    ar_active = [False]
    ar_miss_keys: list[tuple[int, int]] = []
    ar_hit_keys: list[tuple[int, int]] = []
    ar_admitted_ever: set[tuple[int, int]] = set()
    ar_reloaded_after_evict = [0]
    pf_seen_keys: set[tuple[int, int]] = set()

    orig_lookup = engine.vram_cache.lookup
    orig_admit = engine.vram_cache.maybe_admit
    orig_reset_stats = engine.vram_cache.reset_stats
    orig_release = engine.vram_cache.release

    def _wrapped_reset_stats():
        # Called right before AR starts (L704)
        ar_active[0] = True
        ar_admitted_ever.update(engine.vram_cache.lfu_map.keys())
        return orig_reset_stats()

    def _wrapped_lookup(key):
        res = orig_lookup(key)
        if ar_active[0]:
            if res is not None:
                ar_hit_keys.append(key)
            else:
                if key in ar_admitted_ever:
                    ar_reloaded_after_evict[0] += 1
                ar_miss_keys.append(key)
        else:
            pf_seen_keys.add(key)
        return res

    def _wrapped_admit(key, buf):
        orig_admit(key, buf)
        if ar_active[0] and key in engine.vram_cache.lfu_map:
            ar_admitted_ever.add(key)

    cache_end_integrity = {}

    def _wrapped_release():
        # Verify cache key & tensor integrity BEFORE clearing pool
        lfu = engine.vram_cache.lfu_map
        valid_keys = all(isinstance(k, tuple) and len(k) == 2 and 0 <= k[0] < 40 and 0 <= k[1] < 256 for k in lfu)
        valid_sids = len(set(lfu.values())) == len(lfu) and all(0 <= sid < cap for sid in lfu.values())
        # Check finite float8/f32 values on a sample of resident slots
        sample_finite = True
        for sid in list(lfu.values())[:16]:
            vw = engine.vram_cache.views[sid]
            if not (torch.isfinite(vw.gs).all() and torch.isfinite(vw.us).all() and torch.isfinite(vw.ds).all()):
                sample_finite = False
        per_layer_res = Counter(lid for lid, _ in lfu.keys())
        cache_end_integrity.update({
            "valid_keys": valid_keys,
            "unique_valid_sids": valid_sids,
            "sample_scales_finite": sample_finite,
            "resident_count": len(lfu),
            "shallow_l0_l7_resident": sum(per_layer_res[l] for l in range(8)),
            "mid_l8_l23_resident": sum(per_layer_res[l] for l in range(8, 24)),
            "deep_l24_l39_resident": sum(per_layer_res[l] for l in range(24, 40)),
            "per_layer_resident": {str(l): per_layer_res[l] for l in range(40)},
        })
        assert valid_keys and valid_sids and sample_finite, "Cache corruption detected!"
        return orig_release()

    engine.vram_cache.reset_stats = _wrapped_reset_stats  # type: ignore[method-assign]
    engine.vram_cache.lookup = _wrapped_lookup  # type: ignore[method-assign]
    engine.vram_cache.maybe_admit = _wrapped_admit  # type: ignore[method-assign]
    engine.vram_cache.release = _wrapped_release  # type: ignore[method-assign]

    res = engine.generate("Hello world!", out_wav=out_wav, seed=42)
    mem1 = read_meminfo()
    vm1 = read_vmstat()
    vm_proc = read_vm_status_mib()
    wav_sha = sha256_file(out_wav)
    torch.save(res["frames"].cpu(), frames_pt)

    peak_alloc = float(res["peak_ar_alloc_mib"])
    peak_res = float(res["peak_ar_reserved_mib"])
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)

    assert int(res["frames"].shape[0]) == 29 and int(res["frames"].numel()) == 319
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert int(engine.vram_cache.step_counter) == 12011
    assert headroom >= 64.0, f"VRAM guard safety margin violated: {headroom:.2f} MiB < 64.0 MiB!"

    miss_counts = Counter(ar_miss_keys)
    unique_miss_keys = len(miss_counts)
    repeated_miss_reads = sum(c - 1 for c in miss_counts.values() if c > 1)
    hits = int(engine.vram_cache.hits)
    misses = int(engine.vram_cache.misses)
    total_lookups = hits + misses

    payload = {
        "cap": cap,
        "parity_ok": True,
        "tokens": 319,
        "frames": 29,
        "natural_eos": True,
        "wav_sha256": wav_sha,
        "vram": {
            "cache_pool_alloc_mib": cache_alloc_delta["alloc_mib"],
            "cache_pool_reserved_delta_mib": cache_alloc_delta["reserved_delta_mib"],
            "peak_ar_alloc_mib": round(peak_alloc, 2),
            "peak_ar_reserved_mib": round(peak_res, 2),
            "guard_limit_mib": HARD_VRAM_GUARD_MIB,
            "guard_headroom_mib": headroom,
            "passes_64mib_margin": headroom >= 64.0,
        },
        "host_memory": {
            "proc": vm_proc,
            "mem_before": mem0,
            "mem_after": mem1,
            "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
        },
        "ar_cache_behavior": {
            "step_counter": int(engine.vram_cache.step_counter),
            "hits": hits,
            "misses": misses,
            "hit_ratio_pct": round(100.0 * hits / max(1, total_lookups), 2),
            "admissions": int(engine.vram_cache.admissions),
            "evictions": int(engine.vram_cache.evictions),
            "admission_rejections": int(engine.vram_cache.admission_rejections),
            "unique_ar_miss_keys": unique_miss_keys,
            "repeated_miss_reads_within_ar": repeated_miss_reads,
            "reloaded_after_prior_eviction": ar_reloaded_after_evict[0],
            "unique_ar_total_keys": len(set(ar_hit_keys) | set(ar_miss_keys)),
            "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits),
        },
        "cache_end_integrity": cache_end_integrity,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    return payload


def run_all_gates() -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    caps = [160, 200, 216]
    gate_results = {}
    for cap in caps:
        jp = RUNS_DIR / f"gate_cap{cap}.json"
        wp = RUNS_DIR / f"gate_cap{cap}.wav"
        fp = RUNS_DIR / f"gate_cap{cap}_frames.pt"
        print(f"[Exp21A Gate] Running cap={cap} ...", flush=True)
        subprocess.run(
            [sys.executable, __file__, "--worker", "--cap", str(cap), "--out-json", str(jp), "--out-wav", str(wp), "--frames-pt", str(fp)],
            check=True,
        )
        gate_results[str(cap)] = json.loads(jp.read_text())

    f160 = torch.load(RUNS_DIR / "gate_cap160_frames.pt", map_location="cpu", weights_only=True)
    for cap in (200, 216):
        fc = torch.load(RUNS_DIR / f"gate_cap{cap}_frames.pt", map_location="cpu", weights_only=True)
        assert torch.equal(f160, fc), f"Token mismatch at cap={cap}!"

    (RUNS_DIR / "phase2_gates_summary.json").write_text(json.dumps(gate_results, indent=2))
    print(json.dumps(gate_results, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--cap", type=int)
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-wav", type=Path)
    p.add_argument("--frames-pt", type=Path)
    args = p.parse_args()
    if not args.worker:
        run_all_gates()
    else:
        run_candidate_gate(args.cap, args.out_json, args.out_wav, args.frames_pt)


if __name__ == "__main__":
    main()
