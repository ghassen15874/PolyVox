"""Experiment 22.2 Phase 1 — Strictly Read-Only Full Cache Trace Capture.

Instantiates unmodified production `PromotedDrama3Engine` (`S4_A`, `cache_cap=160`),
wraps `vram_cache.{reset_stats, maybe_decay_frame, lookup, maybe_admit}` in memory
without altering cache decisions or ordering, validates exact parity and full
cache-state equality against `audit_promoted.json`, and writes `full_ar_trace.jsonl`
after `generate()` completes.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

PHASE2_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE2_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
AUDIT_PROMOTED = REPO_ROOT / "experiments" / "optimization" / "experiment16" / "phase3" / "gate4_runs" / "audit_promoted.json"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protected() -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_S4A_SHA256
    assert sha256_file(REPO_ROOT / "src" / "inference.py") == EXPECTED_INF_SHA256
    assert sha256_file(REPO_ROOT / "src" / "dac_codec.py") == EXPECTED_DAC_SHA256


def snap_cache(cache) -> dict:
    return {
        "step_counter": int(cache.step_counter),
        "hits": int(cache.hits),
        "misses": int(cache.misses),
        "admissions": int(cache.admissions),
        "evictions": int(cache.evictions),
        "admission_rejections": int(cache.admission_rejections),
        "resident_count": int(cache.resident_count()),
        "lfu_map": [[str(k), int(v)] for k, v in sorted(cache.lfu_map.items(), key=lambda kv: str(kv[0]))],
        "last_used": [[str(k), int(v)] for k, v in sorted(cache.last_used.items(), key=lambda kv: str(kv[0]))],
        "freq": [[str(k), int(v)] for k, v in sorted(cache.freq.items(), key=lambda kv: str(kv[0]))],
    }


def main() -> None:
    verify_protected()
    apply_accepted_cpu_runtime()

    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0
    assert int(engine.vram_cache.cap) == 160

    cache = engine.vram_cache
    orig_lookup = cache.lookup
    orig_admit = cache.maybe_admit
    orig_decay = cache.maybe_decay_frame
    orig_reset = cache.reset_stats
    orig_release = cache.release

    events: list[dict] = []
    state_ctx = {
        "phase": "prefill",
        "frame_idx": -1,
        "cur_layer": -1,
        "layer_kpos": 0,
        "admit_seq": 0,
        "pf_snap": None,
        "ar_snap": None,
    }

    def _wrapped_reset_stats():
        state_ctx["pf_snap"] = snap_cache(cache)
        res = orig_reset()
        events.append({
            "event_type": "phase_transition",
            "from_phase": "prefill",
            "to_phase": "ar",
            "step_counter": int(cache.step_counter),
            "resident_count": int(cache.resident_count()),
            "stats_reset": True,
            "freq_preserved_count": len(cache.freq),
            "last_used_preserved_count": len(cache.last_used),
        })
        state_ctx["phase"] = "ar"
        state_ctx["frame_idx"] = 0
        state_ctx["cur_layer"] = -1
        state_ctx["layer_kpos"] = 0
        return res

    def _wrapped_decay(frame_idx: int):
        state_ctx["frame_idx"] = int(frame_idx)
        state_ctx["cur_layer"] = -1
        state_ctx["layer_kpos"] = 0
        will_decay = (cache.policy == "adaptive_lfu" and cache.cap > 0 and frame_idx > 0 and frame_idx % cache.decay_every_frames == 0)
        n_before = len(cache.freq) if will_decay else 0
        res = orig_decay(frame_idx)
        if will_decay:
            events.append({
                "event_type": "decay",
                "phase": "ar",
                "frame_idx": int(frame_idx),
                "step_counter": int(cache.step_counter),
                "keys_before": n_before,
                "keys_after": len(cache.freq),
                "keys_zeroed_removed": n_before - len(cache.freq),
            })
        return res

    def _wrapped_lookup(key: tuple[int, int]):
        lid, eid = int(key[0]), int(key[1])
        if lid != state_ctx["cur_layer"]:
            state_ctx["cur_layer"] = lid
            state_ctx["layer_kpos"] = 0
        k_pos = state_ctx["layer_kpos"]
        state_ctx["layer_kpos"] += 1

        freq_before = int(cache.freq.get(key, 0))
        lu_before = cache.last_used.get(key)
        was_res = key in cache.lfu_map

        t0 = time.perf_counter()
        view = orig_lookup(key)
        dt = time.perf_counter() - t0

        step = int(cache.step_counter)
        ar_req_idx = (step - 2731) if state_ctx["phase"] == "ar" else 0
        slot_id = int(cache.lfu_map[key]) if view is not None else None
        events.append({
            "event_type": "lookup",
            "req_idx": step,
            "ar_req_idx": ar_req_idx,
            "phase": state_ctx["phase"],
            "frame_idx": state_ctx["frame_idx"] if state_ctx["phase"] == "ar" else -1,
            "lid": lid,
            "eid": eid,
            "k_pos": k_pos,
            "outcome": "hit" if view is not None else "miss",
            "slot_id": slot_id,
            "was_resident": was_res,
            "freq_before": freq_before,
            "freq_after": int(cache.freq.get(key, 0)),
            "last_used_before": int(lu_before) if lu_before is not None else None,
            "last_used_after": int(cache.last_used[key]) if key in cache.last_used else None,
            "resident_count": len(cache.lfu_map),
            "hook_overhead_us": round(dt * 1e6, 2),
        })
        return view

    def _wrapped_admit(key: tuple[int, int], src_gpu_buf: torch.Tensor):
        lid, eid = int(key[0]), int(key[1])
        state_ctx["admit_seq"] += 1
        already_res = key in cache.lfu_map
        has_free = bool(cache.free_slots)
        key_freq = int(cache.freq.get(key, 0))

        # Inspect victim candidate read-only BEFORE calling orig_admit (matching cache logic without mutating)
        v_key = None
        v_freq = None
        v_lu = None
        v_sid = None
        if not already_res and not has_free:
            if cache._min_victim is not None:
                v_key, v_freq = cache._min_victim
            else:
                v_key = min(cache.lfu_map.keys(), key=lambda k: (cache.freq.get(k, 0), cache.last_used.get(k, 0)))
                v_freq = cache.freq.get(v_key, 0)
            v_lu = int(cache.last_used.get(v_key, 0))
            v_sid = int(cache.lfu_map[v_key])

        t0 = time.perf_counter()
        res = orig_admit(key, src_gpu_buf)
        dt = time.perf_counter() - t0

        if already_res:
            decision = "already_resident"
            reason = "already_in_lfu_map"
            admitted_sid = int(cache.lfu_map[key])
        elif has_free:
            decision = "admitted_free_slot"
            reason = "free_slot_available"
            admitted_sid = int(cache.lfu_map[key])
        elif key in cache.lfu_map:
            decision = "admitted_with_eviction"
            reason = "freq_ge_victim_freq"
            admitted_sid = int(cache.lfu_map[key])
        else:
            decision = "rejected"
            reason = "freq_lt_victim_freq"
            admitted_sid = None

        events.append({
            "event_type": "admit",
            "admit_seq": state_ctx["admit_seq"],
            "at_step": int(cache.step_counter),
            "phase": state_ctx["phase"],
            "frame_idx": state_ctx["frame_idx"] if state_ctx["phase"] == "ar" else -1,
            "lid": lid,
            "eid": eid,
            "decision": decision,
            "reason": reason,
            "key_freq": key_freq,
            "admitted_slot_id": admitted_sid,
            "victim_key": [int(v_key[0]), int(v_key[1])] if v_key is not None else None,
            "victim_freq": int(v_freq) if v_freq is not None else None,
            "victim_last_used": v_lu,
            "victim_slot_id": v_sid,
            "resident_count": len(cache.lfu_map),
            "hook_overhead_us": round(dt * 1e6, 2),
        })
        return res

    def _wrapped_release():
        state_ctx["ar_snap"] = snap_cache(cache)
        return orig_release()

    cache.reset_stats = _wrapped_reset_stats  # type: ignore[method-assign]
    cache.maybe_decay_frame = _wrapped_decay  # type: ignore[method-assign]
    cache.lookup = _wrapped_lookup  # type: ignore[method-assign]
    cache.maybe_admit = _wrapped_admit  # type: ignore[method-assign]
    cache.release = _wrapped_release  # type: ignore[method-assign]

    tmp_wav = PHASE2_DIR / "_tmp_capture.wav"
    res = engine.generate("Hello world!", out_wav=tmp_wav, seed=42)
    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    frames_t = res["frames"].cpu()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    assert torch.equal(frames_t, ref_frames) and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256

    audit_ref = json.loads(AUDIT_PROMOTED.read_text())
    pf_exact = (state_ctx["pf_snap"] == audit_ref["pf_cache"])
    ar_exact = (state_ctx["ar_snap"] == audit_ref["ar_cache"])
    assert pf_exact, "PF cache state diverged from audit_promoted!"
    assert ar_exact, "AR cache state diverged from audit_promoted!"

    trace_path = PHASE2_DIR / "full_ar_trace.jsonl"
    with open(trace_path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")

    lookups = [e for e in events if e["event_type"] == "lookup"]
    admits = [e for e in events if e["event_type"] == "admit"]
    ar_lookups = [e for e in lookups if e["phase"] == "ar"]
    ar_admits = [e for e in admits if e["phase"] == "ar"]

    summary = {
        "prod_sha256": EXPECTED_S4A_SHA256,
        "parity": {"tokens": 319, "frames": 29, "eos": True, "wav_sha256": wav_sha},
        "cache_state_matches_audit_promoted": {"pf_exact": pf_exact, "ar_exact": ar_exact},
        "timings_with_capture": {
            "init_s": round(init_s, 4),
            "prefill_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        },
        "counts": {
            "total_events": len(events),
            "total_lookups": len(lookups),
            "pf_lookups": len(lookups) - len(ar_lookups),
            "ar_lookups": len(ar_lookups),
            "ar_hits": sum(1 for e in ar_lookups if e["outcome"] == "hit"),
            "ar_misses": sum(1 for e in ar_lookups if e["outcome"] == "miss"),
            "ar_admit_calls": len(ar_admits),
            "ar_admitted": sum(1 for e in ar_admits if e["decision"].startswith("admitted")),
            "ar_evictions": sum(1 for e in ar_admits if e["decision"] == "admitted_with_eviction"),
            "ar_rejections": sum(1 for e in ar_admits if e["decision"] == "rejected"),
        },
        "trace_file_bytes": trace_path.stat().st_size,
    }
    (PHASE2_DIR / "trace_capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    verify_protected()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
