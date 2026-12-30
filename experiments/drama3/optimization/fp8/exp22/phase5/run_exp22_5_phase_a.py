"""Experiment 22.5 Phase A — Multi-Workload Correctness, Trace Capture, & Sequential Check.

Validates exact correctness FIRST across real model workloads before any E2E timing:
  A. `ref_hello29`: "Hello world!" (seed=42, max_new_frames=200 -> 319 tokens, EOS 248046)
  B. `long90`: 210-char prompt from Exp 22.3 (`n_prompt=62`, max_new_frames=90)
  C. `short_prompt`: "Good morning, system test ready." (seed=42, max_new_frames=200)
  D. `sequential_multi_prompt`: empirical architectural test of PromotedDrama3Engine
     reuse vs. per-generate teardown.

Captures genuine runtime expert-routing + cache-decision traces (JSONL) for `long90`
and `short_prompt` (for both `S4_A` and `Comb17`) without touching production files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PHASE5_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE5_DIR.parent
REPO_ROOT = PHASE5_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REFS_DIR = PHASE5_DIR / "references"
TRACES_DIR = PHASE5_DIR / "traces"
CORRECTNESS_DIR = PHASE5_DIR / "phase_a_runs"

REF_HELLO_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_HELLO_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS_TOKEN_ID = 248046
HARD_VRAM_GUARD_MIB = 3788.8
EXPERT_BYTES = 3_146_496

WORKLOADS = {
    "ref_hello29": {
        "prompt": "Hello world!",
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
    "short_prompt": {
        "prompt": "Good morning, system test ready.",
        "seed": 42,
        "max_new_frames": 200,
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


def run_correctness_worker(workload_id: str, variant: str, capture_trace: bool) -> None:
    verify_protected()
    cfg = WORKLOADS[workload_id]
    apply_accepted_cpu_runtime()

    if variant == "S4_A":
        engine = PromotedDrama3Engine(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160)
    else:
        engine = Exp22HybridCacheEngine(MODEL_DIR, audit_events=False, audit_invariants=False, audit_d2d=False)

    prompt_rows_count = int(engine.build_prompt_rows(cfg["prompt"]).shape[0])
    vc = engine.vram_cache

    trace_events: list[dict] = []
    state = {
        "phase": "prefill",
        "frame_idx": -1,
        "cur_layer": -1,
        "kpos": 0,
        "pf_stats": None,
        "ar_stats": None,
        "res_after_close": -1,
    }

    orig_engine_reset = engine.reset_stats
    orig_close = engine.close
    orig_lookup = vc.lookup
    orig_admit = vc.maybe_admit
    orig_decay = vc.maybe_decay_frame

    def _wrapped_engine_reset() -> None:
        if vc.step_counter > 0 and state["pf_stats"] is None:
            state["pf_stats"] = {
                "hits": int(vc.hits),
                "misses": int(vc.misses),
                "admissions": int(vc.admissions),
                "evictions": int(vc.evictions),
                "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "bytes_h2d": int(engine.bytes_h2d),
                "h2d_calls": int(engine.h2d_calls),
            }
            state["phase"] = "ar"
            state["cur_layer"] = -1
            state["kpos"] = 0
        orig_engine_reset()

    def _wrapped_decay(fidx: int) -> None:
        state["frame_idx"] = int(fidx)
        state["cur_layer"] = -1
        state["kpos"] = 0
        orig_decay(fidx)

    def _wrapped_lookup(key: tuple[int, int]):
        lid = int(key[0])
        if lid != state["cur_layer"]:
            state["cur_layer"] = lid
            state["kpos"] = 0
        else:
            state["kpos"] += 1
        out = orig_lookup(key)
        if capture_trace:
            trace_events.append({
                "event_type": "lookup",
                "phase": state["phase"],
                "frame_idx": int(state["frame_idx"]),
                "lid": lid,
                "eid": int(key[1]),
                "kpos": int(state["kpos"]),
                "outcome": "hit" if out is not None else "miss",
                "step_counter": int(vc.step_counter),
            })
        return out

    def _wrapped_admit(key: tuple[int, int], src_buf: torch.Tensor) -> None:
        adm_before = int(vc.admissions)
        ev_before = int(vc.evictions)
        rej_before = int(vc.admission_rejections)
        orig_admit(key, src_buf)
        if capture_trace:
            if int(vc.evictions) > ev_before:
                decision = "admit_evict"
            elif int(vc.admissions) > adm_before:
                decision = "admit_free"
            elif int(vc.admission_rejections) > rej_before:
                decision = "reject"
            else:
                decision = "already_resident"
            trace_events.append({
                "event_type": "admit",
                "phase": state["phase"],
                "frame_idx": int(state["frame_idx"]),
                "lid": int(key[0]),
                "eid": int(key[1]),
                "decision": decision,
                "step_counter": int(vc.step_counter),
            })

    def _wrapped_close() -> None:
        if state["ar_stats"] is None:
            state["ar_stats"] = {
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
        state["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _wrapped_engine_reset  # type: ignore[method-assign]
    engine.close = _wrapped_close  # type: ignore[method-assign]
    vc.maybe_decay_frame = _wrapped_decay  # type: ignore[method-assign]
    vc.lookup = _wrapped_lookup  # type: ignore[method-assign]
    vc.maybe_admit = _wrapped_admit  # type: ignore[method-assign]

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    CORRECTNESS_DIR.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    wav_path = CORRECTNESS_DIR / f"{workload_id}_{variant}.wav"
    res = engine.generate(
        cfg["prompt"],
        out_wav=wav_path,
        max_new_frames=cfg["max_new_frames"],
        temperature=cfg["temperature"],
        top_k=cfg["top_k"],
        top_p=cfg["top_p"],
        seed=cfg["seed"],
    )
    torch.cuda.synchronize(engine.device)
    post_alloc = round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3)
    post_res = round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3)

    wav_sha = sha256_file(wav_path)
    frames_t = res["frames"].cpu()
    n_tokens = int(frames_t.numel())
    n_frames = int(frames_t.shape[0])
    sr = int(res["sample_rate"])
    audio_samples = int(res["audio"].shape[-1])
    duration_s = round(audio_samples / float(sr), 4)
    audio_finite = bool(np.isfinite(res["audio"]).all())
    natural_eos = bool(res["natural_eos"])

    assert audio_finite, "Non-finite audio!"
    assert state["res_after_close"] == 0, f"Cache not released: {state['res_after_close']}"
    headroom = round(HARD_VRAM_GUARD_MIB - float(res["peak_ar_reserved_mib"]), 2)
    assert headroom >= 64.0, f"Low headroom: {headroom}"

    # Verify against reference (existing for ref_hello29; S4_A establishes ref for long90 & short_prompt)
    frames_pt = REFS_DIR / f"{workload_id}_s4a_frames.pt"
    ref_meta_path = REFS_DIR / f"{workload_id}_ref.json"
    if workload_id == "ref_hello29":
        ref_frames = torch.load(REF_HELLO_FRAMES_PT, map_location="cpu", weights_only=True)
        tokens_exact = bool(torch.equal(frames_t, ref_frames))
        wav_exact = (wav_sha == EXPECTED_HELLO_WAV_SHA256)
        assert tokens_exact and n_tokens == 319 and natural_eos and wav_exact
    elif variant == "S4_A":
        torch.save(frames_t, frames_pt)
        ref_meta = {
            "workload_id": workload_id,
            "prompt": cfg["prompt"],
            "prompt_rows": prompt_rows_count,
            "tokens": n_tokens,
            "frames": n_frames,
            "natural_eos": natural_eos,
            "eos_token_id": EXPECTED_EOS_TOKEN_ID if natural_eos else None,
            "sample_rate": sr,
            "audio_samples": audio_samples,
            "duration_s": duration_s,
            "wav_sha256": wav_sha,
        }
        ref_meta_path.write_text(json.dumps(ref_meta, indent=2) + "\n")
        tokens_exact = True
        wav_exact = True
    else:
        ref_frames = torch.load(frames_pt, map_location="cpu", weights_only=True)
        ref_meta = json.loads(ref_meta_path.read_text())
        tokens_exact = bool(torch.equal(frames_t, ref_frames))
        wav_exact = (wav_sha == ref_meta["wav_sha256"])
        assert tokens_exact, f"Token mismatch on {workload_id}!"
        assert wav_exact, f"WAV SHA256 mismatch on {workload_id}: {wav_sha} != {ref_meta['wav_sha256']}"
        assert natural_eos == bool(ref_meta["natural_eos"])

    if capture_trace:
        trace_path = TRACES_DIR / f"{workload_id}_{variant.lower()}_trace.jsonl"
        with open(trace_path, "w") as f:
            for ev in trace_events:
                f.write(json.dumps(ev) + "\n")
        # Also compute per-layer AR hit-rate summary directly from captured runtime events
        l_hits = Counter()
        l_miss = Counter()
        for ev in trace_events:
            if ev["event_type"] == "lookup" and ev["phase"] == "ar":
                if ev["outcome"] == "hit":
                    l_hits[ev["lid"]] += 1
                else:
                    l_miss[ev["lid"]] += 1
        per_layer_ar = [
            {
                "lid": l,
                "hits": int(l_hits[l]),
                "misses": int(l_miss[l]),
                "hit_rate_pct": round(100.0 * l_hits[l] / (l_hits[l] + l_miss[l]), 2)
                if (l_hits[l] + l_miss[l]) > 0 else 0.0,
            }
            for l in range(40)
        ]
    else:
        trace_path = None
        per_layer_ar = None

    # Keep only canonical S4_A WAVs or delete duplicate WAVs? Keep S4_A & delete Comb17 WAV? Wait: keeping small WAVs (<2MB) or recording sha256 cleanly
    record = {
        "workload_id": workload_id,
        "variant": variant,
        "prompt": cfg["prompt"],
        "prompt_chars": len(cfg["prompt"]),
        "prompt_rows": prompt_rows_count,
        "generation_cfg": {
            "seed": cfg["seed"],
            "max_new_frames": cfg["max_new_frames"],
            "temperature": cfg["temperature"],
            "top_k": cfg["top_k"],
            "top_p": cfg["top_p"],
        },
        "correctness": {
            "tokens_exact": tokens_exact,
            "tokens": n_tokens,
            "frames": n_frames,
            "natural_eos": natural_eos,
            "sample_rate": sr,
            "audio_samples": audio_samples,
            "duration_s": duration_s,
            "audio_finite": audio_finite,
            "wav_sha256": wav_sha,
            "wav_exact": wav_exact,
            "resident_after_close": state["res_after_close"],
            "post_cleanup_alloc_mib": post_alloc,
            "post_cleanup_reserved_mib": post_res,
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "guard_headroom_mib": headroom,
        },
        "pf_stats": state["pf_stats"],
        "ar_stats": state["ar_stats"],
        "trace_file": str(trace_path.relative_to(REPO_ROOT)) if trace_path else None,
        "trace_event_count": len(trace_events) if capture_trace else 0,
        "per_layer_ar": per_layer_ar,
    }
    (CORRECTNESS_DIR / f"{workload_id}_{variant}.json").write_text(json.dumps(record, indent=2) + "\n")
    verify_protected()


def test_sequential_support() -> dict:
    """Empirically verify whether one PromotedDrama3Engine instance supports sequential generate() calls."""
    verify_protected()
    apply_accepted_cpu_runtime()
    engine = PromotedDrama3Engine(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160)
    tmp1 = CORRECTNESS_DIR / "_seq_tmp1.wav"
    tmp2 = CORRECTNESS_DIR / "_seq_tmp2.wav"
    r1 = engine.generate(WORKLOADS["ref_hello29"]["prompt"], out_wav=tmp1, max_new_frames=200, seed=42)
    tmp1.unlink(missing_ok=True)
    res_after_first = int(engine.vram_cache.resident_count())
    second_err = None
    try:
        engine.generate(WORKLOADS["short_prompt"]["prompt"], out_wav=tmp2, max_new_frames=200, seed=42)
        supported_same_instance = True
    except Exception as exc:
        supported_same_instance = False
        second_err = f"{type(exc).__name__}: {exc}"
    tmp2.unlink(missing_ok=True)
    verify_protected()
    return {
        "same_instance_sequential_supported": supported_same_instance,
        "first_call_frames": int(r1["generated_frames"]),
        "cache_resident_after_first_generate": res_after_first,
        "second_call_exception": second_err,
        "architectural_cause": (
            "PromotedDrama3Engine.generate() destroys per-model state (`del state, self.lm_head_cand, "
            "self.codebook_embeddings_gpu, self.codebook_embeddings_cpu`) and invokes `self.close()`, "
            "which shuts down io executor threads, clears GPU/pinned pools, closes fds, and calls "
            "`vram_cache.release()`. Sequential prompts therefore require fresh instances/subprocesses "
            "and always start with a reset cache."
        ),
    }


def spawn_worker(workload_id: str, variant: str, capture_trace: bool) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--workload",
        workload_id,
        "--variant",
        variant,
    ]
    if capture_trace:
        cmd.append("--capture-trace")
    subprocess.run(cmd, check=True)
    return json.loads((CORRECTNESS_DIR / f"{workload_id}_{variant}.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--seq-check", action="store_true")
    ap.add_argument("--workload", choices=list(WORKLOADS.keys()))
    ap.add_argument("--variant", choices=["S4_A", "Comb17"])
    ap.add_argument("--capture-trace", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_correctness_worker(args.workload, args.variant, args.capture_trace)
        return
    if args.seq_check:
        out = test_sequential_support()
        (CORRECTNESS_DIR / "sequential_check.json").write_text(json.dumps(out, indent=2) + "\n")
        return

    hashes_pre = verify_protected()
    results = {}
    for wid in ("ref_hello29", "long90", "short_prompt"):
        cap = wid in ("long90", "short_prompt")
        a = spawn_worker(wid, "S4_A", capture_trace=cap)
        time.sleep(1.5)
        b = spawn_worker(wid, "Comb17", capture_trace=cap)
        time.sleep(1.5)
        results[wid] = {"S4_A": a, "Comb17": b}

    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--seq-check"], check=True)
    seq_info = json.loads((CORRECTNESS_DIR / "sequential_check.json").read_text())

    hashes_post = verify_protected()
    assert hashes_pre == hashes_post

    summary = {
        "protected_hashes_pre": hashes_pre,
        "protected_hashes_post": hashes_post,
        "workloads": results,
        "sequential_multi_prompt_check": seq_info,
    }
    (PHASE5_DIR / "exp22_5_phase_a_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        wid: {
            v: {
                "prompt_rows": rec["prompt_rows"],
                "tokens": rec["correctness"]["tokens"],
                "frames": rec["correctness"]["frames"],
                "natural_eos": rec["correctness"]["natural_eos"],
                "duration_s": rec["correctness"]["duration_s"],
                "wav_sha256": rec["correctness"]["wav_sha256"],
                "wav_exact": rec["correctness"]["wav_exact"],
                "tokens_exact": rec["correctness"]["tokens_exact"],
                "ar_stats": rec["ar_stats"],
            }
            for v, rec in wmap.items()
        }
        for wid, wmap in results.items()
    }, indent=2))
    print("sequential_check:", json.dumps(seq_info, indent=2))


if __name__ == "__main__":
    main()
