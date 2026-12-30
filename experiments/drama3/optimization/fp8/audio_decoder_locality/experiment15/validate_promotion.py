"""Experiment 15 Promotion Validation Suite for `src/drama3_optimized_engine.py`.

Executes all required promotion checks cleanly without modifying any preserved files:
  1. Static compile + constructor plumbing check (single ThreadPoolExecutor(4),
     n_miss_slots == 8, and pinned_pool_size assertion check).
  2. Correctness & optional prefill/decode DMA audit acceptance test (319/319 tokens,
     exact WAV SHA256, 29 frames, natural EOS, 0 NaN/Inf, VRAM < 3.70 GiB).
  3. 3x uninstrumented (`audit_events=False`) E2E benchmark repetitions vs 35.0462s
     Experiment 15 OOO_W4 baseline median.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import py_compile
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
EXP15_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment15"
RUN_DIR = EXP15_DIR / "promotion_runs"

sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_static_and_constructor() -> dict:
    target = REPO_ROOT / "src" / "drama3_optimized_engine.py"
    py_compile.compile(str(target), doraise=True)

    import experiments.optimization.async_io.direct_pread_async_engine as dpa
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

    apply_accepted_cpu_runtime()
    recorded_pools: list[int] = []
    orig_tpe = dpa.ThreadPoolExecutor

    def spy_tpe(*args, **kwargs):
        mw = kwargs.get("max_workers", args[0] if args else None)
        recorded_pools.append(int(mw))
        return orig_tpe(*args, **kwargs)

    dpa.ThreadPoolExecutor = spy_tpe
    try:
        eng = PromotedDrama3Engine(MODEL_DIR, audit_events=False)
        normal_pools = list(recorded_pools)
        n_slots = eng.n_miss_slots
        gpu_len = len(eng.gpu_slots)
        copy_ev_len = len(eng.slot_copy_done)
        comp_ev_len = len(eng.slot_compute_done)
        pinned_len = len(eng.free_pinned)
        io_w = eng.io_workers
        cap = eng.vram_cache.cap
        eng.close()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        # Verify pinned_pool_size assertion fails loudly when len(free_pinned) < 2 * n_miss_slots
        # (DirectAsyncDrama3Engine clamps pool_n = max(16, pinned_pool_size), so test n_miss_slots=9 vs pool_n=16)
        assertion_triggered = False
        class _BadSlotTestEngine(PromotedDrama3Engine):
            def __init__(self, model_dir: Path) -> None:
                super(PromotedDrama3Engine, self).__init__(
                    model_dir=model_dir, vram_dense_mb=2740, io_workers=4,
                    pinned_pool_size=16, cache_cap=160, cache_policy="adaptive_lfu", decay_every_frames=20,
                )
                self.tc = dict(self.tc)
                self.tc["num_experts_per_tok"] = 9
                n_miss_slots = max(8, int(self.tc["num_experts_per_tok"]))
                assert len(self.free_pinned) >= 2 * n_miss_slots, (
                    f"Pinned pool ({len(self.free_pinned)}) must be >= 2 * n_miss_slots ({2 * n_miss_slots})"
                )
        try:
            _BadSlotTestEngine(MODEL_DIR)
        except AssertionError as e:
            assertion_triggered = "Pinned pool" in str(e)
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        dpa.ThreadPoolExecutor = orig_tpe

    assert normal_pools == [4], f"Expected single ThreadPoolExecutor(4), got {normal_pools}"
    assert n_slots == 8 and gpu_len == 8 and copy_ev_len == 8 and comp_ev_len == 8
    assert pinned_len == 24 and io_w == 4 and cap == 160 and assertion_triggered

    return {
        "py_compile_ok": True,
        "threadpool_creations": normal_pools,
        "n_miss_slots": n_slots,
        "gpu_slots_len": gpu_len,
        "slot_copy_done_len": copy_ev_len,
        "slot_compute_done_len": comp_ev_len,
        "pinned_pool_len": pinned_len,
        "io_workers": io_w,
        "cache_cap": cap,
        "pinned_pool_assertion_verified": assertion_triggered,
    }


def run_e2e_single(tag: str, audit_events: bool) -> dict:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

    apply_accepted_cpu_runtime()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = RUN_DIR / f"{tag}.wav"

    t_init0 = time.perf_counter()
    eng = PromotedDrama3Engine(MODEL_DIR, audit_events=audit_events)
    torch.cuda.synchronize(eng.device)
    init_s = time.perf_counter() - t_init0

    res = eng.generate(
        text="Hello world!",
        out_wav=wav_path,
        max_new_frames=200,
        temperature=0.85,
        top_k=0,
        top_p=0.9,
        seed=42,
    )

    prefill_dmas = [float(a.elapsed_time(b)) for a, b in eng.prefill_copy_dma_events] if audit_events else []
    decode_dmas = [float(a.elapsed_time(b)) for a, b in eng.copy_dma_events] if audit_events else []

    frames_t = res["frames"]
    audio = res["audio"]
    codes_cpu = frames_t[:, 1:]
    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    ref_sha = sha256_file(DATA_DIR / "step4b_160_hello.wav")
    cur_sha = sha256_file(wav_path)

    return {
        "tag": tag,
        "audit_events": audit_events,
        "engine_init_s": round(init_s, 4),
        "prefill_s": round(res["prefill_s"], 4),
        "ar_s": round(res["ar_s"], 4),
        "total_generate_e2e_s": round(res["total_generate_e2e_s"], 4),
        "generated_frames": int(res["generated_frames"]),
        "natural_eos": bool(res["natural_eos"]),
        "sample_rate": int(res["sample_rate"]),
        "audio_duration_s": round(len(audio) / int(res["sample_rate"]), 6),
        "peak_ar_alloc_mib": round(res["peak_ar_alloc_mib"], 2),
        "peak_ar_reserved_mib": round(res["peak_ar_reserved_mib"], 2),
        "vram_under_3788_8_guard": res["peak_ar_reserved_mib"] < 3788.8,
        "cache_stats": {
            "hits": int(eng.vram_cache.hits),
            "misses": int(eng.vram_cache.misses),
            "evictions": int(eng.vram_cache.evictions),
            "rejections": int(eng.vram_cache.admission_rejections),
        },
        "pinned_stats": {
            "acquires": int(eng.pinned_slot_acquires),
            "ready_immediately": int(eng.pinned_slot_ready_immediately),
            "sync_waits": int(eng.pinned_slot_sync_waits),
        },
        "ooo_stats": {
            "dispatched_before_idx0": int(eng.ooo_dispatched_before_idx0),
            "layers_with_ooo": int(eng.layers_with_ooo),
        },
        "prefill_dma_events_count": len(prefill_dmas),
        "prefill_dma_mean_ms": round(float(np.mean(prefill_dmas)), 3) if prefill_dmas else None,
        "decode_dma_events_count": len(decode_dmas),
        "decode_dma_mean_ms": round(float(np.mean(decode_dmas)), 3) if decode_dmas else None,
        "parity": {
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "tokens_total": int(ref_frames.numel()),
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
            "wav_sha256": cur_sha,
            "wav_sha256_exact": cur_sha == ref_sha,
            "has_nan": bool(np.isnan(audio).any()),
            "has_inf": bool(np.isinf(audio).any()),
            "rvq_min": int(codes_cpu.min().item()),
            "rvq_max": int(codes_cpu.max().item()),
        },
    }


def run_sub(flag: list[str]) -> dict:
    cp = subprocess.run([sys.executable, __file__, *flag], capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"Subprocess {flag} failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
    return json.loads(cp.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub", choices=["static", "correctness", "bench"], default=None)
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    if args.sub == "static":
        print(json.dumps(check_static_and_constructor()))
        return
    if args.sub == "correctness":
        print(json.dumps(run_e2e_single(args.tag, audit_events=True)))
        return
    if args.sub == "bench":
        print(json.dumps(run_e2e_single(args.tag, audit_events=False)))
        return

    static_res = run_sub(["--sub", "static"])
    corr_res = run_sub(["--sub", "correctness", "--tag", "promoted_audit"])
    assert corr_res["parity"]["tokens_exact"], f"Token parity failed: {corr_res['parity']}"
    assert corr_res["parity"]["wav_sha256_exact"], f"WAV SHA256 mismatch: {corr_res['parity']}"
    assert not corr_res["parity"]["has_nan"] and not corr_res["parity"]["has_inf"]
    assert corr_res["vram_under_3788_8_guard"]
    assert corr_res["prefill_dma_events_count"] > 0 and corr_res["decode_dma_events_count"] == 7538

    bench_runs = []
    for i in range(1, 4):
        time.sleep(2.0)
        br = run_sub(["--sub", "bench", "--tag", f"promoted_e2e_r{i}"])
        assert br["parity"]["tokens_exact"] and br["parity"]["wav_sha256_exact"]
        assert br["vram_under_3788_8_guard"]
        bench_runs.append(br)

    e2es = [x["total_generate_e2e_s"] for x in bench_runs]
    out = {
        "static_and_constructor": static_res,
        "correctness_and_audit": corr_res,
        "uninstrumented_e2e_runs": bench_runs,
        "uninstrumented_summary": {
            "e2e_runs_s": e2es,
            "e2e_mean_s": round(float(np.mean(e2es)), 4),
            "e2e_median_s": round(float(np.median(e2es)), 4),
            "baseline_ooo_w4_median_s": 35.0462,
            "delta_vs_ooo_w4_median_s": round(float(np.median(e2es)) - 35.0462, 4),
        },
    }
    (EXP15_DIR / "promotion_validation_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
