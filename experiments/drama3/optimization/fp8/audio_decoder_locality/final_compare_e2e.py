"""Final Controlled E2E Comparison: Unmodified Best Accepted Configuration vs Original Config B Baseline.

Runs 3 fresh isolated subprocess repetitions of the complete accepted stack:
  - Exp 4B: Adaptive LFU Expert Cache (cap=160) + all 40 dense Backbone layers on GPU
  - Exp 6: CandidateCEngine (per-pinned-slot CUDA events + CPU pos_int sync elimination)
  - Exp 9: load_drama3_codec_exp9 (meta-init + pruned unused DAC encoder)
  - Exp 11 Candidate A CPU Runtime: num_threads=4, num_interop_threads=1,
    affinity={0,1,2,3}, default libgomp

Matches exact `src/inference.py::Drama3Engine.generate()` timer boundaries (`total_time_s`
from pre-prompt construction through WAV write) while also reporting `engine_init_s`,
prefill, frame-0, AR decode loop, AudioDecoder, DAC load, DAC vocode, and WAV write separately.
Does NOT modify `src/inference.py`, `src/dac_codec.py`, or any accepted engine.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))

LOCAL_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality"
RUN_DIR = LOCAL_DIR / "final_compare_runs"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
PROMPT_TEXT = "Hello world!"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_single(run_idx: int) -> dict:
    # Enforce accepted Experiment 11 Candidate A runtime BEFORE parallel work
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})

    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    # 1. Engine Initialization (external to Drama3Engine.generate() t0, tracked separately)
    t_init0 = time.perf_counter()
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    torch.cuda.synchronize(engine.device)
    engine_init_s = time.perf_counter() - t_init0

    # 2. Match exact Drama3Engine.generate() boundary starting at t0
    t0 = time.perf_counter()
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)
    monitor.check_safety("prefill_start")

    # 2a. Prefill (backbone + tower, matching src/inference.py lines 785-790)
    t_prefill0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    prefill_time_s = time.perf_counter() - t_prefill0

    # 2b. Initial prefill-exit decode_frame (frame 0 before while loop, line 793)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    ad_pre_f0 = engine.audio_decoder_s
    t_f0_init = time.perf_counter()
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    frame0_decode_s = time.perf_counter() - t_f0_init
    ad_frame0_s = engine.audio_decoder_s - ad_pre_f0
    del h_all

    # 2c. Autoregressive decode loop (reset loop counters like Exp 4B/6/11 benchmarks)
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    t_ar0 = time.perf_counter()
    generated = []
    frame_times_s = []
    ad_frame_times_s = []
    pos = n_prompt

    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        t_step = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        ad_before = engine.audio_decoder_s
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        torch.cuda.synchronize(engine.device)
        dt_step = time.perf_counter() - t_step
        frame_times_s.append(dt_step)
        ad_frame_times_s.append(engine.audio_decoder_s - ad_before)
        engine.check_vram_guard(f"final_cmp_r{run_idx}_f{fidx}")
        monitor.check_safety(f"frame_{len(generated)}")
        pos += 1

    ar_decode_loop_s = time.perf_counter() - t_ar0
    natural_eos = int(cur_frame[0, 0].item()) == engine.eos_token_id
    ad_loop_s = float(engine.audio_decoder_s)
    cache_hits = int(engine.vram_cache.hits)
    cache_misses = int(engine.vram_cache.misses)
    h2d_mib_per_frame = (engine.bytes_h2d / (1024 ** 2)) / max(1, len(generated))

    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)

    # Free AR state before DAC load (matches src/inference.py lines 836-839)
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    frames_path = RUN_DIR / f"accepted_r{run_idx}.frames.pt"
    wav_path = RUN_DIR / f"accepted_r{run_idx}.wav"
    torch.save(frames_t, frames_path)
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")

    # 2d. DAC load & vocoding (Exp 9)
    t_dac_tot0 = time.perf_counter()
    t_dac_load0 = time.perf_counter()
    codec, _, _, dac_timings = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    torch.cuda.synchronize(0)
    dac_load_s = time.perf_counter() - t_dac_load0

    t_dac_voc0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_vocode_s = time.perf_counter() - t_dac_voc0
    dac_total_s = time.perf_counter() - t_dac_tot0
    sr = int(codec.sample_rate)

    t_wav0 = time.perf_counter()
    sf.write(str(wav_path), audio, sr)
    wav_write_s = time.perf_counter() - t_wav0

    total_generate_e2e_s = time.perf_counter() - t0
    total_with_init_s = engine_init_s + total_generate_e2e_s

    peak_total_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    peak_total_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
    mem_sum = monitor.summary()
    peak_rss_mib = max(float(mem_sum["peak_proc_rss_mib"]), proc.memory_info().rss / (1024 ** 2))

    # Correctness checks
    ref_step4b_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_step4b_frames, dict):
        ref_step4b_frames = ref_step4b_frames["frames"]
    ref_step4b_wav, _ = sf.read(str(DATA_DIR / "step4b_160_hello.wav"), dtype="float32")
    ref_step4b_sha = sha256_file(DATA_DIR / "step4b_160_hello.wav")

    ref_orig_frames = torch.load(REPO_ROOT / "experiments/inference_tests/drama3_short_nocache.frames.pt", map_location="cpu", weights_only=True)
    ref_orig_wav, _ = sf.read(str(REPO_ROOT / "experiments/inference_tests/drama3_short_nocache.wav"), dtype="float32")
    ref_orig_sha = sha256_file(REPO_ROOT / "experiments/inference_tests/drama3_short_nocache.wav")
    cur_sha = sha256_file(wav_path)

    codes_cpu = frames_t[:, 1:]
    nf = len(generated)
    frame_ms = [x * 1000.0 for x in frame_times_s]
    ad_ms = [x * 1000.0 for x in ad_frame_times_s]

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "run_idx": run_idx,
        "prompt_text": PROMPT_TEXT,
        "prompt_rows": n_prompt,
        "generated_frames": nf,
        "natural_eos": natural_eos,
        "eos_token_id": int(engine.eos_token_id),
        "audio_seconds": len(audio) / sr,
        "sample_rate": sr,
        "timings_s": {
            "engine_init_s": engine_init_s,
            "prefill_time_s": prefill_time_s,
            "frame0_decode_s": frame0_decode_s,
            "ad_frame0_s": ad_frame0_s,
            "ar_decode_loop_s": ar_decode_loop_s,
            "audio_decoder_loop_s": ad_loop_s,
            "audio_decoder_total_incl_frame0_s": ad_loop_s + ad_frame0_s,
            "dac_load_s": dac_load_s,
            "dac_vocode_s": dac_vocode_s,
            "dac_total_s": dac_total_s,
            "wav_write_s": wav_write_s,
            "total_generate_e2e_s": total_generate_e2e_s,
            "total_with_init_s": total_with_init_s,
        },
        "per_frame_ms": {
            "mean_decode_ms": float(np.mean(frame_ms)),
            "median_decode_ms": float(np.median(frame_ms)),
            "p95_decode_ms": float(np.percentile(frame_ms, 95)),
            "min_decode_ms": float(np.min(frame_ms)),
            "max_decode_ms": float(np.max(frame_ms)),
            "steady_decode_ms": float(np.mean(frame_ms[1:])) if len(frame_ms) > 1 else float(np.mean(frame_ms)),
            "mean_ad_ms": float(np.mean(ad_ms)),
            "median_ad_ms": float(np.median(ad_ms)),
            "raw_decode_ms": frame_ms,
            "raw_ad_ms": ad_ms,
        },
        "cache_and_vram": {
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_rate": cache_hits / max(1, cache_hits + cache_misses),
            "h2d_mib_per_frame": h2d_mib_per_frame,
            "peak_ar_alloc_mib": peak_ar_alloc_mib,
            "peak_ar_reserved_mib": peak_ar_reserved_mib,
            "peak_total_alloc_mib": peak_total_alloc_mib,
            "peak_total_reserved_mib": peak_total_reserved_mib,
            "peak_proc_rss_mib": peak_rss_mib,
            "min_ram_available_mib": float(mem_sum["min_ram_available_mib"]),
            "peak_swap_used_mib": float(mem_sum["peak_swap_used_mib"]),
        },
        "correctness": {
            "parity_vs_step4b_tokens_exact": int((frames_t == ref_step4b_frames).sum().item()),
            "parity_vs_step4b_tokens_total": int(ref_step4b_frames.numel()),
            "wav_sha256": cur_sha,
            "step4b_wav_sha256": ref_step4b_sha,
            "wav_sha256_exact_vs_step4b": cur_sha == ref_step4b_sha,
            "orig_nocache_wav_sha256": ref_orig_sha,
            "wav_sha256_exact_vs_orig_nocache": cur_sha == ref_orig_sha,
            "orig_nocache_tokens_exact": int((frames_t == ref_orig_frames).sum().item()),
            "has_nan": bool(np.isnan(audio).any()),
            "has_inf": bool(np.isinf(audio).any()),
            "wav_rms": float(np.sqrt(np.mean(audio ** 2))),
            "wav_peak": float(np.max(np.abs(audio))),
            "rvq_code_min": int(codes_cpu.min().item()),
            "rvq_code_max": int(codes_cpu.max().item()),
            "rvq_in_valid_range_0_4095": bool(int(codes_cpu.min().item()) >= 0 and int(codes_cpu.max().item()) <= 4095),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=None)
    args = parser.parse_args()

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        res = run_single(args.worker)
        out_p = RUN_DIR / f"accepted_r{args.worker}.json"
        out_p.write_text(json.dumps(res, indent=2))
        t = res["timings_s"]
        p = res["per_frame_ms"]
        v = res["cache_and_vram"]
        c = res["correctness"]
        print(
            f"[Run {args.worker}] gen={t['total_generate_e2e_s']:.2f}s (+init={t['engine_init_s']:.2f}s -> {t['total_with_init_s']:.2f}s) | "
            f"prefill={t['prefill_time_s']:.2f}s ar_loop={t['ar_decode_loop_s']:.2f}s ({p['mean_decode_ms']:.1f}ms/f) "
            f"ad={t['audio_decoder_loop_s']:.2f}s ({p['mean_ad_ms']:.1f}ms/f) "
            f"dac_load={t['dac_load_s']:.3f}s dac_voc={t['dac_vocode_s']:.3f}s | "
            f"vram_alloc={v['peak_ar_alloc_mib']:.1f} vram_res={v['peak_ar_reserved_mib']:.1f} rss={v['peak_proc_rss_mib']:.1f} | "
            f"step4b={c['parity_vs_step4b_tokens_exact']}/{c['parity_vs_step4b_tokens_total']} wav_exact={c['wav_sha256_exact_vs_step4b']}",
            flush=True,
        )
        return

    # Orchestrate 3 isolated subprocess runs
    py = sys.executable
    script = str(Path(__file__).resolve())
    runs = []
    for r in (1, 2, 3):
        subprocess.run([py, script, "--worker", str(r)], check=True)
        runs.append(json.loads((RUN_DIR / f"accepted_r{r}.json").read_text()))

    def agg(vals: list[float]) -> dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()),
            "max": float(a.max()),
        }

    orig_baseline = json.loads((REPO_ROOT / "logs/inference_benchmark_nocache.json").read_text())
    summary = {
        "engine_init_s": agg([r["timings_s"]["engine_init_s"] for r in runs]),
        "prefill_time_s": agg([r["timings_s"]["prefill_time_s"] for r in runs]),
        "ar_decode_loop_s": agg([r["timings_s"]["ar_decode_loop_s"] for r in runs]),
        "audio_decoder_loop_s": agg([r["timings_s"]["audio_decoder_loop_s"] for r in runs]),
        "dac_load_s": agg([r["timings_s"]["dac_load_s"] for r in runs]),
        "dac_vocode_s": agg([r["timings_s"]["dac_vocode_s"] for r in runs]),
        "dac_total_s": agg([r["timings_s"]["dac_total_s"] for r in runs]),
        "wav_write_s": agg([r["timings_s"]["wav_write_s"] for r in runs]),
        "total_generate_e2e_s": agg([r["timings_s"]["total_generate_e2e_s"] for r in runs]),
        "total_with_init_s": agg([r["timings_s"]["total_with_init_s"] for r in runs]),
        "mean_decode_ms": agg([r["per_frame_ms"]["mean_decode_ms"] for r in runs]),
        "mean_ad_ms": agg([r["per_frame_ms"]["mean_ad_ms"] for r in runs]),
        "peak_ar_alloc_mib": agg([r["cache_and_vram"]["peak_ar_alloc_mib"] for r in runs]),
        "peak_ar_reserved_mib": agg([r["cache_and_vram"]["peak_ar_reserved_mib"] for r in runs]),
        "peak_proc_rss_mib": agg([r["cache_and_vram"]["peak_proc_rss_mib"] for r in runs]),
    }

    out = {"original_baseline_nocache": orig_baseline, "runs": runs, "summary": summary}
    out_file = LOCAL_DIR / "final_compare_results.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
