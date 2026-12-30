"""Experiment E6 — Combined Candidate Benchmark & Multi-Language/Cloning Quality Gate.

Combines ONLY optimizations proven beneficial in E1–E5:
  - E1: Enlarged Comb17-style cache + L0..L7 slot coverage
  - E3: GPU residency for candidate embeddings (`embed_cand`, 16 MiB) + `audio_decoder_mtp_shared`
        (+ `mtp[0..5] + heads[0..5]` in max-speed configuration)

Excludes E2 (hurts E2E via wasted I/O), E4 (hurts real AR ms/fr despite microbench speedup),
and E5 (unsafe full-layer capture / negligible subgraph gain).

Part A (`--phase bench`): Controlled interleaved benchmark vs immutable `q4_base_310`.
Part B (`--phase quality`): English, Arabic, Long-clip stability, and Voice Cloning consistency.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import soundfile as sf
import torch

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
from experiments.optimization.q4_feasibility.q4_engine import Q4_COMB17_QUOTAS, Exp23Q4Engine
from experiments.optimization.q4_feasibility.run_q4_benchmark import (
    CODEC_PATH,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    Q4_DIR,
    analyze_audio,
    read_meminfo,
    read_nvme_sectors,
    read_vmstat,
    sha256_file,
)
from experiments.optimization.q4_feasibility.vram_campaign.exp_e3_residency import Q4ResidencyEngine
from src.drama3_optimized_engine import apply_accepted_cpu_runtime
from src.inference import Drama3Engine, Drama3State, RAS_WINDOW_FRAMES


E6_QUOTAS_360 = tuple([4] * 8 + [6] * 8 + [9] * 8 + [12] * 8 + [14] * 8)  # sum = 360 (L0..L7 enabled)
E6_QUOTAS_800 = tuple([12] * 8 + [14] * 8 + [20] * 8 + [24] * 8 + [30] * 8)  # sum = 800 (L0..L7 enabled)

CANDIDATES = {
    "q4_base_310": dict(kind="base", quotas=Q4_COMB17_QUOTAS),
    "e6_safe_800": dict(kind="residency", quotas=E6_QUOTAS_800, gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=0),
    "e6_fast_360": dict(kind="residency", quotas=E6_QUOTAS_360, gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=6),
}

QUALITY_WORKLOADS = {
    "en_hello": {
        "prompt": "Hello world!",
        "max_new_frames": 200,
        "ref_codes_path": None,
        "ref_text": None,
    },
    "en_long": {
        "prompt": "The quarterly report is due on Thursday, so please finish it by noon. After that, we will review the numbers together and decide whether the new pricing plan should launch next month.",
        "max_new_frames": 250,
        "ref_codes_path": None,
        "ref_text": None,
    },
    "ar_tts": {
        "prompt": "[calm] تنظيم الوقت ليس أن تجعل كل دقيقة منتجة، بل أن تعرف ما الذي يستحق وقتك وتمنحه الأولوية.",
        "max_new_frames": 220,
        "ref_codes_path": None,
        "ref_text": None,
    },
    "clone_en": {
        "prompt": "Welcome back to the studio. Everything is ready for recording.",
        "max_new_frames": 180,
        "ref_codes_path": str(REPO_ROOT / "data/voices/voice_d261adb58fb2472b9f649107c0bf13a4/rec_c89f5383e9994e0cbf7beac996bc1744.codes.pt"),
        "ref_text": "Come with me to go to the NASA equivalent in Europe, it's called the ESA and it is a space agency. Yeah, a space agency.",
    },
}


def generate_with_optional_clone(
    engine: Exp23Q4Engine,
    text: str,
    out_wav: Path,
    max_new_frames: int,
    seed: int,
    ref_audio_codes: torch.Tensor | None = None,
    ref_text: str | None = None,
) -> dict:
    if ref_audio_codes is None or ref_text is None:
        return engine.generate(text, out_wav, max_new_frames=max_new_frames, seed=seed)

    # Voice-cloning prompt wrapper using Drama3Engine.build_prompt_rows without touching q4_engine.py
    orig_build = engine.build_prompt_rows
    engine.build_prompt_rows = lambda t: Drama3Engine.build_prompt_rows(engine, t, ref_audio_codes=ref_audio_codes, ref_text=ref_text)  # type: ignore[method-assign]
    try:
        return engine.generate(text, out_wav, max_new_frames=max_new_frames, seed=seed)
    finally:
        engine.build_prompt_rows = orig_build  # type: ignore[method-assign]


def make_engine(name: str) -> Exp23Q4Engine:
    cfg = CANDIDATES[name]
    if cfg["kind"] == "base":
        return Exp23Q4Engine(Q4_DIR, CODEC_PATH, cache_quotas=cfg["quotas"])
    return Q4ResidencyEngine(
        Q4_DIR,
        CODEC_PATH,
        cache_quotas=cfg["quotas"],
        gpu_embed_cand=cfg["gpu_embed_cand"],
        gpu_tower_shared=cfg["gpu_tower_shared"],
        gpu_mtp_layers=cfg["gpu_mtp_layers"],
    )


def run_single(cand: str, workload: str, rep: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    wl = QUALITY_WORKLOADS[workload]
    ref_codes = torch.load(wl["ref_codes_path"], map_location="cpu", weights_only=True) if wl["ref_codes_path"] else None

    sec0 = read_nvme_sectors()
    vm0 = read_vmstat()
    mem0 = read_meminfo()
    t0 = time.perf_counter()
    engine = make_engine(cand)
    init_s = time.perf_counter() - t0
    res = generate_with_optional_clone(
        engine,
        wl["prompt"],
        out_wav,
        max_new_frames=int(wl["max_new_frames"]),
        seed=DEFAULT_SEED,
        ref_audio_codes=ref_codes,
        ref_text=wl["ref_text"],
    )
    wall_s = time.perf_counter() - t0
    sec1 = read_nvme_sectors()
    vm1 = read_vmstat()
    mem1 = read_meminfo()

    n_fr = int(res["generated_frames"])
    ar_s = float(res["ar_s"])
    hits = int(res["ar_cache_hits"])
    misses = int(res["ar_cache_misses"])
    audio_stats = analyze_audio(res["audio"], int(res["sample_rate"]))

    rec = {
        "cand": cand,
        "workload": workload,
        "rep": rep,
        "init_s": init_s,
        "prefill_s": float(res["prefill_s"]),
        "ar_s": ar_s,
        "dac_s": float(res["dac_s"]),
        "e2e_s": float(res["total_generate_e2e_s"]),
        "wall_s": wall_s,
        "per_frame_ms": ar_s * 1000.0 / max(1, n_fr),
        "frames": n_fr,
        "natural_eos": bool(res["natural_eos"]),
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "peak_ar_alloc_mib": float(res["peak_ar_alloc_mib"]),
        "cache_cap": int(res["cache_cap"]),
        "cache_hit_rate": hits / max(1, hits + misses),
        "h2d_mb": float(res["ar_h2d_bytes"]) / 1e6,
        "nvme_disk_mb": (sec1 - sec0) * 512 / 1e6,
        "audio_dec_s": float(res["ar_audio_dec_s"]),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "mem_avail_after_mib": mem1["MemAvailable"],
        "wav_path": str(out_wav),
        "wav_sha256": sha256_file(out_wav),
        "audio_stats": audio_stats,
    }
    assert audio_stats["finite"] and audio_stats["non_silent"], f"Audio invalid on {cand}/{workload}: {audio_stats}"
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{cand} | {workload}#r{rep}] e2e={rec['e2e_s']:.4f}s pre={rec['prefill_s']:.3f}s ar={ar_s:.3f}s ({rec['per_frame_ms']:.1f}ms/fr) "
        f"fr={n_fr} eos={rec['natural_eos']} dur={audio_stats['duration_s']:.2f}s "
        f"vram={rec['peak_ar_reserved_mib']:.0f}MiB hit={rec['cache_hit_rate']*100:.1f}% pswp={rec['pswpout_delta']}",
        flush=True,
    )


def run_bench() -> None:
    out_dir = _THIS_DIR / "e6_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Warmup once
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--single", "--cand", "q4_base_310", "--workload", "en_hello", "--rep", "0", "--out-json", str(out_dir / "warm.json"), "--out-wav", str(out_dir / "warm.wav")],
        cwd=str(REPO_ROOT), check=True,
    )
    # 3 interleaved pairs (forward/reverse/forward) across all 3 configs
    cands = ["q4_base_310", "e6_safe_800", "e6_fast_360"]
    runs = []
    for rep in (1, 2, 3):
        order = cands if rep % 2 == 1 else list(reversed(cands))
        for c in order:
            oj = out_dir / f"{c}_r{rep}.json"
            ow = out_dir / f"{c}_r{rep}.wav"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", "--cand", c, "--workload", "en_hello", "--rep", str(rep), "--out-json", str(oj), "--out-wav", str(ow)],
                cwd=str(REPO_ROOT), check=True,
            )
            runs.append(json.loads(oj.read_text()))

    summary = {}
    for c in cands:
        rs = [r for r in runs if r["cand"] == c]
        summary[c] = {
            "median_e2e_s": round(statistics.median(r["e2e_s"] for r in rs), 4),
            "median_prefill_s": round(statistics.median(r["prefill_s"] for r in rs), 4),
            "median_ar_s": round(statistics.median(r["ar_s"] for r in rs), 4),
            "median_per_frame_ms": round(statistics.median(r["per_frame_ms"] for r in rs), 2),
            "median_audio_dec_s": round(statistics.median(r["audio_dec_s"] for r in rs), 3),
            "peak_ar_reserved_mib": max(r["peak_ar_reserved_mib"] for r in rs),
            "cache_cap": rs[0]["cache_cap"],
            "cache_hit_rate_pct": round(rs[0]["cache_hit_rate"] * 100, 2),
            "h2d_mb": round(rs[0]["h2d_mb"], 1),
            "median_nvme_disk_mb": round(statistics.median(r["nvme_disk_mb"] for r in rs), 1),
            "frames": rs[0]["frames"],
            "natural_eos": rs[0]["natural_eos"],
            "wav_sha256": rs[0]["wav_sha256"],
        }

    base_med = summary["q4_base_310"]["median_e2e_s"]
    for c in ("e6_safe_800", "e6_fast_360"):
        med = summary[c]["median_e2e_s"]
        summary[c]["speedup_vs_q4_base_s"] = round(base_med - med, 4)
        summary[c]["speedup_vs_q4_base_pct"] = round((base_med - med) / base_med * 100.0, 2)

    (_THIS_DIR / "e6_bench_results.json").write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    print("\n=== E6 BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def run_quality() -> None:
    out_dir = _THIS_DIR / "quality_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    # Compare Baseline Q4 (`q4_base_310`) vs Combined Fast (`e6_fast_360`) across all 4 workloads,
    # plus `e6_safe_800` on en_long & clone_en to verify safe headroom on long prompts
    matrix = [
        ("q4_base_310", "en_hello"),
        ("e6_fast_360", "en_hello"),
        ("q4_base_310", "en_long"),
        ("e6_fast_360", "en_long"),
        ("e6_safe_800", "en_long"),
        ("q4_base_310", "ar_tts"),
        ("e6_fast_360", "ar_tts"),
        ("q4_base_310", "clone_en"),
        ("e6_fast_360", "clone_en"),
        ("e6_safe_800", "clone_en"),
    ]
    for c, wl in matrix:
        oj = out_dir / f"{wl}_{c}.json"
        ow = out_dir / f"{wl}_{c}.wav"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--single", "--cand", c, "--workload", wl, "--rep", "1", "--out-json", str(oj), "--out-wav", str(ow)],
            cwd=str(REPO_ROOT), check=True,
        )
        runs.append(json.loads(oj.read_text()))

    (_THIS_DIR / "quality_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print("\n=== QUALITY GATE COMPLETE ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--phase", choices=["bench", "quality"], default="bench")
    ap.add_argument("--cand", default="q4_base_310")
    ap.add_argument("--workload", default="en_hello")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()
    if args.single:
        run_single(args.cand, args.workload, args.rep, Path(args.out_json), Path(args.out_wav))
    elif args.phase == "bench":
        run_bench()
    else:
        run_quality()


if __name__ == "__main__":
    main()
