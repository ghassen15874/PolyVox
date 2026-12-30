"""E7-C — FP8 Production vs Q4 Multi-Workload Quality Regression Suite.

Runs the untouched FP8 production engine (`PromotedDrama3Engine`) on identical prompts,
reference codes (`rec_c89f5383e9994e0cbf7beac996bc1744.codes.pt`), and sampling settings
(`seed=42`, `temperature=0.85`, `top_k=0`, `top_p=0.9`) across:
  - `en_hello`
  - `en_long`
  - `ar_tts`
  - `clone_en`

Preserves all WAVs in `vram_campaign/e7_quality_fp8_vs_q4/` for direct perceptual
comparison against `q4_base_310`, `e6_safe_800`, and `e6_fast_360`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import torch

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.run_q4_benchmark import (
    DEFAULT_SEED,
    FP8_DIR,
    analyze_audio,
    read_vmstat,
    sha256_file,
)
from experiments.optimization.q4_feasibility.vram_campaign.exp_e6_combined_and_quality import QUALITY_WORKLOADS
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
from src.inference import Drama3Engine


def run_fp8_single(wl_name: str, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    wl = QUALITY_WORKLOADS[wl_name]
    ref_codes = torch.load(wl["ref_codes_path"], map_location="cpu", weights_only=True) if wl["ref_codes_path"] else None
    vm0 = read_vmstat()
    t0 = time.perf_counter()
    engine = PromotedDrama3Engine(FP8_DIR)
    init_s = time.perf_counter() - t0
    if ref_codes is not None and wl["ref_text"] is not None:
        orig_build = engine.build_prompt_rows
        engine.build_prompt_rows = lambda t: Drama3Engine.build_prompt_rows(engine, t, ref_audio_codes=ref_codes, ref_text=wl["ref_text"])  # type: ignore[method-assign]
        try:
            res = engine.generate(wl["prompt"], out_wav, max_new_frames=int(wl["max_new_frames"]), seed=DEFAULT_SEED)
        finally:
            engine.build_prompt_rows = orig_build  # type: ignore[method-assign]
    else:
        res = engine.generate(wl["prompt"], out_wav, max_new_frames=int(wl["max_new_frames"]), seed=DEFAULT_SEED)
    vm1 = read_vmstat()

    n_fr = int(res["generated_frames"])
    ar_s = float(res["ar_s"])
    ast = analyze_audio(res["audio"], int(res["sample_rate"]))
    rec = {
        "engine": "fp8_prod",
        "workload": wl_name,
        "init_s": round(init_s, 4),
        "prefill_s": round(float(res["prefill_s"]), 4),
        "ar_s": round(ar_s, 4),
        "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        "per_frame_ms": round(ar_s * 1000.0 / max(1, n_fr), 2),
        "frames": n_fr,
        "natural_eos": bool(res["natural_eos"]),
        "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 1),
        "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 1),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "wav_path": str(out_wav),
        "wav_sha256": sha256_file(out_wav),
        "audio_stats": ast,
    }
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[fp8_prod | {wl_name:8s}] e2e={rec['e2e_s']:.3f}s pre={rec['prefill_s']:.2f}s ar={ar_s:.2f}s "
        f"({rec['per_frame_ms']:.1f}ms/fr) fr={n_fr} eos={rec['natural_eos']} dur={ast['duration_s']:.2f}s "
        f"vram={rec['peak_ar_reserved_mib']:.0f}MiB pswp={rec['pswpout_delta']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--workload", default="en_hello")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()
    if args.single:
        run_fp8_single(args.workload, Path(args.out_json), Path(args.out_wav))
        return

    out_dir = _THIS_DIR / "e7_quality_fp8_vs_q4"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp8_runs = []
    for wl in ("en_hello", "en_long", "ar_tts", "clone_en"):
        oj = out_dir / f"{wl}_fp8_prod.json"
        ow = out_dir / f"{wl}_fp8_prod.wav"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--single", "--workload", wl, "--out-json", str(oj), "--out-wav", str(ow)],
            cwd=str(REPO_ROOT),
            check=True,
        )
        fp8_runs.append(json.loads(oj.read_text()))

    # Copy existing Q4 E6 quality WAVs alongside for side-by-side preservation (no modification of originals)
    q4_qual_dir = _THIS_DIR / "quality_outputs"
    for p in sorted(q4_qual_dir.glob("*.wav")):
        shutil.copy2(p, out_dir / p.name)

    (_THIS_DIR / "e7c_fp8_results.json").write_text(json.dumps({"fp8_runs": fp8_runs}, indent=2))
    print("\n=== E7-C FP8 GENERATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
