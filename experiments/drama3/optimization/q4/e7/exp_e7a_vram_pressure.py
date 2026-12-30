"""E7-A — VRAM Stability & Recovery Under Realistic Background GPU Memory Pressure.

Tests both `e6_fast_360` and `e6_safe_800` across background GPU allocation levels
(0, 200, 350, 500, 700 MiB) simulated by an isolated child CUDA holder process.
Never touches other user applications or services.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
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

from experiments.optimization.q4_feasibility.run_q4_benchmark import DEFAULT_PROMPT, DEFAULT_SEED, analyze_audio, sha256_file
from experiments.optimization.q4_feasibility.vram_campaign.exp_e6_combined_and_quality import (
    QUALITY_WORKLOADS,
    generate_with_optional_clone,
    make_engine,
)
from src.drama3_optimized_engine import apply_accepted_cpu_runtime


def hold_vram_worker(mb: int) -> None:
    """Hold `mb` MiB of VRAM in a separate OS process until SIGTERM/EOF."""
    torch.cuda.init()
    n_bytes = mb * 1024 * 1024
    buf = torch.empty(n_bytes, dtype=torch.uint8, device="cuda:0")
    buf.fill_(1)
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"READY held_mib={mb} free_after_hold_mib={free_b/(1024**2):.1f} total_mib={total_b/(1024**2):.1f}", flush=True)
    # Wait cleanly for parent termination via stdin EOF
    sys.stdin.read()
    del buf
    torch.cuda.empty_cache()


def run_probe(cand: str, workload: str, pressure_mib: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    torch.cuda.init()
    free_before_b, total_b = torch.cuda.mem_get_info(0)
    free_before_mib = free_before_b / (1024.0 ** 2)

    wl = QUALITY_WORKLOADS[workload]
    ref_codes = torch.load(wl["ref_codes_path"], map_location="cpu", weights_only=True) if wl["ref_codes_path"] else None

    status = "ok"
    err_msg = ""
    engine = None
    init_s = 0.0
    free_after_init_mib = free_before_mib
    res = None

    try:
        t0 = time.perf_counter()
        engine = make_engine(cand)
        torch.cuda.synchronize()
        init_s = time.perf_counter() - t0
        free_after_init_mib = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
        res = generate_with_optional_clone(
            engine,
            wl["prompt"],
            out_wav,
            max_new_frames=int(wl["max_new_frames"]),
            seed=DEFAULT_SEED,
            ref_audio_codes=ref_codes,
            ref_text=wl["ref_text"],
        )
    except Exception as e:
        status = "rejected_or_oom"
        err_msg = f"{type(e).__name__}: {e}"
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
    finally:
        if engine is not None:
            del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    free_after_unload_mib = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
    recovered_delta_mib = free_after_unload_mib - free_before_mib

    rec: dict = {
        "cand": cand,
        "workload": workload,
        "pressure_mib": pressure_mib,
        "status": status,
        "error": err_msg,
        "cuda_total_mib": round(total_b / (1024.0 ** 2), 1),
        "free_before_load_mib": round(free_before_mib, 1),
        "free_after_init_mib": round(free_after_init_mib, 1),
        "free_after_unload_mib": round(free_after_unload_mib, 1),
        "recovery_delta_mib": round(recovered_delta_mib, 1),
        "init_s": round(init_s, 4),
    }
    if res is not None:
        alloc = float(res["peak_ar_alloc_mib"])
        rsv = float(res["peak_ar_reserved_mib"])
        frag_mib = rsv - alloc
        frag_pct = (frag_mib / rsv * 100.0) if rsv > 0 else 0.0
        n_fr = int(res["generated_frames"])
        ar_s = float(res["ar_s"])
        rec.update(
            {
                "prefill_s": round(float(res["prefill_s"]), 4),
                "ar_s": round(ar_s, 4),
                "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
                "per_frame_ms": round(ar_s * 1000.0 / max(1, n_fr), 2),
                "frames": n_fr,
                "natural_eos": bool(res["natural_eos"]),
                "peak_ar_alloc_mib": round(alloc, 2),
                "peak_ar_reserved_mib": round(rsv, 2),
                "fragmentation_mib": round(frag_mib, 2),
                "fragmentation_pct": round(frag_pct, 2),
                "wav_sha256": sha256_file(out_wav),
                "audio_ok": bool(analyze_audio(res["audio"], int(res["sample_rate"]))["non_silent"]),
            }
        )
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{cand} | {workload} | bg={pressure_mib}MiB] status={status} free0={rec['free_before_load_mib']} "
        f"alloc={rec.get('peak_ar_alloc_mib','-')} res={rec.get('peak_ar_reserved_mib','-')} "
        f"frag={rec.get('fragmentation_pct','-')}% e2e={rec.get('e2e_s','-')}s "
        f"recov={rec['free_after_unload_mib']}MiB ({rec['recovery_delta_mib']:+.1f}) {err_msg}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-vram", type=int, default=-1)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--cand", default="e6_fast_360")
    ap.add_argument("--workload", default="en_hello")
    ap.add_argument("--pressure", type=int, default=0)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()

    if args.hold_vram >= 0:
        hold_vram_worker(args.hold_vram)
        return
    if args.probe:
        run_probe(args.cand, args.workload, args.pressure, Path(args.out_json), Path(args.out_wav))
        return

    out_dir = _THIS_DIR / "e7a_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    tests = [
        ("e6_fast_360", "en_hello", 0),
        ("e6_safe_800", "en_hello", 0),
        ("e6_fast_360", "en_hello", 200),
        ("e6_safe_800", "en_hello", 200),
        ("e6_fast_360", "clone_en", 200),
        ("e6_safe_800", "clone_en", 200),
        ("e6_fast_360", "en_hello", 350),
        ("e6_safe_800", "en_hello", 350),
        ("e6_safe_800", "en_hello", 500),
        ("e6_safe_800", "en_hello", 700),
    ]

    results = []
    # Group by pressure so holder is started cleanly once per pressure tier
    from itertools import groupby
    tests_sorted = sorted(tests, key=lambda x: x[2])
    for p_mib, group in groupby(tests_sorted, key=lambda x: x[2]):
        holder = None
        try:
            if p_mib > 0:
                holder = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--hold-vram", str(p_mib)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    cwd=str(REPO_ROOT),
                )
                line = holder.stdout.readline().strip()
                assert line.startswith("READY"), f"Holder failed: {line}"
                print(f"\n--- Background GPU Holder: {line} ---", flush=True)
            else:
                print("\n--- Background GPU Holder: 0 MiB (Host Idle) ---", flush=True)

            for cand, wl, pm in group:
                oj = out_dir / f"{cand}_{wl}_bg{pm}.json"
                ow = out_dir / f"{cand}_{wl}_bg{pm}.wav"
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--probe",
                        "--cand",
                        cand,
                        "--workload",
                        wl,
                        "--pressure",
                        str(pm),
                        "--out-json",
                        str(oj),
                        "--out-wav",
                        str(ow),
                    ],
                    cwd=str(REPO_ROOT),
                    check=True,
                )
                results.append(json.loads(oj.read_text()))
        finally:
            if holder is not None:
                try:
                    holder.stdin.close()
                    holder.wait(timeout=5)
                except Exception:
                    holder.kill()
                time.sleep(0.5)

    (_THIS_DIR / "e7a_results.json").write_text(json.dumps({"results": results}, indent=2))
    print("\n=== E7-A COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
