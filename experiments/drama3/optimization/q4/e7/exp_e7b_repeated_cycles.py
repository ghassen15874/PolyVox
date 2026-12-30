"""E7-B — Repeated Multi-Cycle Generation Stability Inside Persistent Process.

Runs 8 consecutive generation cycles (`en_hello`, `en_long`, `ar_tts`, `clone_en` x 2 rounds)
within ONE persistent Python worker process per candidate (`e6_safe_800` and `e6_fast_360`),
tracking RSS growth, VRAM leak/drift, cold vs warm performance, swap activity, failure rate,
and cycle-to-cycle deterministic audio parity.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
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
    analyze_audio,
    read_meminfo,
    read_vmstat,
    sha256_file,
)
from experiments.optimization.q4_feasibility.vram_campaign.exp_e6_combined_and_quality import (
    QUALITY_WORKLOADS,
    generate_with_optional_clone,
    make_engine,
)
from src.drama3_optimized_engine import apply_accepted_cpu_runtime


def read_self_rss_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_worker(cand: str, out_json: Path, out_dir: Path) -> None:
    apply_accepted_cpu_runtime()
    torch.cuda.init()
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = ["en_hello", "en_long", "ar_tts", "clone_en", "en_hello", "en_long", "ar_tts", "clone_en"]
    ref_cache: dict[str, torch.Tensor | None] = {}
    for wl_name, wl in QUALITY_WORKLOADS.items():
        ref_cache[wl_name] = torch.load(wl["ref_codes_path"], map_location="cpu", weights_only=True) if wl["ref_codes_path"] else None

    cycles = []
    failures = 0
    for idx, wl_name in enumerate(seq, start=1):
        wl = QUALITY_WORKLOADS[wl_name]
        out_wav = out_dir / f"{cand}_c{idx}_{wl_name}.wav"
        rss0 = read_self_rss_mib()
        vram_free0 = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
        vm0 = read_vmstat()
        mem0 = read_meminfo()

        engine = None
        status = "ok"
        err_msg = ""
        res = None
        init_s = 0.0
        try:
            t0 = time.perf_counter()
            engine = make_engine(cand)
            torch.cuda.synchronize()
            init_s = time.perf_counter() - t0
            res = generate_with_optional_clone(
                engine,
                wl["prompt"],
                out_wav,
                max_new_frames=int(wl["max_new_frames"]),
                seed=DEFAULT_SEED,
                ref_audio_codes=ref_cache[wl_name],
                ref_text=wl["ref_text"],
            )
        except Exception as e:
            status = "failed"
            failures += 1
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

        rss1 = read_self_rss_mib()
        hwm_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        vram_free1 = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
        vm1 = read_vmstat()
        mem1 = read_meminfo()

        rec: dict = {
            "cycle": idx,
            "workload": wl_name,
            "status": status,
            "error": err_msg,
            "rss_before_mib": round(rss0, 1),
            "rss_after_mib": round(rss1, 1),
            "rss_hwm_mib": round(hwm_mib, 1),
            "vram_free_before_mib": round(vram_free0, 1),
            "vram_free_after_mib": round(vram_free1, 1),
            "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
            "mem_avail_after_mib": round(mem1["MemAvailable"], 1),
            "init_s": round(init_s, 4),
        }
        if res is not None:
            n_fr = int(res["generated_frames"])
            ar_s = float(res["ar_s"])
            ast = analyze_audio(res["audio"], int(res["sample_rate"]))
            rec.update(
                {
                    "prefill_s": round(float(res["prefill_s"]), 4),
                    "ar_s": round(ar_s, 4),
                    "dac_s": round(float(res["dac_s"]), 4),
                    "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
                    "per_frame_ms": round(ar_s * 1000.0 / max(1, n_fr), 2),
                    "frames": n_fr,
                    "natural_eos": bool(res["natural_eos"]),
                    "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 1),
                    "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 1),
                    "wav_sha256": sha256_file(out_wav),
                    "audio_finite": ast["finite"],
                    "audio_non_silent": ast["non_silent"],
                    "duration_s": round(float(ast["duration_s"]), 3),
                }
            )
        cycles.append(rec)
        print(
            f"[{cand} C{idx}/8 | {wl_name:8s}] status={status} e2e={rec.get('e2e_s','-')}s ({rec.get('per_frame_ms','-')}ms/fr) "
            f"rss={rss1:.0f}MiB (hwm={hwm_mib:.0f}) vram_free={vram_free1:.0f}MiB pswp={rec['pswpout_delta']} sha={str(rec.get('wav_sha256',''))[:10]}",
            flush=True,
        )

    # Check round 1 vs round 2 deterministic parity per workload
    parity_ok = True
    for i in range(4):
        c1, c2 = cycles[i], cycles[i + 4]
        if c1["status"] == "ok" and c2["status"] == "ok":
            if c1["wav_sha256"] != c2["wav_sha256"]:
                parity_ok = False

    summary = {
        "cand": cand,
        "total_cycles": len(cycles),
        "failures": failures,
        "rss_start_mib": cycles[0]["rss_before_mib"],
        "rss_end_mib": cycles[-1]["rss_after_mib"],
        "rss_drift_mib": round(cycles[-1]["rss_after_mib"] - cycles[0]["rss_before_mib"], 1),
        "vram_free_start_mib": cycles[0]["vram_free_before_mib"],
        "vram_free_end_mib": cycles[-1]["vram_free_after_mib"],
        "vram_leak_mib": round(cycles[0]["vram_free_before_mib"] - cycles[-1]["vram_free_after_mib"], 1),
        "round1_vs_round2_deterministic_parity": parity_ok,
        "total_pswpout": sum(c["pswpout_delta"] for c in cycles),
        "cycles": cycles,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[{cand}] SUMMARY: failures={failures}/8 rss_drift={summary['rss_drift_mib']:+.1f}MiB vram_leak={summary['vram_leak_mib']:+.1f}MiB parity={parity_ok}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--cand", default="e6_safe_800")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    if args.worker:
        run_worker(args.cand, Path(args.out_json), Path(args.out_dir))
        return

    out_dir = _THIS_DIR / "e7b_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for cand in ("e6_safe_800", "e6_fast_360"):
        oj = out_dir / f"{cand}_cycles.json"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--cand", cand, "--out-json", str(oj), "--out-dir", str(out_dir)],
            cwd=str(REPO_ROOT),
            check=True,
        )
        all_res[cand] = json.loads(oj.read_text())
    (_THIS_DIR / "e7b_results.json").write_text(json.dumps(all_res, indent=2))
    print("\n=== E7-B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
