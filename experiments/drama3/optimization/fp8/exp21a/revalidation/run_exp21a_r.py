"""Experiment 21A-R — Controlled Host Memory Revalidation Harness.

Production `src/drama3_optimized_engine.py` remains byte-identical S4_A
throughout (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`).
Candidate `S4_B` (`cache_cap=216`) runs via the isolated `Exp21ACacheCapEngine`.

Phases:
  - Phase 1: Fresh host memory/swap stability check & codec.pth fincore snapshot.
  - Phase 2: 2 x ABBA balanced clean runs (`S4_A -> S4_B -> S4_B -> S4_A` x 2 = 4 pairs)
             in fresh subprocesses with zero instrumentation inside generate().
  - Phase 3: Separate DAC-boundary diagnostic pair (`S4_A` vs `S4_B`) splitting
             Prefill+AR vs `load_drama3_codec_exp9` vs vocode/tail with per-phase
             vmstat/meminfo/fincore telemetry (kept strictly separate from Phase 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

REVAL_DIR = Path(__file__).resolve().parent
EXP21A_DIR = REVAL_DIR.parent
REPO_ROOT = EXP21A_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
CODEC_PATH = MODEL_DIR / "codec.pth"
RUNS_DIR = REVAL_DIR / "runs"
REF_FRAMES_PT = EXP21A_DIR / "runs" / "gate_cap160_frames.pt"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
HARD_VRAM_GUARD_MIB = 3788.8

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.drama3_optimized_engine as prod_mod  # noqa: E402
from experiments.exp21a.exp21a_cache_cap_engine import Exp21ACacheCapEngine  # noqa: E402
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protected_hashes() -> None:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_S4A_SHA256
    assert sha256_file(REPO_ROOT / "src" / "inference.py") == EXPECTED_INF_SHA256
    assert sha256_file(REPO_ROOT / "src" / "dac_codec.py") == EXPECTED_DAC_SHA256


def read_meminfo() -> dict[str, float]:
    wanted = {
        "MemTotal", "MemFree", "MemAvailable", "Cached", "SwapCached",
        "SwapTotal", "SwapFree", "AnonPages", "Active(anon)", "Inactive(anon)",
        "Active(file)", "Inactive(file)",
    }
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgscan_kswapd", "pgsteal_direct", "pgscan_direct"}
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


def read_codec_fincore() -> dict:
    raw = subprocess.check_output(["fincore", "-b", "--json", str(CODEC_PATH)], text=True)
    entry = json.loads(raw)["fincore"][0]
    res_bytes = int(entry["res"])
    size_bytes = int(entry["size"])
    return {
        "res_mib": round(res_bytes / (1024.0 ** 2), 2),
        "size_mib": round(size_bytes / (1024.0 ** 2), 2),
        "pages": int(entry["pages"]),
        "res_pct": round(100.0 * res_bytes / size_bytes, 2) if size_bytes > 0 else 0.0,
    }


def probe_gpu_idle() -> dict:
    q_gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gpu_u, mem_u, vram_used, vram_tot, temp_c = [float(x.strip()) for x in q_gpu.split(",")]
    q_apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps = [line.strip() for line in q_apps.splitlines() if line.strip()]
    assert len(apps) == 0, f"Competing GPU compute app detected: {apps}"
    return {
        "gpu_util_pct": gpu_u,
        "mem_util_pct": mem_u,
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_tot,
        "temp_c": temp_c,
    }


def run_phase1_stability_check() -> dict:
    verify_protected_hashes()
    m0, v0 = read_meminfo(), read_vmstat()
    time.sleep(5.0)
    m1, v1 = read_meminfo(), read_vmstat()
    vm_delta = {k: v1[k] - v0[k] for k in v0}
    gpu = probe_gpu_idle()
    fincore = read_codec_fincore()
    ps_top = subprocess.check_output(["ps", "-eo", "pid,rss,pmem,pcpu,comm", "--sort=-rss"], text=True).splitlines()[:16]
    stable = (vm_delta["pswpout"] == 0 and m1["MemAvailable"] >= 10000.0 and gpu["vram_used_mib"] < 150.0)
    return {
        "prod_s4a_sha256": EXPECTED_S4A_SHA256,
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "power": {
            "ac_online": Path("/sys/class/power_supply/AC0/online").read_text().strip() if Path("/sys/class/power_supply/AC0/online").exists() else "unknown",
            "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
            "epp": Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference").read_text().strip(),
        },
        "gpu": gpu,
        "mem_t0": m0,
        "mem_t1": m1,
        "stability_5s_vmstat_delta": vm_delta,
        "codec_fincore": fincore,
        "top_rss": ps_top,
        "stable_idle": stable,
    }


def worker_clean(variant: str, run_tag: str, out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    verify_protected_hashes()
    gpu_pre = probe_gpu_idle()
    fincore_pre = read_codec_fincore()
    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    load_pre = Path("/proc/loadavg").read_text().strip()

    apply_accepted_cpu_runtime()
    t_init0 = time.perf_counter()
    if variant == "S4_A":
        engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
        cap = 160
    elif variant == "S4_B":
        engine = Exp21ACacheCapEngine(MODEL_DIR, cache_cap=216, audit_events=False, audit_invariants=False)
        cap = 216
    else:
        raise ValueError(variant)
    init_s = time.perf_counter() - t_init0

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)

    mem_post = read_meminfo()
    vm_post = read_vmstat()
    vm_proc = read_vm_status_mib()
    fincore_post = read_codec_fincore()
    load_post = Path("/proc/loadavg").read_text().strip()

    wav_sha = sha256_file(out_wav)
    frames_t = res["frames"].cpu()
    torch.save(frames_t, frames_pt)
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    tokens_exact = bool(torch.equal(frames_t, ref_frames))
    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)

    assert tokens_exact and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and wav_sha == EXPECTED_WAV_SHA256
    assert headroom >= 64.0, f"Guard headroom {headroom} < 64.0 MiB"

    payload = {
        "mode": "clean_abba",
        "tag": run_tag,
        "variant": variant,
        "cache_cap": cap,
        "gpu_pre": gpu_pre,
        "load_pre": load_pre,
        "load_post": load_post,
        "parity": {
            "tokens_exact": tokens_exact,
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": bool(res["natural_eos"]),
            "wav_sha256": wav_sha,
            "wav_exact": wav_sha == EXPECTED_WAV_SHA256,
        },
        "timings": {
            "init_s": round(init_s, 4),
            "prefill_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        },
        "memory": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
            **vm_proc,
            "vmstat_deltas": {k: vm_post[k] - vm_pre[k] for k in vm_pre},
            "mem_before": mem_pre,
            "mem_after": mem_post,
            "swap_used_delta_mib": round(mem_post["SwapUsed"] - mem_pre["SwapUsed"], 2),
            "fincore_before": fincore_pre,
            "fincore_after": fincore_post,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def worker_dac_diag(variant: str, run_tag: str, out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    """Separate Phase 3 diagnostic isolating Prefill+AR vs codec load vs vocode."""
    verify_protected_hashes()
    apply_accepted_cpu_runtime()
    mem0, vm0, fin0 = read_meminfo(), read_vmstat(), read_codec_fincore()

    if variant == "S4_A":
        engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
        cap = 160
    else:
        engine = Exp21ACacheCapEngine(MODEL_DIR, cache_cap=216, audit_events=False, audit_invariants=False)
        cap = 216

    dac_phases = {}
    orig_loader = prod_mod.load_drama3_codec_exp9

    def _wrapped_loader(path, device="cuda:0", return_timings=True):
        dac_phases["pre_dac_mem"] = read_meminfo()
        dac_phases["pre_dac_vm"] = read_vmstat()
        dac_phases["pre_dac_fin"] = read_codec_fincore()
        t_ld0 = time.perf_counter()
        out = orig_loader(path, device=device, return_timings=return_timings)
        dac_phases["codec_load_wall_s"] = round(time.perf_counter() - t_ld0, 4)
        if return_timings and isinstance(out, tuple) and len(out) == 4:
            dac_phases["codec_loader_internal"] = {
                "meta_1": out[1],
                "read_or_load_s": out[2],
                "extra": out[3],
            }
        dac_phases["post_load_mem"] = read_meminfo()
        dac_phases["post_load_vm"] = read_vmstat()
        dac_phases["post_load_fin"] = read_codec_fincore()
        return out

    prod_mod.load_drama3_codec_exp9 = _wrapped_loader
    try:
        res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    finally:
        prod_mod.load_drama3_codec_exp9 = orig_loader

    mem1, vm1, vm_proc, fin1 = read_meminfo(), read_vmstat(), read_vm_status_mib(), read_codec_fincore()
    torch.save(res["frames"].cpu(), frames_pt)
    wav_sha = sha256_file(out_wav)
    assert wav_sha == EXPECTED_WAV_SHA256

    v_pre_dac = dac_phases["pre_dac_vm"]
    v_post_ld = dac_phases["post_load_vm"]
    payload = {
        "mode": "phase3_dac_diag",
        "tag": run_tag,
        "variant": variant,
        "cache_cap": cap,
        "timings": {
            "prefill_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "codec_load_wall_s": dac_phases["codec_load_wall_s"],
            "vocode_and_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]) - dac_phases["codec_load_wall_s"], 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "codec_loader_internal": dac_phases.get("codec_loader_internal", {}),
        },
        "vm_deltas": {
            "total_run": {k: vm1[k] - vm0[k] for k in vm0},
            "during_prefill_ar_teardown": {k: v_pre_dac[k] - vm0[k] for k in vm0},
            "during_codec_load": {k: v_post_ld[k] - v_pre_dac[k] for k in vm0},
            "during_vocode_and_tail": {k: vm1[k] - v_post_ld[k] for k in vm0},
        },
        "mem_phases": {
            "start": mem0,
            "pre_dac": dac_phases["pre_dac_mem"],
            "post_load": dac_phases["post_load_mem"],
            "end": mem1,
            **vm_proc,
        },
        "fincore_phases": {
            "start": fin0,
            "pre_dac": dac_phases["pre_dac_fin"],
            "post_load": dac_phases["post_load_fin"],
            "end": fin1,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def spawn(args_list: list[str]) -> dict:
    subprocess.run([sys.executable, __file__, *args_list], cwd=str(REPO_ROOT), check=True)
    idx = args_list.index("--out_json") + 1
    return json.loads(Path(args_list[idx]).read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["clean", "dac_diag"])
    parser.add_argument("--variant", choices=["S4_A", "S4_B"])
    parser.add_argument("--tag", default="")
    parser.add_argument("--out_json", type=Path)
    parser.add_argument("--out_wav", type=Path)
    parser.add_argument("--frames_pt", type=Path)
    parser.add_argument("--reuse_phase2", action="store_true")
    args = parser.parse_args()

    if args.worker == "clean":
        worker_clean(args.variant, args.tag, args.out_json, args.out_wav, args.frames_pt)
        return
    if args.worker == "dac_diag":
        worker_dac_diag(args.variant, args.tag, args.out_json, args.out_wav, args.frames_pt)
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # Exact balanced ABBA order repeated twice = 4 balanced pairs (8 clean runs)
    schedule = [
        ("b1_r1_s4a", "S4_A"),
        ("b1_r2_s4b", "S4_B"),
        ("b1_r3_s4b", "S4_B"),
        ("b1_r4_s4a", "S4_A"),
        ("b2_r5_s4a", "S4_A"),
        ("b2_r6_s4b", "S4_B"),
        ("b2_r7_s4b", "S4_B"),
        ("b2_r8_s4a", "S4_A"),
    ]
    if args.reuse_phase2:
        phase1 = json.loads((REVAL_DIR / "phase1_stability_pre_abba.json").read_text())
        clean_runs = [json.loads((RUNS_DIR / f"{tag}.json").read_text()) for tag, _ in schedule]
    else:
        phase1 = run_phase1_stability_check()
        (REVAL_DIR / "phase1_stability_pre_abba.json").write_text(json.dumps(phase1, indent=2) + "\n")
        if not phase1["stable_idle"]:
            raise RuntimeError(f"Host not stable idle before ABBA: {phase1['stability_5s_vmstat_delta']}")
        clean_runs = []
        for tag, var in schedule:
            r = spawn([
                "--worker", "clean",
                "--variant", var,
                "--tag", tag,
                "--out_json", str(RUNS_DIR / f"{tag}.json"),
                "--out_wav", str(RUNS_DIR / f"{tag}.wav"),
                "--frames_pt", str(RUNS_DIR / f"{tag}_frames.pt"),
            ])
            clean_runs.append(r)

    pairs = []
    for pidx, (i_a, i_b) in enumerate([(0, 1), (3, 2), (4, 5), (7, 6)], start=1):
        ra, rb = clean_runs[i_a], clean_runs[i_b]
        ta, tb = ra["timings"], rb["timings"]
        pairs.append({
            "pair": pidx,
            "s4a_tag": ra["tag"],
            "s4b_tag": rb["tag"],
            "s4a_e2e_s": ta["e2e_s"],
            "s4b_e2e_s": tb["e2e_s"],
            "e2e_gain_s": round(ta["e2e_s"] - tb["e2e_s"], 4),
            "s4a_prefill_s": ta["prefill_s"],
            "s4b_prefill_s": tb["prefill_s"],
            "prefill_gain_s": round(ta["prefill_s"] - tb["prefill_s"], 4),
            "s4a_ar_s": ta["ar_s"],
            "s4b_ar_s": tb["ar_s"],
            "ar_gain_s": round(ta["ar_s"] - tb["ar_s"], 4),
            "s4a_dac_s": ta["dac_plus_tail_s"],
            "s4b_dac_s": tb["dac_plus_tail_s"],
            "dac_gain_s": round(ta["dac_plus_tail_s"] - tb["dac_plus_tail_s"], 4),
            "s4a_pswpout": ra["memory"]["vmstat_deltas"]["pswpout"],
            "s4b_pswpout": rb["memory"]["vmstat_deltas"]["pswpout"],
            "s4a_vmswap_mib": ra["memory"]["VmSwap_MiB"],
            "s4b_vmswap_mib": rb["memory"]["VmSwap_MiB"],
        })

    s4a_runs = [r for r in clean_runs if r["variant"] == "S4_A"]
    s4b_runs = [r for r in clean_runs if r["variant"] == "S4_B"]
    summary = {
        "n_pairs": len(pairs),
        "s4a_e2e_median_s": round(statistics.median(r["timings"]["e2e_s"] for r in s4a_runs), 4),
        "s4b_e2e_median_s": round(statistics.median(r["timings"]["e2e_s"] for r in s4b_runs), 4),
        "paired_e2e_gain_median_s": round(statistics.median(p["e2e_gain_s"] for p in pairs), 4),
        "paired_e2e_gain_mean_s": round(statistics.mean(p["e2e_gain_s"] for p in pairs), 4),
        "s4a_prefill_median_s": round(statistics.median(r["timings"]["prefill_s"] for r in s4a_runs), 4),
        "s4b_prefill_median_s": round(statistics.median(r["timings"]["prefill_s"] for r in s4b_runs), 4),
        "s4a_ar_median_s": round(statistics.median(r["timings"]["ar_s"] for r in s4a_runs), 4),
        "s4b_ar_median_s": round(statistics.median(r["timings"]["ar_s"] for r in s4b_runs), 4),
        "paired_ar_gain_median_s": round(statistics.median(p["ar_gain_s"] for p in pairs), 4),
        "s4a_dac_median_s": round(statistics.median(r["timings"]["dac_plus_tail_s"] for r in s4a_runs), 4),
        "s4b_dac_median_s": round(statistics.median(r["timings"]["dac_plus_tail_s"] for r in s4b_runs), 4),
        "s4a_max_pswpout": max(r["memory"]["vmstat_deltas"]["pswpout"] for r in s4a_runs),
        "s4b_max_pswpout": max(r["memory"]["vmstat_deltas"]["pswpout"] for r in s4b_runs),
        "s4a_max_vmswap_mib": max(r["memory"]["VmSwap_MiB"] for r in s4a_runs),
        "s4b_max_vmswap_mib": max(r["memory"]["VmSwap_MiB"] for r in s4b_runs),
    }

    # Phase 3 separate DAC isolation diagnostic pair
    dac_diag = [
        spawn([
            "--worker", "dac_diag",
            "--variant", "S4_A",
            "--tag", "p3_dac_s4a",
            "--out_json", str(RUNS_DIR / "p3_dac_s4a.json"),
            "--out_wav", str(RUNS_DIR / "p3_dac_s4a.wav"),
            "--frames_pt", str(RUNS_DIR / "p3_dac_s4a_frames.pt"),
        ]),
        spawn([
            "--worker", "dac_diag",
            "--variant", "S4_B",
            "--tag", "p3_dac_s4b",
            "--out_json", str(RUNS_DIR / "p3_dac_s4b.json"),
            "--out_wav", str(RUNS_DIR / "p3_dac_s4b.wav"),
            "--frames_pt", str(RUNS_DIR / "p3_dac_s4b_frames.pt"),
        ]),
    ]

    full_results = {
        "phase1": phase1,
        "phase2_clean_runs": clean_runs,
        "phase2_pairs": pairs,
        "phase2_summary": summary,
        "phase3_dac_diag": dac_diag,
    }
    (REVAL_DIR / "exp21a_r_results.json").write_text(json.dumps(full_results, indent=2) + "\n")
    verify_protected_hashes()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
