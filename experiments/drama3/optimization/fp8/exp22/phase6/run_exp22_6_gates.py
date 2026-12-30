"""Experiment 22.6 Phases 3 & 4 — Post-Promotion Correctness & Clean E2E Performance Gates.

Directly instantiates production `PromotedDrama3Engine` from
`src.drama3_optimized_engine` (`Comb17` promoted, `cache_cap=160`) with
`audit_d2d=False`, `audit_events=False`, `audit_invariants=False`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PHASE6_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE6_DIR.parent
REPO_ROOT = PHASE6_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
CODEC_PATH = MODEL_DIR / "codec.pth"
RAW_DIR = PHASE6_DIR / "raw_runs"
LOGS_DIR = PHASE6_DIR / "logs"

EXPECTED_PROMOTED_SHA256 = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
HARD_VRAM_GUARD_MIB = 3788.8
EXPERT_BYTES = 3_146_496

WORKLOADS = {
    "ref_hello29": {
        "prompt": "Hello world!",
        "prompt_rows": 24,
        "seed": 42,
        "max_new_frames": 200,
        "temperature": 0.85,
        "top_k": 0,
        "top_p": 0.9,
        "expected_tokens": 319,
        "expected_frames": 29,
        "expected_natural_eos": True,
        "expected_wav_sha256": "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092",
        "expected_ar_hits": 2371,
        "frames_pt": REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt",
        "exp22_5_s4a_med_e2e_s": 31.2904,
        "exp22_5_s4a_med_ar_s": 16.6395,
        "exp22_5_comb17_med_e2e_s": 30.4682,
        "exp22_5_paired_med_gain_s": 0.7514,
    },
    "short_prompt": {
        "prompt": "Good morning, system test ready.",
        "prompt_rows": 28,
        "seed": 42,
        "max_new_frames": 200,
        "temperature": 0.85,
        "top_k": 0,
        "top_p": 0.9,
        "expected_tokens": 649,
        "expected_frames": 59,
        "expected_natural_eos": True,
        "expected_wav_sha256": "9f62884ba5324151dee3b57a1db3b45fec17648a1fc3b5a6525b78924e1997c2",
        "expected_ar_hits": 3787,
        "frames_pt": EXP22_DIR / "phase5" / "references" / "short_prompt_s4a_frames.pt",
        "exp22_5_s4a_med_e2e_s": 59.8588,
        "exp22_5_s4a_med_ar_s": 44.2908,
        "exp22_5_comb17_med_e2e_s": 58.4552,
        "exp22_5_paired_med_gain_s": 1.4842,
    },
    "long90": {
        "prompt": (
            "Hello! Today we are profiling Fish Audio Drama 3 streaming across forty "
            "mixture of experts layers on a four gigabyte graphics card, measuring expert "
            "reuse and NVMe page cache behavior across a long speech clip."
        ),
        "prompt_rows": 62,
        "seed": 42,
        "max_new_frames": 90,
        "temperature": 0.85,
        "top_k": 0,
        "top_p": 0.9,
        "expected_tokens": 990,
        "expected_frames": 90,
        "expected_natural_eos": False,
        "expected_wav_sha256": "e47a0df3e341facf9013e70838b7aa9eb2308ce2ceb222bd00269539e842036c",
        "expected_ar_hits": 6530,
        "frames_pt": EXP22_DIR / "phase5" / "references" / "long90_s4a_frames.pt",
        "exp22_5_s4a_med_e2e_s": 83.0910,
        "exp22_5_s4a_med_ar_s": 63.6382,
        "exp22_5_comb17_med_e2e_s": 81.1518,
        "exp22_5_paired_med_gain_s": 1.9306,
    },
}

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_promoted_hashes() -> dict[str, str]:
    hashes = {
        "src_drama3_optimized_engine.py": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
    }
    assert hashes["src_drama3_optimized_engine.py"] == EXPECTED_PROMOTED_SHA256, hashes
    assert hashes["src_inference.py"] == EXPECTED_INF_SHA256, hashes
    assert hashes["src_dac_codec.py"] == EXPECTED_DAC_SHA256, hashes
    return hashes


def check_no_other_inference() -> None:
    raw = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True)
    ppid_map: dict[int, int] = {}
    rows: list[tuple[int, str]] = []
    for line in raw.splitlines()[1:]:
        line_s = line.strip()
        if not line_s:
            continue
        parts = line_s.split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        ppid_map[pid] = ppid
        rows.append((pid, cmd))
    # Ignore this worker and its direct ancestor chain (orchestrator + invoking bash -c)
    ignore: set[int] = set()
    cur = os.getpid()
    while cur and cur not in ignore:
        ignore.add(cur)
        cur = ppid_map.get(cur, 0)
    markers = ("drama3_optimized_engine", "run_exp22_", "test_exp22_", "run_exp21a_r.py", "src/inference.py")
    conflicts = []
    for pid, cmd in rows:
        if pid in ignore or cmd.startswith("tee "):
            continue
        if any(m in cmd for m in markers):
            conflicts.append(f"{pid} {cmd}")
    assert not conflicts, f"Concurrent inference process active: {conflicts}"


def read_meminfo() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "SwapCached", "SwapTotal", "SwapFree"}
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgsteal_direct"}
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in wanted:
            out[k] = int(v.strip())
    return out


def read_vm_status_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "VmSwap"):
            out[k + "_MiB"] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    return out


def read_cpu_and_power() -> dict:
    freqs_khz = []
    for p in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq")):
        try:
            freqs_khz.append(int(p.read_text().strip()))
        except OSError:
            pass
    ac_online = "unknown"
    for cand in (Path("/sys/class/power_supply/ACAD/online"), Path("/sys/class/power_supply/AC0/online")):
        if cand.exists():
            ac_online = cand.read_text().strip()
            break
    gov_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    epp_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    return {
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "cpu_freq_mhz_mean": round(statistics.mean(freqs_khz) / 1000.0, 1) if freqs_khz else None,
        "governor": gov_p.read_text().strip() if gov_p.exists() else "unknown",
        "epp": epp_p.read_text().strip() if epp_p.exists() else "unknown",
        "ac_online": ac_online,
    }


def read_codec_fincore() -> dict:
    raw = subprocess.check_output(["fincore", "-b", "--json", str(CODEC_PATH)], text=True)
    entry = json.loads(raw)["fincore"][0]
    res_b = int(entry["res"])
    size_b = int(entry["size"])
    return {
        "res_mib": round(res_b / (1024.0 ** 2), 2),
        "size_mib": round(size_b / (1024.0 ** 2), 2),
        "res_pct": round(100.0 * res_b / size_b, 2) if size_b > 0 else 0.0,
    }


def probe_gpu() -> dict:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [x.strip() for x in raw.split(",")]
    return {
        "util_gpu_pct": float(parts[0]),
        "util_mem_pct": float(parts[1]),
        "vram_used_mib": float(parts[2]),
        "vram_total_mib": float(parts[3]),
        "temp_c": float(parts[4]),
        "power_w": float(parts[5]),
        "sm_clock_mhz": float(parts[6]),
    }


def run_single_worker(workload_id: str, run_tag: str, mode: str, out_json: Path) -> None:
    verify_promoted_hashes()
    check_no_other_inference()
    cfg = WORKLOADS[workload_id]
    ref_frames = torch.load(cfg["frames_pt"], map_location="cpu", weights_only=True)

    gpu_pre = probe_gpu()
    cpu_pre = read_cpu_and_power()
    mem_pre = read_meminfo()
    vm_pre = read_vmstat()
    fincore_pre = read_codec_fincore()

    apply_accepted_cpu_runtime()
    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t_init0

    vc = engine.vram_cache
    assert vc.policy == "hybrid_comb17" and vc.cap == 160
    n_prompt_rows = int(engine.build_prompt_rows(cfg["prompt"]).shape[0])
    assert n_prompt_rows == cfg["prompt_rows"], f"{n_prompt_rows} != {cfg['prompt_rows']}"

    snap = {"pf": None, "ar": None, "res_after_close": -1}
    orig_reset = engine.reset_stats
    orig_close = engine.close

    def _on_reset() -> None:
        if vc.step_counter > 0 and snap["pf"] is None:
            snap["pf"] = {
                "hits": int(vc.hits),
                "misses": int(vc.misses),
                "admissions": int(vc.admissions),
                "evictions": int(vc.evictions),
                "rejections": int(vc.admission_rejections),
                "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
                "bytes_h2d": int(engine.bytes_h2d),
                "h2d_calls": int(engine.h2d_calls),
            }
        orig_reset()

    def _on_close() -> None:
        if snap["ar"] is None:
            snap["ar"] = {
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
        snap["res_after_close"] = int(vc.resident_count())

    engine.reset_stats = _on_reset  # type: ignore[method-assign]
    engine.close = _on_close  # type: ignore[method-assign]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wav = RAW_DIR / f"{run_tag}.wav"

    res = engine.generate(
        cfg["prompt"],
        out_wav=tmp_wav,
        max_new_frames=cfg["max_new_frames"],
        temperature=cfg["temperature"],
        top_k=cfg["top_k"],
        top_p=cfg["top_p"],
        seed=cfg["seed"],
    )
    torch.cuda.synchronize(engine.device)
    post_alloc = round(torch.cuda.memory_allocated(engine.device) / (1024.0 ** 2), 3)
    post_res = round(torch.cuda.memory_reserved(engine.device) / (1024.0 ** 2), 3)

    wav_sha = sha256_file(tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    frames_t = res["frames"].cpu()
    tokens_exact = bool(torch.equal(frames_t, ref_frames))
    n_tokens = int(frames_t.numel())
    n_frames = int(frames_t.shape[0])
    natural_eos = bool(res["natural_eos"])
    audio_finite = bool(np.isfinite(res["audio"]).all())

    assert tokens_exact and n_tokens == cfg["expected_tokens"] and n_frames == cfg["expected_frames"]
    assert natural_eos == cfg["expected_natural_eos"]
    assert wav_sha == cfg["expected_wav_sha256"] and audio_finite
    assert snap["ar"]["hits"] == cfg["expected_ar_hits"]
    assert snap["res_after_close"] == 0

    vm_proc = read_vm_status_mib()
    if mode == "phase3_correctness":
        assert vm_proc.get("VmSwap_MiB", 0.0) == 0.0, f"VmSwap nonzero: {vm_proc}"

    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)
    assert headroom >= 64.0, f"VRAM guard headroom low: {headroom}"

    mem_post = read_meminfo()
    vm_post = read_vmstat()
    cpu_post = read_cpu_and_power()
    gpu_post = probe_gpu()
    fincore_post = read_codec_fincore()
    verify_promoted_hashes()

    vm_delta = {k: int(vm_post[k] - vm_pre[k]) for k in vm_pre}
    prefill_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])
    e2e_s = float(res["total_generate_e2e_s"])
    dac_plus_tail_s = e2e_s - prefill_s - ar_s

    payload = {
        "workload_id": workload_id,
        "mode": mode,
        "run_tag": run_tag,
        "policy": "hybrid_comb17",
        "cache_cap": 160,
        "prompt_rows": n_prompt_rows,
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_s": round(prefill_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(dac_plus_tail_s, 4),
            "e2e_s": round(e2e_s, 4),
            "pf_expert_io_wait_s": snap["pf"]["expert_io_wait_s"],
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
        },
        "cache_and_movement": {
            "pf": snap["pf"],
            "ar": snap["ar"],
            "pf_d2d_mib": round((snap["pf"]["admissions"] * EXPERT_BYTES) / (1024.0 ** 2), 2),
            "ar_d2d_mib": round((snap["ar"]["admissions"] * EXPERT_BYTES) / (1024.0 ** 2), 2),
            "ar_h2d_mib": round(snap["ar"]["bytes_h2d"] / (1024.0 ** 2), 2),
        },
        "correctness": {
            "tokens_exact": tokens_exact,
            "tokens": n_tokens,
            "frames": n_frames,
            "natural_eos": natural_eos,
            "wav_sha256": wav_sha,
            "wav_exact": wav_sha == cfg["expected_wav_sha256"],
            "audio_finite": audio_finite,
            "cache_resident_after_close": snap["res_after_close"],
            "post_cleanup_alloc_mib": post_alloc,
            "post_cleanup_reserved_mib": post_res,
        },
        "vram": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
        },
        "system_pre": {"gpu": gpu_pre, "cpu": cpu_pre, "mem": mem_pre, "codec_fincore": fincore_pre},
        "system_post": {
            "gpu": gpu_post,
            "cpu": cpu_post,
            "mem": mem_post,
            "codec_fincore": fincore_post,
            "proc_vm": vm_proc,
            "vmstat_deltas": vm_delta,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def spawn(workload_id: str, run_tag: str, mode: str) -> dict:
    out_json = RAW_DIR / f"{run_tag}.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--workload",
            workload_id,
            "--run-tag",
            run_tag,
            "--mode",
            mode,
            "--out-json",
            str(out_json),
        ],
        check=True,
    )
    return json.loads(out_json.read_text())


def run_phase3() -> None:
    hashes_pre = verify_promoted_hashes()
    out = {}
    for wid in ("ref_hello29", "short_prompt", "long90"):
        out[wid] = spawn(wid, f"phase3_{wid}", "phase3_correctness")
        time.sleep(1.5)
    hashes_post = verify_promoted_hashes()
    assert hashes_pre == hashes_post
    res = {"protected_hashes": hashes_post, "workloads": out}
    (PHASE6_DIR / "exp22_6_correctness_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({
        wid: {
            "tokens": r["correctness"]["tokens"],
            "frames": r["correctness"]["frames"],
            "natural_eos": r["correctness"]["natural_eos"],
            "wav_exact": r["correctness"]["wav_exact"],
            "tokens_exact": r["correctness"]["tokens_exact"],
            "ar_hits": r["cache_and_movement"]["ar"]["hits"],
            "resident_after_close": r["correctness"]["cache_resident_after_close"],
            "vram": r["vram"],
            "VmSwap_MiB": r["system_post"]["proc_vm"]["VmSwap_MiB"],
            "timings_s": r["timings_s"],
        }
        for wid, r in out.items()
    }, indent=2))


def run_phase4() -> None:
    hashes_pre = verify_promoted_hashes()
    runs_by_w: dict[str, list[dict]] = {}
    for wid in ("ref_hello29", "short_prompt", "long90"):
        wlist = []
        for idx in (1, 2, 3):
            rec = spawn(wid, f"phase4_{wid}_run{idx}", "phase4_clean_e2e")
            wlist.append(rec)
            time.sleep(2.0)
        runs_by_w[wid] = wlist

    hashes_post = verify_promoted_hashes()
    assert hashes_pre == hashes_post

    summaries = {}
    for wid, wlist in runs_by_w.items():
        cfg = WORKLOADS[wid]
        e2es = [r["timings_s"]["e2e_s"] for r in wlist]
        ars = [r["timings_s"]["ar_s"] for r in wlist]
        pfs = [r["timings_s"]["prefill_s"] for r in wlist]
        dacs = [r["timings_s"]["dac_plus_tail_s"] for r in wlist]
        med_e2e = round(statistics.median(e2es), 4)
        mean_e2e = round(statistics.mean(e2es), 4)
        med_ar = round(statistics.median(ars), 4)
        summaries[wid] = {
            "n_runs": len(wlist),
            "post_promotion_e2e_s": e2es,
            "post_promotion_med_e2e_s": med_e2e,
            "post_promotion_mean_e2e_s": mean_e2e,
            "post_promotion_std_e2e_s": round(statistics.stdev(e2es), 4),
            "post_promotion_med_ar_s": med_ar,
            "post_promotion_med_prefill_s": round(statistics.median(pfs), 4),
            "post_promotion_med_dac_tail_s": round(statistics.median(dacs), 4),
            "exp22_5_s4a_med_e2e_s": cfg["exp22_5_s4a_med_e2e_s"],
            "exp22_5_s4a_med_ar_s": cfg["exp22_5_s4a_med_ar_s"],
            "exp22_5_comb17_med_e2e_s": cfg["exp22_5_comb17_med_e2e_s"],
            "gain_vs_s4a_med_e2e_s": round(cfg["exp22_5_s4a_med_e2e_s"] - med_e2e, 4),
            "gain_vs_s4a_med_e2e_pct": round(100.0 * (cfg["exp22_5_s4a_med_e2e_s"] - med_e2e) / cfg["exp22_5_s4a_med_e2e_s"], 2),
            "gain_vs_s4a_med_ar_s": round(cfg["exp22_5_s4a_med_ar_s"] - med_ar, 4),
            "max_pswpout": max(r["system_post"]["vmstat_deltas"]["pswpout"] for r in wlist),
            "max_pgmajfault": max(r["system_post"]["vmstat_deltas"]["pgmajfault"] for r in wlist),
            "max_proc_vmswap_mib": max(r["system_post"]["proc_vm"]["VmSwap_MiB"] for r in wlist),
            "runs": wlist,
        }

    out = {"protected_hashes": hashes_post, "workloads": summaries}
    (PHASE6_DIR / "exp22_6_post_promotion_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        wid: {k: v for k, v in s.items() if k != "runs"}
        for wid, s in summaries.items()
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--workload", choices=list(WORKLOADS.keys()))
    ap.add_argument("--run-tag")
    ap.add_argument("--mode", default="phase3_correctness")
    ap.add_argument("--out-json")
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--phase4", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_single_worker(args.workload, args.run_tag, args.mode, Path(args.out_json))
    elif args.phase3:
        run_phase3()
    elif args.phase4:
        run_phase4()
    else:
        raise SystemExit("Pass --phase3 or --phase4")


if __name__ == "__main__":
    main()
