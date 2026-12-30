"""Experiment 21A — S4_B (cache_cap=216) Production Promotion Validation Harness.

Runs the real production engine `PromotedDrama3Engine` directly from
`src/drama3_optimized_engine.py`:
  1. `gate` mode: Single fresh subprocess verifying post-promotion correctness,
     VRAM safety guard (>= 64 MiB below 3788.8 MiB), all 24 pinned slots,
     cache key/slot/tensor integrity, step_counter == 12011, and instrumented
     prefill_bb / AR component breakdown (kept strictly separate from clean runs).
  2. `clean` mode: Three fresh uninstrumented subprocesses calling unmodified
     `PromotedDrama3Engine(MODEL_DIR).generate(...)` with zero monkeypatching or
     audit flags, measuring E2E, Prefill total, AR, DAC+tail, VRAM, host RAM/swap,
     and full token/WAV parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import torch

PROMO_DIR = Path(__file__).resolve().parent
EXP21A_DIR = PROMO_DIR.parent
REPO_ROOT = EXP21A_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = PROMO_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS = 248046
HARD_VRAM_GUARD_MIB = 3788.8
S4A_BACKUP_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
REF_FRAMES_PT = EXP21A_DIR / "runs" / "gate_cap160_frames.pt"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Cached", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in wanted:
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(max(0.0, out["SwapTotal"] - out["SwapFree"]), 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgsteal_kswapd", "pgscan_kswapd"}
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


def probe_gpu_idle() -> dict[str, float]:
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
    assert len(apps) == 0, f"Competing GPU workload detected: {apps}"
    assert vram_used < 150.0 and gpu_u < 20.0, f"GPU busy before run: {q_gpu}"
    return {
        "gpu_util_pct": gpu_u,
        "mem_util_pct": mem_u,
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_tot,
        "temp_c": temp_c,
    }


def run_gate(out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    prod_sha = sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py")
    assert prod_sha != S4A_BACKUP_SHA256, "Production engine still equals S4_A hash!"
    gpu_pre = probe_gpu_idle()
    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()

    t0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=True, audit_invariants=True)
    init_s = time.perf_counter() - t0

    assert int(engine.vram_cache.cap) == 216, f"Expected cache_cap=216, got {engine.vram_cache.cap}"
    assert int(engine.io_workers) == 4
    assert int(engine.n_miss_slots) == 8
    initial_pinned_ids = [id(s) for s in engine.free_pinned]
    assert len(initial_pinned_ids) == 24 and len(set(initial_pinned_ids)) == 24

    pf_timings = {"prefill_bb_s": 0.0, "prefill_tower_s": 0.0, "prefill_io_wait_s": 0.0}
    orig_fb = engine.forward_backbone
    orig_pt = engine.prefill_tower

    @torch.no_grad()
    def _timed_fb(frames, positions, state, pos_int=None):
        if frames.shape[0] > 1:
            t_b0 = time.perf_counter()
            out = orig_fb(frames, positions, state, pos_int=pos_int)
            torch.cuda.synchronize(engine.device)
            pf_timings["prefill_bb_s"] = round(time.perf_counter() - t_b0, 4)
            pf_timings["prefill_io_wait_s"] = round(float(engine.expert_io_wait_s), 4)
            return out
        return orig_fb(frames, positions, state, pos_int=pos_int)

    @torch.no_grad()
    def _timed_pt(h, pos, inf, nf, st):
        t_t0 = time.perf_counter()
        out = orig_pt(h, pos, inf, nf, st)
        pf_timings["prefill_tower_s"] = round(time.perf_counter() - t_t0, 4)
        return out

    engine.forward_backbone = _timed_fb  # type: ignore[method-assign]
    engine.prefill_tower = _timed_pt  # type: ignore[method-assign]

    cache_check = {}
    pinned_check = {}
    orig_release = engine.vram_cache.release
    orig_close = engine.close

    def _check_before_release():
        lfu = engine.vram_cache.lfu_map
        valid_keys = all(isinstance(k, tuple) and len(k) == 2 and 0 <= k[0] < 40 and 0 <= k[1] < 256 for k in lfu)
        sids = list(lfu.values())
        unique_valid_sids = len(set(sids)) == len(sids) and all(0 <= sid < 216 for sid in sids)
        all_finite = True
        for sid in sids:
            vw = engine.vram_cache.views[sid]
            if not (torch.isfinite(vw.gs).all() and torch.isfinite(vw.us).all() and torch.isfinite(vw.ds).all()):
                all_finite = False
                break
        per_layer = Counter(lid for lid, _ in lfu.keys())
        cache_check.update({
            "cache_cap": int(engine.vram_cache.cap),
            "resident_count": len(lfu),
            "valid_keys": valid_keys,
            "unique_valid_sids": unique_valid_sids,
            "all_resident_scales_finite": all_finite,
            "shallow_l0_l7": sum(per_layer[l] for l in range(8)),
            "mid_l8_l23": sum(per_layer[l] for l in range(8, 24)),
            "deep_l24_l39": sum(per_layer[l] for l in range(24, 40)),
        })
        assert valid_keys and unique_valid_sids and all_finite, "Cache integrity failure!"
        return orig_release()

    def _check_before_close():
        cur_pinned_ids = [id(s) for s in engine.free_pinned]
        pinned_check.update({
            "pinned_restored_count": len(cur_pinned_ids),
            "pinned_exact_set_restored": sorted(cur_pinned_ids) == sorted(initial_pinned_ids),
            "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits),
        })
        assert pinned_check["pinned_exact_set_restored"], "Pinned slot leak detected!"
        assert pinned_check["pinned_slot_sync_waits"] == 0, "Unexpected pinned slot sync wait!"
        return orig_close()

    engine.vram_cache.release = _check_before_release  # type: ignore[method-assign]
    engine.close = _check_before_close  # type: ignore[method-assign]

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    mem1 = read_meminfo()
    vm1 = read_vmstat()
    vm_proc = read_vm_status_mib()

    wav_sha = sha256_file(out_wav)
    frames_t = res["frames"].cpu()
    torch.save(frames_t, frames_pt)
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)

    tokens_exact = bool(torch.equal(frames_t, ref_frames))
    peak_alloc = round(float(res["peak_ar_alloc_mib"]), 2)
    peak_res = round(float(res["peak_ar_reserved_mib"]), 2)
    headroom = round(HARD_VRAM_GUARD_MIB - peak_res, 2)

    assert tokens_exact and int(frames_t.numel()) == 319 and int(frames_t.shape[0]) == 29
    assert bool(res["natural_eos"]) and int(engine.eos_token_id) == EXPECTED_EOS
    assert wav_sha == EXPECTED_WAV_SHA256
    assert int(engine.vram_cache.step_counter) == 12011
    assert headroom >= 64.0, f"VRAM guard headroom {headroom} MiB < 64.0 MiB"

    ar_dma = [float(e0.elapsed_time(e1)) for e0, e1 in engine.copy_dma_events]
    payload = {
        "mode": "gate",
        "prod_sha256": prod_sha,
        "config": {"cache_cap": 216, "io_workers": 4, "pinned_pool_size": 24, "n_miss_slots": 8, "vram_guard_mib": HARD_VRAM_GUARD_MIB},
        "gpu_pre": gpu_pre,
        "parity": {
            "tokens_exact": tokens_exact,
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": bool(res["natural_eos"]),
            "eos_token_id": int(engine.eos_token_id),
            "wav_sha256": wav_sha,
            "wav_exact": wav_sha == EXPECTED_WAV_SHA256,
            "audio_finite": bool(np.isfinite(res["audio"]).all()),
        },
        "timings_instrumented": {
            "init_s": round(init_s, 4),
            **pf_timings,
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "ar_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            "ar_top_idx_sync_s": round(float(engine.top_idx_sync_s), 4),
            "ar_audio_decoder_s": round(float(engine.audio_decoder_s), 4),
            "ar_h2d_dma_sum_ms": round(sum(ar_dma), 3),
        },
        "ar_cache": {
            "step_counter": int(engine.vram_cache.step_counter),
            "hits": int(engine.vram_cache.hits),
            "misses": int(engine.vram_cache.misses),
            "hit_ratio_pct": round(100.0 * engine.vram_cache.hits / 9280.0, 2),
            "admissions": int(engine.vram_cache.admissions),
            "evictions": int(engine.vram_cache.evictions),
            "admission_rejections": int(engine.vram_cache.admission_rejections),
            "bytes_h2d_gb": round(engine.bytes_h2d / 1e9, 4),
            "bytes_ssd_logical_gb": round(engine.bytes_ssd_logical / 1e9, 4),
        },
        "cache_integrity": cache_check,
        "pinned_integrity": pinned_check,
        "memory": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
            **vm_proc,
            "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
            "mem_before": mem0,
            "mem_after": mem1,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")


def run_clean(run_idx: int, out_json: Path, out_wav: Path, frames_pt: Path) -> None:
    prod_sha = sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py")
    assert prod_sha != S4A_BACKUP_SHA256
    gpu_pre = probe_gpu_idle()
    apply_accepted_cpu_runtime()
    mem0 = read_meminfo()
    vm0 = read_vmstat()

    t0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    init_s = time.perf_counter() - t0
    assert int(engine.vram_cache.cap) == 216

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    mem1 = read_meminfo()
    vm1 = read_vmstat()
    vm_proc = read_vm_status_mib()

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
    assert headroom >= 64.0

    payload = {
        "mode": "clean",
        "run_idx": run_idx,
        "prod_sha256": prod_sha,
        "gpu_pre": gpu_pre,
        "parity": {
            "tokens_exact": tokens_exact,
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": bool(res["natural_eos"]),
            "wav_sha256": wav_sha,
            "wav_exact": wav_sha == EXPECTED_WAV_SHA256,
        },
        "timings_clean": {
            "init_s": round(init_s, 4),
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        },
        "memory": {
            "peak_ar_alloc_mib": peak_alloc,
            "peak_ar_reserved_mib": peak_res,
            "guard_headroom_mib": headroom,
            **vm_proc,
            "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
            "mem_before": mem0,
            "mem_after": mem1,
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
    parser.add_argument("--worker", choices=["gate", "clean"])
    parser.add_argument("--run_idx", type=int, default=0)
    parser.add_argument("--out_json", type=Path)
    parser.add_argument("--out_wav", type=Path)
    parser.add_argument("--frames_pt", type=Path)
    args = parser.parse_args()

    if args.worker == "gate":
        run_gate(args.out_json, args.out_wav, args.frames_pt)
        return
    if args.worker == "clean":
        run_clean(args.run_idx, args.out_json, args.out_wav, args.frames_pt)
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    gate_res = spawn([
        "--worker", "gate",
        "--out_json", str(RUNS_DIR / "s4b_gate.json"),
        "--out_wav", str(RUNS_DIR / "s4b_gate.wav"),
        "--frames_pt", str(RUNS_DIR / "s4b_gate_frames.pt"),
    ])

    clean_runs = []
    for i in (1, 2, 3):
        clean_runs.append(spawn([
            "--worker", "clean",
            "--run_idx", str(i),
            "--out_json", str(RUNS_DIR / f"s4b_clean_{i}.json"),
            "--out_wav", str(RUNS_DIR / f"s4b_clean_{i}.wav"),
            "--frames_pt", str(RUNS_DIR / f"s4b_clean_{i}_frames.pt"),
        ]))

    summary = {
        "prod_sha256": gate_res["prod_sha256"],
        "s4a_backup_sha256": S4A_BACKUP_SHA256,
        "n_clean_runs": len(clean_runs),
        "e2e_s_list": [r["timings_clean"]["e2e_s"] for r in clean_runs],
        "e2e_median_s": round(statistics.median(r["timings_clean"]["e2e_s"] for r in clean_runs), 4),
        "e2e_mean_s": round(statistics.mean(r["timings_clean"]["e2e_s"] for r in clean_runs), 4),
        "prefill_total_median_s": round(statistics.median(r["timings_clean"]["prefill_total_s"] for r in clean_runs), 4),
        "ar_median_s": round(statistics.median(r["timings_clean"]["ar_s"] for r in clean_runs), 4),
        "dac_plus_tail_median_s": round(statistics.median(r["timings_clean"]["dac_plus_tail_s"] for r in clean_runs), 4),
        "peak_ar_alloc_mib": max(r["memory"]["peak_ar_alloc_mib"] for r in clean_runs),
        "peak_ar_reserved_mib": max(r["memory"]["peak_ar_reserved_mib"] for r in clean_runs),
        "min_guard_headroom_mib": min(r["memory"]["guard_headroom_mib"] for r in clean_runs),
        "max_pswpout": max(r["memory"]["vmstat_deltas"]["pswpout"] for r in clean_runs),
        "max_vmswap_mib": max(r["memory"]["VmSwap_MiB"] for r in clean_runs),
    }
    out = {"gate": gate_res, "clean_runs": clean_runs, "clean_summary": summary}
    (PROMO_DIR / "s4b_promotion_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
