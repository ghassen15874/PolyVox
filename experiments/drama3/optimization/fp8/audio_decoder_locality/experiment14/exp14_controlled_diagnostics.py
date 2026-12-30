"""Experiment 14 — Phase 4: Safe Controlled Contention Diagnostics.

Strictly read-only diagnostic microbenchmarks (no modifications to production code,
accepted engines, governors, power limits, or model weights; no concurrent full
inference processes).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
EXP14_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment14"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
OUT_JSON_PATH = EXP14_DIR / "exp14_diagnostics_data.json"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EXP11_DIR))

from exp11_baseline_bench import StandaloneAudioDecoderRef
from experiments.optimization.async_io.direct_pread_async_engine import DirectSafetensorsReader, EXPERT_TOTAL_BYTES, ExpertPinnedSlot


def apply_candidate_a_runtime() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})


def read_cpu_freqs_mhz() -> list[float]:
    vals = []
    for c in range(4):
        p = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        if p.exists():
            vals.append(int(p.read_text().strip()) / 1000.0)
    return vals


def read_pkg_temp_c() -> float | None:
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        tp, tv = z / "type", z / "temp"
        if tp.exists() and tv.exists() and tp.read_text().strip() == "x86_pkg_temp":
            return int(tv.read_text().strip()) / 1000.0
    return None


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def run_ad_contention_suite() -> dict:
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    kv_pf: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        kv_pf,
    )

    def copy_kv(src: dict) -> dict:
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    # Quick parity check
    kv_par = copy_kv(kv_pf)
    mismatches = 0
    for st in steps:
        out = dec.decode_cpu_tower(
            st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_par
        )
        mismatches += int((out != st["expected_out_frame"]).sum().item())
    assert mismatches == 0, f"Unexpected AD parity mismatch: {mismatches}"

    kv_post0 = copy_kv(kv_pf)
    dec.decode_cpu_tower(
        steps[0]["hidden_state"], steps[0]["pos_int"], steps[0]["input_frame"], steps[0]["expected_out_frame"][:, 0], kv_post0
    )
    ar_steps = steps[1:13]  # 12 real frames per scenario cleanly

    # Warmup
    kv_w = copy_kv(kv_post0)
    for st in ar_steps[:4]:
        dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    def run_sampled_ad(name: str, gap_s: float = 0.0, gpu_load: bool = False, h2d_load: bool = False, ram_ro_load: bool = False) -> dict:
        stop_bg = threading.Event()
        samples: list[tuple[float, float, float | None]] = []

        # High-rate (12 ms) mid-frame freq/temp monitor pinned cleanly off core 0..3 via ctypes/affinity or lightweight thread
        def sampler_loop() -> None:
            try:
                # Keep monitor on core 7 (SMT sibling of core 3; cannot fail since online 0..7)
                os.sched_setaffinity(0, {7})  # Note: Linux sched_setaffinity(0) affects caller thread TID only
            except OSError:
                pass
            while not stop_bg.is_set():
                t = time.perf_counter()
                freqs = read_cpu_freqs_mhz()
                samples.append((t, float(np.mean(freqs)) if freqs else 0.0, read_pkg_temp_c()))
                stop_bg.wait(0.012)

        # Ensure affinity of main Python thread stays {0,1,2,3}! Notice Linux sched_setaffinity(0) modifies TID.
        # Verify right after launching background threads.
        bg_threads: list[threading.Thread] = []

        t_samp = threading.Thread(target=sampler_loop, daemon=True)
        t_samp.start()
        bg_threads.append(t_samp)

        gpu_stream = None
        h2d_stats = {"copies": 0}
        if gpu_load:
            a_gpu = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda:0")
            b_gpu = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda:0")
            gpu_stream = torch.cuda.Stream(device="cuda:0")

            def gpu_loop() -> None:
                try:
                    os.sched_setaffinity(0, {6})
                except OSError:
                    pass
                with torch.cuda.stream(gpu_stream):
                    while not stop_bg.is_set():
                        c = a_gpu @ b_gpu
                        gpu_stream.synchronize()
                        del c

            tg = threading.Thread(target=gpu_loop, daemon=True)
            tg.start()
            bg_threads.append(tg)
            time.sleep(0.3)

        if h2d_load:
            pin = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, pin_memory=True)
            pin.fill_(1)
            gbuf = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, device="cuda:0")
            cstream = torch.cuda.Stream(device="cuda:0")

            def h2d_loop() -> None:
                try:
                    os.sched_setaffinity(0, {6})
                except OSError:
                    pass
                with torch.cuda.stream(cstream):
                    while not stop_bg.is_set():
                        gbuf.copy_(pin, non_blocking=True)
                        cstream.synchronize()
                        h2d_stats["copies"] += 1

            th = threading.Thread(target=h2d_loop, daemon=True)
            th.start()
            bg_threads.append(th)
            time.sleep(0.15)

        if ram_ro_load:
            # Simulates concurrent DRAM bandwidth pressure (~1 chunk = 64 MiB continuous tensor ops on SMT core 6)
            rbuf = torch.ones((64 * 1024 * 1024 // 4,), dtype=torch.float32)

            def ram_loop() -> None:
                try:
                    os.sched_setaffinity(0, {6})
                except OSError:
                    pass
                while not stop_bg.is_set():
                    _ = float(rbuf.sum())

            tr = threading.Thread(target=ram_loop, daemon=True)
            tr.start()
            bg_threads.append(tr)
            time.sleep(0.1)

        # Verify main thread still strictly {0,1,2,3}
        assert set(os.sched_getaffinity(0)) == {0, 1, 2, 3}

        kv_r = copy_kv(kv_post0)
        frames = []
        for idx, st in enumerate(ar_steps):
            if gap_s > 0.0 and idx > 0:
                time.sleep(gap_s)
            t0 = time.perf_counter()
            _ = dec.decode_cpu_tower(
                st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_r
            )
            t1 = time.perf_counter()
            mid_freqs = [f for ts, f, _ in samples if t0 <= ts <= t1]
            mid_temps = [tp for ts, _, tp in samples if t0 <= ts <= t1 and tp is not None]
            frames.append(
                {
                    "idx": idx,
                    "ms": round((t1 - t0) * 1000.0, 2),
                    "mid_freq_mean_mhz": round(float(np.mean(mid_freqs)), 1) if mid_freqs else None,
                    "mid_freq_min_mhz": round(float(np.min(mid_freqs)), 1) if mid_freqs else None,
                    "mid_freq_max_mhz": round(float(np.max(mid_freqs)), 1) if mid_freqs else None,
                    "mid_temp_mean_c": round(float(np.mean(mid_temps)), 1) if mid_temps else None,
                }
            )

        stop_bg.set()
        for bt in bg_threads:
            bt.join(timeout=2.0)
        if gpu_load or h2d_load:
            torch.cuda.synchronize(0)
            torch.cuda.empty_cache()

        lat_list = [f["ms"] for f in frames]
        fast = [f for f in frames if f["ms"] < 75.0]
        slow = [f for f in frames if f["ms"] >= 80.0]
        return {
            "name": name,
            "frames": frames,
            "latency_ms": stats_summary(lat_list),
            "fast_lt75_count": len(fast),
            "slow_ge80_count": len(slow),
            "fast_mid_freq_mean_mhz": round(float(np.mean([f["mid_freq_mean_mhz"] for f in fast if f["mid_freq_mean_mhz"]])), 1) if fast else None,
            "slow_mid_freq_mean_mhz": round(float(np.mean([f["mid_freq_mean_mhz"] for f in slow if f["mid_freq_mean_mhz"]])), 1) if slow else None,
            "h2d_gbps_during_test": round((h2d_stats["copies"] * EXPERT_TOTAL_BYTES / max(0.1, sum(lat_list) / 1000.0 + gap_s * (len(ar_steps) - 1))) / 1e9, 3) if h2d_load else None,
        }

    # Cool pause cleanly between trials
    results = {}
    results["A_isolated_burst"] = run_sampled_ad("A_isolated_burst")
    time.sleep(2.0)
    results["B_isolated_700ms_gap"] = run_sampled_ad("B_isolated_700ms_gap", gap_s=0.70)
    time.sleep(2.0)
    results["C_with_concurrent_gpu_gemm"] = run_sampled_ad("C_with_concurrent_gpu_gemm", gpu_load=True)
    time.sleep(2.0)
    results["D1_with_concurrent_h2d_dma"] = run_sampled_ad("D1_with_concurrent_h2d_dma", h2d_load=True)
    time.sleep(2.0)
    results["D2_with_concurrent_ram_read"] = run_sampled_ad("D2_with_concurrent_ram_read", ram_ro_load=True)

    return results


def run_nvme_and_ooo_analysis() -> dict:
    # 1. Analyze frame_1 / frame_14 / frame_28 from exp14_timeline_data.json:
    # Check per-layer fut_waits_ms vs what an out-of-order completion (as_completed) could hide.
    tl_path = EXP14_DIR / "exp14_timeline_data.json"
    tl = json.loads(tl_path.read_text())
    cf = tl["layer_event_timelines"]["captured_frames"]
    pf = tl["unperturbed_e2e"]["per_frame_timeline"]

    miss_order_analysis = {}
    for fk in ["frame_1", "frame_14", "frame_28"]:
        fr = cf[fk]
        tot_fut0_wait = 0.0
        tot_futn_wait = 0.0
        layers_with_both_fast_and_slow = 0
        # Where fut0 took >2 ms AND a later fut_n in that layer took <=0.05 ms (Wait: in parallel pair w=2, fut1 finished behind fut0, so only layers where an OS cache hit finished while fut0 was slow count!)
        for l in fr["layers"]:
            fw = l["fut_waits_ms"]
            if fw:
                tot_fut0_wait += fw[0]
                tot_futn_wait += sum(fw[1:])
                if fw[0] > 2.0 and any(x < 0.05 for x in fw[1:]):
                    layers_with_both_fast_and_slow += 1
        miss_order_analysis[fk] = {
            "tot_fut0_wait_ms": round(tot_fut0_wait, 2),
            "tot_futn_wait_ms": round(tot_futn_wait, 2),
            "layers_with_slow_fut0_and_ready_later": layers_with_both_fast_and_slow,
        }

    # 2. Safe read-only preadv QD / io_workers sweep (1, 2, 4) over 120 unique real expert keys (~360 MiB)
    reader = DirectSafetensorsReader(MODEL_DIR)
    exp_keys = sorted(k[:-len(".gate_proj.weight")] for k in reader.tensor_locs if k.endswith(".gate_proj.weight"))
    # Select 80 experts spread cleanly (2 per layer across 40 layers = 240 MiB total)
    sample_eps = [exp_keys[i * 256 + (i % 7)] for i in range(40)] + [exp_keys[i * 256 + ((i + 13) % 20)] for i in range(40)]
    slots = [ExpertPinnedSlot() for _ in range(24)]

    # Use 3 disjoint slices of 80 real experts (2 per layer across 40 layers, ~240 MiB each) so Trial 0 tests cold NVMe cleanly per worker count and Trials 1-2 test warm OS page cache.
    qd_sweep = {}
    for w_idx, workers in enumerate((1, 2, 4)):
        base_a = 100 + w_idx * 4
        base_b = 180 + w_idx * 4
        sample_eps = [exp_keys[i * 256 + ((base_a + i) % 256)] for i in range(40)] + [
            exp_keys[i * 256 + ((base_b + i) % 256)] for i in range(40)
        ]
        ex = ThreadPoolExecutor(max_workers=workers)
        trials_ms = []
        for tr in range(3):
            t0 = time.perf_counter()
            futs = [ex.submit(reader.read_expert_into_slot, ep, slots[i % 24]) for i, ep in enumerate(sample_eps)]
            for f in futs:
                f.result()
            dt = (time.perf_counter() - t0) * 1000.0
            trials_ms.append(dt)
        ex.shutdown(wait=True)
        total_mib = (len(sample_eps) * EXPERT_TOTAL_BYTES) / (1024.0 ** 2)
        qd_sweep[f"workers_{workers}"] = {
            "sample_experts": len(sample_eps),
            "total_mib": round(total_mib, 2),
            "cold_trial0_ms": round(trials_ms[0], 2),
            "cold_trial0_gbps": round((len(sample_eps) * EXPERT_TOTAL_BYTES / (trials_ms[0] * 1e-3)) / 1e9, 3),
            "warm_trials_ms": [round(x, 2) for x in trials_ms[1:]],
            "warm_mean_gbps": round((len(sample_eps) * EXPERT_TOTAL_BYTES / (float(np.mean(trials_ms[1:])) * 1e-3)) / 1e9, 3),
        }
    reader.close()

    return {
        "miss_order_analysis": miss_order_analysis,
        "os_cache_hits_per_frame_summary": stats_summary([float(x["os_cache_hits_lt_0_5ms"]) for x in pf]),
        "nvme_read_mib_per_frame_summary": stats_summary([float(x["nvme_read_mib"]) for x in pf]),
        "isolated_preadv_worker_sweep": qd_sweep,
    }


def main() -> None:
    apply_candidate_a_runtime()
    ad_res = run_ad_contention_suite()
    io_res = run_nvme_and_ooo_analysis()
    out = {"ad_contention_suite": ad_res, "io_and_wait_analysis": io_res}
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "ad_summary": {
                    k: {
                        "mean_ms": round(v["latency_ms"]["mean"], 2),
                        "median_ms": round(v["latency_ms"]["median"], 2),
                        "min_ms": round(v["latency_ms"]["min"], 2),
                        "max_ms": round(v["latency_ms"]["max"], 2),
                        "fast_lt75": v["fast_lt75_count"],
                        "slow_ge80": v["slow_ge80_count"],
                        "fast_mid_mhz": v["fast_mid_freq_mean_mhz"],
                        "slow_mid_mhz": v["slow_mid_freq_mean_mhz"],
                        "h2d_gbps": v["h2d_gbps_during_test"],
                    }
                    for k, v in ad_res.items()
                },
                "io_summary": io_res,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
