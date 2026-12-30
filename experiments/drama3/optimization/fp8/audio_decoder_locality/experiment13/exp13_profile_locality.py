"""Experiment 13 — AudioDecoder RAM Locality & Memory-Bandwidth Investigation.

Strictly read-only feasibility & profiling script. Does not modify any production
files, accepted engines, checkpoints, weights, or earlier reports.
Enforces Candidate A runtime: num_threads=4, num_interop_threads=1, affinity={0,1,2,3},
default libgomp.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
EXP13_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment13"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
BW_SO_PATH = EXP13_DIR / "exp13_bw_probe.so"
OUT_JSON_PATH = EXP13_DIR / "experiment13_profile_data.json"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EXP11_DIR))

from src.inference import (
    CODEBOOK_TOP_K,
    apply_partial_rope_interleaved,
    rms_norm_zero_centered,
    sample_top_k_top_p,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo
from exp11_baseline_bench import (
    StandaloneAudioDecoderRef,
    diff_diskstats,
    read_diskstats,
    read_proc_status_ctxt,
)


def apply_candidate_a_runtime(cores: set[int] | None = None, num_threads: int = 4) -> None:
    target_cores = cores if cores is not None else {0, 1, 2, 3}
    os.sched_setaffinity(0, target_cores)
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)


def read_smaps_rollup() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        parts = v.strip().split()
        if parts and parts[0].isdigit():
            out[k.strip()] = int(parts[0])  # kB
    return out


def read_cpu_freqs_khz() -> list[int]:
    vals = []
    for c in range(4):
        p = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        if p.exists():
            vals.append(int(p.read_text().strip()))
    return vals


def read_pkg_temp_c() -> float | None:
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        tp = z / "type"
        tv = z / "temp"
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


def load_bw_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(BW_SO_PATH))
    lib.bench_avx512_readonly_contig.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bench_avx512_readonly_contig.restype = ctypes.c_double

    lib.bench_avx512_readonly_chunks.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bench_avx512_readonly_chunks.restype = ctypes.c_double

    lib.bench_avx512_copy_contig.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bench_avx512_copy_contig.restype = ctypes.c_double

    lib.bench_avx512_stream_copy_contig.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bench_avx512_stream_copy_contig.restype = ctypes.c_double
    return lib


def probe_thp_coverage_for_ptrs(ranges: list[tuple[int, int]]) -> dict[str, float | int]:
    """Scan /proc/self/smaps VMAs overlapping AudioDecoder ram_dense pointers."""
    vmas = []
    cur: dict[str, int] | None = None
    for line in Path("/proc/self/smaps").read_text().splitlines():
        if "-" in line.split(" ")[0] and ":" not in line.split(" ")[0]:
            if cur is not None:
                vmas.append(cur)
            addr_part = line.split(" ")[0]
            s_hex, e_hex = addr_part.split("-")
            cur = {"start": int(s_hex, 16), "end": int(e_hex, 16)}
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            parts = v.strip().split()
            if parts and parts[0].isdigit():
                cur[k.strip()] = int(parts[0])
    if cur is not None:
        vmas.append(cur)

    matched_vmas = []
    for v in vmas:
        vs, ve = v["start"], v["end"]
        for ps, pe in ranges:
            if ps < ve and pe > vs:
                matched_vmas.append(v)
                break

    total_rss_kb = sum(v.get("Rss", 0) for v in matched_vmas)
    total_anon_kb = sum(v.get("Anonymous", 0) for v in matched_vmas)
    total_thp_kb = sum(v.get("AnonHugePages", 0) for v in matched_vmas)
    total_swap_kb = sum(v.get("Swap", 0) for v in matched_vmas)
    return {
        "matched_vma_count": len(matched_vmas),
        "rss_mib": total_rss_kb / 1024.0,
        "anonymous_mib": total_anon_kb / 1024.0,
        "anon_hugepages_mib": total_thp_kb / 1024.0,
        "thp_pct_of_rss": (100.0 * total_thp_kb / total_rss_kb) if total_rss_kb > 0 else 0.0,
        "swap_mib": total_swap_kb / 1024.0,
    }


def run_bw_worker(threads: int, size_mib: int = 256, iters: int = 8) -> dict:
    cores = set(range(threads))
    apply_candidate_a_runtime(cores=cores, num_threads=threads)
    lib = load_bw_lib()
    nbytes = size_mib * 1024 * 1024
    # Allocate and prefault src & dst sequentially so THP/RAM backing matches real preadv tensors
    src = torch.empty(nbytes, dtype=torch.uint8)
    src.fill_(1)
    dst = torch.empty(nbytes // 2, dtype=torch.uint8)
    dst.zero_()

    # Warmup
    lib.bench_avx512_readonly_contig(src.data_ptr(), nbytes, threads, 2)
    ro_trials = []
    for _ in range(5):
        dt = lib.bench_avx512_readonly_contig(src.data_ptr(), nbytes, threads, iters)
        ro_trials.append((nbytes * iters / dt) / 1e9)

    res = {
        "threads": threads,
        "cores": sorted(cores),
        "size_mib": size_mib,
        "iters_per_trial": iters,
        "avx512_readonly_gbps": stats_summary(ro_trials),
        "freq_khz": read_cpu_freqs_khz(),
    }

    if threads == 4:
        # Also test 64 MiB and 128 MiB copies (RFO store, NT stream store, PyTorch copy_)
        for copy_mib in (64, 128):
            cbytes = copy_mib * 1024 * 1024
            c_src = torch.empty(cbytes, dtype=torch.uint8)
            c_src.fill_(3)
            c_dst = torch.empty(cbytes, dtype=torch.uint8)
            c_dst.zero_()
            assert c_src.data_ptr() % 64 == 0 and c_dst.data_ptr() % 64 == 0
            c_iters = 10

            c_dst.copy_(c_src)
            torch_copy_rw_gbps = []
            torch_copy_payload_gbps = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(c_iters):
                    c_dst.copy_(c_src)
                dt = time.perf_counter() - t0
                torch_copy_payload_gbps.append((cbytes * c_iters / dt) / 1e9)
                torch_copy_rw_gbps.append((2.0 * cbytes * c_iters / dt) / 1e9)

            lib.bench_avx512_copy_contig(c_dst.data_ptr(), c_src.data_ptr(), cbytes, 4, 2)
            rfo_rw_gbps = []
            for _ in range(5):
                dt = lib.bench_avx512_copy_contig(c_dst.data_ptr(), c_src.data_ptr(), cbytes, 4, c_iters)
                rfo_rw_gbps.append((2.0 * cbytes * c_iters / dt) / 1e9)

            lib.bench_avx512_stream_copy_contig(c_dst.data_ptr(), c_src.data_ptr(), cbytes, 4, 2)
            nt_rw_gbps = []
            for _ in range(5):
                dt = lib.bench_avx512_stream_copy_contig(c_dst.data_ptr(), c_src.data_ptr(), cbytes, 4, c_iters)
                nt_rw_gbps.append((2.0 * cbytes * c_iters / dt) / 1e9)

            res[f"copy_{copy_mib}mib"] = {
                "torch_copy_payload_gbps": stats_summary(torch_copy_payload_gbps),
                "torch_copy_2x_rw_gbps": stats_summary(torch_copy_rw_gbps),
                "avx512_rfo_copy_2x_rw_gbps": stats_summary(rfo_rw_gbps),
                "avx512_nt_stream_copy_2x_rw_gbps": stats_summary(nt_rw_gbps),
            }
    return res


def probe_env_and_pmu() -> dict:
    # Check PMU perf_event_open restriction transparently
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    attr = (ctypes.c_uint8 * 128)()
    ctypes.cast(attr, ctypes.POINTER(ctypes.c_uint32))[0] = 0  # PERF_TYPE_HARDWARE
    ctypes.cast(attr, ctypes.POINTER(ctypes.c_uint32))[1] = 128
    ctypes.cast(attr, ctypes.POINTER(ctypes.c_uint64))[1] = 3  # PERF_COUNT_HW_CACHE_MISSES
    fd = libc.syscall(298, ctypes.byref(attr), 0, -1, -1, 0)
    err = ctypes.get_errno() if fd < 0 else 0
    if fd >= 0:
        os.close(fd)

    omp_env = {k: v for k, v in os.environ.items() if "OMP" in k or "MKL" in k or "DNNL" in k or "GOMP" in k}
    return {
        "python": sys.executable,
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "mkldnn_is_available": bool(torch.backends.mkldnn.is_available()),
        "omp_mkl_env_vars": omp_env,
        "perf_binary_path": subprocess.run(["which", "perf"], capture_output=True, text=True).stdout.strip() or None,
        "perf_event_paranoid": int(Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip()),
        "perf_event_open_fd": int(fd),
        "perf_event_open_errno": int(err),
        "rlimit_memlock_bytes": list(resource.getrlimit(resource.RLIMIT_MEMLOCK)),
        "thp_enabled": Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip(),
        "thp_defrag": Path("/sys/kernel/mm/transparent_hugepage/defrag").read_text().strip(),
        "vm_swappiness": int(Path("/sys/kernel/vm/swappiness").read_text().strip())
        if Path("/sys/kernel/vm/swappiness").exists()
        else int(Path("/proc/sys/vm/swappiness").read_text().strip()),
        "numa_nodes": sorted(p.name for p in Path("/sys/devices/system/node").glob("node*")),
        "freq_khz_initial": read_cpu_freqs_khz(),
    }


def collect_linear_weights_in_execution_order(dec: StandaloneAudioDecoderRef) -> list[tuple[str, torch.Tensor]]:
    items: list[tuple[str, torch.Tensor]] = []
    for i in range(dec.n_shared):
        p = f"audio_decoder_mtp_shared.layers.{i}"
        for s in (
            f"{p}.eh_proj.weight",
            f"{p}.transformer_layer.attention.wqkv.weight",
            f"{p}.transformer_layer.attention.wo.weight",
            f"{p}.transformer_layer.feed_forward.w1.weight",
            f"{p}.transformer_layer.feed_forward.w3.weight",
            f"{p}.transformer_layer.feed_forward.w2.weight",
        ):
            items.append((s, dec._get_dense_cpu(s)))
    for r in range(dec.num_codebooks - 1):
        p = f"audio_decoder_mtp.layers.{r}"
        for s in (
            f"{p}.eh_proj.weight",
            f"{p}.transformer_layer.attention.wqkv.weight",
            f"{p}.transformer_layer.attention.wo.weight",
            f"{p}.transformer_layer.feed_forward.w1.weight",
            f"{p}.transformer_layer.feed_forward.w3.weight",
            f"{p}.transformer_layer.feed_forward.w2.weight",
        ):
            items.append((s, dec._get_dense_cpu(s)))
        hk = f"audio_decoder_mtp.heads.{r}.weight"
        items.append((hk, dec._get_dense_cpu(hk)))
    return items


def run_profile() -> dict:
    apply_candidate_a_runtime(cores={0, 1, 2, 3}, num_threads=4)
    env_info = probe_env_and_pmu()

    # Stage A: Isolated core-scaling read-only hardware bandwidth sweeps in clean fresh subprocesses
    hw_scaling = {}
    for t in (1, 2, 3, 4):
        cp = subprocess.run(
            [sys.executable, __file__, "--bw-worker", str(t)],
            capture_output=True,
            text=True,
            check=True,
        )
        hw_scaling[f"threads_{t}"] = json.loads(cp.stdout.strip().splitlines()[-1])

    # Stage B: StandaloneAudioDecoderRef memory lifecycle, THP coverage & real-weight streaming
    ru_t0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt_t0 = read_proc_status_ctxt()
    disk_t0 = read_diskstats("nvme0n1")
    mem_t0 = read_meminfo()
    smaps_t0 = read_smaps_rollup()

    t_load0 = time.perf_counter()
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    load_s = time.perf_counter() - t_load0

    ru_t1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt_t1 = read_proc_status_ctxt()
    disk_t1 = read_diskstats("nvme0n1")
    mem_t1 = read_meminfo()
    smaps_t1 = read_smaps_rollup()

    # Check THP coverage specifically over all 192 ram_dense tensors
    tensor_ranges = []
    total_ad_bytes = 0
    for t in dec.ram_dense.values():
        nb = t.numel() * t.element_size()
        total_ad_bytes += nb
        tensor_ranges.append((t.data_ptr(), t.data_ptr() + nb))
    thp_weights_summary = probe_thp_coverage_for_ptrs(tensor_ranges)

    # Collect 87 linear weights in exact execution order
    lin_weights = collect_linear_weights_in_execution_order(dec)
    lin_total_bytes = sum(w.numel() * w.element_size() for _, w in lin_weights)
    lib = load_bw_lib()

    ptrs_arr = (ctypes.c_uint64 * len(lin_weights))(*(w.data_ptr() for _, w in lin_weights))
    sizes_arr = (ctypes.c_uint64 * len(lin_weights))(*(w.numel() * w.element_size() for _, w in lin_weights))

    # Measure AVX-512 pure read-only sweep across the exact 87 real ram_dense buffers (zero PyTorch/oneDNN)
    lib.bench_avx512_readonly_chunks(ptrs_arr, sizes_arr, len(lin_weights), 4, 2)
    avx_real_ms = []
    avx_real_gbps = []
    for _ in range(10):
        dt = lib.bench_avx512_readonly_chunks(ptrs_arr, sizes_arr, len(lin_weights), 4, 1)
        avx_real_ms.append(dt * 1000.0)
        avx_real_gbps.append((lin_total_bytes / dt) / 1e9)

    # Measure PyTorch F.linear(M=1) alone across the exact 87 real ram_dense weights
    inputs_m1 = [torch.randn((1, w.shape[1]), dtype=torch.bfloat16) for _, w in lin_weights]
    for x, (_, w) in zip(inputs_m1, lin_weights):
        _ = F.linear(x, w)

    flinear_real_ms = []
    flinear_real_gbps = []
    flinear_cpu_util_pct = []
    for _ in range(10):
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        for x, (_, w) in zip(inputs_m1, lin_weights):
            _ = F.linear(x, w)
        dt = time.perf_counter() - t0
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        cpu_s = (ru_b.ru_utime - ru_a.ru_utime) + (ru_b.ru_stime - ru_a.ru_stime)
        flinear_real_ms.append(dt * 1000.0)
        flinear_real_gbps.append((lin_total_bytes / dt) / 1e9)
        flinear_cpu_util_pct.append(100.0 * cpu_s / dt)

    # Measure single 36 MiB linear tensor M=1 GEMV (hot repeated same 36 MiB vs >L3 cold behavior)
    big_name, big_w = max(lin_weights, key=lambda kv: kv[1].numel())
    big_x = torch.randn((1, big_w.shape[1]), dtype=torch.bfloat16)
    big_bytes = big_w.numel() * big_w.element_size()
    _ = F.linear(big_x, big_w)
    single_big_ms = []
    single_big_gbps = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = F.linear(big_x, big_w)
        dt = time.perf_counter() - t0
        single_big_ms.append(dt * 1000.0)
        single_big_gbps.append((big_bytes / dt) / 1e9)

    # Stage C: Trace load, prefill_tower, parity check, uninstrumented trajectories, instrumented breakdown
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    def copy_kv(src: dict) -> dict:
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    # Prefill timing & fault/RSS snapshot
    kv_pf: dict = {}
    ru_p0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt_p0 = read_proc_status_ctxt()
    disk_p0 = read_diskstats("nvme0n1")
    t_pf0 = time.perf_counter()
    dec.prefill_tower(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        kv_pf,
    )
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
    ru_p1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt_p1 = read_proc_status_ctxt()
    disk_p1 = read_diskstats("nvme0n1")
    smaps_t2 = read_smaps_rollup()

    # Full 27-step parity verification
    kv_par = copy_kv(kv_pf)
    exact_matches = 0
    total_entries = 0
    for st in steps:
        main_tok = st["expected_out_frame"][:, 0]
        out_f = dec.decode_cpu_tower(
            st["hidden_state"],
            st["pos_int"],
            st["input_frame"],
            main_tok,
            kv_par,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
        )
        exact_matches += int((out_f == st["expected_out_frame"]).sum().item())
        total_entries += int(out_f.numel())

    # Prepare post-step-0 KV state (matching AR decode loop steps[1:])
    kv_post0 = copy_kv(kv_pf)
    dec.decode_cpu_tower(
        steps[0]["hidden_state"],
        steps[0]["pos_int"],
        steps[0]["input_frame"],
        steps[0]["expected_out_frame"][:, 0],
        kv_post0,
    )
    ar_steps = steps[1:]  # 26 steps

    # 3 warmup trajectories
    for _ in range(3):
        kv_w = copy_kv(kv_post0)
        for st in ar_steps:
            dec.decode_cpu_tower(
                st["hidden_state"],
                st["pos_int"],
                st["input_frame"],
                st["expected_out_frame"][:, 0],
                kv_w,
            )

    # 10 measured uninstrumented trajectories
    uninst_frame_ms: list[float] = []
    uninst_traj_mean_ms: list[float] = []
    uninst_cpu_util_pct: list[float] = []
    uninst_active_cores: list[float] = []
    by_step_ms: list[list[float]] = [[] for _ in range(len(ar_steps))]

    uninst_traj_details: list[dict] = []

    ru_u0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt_u0 = read_proc_status_ctxt()
    disk_u0 = read_diskstats("nvme0n1")

    for traj_idx in range(10):
        kv_r = copy_kv(kv_post0)
        run_ms = []
        freq_start = read_cpu_freqs_khz()
        temp_start = read_pkg_temp_c()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        t_traj0 = time.perf_counter()
        for idx, st in enumerate(ar_steps):
            mt = st["expected_out_frame"][:, 0]
            t0 = time.perf_counter()
            _ = dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv_r)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            uninst_frame_ms.append(dt_ms)
            run_ms.append(dt_ms)
            by_step_ms[idx].append(dt_ms)
        traj_wall_s = time.perf_counter() - t_traj0
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        freq_end = read_cpu_freqs_khz()
        temp_end = read_pkg_temp_c()
        cpu_s = (ru_b.ru_utime - ru_a.ru_utime) + (ru_b.ru_stime - ru_a.ru_stime)
        tmean = float(np.mean(run_ms))
        uninst_traj_mean_ms.append(tmean)
        uninst_active_cores.append(cpu_s / traj_wall_s)
        uninst_cpu_util_pct.append(100.0 * cpu_s / (4.0 * traj_wall_s))
        uninst_traj_details.append(
            {
                "traj_idx": traj_idx,
                "mean_ms": tmean,
                "min_ms": float(np.min(run_ms)),
                "median_ms": float(np.median(run_ms)),
                "max_ms": float(np.max(run_ms)),
                "freq_start_khz": freq_start,
                "freq_end_khz": freq_end,
                "pkg_temp_start_c": temp_start,
                "pkg_temp_end_c": temp_end,
                "frames_ms_rounded": [round(x, 2) for x in run_ms],
            }
        )

    ru_u1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt_u1 = read_proc_status_ctxt()
    disk_u1 = read_diskstats("nvme0n1")
    freq_post_uninst = read_cpu_freqs_khz()

    # Histogram buckets for uninstrumented frames
    hist_bins = {
        "lt_65ms": int(sum(1 for x in uninst_frame_ms if x < 65.0)),
        "65_to_75ms": int(sum(1 for x in uninst_frame_ms if 65.0 <= x < 75.0)),
        "75_to_85ms": int(sum(1 for x in uninst_frame_ms if 75.0 <= x < 85.0)),
        "ge_85ms": int(sum(1 for x in uninst_frame_ms if x >= 85.0)),
    }

    # Instrumented per-layer & per-op timing across 5 trajectories (130 decode frames)
    layer_names = [f"shared_{i}" for i in range(dec.n_shared)] + [f"mtp_{r}" for r in range(dec.num_codebooks - 1)]
    layer_bytes: dict[str, int] = {}
    layer_linear_bytes: dict[str, int] = {}
    for i in range(dec.n_shared):
        p = f"audio_decoder_mtp_shared.layers.{i}"
        keys_lin = [
            f"{p}.eh_proj.weight",
            f"{p}.transformer_layer.attention.wqkv.weight",
            f"{p}.transformer_layer.attention.wo.weight",
            f"{p}.transformer_layer.feed_forward.w1.weight",
            f"{p}.transformer_layer.feed_forward.w3.weight",
            f"{p}.transformer_layer.feed_forward.w2.weight",
        ]
        keys_all = keys_lin + [
            f"{p}.semantic_embedding.weight",
            f"{p}.enorm.weight",
            f"{p}.hnorm.weight",
            f"{p}.transformer_layer.attention_norm.weight",
            f"{p}.transformer_layer.attention.q_norm.weight",
            f"{p}.transformer_layer.attention.k_norm.weight",
            f"{p}.transformer_layer.ffn_norm.weight",
            f"{p}.final_layernorm.weight",
        ]
        ln = f"shared_{i}"
        layer_linear_bytes[ln] = sum(dec._get_dense_cpu(k).numel() * dec._get_dense_cpu(k).element_size() for k in keys_lin)
        layer_bytes[ln] = sum(dec._get_dense_cpu(k).numel() * dec._get_dense_cpu(k).element_size() for k in keys_all)

    for r in range(dec.num_codebooks - 1):
        p = f"audio_decoder_mtp.layers.{r}"
        keys_lin = [
            f"{p}.eh_proj.weight",
            f"{p}.transformer_layer.attention.wqkv.weight",
            f"{p}.transformer_layer.attention.wo.weight",
            f"{p}.transformer_layer.feed_forward.w1.weight",
            f"{p}.transformer_layer.feed_forward.w3.weight",
            f"{p}.transformer_layer.feed_forward.w2.weight",
        ]
        keys_all = keys_lin + [
            f"{p}.codebook_embedding.weight",
            f"{p}.enorm.weight",
            f"{p}.hnorm.weight",
            f"{p}.transformer_layer.attention_norm.weight",
            f"{p}.transformer_layer.attention.q_norm.weight",
            f"{p}.transformer_layer.attention.k_norm.weight",
            f"{p}.transformer_layer.ffn_norm.weight",
            f"{p}.final_layernorm.weight",
        ]
        ln = f"mtp_{r}"
        layer_linear_bytes[ln] = sum(dec._get_dense_cpu(k).numel() * dec._get_dense_cpu(k).element_size() for k in keys_lin)
        layer_bytes[ln] = sum(dec._get_dense_cpu(k).numel() * dec._get_dense_cpu(k).element_size() for k in keys_all)

    head_bytes = [
        dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight").numel()
        * dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight").element_size()
        for r in range(dec.num_codebooks - 1)
    ]

    # Collect per-layer & per-op samples
    per_layer_samples: dict[str, list[float]] = {ln: [] for ln in layer_names}
    per_head_samples: list[list[float]] = [[] for _ in range(dec.num_codebooks - 1)]
    op_accum = {
        "shared_input_s": 0.0,
        "embedding_s": 0.0,
        "eh_norms_cat_s": 0.0,
        "eh_proj_linear_s": 0.0,
        "attn_in_norm_s": 0.0,
        "wqkv_linear_s": 0.0,
        "qk_norm_rope_s": 0.0,
        "kv_cat_s": 0.0,
        "repeat_sdpa_s": 0.0,
        "gate_wo_linear_s": 0.0,
        "ffn_norm_s": 0.0,
        "ffn_w1_w3_w2_linear_s": 0.0,
        "final_norm_s": 0.0,
        "head_linear_s": 0.0,
        "sampling_s": 0.0,
    }
    inst_frame_ms: list[float] = []

    def run_instrumented_layer(
        layer_idx: int,
        lname: str,
        prefix: str,
        emb_key: str,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        tower_kv: dict,
        record: bool,
    ) -> torch.Tensor:
        tl0 = time.perf_counter()
        eps = dec.eps
        seq_len = hidden_states.shape[0]
        n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
        q_w_dim, kv_w_dim = n_head * hd, n_kv * hd

        t0 = time.perf_counter()
        tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)
        t1 = time.perf_counter()

        e_cat = torch.cat(
            [
                rms_norm_zero_centered(emb, dec._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                rms_norm_zero_centered(hidden_states, dec._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
            ],
            dim=-1,
        )
        t2 = time.perf_counter()
        mixed = F.linear(e_cat, dec._get_dense_cpu(f"{prefix}.eh_proj.weight"))
        t3 = time.perf_counter()
        normed_in = rms_norm_zero_centered(mixed, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        t4 = time.perf_counter()
        q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        t5 = time.perf_counter()
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = dec._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)
        t6 = time.perf_counter()

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in tower_kv:
            pk, pv = tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        tower_kv[layer_idx] = (k_b, v_b)
        t7 = time.perf_counter()

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        t8 = time.perf_counter()

        attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
        t9 = time.perf_counter()

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        t10 = time.perf_counter()
        w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        t11 = time.perf_counter()
        out = rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)
        tl1 = time.perf_counter()

        if record:
            per_layer_samples[lname].append((tl1 - tl0) * 1000.0)
            op_accum["embedding_s"] += t1 - t0
            op_accum["eh_norms_cat_s"] += t2 - t1
            op_accum["eh_proj_linear_s"] += t3 - t2
            op_accum["attn_in_norm_s"] += t4 - t3
            op_accum["wqkv_linear_s"] += t5 - t4
            op_accum["qk_norm_rope_s"] += t6 - t5
            op_accum["kv_cat_s"] += t7 - t6
            op_accum["repeat_sdpa_s"] += t8 - t7
            op_accum["gate_wo_linear_s"] += t9 - t8
            op_accum["ffn_norm_s"] += t10 - t9
            op_accum["ffn_w1_w3_w2_linear_s"] += t11 - t10
            op_accum["final_norm_s"] += tl1 - t11
        return out

    for pass_idx in range(8):  # 3 warmup + 5 measured
        rec = pass_idx >= 3
        kv_i = copy_kv(kv_post0)
        for st in ar_steps:
            tf0 = time.perf_counter()
            pos = torch.tensor([st["pos_int"]], dtype=torch.int64, device="cpu")
            main_tok = st["expected_out_frame"][:, 0]
            cb0_d = (main_tok - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
            label_is_sem = dec._is_semantic(main_tok)
            ts0 = time.perf_counter()
            sh_in = dec._shared_input(st["input_frame"])
            ts1 = time.perf_counter()
            if rec:
                op_accum["shared_input_s"] += ts1 - ts0
            h = st["hidden_state"]
            for i in range(dec.n_shared):
                h = run_instrumented_layer(
                    i,
                    f"shared_{i}",
                    f"audio_decoder_mtp_shared.layers.{i}",
                    "semantic_embedding.weight",
                    h,
                    cb0_d,
                    label_is_sem,
                    sh_in if i == 0 else None,
                    pos,
                    kv_i,
                    rec,
                )
            codes = [cb0_d]
            cb_top_k = CODEBOOK_TOP_K
            for r in range(dec.num_codebooks - 1):
                h = run_instrumented_layer(
                    dec.n_shared + r,
                    f"mtp_{r}",
                    f"audio_decoder_mtp.layers.{r}",
                    "codebook_embedding.weight",
                    h,
                    codes[-1],
                    label_is_sem,
                    None,
                    pos,
                    kv_i,
                    rec,
                )
                th0 = time.perf_counter()
                cb_logits = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                th1 = time.perf_counter()
                codes.append(sample_top_k_top_p(cb_logits, 0.0, cb_top_k, 1.0, keep_crossing=False))
                th2 = time.perf_counter()
                if rec:
                    per_head_samples[r].append((th1 - th0) * 1000.0)
                    op_accum["head_linear_s"] += th1 - th0
                    op_accum["sampling_s"] += th2 - th1
            _ = torch.stack([main_tok, *codes], dim=-1)
            tf1 = time.perf_counter()
            if rec:
                inst_frame_ms.append((tf1 - tf0) * 1000.0)

    n_inst_frames = len(inst_frame_ms)
    op_per_frame_ms = {f"{k[:-2]}_ms": (v * 1000.0 / n_inst_frames) for k, v in op_accum.items()}
    linear_sum_ms = (
        op_per_frame_ms["eh_proj_linear_ms"]
        + op_per_frame_ms["wqkv_linear_ms"]
        + op_per_frame_ms["gate_wo_linear_ms"]
        + op_per_frame_ms["ffn_w1_w3_w2_linear_ms"]
        + op_per_frame_ms["head_linear_ms"]
    )
    nonlinear_sum_ms = sum(op_per_frame_ms.values()) - linear_sum_ms

    layer_breakdown = []
    for ln in layer_names:
        s = stats_summary(per_layer_samples[ln])
        lin_b = layer_linear_bytes[ln]
        tot_b = layer_bytes[ln]
        layer_breakdown.append(
            {
                "layer": ln,
                "linear_mib": lin_b / (1024**2),
                "total_tensor_mib": tot_b / (1024**2),
                "latency_ms": s,
                "effective_linear_gbps_mean": (lin_b / (s["mean"] * 1e-3)) / 1e9,
                "effective_linear_gbps_median": (lin_b / (s["median"] * 1e-3)) / 1e9,
            }
        )

    head_breakdown = []
    for r in range(dec.num_codebooks - 1):
        s = stats_summary(per_head_samples[r])
        hb = head_bytes[r]
        head_breakdown.append(
            {
                "head": f"head_{r}",
                "weight_mib": hb / (1024**2),
                "latency_ms": s,
                "effective_gbps_mean": (hb / (s["mean"] * 1e-3)) / 1e9,
            }
        )

    uninst_mean = float(np.mean(uninst_frame_ms))
    inst_mean = float(np.mean(inst_frame_ms))

    result = {
        "env_and_hardware": env_info,
        "hardware_bandwidth_sweeps": hw_scaling,
        "audiodecoder_weights": {
            "total_tensors": len(dec.ram_dense),
            "total_bytes": total_ad_bytes,
            "total_mib": total_ad_bytes / (1024**2),
            "linear_weight_count": len(lin_weights),
            "linear_bytes": lin_total_bytes,
            "linear_mib": lin_total_bytes / (1024**2),
            "thp_coverage_over_ram_dense": thp_weights_summary,
        },
        "isolated_real_weight_streaming": {
            "avx512_readonly_87_weights_ms": stats_summary(avx_real_ms),
            "avx512_readonly_87_weights_gbps": stats_summary(avx_real_gbps),
            "flinear_m1_87_weights_ms": stats_summary(flinear_real_ms),
            "flinear_m1_87_weights_gbps": stats_summary(flinear_real_gbps),
            "flinear_m1_87_weights_cpu_util_pct": stats_summary(flinear_cpu_util_pct),
            "single_largest_weight": {
                "name": big_name,
                "shape": list(big_w.shape),
                "mib": big_bytes / (1024**2),
                "ms": stats_summary(single_big_ms),
                "gbps": stats_summary(single_big_gbps),
            },
        },
        "memory_lifecycle": {
            "load_s": load_s,
            "load_nvme_diff": diff_diskstats(disk_t0, disk_t1),
            "load_minflt": int(ru_t1.ru_minflt - ru_t0.ru_minflt),
            "load_majflt": int(ru_t1.ru_majflt - ru_t0.ru_majflt),
            "load_ctxt_vol": int(ctxt_t1["voluntary"] - ctxt_t0["voluntary"]),
            "load_ctxt_nonvol": int(ctxt_t1["nonvoluntary"] - ctxt_t0["nonvoluntary"]),
            "smaps_pre_load": smaps_t0,
            "smaps_post_load": smaps_t1,
            "meminfo_pre_load_mib": {k: float(mem_t0[k]) for k in ("MemAvailable", "Cached", "SwapUsed")},
            "meminfo_post_load_mib": {k: float(mem_t1[k]) for k in ("MemAvailable", "Cached", "SwapUsed")},
            "prefill_tower_ms": prefill_ms,
            "prefill_minflt": int(ru_p1.ru_minflt - ru_p0.ru_minflt),
            "prefill_majflt": int(ru_p1.ru_majflt - ru_p0.ru_majflt),
            "prefill_ctxt_vol": int(ctxt_p1["voluntary"] - ctxt_p0["voluntary"]),
            "prefill_ctxt_nonvol": int(ctxt_p1["nonvoluntary"] - ctxt_p0["nonvoluntary"]),
            "prefill_nvme_diff": diff_diskstats(disk_p0, disk_p1),
            "smaps_post_prefill": smaps_t2,
        },
        "parity": {
            "exact_entries": exact_matches,
            "total_entries": total_entries,
            "passed": exact_matches == total_entries,
        },
        "uninstrumented_trajectories": {
            "trajectories": 10,
            "frames_total": len(uninst_frame_ms),
            "frame_ms": stats_summary(uninst_frame_ms),
            "uninst_traj_means_ms_series": uninst_traj_mean_ms,
        "traj_mean_ms": stats_summary(uninst_traj_mean_ms),
            "effective_linear_gbps_mean": (lin_total_bytes / (uninst_mean * 1e-3)) / 1e9,
            "effective_linear_gbps_min_frame": (lin_total_bytes / (float(np.min(uninst_frame_ms)) * 1e-3)) / 1e9,
            "effective_linear_gbps_median": (lin_total_bytes / (float(np.median(uninst_frame_ms)) * 1e-3)) / 1e9,
            "histogram": hist_bins,
            "active_cores": stats_summary(uninst_active_cores),
            "cpu_util_pct_of_4cores": stats_summary(uninst_cpu_util_pct),
            "decode_minflt_total": int(ru_u1.ru_minflt - ru_u0.ru_minflt),
            "decode_majflt_total": int(ru_u1.ru_majflt - ru_u0.ru_majflt),
            "decode_ctxt_vol_total": int(ctxt_u1["voluntary"] - ctxt_u0["voluntary"]),
            "decode_ctxt_nonvol_total": int(ctxt_u1["nonvoluntary"] - ctxt_u0["nonvoluntary"]),
            "decode_nvme_diff": diff_diskstats(disk_u0, disk_u1),
            "freq_khz_post": freq_post_uninst,
            "traj_details": uninst_traj_details,
            "by_ar_step_stats": [
                {"step_idx": i + 1, "pos_int": int(ar_steps[i]["pos_int"]), **stats_summary(by_step_ms[i])}
                for i in range(len(ar_steps))
            ],
        },
        "instrumented_breakdown": {
            "frames_total": n_inst_frames,
            "instrumented_frame_ms": stats_summary(inst_frame_ms),
            "instrumentation_overhead_ms": inst_mean - uninst_mean,
            "instrumentation_overhead_pct": 100.0 * (inst_mean - uninst_mean) / uninst_mean,
            "op_per_frame_ms": op_per_frame_ms,
            "linear_ops_total_ms": linear_sum_ms,
            "nonlinear_ops_total_ms": nonlinear_sum_ms,
            "linear_share_pct": 100.0 * linear_sum_ms / (linear_sum_ms + nonlinear_sum_ms),
            "layer_breakdown": layer_breakdown,
            "head_breakdown": head_breakdown,
        },
    }
    OUT_JSON_PATH.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bw-worker", type=int, default=0)
    args = parser.parse_args()
    if args.bw_worker > 0:
        print(json.dumps(run_bw_worker(args.bw_worker)))
        return
    res = run_profile()
    print(
        json.dumps(
            {
                "parity": res["parity"],
                "hw_ro_1_to_4_mean_gbps": {
                    k: round(v["avx512_readonly_gbps"]["mean"], 2) for k, v in res["hardware_bandwidth_sweeps"].items()
                },
                "avx_real87_ms": round(res["isolated_real_weight_streaming"]["avx512_readonly_87_weights_ms"]["mean"], 2),
                "flinear_real87_ms": round(res["isolated_real_weight_streaming"]["flinear_m1_87_weights_ms"]["mean"], 2),
                "uninst_frame_ms": res["uninstrumented_trajectories"]["frame_ms"],
                "thp_pct": round(res["audiodecoder_weights"]["thp_coverage_over_ram_dense"]["thp_pct_of_rss"], 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
