"""Experiment 11 — Candidate A: CPU Threading, Core Pinning & OpenMP Execution Regime.

Completely isolated inside `experiments/optimization/audio_decoder_locality/experiment11/`.
Preserves BF16 weights and computation semantics with bit-exact verification.
Does not modify `src/inference.py`, `src/dac_codec.py`, or any accepted Exp 4B/6/9 engine.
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

EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
HELLO_TEXT = "Hello world!"

# Physical core -> logical CPU mapping verified via `lscpu -e`:
# Core 0: (0, 4), Core 1: (1, 5), Core 2: (2, 6), Core 3: (3, 7)
PHYSICAL_CPUS_ALL = [0, 1, 2, 3]
SMT_PAIRS_2C = [0, 4, 1, 5]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cpu_freqs_mhz() -> list[float]:
    vals = []
    for c in range(8):
        p = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        vals.append(int(p.read_text().strip()) / 1000.0)
    return vals


def read_pkg_temp_c() -> float | None:
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() == "x86_pkg_temp":
                return int((z / "temp").read_text().strip()) / 1000.0
        except Exception:
            pass
    return None


def read_proc_stat_cpu() -> tuple[int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            tot = sum(vals)
            return tot, tot - idle
    return 1, 0


def read_proc_status_ctxt() -> dict[str, int]:
    vol, nonvol = 0, 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split(":")[1].strip())
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split(":")[1].strip())
    return {"voluntary": vol, "nonvoluntary": nonvol}


def stats_summary(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def apply_runtime_threading(
    num_threads: int,
    interop_threads: int,
    affinity_cpus: list[int] | None,
) -> None:
    """Configure inter-op threads, intra-op threads, and affinity BEFORE any parallel op runs."""
    torch.set_num_interop_threads(interop_threads)
    torch.set_num_threads(num_threads)
    if affinity_cpus is not None:
        os.sched_setaffinity(0, set(affinity_cpus))


# ---------------------------------------------------------------------------
# Standalone Microbenchmark Worker (Isolated Subprocess)
# ---------------------------------------------------------------------------
def run_micro_worker(cfg: dict) -> dict:
    num_threads = int(cfg["num_threads"])
    interop_threads = int(cfg["interop_threads"])
    affinity_cpus = cfg.get("affinity_cpus", None)
    traj_runs = int(cfg.get("traj_runs", 4))
    const_runs = int(cfg.get("const_runs", 20))

    apply_runtime_threading(num_threads, interop_threads, affinity_cpus)

    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )

    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    dec = StandaloneAudioDecoderRef(MODEL_DIR)

    # 1. Exact bit-for-bit BF16 numerical correctness check against baseline golden tensors
    kv0: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv0,
    )
    exact_token_matches = 0
    total_token_entries = 0
    max_abs_shared = 0.0
    max_abs_mtp = 0.0
    max_abs_logits = 0.0
    golden_map = {g["step"]: g for g in golden["golden_steps"]}

    for k, st in enumerate(steps):
        main_tok = st["expected_out_frame"][:, 0]
        rec_g = k in golden_map
        res = dec.decode_cpu_tower(
            st["hidden_state"], st["pos_int"], st["input_frame"], main_tok, kv0,
            temperature=0.0, top_k=1, top_p=1.0, record_golden=rec_g,
        )
        if rec_g:
            out_f, g_cur = res
            g_ref = golden_map[k]
            for a, b in zip(g_cur["shared_hs"], g_ref["shared_hs"]):
                max_abs_shared = max(max_abs_shared, float((a.float() - b.float()).abs().max().item()))
            for a, b in zip(g_cur["mtp_hs"], g_ref["mtp_hs"]):
                max_abs_mtp = max(max_abs_mtp, float((a.float() - b.float()).abs().max().item()))
            for a, b in zip(g_cur["mtp_logits"], g_ref["mtp_logits"]):
                max_abs_logits = max(max_abs_logits, float((a.float() - b.float()).abs().max().item()))
        else:
            out_f = res
        exact_token_matches += int((out_f == st["expected_out_frame"]).sum().item())
        total_token_entries += int(out_f.numel())

    def copy_kv(src: dict) -> dict:
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    kv_post_prefill: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv_post_prefill,
    )
    dec.decode_cpu_tower(
        steps[0]["hidden_state"], steps[0]["pos_int"], steps[0]["input_frame"],
        steps[0]["expected_out_frame"][:, 0], kv_post_prefill,
    )
    ar_steps = steps[1:]

    # Warmup 1 full trajectory
    kv_w = copy_kv(kv_post_prefill)
    for st in ar_steps:
        dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    # 2. Measured Trajectory Runs (preserving ALL raw frame timestamps & freqs)
    raw_traj_frames_ms: list[float] = []
    raw_traj_per_run_ms: list[list[float]] = []
    traj_run_means_ms: list[float] = []
    traj_thread_ms: list[float] = []
    traj_mhz_samples: list[dict] = []

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    cpu_s0 = read_proc_stat_cpu()
    t_all0 = time.perf_counter()

    for r_i in range(traj_runs):
        kv_r = copy_kv(kv_post_prefill)
        run_ms: list[float] = []
        f_before = read_cpu_freqs_mhz()
        t_before = read_pkg_temp_c()
        tc0 = time.thread_time_ns()
        for st in ar_steps:
            mt = st["expected_out_frame"][:, 0]
            t0 = time.perf_counter()
            _ = dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv_r)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            raw_traj_frames_ms.append(dt_ms)
            run_ms.append(dt_ms)
        tc1 = time.thread_time_ns()
        f_after = read_cpu_freqs_mhz()
        t_after = read_pkg_temp_c()
        raw_traj_per_run_ms.append(run_ms)
        traj_run_means_ms.append(float(np.mean(run_ms)))
        traj_thread_ms.append(((tc1 - tc0) / 1e6) / len(ar_steps))
        traj_mhz_samples.append(
            {
                "run": r_i,
                "mean_mhz_before": float(np.mean(f_before)),
                "mean_mhz_after": float(np.mean(f_after)),
                "per_cpu_mhz_after": f_after,
                "pkg_temp_before_c": t_before,
                "pkg_temp_after_c": t_after,
            }
        )

    t_all1 = time.perf_counter()
    cpu_s1 = read_proc_stat_cpu()
    ctxt1 = read_proc_status_ctxt()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    tot_jiffies = max(1, cpu_s1[0] - cpu_s0[0])
    host_cpu_busy_pct = (cpu_s1[1] - cpu_s0[1]) * 100.0 / tot_jiffies
    proc_cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    proc_cpu_util_pct = (proc_cpu_s / max(1e-9, t_all1 - t_all0)) * 100.0

    # 3. Fixed-KV S=16 runs (preserving ALL raw samples)
    st_c = ar_steps[0]
    mt_c = st_c["expected_out_frame"][:, 0]
    kv_frozen = {
        lid: (torch.randn(1, 2, 16, 256, dtype=torch.bfloat16), torch.randn(1, 2, 16, 256, dtype=torch.bfloat16))
        for lid in range(13)
    }
    for _ in range(2):
        dec.decode_cpu_tower(st_c["hidden_state"], st_c["pos_int"], st_c["input_frame"], mt_c, copy_kv(kv_frozen))

    raw_const_ms: list[float] = []
    const_cpu_ms: list[float] = []
    const_mhz_after: list[float] = []
    for _ in range(const_runs):
        kv_tmp = copy_kv(kv_frozen)
        tc0 = time.thread_time_ns()
        t0 = time.perf_counter()
        _ = dec.decode_cpu_tower(st_c["hidden_state"], st_c["pos_int"], st_c["input_frame"], mt_c, kv_tmp)
        raw_const_ms.append((time.perf_counter() - t0) * 1000.0)
        const_cpu_ms.append((time.thread_time_ns() - tc0) / 1e6)
        const_mhz_after.append(float(np.mean(read_cpu_freqs_mhz())))

    linear_bytes = 1964.0 * 1048576.0
    traj_s_stats = stats_summary(raw_traj_frames_ms)
    const_s_stats = stats_summary(raw_const_ms)

    return {
        "name": cfg["name"],
        "sweep": cfg["sweep"],
        "config": cfg,
        "runtime_verified": {
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "sched_getaffinity": sorted(os.sched_getaffinity(0)),
            "env_omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "env_mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "env_omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
            "env_omp_proc_bind": os.environ.get("OMP_PROC_BIND"),
            "env_omp_places": os.environ.get("OMP_PLACES"),
            "env_gomp_spincount": os.environ.get("GOMP_SPINCOUNT"),
        },
        "correctness": {
            "exact_token_matches": exact_token_matches,
            "total_token_entries": total_token_entries,
            "max_abs_diff_shared_hs": max_abs_shared,
            "max_abs_diff_mtp_hs": max_abs_mtp,
            "max_abs_diff_mtp_logits": max_abs_logits,
            "bit_exact_bf16": (
                exact_token_matches == total_token_entries
                and max_abs_shared == 0.0
                and max_abs_mtp == 0.0
                and max_abs_logits == 0.0
            ),
        },
        "trajectory": {
            "summary_ms": traj_s_stats,
            "per_run_mean_ms": stats_summary(traj_run_means_ms),
            "thread_cpu_ms_per_frame": float(np.mean(traj_thread_ms)),
            "effective_linear_bw_gbps_mean": (linear_bytes / 1e9) / (traj_s_stats["mean"] / 1000.0),
            "effective_linear_bw_gbps_median": (linear_bytes / 1e9) / (traj_s_stats["median"] / 1000.0),
            "host_cpu_busy_pct": host_cpu_busy_pct,
            "proc_cpu_util_pct": proc_cpu_util_pct,
            "voluntary_ctxt_switches": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_ctxt_switches": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "minor_page_faults": int(ru1.ru_minflt - ru0.ru_minflt),
            "major_page_faults": int(ru1.ru_majflt - ru0.ru_majflt),
            "freq_temp_samples": traj_mhz_samples,
            "raw_frame_ms": raw_traj_frames_ms,
            "raw_per_run_frame_ms": raw_traj_per_run_ms,
        },
        "constant_kv_s16": {
            "summary_ms": const_s_stats,
            "thread_cpu_ms_per_frame": float(np.mean(const_cpu_ms)),
            "effective_linear_bw_gbps_mean": (linear_bytes / 1e9) / (const_s_stats["mean"] / 1000.0),
            "effective_linear_bw_gbps_median": (linear_bytes / 1e9) / (const_s_stats["median"] / 1000.0),
            "raw_frame_ms": raw_const_ms,
            "raw_mean_mhz_after": const_mhz_after,
        },
    }


# ---------------------------------------------------------------------------
# E2E Candidate C + Exp9 DAC Worker (Isolated Subprocess)
# ---------------------------------------------------------------------------
def run_e2e_worker(cfg: dict) -> dict:
    num_threads = int(cfg["num_threads"])
    interop_threads = int(cfg["interop_threads"])
    affinity_cpus = cfg.get("affinity_cpus", None)
    scoped_ad_affinity = bool(cfg.get("scoped_ad_affinity", False))
    run_idx = int(cfg.get("run_idx", 1))
    label = cfg["name"]

    if scoped_ad_affinity:
        # Only set interop + intra-op threads globally; pin affinity strictly during decode_frame_profiled
        torch.set_num_interop_threads(interop_threads)
        torch.set_num_threads(num_threads)
    else:
        apply_runtime_threading(num_threads, interop_threads, affinity_cpus)

    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
    from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        diff_diskstats,
        diff_vmstat,
        read_diskstats,
        read_vmstat,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    t_init0 = time.perf_counter()
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    init_s = time.perf_counter() - t_init0
    init_res_mib = engine.check_vram_guard(f"{label}_init")

    prompt_rows = engine.build_prompt_rows(HELLO_TEXT).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    t_pre0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t_pre0
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    ds_dec0 = read_diskstats()
    vm_dec0 = read_vmstat()
    mem_dec0 = read_meminfo()
    cpu_dec0 = read_proc_stat_cpu()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    main_cpu0 = time.thread_time_ns()
    t_dec0 = time.perf_counter()

    generated = []
    frame_times_ms = []
    ad_times_ms = []
    mhz_samples = []
    all_cpus = set(range(8))
    pin_set = set(affinity_cpus) if affinity_cpus is not None else all_cpus
    pos = n_prompt

    for fidx in range(60):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        t_f0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)

        ad0 = engine.audio_decoder_s
        if scoped_ad_affinity and affinity_cpus is not None:
            os.sched_setaffinity(0, pin_set)
        try:
            cur_frame = engine.decode_frame_profiled(
                h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
            )
        finally:
            if scoped_ad_affinity and affinity_cpus is not None:
                os.sched_setaffinity(0, all_cpus)
        ad_times_ms.append((engine.audio_decoder_s - ad0) * 1000.0)

        torch.cuda.synchronize(engine.device)
        frame_times_ms.append((time.perf_counter() - t_f0) * 1000.0)
        mhz_samples.append(float(np.mean(read_cpu_freqs_mhz())))
        engine.check_vram_guard(f"{label}_f{fidx}")
        monitor.check_safety(f"f{fidx}")
        pos += 1

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    main_cpu_ms = (time.thread_time_ns() - main_cpu0) / 1e6
    cpu_dec1 = read_proc_stat_cpu()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt1 = read_proc_status_ctxt()
    ds_dec = diff_diskstats(ds_dec0, read_diskstats())
    vm_dec = diff_vmstat(vm_dec0, read_vmstat())
    mem_dec1 = read_meminfo()

    nf = max(1, len(generated))
    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_res_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)
    audio_dec_mean_ms = (engine.audio_decoder_s / nf) * 1000.0
    frame_q = stats_summary(frame_times_ms)
    ad_q = stats_summary(ad_times_ms)
    tot_j = max(1, cpu_dec1[0] - cpu_dec0[0])

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    wav_path = EXP11_DIR / f"exp11_candA_{label}_r{run_idx}.wav"
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    codec, _, _, dac_timings = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    t_v0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_infer_s = time.perf_counter() - t_v0
    sf.write(str(wav_path), audio, int(codec.sample_rate))
    sr = int(codec.sample_rate)
    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    ref_wav = DATA_DIR / "step4b_160_hello.wav"
    ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_f, dict):
        ref_f = ref_f["frames"]
    nf_p = min(ref_f.shape[0], frames_t.shape[0])
    total_wall_s = time.perf_counter() - t_init0

    return {
        "name": label,
        "run_idx": run_idx,
        "config": cfg,
        "runtime_verified": {
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "sched_getaffinity_main_end": sorted(os.sched_getaffinity(0)),
            "env_omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
            "env_omp_proc_bind": os.environ.get("OMP_PROC_BIND"),
            "env_gomp_spincount": os.environ.get("GOMP_SPINCOUNT"),
        },
        "init_s": init_s,
        "init_res_mib": init_res_mib,
        "prefill_s": prefill_s,
        "decode": {
            "frames": nf,
            "decode_wall_s": decode_s,
            "frame_ms": frame_q,
            "steady_frame_ms": stats_summary(frame_times_ms[1:] if len(frame_times_ms) > 1 else frame_times_ms),
            "audio_decoder_ms_per_frame": audio_dec_mean_ms,
            "audio_decoder_q_ms": ad_q,
            "audio_decoder_effective_linear_bw_gbps_mean": (1964.0 * 1048576.0 / 1e9) / (ad_q["mean"] / 1000.0),
            "audio_decoder_effective_linear_bw_gbps_median": (1964.0 * 1048576.0 / 1e9) / (ad_q["median"] / 1000.0),
            "backbone_and_other_ms_per_frame": frame_q["mean"] - audio_dec_mean_ms,
            "cache_hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
            "h2d_mib_per_frame": (engine.bytes_h2d / (1024 ** 2)) / nf,
            "nvme_mib_per_frame": ds_dec["read_mib"] / nf,
            "main_thread_cpu_ms_per_frame": main_cpu_ms / nf,
            "host_cpu_busy_pct": (cpu_dec1[1] - cpu_dec0[1]) * 100.0 / tot_j,
            "voluntary_ctxt_switches": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_ctxt_switches": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "minor_page_faults": int(ru1.ru_minflt - ru0.ru_minflt),
            "major_page_faults": int(ru1.ru_majflt - ru0.ru_majflt),
            "vmstat": vm_dec,
            "mem_before": mem_dec0,
            "mem_after": mem_dec1,
            "end_rss_mib": proc.memory_info().rss / (1024 ** 2),
            "mean_cpu_mhz": float(np.mean(mhz_samples)),
            "raw_frame_times_ms": frame_times_ms,
            "raw_ad_times_ms": ad_times_ms,
            "raw_cpu_mhz": mhz_samples,
        },
        "dac_load_s": dac_timings["total_codec_load_s"],
        "dac_vocode_s": dac_infer_s,
        "total_runtime_s": total_wall_s,
        "peak_ar_alloc_mib": peak_ar_alloc_mib,
        "peak_ar_res_mib": peak_ar_res_mib,
        "parity": {
            "frames_compared": int(nf_p),
            "exact_col0_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        },
        "audio_validation": {
            "sample_rate": sr,
            "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
            "waveform_peak_abs": float(np.max(np.abs(audio))),
            "waveform_has_nan_or_inf": bool(not np.all(np.isfinite(audio))),
            "wav_sha256": sha256_file(wav_path),
            "step4b_wav_sha256": sha256_file(ref_wav),
            "wav_file_exact_vs_step4b": sha256_file(wav_path) == sha256_file(ref_wav),
        },
        "memory_summary": monitor.summary(),
    }


def spawn_worker(mode: str, cfg: dict, out_json: Path) -> dict:
    env = os.environ.copy()
    # Clean any existing OMP/GOMP/MKL env vars first so each subprocess is self-contained
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES",
        "GOMP_SPINCOUNT", "GOMP_CPU_AFFINITY",
    ]:
        env.pop(k, None)
    for k, v in cfg.get("env", {}).items():
        env[k] = str(v)

    cmd = [
        sys.executable, __file__,
        "--mode", mode,
        "--cfg-json", json.dumps(cfg),
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, env=env, check=True)
    return json.loads(out_json.read_text())


def build_sweeps_123() -> list[dict]:
    cfgs = []
    # Sweep 1: Thread Counts 1, 2, 3, 4, 6, 8 independently (interop=1, default affinity, default OpenMP) + interop=4 baseline check
    for t in [1, 2, 3, 4, 6, 8]:
        cfgs.append({
            "name": f"s1_t{t}_interop1",
            "sweep": "1_thread_count",
            "num_threads": t,
            "interop_threads": 1,
            "affinity_cpus": None,
            "env": {"OMP_NUM_THREADS": str(t), "MKL_NUM_THREADS": str(t)},
            "traj_runs": 4,
            "const_runs": 20,
        })
    cfgs.append({
        "name": "s1_t4_interop4_ref",
        "sweep": "1_thread_count",
        "num_threads": 4,
        "interop_threads": 4,
        "affinity_cpus": None,
        "env": {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
        "traj_runs": 4,
        "const_runs": 20,
    })

    # Sweep 2: Physical-core vs SMT placement independently (interop=1, default OpenMP)
    aff_specs = [
        ("s2_t2_phys_01", 2, [0, 1]),
        ("s2_t2_smt_04", 2, [0, 4]),
        ("s2_t3_phys_012", 3, [0, 1, 2]),
        ("s2_t3_smt_041", 3, [0, 4, 1]),
        ("s2_t4_phys_0123", 4, [0, 1, 2, 3]),
        ("s2_t4_smt2c_0415", 4, [0, 4, 1, 5]),
    ]
    for name, nt, cpus in aff_specs:
        cfgs.append({
            "name": name,
            "sweep": "2_affinity_phys_vs_smt",
            "num_threads": nt,
            "interop_threads": 1,
            "affinity_cpus": cpus,
            "env": {"OMP_NUM_THREADS": str(nt), "MKL_NUM_THREADS": str(nt)},
            "traj_runs": 4,
            "const_runs": 20,
        })

    # Sweep 3: OpenMP configuration independently (t=4, interop=1, default OS sched affinity)
    omp_specs = [
        ("s3_omp_passive", {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OMP_WAIT_POLICY": "PASSIVE"}),
        ("s3_omp_active", {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OMP_WAIT_POLICY": "ACTIVE"}),
        ("s3_omp_bind_spread_cores", {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OMP_PROC_BIND": "spread", "OMP_PLACES": "cores"}),
        ("s3_omp_bind_close_cores", {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}),
        ("s3_gomp_spin_0", {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "GOMP_SPINCOUNT": "0"}),
        ("s3_gomp_spin_inf", {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "GOMP_SPINCOUNT": "INFINITE"}),
    ]
    for name, env_d in omp_specs:
        cfgs.append({
            "name": name,
            "sweep": "3_openmp_config",
            "num_threads": 4,
            "interop_threads": 1,
            "affinity_cpus": None,
            "env": env_d,
            "traj_runs": 4,
            "const_runs": 20,
        })
    return cfgs


def print_row(r: dict) -> None:
    tq = r["trajectory"]["summary_ms"]
    cq = r["constant_kv_s16"]["summary_ms"]
    print(
        f"  {r['name']:26s} | traj mean={tq['mean']:6.2f} med={tq['median']:6.2f} p95={tq['p95']:6.2f} "
        f"min={tq['min']:6.2f} std={tq['std']:5.2f} | S16 med={cq['median']:6.2f} | "
        f"BW={r['trajectory']['effective_linear_bw_gbps_median']:5.2f} GB/s | "
        f"csw_nv={r['trajectory']['nonvoluntary_ctxt_switches']:4d} | exact={r['correctness']['bit_exact_bf16']}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["micro-worker", "e2e-worker", "sweeps123", "combined", "e2e"], required=True)
    p.add_argument("--cfg-json", type=str, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--configs-file", type=Path, default=None)
    p.add_argument("--interleave", action="store_true")
    args = p.parse_args()

    EXP11_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = EXP11_DIR / "candA_runs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "micro-worker":
        cfg = json.loads(args.cfg_json)
        res = run_micro_worker(cfg)
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "e2e-worker":
        cfg = json.loads(args.cfg_json)
        res = run_e2e_worker(cfg)
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "sweeps123":
        results = []
        cfgs = build_sweeps_123()
        print(f"Running Sweeps 1-3 ({len(cfgs)} isolated subprocess configs)...", flush=True)
        for idx, cfg in enumerate(cfgs):
            out_p = tmp_dir / f"{cfg['name']}.json"
            r = spawn_worker("micro-worker", cfg, out_p)
            results.append(r)
            print_row(r)
            if idx + 1 < len(cfgs):
                time.sleep(1.5)
        out_all = EXP11_DIR / "exp11_candidate_a_sweeps123.json"
        out_all.write_text(json.dumps({"script_sha256": sha256_file(Path(__file__).resolve()), "results": results}, indent=2))
        print(f"\nSaved -> {out_all}", flush=True)
        return

    if args.mode == "combined":
        cfgs = json.loads(args.configs_file.read_text())
        results = []
        print(f"Running Sweep 4 Combined Configs ({len(cfgs)} isolated subprocesses)...", flush=True)
        for idx, cfg in enumerate(cfgs):
            out_p = tmp_dir / f"{cfg['name']}.json"
            r = spawn_worker("micro-worker", cfg, out_p)
            results.append(r)
            print_row(r)
            if idx + 1 < len(cfgs):
                time.sleep(1.5)
        out_all = args.out_json or (EXP11_DIR / "exp11_candidate_a_combined.json")
        out_all.write_text(json.dumps({"script_sha256": sha256_file(Path(__file__).resolve()), "results": results}, indent=2))
        print(f"\nSaved -> {out_all}", flush=True)
        return

    if args.mode == "e2e":
        cfgs = json.loads(args.configs_file.read_text())
        all_runs = []
        by_name: dict[str, list[dict]] = {c["name"]: [] for c in cfgs}
        schedule: list[tuple[dict, int]] = []
        if args.interleave:
            max_reps = max(int(c.get("repeats", 3)) for c in cfgs)
            for r_i in range(1, max_reps + 1):
                order = cfgs if (r_i % 2 == 1) else list(reversed(cfgs))
                for cfg in order:
                    if r_i <= int(cfg.get("repeats", 3)):
                        schedule.append((cfg, r_i))
        else:
            for cfg in cfgs:
                for r_i in range(1, int(cfg.get("repeats", 3)) + 1):
                    schedule.append((cfg, r_i))

        print(f"\n=== E2E Suite ({len(schedule)} isolated subprocesses, interleave={args.interleave}) ===", flush=True)
        for idx, (cfg, r_i) in enumerate(schedule):
            c_run = dict(cfg, run_idx=r_i)
            out_p = tmp_dir / f"e2e_{cfg['name']}_r{r_i}.json"
            r = spawn_worker("e2e-worker", c_run, out_p)
            by_name[cfg["name"]].append(r)
            all_runs.append(r)
            d = r["decode"]
            print(
                f"  [{idx+1}/{len(schedule)}] {cfg['name']} r{r_i}: frame_mean={d['frame_ms']['mean']:.2f}ms "
                f"(med={d['frame_ms']['median']:.2f}ms), AD={d['audio_decoder_ms_per_frame']:.2f}ms "
                f"(med={d['audio_decoder_q_ms']['median']:.2f}ms, BW={d['audio_decoder_effective_linear_bw_gbps_median']:.2f}GB/s), "
                f"csw_nv={d['nonvoluntary_ctxt_switches']}, parity={r['parity']['exact_all_codebook_matches']}/{r['parity']['total_codebook_entries']}, "
                f"wav_exact={r['audio_validation']['wav_file_exact_vs_step4b']}, tot={r['total_runtime_s']:.2f}s",
                flush=True,
            )
            if idx + 1 < len(schedule):
                time.sleep(1.5)

        summaries = {}
        for cfg in cfgs:
            rep_runs = by_name[cfg["name"]]
            summaries[cfg["name"]] = {
                "runs": len(rep_runs),
                "decode_frame_mean_ms": stats_summary([x["decode"]["frame_ms"]["mean"] for x in rep_runs]),
                "decode_frame_median_ms": stats_summary([x["decode"]["frame_ms"]["median"] for x in rep_runs]),
                "audio_decoder_mean_ms": stats_summary([x["decode"]["audio_decoder_ms_per_frame"] for x in rep_runs]),
                "audio_decoder_median_ms": stats_summary([x["decode"]["audio_decoder_q_ms"]["median"] for x in rep_runs]),
                "backbone_and_other_ms": stats_summary([x["decode"]["backbone_and_other_ms_per_frame"] for x in rep_runs]),
                "nonvoluntary_ctxt_switches": stats_summary([float(x["decode"]["nonvoluntary_ctxt_switches"]) for x in rep_runs]),
                "total_runtime_s": stats_summary([x["total_runtime_s"] for x in rep_runs]),
            }
        out_all = args.out_json or (EXP11_DIR / "exp11_candidate_a_e2e.json")
        out_all.write_text(json.dumps({
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "summaries": summaries,
            "runs": all_runs,
        }, indent=2))
        print(f"\nSaved -> {out_all}", flush=True)


if __name__ == "__main__":
    main()
