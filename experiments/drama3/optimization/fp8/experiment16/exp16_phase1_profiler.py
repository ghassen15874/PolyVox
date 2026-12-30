"""Experiment 16 — Phase 1: Strictly Read-Only Production Bottleneck Profiler.

Profiles the promoted production engine `PromotedDrama3Engine` (`src/drama3_optimized_engine.py`)
without altering production code, runtime settings, worker counts, or cache capacity.

Two isolated subprocess modes:
  - `--mode unperturbed`: Exact uninstrumented timing of every phase + Prefill tower weight
    preadv load split, per-frame AR metrics, /proc/vmstat, diskstats, /proc/stat, and
    off-core 200 ms nvidia-smi / CPU freq / temp / meminfo monitoring.
  - `--mode cuda-trace`: Non-blocking CUDA Event instrumentation (events queried strictly at
    phase/frame end synchronization) breaking down Prefill & AR Decode GPU compute (`dense`
    vs `dequant` vs `swiglu` vs `maybe_admit` D2D), H2D DMA (`copy_stream`), Prefill mask
    CPU prep, and all 40-layer AR Decode latency distributions (`L00..L39`, linear vs GQA).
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
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP16_DIR = REPO_ROOT / "experiments" / "optimization" / "experiment16"
RUN_DIR = EXP16_DIR / "runs"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
PROMPT_TEXT = "Hello world!"

sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {"reads": int(parts[3]), "sectors": int(parts[5]), "io_ms": int(parts[12])}
    return {"reads": 0, "sectors": 0, "io_ms": 0}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    reads = max(0, b["reads"] - a["reads"])
    sectors = max(0, b["sectors"] - a["sectors"])
    return {
        "reads": reads,
        "read_mib": (sectors * 512.0) / (1024.0 ** 2),
        "io_busy_ms": max(0, b["io_ms"] - a["io_ms"]),
    }


def read_vmstat_subset() -> dict[str, int]:
    keys = {"pgfault", "pgmajfault", "pswpin", "pswpout", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in keys:
            out[k] = int(v)
    return out


def diff_dict(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in a}


def read_proc_stat_cpu() -> dict[str, int]:
    fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in fields]
    return {"user": vals[0] + vals[1], "system": vals[2], "idle": vals[3], "iowait": vals[4], "total": sum(vals)}


def diff_proc_stat_pct(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    dt = max(1, b["total"] - a["total"])
    return {
        "user_pct": round(100.0 * (b["user"] - a["user"]) / dt, 2),
        "system_pct": round(100.0 * (b["system"] - a["system"]) / dt, 2),
        "iowait_pct": round(100.0 * (b["iowait"] - a["iowait"]) / dt, 2),
        "idle_pct": round(100.0 * (b["idle"] - a["idle"]) / dt, 2),
    }


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr, ddof=1)), 3) if arr.size > 1 else 0.0,
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


class HostGpuBackgroundMonitor:
    """Samples GPU nvidia-smi off-core (CPU 7) + CPU freq/temp/meminfo at 200 ms."""

    def __init__(self, t0: float, csv_log: Path) -> None:
        self.t0 = t0
        self.csv_log = csv_log
        self.samples: list[dict] = []
        self.markers: list[dict] = []
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def mark(self, name: str) -> None:
        self.markers.append({"phase": name, "t_s": round(time.perf_counter() - self.t0, 4)})

    def start(self) -> None:
        from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

        cmd = [
            "taskset",
            "-c",
            "7",
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu,utilization.memory,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
            "-lms",
            "200",
        ]
        self._f = open(self.csv_log, "w")
        self._proc = subprocess.Popen(cmd, stdout=self._f, stderr=subprocess.DEVNULL, text=True)

        def loop() -> None:
            while not self._stop.is_set():
                ts = time.perf_counter() - self.t0
                mi = read_meminfo()
                self.samples.append(
                    {
                        "t_s": round(ts, 3),
                        "cpu_freq_mean_mhz": round(float(np.mean(read_cpu_freqs_mhz())), 1),
                        "pkg_temp_c": read_pkg_temp_c(),
                        "mem_avail_mib": round(mi["MemAvailable"], 1),
                        "cached_mib": round(mi["Cached"], 1),
                        "swap_used_mib": round(mi["SwapUsed"], 1),
                    }
                )
                self._stop.wait(0.2)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if hasattr(self, "_f"):
            self._f.close()

        gpu_rows = []
        if self.csv_log.exists():
            for line in self.csv_log.read_text().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 9:
                    try:
                        gpu_rows.append(
                            {
                                "gpu_util_pct": float(parts[1]),
                                "mem_util_pct": float(parts[2]),
                                "gfx_mhz": float(parts[3]),
                                "mem_mhz": float(parts[4]),
                                "gpu_temp_c": float(parts[5]),
                                "power_w": float(parts[6]),
                                "pcie_gen": int(parts[7]),
                                "pcie_width": int(parts[8]),
                            }
                        )
                    except ValueError:
                        pass
        return {
            "markers": self.markers,
            "host_samples": self.samples,
            "gpu_samples": gpu_rows,
        }


def run_unperturbed() -> dict:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import collect_lockless_worker_telemetry
    from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

    apply_accepted_cpu_runtime()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    t_g0 = time.perf_counter()
    bg = HostGpuBackgroundMonitor(t_g0, EXP16_DIR / "exp16_nvsmi.csv")
    bg.start()
    bg.mark("init_start")

    mi_init0 = read_meminfo()
    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False)
    torch.cuda.synchronize(engine.device)
    engine_init_s = time.perf_counter() - t_init0

    # Measure CPU weight preadv loads inside prefill_tower cleanly without changing order
    cpu_load_stats = {"calls": 0, "bytes": 0, "preadv_s": 0.0}
    orig_read_cpu = engine.reader.read_tensor_cpu

    def timed_read_cpu(name: str) -> torch.Tensor:
        t0 = time.perf_counter()
        t = orig_read_cpu(name)
        cpu_load_stats["preadv_s"] += time.perf_counter() - t0
        cpu_load_stats["calls"] += 1
        cpu_load_stats["bytes"] += int(t.numel() * t.element_size())
        return t

    engine.reader.read_tensor_cpu = timed_read_cpu  # type: ignore[method-assign]

    bg.mark("prefill_backbone_start")
    t0 = time.perf_counter()
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)
    monitor.check_safety("prefill_start")

    # Prefill Backbone
    dk_pf0 = read_diskstats()
    vm_pf0 = read_vmstat_subset()
    cpu_pf0 = read_proc_stat_cpu()
    t_pf_bb0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    prefill_backbone_s = time.perf_counter() - t_pf_bb0
    dk_pf_bb1 = read_diskstats()
    vm_pf_bb1 = read_vmstat_subset()
    cpu_pf_bb1 = read_proc_stat_cpu()
    bb_dense_load_stats = dict(cpu_load_stats)
    cpu_load_stats = {"calls": 0, "bytes": 0, "preadv_s": 0.0}

    pf_bb_wt = collect_lockless_worker_telemetry(engine)
    pf_bb_cache = {
        "hits": int(engine.vram_cache.hits),
        "misses": int(engine.vram_cache.misses),
        "evictions": int(engine.vram_cache.evictions),
        "rejections": int(engine.vram_cache.admission_rejections),
        "admissions": int(engine.vram_cache.admissions),
        "resident": int(engine.vram_cache.resident_count()),
    }
    pf_bb_io_wait_s = float(engine.expert_io_wait_s)
    pf_bb_h2d_mib = float(engine.bytes_h2d / (1024.0 ** 2))
    pf_bb_enq_s = float(engine.expert_compute_enqueue_s)

    # Prefill Tower
    bg.mark("prefill_tower_start")
    t_pf_tw0 = time.perf_counter()
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    prefill_tower_s = time.perf_counter() - t_pf_tw0
    dk_pf_tw1 = read_diskstats()
    vm_pf_tw1 = read_vmstat_subset()
    prefill_total_s = time.perf_counter() - t_pf_bb0

    # Frame 0
    bg.mark("frame0_start")
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    t_f0 = time.perf_counter()
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    frame0_s = time.perf_counter() - t_f0
    del h_all

    # Reset AR counters cleanly
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_promoted_stats(clear_prefill=False)
    prev_worker_n = 0
    prev_worker_cpu = 0.0
    prev_io_w = 0.0
    prev_enq = 0.0
    prev_top_s = 0.0
    prev_ad = 0.0
    prev_hits = 0
    prev_misses = 0
    prev_h2d = 0
    prev_ooo = 0
    prev_ooo_l = 0
    prev_slot_w = 0

    bg.mark("ar_loop_start")
    t_ar0 = time.perf_counter()
    dk_ar0 = read_diskstats()
    vm_ar0 = read_vmstat_subset()
    cpu_ar0 = read_proc_stat_cpu()
    ru_ar0 = resource.getrusage(resource.RUSAGE_SELF)

    generated = []
    per_frame = []
    pos = n_prompt

    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        dk0 = read_diskstats()
        vm0 = read_vmstat_subset()
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        tf0 = time.perf_counter()

        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
        t_bb_end = time.perf_counter()

        freq_pre_ad = read_cpu_freqs_mhz()
        temp_pre_ad = read_pkg_temp_c()

        cur_frame = engine.decode_frame(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        torch.cuda.synchronize(engine.device)
        tf1 = time.perf_counter()

        freq_post_ad = read_cpu_freqs_mhz()
        temp_post_ad = read_pkg_temp_c()
        dk1 = read_diskstats()
        vm1 = read_vmstat_subset()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)

        wt = collect_lockless_worker_telemetry(engine)
        q_sl = wt["queue_waits_ms"][prev_worker_n:]
        e_sl = wt["io_execs_ms"][prev_worker_n:]
        prev_worker_n = len(wt["queue_waits_ms"])

        dk_f = diff_diskstats(dk0, dk1)
        vm_f = diff_dict(vm0, vm1)
        cpu_f = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)

        per_frame.append(
            {
                "frame_idx": fidx,
                "pos_int": pos,
                "frame_wall_ms": round((tf1 - tf0) * 1000.0, 3),
                "backbone_wall_ms": round((t_bb_end - tf0) * 1000.0, 3),
                "ad_internal_ms": round((engine.audio_decoder_s - prev_ad) * 1000.0, 3),
                "expert_io_wait_ms": round((engine.expert_io_wait_s - prev_io_w) * 1000.0, 3),
                "expert_enqueue_ms": round((engine.expert_compute_enqueue_s - prev_enq) * 1000.0, 3),
                "top_idx_sync_ms": round((engine.top_idx_sync_s - prev_top_s) * 1000.0, 3),
                "worker_cpu_ms": round(wt["worker_cpu_ms"] - prev_worker_cpu, 3),
                "cache_hits": int(engine.vram_cache.hits - prev_hits),
                "cache_misses": int(engine.vram_cache.misses - prev_misses),
                "h2d_mib": round((engine.bytes_h2d - prev_h2d) / (1024.0 ** 2), 2),
                "ooo_before_idx0": int(engine.ooo_dispatched_before_idx0 - prev_ooo),
                "layers_with_ooo": int(engine.layers_with_ooo - prev_ooo_l),
                "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits - prev_slot_w),
                "nvme_read_mib": round(dk_f["read_mib"], 2),
                "nvme_busy_ms": int(dk_f["io_busy_ms"]),
                "os_cache_hits_lt_0_5ms": int(sum(1 for x in e_sl if x < 0.5)),
                "preadv_exec_mean_ms": round(float(np.mean(e_sl)), 3) if e_sl else 0.0,
                "preadv_exec_p95_ms": round(float(np.percentile(e_sl, 95)), 3) if e_sl else 0.0,
                "queue_wait_mean_ms": round(float(np.mean(q_sl)), 3) if q_sl else 0.0,
                "active_cores": round(cpu_f / max(1e-6, tf1 - tf0), 3),
                "freq_pre_ad_mhz": round(float(np.mean(freq_pre_ad)), 1),
                "freq_post_ad_mhz": round(float(np.mean(freq_post_ad)), 1),
                "temp_pre_ad_c": temp_pre_ad,
                "temp_post_ad_c": temp_post_ad,
                "pgmajfault": int(vm_f["pgmajfault"]),
                "pswpout": int(vm_f["pswpout"]),
            }
        )

        prev_worker_cpu = wt["worker_cpu_ms"]
        prev_io_w = engine.expert_io_wait_s
        prev_enq = engine.expert_compute_enqueue_s
        prev_top_s = engine.top_idx_sync_s
        prev_ad = engine.audio_decoder_s
        prev_hits = engine.vram_cache.hits
        prev_misses = engine.vram_cache.misses
        prev_h2d = engine.bytes_h2d
        prev_ooo = engine.ooo_dispatched_before_idx0
        prev_ooo_l = engine.layers_with_ooo
        prev_slot_w = engine.pinned_slot_sync_waits

        engine.check_vram_guard(f"exp16_u_f{fidx}")
        monitor.check_safety(f"exp16_u_f{fidx}")
        pos += 1

    ar_loop_s = time.perf_counter() - t_ar0
    ru_ar1 = resource.getrusage(resource.RUSAGE_SELF)
    dk_ar1 = read_diskstats()
    vm_ar1 = read_vmstat_subset()
    cpu_ar1 = read_proc_stat_cpu()
    natural_eos = int(cur_frame[0, 0].item()) == engine.eos_token_id
    ar_h2d_total_mib = float(engine.bytes_h2d / (1024.0 ** 2))
    ar_cache_stats = {
        "hits": int(engine.vram_cache.hits),
        "misses": int(engine.vram_cache.misses),
        "evictions": int(engine.vram_cache.evictions),
        "rejections": int(engine.vram_cache.admission_rejections),
        "admissions": int(engine.vram_cache.admissions),
    }

    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024.0 ** 2)
    peak_ar_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024.0 ** 2)

    bg.mark("cleanup_dac_start")
    t_c0 = time.perf_counter()
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()
    cleanup_s = time.perf_counter() - t_c0

    frames_t = torch.stack(generated, dim=0)
    wav_path = RUN_DIR / "exp16_unperturbed.wav"
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")

    t_dl0 = time.perf_counter()
    codec, _, _, _ = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    torch.cuda.synchronize(0)
    dac_load_s = time.perf_counter() - t_dl0

    t_dv0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_vocode_s = time.perf_counter() - t_dv0
    sr = int(codec.sample_rate)

    t_w0 = time.perf_counter()
    sf.write(str(wav_path), audio, sr)
    wav_write_s = time.perf_counter() - t_w0
    total_e2e_s = time.perf_counter() - t0
    bg.mark("done")

    bg_res = bg.stop()
    mi_end = read_meminfo()
    mem_sum = monitor.summary()
    peak_rss_mib = max(float(mem_sum["peak_proc_rss_mib"]), proc.memory_info().rss / (1024.0 ** 2))

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    ref_sha = sha256_file(DATA_DIR / "step4b_160_hello.wav")
    cur_sha = sha256_file(wav_path)

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    dk_pf_bb = diff_diskstats(dk_pf0, dk_pf_bb1)
    dk_pf_tw = diff_diskstats(dk_pf_bb1, dk_pf_tw1)
    dk_ar = diff_diskstats(dk_ar0, dk_ar1)

    return {
        "summary": {
            "engine_init_s": round(engine_init_s, 4),
            "prefill_backbone_s": round(prefill_backbone_s, 4),
            "prefill_tower_s": round(prefill_tower_s, 4),
            "prefill_total_s": round(prefill_total_s, 4),
            "frame0_s": round(frame0_s, 4),
            "ar_loop_s": round(ar_loop_s, 4),
            "cleanup_s": round(cleanup_s, 4),
            "dac_load_s": round(dac_load_s, 4),
            "dac_vocode_s": round(dac_vocode_s, 4),
            "wav_write_s": round(wav_write_s, 4),
            "total_generate_e2e_s": round(total_e2e_s, 4),
            "generated_frames": int(frames_t.shape[0]),
            "natural_eos": natural_eos,
            "audio_duration_s": round(len(audio) / sr, 6),
        },
        "prefill_breakdown": {
            "backbone_s": round(prefill_backbone_s, 4),
            "backbone_dense_tensors_loaded": bb_dense_load_stats["calls"],
            "backbone_dense_bytes_mib": round(bb_dense_load_stats["bytes"] / (1024**2), 2),
            "backbone_dense_preadv_s": round(bb_dense_load_stats["preadv_s"], 4),
            "nvme_backbone": dk_pf_bb,
            "nvme_eff_gbps_backbone": round((dk_pf_bb["read_mib"] * 1024**2 / max(1e-3, dk_pf_bb["io_busy_ms"] * 1e-3)) / 1e9, 3),
            "io_wait_s": round(pf_bb_io_wait_s, 4),
            "h2d_mib": round(pf_bb_h2d_mib, 2),
            "enqueue_s": round(pf_bb_enq_s, 4),
            "worker_exec_total_s": round(sum(pf_bb_wt["io_execs_ms"]) / 1000.0, 4),
            "worker_exec_ms": stats_summary(pf_bb_wt["io_execs_ms"]),
            "worker_queue_wait_ms": stats_summary(pf_bb_wt["queue_waits_ms"]),
            "worker_os_cache_hits_lt_0_5ms": int(sum(1 for x in pf_bb_wt["io_execs_ms"] if x < 0.5)),
            "worker_cpu_s": round(pf_bb_wt["worker_cpu_ms"] / 1000.0, 4),
            "cache_stats": pf_bb_cache,
            "cpu_stat_pct": diff_proc_stat_pct(cpu_pf0, cpu_pf_bb1),
            "vmstat_backbone_diff": diff_dict(vm_pf0, vm_pf_bb1),
            "tower_s": round(prefill_tower_s, 4),
            "tower_preadv_weight_load_s": round(cpu_load_stats["preadv_s"], 4),
            "tower_cpu_compute_plus_alloc_s": round(prefill_tower_s - cpu_load_stats["preadv_s"], 4),
            "tower_tensors_loaded": cpu_load_stats["calls"],
            "tower_bytes_loaded_mib": round(cpu_load_stats["bytes"] / (1024**2), 2),
            "nvme_tower": dk_pf_tw,
            "vmstat_tower_diff": diff_dict(vm_pf_bb1, vm_pf_tw1),
        },
        "ar_breakdown": {
            "ar_loop_s": round(ar_loop_s, 4),
            "frame_wall_ms": stats_summary([x["frame_wall_ms"] for x in per_frame]),
            "backbone_wall_ms": stats_summary([x["backbone_wall_ms"] for x in per_frame]),
            "ad_internal_ms": stats_summary([x["ad_internal_ms"] for x in per_frame]),
            "expert_io_wait_ms": stats_summary([x["expert_io_wait_ms"] for x in per_frame]),
            "expert_enqueue_ms": stats_summary([x["expert_enqueue_ms"] for x in per_frame]),
            "top_idx_sync_ms": stats_summary([x["top_idx_sync_ms"] for x in per_frame]),
            "nvme_ar": dk_ar,
            "nvme_per_frame_mib": round(dk_ar["read_mib"] / max(1, len(per_frame)), 2),
            "nvme_eff_gbps": round((dk_ar["read_mib"] * 1024**2 / max(1e-3, dk_ar["io_busy_ms"] * 1e-3)) / 1e9, 3),
            "h2d_total_mib": round(ar_h2d_total_mib, 2),
            "h2d_per_frame_mib": round(ar_h2d_total_mib / max(1, len(per_frame)), 2),
            "cache_stats": ar_cache_stats,
            "ooo_total_before_idx0": sum(x["ooo_before_idx0"] for x in per_frame),
            "ooo_layers_total": sum(x["layers_with_ooo"] for x in per_frame),
            "active_cores_mean": round(((ru_ar1.ru_utime - ru_ar0.ru_utime) + (ru_ar1.ru_stime - ru_ar0.ru_stime)) / ar_loop_s, 3),
            "cpu_stat_pct": diff_proc_stat_pct(cpu_ar0, cpu_ar1),
            "vmstat_diff": diff_dict(vm_ar0, vm_ar1),
            "per_frame": per_frame,
        },
        "resource_pressure": {
            "mem_init_mib": {k: round(v, 1) for k, v in mi_init0.items()},
            "mem_end_mib": {k: round(v, 1) for k, v in mi_end.items()},
            "min_avail_ram_mib": round(float(mem_sum["min_ram_available_mib"]), 1),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "peak_ar_alloc_mib": round(peak_ar_alloc_mib, 2),
            "peak_ar_reserved_mib": round(peak_ar_reserved_mib, 2),
            "gpu_monitor": {
                "samples_n": len(bg_res["gpu_samples"]),
                "gpu_util_pct": stats_summary([x["gpu_util_pct"] for x in bg_res["gpu_samples"]]) if bg_res["gpu_samples"] else {},
                "mem_util_pct": stats_summary([x["mem_util_pct"] for x in bg_res["gpu_samples"]]) if bg_res["gpu_samples"] else {},
                "gfx_mhz": stats_summary([x["gfx_mhz"] for x in bg_res["gpu_samples"]]) if bg_res["gpu_samples"] else {},
                "power_w": stats_summary([x["power_w"] for x in bg_res["gpu_samples"]]) if bg_res["gpu_samples"] else {},
                "gpu_temp_c": stats_summary([x["gpu_temp_c"] for x in bg_res["gpu_samples"]]) if bg_res["gpu_samples"] else {},
            },
            "host_samples": bg_res["host_samples"],
            "markers": bg_res["markers"],
        },
        "parity": {
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "tokens_total": int(ref_frames.numel()),
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
            "wav_sha256": cur_sha,
            "wav_sha256_exact": cur_sha == ref_sha,
            "has_nan": bool(np.isnan(audio).any()),
            "has_inf": bool(np.isinf(audio).any()),
            "rvq_min": int(codes_cpu.min().item()) if False else int(frames_t[:, 1:].min().item()),
            "rvq_max": int(frames_t[:, 1:].max().item()),
        },
    }


def run_cuda_trace() -> dict:
    """Non-blocking CUDA-Event GPU sub-stage & 40-layer breakdown across Prefill & AR Decode."""
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from src.inference import (
        Drama3State,
        RAS_WINDOW_FRAMES,
        apply_partial_rope_neox,
        dequantize_fp8_blockwise,
        rms_norm_gated,
        rms_norm_zero_centered,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )
    from experiments.optimization.async_io.direct_pread_async_engine import EXPERT_TOTAL_BYTES

    apply_accepted_cpu_runtime()

    class CudaTracePromotedEngine(PromotedDrama3Engine):
        def __init__(self, model_dir: Path) -> None:
            super().__init__(model_dir=model_dir, audit_events=True)
            self.layer_records: list[dict] = []
            self._cur_phase = "prefill"

        @torch.no_grad()
        def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
            tl0 = time.perf_counter()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_dense_end = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            default_stream = torch.cuda.current_stream(self.device)
            ev_s.record(default_stream)

            p = f"model.language_model.layers.{lid}"
            eps = float(self.tc["rms_norm_eps"])
            lt = self.tc["layer_types"][lid]

            w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
            residual = x
            h = rms_norm_zero_centered(x, w_in_norm, eps)
            del w_in_norm

            bsz, seq_len, _ = h.shape
            if lt == "linear_attention":
                in_qkv = self._get_dense_gpu(f"{p}.linear_attn.in_proj_qkv.weight")
                in_z = self._get_dense_gpu(f"{p}.linear_attn.in_proj_z.weight")
                in_b = self._get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight")
                in_a = self._get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight")
                conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
                dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
                a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
                g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")
                out_proj = self._get_dense_gpu(f"{p}.linear_attn.out_proj.weight")

                mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
                z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
                b = F.linear(h, in_b)
                a = F.linear(h, in_a)
                conv_state = state.conv_states[lid]
                pos_gt0 = (seq_len == 1) and ((self._cur_decode_pos > 0) if (self._use_cpu_pos and self._cur_decode_pos is not None) else (int(positions[0].item()) > 0))
                if pos_gt0:
                    cat_qkv = torch.cat([conv_state, mixed_qkv], dim=-1).to(conv_w.dtype)
                    conv_state.copy_(cat_qkv[:, :, -conv_state.shape[-1] :])
                    mixed_qkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=conv_w.shape[0])[:, :, -1:])
                else:
                    k_dim = conv_state.shape[-1]
                    conv_state.copy_(F.pad(mixed_qkv, (max(0, k_dim - seq_len), 0))[:, :, -k_dim:])
                    mixed_qkv = F.silu(
                        F.conv1d(mixed_qkv.to(conv_w.dtype), conv_w.unsqueeze(1), None, padding=k_dim - 1, groups=conv_w.shape[0])[:, :, :seq_len]
                    )
                mixed_qkv = mixed_qkv.transpose(1, 2)
                key_dim = self.tc["linear_num_key_heads"] * self.tc["linear_key_head_dim"]
                val_dim = self.tc["linear_num_value_heads"] * self.tc["linear_value_head_dim"]
                q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, val_dim], dim=-1)
                q = q.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
                k = k.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
                v = v.reshape(bsz, seq_len, self.tc["linear_num_value_heads"], self.tc["linear_value_head_dim"])
                n_rep = self.tc["linear_num_value_heads"] // self.tc["linear_num_key_heads"]
                q = q.repeat_interleave(n_rep, dim=2)
                k = k.repeat_interleave(n_rep, dim=2)
                beta = b.sigmoid()
                g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
                if seq_len == 1:
                    core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
                else:
                    core_out, new_rec = torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state.recurrent_states[lid])
                state.recurrent_states[lid].copy_(new_rec)
                core_out = rms_norm_gated(
                    core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                    g_norm_w,
                    z.reshape(-1, self.tc["linear_value_head_dim"]),
                    eps,
                ).reshape(bsz, seq_len, -1)
                attn_out = F.linear(core_out, out_proj)
                del mixed_qkv, z, b, a, q, k, v, core_out
            else:
                q_w = self._get_dense_gpu(f"{p}.self_attn.q_proj.weight")
                k_w = self._get_dense_gpu(f"{p}.self_attn.k_proj.weight")
                v_w = self._get_dense_gpu(f"{p}.self_attn.v_proj.weight")
                o_w = self._get_dense_gpu(f"{p}.self_attn.o_proj.weight")
                qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
                kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
                n_heads, n_kv, hd = self.tc["num_attention_heads"], self.tc["num_key_value_heads"], self.tc["head_dim"]
                q_states, gate = torch.chunk(F.linear(h, q_w).view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
                gate = gate.reshape(bsz, seq_len, -1)
                q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
                k_states = rms_norm_zero_centered(F.linear(h, k_w).view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
                v_states = F.linear(h, v_w).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
                cos, sin = self._backbone_rope(positions)
                q_states, k_states = apply_partial_rope_neox(q_states, k_states, cos, sin)
                if lid in state.backbone_kv:
                    pk, pv = state.backbone_kv[lid]
                    k_states = torch.cat([pk, k_states], dim=2)
                    v_states = torch.cat([pv, v_states], dim=2)
                state.backbone_kv[lid] = (k_states, v_states)
                k_rep = k_states.repeat_interleave(n_heads // n_kv, dim=1)
                v_rep = v_states.repeat_interleave(n_heads // n_kv, dim=1)
                attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=(seq_len > 1))
                attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
                attn_out = F.linear(attn_out, o_w)
                del q_states, k_states, v_states, k_rep, v_rep, gate

            x = residual + attn_out
            del residual, attn_out

            post_norm_w = self._get_dense_gpu(f"{p}.post_attention_layernorm.weight")
            residual = x
            h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
            gate_w = self._get_dense_gpu(f"{p}.mlp.gate.weight")
            router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
            top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
            del router_probs

            se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
                F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
                * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
                self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
            )
            ev_dense_end.record(default_stream)

            exp_acc = torch.zeros_like(h_mlp)
            assert self.executor is not None and self.copy_stream is not None
            deq_evs, swi_evs, adm_evs = [], [], []
            io_wait_layer_s = 0.0
            top_sync_layer_s = 0.0
            mask_prep_cpu_s = 0.0
            hits_cnt = 0
            misses_cnt = 0

            if seq_len == 1:
                tt0 = time.perf_counter()
                eids = top_idx[0].tolist()
                top_sync_layer_s = time.perf_counter() - tt0
                self.top_idx_sync_s += top_sync_layer_s

                top_w_1d, h_mlp_1d, exp_acc_1d = top_w[0], h_mlp[0], exp_acc[0]
                cached_items, miss_eids = [], []
                for k_pos, eid in enumerate(eids):
                    view = self.vram_cache.lookup((lid, eid))
                    if view is not None:
                        cached_items.append((k_pos, eid, view))
                    else:
                        miss_eids.append((k_pos, eid))
                hits_cnt, misses_cnt = len(cached_items), len(miss_eids)

                miss_items = []
                for k_pos, eid in miss_eids:
                    slot = self._acquire_pinned_slot_syncfree()
                    ep = f"{p}.mlp.experts.{eid}"
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                    self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                    miss_items.append((k_pos, eid, fut, slot))

                cur_in_1 = h_mlp_1d.unsqueeze(0)
                for k_pos, _, view in cached_items:
                    dq0, dq1, sw1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    dq0.record(default_stream)
                    wg = dequantize_fp8_blockwise(view.gw, view.gs)
                    wu = dequantize_fp8_blockwise(view.uw, view.us)
                    wd = dequantize_fp8_blockwise(view.dw, view.ds)
                    dq1.record(default_stream)
                    co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                    self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                    sw1.record(default_stream)
                    deq_evs.append((dq0, dq1))
                    swi_evs.append((dq1, sw1))

                m = len(miss_items)
                if m > 0:
                    pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
                    while pending:
                        t_io = time.perf_counter()
                        done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                        dt_io = time.perf_counter() - t_io
                        io_wait_layer_s += dt_io
                        self.expert_io_wait_s += dt_io

                        for idx in sorted(pending.pop(f) for f in done):
                            k_pos, eid, fut, pin_slot = miss_items[idx]
                            fut.result()
                            gslot = self.gpu_slots[idx]
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.slot_compute_done[idx])
                                ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                ce0.record(self.copy_stream)
                                gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                ce1.record(self.copy_stream)
                                self.copy_dma_events.append((ce0, ce1))
                                self.slot_copy_done[idx].record(self.copy_stream)
                                self._mark_pinned_slot_pending_copy(pin_slot)
                            self.bytes_h2d += EXPERT_TOTAL_BYTES
                            self.h2d_calls += 1
                            self.experts_loaded += 1

                            dq0, dq1, sw1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            default_stream.wait_event(self.slot_copy_done[idx])
                            dq0.record(default_stream)
                            wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                            wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                            wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                            dq1.record(default_stream)
                            co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                            self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                            sw1.record(default_stream)
                            deq_evs.append((dq0, dq1))
                            swi_evs.append((dq1, sw1))

                    for idx in range(m):
                        _, eid, _, pin_s = miss_items[idx]
                        ae0, ae1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        ae0.record(default_stream)
                        self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                        ae1.record(default_stream)
                        adm_evs.append((ae0, ae1))
                        self.slot_compute_done[idx].record(default_stream)
                        self.free_pinned.append(pin_s)

                for kp in range(len(eids)):
                    exp_acc_1d.add_(self.exp_slots_buf[kp])
            else:
                tm0 = time.perf_counter()
                expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
                hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                mask_prep_cpu_s += time.perf_counter() - tm0
                chunk_sz = self.n_miss_slots
                for c_start in range(0, len(hit_experts), chunk_sz):
                    chunk_eids = hit_experts[c_start : c_start + chunk_sz]
                    cached_p, miss_p = [], []
                    for eid in chunk_eids:
                        view = self.vram_cache.lookup((lid, eid))
                        if view is not None:
                            cached_p.append((eid, view))
                        else:
                            slot = self._acquire_pinned_slot_syncfree()
                            ep = f"{p}.mlp.experts.{eid}"
                            fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                            miss_p.append((eid, fut, slot))
                    hits_cnt += len(cached_p)
                    misses_cnt += len(miss_p)

                    for eid, view in cached_p:
                        dq0, dq1, sw1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        dq0.record(default_stream)
                        k_pos_t, tok_idx = torch.where(expert_mask[eid])
                        wg = dequantize_fp8_blockwise(view.gw, view.gs)
                        wu = dequantize_fp8_blockwise(view.uw, view.us)
                        wd = dequantize_fp8_blockwise(view.dw, view.ds)
                        dq1.record(default_stream)
                        cur_in = h_mlp[tok_idx]
                        cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd) * top_w[tok_idx, k_pos_t, None]
                        exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                        sw1.record(default_stream)
                        deq_evs.append((dq0, dq1))
                        swi_evs.append((dq1, sw1))
                        del cur_out

                    m = len(miss_p)
                    if m > 0:
                        pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                        chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m
                        while pending_p:
                            t_io = time.perf_counter()
                            done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                            dt_io = time.perf_counter() - t_io
                            io_wait_layer_s += dt_io
                            self.expert_io_wait_s += dt_io
                            for idx in sorted(pending_p.pop(f) for f in done_p):
                                eid, fut, pin_slot = miss_p[idx]
                                fut.result()
                                gslot = self.gpu_slots[idx]
                                with torch.cuda.stream(self.copy_stream):
                                    self.copy_stream.wait_event(self.slot_compute_done[idx])
                                    ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                    ce0.record(self.copy_stream)
                                    gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                    ce1.record(self.copy_stream)
                                    self.prefill_copy_dma_events.append((ce0, ce1))
                                    self.slot_copy_done[idx].record(self.copy_stream)
                                    self._mark_pinned_slot_pending_copy(pin_slot)
                                self.bytes_h2d += EXPERT_TOTAL_BYTES
                                self.h2d_calls += 1
                                self.experts_loaded += 1

                                dq0, dq1, sw1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                default_stream.wait_event(self.slot_copy_done[idx])
                                dq0.record(default_stream)
                                k_pos_t, tok_idx = torch.where(expert_mask[eid])
                                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                                dq1.record(default_stream)
                                cur_in = h_mlp[tok_idx]
                                cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd) * top_w[tok_idx, k_pos_t, None]
                                chunk_outs[idx] = (tok_idx, cur_out.to(exp_acc.dtype))
                                sw1.record(default_stream)
                                deq_evs.append((dq0, dq1))
                                swi_evs.append((dq1, sw1))

                        for idx in range(m):
                            eid, _, pin_s = miss_p[idx]
                            tok_idx, co_t = chunk_outs[idx]  # type: ignore[misc]
                            ae0, ae1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            ae0.record(default_stream)
                            exp_acc.index_add_(0, tok_idx, co_t)
                            self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                            ae1.record(default_stream)
                            adm_evs.append((ae0, ae1))
                            self.slot_compute_done[idx].record(default_stream)
                            self.free_pinned.append(pin_s)
                        del chunk_outs

            out = residual + (exp_acc + se_out).view_as(residual)
            ev_e.record(default_stream)
            self.layer_records.append(
                {
                    "phase": self._cur_phase,
                    "lid": lid,
                    "layer_type": lt,
                    "hits": hits_cnt,
                    "misses": misses_cnt,
                    "wall_ms": (time.perf_counter() - tl0) * 1000.0,
                    "io_wait_ms": io_wait_layer_s * 1000.0,
                    "top_sync_ms": top_sync_layer_s * 1000.0,
                    "mask_prep_cpu_ms": mask_prep_cpu_s * 1000.0,
                    "ev_s": ev_s,
                    "ev_dense_end": ev_dense_end,
                    "deq_evs": deq_evs,
                    "swi_evs": swi_evs,
                    "adm_evs": adm_evs,
                    "ev_e": ev_e,
                }
            )
            return out

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    engine = CudaTracePromotedEngine(MODEL_DIR)
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    t_pf0 = time.perf_counter()
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    pf_bb_wall_ms = (time.perf_counter() - t_pf0) * 1000.0

    # Collect prefill CUDA timings immediately after prefill sync
    pf_layers = []
    for rec in engine.layer_records:
        dense_ms = rec["ev_s"].elapsed_time(rec["ev_dense_end"])
        deq_ms = sum(a.elapsed_time(b) for a, b in rec["deq_evs"])
        swi_ms = sum(a.elapsed_time(b) for a, b in rec["swi_evs"])
        adm_ms = sum(a.elapsed_time(b) for a, b in rec["adm_evs"])
        tot_gpu_ms = dense_ms + deq_ms + swi_ms + adm_ms
        pf_layers.append(
            {
                "lid": rec["lid"],
                "layer_type": rec["layer_type"],
                "hits": rec["hits"],
                "misses": rec["misses"],
                "wall_ms": round(rec["wall_ms"], 3),
                "io_wait_ms": round(rec["io_wait_ms"], 3),
                "mask_prep_cpu_ms": round(rec["mask_prep_cpu_ms"], 3),
                "dense_gpu_ms": round(dense_ms, 3),
                "dequant_gpu_ms": round(deq_ms, 3),
                "swiglu_gpu_ms": round(swi_ms, 3),
                "admit_d2d_gpu_ms": round(adm_ms, 3),
                "total_gpu_ms": round(tot_gpu_ms, 3),
            }
        )
    pf_dma_ms = [float(a.elapsed_time(b)) for a, b in engine.prefill_copy_dma_events]
    engine.layer_records.clear()

    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    engine._cur_phase = "frame0"
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    del h_all
    engine.layer_records.clear()
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_promoted_stats(clear_prefill=False)

    engine._cur_phase = "decode"
    generated = []
    pos = n_prompt
    ar_layers_all = []
    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
        torch.cuda.synchronize(engine.device)

        for rec in engine.layer_records:
            dense_ms = rec["ev_s"].elapsed_time(rec["ev_dense_end"])
            deq_ms = sum(a.elapsed_time(b) for a, b in rec["deq_evs"])
            swi_ms = sum(a.elapsed_time(b) for a, b in rec["swi_evs"])
            adm_ms = sum(a.elapsed_time(b) for a, b in rec["adm_evs"])
            ar_layers_all.append(
                {
                    "frame_idx": fidx,
                    "lid": rec["lid"],
                    "layer_type": rec["layer_type"],
                    "hits": rec["hits"],
                    "misses": rec["misses"],
                    "wall_ms": round(rec["wall_ms"], 3),
                    "io_wait_ms": round(rec["io_wait_ms"], 3),
                    "top_sync_ms": round(rec["top_sync_ms"], 3),
                    "dense_gpu_ms": round(dense_ms, 3),
                    "dequant_gpu_ms": round(deq_ms, 3),
                    "swiglu_gpu_ms": round(swi_ms, 3),
                    "admit_d2d_gpu_ms": round(adm_ms, 3),
                    "total_gpu_ms": round(dense_ms + deq_ms + swi_ms + adm_ms, 3),
                }
            )
        engine.layer_records.clear()
        pos += 1

    ar_dma_ms = [float(a.elapsed_time(b)) for a, b in engine.copy_dma_events]
    frames_t = torch.stack(generated, dim=0)
    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    # Summarize prefill & decode distributions cleanly
    lin_layers = [x for x in ar_layers_all if x["layer_type"] == "linear_attention"]
    gqa_layers = [x for x in ar_layers_all if x["layer_type"] != "linear_attention"]
    nf = len(generated)

    per_lid_med = []
    for lid in range(40):
        sub = [x for x in ar_layers_all if x["lid"] == lid]
        per_lid_med.append(
            {
                "lid": lid,
                "layer_type": sub[0]["layer_type"],
                "wall_ms": stats_summary([s["wall_ms"] for s in sub]),
                "io_wait_ms": stats_summary([s["io_wait_ms"] for s in sub]),
                "top_sync_ms": stats_summary([s["top_sync_ms"] for s in sub]),
                "total_gpu_ms": stats_summary([s["total_gpu_ms"] for s in sub]),
                "hits_mean": round(float(np.mean([s["hits"] for s in sub])), 2),
            }
        )

    return {
        "parity": {
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "tokens_total": int(ref_frames.numel()),
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
        },
        "prefill_cuda_trace": {
            "prefill_backbone_wall_ms": round(pf_bb_wall_ms, 3),
            "sum_layer_wall_ms": round(sum(x["wall_ms"] for x in pf_layers), 3),
            "sum_io_wait_ms": round(sum(x["io_wait_ms"] for x in pf_layers), 3),
            "sum_mask_prep_cpu_ms": round(sum(x["mask_prep_cpu_ms"] for x in pf_layers), 3),
            "sum_dense_gpu_ms": round(sum(x["dense_gpu_ms"] for x in pf_layers), 3),
            "sum_dequant_gpu_ms": round(sum(x["dequant_gpu_ms"] for x in pf_layers), 3),
            "sum_swiglu_gpu_ms": round(sum(x["swiglu_gpu_ms"] for x in pf_layers), 3),
            "sum_admit_d2d_gpu_ms": round(sum(x["admit_d2d_gpu_ms"] for x in pf_layers), 3),
            "sum_total_gpu_ms": round(sum(x["total_gpu_ms"] for x in pf_layers), 3),
            "gpu_idle_pct_of_prefill_bb": round(100.0 * max(0.0, pf_bb_wall_ms - sum(x["total_gpu_ms"] for x in pf_layers)) / pf_bb_wall_ms, 2),
            "h2d_dma_count": len(pf_dma_ms),
            "h2d_dma_total_ms": round(sum(pf_dma_ms), 3),
            "h2d_dma_per_op_ms": stats_summary(pf_dma_ms),
            "layers": pf_layers,
        },
        "ar_cuda_trace": {
            "frames": nf,
            "layer_samples": len(ar_layers_all),
            "per_frame_sums_ms": {
                "layer_wall_mean_ms": round(sum(x["wall_ms"] for x in ar_layers_all) / nf, 3),
                "io_wait_mean_ms": round(sum(x["io_wait_ms"] for x in ar_layers_all) / nf, 3),
                "top_sync_mean_ms": round(sum(x["top_sync_ms"] for x in ar_layers_all) / nf, 3),
                "dense_gpu_mean_ms": round(sum(x["dense_gpu_ms"] for x in ar_layers_all) / nf, 3),
                "dequant_gpu_mean_ms": round(sum(x["dequant_gpu_ms"] for x in ar_layers_all) / nf, 3),
                "swiglu_gpu_mean_ms": round(sum(x["swiglu_gpu_ms"] for x in ar_layers_all) / nf, 3),
                "admit_d2d_gpu_mean_ms": round(sum(x["admit_d2d_gpu_ms"] for x in ar_layers_all) / nf, 3),
                "total_gpu_mean_ms": round(sum(x["total_gpu_ms"] for x in ar_layers_all) / nf, 3),
            },
            "ar_dma_count": len(ar_dma_ms),
            "ar_dma_total_per_f_ms": round(sum(ar_dma_ms) / nf, 3),
            "ar_dma_per_op_ms": stats_summary(ar_dma_ms),
            "layer_wall_distribution_ms": stats_summary([x["wall_ms"] for x in ar_layers_all]),
            "linear_attn_layer_wall_ms": stats_summary([x["wall_ms"] for x in lin_layers]),
            "full_attn_layer_wall_ms": stats_summary([x["wall_ms"] for x in gqa_layers]),
            "by_layer_idx": per_lid_med,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["unperturbed", "cuda-trace", "all"], default="all")
    args = parser.parse_args()

    if args.mode == "unperturbed":
        print(json.dumps(run_unperturbed()))
        return
    if args.mode == "cuda-trace":
        print(json.dumps(run_cuda_trace()))
        return

    cp1 = subprocess.run([sys.executable, __file__, "--mode", "unperturbed"], capture_output=True, text=True)
    if cp1.returncode != 0:
        raise RuntimeError(f"unperturbed failed:\n{cp1.stderr}")
    res1 = json.loads(cp1.stdout.strip().splitlines()[-1])
    assert res1["parity"]["tokens_exact"] and res1["parity"]["wav_sha256_exact"]

    time.sleep(2.0)
    cp2 = subprocess.run([sys.executable, __file__, "--mode", "cuda-trace"], capture_output=True, text=True)
    if cp2.returncode != 0:
        raise RuntimeError(f"cuda-trace failed:\n{cp2.stderr}")
    res2 = json.loads(cp2.stdout.strip().splitlines()[-1])
    assert res2["parity"]["tokens_exact"]

    out = {"unperturbed_profile": res1, "cuda_trace_profile": res2}
    (EXP16_DIR / "experiment16_phase1_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "summary": res1["summary"],
                "prefill_breakdown_keys": {k: v for k, v in res1["prefill_breakdown"].items() if not isinstance(v, list)},
                "ar_breakdown_summary": {k: v for k, v in res1["ar_breakdown"].items() if k != "per_frame"},
                "gpu_monitor": res1["resource_pressure"]["gpu_monitor"],
                "prefill_cuda_summary": {k: v for k, v in res2["prefill_cuda_trace"].items() if k != "layers"},
                "ar_cuda_summary": {k: v for k, v in res2["ar_cuda_trace"].items() if k != "by_layer_idx"},
                "parity_unperturbed": res1["parity"],
                "parity_cuda_trace": res2["parity"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
