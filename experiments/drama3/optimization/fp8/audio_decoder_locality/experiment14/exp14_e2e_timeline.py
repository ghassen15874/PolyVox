"""Experiment 14 — Phase 2: Read-Only E2E Chronological Timeline Profiler.

Executes the exact accepted DRAMA 3 stack without modifying any production or
accepted implementation files:
  - Exp 4B Adaptive LFU cache cap=160 + 40 dense GPU layers
  - Exp 6 CandidateCEngine
  - CPU BF16 AudioDecoder
  - Exp 9 load_drama3_codec_exp9
  - Exp 11 Candidate A runtime (num_threads=4, num_interop_threads=1, affinity={0,1,2,3})

Two isolated subprocess passes:
  1. `--mode unperturbed`: Exact unmodified CandidateCEngine + Exp9 DAC with
     per-frame telemetry, cpufreq/thermal snapshots around Backbone & AudioDecoder,
     OS diskstats/vmstat/meminfo deltas, and off-core background nvidia-smi sampling.
  2. `--mode layer-events`: Read-only subclass capturing zero-sync CUDA Event
     timestamps on default_stream and copy_stream + CPU timestamps across all 40
     layers for representative frames (Frame 1, Frame 14, Frame 28).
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
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP14_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment14"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
OUT_JSON_PATH = EXP14_DIR / "exp14_timeline_data.json"
PROMPT_TEXT = "Hello world!"

sys.path.insert(0, str(REPO_ROOT))


def apply_candidate_a_runtime() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})


def read_cpu_freqs_khz() -> list[int]:
    vals = []
    for c in range(4):
        p = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        if p.exists():
            vals.append(int(p.read_text().strip()))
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
            return {
                "reads": int(parts[3]),
                "sectors": int(parts[5]),
                "io_ms": int(parts[12]),
            }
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
    return {
        "user": vals[0] + vals[1],
        "system": vals[2],
        "idle": vals[3],
        "iowait": vals[4],
        "total": sum(vals),
    }


def diff_proc_stat_pct(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    dt = max(1, b["total"] - a["total"])
    return {
        "user_pct": 100.0 * (b["user"] - a["user"]) / dt,
        "system_pct": 100.0 * (b["system"] - a["system"]) / dt,
        "iowait_pct": 100.0 * (b["iowait"] - a["iowait"]) / dt,
        "idle_pct": 100.0 * (b["idle"] - a["idle"]) / dt,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HostGpuBackgroundMonitor:
    """Polls CPU freq/temp/mem and runs off-core nvidia-smi sampling at ~5 Hz."""

    def __init__(self, t0: float, csv_log: Path) -> None:
        self.t0 = t0
        self.csv_log = csv_log
        self.samples: list[dict] = []
        self.phase_markers: list[dict] = []
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def mark(self, name: str) -> None:
        self.phase_markers.append({"phase": name, "t_s": time.perf_counter() - self.t0})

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
                        "cpu_freq_mean_mhz": float(np.mean(read_cpu_freqs_khz())) / 1000.0,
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
                                "ts_wall": parts[0],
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
            "phase_markers": self.phase_markers,
            "host_samples_n": len(self.samples),
            "host_samples": self.samples,
            "gpu_samples_n": len(gpu_rows),
            "gpu_samples": gpu_rows,
        }


def run_unperturbed() -> dict:
    apply_candidate_a_runtime()
    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import (
        CandidateCEngine,
        collect_lockless_worker_telemetry,
    )
    from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    t_global0 = time.perf_counter()
    bg = HostGpuBackgroundMonitor(t_global0, EXP14_DIR / "exp14_nvsmi_unperturbed.csv")
    bg.start()
    bg.mark("init_start")

    t_init0 = time.perf_counter()
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    torch.cuda.synchronize(engine.device)
    init_s = time.perf_counter() - t_init0
    bg.mark("init_end_prefill_start")

    t0 = time.perf_counter()
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)
    monitor.check_safety("prefill_start")

    vm_pf0 = read_vmstat_subset()
    dk_pf0 = read_diskstats()
    cpu_pf0 = read_proc_stat_cpu()
    t_pf_bb0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    prefill_backbone_s = time.perf_counter() - t_pf_bb0
    bg.mark("prefill_tower_start")

    t_pf_tw0 = time.perf_counter()
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    prefill_tower_s = time.perf_counter() - t_pf_tw0
    vm_pf1 = read_vmstat_subset()
    dk_pf1 = read_diskstats()
    cpu_pf1 = read_proc_stat_cpu()
    prefill_total_s = time.perf_counter() - t_pf_bb0
    bg.mark("frame0_start")

    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    t_f0 = time.perf_counter()
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    frame0_s = time.perf_counter() - t_f0
    del h_all

    # Reset AR loop telemetry cleanly matching final_compare_e2e
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    bg.mark("ar_loop_start")

    t_ar0 = time.perf_counter()
    vm_ar0 = read_vmstat_subset()
    dk_ar0 = read_diskstats()
    cpu_ar0 = read_proc_stat_cpu()
    ru_ar0 = resource.getrusage(resource.RUSAGE_SELF)

    generated = []
    per_frame_timeline = []
    pos = n_prompt

    prev_io_wait_s = 0.0
    prev_enq_s = 0.0
    prev_top_sync_s = 0.0
    prev_ad_s = 0.0
    prev_hits = 0
    prev_misses = 0
    prev_h2d_bytes = 0
    prev_slot_waits = 0
    prev_worker_recs = 0
    prev_worker_cpu_ms = 0.0

    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        dk_f0 = read_diskstats()
        vm_f0 = read_vmstat_subset()
        ru_f0 = resource.getrusage(resource.RUSAGE_SELF)
        freq_start = read_cpu_freqs_khz()
        temp_start = read_pkg_temp_c()

        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        t_after_bb = time.perf_counter()

        freq_pre_ad = read_cpu_freqs_khz()
        temp_pre_ad = read_pkg_temp_c()
        pending_count_pre_ad = len(engine.pending_prefetch)

        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        t_after_ad = time.perf_counter()
        torch.cuda.synchronize(engine.device)
        tf1 = time.perf_counter()

        freq_post_ad = read_cpu_freqs_khz()
        temp_post_ad = read_pkg_temp_c()
        dk_f1 = read_diskstats()
        vm_f1 = read_vmstat_subset()
        ru_f1 = resource.getrusage(resource.RUSAGE_SELF)

        wt = collect_lockless_worker_telemetry(engine)
        q_slice = wt["queue_waits_ms"][prev_worker_recs:]
        e_slice = wt["io_execs_ms"][prev_worker_recs:]
        prev_worker_recs = len(wt["queue_waits_ms"])

        cur_io_wait_s = engine.expert_io_wait_s
        cur_enq_s = engine.expert_compute_enqueue_s
        cur_top_sync_s = engine.top_idx_sync_s
        cur_ad_s = engine.audio_decoder_s
        cur_hits = engine.vram_cache.hits
        cur_misses = engine.vram_cache.misses
        cur_h2d = engine.bytes_h2d
        cur_slot_waits = engine.pinned_slot_sync_waits
        cur_wcpu = wt["worker_cpu_ms"]

        f_wall_ms = (tf1 - tf0) * 1000.0
        bb_wall_ms = (t_after_bb - tf0) * 1000.0
        ad_wall_ms = (t_after_ad - t_after_bb) * 1000.0
        tail_sync_ms = (tf1 - t_after_ad) * 1000.0
        dk_diff = diff_diskstats(dk_f0, dk_f1)
        vm_diff = diff_dict(vm_f0, vm_f1)
        proc_cpu_s = (ru_f1.ru_utime - ru_f0.ru_utime) + (ru_f1.ru_stime - ru_f0.ru_stime)

        per_frame_timeline.append(
            {
                "frame_idx": fidx,
                "pos_int": pos,
                "t_rel_s": round(tf0 - t_global0, 4),
                "frame_wall_ms": round(f_wall_ms, 3),
                "backbone_wall_ms": round(bb_wall_ms, 3),
                "decode_frame_wall_ms": round(ad_wall_ms, 3),
                "ad_internal_ms": round((cur_ad_s - prev_ad_s) * 1000.0, 3),
                "end_cuda_sync_ms": round(tail_sync_ms, 3),
                "top_idx_sync_ms": round((cur_top_sync_s - prev_top_sync_s) * 1000.0, 3),
                "expert_io_wait_ms": round((cur_io_wait_s - prev_io_wait_s) * 1000.0, 3),
                "expert_enqueue_ms": round((cur_enq_s - prev_enq_s) * 1000.0, 3),
                "worker_cpu_ms": round(cur_wcpu - prev_worker_cpu_ms, 3),
                "cache_hits": int(cur_hits - prev_hits),
                "cache_misses": int(cur_misses - prev_misses),
                "h2d_mib": round((cur_h2d - prev_h2d_bytes) / (1024.0 ** 2), 2),
                "pinned_slot_sync_waits": int(cur_slot_waits - prev_slot_waits),
                "pending_prefetch_pre_ad": pending_count_pre_ad,
                "nvme_read_mib": round(dk_diff["read_mib"], 2),
                "nvme_reads": int(dk_diff["reads"]),
                "nvme_busy_ms": int(dk_diff["io_busy_ms"]),
                "os_cache_hits_lt_0_5ms": int(sum(1 for x in e_slice if x < 0.5)),
                "preadv_exec_mean_ms": round(float(np.mean(e_slice)), 3) if e_slice else 0.0,
                "preadv_exec_p95_ms": round(float(np.percentile(e_slice, 95)), 3) if e_slice else 0.0,
                "queue_wait_mean_ms": round(float(np.mean(q_slice)), 3) if q_slice else 0.0,
                "queue_wait_p95_ms": round(float(np.percentile(q_slice, 95)), 3) if q_slice else 0.0,
                "pgmajfault": int(vm_diff["pgmajfault"]),
                "pswpout": int(vm_diff["pswpout"]),
                "pswpin": int(vm_diff["pswpin"]),
                "proc_active_cores": round(proc_cpu_s / (tf1 - tf0), 3),
                "cpu_freq_start_mhz": [round(x / 1000.0, 1) for x in freq_start],
                "cpu_freq_pre_ad_mhz": [round(x / 1000.0, 1) for x in freq_pre_ad],
                "cpu_freq_post_ad_mhz": [round(x / 1000.0, 1) for x in freq_post_ad],
                "pkg_temp_start_c": temp_start,
                "pkg_temp_pre_ad_c": temp_pre_ad,
                "pkg_temp_post_ad_c": temp_post_ad,
            }
        )

        prev_io_wait_s = cur_io_wait_s
        prev_enq_s = cur_enq_s
        prev_top_sync_s = cur_top_sync_s
        prev_ad_s = cur_ad_s
        prev_hits = cur_hits
        prev_misses = cur_misses
        prev_h2d_bytes = cur_h2d
        prev_slot_waits = cur_slot_waits
        prev_worker_cpu_ms = cur_wcpu

        engine.check_vram_guard(f"exp14_f{fidx}")
        monitor.check_safety(f"exp14_f{fidx}")
        pos += 1

    ar_loop_s = time.perf_counter() - t_ar0
    ru_ar1 = resource.getrusage(resource.RUSAGE_SELF)
    vm_ar1 = read_vmstat_subset()
    dk_ar1 = read_diskstats()
    cpu_ar1 = read_proc_stat_cpu()
    natural_eos = int(cur_frame[0, 0].item()) == engine.eos_token_id
    bg.mark("dac_cleanup_start")

    t_clean0 = time.perf_counter()
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()
    cleanup_s = time.perf_counter() - t_clean0

    frames_t = torch.stack(generated, dim=0)
    wav_path = EXP14_DIR / "exp14_unperturbed.wav"
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")

    bg.mark("dac_load_start")
    t_dac0 = time.perf_counter()
    codec, _, _, dac_timings = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    torch.cuda.synchronize(0)
    dac_load_s = time.perf_counter() - t_dac0

    bg.mark("dac_vocode_start")
    t_voc0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_vocode_s = time.perf_counter() - t_voc0
    sr = int(codec.sample_rate)

    t_w0 = time.perf_counter()
    sf.write(str(wav_path), audio, sr)
    wav_s = time.perf_counter() - t_w0
    total_generate_e2e_s = time.perf_counter() - t0
    bg.mark("e2e_done")

    bg_data = bg.stop()

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    ref_sha = sha256_file(DATA_DIR / "step4b_160_hello.wav")
    cur_sha = sha256_file(wav_path)

    ar_proc_cpu_s = (ru_ar1.ru_utime - ru_ar0.ru_utime) + (ru_ar1.ru_stime - ru_ar0.ru_stime)
    mi_end = read_meminfo()

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "e2e_summary": {
            "init_s": round(init_s, 4),
            "prefill_backbone_s": round(prefill_backbone_s, 4),
            "prefill_tower_s": round(prefill_tower_s, 4),
            "prefill_total_s": round(prefill_total_s, 4),
            "frame0_s": round(frame0_s, 4),
            "ar_loop_s": round(ar_loop_s, 4),
            "cleanup_s": round(cleanup_s, 4),
            "dac_load_s": round(dac_load_s, 4),
            "dac_vocode_s": round(dac_vocode_s, 4),
            "wav_write_s": round(wav_s, 4),
            "total_generate_e2e_s": round(total_generate_e2e_s, 4),
            "generated_frames": int(frames_t.shape[0]),
            "natural_eos": natural_eos,
            "mean_frame_ms": round(float(np.mean([x["frame_wall_ms"] for x in per_frame_timeline])), 3),
            "mean_backbone_ms": round(float(np.mean([x["backbone_wall_ms"] for x in per_frame_timeline])), 3),
            "mean_ad_ms": round(float(np.mean([x["ad_internal_ms"] for x in per_frame_timeline])), 3),
            "ar_avg_active_cores": round(ar_proc_cpu_s / ar_loop_s, 3),
            "ar_cpu_stat_pct": diff_proc_stat_pct(cpu_ar0, cpu_ar1),
            "prefill_cpu_stat_pct": diff_proc_stat_pct(cpu_pf0, cpu_pf1),
            "prefill_nvme": diff_diskstats(dk_pf0, dk_pf1),
            "ar_nvme": diff_diskstats(dk_ar0, dk_ar1),
            "prefill_vmstat_diff": diff_dict(vm_pf0, vm_pf1),
            "ar_vmstat_diff": diff_dict(vm_ar0, vm_ar1),
            "meminfo_end_mib": mi_end,
            "peak_rss_mib": round(proc.memory_info().rss / (1024.0 ** 2), 2),
        },
        "parity": {
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "tokens_total": int(ref_frames.numel()),
            "wav_sha256_match": cur_sha == ref_sha,
            "wav_sha256": cur_sha,
        },
        "per_frame_timeline": per_frame_timeline,
        "background_monitors": bg_data,
    }


def run_layer_events() -> dict:
    """Capture exact non-blocking CUDA Event + host timelines for Frames 1, 14, 28."""
    apply_candidate_a_runtime()
    from src.inference import (
        Drama3State,
        RAS_WINDOW_FRAMES,
        apply_partial_rope_neox,
        rms_norm_zero_centered,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
        rms_norm_gated,
    )
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
    from experiments.optimization.async_io.direct_pread_async_engine import EXPERT_TOTAL_BYTES, dequantize_fp8_blockwise

    class LayerTimelineEngine(CandidateCEngine):
        def __init__(self, model_dir: Path) -> None:
            super().__init__(model_dir=model_dir, audit_events=False)
            self.capture_layers: dict[int, list[dict]] = {}
            self._capture_fidx: int | None = None
            self._frame_start_perf = 0.0
            self._frame_ref_event: torch.cuda.Event | None = None

        @torch.no_grad()
        def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
            if self._capture_fidx is None or positions.shape[0] != 1:
                return super()._run_backbone_layer(lid, x, positions, state)

            # Captured decode layer with non-blocking CUDA Event markers + host timestamps
            t_l0 = time.perf_counter()
            ev_layer_start = torch.cuda.Event(enable_timing=True)
            ev_attn_end = torch.cuda.Event(enable_timing=True)
            ev_router_end = torch.cuda.Event(enable_timing=True)
            ev_layer_end = torch.cuda.Event(enable_timing=True)

            p = f"model.language_model.layers.{lid}"
            eps = float(self.tc["rms_norm_eps"])
            lt = self.tc["layer_types"][lid]
            default_stream = torch.cuda.current_stream(self.device)
            ev_layer_start.record(default_stream)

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
                pos_gt0 = (self._cur_decode_pos > 0) if (self._use_cpu_pos and self._cur_decode_pos is not None) else (int(positions[0].item()) > 0)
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
                core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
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
                attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=False)
                attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
                attn_out = F.linear(attn_out, o_w)
                del q_states, k_states, v_states, k_rep, v_rep, gate

            ev_attn_end.record(default_stream)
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
            ev_router_end.record(default_stream)

            exp_acc = torch.zeros_like(h_mlp)
            t_sync0 = time.perf_counter()
            eids = top_idx[0].tolist()
            t_sync1 = time.perf_counter()
            self.top_idx_sync_s += t_sync1 - t_sync0

            top_w_1d, h_mlp_1d, exp_acc_1d = top_w[0], h_mlp[0], exp_acc[0]
            cached_items, miss_eids = [], []
            for k_pos, eid in enumerate(eids):
                view = self.vram_cache.lookup((lid, eid))
                if view is not None:
                    cached_items.append((k_pos, eid, view))
                else:
                    miss_eids.append((k_pos, eid))

            miss_items = []
            for k_pos, eid in miss_eids:
                slot = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))

            hits_gpu_pairs = []
            if cached_items:
                h_ev0 = torch.cuda.Event(enable_timing=True)
                h_ev1 = torch.cuda.Event(enable_timing=True)
                h_ev0.record(default_stream)
                cur_in_1 = h_mlp_1d.unsqueeze(0)
                for k_pos, _, view in cached_items:
                    wg = dequantize_fp8_blockwise(view.gw, view.gs)
                    wu = dequantize_fp8_blockwise(view.uw, view.us)
                    wd = dequantize_fp8_blockwise(view.dw, view.ds)
                    co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                    self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                h_ev1.record(default_stream)
                hits_gpu_pairs.append((h_ev0, h_ev1))

            miss_spans = []
            m = len(miss_items)
            if m > 0:
                tw0 = time.perf_counter()
                _, _, fut0, pin0 = miss_items[0]
                fut0.result()
                tw1 = time.perf_counter()
                self.expert_io_wait_s += tw1 - tw0

                dma_events = []
                comp_events = []
                fut_waits_ms = [round((tw1 - tw0) * 1000.0, 3)]

                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(self.slot_compute_done[0])
                    ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ce0.record(self.copy_stream)
                    self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                    ce1.record(self.copy_stream)
                    dma_events.append((ce0, ce1))
                    self.slot_copy_done[0].record(self.copy_stream)
                    self._mark_pinned_slot_pending_copy(pin0)
                self.bytes_h2d += EXPERT_TOTAL_BYTES
                self.h2d_calls += 1
                self.experts_loaded += 1

                cur_in_1 = h_mlp_1d.unsqueeze(0)
                for idx in range(m):
                    k_pos, eid, _, _ = miss_items[idx]
                    s_cur = idx % 2
                    gslot = self.gpu_slots[s_cur]
                    me0, me1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    default_stream.wait_event(self.slot_copy_done[s_cur])
                    me0.record(default_stream)
                    wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                    wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                    wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                    co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                    self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                    self.vram_cache.maybe_admit((lid, eid), gslot.buf)
                    me1.record(default_stream)
                    comp_events.append((me0, me1))
                    self.slot_compute_done[s_cur].record(default_stream)

                    if idx + 1 < m:
                        s_nxt = (idx + 1) % 2
                        _, _, fut_n, pin_n = miss_items[idx + 1]
                        twn0 = time.perf_counter()
                        fut_n.result()
                        twn1 = time.perf_counter()
                        self.expert_io_wait_s += twn1 - twn0
                        fut_waits_ms.append(round((twn1 - twn0) * 1000.0, 3))
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                            ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            ce0.record(self.copy_stream)
                            self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                            ce1.record(self.copy_stream)
                            dma_events.append((ce0, ce1))
                            self.slot_copy_done[s_nxt].record(self.copy_stream)
                            self._mark_pinned_slot_pending_copy(pin_n)
                        self.bytes_h2d += EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                for _, _, _, pin_s in miss_items:
                    self.free_pinned.append(pin_s)
                miss_spans.append((fut_waits_ms, dma_events, comp_events))

            for kp in range(len(eids)):
                exp_acc_1d.add_(self.exp_slots_buf[kp])
            ev_layer_end.record(default_stream)

            self.capture_layers.setdefault(self._capture_fidx, []).append(
                {
                    "lid": lid,
                    "layer_type": lt,
                    "hits": len(cached_items),
                    "misses": len(miss_items),
                    "cpu_start_ms": (t_l0 - self._frame_start_perf) * 1000.0,
                    "cpu_top_sync_ms": (t_sync1 - t_sync0) * 1000.0,
                    "cpu_after_sync_ms": (t_sync1 - self._frame_start_perf) * 1000.0,
                    "cpu_end_ms": (time.perf_counter() - self._frame_start_perf) * 1000.0,
                    "ev_layer_start": ev_layer_start,
                    "ev_attn_end": ev_attn_end,
                    "ev_router_end": ev_router_end,
                    "ev_layer_end": ev_layer_end,
                    "hits_gpu_pairs": hits_gpu_pairs,
                    "miss_spans": miss_spans,
                }
            )
            return residual + (exp_acc + se_out).view_as(residual)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    engine = LayerTimelineEngine(MODEL_DIR)
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)

    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    generated = []
    pos = n_prompt
    target_frames = {1, 14, 28}
    decoded_frames_meta = {}

    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        if fidx in target_frames:
            torch.cuda.synchronize(engine.device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev0.record(torch.cuda.current_stream(engine.device))
            engine._capture_fidx = fidx
            engine._frame_start_perf = time.perf_counter()
            engine._frame_ref_event = ev0
        else:
            engine._capture_fidx = None

        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        t_after_bb = time.perf_counter()
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        t_after_ad = time.perf_counter()
        torch.cuda.synchronize(engine.device)
        tf1 = time.perf_counter()

        if fidx in target_frames:
            ref_ev = engine._frame_ref_event
            layers_out = []
            default_busy_sum = 0.0
            copy_busy_sum = 0.0
            for item in engine.capture_layers.get(fidx, []):
                g_start = ref_ev.elapsed_time(item["ev_layer_start"])
                g_attn = ref_ev.elapsed_time(item["ev_attn_end"])
                g_rtr = ref_ev.elapsed_time(item["ev_router_end"])
                g_end = ref_ev.elapsed_time(item["ev_layer_end"])

                dense_gpu_ms = max(0.0, g_rtr - g_start)
                hits_gpu_ms = sum(max(0.0, a.elapsed_time(b)) for a, b in item["hits_gpu_pairs"])
                fut_waits_ms = []
                dma_spans = []
                comp_spans = []
                for fw, d_evs, c_evs in item["miss_spans"]:
                    fut_waits_ms = fw
                    for da, db in d_evs:
                        s_ms = ref_ev.elapsed_time(da)
                        e_ms = ref_ev.elapsed_time(db)
                        dma_spans.append([round(s_ms, 3), round(e_ms, 3), round(e_ms - s_ms, 3)])
                        copy_busy_sum += max(0.0, e_ms - s_ms)
                    for ca, cb in c_evs:
                        s_ms = ref_ev.elapsed_time(ca)
                        e_ms = ref_ev.elapsed_time(cb)
                        comp_spans.append([round(s_ms, 3), round(e_ms, 3), round(e_ms - s_ms, 3)])
                        default_busy_sum += max(0.0, e_ms - s_ms)

                default_busy_sum += dense_gpu_ms + hits_gpu_ms
                layers_out.append(
                    {
                        "lid": item["lid"],
                        "layer_type": item["layer_type"],
                        "hits": item["hits"],
                        "misses": item["misses"],
                        "cpu_start_ms": round(item["cpu_start_ms"], 3),
                        "cpu_top_sync_ms": round(item["cpu_top_sync_ms"], 3),
                        "cpu_after_sync_ms": round(item["cpu_after_sync_ms"], 3),
                        "cpu_end_ms": round(item["cpu_end_ms"], 3),
                        "gpu_start_ms": round(g_start, 3),
                        "gpu_attn_end_ms": round(g_attn, 3),
                        "gpu_router_end_ms": round(g_rtr, 3),
                        "gpu_end_ms": round(g_end, 3),
                        "dense_gpu_ms": round(dense_gpu_ms, 3),
                        "hits_gpu_ms": round(hits_gpu_ms, 3),
                        "fut_waits_ms": fut_waits_ms,
                        "dma_spans_ms": dma_spans,
                        "miss_comp_spans_ms": comp_spans,
                    }
                )

            bb_ms = (t_after_bb - tf0) * 1000.0
            ad_ms = (t_after_ad - t_after_bb) * 1000.0
            total_ms = (tf1 - tf0) * 1000.0
            decoded_frames_meta[f"frame_{fidx}"] = {
                "frame_idx": fidx,
                "frame_wall_ms": round(total_ms, 3),
                "backbone_wall_ms": round(bb_ms, 3),
                "ad_wall_ms": round(ad_ms, 3),
                "default_stream_busy_ms": round(default_busy_sum, 3),
                "copy_stream_busy_ms": round(copy_busy_sum, 3),
                "backbone_gpu_idle_pct": round(100.0 * max(0.0, bb_ms - default_busy_sum) / bb_ms, 2),
                "full_frame_gpu_idle_pct": round(100.0 * max(0.0, total_ms - default_busy_sum) / total_ms, 2),
                "layers": layers_out,
            }
            engine.capture_layers.pop(fidx, None)

        pos += 1

    frames_t = torch.stack(generated, dim=0)
    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "parity": {
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "tokens_total": int(ref_frames.numel()),
        },
        "captured_frames": decoded_frames_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["unperturbed", "layer-events", "all"], default="all")
    args = parser.parse_args()

    if args.mode == "unperturbed":
        print(json.dumps(run_unperturbed()))
        return
    if args.mode == "layer-events":
        print(json.dumps(run_layer_events()))
        return

    cp_u = subprocess.run([sys.executable, __file__, "--mode", "unperturbed"], capture_output=True, text=True, check=True)
    res_u = json.loads(cp_u.stdout.strip().splitlines()[-1])

    cp_l = subprocess.run([sys.executable, __file__, "--mode", "layer-events"], capture_output=True, text=True, check=True)
    res_l = json.loads(cp_l.stdout.strip().splitlines()[-1])

    out = {"unperturbed_e2e": res_u, "layer_event_timelines": res_l}
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "e2e_summary": res_u["e2e_summary"],
                "unperturbed_parity": res_u["parity"],
                "layer_events_parity": res_l["parity"],
                "captured_frame_summaries": {
                    k: {
                        "frame_wall_ms": v["frame_wall_ms"],
                        "backbone_wall_ms": v["backbone_wall_ms"],
                        "ad_wall_ms": v["ad_wall_ms"],
                        "default_stream_busy_ms": v["default_stream_busy_ms"],
                        "copy_stream_busy_ms": v["copy_stream_busy_ms"],
                        "backbone_gpu_idle_pct": v["backbone_gpu_idle_pct"],
                        "full_frame_gpu_idle_pct": v["full_frame_gpu_idle_pct"],
                    }
                    for k, v in res_l["captured_frames"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
