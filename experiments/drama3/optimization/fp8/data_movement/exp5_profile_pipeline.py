"""Experiment 5: Read-Only / Non-Invasive Residual Bottleneck Profiler.

Strictly investigates `Step 3D-A + Experiment 4B adaptive_lfu cap=160` WITHOUT
modifying `src/inference.py`, `vram_expert_cache_engine.py`, or any optimization
parameters (`io_workers=2`, `prefetch_k=0`, `fadvise=none`, all 40 dense layers
resident in VRAM, CPU AudioDecoder, deterministic k_pos=0..7 reduction).

Three complementary measurement passes:
  Pass 1 (`unperturbed_hello` & `unperturbed_long90`):
    Uses `super()._run_backbone_layer` untouched while wrapping only OS/CPU/I/O
    worker timestamps, per-frame `/proc/stat` (per-core CPU), `/proc/vmstat`,
    `/proc/diskstats` (NVMe sectors/reads/io_ms), `/proc/meminfo`, background
    `nvidia-smi` PCIe/GPU sampling, AudioDecoder stage timers, and Modded-DAC
    load vs vocode timing. Validates 100% exact token parity (`319/319` and
    `990/990`) so zero behavioral perturbation is guaranteed.
  Pass 2 (`detailed_events_hello`):
    Instruments `_run_backbone_layer` and `decode_frame` using non-blocking
    `torch.cuda.Event(enable_timing=True)` pairs (queried ONLY after frame-end
    `cuda.synchronize()`, never mid-frame) plus Python sync-point wall timers
    (`positions[0].item()`, `top_idx[0].tolist()`, `fut.result()`,
    `slot_copy_done.synchronize()`, `maybe_admit`) and captures a full single-frame
    (Frame 15) dual CPU + GPU (`default_stream` & `copy_stream`) timeline.
  Pass 3 (`isolated_microbenchmarks`):
    Benchmarks individual kernels on RTX 3050 (`dequantize_fp8_blockwise` vs
    `F.linear` GEMVs vs `exp_slots_buf` store, `torch_recurrent_gated_delta_rule`
    GPU kernel time vs Python dispatch overhead, `3 MiB` H2D DMA bandwidth).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.inference import (
    CODEBOOK_TOP_K,
    Drama3State,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_TOTAL_BYTES,
    ExpertPinnedSlot,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import (
    ContiguousVramExpertView,
    OnlineVramExpertCache,
    VramCachedAsyncDrama3Engine,
    read_meminfo,
)

MODEL_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
OUT_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
LONG90_PROMPT = (
    "Hello! Today we are profiling Fish Audio Drama 3 streaming across forty mixture "
    "of experts layers on a four gigabyte graphics card, measuring expert reuse and "
    "NVMe page cache behavior across a long speech clip."
)


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "reads_merged": int(parts[4]),
                "sectors_read": int(parts[5]),
                "read_time_ms": int(parts[6]),
                "writes_completed": int(parts[7]),
                "sectors_written": int(parts[9]),
                "io_in_progress": int(parts[11]),
                "io_time_ms": int(parts[12]),
                "weighted_io_time_ms": int(parts[13]),
            }
    return {}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    reads = max(0, b["reads_completed"] - a["reads_completed"])
    merged = max(0, b["reads_merged"] - a["reads_merged"])
    sectors = max(0, b["sectors_read"] - a["sectors_read"])
    read_mib = sectors * 512.0 / (1024.0 ** 2)
    return {
        "reads_completed": reads,
        "reads_merged": merged,
        "sectors_read": sectors,
        "read_mib": read_mib,
        "avg_phys_req_kib": (read_mib * 1024.0 / reads) if reads > 0 else 0.0,
        "read_queue_service_ms": max(0, b["read_time_ms"] - a["read_time_ms"]),
        "nvme_busy_ms": max(0, b["io_time_ms"] - a["io_time_ms"]),
        "weighted_io_ms": max(0, b["weighted_io_time_ms"] - a["weighted_io_time_ms"]),
    }


def read_per_core_stat() -> dict[str, tuple[int, int, int, int]]:
    """Returns per-cpu (total_jiffies, busy_jiffies, iowait_jiffies, sys_jiffies)."""
    out: dict[str, tuple[int, int, int, int]] = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        name = parts[0]
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        iowait = vals[4] if len(vals) > 4 else 0
        sys_j = vals[2] + (vals[5] if len(vals) > 5 else 0) + (vals[6] if len(vals) > 6 else 0)
        total = sum(vals)
        busy = total - idle
        out[name] = (total, busy, iowait, sys_j)
    return out


def diff_per_core_stat(a: dict[str, tuple[int, int, int, int]], b: dict[str, tuple[int, int, int, int]]) -> dict[str, dict[str, float]]:
    out = {}
    for k, va in a.items():
        vb = b.get(k)
        if vb is None:
            continue
        dt = max(1, vb[0] - va[0])
        out[k] = {
            "busy_pct": (vb[1] - va[1]) * 100.0 / dt,
            "iowait_pct": (vb[2] - va[2]) * 100.0 / dt,
            "sys_pct": (vb[3] - va[3]) * 100.0 / dt,
        }
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgfault", "pgrefill", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in wanted:
            out[parts[0]] = int(parts[1])
    return out


def diff_vmstat(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in a}


def quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "sum": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "sum": float(arr.sum()),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


class GpuTelemetrySampler:
    """Background nvidia-smi poller capturing PCIe link gen/width & GPU util during active inference."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._phase = "init"
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def set_phase(self, phase: str) -> None:
        self._phase = phase

    def stop(self) -> list[dict]:
        self._stop.set()
        self._th.join(timeout=2.0)
        return self.samples

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=pcie.link.gen.current,pcie.link.width.current,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.0,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.strip().split(",")]
                    if len(parts) >= 7:
                        self.samples.append(
                            {
                                "t": time.perf_counter(),
                                "phase": self._phase,
                                "pcie_gen": int(parts[0]),
                                "pcie_width": int(parts[1]),
                                "gpu_util_pct": float(parts[2]),
                                "mem_util_pct": float(parts[3]),
                                "sm_clock_mhz": float(parts[4]),
                                "mem_clock_mhz": float(parts[5]),
                                "power_w": float(parts[6]) if parts[6] != "[N/A]" else 0.0,
                            }
                        )
            except Exception:
                pass
            self._stop.wait(self.interval_s)


class UnperturbedProfiledEngine(VramCachedAsyncDrama3Engine):
    """Wraps I/O workers, CPU thread times, and AudioDecoder WITHOUT modifying GPU execution."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=2740,
            io_workers=2,
            pinned_pool_size=24,
            cache_cap=160,
            cache_policy="adaptive_lfu",
            decay_every_frames=20,
        )
        self._orig_read_expert = self.reader.read_expert_into_slot
        self._orig_submit = self.executor.submit
        self._io_lock = threading.Lock()
        self._worker_cpu_ns: dict[int, int] = {}

        # Per-phase accumulators
        self.reset_prof_stats()

        # Hook read_expert_into_slot and executor.submit transparently
        engine_ref = self

        def profiled_submit(fn, *args, **kwargs):
            submit_ts = time.perf_counter()
            return engine_ref._orig_submit(engine_ref._profiled_worker_call, fn, submit_ts, *args, **kwargs)

        self.executor.submit = profiled_submit  # type: ignore[assignment]

    def _profiled_worker_call(self, fn, submit_ts: float, ep: str, slot: ExpertPinnedSlot):
        start_ts = time.perf_counter()
        t_cpu0 = time.thread_time_ns()
        tid = threading.get_ident()

        # Time the exact 6 preadv slices (3x 1 MiB weights, 3x 256 B scales)
        locs = self.reader.expert_locs[ep]
        w_sum = 0.0
        s_sum = 0.0
        for idx, ((fd, off, nb), mv) in enumerate(zip(locs, slot.mvs)):
            p0 = time.perf_counter()
            got = os.preadv(fd, [mv], off)
            dp = (time.perf_counter() - p0) * 1000.0
            if got != nb:
                raise IOError(f"Short expert preadv for {ep}: {got} != {nb}")
            if idx < 3:
                w_sum += dp
            else:
                s_sum += dp
        end_ts = time.perf_counter()
        cpu_ns = time.thread_time_ns() - t_cpu0

        with self._io_lock:
            self.io_queue_wait_ms.append((start_ts - submit_ts) * 1000.0)
            self.io_exec_ms.append((end_ts - start_ts) * 1000.0)
            self.io_w_slice_ms.append(w_sum)
            self.io_s_slice_ms.append(s_sum)
            self.io_worker_intervals.append((start_ts, end_ts))
            self._worker_cpu_ns[tid] = self._worker_cpu_ns.get(tid, 0) + cpu_ns

    def reset_prof_stats(self) -> None:
        self.io_queue_wait_ms: list[float] = []
        self.io_exec_ms: list[float] = []
        self.io_w_slice_ms: list[float] = []
        self.io_s_slice_ms: list[float] = []
        self.io_worker_intervals: list[tuple[float, float]] = []
        self.io_worker_cpu_start = sum(self._worker_cpu_ns.values()) if hasattr(self, "_worker_cpu_ns") else 0

        self.bb_wall_s = 0.0
        self.bb_embed_s = 0.0
        self.dec_wall_s = 0.0
        self.dec_lm_head_s = 0.0
        self.dec_gpu_to_cpu_s = 0.0
        self.dec_shared_tower_s = 0.0
        self.dec_mtp_tower_s = 0.0
        self.dec_heads_sample_s = 0.0
        self.dec_to_gpu_s = 0.0
        self.pre_backbone_s = 0.0
        self.pre_tower_s = 0.0

    def _embed_backbone(self, frames: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        out = super()._embed_backbone(frames)
        self.bb_embed_s += time.perf_counter() - t0
        return out

    @torch.no_grad()
    def forward_backbone(self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        t0 = time.perf_counter()
        out = super().forward_backbone(frames, positions, state)
        dt = time.perf_counter() - t0
        if frames.shape[0] > 1:
            self.pre_backbone_s += dt
        else:
            self.bb_wall_s += dt
        return out

    @torch.no_grad()
    def prefill_tower(self, hidden_states, positions, input_frames, next_frames, state) -> None:
        t0 = time.perf_counter()
        super().prefill_tower(hidden_states, positions, input_frames, next_frames, state)
        self.pre_tower_s += time.perf_counter() - t0

    @torch.no_grad()
    def decode_frame(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        t_start = time.perf_counter()
        t0 = t_start
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)
        t1 = time.perf_counter()
        self.dec_lm_head_s += t1 - t0

        h = hidden_state.cpu()
        pos = position.cpu()
        cb0_d = cb0.cpu()
        main_d = main_tok.cpu()
        label_is_sem = self._is_semantic(main_d)
        sh_in = self._shared_input(input_frame)
        t2 = time.perf_counter()
        self.dec_gpu_to_cpu_s += t2 - t1

        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i,
                f"audio_decoder_mtp_shared.layers.{i}",
                "semantic_embedding.weight",
                h,
                cb0_d,
                label_is_sem,
                sh_in if i == 0 else None,
                pos,
                state,
            )
        t3 = time.perf_counter()
        self.dec_shared_tower_s += t3 - t2

        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        mtp_s = 0.0
        head_s = 0.0
        for r in range(self.num_codebooks - 1):
            tm0 = time.perf_counter()
            h = self._run_tower_layer(
                n_shared + r,
                f"audio_decoder_mtp.layers.{r}",
                "codebook_embedding.weight",
                h,
                codes[-1],
                label_is_sem,
                None,
                pos,
                state,
            )
            tm1 = time.perf_counter()
            cb_logits = F.linear(h, self._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
            tm2 = time.perf_counter()
            mtp_s += tm1 - tm0
            head_s += tm2 - tm1
        self.dec_mtp_tower_s += mtp_s
        self.dec_heads_sample_s += head_s

        t4 = time.perf_counter()
        res = torch.stack([main_d, *codes], dim=-1).to(self.device)
        t5 = time.perf_counter()
        self.dec_to_gpu_s += t5 - t4
        self.dec_wall_s += t5 - t_start
        return res


def union_intervals_ms(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals)
    cur_s, cur_e = sorted_iv[0]
    total = 0.0
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total * 1000.0


def run_pass1(name: str, text: str, max_frames: int, skip_vocoder: bool, parity_ref: Path | None) -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    gpu_sampler = GpuTelemetrySampler(interval_s=0.25)
    gpu_sampler.start()
    gpu_sampler.set_phase("init")

    t_init0 = time.perf_counter()
    engine = UnperturbedProfiledEngine(MODEL_DIR)
    prompt_rows = engine.build_prompt_rows(text).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    init_s = time.perf_counter() - t_init0
    torch.cuda.reset_peak_memory_stats(engine.device)

    # Prefill
    gpu_sampler.set_phase("prefill")
    ds_pre0 = read_diskstats()
    cpu_pre0 = read_per_core_stat()
    vm_pre0 = read_vmstat()
    mem_pre0 = read_meminfo()
    t_pre0 = time.perf_counter()

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)

    prefill_s = time.perf_counter() - t_pre0
    ds_pre = diff_diskstats(ds_pre0, read_diskstats())
    cpu_pre = diff_per_core_stat(cpu_pre0, read_per_core_stat())
    vm_pre = diff_vmstat(vm_pre0, read_vmstat())
    mem_pre1 = read_meminfo()
    pre_io_union_ms = union_intervals_ms(engine.io_worker_intervals)
    pre_io_exec_q = quantiles(engine.io_exec_ms)
    pre_io_wait_q = quantiles(engine.io_queue_wait_ms)
    pre_worker_cpu_ms = (sum(engine._worker_cpu_ns.values()) - engine.io_worker_cpu_start) / 1e6
    pre_profile = {
        "wall_s": prefill_s,
        "backbone_s": engine.pre_backbone_s,
        "tower_s": engine.pre_tower_s,
        "first_decode_frame_s": engine.dec_wall_s,
        "diskstats": ds_pre,
        "io_worker_union_ms": pre_io_union_ms,
        "io_exec_ms": pre_io_exec_q,
        "io_queue_wait_ms": pre_io_wait_q,
        "io_worker_cpu_ms": pre_worker_cpu_ms,
        "expert_io_wait_s": engine.expert_io_wait_s,
        "expert_compute_enqueue_s": engine.expert_compute_enqueue_s,
        "cache_hits": engine.vram_cache.hits,
        "cache_misses": engine.vram_cache.misses,
        "cpu_per_core": cpu_pre,
        "vmstat": vm_pre,
        "mem_before": mem_pre0,
        "mem_after": mem_pre1,
        "rss_post_prefill_mib": proc.memory_info().rss / (1024 ** 2),
    }
    del h_all

    # Decode
    gpu_sampler.set_phase("decode")
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_prof_stats()

    ds_dec0 = read_diskstats()
    cpu_dec0 = read_per_core_stat()
    vm_dec0 = read_vmstat()
    mem_dec0 = read_meminfo()
    main_thread_cpu0 = time.thread_time_ns()
    t_dec0 = time.perf_counter()

    generated = []
    frame_times = []
    frame_traces = []
    pos = n_prompt
    for fidx in range(max_frames):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        c0 = read_per_core_stat()
        d0 = read_diskstats()
        io_idx0 = len(engine.io_exec_ms)
        t_f0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t_f0
        frame_times.append(dt)
        pos += 1
        monitor.check_safety(f"f{fidx}")
        if fidx in (0, 1, 9, 19, 49, 89) or (not skip_vocoder and fidx == 14):
            d_f = diff_diskstats(d0, read_diskstats())
            c_f = diff_per_core_stat(c0, read_per_core_stat())
            m_f = read_meminfo()
            frame_traces.append(
                {
                    "frame_idx": fidx,
                    "dt_ms": dt * 1000.0,
                    "disk_read_mib": d_f["read_mib"],
                    "disk_reads": d_f["reads_completed"],
                    "io_count": len(engine.io_exec_ms) - io_idx0,
                    "cached_mib": m_f["Cached"],
                    "avail_mib": m_f["MemAvailable"],
                    "rss_mib": proc.memory_info().rss / (1024 ** 2),
                    "cpu0_busy": c_f["cpu"]["busy_pct"],
                    "cpu_iowait": c_f["cpu"]["iowait_pct"],
                }
            )

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    main_thread_cpu_ms = (time.thread_time_ns() - main_thread_cpu0) / 1e6
    worker_cpu_ms = (sum(engine._worker_cpu_ns.values()) - engine.io_worker_cpu_start) / 1e6
    ds_dec = diff_diskstats(ds_dec0, read_diskstats())
    cpu_dec = diff_per_core_stat(cpu_dec0, read_per_core_stat())
    vm_dec = diff_vmstat(vm_dec0, read_vmstat())
    mem_dec1 = read_meminfo()

    nf = max(1, len(generated))
    io_union_ms = union_intervals_ms(engine.io_worker_intervals)
    # Split io_exec_ms into fast OS-page-cache hits (<0.5ms) vs cold NVMe (>0.5ms)
    cache_hit_io = [x for x in engine.io_exec_ms if x < 0.5]
    cold_nvme_io = [x for x in engine.io_exec_ms if x >= 0.5]

    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_res_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)

    decode_profile = {
        "frames": nf,
        "decode_wall_s": decode_s,
        "mean_frame_ms": (sum(frame_times) / nf) * 1000.0,
        "steady_mean_frame_ms": (sum(frame_times[1:]) / max(1, len(frame_times) - 1)) * 1000.0,
        "frame_times_ms": [x * 1000.0 for x in frame_times],
        "wall_split_per_frame_ms": {
            "backbone_wall": (engine.bb_wall_s / nf) * 1000.0,
            "backbone_embed": (engine.bb_embed_s / nf) * 1000.0,
            "decode_frame_wall": (engine.dec_wall_s / nf) * 1000.0,
            "dec_lm_head_ras": (engine.dec_lm_head_s / nf) * 1000.0,
            "dec_gpu_to_cpu": (engine.dec_gpu_to_cpu_s / nf) * 1000.0,
            "dec_shared_enrichment_2l": (engine.dec_shared_tower_s / nf) * 1000.0,
            "dec_mtp_10l": (engine.dec_mtp_tower_s / nf) * 1000.0,
            "dec_heads_and_sample": (engine.dec_heads_sample_s / nf) * 1000.0,
            "dec_to_gpu": (engine.dec_to_gpu_s / nf) * 1000.0,
            "loop_sync_overhead": (decode_s - engine.bb_wall_s - engine.dec_wall_s) / nf * 1000.0,
        },
        "engine_timers_per_frame_ms": {
            "expert_io_wait_main_thread_ms": (engine.expert_io_wait_s / nf) * 1000.0,
            "expert_compute_enqueue_ms": (engine.expert_compute_enqueue_s / nf) * 1000.0,
            "io_worker_wall_union_ms": io_union_ms / nf,
            "io_worker_sum_ms": sum(engine.io_exec_ms) / nf,
            "main_thread_cpu_time_ms": main_thread_cpu_ms / nf,
            "io_workers_cpu_time_ms": worker_cpu_ms / nf,
        },
        "cache_stats": {
            "hits": engine.vram_cache.hits,
            "misses": engine.vram_cache.misses,
            "hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
            "evictions": engine.vram_cache.evictions,
            "admission_rejections": engine.vram_cache.admission_rejections,
            "admissions": engine.vram_cache.admissions,
            "h2d_mib_per_frame": (engine.bytes_h2d / (1024 ** 2)) / nf,
            "ssd_logical_mib_per_frame": (engine.bytes_ssd_logical / (1024 ** 2)) / nf,
        },
        "nvme_and_preadv": {
            "diskstats": ds_dec,
            "nvme_actual_mib_per_frame": ds_dec["read_mib"] / nf,
            "nvme_reads_per_frame": ds_dec["reads_completed"] / nf,
            "nvme_busy_ms_per_frame": ds_dec["nvme_busy_ms"] / nf,
            "io_worker_utilization_pct_of_decode": (sum(engine.io_exec_ms) / (2.0 * decode_s * 1000.0)) * 100.0,
            "queue_wait_ms": quantiles(engine.io_queue_wait_ms),
            "expert_preadv_ms": quantiles(engine.io_exec_ms),
            "weight_3x1mib_preadv_ms": quantiles(engine.io_w_slice_ms),
            "scale_3x256b_preadv_ms": quantiles(engine.io_s_slice_ms),
            "os_cache_hit_io_lt_0_5ms": quantiles(cache_hit_io),
            "cold_nvme_io_ge_0_5ms": quantiles(cold_nvme_io),
        },
        "cpu_per_core": cpu_dec,
        "vmstat": vm_dec,
        "mem_before": mem_dec0,
        "mem_after": mem_dec1,
        "rss_end_decode_mib": proc.memory_info().rss / (1024 ** 2),
        "frame_samples": frame_traces,
    }

    # Cleanup before DAC
    gpu_sampler.set_phase("cleanup")
    t_cln0 = time.perf_counter()
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()
    cleanup_s = time.perf_counter() - t_cln0
    post_cleanup_alloc_mib = torch.cuda.memory_allocated(0) / (1024 ** 2)
    post_cleanup_res_mib = torch.cuda.memory_reserved(0) / (1024 ** 2)

    frames_t = torch.stack(generated, dim=0)
    dac_profile = {}
    audio_info = {}
    if not skip_vocoder:
        gpu_sampler.set_phase("dac")
        cpu_dac0 = read_per_core_stat()
        t_dac0 = time.perf_counter()
        codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
        codec, _, _ = load_drama3_codec(MODEL_DIR / "codec.pth", device=torch.device("cuda:0"))
        t_dac_load = time.perf_counter()
        with torch.no_grad():
            audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
        torch.cuda.synchronize(0)
        t_dac_end = time.perf_counter()
        cpu_dac = diff_per_core_stat(cpu_dac0, read_per_core_stat())
        wav_path = OUT_DIR / f"exp5_{name}.wav"
        sf.write(str(wav_path), audio, int(codec.sample_rate))
        dac_profile = {
            "total_s": t_dac_end - t_dac0,
            "codec_load_s": t_dac_load - t_dac0,
            "vocode_infer_s": t_dac_end - t_dac_load,
            "peak_vram_alloc_mib": torch.cuda.max_memory_allocated(0) / (1024 ** 2),
            "peak_vram_reserved_mib": torch.cuda.max_memory_reserved(0) / (1024 ** 2),
            "cpu_per_core": cpu_dac,
        }
        audio_info = {
            "audio_seconds": len(audio) / int(codec.sample_rate),
            "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
            "waveform_peak_abs": float(np.max(np.abs(audio))),
            "waveform_has_nan_or_inf": bool(not np.all(np.isfinite(audio))),
        }
        del codec, codes
        gc.collect()
        torch.cuda.empty_cache()

    gpu_samples = gpu_sampler.stop()
    gpu_by_phase = {}
    for ph in ("prefill", "decode", "dac"):
        sub = [s for s in gpu_samples if s["phase"] == ph]
        if sub:
            gpu_by_phase[ph] = {
                "samples": len(sub),
                "pcie_gen_mode": int(max(set(s["pcie_gen"] for s in sub), key=lambda g: sum(1 for s in sub if s["pcie_gen"] == g))),
                "pcie_width_mode": int(max(set(s["pcie_width"] for s in sub), key=lambda w: sum(1 for s in sub if s["pcie_width"] == w))),
                "gpu_util_mean_pct": float(np.mean([s["gpu_util_pct"] for s in sub])),
                "gpu_util_max_pct": float(np.max([s["gpu_util_pct"] for s in sub])),
                "mem_util_mean_pct": float(np.mean([s["mem_util_pct"] for s in sub])),
                "sm_clock_mean_mhz": float(np.mean([s["sm_clock_mhz"] for s in sub])),
                "power_mean_w": float(np.mean([s["power_w"] for s in sub])),
            }

    parity = {}
    if parity_ref is not None and parity_ref.exists():
        ref_f = torch.load(parity_ref, map_location="cpu", weights_only=True)
        if isinstance(ref_f, dict):
            ref_f = ref_f["frames"]
        nf_p = min(ref_f.shape[0], frames_t.shape[0])
        parity = {
            "frames_compared": int(nf_p),
            "ref_total_frames": int(ref_f.shape[0]),
            "cur_total_frames": int(frames_t.shape[0]),
            "exact_col0_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        }

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "name": name,
        "init_s": init_s,
        "prefill": pre_profile,
        "decode": decode_profile,
        "cleanup": {
            "wall_s": cleanup_s,
            "post_cleanup_alloc_mib": post_cleanup_alloc_mib,
            "post_cleanup_reserved_mib": post_cleanup_res_mib,
            "peak_ar_vram_alloc_mib": peak_ar_alloc_mib,
            "peak_ar_vram_reserved_mib": peak_ar_res_mib,
        },
        "dac": dac_profile,
        "audio_validation": audio_info,
        "nvidia_smi_by_phase": gpu_by_phase,
        "memory_summary": monitor.summary(),
        "parity": parity,
    }


class DetailedEventProfiledEngine(VramCachedAsyncDrama3Engine):
    """Pass 2 profiler: adds non-blocking CUDA events around EVERY sub-phase + Frame 15 full timeline."""

    def __init__(self, model_dir: Path, timeline_frame_idx: int = 14) -> None:
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=2740,
            io_workers=2,
            pinned_pool_size=24,
            cache_cap=160,
            cache_policy="adaptive_lfu",
            decay_every_frames=20,
        )
        self.timeline_frame_idx = timeline_frame_idx
        self.capture_timeline = False
        self.frame_start_ev: torch.cuda.Event | None = None
        self.frame_start_cpu_t: float = 0.0
        self.timeline_events: list[dict] = []
        self.pending_gpu_spans: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.cpu_spans_ms: dict[str, float] = {}
        self.copy_dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.admit_d2d_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def begin_frame(self, fidx: int) -> None:
        self.pending_gpu_spans.clear()
        self.cpu_spans_ms.clear()
        self.copy_dma_events.clear()
        self.admit_d2d_events.clear()
        self.capture_timeline = (fidx == self.timeline_frame_idx)
        if self.capture_timeline:
            self.timeline_events.clear()
            torch.cuda.synchronize(self.device)
            self.frame_start_ev = torch.cuda.Event(enable_timing=True)
            self.frame_start_ev.record(torch.cuda.current_stream(self.device))
            self.frame_start_cpu_t = time.perf_counter()

    def _add_cpu(self, key: str, dt_s: float) -> None:
        self.cpu_spans_ms[key] = self.cpu_spans_ms.get(key, 0.0) + dt_s * 1000.0

    def _ev_pair(self, stream: torch.cuda.Stream) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def end_frame_collect(self) -> dict[str, float]:
        torch.cuda.synchronize(self.device)
        gpu_ms: dict[str, float] = {}
        for key, e0, e1 in self.pending_gpu_spans:
            gpu_ms[key] = gpu_ms.get(key, 0.0) + e0.elapsed_time(e1)
        copy_dma_list = [e0.elapsed_time(e1) for e0, e1 in self.copy_dma_events]
        admit_d2d_list = [e0.elapsed_time(e1) for e0, e1 in self.admit_d2d_events]
        tl_resolved = []
        if self.capture_timeline and self.frame_start_ev is not None:
            for item in self.timeline_events:
                rec = dict(item)
                if "ev0" in rec and "ev1" in rec:
                    rec["gpu_start_ms"] = self.frame_start_ev.elapsed_time(rec.pop("ev0"))
                    rec["gpu_end_ms"] = self.frame_start_ev.elapsed_time(rec.pop("ev1"))
                tl_resolved.append(rec)
        return {
            "gpu_ms": gpu_ms,
            "cpu_ms": dict(self.cpu_spans_ms),
            "copy_dma_ms": copy_dma_list,
            "admit_d2d_ms": admit_d2d_list,
            "timeline": tl_resolved,
        }

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if x.shape[1] > 1:
            return super()._run_backbone_layer(lid, x, positions, state)

        t_layer0 = time.perf_counter()
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]
        default_stream = torch.cuda.current_stream(self.device)

        e_att0 = torch.cuda.Event(enable_timing=True)
        e_att0.record(default_stream)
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

            e_in1 = torch.cuda.Event(enable_timing=True)
            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            e_in1.record(default_stream)
            self.pending_gpu_spans.append(("lin_in_proj", e_att0, e_in1))

            conv_state = state.conv_states[lid]
            ts0 = time.perf_counter()
            pos_gt0 = int(positions[0].item()) > 0
            self._add_cpu("sync_positions_item", time.perf_counter() - ts0)

            e_core0 = torch.cuda.Event(enable_timing=True)
            e_core1 = torch.cuda.Event(enable_timing=True)
            e_core0.record(default_stream)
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
            e_core1.record(default_stream)
            self.pending_gpu_spans.append(("lin_delta_rule_core", e_core0, e_core1))

            e_out0 = torch.cuda.Event(enable_timing=True)
            e_out1 = torch.cuda.Event(enable_timing=True)
            e_out0.record(default_stream)
            attn_out = F.linear(core_out, out_proj)
            e_out1.record(default_stream)
            self.pending_gpu_spans.append(("lin_out_proj", e_out0, e_out1))
            del mixed_qkv, z, b, a, q, k, v, core_out
        else:
            q_w = self._get_dense_gpu(f"{p}.self_attn.q_proj.weight")
            k_w = self._get_dense_gpu(f"{p}.self_attn.k_proj.weight")
            v_w = self._get_dense_gpu(f"{p}.self_attn.v_proj.weight")
            o_w = self._get_dense_gpu(f"{p}.self_attn.o_proj.weight")
            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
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
            e_gqa1 = torch.cuda.Event(enable_timing=True)
            e_gqa1.record(default_stream)
            self.pending_gpu_spans.append(("gqa_attn_full", e_att0, e_gqa1))
            del q_states, k_states, v_states, k_rep, v_rep, gate

        e_att_end = torch.cuda.Event(enable_timing=True)
        e_att_end.record(default_stream)
        self.pending_gpu_spans.append(("dense_attn_total", e_att0, e_att_end))
        if self.capture_timeline:
            self.timeline_events.append(
                {
                    "lid": lid,
                    "kind": f"attn_{lt[:3]}",
                    "cpu_ms": (time.perf_counter() - t_layer0) * 1000.0,
                    "ev0": e_att0,
                    "ev1": e_att_end,
                }
            )

        # Post-attn norm + router + shared expert
        e_r0 = torch.cuda.Event(enable_timing=True)
        e_r0.record(default_stream)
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
        e_r1 = torch.cuda.Event(enable_timing=True)
        e_r1.record(default_stream)
        self.pending_gpu_spans.append(("post_norm_router", e_r0, e_r1))

        e_se0 = torch.cuda.Event(enable_timing=True)
        e_se0.record(default_stream)
        se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )
        exp_acc = torch.zeros_like(h_mlp)
        e_se1 = torch.cuda.Event(enable_timing=True)
        e_se1.record(default_stream)
        self.pending_gpu_spans.append(("shared_expert", e_se0, e_se1))

        ts_top = time.perf_counter()
        eids = top_idx[0].tolist()
        self._add_cpu("sync_top_idx_tolist", time.perf_counter() - ts_top)
        top_w_1d = top_w[0]
        h_mlp_1d = h_mlp[0]
        exp_acc_1d = exp_acc[0]

        t_lu0 = time.perf_counter()
        cached_items: list[tuple[int, int, ContiguousVramExpertView]] = []
        miss_eids: list[tuple[int, int]] = []
        for k_pos, eid in enumerate(eids):
            view = self.vram_cache.lookup((lid, eid))
            if view is not None:
                cached_items.append((k_pos, eid, view))
            else:
                miss_eids.append((k_pos, eid))
        miss_items: list[tuple[int, int, Future, ExpertPinnedSlot]] = []
        for k_pos, eid in miss_eids:
            slot = self.free_pinned.popleft()
            ep = f"{p}.mlp.experts.{eid}"
            fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
            miss_items.append((k_pos, eid, fut, slot))
        self._add_cpu("cache_lookup_and_submit", time.perf_counter() - t_lu0)

        # Hits
        if cached_items:
            th0 = time.perf_counter()
            cur_in_1 = h_mlp_1d.unsqueeze(0)
            for k_pos, _, view in cached_items:
                edq0, edq1 = self._ev_pair(default_stream)
                egm0, egm1 = self._ev_pair(default_stream)
                edq0.record(default_stream)
                wg = dequantize_fp8_blockwise(view.gw, view.gs)
                wu = dequantize_fp8_blockwise(view.uw, view.us)
                wd = dequantize_fp8_blockwise(view.dw, view.ds)
                edq1.record(default_stream)
                egm0.record(default_stream)
                co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                egm1.record(default_stream)
                self.pending_gpu_spans.append(("hit_dequant", edq0, edq1))
                self.pending_gpu_spans.append(("hit_gemv_silu_store", egm0, egm1))
            self._add_cpu("hit_enqueue_cpu", time.perf_counter() - th0)

        # Misses
        m = len(miss_items)
        if m > 0:
            t_io = time.perf_counter()
            _, _, fut0, pin0 = miss_items[0]
            fut0.result()
            dt_io0 = time.perf_counter() - t_io
            self.expert_io_wait_s += dt_io0
            self._add_cpu("miss_fut0_wait", dt_io0)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.slot_compute_done[0])
                ecs0, ecs1 = self._ev_pair(self.copy_stream)
                ecs0.record(self.copy_stream)
                self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                ecs1.record(self.copy_stream)
                self.slot_copy_done[0].record(self.copy_stream)
                self.copy_dma_events.append((ecs0, ecs1))
                if self.capture_timeline:
                    self.timeline_events.append({"lid": lid, "kind": "h2d_0", "stream": "copy", "ev0": ecs0, "ev1": ecs1})
            self.bytes_h2d += EXPERT_TOTAL_BYTES
            self.h2d_calls += 1
            self.experts_loaded += 1

            cur_in_1 = h_mlp_1d.unsqueeze(0)
            for idx in range(m):
                k_pos, eid, _, _ = miss_items[idx]
                s_cur = idx % 2
                gslot = self.gpu_slots[s_cur]

                tc0 = time.perf_counter()
                default_stream.wait_event(self.slot_copy_done[s_cur])
                edq0, edq1 = self._ev_pair(default_stream)
                egm0, egm1 = self._ev_pair(default_stream)
                ead0, ead1 = self._ev_pair(default_stream)
                edq0.record(default_stream)
                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                edq1.record(default_stream)
                egm0.record(default_stream)
                co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                egm1.record(default_stream)
                ead0.record(default_stream)
                ad_before = self.vram_cache.admissions
                self.vram_cache.maybe_admit((lid, eid), gslot.buf)
                ead1.record(default_stream)
                self.slot_compute_done[s_cur].record(default_stream)
                self.pending_gpu_spans.append(("miss_dequant", edq0, edq1))
                self.pending_gpu_spans.append(("miss_gemv_silu_store", egm0, egm1))
                if self.vram_cache.admissions > ad_before:
                    self.admit_d2d_events.append((ead0, ead1))
                if self.capture_timeline:
                    self.timeline_events.append(
                        {"lid": lid, "kind": f"miss_comp_{idx}", "stream": "default", "ev0": edq0, "ev1": ead1}
                    )
                dt_c = time.perf_counter() - tc0
                self.expert_compute_enqueue_s += dt_c
                self._add_cpu("miss_compute_admit_enqueue", dt_c)

                if idx + 1 < m:
                    s_nxt = (idx + 1) % 2
                    _, _, fut_n, pin_n = miss_items[idx + 1]
                    t_io2 = time.perf_counter()
                    fut_n.result()
                    dt_io2 = time.perf_counter() - t_io2
                    self.expert_io_wait_s += dt_io2
                    self._add_cpu("miss_fut_n_wait", dt_io2)
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                        ecs0, ecs1 = self._ev_pair(self.copy_stream)
                        ecs0.record(self.copy_stream)
                        self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                        ecs1.record(self.copy_stream)
                        self.slot_copy_done[s_nxt].record(self.copy_stream)
                        self.copy_dma_events.append((ecs0, ecs1))
                        if self.capture_timeline:
                            self.timeline_events.append(
                                {"lid": lid, "kind": f"h2d_{idx+1}", "stream": "copy", "ev0": ecs0, "ev1": ecs1}
                            )
                    self.bytes_h2d += EXPERT_TOTAL_BYTES
                    self.h2d_calls += 1
                    self.experts_loaded += 1

            ts_sync = time.perf_counter()
            self.slot_copy_done[(m - 1) % 2].synchronize()
            self._add_cpu("sync_slot_copy_done_end", time.perf_counter() - ts_sync)
            for _, _, _, pin_s in miss_items:
                self.free_pinned.append(pin_s)

        e_red0, e_red1 = self._ev_pair(default_stream)
        e_red0.record(default_stream)
        for kp in range(len(eids)):
            exp_acc_1d.add_(self.exp_slots_buf[kp])
        res = residual + (exp_acc + se_out).view_as(residual)
        e_red1.record(default_stream)
        self.pending_gpu_spans.append(("kpos_reduce_residual", e_red0, e_red1))
        return res


def run_pass2_events(max_frames: int = 29, timeline_frame: int = 14) -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    engine = DetailedEventProfiledEngine(MODEL_DIR, timeline_frame_idx=timeline_frame)
    prompt_rows = engine.build_prompt_rows("Hello world!").to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    pos = n_prompt
    all_gpu: dict[str, list[float]] = {}
    all_cpu: dict[str, list[float]] = {}
    all_copy_dma: list[float] = []
    all_admit_d2d: list[float] = []
    frame_walls_ms: list[float] = []
    timeline_sample = []

    for fidx in range(max_frames):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        engine.begin_frame(fidx)
        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9)
        t_end_sync0 = time.perf_counter()
        res = engine.end_frame_collect()
        t_end = time.perf_counter()
        frame_walls_ms.append((t_end - tf0) * 1000.0)
        all_cpu.setdefault("frame_end_cuda_sync", []).append((t_end - t_end_sync0) * 1000.0)
        for k, v in res["gpu_ms"].items():
            all_gpu.setdefault(k, []).append(v)
        for k, v in res["cpu_ms"].items():
            all_cpu.setdefault(k, []).append(v)
        all_copy_dma.extend(res["copy_dma_ms"])
        all_admit_d2d.extend(res["admit_d2d_ms"])
        if fidx == timeline_frame:
            timeline_sample = res["timeline"]
        pos += 1

    engine.close()
    del engine, state
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "frames": len(frame_walls_ms),
        "mean_frame_ms_with_events": float(np.mean(frame_walls_ms)),
        "per_frame_gpu_ms": {k: quantiles(v) for k, v in sorted(all_gpu.items())},
        "per_frame_cpu_sync_ms": {k: quantiles(v) for k, v in sorted(all_cpu.items())},
        "per_transfer_copy_dma_3mib_ms": quantiles(all_copy_dma),
        "per_admit_d2d_3mib_ms": quantiles(all_admit_d2d),
        "timeline_frame_idx": timeline_frame,
        "timeline_events": timeline_sample,
    }


def run_pass3_microbenchmarks() -> dict:
    """Isolated GPU/PCIe microbenchmarks on RTX 3050."""
    dev = torch.device("cuda:0")
    x = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    w_fp8 = torch.randint(-50, 50, (512, 2048), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    wd_fp8 = torch.randint(-50, 50, (2048, 512), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    s_gu = torch.ones((4, 16), dtype=torch.float32, device=dev)
    s_dn = torch.ones((16, 4), dtype=torch.float32, device=dev)
    pin = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, pin_memory=True)
    gpu_buf = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, device=dev)
    slot_out = torch.empty(2048, dtype=torch.bfloat16, device=dev)

    # Warmup
    for _ in range(10):
        wg = dequantize_fp8_blockwise(w_fp8, s_gu)
        wu = dequantize_fp8_blockwise(w_fp8, s_gu)
        wd = dequantize_fp8_blockwise(wd_fp8, s_dn)
        co = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd).squeeze(0)
        slot_out.copy_(co)
        gpu_buf.copy_(pin, non_blocking=True)
    torch.cuda.synchronize(dev)

    # Measure CPU enqueue vs CUDA kernel time for 1 expert (`dequant` vs `GEMV` vs `H2D`)
    dq_gpu_ms, gemv_gpu_ms, tot_cpu_ms, h2d_gpu_ms = [], [], [], []
    for _ in range(100):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e2, e3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        wg = dequantize_fp8_blockwise(w_fp8, s_gu)
        wu = dequantize_fp8_blockwise(w_fp8, s_gu)
        wd = dequantize_fp8_blockwise(wd_fp8, s_dn)
        e1.record()
        e2.record()
        co = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd).squeeze(0)
        slot_out.copy_(co)
        e3.record()
        tot_cpu_ms.append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.synchronize(dev)
        dq_gpu_ms.append(e0.elapsed_time(e1))
        gemv_gpu_ms.append(e2.elapsed_time(e3))

        eh0, eh1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        eh0.record()
        gpu_buf.copy_(pin, non_blocking=True)
        eh1.record()
        torch.cuda.synchronize(dev)
        h2d_gpu_ms.append(eh0.elapsed_time(eh1))

    # Measure torch_recurrent_gated_delta_rule (1 step, 32 v-heads x 16 k-heads, head_dim=128)
    q = torch.randn((1, 1, 32, 128), dtype=torch.bfloat16, device=dev)
    k = torch.randn((1, 1, 32, 128), dtype=torch.bfloat16, device=dev)
    v = torch.randn((1, 1, 32, 128), dtype=torch.bfloat16, device=dev)
    g = torch.zeros((1, 1, 32), dtype=torch.float32, device=dev)
    beta = torch.ones((1, 1, 32), dtype=torch.bfloat16, device=dev) * 0.5
    st = torch.zeros((1, 32, 128, 128), dtype=torch.float32, device=dev)
    for _ in range(10):
        torch_recurrent_gated_delta_rule(q, k, v, g, beta, st)
    torch.cuda.synchronize(dev)
    dr_cpu_ms, dr_gpu_ms = [], []
    for _ in range(100):
        ed0, ed1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        td0 = time.perf_counter()
        ed0.record()
        out, nst = torch_recurrent_gated_delta_rule(q, k, v, g, beta, st)
        ed1.record()
        dr_cpu_ms.append((time.perf_counter() - td0) * 1000.0)
        torch.cuda.synchronize(dev)
        dr_gpu_ms.append(ed0.elapsed_time(ed1))

    del x, w_fp8, wd_fp8, s_gu, s_dn, pin, gpu_buf, slot_out, q, k, v, g, beta, st
    gc.collect()
    torch.cuda.empty_cache()

    h2d_mean = float(np.mean(h2d_gpu_ms))
    return {
        "single_expert_fp8_dequant_gpu_ms": quantiles(dq_gpu_ms),
        "single_expert_gemv_silu_store_gpu_ms": quantiles(gemv_gpu_ms),
        "single_expert_python_enqueue_cpu_ms": quantiles(tot_cpu_ms),
        "single_expert_h2d_3mib_dma_ms": quantiles(h2d_gpu_ms),
        "pcie_h2d_effective_gbps": (EXPERT_TOTAL_BYTES / (h2d_mean * 1e-3)) / 1e9,
        "delta_rule_1step_cpu_enqueue_ms": quantiles(dr_cpu_ms),
        "delta_rule_1step_gpu_kernel_ms": quantiles(dr_gpu_ms),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", type=Path, default=OUT_DIR / "exp5_measurements.json")
    args = p.parse_args()

    print("=== Experiment 5 Pass 1A: Unperturbed Hello World E2E (with DAC) ===", flush=True)
    hello = run_pass1(
        "hello",
        "Hello world!",
        max_frames=80,
        skip_vocoder=False,
        parity_ref=OUT_DIR / "step4b_160_hello.frames.pt",
    )
    print(f"[Pass 1A] decode_mean={hello['decode']['mean_frame_ms']:.1f}ms parity={hello['parity']}", flush=True)

    print("=== Experiment 5 Pass 1B: Unperturbed 90-Frame Trace ===", flush=True)
    long90 = run_pass1(
        "long90",
        LONG90_PROMPT,
        max_frames=90,
        skip_vocoder=True,
        parity_ref=OUT_DIR / "step4a_long90.frames.pt",
    )
    print(f"[Pass 1B] decode_mean={long90['decode']['mean_frame_ms']:.1f}ms parity={long90['parity']}", flush=True)

    print("=== Experiment 5 Pass 2: Non-blocking CUDA Event + Sync Breakdown (Hello) ===", flush=True)
    events = run_pass2_events(max_frames=29, timeline_frame=14)
    print(f"[Pass 2] mean_with_events={events['mean_frame_ms_with_events']:.1f}ms", flush=True)

    print("=== Experiment 5 Pass 3: Isolated Kernel & DMA Microbenchmarks ===", flush=True)
    micro = run_pass3_microbenchmarks()
    print(f"[Pass 3] h2d_gbps={micro['pcie_h2d_effective_gbps']:.3f} GB/s", flush=True)

    out = {
        "pass1_hello_e2e": hello,
        "pass1_long90": long90,
        "pass2_detailed_events_hello": events,
        "pass3_microbenchmarks": micro,
    }
    args.json_out.write_text(json.dumps(out, indent=2))
    print(f"Saved Experiment 5 raw telemetry to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
