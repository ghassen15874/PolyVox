"""Experiment 7: Read-Only Expert Dequantization Profiling & Memory Audit.

Strictly read-only / investigation-only profiling atop the accepted Experiment 6
Candidate C configuration (`CandidateCEngine`, `adaptive_lfu cap=160`).
Does NOT modify `src/inference.py`, `vram_expert_cache_engine.py`, or
`exp6_sync_free_engines.py`, and does NOT implement new optimization kernels.

Collects:
  1. Hardware GDDR6 bandwidth baseline & nvprof/profiler capability check.
  2. Exact CUPTI (`torch.profiler`) kernel trace, kernel counts, CPU dispatch
     time, CUDA duration, and VRAM temporary allocation volume for 1 expert
     (Gate dq, Up dq, Down dq, Gate GEMV, Up GEMV, SiLU*Mul, Down GEMV+scale)
     and for 1 live decode frame of Candidate C.
  3. Isolated 100-iteration CUDA-event comparison of:
       - Eager `dequantize_fp8_blockwise + F.linear` (current baseline)
       - Eager `dequantize_fp8_blockwise` with reusable BF16 scratch vs alloc
       - Pre-dequantized `BF16` `F.linear` (upper bound without dequant)
       - CUDA Graph replay of 1 eager expert (launch-overhead diagnostic)
       - Existing Experiment 3 read-only reference kernels (`triton_dequant` &
         `triton_fused_m1_accum`) + register/shared-mem telemetry
  4. Live `CandidateCEngine` ("Hello world!", 29 frames, 319/319 parity verified)
     sub-operation CUDA-event breakdown (`hit` vs `miss` `idx < m-1` vs `miss_last`
     `idx == m-1`), separating overlapped vs critical-path exposure.
  5. Real Layer-0 expert numerical equivalence audit (`FP32` ground truth vs
     PyTorch `BF16` scale truncation vs Exp 3 `FP32`-scale Triton).
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.inference import (
    Drama3State,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    torch_recurrent_gated_delta_rule,
)
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_TOTAL_BYTES,
    DirectSafetensorsReader,
    ExpertPinnedSlot,
)
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
from experiments.optimization.triton_fp8_sm86.triton_kernels import (
    triton_dequant_fp8_blockwise,
    triton_fp8_expert_mlp_m1_accum,
)

MODEL_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
OUT_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dequantization")
DATA_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")


def qstats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "sum": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "sum": float(arr.sum()),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def check_profiler_availability() -> dict:
    out = {}
    for cmd in ("ncu", "nsys", "nvprof"):
        r = subprocess.run(["which", cmd], capture_output=True, text=True)
        out[cmd] = r.stdout.strip() if r.returncode == 0 else None
    # Probe nvprof on sm_86 briefly to verify hardware support
    if out.get("nvprof"):
        r = subprocess.run(
            ["nvprof", "--version"],
            capture_output=True,
            text=True,
        )
        out["nvprof_version"] = (r.stdout + r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr) else ""
    props = torch.cuda.get_device_properties(0)
    out["gpu"] = {
        "name": props.name,
        "sm": f"{props.major}.{props.minor}",
        "sms": props.multi_processor_count,
        "l2_cache_mib": getattr(props, "L2_cache_size", 0) / (1024 ** 2),
        "max_threads_per_sm": getattr(props, "max_threads_per_multi_processor", 0),
        "shared_mem_per_block_kib": getattr(props, "shared_memory_per_block", 0) / 1024.0,
        "regs_per_multiprocessor": getattr(props, "regs_per_multiprocessor", 0),
        "total_vram_mib": props.total_memory / (1024 ** 2),
    }
    return out


def measure_dram_bandwidth() -> dict:
    dev = torch.device("cuda:0")
    results = {}
    for size_mib in (2, 16, 64):
        n_bytes = size_mib * 1024 * 1024
        src = torch.empty(n_bytes, dtype=torch.uint8, device=dev)
        dst = torch.empty(n_bytes, dtype=torch.uint8, device=dev)
        for _ in range(10):
            dst.copy_(src)
        torch.cuda.synchronize(dev)
        times_ms = []
        for _ in range(50):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            dst.copy_(src)
            e1.record()
            torch.cuda.synchronize(dev)
            times_ms.append(e0.elapsed_time(e1))
        mean_ms = float(np.mean(times_ms))
        # D2D copy reads n_bytes + writes n_bytes = 2 * n_bytes DRAM traffic
        gbps = (2.0 * n_bytes / (mean_ms * 1e-3)) / 1e9
        results[f"{size_mib}mib_copy"] = {"mean_ms": mean_ms, "p50_ms": float(np.percentile(times_ms, 50)), "effective_dram_gbps": gbps}
        del src, dst
    torch.cuda.empty_cache()
    return results


def audit_7a_single_expert_cupti() -> dict:
    """7A: Exact CUPTI kernel & allocation breakdown of one Drama 3 expert."""
    dev = torch.device("cuda:0")
    x = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    gw = torch.randint(-50, 50, (512, 2048), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    uw = torch.randint(-50, 50, (512, 2048), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    dw = torch.randint(-50, 50, (2048, 512), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    gs = torch.ones((4, 16), dtype=torch.float32, device=dev)
    us = torch.ones((4, 16), dtype=torch.float32, device=dev)
    ds = torch.ones((16, 4), dtype=torch.float32, device=dev)
    top_w = torch.tensor(0.25, dtype=torch.bfloat16, device=dev)
    slot_out = torch.empty(2048, dtype=torch.bfloat16, device=dev)

    # Record tensor layout specs (7A)
    tensor_layout = {
        "gw": {"shape": list(gw.shape), "stride": list(gw.stride()), "dtype": str(gw.dtype), "bytes": gw.numel() * gw.element_size()},
        "uw": {"shape": list(uw.shape), "stride": list(uw.stride()), "dtype": str(uw.dtype), "bytes": uw.numel() * uw.element_size()},
        "dw": {"shape": list(dw.shape), "stride": list(dw.stride()), "dtype": str(dw.dtype), "bytes": dw.numel() * dw.element_size()},
        "gs": {"shape": list(gs.shape), "stride": list(gs.stride()), "dtype": str(gs.dtype), "bytes": gs.numel() * gs.element_size()},
        "us": {"shape": list(us.shape), "stride": list(us.stride()), "dtype": str(us.dtype), "bytes": us.numel() * us.element_size()},
        "ds": {"shape": list(ds.shape), "stride": list(ds.stride()), "dtype": str(ds.dtype), "bytes": ds.numel() * ds.element_size()},
    }

    # Warmup
    for _ in range(10):
        wg = dequantize_fp8_blockwise(gw, gs)
        wu = dequantize_fp8_blockwise(uw, us)
        wd = dequantize_fp8_blockwise(dw, ds)
        co = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd).squeeze(0)
        slot_out.copy_((co * top_w).to(torch.bfloat16))
    torch.cuda.synchronize(dev)

    def profile_fn(fn, iters: int = 20):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize(dev)
        kernels = []
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time_total > 0:
                kernels.append({"name": e.name, "cuda_us": float(e.device_time_total)})
        agg_kernels = {}
        for k in kernels:
            rec = agg_kernels.setdefault(k["name"], {"calls": 0, "total_cuda_us": 0.0})
            rec["calls"] += 1
            rec["total_cuda_us"] += k["cuda_us"]
        for rec in agg_kernels.values():
            rec["calls_per_iter"] = rec["calls"] / iters
            rec["mean_cuda_us_per_iter"] = rec["total_cuda_us"] / iters

        cpu_ops = []
        mem_alloc_bytes = 0
        for a in prof.key_averages():
            if a.self_device_memory_usage > 0:
                mem_alloc_bytes += int(a.self_device_memory_usage)
            if a.cpu_time_total > 0 and not a.key.startswith("void ") and "Kernel" not in a.key:
                cpu_ops.append(
                    {
                        "op": a.key,
                        "calls_per_iter": a.count / iters,
                        "cpu_us_per_iter": a.cpu_time_total / iters,
                        "self_cpu_us_per_iter": a.self_cpu_time_total / iters,
                        "cuda_us_per_iter": a.device_time_total / iters,
                        "cuda_mem_bytes_per_iter": a.self_device_memory_usage / iters,
                    }
                )
        cpu_ops.sort(key=lambda r: r["cuda_us_per_iter"] + r["self_cpu_us_per_iter"], reverse=True)
        return {
            "total_kernels_per_iter": len(kernels) / iters,
            "total_cuda_us_per_iter": sum(k["cuda_us"] for k in kernels) / iters,
            "temp_cuda_alloc_bytes_per_iter": mem_alloc_bytes / iters,
            "kernels": agg_kernels,
            "top_aten_ops": cpu_ops[:20],
        }

    def run_dequant_only():
        wg = dequantize_fp8_blockwise(gw, gs)
        wu = dequantize_fp8_blockwise(uw, us)
        wd = dequantize_fp8_blockwise(dw, ds)
        return wg, wu, wd

    def run_full_expert():
        wg = dequantize_fp8_blockwise(gw, gs)
        wu = dequantize_fp8_blockwise(uw, us)
        wd = dequantize_fp8_blockwise(dw, ds)
        co = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd).squeeze(0)
        slot_out.copy_((co * top_w).to(torch.bfloat16))

    wg_pre = dequantize_fp8_blockwise(gw, gs)
    wu_pre = dequantize_fp8_blockwise(uw, us)
    wd_pre = dequantize_fp8_blockwise(dw, ds)
    torch.cuda.synchronize(dev)

    def run_predequant_gemv():
        co = F.linear(F.silu(F.linear(x, wg_pre)) * F.linear(x, wu_pre), wd_pre).squeeze(0)
        slot_out.copy_((co * top_w).to(torch.bfloat16))

    mid_buf = torch.empty(512, dtype=torch.bfloat16, device=dev)
    acc_1d = torch.zeros(2048, dtype=torch.bfloat16, device=dev)
    top_w_vec = torch.ones(8, dtype=torch.bfloat16, device=dev) * 0.25

    def run_exp3_triton_fused():
        triton_fp8_expert_mlp_m1_accum(x.squeeze(0), gw, gs, uw, us, dw, ds, top_w_vec, 0, acc_1d, mid_buf)

    cupti = {
        "tensor_layout": tensor_layout,
        "dequant_only_3mats": profile_fn(run_dequant_only),
        "full_eager_expert": profile_fn(run_full_expert),
        "predequant_gemv_only": profile_fn(run_predequant_gemv),
        "existing_exp3_triton_fused": profile_fn(run_exp3_triton_fused),
    }

    del x, gw, uw, dw, gs, us, ds, wg_pre, wu_pre, wd_pre, mid_buf, acc_1d, top_w_vec, slot_out
    gc.collect()
    torch.cuda.empty_cache()
    return cupti


def benchmark_7b_isolated_subops() -> dict:
    """7B: Separate Gate/Up/Down dequant & Gate/Up/SiLU/Down GEMVs + CUDA Graph comparison."""
    dev = torch.device("cuda:0")
    x = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    gw = torch.randint(-50, 50, (512, 2048), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    uw = torch.randint(-50, 50, (512, 2048), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    dw = torch.randint(-50, 50, (2048, 512), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    gs = torch.ones((4, 16), dtype=torch.float32, device=dev)
    us = torch.ones((4, 16), dtype=torch.float32, device=dev)
    ds = torch.ones((16, 4), dtype=torch.float32, device=dev)
    top_w = torch.tensor(0.25, dtype=torch.bfloat16, device=dev)
    slot_out = torch.empty(2048, dtype=torch.bfloat16, device=dev)

    # Pre-allocated reusable BF16 buffers (to isolate allocator overhead vs kernel time)
    buf_g = torch.empty((512, 2048), dtype=torch.bfloat16, device=dev)
    buf_u = torch.empty((512, 2048), dtype=torch.bfloat16, device=dev)
    buf_d = torch.empty((2048, 512), dtype=torch.bfloat16, device=dev)
    mid_buf = torch.empty(512, dtype=torch.bfloat16, device=dev)
    acc_1d = torch.zeros(2048, dtype=torch.bfloat16, device=dev)
    top_w_vec = torch.ones(8, dtype=torch.bfloat16, device=dev) * 0.25

    for _ in range(15):
        wg = dequantize_fp8_blockwise(gw, gs)
        wu = dequantize_fp8_blockwise(uw, us)
        wd = dequantize_fp8_blockwise(dw, ds)
        co = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd).squeeze(0)
        slot_out.copy_((co * top_w).to(torch.bfloat16))
        triton_dequant_fp8_blockwise(gw, gs, out_buf=buf_g)
        triton_fp8_expert_mlp_m1_accum(x.squeeze(0), gw, gs, uw, us, dw, ds, top_w_vec, 0, acc_1d, mid_buf)
    torch.cuda.synchronize(dev)

    N = 100
    spans = {k: [] for k in (
        "gate_dq_gpu_ms", "up_dq_gpu_ms", "down_dq_gpu_ms",
        "gate_gemv_gpu_ms", "up_gemv_gpu_ms", "silu_mul_gpu_ms", "down_gemv_scale_store_gpu_ms",
        "eager_total_cpu_enq_ms", "eager_total_gpu_ms",
        "reused_pre_dq_bf16_gemv_gpu_ms", "reused_pre_dq_bf16_gemv_cpu_enq_ms",
        "triton_dequant_reused_buf_3mats_gpu_ms", "triton_dequant_plus_f_linear_gpu_ms",
        "triton_fused_m1_gpu_ms", "triton_fused_m1_cpu_enq_ms",
    )}

    for _ in range(N):
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
        t0 = time.perf_counter()
        evs[0].record()
        wg = dequantize_fp8_blockwise(gw, gs)
        evs[1].record()
        wu = dequantize_fp8_blockwise(uw, us)
        evs[2].record()
        wd = dequantize_fp8_blockwise(dw, ds)
        evs[3].record()
        g_out = F.linear(x, wg)
        evs[4].record()
        u_out = F.linear(x, wu)
        evs[5].record()
        mid = F.silu(g_out) * u_out
        evs[6].record()
        co = F.linear(mid, wd).squeeze(0)
        slot_out.copy_((co * top_w).to(torch.bfloat16))
        evs[7].record()
        spans["eager_total_cpu_enq_ms"].append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.synchronize(dev)
        spans["gate_dq_gpu_ms"].append(evs[0].elapsed_time(evs[1]))
        spans["up_dq_gpu_ms"].append(evs[1].elapsed_time(evs[2]))
        spans["down_dq_gpu_ms"].append(evs[2].elapsed_time(evs[3]))
        spans["gate_gemv_gpu_ms"].append(evs[3].elapsed_time(evs[4]))
        spans["up_gemv_gpu_ms"].append(evs[4].elapsed_time(evs[5]))
        spans["silu_mul_gpu_ms"].append(evs[5].elapsed_time(evs[6]))
        spans["down_gemv_scale_store_gpu_ms"].append(evs[6].elapsed_time(evs[7]))
        spans["eager_total_gpu_ms"].append(evs[0].elapsed_time(evs[7]))

        # Pre-dequantized BF16 GEMV baseline
        p0, p1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        tc0 = time.perf_counter()
        p0.record()
        co2 = F.linear(F.silu(F.linear(x, buf_g)) * F.linear(x, buf_u), buf_d).squeeze(0)
        slot_out.copy_((co2 * top_w).to(torch.bfloat16))
        p1.record()
        spans["reused_pre_dq_bf16_gemv_cpu_enq_ms"].append((time.perf_counter() - tc0) * 1000.0)
        torch.cuda.synchronize(dev)
        spans["reused_pre_dq_bf16_gemv_gpu_ms"].append(p0.elapsed_time(p1))

        # Existing Exp 3 triton_dequant into reused scratch + F.linear
        td0, td1, td2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        td0.record()
        triton_dequant_fp8_blockwise(gw, gs, out_buf=buf_g)
        triton_dequant_fp8_blockwise(uw, us, out_buf=buf_u)
        triton_dequant_fp8_blockwise(dw, ds, out_buf=buf_d)
        td1.record()
        co3 = F.linear(F.silu(F.linear(x, buf_g)) * F.linear(x, buf_u), buf_d).squeeze(0)
        slot_out.copy_((co3 * top_w).to(torch.bfloat16))
        td2.record()
        torch.cuda.synchronize(dev)
        spans["triton_dequant_reused_buf_3mats_gpu_ms"].append(td0.elapsed_time(td1))
        spans["triton_dequant_plus_f_linear_gpu_ms"].append(td0.elapsed_time(td2))

        # Existing Exp 3 triton_fused_m1
        tf0, tf1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ttf0 = time.perf_counter()
        tf0.record()
        triton_fp8_expert_mlp_m1_accum(x.squeeze(0), gw, gs, uw, us, dw, ds, top_w_vec, 0, acc_1d, mid_buf)
        tf1.record()
        spans["triton_fused_m1_cpu_enq_ms"].append((time.perf_counter() - ttf0) * 1000.0)
        torch.cuda.synchronize(dev)
        spans["triton_fused_m1_gpu_ms"].append(tf0.elapsed_time(tf1))

    # CUDA Graph replay diagnostic of 1 eager expert (tests launch-overhead fraction)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wg_c = dequantize_fp8_blockwise(gw, gs)
        wu_c = dequantize_fp8_blockwise(uw, us)
        wd_c = dequantize_fp8_blockwise(dw, ds)
        co_c = F.linear(F.silu(F.linear(x, wg_c)) * F.linear(x, wu_c), wd_c).squeeze(0)
        slot_out.copy_((co_c * top_w).to(torch.bfloat16))
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize(dev)
    cg_cpu_ms, cg_gpu_ms = [], []
    for _ in range(N):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        g.replay()
        e1.record()
        cg_cpu_ms.append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.synchronize(dev)
        cg_gpu_ms.append(e0.elapsed_time(e1))
    spans["eager_cuda_graph_cpu_launch_ms"] = cg_cpu_ms
    spans["eager_cuda_graph_gpu_ms"] = cg_gpu_ms

    # Inspect Triton register/shared usage for sm_86 occupancy insight
    triton_attrs = {}
    try:
        from experiments.optimization.triton_fp8_sm86.triton_kernels import (
            _triton_dequant_fp8_blockwise_kernel,
            _triton_fp8_gate_up_silu_kernel,
            _triton_fp8_down_accum_kernel,
        )
        for nm, kn in [
            ("triton_dequant", _triton_dequant_fp8_blockwise_kernel),
            ("triton_gate_up_silu", _triton_fp8_gate_up_silu_kernel),
            ("triton_down_accum", _triton_fp8_down_accum_kernel),
        ]:
            if kn.cache:
                for ck in kn.cache.values():
                    if hasattr(ck, "n_regs"):
                        triton_attrs[nm] = {
                            "n_regs": getattr(ck, "n_regs", None),
                            "n_spills": getattr(ck, "n_spills", None),
                            "shared": getattr(ck.metadata, "shared", None) if hasattr(ck, "metadata") else None,
                            "num_warps": getattr(ck.metadata, "num_warps", None) if hasattr(ck, "metadata") else None,
                        }
                        break
    except Exception as exc:
        triton_attrs["error"] = str(exc)

    del g, x, gw, uw, dw, gs, us, ds, buf_g, buf_u, buf_d, mid_buf, acc_1d, top_w_vec, slot_out
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "isolated_quantiles": {k: qstats(v) for k, v in spans.items()},
        "triton_sm86_kernel_attrs": triton_attrs,
    }


class LiveDequantProfiledCandidateCEngine(CandidateCEngine):
    """Live Candidate C instrumented with non-blocking CUDA events for 7B sub-operations."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(model_dir=model_dir, audit_events=False)
        self.frame_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.frame_cpu_enq_ms: dict[str, float] = {}

    def begin_frame_prof(self) -> None:
        self.frame_events.clear()
        self.frame_cpu_enq_ms.clear()

    def collect_frame_prof(self) -> tuple[dict[str, float], dict[str, float]]:
        torch.cuda.synchronize(self.device)
        gpu_sums: dict[str, float] = {}
        for k, e0, e1 in self.frame_events:
            gpu_sums[k] = gpu_sums.get(k, 0.0) + e0.elapsed_time(e1)
        return gpu_sums, dict(self.frame_cpu_enq_ms)

    def _run_expert_profiled(
        self,
        tag_prefix: str,  # "hit" | "miss_mid" | "miss_last"
        k_pos: int,
        gw: torch.Tensor, gs: torch.Tensor,
        uw: torch.Tensor, us: torch.Tensor,
        dw: torch.Tensor, ds: torch.Tensor,
        cur_in_1: torch.Tensor,
        top_w_1d: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> None:
        t0 = time.perf_counter()
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
        evs[0].record(stream)
        wg = dequantize_fp8_blockwise(gw, gs)
        evs[1].record(stream)
        wu = dequantize_fp8_blockwise(uw, us)
        evs[2].record(stream)
        wd = dequantize_fp8_blockwise(dw, ds)
        evs[3].record(stream)
        g_out = F.linear(cur_in_1, wg)
        evs[4].record(stream)
        u_out = F.linear(cur_in_1, wu)
        evs[5].record(stream)
        mid = F.silu(g_out) * u_out
        evs[6].record(stream)
        co = F.linear(mid, wd).squeeze(0)
        self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
        evs[7].record(stream)
        self.frame_cpu_enq_ms[tag_prefix] = self.frame_cpu_enq_ms.get(tag_prefix, 0.0) + (time.perf_counter() - t0) * 1000.0
        self.frame_events.extend(
            [
                (f"{tag_prefix}_gate_dq", evs[0], evs[1]),
                (f"{tag_prefix}_up_dq", evs[1], evs[2]),
                (f"{tag_prefix}_down_dq", evs[2], evs[3]),
                (f"{tag_prefix}_gate_gemv", evs[3], evs[4]),
                (f"{tag_prefix}_up_gemv", evs[4], evs[5]),
                (f"{tag_prefix}_silu_mul", evs[5], evs[6]),
                (f"{tag_prefix}_down_gemv_store", evs[6], evs[7]),
            ]
        )

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if x.shape[1] > 1:
            return super()._run_backbone_layer(lid, x, positions, state)

        # Call exact attention + router logic up to expert loop cleanly via parent copy without altering behavior:
        # We run the exact same CandidateCEngine layer ops with _run_expert_profiled inside seq_len == 1.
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
            pos_gt0 = self._cur_decode_pos > 0 if (self._use_cpu_pos and self._cur_decode_pos is not None) else int(positions[0].item()) > 0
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
            from src.inference import rms_norm_gated, torch_recurrent_gated_delta_rule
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
            from src.inference import apply_partial_rope_neox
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

        exp_acc = torch.zeros_like(h_mlp)
        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)

        eids = top_idx[0].tolist()
        top_w_1d = top_w[0]
        h_mlp_1d = h_mlp[0]
        exp_acc_1d = exp_acc[0]

        cached_items = []
        miss_eids = []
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

        if cached_items:
            cur_in_1 = h_mlp_1d.unsqueeze(0)
            for k_pos, _, view in cached_items:
                self._run_expert_profiled(
                    "hit", k_pos, view.gw, view.gs, view.uw, view.us, view.dw, view.ds, cur_in_1, top_w_1d, default_stream
                )

        m = len(miss_items)
        if m > 0:
            t_io = time.perf_counter()
            _, _, fut0, pin0 = miss_items[0]
            fut0.result()
            self.expert_io_wait_s += time.perf_counter() - t_io
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.slot_compute_done[0])
                self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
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
                tag = "miss_last" if (idx == m - 1) else "miss_mid"

                t_c = time.perf_counter()
                default_stream.wait_event(self.slot_copy_done[s_cur])
                self._run_expert_profiled(
                    tag, k_pos, gslot.gw, gslot.gs, gslot.uw, gslot.us, gslot.dw, gslot.ds, cur_in_1, top_w_1d, default_stream
                )
                ead0, ead1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ead0.record(default_stream)
                ad0 = self.vram_cache.admissions
                self.vram_cache.maybe_admit((lid, eid), gslot.buf)
                ead1.record(default_stream)
                if self.vram_cache.admissions > ad0:
                    self.frame_events.append(("miss_admit_d2d", ead0, ead1))
                self.slot_compute_done[s_cur].record(default_stream)
                self.expert_compute_enqueue_s += time.perf_counter() - t_c

                if idx + 1 < m:
                    s_nxt = (idx + 1) % 2
                    _, _, fut_n, pin_n = miss_items[idx + 1]
                    t_io2 = time.perf_counter()
                    fut_n.result()
                    self.expert_io_wait_s += time.perf_counter() - t_io2
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                        self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                        self.slot_copy_done[s_nxt].record(self.copy_stream)
                        self._mark_pinned_slot_pending_copy(pin_n)
                    self.bytes_h2d += EXPERT_TOTAL_BYTES
                    self.h2d_calls += 1
                    self.experts_loaded += 1

            for _, _, _, pin_s in miss_items:
                self.free_pinned.append(pin_s)

        for kp in range(len(eids)):
            exp_acc_1d.add_(self.exp_slots_buf[kp])

        return residual + (exp_acc + se_out).view_as(residual)


def profile_live_candidate_c() -> dict:
    """7B Live Pipeline: Candidate C on 'Hello world!' + 1-frame CUPTI trace."""
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    engine = LiveDequantProfiledCandidateCEngine(MODEL_DIR)
    prompt_rows = engine.build_prompt_rows("Hello world!").to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    pos = n_prompt
    generated = []
    per_frame_gpu: dict[str, list[float]] = {}
    per_frame_cpu: dict[str, list[float]] = {}
    frame_walls = []
    cupti_frame_summary = {}

    for fidx in range(80):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        engine.begin_frame_prof()
        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        if fidx == 14:
            # Capture full CUPTI trace of one steady-state live Candidate C frame (backbone + decode)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True) as prof:
                h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
                cur_frame = engine.decode_frame_profiled(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
                torch.cuda.synchronize(engine.device)
            k_counts = {}
            total_k = 0
            total_k_us = 0.0
            dq_k_us = 0.0
            dq_k_cnt = 0
            gemm_k_us = 0.0
            gemm_k_cnt = 0
            mem_alloc = 0
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time_total > 0:
                    total_k += 1
                    total_k_us += e.device_time_total
                    nm = e.name
                    if "direct_copy_kernel_cuda" in nm or "bfloat16_copy_kernel_cuda" in nm or "MulFunctor" in nm:
                        dq_k_us += e.device_time_total
                        dq_k_cnt += 1
                    if "gemv" in nm.lower() or "gemm" in nm.lower() or "cublas" in nm.lower() or "cutlass" in nm.lower() or "nvjet" in nm.lower():
                        gemm_k_us += e.device_time_total
                        gemm_k_cnt += 1
                    short = nm.split("(")[0].split("<")[0][-60:]
                    r = k_counts.setdefault(short, {"calls": 0, "cuda_us": 0.0})
                    r["calls"] += 1
                    r["cuda_us"] += e.device_time_total
            for a in prof.key_averages():
                if a.self_device_memory_usage > 0:
                    mem_alloc += int(a.self_device_memory_usage)
            top_k = sorted(k_counts.items(), key=lambda kv: kv[1]["cuda_us"], reverse=True)[:15]
            cupti_frame_summary = {
                "frame_idx": 14,
                "total_cuda_kernels": total_k,
                "total_cuda_ms": total_k_us / 1000.0,
                "dequant_pattern_kernels": dq_k_cnt,
                "dequant_pattern_cuda_ms": dq_k_us / 1000.0,
                "gemm_gemv_kernels": gemm_k_cnt,
                "gemm_gemv_cuda_ms": gemm_k_us / 1000.0,
                "total_cuda_temp_alloc_mib": mem_alloc / (1024 ** 2),
                "top_15_kernels": [{"name": k, **v} for k, v in top_k],
            }
        else:
            h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
            cur_frame = engine.decode_frame_profiled(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
        g_sums, c_sums = engine.collect_frame_prof()
        frame_walls.append((time.perf_counter() - tf0) * 1000.0)
        for k, v in g_sums.items():
            per_frame_gpu.setdefault(k, []).append(v)
        for k, v in c_sums.items():
            per_frame_cpu.setdefault(k, []).append(v)
        pos += 1

    frames_t = torch.stack(generated, dim=0)
    ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    nf = min(ref_f.shape[0], frames_t.shape[0])
    parity = {
        "exact_all_codebook_matches": int((ref_f[:nf] == frames_t[:nf]).sum().item()),
        "total_codebook_entries": int(nf * frames_t.shape[1]),
    }

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "frames": len(generated),
        "parity": parity,
        "live_frame_wall_ms_with_events": qstats(frame_walls),
        "live_per_frame_gpu_ms": {k: qstats(v) for k, v in sorted(per_frame_gpu.items())},
        "live_per_frame_cpu_enq_ms": {k: qstats(v) for k, v in sorted(per_frame_cpu.items())},
        "live_frame14_cupti": cupti_frame_summary,
    }


def audit_real_layer0_precision() -> dict:
    """Measure exact numerical precision using real Drama 3 Layer-0 experts 0..7."""
    dev = torch.device("cuda:0")
    reader = DirectSafetensorsReader(MODEL_DIR)
    torch.manual_seed(42)
    x = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    ref_out = torch.zeros(2048, dtype=torch.float32, device=dev)
    pt_out = torch.zeros(2048, dtype=torch.bfloat16, device=dev)
    tr_f32scale_out = torch.zeros(2048, dtype=torch.bfloat16, device=dev)
    mid_buf = torch.empty(512, dtype=torch.bfloat16, device=dev)
    top_w_f32 = torch.full((8,), 0.125, dtype=torch.float32, device=dev)
    top_w_bf16 = top_w_f32.to(torch.bfloat16)

    per_tensor_dq_diffs = []
    for k_pos, eid in enumerate(range(8)):
        ep = f"model.language_model.layers.0.mlp.experts.{eid}"
        gw = reader.read_tensor_cpu(f"{ep}.gate_proj.weight").to(dev)
        gs = reader.read_tensor_cpu(f"{ep}.gate_proj.weight_scale_inv").to(dev)
        uw = reader.read_tensor_cpu(f"{ep}.up_proj.weight").to(dev)
        us = reader.read_tensor_cpu(f"{ep}.up_proj.weight_scale_inv").to(dev)
        dw = reader.read_tensor_cpu(f"{ep}.down_proj.weight").to(dev)
        ds = reader.read_tensor_cpu(f"{ep}.down_proj.weight_scale_inv").to(dev)

        # True FP32 dequant + FP32 MLP
        wg32 = (gw.float().view(4, 128, 16, 128) * gs[:, None, :, None]).reshape(512, 2048)
        wu32 = (uw.float().view(4, 128, 16, 128) * us[:, None, :, None]).reshape(512, 2048)
        wd32 = (dw.float().view(16, 128, 4, 128) * ds[:, None, :, None]).reshape(2048, 512)
        co32 = F.linear(F.silu(F.linear(x.float(), wg32)) * F.linear(x.float(), wu32), wd32).squeeze(0)
        ref_out += co32 * top_w_f32[k_pos]

        # PyTorch reference dequantize_fp8_blockwise (BF16 scale truncation + BF16 GEMV)
        wg = dequantize_fp8_blockwise(gw, gs)
        wu = dequantize_fp8_blockwise(uw, us)
        wd = dequantize_fp8_blockwise(dw, ds)
        co = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd).squeeze(0)
        pt_out.add_((co * top_w_bf16[k_pos]).to(torch.bfloat16))

        # Compare dequantized matrix mismatch if scale_inv is kept FP32 before BF16 cast vs scale_inv.to(bf16)
        wg_f32s = (gw.float().view(4, 128, 16, 128) * gs[:, None, :, None]).reshape(512, 2048).to(torch.bfloat16)
        per_tensor_dq_diffs.append(float((wg - wg_f32s).abs().max().item()))

        # Existing Exp 3 Triton fused M=1 kernel (uses FP32 scale_inv)
        triton_fp8_expert_mlp_m1_accum(x.squeeze(0), gw, gs, uw, us, dw, ds, top_w_bf16, k_pos, tr_f32scale_out, mid_buf)

    reader.close()
    pt_vs_fp32 = (pt_out.float() - ref_out).abs()
    tr_vs_fp32 = (tr_f32scale_out.float() - ref_out).abs()
    tr_vs_pt = (tr_f32scale_out.float() - pt_out.float()).abs()
    cos_pt_tr = float(F.cosine_similarity(tr_f32scale_out.float(), pt_out.float(), dim=0).item())

    del x, ref_out, pt_out, tr_f32scale_out, mid_buf, top_w_f32, top_w_bf16
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "max_weight_dq_diff_f32scale_vs_bf16scale": max(per_tensor_dq_diffs),
        "pytorch_bf16_vs_fp32_exact": {"max_abs": float(pt_vs_fp32.max().item()), "mean_abs": float(pt_vs_fp32.mean().item())},
        "exp3_triton_vs_fp32_exact": {"max_abs": float(tr_vs_fp32.max().item()), "mean_abs": float(tr_vs_fp32.mean().item())},
        "exp3_triton_vs_pytorch_bf16": {"max_abs": float(tr_vs_pt.max().item()), "mean_abs": float(tr_vs_pt.mean().item()), "cos_sim": cos_pt_tr},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Checking hardware & profilers...", flush=True)
    hw = check_profiler_availability()
    print("2. Measuring RTX 3050 GDDR6 DRAM bandwidth...", flush=True)
    bw = measure_dram_bandwidth()
    print("3. Running 7A CUPTI audit of single expert & alternatives...", flush=True)
    cupti_1 = audit_7a_single_expert_cupti()
    print("4. Running 7B isolated sub-operation & CUDA Graph benchmarks...", flush=True)
    iso_7b = benchmark_7b_isolated_subops()
    print("5. Running 7B live Candidate C pipeline sub-op & Frame 14 CUPTI trace...", flush=True)
    live_7b = profile_live_candidate_c()
    print("6. Auditing Layer-0 real expert FP8 vs BF16 vs FP32 precision...", flush=True)
    prec = audit_real_layer0_precision()

    out = {
        "hardware_and_profilers": hw,
        "dram_bandwidth_calibration": bw,
        "audit_7a_single_expert_cupti": cupti_1,
        "isolated_7b_subops": iso_7b,
        "live_candidate_c_7b": live_7b,
        "precision_audit_layer0": prec,
    }
    out_path = OUT_DIR / "exp7_measurements.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved Experiment 7 measurements to {out_path} (parity={live_7b['parity']})", flush=True)


if __name__ == "__main__":
    main()
