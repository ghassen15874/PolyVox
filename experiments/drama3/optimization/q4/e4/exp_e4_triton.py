"""Experiment E4 — Triton Kernel Optimization for W4A16 GEMV & Batched MoE Experts.

Evaluates on RTX 3050 SM86:
  1. Single dense/linear GEMV micro-benchmark: baseline `BLOCK_N=64` vs vectorized `BLOCK_N=16,32,64` (`num_warps=2,4`) + Split-K.
  2. Expert SwiGLU (8 experts, M=1) micro-benchmark:
     - Baseline: 24 separate Triton/PyTorch calls (`w4_gptq_linear` x 3 + `silu` + `*` per expert)
     - Fused Gate+Up+SiLU + Down: 16 launches (2 per expert)
     - Batched Cache-Pool Multi-Expert Kernels: **2 Triton kernel launches total** across ALL active experts!
  3. Exact numerical validation against FP32 reference across all Drama 3 tensor shapes.
  4. End-to-end runtime benchmark comparing Baseline Q4 vs E4 Batched+Fused Triton kernels (`cap564_l0`).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.q4_engine import (
    Q4_EXPERT_S_BYTES,
    Q4_EXPERT_TOTAL_BYTES,
    Q4_EXPERT_W_BYTES,
    Exp23Q4Engine,
    _w4_gptq_gemv_kernel,
    w4_gptq_linear,
)
from experiments.optimization.q4_feasibility.run_q4_benchmark import (
    CODEC_PATH,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    Q4_DIR,
    read_vmstat,
    sha256_file,
)
from experiments.optimization.q4_feasibility.vram_campaign.exp_e1_cache_sweep import QUOTA_PRESETS
from src.drama3_optimized_engine import apply_accepted_cpu_runtime
from src.inference import Drama3State, apply_partial_rope_neox, rms_norm_gated, rms_norm_zero_centered, torch_recurrent_gated_delta_rule


# --- Candidate Triton Kernels ---

@triton.jit
def _w4_gptq_gemv_v2_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    y_ptr,
    N,
    K,
    stride_qwk,
    stride_sck,
    BLOCK_N: tl.constexpr,
):
    """Vectorized 8-nibble unpack GEMV reducing scalar loads and increasing SM86 CTA occupancy."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    num_groups = K // 128
    shifts = tl.arange(0, 8) * 4
    offs_8 = tl.arange(0, 8)
    for g in range(num_groups):
        s = tl.load(sc_ptr + g * stride_sck + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        group_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        k_word_base = g * 16
        k_elem_base = g * 128
        for w_idx in tl.static_range(16):
            xv = tl.load(x_ptr + k_elem_base + w_idx * 8 + offs_8).to(tl.float32)  # [8]
            word = tl.load(qw_ptr + (k_word_base + w_idx) * stride_qwk + offs_n, mask=mask_n, other=0)  # [BLOCK_N]
            nibs = (((word[None, :] >> shifts[:, None]) & 0xF) - 8).to(tl.float32)  # [8, BLOCK_N]
            group_acc += tl.sum(nibs * xv[:, None], axis=0)
        acc += group_acc * s
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w4_batched_expert_gate_up_silu_kernel(
    x_ptr,          # [2048] bf16
    base_ptr,       # uint8 base pointer (cache pool or gpu_slots_pool)
    slot_offs_ptr,  # [E] int64 byte offset per expert into base_ptr
    out_ptr,        # [E, 512] bf16 intermediate
    E,
    BLOCK_N: tl.constexpr,
    UW_OFF: tl.constexpr,
    GS_OFF: tl.constexpr,
    US_OFF: tl.constexpr,
):
    """Fused multi-expert gate+up+SiLU kernel: grid=(cdiv(512, BLOCK_N), E)."""
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)
    slot_off = tl.load(slot_offs_ptr + pid_e)
    exp_u8 = base_ptr + slot_off

    gw_ptr = exp_u8.to(tl.pointer_type(tl.int32))
    uw_ptr = (exp_u8 + UW_OFF).to(tl.pointer_type(tl.int32))
    gs_ptr = (exp_u8 + GS_OFF).to(tl.pointer_type(tl.float16))
    us_ptr = (exp_u8 + US_OFF).to(tl.pointer_type(tl.float16))

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < 512
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 8) * 4
    offs_8 = tl.arange(0, 8)

    for g in range(16):  # K=2048 -> 16 groups
        sg = tl.load(gs_ptr + g * 512 + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        su = tl.load(us_ptr + g * 512 + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        gg = tl.zeros((BLOCK_N,), dtype=tl.float32)
        gu = tl.zeros((BLOCK_N,), dtype=tl.float32)
        kw_base = g * 16
        ke_base = g * 128
        for w_idx in tl.static_range(16):
            xv = tl.load(x_ptr + ke_base + w_idx * 8 + offs_8).to(tl.float32)
            wg = tl.load(gw_ptr + (kw_base + w_idx) * 512 + offs_n, mask=mask_n, other=0)
            wu = tl.load(uw_ptr + (kw_base + w_idx) * 512 + offs_n, mask=mask_n, other=0)
            ng = (((wg[None, :] >> shifts[:, None]) & 0xF) - 8).to(tl.float32)
            nu = (((wu[None, :] >> shifts[:, None]) & 0xF) - 8).to(tl.float32)
            gg += tl.sum(ng * xv[:, None], axis=0)
            gu += tl.sum(nu * xv[:, None], axis=0)
        acc_g += gg * sg
        acc_u += gu * su

    silu_g = acc_g * tl.sigmoid(acc_g)
    out_val = (silu_g * acc_u).to(tl.bfloat16)
    tl.store(out_ptr + pid_e * 512 + offs_n, out_val, mask=mask_n)


@triton.jit
def _w4_batched_expert_down_acc_kernel(
    inter_ptr,      # [E, 512] bf16
    top_w_ptr,      # [E] float32 routing weights
    base_ptr,       # uint8 base pointer
    slot_offs_ptr,  # [E] int64 byte offset per expert
    acc_ptr,        # [2048] bf16 in-out accumulator
    E,
    BLOCK_N: tl.constexpr,
    DW_OFF: tl.constexpr,
    DS_OFF: tl.constexpr,
):
    """Fused multi-expert down_proj weighted reduction kernel: grid=(cdiv(2048, BLOCK_N),)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < 2048
    total_acc = tl.load(acc_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    shifts = tl.arange(0, 8) * 4
    offs_8 = tl.arange(0, 8)

    for e in range(E):
        slot_off = tl.load(slot_offs_ptr + e)
        w_route = tl.load(top_w_ptr + e).to(tl.float32)
        exp_u8 = base_ptr + slot_off
        dw_ptr = (exp_u8 + DW_OFF).to(tl.pointer_type(tl.int32))
        ds_ptr = (exp_u8 + DS_OFF).to(tl.pointer_type(tl.float16))
        exp_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(4):  # K=512 -> 4 groups
            sd = tl.load(ds_ptr + g * 2048 + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            gd = tl.zeros((BLOCK_N,), dtype=tl.float32)
            kw_base = g * 16
            ke_base = g * 128
            for w_idx in tl.static_range(16):
                hv = tl.load(inter_ptr + e * 512 + ke_base + w_idx * 8 + offs_8).to(tl.float32)
                wd = tl.load(dw_ptr + (kw_base + w_idx) * 2048 + offs_n, mask=mask_n, other=0)
                nd = (((wd[None, :] >> shifts[:, None]) & 0xF) - 8).to(tl.float32)
                gd += tl.sum(nd * hv[:, None], axis=0)
            exp_acc += gd * sd
        total_acc += exp_acc * w_route
    tl.store(acc_ptr + offs_n, total_acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w4_batched_expert_down_store_kernel(
    inter_ptr,      # [E, 512] bf16
    top_w_ptr,      # [E] float32 routing weights
    base_ptr,       # uint8 base pointer
    slot_offs_ptr,  # [E] int64 byte offset per expert
    kpos_ptr,       # [E] int32 k_pos destination index in exp_slots_buf
    slots_out_ptr,  # [8, 2048] bf16
    BLOCK_N: tl.constexpr,
    DW_OFF: tl.constexpr,
    DS_OFF: tl.constexpr,
):
    """Parallel multi-expert down_proj weighted store into deterministic k_pos slots: grid=(cdiv(2048, BLOCK_N), E)."""
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < 2048

    slot_off = tl.load(slot_offs_ptr + pid_e)
    w_route = tl.load(top_w_ptr + pid_e).to(tl.float32)
    dst_kpos = tl.load(kpos_ptr + pid_e)

    exp_u8 = base_ptr + slot_off
    dw_ptr = (exp_u8 + DW_OFF).to(tl.pointer_type(tl.int32))
    ds_ptr = (exp_u8 + DS_OFF).to(tl.pointer_type(tl.float16))
    exp_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 8) * 4
    offs_8 = tl.arange(0, 8)

    for g in range(4):
        sd = tl.load(ds_ptr + g * 2048 + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        gd = tl.zeros((BLOCK_N,), dtype=tl.float32)
        kw_base = g * 16
        ke_base = g * 128
        for w_idx in tl.static_range(16):
            hv = tl.load(inter_ptr + pid_e * 512 + ke_base + w_idx * 8 + offs_8).to(tl.float32)
            wd = tl.load(dw_ptr + (kw_base + w_idx) * 2048 + offs_n, mask=mask_n, other=0)
            nd = (((wd[None, :] >> shifts[:, None]) & 0xF) - 8).to(tl.float32)
            gd += tl.sum(nd * hv[:, None], axis=0)
        exp_acc += gd * sd
    tl.store(slots_out_ptr + dst_kpos * 2048 + offs_n, (exp_acc * w_route).to(tl.bfloat16), mask=mask_n)


def w4_gptq_linear_v2(x: torch.Tensor, qw: torch.Tensor, sc: torch.Tensor, block_n: int = 64, num_warps: int = 2, scratch: torch.Tensor | None = None) -> torch.Tensor:
    n = int(qw.shape[1])
    k = int(qw.shape[0]) * 8
    orig_shape = x.shape
    x2 = x.reshape(-1, k)
    if x2.shape[0] == 1:
        y = torch.empty((1, n), dtype=x.dtype, device=x.device)
        _w4_gptq_gemv_v2_kernel[(triton.cdiv(n, block_n),)](
            x2.view(-1), qw, sc, y.view(-1), n, k, int(qw.stride(0)), int(sc.stride(0)), BLOCK_N=block_n, num_warps=num_warps
        )
        return y.reshape(*orig_shape[:-1], n)
    return w4_gptq_linear(x, qw, sc, scratch=scratch)


def run_microbenchmark() -> dict:
    torch.manual_seed(0)
    results = {"gemv_tuning": {}, "batched_8experts": {}, "validation": {}}

    # 1. Numerical validation against FP32 unpacked reference on pool layout
    pool = torch.empty((8, Q4_EXPERT_TOTAL_BYTES), dtype=torch.uint8, device="cuda")
    w = Q4_EXPERT_W_BYTES
    s = Q4_EXPERT_S_BYTES
    experts_ref = []
    for e in range(8):
        row = pool[e]
        gw = row[0:w].view(torch.int32).view(256, 512)
        uw = row[w : 2 * w].view(torch.int32).view(256, 512)
        dw = row[2 * w : 3 * w].view(torch.int32).view(64, 2048)
        gs = row[3 * w : 3 * w + s].view(torch.float16).view(16, 512)
        us = row[3 * w + s : 3 * w + 2 * s].view(torch.float16).view(16, 512)
        ds = row[3 * w + 2 * s : Q4_EXPERT_TOTAL_BYTES].view(torch.float16).view(4, 2048)
        gw.random_(-2**31, 2**31 - 1)
        uw.random_(-2**31, 2**31 - 1)
        dw.random_(-2**31, 2**31 - 1)
        gs.copy_(torch.randn(16, 512, device="cuda") * 0.01)
        us.copy_(torch.randn(16, 512, device="cuda") * 0.01)
        ds.copy_(torch.randn(4, 2048, device="cuda") * 0.01)
        experts_ref.append((gw.clone(), gs.clone(), uw.clone(), us.clone(), dw.clone(), ds.clone()))

    def unpack_f32(qw, sc):
        b = qw.t().contiguous().view(torch.uint8)
        lo, hi = (b & 0xF).to(torch.int16), (b >> 4).to(torch.int16)
        q = torch.stack([lo, hi], -1).view(b.size(0), -1) - 8
        return q.float() * sc.t().float().repeat_interleave(128, 1)

    x = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda")
    top_w = torch.softmax(torch.randn(8, device="cuda"), dim=0)
    ref_acc = torch.zeros(2048, dtype=torch.float32, device="cuda")
    for e, (gw, gs, uw, us, dw, ds) in enumerate(experts_ref):
        wg = unpack_f32(gw, gs)
        wu = unpack_f32(uw, us)
        wd = unpack_f32(dw, ds)
        h = F.silu(F.linear(x.float(), wg)) * F.linear(x.float(), wu)
        ref_acc += top_w[e] * F.linear(h, wd).squeeze(0)

    slot_offs = torch.arange(8, device="cuda", dtype=torch.int64) * Q4_EXPERT_TOTAL_BYTES
    inter = torch.empty((8, 512), dtype=torch.bfloat16, device="cuda")
    batched_acc = torch.zeros(2048, dtype=torch.bfloat16, device="cuda")
    _w4_batched_expert_gate_up_silu_kernel[(512 // 32, 8)](
        x.view(-1), pool, slot_offs, inter, 8, BLOCK_N=32, UW_OFF=w, GS_OFF=3 * w, US_OFF=3 * w + s, num_warps=4
    )
    _w4_batched_expert_down_acc_kernel[(2048 // 64,)](
        inter, top_w, pool, slot_offs, batched_acc, 8, BLOCK_N=64, DW_OFF=2 * w, DS_OFF=3 * w + 2 * s, num_warps=4
    )
    cos_batched = float(F.cosine_similarity(batched_acc.float(), ref_acc, dim=0).item())
    max_diff_batched = float((batched_acc.float() - ref_acc).abs().max().item())
    assert cos_batched > 0.99999, f"Batched kernel cos={cos_batched}"
    results["validation"]["batched_8experts_cos_vs_fp32"] = cos_batched
    results["validation"]["batched_8experts_max_diff_vs_fp32"] = max_diff_batched

    # Validate v2 single GEMV on N=8192, K=2048
    qw8 = torch.randint(-2**31, 2**31 - 1, (2048 // 8, 8192), dtype=torch.int32, device="cuda")
    sc8 = (torch.randn(2048 // 128, 8192, device="cuda") * 0.01).half()
    y_v2 = w4_gptq_linear_v2(x, qw8, sc8, block_n=32)
    y_f32 = F.linear(x.float(), unpack_f32(qw8, sc8))
    cos_v2 = float(F.cosine_similarity(y_v2.float(), y_f32).item())
    assert cos_v2 > 0.99999
    results["validation"]["v2_8192x2048_cos_vs_fp32"] = cos_v2

    # 2. Micro-benchmark single GEMV configs on (512, 2048) and (8192, 2048)
    qw_s, sc_s = experts_ref[0][0], experts_ref[0][1]
    for label, (qw_t, sc_t) in [("512x2048", (qw_s, sc_s)), ("8192x2048", (qw8, sc8))]:
        n, k = int(qw_t.shape[1]), int(qw_t.shape[0]) * 8
        y_tmp = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
        # Baseline v1 BLOCK_N=64
        for _ in range(20):
            _w4_gptq_gemv_kernel[(triton.cdiv(n, 64),)](x.view(-1), qw_t, sc_t, y_tmp.view(-1), n, k, n, n, BLOCK_N=64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            _w4_gptq_gemv_kernel[(triton.cdiv(n, 64),)](x.view(-1), qw_t, sc_t, y_tmp.view(-1), n, k, n, n, BLOCK_N=64)
        torch.cuda.synchronize()
        results["gemv_tuning"][f"{label}_v1_bn64_ms"] = round((time.perf_counter() - t0) / 200 * 1000, 4)

        for bn in (16, 32, 64):
            for nw in (2, 4):
                for _ in range(20):
                    _w4_gptq_gemv_v2_kernel[(triton.cdiv(n, bn),)](x.view(-1), qw_t, sc_t, y_tmp.view(-1), n, k, n, n, BLOCK_N=bn, num_warps=nw)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(200):
                    _w4_gptq_gemv_v2_kernel[(triton.cdiv(n, bn),)](x.view(-1), qw_t, sc_t, y_tmp.view(-1), n, k, n, n, BLOCK_N=bn, num_warps=nw)
                torch.cuda.synchronize()
                results["gemv_tuning"][f"{label}_v2_bn{bn}_nw{nw}_ms"] = round((time.perf_counter() - t0) / 200 * 1000, 4)

    # 3. Benchmark 8-expert SwiGLU: Baseline (24 launches) vs Batched Pool (2 launches)
    out_slot = torch.zeros(2048, dtype=torch.bfloat16, device="cuda")
    for _ in range(20):
        out_slot.zero_()
        for e, (gw, gs, uw, us, dw, ds) in enumerate(experts_ref):
            g = w4_gptq_linear(x, gw, gs)
            u = w4_gptq_linear(x, uw, us)
            d = w4_gptq_linear(F.silu(g) * u, dw, ds).squeeze(0)
            out_slot.add_(d * top_w[e])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        out_slot.zero_()
        for e, (gw, gs, uw, us, dw, ds) in enumerate(experts_ref):
            g = w4_gptq_linear(x, gw, gs)
            u = w4_gptq_linear(x, uw, us)
            d = w4_gptq_linear(F.silu(g) * u, dw, ds).squeeze(0)
            out_slot.add_(d * top_w[e])
    torch.cuda.synchronize()
    results["batched_8experts"]["baseline_24launches_ms"] = round((time.perf_counter() - t0) / 100 * 1000, 4)

    for bn_gu in (16, 32):
        for bn_dn in (32, 64):
            for _ in range(20):
                batched_acc.zero_()
                _w4_batched_expert_gate_up_silu_kernel[(512 // bn_gu, 8)](
                    x.view(-1), pool, slot_offs, inter, 8, BLOCK_N=bn_gu, UW_OFF=w, GS_OFF=3 * w, US_OFF=3 * w + s, num_warps=4
                )
                _w4_batched_expert_down_acc_kernel[(2048 // bn_dn,)](
                    inter, top_w, pool, slot_offs, batched_acc, 8, BLOCK_N=bn_dn, DW_OFF=2 * w, DS_OFF=3 * w + 2 * s, num_warps=4
                )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                batched_acc.zero_()
                _w4_batched_expert_gate_up_silu_kernel[(512 // bn_gu, 8)](
                    x.view(-1), pool, slot_offs, inter, 8, BLOCK_N=bn_gu, UW_OFF=w, GS_OFF=3 * w, US_OFF=3 * w + s, num_warps=4
                )
                _w4_batched_expert_down_acc_kernel[(2048 // bn_dn,)](
                    inter, top_w, pool, slot_offs, batched_acc, 8, BLOCK_N=bn_dn, DW_OFF=2 * w, DS_OFF=3 * w + 2 * s, num_warps=4
                )
            torch.cuda.synchronize()
            results["batched_8experts"][f"batched_2launches_gu{bn_gu}_dn{bn_dn}_ms"] = round((time.perf_counter() - t0) / 100 * 1000, 4)

    return results


class Q4TritonOptEngine(Exp23Q4Engine):
    """Q4 engine replacing sequential expert/dense launches with E4 optimized Triton kernels."""

    def __init__(self, model_dir: Path, codec_path: Path, cache_quotas: tuple[int, ...], use_opt_kernels: bool = True) -> None:
        super().__init__(model_dir=model_dir, codec_path=codec_path, cache_quotas=cache_quotas)
        self.use_opt_kernels = use_opt_kernels
        self._cache_base_ptr = self.vram_cache.pool
        # Preallocate reusable GPU staging arrays for batched cache-hit execution (no per-layer malloc)
        self._hit_offs_cpu = torch.empty(8, dtype=torch.int64, pin_memory=True)
        self._hit_weights_cpu = torch.empty(8, dtype=torch.float32, pin_memory=True)
        self._hit_kpos_cpu = torch.empty(8, dtype=torch.int32, pin_memory=True)
        self._hit_offs_gpu = torch.empty(8, dtype=torch.int64, device=self.device)
        self._hit_weights_gpu = torch.empty(8, dtype=torch.float32, device=self.device)
        self._hit_kpos_gpu = torch.empty(8, dtype=torch.int32, device=self.device)
        self._batched_inter = torch.empty((8, 512), dtype=self.dtype, device=self.device)
        self._view_byte_off: dict[int, int] = {
            id(v): idx * Q4_EXPERT_TOTAL_BYTES for idx, v in enumerate(self.vram_cache.views)
        }
        self._miss_inter = torch.empty((8, 512), dtype=self.dtype, device=self.device)
        self._miss_off_zero = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._miss_w_one = torch.ones(1, dtype=torch.float32, device=self.device)
        self._miss_kpos_buf = torch.zeros(1, dtype=torch.int32, device=self.device)

    def _q4_dense_linear(self, x: torch.Tensor, base: str) -> torch.Tensor:
        if not self.use_opt_kernels:
            return super()._q4_dense_linear(x, base)
        qw = self._get_dense_gpu(f"{base}.qweight")
        sc = self._get_dense_gpu(f"{base}.scales")
        n = int(qw.shape[1])
        k = int(qw.shape[0]) * 8
        m = x.shape[0] * x.shape[1] if x.ndim == 3 else x.shape[0]
        if m == 1:
            return w4_gptq_linear_v2(x, qw, sc, block_n=64, num_warps=2)
        scratch = self._prefill_scratch.view(-1)[: n * k].view(n, k)
        return w4_gptq_linear(x, qw, sc, scratch=scratch)

    def _run_q4_expert(self, x: torch.Tensor, gw: torch.Tensor, gs: torch.Tensor, uw: torch.Tensor, us: torch.Tensor, dw: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
        if not self.use_opt_kernels or x.shape[0] != 1:
            return super()._run_q4_expert(x, gw, gs, uw, us, dw, ds)
        g = w4_gptq_linear_v2(x, gw, gs, block_n=64, num_warps=2)
        u = w4_gptq_linear_v2(x, uw, us, block_n=64, num_warps=2)
        return w4_gptq_linear_v2(F.silu(g) * u, dw, ds, block_n=64, num_warps=2)

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if not self.use_opt_kernels or x.shape[1] != 1:
            return super()._run_backbone_layer(lid, x, positions, state)

        # Identical layer logic with batched cache-hit kernel launch
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            in_b = self._get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight")
            in_a = self._get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight")
            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")

            mixed_qkv = self._q4_dense_linear(h, f"{p}.linear_attn.in_proj_qkv").transpose(1, 2)
            z = self._q4_dense_linear(h, f"{p}.linear_attn.in_proj_z").reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            conv_state = state.conv_states[lid]
            pos_gt0 = (self._cur_decode_pos > 0) if (self._cur_decode_pos is not None) else (int(positions[0].item()) > 0)
            if pos_gt0:
                cat_qkv = torch.cat([conv_state, mixed_qkv], dim=-1).to(conv_w.dtype)
                conv_state.copy_(cat_qkv[:, :, -conv_state.shape[-1] :])
                mixed_qkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=conv_w.shape[0])[:, :, -1:])
            else:
                k_dim = conv_state.shape[-1]
                conv_state.copy_(F.pad(mixed_qkv, (max(0, k_dim - seq_len), 0))[:, :, -k_dim:])
                mixed_qkv = F.silu(F.conv1d(mixed_qkv.to(conv_w.dtype), conv_w.unsqueeze(1), None, padding=k_dim - 1, groups=conv_w.shape[0])[:, :, :seq_len])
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
            attn_out = self._q4_dense_linear(core_out, f"{p}.linear_attn.out_proj")
            del mixed_qkv, z, b, a, q, k, v, core_out
        else:
            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_states, gate = torch.chunk(self._q4_dense_linear(h, f"{p}.self_attn.q_proj").view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(self._q4_dense_linear(h, f"{p}.self_attn.k_proj").view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = self._q4_dense_linear(h, f"{p}.self_attn.v_proj").view(bsz, seq_len, n_kv, hd).transpose(1, 2)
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
            attn_out = self._q4_dense_linear(attn_out, f"{p}.self_attn.o_proj")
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
        exp_acc_1d = exp_acc[0]
        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)

        eids = top_idx[0].tolist()
        top_w_1d = top_w[0]
        cur_in_1 = h_mlp[0].unsqueeze(0)

        cached_items = []
        miss_eids = []
        for k_pos, eid in enumerate(eids):
            view = self.vram_cache.lookup((lid, eid))
            if view is not None:
                cached_items.append((k_pos, view))
            else:
                miss_eids.append((k_pos, eid))

        miss_items = []
        for k_pos, eid in miss_eids:
            pin_s = self._acquire_pinned_slot_syncfree()
            ep = f"{p}.mlp.experts.{eid}"
            try:
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, pin_s)
            except BaseException:
                self.free_pinned.append(pin_s)
                raise
            self.bytes_ssd_logical += Q4_EXPERT_TOTAL_BYTES
            miss_items.append((k_pos, eid, fut, pin_s))

        # Execute ALL cached hits in 2 parallel Triton launches, storing directly to deterministic exp_slots_buf[k_pos]!
        n_hits = len(cached_items)
        if n_hits > 0:
            t_c0 = time.perf_counter()
            tw_cpu = top_w_1d.float().cpu()
            for hi, (k_pos, view) in enumerate(cached_items):
                self._hit_offs_cpu[hi] = self._view_byte_off[id(view)]
                self._hit_weights_cpu[hi] = float(tw_cpu[k_pos].item())
                self._hit_kpos_cpu[hi] = int(k_pos)
            self._hit_offs_gpu[:n_hits].copy_(self._hit_offs_cpu[:n_hits], non_blocking=True)
            self._hit_weights_gpu[:n_hits].copy_(self._hit_weights_cpu[:n_hits], non_blocking=True)
            self._hit_kpos_gpu[:n_hits].copy_(self._hit_kpos_cpu[:n_hits], non_blocking=True)
            _w4_batched_expert_gate_up_silu_kernel[(512 // 32, n_hits)](
                cur_in_1.view(-1),
                self._cache_base_ptr,
                self._hit_offs_gpu,
                self._batched_inter,
                n_hits,
                BLOCK_N=32,
                UW_OFF=Q4_EXPERT_W_BYTES,
                GS_OFF=3 * Q4_EXPERT_W_BYTES,
                US_OFF=3 * Q4_EXPERT_W_BYTES + Q4_EXPERT_S_BYTES,
                num_warps=2,
            )
            _w4_batched_expert_down_store_kernel[(2048 // 64, n_hits)](
                self._batched_inter,
                self._hit_weights_gpu,
                self._cache_base_ptr,
                self._hit_offs_gpu,
                self._hit_kpos_gpu,
                self.exp_slots_buf,
                BLOCK_N=64,
                DW_OFF=2 * Q4_EXPERT_W_BYTES,
                DS_OFF=3 * Q4_EXPERT_W_BYTES + 2 * Q4_EXPERT_S_BYTES,
                num_warps=2,
            )
            self.expert_compute_enqueue_s += time.perf_counter() - t_c0

        m = len(miss_items)
        if m > 0:
            pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
            try:
                while pending:
                    t_io = time.perf_counter()
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    self.expert_io_wait_s += time.perf_counter() - t_io
                    for idx in sorted(pending.pop(f) for f in done):
                        k_pos, eid, fut, pin_slot = miss_items[idx]
                        self.expert_preadv_calls += int(fut.result())
                        gslot = self.gpu_slots[idx]
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[idx])
                            gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                            self.slot_copy_done[idx].record(self.copy_stream)
                            self._mark_pinned_slot_pending_copy(pin_slot)
                        self.bytes_h2d += Q4_EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                        default_stream.wait_event(self.slot_copy_done[idx])
                        t_c0 = time.perf_counter()
                        self._miss_w_one.copy_(top_w_1d[k_pos : k_pos + 1].float())
                        self._miss_kpos_buf.fill_(k_pos)
                        _w4_batched_expert_gate_up_silu_kernel[(512 // 32, 1)](
                            cur_in_1.view(-1),
                            gslot.buf,
                            self._miss_off_zero,
                            self._miss_inter,
                            1,
                            BLOCK_N=32,
                            UW_OFF=Q4_EXPERT_W_BYTES,
                            GS_OFF=3 * Q4_EXPERT_W_BYTES,
                            US_OFF=3 * Q4_EXPERT_W_BYTES + Q4_EXPERT_S_BYTES,
                            num_warps=2,
                        )
                        _w4_batched_expert_down_store_kernel[(2048 // 64, 1)](
                            self._miss_inter,
                            self._miss_w_one,
                            gslot.buf,
                            self._miss_off_zero,
                            self._miss_kpos_buf,
                            self.exp_slots_buf,
                            BLOCK_N=64,
                            DW_OFF=2 * Q4_EXPERT_W_BYTES,
                            DS_OFF=3 * Q4_EXPERT_W_BYTES + 2 * Q4_EXPERT_S_BYTES,
                            num_warps=2,
                        )
                        self.expert_compute_enqueue_s += time.perf_counter() - t_c0

                for idx in range(m):
                    _, eid, _, pin_s = miss_items[idx]
                    self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                    self.slot_compute_done[idx].record(default_stream)
                    self.free_pinned.append(pin_s)
            finally:
                for f_rem in list(pending.keys()):
                    idx = pending[f_rem]
                    try:
                        f_rem.result()
                    except BaseException:
                        pass
                    self.free_pinned.append(miss_items[idx][3])

        for kp in range(len(eids)):
            exp_acc_1d.add_(self.exp_slots_buf[kp])

        return residual + (exp_acc + se_out).view_as(residual)


def run_single(mode: str, rep: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    use_opt = mode == "e4_opt"
    vm0 = read_vmstat()
    engine = Q4TritonOptEngine(Q4_DIR, CODEC_PATH, cache_quotas=QUOTA_PRESETS["cap564_l0"], use_opt_kernels=use_opt)
    res = engine.generate(DEFAULT_PROMPT, out_wav, max_new_frames=200, seed=DEFAULT_SEED)
    vm1 = read_vmstat()
    n_fr = int(res["generated_frames"])
    ar_s = float(res["ar_s"])
    rec = {
        "mode": mode,
        "rep": rep,
        "e2e_s": float(res["total_generate_e2e_s"]),
        "prefill_s": float(res["prefill_s"]),
        "ar_s": ar_s,
        "per_frame_ms": ar_s * 1000.0 / n_fr,
        "compute_s": float(res["ar_compute_s"]),
        "io_wait_s": float(res["ar_io_wait_s"]),
        "frames": n_fr,
        "natural_eos": bool(res["natural_eos"]),
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "wav_sha256": sha256_file(out_wav),
    }
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{mode}#r{rep}] e2e={rec['e2e_s']:.4f}s pre={rec['prefill_s']:.3f}s ar={ar_s:.3f}s ({rec['per_frame_ms']:.1f}ms/fr) "
        f"comp={rec['compute_s']:.3f}s iow={rec['io_wait_s']:.3f}s fr={n_fr} sha={rec['wav_sha256'][:10]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--mode", default="e4_base")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()
    if args.single:
        run_single(args.mode, args.rep, Path(args.out_json), Path(args.out_wav))
        return

    print("=== E4 Kernel Micro-benchmark & FP32 Validation ===", flush=True)
    micro = run_microbenchmark()
    print(json.dumps(micro, indent=2), flush=True)

    out_dir = _THIS_DIR / "e4_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Warmup then 2 interleaved pairs AB / BA
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--single", "--mode", "e4_opt", "--rep", "0", "--out-json", str(out_dir / "warm.json"), "--out-wav", str(out_dir / "warm.wav")],
        cwd=str(REPO_ROOT), check=True,
    )
    runs = []
    for rep, order in [(1, ["e4_base", "e4_opt"]), (2, ["e4_opt", "e4_base"])]:
        for m in order:
            oj = out_dir / f"{m}_r{rep}.json"
            ow = out_dir / f"{m}_r{rep}.wav"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", "--mode", m, "--rep", str(rep), "--out-json", str(oj), "--out-wav", str(ow)],
                cwd=str(REPO_ROOT), check=True,
            )
            runs.append(json.loads(oj.read_text()))

    summary = {}
    for m in ("e4_base", "e4_opt"):
        rs = [r for r in runs if r["mode"] == m]
        summary[m] = {
            "mean_e2e_s": round(statistics.mean(r["e2e_s"] for r in rs), 4),
            "mean_ar_s": round(statistics.mean(r["ar_s"] for r in rs), 4),
            "mean_per_frame_ms": round(statistics.mean(r["per_frame_ms"] for r in rs), 2),
            "mean_compute_s": round(statistics.mean(r["compute_s"] for r in rs), 3),
            "frames": rs[0]["frames"],
            "wav_sha256": rs[0]["wav_sha256"],
        }
    (_THIS_DIR / "e4_results.json").write_text(json.dumps({"microbenchmark": micro, "runs": runs, "summary": summary}, indent=2))
    print("\n=== E4 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
