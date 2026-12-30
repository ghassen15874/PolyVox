"""Ampere (`sm_86`) Triton FP8 E4M3FN blockwise kernels for Drama 3 MoE experts.

Avoids native `fp8e4nv` PTX instructions (unsupported on sm_86) by decoding
IEEE-754 E4M3FN bytes (`uint8` view) bit-accurately in integer registers,
multiplying by `[128, 128]` F32 inverse block scales, and providing:
  1. `triton_dequant_fp8_blockwise`: [M, N] FP8 -> [M, N] BF16 (for prefill/batched F.linear).
  2. `triton_fp8_expert_mlp_m1_accum`: Fused Gate+Up+SiLU*Mul + Down-Accumulate
     directly from FP8 `M=1` (`seq_len=1` decode) into `exp_acc` (`2` launches/expert).
"""

from __future__ import annotations

import os

os.environ.setdefault(
    "TRITON_CACHE_DIR",
    "/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/.triton_cache",
)

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_e4m3fn_to_f32(u8):
    """Exact IEEE-754 E4M3FN (`uint8`) -> `float32` bit-level decode for sm_86."""
    u = u8.to(tl.uint32)
    sign_bit = u & 0x80
    exp_mant = u & 0x7F
    sign_f32 = sign_bit << 24

    norm_bits = sign_f32 | ((exp_mant << 20) + (120 << 23))
    norm_f32 = norm_bits.to(tl.float32, bitcast=True)

    mant = (u & 0x07).to(tl.float32)
    sub_abs = mant * 0.001953125  # 2^-9
    sub_f32 = tl.where(sign_bit != 0, -sub_abs, sub_abs)

    val = tl.where((u & 0x78) == 0, sub_f32, norm_f32)
    val = tl.where(exp_mant == 0x7F, float("nan"), val)
    return val


@triton.jit
def _triton_dequant_fp8_blockwise_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    stride_wm,
    stride_wn,
    stride_sm,
    stride_sn,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    w_u8 = tl.load(w_ptr + rm[:, None] * stride_wm + rn[None, :] * stride_wn, mask=mask, other=0)
    sm = rm // 128
    sn = rn // 128
    scale = tl.load(s_ptr + sm[:, None] * stride_sm + sn[None, :] * stride_sn, mask=mask, other=1.0).to(tl.float32)
    w_f32 = _decode_e4m3fn_to_f32(w_u8) * scale
    tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, w_f32.to(tl.bfloat16), mask=mask)


@triton.jit
def _triton_fp8_gate_up_silu_kernel(
    x_ptr,      # [K] bf16 (K=2048)
    wg_ptr,     # [M, K] uint8
    sg_ptr,     # [M//128, K//128] float32
    wu_ptr,     # [M, K] uint8
    su_ptr,     # [M//128, K//128] float32
    y_ptr,      # [M] bf16 (M=512)
    M,
    K,
    stride_wm,
    stride_wk,
    stride_sm,
    stride_sk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = rm < M
    sm = rm // 128

    acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_k_blocks = K // BLOCK_K
    for kb in range(0, num_k_blocks):
        rk = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + rk).to(tl.float32)

        wg_u8 = tl.load(wg_ptr + rm[:, None] * stride_wm + rk[None, :] * stride_wk, mask=m_mask[:, None], other=0)
        sg = tl.load(sg_ptr + sm * stride_sm + kb * stride_sk, mask=m_mask, other=1.0).to(tl.float32)
        acc_g += tl.sum((_decode_e4m3fn_to_f32(wg_u8) * sg[:, None]) * x_tile[None, :], axis=1)

        wu_u8 = tl.load(wu_ptr + rm[:, None] * stride_wm + rk[None, :] * stride_wk, mask=m_mask[:, None], other=0)
        su = tl.load(su_ptr + sm * stride_sm + kb * stride_sk, mask=m_mask, other=1.0).to(tl.float32)
        acc_u += tl.sum((_decode_e4m3fn_to_f32(wu_u8) * su[:, None]) * x_tile[None, :], axis=1)

    silu_g = acc_g * tl.sigmoid(acc_g)
    out = (silu_g * acc_u).to(tl.bfloat16)
    tl.store(y_ptr + rm, out, mask=m_mask)


@triton.jit
def _triton_fp8_down_accum_kernel(
    mid_ptr,    # [K] bf16 (K=512)
    dw_ptr,     # [M, K] uint8 (M=2048, K=512)
    ds_ptr,     # [M//128, K//128] float32
    top_w_ptr,  # [8] bf16 router weights on GPU
    k_pos,      # scalar int32 index 0..7
    acc_ptr,    # [M] bf16 (in/out exp_acc[0])
    M,
    K,
    stride_wm,
    stride_wk,
    stride_sm,
    stride_sk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute acc += router_weight * (mid @ W_down^T) directly in BF16."""
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = rm < M
    sm = rm // 128

    acc_d = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_k_blocks = K // BLOCK_K
    for kb in range(0, num_k_blocks):
        rk = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mid_tile = tl.load(mid_ptr + rk).to(tl.float32)
        dw_u8 = tl.load(dw_ptr + rm[:, None] * stride_wm + rk[None, :] * stride_wk, mask=m_mask[:, None], other=0)
        ds = tl.load(ds_ptr + sm * stride_sm + kb * stride_sk, mask=m_mask, other=1.0).to(tl.float32)
        acc_d += tl.sum((_decode_e4m3fn_to_f32(dw_u8) * ds[:, None]) * mid_tile[None, :], axis=1)

    rw = tl.load(top_w_ptr + k_pos).to(tl.float32)
    # Match PyTorch order: (cur_out.to(bf16) * top_w).to(bf16) + exp_acc
    scaled = (acc_d.to(tl.bfloat16).to(tl.float32) * rw).to(tl.bfloat16)
    prev = tl.load(acc_ptr + rm, mask=m_mask, other=0.0)
    tl.store(acc_ptr + rm, prev + scaled, mask=m_mask)


def triton_dequant_fp8_blockwise(w_fp8: torch.Tensor, scale_inv: torch.Tensor, out_buf: torch.Tensor | None = None) -> torch.Tensor:
    M, N = w_fp8.shape
    out = out_buf if out_buf is not None else torch.empty((M, N), dtype=torch.bfloat16, device=w_fp8.device)
    w_u8 = w_fp8.view(torch.uint8)
    BM, BN = 32, 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _triton_dequant_fp8_blockwise_kernel[grid](
        w_u8, scale_inv, out, M, N,
        w_u8.stride(0), w_u8.stride(1),
        scale_inv.stride(0), scale_inv.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BM, BLOCK_N=BN, num_warps=4,
    )
    return out


def triton_fp8_expert_mlp_m1_accum(
    x_1d: torch.Tensor,
    gw: torch.Tensor, gs: torch.Tensor,
    uw: torch.Tensor, us: torch.Tensor,
    dw: torch.Tensor, ds: torch.Tensor,
    top_w_1d: torch.Tensor,
    k_pos: int,
    exp_acc_1d: torch.Tensor,
    mid_buf: torch.Tensor,
) -> None:
    """Execute 1 MoE expert (M=1) and accumulate router-weighted output into exp_acc_1d."""
    M_gu, K_gu = gw.shape
    M_dn, K_dn = dw.shape
    gw_u8, uw_u8, dw_u8 = gw.view(torch.uint8), uw.view(torch.uint8), dw.view(torch.uint8)
    _triton_fp8_gate_up_silu_kernel[(triton.cdiv(M_gu, 16),)](
        x_1d, gw_u8, gs, uw_u8, us, mid_buf,
        M_gu, K_gu, gw_u8.stride(0), gw_u8.stride(1), gs.stride(0), gs.stride(1),
        BLOCK_M=16, BLOCK_K=128, num_warps=4,
    )
    _triton_fp8_down_accum_kernel[(triton.cdiv(M_dn, 16),)](
        mid_buf, dw_u8, ds, top_w_1d, k_pos, exp_acc_1d,
        M_dn, K_dn, dw_u8.stride(0), dw_u8.stride(1), ds.stride(0), ds.stride(1),
        BLOCK_M=16, BLOCK_K=128, num_warps=4,
    )
