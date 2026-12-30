"""Step 3-5: Isolated Triton `sm_86` FP8 E4M3FN blockwise kernels, validation & benchmark.

Since NVIDIA Ampere (`sm_86`) does not natively support `fp8e4nv` PTX conversion
instructions, we decode IEEE-754 E4M3FN bytes (`uint8` view) in integer registers
(100% bit-exact for all 256 byte encodings vs PyTorch `float8_e4m3fn`), multiply by
`[128, 128]` F32 inverse block scales, and evaluate:
  1. Standalone Triton blockwise FP8 -> BF16 dequantization (`+ F.linear`)
  2. Fused Triton FP8 `M=1` blockwise GEMV (avoids writing BF16 weight matrix to VRAM)
  3. Fused Triton Gate+Up+SiLU*Mul (`x` loaded once) + Down Fused GEMV
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "TRITON_CACHE_DIR",
    "/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/.triton_cache",
)

import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _decode_e4m3fn_to_f32(u8):
    """Exact IEEE-754 E4M3FN (`uint8`) -> `float32` bit-level decode for Ampere sm_86."""
    u = u8.to(tl.uint32)
    sign_bit = u & 0x80
    exp_mant = u & 0x7F
    sign_f32 = sign_bit << 24

    # Normal numbers: (u & 0x78) != 0 and (u & 0x7F) != 0x7F
    # f32_exp = e4m3_exp + 120; exp_mant << 20 puts e4m3_exp at bits 23..26 and mant at 20..22
    norm_bits = sign_f32 | ((exp_mant << 20) + (120 << 23))
    norm_f32 = norm_bits.to(tl.float32, bitcast=True)

    # Subnormals (`exp == 0`): value = (-1)^s * mant * 2^-9
    mant = (u & 0x07).to(tl.float32)
    sub_abs = mant * 0.001953125  # 2^-9
    sub_f32 = tl.where(sign_bit != 0, -sub_abs, sub_abs)

    val = tl.where((u & 0x78) == 0, sub_f32, norm_f32)
    # Handle 0x7F / 0xFF (E4M3FN NaN) if encountered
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
    """Dequantize [M, N] FP8 (uint8) + [M//128, N//128] F32 scales -> [M, N] BF16."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    w_u8 = tl.load(w_ptr + rm[:, None] * stride_wm + rn[None, :] * stride_wn, mask=mask, other=0)
    sm = rm // 128
    sn = rn // 128
    # Note: BLOCK_M <= 128 and BLOCK_N <= 128 aligns cleanly inside 128x128 scale blocks;
    # still load per-tile scale scalar if aligned or elementwise cleanly
    scale = tl.load(s_ptr + sm[:, None] * stride_sm + sn[None, :] * stride_sn, mask=mask, other=1.0).to(tl.float32)
    w_f32 = _decode_e4m3fn_to_f32(w_u8) * scale
    tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, w_f32.to(tl.bfloat16), mask=mask)


@triton.jit
def _triton_fp8_gemv_kernel(
    x_ptr,      # [K] bf16
    w_ptr,      # [M, K] uint8 view of float8_e4m3fn
    s_ptr,      # [M//128, K//128] float32
    y_ptr,      # [M] bf16
    M,
    K,
    stride_wm,
    stride_wk,
    stride_sm,
    stride_sk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused blockwise FP8 [M, K] @ [K] -> [M] BF16 GEMV (BLOCK_K=128 matches scale block!)."""
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = rm < M
    sm = rm // 128  # scalar per row (constant if BLOCK_M divides 128)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_k_blocks = K // BLOCK_K
    for kb in range(0, num_k_blocks):
        rk = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + rk).to(tl.float32)
        w_u8 = tl.load(w_ptr + rm[:, None] * stride_wm + rk[None, :] * stride_wk, mask=m_mask[:, None], other=0)
        # Since BLOCK_K == 128, `kb` IS the exact K-scale index!
        scale = tl.load(s_ptr + sm * stride_sm + kb * stride_sk, mask=m_mask, other=1.0).to(tl.float32)
        w_f32 = _decode_e4m3fn_to_f32(w_u8) * scale[:, None]
        acc += tl.sum(w_f32 * x_tile[None, :], axis=1)

    tl.store(y_ptr + rm, acc.to(tl.bfloat16), mask=m_mask)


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
    """Fused Gate+Up GEMV + SiLU(gate)*up, loading `x` once per K-block."""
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


def triton_fp8_gemv(x_1d: torch.Tensor, w_fp8: torch.Tensor, scale_inv: torch.Tensor, out_buf: torch.Tensor | None = None, block_m: int = 8) -> torch.Tensor:
    M, K = w_fp8.shape
    out = out_buf if out_buf is not None else torch.empty((1, M), dtype=torch.bfloat16, device=w_fp8.device)
    w_u8 = w_fp8.view(torch.uint8)
    grid = (triton.cdiv(M, block_m),)
    _triton_fp8_gemv_kernel[grid](
        x_1d.view(-1), w_u8, scale_inv, out.view(-1), M, K,
        w_u8.stride(0), w_u8.stride(1),
        scale_inv.stride(0), scale_inv.stride(1),
        BLOCK_M=block_m, BLOCK_K=128, num_warps=4,
    )
    return out


def triton_fp8_expert_mlp_m1(
    x_1d: torch.Tensor,
    gw: torch.Tensor, gs: torch.Tensor,
    uw: torch.Tensor, us: torch.Tensor,
    dw: torch.Tensor, ds: torch.Tensor,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    block_m_gu: int = 8,
    block_m_dn: int = 16,
) -> torch.Tensor:
    M_gu, K_gu = gw.shape
    M_dn, K_dn = dw.shape
    mid = mid_buf if mid_buf is not None else torch.empty((M_gu,), dtype=torch.bfloat16, device=gw.device)
    out = out_buf if out_buf is not None else torch.empty((1, M_dn), dtype=torch.bfloat16, device=gw.device)
    gw_u8, uw_u8, dw_u8 = gw.view(torch.uint8), uw.view(torch.uint8), dw.view(torch.uint8)
    _triton_fp8_gate_up_silu_kernel[(triton.cdiv(M_gu, block_m_gu),)](
        x_1d.view(-1), gw_u8, gs, uw_u8, us, mid,
        M_gu, K_gu, gw_u8.stride(0), gw_u8.stride(1), gs.stride(0), gs.stride(1),
        BLOCK_M=block_m_gu, BLOCK_K=128, num_warps=4,
    )
    _triton_fp8_gemv_kernel[(triton.cdiv(M_dn, block_m_dn),)](
        mid, dw_u8, ds, out.view(-1),
        M_dn, K_dn, dw_u8.stride(0), dw_u8.stride(1), ds.stride(0), ds.stride(1),
        BLOCK_M=block_m_dn, BLOCK_K=128, num_warps=4,
    )
    return out


def ref_dequant(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    rows, cols = w_fp8.shape
    blocks = w_fp8.to(torch.bfloat16).view(rows // 128, 128, cols // 128, 128)
    return (blocks * scale_inv.to(torch.bfloat16)[:, None, :, None]).reshape(rows, cols)


def main() -> None:
    dev = torch.device("cuda:0")

    # 1. Validate E4M3FN decode exactness across ALL 256 byte values [0..255]
    all_bytes = torch.arange(256, dtype=torch.uint8, device=dev)
    ref_bf16 = all_bytes.view(torch.float8_e4m3fn).to(torch.bfloat16)
    all_mat = all_bytes.view(1, 256).repeat(128, 1)  # [128, 256]
    ones_scale = torch.ones((1, 2), dtype=torch.float32, device=dev)
    tri_bf16 = triton_dequant_fp8_blockwise(all_mat.view(torch.float8_e4m3fn), ones_scale)[0]
    finite_mask = torch.isfinite(ref_bf16)
    byte_diff = (ref_bf16[finite_mask].float() - tri_bf16[finite_mask].float()).abs().max().item()
    nan_match = bool(torch.equal(torch.isnan(ref_bf16), torch.isnan(tri_bf16)))
    print(f"[check 1] All 256 E4M3FN bytes decode: finite_max_abs_diff={byte_diff} nan_match={nan_match}")

    # 2. Validate on realistic Drama 3 expert shapes + scales
    torch.manual_seed(42)
    gw = (torch.randn((512, 2048), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
    gs = torch.rand((4, 16), device=dev, dtype=torch.float32) * 0.05 + 0.005
    uw = (torch.randn((512, 2048), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
    us = torch.rand((4, 16), device=dev, dtype=torch.float32) * 0.05 + 0.005
    dw = (torch.randn((2048, 512), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
    ds = torch.rand((16, 4), device=dev, dtype=torch.float32) * 0.05 + 0.005
    x = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)

    # Reference weights & MLP
    wg_ref, wu_ref, wd_ref = ref_dequant(gw, gs), ref_dequant(uw, us), ref_dequant(dw, ds)
    out_ref = F.linear(F.silu(F.linear(x, wg_ref)) * F.linear(x, wu_ref), wd_ref)

    # Triton standalone dequant check
    wg_tri = triton_dequant_fp8_blockwise(gw, gs)
    wd_tri = triton_dequant_fp8_blockwise(dw, ds)
    print(f"[check 2] Dequant max_abs_diff: gate={(wg_ref.float()-wg_tri.float()).abs().max():.6f} down={(wd_ref.float()-wd_tri.float()).abs().max():.6f}")

    # Triton fused MLP M=1 check (note: F32 accumulation vs BF16 tensor-core F.linear)
    out_tri_fused = triton_fp8_expert_mlp_m1(x, gw, gs, uw, us, dw, ds)
    diff_fused = (out_ref.float() - out_tri_fused.float()).abs()
    cos_fused = F.cosine_similarity(out_ref.float(), out_tri_fused.float(), dim=-1).item()
    # Also compare against FP32 ground truth matmul!
    out_f32 = F.linear(F.silu(F.linear(x.float(), wg_ref.float())) * F.linear(x.float(), wu_ref.float()), wd_ref.float())
    err_ref_vs_f32 = (out_ref.float() - out_f32).abs().max().item()
    err_tri_vs_f32 = (out_tri_fused.float() - out_f32).abs().max().item()
    print(f"[check 3] Fused Triton vs PyTorch BF16: max_abs={diff_fused.max():.6f} mean_abs={diff_fused.mean():.6f} cos={cos_fused:.7f}")
    print(f"          (vs exact FP32: PyTorch_BF16={err_ref_vs_f32:.6f}, Triton_Fused={err_tri_vs_f32:.6f})")

    # 3. Independent benchmarks scaled to 320 experts (= 1 full decode frame)
    wg_buf = torch.empty((512, 2048), dtype=torch.bfloat16, device=dev)
    wu_buf = torch.empty((512, 2048), dtype=torch.bfloat16, device=dev)
    wd_buf = torch.empty((2048, 512), dtype=torch.bfloat16, device=dev)
    mid_buf = torch.empty((512,), dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty((1, 2048), dtype=torch.bfloat16, device=dev)

    def bench(fn, label: str, n_warmup: int = 20, n_iters: int = 320) -> float:
        for _ in range(n_warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[bench 320 experts] {label:45s}: {ms:7.2f} ms  ({ms/320*1000:6.1f} us/expert)")
        return ms

    bench(
        lambda: F.linear(F.silu(F.linear(x, ref_dequant(gw, gs))) * F.linear(x, ref_dequant(uw, us)), ref_dequant(dw, ds)),
        "PyTorch eager dequant + F.linear",
    )
    bench(
        lambda: F.linear(
            F.silu(F.linear(x, triton_dequant_fp8_blockwise(gw, gs, wg_buf))) * F.linear(x, triton_dequant_fp8_blockwise(uw, us, wu_buf)),
            triton_dequant_fp8_blockwise(dw, ds, wd_buf),
        ),
        "Triton dequant (reused buf) + F.linear",
    )
    for bgu, bdn in [(4, 8), (8, 8), (8, 16), (16, 16), (16, 32)]:
        bench(
            lambda b1=bgu, b2=bdn: triton_fp8_expert_mlp_m1(x, gw, gs, uw, us, dw, ds, mid_buf, out_buf, b1, b2),
            f"Triton FUSED Gate+Up+SiLU+Down (BM={bgu},{bdn})",
        )


if __name__ == "__main__":
    main()
