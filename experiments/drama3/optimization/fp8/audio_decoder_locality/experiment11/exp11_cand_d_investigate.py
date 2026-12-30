"""Experiment 11 — Candidate D (Operator-Level Execution Optimization) Read-Only Investigation.

Strictly read-only investigation under accepted Candidate A runtime
(`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`).
Does NOT modify `src/inference.py`, `src/dac_codec.py`, accepted Exp 4B/6/9 engines,
or baseline files. Evaluates operator execution paths independently without
promoting any implementation or combining C1–C4 / Candidate B / Candidate E.
"""

from __future__ import annotations

import argparse
import ctypes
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
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
CPP_EXT_DIR = EXP11_DIR / "cpp_ext_cache"

AVX512_GEMV_CPP = r"""
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstring>

static inline __m512 bf16x16_to_fp32(const uint16_t* p) {
    __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i i = _mm512_cvtepu16_epi32(u);
    return _mm512_castsi512_ps(_mm512_slli_epi32(i, 16));
}

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    uint32_t rounding_bias = 0x00007FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

extern "C" void bf16_gemv_avx512_c(
    const uint16_t* xp,
    const uint16_t* wp,
    uint16_t* yp,
    int64_t K,
    int64_t N
) {
    alignas(64) float xf[8192];
    for (int64_t k = 0; k < K; k += 16) {
        _mm512_storeu_ps(xf + k, bf16x16_to_fp32(xp + k));
    }

    #pragma omp parallel for schedule(static)
    for (int64_t n4 = 0; n4 < N; n4 += 4) {
        const uint16_t* r0 = wp + (n4 + 0) * K;
        const uint16_t* r1 = wp + (n4 + 1) * K;
        const uint16_t* r2 = wp + (n4 + 2) * K;
        const uint16_t* r3 = wp + (n4 + 3) * K;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (int64_t k = 0; k < K; k += 16) {
            __m512 xv = _mm512_loadu_ps(xf + k);
            a0 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r0 + k), a0);
            a1 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r1 + k), a1);
            a2 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r2 + k), a2);
            a3 = _mm512_fmadd_ps(xv, bf16x16_to_fp32(r3 + k), a3);
        }
        yp[n4 + 0] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a0));
        yp[n4 + 1] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a1));
        yp[n4 + 2] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a2));
        yp[n4 + 3] = fp32_to_bf16_rne(_mm512_reduce_add_ps(a3));
    }
}
"""


def apply_candidate_a_runtime() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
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


def read_cpu_freqs_mhz() -> list[float]:
    return [
        int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text().strip()) / 1000.0
        for c in range(8)
    ]


def read_proc_stat_cpu() -> tuple[int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return sum(vals), sum(vals) - idle
    return 1, 0


def read_proc_status_ctxt() -> dict[str, int]:
    vol, nonvol = 0, 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split(":")[1].strip())
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split(":")[1].strip())
    return {"voluntary": vol, "nonvoluntary": nonvol}


class Avx512GemvModule:
    def __init__(self, fn) -> None:
        self._fn = fn

    def bf16_gemv_avx512(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = torch.empty((1, w.shape[0]), dtype=torch.bfloat16, device="cpu")
        self._fn(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int64(x.shape[1]),
            ctypes.c_int64(w.shape[0]),
        )
        return y


def load_avx512_ext(force_cold: bool = False) -> tuple[Avx512GemvModule, float]:
    CPP_EXT_DIR.mkdir(parents=True, exist_ok=True)
    src_path = CPP_EXT_DIR / "exp11_cand_d_avx512_gemv.cpp"
    so_path = CPP_EXT_DIR / "exp11_cand_d_avx512_gemv.so"
    if force_cold and so_path.exists():
        so_path.unlink()
    t0 = time.perf_counter()
    if not so_path.exists():
        src_path.write_text(AVX512_GEMV_CPP)
        subprocess.run(
            [
                "g++", "-shared", "-fPIC", "-O3",
                "-mavx512f", "-mavx512bw", "-mfma", "-fopenmp",
                str(src_path), "-o", str(so_path),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    fn = lib.bf16_gemv_avx512_c
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    fn.restype = None
    return Avx512GemvModule(fn), time.perf_counter() - t0


def compare_tensors(ref: torch.Tensor, cur: torch.Tensor) -> dict:
    rf, cf = ref.float(), cur.float()
    d = (rf - cf).abs()
    return {
        "bit_exact": bool(torch.equal(ref, cur)),
        "max_abs_diff": float(d.max().item()),
        "mean_abs_diff": float(d.mean().item()),
        "rel_l2": float(torch.linalg.norm(d) / max(1e-12, float(torch.linalg.norm(rf)))),
        "cos_sim": float(F.cosine_similarity(rf.flatten(), cf.flatten(), dim=0).item()),
    }


# ---------------------------------------------------------------------------
# Stage 1: Kernel Dispatch, Compilation Overhead & Shape-Level Operator Audit
# ---------------------------------------------------------------------------
def run_audit() -> dict:
    apply_candidate_a_runtime()
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        MODEL_DIR,
        StandaloneAudioDecoderRef,
    )

    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    ext_mod, ext_cold_compile_s = load_avx512_ext(force_cold=True)
    _, ext_warm_load_s = load_avx512_ext(force_cold=False)

    # Measure Inductor compile time for linear & FFN SwiGLU separately
    x_s1 = torch.randn(1, 2048, dtype=torch.bfloat16)
    w_s1 = dec.ram_dense["audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w1.weight"]
    w3_s1 = dec.ram_dense["audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w3.weight"]

    t0 = time.perf_counter()
    c_linear = torch.compile(lambda a, b: F.linear(a, b), backend="inductor")
    _ = c_linear(x_s1, w_s1)
    inductor_linear_compile_s = time.perf_counter() - t0

    def swiglu_fn(a, w1, w3):
        return F.silu(F.linear(a, w1)) * F.linear(a, w3)

    t0 = time.perf_counter()
    c_swiglu = torch.compile(swiglu_fn, backend="inductor")
    _ = c_swiglu(x_s1, w_s1, w3_s1)
    inductor_swiglu_compile_s = time.perf_counter() - t0

    # Profile every representative AudioDecoder linear shape across operators (Decode S=1 & Prefill S=23)
    shapes = [
        ("wqkv_9216x2048", "audio_decoder_mtp_shared.layers.0.transformer_layer.attention.wqkv.weight", 1, 2048),
        ("w1_6144x2048", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w1.weight", 1, 2048),
        ("w2_2048x6144", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w2.weight", 1, 6144),
        ("eh_2048x4096", "audio_decoder_mtp_shared.layers.0.eh_proj.weight", 1, 4096),
        ("head_4096x2048", "audio_decoder_mtp.heads.0.weight", 1, 2048),
        ("prefill_wqkv_S23", "audio_decoder_mtp_shared.layers.0.transformer_layer.attention.wqkv.weight", 23, 2048),
        ("prefill_w1_S23", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w1.weight", 23, 2048),
    ]

    shape_results = {}
    for tag, w_key, s_len, in_k in shapes:
        x = torch.randn(s_len, in_k, dtype=torch.bfloat16)
        w = dec.ram_dense[w_key]
        y_ref = F.linear(x, w)

        candidates = {"D0_F_linear": lambda a=x, b=w: F.linear(a, b)}
        w_mk = torch.ops.mkldnn._reorder_linear_weight(w, batch_size=(1 if s_len == 1 else None))
        candidates["D2_mkldnn_pointwise"] = lambda a=x, b=w_mk: torch.ops.mkldnn._linear_pointwise(a, b, None, "none", [], "")
        if s_len == 1:
            candidates["D3_inductor_linear"] = lambda a=x, b=w: c_linear(a, b)
            candidates["D4_avx512f_gemv"] = lambda a=x, b=w: ext_mod.bf16_gemv_avx512(a, b)

        res_map = {}
        for cname, fn in candidates.items():
            for _ in range(25):
                _ = fn()
            ts = []
            for _ in range(150):
                ta = time.perf_counter()
                out = fn()
                ts.append((time.perf_counter() - ta) * 1000.0)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as p:
                for _ in range(10):
                    _ = fn()
            kavgs = p.key_averages()
            res_map[cname] = {
                "latency_ms": stats_summary(ts),
                "temp_alloc_kib": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (10.0 * 1024.0),
                "aten_calls": sum(e.count for e in kavgs) / 10.0,
                "top_ops": [e.key for e in sorted(kavgs, key=lambda e: e.self_cpu_time_total, reverse=True)[:5]],
                "error_vs_ref": compare_tensors(y_ref, out),
            }
        shape_results[tag] = res_map

    # Dedicated paired w1+w3 comparison (FFN gate+up: separate vs fused F.linear vs inductor vs avx512f)
    w13 = torch.cat([w_s1, w3_s1], dim=0).contiguous()
    y_sep_ref = swiglu_fn(x_s1, w_s1, w3_s1)
    ffn_gate_up_bench = {}
    for cname, fn in [
        ("D0_sep_w1_w3_F_linear", lambda: F.silu(F.linear(x_s1, w_s1)) * F.linear(x_s1, w3_s1)),
        ("D1_fused_w13_F_linear", lambda: (lambda u, v: F.silu(u) * v)(*F.linear(x_s1, w13).split([6144, 6144], dim=-1))),
        ("D3b_inductor_swiglu", lambda: c_swiglu(x_s1, w_s1, w3_s1)),
        ("D4b_avx512f_w13_split", lambda: (lambda u, v: F.silu(u) * v)(*ext_mod.bf16_gemv_avx512(x_s1, w13).split([6144, 6144], dim=-1))),
    ]:
        for _ in range(25):
            _ = fn()
        ts = []
        for _ in range(150):
            ta = time.perf_counter()
            out = fn()
            ts.append((time.perf_counter() - ta) * 1000.0)
        ffn_gate_up_bench[cname] = {
            "latency_ms": stats_summary(ts),
            "error_vs_ref": compare_tensors(y_sep_ref, out),
        }

    return {
        "compile_overhead_s": {
            "avx512f_cpp_cold_compile_s": ext_cold_compile_s,
            "avx512f_cpp_warm_load_s": ext_warm_load_s,
            "inductor_linear_compile_s": inductor_linear_compile_s,
            "inductor_swiglu_compile_s": inductor_swiglu_compile_s,
        },
        "shape_operator_benchmarks": shape_results,
        "ffn_gate_up_w13_benchmarks": ffn_gate_up_bench,
    }


# ---------------------------------------------------------------------------
# Stage 2: Full Isolated AudioDecoder Trajectory & 27-Step Parity Worker
# ---------------------------------------------------------------------------
def run_worker(variant: str, round_idx: int) -> dict:
    apply_candidate_a_runtime()
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )
    from src.inference import CODEBOOK_TOP_K, apply_partial_rope_interleaved, rms_norm_zero_centered, sample_top_k_top_p

    proc = psutil.Process()
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    prep_s = 0.0
    extra_meta = {}
    ext_mod = None
    c_linear = None
    w13_cache: dict[str, torch.Tensor] = {}
    mkldnn_cache: dict[str, torch.Tensor] = {}

    t_p0 = time.perf_counter()
    if variant == "D0_ref":
        pass
    elif variant == "D1_fused_w13":
        for i in range(4):
            p = f"audio_decoder_mtp_shared.layers.{i}.transformer_layer.feed_forward"
            w13_cache[p] = torch.cat([dec.ram_dense[f"{p}.w1.weight"], dec.ram_dense[f"{p}.w3.weight"]], dim=0).contiguous()
        for r in range(9):
            p = f"audio_decoder_mtp.layers.{r}.transformer_layer.feed_forward"
            w13_cache[p] = torch.cat([dec.ram_dense[f"{p}.w1.weight"], dec.ram_dense[f"{p}.w3.weight"]], dim=0).contiguous()
    elif variant == "D2_mkldnn_prefill":
        # Pack weights only for prefill (S>1) where oneDNN inner_product was 2x faster; keep F.linear for S=1
        for k in list(dec.ram_dense.keys()):
            if any(s in k for s in (".eh_proj.", ".wqkv.", ".wo.", ".feed_forward.")):
                mkldnn_cache[k] = torch.ops.mkldnn._reorder_linear_weight(dec.ram_dense[k], batch_size=None)
    elif variant == "D3_inductor_linear":
        c_linear = torch.compile(lambda a, b: F.linear(a, b), backend="inductor")
    elif variant in ("D4_avx512f_gemv", "D4b_avx512f_w13"):
        ext_mod, load_s = load_avx512_ext(force_cold=False)
        extra_meta["ext_load_s"] = load_s
        if variant == "D4b_avx512f_w13":
            for i in range(4):
                p = f"audio_decoder_mtp_shared.layers.{i}.transformer_layer.feed_forward"
                w13_cache[p] = torch.cat([dec.ram_dense[f"{p}.w1.weight"], dec.ram_dense[f"{p}.w3.weight"]], dim=0).contiguous()
            for r in range(9):
                p = f"audio_decoder_mtp.layers.{r}.transformer_layer.feed_forward"
                w13_cache[p] = torch.cat([dec.ram_dense[f"{p}.w1.weight"], dec.ram_dense[f"{p}.w3.weight"]], dim=0).contiguous()
    else:
        raise ValueError(variant)
    prep_s = time.perf_counter() - t_p0

    def lin_call(x: torch.Tensor, key: str) -> torch.Tensor:
        seq_len = x.shape[0]
        if variant == "D2_mkldnn_prefill" and seq_len > 1 and key in mkldnn_cache:
            return torch.ops.mkldnn._linear_pointwise(x, mkldnn_cache[key], None, "none", [], "")
        if variant == "D3_inductor_linear" and seq_len == 1:
            return c_linear(x, dec._get_dense_cpu(key))
        if variant in ("D4_avx512f_gemv", "D4b_avx512f_w13") and seq_len == 1:
            return ext_mod.bf16_gemv_avx512(x, dec._get_dense_cpu(key))
        return F.linear(x, dec._get_dense_cpu(key))

    def custom_run_tower_layer(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv):
        eps = dec.eps
        seq_len = hidden_states.shape[0]
        tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)
        mixed = lin_call(
            torch.cat(
                [
                    rms_norm_zero_centered(emb, dec._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, dec._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
                ],
                dim=-1,
            ),
            f"{prefix}.eh_proj.weight",
        )
        normed_in = rms_norm_zero_centered(mixed, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
        q_w_dim, kv_w_dim = n_head * hd, n_kv * hd
        q, gate, k, v = lin_call(normed_in, f"{prefix}.transformer_layer.attention.wqkv.weight").split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = dec._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in tower_kv:
            pk, pv = tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        tower_kv[layer_idx] = (k_b, v_b)

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = lin_call(attended * torch.sigmoid(gate), f"{prefix}.transformer_layer.attention.wo.weight")

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        ffn_p = f"{prefix}.transformer_layer.feed_forward"
        if variant == "D1_fused_w13":
            f1, f3 = F.linear(ffn_in, w13_cache[ffn_p]).split([6144, 6144], dim=-1)
        elif variant == "D4b_avx512f_w13" and seq_len == 1:
            f1, f3 = ext_mod.bf16_gemv_avx512(ffn_in, w13_cache[ffn_p]).split([6144, 6144], dim=-1)
        else:
            f1 = lin_call(ffn_in, f"{ffn_p}.w1.weight")
            f3 = lin_call(ffn_in, f"{ffn_p}.w3.weight")
        res2 = res1 + lin_call(F.silu(f1) * f3, f"{ffn_p}.w2.weight")
        return rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

    dec._run_tower_layer = custom_run_tower_layer

    def custom_decode_cpu_tower(hidden_state, pos_int, input_frame, main_tok, tower_kv, temperature=0.0, top_k=1, top_p=1.0, record_golden=False):
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu")
        cb0_d = (main_tok - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
        label_is_sem = dec._is_semantic(main_tok)
        sh_in = dec._shared_input(input_frame)
        h = hidden_state
        shared_hs = []
        for i in range(dec.n_shared):
            h = dec._run_tower_layer(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0_d, label_is_sem, sh_in if i == 0 else None, pos, tower_kv)
            if record_golden:
                shared_hs.append(h.clone())
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        mtp_hs, mtp_logits = [], []
        for r in range(dec.num_codebooks - 1):
            h = dec._run_tower_layer(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], label_is_sem, None, pos, tower_kv)
            cb_logits = lin_call(h, f"audio_decoder_mtp.heads.{r}.weight")
            if record_golden:
                mtp_hs.append(h.clone())
                mtp_logits.append(cb_logits.clone())
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        out_f = torch.stack([main_tok, *codes], dim=-1)
        if record_golden:
            return out_f, {"shared_hs": shared_hs, "mtp_hs": mtp_hs, "mtp_logits": mtp_logits}
        return out_f

    dec.decode_cpu_tower = custom_decode_cpu_tower

    # 1. Exact 27-step standalone parity + tensor divergence check
    t_par0 = time.perf_counter()
    kv0: dict = {}
    t_pre0 = time.perf_counter()
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv0,
    )
    prefill_s = time.perf_counter() - t_pre0
    exact_tokens = 0
    total_tokens = 0
    golden_map = {g["step"]: g for g in golden["golden_steps"]}
    err_accum = {k: {"diffs": [], "ref_norms": [], "cos": []} for k in ("shared_hs", "mtp_hs", "mtp_logits")}

    for k, st in enumerate(steps):
        mt = st["expected_out_frame"][:, 0]
        rec_g = k in golden_map
        res = dec.decode_cpu_tower(
            st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv0,
            temperature=0.0, top_k=1, top_p=1.0, record_golden=rec_g,
        )
        if rec_g:
            out_f, gc_d = res
            gr = golden_map[k]
            for key_n in ("shared_hs", "mtp_hs", "mtp_logits"):
                for a, b in zip(gc_d[key_n], gr[key_n]):
                    af, bf = a.float(), b.float()
                    err_accum[key_n]["diffs"].append((af - bf).abs())
                    err_accum[key_n]["ref_norms"].append(bf)
                    err_accum[key_n]["cos"].append(float(F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()))
        else:
            out_f = res
        exact_tokens += int((out_f == st["expected_out_frame"]).sum().item())
        total_tokens += int(out_f.numel())
    cold_plus_first_s = time.perf_counter() - t_par0

    parity_metrics = {}
    for key_n in ("shared_hs", "mtp_hs", "mtp_logits"):
        d_all = torch.cat([x.flatten() for x in err_accum[key_n]["diffs"]])
        r_all = torch.cat([x.flatten() for x in err_accum[key_n]["ref_norms"]])
        parity_metrics[key_n] = {
            "max_abs_diff": float(d_all.max().item()),
            "mean_abs_diff": float(d_all.mean().item()),
            "rel_l2": float(torch.linalg.norm(d_all) / max(1e-12, float(torch.linalg.norm(r_all)))),
            "min_cos_sim": float(min(err_accum[key_n]["cos"])),
        }

    # 2. Full AudioDecoder Trajectory Benchmark (1 warmup + 4 timed 26-frame trajectories = 104 frames)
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

    kv_w = copy_kv(kv_post_prefill)
    for st in ar_steps:
        dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    raw_traj_ms = []
    traj_run_means = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    cpu0 = read_proc_stat_cpu()
    t0_all = time.perf_counter()
    for _ in range(4):
        kv_r = copy_kv(kv_post_prefill)
        rms = []
        for st in ar_steps:
            t0 = time.perf_counter()
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_r)
            dt = (time.perf_counter() - t0) * 1000.0
            raw_traj_ms.append(dt)
            rms.append(dt)
        traj_run_means.append(float(np.mean(rms)))
    t1_all = time.perf_counter()
    cpu1 = read_proc_stat_cpu()
    ctxt1 = read_proc_status_ctxt()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    rss_end = proc.memory_info().rss / (1024 ** 2)
    tot_j = max(1, cpu1[0] - cpu0[0])
    host_cpu_busy = (cpu1[1] - cpu0[1]) * 100.0 / tot_j
    proc_cpu_util = (((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(1e-9, t1_all - t0_all)) * 100.0

    return {
        "variant": variant,
        "round_idx": round_idx,
        "prep_s": prep_s,
        "prefill_s": prefill_s,
        "cold_27step_s": cold_plus_first_s,
        "rss_end_mib": rss_end,
        **extra_meta,
        "correctness": {
            "exact_tokens": exact_tokens,
            "total_tokens": total_tokens,
            "bit_exact": (
                exact_tokens == total_tokens
                and parity_metrics["shared_hs"]["max_abs_diff"] == 0.0
                and parity_metrics["mtp_hs"]["max_abs_diff"] == 0.0
                and parity_metrics["mtp_logits"]["max_abs_diff"] == 0.0
            ),
            **parity_metrics,
        },
        "trajectory_ms": stats_summary(raw_traj_ms),
        "traj_run_means_ms": traj_run_means,
        "system": {
            "host_cpu_busy_pct": host_cpu_busy,
            "proc_cpu_util_pct": proc_cpu_util,
            "other_host_cores": (host_cpu_busy / 100.0) * 8.0 - (proc_cpu_util / 100.0),
            "nonvoluntary_csw": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "mean_cpu_mhz_end": float(np.mean(read_cpu_freqs_mhz())),
        },
        "raw_traj_ms": raw_traj_ms,
    }


def spawn_child(mode: str, extra: list[str], out_json: Path) -> dict:
    env = os.environ.copy()
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES",
        "GOMP_SPINCOUNT", "GOMP_CPU_AFFINITY",
    ]:
        env.pop(k, None)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    subprocess.run([sys.executable, __file__, "--mode", mode, "--out-json", str(out_json), *extra], env=env, check=True)
    return json.loads(out_json.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["audit", "worker", "suite"], required=True)
    p.add_argument("--variant", type=str, default="D0_ref")
    p.add_argument("--round-idx", type=int, default=1)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    EXP11_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = EXP11_DIR / "candD_runs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "audit":
        res = run_audit()
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "worker":
        res = run_worker(args.variant, args.round_idx)
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "suite":
        print("=== [1/2] Candidate D Operator Audit & Compilation Overhead ===", flush=True)
        audit_res = spawn_child("audit", [], tmp_dir / "candD_audit.json")
        print("  Compile overhead:", json.dumps(audit_res["compile_overhead_s"]), flush=True)
        for tag, mp in audit_res["shape_operator_benchmarks"].items():
            line = f"  {tag:18s}: " + " | ".join(
                f"{k}={v['latency_ms']['mean']:.3f}(min {v['latency_ms']['min']:.3f}, exact={v['error_vs_ref']['bit_exact']})"
                for k, v in mp.items()
            )
            print(line, flush=True)
        print("  FFN w13:", " | ".join(
            f"{k}={v['latency_ms']['mean']:.3f}(min {v['latency_ms']['min']:.3f}, exact={v['error_vs_ref']['bit_exact']})"
            for k, v in audit_res["ffn_gate_up_w13_benchmarks"].items()
        ), flush=True)

        # 2 mirrored rounds for full AudioDecoder trajectory across clean operator variants
        # (also test D3_inductor_linear once in R1 to inspect compile+trajectory overhead)
        vars_r1 = ["D0_ref", "D1_fused_w13", "D2_mkldnn_prefill", "D4_avx512f_gemv", "D4b_avx512f_w13", "D3_inductor_linear"]
        vars_r2 = ["D4b_avx512f_w13", "D4_avx512f_gemv", "D2_mkldnn_prefill", "D1_fused_w13", "D0_ref"]
        schedule = [(1, v) for v in vars_r1] + [(2, v) for v in vars_r2]

        print(f"\n=== [2/2] Candidate D Trajectory Suite ({len(schedule)} isolated subprocesses) ===", flush=True)
        runs = []
        by_var: dict[str, list[dict]] = {}
        for idx, (ri, var) in enumerate(schedule):
            res = spawn_child("worker", ["--variant", var, "--round-idx", str(ri)], tmp_dir / f"{var}_r{ri}.json")
            runs.append(res)
            by_var.setdefault(var, []).append(res)
            t = res["trajectory_ms"]
            c = res["correctness"]
            print(
                f"  [{idx+1}/{len(schedule)}] {var:19s} r{ri} | prep={res['prep_s']:.2f}s pre={res['prefill_s']:.2f}s rss={res['rss_end_mib']:.0f}MiB | "
                f"traj mean={t['mean']:6.2f} med={t['median']:6.2f} p95={t['p95']:6.2f} min={t['min']:5.2f} | "
                f"other={res['system']['other_host_cores']:4.2f}c | exact={c['exact_tokens']}/{c['total_tokens']} "
                f"bit={c['bit_exact']} log_max={c['mtp_logits']['max_abs_diff']:.5f}",
                flush=True,
            )
            if idx + 1 < len(schedule):
                time.sleep(1.5)

        pooled = {}
        for var, rs in by_var.items():
            raw_t = [x for r in rs for x in r["raw_traj_ms"]]
            pooled[var] = {
                "runs": len(rs),
                "pooled_traj_ms": stats_summary(raw_t),
                "prep_s_mean": float(np.mean([r["prep_s"] for r in rs])),
                "prefill_s_mean": float(np.mean([r["prefill_s"] for r in rs])),
                "rss_end_mib_mean": float(np.mean([r["rss_end_mib"] for r in rs])),
                "other_host_cores_mean": float(np.mean([r["system"]["other_host_cores"] for r in rs])),
                "exact_tokens": rs[0]["correctness"]["exact_tokens"],
                "total_tokens": rs[0]["correctness"]["total_tokens"],
                "bit_exact": rs[0]["correctness"]["bit_exact"],
                "max_abs_shared_hs": rs[0]["correctness"]["shared_hs"]["max_abs_diff"],
                "max_abs_mtp_hs": rs[0]["correctness"]["mtp_hs"]["max_abs_diff"],
                "max_abs_mtp_logits": rs[0]["correctness"]["mtp_logits"]["max_abs_diff"],
                "rel_l2_mtp_logits": rs[0]["correctness"]["mtp_logits"]["rel_l2"],
                "min_cos_mtp_logits": rs[0]["correctness"]["mtp_logits"]["min_cos_sim"],
            }

        out_all = EXP11_DIR / "exp11_cand_d_investigation.json"
        out_all.write_text(json.dumps({
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "audit": audit_res,
            "pooled": pooled,
            "runs": runs,
        }, indent=2))
        print(f"\nSaved -> {out_all}", flush=True)


if __name__ == "__main__":
    main()
