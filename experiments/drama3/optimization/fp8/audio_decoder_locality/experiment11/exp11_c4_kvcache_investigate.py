"""Experiment 11 — C4 (KV Cache Allocation Reduction) Read-Only Investigation Only.

Strictly read-only investigation under accepted Candidate A runtime
(`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`).
Does NOT modify `src/inference.py`, `src/dac_codec.py`, accepted engines, or
baseline files. Preserves the exact reference `repeat_interleave(8)` + SDPA
attention path (NO C3 A3 / NO C1 / NO C2 combined).

Separately investigates Prefill (`S=23`) and Decode (`S=1`, `KV=24..90`) across:
  - `K0_ref`: `transpose(0,1).unsqueeze(0)` + `torch.cat([pk, k_b], dim=2)`
  - `K1_prealloc_bhkd_512`: preallocated `[1, 2, 512, 256]` per layer, slice copy + slice view
  - `K2_prealloc_seqfirst_512`: preallocated `[512, 2, 256]` per layer, contiguous token copy + transpose view
  - `K3_prealloc_bhkd_128`: preallocated `[1, 2, 128, 256]` (tighter stride) per layer
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

# Accepted Candidate A execution runtime
torch.set_num_interop_threads(1)
torch.set_num_threads(4)
os.sched_setaffinity(0, {0, 1, 2, 3})

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"

from src.inference import apply_partial_rope_interleaved, rms_norm_zero_centered
from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
    MODEL_DIR,
    StandaloneAudioDecoderRef,
)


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


def tmeta(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "stride": list(t.stride()),
        "contiguous": bool(t.is_contiguous()),
        "dtype": str(t.dtype),
        "bytes": int(t.numel() * t.element_size()),
    }


def main() -> None:
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
    gqa_group = n_head // n_kv
    n_layers = dec.n_shared + dec.num_codebooks - 1  # 13

    # -----------------------------------------------------------------------
    # 1. Exact Theoretical & Layout Audit of KV Cache Operations (Prefill vs Decode)
    # -----------------------------------------------------------------------
    # Prefill S=23 vs Decode 29 frames (KV=24..52) and Decode 90 frames (KV=24..113)
    def calc_cat_traffic(n_pre: int, n_dec_frames: int) -> dict:
        bytes_per_token_kv = 2 * n_kv * hd * 2  # K and V, BF16 (2 B) = 2 * 2 * 256 * 2 = 2,048 B/token/layer
        # During decode step t (cur_len = n_pre + t + 1): torch.cat allocates new buffer of cur_len tokens & copies all cur_len tokens
        total_allocs_per_frame = 2 * n_layers  # 1 K cat + 1 V cat per layer = 26 allocs
        dec_bytes_29 = sum((n_pre + 1 + t) * bytes_per_token_kv * n_layers for t in range(n_dec_frames))
        # Preallocated: writes ONLY S_new=1 token per step (bytes_per_token_kv * n_layers per frame)
        prealloc_write_bytes = bytes_per_token_kv * n_layers * n_dec_frames
        return {
            "bytes_per_token_kv_both_1layer": bytes_per_token_kv,
            "decode_frames": n_dec_frames,
            "k0_ref_cat_alloc_bytes_total": dec_bytes_29,
            "k0_ref_cat_alloc_mib_total": dec_bytes_29 / (1024 ** 2),
            "k0_ref_cat_alloc_kib_step_kv24": (24 * bytes_per_token_kv * n_layers) / 1024.0,
            "k0_ref_cat_alloc_kib_step_kv52": (52 * bytes_per_token_kv * n_layers) / 1024.0,
            "k0_ref_cat_alloc_kib_step_kv113": (113 * bytes_per_token_kv * n_layers) / 1024.0,
            "prealloc_write_bytes_total": prealloc_write_bytes,
            "prealloc_write_kib_per_frame": (bytes_per_token_kv * n_layers) / 1024.0,
            "alloc_calls_per_frame_k0": total_allocs_per_frame,
        }

    traffic_audit = {
        "decode_29frames": calc_cat_traffic(23, 29),
        "decode_90frames": calc_cat_traffic(23, 90),
        "static_prealloc_cap512_mib": (n_layers * 2 * 512 * n_kv * hd * 2) / (1024 ** 2),
        "static_prealloc_cap128_mib": (n_layers * 2 * 128 * n_kv * hd * 2) / (1024 ** 2),
    }

    # Probe exact tensor layouts for K0, K1 (bhkd_512), K2 (seqfirst_512), K3 (bhkd_128)
    k_pre = torch.randn(23, n_kv, hd, dtype=torch.bfloat16)
    v_pre = torch.randn(23, n_kv, hd, dtype=torch.bfloat16)
    k_step = torch.randn(1, n_kv, hd, dtype=torch.bfloat16)
    v_step = torch.randn(1, n_kv, hd, dtype=torch.bfloat16)

    def probe_kv_layouts() -> dict:
        out = {}
        # K0_ref
        k0_b_pre = k_pre.transpose(0, 1).unsqueeze(0)
        k0_step = torch.cat([k0_b_pre, k_step.transpose(0, 1).unsqueeze(0)], dim=2)
        k0_rep_dec = k0_step.repeat_interleave(gqa_group, dim=1)
        out["K0_ref"] = {
            "prefill_k_b": tmeta(k0_b_pre),
            "decode_kv24_k_b": tmeta(k0_step),
            "decode_kv24_k_rep": tmeta(k0_rep_dec),
        }
        # K1_prealloc_bhkd_512
        buf1 = torch.empty(1, n_kv, 512, hd, dtype=torch.bfloat16)
        buf1[:, :, :23, :].copy_(k_pre.transpose(0, 1).unsqueeze(0))
        k1_b_pre = buf1[:, :, :23, :]
        buf1[0, :, 23, :].copy_(k_step[0])
        k1_step = buf1[:, :, :24, :]
        k1_rep_dec = k1_step.repeat_interleave(gqa_group, dim=1)
        out["K1_prealloc_bhkd_512"] = {
            "prefill_k_b": tmeta(k1_b_pre),
            "decode_kv24_k_b": tmeta(k1_step),
            "decode_kv24_k_rep": tmeta(k1_rep_dec),
            "decode_max_abs_diff_k_b": float((k0_step.float() - k1_step.float()).abs().max().item()),
            "decode_max_abs_diff_k_rep": float((k0_rep_dec.float() - k1_rep_dec.float()).abs().max().item()),
        }
        # K2_prealloc_seqfirst_512
        buf2 = torch.empty(512, n_kv, hd, dtype=torch.bfloat16)
        buf2[:23].copy_(k_pre)
        k2_b_pre = buf2[:23].transpose(0, 1).unsqueeze(0)
        buf2[23:24].copy_(k_step)
        k2_step = buf2[:24].transpose(0, 1).unsqueeze(0)
        k2_rep_dec = k2_step.repeat_interleave(gqa_group, dim=1)
        out["K2_prealloc_seqfirst_512"] = {
            "prefill_k_b": tmeta(k2_b_pre),
            "decode_kv24_k_b": tmeta(k2_step),
            "decode_kv24_k_rep": tmeta(k2_rep_dec),
            "decode_max_abs_diff_k_b": float((k0_step.float() - k2_step.float()).abs().max().item()),
            "decode_max_abs_diff_k_rep": float((k0_rep_dec.float() - k2_rep_dec.float()).abs().max().item()),
        }
        # K3_prealloc_bhkd_128
        buf3 = torch.empty(1, n_kv, 128, hd, dtype=torch.bfloat16)
        buf3[:, :, :23, :].copy_(k_pre.transpose(0, 1).unsqueeze(0))
        buf3[0, :, 23, :].copy_(k_step[0])
        k3_step = buf3[:, :, :24, :]
        k3_rep_dec = k3_step.repeat_interleave(gqa_group, dim=1)
        out["K3_prealloc_bhkd_128"] = {
            "decode_kv24_k_b": tmeta(k3_step),
            "decode_kv24_k_rep": tmeta(k3_rep_dec),
            "decode_max_abs_diff_k_rep": float((k0_rep_dec.float() - k3_rep_dec.float()).abs().max().item()),
        }
        return out

    layout_audit = probe_kv_layouts()

    # -----------------------------------------------------------------------
    # 2. Isolated KV Update + Downstream repeat_interleave + SDPA Microbenchmark
    #    Separate Prefill (S=23) vs Decode (KV=24, KV=48, KV=90)
    # -----------------------------------------------------------------------
    def bench_isolated_kv(seq_len: int, prev_kv: int, var_name: str, n_iters: int = 120) -> dict:
        q = torch.randn(seq_len, n_head, hd, dtype=torch.bfloat16)
        k = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16)
        v = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16)
        total_kv = prev_kv + seq_len

        if var_name == "K0_ref":
            pk_list = [torch.randn(1, n_kv, prev_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)] if prev_kv > 0 else [None] * n_layers
            pv_list = [torch.randn(1, n_kv, prev_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)] if prev_kv > 0 else [None] * n_layers
            kv_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            def run_once():
                for lid in range(n_layers):
                    if prev_kv > 0:
                        kv_state[lid] = (pk_list[lid], pv_list[lid])
                    q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
                    if lid in kv_state:
                        pk, pv = kv_state[lid]
                        k_b = torch.cat([pk, k_b], dim=2)
                        v_b = torch.cat([pv, v_b], dim=2)
                    kv_state[lid] = (k_b, v_b)
                    k_rep = k_b.repeat_interleave(gqa_group, dim=1)
                    v_rep = v_b.repeat_interleave(gqa_group, dim=1)
                    _ = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
                    kv_state.pop(lid, None)
        elif var_name in ("K1_prealloc_bhkd_512", "K3_prealloc_bhkd_128"):
            cap = 512 if "512" in var_name else 128
            k_bufs = [torch.randn(1, n_kv, cap, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.randn(1, n_kv, cap, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            def run_once():
                for lid in range(n_layers):
                    q_b = q.transpose(0, 1).unsqueeze(0)
                    kb, vb = k_bufs[lid], v_bufs[lid]
                    if seq_len == 1:
                        kb[0, :, prev_kv, :].copy_(k[0])
                        vb[0, :, prev_kv, :].copy_(v[0])
                    else:
                        kb[:, :, prev_kv:total_kv, :].copy_(k.transpose(0, 1).unsqueeze(0))
                        vb[:, :, prev_kv:total_kv, :].copy_(v.transpose(0, 1).unsqueeze(0))
                    k_b = kb[:, :, :total_kv, :]
                    v_b = vb[:, :, :total_kv, :]
                    k_rep = k_b.repeat_interleave(gqa_group, dim=1)
                    v_rep = v_b.repeat_interleave(gqa_group, dim=1)
                    _ = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        elif var_name == "K2_prealloc_seqfirst_512":
            k_bufs = [torch.randn(512, n_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.randn(512, n_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            def run_once():
                for lid in range(n_layers):
                    q_b = q.transpose(0, 1).unsqueeze(0)
                    kb, vb = k_bufs[lid], v_bufs[lid]
                    kb[prev_kv:total_kv].copy_(k)
                    vb[prev_kv:total_kv].copy_(v)
                    k_b = kb[:total_kv].transpose(0, 1).unsqueeze(0)
                    v_b = vb[:total_kv].transpose(0, 1).unsqueeze(0)
                    k_rep = k_b.repeat_interleave(gqa_group, dim=1)
                    v_rep = v_b.repeat_interleave(gqa_group, dim=1)
                    _ = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        else:
            raise ValueError(var_name)

        for _ in range(20):
            run_once()
        ts = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            run_once()
            ts.append((time.perf_counter() - t0) * 1000.0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(10):
                run_once()
        kavgs = prof.key_averages()
        top_ops = [
            {
                "op": e.key,
                "count_per_13": round(e.count / 10.0, 1),
                "self_cpu_ms_per_13": round(e.self_cpu_time_total / 10000.0, 4),
                "mem_kib_per_13": round(e.self_cpu_memory_usage / (10.0 * 1024.0), 1),
            }
            for e in sorted(kavgs, key=lambda x: x.self_cpu_time_total, reverse=True)[:8]
        ]
        return {
            "latency_13layers_ms": stats_summary(ts),
            "temp_alloc_kib_per_13": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (10.0 * 1024.0),
            "aten_calls_per_13": sum(e.count for e in kavgs) / 10.0,
            "top_aten_ops": top_ops,
        }

    # Measure KV-update-ONLY cost (without repeat_interleave/SDPA) separately
    def bench_kv_update_only(seq_len: int, prev_kv: int, var_name: str, n_iters: int = 200) -> dict:
        k = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16)
        v = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16)
        total_kv = prev_kv + seq_len
        if var_name == "K0_ref":
            pk_list = [torch.randn(1, n_kv, prev_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)] if prev_kv > 0 else [None] * n_layers
            pv_list = [torch.randn(1, n_kv, prev_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)] if prev_kv > 0 else [None] * n_layers
            kv_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            def run_u():
                for lid in range(n_layers):
                    if prev_kv > 0:
                        kv_state[lid] = (pk_list[lid], pv_list[lid])
                    k_b, v_b = k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
                    if lid in kv_state:
                        pk, pv = kv_state[lid]
                        k_b = torch.cat([pk, k_b], dim=2)
                        v_b = torch.cat([pv, v_b], dim=2)
                    kv_state[lid] = (k_b, v_b)
                    kv_state.pop(lid, None)
        elif var_name in ("K1_prealloc_bhkd_512", "K3_prealloc_bhkd_128"):
            cap = 512 if "512" in var_name else 128
            k_bufs = [torch.randn(1, n_kv, cap, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.randn(1, n_kv, cap, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            def run_u():
                for lid in range(n_layers):
                    kb, vb = k_bufs[lid], v_bufs[lid]
                    if seq_len == 1:
                        kb[0, :, prev_kv, :].copy_(k[0])
                        vb[0, :, prev_kv, :].copy_(v[0])
                    else:
                        kb[:, :, prev_kv:total_kv, :].copy_(k.transpose(0, 1).unsqueeze(0))
                        vb[:, :, prev_kv:total_kv, :].copy_(v.transpose(0, 1).unsqueeze(0))
                    _ = kb[:, :, :total_kv, :], vb[:, :, :total_kv, :]
        else:
            k_bufs = [torch.randn(512, n_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.randn(512, n_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            def run_u():
                for lid in range(n_layers):
                    kb, vb = k_bufs[lid], v_bufs[lid]
                    kb[prev_kv:total_kv].copy_(k)
                    vb[prev_kv:total_kv].copy_(v)
                    _ = kb[:total_kv].transpose(0, 1).unsqueeze(0), vb[:total_kv].transpose(0, 1).unsqueeze(0)
        for _ in range(30):
            run_u()
        ts = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            run_u()
            ts.append((time.perf_counter() - t0) * 1000.0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(20):
                run_u()
        kavgs = prof.key_averages()
        return {
            "latency_13layers_ms": stats_summary(ts),
            "temp_alloc_kib_per_13": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (20.0 * 1024.0),
            "aten_calls_per_13": sum(e.count for e in kavgs) / 20.0,
        }

    vars_list = ["K0_ref", "K1_prealloc_bhkd_512", "K2_prealloc_seqfirst_512", "K3_prealloc_bhkd_128"]
    isolated_kv_only = {
        "prefill_S23": {v: bench_kv_update_only(23, 0, v) for v in vars_list},
        "decode_KV24": {v: bench_kv_update_only(1, 23, v) for v in vars_list},
        "decode_KV48": {v: bench_kv_update_only(1, 47, v) for v in vars_list},
        "decode_KV90": {v: bench_kv_update_only(1, 89, v) for v in vars_list},
    }
    isolated_kv_plus_gqa_sdpa = {
        "prefill_S23": {v: bench_isolated_kv(23, 0, v) for v in vars_list},
        "decode_KV24": {v: bench_isolated_kv(1, 23, v) for v in vars_list},
        "decode_KV48": {v: bench_isolated_kv(1, 47, v) for v in vars_list},
        "decode_KV90": {v: bench_isolated_kv(1, 89, v) for v in vars_list},
    }

    # -----------------------------------------------------------------------
    # 3. Full AudioDecoder 27-Step Parity & Trajectory Impact (In-Frame + Profiler)
    # -----------------------------------------------------------------------
    def make_kv_runner(var_name: str, max_len: int = 512):
        kv_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        k_bufs = []
        v_bufs = []
        cur_lens = [0] * n_layers
        if var_name == "K1_prealloc_bhkd_512":
            k_bufs = [torch.empty(1, n_kv, max_len, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.empty(1, n_kv, max_len, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
        elif var_name == "K2_prealloc_seqfirst_512":
            k_bufs = [torch.empty(max_len, n_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.empty(max_len, n_kv, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
        elif var_name == "K3_prealloc_bhkd_128":
            k_bufs = [torch.empty(1, n_kv, 128, hd, dtype=torch.bfloat16) for _ in range(n_layers)]
            v_bufs = [torch.empty(1, n_kv, 128, hd, dtype=torch.bfloat16) for _ in range(n_layers)]

        def reset(start_len: int = 0):
            kv_state.clear()
            for i in range(n_layers):
                cur_lens[i] = start_len

        def run_layer(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, acc=None):
            eps = dec.eps
            S = hidden_states.shape[0]
            tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
            emb = torch.where(label_is_semantic.unsqueeze(-1), F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w), 0.0)
            if shared_input is not None:
                emb = emb + shared_input.to(emb.dtype)
            mixed = F.linear(
                torch.cat([
                    rms_norm_zero_centered(emb, dec._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, dec._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
                ], dim=-1),
                dec._get_dense_cpu(f"{prefix}.eh_proj.weight"),
            )
            normed_in = rms_norm_zero_centered(mixed, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
            q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
                [n_head * hd, n_head * hd, n_kv * hd, n_kv * hd], dim=-1
            )
            q = rms_norm_zero_centered(q.view(S, n_head, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
            k = rms_norm_zero_centered(k.view(S, n_kv, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
            v = v.view(S, n_kv, hd)
            cos, sin = dec._tower_rope(positions)
            q, k = apply_partial_rope_interleaved(q, k, cos, sin)

            tu0 = time.perf_counter()
            q_b = q.transpose(0, 1).unsqueeze(0)
            if var_name == "K0_ref":
                k_b, v_b = k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
                if layer_idx in kv_state:
                    pk, pv = kv_state[layer_idx]
                    k_b = torch.cat([pk, k_b], dim=2)
                    v_b = torch.cat([pv, v_b], dim=2)
                kv_state[layer_idx] = (k_b, v_b)
            elif var_name in ("K1_prealloc_bhkd_512", "K3_prealloc_bhkd_128"):
                prev_l = cur_lens[layer_idx]
                new_l = prev_l + S
                kb, vb = k_bufs[layer_idx], v_bufs[layer_idx]
                if S == 1:
                    kb[0, :, prev_l, :].copy_(k[0])
                    vb[0, :, prev_l, :].copy_(v[0])
                else:
                    kb[:, :, prev_l:new_l, :].copy_(k.transpose(0, 1).unsqueeze(0))
                    vb[:, :, prev_l:new_l, :].copy_(v.transpose(0, 1).unsqueeze(0))
                cur_lens[layer_idx] = new_l
                k_b = kb[:, :, :new_l, :]
                v_b = vb[:, :, :new_l, :]
            else:  # K2_prealloc_seqfirst_512
                prev_l = cur_lens[layer_idx]
                new_l = prev_l + S
                kb, vb = k_bufs[layer_idx], v_bufs[layer_idx]
                kb[prev_l:new_l].copy_(k)
                vb[prev_l:new_l].copy_(v)
                cur_lens[layer_idx] = new_l
                k_b = kb[:new_l].transpose(0, 1).unsqueeze(0)
                v_b = vb[:new_l].transpose(0, 1).unsqueeze(0)
            tu1 = time.perf_counter()

            k_rep = k_b.repeat_interleave(gqa_group, dim=1)
            v_rep = v_b.repeat_interleave(gqa_group, dim=1)
            attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(S > 1))
            attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd)
            tu2 = time.perf_counter()
            if acc is not None:
                acc[0] += tu1 - tu0
                acc[1] += tu2 - tu1

            attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
            res1 = mixed + attn_out
            ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
            w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
            w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
            w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
            res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
            return rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

        return reset, run_layer, kv_state

    # Check exact 27-step parity + full-trajectory latency for K0, K1, K2, K3
    golden_map = {g["step"]: g for g in golden["golden_steps"]}
    parity_27step = {}
    trajectory_results = {}

    for var_name in vars_list:
        reset_fn, layer_fn, kv_st = make_kv_runner(var_name)
        reset_fn(0)
        # Prefill
        h = prefill_args["hidden_states"]
        sh_in = dec._shared_input(prefill_args["input_frames"])
        l_sem = dec._is_semantic(prefill_args["next_frames"][:, 0])
        for i in range(dec.n_shared):
            h = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, prefill_args["next_frames"][:, 1], l_sem, sh_in if i == 0 else None, prefill_args["positions"])
        for r in range(dec.num_codebooks - 1):
            h = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, prefill_args["next_frames"][:, 1 + r], l_sem, None, prefill_args["positions"])

        exact_toks, tot_toks = 0, 0
        max_sh, max_mtp, max_log = 0.0, 0.0, 0.0
        for k, st in enumerate(steps):
            mt = st["expected_out_frame"][:, 0]
            pos = torch.tensor([st["pos_int"]], dtype=torch.int64)
            cb0 = (mt - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
            ls = dec._is_semantic(mt)
            sh = dec._shared_input(st["input_frame"])
            h = st["hidden_state"]
            g_sh = []
            for i in range(dec.n_shared):
                h = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos)
                if k in golden_map:
                    g_sh.append(h)
            codes = [cb0]
            g_mtp, g_log = [], []
            for r in range(dec.num_codebooks - 1):
                h = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos)
                cbl = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                if k in golden_map:
                    g_mtp.append(h)
                    g_log.append(cbl)
                codes.append(torch.argmax(cbl.float(), dim=-1))
            out_f = torch.stack([mt, *codes], dim=-1)
            exact_toks += int((out_f == st["expected_out_frame"]).sum().item())
            tot_toks += int(out_f.numel())
            if k in golden_map:
                gr = golden_map[k]
                for a, b in zip(g_sh, gr["shared_hs"]):
                    max_sh = max(max_sh, float((a.float() - b.float()).abs().max().item()))
                for a, b in zip(g_mtp, gr["mtp_hs"]):
                    max_mtp = max(max_mtp, float((a.float() - b.float()).abs().max().item()))
                for a, b in zip(g_log, gr["mtp_logits"]):
                    max_log = max(max_log, float((a.float() - b.float()).abs().max().item()))
        parity_27step[var_name] = {
            "exact_tokens": f"{exact_toks}/{tot_toks}",
            "max_abs_shared_hs": max_sh,
            "max_abs_mtp_hs": max_mtp,
            "max_abs_mtp_logits": max_log,
            "bit_exact": (exact_toks == tot_toks and max_sh == 0.0 and max_mtp == 0.0 and max_log == 0.0),
        }

        # Trajectory latency benchmark (1 warmup + 4 timed 26-frame trajectories starting from prefill S=24)
        ar_steps = steps[1:]
        for w_idx in range(5):
            # Re-run step 0 cleanly into reset_fn(0) + prefill
            reset_fn(0)
            h_p = prefill_args["hidden_states"]
            for i in range(dec.n_shared):
                h_p = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h_p, prefill_args["next_frames"][:, 1], l_sem, sh_in if i == 0 else None, prefill_args["positions"])
            for r in range(dec.num_codebooks - 1):
                h_p = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h_p, prefill_args["next_frames"][:, 1 + r], l_sem, None, prefill_args["positions"])
            # Step 0
            st0 = steps[0]
            mt0 = st0["expected_out_frame"][:, 0]
            p0 = torch.tensor([st0["pos_int"]], dtype=torch.int64)
            cb0_0 = (mt0 - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
            ls0 = dec._is_semantic(mt0)
            sh0 = dec._shared_input(st0["input_frame"])
            hh = st0["hidden_state"]
            for i in range(dec.n_shared):
                hh = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", hh, cb0_0, ls0, sh0 if i == 0 else None, p0)
            cs0 = [cb0_0]
            for r in range(dec.num_codebooks - 1):
                hh = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", hh, cs0[-1], ls0, None, p0)
                cs0.append(torch.argmax(F.linear(hh, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight")).float(), dim=-1))

            if w_idx == 1:
                run_frame_ms, run_kv_ms, run_gqa_ms = [], [], []
            for st in ar_steps:
                mt = st["expected_out_frame"][:, 0]
                pos = torch.tensor([st["pos_int"]], dtype=torch.int64)
                cb0 = (mt - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
                ls = dec._is_semantic(mt)
                sh = dec._shared_input(st["input_frame"])
                h = st["hidden_state"]
                acc = [0.0, 0.0]
                tf0 = time.perf_counter()
                for i in range(dec.n_shared):
                    h = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos, acc)
                codes = [cb0]
                for r in range(dec.num_codebooks - 1):
                    h = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos, acc)
                    cbl = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                    codes.append(torch.argmax(cbl.float(), dim=-1))
                _ = torch.stack([mt, *codes], dim=-1)
                tf1 = time.perf_counter()
                if w_idx >= 1:
                    run_frame_ms.append((tf1 - tf0) * 1000.0)
                    run_kv_ms.append(acc[0] * 1000.0)
                    run_gqa_ms.append(acc[1] * 1000.0)

        # Profile 1 full 26-step decode trajectory memory allocations
        reset_fn(0)
        h_p = prefill_args["hidden_states"]
        for i in range(dec.n_shared):
            h_p = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h_p, prefill_args["next_frames"][:, 1], l_sem, sh_in if i == 0 else None, prefill_args["positions"])
        for r in range(dec.num_codebooks - 1):
            h_p = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h_p, prefill_args["next_frames"][:, 1 + r], l_sem, None, prefill_args["positions"])
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            for st in ar_steps:
                mt = st["expected_out_frame"][:, 0]
                pos = torch.tensor([st["pos_int"]], dtype=torch.int64)
                cb0 = (mt - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
                ls = dec._is_semantic(mt)
                sh = dec._shared_input(st["input_frame"])
                h = st["hidden_state"]
                for i in range(dec.n_shared):
                    h = layer_fn(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos)
                codes = [cb0]
                for r in range(dec.num_codebooks - 1):
                    h = layer_fn(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos)
                    cbl = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                    codes.append(torch.argmax(cbl.float(), dim=-1))
                _ = torch.stack([mt, *codes], dim=-1)
        kavgs = prof.key_averages()
        nf_p = len(ar_steps)
        trajectory_results[var_name] = {
            "full_frame_ms": stats_summary(run_frame_ms),
            "kv_update_ms": stats_summary(run_kv_ms),
            "repeat_plus_sdpa_ms": stats_summary(run_gqa_ms),
            "temp_alloc_mib_per_frame": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (nf_p * 1024.0 ** 2),
            "aten_calls_per_frame": sum(e.count for e in kavgs) / nf_p,
        }

    report = {
        "traffic_audit": traffic_audit,
        "layout_audit": layout_audit,
        "isolated_kv_update_only": isolated_kv_only,
        "isolated_kv_plus_gqa_sdpa": isolated_kv_plus_gqa_sdpa,
        "standalone_27step_parity": parity_27step,
        "full_trajectory_comparison": trajectory_results,
    }
    out_p = EXP11_DIR / "exp11_c4_investigation.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
