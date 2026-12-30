"""Experiment 11 — C3 (GQA / repeat_interleave Elimination) Read-Only Investigation Only.

Strictly read-only investigation under accepted Candidate A runtime
(`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`).
Does NOT modify `src/inference.py`, accepted engines, or baseline files, and does
NOT implement C1, C2, C4, or any production optimization.

Separately investigates Prefill (`S_q=23, S_kv=23, is_causal=True`) and Decode
(`S_q=1, S_kv=16..128, is_causal=False`):
  1. Complete Q/K/V tensor layouts, strides, contiguity before & after repeat_interleave(8).
  2. In-frame breakdown (`104` trajectory frames): `repeat_interleave(8)` vs `SDPA` + reshape.
  3. Experimental alternatives evaluated independently for prefill and decode:
     - `A0_ref`: `k_b.repeat_interleave(8, dim=1)` + SDPA
     - `A1_enable_gqa`: `F.scaled_dot_product_attention(q_b, k_b, v_b, ..., enable_gqa=True)`
     - `A2_expand_reshape`: `k_b.unsqueeze(2).expand(1,2,8,S,256).reshape(1,16,S,256)` + SDPA
     - `A3_decode_q_head_fold_sdpa` (decode only, S_q=1): reshape `q` `[1, 2, 8, 256]` + SDPA(k_b, v_b, is_causal=False)
     - `A4_decode_bmm_bf16` (decode only, S_q=1): `[2, 8, 256] @ [2, 256, S_kv]` BF16 bmm + fp32 softmax
     - `A5_decode_bmm_fp32` (decode only, S_q=1): `[2, 8, 256] @ [2, 256, S_kv]` FP32 bmm + softmax
  4. `torch.profiler` ATen kernel trace (checking hidden internal contiguous/repeat calls)
     and CPU temporary allocation telemetry.
  5. Exact intermediate numerical parity (`attended` tensor, `shared_hs`, `mtp_hs`,
     `mtp_logits`, and 27-step standalone `297/297` tokens).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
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


def tensor_meta(t: torch.Tensor) -> dict:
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
    scale = 1.0 / math.sqrt(hd)

    # -----------------------------------------------------------------------
    # 1. Exact Q/K/V Layout Inspection for Prefill (S=23) and Decode (S=1, KV=24..50)
    # -----------------------------------------------------------------------
    def inspect_layout(seq_len: int, prev_kv_len: int) -> dict:
        q = torch.randn(seq_len, n_head, hd, dtype=torch.bfloat16)
        k = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16)
        v = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16)
        q_b0, k_b0, v_b0 = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        k_b, v_b = k_b0, v_b0
        if prev_kv_len > 0:
            pk = torch.randn(1, n_kv, prev_kv_len, hd, dtype=torch.bfloat16)
            pv = torch.randn(1, n_kv, prev_kv_len, hd, dtype=torch.bfloat16)
            k_b = torch.cat([pk, k_b0], dim=2)
            v_b = torch.cat([pv, v_b0], dim=2)
        k_rep = k_b.repeat_interleave(gqa_group, dim=1)
        v_rep = v_b.repeat_interleave(gqa_group, dim=1)
        att_raw = F.scaled_dot_product_attention(q_b0, k_rep, v_rep, is_causal=(seq_len > 1))
        att_t = att_raw.squeeze(0).transpose(0, 1)
        att_res = att_t.reshape(seq_len, n_head * hd)
        extra = {}
        if seq_len == 1:
            q_g = q.view(1, n_kv, gqa_group, hd)
            att_fold = F.scaled_dot_product_attention(q_g, k_b, v_b, is_causal=False)
            att_fold_res = att_fold.reshape(1, n_head * hd)
            extra = {
                "a3_q_g": tensor_meta(q_g),
                "a3_attended_fold_out": tensor_meta(att_fold),
                "a3_attended_fold_reshape": tensor_meta(att_fold_res),
                "a3_reshape_copy_ptr_diff": bool(att_fold.data_ptr() != att_fold_res.data_ptr()),
            }
        return {
            **extra,
            "q_before_transpose": tensor_meta(q),
            "q_b_into_sdpa": tensor_meta(q_b0),
            "k_b_after_transpose": tensor_meta(k_b0),
            "k_b_after_kv_cat": tensor_meta(k_b),
            "v_b_after_kv_cat": tensor_meta(v_b),
            "k_rep_after_repeat_interleave": tensor_meta(k_rep),
            "v_rep_after_repeat_interleave": tensor_meta(v_rep),
            "attended_sdpa_out": tensor_meta(att_raw),
            "attended_after_transpose": tensor_meta(att_t),
            "attended_after_reshape": tensor_meta(att_res),
            "reshape_triggered_copy_ptr_diff": bool(att_raw.data_ptr() != att_res.data_ptr()),
        }

    layout_audit = {
        "gqa_config": {"n_head": n_head, "n_kv": n_kv, "head_dim": hd, "group_size": gqa_group},
        "prefill_S23": inspect_layout(seq_len=23, prev_kv_len=0),
        "decode_S1_kv24": inspect_layout(seq_len=1, prev_kv_len=23),
        "decode_S1_kv50": inspect_layout(seq_len=1, prev_kv_len=49),
    }

    # -----------------------------------------------------------------------
    # 2. In-Frame Full AudioDecoder Measurement (104 frames): repeat_interleave vs SDPA
    # -----------------------------------------------------------------------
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

    def run_tower_timed(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv, acc):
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
        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in tower_kv:
            pk, pv = tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        tower_kv[layer_idx] = (k_b, v_b)

        t0 = time.perf_counter()
        k_rep = k_b.repeat_interleave(gqa_group, dim=1)
        v_rep = v_b.repeat_interleave(gqa_group, dim=1)
        t1 = time.perf_counter()
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(S > 1))
        t2 = time.perf_counter()
        attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd)
        t3 = time.perf_counter()
        acc[0] += t1 - t0  # repeat_interleave
        acc[1] += t2 - t1  # sdpa
        acc[2] += t3 - t2  # post_reshape

        attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        return rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

    # Warmup
    kv_w = copy_kv(kv_post_prefill)
    for st in ar_steps:
        dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    in_frame_total, in_frame_rep, in_frame_sdpa, in_frame_res = [], [], [], []
    for _ in range(4):
        kv_m = copy_kv(kv_post_prefill)
        for st in ar_steps:
            mt = st["expected_out_frame"][:, 0]
            pos = torch.tensor([st["pos_int"]], dtype=torch.int64)
            cb0 = (mt - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
            ls = dec._is_semantic(mt)
            sh = dec._shared_input(st["input_frame"])
            h = st["hidden_state"]
            acc = [0.0, 0.0, 0.0]
            tf0 = time.perf_counter()
            for i in range(dec.n_shared):
                h = run_tower_timed(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos, kv_m, acc)
            codes = [cb0]
            for r in range(dec.num_codebooks - 1):
                h = run_tower_timed(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos, kv_m, acc)
                cbl = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                codes.append(torch.argmax(cbl.float(), dim=-1))
            _ = torch.stack([mt, *codes], dim=-1)
            tf1 = time.perf_counter()
            in_frame_rep.append(acc[0] * 1000.0)
            in_frame_sdpa.append(acc[1] * 1000.0)
            in_frame_res.append(acc[2] * 1000.0)
            in_frame_total.append((tf1 - tf0) * 1000.0)

    # -----------------------------------------------------------------------
    # 3. Isolated Comparison of Alternatives (Prefill S=23 AND Decode S=1 @ KV=24, 48, 128)
    # -----------------------------------------------------------------------
    def eval_attn_variant(q: torch.Tensor, k_b: torch.Tensor, v_b: torch.Tensor, seq_len: int, var_name: str) -> torch.Tensor:
        # q: [seq_len, n_head, hd]; k_b, v_b: [1, n_kv, kv_len, hd]
        if var_name == "A0_ref":
            q_b = q.transpose(0, 1).unsqueeze(0)
            k_rep = k_b.repeat_interleave(gqa_group, dim=1)
            v_rep = v_b.repeat_interleave(gqa_group, dim=1)
            att = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
            return att.squeeze(0).transpose(0, 1).reshape(seq_len, n_head * hd)
        if var_name == "A1_enable_gqa":
            q_b = q.transpose(0, 1).unsqueeze(0)
            att = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=(seq_len > 1), enable_gqa=True)
            return att.squeeze(0).transpose(0, 1).reshape(seq_len, n_head * hd)
        if var_name == "A2_expand_reshape":
            q_b = q.transpose(0, 1).unsqueeze(0)
            kv_len = k_b.shape[2]
            k_exp = k_b.unsqueeze(2).expand(1, n_kv, gqa_group, kv_len, hd).reshape(1, n_head, kv_len, hd)
            v_exp = v_b.unsqueeze(2).expand(1, n_kv, gqa_group, kv_len, hd).reshape(1, n_head, kv_len, hd)
            att = F.scaled_dot_product_attention(q_b, k_exp, v_exp, is_causal=(seq_len > 1))
            return att.squeeze(0).transpose(0, 1).reshape(seq_len, n_head * hd)
        if var_name == "A3_decode_q_head_fold_sdpa":
            assert seq_len == 1
            # Fold 8 GQA query heads into Seq_Q dim of the 2 KV heads (valid ONLY for S_q=1, is_causal=False)
            q_g = q.view(1, n_kv, gqa_group, hd)
            att = F.scaled_dot_product_attention(q_g, k_b, v_b, is_causal=False)
            return att.reshape(1, n_head * hd)
        if var_name == "A4_decode_bmm_bf16":
            assert seq_len == 1
            q_g = q.view(n_kv, gqa_group, hd)
            k_g = k_b.squeeze(0)
            v_g = v_b.squeeze(0)
            scores = torch.bmm(q_g, k_g.transpose(1, 2)).float() * scale
            probs = torch.softmax(scores, dim=-1).to(q.dtype)
            return torch.bmm(probs, v_g).reshape(1, n_head * hd)
        if var_name == "A5_decode_bmm_fp32":
            assert seq_len == 1
            q_g = q.view(n_kv, gqa_group, hd).float()
            k_g = k_b.squeeze(0).float()
            v_g = v_b.squeeze(0).float()
            scores = torch.bmm(q_g, k_g.transpose(1, 2)) * scale
            probs = torch.softmax(scores, dim=-1)
            return torch.bmm(probs, v_g).to(q.dtype).reshape(1, n_head * hd)
        raise ValueError(var_name)

    def bench_variant_13layers(seq_len: int, kv_len: int, variants: list[str], n_iters: int = 120) -> dict:
        q = torch.randn(seq_len, n_head, hd, dtype=torch.bfloat16)
        if seq_len > 1:
            k_b = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16).transpose(0, 1).unsqueeze(0)
            v_b = torch.randn(seq_len, n_kv, hd, dtype=torch.bfloat16).transpose(0, 1).unsqueeze(0)
        else:
            k_b = torch.randn(1, n_kv, kv_len, hd, dtype=torch.bfloat16)
            v_b = torch.randn(1, n_kv, kv_len, hd, dtype=torch.bfloat16)

        ref_out = eval_attn_variant(q, k_b, v_b, seq_len, "A0_ref")
        out = {}
        for var in variants:
            cur_out = eval_attn_variant(q, k_b, v_b, seq_len, var)
            diff = (ref_out.float() - cur_out.float()).abs()
            for _ in range(20):
                for _ in range(13):
                    eval_attn_variant(q, k_b, v_b, seq_len, var)
            ts = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                for _ in range(13):
                    eval_attn_variant(q, k_b, v_b, seq_len, var)
                ts.append((time.perf_counter() - t0) * 1000.0)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
                for _ in range(10):
                    for _ in range(13):
                        eval_attn_variant(q, k_b, v_b, seq_len, var)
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
            out[var] = {
                "single_call_max_abs_diff": float(diff.max().item()),
                "single_call_mean_abs_diff": float(diff.mean().item()),
                "single_call_bit_exact": bool(torch.equal(ref_out, cur_out)),
                "latency_13layers_ms": stats_summary(ts),
                "temp_alloc_kib_per_13": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (10.0 * 1024.0),
                "aten_calls_per_13": sum(e.count for e in kavgs) / 10.0,
                "top_aten_ops": top_ops,
            }
        return out

    prefill_bench = bench_variant_13layers(
        seq_len=23, kv_len=23,
        variants=["A0_ref", "A1_enable_gqa", "A2_expand_reshape"],
        n_iters=120,
    )
    decode_kv24_bench = bench_variant_13layers(
        seq_len=1, kv_len=24,
        variants=["A0_ref", "A1_enable_gqa", "A2_expand_reshape", "A3_decode_q_head_fold_sdpa", "A4_decode_bmm_bf16", "A5_decode_bmm_fp32"],
        n_iters=150,
    )
    decode_kv48_bench = bench_variant_13layers(
        seq_len=1, kv_len=48,
        variants=["A0_ref", "A1_enable_gqa", "A2_expand_reshape", "A3_decode_q_head_fold_sdpa", "A4_decode_bmm_bf16", "A5_decode_bmm_fp32"],
        n_iters=150,
    )
    decode_kv128_bench = bench_variant_13layers(
        seq_len=1, kv_len=128,
        variants=["A0_ref", "A1_enable_gqa", "A3_decode_q_head_fold_sdpa", "A4_decode_bmm_bf16", "A5_decode_bmm_fp32"],
        n_iters=120,
    )

    # -----------------------------------------------------------------------
    # 4. Full 27-Step Standalone AudioDecoder Intermediate + Final Parity
    # -----------------------------------------------------------------------
    def verify_27step(prefill_var: str, decode_var: str) -> dict:
        kv_e = {}
        def run_layer_v(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv, var_name):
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
            k_b, v_b = k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if layer_idx in tower_kv:
                pk, pv = tower_kv[layer_idx]
                k_b = torch.cat([pk, k_b], dim=2)
                v_b = torch.cat([pv, v_b], dim=2)
            tower_kv[layer_idx] = (k_b, v_b)
            attended = eval_attn_variant(q, k_b, v_b, S, var_name)
            attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
            res1 = mixed + attn_out
            ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
            w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
            w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
            w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
            res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
            return rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

        h = prefill_args["hidden_states"]
        sh_in = dec._shared_input(prefill_args["input_frames"])
        l_sem = dec._is_semantic(prefill_args["next_frames"][:, 0])
        for i in range(dec.n_shared):
            h = run_layer_v(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, prefill_args["next_frames"][:, 1], l_sem, sh_in if i == 0 else None, prefill_args["positions"], kv_e, prefill_var)
        for r in range(dec.num_codebooks - 1):
            h = run_layer_v(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, prefill_args["next_frames"][:, 1 + r], l_sem, None, prefill_args["positions"], kv_e, prefill_var)

        golden_map = {g["step"]: g for g in golden["golden_steps"]}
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
                h = run_layer_v(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos, kv_e, decode_var)
                if k in golden_map:
                    g_sh.append(h)
            codes = [cb0]
            g_mtp, g_log = [], []
            for r in range(dec.num_codebooks - 1):
                h = run_layer_v(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos, kv_e, decode_var)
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
        return {
            "prefill_variant": prefill_var,
            "decode_variant": decode_var,
            "exact_tokens": f"{exact_toks}/{tot_toks}",
            "max_abs_shared_hs": max_sh,
            "max_abs_mtp_hs": max_mtp,
            "max_abs_mtp_logits": max_log,
        }

    parity_27step = {
        "A1_enable_gqa_both": verify_27step("A1_enable_gqa", "A1_enable_gqa"),
        "A2_expand_reshape_both": verify_27step("A2_expand_reshape", "A2_expand_reshape"),
        "A3_prefill_ref_decode_qfold": verify_27step("A0_ref", "A3_decode_q_head_fold_sdpa"),
        "A3_prefill_A1_decode_qfold": verify_27step("A1_enable_gqa", "A3_decode_q_head_fold_sdpa"),
        "A4_prefill_ref_decode_bmm_bf16": verify_27step("A0_ref", "A4_decode_bmm_bf16"),
        "A5_prefill_ref_decode_bmm_fp32": verify_27step("A0_ref", "A5_decode_bmm_fp32"),
    }

    report = {
        "layout_audit": layout_audit,
        "in_frame_measurement": {
            "frames": len(in_frame_total),
            "full_frame_ms": stats_summary(in_frame_total),
            "repeat_interleave_13calls_ms": stats_summary(in_frame_rep),
            "sdpa_13calls_ms": stats_summary(in_frame_sdpa),
            "post_reshape_13calls_ms": stats_summary(in_frame_res),
            "gqa_attn_total_13calls_ms": stats_summary([a + b + c for a, b, c in zip(in_frame_rep, in_frame_sdpa, in_frame_res)]),
            "repeat_interleave_share_pct_of_frame": float(np.mean(in_frame_rep) * 100.0 / np.mean(in_frame_total)),
            "gqa_attn_share_pct_of_frame": float((np.mean(in_frame_rep) + np.mean(in_frame_sdpa) + np.mean(in_frame_res)) * 100.0 / np.mean(in_frame_total)),
        },
        "isolated_prefill_S23": prefill_bench,
        "isolated_decode_S1_kv24": decode_kv24_bench,
        "isolated_decode_S1_kv48": decode_kv48_bench,
        "isolated_decode_S1_kv128": decode_kv128_bench,
        "standalone_27step_parity": parity_27step,
    }
    out_p = EXP11_DIR / "exp11_c3_investigation.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
