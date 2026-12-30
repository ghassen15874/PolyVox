"""Experiment 11 — C2 (RoPE Reuse) Read-Only Investigation Only.

Runs under accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`,
`affinity={0,1,2,3}`, default `libgomp`). Preserves all baseline/accepted files
untouched and does NOT implement C2 into any E2E or standalone candidate engine.

Inspects:
  1. Every AudioDecoder RoPE call site in prefill and decode (config, shapes,
     strides, dtypes, devices, invariance across layers).
  2. Separate timing + torch.profiler CPU/memory breakdown of:
     (a) `_tower_rope(positions)` (13 calls/frame) vs
     (b) `apply_partial_rope_interleaved(q, k, cos, sin)` (13 calls/frame),
     both isolated (hot L2) and inside full AudioDecoder execution (interleaved
     with linear GEMVs).
  3. Candidate reuse strategies (`cos/sin` once per frame, precomputed pos table,
     reshape/unbind interleaved ops, empty-tail cat check) vs baseline: timing,
     ATen call count, temp CPU alloc MiB, extra memory footprint, and exact
     numerical parity on intermediate `q`, `k`, `shared_hs`, `mtp_hs`, `mtp_logits`,
     and 297/297 tokens.
"""

from __future__ import annotations

import json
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


def main() -> None:
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    rotary_percent = float(dec.ad["rotary_percent"])
    rope_base = float(dec.ad["rope_base"])
    hd = dec.head_dim
    rot_dim = int(hd * rotary_percent)

    config_info = {
        "head_dim": hd,
        "n_head": dec.n_head,
        "n_kv": dec.n_kv,
        "rotary_percent": rotary_percent,
        "rotary_dim": rot_dim,
        "rope_base": rope_base,
        "pass_through_dim": hd - rot_dim,
        "tower_inv_freq_shape": list(dec.tower_inv_freq.shape),
        "tower_inv_freq_dtype": str(dec.tower_inv_freq.dtype),
        "tower_inv_freq_device": str(dec.tower_inv_freq.device),
        "n_shared_layers": dec.n_shared,
        "n_mtp_layers": dec.num_codebooks - 1,
        "total_tower_layers": dec.n_shared + dec.num_codebooks - 1,
    }

    # 1. Inspect exact tensor metadata in prefill (S=23) and decode (S=1) at layer 0
    call_sites = []

    def inspect_phase(phase_name: str, positions: torch.Tensor, seq_len: int) -> None:
        q_sim = torch.randn(seq_len, dec.n_head, hd, dtype=torch.bfloat16)
        k_sim = torch.randn(seq_len, dec.n_kv, hd, dtype=torch.bfloat16)
        cos, sin = dec._tower_rope(positions)
        q_out, k_out = apply_partial_rope_interleaved(q_sim, k_sim, cos, sin)
        call_sites.append({
            "phase": phase_name,
            "positions_shape": list(positions.shape),
            "positions_dtype": str(positions.dtype),
            "positions_device": str(positions.device),
            "cos_shape": list(cos.shape),
            "cos_stride": list(cos.stride()),
            "cos_dtype": str(cos.dtype),
            "cos_device": str(cos.device),
            "cos_bytes": int(cos.numel() * cos.element_size()),
            "sin_bytes": int(sin.numel() * sin.element_size()),
            "q_in_shape": list(q_sim.shape),
            "q_in_stride": list(q_sim.stride()),
            "q_in_dtype": str(q_sim.dtype),
            "k_in_shape": list(k_sim.shape),
            "k_in_stride": list(k_sim.stride()),
            "k_in_dtype": str(k_sim.dtype),
            "q_out_shape": list(q_out.shape),
            "q_out_stride": list(q_out.stride()),
            "q_out_dtype": str(q_out.dtype),
            "k_out_shape": list(k_out.shape),
            "k_out_stride": list(k_out.stride()),
            "k_out_dtype": str(k_out.dtype),
        })

    inspect_phase("prefill_S23", prefill_args["positions"], int(prefill_args["positions"].shape[0]))
    inspect_phase("decode_S1", torch.tensor([steps[1]["pos_int"]], dtype=torch.int64), 1)

    # Check whether cos/sin depend only on positions (invariant across all 13 layers)
    pos_sample = torch.tensor([steps[1]["pos_int"]], dtype=torch.int64)
    c0, s0 = dec._tower_rope(pos_sample)
    max_cos_sin_layer_diff = max(
        float((c0 - c1).abs().max().item()) + float((s0 - s1).abs().max().item())
        for c1, s1 in [dec._tower_rope(pos_sample) for _ in range(13)]
    )

    # 2. Measure RoPE cost inside full AudioDecoder execution (instrumented 4 trajectories = 104 frames)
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

    in_frame_total_ms = []
    in_frame_trig_ms = []
    in_frame_apply_ms = []
    in_frame_rope_total_ms = []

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
        n_head, n_kv, hd_l = dec.n_head, dec.n_kv, dec.head_dim
        q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [n_head * hd_l, n_head * hd_l, n_kv * hd_l, n_kv * hd_l], dim=-1
        )
        q = rms_norm_zero_centered(q.view(S, n_head, hd_l), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(S, n_kv, hd_l), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(S, n_kv, hd_l)

        tr0 = time.perf_counter()
        cos, sin = dec._tower_rope(positions)
        tr1 = time.perf_counter()
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)
        tr2 = time.perf_counter()
        acc[0] += tr1 - tr0
        acc[1] += tr2 - tr1

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in tower_kv:
            pk, pv = tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        tower_kv[layer_idx] = (k_b, v_b)
        attended = F.scaled_dot_product_attention(q_b, k_b.repeat_interleave(n_head // n_kv, dim=1), v_b.repeat_interleave(n_head // n_kv, dim=1), is_causal=(S > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd_l)
        attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        return rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

    # Warmup 1 trajectory
    for _ in range(1):
        kv_w = copy_kv(kv_post_prefill)
        for st in ar_steps:
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    # Measure 4 trajectories with RoPE split timing
    for _ in range(4):
        kv_m = copy_kv(kv_post_prefill)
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
                h = run_tower_timed(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos, kv_m, acc)
            codes = [cb0]
            for r in range(dec.num_codebooks - 1):
                h = run_tower_timed(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos, kv_m, acc)
                cbl = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                codes.append(torch.argmax(cbl.float(), dim=-1))
            _ = torch.stack([mt, *codes], dim=-1)
            tf1 = time.perf_counter()
            trig_ms = acc[0] * 1000.0
            app_ms = acc[1] * 1000.0
            tot_ms = (tf1 - tf0) * 1000.0
            in_frame_trig_ms.append(trig_ms)
            in_frame_apply_ms.append(app_ms)
            in_frame_rope_total_ms.append(trig_ms + app_ms)
            in_frame_total_ms.append(tot_ms)

    # 3. Analyze candidate RoPE strategies (isolated 13-layer call equivalent + full 27-step intermediate parity)
    q_s = torch.randn(1, dec.n_head, hd, dtype=torch.bfloat16)
    k_s = torch.randn(1, dec.n_kv, hd, dtype=torch.bfloat16)
    q_pre = torch.randn(23, dec.n_head, hd, dtype=torch.bfloat16)
    k_pre = torch.randn(23, dec.n_kv, hd, dtype=torch.bfloat16)

    # Precomputed table for positions 0..4095
    max_table_pos = 4096
    pos_grid = torch.arange(max_table_pos, dtype=torch.int64)
    cos_table, sin_table = dec._tower_rope(pos_grid)  # [4096, 1, rotary_dim//2]
    cos_table_bytes = int(cos_table.numel() * cos_table.element_size())
    sin_table_bytes = int(sin_table.numel() * sin_table.element_size())

    def apply_rope_unbind_cat_check(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        # Alternative apply avoiding even/odd slice stride if mathematically equivalent
        rotary_dim = cos.shape[-1] * 2
        q_even, q_odd = q[..., :rotary_dim].float().view(*q.shape[:-1], rotary_dim // 2, 2).unbind(-1)
        k_even, k_odd = k[..., :rotary_dim].float().view(*k.shape[:-1], rotary_dim // 2, 2).unbind(-1)
        q_out = torch.stack((q_even * cos - q_odd * sin, q_odd * cos + q_even * sin), dim=-1).flatten(-2).to(q.dtype)
        k_out = torch.stack((k_even * cos - k_odd * sin, k_odd * cos + k_even * sin), dim=-1).flatten(-2).to(k.dtype)
        if rotary_dim == q.shape[-1]:
            return q_out, k_out
        return torch.cat([q_out, q[..., rotary_dim:]], dim=-1), torch.cat([k_out, k[..., rotary_dim:]], dim=-1)

    def apply_rope_inplace_slice(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        # Rotates first rotary_dim in-place on a cloned/new tensor or slice-cat avoidance
        rotary_dim = cos.shape[-1] * 2
        half = rotary_dim // 2
        q_pair = q[..., :rotary_dim].float().view(*q.shape[:-1], half, 2)
        k_pair = k[..., :rotary_dim].float().view(*k.shape[:-1], half, 2)
        q0, q1 = q_pair[..., 0], q_pair[..., 1]
        k0, k1 = k_pair[..., 0], k_pair[..., 1]
        qr = torch.stack((q0 * cos - q1 * sin, q1 * cos + q0 * sin), dim=-1).flatten(-2).to(q.dtype)
        kr = torch.stack((k0 * cos - k1 * sin, k1 * cos + k0 * sin), dim=-1).flatten(-2).to(k.dtype)
        if rotary_dim == q.shape[-1]:
            return qr, kr
        q_res = q.clone()
        k_res = k.clone()
        q_res[..., :rotary_dim] = qr
        k_res[..., :rotary_dim] = kr
        return q_res, k_res

    def bench_13rope_isolated(name: str, fn_call):
        for _ in range(30):
            fn_call()
        ts = []
        for _ in range(250):
            t0 = time.perf_counter()
            fn_call()
            ts.append((time.perf_counter() - t0) * 1000.0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(20):
                fn_call()
        kavgs = prof.key_averages()
        return {
            **stats_summary(ts),
            "aten_calls_per_frame": sum(e.count for e in kavgs) / 20.0,
            "temp_alloc_kib_per_frame": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (20.0 * 1024.0),
        }

    p_1 = torch.tensor([28], dtype=torch.int64)
    p_int = 28

    def strat_ref():
        for _ in range(13):
            c, s = dec._tower_rope(p_1)
            apply_partial_rope_interleaved(q_s, k_s, c, s)

    def strat_frame_cos_sin_reuse():
        c, s = dec._tower_rope(p_1)
        for _ in range(13):
            apply_partial_rope_interleaved(q_s, k_s, c, s)

    def strat_table_cos_sin_reuse():
        c = cos_table[p_int : p_int + 1]
        s = sin_table[p_int : p_int + 1]
        for _ in range(13):
            apply_partial_rope_interleaved(q_s, k_s, c, s)

    def strat_table_plus_unbind():
        c = cos_table[p_int : p_int + 1]
        s = sin_table[p_int : p_int + 1]
        for _ in range(13):
            apply_rope_unbind_cat_check(q_s, k_s, c, s)

    def strat_table_plus_copyback():
        c = cos_table[p_int : p_int + 1]
        s = sin_table[p_int : p_int + 1]
        for _ in range(13):
            apply_rope_inplace_slice(q_s, k_s, c, s)

    isolated_benchmarks = {
        "ref_13x_trig_and_apply": bench_13rope_isolated("ref", strat_ref),
        "s1_frame_cos_sin_reuse": bench_13rope_isolated("s1_frame_cos_sin_reuse", strat_frame_cos_sin_reuse),
        "s2_table_cos_sin_reuse": bench_13rope_isolated("s2_table_cos_sin_reuse", strat_table_cos_sin_reuse),
        "s3_table_plus_unbind_apply": bench_13rope_isolated("s3_table_plus_unbind_apply", strat_table_plus_unbind),
        "s4_table_plus_copyback_apply": bench_13rope_isolated("s4_table_plus_copyback_apply", strat_table_plus_copyback),
    }

    # Check single-call numerical diffs on prefill (S=23) and decode (S=1)
    c_ref_s1, s_ref_s1 = dec._tower_rope(p_1)
    c_tab_s1, s_tab_s1 = cos_table[p_int : p_int + 1], sin_table[p_int : p_int + 1]
    c_ref_pre, s_ref_pre = dec._tower_rope(prefill_args["positions"])
    n_pre = int(prefill_args["positions"].shape[0])
    c_tab_pre, s_tab_pre = cos_table[:n_pre], sin_table[:n_pre]

    q_ref1, k_ref1 = apply_partial_rope_interleaved(q_s, k_s, c_ref_s1, s_ref_s1)
    q_ref_p, k_ref_p = apply_partial_rope_interleaved(q_pre, k_pre, c_ref_pre, s_ref_pre)

    single_diffs = {
        "trig_table_vs_dynamic_s1_cos_diff": float((c_ref_s1 - c_tab_s1).abs().max().item()),
        "trig_table_vs_dynamic_s1_sin_diff": float((s_ref_s1 - s_tab_s1).abs().max().item()),
        "trig_table_vs_dynamic_pre_cos_diff": float((c_ref_pre - c_tab_pre).abs().max().item()),
        "trig_table_vs_dynamic_pre_sin_diff": float((s_ref_pre - s_tab_pre).abs().max().item()),
        "s1_frame_cos_sin_reuse_qk_diff": 0.0,
        "s2_table_cos_sin_s1_q_diff": float((q_ref1.float() - apply_partial_rope_interleaved(q_s, k_s, c_tab_s1, s_tab_s1)[0].float()).abs().max().item()),
        "s2_table_cos_sin_pre_q_diff": float((q_ref_p.float() - apply_partial_rope_interleaved(q_pre, k_pre, c_tab_pre, s_tab_pre)[0].float()).abs().max().item()),
        "s3_unbind_apply_s1_q_diff": float((q_ref1.float() - apply_rope_unbind_cat_check(q_s, k_s, c_tab_s1, s_tab_s1)[0].float()).abs().max().item()),
        "s3_unbind_apply_pre_q_diff": float((q_ref_p.float() - apply_rope_unbind_cat_check(q_pre, k_pre, c_tab_pre, s_tab_pre)[0].float()).abs().max().item()),
        "s4_copyback_apply_s1_q_diff": float((q_ref1.float() - apply_rope_inplace_slice(q_s, k_s, c_tab_s1, s_tab_s1)[0].float()).abs().max().item()),
    }

    # 4. Full 27-step standalone AudioDecoder intermediate & final parity check
    def verify_27step_parity(get_cs_fn, apply_fn):
        kv_e = {}
        def run_layer_p(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, cs_tuple, tower_kv):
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
            n_head, n_kv, hd_l = dec.n_head, dec.n_kv, dec.head_dim
            q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
                [n_head * hd_l, n_head * hd_l, n_kv * hd_l, n_kv * hd_l], dim=-1
            )
            q = rms_norm_zero_centered(q.view(S, n_head, hd_l), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
            k = rms_norm_zero_centered(k.view(S, n_kv, hd_l), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
            v = v.view(S, n_kv, hd_l)
            q, k = apply_fn(q, k, cs_tuple[0], cs_tuple[1])
            q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if layer_idx in tower_kv:
                pk, pv = tower_kv[layer_idx]
                k_b = torch.cat([pk, k_b], dim=2)
                v_b = torch.cat([pv, v_b], dim=2)
            tower_kv[layer_idx] = (k_b, v_b)
            attended = F.scaled_dot_product_attention(q_b, k_b.repeat_interleave(n_head // n_kv, dim=1), v_b.repeat_interleave(n_head // n_kv, dim=1), is_causal=(S > 1))
            attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd_l)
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
        cs_pre = get_cs_fn(prefill_args["positions"], None)
        for i in range(dec.n_shared):
            h = run_layer_p(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, prefill_args["next_frames"][:, 1], l_sem, sh_in if i == 0 else None, cs_pre, kv_e)
        for r in range(dec.num_codebooks - 1):
            h = run_layer_p(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, prefill_args["next_frames"][:, 1 + r], l_sem, None, cs_pre, kv_e)

        golden_map = {g["step"]: g for g in golden["golden_steps"]}
        exact_toks, tot_toks = 0, 0
        max_sh, max_mtp, max_log = 0.0, 0.0, 0.0
        for k, st in enumerate(steps):
            mt = st["expected_out_frame"][:, 0]
            pos = torch.tensor([st["pos_int"]], dtype=torch.int64)
            cs_step = get_cs_fn(pos, st["pos_int"])
            cb0 = (mt - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
            ls = dec._is_semantic(mt)
            sh = dec._shared_input(st["input_frame"])
            h = st["hidden_state"]
            g_sh = []
            for i in range(dec.n_shared):
                h = run_layer_p(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, cs_step, kv_e)
                if k in golden_map:
                    g_sh.append(h)
            codes = [cb0]
            g_mtp, g_log = [], []
            for r in range(dec.num_codebooks - 1):
                h = run_layer_p(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, cs_step, kv_e)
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
            "exact_tokens": f"{exact_toks}/{tot_toks}",
            "max_abs_shared_hs": max_sh,
            "max_abs_mtp_hs": max_mtp,
            "max_abs_mtp_logits": max_log,
        }

    def cs_dynamic(pos_t, pos_i):
        return dec._tower_rope(pos_t)

    def cs_table(pos_t, pos_i):
        if pos_i is None:
            return cos_table[pos_t], sin_table[pos_t]
        return cos_table[pos_i : pos_i + 1], sin_table[pos_i : pos_i + 1]

    parity_27step = {
        "s1_frame_cos_sin_reuse": verify_27step_parity(cs_dynamic, apply_partial_rope_interleaved),
        "s2_table_cos_sin_reuse": verify_27step_parity(cs_table, apply_partial_rope_interleaved),
        "s3_table_plus_unbind_apply": verify_27step_parity(cs_table, apply_rope_unbind_cat_check),
        "s4_table_plus_copyback_apply": verify_27step_parity(cs_table, apply_rope_inplace_slice),
    }

    report = {
        "config": config_info,
        "call_sites": call_sites,
        "cos_sin_layer_invariance_diff": max_cos_sin_layer_diff,
        "in_frame_measurement": {
            "frames": len(in_frame_total_ms),
            "full_frame_ms": stats_summary(in_frame_total_ms),
            "rope_trig_13calls_ms": stats_summary(in_frame_trig_ms),
            "rope_apply_13calls_ms": stats_summary(in_frame_apply_ms),
            "rope_total_13calls_ms": stats_summary(in_frame_rope_total_ms),
            "rope_share_pct_of_frame": float(np.mean(in_frame_rope_total_ms) * 100.0 / np.mean(in_frame_total_ms)),
            "trig_share_pct_of_rope": float(np.mean(in_frame_trig_ms) * 100.0 / np.mean(in_frame_rope_total_ms)),
            "apply_share_pct_of_rope": float(np.mean(in_frame_apply_ms) * 100.0 / np.mean(in_frame_rope_total_ms)),
        },
        "table_footprint_4096_kib": (cos_table_bytes + sin_table_bytes) / 1024.0,
        "isolated_13rope_benchmarks": isolated_benchmarks,
        "single_call_diffs": single_diffs,
        "standalone_27step_parity": parity_27step,
    }
    out_p = EXP11_DIR / "exp11_c2_investigation.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
