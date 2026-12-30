"""Experiment 11 — C1 Investigation Only: CPU AudioDecoder RMSNorm Semantics, Profile & Safe Candidates.

Read-only investigative probe under Candidate A runtime (`t=4, interop=1, cpus={0,1,2,3}`).
Inspects all 91 RMSNorm calls/frame, tensor shapes/strides (prefill S>1 and decode S=1),
ATen breakdown inside `rms_norm_zero_centered`, and exact BF16/FP32 numerical parity
of candidate C1 formulations on real AudioDecoder greedy trace inputs.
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

# Candidate A execution regime applied BEFORE any parallel op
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


def main() -> None:
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    # 1. Inspect exact call-site tensor metadata during prefill (S>1) and decode (S=1)
    norm_events_prefill = []
    norm_events_decode = []

    def inspect_tower_norm_calls(seq_len_label: str, layer_idx: int, prefix: str, emb_key: str,
                                 h_in: torch.Tensor, code_ids: torch.Tensor, label_is_sem: torch.Tensor,
                                 sh_in: torch.Tensor | None, pos: torch.Tensor, kv: dict, out_list: list) -> torch.Tensor:
        eps = dec.eps
        S = h_in.shape[0]
        tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(label_is_sem.unsqueeze(-1), F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w), 0.0)
        if sh_in is not None:
            emb = emb + sh_in.to(emb.dtype)

        def rec(tag: str, x: torch.Tensor, w: torch.Tensor):
            if layer_idx == 0:
                out_list.append({
                    "phase": seq_len_label,
                    "tag": tag,
                    "x_shape": list(x.shape),
                    "x_stride": list(x.stride()),
                    "x_contig": bool(x.is_contiguous()),
                    "x_dtype": str(x.dtype),
                    "w_shape": list(w.shape),
                    "w_dtype": str(w.dtype),
                })
            return rms_norm_zero_centered(x, w, eps)

        enorm_out = rec("enorm", emb, dec._get_dense_cpu(f"{prefix}.enorm.weight"))
        hnorm_out = rec("hnorm", h_in, dec._get_dense_cpu(f"{prefix}.hnorm.weight"))
        mixed = F.linear(torch.cat([enorm_out, hnorm_out], dim=-1), dec._get_dense_cpu(f"{prefix}.eh_proj.weight"))
        normed_in = rec("attention_norm", mixed, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"))
        n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
        q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [n_head * hd, n_head * hd, n_kv * hd, n_kv * hd], dim=-1
        )
        q = rec("q_norm", q.view(S, n_head, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"))
        k = rec("k_norm", k.view(S, n_kv, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"))
        v = v.view(S, n_kv, hd)
        cos, sin = dec._tower_rope(pos)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)
        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in kv:
            pk, pv = kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        kv[layer_idx] = (k_b, v_b)
        attended = F.scaled_dot_product_attention(q_b, k_b.repeat_interleave(n_head // n_kv, dim=1), v_b.repeat_interleave(n_head // n_kv, dim=1), is_causal=(S > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd)
        attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
        res1 = mixed + attn_out
        ffn_in = rec("ffn_norm", res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"))
        w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        return rec("final_layernorm", res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"))

    # Collect prefill S>1 and decode S=1 sample inputs for all 7 roles
    kv_tmp = {}
    h_p = prefill_args["hidden_states"]
    sh_p = dec._shared_input(prefill_args["input_frames"])
    l_sem_p = dec._is_semantic(prefill_args["next_frames"][:, 0])
    inspect_tower_norm_calls("prefill_S", 0, "audio_decoder_mtp_shared.layers.0", "semantic_embedding.weight",
                             h_p, prefill_args["next_frames"][:, 1], l_sem_p, sh_p, prefill_args["positions"], kv_tmp, norm_events_prefill)

    kv_d = {}
    dec.prefill_tower(prefill_args["hidden_states"], prefill_args["positions"], prefill_args["input_frames"], prefill_args["next_frames"], kv_d)
    st1 = steps[1]
    mt1 = st1["expected_out_frame"][:, 0]
    sh1 = dec._shared_input(st1["input_frame"])
    cb0_1 = (mt1 - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
    l_sem_1 = dec._is_semantic(mt1)
    inspect_tower_norm_calls("decode_S1", 0, "audio_decoder_mtp_shared.layers.0", "semantic_embedding.weight",
                             st1["hidden_state"], cb0_1, l_sem_1, sh1, torch.tensor([st1["pos_int"]]), kv_d, norm_events_decode)

    # 2. Check weight precision loss of (1.0 + w.float()) -> bf16 across all 91 RMSNorm weights
    norm_keys = [k for k in dec.ram_dense if "norm" in k]
    max_w_bf16_err = 0.0
    for k in norm_keys:
        w = dec.ram_dense[k]
        w_f32 = 1.0 + w.float()
        w_bf16 = w_f32.to(torch.bfloat16)
        err = float((w_f32 - w_bf16.float()).abs().max().item())
        max_w_bf16_err = max(max_w_bf16_err, err)

    # 3. Profile exact baseline rms_norm_zero_centered vs candidate formulations on 91 real-shape tensors/frame
    # Build realistic 91-call batch mimicking 1 frame (65x [1, 2048], 13x [1, 16, 256], 13x [1, 2, 256])
    sample_specs = []
    for k in sorted(norm_keys):
        w = dec.ram_dense[k]
        if k.endswith("q_norm.weight"):
            x = torch.randn(1, 9216, dtype=torch.bfloat16).split([4096, 4096, 512, 512], dim=-1)[0].view(1, 16, 256)
        elif k.endswith("k_norm.weight"):
            x = torch.randn(1, 9216, dtype=torch.bfloat16).split([4096, 4096, 512, 512], dim=-1)[2].view(1, 2, 256)
        else:
            x = torch.randn(1, 2048, dtype=torch.bfloat16)
        sample_specs.append((k, x, w, 1.0 + w.float(), (1.0 + w.float()).to(torch.bfloat16)))

    eps = dec.eps

    def fn_ref():
        for _, x, w, _, _ in sample_specs:
            rms_norm_zero_centered(x, w, eps)

    def fn_prew_fp32_alloc_reduced():
        # Zero-change math: single x.float() + precomputed (1.0 + w.float()) + in-place rsqrt/mul
        for _, x, _, wf32, _ in sample_specs:
            xf = x.float()
            inv = xf.pow(2).mean(-1, keepdim=True)
            inv.add_(eps).rsqrt_()
            xf.mul_(inv).mul_(wf32)
            _ = xf.to(torch.bfloat16)

    def fn_prew_fp32_out_only():
        # Identical AST order to ref, just xf = x.float() and precomputed wf32
        for _, x, _, wf32, _ in sample_specs:
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            out.mul_(wf32)
            _ = out.to(torch.bfloat16)

    def fn_f_rmsnorm_fp32_in():
        for _, x, _, wf32, _ in sample_specs:
            _ = F.rms_norm(x.float(), (x.shape[-1],), wf32, eps).to(torch.bfloat16)

    def fn_f_rmsnorm_noweight_then_mul():
        for _, x, _, wf32, _ in sample_specs:
            _ = (F.rms_norm(x, (x.shape[-1],), None, eps).float() * wf32).to(torch.bfloat16)

    def fn_f_rmsnorm_bf16():
        for _, x, _, _, wbf16 in sample_specs:
            _ = F.rms_norm(x, (x.shape[-1],), wbf16, eps)

    # Check numerical diffs of single-call outputs vs ref across 20 random draws + S>1 q/k view
    single_diffs = {}
    for name, fn_one in [
        ("prew_fp32_out_only", lambda x, w, wf32, wbf: ((xf := x.float()) * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).mul_(wf32).to(torch.bfloat16)),
        ("prew_fp32_inplace", lambda x, w, wf32, wbf: (xf := x.float()).mul_(xf.pow(2).mean(-1, keepdim=True).add_(eps).rsqrt_()).mul_(wf32).to(torch.bfloat16)),
        ("f_rmsnorm_fp32_in", lambda x, w, wf32, wbf: F.rms_norm(x.float(), (x.shape[-1],), wf32, eps).to(torch.bfloat16)),
        ("f_rmsnorm_noweight_then_mul", lambda x, w, wf32, wbf: (F.rms_norm(x, (x.shape[-1],), None, eps).float() * wf32).to(torch.bfloat16)),
        ("f_rmsnorm_bf16", lambda x, w, wf32, wbf: F.rms_norm(x, (x.shape[-1],), wbf, eps)),
    ]:
        max_abs = 0.0
        bit_exact = True
        for _, x, w, wf32, wbf in sample_specs:
            y_ref = rms_norm_zero_centered(x, w, eps)
            y_cur = fn_one(x, w, wf32, wbf)
            d = float((y_ref.float() - y_cur.float()).abs().max().item())
            max_abs = max(max_abs, d)
            if not torch.equal(y_ref, y_cur):
                bit_exact = False
        single_diffs[name] = {"max_abs_diff": max_abs, "bit_exact_single_call": bit_exact}

    # Measure microbenchmark latency + torch.profiler allocations of ONLY the 91 RMSNorm calls per frame
    timings = {}
    for name, fn in [
        ("ref_baseline", fn_ref),
        ("prew_fp32_out_only", fn_prew_fp32_out_only),
        ("prew_fp32_inplace", fn_prew_fp32_alloc_reduced),
        ("f_rmsnorm_fp32_in", fn_f_rmsnorm_fp32_in),
        ("f_rmsnorm_noweight_then_mul", fn_f_rmsnorm_noweight_then_mul),
        ("f_rmsnorm_bf16", fn_f_rmsnorm_bf16),
    ]:
        for _ in range(30):
            fn()
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(20):
                fn()
        kavgs = prof.key_averages()
        total_calls = sum(e.count for e in kavgs) / 20.0
        alloc_kib = sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (20.0 * 1024.0)
        timings[name] = {
            "mean_ms": float(np.mean(ts)),
            "median_ms": float(np.median(ts)),
            "p95_ms": float(np.percentile(ts, 95)),
            "min_ms": float(np.min(ts)),
            "aten_calls_per_91norms": float(total_calls),
            "alloc_kib_per_91norms": float(alloc_kib),
        }

    # 4. End-to-end 27-step standalone AudioDecoder parity check for each formulation (without mutating baseline files)
    def eval_e2e_parity(fn_norm):
        kv_e = {}
        # Use same prefill_tower as ref or patched norm
        def run_layer_custom(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv):
            S = hidden_states.shape[0]
            tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
            emb = torch.where(label_is_semantic.unsqueeze(-1), F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w), 0.0)
            if shared_input is not None:
                emb = emb + shared_input.to(emb.dtype)
            mixed = F.linear(
                torch.cat([
                    fn_norm(emb, f"{prefix}.enorm.weight"),
                    fn_norm(hidden_states, f"{prefix}.hnorm.weight"),
                ], dim=-1),
                dec._get_dense_cpu(f"{prefix}.eh_proj.weight"),
            )
            normed_in = fn_norm(mixed, f"{prefix}.transformer_layer.attention_norm.weight")
            n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
            q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
                [n_head * hd, n_head * hd, n_kv * hd, n_kv * hd], dim=-1
            )
            q = fn_norm(q.view(S, n_head, hd), f"{prefix}.transformer_layer.attention.q_norm.weight")
            k = fn_norm(k.view(S, n_kv, hd), f"{prefix}.transformer_layer.attention.k_norm.weight")
            v = v.view(S, n_kv, hd)
            cos, sin = dec._tower_rope(positions)
            q, k = apply_partial_rope_interleaved(q, k, cos, sin)
            q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if layer_idx in tower_kv:
                pk, pv = tower_kv[layer_idx]
                k_b = torch.cat([pk, k_b], dim=2)
                v_b = torch.cat([pv, v_b], dim=2)
            tower_kv[layer_idx] = (k_b, v_b)
            attended = F.scaled_dot_product_attention(q_b, k_b.repeat_interleave(n_head // n_kv, dim=1), v_b.repeat_interleave(n_head // n_kv, dim=1), is_causal=(S > 1))
            attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd)
            attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
            res1 = mixed + attn_out
            ffn_in = fn_norm(res1, f"{prefix}.transformer_layer.ffn_norm.weight")
            w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
            w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
            w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
            res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
            return fn_norm(res2, f"{prefix}.final_layernorm.weight")

        # Run prefill with custom norm
        h = prefill_args["hidden_states"]
        sh_in = dec._shared_input(prefill_args["input_frames"])
        l_sem = dec._is_semantic(prefill_args["next_frames"][:, 0])
        for i in range(dec.n_shared):
            h = run_layer_custom(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                                 h, prefill_args["next_frames"][:, 1], l_sem, sh_in if i == 0 else None, prefill_args["positions"], kv_e)
        for r in range(dec.num_codebooks - 1):
            h = run_layer_custom(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                                 h, prefill_args["next_frames"][:, 1 + r], l_sem, None, prefill_args["positions"], kv_e)

        # Decode 27 steps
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
            g_cur_sh = []
            for i in range(dec.n_shared):
                h = run_layer_custom(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0, ls, sh if i == 0 else None, pos, kv_e)
                if k in golden_map:
                    g_cur_sh.append(h)
            codes = [cb0]
            g_cur_mtp, g_cur_log = [], []
            for r in range(dec.num_codebooks - 1):
                h = run_layer_custom(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], ls, None, pos, kv_e)
                cbl = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                if k in golden_map:
                    g_cur_mtp.append(h)
                    g_cur_log.append(cbl)
                codes.append(torch.argmax(cbl.float(), dim=-1))
            out_f = torch.stack([mt, *codes], dim=-1)
            exact_toks += int((out_f == st["expected_out_frame"]).sum().item())
            tot_toks += int(out_f.numel())
            if k in golden_map:
                gr = golden_map[k]
                for a, b in zip(g_cur_sh, gr["shared_hs"]):
                    max_sh = max(max_sh, float((a.float() - b.float()).abs().max().item()))
                for a, b in zip(g_cur_mtp, gr["mtp_hs"]):
                    max_mtp = max(max_mtp, float((a.float() - b.float()).abs().max().item()))
                for a, b in zip(g_cur_log, gr["mtp_logits"]):
                    max_log = max(max_log, float((a.float() - b.float()).abs().max().item()))
        return {
            "exact_tokens": f"{exact_toks}/{tot_toks}",
            "max_abs_shared_hs": max_sh,
            "max_abs_mtp_hs": max_mtp,
            "max_abs_mtp_logits": max_log,
        }

    wf32_cache = {k: 1.0 + dec.ram_dense[k].float() for k in norm_keys}
    wbf16_cache = {k: (1.0 + dec.ram_dense[k].float()).to(torch.bfloat16) for k in norm_keys}

    parity_results = {
        "prew_fp32_out_only": eval_e2e_parity(lambda x, k: ((xf := x.float()) * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).mul_(wf32_cache[k]).to(torch.bfloat16)),
        "prew_fp32_inplace": eval_e2e_parity(lambda x, k: (xf := x.float()).mul_(xf.pow(2).mean(-1, keepdim=True).add_(eps).rsqrt_()).mul_(wf32_cache[k]).to(torch.bfloat16)),
        "f_rmsnorm_fp32_in": eval_e2e_parity(lambda x, k: F.rms_norm(x.float(), (x.shape[-1],), wf32_cache[k], eps).to(torch.bfloat16)),
        "f_rmsnorm_noweight_then_mul": eval_e2e_parity(lambda x, k: (F.rms_norm(x, (x.shape[-1],), None, eps).float() * wf32_cache[k]).to(torch.bfloat16)),
        "f_rmsnorm_bf16": eval_e2e_parity(lambda x, k: F.rms_norm(x, (x.shape[-1],), wbf16_cache[k], eps)),
    }

    report = {
        "prefill_norm_shapes_layer0": norm_events_prefill,
        "decode_norm_shapes_layer0": norm_events_decode,
        "norm_weight_count": len(norm_keys),
        "max_weight_1p_bf16_quant_error": max_w_bf16_err,
        "single_call_numerical_diffs": single_diffs,
        "91_norm_microbench": timings,
        "standalone_27step_parity": parity_results,
    }
    out_p = EXP11_DIR / "exp11_c1_investigation.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
