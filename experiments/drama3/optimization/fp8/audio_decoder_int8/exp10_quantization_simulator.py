"""Experiment 10: Read-Only CPU AudioDecoder Weight-Only INT8 Simulator & Benchmark.

Strictly isolated investigation under `experiments/optimization/audio_decoder_int8/`.
Does NOT modify `src/inference.py`, `src/dac_codec.py`, `vram_expert_cache_engine.py`,
`exp6_sync_free_engines.py`, `experiment9_dac_loader.py`, or original checkpoints.

Evaluates:
  1. Per-tensor & per-layer quantization error across all 87 quantizable BF16
     linear weights (1,964.0 MiB): per-channel vs per-tensor symmetric INT8.
  2. Teacher-forced AudioDecoder numerical validation on real Candidate C
     hidden states ("Hello world!", 29 frames): layer-by-layer error propagation,
     MTP head logit diffs, cosine similarity, greedy codebook parity (all 87
     quantized vs 78-layer INT8 + BF16 heads sensitivity check).
  3. Isolated CPU AudioDecoder performance across 4 modes:
       A: Original BF16 reference (`F.linear`)
       B: Per-channel INT8 (`torch._weight_int8pack_mm`)
       C: Per-tensor INT8 (`torch._weight_int8pack_mm`)
       D: INT8 storage + runtime BF16 dequant (`F.linear`)
  4. Fresh-subprocess End-to-End Candidate C + Exp9 DAC benchmarks (`greedy` &
     `seed=42` sampling): real RSS (-981 MiB), Cached, NVMe reads, AudioDecoder
     wall latency, E2E total time, EOS, token parity, and 44.1 kHz WAV validity.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.inference import (
    CODEBOOK_TOP_K,
    Drama3State,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_interleaved,
    rms_norm_zero_centered,
    sample_top_k_top_p,
)
from experiments.optimization.async_io.direct_pread_async_engine import DirectSafetensorsReader
from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

MODEL_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
DATA_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
EXP10_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_int8")
CODEC_PATH = MODEL_DIR / "codec.pth"


def qstats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def read_nvme_sectors(dev: str = "nvme0n1") -> int:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[2] == dev:
            return int(parts[5])
    return 0


def read_cpu_total() -> tuple[int, int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            iowait = vals[4] if len(vals) > 4 else 0
            return sum(vals), sum(vals) - idle, iowait
    return 1, 0, 0


def is_quantizable_ad_linear(name: str) -> bool:
    if not name.startswith("audio_decoder"):
        return False
    if "embedding" in name or "norm" in name:
        return False
    return name.endswith(".weight")


def quantize_weight_int8(w_bf16: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 weight quantization (`per_channel` or `per_tensor`), returning (w_i8[M,K], scales_bf16[M])."""
    wf = w_bf16.float()
    M = wf.shape[0]
    if scheme == "per_channel":
        s_f32 = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        w_i8 = torch.clamp(torch.round(wf / s_f32[:, None]), -127, 127).to(torch.int8).contiguous()
        s_bf16 = s_f32.to(torch.bfloat16).contiguous()
        return w_i8, s_bf16
    elif scheme == "per_tensor":
        s_val = max(float(wf.abs().max().item()) / 127.0, 1e-8)
        w_i8 = torch.clamp(torch.round(wf / s_val), -127, 127).to(torch.int8).contiguous()
        s_bf16 = torch.full((M,), s_val, dtype=torch.bfloat16).contiguous()
        return w_i8, s_bf16
    else:
        raise ValueError(scheme)


def dequantize_int8_to_bf16(w_i8: torch.Tensor, s_bf16: torch.Tensor) -> torch.Tensor:
    return (w_i8.to(torch.bfloat16) * s_bf16[:, None]).contiguous()


def load_all_ad_bf16_weights() -> dict[str, torch.Tensor]:
    r = DirectSafetensorsReader(MODEL_DIR)
    out = {}
    for k in sorted(r.tensor_locs.keys()):
        if k.startswith("audio_decoder"):
            out[k] = r.read_tensor_cpu(k)
    r.close()
    return out


# ---------------------------------------------------------------------------
# PART 1: Weight-Only INT8 Quantization Error Audit (All 87 Linear Tensors)
# ---------------------------------------------------------------------------

def run_weight_error_audit(ad_weights: dict[str, torch.Tensor]) -> dict:
    per_tensor_rows = []
    by_suffix: dict[str, dict[str, list[float]]] = {}
    tot_bf16_bytes = 0
    tot_i8_bytes = 0
    tot_scale_bytes = 0

    for k, w in sorted(ad_weights.items()):
        if not is_quantizable_ad_linear(k):
            continue
        tot_bf16_bytes += w.numel() * w.element_size()
        sfx = "head" if k.startswith("audio_decoder_mtp.heads.") else ".".join(k.split(".")[3:])

        row = {"name": k, "shape": list(w.shape), "bf16_mib": (w.numel() * 2) / (1024 ** 2)}
        for scheme in ("per_channel", "per_tensor"):
            w_i8, s_bf = quantize_weight_int8(w, scheme)
            w_rec = dequantize_int8_to_bf16(w_i8, s_bf)
            diff = (w.float() - w_rec.float()).abs()
            ref_norm = float(w.float().norm().item())
            rel_l2 = float(diff.norm().item() / max(ref_norm, 1e-12))
            cos = float(F.cosine_similarity(w.float().flatten(), w_rec.float().flatten(), dim=0).item())
            row[scheme] = {
                "max_abs": float(diff.max().item()),
                "mean_abs": float(diff.mean().item()),
                "rel_l2": rel_l2,
                "cos_sim": cos,
            }
            grp = by_suffix.setdefault(f"{sfx}__{scheme}", {"max_abs": [], "mean_abs": [], "rel_l2": [], "cos_sim": []})
            grp["max_abs"].append(row[scheme]["max_abs"])
            grp["mean_abs"].append(row[scheme]["mean_abs"])
            grp["rel_l2"].append(row[scheme]["rel_l2"])
            grp["cos_sim"].append(row[scheme]["cos_sim"])
            if scheme == "per_channel":
                tot_i8_bytes += w_i8.numel() * w_i8.element_size()
                tot_scale_bytes += s_bf.numel() * s_bf.element_size()
        per_tensor_rows.append(row)

    summary_by_op = {
        k: {m: float(np.mean(vs)) for m, vs in stats.items()}
        for k, stats in sorted(by_suffix.items())
    }
    non_quant_bytes = sum(
        t.numel() * t.element_size() for k, t in ad_weights.items() if not is_quantizable_ad_linear(k)
    )
    return {
        "quantizable_tensors": len(per_tensor_rows),
        "bf16_linear_mib": tot_bf16_bytes / (1024 ** 2),
        "int8_linear_mib": tot_i8_bytes / (1024 ** 2),
        "per_channel_scale_mib": tot_scale_bytes / (1024 ** 2),
        "non_quantizable_mib": non_quant_bytes / (1024 ** 2),
        "total_ad_bf16_mib": (tot_bf16_bytes + non_quant_bytes) / (1024 ** 2),
        "total_ad_int8_mib": (tot_i8_bytes + tot_scale_bytes + non_quant_bytes) / (1024 ** 2),
        "summary_by_operator_and_scheme": summary_by_op,
        "worst_tensors_per_tensor_rel_l2": sorted(per_tensor_rows, key=lambda r: r["per_tensor"]["rel_l2"], reverse=True)[:10],
        "worst_tensors_per_channel_rel_l2": sorted(per_tensor_rows, key=lambda r: r["per_channel"]["rel_l2"], reverse=True)[:10],
    }


# ---------------------------------------------------------------------------
# Quantized AudioDecoder Simulator Engine (Isolated, Never Mutates Reference)
# ---------------------------------------------------------------------------

class QuantizedAdEngineMixin:
    """Drop-in CPU AudioDecoder mode override supporting BF16 / INT8 variants without mutating ram_dense."""

    def setup_ad_quant_mode(self, ad_mode: str, drop_bf16_after_pack: bool = False) -> None:
        """
        ad_mode:
          - 'bf16_ref'
          - 'int8_per_channel'          (all 87 linears packed via _weight_int8pack_mm)
          - 'int8_per_tensor'           (all 87 linears packed via _weight_int8pack_mm)
          - 'int8_per_channel_dq_sim'   (all 87 stored INT8, runtime dequant -> F.linear)
          - 'int8_layers_bf16_heads'    (78 transformer linears INT8, 9 heads BF16)
        """
        self.ad_mode = ad_mode
        self.ad_int8_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.ad_stage_timings: dict[str, float] = {"shared_s": 0.0, "mtp_s": 0.0, "heads_s": 0.0}
        self.ad_weight_bytes_read = 0
        self.ad_layer_timings_s: list[float] = [0.0] * 13

        if ad_mode == "bf16_ref":
            return

        scheme = "per_tensor" if ad_mode == "int8_per_tensor" else "per_channel"
        skip_heads = (ad_mode == "int8_layers_bf16_heads")

        # Ensure all AudioDecoder weights are loaded cleanly first
        for k in list(self.reader.tensor_locs.keys()):
            if k.startswith("audio_decoder"):
                w = self._get_dense_cpu(k)
                if is_quantizable_ad_linear(k):
                    if skip_heads and k.startswith("audio_decoder_mtp.heads."):
                        continue
                    w_i8, s_bf = quantize_weight_int8(w, scheme)
                    self.ad_int8_weights[k] = (w_i8, s_bf)
                    if drop_bf16_after_pack and k in self.ram_dense:
                        del self.ram_dense[k]
        if drop_bf16_after_pack:
            self.ram_dense_used_bytes = sum(t.numel() * t.element_size() for t in self.ram_dense.values())
            gc.collect()

    def _ad_linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if name in self.ad_int8_weights:
            w_i8, s_bf = self.ad_int8_weights[name]
            self.ad_weight_bytes_read += w_i8.numel() + s_bf.numel() * 2
            if self.ad_mode == "int8_per_channel_dq_sim":
                w_bf = dequantize_int8_to_bf16(w_i8, s_bf)
                return F.linear(x, w_bf)
            return torch._weight_int8pack_mm(x, w_i8, s_bf)
        w = self._get_dense_cpu(name)
        self.ad_weight_bytes_read += w.numel() * w.element_size()
        return F.linear(x, w)

    @torch.no_grad()
    def _run_tower_layer(
        self,
        layer_idx: int,
        prefix: str,
        emb_key: str,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        state: Drama3State,
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        eps = float(self.ad["norm_eps"])
        n_head = int(self.ad["n_head"])
        n_kv = int(self.ad["n_local_heads"])
        hd = int(self.ad["head_dim"])
        q_w_dim = n_head * hd
        kv_w_dim = n_kv * hd
        seq_len = hidden_states.shape[0]

        tok_emb_w = self._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)

        mixed = self._ad_linear(
            torch.cat(
                [
                    rms_norm_zero_centered(emb, self._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, self._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
                ],
                dim=-1,
            ),
            f"{prefix}.eh_proj.weight",
        )
        normed_in = rms_norm_zero_centered(mixed, self._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        q, gate, k, v = self._ad_linear(normed_in, f"{prefix}.transformer_layer.attention.wqkv.weight").split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in state.tower_kv:
            pk, pv = state.tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        state.tower_kv[layer_idx] = (k_b, v_b)

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = self._ad_linear(attended * torch.sigmoid(gate), f"{prefix}.transformer_layer.attention.wo.weight")

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, self._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        ffn_out = self._ad_linear(
            F.silu(self._ad_linear(ffn_in, f"{prefix}.transformer_layer.feed_forward.w1.weight"))
            * self._ad_linear(ffn_in, f"{prefix}.transformer_layer.feed_forward.w3.weight"),
            f"{prefix}.transformer_layer.feed_forward.w2.weight",
        )
        out = rms_norm_zero_centered(res1 + ffn_out, self._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)
        if seq_len == 1 and layer_idx < len(self.ad_layer_timings_s):
            self.ad_layer_timings_s[layer_idx] += time.perf_counter() - t0
        return out

    @torch.no_grad()
    def decode_frame_quant_tracked(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        temperature: float,
        top_k: int,
        top_p: float,
        pos_int: int,
        capture_trace: bool = False,
    ) -> tuple[torch.Tensor, dict | None]:
        t_start = time.perf_counter()
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)

        h = hidden_state.cpu()
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu")
        cb0_d = cb0.cpu()
        main_d = main_tok.cpu()
        label_is_sem = self._is_semantic(main_d)
        sh_in = self._shared_input(input_frame)

        layer_outs: list[torch.Tensor] = []
        mtp_logits_list: list[torch.Tensor] = []

        ts0 = time.perf_counter()
        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, cb0_d, label_is_sem, sh_in if i == 0 else None, pos, state,
            )
            if capture_trace:
                layer_outs.append(h.detach().clone())
        ts1 = time.perf_counter()
        self.ad_stage_timings["shared_s"] += ts1 - ts0

        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        mtp_s = 0.0
        heads_s = 0.0
        for r in range(self.num_codebooks - 1):
            tm0 = time.perf_counter()
            h = self._run_tower_layer(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, codes[-1], label_is_sem, None, pos, state,
            )
            tm1 = time.perf_counter()
            if capture_trace:
                layer_outs.append(h.detach().clone())
            cb_logits = self._ad_linear(h, f"audio_decoder_mtp.heads.{r}.weight")
            if capture_trace:
                mtp_logits_list.append(cb_logits.detach().clone())
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
            tm2 = time.perf_counter()
            mtp_s += tm1 - tm0
            heads_s += tm2 - tm1
        self.ad_stage_timings["mtp_s"] += mtp_s
        self.ad_stage_timings["heads_s"] += heads_s

        res = torch.stack([main_d, *codes], dim=-1).to(self.device)
        self.audio_decoder_s += time.perf_counter() - t_start
        trace = {"layer_outs": layer_outs, "mtp_logits": mtp_logits_list} if capture_trace else None
        return res, trace


class Exp10AdEngine(QuantizedAdEngineMixin, CandidateCEngine):
    pass


# ---------------------------------------------------------------------------
# PART 2 & 3: Teacher-Forced Layer/Logit Accuracy + Standalone CPU Benchmarks
# ---------------------------------------------------------------------------

def run_teacher_forced_and_standalone_benchmarks() -> dict:
    """Captures real Candidate C Hello World frames, then compares A/B/C/D/E on identical inputs."""
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    eng = Exp10AdEngine(MODEL_DIR, audit_events=False)
    eng.setup_ad_quant_mode("bf16_ref", drop_bf16_after_pack=False)

    prompt_rows = eng.build_prompt_rows("Hello world!").to(eng.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(eng.config, eng.device)
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=eng.device)
    h_all = eng.forward_backbone_profiled(prompt_rows, pos_all, state)
    eng.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=eng.device)
    cur_frame, _ = eng.decode_frame_quant_tracked(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    del h_all

    # Capture 29 real (hidden_state, pos_int, input_frame, ras_window) inputs for AudioDecoder
    pos = n_prompt
    captured_inputs = []
    for fidx in range(80):
        if int(cur_frame[0, 0].item()) == eng.eos_token_id:
            break
        eng.vram_cache.maybe_decay_frame(fidx)
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        p_t = torch.tensor([pos], dtype=torch.int64, device=eng.device)
        h_t = eng.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        captured_inputs.append((h_t.detach().clone(), p_t.detach().clone(), cur_frame.detach().clone(), ras_window.detach().clone(), pos))
        cur_frame, _ = eng.decode_frame_quant_tracked(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        pos += 1
    torch.cuda.synchronize(eng.device)

    # Free AR backbone caches on GPU, keep CPU AudioDecoder & initial post-prefill tower KV snapshot
    # Re-create fresh prefill tower KV state cleanly for each replay
    prefill_state_template = Drama3State(eng.config, eng.device)
    h_pre = eng.forward_backbone_profiled(prompt_rows, pos_all, prefill_state_template)
    eng.prefill_tower(h_pre[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], prefill_state_template)
    del h_pre, state
    eng.vram_cache.release()
    eng.vram_dense.clear()
    torch.cuda.empty_cache()

    def clone_tower_state() -> Drama3State:
        st = Drama3State(eng.config, eng.device)
        st.tower_kv = {k: (v[0].clone(), v[1].clone()) for k, v in prefill_state_template.tower_kv.items()}
        return st

    # Snapshot original BF16 ram_dense checksums to verify non-mutation
    ref_weight_hashes = {k: float(v.float().sum().item()) for k, v in eng.ram_dense.items() if k.startswith("audio_decoder")}

    modes = [
        "bf16_ref",
        "int8_per_channel",
        "int8_per_tensor",
        "int8_per_channel_dq_sim",
        "int8_layers_bf16_heads",
    ]
    traces_by_mode = {}
    perf_by_mode = {}

    # 1. Deterministic greedy accuracy pass across all 29 frames on identical hidden states
    for mode in modes:
        eng.setup_ad_quant_mode(mode, drop_bf16_after_pack=False)
        st = clone_tower_state()
        eng.audio_decoder_s = 0.0
        eng.ad_weight_bytes_read = 0
        eng.ad_stage_timings = {"shared_s": 0.0, "mtp_s": 0.0, "heads_s": 0.0}
        eng.ad_layer_timings_s = [0.0] * 13

        frame_tokens = []
        frame_traces = []
        for h_t, p_t, inp_f, rw, p_int in captured_inputs:
            # Force greedy (temperature=0.0) so we test deterministic logit argmax parity
            out_f, tr = eng.decode_frame_quant_tracked(
                h_t, p_t, inp_f, rw, st, 0.0, 1, 1.0, pos_int=p_int, capture_trace=True
            )
            frame_tokens.append(out_f.cpu())
            frame_traces.append(tr)
        traces_by_mode[mode] = {"tokens": torch.cat(frame_tokens, dim=0), "traces": frame_traces}

    # Verify ZERO mutation of original BF16 tensors
    for k, s0 in ref_weight_hashes.items():
        assert float(eng.ram_dense[k].float().sum().item()) == s0, f"BF16 tensor mutated: {k}"

    # Compute detailed layer-by-layer & logit accuracy vs bf16_ref
    ref_data = traces_by_mode["bf16_ref"]
    accuracy_summary = {}
    for mode in modes[1:]:
        cur = traces_by_mode[mode]
        layer_errs = {i: {"max_abs": [], "mean_abs": [], "rel_l2": [], "cos_sim": []} for i in range(13)}
        logit_max_abs, logit_mean_abs, logit_cos = [], [], []
        nan_inf = False

        for fidx in range(len(captured_inputs)):
            rt = ref_data["traces"][fidx]
            ct = cur["traces"][fidx]
            for li in range(13):
                ro = rt["layer_outs"][li].float()
                co = ct["layer_outs"][li].float()
                if not torch.all(torch.isfinite(co)):
                    nan_inf = True
                d = (co - ro).abs()
                layer_errs[li]["max_abs"].append(float(d.max().item()))
                layer_errs[li]["mean_abs"].append(float(d.mean().item()))
                layer_errs[li]["rel_l2"].append(float(d.norm().item() / max(float(ro.norm().item()), 1e-12)))
                layer_errs[li]["cos_sim"].append(float(F.cosine_similarity(co.flatten(), ro.flatten(), dim=0).item()))
            for hi in range(9):
                rl = rt["mtp_logits"][hi].float()
                cl = ct["mtp_logits"][hi].float()
                if not torch.all(torch.isfinite(cl)):
                    nan_inf = True
                d = (cl - rl).abs()
                logit_max_abs.append(float(d.max().item()))
                logit_mean_abs.append(float(d.mean().item()))
                logit_cos.append(float(F.cosine_similarity(cl.flatten(), rl.flatten(), dim=0).item()))

        ref_cb = ref_data["tokens"][:, 1:]  # [29, 10] (cb0..cb9)
        cur_cb = cur["tokens"][:, 1:]
        cb1_9_eq = (ref_cb[:, 1:] == cur_cb[:, 1:])
        first_div_frame = None
        for fidx in range(len(captured_inputs)):
            if not bool(cb1_9_eq[fidx].all()):
                first_div_frame = fidx
                break
        accuracy_summary[mode] = {
            "cb1_to_9_exact_matches": int(cb1_9_eq.sum().item()),
            "cb1_to_9_total": int(cb1_9_eq.numel()),
            "per_codebook_match_out_of_29": [int(cb1_9_eq[:, c].sum().item()) for c in range(9)],
            "first_divergent_frame": first_div_frame,
            "has_nan_or_inf": nan_inf,
            "mtp_logits_max_abs_mean": float(np.mean(logit_max_abs)),
            "mtp_logits_max_abs_worst": float(np.max(logit_max_abs)),
            "mtp_logits_mean_abs_mean": float(np.mean(logit_mean_abs)),
            "mtp_logits_cos_sim_mean": float(np.mean(logit_cos)),
            "mtp_logits_cos_sim_min": float(np.min(logit_cos)),
            "layer_mean_cos_sim_13layers": [float(np.mean(layer_errs[i]["cos_sim"])) for i in range(13)],
            "layer_mean_rel_l2_13layers": [float(np.mean(layer_errs[i]["rel_l2"])) for i in range(13)],
            "layer_max_abs_13layers": [float(np.max(layer_errs[i]["max_abs"])) for i in range(13)],
        }

    # 2. Standalone CPU AudioDecoder speed benchmark (3 interleaved repetitions, no capture_trace)
    bench_modes = ["bf16_ref", "int8_per_channel", "int8_per_tensor", "int8_per_channel_dq_sim"]
    for mode in bench_modes:
        eng.setup_ad_quant_mode(mode, drop_bf16_after_pack=False)
        # Warmup 3 frames
        st_w = clone_tower_state()
        for h_t, p_t, inp_f, rw, p_int in captured_inputs[:3]:
            eng.decode_frame_quant_tracked(h_t, p_t, inp_f, rw, st_w, 0.0, 1, 1.0, pos_int=p_int)

        runs = []
        for rep in range(3):
            st = clone_tower_state()
            eng.audio_decoder_s = 0.0
            eng.ad_weight_bytes_read = 0
            eng.ad_stage_timings = {"shared_s": 0.0, "mtp_s": 0.0, "heads_s": 0.0}
            eng.ad_layer_timings_s = [0.0] * 13
            c0 = read_cpu_total()
            th0 = time.thread_time_ns()
            t0 = time.perf_counter()
            for h_t, p_t, inp_f, rw, p_int in captured_inputs:
                eng.decode_frame_quant_tracked(h_t, p_t, inp_f, rw, st, 0.0, 1, 1.0, pos_int=p_int)
            wall_s = time.perf_counter() - t0
            th_ms = (time.thread_time_ns() - th0) / 1e6
            c1 = read_cpu_total()
            nf = len(captured_inputs)
            mb_per_f = (eng.ad_weight_bytes_read / nf) / 1e6
            runs.append(
                {
                    "wall_ms_per_frame": (wall_s / nf) * 1000.0,
                    "main_thread_cpu_ms_per_frame": th_ms / nf,
                    "shared_ms_per_frame": (eng.ad_stage_timings["shared_s"] / nf) * 1000.0,
                    "mtp_ms_per_frame": (eng.ad_stage_timings["mtp_s"] / nf) * 1000.0,
                    "heads_ms_per_frame": (eng.ad_stage_timings["heads_s"] / nf) * 1000.0,
                    "weight_mib_read_per_frame": (eng.ad_weight_bytes_read / nf) / (1024 ** 2),
                    "eff_weight_gbps": mb_per_f / ((wall_s / nf) * 1e3),
                    "layer_ms_per_frame": [(x / nf) * 1000.0 for x in eng.ad_layer_timings_s],
                    "sys_cpu_busy_pct": ((c1[1] - c0[1]) * 100.0) / max(1, c1[0] - c0[0]),
                }
            )
        perf_by_mode[mode] = {
            "mean_wall_ms_per_frame": float(np.mean([r["wall_ms_per_frame"] for r in runs])),
            "median_wall_ms_per_frame": float(np.median([r["wall_ms_per_frame"] for r in runs])),
            "mean_shared_ms": float(np.mean([r["shared_ms_per_frame"] for r in runs])),
            "mean_mtp_ms": float(np.mean([r["mtp_ms_per_frame"] for r in runs])),
            "mean_heads_ms": float(np.mean([r["heads_ms_per_frame"] for r in runs])),
            "weight_mib_read_per_frame": runs[0]["weight_mib_read_per_frame"],
            "mean_eff_weight_gbps": float(np.mean([r["eff_weight_gbps"] for r in runs])),
            "mean_layer_ms_13layers": [float(np.mean([r["layer_ms_per_frame"][i] for r in runs])) for i in range(13)],
            "runs": runs,
        }

    eng.close()
    del eng, prefill_state_template, captured_inputs
    gc.collect()
    torch.cuda.empty_cache()

    return {"teacher_forced_accuracy": accuracy_summary, "standalone_cpu_perf": perf_by_mode}


# ---------------------------------------------------------------------------
# PART 4: Isolated Fresh-Subprocess End-to-End Candidate C + Exp9 DAC Worker
# ---------------------------------------------------------------------------

def run_e2e_worker(ad_mode: str, sampling_mode: str, label: str) -> dict:
    """Runs complete E2E Candidate C + Exp9 DAC in a fresh isolated process."""
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    proc = psutil.Process()

    eng = Exp10AdEngine(MODEL_DIR, audit_events=False)
    # Pre-quantize AudioDecoder BEFORE measuring prefill+decode and drop duplicate BF16 weights
    eng.setup_ad_quant_mode(ad_mode, drop_bf16_after_pack=(ad_mode != "bf16_ref"))

    prompt_rows = eng.build_prompt_rows("Hello world!").to(eng.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(eng.config, eng.device)

    temp = 0.0 if sampling_mode == "greedy" else 0.85
    top_k = 1 if sampling_mode == "greedy" else 0
    top_p = 1.0 if sampling_mode == "greedy" else 0.9

    t0 = time.perf_counter()
    nvme0 = read_nvme_sectors()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=eng.device)
    h_all = eng.forward_backbone_profiled(prompt_rows, pos_all, state)
    eng.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=eng.device)
    cur_frame, _ = eng.decode_frame_quant_tracked(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, temp, top_k, top_p, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(eng.device)
    prefill_s = time.perf_counter() - t0
    nvme_pre_mib = (read_nvme_sectors() - nvme0) * 512.0 / (1024 ** 2)
    del h_all

    eng.reset_stats()
    eng.vram_cache.reset_stats()
    eng.reset_exp6_stats()
    eng.audio_decoder_s = 0.0
    eng.ad_stage_timings = {"shared_s": 0.0, "mtp_s": 0.0, "heads_s": 0.0}

    mem_before = read_meminfo()
    c_dec0 = read_cpu_total()
    nvme_dec0 = read_nvme_sectors()
    t_dec0 = time.perf_counter()
    generated = []
    frame_times = []
    pos = n_prompt
    max_f = 45 if sampling_mode == "greedy" else 80

    for fidx in range(max_f):
        if int(cur_frame[0, 0].item()) == eng.eos_token_id:
            break
        eng.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=eng.device)
        h_t = eng.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        cur_frame, _ = eng.decode_frame_quant_tracked(
            h_t, p_t, cur_frame, ras_window, state, temp, top_k, top_p, pos_int=pos
        )
        torch.cuda.synchronize(eng.device)
        frame_times.append(time.perf_counter() - tf0)
        pos += 1

    torch.cuda.synchronize(eng.device)
    decode_s = time.perf_counter() - t_dec0
    nvme_dec_mib = (read_nvme_sectors() - nvme_dec0) * 512.0 / (1024 ** 2)
    c_dec1 = read_cpu_total()
    mem_after = read_meminfo()
    rss_end = proc.memory_info().rss / (1024 ** 2)
    peak_ar_vram_res = torch.cuda.max_memory_reserved(eng.device) / (1024 ** 2)

    nf = max(1, len(generated))
    frames_t = torch.stack(generated, dim=0)
    eng_ad_ms = (eng.audio_decoder_s / nf) * 1000.0
    eng_shared_ms = (eng.ad_stage_timings["shared_s"] / nf) * 1000.0
    eng_mtp_ms = (eng.ad_stage_timings["mtp_s"] / nf) * 1000.0
    eng_heads_ms = (eng.ad_stage_timings["heads_s"] / nf) * 1000.0

    del state, eng.lm_head_cand, eng.codebook_embeddings_gpu, eng.codebook_embeddings_cpu
    eng.ad_int8_weights.clear()
    eng.close()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    codec, _, _, dac_timings = load_drama3_codec_exp9(CODEC_PATH, device="cuda:0", return_timings=True)
    t_v0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(frames_t[:, 1:].T.unsqueeze(0).to("cuda:0"))[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    voc_s = time.perf_counter() - t_v0
    total_s = time.perf_counter() - t0
    del codec
    gc.collect()
    torch.cuda.empty_cache()

    wav_path = EXP10_DIR / f"{label}.wav"
    sf.write(str(wav_path), audio, 44100)
    torch.save(frames_t, wav_path.with_suffix(".frames.pt"))

    parity = {}
    if sampling_mode == "sampling":
        ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
        n_cmp = min(ref_f.shape[0], frames_t.shape[0])
        first_div = None
        for i in range(n_cmp):
            if not bool((ref_f[i] == frames_t[i]).all()):
                first_div = i
                break
        parity = {
            "frames_compared": int(n_cmp),
            "ref_frames": int(ref_f.shape[0]),
            "cur_frames": int(frames_t.shape[0]),
            "exact_col0_matches": int((ref_f[:n_cmp, 0] == frames_t[:n_cmp, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:n_cmp] == frames_t[:n_cmp]).sum().item()),
            "total_compared_entries": int(n_cmp * frames_t.shape[1]),
            "first_divergent_frame": first_div,
        }

    return {
        "label": label,
        "ad_mode": ad_mode,
        "sampling_mode": sampling_mode,
        "generated_frames": int(frames_t.shape[0]),
        "prefill_s": prefill_s,
        "prefill_nvme_mib": nvme_pre_mib,
        "decode_s": decode_s,
        "mean_frame_ms": (sum(frame_times) / nf) * 1000.0,
        "steady_frame_ms": (sum(frame_times[1:]) / max(1, len(frame_times) - 1)) * 1000.0,
        "audiodecoder_ms_per_frame": eng_ad_ms,
        "ad_shared_ms_per_frame": eng_shared_ms,
        "ad_mtp_ms_per_frame": eng_mtp_ms,
        "ad_heads_ms_per_frame": eng_heads_ms,
        "nvme_dec_mib_per_frame": nvme_dec_mib / nf,
        "cpu_busy_pct": ((c_dec1[1] - c_dec0[1]) * 100.0) / max(1, c_dec1[0] - c_dec0[0]),
        "rss_end_decode_mib": rss_end,
        "mem_avail_after_mib": mem_after["MemAvailable"],
        "cached_after_mib": mem_after["Cached"],
        "peak_ar_vram_res_mib": peak_ar_vram_res,
        "dac_load_s": dac_timings["total_codec_load_s"],
        "dac_vocode_s": voc_s,
        "total_s": total_s,
        "audio": {
            "duration_s": len(audio) / 44100.0,
            "rms": float(np.sqrt(np.mean(audio ** 2))),
            "peak": float(np.max(np.abs(audio))),
            "nan_or_inf": bool(not np.all(np.isfinite(audio))),
        },
        "parity_vs_step4b_ref": parity,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--e2e-worker", nargs=3, metavar=("AD_MODE", "SAMPLING", "LABEL"), default=None)
    p.add_argument("--phase", choices=["all", "part123", "part4"], default="all")
    args = p.parse_args()

    if args.e2e_worker is not None:
        m, sm, lbl = args.e2e_worker
        print(json.dumps(run_e2e_worker(m, sm, lbl)), flush=True)
        return

    EXP10_DIR.mkdir(parents=True, exist_ok=True)
    p123_path = EXP10_DIR / "exp10_part123.json"

    if args.phase in ("all", "part123"):
        print("=== Experiment 10 Part 1: Weight-Only INT8 Quantization Error Audit (87 tensors) ===", flush=True)
        ad_weights = load_all_ad_bf16_weights()
        w_audit = run_weight_error_audit(ad_weights)
        del ad_weights
        gc.collect()
        print(f"[Part 1] bf16_linear={w_audit['bf16_linear_mib']:.1f}MiB -> int8={w_audit['int8_linear_mib']:.1f}MiB + scales={w_audit['per_channel_scale_mib']:.3f}MiB", flush=True)

        print("=== Experiment 10 Part 2 & 3: Teacher-Forced Layer/Logit Accuracy & Standalone CPU Speed ===", flush=True)
        tf_bench = run_teacher_forced_and_standalone_benchmarks()
        print("[Part 2] teacher-forced greedy cb1..9 matches:", {k: f"{v['cb1_to_9_exact_matches']}/{v['cb1_to_9_total']}" for k, v in tf_bench["teacher_forced_accuracy"].items()}, flush=True)
        print("[Part 3] standalone AD ms/f:", {k: round(v["mean_wall_ms_per_frame"], 2) for k, v in tf_bench["standalone_cpu_perf"].items()}, flush=True)
        p123_path.write_text(json.dumps({
            "part1_weight_error_audit": w_audit,
            "part2_teacher_forced_accuracy": tf_bench["teacher_forced_accuracy"],
            "part3_standalone_cpu_perf": tf_bench["standalone_cpu_perf"],
        }, indent=2))
        print(f"Saved {p123_path}", flush=True)
        if args.phase == "part123":
            return

    p123 = json.loads(p123_path.read_text())
    print("=== Experiment 10 Part 4: Fresh-Subprocess E2E Greedy & Sampling Benchmarks ===", flush=True)
    py = sys.executable
    script = str(Path(__file__).resolve())

    def call_e2e(mode: str, sm: str, lbl: str) -> dict:
        r = subprocess.run([py, script, "--e2e-worker", mode, sm, lbl], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Worker {lbl} failed ({r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        for line in reversed(r.stdout.strip().splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"Missing JSON: {r.stdout}\n{r.stderr}")

    e2e_greedy = {}
    for mode in ("bf16_ref", "int8_per_channel", "int8_per_tensor", "int8_layers_bf16_heads"):
        res = call_e2e(mode, "greedy", f"e2e_greedy_{mode}")
        e2e_greedy[mode] = res
        print(f"[E2E greedy {mode:24s}] frames={res['generated_frames']} dec={res['mean_frame_ms']:.1f}ms ad={res['audiodecoder_ms_per_frame']:.1f}ms rss={res['rss_end_decode_mib']:.0f}MiB nvme={res['nvme_dec_mib_per_frame']:.1f}MiB/f rms={res['audio']['rms']:.4f}", flush=True)

    # Compare greedy generated frames vs bf16_ref greedy
    g_ref_f = torch.load(EXP10_DIR / "e2e_greedy_bf16_ref.frames.pt", map_location="cpu", weights_only=True)
    for mode in ("int8_per_channel", "int8_per_tensor", "int8_layers_bf16_heads"):
        cf = torch.load(EXP10_DIR / f"e2e_greedy_{mode}.frames.pt", map_location="cpu", weights_only=True)
        n = min(g_ref_f.shape[0], cf.shape[0])
        fd = next((i for i in range(n) if not bool((g_ref_f[i] == cf[i]).all())), None)
        e2e_greedy[mode]["parity_vs_greedy_ref"] = {
            "frames_compared": int(n),
            "exact_col0_matches": int((g_ref_f[:n, 0] == cf[:n, 0]).sum().item()),
            "exact_all_cb_matches": int((g_ref_f[:n] == cf[:n]).sum().item()),
            "total_entries": int(n * cf.shape[1]),
            "first_divergent_frame": fd,
        }

    # Sampling E2E interleaved: A1 -> B1 -> C1 -> B2 -> A2
    e2e_sampling = []
    for lbl, mode in [
        ("s_A1_bf16", "bf16_ref"),
        ("s_B1_int8_pc", "int8_per_channel"),
        ("s_C1_int8_pt", "int8_per_tensor"),
        ("s_B2_int8_pc", "int8_per_channel"),
        ("s_A2_bf16", "bf16_ref"),
    ]:
        res = call_e2e(mode, "sampling", lbl)
        e2e_sampling.append(res)
        print(
            f"[E2E sampling {lbl:14s}] frames={res['generated_frames']} dec={res['mean_frame_ms']:.1f}ms ad={res['audiodecoder_ms_per_frame']:.1f}ms "
            f"steady={res['steady_frame_ms']:.1f}ms rss={res['rss_end_decode_mib']:.0f}MiB "
            f"cached={res['cached_after_mib']:.0f}MiB nvme={res['nvme_dec_mib_per_frame']:.1f}MiB/f "
            f"parity={res['parity_vs_step4b_ref']['exact_all_codebook_matches']}/{res['parity_vs_step4b_ref']['total_compared_entries']} "
            f"rms={res['audio']['rms']:.4f}",
            flush=True,
        )

    out = {
        **p123,
        "part4_e2e_greedy": e2e_greedy,
        "part4_e2e_sampling": e2e_sampling,
    }
    out_p = EXP10_DIR / "exp10_measurements.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved Experiment 10 measurements to {out_p}", flush=True)


if __name__ == "__main__":
    main()
