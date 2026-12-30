"""Non-destructive fine-grained Phase 3 profiler for Drama 3 on RTX 3050 4GB.

Instruments the exact baseline logic from `src/inference.py` without modifying
`src/inference.py`, measuring exact wall time spent in:
  - SSD reads vs RAM cache hits (backbone non-expert, backbone experts, tower)
  - H2D PCIe transfers (`to(device)`)
  - FP8->BF16 blockwise dequantization (`dequantize_fp8_blockwise`)
  - Gated DeltaNet (`linear_attn`), GQA (`self_attn`), router, shared expert, MoE expert GEMMs
  - AudioDecoder MTP tower (13 layers + heads)
  - Modded-DAC vocoder
  - Host CPU %, Linux iowait %, NVMe read MB/s (`/proc/diskstats`), VRAM, and RAM/swap.
Also logs per-layer top-8 expert IDs to analyze cross-frame expert reuse & predictability.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.inference import (
    CODEBOOK_TOP_K,
    Drama3Engine,
    Drama3State,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_interleaved,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor


def read_nvme_sectors() -> int:
    """Return total sectors read (512B each) for nvme0n1 from /proc/diskstats."""
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[2] == "nvme0n1":
            return int(parts[5])
    return 0


class ProfiledDrama3Engine(Drama3Engine):
    def __init__(self, model_dir: Path, device: str = "cuda:0", ram_cache_mb: int = 0) -> None:
        super().__init__(model_dir, device=device, ram_cache_mb=ram_cache_mb)
        self.reset_prof()

    def reset_prof(self) -> None:
        self.timings: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_hit_bytes = 0
        self.cache_miss_bytes = 0
        self.expert_history: list[list[list[int]]] = []  # [frame][layer][top8]
        self._cur_frame_experts: list[list[int]] = []

    def _get_t(self, name: str, cache_eligible: bool, bucket_io: str) -> torch.Tensor:
        if cache_eligible and name in self.streamer.cache:
            t0 = time.perf_counter()
            t = self.streamer.get_tensor(name, cache_eligible=True)
            self.timings["ram_cache_lookup_s"] += time.perf_counter() - t0
            self.cache_hits += 1
            self.cache_hit_bytes += t.numel() * t.element_size()
            return t
        t0 = time.perf_counter()
        t = self.streamer.get_tensor(name, cache_eligible=cache_eligible)
        self.timings[bucket_io] += time.perf_counter() - t0
        self.cache_misses += 1
        self.cache_miss_bytes += t.numel() * t.element_size()
        return t

    def _to_gpu(self, t: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        g = t.to(self.device)
        torch.cuda.synchronize(self.device)
        self.timings["h2d_copy_s"] += time.perf_counter() - t0
        return g

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self._to_gpu(self._get_t(f"{p}.input_layernorm.weight", True, "ssd_non_expert_s"))
        residual = x
        t_c = time.perf_counter()
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        torch.cuda.synchronize(self.device)
        self.timings["compute_norm_s"] += time.perf_counter() - t_c
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            in_qkv = self._to_gpu(self._get_t(f"{p}.linear_attn.in_proj_qkv.weight", True, "ssd_non_expert_s"))
            in_z = self._to_gpu(self._get_t(f"{p}.linear_attn.in_proj_z.weight", True, "ssd_non_expert_s"))
            in_b = self._to_gpu(self._get_t(f"{p}.linear_attn.in_proj_b.weight", True, "ssd_non_expert_s"))
            in_a = self._to_gpu(self._get_t(f"{p}.linear_attn.in_proj_a.weight", True, "ssd_non_expert_s"))
            conv_w = self._to_gpu(self._get_t(f"{p}.linear_attn.conv1d.weight", True, "ssd_non_expert_s")).squeeze(1)
            dt_bias = self._to_gpu(self._get_t(f"{p}.linear_attn.dt_bias", True, "ssd_non_expert_s"))
            a_log = self._to_gpu(self._get_t(f"{p}.linear_attn.A_log", True, "ssd_non_expert_s"))
            g_norm_w = self._to_gpu(self._get_t(f"{p}.linear_attn.norm.weight", True, "ssd_non_expert_s"))
            out_proj = self._to_gpu(self._get_t(f"{p}.linear_attn.out_proj.weight", True, "ssd_non_expert_s"))

            t_c = time.perf_counter()
            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            del in_qkv, in_z, in_b, in_a

            conv_state = state.conv_states[lid]
            if seq_len == 1 and int(positions[0].item()) > 0:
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
            if seq_len == 1:
                core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
            else:
                core_out, new_rec = torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state.recurrent_states[lid])
            state.recurrent_states[lid].copy_(new_rec)
            core_out = rms_norm_gated(
                core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                g_norm_w,
                z.reshape(-1, self.tc["linear_value_head_dim"]),
                eps,
            ).reshape(bsz, seq_len, -1)
            attn_out = F.linear(core_out, out_proj)
            torch.cuda.synchronize(self.device)
            self.timings["compute_linear_attn_s"] += time.perf_counter() - t_c
            del conv_w, dt_bias, a_log, g_norm_w, out_proj, mixed_qkv, z, b, a, q, k, v, core_out
        else:
            q_w = self._to_gpu(self._get_t(f"{p}.self_attn.q_proj.weight", True, "ssd_non_expert_s"))
            k_w = self._to_gpu(self._get_t(f"{p}.self_attn.k_proj.weight", True, "ssd_non_expert_s"))
            v_w = self._to_gpu(self._get_t(f"{p}.self_attn.v_proj.weight", True, "ssd_non_expert_s"))
            o_w = self._to_gpu(self._get_t(f"{p}.self_attn.o_proj.weight", True, "ssd_non_expert_s"))
            qn_w = self._to_gpu(self._get_t(f"{p}.self_attn.q_norm.weight", True, "ssd_non_expert_s"))
            kn_w = self._to_gpu(self._get_t(f"{p}.self_attn.k_norm.weight", True, "ssd_non_expert_s"))

            t_c = time.perf_counter()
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
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=(seq_len > 1))
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
            attn_out = F.linear(attn_out, o_w)
            torch.cuda.synchronize(self.device)
            self.timings["compute_self_attn_s"] += time.perf_counter() - t_c
            del q_w, k_w, v_w, o_w, qn_w, kn_w, q_states, k_states, v_states, k_rep, v_rep, gate

        x = residual + attn_out
        del residual, attn_out

        post_norm_w = self._to_gpu(self._get_t(f"{p}.post_attention_layernorm.weight", True, "ssd_non_expert_s"))
        residual = x
        t_c = time.perf_counter()
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        torch.cuda.synchronize(self.device)
        self.timings["compute_norm_s"] += time.perf_counter() - t_c
        del post_norm_w

        gate_w = self._to_gpu(self._get_t(f"{p}.mlp.gate.weight", True, "ssd_non_expert_s"))
        t_c = time.perf_counter()
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
        torch.cuda.synchronize(self.device)
        self.timings["compute_router_s"] += time.perf_counter() - t_c
        if seq_len == 1:
            self._cur_frame_experts.append(top_idx[0].tolist())
        del gate_w, router_probs

        se_g_w = self._to_gpu(self._get_t(f"{p}.mlp.shared_expert.gate_proj.weight", True, "ssd_non_expert_s"))
        se_u_w = self._to_gpu(self._get_t(f"{p}.mlp.shared_expert.up_proj.weight", True, "ssd_non_expert_s"))
        se_d_w = self._to_gpu(self._get_t(f"{p}.mlp.shared_expert.down_proj.weight", True, "ssd_non_expert_s"))
        se_gate_w = self._to_gpu(self._get_t(f"{p}.mlp.shared_expert_gate.weight", True, "ssd_non_expert_s"))
        t_c = time.perf_counter()
        se_out = F.sigmoid(F.linear(h_mlp, se_gate_w)) * F.linear(
            F.silu(F.linear(h_mlp, se_g_w)) * F.linear(h_mlp, se_u_w), se_d_w
        )
        torch.cuda.synchronize(self.device)
        self.timings["compute_shared_expert_s"] += time.perf_counter() - t_c
        del se_g_w, se_u_w, se_d_w, se_gate_w

        exp_acc = torch.zeros_like(h_mlp)
        expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
        hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        for eid in hit_experts:
            k_pos, tok_idx = torch.where(expert_mask[eid])
            cur_in = h_mlp[tok_idx]
            ep = f"{p}.mlp.experts.{eid}"
            gw_cpu = self._get_t(f"{ep}.gate_proj.weight", False, "ssd_expert_s")
            gs_cpu = self._get_t(f"{ep}.gate_proj.weight_scale_inv", False, "ssd_expert_s")
            uw_cpu = self._get_t(f"{ep}.up_proj.weight", False, "ssd_expert_s")
            us_cpu = self._get_t(f"{ep}.up_proj.weight_scale_inv", False, "ssd_expert_s")
            dw_cpu = self._get_t(f"{ep}.down_proj.weight", False, "ssd_expert_s")
            ds_cpu = self._get_t(f"{ep}.down_proj.weight_scale_inv", False, "ssd_expert_s")

            gw, gs = self._to_gpu(gw_cpu), self._to_gpu(gs_cpu)
            uw, us = self._to_gpu(uw_cpu), self._to_gpu(us_cpu)
            dw, ds = self._to_gpu(dw_cpu), self._to_gpu(ds_cpu)
            del gw_cpu, gs_cpu, uw_cpu, us_cpu, dw_cpu, ds_cpu

            t_d = time.perf_counter()
            wg = dequantize_fp8_blockwise(gw, gs)
            wu = dequantize_fp8_blockwise(uw, us)
            wd = dequantize_fp8_blockwise(dw, ds)
            torch.cuda.synchronize(self.device)
            self.timings["fp8_dequant_s"] += time.perf_counter() - t_d
            del gw, gs, uw, us, dw, ds

            t_m = time.perf_counter()
            cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
            cur_out = cur_out * top_w[tok_idx, k_pos, None]
            exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
            torch.cuda.synchronize(self.device)
            self.timings["compute_moe_experts_s"] += time.perf_counter() - t_m
            del wg, wu, wd, cur_out

        return residual + (exp_acc + se_out).view_as(residual)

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
        eps = float(self.ad["norm_eps"])
        n_head = int(self.ad["n_head"])
        n_kv = int(self.ad["n_local_heads"])
        hd = int(self.ad["head_dim"])
        q_w_dim = n_head * hd
        kv_w_dim = n_kv * hd
        seq_len = hidden_states.shape[0]

        tok_emb_w = self._to_gpu(self._get_t(f"{prefix}.{emb_key}", True, "ssd_tower_s"))
        enorm_w = self._to_gpu(self._get_t(f"{prefix}.enorm.weight", True, "ssd_tower_s"))
        hnorm_w = self._to_gpu(self._get_t(f"{prefix}.hnorm.weight", True, "ssd_tower_s"))
        eh_w = self._to_gpu(self._get_t(f"{prefix}.eh_proj.weight", True, "ssd_tower_s"))
        in_norm_w = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.attention_norm.weight", True, "ssd_tower_s"))
        wqkv_w = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.attention.wqkv.weight", True, "ssd_tower_s"))
        wo_w = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.attention.wo.weight", True, "ssd_tower_s"))
        qn_w = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.attention.q_norm.weight", True, "ssd_tower_s"))
        kn_w = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.attention.k_norm.weight", True, "ssd_tower_s"))
        ffn_norm_w = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.ffn_norm.weight", True, "ssd_tower_s"))
        w1 = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.feed_forward.w1.weight", True, "ssd_tower_s"))
        w2 = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.feed_forward.w2.weight", True, "ssd_tower_s"))
        w3 = self._to_gpu(self._get_t(f"{prefix}.transformer_layer.feed_forward.w3.weight", True, "ssd_tower_s"))
        fin_norm_w = self._to_gpu(self._get_t(f"{prefix}.final_layernorm.weight", True, "ssd_tower_s"))

        t_c = time.perf_counter()
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)
        mixed = F.linear(
            torch.cat([rms_norm_zero_centered(emb, enorm_w, eps), rms_norm_zero_centered(hidden_states, hnorm_w, eps)], dim=-1),
            eh_w,
        )
        normed_in = rms_norm_zero_centered(mixed, in_norm_w, eps)
        q, gate, k, v = F.linear(normed_in, wqkv_w).split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), qn_w, eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), kn_w, eps)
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
        res1 = mixed + F.linear(attended * torch.sigmoid(gate), wo_w)
        ffn_in = rms_norm_zero_centered(res1, ffn_norm_w, eps)
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        out = rms_norm_zero_centered(res2, fin_norm_w, eps)
        torch.cuda.synchronize(self.device)
        self.timings["compute_tower_s"] += time.perf_counter() - t_c
        del tok_emb_w, enorm_w, hnorm_w, eh_w, in_norm_w, wqkv_w, wo_w, qn_w, kn_w, ffn_norm_w, w1, w2, w3, fin_norm_w
        return out


def profile_config(ram_cache_mb: int, num_frames: int, prompt: str) -> dict:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    engine = ProfiledDrama3Engine(model_dir, ram_cache_mb=ram_cache_mb)
    prompt_rows = engine.build_prompt_rows(prompt).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    # Prefill (warm up RAM cache & OS page cache before per-frame decode profiling)
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    t_pre = time.perf_counter()
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9)
    del h_all
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t_pre

    # Now reset profiling counters to measure steady-state decode frames
    engine.reset_prof()
    cpu_times_start = psutil.cpu_times_percent(interval=None)
    nvme_sec_start = read_nvme_sectors()
    t_decode_start = time.perf_counter()

    frame_wall_times = []
    pos = n_prompt
    for fidx in range(num_frames):
        if int(cur_frame[0, 0].item()) == engine.eos_token_id:
            break
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        engine._cur_frame_experts = []
        t_f = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t_f
        frame_wall_times.append(dt)
        engine.expert_history.append(engine._cur_frame_experts)
        pos += 1
        monitor.sample(f"frame_{fidx}")

    decode_wall_s = time.perf_counter() - t_decode_start
    nvme_sec_end = read_nvme_sectors()
    cpu_times_end = psutil.cpu_times_percent(interval=None)

    # Analyze expert reuse across adjacent frames
    n_frames_done = len(engine.expert_history)
    adj_overlap = []
    prev_window_overlap = []
    all_expert_counts: dict[int, Counter] = {l: Counter() for l in range(40)}
    for fi, layers_exp in enumerate(engine.expert_history):
        for li, exps in enumerate(layers_exp):
            all_expert_counts[li].update(exps)
            if fi > 0:
                s_cur = set(exps)
                s_prev = set(engine.expert_history[fi - 1][li])
                adj_overlap.append(len(s_cur & s_prev) / 8.0)
                w_set = set()
                for back in range(max(0, fi - 4), fi):
                    w_set.update(engine.expert_history[back][li])
                prev_window_overlap.append(len(s_cur & w_set) / 8.0)

    top16_coverage = [
        sum(c for _, c in all_expert_counts[l].most_common(16)) / max(1, sum(all_expert_counts[l].values()))
        for l in range(40)
    ]

    res = {
        "ram_cache_mb": ram_cache_mb,
        "frames_profiled": n_frames_done,
        "prefill_s": prefill_s,
        "decode_wall_s": decode_wall_s,
        "mean_frame_s": decode_wall_s / max(1, n_frames_done),
        "frame_wall_times_s": frame_wall_times,
        "nvme_actual_disk_read_mib": (nvme_sec_end - nvme_sec_start) * 512 / (1024 ** 2),
        "cpu_iowait_pct": cpu_times_end.iowait,
        "cpu_user_pct": cpu_times_end.user,
        "cpu_system_pct": cpu_times_end.system,
        "timings_per_frame_ms": {k: (v / max(1, n_frames_done)) * 1000.0 for k, v in sorted(engine.timings.items())},
        "cache_hits": engine.cache_hits,
        "cache_misses": engine.cache_misses,
        "cache_hit_mib": engine.cache_hit_bytes / (1024 ** 2),
        "cache_miss_mib": engine.cache_miss_bytes / (1024 ** 2),
        "expert_adj_frame_overlap_mean": sum(adj_overlap) / max(1, len(adj_overlap)),
        "expert_4frame_window_overlap_mean": sum(prev_window_overlap) / max(1, len(prev_window_overlap)),
        "expert_top16_coverage_mean": sum(top16_coverage) / 40.0,
        "expert_history_sample_layer0": [engine.expert_history[i][0] for i in range(min(5, n_frames_done))],
        "memory_summary": monitor.summary(),
    }
    engine.streamer.close()
    del engine, state
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--prompt", type=str, default="Hello world!")
    args = parser.parse_args()

    out = {
        "ram_cache_0": profile_config(0, args.frames, args.prompt),
        "ram_cache_3200": profile_config(3200, args.frames, args.prompt),
    }
    print(json.dumps(out, indent=2), flush=True)
    Path("/home/kali/Desktop/Drama3-AirLLM/logs/phase3_baseline_profile.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
