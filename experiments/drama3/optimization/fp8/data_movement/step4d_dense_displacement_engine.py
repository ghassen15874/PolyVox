"""Experiment 4 — Step 4D: Shallow Dense-Layer CPU Displacement + Expanded Adaptive VRAM Expert Cache.

Builds cleanly on Step 4B-160 (`vram_expert_cache_engine.py`, fadvise=none) without
modifying `src/inference.py`, Experiments 1-3, or Steps 4A-4C.

For shallow layers `0 <= lid < cpu_dense_layers` (`K`), big BF16 linear weights
(`~68.2 MiB/layer`, lowest expert-reuse skew) stay in CPU RAM during decode (`M=1`,
36.3 GB/s DDR4) instead of VRAM, freeing `~K * 68.2 MiB` of VRAM to expand the
Adaptive Global LFU FP8 expert cache (`cap = 160 -> 340` at K=8, `520` at K=16)
while holding total reserved VRAM safely under `3.70 GiB`.

During prefill (`seq_len > 1`), displaced layers stream temporarily to GPU for
fast TensorCore prefill (`0.0` hidden step-0 diff). During decode (`seq_len == 1`),
`router` runs right after `out_proj` on CPU so `os.preadv` misses submit BEFORE
CPU `shared_expert` executes.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from concurrent.futures import Future
from pathlib import Path

import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.inference import (
    Drama3State,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_TOTAL_BYTES,
    ExpertPinnedSlot,
    read_nvme_sectors,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import (
    HARD_VRAM_RESERVED_LIMIT_MIB,
    VramCachedAsyncDrama3Engine,
    read_meminfo,
)

DISPLACED_LINEAR_SUFFIXES = (
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.shared_expert_gate.weight",
    "mlp.gate.weight",
)


class DenseDisplacedVramCacheEngine(VramCachedAsyncDrama3Engine):
    """Step 4D Engine: moves shallow layers `0..K-1` dense linears to CPU RAM to enlarge VRAM expert cache."""

    def __init__(
        self,
        model_dir: Path,
        cpu_dense_layers: int = 8,
        cache_cap: int = 340,
        decay_every_frames: int = 20,
    ) -> None:
        self.cpu_dense_layers = cpu_dense_layers
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=2740,
            io_workers=2,
            pinned_pool_size=24,
            cache_cap=cache_cap,
            cache_policy="adaptive_lfu",
            decay_every_frames=decay_every_frames,
        )
        self.cpu_dense_compute_s = 0.0
        self.preadv_worker_time_s = 0.0

    def reset_stats(self) -> None:
        super().reset_stats()
        self.cpu_dense_compute_s = 0.0
        self.preadv_worker_time_s = 0.0

    def _is_displaced_linear(self, lid: int, suffix: str) -> bool:
        return lid < self.cpu_dense_layers and suffix in DISPLACED_LINEAR_SUFFIXES

    def _get_prefill_linear_gpu(self, lid: int, suffix: str) -> torch.Tensor:
        name = f"model.language_model.layers.{lid}.{suffix}"
        if self._is_displaced_linear(lid, suffix):
            # Stream temporarily from CPU RAM for seq_len > 1 prefill without pinning in VRAM
            t_cpu = self._get_dense_cpu(name)
            nb = t_cpu.numel() * t_cpu.element_size()
            self.bytes_h2d += nb
            self.h2d_calls += 1
            return t_cpu.to(self.device)
        return self._get_dense_gpu(name)

    def _timed_preadv(self, ep: str, slot: ExpertPinnedSlot) -> float:
        t0 = time.perf_counter()
        self.reader.read_expert_into_slot(ep, slot)
        return time.perf_counter() - t0

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if lid >= self.cpu_dense_layers or x.shape[1] > 1:
            # Either VRAM-resident layer (`lid >= K`) or TensorCore prefill (`seq_len > 1`)
            if x.shape[1] == 1 or lid >= self.cpu_dense_layers:
                return super()._run_backbone_layer(lid, x, positions, state)
            # Prefill (`seq_len > 1`) on displaced layer `lid < K`: stream temporarily, never pin linears in VRAM
            return self._run_prefill_displaced_layer(lid, x, positions, state)

        # Decode (`seq_len == 1`) on displaced shallow layer (`lid < K`):
        # Run dense norms/linears/router/shared_expert on CPU RAM (`36.3 GB/s`), states on GPU,
        # and submit expert `os.preadv` misses BEFORE CPU shared_expert runs!
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]
        bsz, seq_len, _ = x.shape

        t_cpu0 = time.perf_counter()
        x_cpu = x.cpu()
        w_in_norm_c = self._get_dense_cpu(f"{p}.input_layernorm.weight")
        h_cpu = rms_norm_zero_centered(x_cpu, w_in_norm_c, eps)

        if lt == "linear_attention":
            mixed_qkv_gpu = F.linear(h_cpu, self._get_dense_cpu(f"{p}.linear_attn.in_proj_qkv.weight")).to(self.device).transpose(1, 2)
            z_gpu = F.linear(h_cpu, self._get_dense_cpu(f"{p}.linear_attn.in_proj_z.weight")).to(self.device).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b_gpu = F.linear(h_cpu, self._get_dense_cpu(f"{p}.linear_attn.in_proj_b.weight")).to(self.device)
            a_gpu = F.linear(h_cpu, self._get_dense_cpu(f"{p}.linear_attn.in_proj_a.weight")).to(self.device)
            self.cpu_dense_compute_s += time.perf_counter() - t_cpu0

            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")

            conv_state = state.conv_states[lid]
            cat_qkv = torch.cat([conv_state, mixed_qkv_gpu], dim=-1).to(conv_w.dtype)
            conv_state.copy_(cat_qkv[:, :, -conv_state.shape[-1] :])
            mixed_qkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=conv_w.shape[0])[:, :, -1:]).transpose(1, 2)

            key_dim = self.tc["linear_num_key_heads"] * self.tc["linear_key_head_dim"]
            val_dim = self.tc["linear_num_value_heads"] * self.tc["linear_value_head_dim"]
            q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, val_dim], dim=-1)
            q = q.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            k = k.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            v = v.reshape(bsz, seq_len, self.tc["linear_num_value_heads"], self.tc["linear_value_head_dim"])
            n_rep = self.tc["linear_num_value_heads"] // self.tc["linear_num_key_heads"]
            q = q.repeat_interleave(n_rep, dim=2)
            k = k.repeat_interleave(n_rep, dim=2)
            beta = b_gpu.sigmoid()
            g = -a_log.float().exp() * F.softplus(a_gpu.float() + dt_bias.float())
            core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
            state.recurrent_states[lid].copy_(new_rec)
            core_out = rms_norm_gated(
                core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                g_norm_w,
                z_gpu.reshape(-1, self.tc["linear_value_head_dim"]),
                eps,
            ).reshape(bsz, seq_len, -1)

            t_cpu1 = time.perf_counter()
            core_out_cpu = core_out.cpu()
            attn_out_cpu = F.linear(core_out_cpu, self._get_dense_cpu(f"{p}.linear_attn.out_proj.weight"))
            del mixed_qkv_gpu, z_gpu, b_gpu, a_gpu, mixed_qkv, q, k, v, core_out
        else:
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_proj_g = F.linear(h_cpu, self._get_dense_cpu(f"{p}.self_attn.q_proj.weight")).to(self.device)
            k_proj_g = F.linear(h_cpu, self._get_dense_cpu(f"{p}.self_attn.k_proj.weight")).to(self.device)
            v_proj_g = F.linear(h_cpu, self._get_dense_cpu(f"{p}.self_attn.v_proj.weight")).to(self.device)
            self.cpu_dense_compute_s += time.perf_counter() - t_cpu0

            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            q_states, gate = torch.chunk(q_proj_g.view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(k_proj_g.view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = v_proj_g.view(bsz, seq_len, n_kv, hd).transpose(1, 2)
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

            t_cpu1 = time.perf_counter()
            attn_out_cpu = F.linear(attn_out.cpu(), self._get_dense_cpu(f"{p}.self_attn.o_proj.weight"))
            del q_proj_g, k_proj_g, v_proj_g, q_states, k_states, v_states, k_rep, v_rep, gate, attn_out

        # Residual + post_norm + router on CPU (zero extra GPU round-trip!)
        x_mid_cpu = x_cpu + attn_out_cpu
        h_mlp_cpu = rms_norm_zero_centered(x_mid_cpu, self._get_dense_cpu(f"{p}.post_attention_layernorm.weight"), eps).view(-1, self.tc["hidden_size"])
        router_probs = F.softmax(F.linear(h_mlp_cpu, self._get_dense_cpu(f"{p}.mlp.gate.weight")).float(), dim=-1)
        top_w_cpu, top_idx_cpu = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w_cpu = (top_w_cpu / top_w_cpu.sum(dim=-1, keepdim=True)).to(self.dtype)
        eids = top_idx_cpu[0].tolist()
        self.cpu_dense_compute_s += time.perf_counter() - t_cpu1

        # Lookup VRAM cache + submit missing experts to background os.preadv BEFORE CPU shared_expert!
        cached_items = []
        miss_items: list[tuple[int, int, Future, ExpertPinnedSlot]] = []
        assert self.executor is not None and self.copy_stream is not None
        for k_pos, eid in enumerate(eids):
            view = self.vram_cache.lookup((lid, eid))
            if view is not None:
                cached_items.append((k_pos, eid, view))
            else:
                slot = self.free_pinned.popleft()
                fut = self.executor.submit(self._timed_preadv, f"{p}.mlp.experts.{eid}", slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))

        # Execute CPU shared_expert while background threads read misses from NVMe/OS cache!
        t_cpu2 = time.perf_counter()
        se_out_cpu = F.sigmoid(F.linear(h_mlp_cpu, self._get_dense_cpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp_cpu, self._get_dense_cpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp_cpu, self._get_dense_cpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_cpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )
        self.cpu_dense_compute_s += time.perf_counter() - t_cpu2

        # Send tiny activations (~10 KiB total) to GPU
        h_mlp_1d = h_mlp_cpu[0].to(self.device)
        top_w_1d = top_w_cpu[0].to(self.device)
        residual = x_mid_cpu.to(self.device)
        se_out = se_out_cpu.to(self.device)
        exp_acc_1d = torch.zeros_like(h_mlp_1d)
        default_stream = torch.cuda.current_stream(self.device)

        if cached_items:
            t_c0 = time.perf_counter()
            cur_in_1 = h_mlp_1d.unsqueeze(0)
            for k_pos, _, view in cached_items:
                wg = dequantize_fp8_blockwise(view.gw, view.gs)
                wu = dequantize_fp8_blockwise(view.uw, view.us)
                wd = dequantize_fp8_blockwise(view.dw, view.ds)
                co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
            self.expert_compute_enqueue_s += time.perf_counter() - t_c0

        m = len(miss_items)
        if m > 0:
            t_io = time.perf_counter()
            _, _, fut0, pin0 = miss_items[0]
            self.preadv_worker_time_s += fut0.result()
            self.expert_io_wait_s += time.perf_counter() - t_io
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.slot_compute_done[0])
                self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                self.slot_copy_done[0].record(self.copy_stream)
            self.bytes_h2d += EXPERT_TOTAL_BYTES
            self.h2d_calls += 1
            self.experts_loaded += 1

            cur_in_1 = h_mlp_1d.unsqueeze(0)
            for idx in range(m):
                k_pos, eid, _, _ = miss_items[idx]
                s_cur = idx % 2
                gslot = self.gpu_slots[s_cur]
                t_c = time.perf_counter()
                default_stream.wait_event(self.slot_copy_done[s_cur])
                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                self.vram_cache.maybe_admit((lid, eid), gslot.buf)
                self.slot_compute_done[s_cur].record(default_stream)
                self.expert_compute_enqueue_s += time.perf_counter() - t_c

                if idx + 1 < m:
                    s_nxt = (idx + 1) % 2
                    _, _, fut_n, pin_n = miss_items[idx + 1]
                    t_io2 = time.perf_counter()
                    self.preadv_worker_time_s += fut_n.result()
                    self.expert_io_wait_s += time.perf_counter() - t_io2
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                        self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                        self.slot_copy_done[s_nxt].record(self.copy_stream)
                    self.bytes_h2d += EXPERT_TOTAL_BYTES
                    self.h2d_calls += 1
                    self.experts_loaded += 1

            self.slot_copy_done[(m - 1) % 2].synchronize()
            for _, _, _, pin_s in miss_items:
                self.free_pinned.append(pin_s)

        for kp in range(len(eids)):
            exp_acc_1d.add_(self.exp_slots_buf[kp])

        return residual + (exp_acc_1d.unsqueeze(0) + se_out).view_as(residual)

    @torch.no_grad()
    def _run_prefill_displaced_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        """Prefill (`seq_len > 1`) on `lid < K`: pin tiny norms/conv on GPU, stream linears temporarily from CPU RAM."""
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        # Small norms/conv/scalars pinned in VRAM; large linear projections streamed once during prefill
        w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
        # Also pin in RAM for decode use
        _ = self._get_dense_cpu(f"{p}.input_layernorm.weight")
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        bsz, seq_len, _ = h.shape

        if lt == "linear_attention":
            in_qkv = self._get_prefill_linear_gpu(lid, "linear_attn.in_proj_qkv.weight")
            in_z = self._get_prefill_linear_gpu(lid, "linear_attn.in_proj_z.weight")
            in_b = self._get_prefill_linear_gpu(lid, "linear_attn.in_proj_b.weight")
            in_a = self._get_prefill_linear_gpu(lid, "linear_attn.in_proj_a.weight")
            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")

            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            del in_qkv, in_z, in_b, in_a

            conv_state = state.conv_states[lid]
            k_dim = conv_state.shape[-1]
            conv_state.copy_(F.pad(mixed_qkv, (max(0, k_dim - seq_len), 0))[:, :, -k_dim:])
            mixed_qkv = F.silu(
                F.conv1d(mixed_qkv.to(conv_w.dtype), conv_w.unsqueeze(1), None, padding=k_dim - 1, groups=conv_w.shape[0])[:, :, :seq_len]
            ).transpose(1, 2)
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
            core_out, new_rec = torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state.recurrent_states[lid])
            state.recurrent_states[lid].copy_(new_rec)
            core_out = rms_norm_gated(
                core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                g_norm_w,
                z.reshape(-1, self.tc["linear_value_head_dim"]),
                eps,
            ).reshape(bsz, seq_len, -1)
            out_proj = self._get_prefill_linear_gpu(lid, "linear_attn.out_proj.weight")
            attn_out = F.linear(core_out, out_proj)
            del out_proj, mixed_qkv, z, b, a, q, k, v, core_out
        else:
            q_w = self._get_prefill_linear_gpu(lid, "self_attn.q_proj.weight")
            k_w = self._get_prefill_linear_gpu(lid, "self_attn.k_proj.weight")
            v_w = self._get_prefill_linear_gpu(lid, "self_attn.v_proj.weight")
            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_states, gate = torch.chunk(F.linear(h, q_w).view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(F.linear(h, k_w).view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = F.linear(h, v_w).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
            del q_w, k_w, v_w
            cos, sin = self._backbone_rope(positions)
            q_states, k_states = apply_partial_rope_neox(q_states, k_states, cos, sin)
            if lid in state.backbone_kv:
                pk, pv = state.backbone_kv[lid]
                k_states = torch.cat([pk, k_states], dim=2)
                v_states = torch.cat([pv, v_states], dim=2)
            state.backbone_kv[lid] = (k_states, v_states)
            k_rep = k_states.repeat_interleave(n_heads // n_kv, dim=1)
            v_rep = v_states.repeat_interleave(n_heads // n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=True)
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
            o_w = self._get_prefill_linear_gpu(lid, "self_attn.o_proj.weight")
            attn_out = F.linear(attn_out, o_w)
            del o_w, q_states, k_states, v_states, k_rep, v_rep, gate

        x = residual + attn_out
        del residual, attn_out

        post_norm_w = self._get_dense_gpu(f"{p}.post_attention_layernorm.weight")
        _ = self._get_dense_cpu(f"{p}.post_attention_layernorm.weight")
        residual = x
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        gate_w = self._get_prefill_linear_gpu(lid, "mlp.gate.weight")
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
        del gate_w, router_probs

        se_g_w = self._get_prefill_linear_gpu(lid, "mlp.shared_expert.gate_proj.weight")
        se_u_w = self._get_prefill_linear_gpu(lid, "mlp.shared_expert.up_proj.weight")
        se_d_w = self._get_prefill_linear_gpu(lid, "mlp.shared_expert.down_proj.weight")
        se_gate_w = self._get_prefill_linear_gpu(lid, "mlp.shared_expert_gate.weight")
        se_out = F.sigmoid(F.linear(h_mlp, se_gate_w)) * F.linear(
            F.silu(F.linear(h_mlp, se_g_w)) * F.linear(h_mlp, se_u_w), se_d_w
        )
        del se_g_w, se_u_w, se_d_w, se_gate_w

        exp_acc = torch.zeros_like(h_mlp)
        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)
        expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
        hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()

        for c_start in range(0, len(hit_experts), 8):
            chunk_eids = hit_experts[c_start : c_start + 8]
            cached_p = []
            miss_p = []
            for eid in chunk_eids:
                view = self.vram_cache.lookup((lid, eid))
                if view is not None:
                    cached_p.append((eid, view))
                else:
                    slot = self.free_pinned.popleft()
                    ep = f"{p}.mlp.experts.{eid}"
                    fut = self.executor.submit(self._timed_preadv, ep, slot)
                    self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                    miss_p.append((eid, fut, slot))

            for eid, view in cached_p:
                k_pos_t, tok_idx = torch.where(expert_mask[eid])
                wg = dequantize_fp8_blockwise(view.gw, view.gs)
                wu = dequantize_fp8_blockwise(view.uw, view.us)
                wd = dequantize_fp8_blockwise(view.dw, view.ds)
                cur_in = h_mlp[tok_idx]
                cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                del cur_out

            m = len(miss_p)
            if m > 0:
                t_io = time.perf_counter()
                self.preadv_worker_time_s += miss_p[0][1].result()
                self.expert_io_wait_s += time.perf_counter() - t_io
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(self.slot_compute_done[0])
                    self.gpu_slots[0].buf.copy_(miss_p[0][2].buf, non_blocking=True)
                    self.slot_copy_done[0].record(self.copy_stream)
                self.bytes_h2d += EXPERT_TOTAL_BYTES
                self.h2d_calls += 1
                self.experts_loaded += 1

                for idx in range(m):
                    eid = miss_p[idx][0]
                    s_cur = idx % 2
                    gslot = self.gpu_slots[s_cur]
                    default_stream.wait_event(self.slot_copy_done[s_cur])
                    k_pos_t, tok_idx = torch.where(expert_mask[eid])
                    wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                    wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                    wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                    cur_in = h_mlp[tok_idx]
                    cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                    cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                    exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                    self.vram_cache.maybe_admit((lid, eid), gslot.buf)
                    del cur_out
                    self.slot_compute_done[s_cur].record(default_stream)

                    if idx + 1 < m:
                        s_nxt = (idx + 1) % 2
                        self.preadv_worker_time_s += miss_p[idx + 1][1].result()
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                            self.gpu_slots[s_nxt].buf.copy_(miss_p[idx + 1][2].buf, non_blocking=True)
                            self.slot_copy_done[s_nxt].record(self.copy_stream)
                        self.bytes_h2d += EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                self.slot_copy_done[(m - 1) % 2].synchronize()
                for _, _, pin_s in miss_p:
                    self.free_pinned.append(pin_s)

        return residual + (exp_acc + se_out).view_as(residual)


def run_step4d(args: argparse.Namespace) -> dict:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    engine = DenseDisplacedVramCacheEngine(
        model_dir,
        cpu_dense_layers=args.cpu_dense_layers,
        cache_cap=args.cache_cap,
        decay_every_frames=20,
    )
    init_res_mib = engine.check_vram_guard("init")

    prompt_rows = engine.build_prompt_rows(args.text).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    t0 = time.perf_counter()
    nvme_pre_start = read_nvme_sectors()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, args.temperature, args.top_k, args.top_p
    )
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t0
    nvme_pre_mib = (read_nvme_sectors() - nvme_pre_start) * 512 / (1024 ** 2)
    pre_res_mib = engine.check_vram_guard("post_prefill")
    del h_all

    # Free any temporary prefill allocations before measuring AR reserved memory
    torch.cuda.empty_cache()

    prefill_cache_stats = {
        "prefill_cache_hits": engine.vram_cache.hits,
        "prefill_cache_misses": engine.vram_cache.misses,
        "prefill_cache_evictions": engine.vram_cache.evictions,
        "prefill_end_resident_count": engine.vram_cache.resident_count(),
    }

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    nvme_dec_start = read_nvme_sectors()
    t_dec_start = time.perf_counter()
    generated = []
    frame_times = []
    pos = n_prompt

    for fidx in range(args.max_frames):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            print(f"[eos] Reached eos_token_id={engine.eos_token_id} at frame {len(generated)}", flush=True)
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        t_step = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, args.temperature, args.top_k, args.top_p)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t_step
        frame_times.append(dt)
        res_mib = engine.check_vram_guard(f"frame_{fidx}")
        pos += 1
        snap = monitor.check_safety(f"frame_{len(generated)}")
        if len(generated) == 1 or len(generated) % 10 == 0:
            hr = engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses) * 100.0
            print(
                f"[frame {len(generated):3d}/{args.max_frames}] dt={dt:.3f}s hit={hr:4.1f}% "
                f"alloc={snap.gpu_max_allocated_mib:.0f}MiB res={res_mib:.0f}MiB "
                f"avail={snap.ram_available_mib:.0f}MiB swap={snap.swap_used_mib:.0f}MiB",
                flush=True,
            )

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec_start
    nvme_dec_mib = (read_nvme_sectors() - nvme_dec_start) * 512 / (1024 ** 2)
    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)

    nf = max(1, len(generated))
    mem_now = read_meminfo()
    dec_stats = {
        "decode_cache_hits": engine.vram_cache.hits,
        "decode_cache_misses": engine.vram_cache.misses,
        "decode_cache_hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
        "decode_cache_evictions": engine.vram_cache.evictions,
        "decode_admission_rejections": engine.vram_cache.admission_rejections,
        "decode_pcie_h2d_mib": engine.bytes_h2d / (1024 ** 2),
        "decode_pcie_h2d_per_frame_mib": (engine.bytes_h2d / (1024 ** 2)) / nf,
        "decode_nvme_actual_mib": nvme_dec_mib,
        "decode_nvme_per_frame_mib": nvme_dec_mib / nf,
        "cpu_dense_compute_per_frame_ms": (engine.cpu_dense_compute_s / nf) * 1000.0,
        "preadv_worker_sum_per_frame_ms": (engine.preadv_worker_time_s / nf) * 1000.0,
        "expert_io_wait_per_frame_ms": (engine.expert_io_wait_s / nf) * 1000.0,
        "expert_compute_enqueue_per_frame_ms": (engine.expert_compute_enqueue_s / nf) * 1000.0,
        "vram_dense_resident_mib": engine.vram_dense_used_bytes / (1024 ** 2),
        "vram_cache_pool_mib": (engine.vram_cache.cap * EXPERT_TOTAL_BYTES) / (1024 ** 2),
        "ram_dense_resident_mib": engine.ram_dense_used_bytes / (1024 ** 2),
        "end_os_cached_mib": mem_now["Cached"],
        "end_rss_mib": proc.memory_info().rss / (1024 ** 2),
    }

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(frames_t, args.out.with_suffix(".frames.pt"))

    voc_time = 0.0
    audio_info = {}
    if not args.skip_vocoder:
        t_voc = time.perf_counter()
        codes = frames_t[:, 1:].T.unsqueeze(0).to(engine.device)
        codec, _, _ = load_drama3_codec(model_dir / "codec.pth", device=engine.device)
        with torch.no_grad():
            audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
        torch.cuda.synchronize(engine.device)
        voc_time = time.perf_counter() - t_voc
        sf.write(str(args.out), audio, int(codec.sample_rate))
        import numpy as np
        audio_info = {
            "audio_seconds": len(audio) / int(codec.sample_rate),
            "sample_rate": int(codec.sample_rate),
            "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
            "waveform_peak_abs": float(np.max(np.abs(audio))),
            "waveform_has_nan_or_inf": bool(not np.all(np.isfinite(audio))),
        }
        del codec, codes
        gc.collect()
        torch.cuda.empty_cache()

    parity = {}
    if args.parity_ref is not None:
        ref_f = torch.load(args.parity_ref, map_location="cpu", weights_only=True)
        if isinstance(ref_f, dict):
            ref_f = ref_f["frames"]
        nf_p = min(ref_f.shape[0], frames_t.shape[0])
        parity = {
            "frames_compared": int(nf_p),
            "exact_col0_token_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        }

    total_time = time.perf_counter() - t0
    steady_times = frame_times[1:] if len(frame_times) > 1 else frame_times
    return {
        "config": {
            "name": args.name,
            "cpu_dense_layers": args.cpu_dense_layers,
            "cache_cap": args.cache_cap,
            "cache_policy": "adaptive_lfu",
            "decay_every": 20,
            "seed": args.seed,
        },
        "prompt_rows": n_prompt,
        "generated_frames": len(generated),
        "prefill_time_s": prefill_s,
        "nvme_prefill_read_mib": nvme_pre_mib,
        "decode_wall_s": decode_s,
        "mean_frame_time_s": sum(frame_times) / max(1, len(frame_times)),
        "steady_mean_frame_time_s": sum(steady_times) / max(1, len(steady_times)),
        "vocoder_time_s": voc_time,
        "total_time_s": total_time,
        "init_reserved_mib": init_res_mib,
        "post_prefill_reserved_mib": pre_res_mib,
        "peak_ar_vram_allocated_mib": peak_ar_alloc_mib,
        "peak_ar_vram_reserved_mib": peak_ar_reserved_mib,
        "prefill_cache_stats": prefill_cache_stats,
        "decode_telemetry": dec_stats,
        "audio_validation": audio_info,
        "parity": parity,
        "memory_summary": monitor.summary(),
        "output_wav": str(args.out),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--text", type=str, default="Hello world!")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json-out", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-dense-layers", type=int, default=8)
    p.add_argument("--cache-cap", type=int, default=340)
    p.add_argument("--parity-ref", type=Path, default=None)
    p.add_argument("--skip-vocoder", action="store_true")
    args = p.parse_args()

    res = run_step4d(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
