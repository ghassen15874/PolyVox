"""Experiment 15 — Isolated Worker-Count & Out-of-Order Expert I/O Engines.

Strictly isolated in experiments/optimization/audio_decoder_locality/experiment15/.
Does NOT modify src/inference.py, src/dac_codec.py, or accepted Exp 4B/6/9 files.

Candidates:
  - Exp15WorkerEngine(io_workers=1|2|4): Pure worker-count control atop CandidateCEngine.
  - Exp15OOOEngine(io_workers=2|4): Out-of-order future completion (FIRST_COMPLETED)
    dispatching copy_stream H2D + default_stream SwiGLU compute immediately into
    dedicated per-miss GPU slots [0..7] and canonical k_pos outputs, followed by
    STRICT CANONICAL vram_cache.maybe_admit() and canonical floating-point reduction.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import torch
import torch.nn.functional as F

from src.inference import (
    Drama3State,
    apply_partial_rope_neox,
    rms_norm_gated,
    rms_norm_zero_centered,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_TOTAL_BYTES,
    ExpertGpuSlot,
    dequantize_fp8_blockwise,
)
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import (
    CandidateCEngine,
    install_lockless_worker_telemetry,
    reset_lockless_worker_telemetry,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import ContiguousVramExpertView


class Exp15WorkerEngine(CandidateCEngine):
    """Phase 2 Worker-Count Candidate (W1, W2 ref, W4) preserving exact CandidateCEngine math."""

    def __init__(self, model_dir: Path, io_workers: int = 2, audit_events: bool = False) -> None:
        super().__init__(model_dir=model_dir, audit_events=audit_events)
        if io_workers != self.io_workers:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
            self.io_workers = io_workers
            self.executor = ThreadPoolExecutor(max_workers=io_workers)
            install_lockless_worker_telemetry(self)
            reset_lockless_worker_telemetry(self)


class Exp15OOOEngine(Exp15WorkerEngine):
    """Phase 3/4 Candidate: Out-of-order I/O completion with canonical compute/admit order.

    Safety & Exact Determinism Invariants:
      1. Decode (seq_len == 1): Each miss idx in 0..m-1 uses its own GPU staging slot
         self.gpu_slots[idx] (8 slots = 24 MiB vs 2 slots = 6 MiB, +18 MiB VRAM; cache_cap=160
         remains unchanged) and writes into dedicated self.exp_slots_buf[k_pos].
      2. As each preadv Future finishes (FIRST_COMPLETED), copy_stream DMA + default_stream
         dequant/SwiGLU launch immediately without waiting on slow earlier futures (e.g., fut0).
      3. Once all m misses finish, vram_cache.maybe_admit() executes in strict canonical
         idx=0..m-1 order, then slot_compute_done[idx] is recorded AFTER maybe_admit so
         Layer L+1 copy_stream cannot overwrite gpu_slots[idx] while default_stream reads it.
      4. Canonical reduction exp_acc_1d.add_(self.exp_slots_buf[kp]) executes in kp=0..7 order.
      5. Prefill (seq_len > 1): Out-of-order H2D + SwiGLU compute stores cur_out per miss, then
         canonical index_add_ + maybe_admit runs in idx=0..m-1 order (zero BF16 ULP drift).
    """

    def __init__(self, model_dir: Path, io_workers: int = 2, audit_events: bool = False) -> None:
        super().__init__(model_dir=model_dir, io_workers=io_workers, audit_events=audit_events)
        self.gpu_slots = [ExpertGpuSlot(self.device) for _ in range(8)]
        self.slot_compute_done = [torch.cuda.Event() for _ in range(8)]
        self.slot_copy_done = [torch.cuda.Event() for _ in range(8)]
        self.exp15_ooo_dispatched_before_idx0 = 0
        self.exp15_layers_with_ooo = 0

    def reset_exp6_stats(self) -> None:
        super().reset_exp6_stats()
        self.exp15_ooo_dispatched_before_idx0 = 0
        self.exp15_layers_with_ooo = 0

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            in_qkv = self._get_dense_gpu(f"{p}.linear_attn.in_proj_qkv.weight")
            in_z = self._get_dense_gpu(f"{p}.linear_attn.in_proj_z.weight")
            in_b = self._get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight")
            in_a = self._get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight")
            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")
            out_proj = self._get_dense_gpu(f"{p}.linear_attn.out_proj.weight")

            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            conv_state = state.conv_states[lid]

            if seq_len == 1:
                if self._use_cpu_pos and self._cur_decode_pos is not None:
                    pos_gt0 = self._cur_decode_pos > 0
                else:
                    ts0 = time.perf_counter()
                    pos_gt0 = int(positions[0].item()) > 0
                    self.positions_sync_s += time.perf_counter() - ts0
            else:
                pos_gt0 = False

            if seq_len == 1 and pos_gt0:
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
            del mixed_qkv, z, b, a, q, k, v, core_out
        else:
            q_w = self._get_dense_gpu(f"{p}.self_attn.q_proj.weight")
            k_w = self._get_dense_gpu(f"{p}.self_attn.k_proj.weight")
            v_w = self._get_dense_gpu(f"{p}.self_attn.v_proj.weight")
            o_w = self._get_dense_gpu(f"{p}.self_attn.o_proj.weight")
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
            del q_states, k_states, v_states, k_rep, v_rep, gate

        x = residual + attn_out
        del residual, attn_out

        post_norm_w = self._get_dense_gpu(f"{p}.post_attention_layernorm.weight")
        residual = x
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        gate_w = self._get_dense_gpu(f"{p}.mlp.gate.weight")
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
        del router_probs

        se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )

        exp_acc = torch.zeros_like(h_mlp)
        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)

        if seq_len == 1:
            tt0 = time.perf_counter()
            eids = top_idx[0].tolist()
            self.top_idx_sync_s += time.perf_counter() - tt0

            top_w_1d = top_w[0]
            h_mlp_1d = h_mlp[0]
            exp_acc_1d = exp_acc[0]

            cached_items: list[tuple[int, int, ContiguousVramExpertView]] = []
            miss_eids: list[tuple[int, int]] = []
            for k_pos, eid in enumerate(eids):
                view = self.vram_cache.lookup((lid, eid))
                if view is not None:
                    cached_items.append((k_pos, eid, view))
                else:
                    miss_eids.append((k_pos, eid))

            miss_items = []
            for k_pos, eid in miss_eids:
                slot = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))

            cur_in_1 = h_mlp_1d.unsqueeze(0)
            if cached_items:
                t_c0 = time.perf_counter()
                for k_pos, _, view in cached_items:
                    wg = dequantize_fp8_blockwise(view.gw, view.gs)
                    wu = dequantize_fp8_blockwise(view.uw, view.us)
                    wd = dequantize_fp8_blockwise(view.dw, view.ds)
                    co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                    self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                self.expert_compute_enqueue_s += time.perf_counter() - t_c0

            m = len(miss_items)
            if m > 0:
                pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
                idx0_dispatched = False
                layer_saw_ooo = False

                while pending:
                    t_io = time.perf_counter()
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    self.expert_io_wait_s += time.perf_counter() - t_io

                    # Launch ready transfers & computes cleanly (in sorted index among concurrently done batch,
                    # avoiding artificial delays across futures that finished in the same wakeup)
                    done_indices = sorted(pending.pop(f) for f in done)
                    for idx in done_indices:
                        k_pos, eid, fut, pin_slot = miss_items[idx]
                        fut.result()  # propagate any exception
                        if idx == 0:
                            idx0_dispatched = True
                        elif not idx0_dispatched:
                            self.exp15_ooo_dispatched_before_idx0 += 1
                            layer_saw_ooo = True

                        gslot = self.gpu_slots[idx]
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[idx])
                            if self.audit_events:
                                ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                ce0.record(self.copy_stream)
                                self.gpu_slots[idx].buf.copy_(pin_slot.buf, non_blocking=True)
                                ce1.record(self.copy_stream)
                                self.copy_dma_events.append((ce0, ce1))
                            else:
                                self.gpu_slots[idx].buf.copy_(pin_slot.buf, non_blocking=True)
                            self.slot_copy_done[idx].record(self.copy_stream)
                            self._mark_pinned_slot_pending_copy(pin_slot)
                        self.bytes_h2d += EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                        t_c = time.perf_counter()
                        default_stream.wait_event(self.slot_copy_done[idx])
                        wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                        wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                        wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                        co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                        self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                        self.expert_compute_enqueue_s += time.perf_counter() - t_c

                if layer_saw_ooo:
                    self.exp15_layers_with_ooo += 1

                # Strictly canonical maybe_admit & event recording AFTER all m computes are enqueued
                t_adm = time.perf_counter()
                for idx in range(m):
                    _, eid, _, pin_s = miss_items[idx]
                    self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                    self.slot_compute_done[idx].record(default_stream)
                    self.free_pinned.append(pin_s)
                self.expert_compute_enqueue_s += time.perf_counter() - t_adm

            for kp in range(len(eids)):
                exp_acc_1d.add_(self.exp_slots_buf[kp])
        else:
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
                        slot = self._acquire_pinned_slot_syncfree()
                        ep = f"{p}.mlp.experts.{eid}"
                        fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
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
                    pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                    chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m

                    while pending_p:
                        t_io = time.perf_counter()
                        done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                        self.expert_io_wait_s += time.perf_counter() - t_io
                        for idx in sorted(pending_p.pop(f) for f in done_p):
                            eid, fut, pin_slot = miss_p[idx]
                            fut.result()
                            gslot = self.gpu_slots[idx]
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.slot_compute_done[idx])
                                self.gpu_slots[idx].buf.copy_(pin_slot.buf, non_blocking=True)
                                self.slot_copy_done[idx].record(self.copy_stream)
                                self._mark_pinned_slot_pending_copy(pin_slot)
                            self.bytes_h2d += EXPERT_TOTAL_BYTES
                            self.h2d_calls += 1
                            self.experts_loaded += 1

                            default_stream.wait_event(self.slot_copy_done[idx])
                            k_pos_t, tok_idx = torch.where(expert_mask[eid])
                            wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                            wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                            wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                            cur_in = h_mlp[tok_idx]
                            cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                            cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                            chunk_outs[idx] = (tok_idx, cur_out.to(exp_acc.dtype))

                    # Strict canonical index_add_ + maybe_admit order across misses 0..m-1
                    for idx in range(m):
                        eid, _, pin_s = miss_p[idx]
                        tok_idx, co_t = chunk_outs[idx]  # type: ignore[misc]
                        exp_acc.index_add_(0, tok_idx, co_t)
                        self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                        self.slot_compute_done[idx].record(default_stream)
                        self.free_pinned.append(pin_s)
                    del chunk_outs

        return residual + (exp_acc + se_out).view_as(residual)
