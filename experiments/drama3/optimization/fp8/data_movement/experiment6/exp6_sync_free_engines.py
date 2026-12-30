"""Experiment 6: Sync-Free Layer Pipelining Engines (Isolated Implementation).

Implements controlled synchronization-reduction candidates atop the untouched
Experiment 4B winning configuration (`VramCachedAsyncDrama3Engine`,
`adaptive_lfu cap=160`, all 40 dense layers in VRAM, CPU AudioDecoder,
`os.preadv` with `io_workers=2`, `prefetch_k=0`, `fadvise=none`):

  - CandidateAEngine: Unmodified Experiment 4B reference (`VramCachedAsyncDrama3Engine`)
    with zero-lock thread-local worker queue-wait / preadv timing capture.
  - CandidateBEngine: Candidate A + Per-Slot CUDA Event Synchronization ONLY.
    Replaces end-of-layer `slot_copy_done[(m-1)%2].synchronize()` in both Decode
    and Prefill with per-pinned-slot CUDA completion events across the existing
    24-slot pinned-memory pool.
  - CandidateCEngine: Candidate B + CPU-side `pos_int` tracking (eliminating
    the 30x per-frame `int(positions[0].item()) > 0` GPU->CPU syncs in
    `linear_attention` layers and the `position.cpu()` copy in `decode_frame`).

Note on Candidate D (`top_idx[0].tolist()` removal):
  Exact MoE routing cannot remove the GPU->CPU transfer of the 8 selected
  expert IDs because host-side `OnlineVramExpertCache` (`dict`/`Counter`) lookup
  and Linux `os.preadv(fd, [mv], off)` file-offset reads execute on CPU and
  strictly require knowing `eids` before reading/copying missing experts.
  Keeping `top_idx[0].tolist()` preserves 100% exact routing parity.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.inference import (
    CODEBOOK_TOP_K,
    Drama3State,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_TOTAL_BYTES,
    ExpertPinnedSlot,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import (
    ContiguousVramExpertView,
    VramCachedAsyncDrama3Engine,
)


def install_lockless_worker_telemetry(engine: VramCachedAsyncDrama3Engine) -> None:
    """Wrap executor.submit with zero-lock per-thread timing capture."""
    orig_submit = engine.executor.submit
    orig_read = engine.reader.read_expert_into_slot
    thread_records: dict[int, list[tuple[float, float]]] = {}
    thread_cpu_ns: dict[int, int] = {}

    def timed_worker(ep: str, slot: ExpertPinnedSlot, submit_ts: float) -> None:
        t_start = time.perf_counter()
        c0 = time.thread_time_ns()
        orig_read(ep, slot)
        c1 = time.thread_time_ns()
        t_end = time.perf_counter()
        tid = threading.get_ident()
        lst = thread_records.get(tid)
        if lst is None:
            lst = []
            thread_records[tid] = lst
        lst.append(((t_start - submit_ts) * 1000.0, (t_end - t_start) * 1000.0))
        thread_cpu_ns[tid] = thread_cpu_ns.get(tid, 0) + (c1 - c0)

    def wrapped_submit(fn, ep: str, slot: ExpertPinnedSlot) -> Future:
        return orig_submit(timed_worker, ep, slot, time.perf_counter())

    engine.executor.submit = wrapped_submit  # type: ignore[assignment]
    engine._exp6_thread_records = thread_records  # type: ignore[attr-defined]
    engine._exp6_thread_cpu_ns = thread_cpu_ns  # type: ignore[attr-defined]


def reset_lockless_worker_telemetry(engine: VramCachedAsyncDrama3Engine) -> None:
    for lst in engine._exp6_thread_records.values():  # type: ignore[attr-defined]
        lst.clear()
    engine._exp6_cpu_ns_base = sum(engine._exp6_thread_cpu_ns.values())  # type: ignore[attr-defined]


def collect_lockless_worker_telemetry(engine: VramCachedAsyncDrama3Engine) -> dict:
    q_waits: list[float] = []
    execs: list[float] = []
    for lst in engine._exp6_thread_records.values():  # type: ignore[attr-defined]
        for qw, ex in lst:
            q_waits.append(qw)
            execs.append(ex)
    cpu_ns = sum(engine._exp6_thread_cpu_ns.values()) - getattr(engine, "_exp6_cpu_ns_base", 0)  # type: ignore[attr-defined]
    return {"queue_waits_ms": q_waits, "io_execs_ms": execs, "worker_cpu_ms": cpu_ns / 1e6}


class CandidateAEngine(VramCachedAsyncDrama3Engine):
    """Configuration A: Exact Experiment 4B reference (`adaptive_lfu cap=160`)."""

    def __init__(self, model_dir: Path, audit_events: bool = False) -> None:
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=2740,
            io_workers=2,
            pinned_pool_size=24,
            cache_cap=160,
            cache_policy="adaptive_lfu",
            decay_every_frames=20,
        )
        self.audit_events = audit_events
        install_lockless_worker_telemetry(self)
        self.reset_exp6_stats()

    def reset_exp6_stats(self) -> None:
        self.pinned_slot_acquires = 0
        self.pinned_slot_ready_immediately = 0
        self.pinned_slot_sync_waits = 0
        self.pinned_slot_wait_s = 0.0
        self.positions_sync_s = 0.0
        self.top_idx_sync_s = 0.0
        self.end_layer_sync_s = 0.0
        self.audio_decoder_s = 0.0
        self.copy_dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        reset_lockless_worker_telemetry(self)

    @torch.no_grad()
    def forward_backbone_profiled(
        self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State, pos_int: int | None = None
    ) -> torch.Tensor:
        return self.forward_backbone(frames, positions, state)

    @torch.no_grad()
    def decode_frame_profiled(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        temperature: float,
        top_k: int,
        top_p: float,
        pos_int: int | None = None,
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        out = self.decode_frame(hidden_state, position, input_frame, ras_window, state, temperature, top_k, top_p)
        self.audio_decoder_s += time.perf_counter() - t0
        return out


class CandidateBEngine(CandidateAEngine):
    """Configuration B: Per-pinned-slot CUDA Event sync replacing global layer DMA sync."""

    def __init__(self, model_dir: Path, audit_events: bool = False) -> None:
        super().__init__(model_dir=model_dir, audit_events=audit_events)
        # Preserve exact 24-slot pool; track [CUDA Event, pending_dma_bool] per slot ID
        self._pin_state: dict[int, list] = {
            id(slot): [torch.cuda.Event(enable_timing=False), False] for slot in self.free_pinned
        }
        self._use_cpu_pos = False
        self._cur_decode_pos: int | None = None

    def _acquire_pinned_slot_syncfree(self) -> ExpertPinnedSlot:
        slot = self.free_pinned.popleft()
        self.pinned_slot_acquires += 1
        st = self._pin_state[id(slot)]
        if st[1]:
            ev: torch.cuda.Event = st[0]
            if ev.query():
                self.pinned_slot_ready_immediately += 1
            else:
                t0 = time.perf_counter()
                ev.synchronize()
                self.pinned_slot_wait_s += time.perf_counter() - t0
                self.pinned_slot_sync_waits += 1
            st[1] = False
        else:
            self.pinned_slot_ready_immediately += 1
        return slot

    def _mark_pinned_slot_pending_copy(self, slot: ExpertPinnedSlot) -> None:
        st = self._pin_state[id(slot)]
        st[0].record(self.copy_stream)
        st[1] = True

    @torch.no_grad()
    def forward_backbone_profiled(
        self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State, pos_int: int | None = None
    ) -> torch.Tensor:
        if self._use_cpu_pos and pos_int is not None:
            self._cur_decode_pos = pos_int
        else:
            self._cur_decode_pos = None
        try:
            return super().forward_backbone(frames, positions, state)
        finally:
            self._cur_decode_pos = None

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

            miss_items: list[tuple[int, int, Future, ExpertPinnedSlot]] = []
            for k_pos, eid in miss_eids:
                slot = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))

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
                fut0.result()
                self.expert_io_wait_s += time.perf_counter() - t_io
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(self.slot_compute_done[0])
                    if self.audit_events:
                        ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        ce0.record(self.copy_stream)
                        self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                        ce1.record(self.copy_stream)
                        self.copy_dma_events.append((ce0, ce1))
                    else:
                        self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                    self.slot_copy_done[0].record(self.copy_stream)
                    self._mark_pinned_slot_pending_copy(pin0)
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
                        fut_n.result()
                        self.expert_io_wait_s += time.perf_counter() - t_io2
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                            if self.audit_events:
                                ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                ce0.record(self.copy_stream)
                                self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                                ce1.record(self.copy_stream)
                                self.copy_dma_events.append((ce0, ce1))
                            else:
                                self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                            self.slot_copy_done[s_nxt].record(self.copy_stream)
                            self._mark_pinned_slot_pending_copy(pin_n)
                        self.bytes_h2d += EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                # Sync-free end of layer: return pinned slots with per-slot CUDA events attached
                # (slot_copy_done[(m-1)%2].synchronize() removed!)
                for _, _, _, pin_s in miss_items:
                    self.free_pinned.append(pin_s)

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
                    t_io = time.perf_counter()
                    miss_p[0][1].result()
                    self.expert_io_wait_s += time.perf_counter() - t_io
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[0])
                        self.gpu_slots[0].buf.copy_(miss_p[0][2].buf, non_blocking=True)
                        self.slot_copy_done[0].record(self.copy_stream)
                        self._mark_pinned_slot_pending_copy(miss_p[0][2])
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
                            miss_p[idx + 1][1].result()
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                                self.gpu_slots[s_nxt].buf.copy_(miss_p[idx + 1][2].buf, non_blocking=True)
                                self.slot_copy_done[s_nxt].record(self.copy_stream)
                                self._mark_pinned_slot_pending_copy(miss_p[idx + 1][2])
                            self.bytes_h2d += EXPERT_TOTAL_BYTES
                            self.h2d_calls += 1
                            self.experts_loaded += 1

                    # Sync-free end of prefill chunk as well
                    for _, _, pin_s in miss_p:
                        self.free_pinned.append(pin_s)

        return residual + (exp_acc + se_out).view_as(residual)

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._pin_state.clear()
        super().close()


class CandidateCEngine(CandidateBEngine):
    """Configuration C: Candidate B + CPU-side position tracking (`pos_int`)."""

    def __init__(self, model_dir: Path, audit_events: bool = False) -> None:
        super().__init__(model_dir=model_dir, audit_events=audit_events)
        self._use_cpu_pos = True

    @torch.no_grad()
    def decode_frame_profiled(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        temperature: float,
        top_k: int,
        top_p: float,
        pos_int: int | None = None,
    ) -> torch.Tensor:
        if pos_int is None:
            return super().decode_frame_profiled(
                hidden_state, position, input_frame, ras_window, state, temperature, top_k, top_p
            )
        t0 = time.perf_counter()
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
        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i,
                f"audio_decoder_mtp_shared.layers.{i}",
                "semantic_embedding.weight",
                h,
                cb0_d,
                label_is_sem,
                sh_in if i == 0 else None,
                pos,
                state,
            )
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                n_shared + r,
                f"audio_decoder_mtp.layers.{r}",
                "codebook_embedding.weight",
                h,
                codes[-1],
                label_is_sem,
                None,
                pos,
                state,
            )
            cb_logits = F.linear(h, self._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        res = torch.stack([main_d, *codes], dim=-1).to(self.device)
        self.audio_decoder_s += time.perf_counter() - t0
        return res
