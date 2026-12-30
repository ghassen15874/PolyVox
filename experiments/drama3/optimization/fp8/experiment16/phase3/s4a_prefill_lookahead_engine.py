"""Experiment 16 — Phase 3: Isolated S4_A Prefill Sliding Pinned-Pool Lookahead Engine.

Subclasses `PromotedDrama3Engine` without touching production code (`src/drama3_optimized_engine.py`).
Only changes Prefill (`seq_len > 1`) miss reading to overlap future-chunk CPU `preadv` reads
across the existing `pinned_pool_size=24` buffer pool (`io_workers=4`, `n_miss_slots=8`),
while preserving strict canonical order for H2D copies, dequantization, SwiGLU, `index_add_`,
Adaptive LFU cache `lookup()` / `maybe_admit()` / `step_counter` / `last_used`, and leaving
AR Decode (`seq_len == 1`) 100% identical to `PromotedDrama3Engine`.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine  # noqa: E402
from src.inference import (  # noqa: E402
    Drama3State,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    torch_chunk_gated_delta_rule,
)
from experiments.optimization.async_io.direct_pread_async_engine import (  # noqa: E402
    EXPERT_TOTAL_BYTES,
    ExpertPinnedSlot,
)


class Exp16S4APrefillEngine(PromotedDrama3Engine):
    """Isolated S4_A experimental engine with Prefill cross-chunk pinned lookahead."""

    def __init__(
        self,
        model_dir: Path,
        io_workers: int = 4,
        pinned_pool_size: int = 24,
        cache_cap: int = 160,
        audit_events: bool = False,
        audit_invariants: bool = False,
        instrument_prefill_io: bool = False,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            io_workers=io_workers,
            pinned_pool_size=pinned_pool_size,
            cache_cap=cache_cap,
            audit_events=audit_events,
        )
        self.audit_invariants = audit_invariants
        self.instrument_prefill_io = instrument_prefill_io
        self._total_pinned_pool = len(self.free_pinned)
        self.s4a_max_pinned_in_use = 0
        self.s4a_prefill_lookahead_submitted = 0
        self.s4a_prefill_chunks = 0
        self.s4a_prefill_miss_units = 0
        self.s4a_prefill_io_records: list[dict] = []

    def _resident_cache_keys(self):
        policy = self.vram_cache.policy
        if policy == "adaptive_lfu":
            return self.vram_cache.lfu_map
        if policy == "lru":
            return self.vram_cache.lru_map
        return ()

    def _try_acquire_ready_pinned_nonblocking(self) -> ExpertPinnedSlot | None:
        """Pop the first free pinned slot whose prior H2D DMA has already completed."""
        n_free = len(self.free_pinned)
        for _ in range(n_free):
            slot = self.free_pinned[0]
            st = self._pin_state[id(slot)]
            if (not st[1]) or st[0].query():
                self.free_pinned.popleft()
                self.pinned_slot_acquires += 1
                self.pinned_slot_ready_immediately += 1
                st[1] = False
                return slot
            # Rotate non-ready slot to back so older completed DMAs can be inspected
            self.free_pinned.rotate(-1)
        return None

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if x.shape[1] == 1:
            # Preserve AR Decode execution 100% identically in PromotedDrama3Engine
            return super()._run_backbone_layer(lid, x, positions, state)

        # ---- Prefill (seq_len > 1): identical dense/attention/router/shared_expert math ----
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
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=True)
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

        expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
        hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        chunk_sz = self.n_miss_slots
        chunks = [hit_experts[c_start : c_start + chunk_sz] for c_start in range(0, len(hit_experts), chunk_sz)]
        self.s4a_prefill_chunks += len(chunks)

        # Read-only cache snapshot before chunk 0: identifies exact misses without mutating
        # step_counter, freq, last_used, hits, or misses.
        resident_keys = self._resident_cache_keys()
        plan: deque[tuple[int, int]] = deque(
            (ci, eid)
            for ci, chunk_eids in enumerate(chunks)
            for eid in chunk_eids
            if (lid, eid) not in resident_keys
        )

        # Single-ownership state for this layer invocation:
        # owned_slots[id(slot)] = (slot, future_while_preadv_running_or_None)
        owned_slots: dict[int, tuple[ExpertPinnedSlot, Future | None]] = {}
        prefetched: dict[tuple[int, int], tuple[Future, ExpertPinnedSlot, dict | None]] = {}
        pool_cap = self._total_pinned_pool
        has_pre_resident = any((lid, eid) in resident_keys for eid in hit_experts)
        eff_pool_cap = min(pool_cap, chunk_sz) if has_pre_resident else pool_cap
        layer_io_t0 = time.perf_counter() if self.instrument_prefill_io else 0.0
        layer_io_spans: list[tuple[float, float]] = []

        def release_slot_once(pin_s: ExpertPinnedSlot) -> None:
            sid = id(pin_s)
            if self.audit_invariants:
                assert sid in owned_slots, f"Slot double-release or unowned release: {sid}"
            owned_slots.pop(sid, None)
            self.free_pinned.append(pin_s)

        def submit_prefetch(ci: int, eid: int, blocking: bool, cur_ci: int) -> bool:
            if (ci, eid) in prefetched:
                return True
            if blocking:
                slot = self._acquire_pinned_slot_syncfree()
            else:
                slot = self._try_acquire_ready_pinned_nonblocking()
                if slot is None:
                    return False

            sid = id(slot)
            if self.audit_invariants:
                assert sid not in owned_slots, f"Pinned slot {sid} acquired while still owned"
                assert not self._pin_state[sid][1], f"Pinned slot {sid} reused before prior H2D DMA cleared"
                assert len(owned_slots) + 1 <= pool_cap, f"Pinned pool overflow: {len(owned_slots)+1} > {pool_cap}"

            ep = f"{p}.mlp.experts.{eid}"
            io_rec = None
            try:
                if self.instrument_prefill_io:
                    io_rec = {"lid": lid, "ci": ci, "eid": eid, "sub_t": time.perf_counter(), "st_t": 0.0, "en_t": 0.0}

                    def _timed_read() -> None:
                        io_rec["st_t"] = time.perf_counter()
                        self.reader.read_expert_into_slot(ep, slot)
                        io_rec["en_t"] = time.perf_counter()

                    fut = ThreadPoolExecutor.submit(self.executor, _timed_read)
                else:
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
            except BaseException:
                self.free_pinned.append(slot)
                raise

            owned_slots[sid] = (slot, fut)
            if len(owned_slots) > self.s4a_max_pinned_in_use:
                self.s4a_max_pinned_in_use = len(owned_slots)
            if ci > cur_ci:
                self.s4a_prefill_lookahead_submitted += 1
            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
            prefetched[(ci, eid)] = (fut, slot, io_rec)
            return True

        def pump_lookahead(cur_ci: int) -> None:
            while plan and len(owned_slots) < eff_pool_cap:
                next_ci, next_eid = plan[0]
                # Blocking only if the item belongs to the current chunk (never stall CPU on future chunks)
                blocking = next_ci <= cur_ci
                if not submit_prefetch(next_ci, next_eid, blocking=blocking, cur_ci=cur_ci):
                    break
                plan.popleft()

        try:
            for ci, chunk_eids in enumerate(chunks):
                # Ensure lookahead up to pool_cap (blocking only for current chunk misses if needed)
                pump_lookahead(ci)

                cached_p = []
                miss_p = []
                for eid in chunk_eids:
                    # Canonical Adaptive LFU / LRU lookup in exact original order
                    view = self.vram_cache.lookup((lid, eid))
                    if view is not None:
                        cached_p.append((eid, view))
                        # Defensive safeguard if a resident entry had somehow been prefetched: never leak
                        leftover = prefetched.pop((ci, eid), None)
                        if leftover is not None:
                            f_left, s_left, _ = leftover
                            if not f_left.cancel():
                                try:
                                    f_left.result()
                                except BaseException:
                                    pass
                            release_slot_once(s_left)
                    else:
                        pf_item = prefetched.pop((ci, eid), None)
                        if pf_item is None:
                            # Remove from plan if present and submit immediately
                            if (ci, eid) in plan:
                                plan.remove((ci, eid))
                            assert submit_prefetch(ci, eid, blocking=True, cur_ci=ci)
                            pf_item = prefetched.pop((ci, eid))
                        miss_p.append((eid, pf_item[0], pf_item[1], pf_item[2]))

                # Pump again after consuming any current chunk items (if free slots remain)
                pump_lookahead(ci)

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
                    self.s4a_prefill_miss_units += 1
                    pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                    chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m

                    while pending_p:
                        t_io = time.perf_counter()
                        done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                        self.expert_io_wait_s += time.perf_counter() - t_io
                        for idx in sorted(pending_p.pop(f) for f in done_p):
                            eid, fut, pin_slot, io_rec = miss_p[idx]
                            fut.result()
                            # Future completed successfully; CPU now transitions pin_slot from worker -> H2D
                            if id(pin_slot) in owned_slots:
                                owned_slots[id(pin_slot)] = (pin_slot, None)
                            if io_rec is not None:
                                layer_io_spans.append((io_rec["st_t"], io_rec["en_t"]))

                            gslot = self.gpu_slots[idx]
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.slot_compute_done[idx])
                                if self.audit_events:
                                    ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                    ce0.record(self.copy_stream)
                                    gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                    ce1.record(self.copy_stream)
                                    self.prefill_copy_dma_events.append((ce0, ce1))
                                else:
                                    gslot.buf.copy_(pin_slot.buf, non_blocking=True)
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

                        # Non-blocking top-up if any previously-released DMA slot finished while waiting
                        if plan and len(owned_slots) < eff_pool_cap:
                            pump_lookahead(ci)

                    # Strict canonical chunk index order for FP accumulation, cache admission, & slot release
                    for idx in range(m):
                        eid, _, pin_s, _ = miss_p[idx]
                        tok_idx, co_t = chunk_outs[idx]  # type: ignore[misc]
                        exp_acc.index_add_(0, tok_idx, co_t)
                        self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                        self.slot_compute_done[idx].record(default_stream)
                        release_slot_once(pin_s)
                    del chunk_outs
        finally:
            # Exception/cancellation cleanup: cancel any queued prefetches and wait on already-running
            # futures before returning their pinned slots to free_pinned so no worker writes after release.
            for _, (f_rem, s_rem, _) in prefetched.items():
                if not f_rem.cancel():
                    try:
                        f_rem.result()
                    except BaseException:
                        pass
                if id(s_rem) in owned_slots:
                    release_slot_once(s_rem)
            prefetched.clear()

            for sid in list(owned_slots.keys()):
                s_rem, f_rem = owned_slots[sid]
                if f_rem is not None and not f_rem.done():
                    if not f_rem.cancel():
                        try:
                            f_rem.result()
                        except BaseException:
                            pass
                release_slot_once(s_rem)

            if self.audit_invariants:
                assert len(owned_slots) == 0, f"Pinned slot leak in layer {lid}: {len(owned_slots)} still owned"
                assert len(self.free_pinned) == pool_cap, (
                    f"Pinned pool count mismatch after layer {lid}: {len(self.free_pinned)} != {pool_cap}"
                )

        if self.instrument_prefill_io and layer_io_spans:
            self.s4a_prefill_io_records.append({"lid": lid, "t0": layer_io_t0, "spans": layer_io_spans})

        return residual + (exp_acc + se_out).view_as(residual)
