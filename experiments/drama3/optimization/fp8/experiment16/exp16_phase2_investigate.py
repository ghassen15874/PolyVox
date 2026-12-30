"""Experiment 16 — Phase 2: Read-Only Expert I/O Scheduling & Concurrency Investigation.

Profiles `PromotedDrama3Engine` (`src/drama3_optimized_engine.py`) without modifying any
production code, runtime settings, worker counts, or cache capacity.

Captures fine-grained calibrated CPU/Worker/H2D/GPU timelines (Investigations A & B),
full host/swap/page-cache telemetry (Investigation D), and executes trace-driven offline
scheduling counterfactual simulations preserving canonical numerical order (Investigation C).
"""

from __future__ import annotations

import gc
import hashlib
import heapq
import json
import os
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP16_DIR = REPO_ROOT / "experiments" / "optimization" / "experiment16"
RUN_DIR = EXP16_DIR / "runs_phase2"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
PROMPT_TEXT = "Hello world!"

sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {"reads": int(parts[3]), "sectors": int(parts[5]), "io_ms": int(parts[12])}
    return {"reads": 0, "sectors": 0, "io_ms": 0}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    return {
        "reads": max(0, b["reads"] - a["reads"]),
        "read_mib": (max(0, b["sectors"] - a["sectors"]) * 512.0) / (1024.0 ** 2),
        "io_busy_ms": max(0, b["io_ms"] - a["io_ms"]),
    }


def read_vmstat_subset() -> dict[str, int]:
    keys = {"pgfault", "pgmajfault", "pswpin", "pswpout", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in keys:
            out[k] = int(v)
    return out


def diff_dict(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in a}


def stats_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "min": 0.0, "p10": 0.0, "median": 0.0, "mean": 0.0, "std": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr, ddof=1)), 3) if arr.size > 1 else 0.0,
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def union_intervals_ms(spans: list[tuple[float, float]]) -> float:
    valid = sorted((a, b) for a, b in spans if b > a)
    if not valid:
        return 0.0
    tot = 0.0
    cs, ce = valid[0]
    for s, e in valid[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            tot += ce - cs
            cs, ce = s, e
    tot += ce - cs
    return tot


def intersect_intervals_ms(a_spans: list[tuple[float, float]], b_spans: list[tuple[float, float]]) -> float:
    """Measure exact duration where union(a_spans) overlaps union(b_spans)."""
    def merge(sp: list[tuple[float, float]]) -> list[tuple[float, float]]:
        v = sorted((x, y) for x, y in sp if y > x)
        if not v:
            return []
        res = [list(v[0])]
        for s, e in v[1:]:
            if s <= res[-1][1]:
                if e > res[-1][1]:
                    res[-1][1] = e
            else:
                res.append([s, e])
        return [(x, y) for x, y in res]

    ma, mb = merge(a_spans), merge(b_spans)
    i, j, ov = 0, 0, 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            ov += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return ov


def run_traced_pass(tag: str) -> dict:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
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
    from experiments.optimization.async_io.direct_pread_async_engine import EXPERT_TOTAL_BYTES
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

    apply_accepted_cpu_runtime()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    proc = psutil.Process()

    class Phase2TracedEngine(PromotedDrama3Engine):
        def __init__(self, model_dir: Path) -> None:
            super().__init__(model_dir=model_dir, audit_events=False)
            self._phase = "prefill"
            self._fidx = -1
            self._ref_ev: torch.cuda.Event | None = None
            self._ref_cpu_t: float = 0.0
            self.unit_records: list[dict] = []  # one entry per miss-batch (decode layer or prefill chunk)

        def start_calibrated_unit_window(self) -> None:
            torch.cuda.synchronize(self.device)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(self.device))
            self._ref_ev = ev
            self._ref_cpu_t = time.perf_counter()

        @torch.no_grad()
        def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
            if self._ref_ev is None or self._phase == "frame0":
                return super()._run_backbone_layer(lid, x, positions, state)

            default_stream = torch.cuda.current_stream(self.device)
            t_layer0 = time.perf_counter()
            ev_dense0 = torch.cuda.Event(enable_timing=True)
            ev_dense1 = torch.cuda.Event(enable_timing=True)
            ev_dense0.record(default_stream)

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
                pos_gt0 = (seq_len == 1) and (self._cur_decode_pos > 0 if self._cur_decode_pos is not None else int(positions[0].item()) > 0)
                if pos_gt0:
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
                n_heads, n_kv, hd = self.tc["num_attention_heads"], self.tc["num_key_value_heads"], self.tc["head_dim"]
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
            ev_dense1.record(default_stream)

            exp_acc = torch.zeros_like(h_mlp)

            def submit_timed_miss(ep: str, slot):
                submit_t = time.perf_counter()
                info = {"ep": ep, "submit_t": submit_t, "start_t": 0.0, "end_t": 0.0, "tid": 0, "seq": -1}

                def run_job():
                    st = time.perf_counter()
                    info["start_t"] = st
                    info["tid"] = threading.get_ident()
                    self.reader.read_expert_into_slot(ep, slot)
                    info["end_t"] = time.perf_counter()

                fut = ThreadPoolExecutor.submit(self.executor, run_job)
                return fut, info

            if seq_len == 1:
                tt0 = time.perf_counter()
                eids = top_idx[0].tolist()
                tt1 = time.perf_counter()
                self.top_idx_sync_s += tt1 - tt0

                top_w_1d, h_mlp_1d, exp_acc_1d = top_w[0], h_mlp[0], exp_acc[0]
                cached_items, miss_eids = [], []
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
                    fut, info = submit_timed_miss(ep, slot)
                    self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                    miss_items.append((k_pos, eid, fut, slot, info))

                hit_gpu_spans = []
                cur_in_1 = h_mlp_1d.unsqueeze(0)
                if cached_items:
                    he0, he1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    he0.record(default_stream)
                    for k_pos, _, view in cached_items:
                        wg = dequantize_fp8_blockwise(view.gw, view.gs)
                        wu = dequantize_fp8_blockwise(view.uw, view.us)
                        wd = dequantize_fp8_blockwise(view.dw, view.ds)
                        co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                        self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                    he1.record(default_stream)
                    hit_gpu_spans.append((he0, he1))

                m = len(miss_items)
                miss_traces = []
                if m > 0:
                    pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
                    completion_rank = 0
                    while pending:
                        done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                        for idx in sorted(pending.pop(f) for f in done):
                            k_pos, eid, fut, pin_slot, info = miss_items[idx]
                            fut.result()
                            t_h2d_sub = time.perf_counter()
                            gslot = self.gpu_slots[idx]
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.slot_compute_done[idx])
                                ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                ce0.record(self.copy_stream)
                                gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                ce1.record(self.copy_stream)
                                self.slot_copy_done[idx].record(self.copy_stream)
                                self._mark_pinned_slot_pending_copy(pin_slot)
                            self.bytes_h2d += EXPERT_TOTAL_BYTES
                            self.h2d_calls += 1
                            self.experts_loaded += 1

                            me0, me1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            default_stream.wait_event(self.slot_copy_done[idx])
                            me0.record(default_stream)
                            wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                            wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                            wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                            co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                            self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                            me1.record(default_stream)

                            miss_traces.append(
                                {
                                    "submit_idx": idx,
                                    "comp_rank": completion_rank,
                                    "k_pos": k_pos,
                                    "eid": eid,
                                    "shard": self.reader.weight_map[f"{p}.mlp.experts.{eid}.gate_proj.weight"],
                                    "info": info,
                                    "t_h2d_submit": t_h2d_sub,
                                    "ce0": ce0,
                                    "ce1": ce1,
                                    "me0": me0,
                                    "me1": me1,
                                }
                            )
                            completion_rank += 1

                    for idx in range(m):
                        _, eid, _, pin_s, _ = miss_items[idx]
                        self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                        self.slot_compute_done[idx].record(default_stream)
                        self.free_pinned.append(pin_s)

                for kp in range(len(eids)):
                    exp_acc_1d.add_(self.exp_slots_buf[kp])

                self.unit_records.append(
                    {
                        "phase": self._phase,
                        "frame_idx": self._fidx,
                        "lid": lid,
                        "chunk_idx": 0,
                        "hits": len(cached_items),
                        "misses": m,
                        "t_layer_start": t_layer0,
                        "t_layer_end": time.perf_counter(),
                        "top_sync_ms": (tt1 - tt0) * 1000.0,
                        "ev_dense0": ev_dense0,
                        "ev_dense1": ev_dense1,
                        "hit_gpu_spans": hit_gpu_spans,
                        "miss_traces": miss_traces,
                    }
                )
            else:
                expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
                hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                chunk_sz = self.n_miss_slots
                for ch_i, c_start in enumerate(range(0, len(hit_experts), chunk_sz)):
                    chunk_eids = hit_experts[c_start : c_start + chunk_sz]
                    cached_p, miss_p = [], []
                    for eid in chunk_eids:
                        view = self.vram_cache.lookup((lid, eid))
                        if view is not None:
                            cached_p.append((eid, view))
                        else:
                            slot = self._acquire_pinned_slot_syncfree()
                            ep = f"{p}.mlp.experts.{eid}"
                            fut, info = submit_timed_miss(ep, slot)
                            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                            miss_p.append((eid, fut, slot, info))

                    hit_gpu_spans = []
                    for eid, view in cached_p:
                        he0, he1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        he0.record(default_stream)
                        k_pos_t, tok_idx = torch.where(expert_mask[eid])
                        wg = dequantize_fp8_blockwise(view.gw, view.gs)
                        wu = dequantize_fp8_blockwise(view.uw, view.us)
                        wd = dequantize_fp8_blockwise(view.dw, view.ds)
                        cur_in = h_mlp[tok_idx]
                        cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd) * top_w[tok_idx, k_pos_t, None]
                        exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                        he1.record(default_stream)
                        hit_gpu_spans.append((he0, he1))
                        del cur_out

                    m = len(miss_p)
                    miss_traces = []
                    if m > 0:
                        pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                        chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m
                        completion_rank = 0
                        while pending_p:
                            done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                            for idx in sorted(pending_p.pop(f) for f in done_p):
                                eid, fut, pin_slot, info = miss_p[idx]
                                fut.result()
                                t_h2d_sub = time.perf_counter()
                                gslot = self.gpu_slots[idx]
                                with torch.cuda.stream(self.copy_stream):
                                    self.copy_stream.wait_event(self.slot_compute_done[idx])
                                    ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                    ce0.record(self.copy_stream)
                                    gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                    ce1.record(self.copy_stream)
                                    self.slot_copy_done[idx].record(self.copy_stream)
                                    self._mark_pinned_slot_pending_copy(pin_slot)
                                self.bytes_h2d += EXPERT_TOTAL_BYTES
                                self.h2d_calls += 1
                                self.experts_loaded += 1

                                me0, me1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                default_stream.wait_event(self.slot_copy_done[idx])
                                me0.record(default_stream)
                                k_pos_t, tok_idx = torch.where(expert_mask[eid])
                                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                                cur_in = h_mlp[tok_idx]
                                cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd) * top_w[tok_idx, k_pos_t, None]
                                chunk_outs[idx] = (tok_idx, cur_out.to(exp_acc.dtype))
                                me1.record(default_stream)

                                miss_traces.append(
                                    {
                                        "submit_idx": idx,
                                        "comp_rank": completion_rank,
                                        "k_pos": 0,
                                        "eid": eid,
                                        "shard": self.reader.weight_map[f"{p}.mlp.experts.{eid}.gate_proj.weight"],
                                        "info": info,
                                        "t_h2d_submit": t_h2d_sub,
                                        "ce0": ce0,
                                        "ce1": ce1,
                                        "me0": me0,
                                        "me1": me1,
                                    }
                                )
                                completion_rank += 1

                        for idx in range(m):
                            eid, _, pin_s, _ = miss_p[idx]
                            tok_idx, co_t = chunk_outs[idx]  # type: ignore[misc]
                            exp_acc.index_add_(0, tok_idx, co_t)
                            self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                            self.slot_compute_done[idx].record(default_stream)
                            self.free_pinned.append(pin_s)
                        del chunk_outs

                    self.unit_records.append(
                        {
                            "phase": self._phase,
                            "frame_idx": -1,
                            "lid": lid,
                            "chunk_idx": ch_i,
                            "hits": len(cached_p),
                            "misses": m,
                            "t_layer_start": t_layer0,
                            "t_layer_end": time.perf_counter(),
                            "top_sync_ms": 0.0,
                            "ev_dense0": ev_dense0 if ch_i == 0 else None,
                            "ev_dense1": ev_dense1 if ch_i == 0 else None,
                            "hit_gpu_spans": hit_gpu_spans,
                            "miss_traces": miss_traces,
                        }
                    )

            return residual + (exp_acc + se_out).view_as(residual)

    def harvest_phase_units(eng: Phase2TracedEngine) -> tuple[list[dict], dict]:
        """Resolve all CUDA Events and CPU timestamps into ms relative to calibrated frame/phase start."""
        ref_ev = eng._ref_ev
        ref_t = eng._ref_cpu_t
        assert ref_ev is not None
        units_out = []
        all_io_spans: list[tuple[float, float]] = []
        all_gpu_spans: list[tuple[float, float]] = []
        all_dma_spans: list[tuple[float, float]] = []

        for u in eng.unit_records:
            d0 = ref_ev.elapsed_time(u["ev_dense0"]) if u["ev_dense0"] is not None else None
            d1 = ref_ev.elapsed_time(u["ev_dense1"]) if u["ev_dense1"] is not None else None
            if d0 is not None and d1 is not None:
                all_gpu_spans.append((d0, d1))
            for ha, hb in u["hit_gpu_spans"]:
                s, e = ref_ev.elapsed_time(ha), ref_ev.elapsed_time(hb)
                all_gpu_spans.append((s, e))

            misses_out = []
            for mt in u["miss_traces"]:
                info = mt["info"]
                sub_rel = (info["submit_t"] - ref_t) * 1000.0
                st_rel = (info["start_t"] - ref_t) * 1000.0
                end_rel = (info["end_t"] - ref_t) * 1000.0
                h2d_sub_rel = (mt["t_h2d_submit"] - ref_t) * 1000.0
                dma_s, dma_e = ref_ev.elapsed_time(mt["ce0"]), ref_ev.elapsed_time(mt["ce1"])
                gpu_s, gpu_e = ref_ev.elapsed_time(mt["me0"]), ref_ev.elapsed_time(mt["me1"])
                all_io_spans.append((st_rel, end_rel))
                all_dma_spans.append((dma_s, dma_e))
                all_gpu_spans.append((gpu_s, gpu_e))

                misses_out.append(
                    {
                        "submit_idx": mt["submit_idx"],
                        "comp_rank": mt["comp_rank"],
                        "eid": mt["eid"],
                        "shard": mt["shard"],
                        "tid": info["tid"],
                        "submit_rel_ms": sub_rel,
                        "worker_start_rel_ms": st_rel,
                        "worker_end_rel_ms": end_rel,
                        "h2d_submit_rel_ms": h2d_sub_rel,
                        "dma_start_rel_ms": dma_s,
                        "dma_end_rel_ms": dma_e,
                        "gpu_comp_start_rel_ms": gpu_s,
                        "gpu_comp_end_rel_ms": gpu_e,
                        "queue_wait_ms": st_rel - sub_rel,
                        "preadv_exec_ms": end_rel - st_rel,
                        "fut_done_to_h2d_submit_ms": h2d_sub_rel - end_rel,
                        "h2d_dma_ms": dma_e - dma_s,
                        "gpu_comp_ms": gpu_e - gpu_s,
                        "gpu_wait_for_miss_ms": max(0.0, dma_e - max(d1 if d1 is not None else gpu_s, h2d_sub_rel)),
                    }
                )

            units_out.append(
                {
                    "phase": u["phase"],
                    "frame_idx": u["frame_idx"],
                    "lid": u["lid"],
                    "chunk_idx": u["chunk_idx"],
                    "hits": u["hits"],
                    "misses": u["misses"],
                    "layer_start_rel_ms": (u["t_layer_start"] - ref_t) * 1000.0,
                    "layer_end_rel_ms": (u["t_layer_end"] - ref_t) * 1000.0,
                    "top_sync_ms": u["top_sync_ms"],
                    "dense_start_rel_ms": d0,
                    "dense_end_rel_ms": d1,
                    "misses_out": misses_out,
                }
            )

        eng.unit_records.clear()
        io_u = union_intervals_ms(all_io_spans)
        gpu_u = union_intervals_ms(all_gpu_spans)
        dma_u = union_intervals_ms(all_dma_spans)
        ov_io_gpu = intersect_intervals_ms(all_io_spans, all_gpu_spans)
        ov_io_dma = intersect_intervals_ms(all_io_spans, all_dma_spans)
        ov_dma_gpu = intersect_intervals_ms(all_dma_spans, all_gpu_spans)
        return units_out, {
            "io_union_ms": io_u,
            "default_gpu_union_ms": gpu_u,
            "copy_dma_union_ms": dma_u,
            "overlap_io_and_gpu_ms": ov_io_gpu,
            "overlap_io_and_dma_ms": ov_io_dma,
            "overlap_dma_and_gpu_ms": ov_dma_gpu,
            "io_exposed_while_gpu_idle_ms": io_u - ov_io_gpu,
        }

    engine = Phase2TracedEngine(MODEL_DIR)
    mi_start = read_meminfo()
    vm_start = read_vmstat_subset()
    dk_pf0 = read_diskstats()

    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)

    # Prefill trace
    engine._phase = "prefill"
    engine.start_calibrated_unit_window()
    t_pf0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    prefill_bb_ms = (time.perf_counter() - t_pf0) * 1000.0
    dk_pf1 = read_diskstats()
    vm_pf1 = read_vmstat_subset()
    mi_pf1 = read_meminfo()
    pf_units, pf_overlaps = harvest_phase_units(engine)

    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    vm_tw1 = read_vmstat_subset()
    mi_tw1 = read_meminfo()

    engine._phase = "frame0"
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_promoted_stats(clear_prefill=False)

    # AR trace (all 29 frames!)
    engine._phase = "decode"
    dk_ar0 = read_diskstats()
    vm_ar0 = read_vmstat_subset()
    generated = []
    ar_units_all: list[dict] = []
    ar_frame_overlaps: list[dict] = []
    ar_frame_wall_ms: list[float] = []
    pos = n_prompt

    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        engine._fidx = fidx
        engine.start_calibrated_unit_window()
        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
        torch.cuda.synchronize(engine.device)
        ar_frame_wall_ms.append((time.perf_counter() - tf0) * 1000.0)

        f_units, f_ov = harvest_phase_units(engine)
        ar_units_all.extend(f_units)
        ar_frame_overlaps.append({"frame_idx": fidx, "frame_wall_ms": round(ar_frame_wall_ms[-1], 3), **f_ov})
        pos += 1

    dk_ar1 = read_diskstats()
    vm_ar1 = read_vmstat_subset()
    mi_ar1 = read_meminfo()
    peak_rss_mib = proc.memory_info().rss / (1024.0 ** 2)

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    wav_path = RUN_DIR / f"{tag}.wav"
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    codec, _, _, _ = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    sf.write(str(wav_path), audio, int(codec.sample_rate))
    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    ref_sha = sha256_file(DATA_DIR / "step4b_160_hello.wav")
    cur_sha = sha256_file(wav_path)

    return {
        "tag": tag,
        "parity": {
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "wav_sha256_exact": cur_sha == ref_sha,
        },
        "prefill_bb_ms": round(prefill_bb_ms, 3),
        "prefill_overlaps": pf_overlaps,
        "prefill_units": pf_units,
        "ar_frame_wall_ms": stats_summary(ar_frame_wall_ms),
        "ar_overlaps": ar_frame_overlaps,
        "ar_units": ar_units_all,
        "memory_and_nvme": {
            "peak_rss_mib": round(peak_rss_mib, 2),
            "mem_start": {k: round(v, 1) for k, v in mi_start.items()},
            "mem_post_prefill_bb": {k: round(v, 1) for k, v in mi_pf1.items()},
            "mem_post_prefill_tower": {k: round(v, 1) for k, v in mi_tw1.items()},
            "mem_post_ar": {k: round(v, 1) for k, v in mi_ar1.items()},
            "vmstat_prefill_bb": diff_dict(vm_start, vm_pf1),
            "vmstat_prefill_tower": diff_dict(vm_pf1, vm_tw1),
            "vmstat_ar": diff_dict(vm_ar0, vm_ar1),
            "nvme_prefill_bb": diff_diskstats(dk_pf0, dk_pf1),
            "nvme_ar": diff_diskstats(dk_ar0, dk_ar1),
        },
    }


def analyze_and_simulate(trace_data: dict) -> dict:
    """Investigations A, B, and C (offline counterfactual scheduling simulations)."""
    def summarize_misses(units: list[dict], phase_name: str) -> dict:
        all_m = [mt for u in units for mt in u["misses_out"]]
        q_waits = [m["queue_wait_ms"] for m in all_m]
        execs = [m["preadv_exec_ms"] for m in all_m]
        wake_to_sub = [m["fut_done_to_h2d_submit_ms"] for m in all_m]
        dmas = [m["h2d_dma_ms"] for m in all_m]
        gpu_waits = [m["gpu_wait_for_miss_ms"] for m in all_m]
        gpu_comps = [m["gpu_comp_ms"] for m in all_m]

        # Scheduling stats (Inv B)
        ooo_units = 0
        ooo_before0 = 0
        start_reorders = 0
        comp_reorders = 0
        unit_spreads = []
        final_expert_waits = []
        queue_depths = [u["misses"] for u in units if u["misses"] > 0]
        by_shard: dict[str, list[float]] = {}
        by_layer: dict[int, list[float]] = {}
        inter_unit_io_gaps_ms = []

        last_io_end = None
        prev_fidx = None
        for u in units:
            ms = u["misses_out"]
            if not ms:
                continue
            by_sub = sorted(ms, key=lambda x: x["submit_idx"])
            by_st = sorted(ms, key=lambda x: x["worker_start_rel_ms"])
            by_end = sorted(ms, key=lambda x: x["worker_end_rel_ms"])
            if [x["submit_idx"] for x in by_st] != [x["submit_idx"] for x in by_sub]:
                start_reorders += 1
            if [x["submit_idx"] for x in by_end] != [x["submit_idx"] for x in by_sub]:
                comp_reorders += 1
            # Count dispatched before idx0 completed
            idx0_rank = by_sub[0]["comp_rank"]
            early_cnt = sum(1 for x in by_sub[1:] if x["comp_rank"] < idx0_rank)
            if early_cnt > 0:
                ooo_units += 1
                ooo_before0 += early_cnt

            unit_spreads.append(max(x["worker_end_rel_ms"] for x in ms) - min(x["worker_end_rel_ms"] for x in ms))
            first_sub = min(x["submit_rel_ms"] for x in ms)
            last_end = max(x["worker_end_rel_ms"] for x in ms)
            final_expert_waits.append(last_end - first_sub)

            if last_io_end is not None and u["frame_idx"] == prev_fidx:
                gap = min(x["worker_start_rel_ms"] for x in ms) - last_io_end
                if gap > 0:
                    inter_unit_io_gaps_ms.append(gap)
            last_io_end = last_end
            prev_fidx = u["frame_idx"]

            for x in ms:
                by_shard.setdefault(x["shard"], []).append(x["preadv_exec_ms"])
                by_layer.setdefault(u["lid"], []).append(x["preadv_exec_ms"])

        # Top slowest shards & layers
        slow_shards = sorted(
            ((k, len(v), round(float(np.mean(v)), 3), round(float(np.percentile(v, 95)), 3)) for k, v in by_shard.items()),
            key=lambda z: z[2],
            reverse=True,
        )
        slow_layers = sorted(
            ((lid, len(v), round(float(np.mean(v)), 3), round(float(np.percentile(v, 95)), 3)) for lid, v in by_layer.items()),
            key=lambda z: z[2],
            reverse=True,
        )

        # Trace-driven offline scheduling simulations (Inv C) preserving EXACT expert requests + canonical order
        ex_arr = np.array(execs, dtype=np.float64)
        os_hit_cnt = int((ex_arr < 2.0).sum())
        mid_cnt = int(((ex_arr >= 2.0) & (ex_arr < 8.0)).sum())
        nvme_cnt = int((ex_arr >= 8.0).sum())
        rank0_lags = [m["fut_done_to_h2d_submit_ms"] for m in all_m if m["comp_rank"] == 0]
        rank_gt0_lags = [m["fut_done_to_h2d_submit_ms"] for m in all_m if m["comp_rank"] > 0]

        def sim_unit_workers(execs_list: list[float], ooo_dispatch: bool, worker_order: str, n_workers: int = 4, dma_ms_list: list[float] | None = None, gpu_ms_list: list[float] | None = None) -> tuple[float, float]:
            # Simulates worker makespan and unit makespan from first miss submit until final miss GPU compute completes
            m_n = len(execs_list)
            indices = list(range(m_n))
            if worker_order == "lpt":
                indices.sort(key=lambda i: execs_list[i], reverse=True)
            elif worker_order == "spt":
                indices.sort(key=lambda i: execs_list[i])

            worker_free = [0.0] * n_workers
            done_times = [0.0] * m_n
            for i in indices:
                w = int(np.argmin(worker_free))
                st = worker_free[w]
                en = st + execs_list[i]
                worker_free[w] = en
                done_times[i] = en

            # Wakeup & H2D + GPU compute serialization
            if ooo_dispatch:
                order = sorted(range(m_n), key=lambda i: done_times[i])
            else:
                order = list(range(m_n))

            copy_free = 0.0
            comp_free = 0.0
            last_h2d_sub = 0.0
            for i in order:
                t_wake = max(done_times[i], last_h2d_sub)
                last_h2d_sub = t_wake
                d_ms = dma_ms_list[i] if dma_ms_list else 1.15
                g_ms = gpu_ms_list[i] if gpu_ms_list else 0.35
                dma_s = max(t_wake, copy_free)
                dma_e = dma_s + d_ms
                copy_free = dma_e
                comp_s = max(dma_e, comp_free)
                comp_free = comp_s + g_ms
            return max(done_times), comp_free

        sim_s0_ooo_fifo = 0.0
        sim_s1_ordered_fifo = 0.0
        sim_s2_ooo_lpt = 0.0
        sim_s3_ooo_spt = 0.0
        worker_only_s0 = 0.0
        worker_only_lpt = 0.0
        worker_only_spt = 0.0
        recorded_miss_makespan_sum = 0.0
        zero_wake_lag_cf_sum = 0.0
        worker_imbalances = []
        for u in units:
            ms = sorted(u["misses_out"], key=lambda x: x["submit_idx"])
            if not ms:
                continue
            by_tid: dict[int, float] = {}
            for m in ms:
                by_tid[m["tid"]] = by_tid.get(m["tid"], 0.0) + m["preadv_exec_ms"]
            w_vals = list(by_tid.values()) + [0.0] * max(0, 4 - len(by_tid))
            worker_imbalances.append(max(w_vals) - min(w_vals))

            t0 = min(m["submit_rel_ms"] for m in ms)
            recorded_miss_makespan_sum += max(m["gpu_comp_end_rel_ms"] for m in ms) - t0
            by_rank = sorted(ms, key=lambda x: x["comp_rank"])
            cf, gf, ls = t0, t0, t0
            for m in by_rank:
                sub_t = max(m["worker_end_rel_ms"] + 0.02, ls + 0.02)
                ls = sub_t
                de = max(sub_t, cf) + m["h2d_dma_ms"]
                cf = de
                gf = max(de, gf) + m["gpu_comp_ms"]
            zero_wake_lag_cf_sum += max(gf, max(m["worker_end_rel_ms"] for m in ms)) - t0

            ex = [x["preadv_exec_ms"] for x in ms]
            dm = [x["h2d_dma_ms"] for x in ms]
            gp = [x["gpu_comp_ms"] for x in ms]
            w0, g0 = sim_unit_workers(ex, True, "fifo", 4, dm, gp)
            w1, g1 = sim_unit_workers(ex, False, "fifo", 4, dm, gp)
            w2, g2 = sim_unit_workers(ex, True, "lpt", 4, dm, gp)
            w3, g3 = sim_unit_workers(ex, True, "spt", 4, dm, gp)
            worker_only_s0 += w0
            worker_only_lpt += w2
            worker_only_spt += w3
            sim_s0_ooo_fifo += g0
            sim_s1_ordered_fifo += g1
            sim_s2_ooo_lpt += g2
            sim_s3_ooo_spt += g3

        # Exact discrete-event Prefill cross-chunk pinned-24 lookahead simulation preserving exact chunk & compute order
        pf_des = {}
        if phase_name == "prefill":
            def sim_pf_layer_des(ch_units: list[dict], mode: str) -> float:
                chunks = [sorted(u["misses_out"], key=lambda x: x["submit_idx"]) for u in ch_units if u["misses_out"]]
                if not chunks:
                    return 0.0
                if mode == "S0_replay":
                    t_cur = 0.0
                    for ms in chunks:
                        n = len(ms)
                        wf = [t_cur] * 4
                        we = [0.0] * n
                        for i in range(n):
                            w = int(np.argmin(wf))
                            we[i] = wf[w] + ms[i]["preadv_exec_ms"]
                            wf[w] = we[i]
                        order = sorted(range(n), key=lambda i: we[i])
                        cf, gf, ls = t_cur, t_cur, t_cur
                        for idx_pos, i in enumerate(order):
                            lag = ms[i]["fut_done_to_h2d_submit_ms"] if idx_pos == 0 else 0.05
                            st = max(we[i] + lag, ls + 0.05)
                            ls = st
                            de = max(st, cf) + ms[i]["h2d_dma_ms"]
                            cf = de
                            gf = max(de, gf) + ms[i]["gpu_comp_ms"]
                        t_cur = max(max(we), gf)
                    return t_cur

                flat = []
                chunk_bounds = []
                idx = 0
                for c_i, ms in enumerate(chunks):
                    for m in ms:
                        flat.append((c_i, m["preadv_exec_ms"], m["h2d_dma_ms"], m["gpu_comp_ms"]))
                    chunk_bounds.append((idx, idx + len(ms)))
                    idx += len(ms)
                n_tot = len(flat)
                wf = [0.0] * 4
                dma_done_heap: list[float] = []
                gpu_slot_free = [0.0] * 8
                heapq.heapify(gpu_slot_free)
                free_pinned = 24
                sub_idx = 0
                ready_by_chunk: dict[int, list[tuple[float, int]]] = {}

                def advance_workers(until_t: float) -> None:
                    nonlocal sub_idx, free_pinned
                    while sub_idx < n_tot:
                        w = int(np.argmin(wf))
                        tw = wf[w]
                        while dma_done_heap and dma_done_heap[0] <= tw:
                            heapq.heappop(dma_done_heap)
                            free_pinned += 1
                        if free_pinned == 0:
                            if dma_done_heap and dma_done_heap[0] <= until_t:
                                tw = max(tw, heapq.heappop(dma_done_heap))
                                free_pinned += 1
                            else:
                                break
                        if tw > until_t:
                            break
                        c_i, ex_i, _, _ = flat[sub_idx]
                        en = tw + ex_i
                        wf[w] = en
                        ready_by_chunk.setdefault(c_i, []).append((en, sub_idx))
                        free_pinned -= 1
                        sub_idx += 1

                cf, gf = 0.0, 0.0
                for c_i, (s_i, e_i) in enumerate(chunk_bounds):
                    advance_workers(gf)
                    while len(ready_by_chunk.get(c_i, [])) < (e_i - s_i):
                        if free_pinned == 0 and dma_done_heap:
                            tr = heapq.heappop(dma_done_heap)
                            free_pinned += 1
                            for wi in range(4):
                                if wf[wi] < tr:
                                    wf[wi] = tr
                        advance_workers(float("inf"))
                    items = sorted(ready_by_chunk[c_i], key=lambda x: x[0])
                    ls = gf if mode == "A_pinned_only" else cf
                    for idx_pos, (we, j) in enumerate(items):
                        if mode == "B_pinned_plus_gpu_h2d":
                            gs = heapq.heappop(gpu_slot_free)
                            st = max(we + (0.15 if idx_pos == 0 else 0.05), ls + 0.05, gs)
                        else:
                            st = max(we + (0.15 if idx_pos == 0 else 0.05), ls + 0.05)
                        ls = st
                        de = max(st, cf) + flat[j][2]
                        cf = de
                        heapq.heappush(dma_done_heap, de)
                        ce = max(de, gf) + flat[j][3]
                        gf = ce
                        if mode == "B_pinned_plus_gpu_h2d":
                            heapq.heappush(gpu_slot_free, ce)
                        advance_workers(gf)
                return gf

            by_lid: dict[int, list[dict]] = {}
            for u in units:
                by_lid.setdefault(u["lid"], []).append(u)
            s0_r = sum(sim_pf_layer_des(v, "S0_replay") for v in by_lid.values())
            sa_r = sum(sim_pf_layer_des(v, "A_pinned_only") for v in by_lid.values())
            sb_r = sum(sim_pf_layer_des(v, "B_pinned_plus_gpu_h2d") for v in by_lid.values())
            pf_des = {
                "S0_calibrated_replay_ms": round(s0_r, 2),
                "S4_A_pinned24_lookahead_ms": round(sa_r, 2),
                "S4_A_saving_ms": round(s0_r - sa_r, 2),
                "S4_B_pinned24_plus_gpu_h2d_ms": round(sb_r, 2),
                "S4_B_saving_ms": round(s0_r - sb_r, 2),
            }

        # Prefill cross-chunk pipelining simulation: in Prefill (lines 385-457), consecutive chunks of 8
        # inside the SAME layer ALREADY know hit_experts[c_start+8:c_start+16] cleanly without speculation!
        # Since pinned_pool_size=24 and chunk_sz=8, submitting chunk k+1 immediately while chunk k runs OOO+H2D
        # hides chunk k+1's worker queue & preadv behind chunk k's H2D+compute+admit tail!
        cross_chunk_saving_ms = 0.0
        if phase_name == "prefill":
            for lid in range(40):
                ch_units = [u for u in units if u["lid"] == lid and u["misses"] > 0]
                if len(ch_units) <= 1:
                    continue
                # Baseline sequential chunks sum vs overlapped layer-wide submission (24 pinned slots sliding)
                # Conservative model: overlap each chunk k+1's NVMe exec behind chunk k's final DMA+compute tail + inter-chunk gap
                for c_k in range(len(ch_units) - 1):
                    u_prev = ch_units[c_k]
                    u_next = ch_units[c_k + 1]
                    prev_tail = max((x["gpu_comp_end_rel_ms"] for x in u_prev["misses_out"]), default=0.0) - max((x["worker_end_rel_ms"] for x in u_prev["misses_out"]), default=0.0)
                    # While worker_free drains from 4 workers to 1 straggler on chunk k, 3 workers sit idle
                    # plus chunk k's final DMA+compute tail before chunk k+1 even submits.
                    ms_prev = u_prev["misses_out"]
                    w_ends = sorted(x["worker_end_rel_ms"] for x in ms_prev)
                    idle_3_workers_window = max(0.0, w_ends[-1] - (w_ends[-min(4, len(w_ends))]))
                    cross_chunk_saving_ms += min(idle_3_workers_window + max(0.0, prev_tail), sum(x["preadv_exec_ms"] for x in u_next["misses_out"]) / 4.0)

        return {
            "total_miss_batches": len(queue_depths),
            "total_misses": len(all_m),
            "preadv_bimodal_split": {
                "os_cache_hit_lt_2ms": os_hit_cnt,
                "os_cache_hit_pct": round(100.0 * os_hit_cnt / max(1, len(all_m)), 2),
                "mid_2_to_8ms": mid_cnt,
                "nvme_cold_ge_8ms": nvme_cnt,
                "total_preadv_work_sum_s": round(float(ex_arr.sum() / 1000.0), 3),
            },
            "queue_depth_per_batch": stats_summary([float(x) for x in queue_depths]),
            "queue_wait_ms": stats_summary(q_waits),
            "preadv_exec_ms": stats_summary(execs),
            "fut_done_to_h2d_submit_ms": stats_summary(wake_to_sub),
            "fut_done_comp_rank0_wake_lag_ms": stats_summary(rank0_lags),
            "fut_done_comp_rank_gt0_lag_ms": stats_summary(rank_gt0_lags),
            "h2d_dma_ms": stats_summary(dmas),
            "gpu_wait_for_miss_ms": stats_summary(gpu_waits),
            "gpu_comp_ms": stats_summary(gpu_comps),
            "scheduling_stats": {
                "batches_with_start_reorder": start_reorders,
                "batches_with_completion_reorder": comp_reorders,
                "batches_with_ooo_dispatch_before_idx0": ooo_units,
                "total_dispatched_before_idx0": ooo_before0,
                "worker_max_min_imbalance_ms": stats_summary(worker_imbalances),
                "intra_batch_completion_spread_ms": stats_summary(unit_spreads),
                "final_expert_wait_from_submit_ms": stats_summary(final_expert_waits),
                "inter_batch_io_idle_gaps_sum_ms": round(sum(inter_unit_io_gaps_ms), 2),
                "inter_batch_io_idle_gaps_ms": stats_summary(inter_unit_io_gaps_ms),
            },
            "concentration": {
                "slowest_layers_top5": slow_layers[:5],
                "fastest_layers_top3": slow_layers[-3:],
                "by_shard_top5": slow_shards[:5],
                "by_shard_bottom3": slow_shards[-3:],
            },
            "offline_simulations_total_ms": {
                "recorded_miss_makespan_sum_ms": round(recorded_miss_makespan_sum, 2),
                "zero_wake_lag_counterfactual_ms": round(zero_wake_lag_cf_sum, 2),
                "zero_wake_lag_saving_ms": round(recorded_miss_makespan_sum - zero_wake_lag_cf_sum, 2),
                "worker_only_makespan_S0_FIFO_ms": round(worker_only_s0, 2),
                "worker_only_makespan_LPT_ms": round(worker_only_lpt, 2),
                "worker_only_makespan_SPT_ms": round(worker_only_spt, 2),
                "S0_current_OOO_FIFO": round(sim_s0_ooo_fifo, 2),
                "S1_ordered_FIFO_counterfactual": round(sim_s1_ordered_fifo, 2),
                "S2_OOO_LPT_longest_first": round(sim_s2_ooo_lpt, 2),
                "S3_OOO_SPT_shortest_first": round(sim_s3_ooo_spt, 2),
                "delta_S0_vs_S1_ms": round(sim_s0_ooo_fifo - sim_s1_ordered_fifo, 2),
                "delta_S2_LPT_vs_S0_ms": round(sim_s2_ooo_lpt - sim_s0_ooo_fifo, 2),
                "delta_S3_SPT_vs_S0_ms": round(sim_s3_ooo_spt - sim_s0_ooo_fifo, 2),
                "S4_prefill_cross_chunk_overlap_est_ms": round(cross_chunk_saving_ms, 2) if phase_name == "prefill" else 0.0,
                "S4_prefill_discrete_event": pf_des,
            },
        }

    pf_res = summarize_misses(trace_data["prefill_units"], "prefill")
    ar_res = summarize_misses(trace_data["ar_units"], "ar")
    # AR gap & frame wall decomposition
    ar_u = trace_data["ar_units"]
    pf_u = trace_data["prefill_units"]
    gap_prev_tail, gap_between, gap_next_pre = [], [], []
    for fidx in range(len(trace_data["ar_overlaps"])):
        fu = sorted([u for u in ar_u if u["frame_idx"] == fidx and u["misses_out"]], key=lambda u: u["lid"])
        for i in range(len(fu) - 1):
            u0, u1 = fu[i], fu[i + 1]
            e0 = max(m["worker_end_rel_ms"] for m in u0["misses_out"])
            s1 = min(m["worker_start_rel_ms"] for m in u1["misses_out"])
            gap_prev_tail.append(max(0.0, u0["layer_end_rel_ms"] - e0))
            gap_between.append(max(0.0, u1["layer_start_rel_ms"] - u0["layer_end_rel_ms"]))
            gap_next_pre.append(max(0.0, s1 - u1["layer_start_rel_ms"]))

    pf_same_gaps, pf_diff_gaps = [], []
    for i in range(1, len(pf_u)):
        u0, u1 = pf_u[i - 1], pf_u[i]
        if not u0["misses_out"] or not u1["misses_out"]:
            continue
        e0 = max(m["worker_end_rel_ms"] for m in u0["misses_out"])
        s1 = min(m["worker_start_rel_ms"] for m in u1["misses_out"])
        if u0["lid"] == u1["lid"]:
            pf_same_gaps.append(s1 - e0)
        else:
            pf_diff_gaps.append(s1 - e0)

    # Aggregate AR overlap averages cleanly
    ov_keys = ["io_union_ms", "default_gpu_union_ms", "copy_dma_union_ms", "overlap_io_and_gpu_ms", "overlap_io_and_dma_ms", "overlap_dma_and_gpu_ms", "io_exposed_while_gpu_idle_ms"]
    ar_ov_sum = {k: round(sum(x[k] for x in trace_data["ar_overlaps"]), 2) for k in ov_keys}
    ar_ov_mean_per_f = {k: round(ar_ov_sum[k] / len(trace_data["ar_overlaps"]), 3) for k in ov_keys}
    return {
        "prefill_inv_ab_c": pf_res,
        "prefill_overlaps": trace_data["prefill_overlaps"],
        "prefill_inter_chunk_gaps": {
            "same_layer_chunk_gaps_n": len(pf_same_gaps),
            "same_layer_chunk_gap_mean_ms": round(float(np.mean(pf_same_gaps)), 3) if pf_same_gaps else 0.0,
            "same_layer_chunk_gap_sum_ms": round(float(sum(pf_same_gaps)), 2),
            "diff_layer_gaps_n": len(pf_diff_gaps),
            "diff_layer_gap_mean_ms": round(float(np.mean(pf_diff_gaps)), 3) if pf_diff_gaps else 0.0,
            "diff_layer_gap_sum_ms": round(float(sum(pf_diff_gaps)), 2),
        },
        "ar_inv_ab_c": ar_res,
        "ar_inter_batch_gap_decomposition_ms": {
            "gaps_n": len(gap_prev_tail),
            "prev_layer_post_io_tail_mean_ms": round(float(np.mean(gap_prev_tail)), 3) if gap_prev_tail else 0.0,
            "between_layers_cpu_mean_ms": round(float(np.mean(gap_between)), 3) if gap_between else 0.0,
            "next_layer_dense_and_route_mean_ms": round(float(np.mean(gap_next_pre)), 3) if gap_next_pre else 0.0,
        },
        "ar_overlaps_total_29f": ar_ov_sum,
        "ar_overlaps_mean_per_f": ar_ov_mean_per_f,
    }


def main() -> None:
    # Run warm steady-state traced pass after 1 warmup pass? Check OS cache first:
    # Run pass1 (captures exact cold/reboot or initial cache behavior) and pass2 (warm steady-state matching 35.05s baseline!)
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        tag = sys.argv[idx + 1]
        res = run_traced_pass(tag)
        p = EXP16_DIR / f"trace_{tag}.json"
        p.write_text(json.dumps(res))
        print(json.dumps({"tag": tag, "parity": res["parity"], "prefill_bb_ms": res["prefill_bb_ms"], "ar_frame_wall_ms": res["ar_frame_wall_ms"]}))
        return

    reanalyze_only = "--reanalyze" in sys.argv
    passes = {}
    for tag in ("pass1_initial", "pass2_warm"):
        if not reanalyze_only:
            cp = subprocess.run([sys.executable, __file__, "--worker", tag], capture_output=True, text=True)
            if cp.returncode != 0:
                raise RuntimeError(f"Worker {tag} failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
        raw = json.loads((EXP16_DIR / f"trace_{tag}.json").read_text())
        assert raw["parity"]["tokens_exact"] and raw["parity"]["wav_sha256_exact"], f"Parity failed on {tag}!"
        analysis = analyze_and_simulate(raw)
        passes[tag] = {
            "parity": raw["parity"],
            "prefill_bb_ms": raw["prefill_bb_ms"],
            "ar_frame_wall_ms": raw["ar_frame_wall_ms"],
            "memory_and_nvme": raw["memory_and_nvme"],
            "analysis": analysis,
        }
        time.sleep(2.0)

    out_path = EXP16_DIR / "experiment16_phase2_results.json"
    out_path.write_text(json.dumps(passes, indent=2) + "\n")
    print(
        json.dumps(
            {
                tag: {
                    "parity": v["parity"],
                    "prefill_bb_ms": v["prefill_bb_ms"],
                    "ar_frame_wall_ms": v["ar_frame_wall_ms"],
                    "prefill_overlaps": v["analysis"]["prefill_overlaps"],
                    "ar_overlaps_mean_per_f": v["analysis"]["ar_overlaps_mean_per_f"],
                    "prefill_sim_ms": v["analysis"]["prefill_inv_ab_c"]["offline_simulations_total_ms"],
                    "ar_sim_total_29f_ms": v["analysis"]["ar_inv_ab_c"]["offline_simulations_total_ms"],
                    "mem": v["memory_and_nvme"],
                }
                for tag, v in passes.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
