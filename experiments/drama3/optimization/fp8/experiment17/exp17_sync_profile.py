"""Experiment 17 — Read-Only AR CPU/GPU Synchronization Investigation Profiler.

Strictly read-only diagnostic profiler for `PromotedDrama3Engine` (`src/drama3_optimized_engine.py`).
Runs two isolated passes on identical inputs (`Prompt="Hello world!"`, `seed=42`, `max_new_frames=200`):
  1. `uninstrumented`: Exact untouched `PromotedDrama3Engine` E2E run recording clean parity & timings.
  2. `instrumented_sync`: Subclass `Exp17SyncAuditEngine(PromotedDrama3Engine)` recording non-blocking CUDA
     events and CPU wall timings around EVERY AR synchronization / D2H / H2D boundary across all 29 frames
     and all 1,160 (`29 x 40`) AR layers, cleanly distinguishing:
       - `prev_layer_tail_gpu_ms`: Layer `lid-1` residual tail still on `default_stream` when Layer `lid` enters
       - `cur_attn_router_gpu_ms`: Layer `lid` norm + DeltaNet/Attention + post-norm + gate + softmax + topk + top_w
       - `cur_se_out_gpu_ms`: Shared-expert 4 GEMMs + sigmoid/silu queued BEFORE `top_idx[0].tolist()`
       - `top_idx_tolist_wall_ms`: CPU stall in `eids = top_idx[0].tolist()`
       - `top_idx_driver_residual_ms`: `top_idx_tolist_wall_ms` minus `(prev_tail + attn_router + se_out)` GPU backlog
       - `cached_compute_ms`, `expert_io_wait_ms`, `miss_post_wakeup_gpu_ms`
       - Decode frame sync points: `cur_frame_item_ms`, `cur_frame_cpu_ms`, `embed_backbone_ms`,
         `decode_head_d2h_ms`, `decode_d2h_gpu_ms`, `ad_tower_cpu_ms`, `decode_h2d_ms`, `frame_sync_ms`
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

EXP17_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP17_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
RUNS_DIR = EXP17_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS = 248046

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402
from src.inference import (  # noqa: E402
    CODEBOOK_TOP_K,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    Drama3State,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from experiments.optimization.async_io.direct_pread_async_engine import EXPERT_TOTAL_BYTES  # noqa: E402
from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dist_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "sum_ms": round(float(arr.sum()), 3),
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def read_meminfo_mib() -> dict[str, float]:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("MemAvailable", "Cached", "SwapTotal", "SwapFree"):
            d[k] = int(rest.strip().split()[0]) / 1024.0
    d["SwapUsed"] = max(0.0, d["SwapTotal"] - d["SwapFree"])
    return {k: round(v, 2) for k, v in d.items()}


def probe_gpu_clean() -> dict:
    q = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gu, mu, vu, vt, tc = [float(x.strip()) for x in q.split(",")]
    return {"gpu_util_pct": gu, "mem_util_pct": mu, "vram_used_mib": vu, "vram_total_mib": vt, "temp_c": tc}


class Exp17SyncAuditEngine(PromotedDrama3Engine):
    """Read-only instrumented subclass capturing exact AR sync & GPU backlog decomposition."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(model_dir, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False)
        self._trace_ar = False
        self._cur_frame_idx = -1
        self._ar_layer_events: list[dict] = []
        self._prev_layer_last_ev: torch.cuda.Event | None = None
        self._ar_decode_events: list[dict] = []

    def begin_ar_frame(self, fidx: int) -> None:
        self._trace_ar = True
        self._cur_frame_idx = fidx
        self._prev_layer_last_ev = None

    def end_ar_frame(self) -> tuple[list[dict], list[dict]]:
        # Caller has already done frame-end torch.cuda.synchronize()
        self._trace_ar = False
        layers_out = []
        for rec in self._ar_layer_events:
            ev_prev_end = rec["ev_prev_end"]
            ev_entry = rec["ev_entry"]
            ev_topk_done = rec["ev_topk_done"]
            ev_se_done = rec["ev_se_done"]
            ev_misses_done = rec["ev_misses_done"]
            ev_exit = rec["ev_exit"]

            prev_tail_ms = max(0.0, float(ev_entry.elapsed_time(ev_prev_end))) if ev_prev_end is not None else 0.0
            # Queue start at entry OR prev_end? Actually on default_stream, ev_entry was recorded BEFORE
            # Layer l kernels, and ev_prev_end was recorded AFTER Layer l-1 kernels in chronological enqueue order ->
            # ev_entry == ev_prev_end (~0.002ms gap)! What we REALLY want to separate:
            # 1) Did GPU STILL have pending work from Layer l-1 when CPU reached Layer l's top_idx[0].tolist()?
            # Measure: wall duration on GPU from `rec['ev_lprev_last_enqueue']`? Even cleaner:
            # elapsed_time(ev_entry, ev_topk_done) = Layer l's own attention + norm + router + topk + top_w
            # elapsed_time(ev_topk_done, ev_se_done) = Layer l's own Shared Expert (`se_out` + zeros_like)
            # AND if we compare wall time: `ev_prev_last_enqueue -> ev_entry` is Layer l-1's canonical tail!
            lprev_tail_gpu_ms = float(rec["ev_lprev_submit_mark"].elapsed_time(ev_entry)) if rec["ev_lprev_submit_mark"] is not None else 0.0
            cur_attn_router_gpu_ms = float(ev_entry.elapsed_time(ev_topk_done))
            cur_se_out_gpu_ms = float(ev_topk_done.elapsed_time(ev_se_done))
            gpu_backlog_at_tolist_ms = (
                float(rec["ev_lprev_submit_mark"].elapsed_time(ev_se_done))
                if rec["ev_lprev_submit_mark"] is not None
                else float(ev_entry.elapsed_time(ev_se_done))
            )
            post_misses_gpu_ms = float(ev_se_done.elapsed_time(ev_exit))
            # Time from Layer l-1 enqueue mark to end of layer l GPU ops:
            full_gpu_layer_ms = float(ev_entry.elapsed_time(ev_exit))

            layers_out.append({
                "frame_idx": rec["frame_idx"],
                "lid": rec["lid"],
                "hits": rec["hits"],
                "misses": rec["misses"],
                "prev_tail_gpu_ms": lprev_tail_gpu_ms,
                "cur_attn_router_gpu_ms": cur_attn_router_gpu_ms,
                "cur_se_out_gpu_ms": cur_se_out_gpu_ms,
                "gpu_window_entry_to_se_done_ms": cur_attn_router_gpu_ms + cur_se_out_gpu_ms,
                "gpu_window_prev_tail_to_se_done_ms": gpu_backlog_at_tolist_ms,
                "top_idx_tolist_wall_ms": rec["tolist_wall_ms"],
                "cpu_overhead_since_entry_ms": rec["tolist_wall_ms"] - (rec["cpu_entry_to_tolist_ms"] + 0.0),
                "cpu_entry_to_tolist_ms": rec["cpu_entry_to_tolist_ms"],
                "cpu_tolist_to_miss_submit_done_ms": rec["cpu_tolist_to_submit_ms"],
                "expert_io_wait_ms": rec["expert_io_wait_ms"],
                "cached_enqueue_ms": rec["cached_enqueue_ms"],
                "miss_compute_enqueue_ms": rec["miss_compute_enqueue_ms"],
                "layer_wall_ms": rec["layer_wall_ms"],
                "post_se_gpu_ms": post_misses_gpu_ms,
                "full_gpu_layer_ms": full_gpu_layer_ms,
            })
        dec_out = []
        for drec in self._ar_decode_events:
            gpu_head_ms = float(drec["ev_head0"].elapsed_time(drec["ev_head1"]))
            dec_out.append({
                "frame_idx": drec["frame_idx"],
                "gpu_head_logits_ras_ms": gpu_head_ms,
                "d2h_hidden_cpu_ms": drec["d2h_hidden_ms"],
                "d2h_cb0_cpu_ms": drec["d2h_cb0_ms"],
                "d2h_main_cpu_ms": drec["d2h_main_ms"],
                "shared_input_cpu_ms": drec["shared_input_ms"],
                "ad_tower_loop_cpu_ms": drec["ad_tower_ms"],
                "h2d_res_to_gpu_ms": drec["h2d_res_ms"],
                "decode_frame_wall_ms": drec["total_ms"],
            })
        self._ar_layer_events.clear()
        self._ar_decode_events.clear()
        return layers_out, dec_out

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if x.shape[1] != 1 or not self._trace_ar:
            return super()._run_backbone_layer(lid, x, positions, state)

        t_layer0 = time.perf_counter()
        default_stream = torch.cuda.current_stream(self.device)
        ev_entry = torch.cuda.Event(enable_timing=True)
        ev_topk_done = torch.cuda.Event(enable_timing=True)
        ev_se_done = torch.cuda.Event(enable_timing=True)
        ev_misses_done = torch.cuda.Event(enable_timing=True)
        ev_exit = torch.cuda.Event(enable_timing=True)
        ev_lprev_submit_mark = self._prev_layer_last_ev

        ev_entry.record(default_stream)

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

            pos_gt0 = self._cur_decode_pos > 0 if (self._use_cpu_pos and self._cur_decode_pos is not None) else (int(positions[0].item()) > 0)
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
            core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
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
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=False)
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
        ev_topk_done.record(default_stream)

        se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )
        exp_acc = torch.zeros_like(h_mlp)
        ev_se_done.record(default_stream)

        t_before_tolist = time.perf_counter()
        eids = top_idx[0].tolist()
        t_after_tolist = time.perf_counter()
        tolist_wall_ms = (t_after_tolist - t_before_tolist) * 1000.0
        self.top_idx_sync_s += t_after_tolist - t_before_tolist

        top_w_1d = top_w[0]
        h_mlp_1d = h_mlp[0]
        exp_acc_1d = exp_acc[0]

        cached_items = []
        miss_eids = []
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
        t_after_submit = time.perf_counter()

        cur_in_1 = h_mlp_1d.unsqueeze(0)
        cached_enq_ms = 0.0
        if cached_items:
            t_c0 = time.perf_counter()
            for k_pos, _, view in cached_items:
                wg = dequantize_fp8_blockwise(view.gw, view.gs)
                wu = dequantize_fp8_blockwise(view.uw, view.us)
                wd = dequantize_fp8_blockwise(view.dw, view.ds)
                co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
            cached_enq_ms = (time.perf_counter() - t_c0) * 1000.0
            self.expert_compute_enqueue_s += cached_enq_ms / 1000.0

        m = len(miss_items)
        io_wait_ms = 0.0
        miss_enq_ms = 0.0
        ev_final_wake = torch.cuda.Event(enable_timing=True) if m > 0 else ev_se_done
        if m > 0:
            pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
            idx0_dispatched = False
            layer_saw_ooo = False
            while pending:
                t_io = time.perf_counter()
                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                io_wait_ms += (time.perf_counter() - t_io) * 1000.0
                if len(done) == len(pending):
                    ev_final_wake.record(default_stream)
                for idx in sorted(pending.pop(f) for f in done):
                    k_pos, eid, fut, pin_slot = miss_items[idx]
                    fut.result()
                    if idx == 0:
                        idx0_dispatched = True
                    elif not idx0_dispatched:
                        self.ooo_dispatched_before_idx0 += 1
                        layer_saw_ooo = True

                    gslot = self.gpu_slots[idx]
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[idx])
                        gslot.buf.copy_(pin_slot.buf, non_blocking=True)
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
                    miss_enq_ms += (time.perf_counter() - t_c) * 1000.0

            if layer_saw_ooo:
                self.layers_with_ooo += 1

            t_adm = time.perf_counter()
            for idx in range(m):
                _, eid, _, pin_s = miss_items[idx]
                self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                self.slot_compute_done[idx].record(default_stream)
                self.free_pinned.append(pin_s)
            miss_enq_ms += (time.perf_counter() - t_adm) * 1000.0
            self.expert_compute_enqueue_s += miss_enq_ms / 1000.0
            self.expert_io_wait_s += io_wait_ms / 1000.0

        for kp in range(len(eids)):
            exp_acc_1d.add_(self.exp_slots_buf[kp])
        ev_misses_done.record(default_stream)
        out_t = residual + (exp_acc + se_out).view_as(residual)
        ev_exit.record(default_stream)

        # Record start of previous layer's tail after its last miss finished waiting/enqueueing:
        # Specifically for Layer lid+1, `ev_lprev_submit_mark` should measure all Layer lid GPU work
        # queued AFTER Layer lid's final expert was submitted? Wait: `ev_se_done` -> `ev_exit` includes all
        # cached + miss experts + maybe_admit + residual of Layer lid! Compare that against `ev_exit` of lid-1.
        # Even better: record `ev_pre_final_miss` right BEFORE the last miss compute (approximated cleanly by
        # `ev_misses_done` -> `ev_exit`, plus let's measure `ev_se_done` -> `ev_exit` per layer).
        self._prev_layer_last_ev = ev_final_wake

        self._ar_layer_events.append({
            "frame_idx": self._cur_frame_idx,
            "lid": lid,
            "hits": len(cached_items),
            "misses": m,
            "ev_prev_end": None,
            "ev_lprev_submit_mark": ev_lprev_submit_mark,
            "ev_entry": ev_entry,
            "ev_topk_done": ev_topk_done,
            "ev_se_done": ev_se_done,
            "ev_misses_done": ev_misses_done,
            "ev_exit": ev_exit,
            "tolist_wall_ms": tolist_wall_ms,
            "cpu_entry_to_tolist_ms": (t_before_tolist - t_layer0) * 1000.0,
            "cpu_tolist_to_submit_ms": (t_after_submit - t_after_tolist) * 1000.0,
            "expert_io_wait_ms": io_wait_ms,
            "cached_enqueue_ms": cached_enq_ms,
            "miss_compute_enqueue_ms": miss_enq_ms,
            "layer_wall_ms": (time.perf_counter() - t_layer0) * 1000.0,
        })
        return out_t

    @torch.no_grad()
    def decode_frame(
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
        if not self._trace_ar:
            return super().decode_frame(
                hidden_state, position, input_frame, ras_window, state, temperature, top_k, top_p, pos_int=pos_int
            )
        t0 = time.perf_counter()
        default_stream = torch.cuda.current_stream(self.device)
        ev_head0 = torch.cuda.Event(enable_timing=True)
        ev_head1 = torch.cuda.Event(enable_timing=True)
        ev_head0.record(default_stream)

        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)
        ev_head1.record(default_stream)

        td0 = time.perf_counter()
        h = hidden_state.cpu()
        td1 = time.perf_counter()
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu") if pos_int is not None else position.cpu()
        td2 = time.perf_counter()
        cb0_d = cb0.cpu()
        td3 = time.perf_counter()
        main_d = main_tok.cpu()
        td4 = time.perf_counter()
        label_is_sem = self._is_semantic(main_d)
        sh_in = self._shared_input(input_frame)
        td5 = time.perf_counter()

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
        td6 = time.perf_counter()
        res = torch.stack([main_d, *codes], dim=-1).to(self.device)
        td7 = time.perf_counter()
        self.audio_decoder_s += td7 - t0
        self._ar_decode_events.append({
            "frame_idx": self._cur_frame_idx,
            "ev_head0": ev_head0,
            "ev_head1": ev_head1,
            "d2h_hidden_ms": (td1 - td0) * 1000.0,
            "d2h_cb0_ms": (td3 - td2) * 1000.0,
            "d2h_main_ms": (td4 - td3) * 1000.0,
            "shared_input_ms": (td5 - td4) * 1000.0,
            "ad_tower_ms": (td6 - td5) * 1000.0,
            "h2d_res_ms": (td7 - td6) * 1000.0,
            "total_ms": (td7 - t0) * 1000.0,
        })
        return res


def run_worker(mode: str, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    gpu_pre = probe_gpu_clean()
    mem_pre = read_meminfo_mib()
    cpu_pre = round(float(psutil.cpu_percent(interval=0.5)), 2)
    proc = psutil.Process()

    t_all0 = time.perf_counter()
    t_init0 = time.perf_counter()
    engine = Exp17SyncAuditEngine(MODEL_DIR) if mode == "instrumented_sync" else PromotedDrama3Engine(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False)
    init_s = time.perf_counter() - t_init0

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    t_gen0 = time.perf_counter()
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    t_pf_bb0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    prefill_bb_s = time.perf_counter() - t_pf_bb0

    t_pf_tw0 = time.perf_counter()
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    prefill_tower_s = time.perf_counter() - t_pf_tw0

    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_promoted_stats(clear_prefill=False)

    t_ar0 = time.perf_counter()
    generated = []
    pos = n_prompt
    ar_layers_all: list[dict] = []
    ar_decodes_all: list[dict] = []
    ar_frame_sync_records: list[dict] = []

    for fidx in range(200):
        t_f0 = time.perf_counter()
        if mode == "instrumented_sync":
            t_it0 = time.perf_counter()
            tok_id = int(cur_frame[0, 0].item())
            t_it1 = time.perf_counter()
            item_ms = (t_it1 - t_it0) * 1000.0
        else:
            tok_id = int(cur_frame[0, 0].item())
            item_ms = 0.0
        if tok_id == engine.eos_token_id:
            break

        engine.vram_cache.maybe_decay_frame(fidx)
        t_cp0 = time.perf_counter()
        generated.append(cur_frame[0].cpu())
        t_cp1 = time.perf_counter()
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)

        if mode == "instrumented_sync":
            assert isinstance(engine, Exp17SyncAuditEngine)
            engine.begin_ar_frame(fidx)
            # Also time _embed_backbone CPU part separately inside forward_backbone via outer diff
            h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
            cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
            t_sy0 = time.perf_counter()
            torch.cuda.synchronize(engine.device)
            t_sy1 = time.perf_counter()
            layers_f, dec_f = engine.end_ar_frame()
            ar_layers_all.extend(layers_f)
            ar_decodes_all.extend(dec_f)
            ar_frame_sync_records.append({
                "frame_idx": fidx,
                "frame_wall_ms": round((t_sy1 - t_f0) * 1000.0, 4),
                "tok_item_ms": round(item_ms, 4),
                "cur_frame_cpu_ms": round((t_cp1 - t_cp0) * 1000.0, 4),
                "end_of_frame_sync_ms": round((t_sy1 - t_sy0) * 1000.0, 4),
                "top_idx_tolist_sum_ms": round(sum(x["top_idx_tolist_wall_ms"] for x in layers_f), 4),
                "cur_se_out_gpu_sum_ms": round(sum(x["cur_se_out_gpu_ms"] for x in layers_f), 4),
                "cur_attn_router_gpu_sum_ms": round(sum(x["cur_attn_router_gpu_ms"] for x in layers_f), 4),
                "expert_io_wait_sum_ms": round(sum(x["expert_io_wait_ms"] for x in layers_f), 4),
                "full_gpu_40layers_ms": round(sum(x["full_gpu_layer_ms"] for x in layers_f), 4),
            })
        else:
            h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
            cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
            torch.cuda.synchronize(engine.device)

        engine.check_vram_guard(f"exp17_f{fidx}")
        pos += 1
    ar_s = time.perf_counter() - t_ar0
    eos_tok = int(cur_frame[0, 0].item())
    cb_size = int(engine.codebook_size)

    ar_cache_stats = {
        "step_counter": int(engine.vram_cache.step_counter),
        "hits": int(engine.vram_cache.hits),
        "misses": int(engine.vram_cache.misses),
        "admissions": int(engine.vram_cache.admissions),
        "evictions": int(engine.vram_cache.evictions),
        "admission_rejections": int(engine.vram_cache.admission_rejections),
        "top_idx_sync_s": round(float(engine.top_idx_sync_s), 4),
        "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
        "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
    }

    peak_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024.0 ** 2)
    peak_rss_mib = proc.memory_info().rss / (1024.0 ** 2)

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    t_dac0 = time.perf_counter()
    codec, _, _, _ = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    dac_load_s = time.perf_counter() - t_dac0
    t_voc0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    dac_vocode_s = time.perf_counter() - t_voc0
    sr = int(codec.sample_rate)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sr)
    total_e2e_s = time.perf_counter() - t_gen0

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    wav_sha = sha256_file(out_wav)
    cb_codes = frames_t[:, 1:]

    out = {
        "mode": mode,
        "pre_run_host": {"meminfo_mib": mem_pre, "cpu_util_pct": cpu_pre, "gpu": gpu_pre},
        "parity": {
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": eos_tok == EXPECTED_EOS,
            "eos_token_id": eos_tok,
            "wav_sha256": wav_sha,
            "wav_sha256_exact": wav_sha == EXPECTED_WAV_SHA256,
            "audio_finite": bool(np.isfinite(audio).all()),
            "rvq_valid": bool((cb_codes >= 0).all().item() and (cb_codes < cb_size).all().item()),
        },
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_bb_s": round(prefill_bb_s, 4),
            "prefill_tower_s": round(prefill_tower_s, 4),
            "prefill_total_s": round(prefill_bb_s + prefill_tower_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_total_s": round(dac_load_s + dac_vocode_s, 4),
            "total_generate_e2e_s": round(total_e2e_s, 4),
        },
        "resources": {
            "peak_rss_mib": round(peak_rss_mib, 2),
            "peak_vram_alloc_mib": round(peak_alloc_mib, 2),
            "peak_vram_reserved_mib": round(peak_reserved_mib, 2),
        },
        "ar_cache_stats": ar_cache_stats,
    }
    if mode == "instrumented_sync":
        out["sync_analysis"] = {
            "layer_level_1160": {
                "top_idx_tolist_wall_ms": dist_stats([x["top_idx_tolist_wall_ms"] for x in ar_layers_all]),
                "cur_attn_router_gpu_ms": dist_stats([x["cur_attn_router_gpu_ms"] for x in ar_layers_all]),
                "cur_se_out_gpu_ms": dist_stats([x["cur_se_out_gpu_ms"] for x in ar_layers_all]),
                "gpu_window_entry_to_se_done_ms": dist_stats([x["gpu_window_entry_to_se_done_ms"] for x in ar_layers_all]),
                "prev_tail_gpu_ms": dist_stats([x["prev_tail_gpu_ms"] for x in ar_layers_all if x["lid"] > 0]),
                "gpu_window_prev_tail_to_se_done_ms": dist_stats([x["gpu_window_prev_tail_to_se_done_ms"] for x in ar_layers_all]),
                "cpu_entry_to_tolist_ms": dist_stats([x["cpu_entry_to_tolist_ms"] for x in ar_layers_all]),
                "cpu_tolist_to_miss_submit_done_ms": dist_stats([x["cpu_tolist_to_miss_submit_done_ms"] for x in ar_layers_all]),
                "expert_io_wait_ms": dist_stats([x["expert_io_wait_ms"] for x in ar_layers_all]),
                "cached_enqueue_ms": dist_stats([x["cached_enqueue_ms"] for x in ar_layers_all]),
                "miss_compute_enqueue_ms": dist_stats([x["miss_compute_enqueue_ms"] for x in ar_layers_all]),
                "full_gpu_layer_ms": dist_stats([x["full_gpu_layer_ms"] for x in ar_layers_all]),
                "layer_wall_ms": dist_stats([x["layer_wall_ms"] for x in ar_layers_all]),
                "by_layer_type": {
                    "linear_attention_30": dist_stats([x["top_idx_tolist_wall_ms"] for x in ar_layers_all if x["lid"] % 4 != 3]),
                    "full_attention_10": dist_stats([x["top_idx_tolist_wall_ms"] for x in ar_layers_all if x["lid"] % 4 == 3]),
                },
            },
            "frame_level_29": {
                "frame_wall_ms": dist_stats([x["frame_wall_ms"] for x in ar_frame_sync_records]),
                "top_idx_tolist_sum_ms": dist_stats([x["top_idx_tolist_sum_ms"] for x in ar_frame_sync_records]),
                "cur_se_out_gpu_sum_ms": dist_stats([x["cur_se_out_gpu_sum_ms"] for x in ar_frame_sync_records]),
                "cur_attn_router_gpu_sum_ms": dist_stats([x["cur_attn_router_gpu_sum_ms"] for x in ar_frame_sync_records]),
                "expert_io_wait_sum_ms": dist_stats([x["expert_io_wait_sum_ms"] for x in ar_frame_sync_records]),
                "full_gpu_40layers_ms": dist_stats([x["full_gpu_40layers_ms"] for x in ar_frame_sync_records]),
                "tok_item_ms": dist_stats([x["tok_item_ms"] for x in ar_frame_sync_records]),
                "cur_frame_cpu_ms": dist_stats([x["cur_frame_cpu_ms"] for x in ar_frame_sync_records]),
                "end_of_frame_sync_ms": dist_stats([x["end_of_frame_sync_ms"] for x in ar_frame_sync_records]),
                "decode_head_gpu_ms": dist_stats([x["gpu_head_logits_ras_ms"] for x in ar_decodes_all]),
                "decode_d2h_hidden_cpu_ms": dist_stats([x["d2h_hidden_cpu_ms"] for x in ar_decodes_all]),
                "decode_d2h_cb0_cpu_ms": dist_stats([x["d2h_cb0_cpu_ms"] for x in ar_decodes_all]),
                "decode_d2h_main_cpu_ms": dist_stats([x["d2h_main_cpu_ms"] for x in ar_decodes_all]),
                "decode_shared_input_cpu_ms": dist_stats([x["shared_input_cpu_ms"] for x in ar_decodes_all]),
                "decode_ad_tower_cpu_ms": dist_stats([x["ad_tower_loop_cpu_ms"] for x in ar_decodes_all]),
                "decode_h2d_res_ms": dist_stats([x["h2d_res_to_gpu_ms"] for x in ar_decodes_all]),
            },
            "per_frame_timeline": ar_frame_sync_records,
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=["uninstrumented", "instrumented_sync"], default="uninstrumented")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-wav", type=str, default="")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.mode, Path(args.out_json), Path(args.out_wav))
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in ("uninstrumented", "instrumented_sync"):
        jp = RUNS_DIR / f"{mode}.json"
        wp = RUNS_DIR / f"{mode}.wav"
        cp = subprocess.run(
            [sys.executable, __file__, "--worker", "--mode", mode, "--out-json", str(jp), "--out-wav", str(wp)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Worker {mode} failed:\n{cp.stdout}\n{cp.stderr}")
        r = json.loads(jp.read_text())
        assert r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"]
        results[mode] = r
        print(
            f"[{mode}] e2e={r['timings_s']['total_generate_e2e_s']:.4f}s "
            f"ar={r['timings_s']['ar_s']:.4f}s top_idx_sync={r['ar_cache_stats']['top_idx_sync_s']:.4f}s "
            f"io_wait={r['ar_cache_stats']['expert_io_wait_s']:.4f}s",
            flush=True,
        )
        time.sleep(2.0)

    cache_exact = results["uninstrumented"]["ar_cache_stats"]["hits"] == results["instrumented_sync"]["ar_cache_stats"]["hits"]
    assert cache_exact
    (EXP17_DIR / "experiment17_sync_profile.json").write_text(json.dumps(results, indent=2) + "\n")
    print("[DONE] saved experiment17_sync_profile.json", flush=True)


if __name__ == "__main__":
    main()
