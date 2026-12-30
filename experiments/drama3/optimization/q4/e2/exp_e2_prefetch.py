"""Experiment E2 — Expert Prefetch & I/O-GPU Overlap Optimization.

Investigates on top of local Q4 (`cap564_l0`):
  1. `base_564`: Stock `Exp23Q4Engine` miss loop (reference).
  2. `dma_batch`: Pipeline all ready `copy_stream` H2D DMAs first before queuing GPU compute (zero speculative reads).
  3. `cross_k2`: `dma_batch` + cross-layer prediction (top-2 previous-frame non-resident experts for layer L+1).
  4. `cross_k4`: `dma_batch` + cross-layer prediction (top-4).
  5. `cross_k8`: `dma_batch` + cross-layer prediction (top-8).
  6. `cross_k4_w6`: `cross_k4` with `io_workers=6`, `pinned_pool_size=32`.

Verifies exact bit-for-bit token and WAV SHA-256 parity vs baseline on every variant.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import torch
import torch.nn.functional as F

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.q4_engine import (
    Q4_EXPERT_TOTAL_BYTES,
    Exp23Q4Engine,
    Q4ExpertGpuView,
    Q4ExpertPinnedSlot,
)
from experiments.optimization.q4_feasibility.run_q4_benchmark import (
    CODEC_PATH,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    Q4_DIR,
    read_meminfo,
    read_nvme_sectors,
    read_vmstat,
    sha256_file,
)
from experiments.optimization.q4_feasibility.vram_campaign.exp_e1_cache_sweep import QUOTA_PRESETS
from src.drama3_optimized_engine import apply_accepted_cpu_runtime
from src.inference import Drama3State, apply_partial_rope_neox, rms_norm_gated, rms_norm_zero_centered, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule


class Q4PrefetchEngine(Exp23Q4Engine):
    """Subclass adding configurable DMA batching and cross-layer expert prediction."""

    def __init__(
        self,
        model_dir: Path,
        codec_path: Path,
        cache_quotas: tuple[int, ...],
        io_workers: int = 4,
        pinned_pool_size: int = 24,
        dma_batch: bool = False,
        cross_k: int = 0,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            codec_path=codec_path,
            io_workers=io_workers,
            pinned_pool_size=pinned_pool_size,
            cache_quotas=cache_quotas,
        )
        self.dma_batch = dma_batch
        self.cross_k = cross_k
        n_layers = int(self.tc["num_hidden_layers"])
        self.prev_frame_experts: list[list[int]] = [[] for _ in range(n_layers)]
        self.cur_frame_experts: list[list[int]] = [[] for _ in range(n_layers)]
        self.pending_prefetch: dict[tuple[int, int], tuple[Future, Q4ExpertPinnedSlot]] = {}
        self.prefetch_submitted = 0
        self.prefetch_hits = 0
        self.prefetch_wasted = 0
        self.prefetch_canceled = 0

    def reset_stats(self) -> None:
        super().reset_stats()
        if hasattr(self, "prefetch_submitted"):
            self.prefetch_submitted = 0
            self.prefetch_hits = 0
            self.prefetch_wasted = 0
            self.prefetch_canceled = 0

    def _release_cross_prefetch(self, lid: int, miss_set: set[int]) -> dict[int, tuple[Future, Q4ExpertPinnedSlot]]:
        hits: dict[int, tuple[Future, Q4ExpertPinnedSlot]] = {}
        for (p_lid, eid) in list(self.pending_prefetch.keys()):
            if p_lid != lid:
                continue
            fut, slot = self.pending_prefetch.pop((p_lid, eid))
            if eid in miss_set:
                hits[eid] = (fut, slot)
                self.prefetch_hits += 1
            else:
                if fut.cancel():
                    self.prefetch_canceled += 1
                else:
                    try:
                        fut.result()
                    except BaseException:
                        pass
                self.free_pinned.append(slot)
                self.prefetch_wasted += 1
        return hits

    def _schedule_cross_prefetch(self, next_lid: int) -> None:
        if self.cross_k <= 0 or next_lid >= int(self.tc["num_hidden_layers"]) or self.executor is None:
            return
        resident = self.vram_cache.resident_map
        cands = self.prev_frame_experts[next_lid][: self.cross_k]
        for eid in cands:
            if (next_lid, eid) in resident or (next_lid, eid) in self.pending_prefetch:
                continue
            if len(self.free_pinned) <= 10:
                break
            slot = self._try_acquire_ready_pinned_nonblocking()
            if slot is None:
                break
            ep = f"model.language_model.layers.{next_lid}.mlp.experts.{eid}"
            try:
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
            except BaseException:
                self.free_pinned.append(slot)
                raise
            self.pending_prefetch[(next_lid, eid)] = (fut, slot)
            self.prefetch_submitted += 1
            self.bytes_ssd_logical += Q4_EXPERT_TOTAL_BYTES

    @torch.no_grad()
    def forward_backbone(self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State, pos_int: int | None = None) -> torch.Tensor:
        res = super().forward_backbone(frames, positions, state, pos_int=pos_int)
        if frames.shape[0] == 1:
            self.prev_frame_experts = [list(c) for c in self.cur_frame_experts]
        else:
            # Drain any stale prefetches after prefill
            for _, (fut, slot) in list(self.pending_prefetch.items()):
                if not fut.cancel():
                    try:
                        fut.result()
                    except BaseException:
                        pass
                self.free_pinned.append(slot)
            self.pending_prefetch.clear()
        return res

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if not self.dma_batch and self.cross_k <= 0:
            return super()._run_backbone_layer(lid, x, positions, state)

        # Identical pre-MoE path as Exp23Q4Engine; custom AR MoE overlap + cross-layer prefetch
        if x.shape[1] != 1:
            return super()._run_backbone_layer(lid, x, positions, state)

        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            in_b = self._get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight")
            in_a = self._get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight")
            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")

            mixed_qkv = self._q4_dense_linear(h, f"{p}.linear_attn.in_proj_qkv").transpose(1, 2)
            z = self._q4_dense_linear(h, f"{p}.linear_attn.in_proj_z").reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            conv_state = state.conv_states[lid]
            pos_gt0 = (self._cur_decode_pos > 0) if (self._cur_decode_pos is not None) else (int(positions[0].item()) > 0)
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
            attn_out = self._q4_dense_linear(core_out, f"{p}.linear_attn.out_proj")
            del mixed_qkv, z, b, a, q, k, v, core_out
        else:
            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_states, gate = torch.chunk(self._q4_dense_linear(h, f"{p}.self_attn.q_proj").view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(self._q4_dense_linear(h, f"{p}.self_attn.k_proj").view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = self._q4_dense_linear(h, f"{p}.self_attn.v_proj").view(bsz, seq_len, n_kv, hd).transpose(1, 2)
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
            attn_out = self._q4_dense_linear(attn_out, f"{p}.self_attn.o_proj")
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

        eids = top_idx[0].tolist()
        self.cur_frame_experts[lid] = eids
        top_w_1d = top_w[0]
        cur_in_1 = h_mlp[0].unsqueeze(0)
        exp_acc_1d = exp_acc[0]

        cached_items: list[tuple[int, Q4ExpertGpuView]] = []
        miss_eids: list[tuple[int, int]] = []
        for k_pos, eid in enumerate(eids):
            view = self.vram_cache.lookup((lid, eid))
            if view is not None:
                cached_items.append((k_pos, view))
            else:
                miss_eids.append((k_pos, eid))

        miss_set = {eid for _, eid in miss_eids}
        prefetched = self._release_cross_prefetch(lid, miss_set)

        miss_items: list[tuple[int, int, Future, Q4ExpertPinnedSlot]] = []
        for k_pos, eid in miss_eids:
            if eid in prefetched:
                fut, pin_s = prefetched.pop(eid)
            else:
                pin_s = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                try:
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, pin_s)
                except BaseException:
                    self.free_pinned.append(pin_s)
                    raise
                self.bytes_ssd_logical += Q4_EXPERT_TOTAL_BYTES
            miss_items.append((k_pos, eid, fut, pin_s))

        # Overlap next layer predictive prefetch while GPU runs cached hits + current misses
        self._schedule_cross_prefetch(lid + 1)

        if cached_items:
            t_c0 = time.perf_counter()
            for k_pos, view in cached_items:
                co = self._run_q4_expert(cur_in_1, view.gw, view.gs, view.uw, view.us, view.dw, view.ds).squeeze(0)
                self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
            self.expert_compute_enqueue_s += time.perf_counter() - t_c0

        m = len(miss_items)
        if m > 0:
            pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
            try:
                while pending:
                    t_io = time.perf_counter()
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    self.expert_io_wait_s += time.perf_counter() - t_io
                    ready_idxs = sorted(pending.pop(f) for f in done)

                    if self.dma_batch:
                        # Queue ALL ready H2D DMAs first on copy_stream before enqueueing GPU compute
                        with torch.cuda.stream(self.copy_stream):
                            for idx in ready_idxs:
                                _, _, fut, pin_slot = miss_items[idx]
                                self.expert_preadv_calls += int(fut.result())
                                gslot = self.gpu_slots[idx]
                                self.copy_stream.wait_event(self.slot_compute_done[idx])
                                gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                self.slot_copy_done[idx].record(self.copy_stream)
                                self._mark_pinned_slot_pending_copy(pin_slot)
                                self.bytes_h2d += Q4_EXPERT_TOTAL_BYTES
                                self.h2d_calls += 1
                                self.experts_loaded += 1
                        for idx in ready_idxs:
                            k_pos = miss_items[idx][0]
                            gslot = self.gpu_slots[idx]
                            default_stream.wait_event(self.slot_copy_done[idx])
                            t_c0 = time.perf_counter()
                            co = self._run_q4_expert(cur_in_1, gslot.gw, gslot.gs, gslot.uw, gslot.us, gslot.dw, gslot.ds).squeeze(0)
                            self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                            self.expert_compute_enqueue_s += time.perf_counter() - t_c0
                    else:
                        for idx in ready_idxs:
                            k_pos, _, fut, pin_slot = miss_items[idx]
                            self.expert_preadv_calls += int(fut.result())
                            gslot = self.gpu_slots[idx]
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.slot_compute_done[idx])
                                gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                self.slot_copy_done[idx].record(self.copy_stream)
                                self._mark_pinned_slot_pending_copy(pin_slot)
                            self.bytes_h2d += Q4_EXPERT_TOTAL_BYTES
                            self.h2d_calls += 1
                            self.experts_loaded += 1

                            default_stream.wait_event(self.slot_copy_done[idx])
                            t_c0 = time.perf_counter()
                            co = self._run_q4_expert(cur_in_1, gslot.gw, gslot.gs, gslot.uw, gslot.us, gslot.dw, gslot.ds).squeeze(0)
                            self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                            self.expert_compute_enqueue_s += time.perf_counter() - t_c0

                for idx in range(m):
                    _, eid, _, pin_s = miss_items[idx]
                    self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                    self.slot_compute_done[idx].record(default_stream)
                    self.free_pinned.append(pin_s)
            finally:
                for f_rem in list(pending.keys()):
                    idx = pending[f_rem]
                    try:
                        f_rem.result()
                    except BaseException:
                        pass
                    self.free_pinned.append(miss_items[idx][3])

        for kp in range(len(eids)):
            exp_acc_1d.add_(self.exp_slots_buf[kp])

        return residual + (exp_acc + se_out).view_as(residual)

    def close(self) -> None:
        if hasattr(self, "pending_prefetch"):
            for _, (fut, slot) in list(self.pending_prefetch.items()):
                if not fut.cancel():
                    try:
                        fut.result()
                    except BaseException:
                        pass
                self.free_pinned.append(slot)
            self.pending_prefetch.clear()
        super().close()


CONFIGS = {
    "base_564": dict(dma_batch=False, cross_k=0, io_workers=4, pinned_pool_size=24),
    "dma_batch": dict(dma_batch=True, cross_k=0, io_workers=4, pinned_pool_size=24),
    "cross_k2": dict(dma_batch=True, cross_k=2, io_workers=4, pinned_pool_size=24),
    "cross_k4": dict(dma_batch=True, cross_k=4, io_workers=4, pinned_pool_size=24),
    "cross_k8": dict(dma_batch=True, cross_k=8, io_workers=4, pinned_pool_size=24),
    "cross_k4_w6": dict(dma_batch=True, cross_k=4, io_workers=6, pinned_pool_size=32),
}


def run_single(cfg_name: str, rep: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    cfg = CONFIGS[cfg_name]
    sec0 = read_nvme_sectors()
    vm0 = read_vmstat()
    engine = Q4PrefetchEngine(Q4_DIR, CODEC_PATH, cache_quotas=QUOTA_PRESETS["cap564_l0"], **cfg)
    res = engine.generate(DEFAULT_PROMPT, out_wav, max_new_frames=200, seed=DEFAULT_SEED)
    sec1 = read_nvme_sectors()
    vm1 = read_vmstat()
    n_fr = int(res["generated_frames"])
    ar_s = float(res["ar_s"])
    rec = {
        "cfg": cfg_name,
        "rep": rep,
        "e2e_s": float(res["total_generate_e2e_s"]),
        "prefill_s": float(res["prefill_s"]),
        "ar_s": ar_s,
        "per_frame_ms": ar_s * 1000.0 / n_fr,
        "io_wait_s": float(res["ar_io_wait_s"]),
        "compute_s": float(res["ar_compute_s"]),
        "prefetch_submitted": int(engine.prefetch_submitted),
        "prefetch_hits": int(engine.prefetch_hits),
        "prefetch_wasted": int(engine.prefetch_wasted),
        "prefetch_canceled": int(engine.prefetch_canceled),
        "ssd_logical_mb": float(res["ar_ssd_bytes"]) / 1e6,
        "h2d_mb": float(res["ar_h2d_bytes"]) / 1e6,
        "nvme_disk_mb": (sec1 - sec0) * 512 / 1e6,
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "wav_sha256": sha256_file(out_wav),
        "frames": n_fr,
    }
    assert rec["wav_sha256"] == "f474b6d831773b4e356eba088a00fe3eff6592469286c427ea3910e7ef9bc49e", (
        f"Parity mismatch on {cfg_name}: {rec['wav_sha256']}"
    )
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{cfg_name}#r{rep}] e2e={rec['e2e_s']:.4f}s ar={ar_s:.3f}s ({rec['per_frame_ms']:.1f}ms/fr) "
        f"io_wait={rec['io_wait_s']:.3f}s | pf_sub={rec['prefetch_submitted']} pf_hit={rec['prefetch_hits']} "
        f"pf_waste={rec['prefetch_wasted']} pf_canc={rec['prefetch_canceled']} ssd={rec['ssd_logical_mb']:.0f}MB pswp={rec['pswpout_delta']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--cfg", default="base_564")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()
    if args.single:
        run_single(args.cfg, args.rep, Path(args.out_json), Path(args.out_wav))
        return

    out_dir = _THIS_DIR / "e2_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = list(CONFIGS.keys())
    all_runs: list[dict] = []
    # 1 warmup
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--single", "--cfg", "base_564", "--rep", "0", "--out-json", str(out_dir / "warm.json"), "--out-wav", str(out_dir / "warm.wav")],
        cwd=str(REPO_ROOT), check=True,
    )
    for rep, order in [(1, cfgs), (2, list(reversed(cfgs)))]:
        for c in order:
            oj = out_dir / f"{c}_r{rep}.json"
            ow = out_dir / f"{c}_r{rep}.wav"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", "--cfg", c, "--rep", str(rep), "--out-json", str(oj), "--out-wav", str(ow)],
                cwd=str(REPO_ROOT), check=True,
            )
            all_runs.append(json.loads(oj.read_text()))

    summary = {}
    for c in cfgs:
        rs = [r for r in all_runs if r["cfg"] == c]
        sub = rs[0]["prefetch_submitted"]
        hit = rs[0]["prefetch_hits"]
        summary[c] = {
            "mean_e2e_s": round(statistics.mean(r["e2e_s"] for r in rs), 4),
            "mean_ar_s": round(statistics.mean(r["ar_s"] for r in rs), 4),
            "mean_per_frame_ms": round(statistics.mean(r["per_frame_ms"] for r in rs), 2),
            "mean_io_wait_s": round(statistics.mean(r["io_wait_s"] for r in rs), 3),
            "prefetch_submitted": sub,
            "prefetch_hits": hit,
            "prefetch_hit_rate_pct": round(100.0 * hit / max(1, sub), 1) if sub else 0.0,
            "prefetch_wasted": rs[0]["prefetch_wasted"],
            "prefetch_canceled": rs[0]["prefetch_canceled"],
            "ssd_logical_mb": round(rs[0]["ssd_logical_mb"], 1),
            "mean_nvme_disk_mb": round(statistics.mean(r["nvme_disk_mb"] for r in rs), 1),
            "wav_sha256": rs[0]["wav_sha256"],
        }
    (_THIS_DIR / "e2_results.json").write_text(json.dumps({"runs": all_runs, "summary": summary}, indent=2))
    print("\n=== E2 SUMMARY ===", flush=True)
    for c in cfgs:
        s = summary[c]
        print(
            f"{c:14s} | e2e={s['mean_e2e_s']:.4f}s ar={s['mean_ar_s']:.4f}s ({s['mean_per_frame_ms']:.1f}ms/fr) "
            f"io_wait={s['mean_io_wait_s']:.3f}s pf_hit={s['prefetch_hits']}/{s['prefetch_submitted']} ({s['prefetch_hit_rate_pct']:.1f}%) "
            f"waste={s['prefetch_wasted']} ssd={s['ssd_logical_mb']:.1f}MB",
            flush=True,
        )


if __name__ == "__main__":
    main()
