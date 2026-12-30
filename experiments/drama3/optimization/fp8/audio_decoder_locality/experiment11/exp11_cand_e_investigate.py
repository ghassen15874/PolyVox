"""Experiment 11 — Candidate E (Layer Execution & Memory Reuse) Read-Only Investigation.

Strictly read-only investigation under accepted Candidate A runtime
(`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`).
Does NOT modify `src/inference.py`, `src/dac_codec.py`, accepted Exp 4B/6/9 engines,
or baseline files. Keeps C1 (RMSNorm), C2 (RoPE), C3 (expand/GQA), C4 (KV cat), and
D1 (w13) excluded so Candidate E's layer execution & memory reuse effects are isolated.

Modes:
  --mode audit         : Single-layer (decode S=1 & prefill S=23), prefill_tower (S=23),
                         memory/allocation profiler breakdown, and workspace reuse telemetry.
  --mode worker        : Isolated subprocess trajectory & 27-step golden parity benchmark.
  --mode e2e-worker    : Isolated subprocess full E2E (CandidateCEngine + Exp 9 DAC) run.
  --mode suite         : Full mirrored multi-round orchestration writing JSON summary.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
HELLO_TEXT = "Hello world!"

VARIANTS = [
    "E0_ref",
    "E1_layer_desc_hoist",
    "E2_activation_workspace",
    "E3_intra_layer_reorg",
    "E4_gqa_scratch_only",
    "E4b_full_workspace_reuse",
]


def apply_candidate_a_runtime() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def read_cpu_freqs_mhz() -> list[float]:
    return [
        int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text().strip()) / 1000.0
        for c in range(8)
    ]


def read_proc_stat_cpu() -> tuple[int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return sum(vals), sum(vals) - idle
    return 1, 0


def read_proc_status_ctxt() -> dict[str, int]:
    vol, nonvol = 0, 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split(":")[1].strip())
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split(":")[1].strip())
    return {"voluntary": vol, "nonvoluntary": nonvol}


@dataclass(frozen=True)
class LayerDescriptor:
    layer_idx: int
    tok_emb_w: torch.Tensor
    enorm_w: torch.Tensor
    hnorm_w: torch.Tensor
    eh_w: torch.Tensor
    eh_w_t: torch.Tensor
    attn_norm_w: torch.Tensor
    wqkv_w: torch.Tensor
    wqkv_w_t: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    wo_w: torch.Tensor
    wo_w_t: torch.Tensor
    ffn_norm_w: torch.Tensor
    w1_w: torch.Tensor
    w1_w_t: torch.Tensor
    w2_w: torch.Tensor
    w2_w_t: torch.Tensor
    w3_w: torch.Tensor
    w3_w_t: torch.Tensor
    final_norm_w: torch.Tensor


class LayerWorkspacePool:
    """Static reusable BF16 scratchpad pool across all 13 AudioDecoder layers + 9 heads."""

    def __init__(self, max_seq: int = 1, max_kv_len: int = 128, use_act: bool = True, use_gqa: bool = True) -> None:
        self.use_act = use_act
        self.use_gqa = use_gqa
        self.max_seq = 0
        self.max_kv_len = 0
        self.h_ping: list[torch.Tensor] = []
        self.eh_in = torch.empty(0, dtype=torch.bfloat16)
        self.mixed_res = torch.empty(0, dtype=torch.bfloat16)
        self.qkv_buf = torch.empty(0, dtype=torch.bfloat16)
        self.attn_mlp_out = torch.empty(0, dtype=torch.bfloat16)
        self.mlp_u = torch.empty(0, dtype=torch.bfloat16)
        self.mlp_v = torch.empty(0, dtype=torch.bfloat16)
        self.logits_buf = torch.empty(0, dtype=torch.bfloat16)
        self.k_rep_flat = torch.empty(0, dtype=torch.bfloat16)
        self.v_rep_flat = torch.empty(0, dtype=torch.bfloat16)
        self.ensure_seq(max_seq)
        if use_gqa:
            self.ensure_kv(max_kv_len)

    def ensure_seq(self, seq_len: int) -> None:
        if not self.use_act or seq_len <= self.max_seq:
            return
        self.max_seq = seq_len
        self.h_ping = [
            torch.empty((seq_len, 2048), dtype=torch.bfloat16, device="cpu"),
            torch.empty((seq_len, 2048), dtype=torch.bfloat16, device="cpu"),
        ]
        self.eh_in = torch.empty((seq_len, 4096), dtype=torch.bfloat16, device="cpu")
        self.mixed_res = torch.empty((seq_len, 2048), dtype=torch.bfloat16, device="cpu")
        self.qkv_buf = torch.empty((seq_len, 9216), dtype=torch.bfloat16, device="cpu")
        self.attn_mlp_out = torch.empty((seq_len, 2048), dtype=torch.bfloat16, device="cpu")
        self.mlp_u = torch.empty((seq_len, 6144), dtype=torch.bfloat16, device="cpu")
        self.mlp_v = torch.empty((seq_len, 6144), dtype=torch.bfloat16, device="cpu")
        self.logits_buf = torch.empty((seq_len, 4096), dtype=torch.bfloat16, device="cpu")

    def ensure_kv(self, kv_len: int, n_head: int = 16, head_dim: int = 256) -> None:
        if not self.use_gqa or kv_len <= self.max_kv_len:
            return
        self.max_kv_len = max(kv_len, 128)
        need = n_head * self.max_kv_len * head_dim
        self.k_rep_flat = torch.empty(need, dtype=torch.bfloat16, device="cpu")
        self.v_rep_flat = torch.empty(need, dtype=torch.bfloat16, device="cpu")

    def pool_bytes(self) -> int:
        tensors = [
            *self.h_ping,
            self.eh_in,
            self.mixed_res,
            self.qkv_buf,
            self.attn_mlp_out,
            self.mlp_u,
            self.mlp_v,
            self.logits_buf,
            self.k_rep_flat,
            self.v_rep_flat,
        ]
        return sum(t.numel() * t.element_size() for t in tensors)


def build_layer_descriptors(get_tensor_fn, n_shared: int = 4, n_mtp: int = 9):
    shared_descs: list[LayerDescriptor] = []
    mtp_descs: list[LayerDescriptor] = []
    head_w_t: list[torch.Tensor] = []

    def make_desc(layer_idx: int, prefix: str, emb_key: str) -> LayerDescriptor:
        eh = get_tensor_fn(f"{prefix}.eh_proj.weight")
        wqkv = get_tensor_fn(f"{prefix}.transformer_layer.attention.wqkv.weight")
        wo = get_tensor_fn(f"{prefix}.transformer_layer.attention.wo.weight")
        w1 = get_tensor_fn(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = get_tensor_fn(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = get_tensor_fn(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        return LayerDescriptor(
            layer_idx=layer_idx,
            tok_emb_w=get_tensor_fn(f"{prefix}.{emb_key}"),
            enorm_w=get_tensor_fn(f"{prefix}.enorm.weight"),
            hnorm_w=get_tensor_fn(f"{prefix}.hnorm.weight"),
            eh_w=eh,
            eh_w_t=eh.t(),
            attn_norm_w=get_tensor_fn(f"{prefix}.transformer_layer.attention_norm.weight"),
            wqkv_w=wqkv,
            wqkv_w_t=wqkv.t(),
            q_norm_w=get_tensor_fn(f"{prefix}.transformer_layer.attention.q_norm.weight"),
            k_norm_w=get_tensor_fn(f"{prefix}.transformer_layer.attention.k_norm.weight"),
            wo_w=wo,
            wo_w_t=wo.t(),
            ffn_norm_w=get_tensor_fn(f"{prefix}.transformer_layer.ffn_norm.weight"),
            w1_w=w1,
            w1_w_t=w1.t(),
            w2_w=w2,
            w2_w_t=w2.t(),
            w3_w=w3,
            w3_w_t=w3.t(),
            final_norm_w=get_tensor_fn(f"{prefix}.final_layernorm.weight"),
        )

    for i in range(n_shared):
        shared_descs.append(make_desc(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight"))
    for r in range(n_mtp):
        mtp_descs.append(make_desc(n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight"))
        head_w_t.append(get_tensor_fn(f"audio_decoder_mtp.heads.{r}.weight").t())
    return shared_descs, mtp_descs, head_w_t


class CandidateETowerRunner:
    """Variant dispatcher isolating Candidate E layer-execution & memory-reuse transforms."""

    def __init__(self, variant: str, get_tensor_fn, rope_fn, n_head: int, n_kv: int, head_dim: int, eps: float) -> None:
        self.variant = variant
        self.get_tensor = get_tensor_fn
        self.rope_fn = rope_fn
        self.n_head = n_head
        self.n_kv = n_kv
        self.hd = head_dim
        self.eps = eps
        self.q_w_dim = n_head * head_dim
        self.kv_w_dim = n_kv * head_dim
        self.n_rep = n_head // n_kv

        self.shared_descs, self.mtp_descs, self.head_w_t = build_layer_descriptors(get_tensor_fn)
        use_act = variant in ("E2_activation_workspace", "E3_intra_layer_reorg", "E4b_full_workspace_reuse")
        use_gqa = variant in ("E4_gqa_scratch_only", "E4b_full_workspace_reuse")
        self.pool = LayerWorkspacePool(max_seq=1, max_kv_len=128, use_act=use_act, use_gqa=use_gqa) if (use_act or use_gqa) else None

    def run_layer(
        self,
        desc: LayerDescriptor,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        tower_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        out_ping_slot: int = 0,
    ) -> torch.Tensor:
        from src.inference import apply_partial_rope_interleaved, rms_norm_zero_centered

        seq_len = hidden_states.shape[0]
        eps = self.eps
        n_head, n_kv, hd = self.n_head, self.n_kv, self.hd
        q_w_dim, kv_w_dim = self.q_w_dim, self.kv_w_dim

        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, desc.tok_emb_w.shape[0] - 1), desc.tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)

        use_act = self.variant in ("E2_activation_workspace", "E3_intra_layer_reorg", "E4b_full_workspace_reuse")
        use_reorg = self.variant in ("E3_intra_layer_reorg", "E4b_full_workspace_reuse")
        use_gqa_pool = self.variant in ("E4_gqa_scratch_only", "E4b_full_workspace_reuse")

        if not use_act:
            mixed = torch.mm(
                torch.cat(
                    [
                        rms_norm_zero_centered(emb, desc.enorm_w, eps),
                        rms_norm_zero_centered(hidden_states, desc.hnorm_w, eps),
                    ],
                    dim=-1,
                ),
                desc.eh_w_t,
            )
            normed_in = rms_norm_zero_centered(mixed, desc.attn_norm_w, eps)
            q, gate, k, v = torch.mm(normed_in, desc.wqkv_w_t).split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)
            q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), desc.q_norm_w, eps)
            k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), desc.k_norm_w, eps)
            v = v.view(seq_len, n_kv, hd)
            cos, sin = self.rope_fn(positions)
            q, k = apply_partial_rope_interleaved(q, k, cos, sin)

            q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if desc.layer_idx in tower_kv:
                pk, pv = tower_kv[desc.layer_idx]
                k_b = torch.cat([pk, k_b], dim=2)
                v_b = torch.cat([pv, v_b], dim=2)
            tower_kv[desc.layer_idx] = (k_b, v_b)

            if use_gqa_pool:
                kv_len = k_b.shape[2]
                self.pool.ensure_kv(kv_len, n_head, hd)
                n_el = n_head * kv_len * hd
                k_5d = self.pool.k_rep_flat[:n_el].view(1, n_kv, self.n_rep, kv_len, hd)
                v_5d = self.pool.v_rep_flat[:n_el].view(1, n_kv, self.n_rep, kv_len, hd)
                k_5d.copy_(k_b.unsqueeze(2).expand(1, n_kv, self.n_rep, kv_len, hd))
                v_5d.copy_(v_b.unsqueeze(2).expand(1, n_kv, self.n_rep, kv_len, hd))
                k_rep = k_5d.view(1, n_head, kv_len, hd)
                v_rep = v_5d.view(1, n_head, kv_len, hd)
            else:
                k_rep = k_b.repeat_interleave(self.n_rep, dim=1)
                v_rep = v_b.repeat_interleave(self.n_rep, dim=1)

            attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
            attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
            attn_out = torch.mm(attended * torch.sigmoid(gate), desc.wo_w_t)
            res1 = mixed + attn_out
            ffn_in = rms_norm_zero_centered(res1, desc.ffn_norm_w, eps)
            res2 = res1 + torch.mm(F.silu(torch.mm(ffn_in, desc.w1_w_t)) * torch.mm(ffn_in, desc.w3_w_t), desc.w2_w_t)
            return rms_norm_zero_centered(res2, desc.final_norm_w, eps)

        # Static Workspace Pool execution path (E2, E3, E4b)
        pool = self.pool
        pool.ensure_seq(seq_len)
        eh_in = pool.eh_in[:seq_len]
        eh_in[:, :2048].copy_(rms_norm_zero_centered(emb, desc.enorm_w, eps))
        eh_in[:, 2048:].copy_(rms_norm_zero_centered(hidden_states, desc.hnorm_w, eps))

        mixed_res = pool.mixed_res[:seq_len]
        torch.mm(eh_in, desc.eh_w_t, out=mixed_res)
        normed_in = rms_norm_zero_centered(mixed_res, desc.attn_norm_w, eps)

        qkv_buf = pool.qkv_buf[:seq_len]
        torch.mm(normed_in, desc.wqkv_w_t, out=qkv_buf)
        q, gate, k, v = qkv_buf.split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)

        if use_reorg:
            # E3/E4b: Activate gate immediately while qkv_buf (18 KiB at S=1) is still L1d-hot
            torch.sigmoid_(gate)

        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), desc.q_norm_w, eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), desc.k_norm_w, eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self.rope_fn(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if desc.layer_idx in tower_kv:
            pk, pv = tower_kv[desc.layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        else:
            v_b = v_b.contiguous().clone()
        tower_kv[desc.layer_idx] = (k_b, v_b)

        if use_gqa_pool:
            kv_len = k_b.shape[2]
            pool.ensure_kv(kv_len, n_head, hd)
            n_el = n_head * kv_len * hd
            k_5d = pool.k_rep_flat[:n_el].view(1, n_kv, self.n_rep, kv_len, hd)
            v_5d = pool.v_rep_flat[:n_el].view(1, n_kv, self.n_rep, kv_len, hd)
            k_5d.copy_(k_b.unsqueeze(2).expand(1, n_kv, self.n_rep, kv_len, hd))
            v_5d.copy_(v_b.unsqueeze(2).expand(1, n_kv, self.n_rep, kv_len, hd))
            k_rep = k_5d.view(1, n_head, kv_len, hd)
            v_rep = v_5d.view(1, n_head, kv_len, hd)
        else:
            k_rep = k_b.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_b.repeat_interleave(self.n_rep, dim=1)

        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended_flat = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)

        if not use_reorg:
            torch.sigmoid_(gate)
        gate.mul_(attended_flat)

        attn_mlp_out = pool.attn_mlp_out[:seq_len]
        torch.mm(gate, desc.wo_w_t, out=attn_mlp_out)
        mixed_res.add_(attn_mlp_out)  # mixed_res now holds res1

        ffn_in = rms_norm_zero_centered(mixed_res, desc.ffn_norm_w, eps)
        mlp_u = pool.mlp_u[:seq_len]
        mlp_v = pool.mlp_v[:seq_len]
        torch.mm(ffn_in, desc.w1_w_t, out=mlp_u)
        F.silu(mlp_u, inplace=True)
        torch.mm(ffn_in, desc.w3_w_t, out=mlp_v)
        mlp_u.mul_(mlp_v)
        torch.mm(mlp_u, desc.w2_w_t, out=attn_mlp_out)
        mixed_res.add_(attn_mlp_out)  # mixed_res now holds res2

        out = rms_norm_zero_centered(mixed_res, desc.final_norm_w, eps)
        # Copy into ping-pong slot only if callers keep cross-layer static h storage
        h_slot = pool.h_ping[out_ping_slot][:seq_len]
        h_slot.copy_(out)
        return h_slot

    def head_logits(self, r_idx: int, h: torch.Tensor) -> torch.Tensor:
        if self.pool is not None and self.pool.use_act:
            s = h.shape[0]
            self.pool.ensure_seq(s)
            out = self.pool.logits_buf[:s]
            torch.mm(h, self.head_w_t[r_idx], out=out)
            return out
        return torch.mm(h, self.head_w_t[r_idx])


def compare_tensors(ref: torch.Tensor, cur: torch.Tensor) -> dict:
    rf, cf = ref.float(), cur.float()
    d = (rf - cf).abs()
    return {
        "bit_exact": bool(torch.equal(ref, cur)),
        "max_abs_diff": float(d.max().item()),
        "mean_abs_diff": float(d.mean().item()),
        "rel_l2": float(torch.linalg.norm(d) / max(1e-12, float(torch.linalg.norm(rf)))),
        "cos_sim": float(F.cosine_similarity(rf.flatten(), cf.flatten(), dim=0).item()),
    }


def make_decode_fn(dec, runner: CandidateETowerRunner, temperature: float = 0.0, top_k: int = 1, top_p: float = 1.0):
    from src.inference import CODEBOOK_TOP_K, sample_top_k_top_p

    if runner is None:
        return dec.decode_cpu_tower

    def custom_decode(hidden_state, pos_int, input_frame, main_tok, tower_kv, temperature=temperature, top_k=top_k, top_p=top_p, record_golden=False):
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu")
        cb0_d = (main_tok - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
        label_is_sem = dec._is_semantic(main_tok)
        sh_in = dec._shared_input(input_frame)
        h = hidden_state
        slot = 0
        shared_hs = []
        for desc in runner.shared_descs:
            h = runner.run_layer(
                desc, h, cb0_d, label_is_sem, sh_in if desc.layer_idx == 0 else None, pos, tower_kv, out_ping_slot=slot
            )
            slot ^= 1
            if record_golden:
                shared_hs.append(h.clone())
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        mtp_hs = []
        mtp_logits = []
        for r, desc in enumerate(runner.mtp_descs):
            h = runner.run_layer(desc, h, codes[-1], label_is_sem, None, pos, tower_kv, out_ping_slot=slot)
            slot ^= 1
            cb_logits = runner.head_logits(r, h)
            if record_golden:
                mtp_hs.append(h.clone())
                mtp_logits.append(cb_logits.clone())
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        out_f = torch.stack([main_tok, *codes], dim=-1)
        if record_golden:
            return out_f, {"shared_hs": shared_hs, "mtp_hs": mtp_hs, "mtp_logits": mtp_logits}
        return out_f

    return custom_decode


def make_prefill_fn(dec, runner: CandidateETowerRunner):
    if runner is None:
        return dec.prefill_tower

    def custom_prefill(hidden_states, positions, input_frames, next_frames, tower_kv):
        h = hidden_states
        pos = positions
        nf = next_frames
        sh_in = dec._shared_input(input_frames)
        label_is_sem = dec._is_semantic(nf[:, 0])
        slot = 0
        for desc in runner.shared_descs:
            h = runner.run_layer(
                desc, h, nf[:, 1], label_is_sem, sh_in if desc.layer_idx == 0 else None, pos, tower_kv, out_ping_slot=slot
            )
            slot ^= 1
        for r, desc in enumerate(runner.mtp_descs):
            h = runner.run_layer(desc, h, nf[:, 1 + r], label_is_sem, None, pos, tower_kv, out_ping_slot=slot)
            slot ^= 1

    return custom_prefill


# ---------------------------------------------------------------------------
# Stage 1: Dependency, Allocation Profile & Isolated Microbenchmarks
# ---------------------------------------------------------------------------
def run_audit() -> dict:
    apply_candidate_a_runtime()
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )

    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    def copy_kv(src):
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    kv_post_prefill: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        kv_post_prefill,
    )
    dec.decode_cpu_tower(
        steps[0]["hidden_state"],
        steps[0]["pos_int"],
        steps[0]["input_frame"],
        steps[0]["expected_out_frame"][:, 0],
        kv_post_prefill,
    )

    # Probe exact allocation, copy, isolated single-layer & full prefill behavior across all variants
    runners = {
        v: (
            None
            if v == "E0_ref"
            else CandidateETowerRunner(v, dec._get_dense_cpu, dec._tower_rope, dec.n_head, dec.n_kv, dec.head_dim, dec.eps)
        )
        for v in VARIANTS
    }

    st_s = steps[1]
    pos_s1 = torch.tensor([st_s["pos_int"]], dtype=torch.int64)
    cb0_s1 = (st_s["expected_out_frame"][:, 0] - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
    sem_s1 = dec._is_semantic(st_s["expected_out_frame"][:, 0])
    sh_s1 = dec._shared_input(st_s["input_frame"])
    kv_frozen = copy_kv(kv_post_prefill)

    # Golden single-layer decode output & prefill tower KV
    ref_layer0_out = dec._run_tower_layer(
        0, "audio_decoder_mtp_shared.layers.0", "semantic_embedding.weight",
        st_s["hidden_state"], cb0_s1, sem_s1, sh_s1, pos_s1, copy_kv(kv_frozen)
    )
    kv_prefill_ref: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        kv_prefill_ref,
    )

    single_layer_decode = {}
    prefill_benchmarks = {}
    profiler_frames = {}

    for v in VARIANTS:
        r = runners[v]
        # 1) Single-layer S=1 decode microbenchmark
        def layer0_call(kv_d, runner=r):
            if runner is None:
                return dec._run_tower_layer(
                    0, "audio_decoder_mtp_shared.layers.0", "semantic_embedding.weight",
                    st_s["hidden_state"], cb0_s1, sem_s1, sh_s1, pos_s1, kv_d,
                )
            return runner.run_layer(runner.shared_descs[0], st_s["hidden_state"], cb0_s1, sem_s1, sh_s1, pos_s1, kv_d, 0)

        for _ in range(25):
            _ = layer0_call(copy_kv(kv_frozen))
        ts_l0 = []
        for _ in range(150):
            kv_tmp = {0: (kv_frozen[0][0].clone(), kv_frozen[0][1].clone())}
            t0 = time.perf_counter()
            out_l0 = layer0_call(kv_tmp)
            ts_l0.append((time.perf_counter() - t0) * 1000.0)
        single_layer_decode[v] = {
            "latency_ms": stats_summary(ts_l0),
            "error_vs_ref": compare_tensors(ref_layer0_out, out_l0),
        }

        # 2) Isolated S=23 prefill_tower microbenchmark (all 13 layers)
        pf_fn = make_prefill_fn(dec, r)
        kv_pf_check: dict = {}
        pf_fn(
            prefill_args["hidden_states"],
            prefill_args["positions"],
            prefill_args["input_frames"],
            prefill_args["next_frames"],
            kv_pf_check,
        )
        max_pf_k_diff = max(
            float((kv_prefill_ref[idx][0].float() - kv_pf_check[idx][0].float()).abs().max().item())
            for idx in range(13)
        )
        max_pf_v_diff = max(
            float((kv_prefill_ref[idx][1].float() - kv_pf_check[idx][1].float()).abs().max().item())
            for idx in range(13)
        )
        for _ in range(3):
            pf_fn(
                prefill_args["hidden_states"],
                prefill_args["positions"],
                prefill_args["input_frames"],
                prefill_args["next_frames"],
                {},
            )
        ts_pf = []
        for _ in range(15):
            kv_p = {}
            t0 = time.perf_counter()
            pf_fn(
                prefill_args["hidden_states"],
                prefill_args["positions"],
                prefill_args["input_frames"],
                prefill_args["next_frames"],
                kv_p,
            )
            ts_pf.append((time.perf_counter() - t0) * 1000.0)
        prefill_benchmarks[v] = {
            "latency_ms": stats_summary(ts_pf),
            "kv_max_abs_k": max_pf_k_diff,
            "kv_max_abs_v": max_pf_v_diff,
            "bit_exact_kv": (max_pf_k_diff == 0.0 and max_pf_v_diff == 0.0),
        }

        # 3) torch.profiler full 1-frame S=1 memory & op telemetry (warm up workspace pool first!)
        dec_fn = make_decode_fn(dec, r)
        dec_fn(st_s["hidden_state"], st_s["pos_int"], st_s["input_frame"], st_s["expected_out_frame"][:, 0], copy_kv(kv_frozen))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(3):
                dec_fn(st_s["hidden_state"], st_s["pos_int"], st_s["input_frame"], st_s["expected_out_frame"][:, 0], copy_kv(kv_frozen))
        kavgs = prof.key_averages()
        by_op = {
            e.key: {
                "count": e.count / 3.0,
                "mem_kib": e.self_cpu_memory_usage / (3.0 * 1024.0),
                "self_cpu_ms": e.self_cpu_time_total / 3000.0,
            }
            for e in kavgs
        }
        tracked = ["aten::empty", "aten::empty_strided", "aten::cat", "aten::copy_", "aten::_to_copy", "aten::mm", "aten::t", "aten::mul", "aten::add", "aten::pow", "aten::silu", "aten::silu_", "aten::sigmoid", "aten::sigmoid_", "aten::mul_", "aten::add_"]
        profiler_frames[v] = {
            "total_self_cpu_alloc_mib": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (3.0 * 1024.0 ** 2),
            "total_aten_calls": sum(e.count for e in kavgs) / 3.0,
            "self_cpu_ms": sum(e.self_cpu_time_total for e in kavgs) / 3000.0,
            "workspace_pool_kib": (r.pool.pool_bytes() / 1024.0) if (r is not None and r.pool is not None) else 0.0,
            "tracked_ops": {k: by_op[k] for k in tracked if k in by_op},
            "top10_mem_ops": [
                {
                    "op": e.key,
                    "count": e.count / 3.0,
                    "mem_kib": e.self_cpu_memory_usage / (3.0 * 1024.0),
                }
                for e in sorted(kavgs, key=lambda x: x.self_cpu_memory_usage, reverse=True)[:10]
            ],
        }

    # Quantify workspace reuse traffic for S=1 decode & S=23 prefill
    # Per layer routed through static pool (if full S=1 workspace):
    # - eh_in(8KiB) + mixed_res/res1/res2(4KiB) + qkv_buf(18KiB) + gate/attn_out(4KiB) + mlp_u/v(24KiB) + h_ping(4KiB)
    #   + GQA k/v scratch (16*24*256*2B*2 = 384 KiB at kv_len=24)
    return {
        "decode_s1_single_layer": single_layer_decode,
        "prefill_s23_tower": prefill_benchmarks,
        "profiler_frame_allocations": profiler_frames,
    }


# ---------------------------------------------------------------------------
# Stage 2: Full Isolated AudioDecoder Trajectory & 27-Step Parity Worker
# ---------------------------------------------------------------------------
def run_worker(variant: str, round_idx: int) -> dict:
    apply_candidate_a_runtime()
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )

    proc = psutil.Process()
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    t_p0 = time.perf_counter()
    runner = (
        None
        if variant == "E0_ref"
        else CandidateETowerRunner(variant, dec._get_dense_cpu, dec._tower_rope, dec.n_head, dec.n_kv, dec.head_dim, dec.eps)
    )
    prefill_fn = make_prefill_fn(dec, runner)
    decode_fn = make_decode_fn(dec, runner)
    prep_s = time.perf_counter() - t_p0

    def copy_kv(src):
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    # Full 27-step parity + prefill time
    kv0: dict = {}
    t_pf0 = time.perf_counter()
    prefill_fn(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        kv0,
    )
    prefill_s = time.perf_counter() - t_pf0

    exact_tokens = 0
    total_tokens = 0
    max_sh, max_mtp, max_log = 0.0, 0.0, 0.0
    worst_log_cmp = None
    gmap = {g["step"]: g for g in golden["golden_steps"]}
    for k, st in enumerate(steps):
        mt = st["expected_out_frame"][:, 0]
        rec_g = k in gmap
        res = decode_fn(st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv0, record_golden=rec_g)
        if rec_g:
            out_f, gd = res
            gs = gmap[k]
            for a, b in zip(gs["shared_hs"], gd["shared_hs"]):
                max_sh = max(max_sh, float((a.float() - b.float()).abs().max().item()))
            for a, b in zip(gs["mtp_hs"], gd["mtp_hs"]):
                max_mtp = max(max_mtp, float((a.float() - b.float()).abs().max().item()))
            for a, b in zip(gs["mtp_logits"], gd["mtp_logits"]):
                d = float((a.float() - b.float()).abs().max().item())
                if d >= max_log:
                    max_log = d
                    worst_log_cmp = compare_tensors(a, b)
        else:
            out_f = res
        exact_tokens += int((out_f == st["expected_out_frame"]).sum().item())
        total_tokens += int(out_f.numel())

    # 1 warmup trajectory + 4 timed 26-frame trajectories (104 frames)
    kv_post: dict = {}
    prefill_fn(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        kv_post,
    )
    decode_fn(steps[0]["hidden_state"], steps[0]["pos_int"], steps[0]["input_frame"], steps[0]["expected_out_frame"][:, 0], kv_post)
    ar_steps = steps[1:]

    prefill_fn(
        prefill_args["hidden_states"],
        prefill_args["positions"],
        prefill_args["input_frames"],
        prefill_args["next_frames"],
        {},
    )
    decode_fn(ar_steps[0]["hidden_state"], ar_steps[0]["pos_int"], ar_steps[0]["input_frame"], ar_steps[0]["expected_out_frame"][:, 0], copy_kv(kv_post))
    kv_w = copy_kv(kv_post)
    for st in ar_steps:
        decode_fn(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    cpu0 = read_proc_stat_cpu()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    t0_all = time.perf_counter()

    raw_traj_ms = []
    traj_run_means = []
    mhz_samples = []
    for _ in range(4):
        kv_cur = copy_kv(kv_post)
        run_ms = []
        for st in ar_steps:
            t0 = time.perf_counter()
            decode_fn(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_cur)
            dt = (time.perf_counter() - t0) * 1000.0
            run_ms.append(dt)
            raw_traj_ms.append(dt)
        traj_run_means.append(float(np.mean(run_ms)))
        mhz_samples.append(float(np.mean(read_cpu_freqs_mhz())))

    t1_all = time.perf_counter()
    cpu1 = read_proc_stat_cpu()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt1 = read_proc_status_ctxt()

    tot_j = max(1, cpu1[0] - cpu0[0])
    host_cpu_busy = (cpu1[1] - cpu0[1]) * 100.0 / tot_j
    proc_cpu_util = (((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(1e-9, t1_all - t0_all)) * 100.0

    return {
        "variant": variant,
        "round_idx": round_idx,
        "prep_s": prep_s,
        "prefill_s": prefill_s,
        "pool_kib": (runner.pool.pool_bytes() / 1024.0) if (runner is not None and runner.pool is not None) else 0.0,
        "rss_mib": proc.memory_info().rss / (1024 ** 2),
        "minor_faults": int(ru1.ru_minflt - ru0.ru_minflt),
        "major_faults": int(ru1.ru_majflt - ru0.ru_majflt),
        "correctness": {
            "exact_tokens": exact_tokens,
            "total_tokens": total_tokens,
            "max_abs_shared_hs": max_sh,
            "max_abs_mtp_hs": max_mtp,
            "max_abs_mtp_logits": max_log,
            "worst_logit_cmp": worst_log_cmp,
            "bit_exact": (exact_tokens == total_tokens and max_sh == 0.0 and max_mtp == 0.0 and max_log == 0.0),
        },
        "trajectory_ms": stats_summary(raw_traj_ms),
        "traj_run_means_ms": traj_run_means,
        "system": {
            "host_cpu_busy_pct": host_cpu_busy,
            "proc_cpu_util_pct": proc_cpu_util,
            "other_host_cores": (host_cpu_busy / 100.0) * 8.0 - (proc_cpu_util / 100.0),
            "voluntary_csw": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_csw": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "mean_cpu_mhz": float(np.mean(mhz_samples)),
        },
        "raw_traj_ms": raw_traj_ms,
    }


# ---------------------------------------------------------------------------
# Stage 3: Full E2E Worker (Unpatched CandidateCEngine + Exp 9 DAC)
# ---------------------------------------------------------------------------
def wrap_e2e_engine_candidate_e(engine, variant: str):
    """Wrap an instantiated CandidateCEngine in memory without altering any saved file."""
    if variant == "E0_ref":
        return engine

    from src.inference import CODEBOOK_TOP_K, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, sample_top_k_top_p

    runner: CandidateETowerRunner | None = None

    def ensure_runner() -> CandidateETowerRunner:
        nonlocal runner
        if runner is None:
            runner = CandidateETowerRunner(
                variant,
                engine._get_dense_cpu,
                engine._tower_rope,
                int(engine.ad["n_head"]),
                int(engine.ad["n_local_heads"]),
                int(engine.ad["head_dim"]),
                float(engine.ad["norm_eps"]),
            )
        return runner

    @torch.no_grad()
    def custom_prefill_tower(hidden_states, positions, input_frames, next_frames, state):
        if hidden_states.shape[0] == 0:
            return
        h = hidden_states.cpu()
        pos = positions.cpu()
        nf = next_frames.cpu()
        sh_in = engine._shared_input(input_frames)
        label_is_sem = engine._is_semantic(nf[:, 0])
        # Materialize weights once into ram_dense cleanly on first pass via engine._get_dense_cpu
        _ = engine._get_dense_cpu("audio_decoder_mtp_shared.layers.0.transformer_layer.attention.wqkv.weight")
        # Trigger lazy load of remaining tower weights in deterministic order before building descriptors
        for i in range(int(engine.ad["shared_enrichment_layers"])):
            p = f"audio_decoder_mtp_shared.layers.{i}"
            for suffix in (
                "semantic_embedding.weight", "enorm.weight", "hnorm.weight", "eh_proj.weight",
                "transformer_layer.attention_norm.weight", "transformer_layer.attention.wqkv.weight",
                "transformer_layer.attention.q_norm.weight", "transformer_layer.attention.k_norm.weight",
                "transformer_layer.attention.wo.weight", "transformer_layer.ffn_norm.weight",
                "transformer_layer.feed_forward.w1.weight", "transformer_layer.feed_forward.w2.weight",
                "transformer_layer.feed_forward.w3.weight", "final_layernorm.weight",
            ):
                _ = engine._get_dense_cpu(f"{p}.{suffix}")
        for r_idx in range(engine.num_codebooks - 1):
            p = f"audio_decoder_mtp.layers.{r_idx}"
            for suffix in (
                "codebook_embedding.weight", "enorm.weight", "hnorm.weight", "eh_proj.weight",
                "transformer_layer.attention_norm.weight", "transformer_layer.attention.wqkv.weight",
                "transformer_layer.attention.q_norm.weight", "transformer_layer.attention.k_norm.weight",
                "transformer_layer.attention.wo.weight", "transformer_layer.ffn_norm.weight",
                "transformer_layer.feed_forward.w1.weight", "transformer_layer.feed_forward.w2.weight",
                "transformer_layer.feed_forward.w3.weight", "final_layernorm.weight",
            ):
                _ = engine._get_dense_cpu(f"{p}.{suffix}")
            _ = engine._get_dense_cpu(f"audio_decoder_mtp.heads.{r_idx}.weight")

        r_obj = ensure_runner()
        slot = 0
        for desc in r_obj.shared_descs:
            h = r_obj.run_layer(
                desc, h, nf[:, 1], label_is_sem, sh_in if desc.layer_idx == 0 else None, pos, state.tower_kv, out_ping_slot=slot
            )
            slot ^= 1
        for r_idx, desc in enumerate(r_obj.mtp_descs):
            h = r_obj.run_layer(desc, h, nf[:, 1 + r_idx], label_is_sem, None, pos, state.tower_kv, out_ping_slot=slot)
            slot ^= 1

    @torch.no_grad()
    def custom_decode_frame_profiled(hidden_state, position, input_frame, ras_window, state, temperature, top_k, top_p, pos_int=None):
        if pos_int is None:
            pos_val = int(position.item())
        else:
            pos_val = pos_int
        t0 = time.perf_counter()
        logits = F.linear(hidden_state, engine.lm_head_cand)
        first_draw = engine.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = engine.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = engine._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - engine.semantic_start_id).clamp(0, engine.codebook_size - 1)

        h = hidden_state.cpu()
        pos = torch.tensor([pos_val], dtype=torch.int64, device="cpu")
        cb0_d = cb0.cpu()
        main_d = main_tok.cpu()
        label_is_sem = engine._is_semantic(main_d)
        sh_in = engine._shared_input(input_frame)
        r_obj = ensure_runner()
        slot = 0
        for desc in r_obj.shared_descs:
            h = r_obj.run_layer(
                desc, h, cb0_d, label_is_sem, sh_in if desc.layer_idx == 0 else None, pos, state.tower_kv, out_ping_slot=slot
            )
            slot ^= 1
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        for r_idx, desc in enumerate(r_obj.mtp_descs):
            h = r_obj.run_layer(desc, h, codes[-1], label_is_sem, None, pos, state.tower_kv, out_ping_slot=slot)
            slot ^= 1
            cb_logits = r_obj.head_logits(r_idx, h)
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        res = torch.stack([main_d, *codes], dim=-1).to(engine.device)
        engine.audio_decoder_s += time.perf_counter() - t0
        return res

    engine.prefill_tower = custom_prefill_tower
    engine.decode_frame_profiled = custom_decode_frame_profiled
    return engine


def run_e2e_worker(variant: str, round_idx: int) -> dict:
    apply_candidate_a_runtime()

    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
    from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        diff_diskstats,
        diff_vmstat,
        read_diskstats,
        read_vmstat,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    t_init0 = time.perf_counter()
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    wrap_e2e_engine_candidate_e(engine, variant)
    init_s = time.perf_counter() - t_init0
    init_res_mib = engine.check_vram_guard(f"candE_{variant}_r{round_idx}_init")

    prompt_rows = engine.build_prompt_rows(HELLO_TEXT).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    t_pre0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t_pre0
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    ds_dec0 = read_diskstats()
    vm_dec0 = read_vmstat()
    mem_dec0 = read_meminfo()
    cpu0 = read_proc_stat_cpu()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    t_dec0 = time.perf_counter()

    generated = []
    frame_times_ms = []
    ad_times_ms = []
    mhz_samples = []
    pos = n_prompt

    for fidx in range(60):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        t_f0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        ad0 = engine.audio_decoder_s
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        ad_times_ms.append((engine.audio_decoder_s - ad0) * 1000.0)
        torch.cuda.synchronize(engine.device)
        frame_times_ms.append((time.perf_counter() - t_f0) * 1000.0)
        mhz_samples.append(float(np.mean(read_cpu_freqs_mhz())))
        engine.check_vram_guard(f"candE_{variant}_r{round_idx}_f{fidx}")
        monitor.check_safety(f"f{fidx}")
        pos += 1

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    cpu1 = read_proc_stat_cpu()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt1 = read_proc_status_ctxt()
    ds_dec = diff_diskstats(ds_dec0, read_diskstats())
    vm_dec = diff_vmstat(vm_dec0, read_vmstat())
    mem_dec1 = read_meminfo()

    nf = max(1, len(generated))
    end_rss_mib = proc.memory_info().rss / (1024 ** 2)
    tot_j = max(1, cpu1[0] - cpu0[0])
    host_cpu_busy = (cpu1[1] - cpu0[1]) * 100.0 / tot_j
    proc_cpu_util = (((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(1e-9, decode_s)) * 100.0

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    wav_path = EXP11_DIR / f"exp11_candE_{variant}_r{round_idx}.wav"
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    codec, _, _, _ = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    sf.write(str(wav_path), audio, int(codec.sample_rate))
    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    ref_wav = DATA_DIR / "step4b_160_hello.wav"
    ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_f, dict):
        ref_f = ref_f["frames"]
    nf_p = min(ref_f.shape[0], frames_t.shape[0])

    return {
        "variant": variant,
        "round_idx": round_idx,
        "init_s": init_s,
        "init_res_mib": init_res_mib,
        "prefill_s": prefill_s,
        "decode": {
            "frames": nf,
            "decode_wall_s": decode_s,
            "frame_ms": stats_summary(frame_times_ms),
            "audio_decoder_ms": stats_summary(ad_times_ms),
            "backbone_and_other_ms_per_frame": float(np.mean(frame_times_ms) - np.mean(ad_times_ms)),
            "nvme_mib_per_frame": ds_dec["read_mib"] / nf,
            "host_cpu_busy_pct": host_cpu_busy,
            "proc_cpu_util_pct": proc_cpu_util,
            "other_host_cores": (host_cpu_busy / 100.0) * 8.0 - (proc_cpu_util / 100.0),
            "voluntary_csw": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_csw": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "minor_faults": int(ru1.ru_minflt - ru0.ru_minflt),
            "major_faults": int(ru1.ru_majflt - ru0.ru_majflt),
            "vmstat": vm_dec,
            "mem_avail_before_mib": mem_dec0.get("MemAvailable", 0.0),
            "mem_avail_after_mib": mem_dec1.get("MemAvailable", 0.0),
            "end_rss_mib": end_rss_mib,
            "mean_cpu_mhz": float(np.mean(mhz_samples)),
        },
        "correctness": {
            "exact_tokens": int((frames_t[:nf_p] == ref_f[:nf_p]).sum().item()),
            "total_tokens": int(ref_f[:nf_p].numel()),
            "wav_sha256": sha256_file(wav_path),
            "ref_wav_sha256": sha256_file(ref_wav),
            "wav_sha256_match": sha256_file(wav_path) == sha256_file(ref_wav),
        },
        "total_wall_s": time.perf_counter() - t_init0,
        "raw_ad_ms": ad_times_ms,
        "raw_frame_ms": frame_times_ms,
    }


def run_suite() -> dict:
    py = sys.executable
    script = str(Path(__file__).resolve())
    run_dir = EXP11_DIR / "candE_runs"
    run_dir.mkdir(exist_ok=True)

    print("=== Candidate E Stage 1: Dependency, Allocation Profile & Isolated Ops Audit ===", flush=True)
    audit_path = run_dir / "audit.json"
    subprocess.run([py, script, "--mode", "audit", "--out", str(audit_path)], check=True)
    audit_data = json.loads(audit_path.read_text())

    print("=== Candidate E Stage 2: Mirrored Trajectory Suite (2 rounds x 6 variants = 12 subprocesses) ===", flush=True)
    schedule = [(v, 1) for v in VARIANTS] + [(v, 2) for v in reversed(VARIANTS)]
    runs = []
    for idx, (v, r) in enumerate(schedule, 1):
        out_p = run_dir / f"traj_{v}_r{r}.json"
        print(f"[{idx}/{len(schedule)}] Running trajectory worker {v} round {r}...", flush=True)
        subprocess.run([py, script, "--mode", "worker", "--variant", v, "--round", str(r), "--out", str(out_p)], check=True)
        d = json.loads(out_p.read_text())
        runs.append(d)
        c = d["correctness"]
        t = d["trajectory_ms"]
        print(
            f"   prefill={d['prefill_s']:.3f}s rss={d['rss_mib']:.0f}MiB pool={d['pool_kib']:.1f}KiB "
            f"traj_mean={t['mean']:.2f}ms med={t['median']:.2f} min={t['min']:.2f} "
            f"parity={c['exact_tokens']}/{c['total_tokens']} bit={c['bit_exact']}",
            flush=True,
        )

    pooled = {}
    for v in VARIANTS:
        vr = [r for r in runs if r["variant"] == v]
        all_t = [x for r in vr for x in r["raw_traj_ms"]]
        c_list = [r["correctness"] for r in vr]
        pooled[v] = {
            "traj_pooled_ms": stats_summary(all_t),
            "prefill_mean_s": float(np.mean([r["prefill_s"] for r in vr])),
            "prep_mean_s": float(np.mean([r["prep_s"] for r in vr])),
            "pool_kib": float(np.mean([r["pool_kib"] for r in vr])),
            "rss_mean_mib": float(np.mean([r["rss_mib"] for r in vr])),
            "other_cores_mean": float(np.mean([r["system"]["other_host_cores"] for r in vr])),
            "minor_faults_mean": float(np.mean([r["minor_faults"] for r in vr])),
            "bit_exact_all": all(c["bit_exact"] for c in c_list),
            "min_exact_tokens": min(c["exact_tokens"] for c in c_list),
            "max_abs_logit": max(c["max_abs_mtp_logits"] for c in c_list),
        }

    print("=== Candidate E Stage 3: Interleaved E2E Suite (3 rounds x E0_ref vs E4b_full_workspace_reuse) ===", flush=True)
    e2e_schedule = []
    for r in (1, 2, 3):
        if r % 2 == 1:
            e2e_schedule.extend([("E0_ref", r), ("E4b_full_workspace_reuse", r)])
        else:
            e2e_schedule.extend([("E4b_full_workspace_reuse", r), ("E0_ref", r)])

    e2e_runs = []
    for idx, (v, r) in enumerate(e2e_schedule, 1):
        out_p = run_dir / f"e2e_{v}_r{r}.json"
        print(f"[E2E {idx}/{len(e2e_schedule)}] Running {v} round {r}...", flush=True)
        subprocess.run([py, script, "--mode", "e2e-worker", "--variant", v, "--round", str(r), "--out", str(out_p)], check=True)
        d = json.loads(out_p.read_text())
        e2e_runs.append(d)
        dc = d["decode"]
        cr = d["correctness"]
        print(
            f"   prefill={d['prefill_s']:.2f}s ad_mean={dc['audio_decoder_ms']['mean']:.2f}ms "
            f"ad_med={dc['audio_decoder_ms']['median']:.2f} dec_mean={dc['frame_ms']['mean']:.2f}ms "
            f"rss={dc['end_rss_mib']:.1f}MiB parity={cr['exact_tokens']}/{cr['total_tokens']} wav_ok={cr['wav_sha256_match']}",
            flush=True,
        )

    e2e_pooled = {}
    for v in ("E0_ref", "E4b_full_workspace_reuse"):
        vr = [r for r in e2e_runs if r["variant"] == v]
        all_ad = [x for r in vr for x in r["raw_ad_ms"]]
        all_fr = [x for r in vr for x in r["raw_frame_ms"]]
        e2e_pooled[v] = {
            "ad_pooled_ms": stats_summary(all_ad),
            "ad_run_means_ms": [r["decode"]["audio_decoder_ms"]["mean"] for r in vr],
            "frame_pooled_ms": stats_summary(all_fr),
            "prefill_s_mean": float(np.mean([r["prefill_s"] for r in vr])),
            "end_rss_mean_mib": float(np.mean([r["decode"]["end_rss_mib"] for r in vr])),
            "nvme_mib_per_frame_mean": float(np.mean([r["decode"]["nvme_mib_per_frame"] for r in vr])),
            "all_319_exact": all(r["correctness"]["exact_tokens"] == 319 for r in vr),
            "all_wav_match": all(r["correctness"]["wav_sha256_match"] for r in vr),
        }

    out_summary = {
        "audit": audit_data,
        "trajectory_runs": runs,
        "trajectory_pooled": pooled,
        "e2e_runs": e2e_runs,
        "e2e_pooled": e2e_pooled,
    }
    out_file = EXP11_DIR / "exp11_cand_e_investigation.json"
    out_file.write_text(json.dumps(out_summary, indent=2))
    print(f"Wrote {out_file}", flush=True)
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["audit", "worker", "e2e-worker", "suite"], required=True)
    parser.add_argument("--variant", default="E0_ref", choices=VARIANTS)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "audit":
        data = run_audit()
    elif args.mode == "worker":
        data = run_worker(args.variant, args.round)
    elif args.mode == "e2e-worker":
        data = run_e2e_worker(args.variant, args.round)
    else:
        data = run_suite()

    if args.out is not None and args.mode != "suite":
        args.out.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
