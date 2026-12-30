"""Experiment 11 — Candidate C1: Isolated CPU AudioDecoder RMSNorm Optimization (C1-a / C1-b).

Isolated inside `experiments/optimization/audio_decoder_locality/experiment11/`.
Preserves BF16 weights & FP32 normalization semantics bit-exactly (`0.0` abs diff),
uses the accepted Candidate A runtime (`num_threads=4`, `interop=1`, `{0,1,2,3}`,
default `libgomp`), and leaves C2/C3/C4 and all accepted engines unchanged.

Variants evaluated independently against unmodified reference control:
  - `c1a` (`prew_fp32_inplace`): Cache `wf32 = (1.0 + w.float()).contiguous()`, single
    `xf = x.float()`, `inv = xf.pow(2).mean(-1, keepdim=True); inv.add_(eps).rsqrt_();
    xf.mul_(inv).mul_(wf32); return xf.to(x.dtype)`.
  - `c1b` (`f_rmsnorm_fp32_in`): Cache `wf32 = (1.0 + w.float()).contiguous()`, single
    `return F.rms_norm(x.float(), (x.shape[-1],), wf32, eps).to(x.dtype)`.
"""

from __future__ import annotations

import argparse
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
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
HELLO_TEXT = "Hello world!"

# Accepted Candidate A execution runtime
CAND_A_THREADS = 4
CAND_A_INTEROP = 1
CAND_A_CPUS = [0, 1, 2, 3]


def apply_candidate_a_runtime() -> None:
    torch.set_num_interop_threads(CAND_A_INTEROP)
    torch.set_num_threads(CAND_A_THREADS)
    os.sched_setaffinity(0, set(CAND_A_CPUS))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
            tot = sum(vals)
            return tot, tot - idle
    return 1, 0


def read_proc_status_ctxt() -> dict[str, int]:
    vol, nonvol = 0, 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split(":")[1].strip())
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split(":")[1].strip())
    return {"voluntary": vol, "nonvoluntary": nonvol}


def stats_summary(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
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


def rmsnorm_c1a(x: torch.Tensor, wf32: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = xf.pow(2).mean(-1, keepdim=True)
    inv.add_(eps).rsqrt_()
    xf.mul_(inv).mul_(wf32)
    return xf.to(x.dtype)


def rmsnorm_c1b(x: torch.Tensor, wf32: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), wf32, eps).to(x.dtype)


# ---------------------------------------------------------------------------
# Standalone AudioDecoder with Isolated C1 Support
# ---------------------------------------------------------------------------
def build_standalone_c1_executor(variant: str):
    from src.inference import apply_partial_rope_interleaved, rms_norm_zero_centered, sample_top_k_top_p
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )

    class Exp11StandaloneC1(StandaloneAudioDecoderRef):
        def __init__(self, model_dir: Path, norm_variant: str) -> None:
            super().__init__(model_dir)
            self.norm_variant = norm_variant
            self.wf32_cache: dict[str, torch.Tensor] = {}
            self.wf32_bytes = 0
            if norm_variant in ("c1a", "c1b"):
                for k, t in self.ram_dense.items():
                    if "norm" in k:
                        wf = (1.0 + t.float()).contiguous()
                        self.wf32_cache[k] = wf
                        self.wf32_bytes += int(wf.numel() * wf.element_size())

        def _norm(self, x: torch.Tensor, key: str, eps: float) -> torch.Tensor:
            if self.norm_variant == "c1a":
                return rmsnorm_c1a(x, self.wf32_cache[key], eps)
            if self.norm_variant == "c1b":
                return rmsnorm_c1b(x, self.wf32_cache[key], eps)
            return rms_norm_zero_centered(x, self._get_dense_cpu(key), eps)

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
            tower_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> torch.Tensor:
            if self.norm_variant == "ref":
                return super()._run_tower_layer(
                    layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv
                )
            eps = self.eps
            seq_len = hidden_states.shape[0]
            tok_emb_w = self._get_dense_cpu(f"{prefix}.{emb_key}")
            emb = torch.where(
                label_is_semantic.unsqueeze(-1),
                F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
                0.0,
            )
            if shared_input is not None:
                emb = emb + shared_input.to(emb.dtype)
            mixed = F.linear(
                torch.cat(
                    [
                        self._norm(emb, f"{prefix}.enorm.weight", eps),
                        self._norm(hidden_states, f"{prefix}.hnorm.weight", eps),
                    ],
                    dim=-1,
                ),
                self._get_dense_cpu(f"{prefix}.eh_proj.weight"),
            )
            normed_in = self._norm(mixed, f"{prefix}.transformer_layer.attention_norm.weight", eps)
            n_head, n_kv, hd = self.n_head, self.n_kv, self.head_dim
            q_w_dim, kv_w_dim = n_head * hd, n_kv * hd
            q, gate, k, v = F.linear(normed_in, self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
                [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
            )
            q = self._norm(q.view(seq_len, n_head, hd), f"{prefix}.transformer_layer.attention.q_norm.weight", eps)
            k = self._norm(k.view(seq_len, n_kv, hd), f"{prefix}.transformer_layer.attention.k_norm.weight", eps)
            v = v.view(seq_len, n_kv, hd)
            cos, sin = self._tower_rope(positions)
            q, k = apply_partial_rope_interleaved(q, k, cos, sin)

            q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if layer_idx in tower_kv:
                pk, pv = tower_kv[layer_idx]
                k_b = torch.cat([pk, k_b], dim=2)
                v_b = torch.cat([pv, v_b], dim=2)
            tower_kv[layer_idx] = (k_b, v_b)

            k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
            v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
            attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
            attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
            attn_out = F.linear(attended * torch.sigmoid(gate), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))

            res1 = mixed + attn_out
            ffn_in = self._norm(res1, f"{prefix}.transformer_layer.ffn_norm.weight", eps)
            w1 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
            w2 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
            w3 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
            res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
            return self._norm(res2, f"{prefix}.final_layernorm.weight", eps)

    return Exp11StandaloneC1(MODEL_DIR, variant)


# ---------------------------------------------------------------------------
# E2E Isolated C1 Subclass over Unchanged CandidateCEngine
# ---------------------------------------------------------------------------
def build_e2e_c1_engine(variant: str):
    from src.inference import Drama3State, apply_partial_rope_interleaved, rms_norm_zero_centered
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine

    if variant == "ref":
        return CandidateCEngine(MODEL_DIR, audit_events=False)

    class Exp11C1CandidateCEngine(CandidateCEngine):
        """Isolated Candidate C1 Engine: applies C1a/C1b ONLY inside CPU AudioDecoder."""

        def __init__(self, model_dir: Path, norm_variant: str) -> None:
            super().__init__(model_dir=model_dir, audit_events=False)
            self.norm_variant = norm_variant
            self.ad_norm_wf32: dict[str, torch.Tensor] = {}
            self.ad_norm_s = 0.0
            # Preload only the 91 tiny AudioDecoder RMSNorm weights once at init (zero per-call 1.0+w recompute)
            ad_norm_keys = sorted(
                k for k in self.reader.tensor_locs if k.startswith("audio_decoder") and "norm" in k
            )
            for k in ad_norm_keys:
                self.ad_norm_wf32[k] = (1.0 + self._get_dense_cpu(k).float()).contiguous()

        def reset_exp6_stats(self) -> None:
            super().reset_exp6_stats()
            self.ad_norm_s = 0.0

        def _c1_rmsnorm(self, x: torch.Tensor, key: str, eps: float) -> torch.Tensor:
            t0 = time.perf_counter()
            wf32 = self.ad_norm_wf32[key]
            if self.norm_variant == "c1a":
                out = rmsnorm_c1a(x, wf32, eps)
            else:
                out = rmsnorm_c1b(x, wf32, eps)
            self.ad_norm_s += time.perf_counter() - t0
            return out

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

            tok_emb_w = self._get_dense_cpu(f"{prefix}.{emb_key}")
            emb = torch.where(
                label_is_semantic.unsqueeze(-1),
                F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
                0.0,
            )
            if shared_input is not None:
                emb = emb + shared_input.to(emb.dtype)
            mixed = F.linear(
                torch.cat(
                    [
                        self._c1_rmsnorm(emb, f"{prefix}.enorm.weight", eps),
                        self._c1_rmsnorm(hidden_states, f"{prefix}.hnorm.weight", eps),
                    ],
                    dim=-1,
                ),
                self._get_dense_cpu(f"{prefix}.eh_proj.weight"),
            )
            normed_in = self._c1_rmsnorm(mixed, f"{prefix}.transformer_layer.attention_norm.weight", eps)
            q, gate, k, v = F.linear(
                normed_in, self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")
            ).split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)
            q = self._c1_rmsnorm(q.view(seq_len, n_head, hd), f"{prefix}.transformer_layer.attention.q_norm.weight", eps)
            k = self._c1_rmsnorm(k.view(seq_len, n_kv, hd), f"{prefix}.transformer_layer.attention.k_norm.weight", eps)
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
            attn_out = F.linear(
                attended * torch.sigmoid(gate),
                self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"),
            )

            res1 = mixed + attn_out
            ffn_in = self._c1_rmsnorm(res1, f"{prefix}.transformer_layer.ffn_norm.weight", eps)
            w1 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
            w2 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
            w3 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
            res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
            return self._c1_rmsnorm(res2, f"{prefix}.final_layernorm.weight", eps)

    return Exp11C1CandidateCEngine(MODEL_DIR, variant)


# ---------------------------------------------------------------------------
# Stage Workers
# ---------------------------------------------------------------------------
def run_micro_worker(variant: str, round_idx: int) -> dict:
    apply_candidate_a_runtime()
    proc = psutil.Process()
    dec = build_standalone_c1_executor(variant)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    # Non-contiguous prefill slice check (q_norm / k_norm style stride=[9216, 256, 1])
    from src.inference import rms_norm_zero_centered
    noncontig_base = torch.randn(23, 9216, dtype=torch.bfloat16)
    noncontig_q = noncontig_base.split([4096, 4096, 512, 512], dim=-1)[0].view(23, 16, 256)
    q_stride_before = list(noncontig_q.stride())
    q_copy_before = noncontig_q.clone()
    w_q0 = dec.ram_dense["audio_decoder_mtp_shared.layers.0.transformer_layer.attention.q_norm.weight"]
    y_nc_ref = rms_norm_zero_centered(noncontig_q, w_q0, dec.eps)
    y_nc_var = dec._norm(noncontig_q, "audio_decoder_mtp_shared.layers.0.transformer_layer.attention.q_norm.weight", dec.eps)
    noncontig_q_max_diff = float((y_nc_ref.float() - y_nc_var.float()).abs().max().item())
    noncontig_input_unmutated = bool(torch.equal(noncontig_q, q_copy_before))

    # Full 27-step standalone parity check vs golden
    kv0: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv0,
    )
    exact_tokens = 0
    total_tokens = 0
    max_sh, max_mtp, max_log = 0.0, 0.0, 0.0
    golden_map = {g["step"]: g for g in golden["golden_steps"]}
    for k, st in enumerate(steps):
        mt = st["expected_out_frame"][:, 0]
        rec_g = k in golden_map
        res = dec.decode_cpu_tower(
            st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv0,
            temperature=0.0, top_k=1, top_p=1.0, record_golden=rec_g,
        )
        if rec_g:
            out_f, gc_d = res
            gr = golden_map[k]
            for a, b in zip(gc_d["shared_hs"], gr["shared_hs"]):
                max_sh = max(max_sh, float((a.float() - b.float()).abs().max().item()))
            for a, b in zip(gc_d["mtp_hs"], gr["mtp_hs"]):
                max_mtp = max(max_mtp, float((a.float() - b.float()).abs().max().item()))
            for a, b in zip(gc_d["mtp_logits"], gr["mtp_logits"]):
                max_log = max(max_log, float((a.float() - b.float()).abs().max().item()))
        else:
            out_f = res
        exact_tokens += int((out_f == st["expected_out_frame"]).sum().item())
        total_tokens += int(out_f.numel())

    def copy_kv(src: dict) -> dict:
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    kv_post_prefill: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv_post_prefill,
    )
    dec.decode_cpu_tower(
        steps[0]["hidden_state"], steps[0]["pos_int"], steps[0]["input_frame"],
        steps[0]["expected_out_frame"][:, 0], kv_post_prefill,
    )
    ar_steps = steps[1:]

    # Warmup 1 trajectory
    kv_w = copy_kv(kv_post_prefill)
    for st in ar_steps:
        dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    # Timed trajectories (4 trajectories = 104 frames)
    raw_traj_ms: list[float] = []
    traj_run_means: list[float] = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    cpu0 = read_proc_stat_cpu()
    t0_all = time.perf_counter()
    for _ in range(4):
        kv_r = copy_kv(kv_post_prefill)
        rms = []
        for st in ar_steps:
            mt = st["expected_out_frame"][:, 0]
            t0 = time.perf_counter()
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv_r)
            dt = (time.perf_counter() - t0) * 1000.0
            raw_traj_ms.append(dt)
            rms.append(dt)
        traj_run_means.append(float(np.mean(rms)))
    t1_all = time.perf_counter()
    cpu1 = read_proc_stat_cpu()
    ctxt1 = read_proc_status_ctxt()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    # Timed S=16 steady-state (20 frames)
    st_c = ar_steps[0]
    mt_c = st_c["expected_out_frame"][:, 0]
    kv_frozen = {
        lid: (torch.randn(1, 2, 16, 256, dtype=torch.bfloat16), torch.randn(1, 2, 16, 256, dtype=torch.bfloat16))
        for lid in range(13)
    }
    for _ in range(2):
        dec.decode_cpu_tower(st_c["hidden_state"], st_c["pos_int"], st_c["input_frame"], mt_c, copy_kv(kv_frozen))
    raw_s16_ms: list[float] = []
    for _ in range(20):
        kv_t = copy_kv(kv_frozen)
        t0 = time.perf_counter()
        dec.decode_cpu_tower(st_c["hidden_state"], st_c["pos_int"], st_c["input_frame"], mt_c, kv_t)
        raw_s16_ms.append((time.perf_counter() - t0) * 1000.0)

    # Instrumented RMSNorm time inside full AudioDecoder frame (2 trajectories = 52 frames)
    orig_norm = dec._norm
    norm_acc = [0.0]
    def timed_norm(x, key, eps):
        tn0 = time.perf_counter()
        out = orig_norm(x, key, eps)
        norm_acc[0] += time.perf_counter() - tn0
        return out
    dec._norm = timed_norm
    if variant == "ref":
        # Override _run_tower_layer to call self._norm only during this instrumented pass
        from src.inference import apply_partial_rope_interleaved
        def ref_layer_inst(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv):
            eps = dec.eps
            S = hidden_states.shape[0]
            tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
            emb = torch.where(label_is_semantic.unsqueeze(-1), F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w), 0.0)
            if shared_input is not None:
                emb = emb + shared_input.to(emb.dtype)
            mixed = F.linear(torch.cat([dec._norm(emb, f"{prefix}.enorm.weight", eps), dec._norm(hidden_states, f"{prefix}.hnorm.weight", eps)], dim=-1), dec._get_dense_cpu(f"{prefix}.eh_proj.weight"))
            normed_in = dec._norm(mixed, f"{prefix}.transformer_layer.attention_norm.weight", eps)
            n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
            q, gate, k, v = F.linear(normed_in, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split([n_head * hd, n_head * hd, n_kv * hd, n_kv * hd], dim=-1)
            q = dec._norm(q.view(S, n_head, hd), f"{prefix}.transformer_layer.attention.q_norm.weight", eps)
            k = dec._norm(k.view(S, n_kv, hd), f"{prefix}.transformer_layer.attention.k_norm.weight", eps)
            v = v.view(S, n_kv, hd)
            cos, sin = dec._tower_rope(positions)
            q, k = apply_partial_rope_interleaved(q, k, cos, sin)
            q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if layer_idx in tower_kv:
                pk, pv = tower_kv[layer_idx]
                k_b = torch.cat([pk, k_b], dim=2)
                v_b = torch.cat([pv, v_b], dim=2)
            tower_kv[layer_idx] = (k_b, v_b)
            attended = F.scaled_dot_product_attention(q_b, k_b.repeat_interleave(n_head // n_kv, dim=1), v_b.repeat_interleave(n_head // n_kv, dim=1), is_causal=(S > 1))
            attended = attended.squeeze(0).transpose(0, 1).reshape(S, n_head * hd)
            attn_out = F.linear(attended * torch.sigmoid(gate), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
            res1 = mixed + attn_out
            ffn_in = dec._norm(res1, f"{prefix}.transformer_layer.ffn_norm.weight", eps)
            w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
            w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
            w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
            res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
            return dec._norm(res2, f"{prefix}.final_layernorm.weight", eps)
        dec._run_tower_layer = ref_layer_inst
    inst_norm_frame_ms = []
    for _ in range(2):
        kv_i = copy_kv(kv_post_prefill)
        for st in ar_steps:
            norm_acc[0] = 0.0
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_i)
            inst_norm_frame_ms.append(norm_acc[0] * 1000.0)
    dec._norm = orig_norm

    # torch.profiler for CPU allocations & ATen op breakdown (5 steady S=16 frames)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        for _ in range(5):
            dec.decode_cpu_tower(st_c["hidden_state"], st_c["pos_int"], st_c["input_frame"], mt_c, copy_kv(kv_frozen))
    kavgs = prof.key_averages()
    total_alloc_mib_f = sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (5.0 * 1024.0 ** 2)
    total_aten_calls_f = sum(e.count for e in kavgs) / 5.0
    self_cpu_ms_f = sum(e.self_cpu_time_total for e in kavgs) / 5000.0

    rss_mib = proc.memory_info().rss / (1024 ** 2)
    tot_j = max(1, cpu1[0] - cpu0[0])
    host_cpu_busy = (cpu1[1] - cpu0[1]) * 100.0 / tot_j
    proc_cpu_util = (((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(1e-9, t1_all - t0_all)) * 100.0

    return {
        "variant": variant,
        "round_idx": round_idx,
        "runtime": {
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "affinity": sorted(os.sched_getaffinity(0)),
            "wf32_cache_mib": dec.wf32_bytes / (1024 ** 2),
        },
        "correctness": {
            "exact_tokens": exact_tokens,
            "total_tokens": total_tokens,
            "max_abs_shared_hs": max_sh,
            "max_abs_mtp_hs": max_mtp,
            "max_abs_mtp_logits": max_log,
            "noncontig_prefill_q_stride": q_stride_before,
            "noncontig_prefill_q_max_abs_diff": noncontig_q_max_diff,
            "noncontig_input_unmutated": noncontig_input_unmutated,
            "bit_exact": (
                exact_tokens == total_tokens
                and max_sh == 0.0
                and max_mtp == 0.0
                and max_log == 0.0
                and noncontig_q_max_diff == 0.0
                and noncontig_input_unmutated
            ),
        },
        "trajectory_ms": stats_summary(raw_traj_ms),
        "traj_run_means_ms": traj_run_means,
        "s16_ms": stats_summary(raw_s16_ms),
        "rmsnorm_in_frame_ms": stats_summary(inst_norm_frame_ms),
        "profiler": {
            "self_cpu_ms_per_frame": self_cpu_ms_f,
            "temp_cpu_alloc_mib_per_frame": total_alloc_mib_f,
            "aten_calls_per_frame": total_aten_calls_f,
        },
        "system": {
            "rss_mib": rss_mib,
            "host_cpu_busy_pct": host_cpu_busy,
            "proc_cpu_util_pct": proc_cpu_util,
            "other_host_cores": (host_cpu_busy / 100.0) * 8.0 - (proc_cpu_util / 100.0),
            "voluntary_csw": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_csw": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "mean_cpu_mhz_end": float(np.mean(read_cpu_freqs_mhz())),
        },
        "raw_traj_ms": raw_traj_ms,
        "raw_s16_ms": raw_s16_ms,
    }


def run_e2e_worker(variant: str, round_idx: int) -> dict:
    apply_candidate_a_runtime()

    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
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
    engine = build_e2e_c1_engine(variant)
    init_s = time.perf_counter() - t_init0
    init_res_mib = engine.check_vram_guard(f"c1_{variant}_r{round_idx}_init")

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
    main_cpu0 = time.thread_time_ns()
    t_dec0 = time.perf_counter()

    generated = []
    frame_times_ms = []
    ad_times_ms = []
    rmsnorm_times_ms = []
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
        rn0 = getattr(engine, "ad_norm_s", 0.0)
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        ad_times_ms.append((engine.audio_decoder_s - ad0) * 1000.0)
        rmsnorm_times_ms.append((getattr(engine, "ad_norm_s", 0.0) - rn0) * 1000.0)
        torch.cuda.synchronize(engine.device)
        frame_times_ms.append((time.perf_counter() - t_f0) * 1000.0)
        mhz_samples.append(float(np.mean(read_cpu_freqs_mhz())))
        engine.check_vram_guard(f"c1_{variant}_r{round_idx}_f{fidx}")
        monitor.check_safety(f"f{fidx}")
        pos += 1

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    main_cpu_ms = (time.thread_time_ns() - main_cpu0) / 1e6
    cpu1 = read_proc_stat_cpu()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt1 = read_proc_status_ctxt()
    ds_dec = diff_diskstats(ds_dec0, read_diskstats())
    vm_dec = diff_vmstat(vm_dec0, read_vmstat())
    mem_dec1 = read_meminfo()

    nf = max(1, len(generated))
    end_rss_mib = proc.memory_info().rss / (1024 ** 2)
    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_res_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)
    tot_j = max(1, cpu1[0] - cpu0[0])
    host_cpu_busy = (cpu1[1] - cpu0[1]) * 100.0 / tot_j
    proc_cpu_util = (((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(1e-9, decode_s)) * 100.0

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    wav_path = EXP11_DIR / f"exp11_candC1_{variant}_r{round_idx}.wav"
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    codec, _, _, dac_timings = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    t_v0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_infer_s = time.perf_counter() - t_v0
    sf.write(str(wav_path), audio, int(codec.sample_rate))
    sr = int(codec.sample_rate)
    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    ref_wav = DATA_DIR / "step4b_160_hello.wav"
    ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_f, dict):
        ref_f = ref_f["frames"]
    nf_p = min(ref_f.shape[0], frames_t.shape[0])
    total_wall_s = time.perf_counter() - t_init0

    frame_q = stats_summary(frame_times_ms)
    ad_q = stats_summary(ad_times_ms)
    rn_q = stats_summary(rmsnorm_times_ms)

    return {
        "variant": variant,
        "round_idx": round_idx,
        "runtime": {
            "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "affinity": sorted(os.sched_getaffinity(0)),
        },
        "init_s": init_s,
        "init_res_mib": init_res_mib,
        "prefill_s": prefill_s,
        "decode": {
            "frames": nf,
            "decode_wall_s": decode_s,
            "frame_ms": frame_q,
            "audio_decoder_ms": ad_q,
            "rmsnorm_ms": rn_q if variant != "ref" else None,
            "backbone_and_other_ms_per_frame": frame_q["mean"] - ad_q["mean"],
            "cache_hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
            "h2d_mib_per_frame": (engine.bytes_h2d / (1024 ** 2)) / nf,
            "nvme_mib_per_frame": ds_dec["read_mib"] / nf,
            "main_thread_cpu_ms_per_frame": main_cpu_ms / nf,
            "host_cpu_busy_pct": host_cpu_busy,
            "proc_cpu_util_pct": proc_cpu_util,
            "voluntary_csw": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_csw": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "minor_faults": int(ru1.ru_minflt - ru0.ru_minflt),
            "major_faults": int(ru1.ru_majflt - ru0.ru_majflt),
            "vmstat": vm_dec,
            "mem_before": mem_dec0,
            "mem_after": mem_dec1,
            "end_rss_mib": end_rss_mib,
            "mean_cpu_mhz": float(np.mean(mhz_samples)),
            "raw_frame_times_ms": frame_times_ms,
            "raw_ad_times_ms": ad_times_ms,
            "raw_rmsnorm_times_ms": rmsnorm_times_ms if variant != "ref" else [],
        },
        "dac_load_s": dac_timings["total_codec_load_s"],
        "dac_vocode_s": dac_infer_s,
        "total_runtime_s": total_wall_s,
        "peak_ar_alloc_mib": peak_ar_alloc_mib,
        "peak_ar_res_mib": peak_ar_res_mib,
        "parity": {
            "frames_compared": int(nf_p),
            "exact_col0_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        },
        "audio_validation": {
            "sample_rate": sr,
            "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
            "waveform_peak_abs": float(np.max(np.abs(audio))),
            "waveform_has_nan_or_inf": bool(not np.all(np.isfinite(audio))),
            "wav_sha256": sha256_file(wav_path),
            "step4b_wav_sha256": sha256_file(ref_wav),
            "wav_file_exact_vs_step4b": sha256_file(wav_path) == sha256_file(ref_wav),
        },
        "memory_summary": monitor.summary(),
    }


def spawn_worker(mode: str, variant: str, round_idx: int, out_json: Path) -> dict:
    env = os.environ.copy()
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES",
        "GOMP_SPINCOUNT", "GOMP_CPU_AFFINITY",
    ]:
        env.pop(k, None)
    # Candidate A default libgomp with 4 threads
    env["OMP_NUM_THREADS"] = str(CAND_A_THREADS)
    env["MKL_NUM_THREADS"] = str(CAND_A_THREADS)
    cmd = [
        sys.executable, __file__,
        "--mode", mode,
        "--variant", variant,
        "--round-idx", str(round_idx),
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, env=env, check=True)
    return json.loads(out_json.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["micro-worker", "e2e-worker", "micro-suite", "e2e-suite"], required=True)
    p.add_argument("--variant", choices=["ref", "c1a", "c1b"], default="ref")
    p.add_argument("--round-idx", type=int, default=1)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    EXP11_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = EXP11_DIR / "candC1_runs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "micro-worker":
        res = run_micro_worker(args.variant, args.round_idx)
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "e2e-worker":
        res = run_e2e_worker(args.variant, args.round_idx)
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    # 3x3 Latin square balances linear drift and cache/thermal order bias across all 3 slots
    latin_schedule = [
        (1, "ref"), (1, "c1a"), (1, "c1b"),
        (2, "c1a"), (2, "c1b"), (2, "ref"),
        (3, "c1b"), (3, "ref"), (3, "c1a"),
    ]

    if args.mode == "micro-suite":
        print("=== C1 Standalone 3x3 Latin Square Microbenchmark (9 subprocesses) ===", flush=True)
        runs = []
        by_var: dict[str, list[dict]] = {"ref": [], "c1a": [], "c1b": []}
        for idx, (r_i, var) in enumerate(latin_schedule):
            res = spawn_worker("micro-worker", var, r_i, tmp_dir / f"micro_{var}_r{r_i}.json")
            runs.append(res)
            by_var[var].append(res)
            t = res["trajectory_ms"]
            rn = res["rmsnorm_in_frame_ms"]
            pf = res["profiler"]
            print(
                f"  [{idx+1}/9] {var:3s} r{r_i}: traj mean={t['mean']:6.2f} med={t['median']:6.2f} p95={t['p95']:6.2f} "
                f"std={t['std']:5.2f} | rmsnorm={rn['mean']:4.2f}ms | alloc={pf['temp_cpu_alloc_mib_per_frame']:5.2f}MiB | "
                f"other={res['system']['other_host_cores']:4.2f}c | exact={res['correctness']['bit_exact']}",
                flush=True,
            )
            if idx + 1 < len(latin_schedule):
                time.sleep(1.5)

        pooled = {}
        for var in ("ref", "c1a", "c1b"):
            rs = by_var[var]
            raw_t = [x for r in rs for x in r["raw_traj_ms"]]
            raw_s16 = [x for r in rs for x in r["raw_s16_ms"]]
            pooled[var] = {
                "runs": len(rs),
                "all_bit_exact": all(r["correctness"]["bit_exact"] for r in rs),
                "pooled_traj_ms": stats_summary(raw_t),
                "pooled_s16_ms": stats_summary(raw_s16),
                "rmsnorm_ms_mean": float(np.mean([r["rmsnorm_in_frame_ms"]["mean"] for r in rs])),
                "rmsnorm_ms_median": float(np.mean([r["rmsnorm_in_frame_ms"]["median"] for r in rs])),
                "temp_alloc_mib_per_frame": float(np.mean([r["profiler"]["temp_cpu_alloc_mib_per_frame"] for r in rs])),
                "aten_calls_per_frame": float(np.mean([r["profiler"]["aten_calls_per_frame"] for r in rs])),
                "rss_mib_mean": float(np.mean([r["system"]["rss_mib"] for r in rs])),
                "host_cpu_busy_pct_mean": float(np.mean([r["system"]["host_cpu_busy_pct"] for r in rs])),
                "other_host_cores_mean": float(np.mean([r["system"]["other_host_cores"] for r in rs])),
            }
        out_p = EXP11_DIR / "exp11_cand_c1_micro.json"
        out_p.write_text(json.dumps({
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "pooled": pooled,
            "runs": runs,
        }, indent=2))
        print(f"\nSaved -> {out_p}", flush=True)
        return

    if args.mode == "e2e-suite":
        print("=== C1 E2E 3x3 Latin Square Suite (9 subprocesses, Candidate C + Exp9 DAC) ===", flush=True)
        runs = []
        by_var: dict[str, list[dict]] = {"ref": [], "c1a": [], "c1b": []}
        for idx, (r_i, var) in enumerate(latin_schedule):
            res = spawn_worker("e2e-worker", var, r_i, tmp_dir / f"e2e_{var}_r{r_i}.json")
            runs.append(res)
            by_var[var].append(res)
            d = res["decode"]
            print(
                f"  [{idx+1}/9] {var:3s} r{r_i}: frame mean={d['frame_ms']['mean']:6.2f} (med={d['frame_ms']['median']:6.2f}), "
                f"AD mean={d['audio_decoder_ms']['mean']:5.2f} (med={d['audio_decoder_ms']['median']:5.2f} p95={d['audio_decoder_ms']['p95']:5.2f}), "
                f"host_busy={d['host_cpu_busy_pct']:4.1f}%, parity={res['parity']['exact_all_codebook_matches']}/{res['parity']['total_codebook_entries']}, "
                f"wav_exact={res['audio_validation']['wav_file_exact_vs_step4b']}, tot={res['total_runtime_s']:.2f}s",
                flush=True,
            )
            if idx + 1 < len(latin_schedule):
                time.sleep(1.5)

        pooled = {}
        for var in ("ref", "c1a", "c1b"):
            rs = by_var[var]
            raw_f = [x for r in rs for x in r["decode"]["raw_frame_times_ms"]]
            raw_ad = [x for r in rs for x in r["decode"]["raw_ad_times_ms"]]
            pooled[var] = {
                "runs": len(rs),
                "all_319_parity": all(
                    r["parity"]["exact_all_codebook_matches"] == 319 and r["parity"]["total_codebook_entries"] == 319
                    for r in rs
                ),
                "all_wav_sha256_exact": all(r["audio_validation"]["wav_file_exact_vs_step4b"] for r in rs),
                "per_run_frame_mean_ms": stats_summary([r["decode"]["frame_ms"]["mean"] for r in rs]),
                "per_run_ad_mean_ms": stats_summary([r["decode"]["audio_decoder_ms"]["mean"] for r in rs]),
                "pooled_all_frames_ms": stats_summary(raw_f),
                "pooled_all_ad_ms": stats_summary(raw_ad),
                "per_run_total_s": stats_summary([r["total_runtime_s"] for r in rs]),
                "rss_mib_mean": float(np.mean([r["decode"]["end_rss_mib"] for r in rs])),
                "host_cpu_busy_pct_mean": float(np.mean([r["decode"]["host_cpu_busy_pct"] for r in rs])),
                "nvme_mib_per_frame_mean": float(np.mean([r["decode"]["nvme_mib_per_frame"] for r in rs])),
            }
        out_p = EXP11_DIR / "exp11_cand_c1_e2e.json"
        out_p.write_text(json.dumps({
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "pooled": pooled,
            "runs": runs,
        }, indent=2))
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
