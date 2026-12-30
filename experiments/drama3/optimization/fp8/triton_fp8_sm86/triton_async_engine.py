"""Experiment 3: Sync-Free Expert Dispatch & Ampere (`sm_86`) Triton FP8 Kernels.

Builds directly on the winning Experiment 2 configuration (`Step 2B-w2 / Step 2D`:
`vram_dense_mb=2740`, CPU AudioDecoder, `os.preadv` into bounded pinned pool,
`io_workers=2`, `prefetch_k=0`, `copy_stream`/`default_stream` ping-pong).

Preserves untouched `src/inference.py` and Experiment 1 & 2 files.
Tests one variable per step via `--expert-mode`:
  1. `eager_no_where`: Step 3A — Eliminate `one_hot`/`nonzero`/`320x torch.where`
     GPU->CPU syncs for `seq_len == 1` + reuse pre-allocated CUDA events;
     keeps PyTorch `dequantize_fp8_blockwise + F.linear`.
  2. `triton_dequant`: Step 3B — Same sync-free dispatch + Triton `sm_86` blockwise
     FP8->BF16 kernel into reused BF16 GPU scratch buffers + `F.linear`.
  3. `triton_fused_m1`: Step 3C — Same sync-free dispatch + Fused Triton `sm_86`
     Gate+Up+SiLU & Down-Accumulate GEMV (`2` launches/expert, `0` BF16 weight
     writes for `seq_len == 1`); `triton_dequant + F.linear` for `seq_len > 1`.
"""

from __future__ import annotations

import os

os.environ.setdefault(
    "TRITON_CACHE_DIR",
    "/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/.triton_cache",
)

import argparse
import gc
import json
import sys
import time
from concurrent.futures import Future
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.inference import (
    Drama3State,
    RAS_WINDOW_FRAMES,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    apply_partial_rope_neox,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import (
    DirectAsyncDrama3Engine,
    EXPERT_TOTAL_BYTES,
    ExpertPinnedSlot,
    read_nvme_sectors,
)
from experiments.optimization.triton_fp8_sm86.triton_kernels import (
    triton_dequant_fp8_blockwise,
    triton_fp8_expert_mlp_m1_accum,
)


class TritonAsyncDrama3Engine(DirectAsyncDrama3Engine):
    """Experiment 3 engine extending Experiment 2 with sync-free dispatch & Triton sm_86 kernels."""

    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        vram_dense_mb: int = 2740,
        io_workers: int = 2,
        pinned_pool_size: int = 24,
        expert_mode: str = "eager_no_where",  # "eager_no_where" | "triton_dequant" | "triton_fused_m1"
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            device=device,
            vram_dense_mb=vram_dense_mb,
            io_mode="preadv_async",
            io_workers=io_workers,
            pinned_pool_size=pinned_pool_size,
            prefetch_k=0,
        )
        self.expert_mode = expert_mode

        # Pre-allocate reusable CUDA events (eliminates 640 Event() object allocations/frame)
        self.slot_copy_done = [torch.cuda.Event(), torch.cuda.Event()]
        self.slot_compute_done = [torch.cuda.Event(), torch.cuda.Event()]
        self.chunk_end_copy_event = torch.cuda.Event()

        # Reused GPU scratch buffers (total <= 6.0 MiB)
        self.wg_buf = torch.empty((512, 2048), dtype=torch.bfloat16, device=self.device) if expert_mode in ("triton_dequant", "triton_fused_m1") else None
        self.wu_buf = torch.empty((512, 2048), dtype=torch.bfloat16, device=self.device) if expert_mode in ("triton_dequant", "triton_fused_m1") else None
        self.wd_buf = torch.empty((2048, 512), dtype=torch.bfloat16, device=self.device) if expert_mode in ("triton_dequant", "triton_fused_m1") else None
        self.mid_buf = torch.empty((512,), dtype=torch.bfloat16, device=self.device) if expert_mode == "triton_fused_m1" else None

    def _warmup_triton(self) -> None:
        """Compile Triton kernels once before timed prefill/decode so JIT latency isn't mixed into frame 1."""
        if self.expert_mode == "eager_no_where":
            return
        gslot = self.gpu_slots[0]
        assert self.wg_buf is not None and self.wu_buf is not None and self.wd_buf is not None
        triton_dequant_fp8_blockwise(gslot.gw, gslot.gs, self.wg_buf)
        triton_dequant_fp8_blockwise(gslot.uw, gslot.us, self.wu_buf)
        triton_dequant_fp8_blockwise(gslot.dw, gslot.ds, self.wd_buf)
        if self.expert_mode == "triton_fused_m1":
            x_tmp = torch.zeros((2048,), dtype=torch.bfloat16, device=self.device)
            w_tmp = torch.zeros((8,), dtype=torch.bfloat16, device=self.device)
            acc_tmp = torch.zeros((2048,), dtype=torch.bfloat16, device=self.device)
            assert self.mid_buf is not None
            triton_fp8_expert_mlp_m1_accum(
                x_tmp, gslot.gw, gslot.gs, gslot.uw, gslot.us, gslot.dw, gslot.ds,
                w_tmp, 0, acc_tmp, self.mid_buf,
            )
        torch.cuda.synchronize(self.device)

    def _compute_one_expert_decode(
        self, gslot, top_w_1d: torch.Tensor, k_pos: int, h_mlp_1d: torch.Tensor, exp_acc_1d: torch.Tensor
    ) -> None:
        if self.expert_mode == "triton_fused_m1":
            assert self.mid_buf is not None
            triton_fp8_expert_mlp_m1_accum(
                h_mlp_1d,
                gslot.gw, gslot.gs,
                gslot.uw, gslot.us,
                gslot.dw, gslot.ds,
                top_w_1d, k_pos,
                exp_acc_1d,
                self.mid_buf,
            )
            return

        if self.expert_mode == "triton_dequant":
            wg = triton_dequant_fp8_blockwise(gslot.gw, gslot.gs, self.wg_buf)
            wu = triton_dequant_fp8_blockwise(gslot.uw, gslot.us, self.wu_buf)
            wd = triton_dequant_fp8_blockwise(gslot.dw, gslot.ds, self.wd_buf)
        else:
            wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
            wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
            wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)

        cur_in = h_mlp_1d.unsqueeze(0)
        cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
        exp_acc_1d.add_((cur_out.squeeze(0) * top_w_1d[k_pos]).to(exp_acc_1d.dtype))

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

        se_g_w = self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")
        se_u_w = self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")
        se_d_w = self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight")
        se_gate_w = self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight")
        se_out = F.sigmoid(F.linear(h_mlp, se_gate_w)) * F.linear(
            F.silu(F.linear(h_mlp, se_g_w)) * F.linear(h_mlp, se_u_w), se_d_w
        )

        exp_acc = torch.zeros_like(h_mlp)
        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)

        if seq_len == 1:
            # Sync-free path: extract 8 expert IDs directly without one_hot / nonzero / torch.where
            eids = top_idx[0].tolist()
            top_w_1d = top_w[0]
            h_mlp_1d = h_mlp[0]
            exp_acc_1d = exp_acc[0]

            items: list[tuple[int, int, Future, ExpertPinnedSlot]] = []
            for k_pos, eid in enumerate(eids):
                slot = self.free_pinned.popleft()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                items.append((k_pos, eid, fut, slot))

            # Prime GPU slot 0
            t_io = time.perf_counter()
            _, _, fut0, pin0 = items[0]
            fut0.result()
            self.expert_io_wait_s += time.perf_counter() - t_io
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.slot_compute_done[0])
                self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                self.slot_copy_done[0].record(self.copy_stream)
            self.bytes_h2d += EXPERT_TOTAL_BYTES
            self.h2d_calls += 1
            self.experts_loaded += 1

            m = len(items)
            for idx in range(m):
                k_pos, eid, _, _ = items[idx]
                s_cur = idx % 2
                gslot = self.gpu_slots[s_cur]

                t_c = time.perf_counter()
                default_stream.wait_event(self.slot_copy_done[s_cur])
                self._compute_one_expert_decode(gslot, top_w_1d, k_pos, h_mlp_1d, exp_acc_1d)
                self.slot_compute_done[s_cur].record(default_stream)
                self.expert_compute_enqueue_s += time.perf_counter() - t_c

                if idx + 1 < m:
                    s_nxt = (idx + 1) % 2
                    _, _, fut_n, pin_n = items[idx + 1]
                    t_io2 = time.perf_counter()
                    fut_n.result()
                    self.expert_io_wait_s += time.perf_counter() - t_io2
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                        self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                        self.slot_copy_done[s_nxt].record(self.copy_stream)
                    self.bytes_h2d += EXPERT_TOTAL_BYTES
                    self.h2d_calls += 1
                    self.experts_loaded += 1

            # Wait only for the last H2D on copy_stream before returning all 8 pinned slots cleanly
            self.slot_copy_done[(m - 1) % 2].synchronize()
            for _, _, _, pin_s in items:
                self.free_pinned.append(pin_s)
        else:
            # Prefill (seq_len > 1): keep expert_mask batching + Triton dequant (if enabled) + cuBLAS Tensor Cores
            expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
            hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for c_start in range(0, len(hit_experts), 8):
                chunk_eids = hit_experts[c_start : c_start + 8]
                items_p: list[tuple[int, Future, ExpertPinnedSlot]] = []
                for eid in chunk_eids:
                    slot = self.free_pinned.popleft()
                    ep = f"{p}.mlp.experts.{eid}"
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                    self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                    items_p.append((eid, fut, slot))

                m = len(items_p)
                t_io = time.perf_counter()
                items_p[0][1].result()
                self.expert_io_wait_s += time.perf_counter() - t_io
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(self.slot_compute_done[0])
                    self.gpu_slots[0].buf.copy_(items_p[0][2].buf, non_blocking=True)
                    self.slot_copy_done[0].record(self.copy_stream)
                self.bytes_h2d += EXPERT_TOTAL_BYTES
                self.h2d_calls += 1
                self.experts_loaded += 1

                for idx in range(m):
                    eid = items_p[idx][0]
                    s_cur = idx % 2
                    gslot = self.gpu_slots[s_cur]
                    t_c = time.perf_counter()
                    default_stream.wait_event(self.slot_copy_done[s_cur])
                    k_pos_t, tok_idx = torch.where(expert_mask[eid])
                    if self.expert_mode in ("triton_dequant", "triton_fused_m1"):
                        wg = triton_dequant_fp8_blockwise(gslot.gw, gslot.gs, self.wg_buf)
                        wu = triton_dequant_fp8_blockwise(gslot.uw, gslot.us, self.wu_buf)
                        wd = triton_dequant_fp8_blockwise(gslot.dw, gslot.ds, self.wd_buf)
                    else:
                        wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                        wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                        wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                    cur_in = h_mlp[tok_idx]
                    cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                    cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                    exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                    del cur_out
                    self.slot_compute_done[s_cur].record(default_stream)
                    self.expert_compute_enqueue_s += time.perf_counter() - t_c

                    if idx + 1 < m:
                        s_nxt = (idx + 1) % 2
                        items_p[idx + 1][1].result()
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                            self.gpu_slots[s_nxt].buf.copy_(items_p[idx + 1][2].buf, non_blocking=True)
                            self.slot_copy_done[s_nxt].record(self.copy_stream)
                        self.bytes_h2d += EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                self.slot_copy_done[(m - 1) % 2].synchronize()
                for _, _, pin_s in items_p:
                    self.free_pinned.append(pin_s)

        return residual + (exp_acc + se_out).view_as(residual)

    def close(self) -> None:
        self.wg_buf = None
        self.wu_buf = None
        self.wd_buf = None
        self.mid_buf = None
        super().close()


def run_benchmark(args: argparse.Namespace) -> dict:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)

    engine = TritonAsyncDrama3Engine(
        model_dir,
        vram_dense_mb=args.vram_dense_mb,
        io_workers=args.io_workers,
        pinned_pool_size=args.pinned_pool_size,
        expert_mode=args.expert_mode,
    )
    engine._warmup_triton()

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

    h_list = [h_all[-1:].detach().cpu()]
    del h_all

    engine.reset_stats()
    nvme_dec_start = read_nvme_sectors()
    t_dec_start = time.perf_counter()
    generated = []
    frame_times = []
    pos = n_prompt

    while len(generated) < args.max_frames:
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            print(f"[eos] Reached eos_token_id={engine.eos_token_id} at frame {len(generated)}", flush=True)
            break
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        t_step = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, args.temperature, args.top_k, args.top_p)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t_step
        frame_times.append(dt)
        if args.parity_ref is not None and len(h_list) < 20:
            h_list.append(h_t.detach().cpu())
        pos += 1
        snap = monitor.check_safety(f"frame_{len(generated)}")
        if len(generated) == 1 or len(generated) % 5 == 0:
            print(
                f"[frame {len(generated):3d}/{args.max_frames}] dt={dt:.3f}s "
                f"vram_peak={snap.gpu_max_allocated_mib:.1f} MiB "
                f"ram_avail={snap.ram_available_mib:.0f} MiB swap={snap.swap_used_mib:.0f} MiB",
                flush=True,
            )

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec_start
    nvme_dec_mib = (read_nvme_sectors() - nvme_dec_start) * 512 / (1024 ** 2)
    peak_ar_vram_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)

    nf = max(1, len(generated))
    dec_stats = {
        "decode_pcie_h2d_mib": engine.bytes_h2d / (1024 ** 2),
        "decode_pcie_h2d_per_frame_mib": (engine.bytes_h2d / (1024 ** 2)) / nf,
        "decode_h2d_calls": engine.h2d_calls,
        "decode_ssd_logical_mib": engine.bytes_ssd_logical / (1024 ** 2),
        "decode_nvme_actual_mib": nvme_dec_mib,
        "decode_nvme_per_frame_mib": nvme_dec_mib / nf,
        "experts_loaded": engine.experts_loaded,
        "expert_io_wait_per_frame_ms": (engine.expert_io_wait_s / nf) * 1000.0,
        "expert_compute_enqueue_per_frame_ms": (engine.expert_compute_enqueue_s / nf) * 1000.0,
        "vram_dense_resident_mib": engine.vram_dense_used_bytes / (1024 ** 2),
        "ram_dense_resident_mib": engine.ram_dense_used_bytes / (1024 ** 2),
        "pinned_pool_mib": engine.total_pinned_bytes / (1024 ** 2),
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

    peak_total_vram_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)

    parity = {}
    if args.parity_ref is not None:
        ref = torch.load(args.parity_ref, map_location="cpu", weights_only=True)
        # Support comparing against Step 2B-w2 / 2D `.frames.pt` or greedy parity dict
        if isinstance(ref, dict):
            ref_h = ref["hidden_states"]
            cur_h = torch.cat(h_list, dim=0)
            n_cmp = min(ref_h.shape[0], cur_h.shape[0])
            diff = (ref_h[:n_cmp].float() - cur_h[:n_cmp].float()).abs()
            cos = F.cosine_similarity(ref_h[:n_cmp].float(), cur_h[:n_cmp].float(), dim=-1)
            ref_f = ref["frames"]
            parity.update({
                "hidden_compared_steps": int(n_cmp),
                "hidden_step0_max_abs_diff": float(diff[0].max().item()),
                "hidden_step0_cos_sim": float(cos[0].item()),
                "hidden_all_max_abs_diff": float(diff.max().item()),
                "hidden_all_mean_abs_diff": float(diff.mean().item()),
                "hidden_all_min_cos_sim": float(cos.min().item()),
            })
        else:
            ref_f = ref
        nf_p = min(ref_f.shape[0], frames_t.shape[0])
        parity.update({
            "frames_compared": int(nf_p),
            "exact_col0_token_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        })

    total_time = time.perf_counter() - t0
    steady_times = frame_times[1:] if len(frame_times) > 1 else frame_times
    return {
        "config": {
            "name": args.name,
            "vram_dense_mb": args.vram_dense_mb,
            "io_workers": args.io_workers,
            "pinned_pool_size": args.pinned_pool_size,
            "expert_mode": args.expert_mode,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "seed": args.seed,
        },
        "prompt_rows": n_prompt,
        "generated_frames": len(generated),
        "prefill_time_s": prefill_s,
        "nvme_prefill_read_mib": nvme_pre_mib,
        "decode_wall_s": decode_s,
        "mean_frame_time_s": sum(frame_times) / max(1, len(frame_times)),
        "steady_mean_frame_time_s": sum(steady_times) / max(1, len(steady_times)),
        "frame_times_s": frame_times,
        "vocoder_time_s": voc_time,
        "total_time_s": total_time,
        "peak_ar_vram_mib": peak_ar_vram_mib,
        "peak_total_vram_mib": peak_total_vram_mib,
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
    p.add_argument("--max-frames", type=int, default=15)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vram-dense-mb", type=int, default=2740)
    p.add_argument("--io-workers", type=int, default=2)
    p.add_argument("--pinned-pool-size", type=int, default=24)
    p.add_argument(
        "--expert-mode",
        type=str,
        default="eager_no_where",
        choices=["eager_no_where", "triton_dequant", "triton_fused_m1"],
    )
    p.add_argument("--parity-ref", type=Path, default=None)
    p.add_argument("--skip-vocoder", action="store_true")
    args = p.parse_args()

    res = run_benchmark(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
