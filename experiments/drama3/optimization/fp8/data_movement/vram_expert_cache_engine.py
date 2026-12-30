"""Experiment 4 Phase 2 (Steps 4A & 4B): Selective VRAM MoE Expert Residency Cache.

Builds directly on Step 3D-A (`eager_no_where`, all 40 dense backbone layers
resident in VRAM, CPU AudioDecoder, os.preadv async with io_workers=2, prefetch_k=0).
Does NOT modify `src/inference.py` or Experiments 1-3, and performs ZERO dense
layer CPU displacement.

Supports strict single-variable testing via `--cache-policy` and `--cache-cap`:
  - `none`: Step 3D-A fallback (cap=0).
  - `lru` (Step 4A negative control): Global LRU across all 40 layers.
  - `adaptive_lfu` (Step 4B): Global online frequency-decay + admission-guarded LFU
     (strictly online using only past/present accesses, zero future knowledge).

Pre-allocates a single contiguous `[cap, 3_146_496]` `uint8` VRAM tensor pool to
prevent CUDA caching-allocator fragmentation, and enforces a hard VRAM limit
(`reserved_mib < 3788.8 MiB`, i.e., 3.70 GiB).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter, OrderedDict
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
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    apply_partial_rope_neox,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_S_BYTES,
    EXPERT_TOTAL_BYTES,
    EXPERT_W_BYTES,
    ExpertPinnedSlot,
    read_nvme_sectors,
)
from experiments.optimization.triton_fp8_sm86.triton_async_engine import TritonAsyncDrama3Engine

HARD_VRAM_RESERVED_LIMIT_MIB = 3788.8  # 3.70 GiB safety ceiling


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Cached", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, rest = line.split(":", 1)
        if k in wanted:
            out[k] = float(rest.strip().split()[0]) / 1024.0
    out["SwapUsed"] = out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)
    return out


class ContiguousVramExpertView:
    """Typed views into a single row `[EXPERT_TOTAL_BYTES]` of the contiguous VRAM pool."""

    def __init__(self, row_buf: torch.Tensor) -> None:
        self.buf = row_buf
        w = EXPERT_W_BYTES
        s = EXPERT_S_BYTES
        self.gw = row_buf[0:w].view(torch.float8_e4m3fn).view(512, 2048)
        self.uw = row_buf[w : 2 * w].view(torch.float8_e4m3fn).view(512, 2048)
        self.dw = row_buf[2 * w : 3 * w].view(torch.float8_e4m3fn).view(2048, 512)
        self.gs = row_buf[3 * w : 3 * w + s].view(torch.float32).view(4, 16)
        self.us = row_buf[3 * w + s : 3 * w + 2 * s].view(torch.float32).view(4, 16)
        self.ds = row_buf[3 * w + 2 * s : EXPERT_TOTAL_BYTES].view(torch.float32).view(16, 4)


class OnlineVramExpertCache:
    """Zero-fragmentation GPU-resident expert cache supporting LRU and Adaptive LFU."""

    def __init__(
        self,
        cap: int,
        policy: str,  # "none" | "lru" | "adaptive_lfu"
        device: torch.device,
        decay_every_frames: int = 20,
    ) -> None:
        self.cap = cap if policy != "none" else 0
        self.policy = policy
        self.device = device
        self.decay_every_frames = decay_every_frames

        if self.cap > 0:
            self.pool = torch.empty((self.cap, EXPERT_TOTAL_BYTES), dtype=torch.uint8, device=device)
            self.views = [ContiguousVramExpertView(self.pool[i]) for i in range(self.cap)]
            self.free_slots = list(range(self.cap - 1, -1, -1))
        else:
            self.pool = None
            self.views = []
            self.free_slots = []

        # LRU state: (lid, eid) -> slot_id
        self.lru_map: OrderedDict[tuple[int, int], int] = OrderedDict()

        # Adaptive LFU state
        self.lfu_map: dict[tuple[int, int], int] = {}
        self.freq: Counter[tuple[int, int]] = Counter()
        self.last_used: dict[tuple[int, int], int] = {}
        self.step_counter = 0
        self._min_victim: tuple[tuple[int, int], int] | None = None

        self.reset_stats()

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.admission_rejections = 0
        self.admissions = 0

    def maybe_decay_frame(self, frame_idx: int) -> None:
        if self.policy != "adaptive_lfu" or self.cap <= 0:
            return
        if frame_idx > 0 and frame_idx % self.decay_every_frames == 0:
            for k in list(self.freq.keys()):
                self.freq[k] //= 2
                if self.freq[k] == 0:
                    del self.freq[k]
            self._min_victim = None

    def lookup(self, key: tuple[int, int]) -> ContiguousVramExpertView | None:
        """Online cache lookup & stats update (uses zero future information)."""
        if self.cap <= 0:
            self.misses += 1
            return None

        self.step_counter += 1
        if self.policy == "lru":
            if key in self.lru_map:
                self.lru_map.move_to_end(key)
                self.hits += 1
                return self.views[self.lru_map[key]]
            self.misses += 1
            return None

        # adaptive_lfu
        self.freq[key] += 1
        if key in self.lfu_map:
            self.last_used[key] = self.step_counter
            if self._min_victim is not None and key == self._min_victim[0]:
                self._min_victim = None
            self.hits += 1
            return self.views[self.lfu_map[key]]
        self.misses += 1
        return None

    def maybe_admit(self, key: tuple[int, int], src_gpu_buf: torch.Tensor) -> None:
        """Online admission after miss materializes in GPU ping-pong slot."""
        if self.cap <= 0:
            return

        if self.policy == "lru":
            if key in self.lru_map:
                return
            if self.free_slots:
                sid = self.free_slots.pop()
            else:
                _, sid = self.lru_map.popitem(last=False)
                self.evictions += 1
            self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)
            self.lru_map[key] = sid
            self.admissions += 1
            return

        # adaptive_lfu with O(1) fast admission guard
        if key in self.lfu_map:
            return
        if self.free_slots:
            sid = self.free_slots.pop()
            self._min_victim = None
        else:
            if self._min_victim is None:
                v_key = min(self.lfu_map.keys(), key=lambda k: (self.freq.get(k, 0), self.last_used.get(k, 0)))
                self._min_victim = (v_key, self.freq.get(v_key, 0))
            v_key, v_freq = self._min_victim
            if self.freq.get(key, 0) < v_freq:
                self.admission_rejections += 1
                return
            sid = self.lfu_map.pop(v_key)
            self._min_victim = None
            self.evictions += 1
        self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)
        self.lfu_map[key] = sid
        self.last_used[key] = self.step_counter
        self.admissions += 1

    def resident_count(self) -> int:
        if self.policy == "lru":
            return len(self.lru_map)
        if self.policy == "adaptive_lfu":
            return len(self.lfu_map)
        return 0

    def release(self) -> None:
        self.lru_map.clear()
        self.lfu_map.clear()
        self.freq.clear()
        self.last_used.clear()
        self.views.clear()
        self.free_slots.clear()
        self.pool = None


class VramCachedAsyncDrama3Engine(TritonAsyncDrama3Engine):
    """Experiment 4 engine adding Online VRAM Expert Cache atop Step 3D-A."""

    def __init__(
        self,
        model_dir: Path,
        vram_dense_mb: int = 2740,
        io_workers: int = 2,
        pinned_pool_size: int = 24,
        cache_cap: int = 0,
        cache_policy: str = "none",
        decay_every_frames: int = 20,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=vram_dense_mb,
            io_workers=io_workers,
            pinned_pool_size=pinned_pool_size,
            expert_mode="eager_no_where",
        )
        self.vram_cache = OnlineVramExpertCache(
            cap=cache_cap,
            policy=cache_policy,
            device=self.device,
            decay_every_frames=decay_every_frames,
        )
        self.decode_frame_idx = 0
        self.exp_slots_buf = torch.empty((int(self.tc["num_experts_per_tok"]), int(self.tc["hidden_size"])), dtype=self.dtype, device=self.device)

    def check_vram_guard(self, tag: str) -> float:
        res_mib = torch.cuda.memory_reserved(self.device) / (1024 ** 2)
        if res_mib >= HARD_VRAM_RESERVED_LIMIT_MIB:
            raise RuntimeError(
                f"HARD VRAM GUARD TRIGGERED at {tag}: reserved={res_mib:.1f} MiB >= {HARD_VRAM_RESERVED_LIMIT_MIB:.1f} MiB (3.70 GiB)"
            )
        return res_mib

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

        se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )

        exp_acc = torch.zeros_like(h_mlp)
        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)

        if seq_len == 1:
            eids = top_idx[0].tolist()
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

            # Submit ALL cache misses FIRST to ThreadPoolExecutor so NVMe/os.preadv runs
            # concurrently while GPU executes cached VRAM hits!
            miss_items: list[tuple[int, int, Future, ExpertPinnedSlot]] = []
            for k_pos, eid in miss_eids:
                slot = self.free_pinned.popleft()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))

            # Execute VRAM-resident hits immediately (0 SSD, 0 preadv, 0 PCIe H2D!)
            # Store each expert's output at slot `k_pos` so summation order is 100% cache-invariant!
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

            # Stream and execute cache misses via ping-pong GPU slots
            m = len(miss_items)
            if m > 0:
                t_io = time.perf_counter()
                _, _, fut0, pin0 = miss_items[0]
                fut0.result()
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
                        fut_n.result()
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

            # Reduce sequentially in exact k_pos = 0..7 order (identical to Step 3D-A / Step 4A!)
            for kp in range(len(eids)):
                exp_acc_1d.add_(self.exp_slots_buf[kp])
        else:
            # Prefill (seq_len > 1): update frequency / warm VRAM cache organically during prefill chunks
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
                            self.bytes_h2d += EXPERT_TOTAL_BYTES
                            self.h2d_calls += 1
                            self.experts_loaded += 1

                    self.slot_copy_done[(m - 1) % 2].synchronize()
                    for _, _, pin_s in miss_p:
                        self.free_pinned.append(pin_s)

        return residual + (exp_acc + se_out).view_as(residual)

    def close(self) -> None:
        self.vram_cache.release()
        super().close()


def run_benchmark(args: argparse.Namespace) -> dict:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    engine = VramCachedAsyncDrama3Engine(
        model_dir,
        vram_dense_mb=args.vram_dense_mb,
        io_workers=args.io_workers,
        pinned_pool_size=args.pinned_pool_size,
        cache_cap=args.cache_cap,
        cache_policy=args.cache_policy,
        decay_every_frames=args.decay_every,
    )
    init_res_mib = engine.check_vram_guard("init")

    prompt_rows = engine.build_prompt_rows(args.text).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    # 1. Prefill + first token (warms dense VRAM + populates online expert cache)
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

    prefill_cache_stats = {
        "prefill_cache_hits": engine.vram_cache.hits,
        "prefill_cache_misses": engine.vram_cache.misses,
        "prefill_cache_hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
        "prefill_cache_evictions": engine.vram_cache.evictions,
        "prefill_admission_rejections": engine.vram_cache.admission_rejections,
        "prefill_end_resident_count": engine.vram_cache.resident_count(),
    }

    h_list = [h_all[-1:].detach().cpu()]
    del h_all

    # Reset ONLY counters (keep warmed cache slots & frequency counts intact) for clean decode telemetry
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
        if args.parity_ref is not None:
            h_list.append(h_t.detach().cpu())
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
        "decode_cache_admissions": engine.vram_cache.admissions,
        "decode_end_resident_count": engine.vram_cache.resident_count(),
        "decode_pcie_h2d_mib": engine.bytes_h2d / (1024 ** 2),
        "decode_pcie_h2d_per_frame_mib": (engine.bytes_h2d / (1024 ** 2)) / nf,
        "decode_h2d_calls": engine.h2d_calls,
        "decode_ssd_logical_mib": engine.bytes_ssd_logical / (1024 ** 2),
        "decode_nvme_actual_mib": nvme_dec_mib,
        "decode_nvme_per_frame_mib": nvme_dec_mib / nf,
        "experts_streamed": engine.experts_loaded,
        "expert_io_wait_per_frame_ms": (engine.expert_io_wait_s / nf) * 1000.0,
        "expert_compute_enqueue_per_frame_ms": (engine.expert_compute_enqueue_s / nf) * 1000.0,
        "vram_dense_resident_mib": engine.vram_dense_used_bytes / (1024 ** 2),
        "vram_cache_pool_mib": (engine.vram_cache.cap * EXPERT_TOTAL_BYTES) / (1024 ** 2),
        "ram_dense_resident_mib": engine.ram_dense_used_bytes / (1024 ** 2),
        "pinned_pool_mib": engine.total_pinned_bytes / (1024 ** 2),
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

    peak_total_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_total_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)

    parity = {}
    if args.parity_ref is not None:
        ref_f = torch.load(args.parity_ref, map_location="cpu", weights_only=True)
        if isinstance(ref_f, dict):
            ref_f = ref_f["frames"]
        nf_p = min(ref_f.shape[0], frames_t.shape[0])
        parity = {
            "frames_compared": int(nf_p),
            "ref_total_frames": int(ref_f.shape[0]),
            "cur_total_frames": int(frames_t.shape[0]),
            "exact_col0_token_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        }

    total_time = time.perf_counter() - t0
    steady_times = frame_times[1:] if len(frame_times) > 1 else frame_times
    return {
        "config": {
            "name": args.name,
            "cache_policy": args.cache_policy,
            "cache_cap": args.cache_cap,
            "decay_every": args.decay_every,
            "vram_dense_mb": args.vram_dense_mb,
            "io_workers": args.io_workers,
            "pinned_pool_size": args.pinned_pool_size,
            "prefill_warms_cache": True,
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
        "init_reserved_mib": init_res_mib,
        "post_prefill_reserved_mib": pre_res_mib,
        "peak_ar_vram_allocated_mib": peak_ar_alloc_mib,
        "peak_ar_vram_reserved_mib": peak_ar_reserved_mib,
        "peak_total_vram_allocated_mib": peak_total_alloc_mib,
        "peak_total_vram_reserved_mib": peak_total_reserved_mib,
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
    p.add_argument("--vram-dense-mb", type=int, default=2740)
    p.add_argument("--io-workers", type=int, default=2)
    p.add_argument("--pinned-pool-size", type=int, default=24)
    p.add_argument("--cache-policy", type=str, default="none", choices=["none", "lru", "adaptive_lfu"])
    p.add_argument("--cache-cap", type=int, default=0)
    p.add_argument("--decay-every", type=int, default=20)
    p.add_argument("--parity-ref", type=Path, default=None)
    p.add_argument("--skip-vocoder", action="store_true")
    args = p.parse_args()

    res = run_benchmark(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
