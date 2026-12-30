"""Experiment 1: Three-Tier Hybrid Memory & Execution Engine (`tier_hybrid`).

Preserves `src/inference.py` untouched. Tests isolated tiering variables one at a time:
  1. `vram_dense_mb`: Pin up to N MiB of dense backbone weights in GPU VRAM (freed before DAC).
  2. `ram_dense_pin`: Dedicated non-evictable CPU RAM pool for dense weights (eliminates LRU thrashing).
  3. `cpu_tower`: Keep AudioDecoder MTP tower (`~2.18 GiB` + `160 MiB` embeddings) in CPU RAM and compute on CPU (`Fiddler`-style).
  4. `cpu_dense_overflow`: Execute non-VRAM backbone dense `F.linear` projections on CPU when `seq_len == 1`.
  5. `expert_cache_mb` & `expert_cache_mode` (`fp8_gpu` | `bf16_cpu`) & `expert_policy` (`lru` | `lfu`):
     Dedicated MoE expert RAM cache isolated from dense weights.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

import sys
sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.inference import (
    CODEBOOK_TOP_K,
    Drama3Engine,
    Drama3State,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_interleaved,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor


def read_nvme_sectors(dev: str = "nvme0n1") -> int:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[2] == dev:
            return int(parts[5])
    return 0


class TieredCheckpointManager:
    """Three-tier tensor manager separating VRAM dense, RAM dense, and MoE expert caches."""

    def __init__(
        self,
        model_dir: Path,
        device: torch.device,
        vram_dense_mb: int = 0,
        ram_dense_pin: bool = False,
        expert_cache_mb: int = 0,
        expert_cache_mode: str = "fp8_gpu",  # "fp8_gpu" | "bf16_cpu"
        expert_policy: str = "lfu",          # "lru" | "lfu"
    ) -> None:
        self.model_dir = model_dir
        self.device = device
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.handles: dict[str, object] = {}

        self.vram_dense_bytes_limit = vram_dense_mb * 1024 * 1024
        self.ram_dense_pin = ram_dense_pin
        self.expert_cache_bytes_limit = expert_cache_mb * 1024 * 1024
        self.expert_cache_mode = expert_cache_mode
        self.expert_policy = expert_policy

        # Pool A: Permanent (for AR decode lifetime) GPU VRAM dense weights
        self.vram_dense: dict[str, torch.Tensor] = {}
        self.vram_dense_used_bytes: int = 0

        # Pool B: Permanent CPU RAM dense weights
        self.ram_dense: dict[str, torch.Tensor] = {}
        self.ram_dense_used_bytes: int = 0

        # Pool C: Dedicated MoE Expert RAM cache keyed by expert prefix (`model...layers.L.mlp.experts.E`)
        self.expert_cache: OrderedDict[str, tuple[tuple[torch.Tensor, ...], int, int]] = OrderedDict()
        # value: (tensors_tuple, nbytes, freq)
        self.expert_used_bytes: int = 0

        self.reset_stats()

    def reset_stats(self) -> None:
        self.bytes_read_ssd_logical: int = 0
        self.bytes_h2d: int = 0
        self.dense_vram_hits: int = 0
        self.dense_ram_hits: int = 0
        self.dense_ssd_misses: int = 0
        self.expert_hits: int = 0
        self.expert_misses: int = 0
        self.h2d_calls: int = 0

    def _handle(self, shard_name: str):
        if shard_name not in self.handles:
            self.handles[shard_name] = safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
        return self.handles[shard_name]

    def _read_cpu_raw(self, name: str) -> torch.Tensor:
        t = self._handle(self.weight_map[name]).get_tensor(name)
        # Materialize cleanly so mmap handle doesn't silently fault later during GPU transfer
        nbytes = t.numel() * t.element_size()
        self.bytes_read_ssd_logical += nbytes
        return t

    def get_dense_gpu(self, name: str, allow_vram_pin: bool = True) -> torch.Tensor:
        """Fetch dense weight on GPU, using VRAM cache -> RAM cache -> SSD + H2D."""
        if name in self.vram_dense:
            self.dense_vram_hits += 1
            return self.vram_dense[name]

        if name in self.ram_dense:
            self.dense_ram_hits += 1
            t_cpu = self.ram_dense[name]
        else:
            self.dense_ssd_misses += 1
            t_cpu = self._read_cpu_raw(name)
            nbytes = t_cpu.numel() * t_cpu.element_size()
            if allow_vram_pin and (self.vram_dense_used_bytes + nbytes <= self.vram_dense_bytes_limit):
                t_gpu = t_cpu.to(self.device)
                self.bytes_h2d += nbytes
                self.h2d_calls += 1
                self.vram_dense[name] = t_gpu
                self.vram_dense_used_bytes += nbytes
                return t_gpu
            if self.ram_dense_pin:
                # Clone once so OS mmap page is materialized in private RAM cleanly
                t_cpu = t_cpu.clone()
                self.ram_dense[name] = t_cpu
                self.ram_dense_used_bytes += nbytes

        nbytes = t_cpu.numel() * t_cpu.element_size()
        t_gpu = t_cpu.to(self.device)
        self.bytes_h2d += nbytes
        self.h2d_calls += 1
        return t_gpu

    def get_dense_cpu(self, name: str) -> torch.Tensor:
        """Fetch dense weight guaranteed resident on CPU RAM (never moved to GPU)."""
        if name in self.ram_dense:
            self.dense_ram_hits += 1
            return self.ram_dense[name]
        self.dense_ssd_misses += 1
        t_cpu = self._read_cpu_raw(name).clone()
        if self.ram_dense_pin:
            self.ram_dense[name] = t_cpu
            self.ram_dense_used_bytes += t_cpu.numel() * t_cpu.element_size()
        return t_cpu

    def has_vram_dense(self, name: str) -> bool:
        return name in self.vram_dense

    def _evict_one_expert(self) -> None:
        if not self.expert_cache:
            return
        if self.expert_policy == "lru":
            _, (_, nb, _) = self.expert_cache.popitem(last=False)
            self.expert_used_bytes -= nb
            return
        # LFU with LRU tiebreak (scan OrderedDict from oldest; small <=2000 entries)
        victim_key = None
        victim_freq = 1 << 30
        for k, (_, _, freq) in self.expert_cache.items():
            if freq < victim_freq:
                victim_freq = freq
                victim_key = k
                if freq <= 1:
                    break
        _, nb, _ = self.expert_cache.pop(victim_key)
        self.expert_used_bytes -= nb

    def get_expert_fp8(self, ep: str) -> tuple[bool, tuple[torch.Tensor, ...]]:
        """Return (is_hit, cached_or_raw_tensors) for expert prefix `ep`."""
        if ep in self.expert_cache:
            tensors, nb, freq = self.expert_cache[ep]
            self.expert_cache[ep] = (tensors, nb, freq + 1)
            self.expert_cache.move_to_end(ep)
            self.expert_hits += 1
            return True, tensors

        self.expert_misses += 1
        gw = self._read_cpu_raw(f"{ep}.gate_proj.weight")
        gs = self._read_cpu_raw(f"{ep}.gate_proj.weight_scale_inv")
        uw = self._read_cpu_raw(f"{ep}.up_proj.weight")
        us = self._read_cpu_raw(f"{ep}.up_proj.weight_scale_inv")
        dw = self._read_cpu_raw(f"{ep}.down_proj.weight")
        ds = self._read_cpu_raw(f"{ep}.down_proj.weight_scale_inv")
        raw = (gw, gs, uw, us, dw, ds)

        if self.expert_cache_bytes_limit > 0 and self.expert_cache_mode == "fp8_gpu":
            cloned = tuple(x.clone() for x in raw)
            nb = sum(x.numel() * x.element_size() for x in cloned)
            if nb <= self.expert_cache_bytes_limit:
                while self.expert_used_bytes + nb > self.expert_cache_bytes_limit and self.expert_cache:
                    self._evict_one_expert()
                self.expert_cache[ep] = (cloned, nb, 1)
                self.expert_used_bytes += nb
                return False, cloned
        return False, raw

    def insert_expert_bf16_cpu(self, ep: str, wg_cpu: torch.Tensor, wu_cpu: torch.Tensor, wd_cpu: torch.Tensor) -> None:
        if self.expert_cache_bytes_limit <= 0 or self.expert_cache_mode != "bf16_cpu":
            return
        tup = (wg_cpu, wu_cpu, wd_cpu)
        nb = sum(x.numel() * x.element_size() for x in tup)
        if nb > self.expert_cache_bytes_limit:
            return
        while self.expert_used_bytes + nb > self.expert_cache_bytes_limit and self.expert_cache:
            self._evict_one_expert()
        self.expert_cache[ep] = (tup, nb, 1)
        self.expert_used_bytes += nb

    def to_gpu_tracked(self, t: torch.Tensor) -> torch.Tensor:
        if t.device == self.device:
            return t
        self.bytes_h2d += t.numel() * t.element_size()
        self.h2d_calls += 1
        return t.to(self.device)

    def get_embedding_rows(self, token_ids: torch.Tensor) -> torch.Tensor:
        key = "model.language_model.embed_tokens.weight"
        sl = self._handle(self.weight_map[key]).get_slice(key)
        rows = []
        for tid in token_ids.tolist():
            r = sl[int(tid)]
            self.bytes_read_ssd_logical += r.numel() * r.element_size()
            rows.append(r)
        return torch.stack(rows, dim=0)

    def get_lm_head_candidates(self, candidate_ids: torch.Tensor) -> torch.Tensor:
        key = "lm_head.weight"
        sl = self._handle(self.weight_map[key]).get_slice(key)
        rows = []
        for tid in candidate_ids.tolist():
            r = sl[int(tid)]
            self.bytes_read_ssd_logical += r.numel() * r.element_size()
            rows.append(r)
        return torch.stack(rows, dim=0)

    def release_vram_weights(self) -> None:
        self.vram_dense.clear()
        self.vram_dense_used_bytes = 0

    def close(self) -> None:
        self.release_vram_weights()
        self.ram_dense.clear()
        self.ram_dense_used_bytes = 0
        self.expert_cache.clear()
        self.expert_used_bytes = 0
        self.handles.clear()


class TierHybridEngine:
    """Drama 3 Tiered Hybrid Engine for Experiment 1."""

    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        vram_dense_mb: int = 0,
        ram_dense_pin: bool = False,
        cpu_tower: bool = False,
        cpu_dense_overflow: bool = False,
        expert_cache_mb: int = 0,
        expert_cache_mode: str = "fp8_gpu",
        expert_policy: str = "lfu",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.cpu_tower = cpu_tower
        self.cpu_dense_overflow = cpu_dense_overflow
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.tc = self.config["text_config"]
        self.ad = self.config["audio_decoder_config"]
        self.eos_token_id = int(self.config["eos_token_id"])
        self.semantic_start_id = int(self.config["semantic_start_token_id"])
        self.semantic_end_id = int(self.config["semantic_end_token_id"])
        self.codebook_size = int(self.ad["vocab_size"])
        self.num_codebooks = int(self.ad["num_codebooks"])
        self.backbone_cb_count = int(self.ad["vq_backbone_codebooks"])

        self.candidate_ids_cpu = torch.tensor(
            sorted({self.eos_token_id, *range(self.semantic_start_id, self.semantic_end_id + 1)}),
            dtype=torch.int64,
        )
        self.candidate_ids = self.candidate_ids_cpu.to(self.device)
        self.mgr = TieredCheckpointManager(
            self.model_dir,
            device=self.device,
            vram_dense_mb=vram_dense_mb,
            ram_dense_pin=ram_dense_pin,
            expert_cache_mb=expert_cache_mb,
            expert_cache_mode=expert_cache_mode,
            expert_policy=expert_policy,
        )
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        b_rot_dim = int(self.tc["head_dim"] * self.tc["rope_parameters"]["partial_rotary_factor"])
        b_theta = float(self.tc["rope_parameters"]["rope_theta"])
        self.backbone_inv_freq = (
            1.0 / (b_theta ** (torch.arange(0, b_rot_dim, 2, dtype=torch.float32) / b_rot_dim))
        ).to(self.device)

        t_rot_dim = int(self.ad["head_dim"] * self.ad["rotary_percent"])
        t_theta = float(self.ad["rope_base"])
        tower_dev = torch.device("cpu") if cpu_tower else self.device
        self.tower_inv_freq = (
            1.0 / (t_theta ** (torch.arange(0, t_rot_dim, 2, dtype=torch.float32) / t_rot_dim))
        ).to(tower_dev)

        self.lm_head_cand = self.mgr.get_lm_head_candidates(self.candidate_ids_cpu).to(self.device)
        cb_emb_cpu = self.mgr.get_dense_cpu("audio_decoder.codebook_embeddings.weight")
        # Keep codebook embeddings on GPU too if ~160 MiB fits, or on CPU
        if cpu_tower:
            self.codebook_embeddings_cpu = cb_emb_cpu
            self.codebook_embeddings_gpu = cb_emb_cpu.to(self.device)
        else:
            self.codebook_embeddings_cpu = None
            self.codebook_embeddings_gpu = self.mgr.get_dense_gpu("audio_decoder.codebook_embeddings.weight", allow_vram_pin=True)
        self.cb_offsets_gpu = torch.arange(self.num_codebooks, device=self.device) * self.codebook_size
        self.cb_offsets_cpu = torch.arange(self.num_codebooks, device="cpu") * self.codebook_size

    def _backbone_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions[None, :, None].float() * self.backbone_inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1).to(self.dtype), emb.sin().unsqueeze(1).to(self.dtype)

    def _tower_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = positions.unsqueeze(-1).float() * self.tower_inv_freq.unsqueeze(0)
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    def build_prompt_rows(self, text: str) -> torch.Tensor:
        return Drama3Engine.build_prompt_rows(self, text)

    def _is_semantic(self, token_ids: torch.Tensor) -> torch.Tensor:
        return (token_ids >= self.semantic_start_id) & (token_ids <= self.semantic_end_id)

    def _embed_backbone(self, frames: torch.Tensor) -> torch.Tensor:
        text_emb = self.mgr.to_gpu_tracked(self.mgr.get_embedding_rows(frames[:, 0].cpu())).to(self.dtype)
        cb_rows = frames[:, 2 : 2 + self.backbone_cb_count].clamp(0, self.codebook_size - 1) + self.cb_offsets_gpu[1 : 1 + self.backbone_cb_count]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_gpu, mode="sum")
        mixed = (text_emb + cb_emb.to(self.dtype)) * (1.0 / math.sqrt(1.0 + self.backbone_cb_count))
        return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), mixed, text_emb)

    def _shared_input(self, frames: torch.Tensor, on_cpu: bool = False) -> torch.Tensor:
        start = 1 + self.backbone_cb_count
        if on_cpu:
            f_cpu = frames.cpu()
            cb_rows = f_cpu[:, 1 + start : 1 + self.num_codebooks].clamp(0, self.codebook_size - 1) + self.cb_offsets_cpu[start : self.num_codebooks]
            cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_cpu, mode="sum")
            return torch.where(self._is_semantic(f_cpu[:, 0]).unsqueeze(-1), cb_emb, 0.0)
        cb_rows = frames[:, 1 + start : 1 + self.num_codebooks].clamp(0, self.codebook_size - 1) + self.cb_offsets_gpu[start : self.num_codebooks]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_gpu, mode="sum")
        return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), cb_emb, 0.0)

    def _dense_linear(self, x_gpu: torch.Tensor, name: str, seq_len: int) -> torch.Tensor:
        """Compute F.linear using VRAM if pinned, else CPU F.linear when cpu_dense_overflow & M=1."""
        if self.cpu_dense_overflow and seq_len == 1 and not self.mgr.has_vram_dense(name):
            w_cpu = self.mgr.get_dense_cpu(name)
            y_cpu = F.linear(x_gpu.cpu(), w_cpu)
            return y_cpu.to(self.device)
        w_gpu = self.mgr.get_dense_gpu(name, allow_vram_pin=True)
        return F.linear(x_gpu, w_gpu)

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self.mgr.get_dense_gpu(f"{p}.input_layernorm.weight", allow_vram_pin=True)
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            if self.cpu_dense_overflow and seq_len == 1 and not self.mgr.has_vram_dense(f"{p}.linear_attn.in_proj_qkv.weight"):
                # Single GPU->CPU copy for all 4 input projections on CPU!
                h_cpu = h.cpu()
                mixed_qkv = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.linear_attn.in_proj_qkv.weight")).to(self.device).transpose(1, 2)
                z = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.linear_attn.in_proj_z.weight")).to(self.device).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
                b = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.linear_attn.in_proj_b.weight")).to(self.device)
                a = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.linear_attn.in_proj_a.weight")).to(self.device)
                del h_cpu
            else:
                in_qkv = self.mgr.get_dense_gpu(f"{p}.linear_attn.in_proj_qkv.weight", True)
                in_z = self.mgr.get_dense_gpu(f"{p}.linear_attn.in_proj_z.weight", True)
                in_b = self.mgr.get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight", True)
                in_a = self.mgr.get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight", True)
                mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
                z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
                b = F.linear(h, in_b)
                a = F.linear(h, in_a)
                del in_qkv, in_z, in_b, in_a

            conv_w = self.mgr.get_dense_gpu(f"{p}.linear_attn.conv1d.weight", True).squeeze(1)
            dt_bias = self.mgr.get_dense_gpu(f"{p}.linear_attn.dt_bias", True)
            a_log = self.mgr.get_dense_gpu(f"{p}.linear_attn.A_log", True)
            g_norm_w = self.mgr.get_dense_gpu(f"{p}.linear_attn.norm.weight", True)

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
            attn_out = self._dense_linear(core_out, f"{p}.linear_attn.out_proj.weight", seq_len)
            del conv_w, dt_bias, a_log, g_norm_w, mixed_qkv, z, b, a, q, k, v, core_out
        else:
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            if self.cpu_dense_overflow and seq_len == 1 and not self.mgr.has_vram_dense(f"{p}.self_attn.q_proj.weight"):
                h_cpu = h.cpu()
                q_proj = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.self_attn.q_proj.weight")).to(self.device)
                k_proj = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.self_attn.k_proj.weight")).to(self.device)
                v_proj = F.linear(h_cpu, self.mgr.get_dense_cpu(f"{p}.self_attn.v_proj.weight")).to(self.device)
                del h_cpu
            else:
                q_proj = F.linear(h, self.mgr.get_dense_gpu(f"{p}.self_attn.q_proj.weight", True))
                k_proj = F.linear(h, self.mgr.get_dense_gpu(f"{p}.self_attn.k_proj.weight", True))
                v_proj = F.linear(h, self.mgr.get_dense_gpu(f"{p}.self_attn.v_proj.weight", True))

            qn_w = self.mgr.get_dense_gpu(f"{p}.self_attn.q_norm.weight", True)
            kn_w = self.mgr.get_dense_gpu(f"{p}.self_attn.k_norm.weight", True)
            q_states, gate = torch.chunk(q_proj.view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(k_proj.view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = v_proj.view(bsz, seq_len, n_kv, hd).transpose(1, 2)

            cos, sin = self._backbone_rope(positions)
            q_states, k_states = apply_partial_rope_neox(q_states, k_states, cos, sin)
            if lid in state.backbone_kv:
                prev_k, prev_v = state.backbone_kv[lid]
                k_states = torch.cat([prev_k, k_states], dim=2)
                v_states = torch.cat([prev_v, v_states], dim=2)
            state.backbone_kv[lid] = (k_states, v_states)

            k_rep = k_states.repeat_interleave(n_heads // n_kv, dim=1)
            v_rep = v_states.repeat_interleave(n_heads // n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=(seq_len > 1))
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
            attn_out = self._dense_linear(attn_out, f"{p}.self_attn.o_proj.weight", seq_len)
            del qn_w, kn_w, q_proj, k_proj, v_proj, q_states, k_states, v_states, k_rep, v_rep, gate

        x = residual + attn_out
        del residual, attn_out

        post_norm_w = self.mgr.get_dense_gpu(f"{p}.post_attention_layernorm.weight", True)
        residual = x
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        del post_norm_w

        gate_w = self.mgr.get_dense_gpu(f"{p}.mlp.gate.weight", True)
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
        del gate_w, router_probs

        if self.cpu_dense_overflow and seq_len == 1 and not self.mgr.has_vram_dense(f"{p}.mlp.shared_expert.gate_proj.weight"):
            hm_cpu = h_mlp.cpu()
            se_out_cpu = F.sigmoid(F.linear(hm_cpu, self.mgr.get_dense_cpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
                F.silu(F.linear(hm_cpu, self.mgr.get_dense_cpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
                * F.linear(hm_cpu, self.mgr.get_dense_cpu(f"{p}.mlp.shared_expert.up_proj.weight")),
                self.mgr.get_dense_cpu(f"{p}.mlp.shared_expert.down_proj.weight"),
            )
            se_out = se_out_cpu.to(self.device)
            del hm_cpu, se_out_cpu
        else:
            se_g_w = self.mgr.get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight", True)
            se_u_w = self.mgr.get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight", True)
            se_d_w = self.mgr.get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight", True)
            se_gate_w = self.mgr.get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight", True)
            se_out = F.sigmoid(F.linear(h_mlp, se_gate_w)) * F.linear(
                F.silu(F.linear(h_mlp, se_g_w)) * F.linear(h_mlp, se_u_w), se_d_w
            )
            del se_g_w, se_u_w, se_d_w, se_gate_w

        exp_acc = torch.zeros_like(h_mlp)
        expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
        hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()

        # Copy h_mlp to CPU once if any expert hits on CPU BF16 cache
        h_mlp_cpu = h_mlp.cpu() if (self.mgr.expert_cache_mode == "bf16_cpu" and seq_len == 1 and self.mgr.expert_cache_bytes_limit > 0) else None

        for eid in hit_experts:
            k_pos, tok_idx = torch.where(expert_mask[eid])
            ep = f"{p}.mlp.experts.{eid}"
            is_hit, tup = self.mgr.get_expert_fp8(ep)
            if is_hit and self.mgr.expert_cache_mode == "bf16_cpu":
                wg_c, wu_c, wd_c = tup
                if seq_len == 1 and h_mlp_cpu is not None:
                    cur_out = F.linear(F.silu(F.linear(h_mlp_cpu, wg_c)) * F.linear(h_mlp_cpu, wu_c), wd_c)
                    cur_out = cur_out.to(self.device) * top_w[tok_idx, k_pos, None]
                    exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                    continue
                else:
                    wg = self.mgr.to_gpu_tracked(wg_c)
                    wu = self.mgr.to_gpu_tracked(wu_c)
                    wd = self.mgr.to_gpu_tracked(wd_c)
            else:
                gw_c, gs_c, uw_c, us_c, dw_c, ds_c = tup
                wg = dequantize_fp8_blockwise(self.mgr.to_gpu_tracked(gw_c), self.mgr.to_gpu_tracked(gs_c))
                wu = dequantize_fp8_blockwise(self.mgr.to_gpu_tracked(uw_c), self.mgr.to_gpu_tracked(us_c))
                wd = dequantize_fp8_blockwise(self.mgr.to_gpu_tracked(dw_c), self.mgr.to_gpu_tracked(ds_c))
                if not is_hit and self.mgr.expert_cache_mode == "bf16_cpu" and self.mgr.expert_cache_bytes_limit > 0:
                    # Insert pre-dequantized BF16 expert into CPU RAM cache (D2H 6 MiB, once per cold miss)
                    self.mgr.insert_expert_bf16_cpu(ep, wg.cpu(), wu.cpu(), wd.cpu())

            cur_in = h_mlp[tok_idx]
            cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
            cur_out = cur_out * top_w[tok_idx, k_pos, None]
            exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
            del wg, wu, wd, cur_out

        return residual + (exp_acc + se_out).view_as(residual)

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

        def _get_w(key: str) -> torch.Tensor:
            if self.cpu_tower:
                return self.mgr.get_dense_cpu(key)
            return self.mgr.get_dense_gpu(key, allow_vram_pin=True)

        tok_emb_w = _get_w(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if not self.cpu_tower:
            del tok_emb_w
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)

        enorm_w = _get_w(f"{prefix}.enorm.weight")
        hnorm_w = _get_w(f"{prefix}.hnorm.weight")
        eh_w = _get_w(f"{prefix}.eh_proj.weight")
        mixed = F.linear(
            torch.cat([rms_norm_zero_centered(emb, enorm_w, eps), rms_norm_zero_centered(hidden_states, hnorm_w, eps)], dim=-1),
            eh_w,
        )

        in_norm_w = _get_w(f"{prefix}.transformer_layer.attention_norm.weight")
        normed_in = rms_norm_zero_centered(mixed, in_norm_w, eps)

        wqkv_w = _get_w(f"{prefix}.transformer_layer.attention.wqkv.weight")
        wo_w = _get_w(f"{prefix}.transformer_layer.attention.wo.weight")
        qn_w = _get_w(f"{prefix}.transformer_layer.attention.q_norm.weight")
        kn_w = _get_w(f"{prefix}.transformer_layer.attention.k_norm.weight")

        q, gate, k, v = F.linear(normed_in, wqkv_w).split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), qn_w, eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), kn_w, eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b = q.transpose(0, 1).unsqueeze(0)
        k_b = k.transpose(0, 1).unsqueeze(0)
        v_b = v.transpose(0, 1).unsqueeze(0)
        if layer_idx in state.tower_kv:
            pk, pv = state.tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        state.tower_kv[layer_idx] = (k_b, v_b)

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = F.linear(attended * torch.sigmoid(gate), wo_w)

        res1 = mixed + attn_out
        ffn_norm_w = _get_w(f"{prefix}.transformer_layer.ffn_norm.weight")
        ffn_in = rms_norm_zero_centered(res1, ffn_norm_w, eps)

        w1 = _get_w(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = _get_w(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = _get_w(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        mlp_out = F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)

        res2 = res1 + mlp_out
        fin_norm_w = _get_w(f"{prefix}.final_layernorm.weight")
        return rms_norm_zero_centered(res2, fin_norm_w, eps)

    @torch.no_grad()
    def forward_backbone(self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        x = self._embed_backbone(frames).unsqueeze(0)
        for lid in range(self.tc["num_hidden_layers"]):
            x = self._run_backbone_layer(lid, x, positions, state)
        norm_w = self.mgr.get_dense_gpu("model.language_model.norm.weight", allow_vram_pin=True)
        return rms_norm_zero_centered(x.squeeze(0), norm_w, float(self.tc["rms_norm_eps"]))

    @torch.no_grad()
    def prefill_tower(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, input_frames: torch.Tensor, next_frames: torch.Tensor, state: Drama3State
    ) -> None:
        if hidden_states.shape[0] == 0:
            return
        if self.cpu_tower:
            h = hidden_states.cpu()
            pos = positions.cpu()
            nf = next_frames.cpu()
            sh_in = self._shared_input(input_frames, on_cpu=True)
        else:
            h = hidden_states
            pos = positions
            nf = next_frames
            sh_in = self._shared_input(input_frames, on_cpu=False)

        label_is_sem = self._is_semantic(nf[:, 0])
        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, nf[:, 1], label_is_sem, sh_in if i == 0 else None, pos, state,
            )
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, nf[:, 1 + r], label_is_sem, None, pos, state,
            )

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
    ) -> torch.Tensor:
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)

        if self.cpu_tower:
            h = hidden_state.cpu()
            pos = position.cpu()
            cb0_d = cb0.cpu()
            main_d = main_tok.cpu()
            label_is_sem = self._is_semantic(main_d)
            sh_in = self._shared_input(input_frame, on_cpu=True)
        else:
            h = hidden_state
            pos = position
            cb0_d = cb0
            label_is_sem = self._is_semantic(main_tok)
            sh_in = self._shared_input(input_frame, on_cpu=False)

        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, cb0_d, label_is_sem, sh_in if i == 0 else None, pos, state,
            )
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, codes[-1], label_is_sem, None, pos, state,
            )
            if self.cpu_tower:
                head_w = self.mgr.get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight")
            else:
                head_w = self.mgr.get_dense_gpu(f"audio_decoder_mtp.heads.{r}.weight", allow_vram_pin=True)
            cb_logits = F.linear(h, head_w)
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))

        if self.cpu_tower:
            return torch.stack([main_tok.cpu(), *codes], dim=-1).to(self.device)
        return torch.stack([main_tok, *codes], dim=-1)


def run_benchmark(args: argparse.Namespace) -> dict:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)

    engine = TierHybridEngine(
        model_dir,
        vram_dense_mb=args.vram_dense_mb,
        ram_dense_pin=bool(args.ram_dense_pin),
        cpu_tower=bool(args.cpu_tower),
        cpu_dense_overflow=bool(args.cpu_dense_overflow),
        expert_cache_mb=args.expert_cache_mb,
        expert_cache_mode=args.expert_cache_mode,
        expert_policy=args.expert_policy,
    )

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

    # Parity tracking if requested
    h_list = [h_all[-1:].detach().cpu()]
    del h_all

    # Reset steady-state decode counters after prefill warmup
    engine.mgr.reset_stats()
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

    dec_stats = {
        "decode_pcie_h2d_mib": engine.mgr.bytes_h2d / (1024 ** 2),
        "decode_h2d_calls": engine.mgr.h2d_calls,
        "decode_ssd_logical_mib": engine.mgr.bytes_read_ssd_logical / (1024 ** 2),
        "decode_nvme_actual_mib": nvme_dec_mib,
        "dense_vram_hits": engine.mgr.dense_vram_hits,
        "dense_ram_hits": engine.mgr.dense_ram_hits,
        "dense_ssd_misses": engine.mgr.dense_ssd_misses,
        "expert_hits": engine.mgr.expert_hits,
        "expert_misses": engine.mgr.expert_misses,
        "expert_hit_rate": engine.mgr.expert_hits / max(1, engine.mgr.expert_hits + engine.mgr.expert_misses),
        "vram_dense_resident_mib": engine.mgr.vram_dense_used_bytes / (1024 ** 2),
        "ram_dense_resident_mib": engine.mgr.ram_dense_used_bytes / (1024 ** 2),
        "expert_ram_resident_mib": engine.mgr.expert_used_bytes / (1024 ** 2),
    }

    # Release decode weights cleanly before DAC vocoder
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.mgr.close()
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
        ref_h = ref["hidden_states"]
        cur_h = torch.cat(h_list, dim=0)
        n_cmp = min(ref_h.shape[0], cur_h.shape[0])
        diff = (ref_h[:n_cmp].float() - cur_h[:n_cmp].float()).abs()
        cos = F.cosine_similarity(ref_h[:n_cmp].float(), cur_h[:n_cmp].float(), dim=-1)
        ref_f = ref["frames"]
        nf = min(ref_f.shape[0], frames_t.shape[0])
        parity = {
            "hidden_compared_steps": int(n_cmp),
            "hidden_step0_max_abs_diff": float(diff[0].max().item()),
            "hidden_step0_cos_sim": float(cos[0].item()),
            "hidden_all_max_abs_diff": float(diff.max().item()),
            "hidden_all_mean_abs_diff": float(diff.mean().item()),
            "hidden_all_min_cos_sim": float(cos.min().item()),
            "frames_compared": int(nf),
            "exact_col0_token_matches": int((ref_f[:nf, 0] == frames_t[:nf, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf] == frames_t[:nf]).sum().item()),
            "total_codebook_entries": int(nf * frames_t.shape[1]),
        }

    total_time = time.perf_counter() - t0
    res = {
        "config": {
            "name": args.name,
            "vram_dense_mb": args.vram_dense_mb,
            "ram_dense_pin": bool(args.ram_dense_pin),
            "cpu_tower": bool(args.cpu_tower),
            "cpu_dense_overflow": bool(args.cpu_dense_overflow),
            "expert_cache_mb": args.expert_cache_mb,
            "expert_cache_mode": args.expert_cache_mode,
            "expert_policy": args.expert_policy,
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
    return res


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
    p.add_argument("--vram-dense-mb", type=int, default=0)
    p.add_argument("--ram-dense-pin", type=int, default=0)
    p.add_argument("--cpu-tower", type=int, default=0)
    p.add_argument("--cpu-dense-overflow", type=int, default=0)
    p.add_argument("--expert-cache-mb", type=int, default=0)
    p.add_argument("--expert-cache-mode", type=str, default="fp8_gpu", choices=["fp8_gpu", "bf16_cpu"])
    p.add_argument("--expert-policy", type=str, default="lfu", choices=["lru", "lfu"])
    p.add_argument("--parity-ref", type=Path, default=None)
    p.add_argument("--skip-vocoder", action="store_true")
    args = p.parse_args()

    res = run_benchmark(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
