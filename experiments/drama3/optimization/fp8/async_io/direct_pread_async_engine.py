"""Experiment 2: Direct `os.preadv()` + Bounded Pinned Staging + Async CUDA Streams & Prefetch.

Builds directly on the winning Experiment 1 configuration (`Step 1B3 / Step 1D`:
all 40 backbone non-expert layers pinned in VRAM, AudioDecoder tower in CPU RAM
and computed on CPU) without modifying `src/inference.py` or Experiment 1 files.

Tests one variable per step:
  - `io_mode="mmap_exp1"`: Reference Experiment 1 (`safe_open.get_tensor` for experts).
  - `io_mode="preadv_sync"`: `os.preadv()` from parsed safetensors offsets into a single
     3.0 MiB pinned CPU staging buffer -> 1-shot H2D copy into 1 GPU buffer (synchronous).
  - `io_mode="preadv_async"`: ThreadPool `os.preadv()` (`io_workers` threads) + bounded
     pinned ring + CUDA `copy_stream` / `default_stream` double-buffered GPU ping-pong slots.
  - `prefetch_k > 0`: Speculatively prefetch top-k experts for Layer L+1 from previous frame's
     routing history during Layer L compute, strictly verified against real router outputs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import struct
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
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

DTYPE_MAP = {
    "BF16": (torch.bfloat16, 2),
    "F32": (torch.float32, 4),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "F16": (torch.float16, 2),
}

# Exact uniform byte layout of every Drama 3 MoE expert across all 40 layers * 256 experts
EXPERT_W_BYTES = 512 * 2048  # 1,048,576
EXPERT_S_BYTES = 4 * 16 * 4  # 256
EXPERT_TOTAL_BYTES = 3 * EXPERT_W_BYTES + 3 * EXPERT_S_BYTES  # 3,146,496 (~3.0007 MiB)


def read_nvme_sectors(dev: str = "nvme0n1") -> int:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[2] == dev:
            return int(parts[5])
    return 0


class ExpertPinnedSlot:
    """Reusable ~3.00 MiB CUDA pinned buffer holding all 6 tensors of one expert contiguously."""

    def __init__(self) -> None:
        self.buf = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, pin_memory=True)
        np_u8 = self.buf.numpy()
        self.mvs = (
            memoryview(np_u8[0 : EXPERT_W_BYTES]),
            memoryview(np_u8[EXPERT_W_BYTES : 2 * EXPERT_W_BYTES]),
            memoryview(np_u8[2 * EXPERT_W_BYTES : 3 * EXPERT_W_BYTES]),
            memoryview(np_u8[3 * EXPERT_W_BYTES : 3 * EXPERT_W_BYTES + EXPERT_S_BYTES]),
            memoryview(np_u8[3 * EXPERT_W_BYTES + EXPERT_S_BYTES : 3 * EXPERT_W_BYTES + 2 * EXPERT_S_BYTES]),
            memoryview(np_u8[3 * EXPERT_W_BYTES + 2 * EXPERT_S_BYTES : EXPERT_TOTAL_BYTES]),
        )


class ExpertGpuSlot:
    """Reusable ~3.00 MiB GPU buffer with pre-bound typed views for one expert."""

    def __init__(self, device: torch.device) -> None:
        self.buf = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, device=device)
        w = EXPERT_W_BYTES
        s = EXPERT_S_BYTES
        self.gw = self.buf[0:w].view(torch.float8_e4m3fn).view(512, 2048)
        self.uw = self.buf[w : 2 * w].view(torch.float8_e4m3fn).view(512, 2048)
        self.dw = self.buf[2 * w : 3 * w].view(torch.float8_e4m3fn).view(2048, 512)
        self.gs = self.buf[3 * w : 3 * w + s].view(torch.float32).view(4, 16)
        self.us = self.buf[3 * w + s : 3 * w + 2 * s].view(torch.float32).view(4, 16)
        self.ds = self.buf[3 * w + 2 * s : EXPERT_TOTAL_BYTES].view(torch.float32).view(16, 4)


class DirectSafetensorsReader:
    """Reads tensors directly via `os.preadv` from parsed safetensors headers (0 extra disk space)."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.fds: dict[str, int] = {}
        self.headers: dict[str, tuple[int, dict]] = {}
        self.tensor_locs: dict[str, tuple[int, int, int, torch.dtype, list[int]]] = {}

        # Open read-only fds and parse 8-byte header lengths + JSON headers (<20 ms startup)
        for shard_name in sorted(set(self.weight_map.values())):
            fpath = self.model_dir / shard_name
            fd = os.open(fpath, os.O_RDONLY)
            self.fds[shard_name] = fd
            hdr_len_bytes = os.pread(fd, 8, 0)
            hlen = struct.unpack("<Q", hdr_len_bytes)[0]
            hdr_json = json.loads(os.pread(fd, hlen, 8))
            data_start = 8 + hlen
            self.headers[shard_name] = (data_start, hdr_json)

        for key, shard_name in self.weight_map.items():
            data_start, hdr_json = self.headers[shard_name]
            meta = hdr_json[key]
            b0, b1 = meta["data_offsets"]
            dt, _ = DTYPE_MAP[meta["dtype"]]
            self.tensor_locs[key] = (self.fds[shard_name], data_start + b0, b1 - b0, dt, meta["shape"])

        # Precompute 6-location tuples for all 40 * 256 MoE experts for fast lookup
        self.expert_locs: dict[str, tuple[tuple[int, int, int], ...]] = {}
        suffixes = (
            "gate_proj.weight",
            "up_proj.weight",
            "down_proj.weight",
            "gate_proj.weight_scale_inv",
            "up_proj.weight_scale_inv",
            "down_proj.weight_scale_inv",
        )
        for lid in range(40):
            for eid in range(256):
                ep = f"model.language_model.layers.{lid}.mlp.experts.{eid}"
                locs = []
                for sfx in suffixes:
                    fd, off, nb, _, _ = self.tensor_locs[f"{ep}.{sfx}"]
                    locs.append((fd, off, nb))
                self.expert_locs[ep] = tuple(locs)

    def read_tensor_cpu(self, name: str) -> torch.Tensor:
        fd, off, nb, dt, shape = self.tensor_locs[name]
        u8 = torch.empty(nb, dtype=torch.uint8)
        mv = memoryview(u8.numpy())
        got = os.preadv(fd, [mv], off)
        if got != nb:
            raise IOError(f"Short preadv for {name}: {got} != {nb}")
        return u8.view(dt).reshape(shape)

    def read_rows_cpu(self, name: str, row_ids: list[int]) -> torch.Tensor:
        fd, off, _, dt, shape = self.tensor_locs[name]
        cols = shape[1]
        esz = torch.empty((), dtype=dt).element_size()
        row_bytes = cols * esz
        out = torch.empty((len(row_ids), cols), dtype=dt)
        out_u8 = out.view(torch.uint8).numpy()
        for i, rid in enumerate(row_ids):
            mv = memoryview(out_u8[i])
            got = os.preadv(fd, [mv], off + int(rid) * row_bytes)
            if got != row_bytes:
                raise IOError(f"Short row preadv for {name}[{rid}]: {got} != {row_bytes}")
        return out

    def read_expert_into_slot(self, ep: str, slot: ExpertPinnedSlot) -> None:
        locs = self.expert_locs[ep]
        for (fd, off, nb), mv in zip(locs, slot.mvs):
            got = os.preadv(fd, [mv], off)
            if got != nb:
                raise IOError(f"Short expert preadv for {ep}: {got} != {nb}")

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


class DirectAsyncDrama3Engine:
    """Experiment 2 Engine built on Step 1B3/1D (VRAM dense backbone + CPU AudioDecoder)."""

    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        vram_dense_mb: int = 2740,
        io_mode: str = "preadv_sync",  # "preadv_sync" | "preadv_async"
        io_workers: int = 4,
        pinned_pool_size: int = 24,
        prefetch_k: int = 0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.io_mode = io_mode
        self.io_workers = io_workers
        self.prefetch_k = prefetch_k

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
        self.reader = DirectSafetensorsReader(self.model_dir)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        self.vram_dense_limit = vram_dense_mb * 1024 * 1024
        self.vram_dense: dict[str, torch.Tensor] = {}
        self.vram_dense_used_bytes = 0
        self.ram_dense: dict[str, torch.Tensor] = {}
        self.ram_dense_used_bytes = 0

        b_rot_dim = int(self.tc["head_dim"] * self.tc["rope_parameters"]["partial_rotary_factor"])
        b_theta = float(self.tc["rope_parameters"]["rope_theta"])
        self.backbone_inv_freq = (
            1.0 / (b_theta ** (torch.arange(0, b_rot_dim, 2, dtype=torch.float32) / b_rot_dim))
        ).to(self.device)

        t_rot_dim = int(self.ad["head_dim"] * self.ad["rotary_percent"])
        t_theta = float(self.ad["rope_base"])
        self.tower_inv_freq = (
            1.0 / (t_theta ** (torch.arange(0, t_rot_dim, 2, dtype=torch.float32) / t_rot_dim))
        ).cpu()

        self.lm_head_cand = self.reader.read_rows_cpu("lm_head.weight", self.candidate_ids_cpu.tolist()).to(self.device)
        cb_emb_cpu = self._get_dense_cpu("audio_decoder.codebook_embeddings.weight")
        self.codebook_embeddings_cpu = cb_emb_cpu
        self.codebook_embeddings_gpu = cb_emb_cpu.to(self.device)
        self.cb_offsets_gpu = torch.arange(self.num_codebooks, device=self.device) * self.codebook_size
        self.cb_offsets_cpu = torch.arange(self.num_codebooks, device="cpu") * self.codebook_size

        # Bounded pinned CPU + GPU staging buffers
        pool_n = 1 if io_mode == "preadv_sync" else max(16, pinned_pool_size)
        self.free_pinned: deque[ExpertPinnedSlot] = deque(ExpertPinnedSlot() for _ in range(pool_n))
        self.total_pinned_bytes = pool_n * EXPERT_TOTAL_BYTES

        n_gpu_slots = 1 if io_mode == "preadv_sync" else 2
        self.gpu_slots = [ExpertGpuSlot(self.device) for _ in range(n_gpu_slots)]
        self.copy_stream = torch.cuda.Stream(device=self.device) if io_mode == "preadv_async" else None
        self.slot_copy_done = [torch.cuda.Event() for _ in range(n_gpu_slots)]
        self.slot_compute_done = [torch.cuda.Event() for _ in range(n_gpu_slots)]
        self.executor = ThreadPoolExecutor(max_workers=io_workers) if io_mode == "preadv_async" else None

        # Cross-layer speculative prefetch state (previous frame top experts per layer)
        self.prev_frame_experts: list[list[int]] = [[] for _ in range(self.tc["num_hidden_layers"])]
        self.cur_frame_experts: list[list[int]] = [[] for _ in range(self.tc["num_hidden_layers"])]
        # (layer_id, eid) -> (Future, ExpertPinnedSlot)
        self.pending_prefetch: dict[tuple[int, int], tuple[Future, ExpertPinnedSlot]] = {}

        self.reset_stats()

    def reset_stats(self) -> None:
        self.bytes_h2d = 0
        self.h2d_calls = 0
        self.bytes_ssd_logical = 0
        self.experts_loaded = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0
        self.prefetch_wasted = 0
        self.prefetch_submitted = 0
        self.expert_io_wait_s = 0.0
        self.expert_compute_enqueue_s = 0.0

    def _get_dense_gpu(self, name: str) -> torch.Tensor:
        if name in self.vram_dense:
            return self.vram_dense[name]
        if name in self.ram_dense:
            t_cpu = self.ram_dense[name]
        else:
            t_cpu = self.reader.read_tensor_cpu(name)
            nb = t_cpu.numel() * t_cpu.element_size()
            if self.vram_dense_used_bytes + nb <= self.vram_dense_limit:
                t_gpu = t_cpu.to(self.device)
                self.bytes_h2d += nb
                self.h2d_calls += 1
                self.vram_dense[name] = t_gpu
                self.vram_dense_used_bytes += nb
                return t_gpu
            self.ram_dense[name] = t_cpu
            self.ram_dense_used_bytes += nb
        nb = t_cpu.numel() * t_cpu.element_size()
        self.bytes_h2d += nb
        self.h2d_calls += 1
        return t_cpu.to(self.device)

    def _get_dense_cpu(self, name: str) -> torch.Tensor:
        if name in self.ram_dense:
            return self.ram_dense[name]
        t_cpu = self.reader.read_tensor_cpu(name)
        self.ram_dense[name] = t_cpu
        self.ram_dense_used_bytes += t_cpu.numel() * t_cpu.element_size()
        return t_cpu

    def _acquire_pinned_slot(self) -> ExpertPinnedSlot:
        if self.free_pinned:
            return self.free_pinned.popleft()
        # Evict oldest unused pending prefetch if pool tight (bounded memory invariant)
        for key in list(self.pending_prefetch.keys()):
            fut, slot = self.pending_prefetch.pop(key)
            fut.result()
            self.prefetch_wasted += 1
            return slot
        raise RuntimeError("Pinned staging pool exhausted")

    def _release_prefetch_for_layer(self, lid: int, keep_set: set[int]) -> dict[int, tuple[Future, ExpertPinnedSlot]]:
        hits: dict[int, tuple[Future, ExpertPinnedSlot]] = {}
        for (p_lid, eid) in list(self.pending_prefetch.keys()):
            if p_lid == lid:
                fut, slot = self.pending_prefetch.pop((p_lid, eid))
                if eid in keep_set:
                    hits[eid] = (fut, slot)
                else:
                    fut.result()
                    self.free_pinned.append(slot)
                    self.prefetch_wasted += 1
        return hits

    def _schedule_next_layer_prefetch(self, next_lid: int) -> None:
        if self.executor is None or self.prefetch_k <= 0 or next_lid >= self.tc["num_hidden_layers"]:
            return
        cands = self.prev_frame_experts[next_lid][: self.prefetch_k]
        for eid in cands:
            if (next_lid, eid) in self.pending_prefetch:
                continue
            if len(self.free_pinned) <= 10:
                # Preserve >=10 slots for active layer compute/DMA
                break
            slot = self.free_pinned.popleft()
            ep = f"model.language_model.layers.{next_lid}.mlp.experts.{eid}"
            fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
            self.pending_prefetch[(next_lid, eid)] = (fut, slot)
            self.prefetch_submitted += 1
            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES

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
        t_cpu = self.reader.read_rows_cpu("model.language_model.embed_tokens.weight", frames[:, 0].cpu().tolist())
        nb = t_cpu.numel() * t_cpu.element_size()
        self.bytes_ssd_logical += nb
        self.bytes_h2d += nb
        self.h2d_calls += 1
        text_emb = t_cpu.to(self.device, dtype=self.dtype)
        cb_rows = frames[:, 2 : 2 + self.backbone_cb_count].clamp(0, self.codebook_size - 1) + self.cb_offsets_gpu[1 : 1 + self.backbone_cb_count]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_gpu, mode="sum")
        mixed = (text_emb + cb_emb.to(self.dtype)) * (1.0 / math.sqrt(1.0 + self.backbone_cb_count))
        return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), mixed, text_emb)

    def _shared_input(self, frames: torch.Tensor) -> torch.Tensor:
        start = 1 + self.backbone_cb_count
        f_cpu = frames.cpu()
        cb_rows = f_cpu[:, 1 + start : 1 + self.num_codebooks].clamp(0, self.codebook_size - 1) + self.cb_offsets_cpu[start : self.num_codebooks]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_cpu, mode="sum")
        return torch.where(self._is_semantic(f_cpu[:, 0]).unsqueeze(-1), cb_emb, 0.0)

    def _execute_experts_sync(
        self, lid: int, p: str, hit_experts: list[int], expert_mask: torch.Tensor, top_w: torch.Tensor, h_mlp: torch.Tensor, exp_acc: torch.Tensor
    ) -> None:
        pin_slot = self.free_pinned[0]
        gpu_slot = self.gpu_slots[0]
        for eid in hit_experts:
            k_pos, tok_idx = torch.where(expert_mask[eid])
            ep = f"{p}.mlp.experts.{eid}"
            t0 = time.perf_counter()
            self.reader.read_expert_into_slot(ep, pin_slot)
            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
            gpu_slot.buf.copy_(pin_slot.buf, non_blocking=False)
            self.bytes_h2d += EXPERT_TOTAL_BYTES
            self.h2d_calls += 1
            self.experts_loaded += 1
            self.expert_io_wait_s += time.perf_counter() - t0

            t1 = time.perf_counter()
            wg = dequantize_fp8_blockwise(gpu_slot.gw, gpu_slot.gs)
            wu = dequantize_fp8_blockwise(gpu_slot.uw, gpu_slot.us)
            wd = dequantize_fp8_blockwise(gpu_slot.dw, gpu_slot.ds)
            cur_in = h_mlp[tok_idx]
            cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
            cur_out = cur_out * top_w[tok_idx, k_pos, None]
            exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
            del wg, wu, wd, cur_out
            self.expert_compute_enqueue_s += time.perf_counter() - t1

    def _execute_experts_async(
        self, lid: int, p: str, hit_experts: list[int], expert_mask: torch.Tensor, top_w: torch.Tensor, h_mlp: torch.Tensor, exp_acc: torch.Tensor, seq_len: int
    ) -> None:
        assert self.executor is not None and self.copy_stream is not None
        if not hit_experts:
            return

        # Verify prefetched experts against real router selection
        hit_set = set(hit_experts)
        prefetched = self._release_prefetch_for_layer(lid, hit_set)

        default_stream = torch.cuda.current_stream(self.device)

        # Process in bounded chunks of <=8 so prefill (up to 150 experts) never exceeds bounded pinned pool
        for c_start in range(0, len(hit_experts), 8):
            chunk_eids = hit_experts[c_start : c_start + 8]
            items: list[tuple[int, Future, ExpertPinnedSlot]] = []
            for eid in chunk_eids:
                if eid in prefetched:
                    fut, slot = prefetched.pop(eid)
                    self.prefetch_hits += 1
                else:
                    slot = self._acquire_pinned_slot()
                    ep = f"{p}.mlp.experts.{eid}"
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                    self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                    self.prefetch_misses += 1
                items.append((eid, fut, slot))

            # Schedule next layer prefetch right after decode layer's real experts are queued
            if seq_len == 1 and self.prefetch_k > 0 and c_start == 0:
                self._schedule_next_layer_prefetch(lid + 1)

            m = len(items)
            used_pins: list[tuple[ExpertPinnedSlot, torch.cuda.Event]] = []

            # Prime GPU slot 0
            t_io = time.perf_counter()
            _, fut0, pin0 = items[0]
            fut0.result()
            self.expert_io_wait_s += time.perf_counter() - t_io
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.slot_compute_done[0])
                self.gpu_slots[0].buf.copy_(pin0.buf, non_blocking=True)
                ev0 = torch.cuda.Event()
                ev0.record(self.copy_stream)
                self.slot_copy_done[0] = ev0
                used_pins.append((pin0, ev0))
            self.bytes_h2d += EXPERT_TOTAL_BYTES
            self.h2d_calls += 1
            self.experts_loaded += 1

            for idx in range(m):
                eid, _, _ = items[idx]
                s_cur = idx % 2
                gslot = self.gpu_slots[s_cur]

                # Queue GPU dequant + expert GEMM on default compute stream
                t_c = time.perf_counter()
                default_stream.wait_event(self.slot_copy_done[s_cur])
                k_pos, tok_idx = torch.where(expert_mask[eid])
                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                cur_in = h_mlp[tok_idx]
                cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                cur_out = cur_out * top_w[tok_idx, k_pos, None]
                exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                del wg, wu, wd, cur_out
                ev_comp = torch.cuda.Event()
                ev_comp.record(default_stream)
                self.slot_compute_done[s_cur] = ev_comp
                self.expert_compute_enqueue_s += time.perf_counter() - t_c

                # Overlapped H2D for idx+1 onto opposite ping-pong GPU slot
                if idx + 1 < m:
                    s_nxt = (idx + 1) % 2
                    _, fut_n, pin_n = items[idx + 1]
                    t_io2 = time.perf_counter()
                    fut_n.result()
                    self.expert_io_wait_s += time.perf_counter() - t_io2
                    with torch.cuda.stream(self.copy_stream):
                        self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                        self.gpu_slots[s_nxt].buf.copy_(pin_n.buf, non_blocking=True)
                        ev_n = torch.cuda.Event()
                        ev_n.record(self.copy_stream)
                        self.slot_copy_done[s_nxt] = ev_n
                        used_pins.append((pin_n, ev_n))
                    self.bytes_h2d += EXPERT_TOTAL_BYTES
                    self.h2d_calls += 1
                    self.experts_loaded += 1

            # Wait only for H2D DMAs before returning pinned slots to free pool
            for pin_s, ev in used_pins:
                ev.synchronize()
                self.free_pinned.append(pin_s)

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
        expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
        hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        if seq_len == 1:
            self.cur_frame_experts[lid] = top_idx[0].tolist()

        if self.io_mode == "preadv_sync":
            self._execute_experts_sync(lid, p, hit_experts, expert_mask, top_w, h_mlp, exp_acc)
        else:
            self._execute_experts_async(lid, p, hit_experts, expert_mask, top_w, h_mlp, exp_acc, seq_len)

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
                    rms_norm_zero_centered(emb, self._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, self._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
                ],
                dim=-1,
            ),
            self._get_dense_cpu(f"{prefix}.eh_proj.weight"),
        )
        normed_in = rms_norm_zero_centered(mixed, self._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        q, gate, k, v = F.linear(normed_in, self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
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
        attn_out = F.linear(attended * torch.sigmoid(gate), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, self._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        w1 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        return rms_norm_zero_centered(res2, self._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

    @torch.no_grad()
    def forward_backbone(self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        x = self._embed_backbone(frames).unsqueeze(0)
        for lid in range(self.tc["num_hidden_layers"]):
            x = self._run_backbone_layer(lid, x, positions, state)
        # Rotate frame expert history after all 40 layers finish
        if frames.shape[0] == 1:
            self.prev_frame_experts = [list(c) for c in self.cur_frame_experts]
        norm_w = self._get_dense_gpu("model.language_model.norm.weight")
        return rms_norm_zero_centered(x.squeeze(0), norm_w, float(self.tc["rms_norm_eps"]))

    @torch.no_grad()
    def prefill_tower(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, input_frames: torch.Tensor, next_frames: torch.Tensor, state: Drama3State
    ) -> None:
        if hidden_states.shape[0] == 0:
            return
        h = hidden_states.cpu()
        pos = positions.cpu()
        nf = next_frames.cpu()
        sh_in = self._shared_input(input_frames)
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

        h = hidden_state.cpu()
        pos = position.cpu()
        cb0_d = cb0.cpu()
        main_d = main_tok.cpu()
        label_is_sem = self._is_semantic(main_d)
        sh_in = self._shared_input(input_frame)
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
            cb_logits = F.linear(h, self._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        return torch.stack([main_d, *codes], dim=-1).to(self.device)

    def close(self) -> None:
        for (fut, slot) in self.pending_prefetch.values():
            fut.result()
            self.free_pinned.append(slot)
        self.pending_prefetch.clear()
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        self.vram_dense.clear()
        self.vram_dense_used_bytes = 0
        self.ram_dense.clear()
        self.ram_dense_used_bytes = 0
        self.gpu_slots.clear()
        self.free_pinned.clear()
        self.reader.close()


def run_benchmark(args: argparse.Namespace) -> dict:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)

    engine = DirectAsyncDrama3Engine(
        model_dir,
        vram_dense_mb=args.vram_dense_mb,
        io_mode=args.io_mode,
        io_workers=args.io_workers,
        pinned_pool_size=args.pinned_pool_size,
        prefetch_k=args.prefetch_k,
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

    h_list = [h_all[-1:].detach().cpu()]
    del h_all

    # Reset counters for steady-state decode telemetry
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
        "prefetch_submitted": engine.prefetch_submitted,
        "prefetch_hits": engine.prefetch_hits,
        "prefetch_misses": engine.prefetch_misses,
        "prefetch_wasted": engine.prefetch_wasted,
        "prefetch_hit_rate": engine.prefetch_hits / max(1, engine.prefetch_hits + engine.prefetch_misses),
        "prefetch_wasted_mib": engine.prefetch_wasted * EXPERT_TOTAL_BYTES / (1024 ** 2),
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
        ref_h = ref["hidden_states"]
        cur_h = torch.cat(h_list, dim=0)
        n_cmp = min(ref_h.shape[0], cur_h.shape[0])
        diff = (ref_h[:n_cmp].float() - cur_h[:n_cmp].float()).abs()
        cos = F.cosine_similarity(ref_h[:n_cmp].float(), cur_h[:n_cmp].float(), dim=-1)
        ref_f = ref["frames"]
        nf_p = min(ref_f.shape[0], frames_t.shape[0])
        parity = {
            "hidden_compared_steps": int(n_cmp),
            "hidden_step0_max_abs_diff": float(diff[0].max().item()),
            "hidden_step0_cos_sim": float(cos[0].item()),
            "hidden_all_max_abs_diff": float(diff.max().item()),
            "hidden_all_mean_abs_diff": float(diff.mean().item()),
            "hidden_all_min_cos_sim": float(cos.min().item()),
            "frames_compared": int(nf_p),
            "exact_col0_token_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        }

    total_time = time.perf_counter() - t0
    steady_times = frame_times[1:] if len(frame_times) > 1 else frame_times
    return {
        "config": {
            "name": args.name,
            "vram_dense_mb": args.vram_dense_mb,
            "io_mode": args.io_mode,
            "io_workers": args.io_workers,
            "pinned_pool_size": args.pinned_pool_size,
            "prefetch_k": args.prefetch_k,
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
    p.add_argument("--io-mode", type=str, default="preadv_sync", choices=["preadv_sync", "preadv_async"])
    p.add_argument("--io-workers", type=int, default=4)
    p.add_argument("--pinned-pool-size", type=int, default=24)
    p.add_argument("--prefetch-k", type=int, default=0)
    p.add_argument("--parity-ref", type=Path, default=None)
    p.add_argument("--skip-vocoder", action="store_true")
    args = p.parse_args()

    res = run_benchmark(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
