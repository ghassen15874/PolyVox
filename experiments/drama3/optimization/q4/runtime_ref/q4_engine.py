"""Isolated W4A16 (GPTQ G=128) Inference Engine for Locally Quantized Experimental Checkpoint.

Strictly isolated inside `experiments/optimization/q4_feasibility/`.
Reuses untouched helper functions from `src/inference.py` and the read-only
`codec.pth` decoder via `load_drama3_codec_exp9`, without modifying any
production engine file, PyShare package, or FP8 baseline.
"""

from __future__ import annotations

import gc
import json
import math
import os
import struct
import sys
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_THIS_DIR / ".triton_cache"))

import soundfile as sf
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from tokenizers import Tokenizer

REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import (
    CODEBOOK_TOP_K,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    Drama3Engine,
    Drama3State,
    apply_partial_rope_interleaved,
    apply_partial_rope_neox,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9


DTYPE_MAP_Q4: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "U8": (torch.uint8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
}

# Exact byte layout of one GPTQ G=128 MoE expert in the local experimental Q4 checkpoint
# gate_proj: [256, 512] I32 + [16, 512] F16  -> 524,288 + 16,384
# up_proj:   [256, 512] I32 + [16, 512] F16  -> 524,288 + 16,384
# down_proj: [64, 2048] I32 + [4, 2048] F16  -> 524,288 + 16,384
Q4_EXPERT_W_BYTES = 256 * 512 * 4  # 524,288 bytes per projection qweight
Q4_EXPERT_S_BYTES = 16 * 512 * 2   # 16,384 bytes per projection scales
Q4_EXPERT_TOTAL_BYTES = 3 * Q4_EXPERT_W_BYTES + 3 * Q4_EXPERT_S_BYTES  # 1,622,016 bytes (~1.5469 MiB)

# Matches Comb17 pool (~480.12 MiB) -> 310 Q4 experts (479.53 MiB)
Q4_COMB17_CAP = 310
Q4_COMB17_QUOTAS: tuple[int, ...] = tuple([0] * 8 + [4] * 8 + [8] * 8 + [12] * 8 + [15] * 6 + [14] * 2)
HARD_VRAM_RESERVED_LIMIT_MIB = 3788.8


@triton.jit
def _w4_gptq_gemv_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    y_ptr,
    N,
    K,
    stride_qwk,
    stride_sck,
    BLOCK_N: tl.constexpr,
):
    """Fused W4A16 symmetric G=128 GEMV: x [K] @ qweight [K//8, N] -> y [N]."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    num_groups = K // 128
    for g in range(num_groups):
        s = tl.load(sc_ptr + g * stride_sck + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        group_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        k_word_base = g * 16
        k_elem_base = g * 128
        for w_idx in tl.static_range(16):
            word = tl.load(qw_ptr + (k_word_base + w_idx) * stride_qwk + offs_n, mask=mask_n, other=0)
            for j in tl.static_range(8):
                xv = tl.load(x_ptr + k_elem_base + w_idx * 8 + j).to(tl.float32)
                nib = (((word >> (4 * j)) & 0xF) - 8).to(tl.float32)
                group_acc += nib * xv
        acc += group_acc * s
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w4_gptq_dequant_kernel(
    qw_ptr,
    sc_ptr,
    out_ptr,
    N,
    K,
    stride_qwk,
    stride_sck,
    stride_on,
    BLOCK_N: tl.constexpr,
):
    """Dequantize GPTQ G=128 qweight [K//8, N] + scales [K//128, N] -> [N, K] BF16."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    s = tl.load(sc_ptr + pid_g * stride_sck + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    k_word_base = pid_g * 16
    k_elem_base = pid_g * 128
    for w_idx in tl.static_range(16):
        word = tl.load(qw_ptr + (k_word_base + w_idx) * stride_qwk + offs_n, mask=mask_n, other=0)
        for j in tl.static_range(8):
            w_val = ((((word >> (4 * j)) & 0xF) - 8).to(tl.float32) * s).to(tl.bfloat16)
            tl.store(out_ptr + offs_n * stride_on + (k_elem_base + w_idx * 8 + j), w_val, mask=mask_n)


def w4_gptq_linear(x: torch.Tensor, qw: torch.Tensor, sc: torch.Tensor, scratch: torch.Tensor | None = None) -> torch.Tensor:
    """Execute symmetric W4A16 G=128 linear layer on 1D/2D/3D activation tensor."""
    n = int(qw.shape[1])
    k = int(qw.shape[0]) * 8
    orig_shape = x.shape
    x2 = x.reshape(-1, k)
    m = int(x2.shape[0])
    if m == 1:
        y = torch.empty((1, n), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(n, 64),)
        _w4_gptq_gemv_kernel[grid](
            x2.view(-1),
            qw,
            sc,
            y.view(-1),
            n,
            k,
            int(qw.stride(0)),
            int(sc.stride(0)),
            BLOCK_N=64,
        )
        return y.reshape(*orig_shape[:-1], n)
    w_bf16 = scratch if (scratch is not None and scratch.shape == (n, k)) else torch.empty((n, k), dtype=x.dtype, device=x.device)
    _w4_gptq_dequant_kernel[(triton.cdiv(n, 64), k // 128)](
        qw,
        sc,
        w_bf16,
        n,
        k,
        int(qw.stride(0)),
        int(sc.stride(0)),
        int(w_bf16.stride(0)),
        BLOCK_N=64,
    )
    return F.linear(x2, w_bf16).reshape(*orig_shape[:-1], n)


class Q4ExpertPinnedSlot:
    """Reusable ~1.55 MiB CUDA pinned buffer holding 6 GPTQ tensors of one expert."""

    def __init__(self) -> None:
        self.buf = torch.empty(Q4_EXPERT_TOTAL_BYTES, dtype=torch.uint8, pin_memory=True)
        np_u8 = self.buf.numpy()
        w = Q4_EXPERT_W_BYTES
        s = Q4_EXPERT_S_BYTES
        self.mvs = (
            memoryview(np_u8[0:w]),
            memoryview(np_u8[w : 2 * w]),
            memoryview(np_u8[2 * w : 3 * w]),
            memoryview(np_u8[3 * w : 3 * w + s]),
            memoryview(np_u8[3 * w + s : 3 * w + 2 * s]),
            memoryview(np_u8[3 * w + 2 * s : Q4_EXPERT_TOTAL_BYTES]),
        )


class Q4ExpertGpuView:
    """Typed GPU views into a single `[Q4_EXPERT_TOTAL_BYTES]` buffer."""

    def __init__(self, row_buf: torch.Tensor) -> None:
        self.buf = row_buf
        w = Q4_EXPERT_W_BYTES
        s = Q4_EXPERT_S_BYTES
        self.gw = row_buf[0:w].view(torch.int32).view(256, 512)
        self.uw = row_buf[w : 2 * w].view(torch.int32).view(256, 512)
        self.dw = row_buf[2 * w : 3 * w].view(torch.int32).view(64, 2048)
        self.gs = row_buf[3 * w : 3 * w + s].view(torch.float16).view(16, 512)
        self.us = row_buf[3 * w + s : 3 * w + 2 * s].view(torch.float16).view(16, 512)
        self.ds = row_buf[3 * w + 2 * s : Q4_EXPERT_TOTAL_BYTES].view(torch.float16).view(4, 2048)


class Q4DirectSafetensorsReader:
    """Direct `os.preadv` reader for the local experimental Q4 safetensors shards."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.fds: dict[str, int] = {}
        self.headers: dict[str, tuple[int, dict]] = {}
        self.tensor_locs: dict[str, tuple[int, int, int, torch.dtype, list[int]]] = {}

        for shard_name in sorted(set(self.weight_map.values())):
            fpath = self.model_dir / shard_name
            fd = os.open(fpath, os.O_RDONLY)
            self.fds[shard_name] = fd
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr_json = json.loads(os.pread(fd, hlen, 8))
            self.headers[shard_name] = (8 + hlen, hdr_json)

        for key, shard_name in self.weight_map.items():
            data_start, hdr_json = self.headers[shard_name]
            meta = hdr_json[key]
            b0, b1 = meta["data_offsets"]
            dt, _ = DTYPE_MAP_Q4[meta["dtype"]]
            self.tensor_locs[key] = (self.fds[shard_name], data_start + b0, b1 - b0, dt, meta["shape"])

        # Order: gw, uw, dw, gs, us, ds; coalesce contiguous reads per fd
        suffixes = (
            "gate_proj.qweight",
            "up_proj.qweight",
            "down_proj.qweight",
            "gate_proj.scales",
            "up_proj.scales",
            "down_proj.scales",
        )
        self.expert_read_plans: dict[str, list[tuple[int, int, int, list[int]]]] = {}
        self.preadv_calls_total: int = 0
        for lid in range(40):
            for eid in range(256):
                ep = f"model.language_model.layers.{lid}.mlp.experts.{eid}"
                locs = []
                for idx_m, sfx in enumerate(suffixes):
                    fd, off, nb, _, _ = self.tensor_locs[f"{ep}.{sfx}"]
                    locs.append((off, fd, nb, idx_m))
                # Sort by (fd, off) and merge adjacent byte ranges into scatter-gather preadv groups
                locs.sort(key=lambda item: (item[1], item[0]))
                plan: list[tuple[int, int, int, list[int]]] = []
                for off, fd, nb, idx_m in locs:
                    if plan and plan[-1][0] == fd and plan[-1][1] + plan[-1][2] == off:
                        _, p_off, p_nb, mlist = plan[-1]
                        plan[-1] = (fd, p_off, p_nb + nb, mlist + [idx_m])
                    else:
                        plan.append((fd, off, nb, [idx_m]))
                self.expert_read_plans[ep] = plan

    def read_tensor_cpu(self, name: str) -> torch.Tensor:
        fd, off, nb, dt, shape = self.tensor_locs[name]
        u8 = torch.empty(nb, dtype=torch.uint8)
        mv = memoryview(u8.numpy())
        got = os.preadv(fd, [mv], off)
        if got != nb:
            raise IOError(f"Short preadv for {name}: {got} != {nb}")
        self.preadv_calls_total += 1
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
            self.preadv_calls_total += 1
        return out

    def read_expert_into_slot(self, ep: str, slot: Q4ExpertPinnedSlot) -> int:
        mvs = slot.mvs
        calls = 0
        for fd, off, total_nb, midxs in self.expert_read_plans[ep]:
            got = os.preadv(fd, [mvs[i] for i in midxs], off)
            if got != total_nb:
                raise IOError(f"Short expert preadv for {ep}: {got} != {total_nb}")
            calls += 1
        return calls

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


class _LayerAdaptiveLFU:
    """Per-layer adaptive LFU cache (`freq_cap=4`, periodic decay, Prefill->AR reset)."""

    def __init__(self, lid: int, slot_ids: list[int], freq_cap: int = 4) -> None:
        self.lid = lid
        self.all_slots = list(slot_ids)
        self.free_slots = list(reversed(slot_ids))
        self.freq_cap = freq_cap
        self.lfu_map: dict[tuple[int, int], int] = {}
        self.freq: Counter[tuple[int, int]] = Counter()
        self.last_used: dict[tuple[int, int], int] = {}
        self._min_victim: tuple[tuple[int, int], int] | None = None

    def clear_state(self) -> None:
        self.lfu_map.clear()
        self.freq.clear()
        self.last_used.clear()
        self._min_victim = None
        self.free_slots = list(reversed(self.all_slots))

    def decay(self) -> None:
        for k in list(self.freq.keys()):
            nv = self.freq[k] // 2
            if nv == 0:
                del self.freq[k]
            else:
                self.freq[k] = nv
        self._min_victim = None

    def lookup(self, key: tuple[int, int], step_counter: int) -> int | None:
        nf = self.freq[key] + 1
        self.freq[key] = self.freq_cap if nf > self.freq_cap else nf
        sid = self.lfu_map.get(key)
        if sid is not None:
            self.last_used[key] = step_counter
            if self._min_victim is not None and key == self._min_victim[0]:
                self._min_victim = None
            return sid
        return None

    def plan_admit(self, key: tuple[int, int]) -> tuple[str, int | None, tuple[int, int] | None]:
        if key in self.lfu_map:
            return ("already", self.lfu_map[key], None)
        if self.free_slots:
            return ("free", self.free_slots.pop(), None)
        if self._min_victim is None:
            v_key = min(self.lfu_map.keys(), key=lambda k: (self.freq.get(k, 0), self.last_used.get(k, 0)))
            self._min_victim = (v_key, self.freq.get(v_key, 0))
        v_key, v_freq = self._min_victim
        if self.freq.get(key, 0) < v_freq:
            return ("reject", None, None)
        sid = self.lfu_map.pop(v_key)
        self._min_victim = None
        return ("evict", sid, v_key)

    def commit_admit(self, key: tuple[int, int], sid: int, step_counter: int) -> None:
        self.lfu_map[key] = sid
        self.last_used[key] = step_counter


class _LayerLRU:
    """Per-layer persistent LRU cache for deep layers `L32..L39`."""

    def __init__(self, lid: int, slot_ids: list[int]) -> None:
        self.lid = lid
        self.all_slots = list(slot_ids)
        self.free_slots = list(reversed(slot_ids))
        self.lru: OrderedDict[tuple[int, int], int] = OrderedDict()

    def clear_state(self) -> None:
        self.lru.clear()
        self.free_slots = list(reversed(self.all_slots))

    def lookup(self, key: tuple[int, int]) -> int | None:
        sid = self.lru.get(key)
        if sid is not None:
            self.lru.move_to_end(key)
            return sid
        return None

    def plan_admit(self, key: tuple[int, int]) -> tuple[str, int | None, tuple[int, int] | None]:
        if key in self.lru:
            return ("already", self.lru[key], None)
        if self.free_slots:
            return ("free", self.free_slots.pop(), None)
        ev_key, sid = self.lru.popitem(last=False)
        return ("evict", sid, ev_key)

    def commit_admit(self, key: tuple[int, int], sid: int) -> None:
        self.lru[key] = sid


class Q4HybridComb17VramCache:
    """Comb17-equivalent VRAM cache scaled to `cap=310` inside `<= 480.12 MiB`."""

    def __init__(
        self,
        device: torch.device,
        quotas: tuple[int, ...] = Q4_COMB17_QUOTAS,
        freq_cap: int = 4,
        decay_every_frames: int = 20,
    ) -> None:
        assert len(quotas) == 40
        self.cap = sum(quotas)
        self.policy = "hybrid_comb17_q4"
        self.device = device
        self.quotas = quotas
        self.freq_cap = freq_cap
        self.decay_every_frames = decay_every_frames
        self.pool: torch.Tensor | None = torch.empty((self.cap, Q4_EXPERT_TOTAL_BYTES), dtype=torch.uint8, device=device)
        self.views: list[Q4ExpertGpuView] = [Q4ExpertGpuView(self.pool[i]) for i in range(self.cap)]
        self._released = False
        self._ar_entered = False
        self.step_counter = 0
        self.resident_map: dict[tuple[int, int], int] = {}
        self.layers: list[_LayerAdaptiveLFU | _LayerLRU | None] = []
        offset = 0
        for lid, q in enumerate(quotas):
            if q <= 0:
                self.layers.append(None)
            else:
                sids = list(range(offset, offset + q))
                if lid < 32:
                    self.layers.append(_LayerAdaptiveLFU(lid, sids, freq_cap=freq_cap))
                else:
                    self.layers.append(_LayerLRU(lid, sids))
                offset += q
        assert offset == self.cap
        self.reset_stats()

    def reset_stats(self) -> None:
        if self.step_counter > 0 and not self._ar_entered:
            self._ar_entered = True
            for lc in self.layers:
                if isinstance(lc, _LayerAdaptiveLFU):
                    for k in list(lc.lfu_map.keys()):
                        self.resident_map.pop(k, None)
                    lc.clear_state()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.admission_rejections = 0
        self.admissions = 0

    def maybe_decay_frame(self, frame_idx: int) -> None:
        if self._released or self.decay_every_frames <= 0:
            return
        if frame_idx > 0 and frame_idx % self.decay_every_frames == 0:
            for lc in self.layers:
                if isinstance(lc, _LayerAdaptiveLFU):
                    lc.decay()

    def lookup(self, key: tuple[int, int]) -> Q4ExpertGpuView | None:
        if self._released:
            raise RuntimeError("Q4HybridComb17VramCache.lookup() called after release()!")
        self.step_counter += 1
        lc = self.layers[key[0]]
        if lc is None:
            self.misses += 1
            return None
        sid = lc.lookup(key, self.step_counter) if isinstance(lc, _LayerAdaptiveLFU) else lc.lookup(key)
        if sid is not None:
            self.hits += 1
            return self.views[sid]
        self.misses += 1
        return None

    def maybe_admit(self, key: tuple[int, int], src_gpu_buf: torch.Tensor) -> None:
        if self._released:
            raise RuntimeError("Q4HybridComb17VramCache.maybe_admit() called after release()!")
        lc = self.layers[key[0]]
        if lc is None:
            self.admission_rejections += 1
            return
        action, sid, ev_key = lc.plan_admit(key)
        if action == "already":
            return
        if action == "reject":
            self.admission_rejections += 1
            return
        assert sid is not None
        if action == "evict":
            assert ev_key is not None
            self.resident_map.pop(ev_key, None)
            self.evictions += 1
        self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)
        if isinstance(lc, _LayerAdaptiveLFU):
            lc.commit_admit(key, sid, self.step_counter)
        else:
            lc.commit_admit(key, sid)
        self.resident_map[key] = sid
        self.admissions += 1

    def resident_count(self) -> int:
        return len(self.resident_map)

    def release(self) -> None:
        self._released = True
        self.resident_map.clear()
        for lc in self.layers:
            if lc is not None:
                lc.clear_state()
        self.views.clear()
        self.pool = None


class Exp23Q4Engine:
    """Isolated W4A16 (GPTQ G=128) DRAMA 3 runtime matching PromotedDrama3Engine architecture."""

    def __init__(
        self,
        model_dir: Path,
        codec_path: Path,
        device: str = "cuda:0",
        io_workers: int = 4,
        pinned_pool_size: int = 24,
        cache_quotas: tuple[int, ...] = Q4_COMB17_QUOTAS,
        vram_dense_mb: int = 1600,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.codec_path = Path(codec_path)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.io_workers = io_workers
        self._closed = False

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
        self.reader = Q4DirectSafetensorsReader(self.model_dir)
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

        self.n_miss_slots = max(8, int(self.tc["num_experts_per_tok"]))
        pool_n = max(16, pinned_pool_size)
        self.free_pinned: deque[Q4ExpertPinnedSlot] = deque(Q4ExpertPinnedSlot() for _ in range(pool_n))
        self._total_pinned_pool = pool_n
        self.total_pinned_bytes = pool_n * Q4_EXPERT_TOTAL_BYTES

        self.gpu_slots = [Q4ExpertGpuView(torch.empty(Q4_EXPERT_TOTAL_BYTES, dtype=torch.uint8, device=self.device)) for _ in range(self.n_miss_slots)]
        self.copy_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
        self.slot_copy_done = [torch.cuda.Event() for _ in range(self.n_miss_slots)]
        self.slot_compute_done = [torch.cuda.Event() for _ in range(self.n_miss_slots)]
        self._pin_state: dict[int, list] = {
            id(slot): [torch.cuda.Event(enable_timing=False), False] for slot in self.free_pinned
        }
        self.executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=io_workers)

        self.vram_cache = Q4HybridComb17VramCache(device=self.device, quotas=cache_quotas)
        self.exp_slots_buf = torch.empty(
            (int(self.tc["num_experts_per_tok"]), int(self.tc["hidden_size"])),
            dtype=self.dtype,
            device=self.device,
        )
        # Reusable Prefill dequant scratch for dense/expert tensors
        self._prefill_scratch = torch.empty((8192, 2048), dtype=self.dtype, device=self.device)

        self._cur_decode_pos: int | None = None
        self.expert_preadv_calls = 0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.bytes_h2d = 0
        self.h2d_calls = 0
        self.bytes_ssd_logical = 0
        self.experts_loaded = 0
        self.expert_preadv_calls = 0
        self.expert_io_wait_s = 0.0
        self.expert_compute_enqueue_s = 0.0
        self.audio_decoder_s = 0.0
        self.reader.preadv_calls_total = 0

    def check_vram_guard(self, tag: str) -> float:
        res_mib = torch.cuda.memory_reserved(self.device) / (1024 ** 2)
        if res_mib >= HARD_VRAM_RESERVED_LIMIT_MIB:
            raise RuntimeError(
                f"HARD VRAM GUARD TRIGGERED at {tag}: reserved={res_mib:.1f} MiB >= {HARD_VRAM_RESERVED_LIMIT_MIB:.1f} MiB"
            )
        return res_mib

    def _get_dense_gpu(self, name: str) -> torch.Tensor:
        if name in self.vram_dense:
            return self.vram_dense[name]
        t_cpu = self.ram_dense[name] if name in self.ram_dense else self.reader.read_tensor_cpu(name)
        nb = t_cpu.numel() * t_cpu.element_size()
        self.bytes_h2d += nb
        self.h2d_calls += 1
        t_gpu = t_cpu.to(self.device)
        if self.vram_dense_used_bytes + nb <= self.vram_dense_limit:
            self.vram_dense[name] = t_gpu
            self.vram_dense_used_bytes += nb
            return t_gpu
        if name not in self.ram_dense:
            self.ram_dense[name] = t_cpu
            self.ram_dense_used_bytes += nb
        return t_gpu

    def _get_dense_cpu(self, name: str) -> torch.Tensor:
        if name in self.ram_dense:
            return self.ram_dense[name]
        t_cpu = self.reader.read_tensor_cpu(name)
        self.ram_dense[name] = t_cpu
        self.ram_dense_used_bytes += t_cpu.numel() * t_cpu.element_size()
        return t_cpu

    def _q4_dense_linear(self, x: torch.Tensor, base: str) -> torch.Tensor:
        qw = self._get_dense_gpu(f"{base}.qweight")
        sc = self._get_dense_gpu(f"{base}.scales")
        n = int(qw.shape[1])
        k = int(qw.shape[0]) * 8
        scratch = self._prefill_scratch.view(-1)[: n * k].view(n, k) if (x.shape[0] * x.shape[1] if x.ndim == 3 else x.shape[0]) > 1 else None
        return w4_gptq_linear(x, qw, sc, scratch=scratch)

    def _run_q4_expert(
        self,
        x: torch.Tensor,
        gw: torch.Tensor,
        gs: torch.Tensor,
        uw: torch.Tensor,
        us: torch.Tensor,
        dw: torch.Tensor,
        ds: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[0] == 1:
            g = w4_gptq_linear(x, gw, gs)
            u = w4_gptq_linear(x, uw, us)
            return w4_gptq_linear(F.silu(g) * u, dw, ds)
        s512 = self._prefill_scratch.view(-1)[: 512 * 2048].view(512, 2048)
        g = w4_gptq_linear(x, gw, gs, scratch=s512)
        u = w4_gptq_linear(x, uw, us, scratch=s512)
        s2048 = self._prefill_scratch.view(-1)[: 2048 * 512].view(2048, 512)
        return w4_gptq_linear(F.silu(g) * u, dw, ds, scratch=s2048)

    def _try_acquire_ready_pinned_nonblocking(self) -> Q4ExpertPinnedSlot | None:
        for _ in range(len(self.free_pinned)):
            slot = self.free_pinned[0]
            st = self._pin_state[id(slot)]
            if (not st[1]) or st[0].query():
                self.free_pinned.popleft()
                st[1] = False
                return slot
            self.free_pinned.rotate(-1)
        return None

    def _acquire_pinned_slot_syncfree(self) -> Q4ExpertPinnedSlot:
        slot = self.free_pinned.popleft()
        st = self._pin_state[id(slot)]
        if st[1]:
            ev: torch.cuda.Event = st[0]
            if not ev.query():
                ev.synchronize()
            st[1] = False
        return slot

    def _mark_pinned_slot_pending_copy(self, slot: Q4ExpertPinnedSlot) -> None:
        st = self._pin_state[id(slot)]
        st[0].record(self.copy_stream)
        st[1] = True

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
            pos_gt0 = (self._cur_decode_pos > 0) if (seq_len == 1 and self._cur_decode_pos is not None) else (seq_len == 1 and int(positions[0].item()) > 0)
            if seq_len == 1 and pos_gt0:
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
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=(seq_len > 1))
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

        if seq_len == 1:
            eids = top_idx[0].tolist()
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

            miss_items: list[tuple[int, int, Future, Q4ExpertPinnedSlot]] = []
            for k_pos, eid in miss_eids:
                pin_s = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                try:
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, pin_s)
                except BaseException:
                    self.free_pinned.append(pin_s)
                    raise
                self.bytes_ssd_logical += Q4_EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, pin_s))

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
                        for idx in sorted(pending.pop(f) for f in done):
                            k_pos, eid, fut, pin_slot = miss_items[idx]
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
        else:
            expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
            hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            chunk_sz = self.n_miss_slots
            chunks = [hit_experts[c_start : c_start + chunk_sz] for c_start in range(0, len(hit_experts), chunk_sz)]
            resident_keys = self.vram_cache.resident_map
            plan: deque[tuple[int, int]] = deque(
                (ci, eid)
                for ci, chunk_eids in enumerate(chunks)
                for eid in chunk_eids
                if (lid, eid) not in resident_keys
            )
            owned_slots: dict[int, tuple[Q4ExpertPinnedSlot, Future | None]] = {}
            prefetched: dict[tuple[int, int], tuple[Future, Q4ExpertPinnedSlot]] = {}
            pool_cap = self._total_pinned_pool
            eff_pool_cap = min(pool_cap, chunk_sz) if any((lid, eid) in resident_keys for eid in hit_experts) else pool_cap

            def release_slot_once(pin_s: Q4ExpertPinnedSlot) -> None:
                owned_slots.pop(id(pin_s), None)
                self.free_pinned.append(pin_s)

            def submit_prefetch(ci: int, eid: int, blocking: bool) -> bool:
                if (ci, eid) in prefetched:
                    return True
                slot = self._acquire_pinned_slot_syncfree() if blocking else self._try_acquire_ready_pinned_nonblocking()
                if slot is None:
                    return False
                ep = f"{p}.mlp.experts.{eid}"
                try:
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                except BaseException:
                    self.free_pinned.append(slot)
                    raise
                owned_slots[id(slot)] = (slot, fut)
                self.bytes_ssd_logical += Q4_EXPERT_TOTAL_BYTES
                prefetched[(ci, eid)] = (fut, slot)
                return True

            def pump_lookahead(cur_ci: int) -> None:
                while plan and len(owned_slots) < eff_pool_cap:
                    next_ci, next_eid = plan[0]
                    if not submit_prefetch(next_ci, next_eid, blocking=(next_ci <= cur_ci)):
                        break
                    plan.popleft()

            try:
                for ci, chunk_eids in enumerate(chunks):
                    pump_lookahead(ci)
                    cached_p = []
                    miss_p = []
                    for eid in chunk_eids:
                        view = self.vram_cache.lookup((lid, eid))
                        if view is not None:
                            cached_p.append((eid, view))
                            leftover = prefetched.pop((ci, eid), None)
                            if leftover is not None:
                                f_left, s_left = leftover
                                if not f_left.cancel():
                                    try:
                                        f_left.result()
                                    except BaseException:
                                        pass
                                release_slot_once(s_left)
                        else:
                            pf_item = prefetched.pop((ci, eid), None)
                            if pf_item is None:
                                if (ci, eid) in plan:
                                    plan.remove((ci, eid))
                                submit_prefetch(ci, eid, blocking=True)
                                pf_item = prefetched.pop((ci, eid))
                            miss_p.append((eid, pf_item[0], pf_item[1]))

                    pump_lookahead(ci)

                    for eid, view in cached_p:
                        k_pos_t, tok_idx = torch.where(expert_mask[eid])
                        cur_out = self._run_q4_expert(h_mlp[tok_idx], view.gw, view.gs, view.uw, view.us, view.dw, view.ds)
                        exp_acc.index_add_(0, tok_idx, (cur_out * top_w[tok_idx, k_pos_t, None]).to(exp_acc.dtype))

                    m = len(miss_p)
                    if m > 0:
                        pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                        chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m
                        while pending_p:
                            t_io = time.perf_counter()
                            done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                            self.expert_io_wait_s += time.perf_counter() - t_io
                            for idx in sorted(pending_p.pop(f) for f in done_p):
                                eid, fut, pin_slot = miss_p[idx]
                                self.expert_preadv_calls += int(fut.result())
                                if id(pin_slot) in owned_slots:
                                    owned_slots[id(pin_slot)] = (pin_slot, None)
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
                                k_pos_t, tok_idx = torch.where(expert_mask[eid])
                                cur_out = self._run_q4_expert(h_mlp[tok_idx], gslot.gw, gslot.gs, gslot.uw, gslot.us, gslot.dw, gslot.ds)
                                chunk_outs[idx] = (tok_idx, (cur_out * top_w[tok_idx, k_pos_t, None]).to(exp_acc.dtype))
                            if plan and len(owned_slots) < eff_pool_cap:
                                pump_lookahead(ci)

                        for idx in range(m):
                            eid, _, pin_s = miss_p[idx]
                            tok_idx, co_t = chunk_outs[idx]  # type: ignore[misc]
                            exp_acc.index_add_(0, tok_idx, co_t)
                            self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                            self.slot_compute_done[idx].record(default_stream)
                            release_slot_once(pin_s)
                        del chunk_outs
            finally:
                for _, (f_rem, s_rem) in prefetched.items():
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

        return residual + (exp_acc + se_out).view_as(residual)

    @torch.no_grad()
    def forward_backbone(self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State, pos_int: int | None = None) -> torch.Tensor:
        self._cur_decode_pos = pos_int
        try:
            x = self._embed_backbone(frames).unsqueeze(0)
            for lid in range(self.tc["num_hidden_layers"]):
                x = self._run_backbone_layer(lid, x, positions, state)
            norm_w = self._get_dense_gpu("model.language_model.norm.weight")
            return rms_norm_zero_centered(x.squeeze(0), norm_w, float(self.tc["rms_norm_eps"]))
        finally:
            self._cur_decode_pos = None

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
        pos_int: int | None = None,
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)

        h = hidden_state.cpu()
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu") if pos_int is not None else position.cpu()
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
        res = torch.stack([main_d, *codes], dim=-1).to(self.device)
        self.audio_decoder_s += time.perf_counter() - t0
        return res

    @torch.no_grad()
    def generate(
        self,
        text: str,
        out_wav: Path,
        max_new_frames: int = 200,
        temperature: float = 0.85,
        top_k: int = 0,
        top_p: float = 0.9,
        seed: int | None = 42,
        dac_device: str | torch.device | None = None,
    ) -> dict:
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        t0 = time.perf_counter()
        prompt_rows = self.build_prompt_rows(text).to(self.device)
        n_prompt = int(prompt_rows.shape[0])
        state = Drama3State(self.config, self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

        t_pf0 = time.perf_counter()
        pos_all = torch.arange(n_prompt, dtype=torch.int64, device=self.device)
        h_all = self.forward_backbone(prompt_rows, pos_all, state)
        self.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=self.device)
        cur_frame = self.decode_frame(
            h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, temperature, top_k, top_p, pos_int=n_prompt - 1
        )
        torch.cuda.synchronize(self.device)
        del h_all

        prefill_cache_hits = self.vram_cache.hits
        prefill_cache_misses = self.vram_cache.misses
        prefill_h2d_bytes = self.bytes_h2d
        prefill_ssd_bytes = self.bytes_ssd_logical

        self.reset_stats()
        self.vram_cache.reset_stats()

        t_ar0 = time.perf_counter()
        generated = []
        pos = n_prompt
        for fidx in range(max_new_frames):
            tok_id = int(cur_frame[0, 0].item())
            if tok_id == self.eos_token_id:
                break
            self.vram_cache.maybe_decay_frame(fidx)
            generated.append(cur_frame[0].cpu())
            ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
            p_t = torch.tensor([pos], dtype=torch.int64, device=self.device)
            h_t = self.forward_backbone(cur_frame, p_t, state, pos_int=pos)
            cur_frame = self.decode_frame(
                h_t, p_t, cur_frame, ras_window, state, temperature, top_k, top_p, pos_int=pos
            )
            torch.cuda.synchronize(self.device)
            self.check_vram_guard(f"q4_f{fidx}")
            pos += 1
        ar_s = time.perf_counter() - t_ar0
        natural_eos = int(cur_frame[0, 0].item()) == self.eos_token_id

        ar_hits = self.vram_cache.hits
        ar_misses = self.vram_cache.misses
        ar_h2d_bytes = self.bytes_h2d
        ar_h2d_calls = self.h2d_calls
        ar_ssd_bytes = self.bytes_ssd_logical
        ar_experts_loaded = self.experts_loaded
        ar_expert_preadv_calls = self.expert_preadv_calls
        ar_io_wait_s = self.expert_io_wait_s
        ar_compute_s = self.expert_compute_enqueue_s
        ar_audio_dec_s = self.audio_decoder_s
        ar_resident = self.vram_cache.resident_count()
        ar_evictions = self.vram_cache.evictions
        ar_rejections = self.vram_cache.admission_rejections

        peak_ar_alloc_mib = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
        peak_ar_reserved_mib = torch.cuda.max_memory_reserved(self.device) / (1024.0 ** 2)
        vram_dense_used_mib = self.vram_dense_used_bytes / (1024.0 ** 2)
        ram_dense_used_mib = self.ram_dense_used_bytes / (1024.0 ** 2)

        del state, self.lm_head_cand, self.codebook_embeddings_gpu, self.codebook_embeddings_cpu
        self.close()
        gc.collect()
        torch.cuda.empty_cache()

        frames_t = torch.stack(generated, dim=0)
        decode_device = torch.device(dac_device) if dac_device is not None else self.device
        codes = frames_t[:, 1:].T.unsqueeze(0).to(decode_device)
        t_dac0 = time.perf_counter()
        codec, _, _, _ = load_drama3_codec_exp9(self.codec_path, device=str(decode_device), return_timings=True)
        with torch.no_grad():
            audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
        dac_s = time.perf_counter() - t_dac0
        sr = int(codec.sample_rate)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), audio, sr)
        total_e2e_s = time.perf_counter() - t0

        del codec, codes
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "frames": frames_t,
            "generated_frames": int(frames_t.shape[0]),
            "natural_eos": natural_eos,
            "sample_rate": sr,
            "audio": audio,
            "prefill_s": prefill_s,
            "ar_s": ar_s,
            "dac_s": dac_s,
            "total_generate_e2e_s": total_e2e_s,
            "peak_ar_alloc_mib": peak_ar_alloc_mib,
            "peak_ar_reserved_mib": peak_ar_reserved_mib,
            "cache_cap": self.vram_cache.cap,
            "ar_cache_hits": ar_hits,
            "ar_cache_misses": ar_misses,
            "ar_cache_evictions": ar_evictions,
            "ar_cache_rejections": ar_rejections,
            "ar_cache_resident": ar_resident,
            "ar_h2d_bytes": ar_h2d_bytes,
            "ar_h2d_calls": ar_h2d_calls,
            "ar_ssd_bytes": ar_ssd_bytes,
            "ar_experts_loaded": ar_experts_loaded,
            "ar_expert_preadv_calls": ar_expert_preadv_calls,
            "ar_io_wait_s": ar_io_wait_s,
            "ar_compute_s": ar_compute_s,
            "ar_audio_dec_s": ar_audio_dec_s,
            "prefill_cache_hits": prefill_cache_hits,
            "prefill_cache_misses": prefill_cache_misses,
            "prefill_h2d_bytes": prefill_h2d_bytes,
            "prefill_ssd_bytes": prefill_ssd_bytes,
            "vram_dense_used_mib": vram_dense_used_mib,
            "ram_dense_used_mib": ram_dense_used_mib,
        }

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        if getattr(self, "executor", None) is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        if hasattr(self, "vram_cache"):
            self.vram_cache.release()
        self.vram_dense.clear()
        self.vram_dense_used_bytes = 0
        self.ram_dense.clear()
        self.ram_dense_used_bytes = 0
        self.gpu_slots.clear()
        self.free_pinned.clear()
        self._pin_state.clear()
        self.copy_stream = None
        if hasattr(self, "reader"):
            self.reader.close()
