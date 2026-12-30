"""Promoted Production Backbone Engine (`Comb17` + `Exp 23.1B-2 Coalesced I/O` + `Exp 23.1B-3 Pinned Dense Staging`).

Preserves untouched reference baselines (`src/inference.py`, `src/dac_codec.py`, and all
archived experiment artifacts) while promoting the Exp 23.1B-4 validated engine:
  - Native `io_workers=4`, `pinned_pool_size=24` (`72.02 MiB`), `n_miss_slots=8`, and
    Prefill non-speculative sliding lookahead (`S4_A` + `OOO_W4`).
  - `Comb17` hybrid band-quota cache (`[0, 2, 4, 6, 8]` @ `cache_cap=160` / `480.12 MiB` pool,
    adaptive LFU `freq_cap=4` with frame-20 decay and Prefill->AR reset for `q<8`, persistent LRU at `L32..L39`).
  - Exp 23.1B-2 coalesced `[down, gate, up]` scatter-gather `os.preadv` (`6 -> 2` syscalls/expert).
  - Exp 23.1B-3 bounded `2 x 8 MiB` (`16.00 MiB`) reusable pinned ping-pong staging for
    `_get_dense_gpu` tensors `>= 64 KiB` via dedicated `_dense_copy_stream`.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import (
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
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_S_BYTES,
    EXPERT_TOTAL_BYTES,
    EXPERT_W_BYTES,
    ExpertGpuSlot,
    ExpertPinnedSlot,
)
from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import (
    install_lockless_worker_telemetry,
    reset_lockless_worker_telemetry,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import (
    ContiguousVramExpertView,
    VramCachedAsyncDrama3Engine,
)


def apply_accepted_cpu_runtime() -> None:
    """Apply accepted Exp 11 Candidate A CPU runtime settings before parallel work starts."""
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})




COMB17_LAYER_QUOTAS: tuple[int, ...] = tuple([0] * 8 + [2] * 8 + [4] * 8 + [6] * 8 + [8] * 8)
COMB17_FREQ_CAP: int = 4
COMB17_DECAY_EVERY_FRAMES: int = 20


class _LayerAdaptiveLFU:
    """Per-layer Adaptive LFU (`q < 8`, freq_cap=4, reset on Prefill -> AR)."""

    def __init__(self, lid: int, slot_ids: list[int], freq_cap: int = COMB17_FREQ_CAP) -> None:
        self.lid = lid
        self.cap = len(slot_ids)
        self.freq_cap = freq_cap
        self.all_slots = list(slot_ids)
        self.free_slots = list(reversed(slot_ids))
        self.lfu_map: dict[tuple[int, int], int] = {}
        self.freq: Counter[tuple[int, int]] = Counter()
        self.last_used: dict[tuple[int, int], int] = {}
        self._min_victim: tuple[tuple[int, int], int] | None = None

    def clear_state(self) -> None:
        self.lfu_map.clear()
        self.freq.clear()
        self.last_used.clear()
        self.free_slots = list(reversed(self.all_slots))
        self._min_victim = None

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
            sid = self.free_slots.pop()
            self._min_victim = None
            return ("free", sid, None)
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
    """Per-layer LRU cache (`q >= 8`, L32-L39, preserved warm across Prefill -> AR)."""

    def __init__(self, lid: int, slot_ids: list[int]) -> None:
        self.lid = lid
        self.cap = len(slot_ids)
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
            sid = self.free_slots.pop()
            return ("free", sid, None)
        ev_key, sid = self.lru.popitem(last=False)
        return ("evict", sid, ev_key)

    def commit_admit(self, key: tuple[int, int], sid: int) -> None:
        self.lru[key] = sid


class HybridComb17VramCache:
    """Exp 22 Comb17 per-layer hybrid VRAM cache (`cap = 160`, reuses existing VRAM pool)."""

    def __init__(
        self,
        pool: torch.Tensor,
        views: list[ContiguousVramExpertView],
        device: torch.device,
        quotas: tuple[int, ...] = COMB17_LAYER_QUOTAS,
        freq_cap: int = COMB17_FREQ_CAP,
        decay_every_frames: int = COMB17_DECAY_EVERY_FRAMES,
    ) -> None:
        assert len(quotas) == 40 and sum(quotas) == 160
        assert pool.shape == (160, EXPERT_TOTAL_BYTES) and len(views) == 160
        self.cap = 160
        self.policy = "hybrid_comb17"
        self.device = device
        self.quotas = quotas
        self.freq_cap = freq_cap
        self.decay_every_frames = decay_every_frames

        self.pool: torch.Tensor | None = pool
        self.views: list[ContiguousVramExpertView] = views
        self._released = False
        self._ar_entered = False
        self.step_counter = 0

        self.lfu_map: dict[tuple[int, int], int] = {}
        self.layers: list[_LayerAdaptiveLFU | _LayerLRU | None] = []
        offset = 0
        for lid, q in enumerate(quotas):
            if q <= 0:
                self.layers.append(None)
            elif q < 8:
                sids = list(range(offset, offset + q))
                self.layers.append(_LayerAdaptiveLFU(lid, sids, freq_cap=freq_cap))
                offset += q
            else:
                sids = list(range(offset, offset + q))
                self.layers.append(_LayerLRU(lid, sids))
                offset += q
        assert offset == 160
        self.reset_stats()

    @classmethod
    def from_existing(cls, orig_cache) -> "HybridComb17VramCache":
        pool = orig_cache.pool
        views = list(orig_cache.views)
        device = orig_cache.device
        orig_cache.lru_map.clear()
        orig_cache.lfu_map.clear()
        orig_cache.freq.clear()
        orig_cache.last_used.clear()
        orig_cache.views.clear()
        orig_cache.free_slots.clear()
        orig_cache.pool = None
        return cls(pool=pool, views=views, device=device)

    def reset_stats(self) -> None:
        if self.step_counter > 0 and not self._ar_entered:
            self._ar_entered = True
            for lc in self.layers:
                if isinstance(lc, _LayerAdaptiveLFU):
                    for k in list(lc.lfu_map.keys()):
                        self.lfu_map.pop(k, None)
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

    def lookup(self, key: tuple[int, int]) -> ContiguousVramExpertView | None:
        if self._released:
            raise RuntimeError("HybridComb17VramCache.lookup() called after release()!")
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
            raise RuntimeError("HybridComb17VramCache.maybe_admit() called after release()!")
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
            self.lfu_map.pop(ev_key, None)
            self.evictions += 1

        self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)
        if isinstance(lc, _LayerAdaptiveLFU):
            lc.commit_admit(key, sid, self.step_counter)
        else:
            lc.commit_admit(key, sid)
        self.lfu_map[key] = sid
        self.admissions += 1

    def resident_count(self) -> int:
        return len(self.lfu_map)

    def release(self) -> None:
        self._released = True
        self.lfu_map.clear()
        for lc in self.layers:
            if lc is not None:
                lc.clear_state()
        self.views.clear()
        self.pool = None


class PromotedDrama3Engine(VramCachedAsyncDrama3Engine):
    """Promoted production DRAMA 3 engine (`OOO_W4`)."""

    def __init__(
        self,
        model_dir: Path,
        io_workers: int = 4,
        pinned_pool_size: int = 24,
        cache_cap: int = 160,
        audit_events: bool = False,
        audit_invariants: bool = False,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=2740,
            io_workers=io_workers,
            pinned_pool_size=pinned_pool_size,
            cache_cap=cache_cap,
            cache_policy="adaptive_lfu",
            decay_every_frames=20,
        )
        self.audit_events = audit_events
        self.audit_invariants = audit_invariants
        self._use_cpu_pos = True
        self._cur_decode_pos: int | None = None

        n_miss_slots = max(8, int(self.tc["num_experts_per_tok"]))
        assert len(self.free_pinned) >= 2 * n_miss_slots, (
            f"Pinned pool ({len(self.free_pinned)}) must be >= 2 * n_miss_slots ({2 * n_miss_slots})"
        )
        self.n_miss_slots = n_miss_slots
        self._total_pinned_pool = len(self.free_pinned)

        del self.gpu_slots
        self.gpu_slots = [ExpertGpuSlot(self.device) for _ in range(n_miss_slots)]
        self.slot_copy_done = [torch.cuda.Event() for _ in range(n_miss_slots)]
        self.slot_compute_done = [torch.cuda.Event() for _ in range(n_miss_slots)]

        self._pin_state: dict[int, list] = {
            id(slot): [torch.cuda.Event(enable_timing=False), False] for slot in self.free_pinned
        }

        # Exp 23.1B-2: coalesced contiguous [down, gate, up] scatter-gather expert preadv (6 -> 2 syscalls)
        self._coalesced_expert_locs: dict[str, tuple[int, int, int, int, int, int]] = {}
        self._verify_and_build_coalesced_locs()
        self._install_coalesced_reader()

        install_lockless_worker_telemetry(self)
        self.reset_promoted_stats(clear_prefill=True)
        if cache_cap == 160:
            self.vram_cache = HybridComb17VramCache.from_existing(self.vram_cache)

        # Exp 23.1B-3: bounded 2 x 8 MiB (16.00 MiB) reusable pinned ping-pong staging for dense H2D >= 64 KiB
        self._dense_stage_chunk_bytes: int = 8 * 1024 * 1024
        self._dense_stage_num_bufs: int = 2
        self._dense_stage_min_bytes: int = 64 * 1024
        self._dense_copy_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device)
        self._dense_stage_bufs: list[torch.Tensor] = [
            torch.empty(self._dense_stage_chunk_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(self._dense_stage_num_bufs)
        ]
        self._dense_stage_mvs: list[memoryview] = [memoryview(b.numpy()) for b in self._dense_stage_bufs]
        self._dense_stage_events: list[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(self._dense_stage_num_bufs)
        ]
        self._dense_stage_cursor: int = 0
        self._dense_stage_released: bool = False
        self._closed: bool = False
        self.staged_dense_calls: int = 0
        self.staged_dense_bytes: int = 0
        self.staged_dense_chunks: int = 0
        self.total_dense_stage_pinned_bytes: int = self._dense_stage_num_bufs * self._dense_stage_chunk_bytes
        self.total_pinned_bytes += self.total_dense_stage_pinned_bytes

    def _verify_and_build_coalesced_locs(self) -> None:
        assert self.reader is not None
        expected_w = 3 * EXPERT_W_BYTES
        expected_s = 3 * EXPERT_S_BYTES
        for ep, locs in self.reader.expert_locs.items():
            gw, uw, dw, gs, us, ds = locs
            assert gw[0] == uw[0] == dw[0], f"Weight shard mismatch on {ep}"
            assert dw[1] + dw[2] == gw[1] and gw[1] + gw[2] == uw[1], f"Non-contiguous weights on {ep}: {locs}"
            assert gs[0] == us[0] == ds[0], f"Scale shard mismatch on {ep}"
            assert ds[1] + ds[2] == gs[1] and gs[1] + gs[2] == us[1], f"Non-contiguous scales on {ep}: {locs}"
            assert dw[2] + gw[2] + uw[2] == expected_w
            assert ds[2] + gs[2] + us[2] == expected_s
            self._coalesced_expert_locs[ep] = (dw[0], dw[1], expected_w, ds[0], ds[1], expected_s)

    def _install_coalesced_reader(self) -> None:
        assert self.reader is not None
        coalesced_locs = self._coalesced_expert_locs

        def read_expert_coalesced(ep: str, slot: ExpertPinnedSlot) -> None:
            w_fd, w_off, w_nb, s_fd, s_off, s_nb = coalesced_locs[ep]
            mvs = slot.mvs
            got_w = os.preadv(w_fd, [mvs[2], mvs[0], mvs[1]], w_off)
            if got_w != w_nb:
                raise IOError(f"Short coalesced expert weight preadv for {ep}: {got_w} != {w_nb}")
            got_s = os.preadv(s_fd, [mvs[5], mvs[3], mvs[4]], s_off)
            if got_s != s_nb:
                raise IOError(f"Short coalesced expert scale preadv for {ep}: {got_s} != {s_nb}")

        self.reader.read_expert_into_slot = read_expert_coalesced  # type: ignore[method-assign]

    def _get_dense_gpu(self, name: str) -> torch.Tensor:
        if name in self.vram_dense:
            return self.vram_dense[name]
        if getattr(self, "_dense_stage_released", True):
            raise RuntimeError("PromotedDrama3Engine._get_dense_gpu() called after close()!")
        if name in self.ram_dense:
            return super()._get_dense_gpu(name)

        fd, off, nb, dt, shape = self.reader.tensor_locs[name]
        if nb < self._dense_stage_min_bytes or (self.vram_dense_used_bytes + nb > self.vram_dense_limit):
            return super()._get_dense_gpu(name)

        assert self._dense_copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)
        out_gpu = torch.empty(nb, dtype=torch.uint8, device=self.device)
        out_gpu.record_stream(self._dense_copy_stream)

        try:
            self._dense_copy_stream.wait_stream(default_stream)
            pos = 0
            last_bi = 0
            while pos < nb:
                chunk = min(self._dense_stage_chunk_bytes, nb - pos)
                bi = self._dense_stage_cursor % self._dense_stage_num_bufs
                self._dense_stage_cursor += 1
                self._dense_stage_events[bi].synchronize()
                got = os.preadv(fd, [self._dense_stage_mvs[bi][:chunk]], off + pos)
                if got != chunk:
                    raise IOError(f"Short staged preadv for {name}@{pos}: {got} != {chunk}")
                with torch.cuda.stream(self._dense_copy_stream):
                    out_gpu[pos : pos + chunk].copy_(self._dense_stage_bufs[bi][:chunk], non_blocking=True)
                    self._dense_stage_events[bi].record(self._dense_copy_stream)
                last_bi = bi
                pos += chunk
                self.staged_dense_chunks += 1

            default_stream.wait_event(self._dense_stage_events[last_bi])
        except BaseException:
            if self._dense_copy_stream is not None and torch.cuda.is_available():
                self._dense_copy_stream.synchronize()
            del out_gpu
            raise

        t_gpu = out_gpu.view(dt).reshape(shape)
        self.vram_dense[name] = t_gpu
        self.vram_dense_used_bytes += nb
        self.bytes_h2d += nb
        self.h2d_calls += 1
        self.staged_dense_calls += 1
        self.staged_dense_bytes += nb
        return t_gpu

    def reset_promoted_stats(self, clear_prefill: bool = True) -> None:
        self.pinned_slot_acquires = 0
        self.pinned_slot_ready_immediately = 0
        self.pinned_slot_sync_waits = 0
        self.pinned_slot_wait_s = 0.0
        self.positions_sync_s = 0.0
        self.top_idx_sync_s = 0.0
        self.audio_decoder_s = 0.0
        self.ooo_dispatched_before_idx0 = 0
        self.layers_with_ooo = 0
        self.copy_dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        if clear_prefill:
            self.prefill_copy_dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            self.s4a_max_pinned_in_use = 0
            self.s4a_prefill_lookahead_submitted = 0
            self.s4a_prefill_chunks = 0
            self.s4a_prefill_miss_units = 0
        reset_lockless_worker_telemetry(self)

    def _resident_cache_keys(self):
        policy = self.vram_cache.policy
        if policy in ("adaptive_lfu", "hybrid_comb17"):
            return self.vram_cache.lfu_map
        if policy == "lru":
            return self.vram_cache.lru_map
        return ()

    def _try_acquire_ready_pinned_nonblocking(self) -> ExpertPinnedSlot | None:
        """Pop the first free pinned slot whose prior H2D DMA has already completed."""
        n_free = len(self.free_pinned)
        for _ in range(n_free):
            slot = self.free_pinned[0]
            st = self._pin_state[id(slot)]
            if (not st[1]) or st[0].query():
                self.free_pinned.popleft()
                self.pinned_slot_acquires += 1
                self.pinned_slot_ready_immediately += 1
                st[1] = False
                return slot
            self.free_pinned.rotate(-1)
        return None

    def _acquire_pinned_slot_syncfree(self) -> ExpertPinnedSlot:
        slot = self.free_pinned.popleft()
        self.pinned_slot_acquires += 1
        st = self._pin_state[id(slot)]
        if st[1]:
            ev: torch.cuda.Event = st[0]
            if ev.query():
                self.pinned_slot_ready_immediately += 1
            else:
                t0 = time.perf_counter()
                ev.synchronize()
                self.pinned_slot_wait_s += time.perf_counter() - t0
                self.pinned_slot_sync_waits += 1
            st[1] = False
        else:
            self.pinned_slot_ready_immediately += 1
        return slot

    def _mark_pinned_slot_pending_copy(self, slot: ExpertPinnedSlot) -> None:
        st = self._pin_state[id(slot)]
        st[0].record(self.copy_stream)
        st[1] = True

    @torch.no_grad()
    def forward_backbone(
        self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State, pos_int: int | None = None
    ) -> torch.Tensor:
        self._cur_decode_pos = pos_int if (self._use_cpu_pos and pos_int is not None) else None
        try:
            return super().forward_backbone(frames, positions, state)
        finally:
            self._cur_decode_pos = None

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

            if seq_len == 1:
                if self._use_cpu_pos and self._cur_decode_pos is not None:
                    pos_gt0 = self._cur_decode_pos > 0
                else:
                    ts0 = time.perf_counter()
                    pos_gt0 = int(positions[0].item()) > 0
                    self.positions_sync_s += time.perf_counter() - ts0
            else:
                pos_gt0 = False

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
            tt0 = time.perf_counter()
            eids = top_idx[0].tolist()
            self.top_idx_sync_s += time.perf_counter() - tt0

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

            miss_items = []
            for k_pos, eid in miss_eids:
                slot = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))

            cur_in_1 = h_mlp_1d.unsqueeze(0)
            if cached_items:
                t_c0 = time.perf_counter()
                for k_pos, _, view in cached_items:
                    wg = dequantize_fp8_blockwise(view.gw, view.gs)
                    wu = dequantize_fp8_blockwise(view.uw, view.us)
                    wd = dequantize_fp8_blockwise(view.dw, view.ds)
                    co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                    self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                self.expert_compute_enqueue_s += time.perf_counter() - t_c0

            m = len(miss_items)
            if m > 0:
                pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
                idx0_dispatched = False
                layer_saw_ooo = False

                while pending:
                    t_io = time.perf_counter()
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    self.expert_io_wait_s += time.perf_counter() - t_io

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
                            if self.audit_events:
                                ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                ce0.record(self.copy_stream)
                                gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                ce1.record(self.copy_stream)
                                self.copy_dma_events.append((ce0, ce1))
                            else:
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
                        self.expert_compute_enqueue_s += time.perf_counter() - t_c

                if layer_saw_ooo:
                    self.layers_with_ooo += 1

                t_adm = time.perf_counter()
                for idx in range(m):
                    _, eid, _, pin_s = miss_items[idx]
                    self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                    self.slot_compute_done[idx].record(default_stream)
                    self.free_pinned.append(pin_s)
                self.expert_compute_enqueue_s += time.perf_counter() - t_adm

            for kp in range(len(eids)):
                exp_acc_1d.add_(self.exp_slots_buf[kp])
        else:
            expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
            hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            chunk_sz = self.n_miss_slots
            chunks = [hit_experts[c_start : c_start + chunk_sz] for c_start in range(0, len(hit_experts), chunk_sz)]
            self.s4a_prefill_chunks += len(chunks)

            resident_keys = self._resident_cache_keys()
            plan: deque[tuple[int, int]] = deque(
                (ci, eid)
                for ci, chunk_eids in enumerate(chunks)
                for eid in chunk_eids
                if (lid, eid) not in resident_keys
            )

            owned_slots: dict[int, tuple[ExpertPinnedSlot, Future | None]] = {}
            prefetched: dict[tuple[int, int], tuple[Future, ExpertPinnedSlot]] = {}
            pool_cap = self._total_pinned_pool
            has_pre_resident = any((lid, eid) in resident_keys for eid in hit_experts)
            eff_pool_cap = min(pool_cap, chunk_sz) if has_pre_resident else pool_cap

            def release_slot_once(pin_s: ExpertPinnedSlot) -> None:
                sid = id(pin_s)
                if self.audit_invariants:
                    assert sid in owned_slots, f"Slot double-release or unowned release: {sid}"
                owned_slots.pop(sid, None)
                self.free_pinned.append(pin_s)

            def submit_prefetch(ci: int, eid: int, blocking: bool, cur_ci: int) -> bool:
                if (ci, eid) in prefetched:
                    return True
                if blocking:
                    slot = self._acquire_pinned_slot_syncfree()
                else:
                    slot = self._try_acquire_ready_pinned_nonblocking()
                    if slot is None:
                        return False

                sid = id(slot)
                if self.audit_invariants:
                    assert sid not in owned_slots, f"Pinned slot {sid} acquired while still owned"
                    assert not self._pin_state[sid][1], f"Pinned slot {sid} reused before prior H2D DMA cleared"
                    assert len(owned_slots) + 1 <= pool_cap, f"Pinned pool overflow: {len(owned_slots)+1} > {pool_cap}"

                ep = f"{p}.mlp.experts.{eid}"
                try:
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                except BaseException:
                    self.free_pinned.append(slot)
                    raise

                owned_slots[sid] = (slot, fut)
                if len(owned_slots) > self.s4a_max_pinned_in_use:
                    self.s4a_max_pinned_in_use = len(owned_slots)
                if ci > cur_ci:
                    self.s4a_prefill_lookahead_submitted += 1
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                prefetched[(ci, eid)] = (fut, slot)
                return True

            def pump_lookahead(cur_ci: int) -> None:
                while plan and len(owned_slots) < eff_pool_cap:
                    next_ci, next_eid = plan[0]
                    blocking = next_ci <= cur_ci
                    if not submit_prefetch(next_ci, next_eid, blocking=blocking, cur_ci=cur_ci):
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
                                if not submit_prefetch(ci, eid, blocking=True, cur_ci=ci):
                                    raise RuntimeError(
                                        f"Failed blocking pinned-slot acquisition at prefill layer {lid}, chunk {ci}, expert {eid}"
                                    )
                                pf_item = prefetched.pop((ci, eid))
                            miss_p.append((eid, pf_item[0], pf_item[1]))

                    pump_lookahead(ci)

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
                        self.s4a_prefill_miss_units += 1
                        pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                        chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m

                        while pending_p:
                            t_io = time.perf_counter()
                            done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                            self.expert_io_wait_s += time.perf_counter() - t_io
                            for idx in sorted(pending_p.pop(f) for f in done_p):
                                eid, fut, pin_slot = miss_p[idx]
                                fut.result()
                                if id(pin_slot) in owned_slots:
                                    owned_slots[id(pin_slot)] = (pin_slot, None)

                                gslot = self.gpu_slots[idx]
                                with torch.cuda.stream(self.copy_stream):
                                    self.copy_stream.wait_event(self.slot_compute_done[idx])
                                    if self.audit_events:
                                        ce0, ce1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                        ce0.record(self.copy_stream)
                                        gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                        ce1.record(self.copy_stream)
                                        self.prefill_copy_dma_events.append((ce0, ce1))
                                    else:
                                        gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                    self.slot_copy_done[idx].record(self.copy_stream)
                                    self._mark_pinned_slot_pending_copy(pin_slot)
                                self.bytes_h2d += EXPERT_TOTAL_BYTES
                                self.h2d_calls += 1
                                self.experts_loaded += 1

                                default_stream.wait_event(self.slot_copy_done[idx])
                                k_pos_t, tok_idx = torch.where(expert_mask[eid])
                                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                                cur_in = h_mlp[tok_idx]
                                cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                                cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                                chunk_outs[idx] = (tok_idx, cur_out.to(exp_acc.dtype))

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

                if self.audit_invariants:
                    assert len(owned_slots) == 0, f"Pinned slot leak in layer {lid}: {len(owned_slots)} still owned"
                    assert len(self.free_pinned) == pool_cap, (
                        f"Pinned pool count mismatch after layer {lid}: {len(self.free_pinned)} != {pool_cap}"
                    )

        return residual + (exp_acc + se_out).view_as(residual)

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

        self.reset_stats()
        self.vram_cache.reset_stats()
        self.reset_promoted_stats(clear_prefill=False)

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
            self.check_vram_guard(f"promoted_f{fidx}")
            pos += 1
        ar_s = time.perf_counter() - t_ar0
        natural_eos = int(cur_frame[0, 0].item()) == self.eos_token_id

        peak_ar_alloc_mib = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
        peak_ar_reserved_mib = torch.cuda.max_memory_reserved(self.device) / (1024.0 ** 2)

        del state, self.lm_head_cand, self.codebook_embeddings_gpu, self.codebook_embeddings_cpu
        self.close()
        gc.collect()
        torch.cuda.empty_cache()

        frames_t = torch.stack(generated, dim=0)
        codes = frames_t[:, 1:].T.unsqueeze(0).to(self.device)
        codec, _, _, _ = load_drama3_codec_exp9(self.model_dir / "codec.pth", device=str(self.device), return_timings=True)
        with torch.no_grad():
            audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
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
            "total_generate_e2e_s": total_e2e_s,
            "peak_ar_alloc_mib": peak_ar_alloc_mib,
            "peak_ar_reserved_mib": peak_ar_reserved_mib,
        }

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if not getattr(self, "_dense_stage_released", True):
            if getattr(self, "_dense_copy_stream", None) is not None and torch.cuda.is_available():
                self._dense_copy_stream.synchronize()
            self._dense_stage_events.clear()
            self._dense_stage_mvs.clear()
            self._dense_stage_bufs.clear()
            self._dense_copy_stream = None
            self._dense_stage_released = True
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._pin_state.clear()
        super().close()
