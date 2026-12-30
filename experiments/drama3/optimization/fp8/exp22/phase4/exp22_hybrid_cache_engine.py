"""Experiment 22.4A — Isolated Comb17 Hybrid Cache Prototype (`cache_cap = 160`).

Implements `Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8` strictly as an
isolated subclass `Exp22HybridCacheEngine(PromotedDrama3Engine)` without touching
any production file (`src/`).

Exact Policy Specification (`cap = 160` slots = `480.12 MiB` reused pool):
  - Layer quotas: L00-L07: 0, L08-L15: 2, L16-L23: 4, L24-L31: 6, L32-L39: 8 (sum = 160)
  - For layers with q == 0 (L00-L07): always miss/reject; zero VRAM slots or D2D copies.
  - For layers with 0 < q < 8 (L08-L31): per-layer Adaptive LFU (`freq_cap=4`,
    `decay_every_frames=20`, cleared on Prefill -> AR transition).
  - For layers with q >= 8 (L32-L39): per-layer LRU (`OrderedDict(cap=8)`),
    preserved warm across Prefill -> AR transition (64 L32-L39 slots).
"""

from __future__ import annotations

import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch

PHASE4_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE4_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.async_io.direct_pread_async_engine import EXPERT_TOTAL_BYTES  # noqa: E402
from experiments.optimization.data_movement.vram_expert_cache_engine import ContiguousVramExpertView  # noqa: E402
from src.drama3_optimized_engine import PromotedDrama3Engine  # noqa: E402

COMB17_LAYER_QUOTAS: tuple[int, ...] = tuple([0] * 8 + [2] * 8 + [4] * 8 + [6] * 8 + [8] * 8)
COMB17_FREQ_CAP: int = 4
COMB17_DECAY_EVERY_FRAMES: int = 20


class _LayerAdaptiveLFU:
    """Per-layer Adaptive LFU with `freq_cap=4` and `clear_all_on_ar=True` semantics."""

    def __init__(self, lid: int, slot_ids: list[int], freq_cap: int = COMB17_FREQ_CAP) -> None:
        self.lid = lid
        self.cap = len(slot_ids)
        self.freq_cap = freq_cap
        # LIFO free_slots matching offline `range(cap-1, -1, -1)` pop order cleanly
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
        """Returns (action, slot_id, evicted_key): action in {'already', 'free', 'evict', 'reject'}."""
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
    """Per-layer LRU cache (`q >= 8`, used in L32-L39, preserved across Prefill -> AR)."""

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
    """Drop-in replacement for `OnlineVramExpertCache` implementing `Comb17` at `cap = 160`."""

    def __init__(
        self,
        pool: torch.Tensor,
        views: list[ContiguousVramExpertView],
        device: torch.device,
        quotas: tuple[int, ...] = COMB17_LAYER_QUOTAS,
        freq_cap: int = COMB17_FREQ_CAP,
        decay_every_frames: int = COMB17_DECAY_EVERY_FRAMES,
        audit_d2d: bool = False,
    ) -> None:
        assert len(quotas) == 40 and sum(quotas) == 160
        assert pool.shape == (160, EXPERT_TOTAL_BYTES) and len(views) == 160
        self.cap = 160
        self.policy = "hybrid_comb17"
        self.device = device
        self.quotas = quotas
        self.freq_cap = freq_cap
        self.decay_every_frames = decay_every_frames
        self.audit_d2d = audit_d2d

        self.pool: torch.Tensor | None = pool
        self.views: list[ContiguousVramExpertView] = views
        self._released = False
        self._ar_entered = False
        self.step_counter = 0

        # Unified view of all resident key -> global slot_id (0..159)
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

        # Diagnostic metrics (populated when audit_d2d=True; zero overhead otherwise)
        self.d2d_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.cpu_lookup_s = 0.0
        self.cpu_admit_policy_s = 0.0
        self.cpu_d2d_dispatch_s = 0.0
        self.d2d_copies_prefill = 0
        self.d2d_copies_ar = 0

        self.reset_stats()

    @classmethod
    def from_existing(cls, orig_cache, audit_d2d: bool = False) -> "HybridComb17VramCache":
        pool = orig_cache.pool
        views = list(orig_cache.views)
        device = orig_cache.device
        # Detach from original cache object WITHOUT freeing the underlying pool tensor
        orig_cache.lru_map.clear()
        orig_cache.lfu_map.clear()
        orig_cache.freq.clear()
        orig_cache.last_used.clear()
        orig_cache.views.clear()
        orig_cache.free_slots.clear()
        orig_cache.pool = None
        return cls(pool=pool, views=views, device=device, audit_d2d=audit_d2d)

    def reset_stats(self) -> None:
        # Called right before AR starts (when step_counter > 0). Apply L0-L31 clear_all_on_ar=True.
        if self.step_counter > 0 and not self._ar_entered:
            self._ar_entered = True
            for lid, lc in enumerate(self.layers):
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
        t0 = time.perf_counter() if self.audit_d2d else 0.0
        self.step_counter += 1
        lid = key[0]
        lc = self.layers[lid]
        if lc is None:
            self.misses += 1
            if self.audit_d2d:
                self.cpu_lookup_s += time.perf_counter() - t0
            return None
        if isinstance(lc, _LayerAdaptiveLFU):
            sid = lc.lookup(key, self.step_counter)
        else:
            sid = lc.lookup(key)
        if sid is not None:
            self.hits += 1
            view = self.views[sid]
            if self.audit_d2d:
                self.cpu_lookup_s += time.perf_counter() - t0
            return view
        self.misses += 1
        if self.audit_d2d:
            self.cpu_lookup_s += time.perf_counter() - t0
        return None

    def maybe_admit(self, key: tuple[int, int], src_gpu_buf: torch.Tensor) -> None:
        if self._released:
            raise RuntimeError("HybridComb17VramCache.maybe_admit() called after release()!")
        t0 = time.perf_counter() if self.audit_d2d else 0.0
        lid = key[0]
        lc = self.layers[lid]
        if lc is None:
            self.admission_rejections += 1
            if self.audit_d2d:
                self.cpu_admit_policy_s += time.perf_counter() - t0
            return

        action, sid, ev_key = lc.plan_admit(key)
        if action == "already":
            if self.audit_d2d:
                self.cpu_admit_policy_s += time.perf_counter() - t0
            return
        if action == "reject":
            self.admission_rejections += 1
            if self.audit_d2d:
                self.cpu_admit_policy_s += time.perf_counter() - t0
            return

        assert sid is not None
        if action == "evict":
            assert ev_key is not None
            self.lfu_map.pop(ev_key, None)
            self.evictions += 1

        if self.audit_d2d:
            t_pol_end = time.perf_counter()
            self.cpu_admit_policy_s += t_pol_end - t0
            phase = "ar" if self._ar_entered else "prefill"
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            cur_stream = torch.cuda.current_stream(self.device)
            ev0.record(cur_stream)
            self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)
            ev1.record(cur_stream)
            self.cpu_d2d_dispatch_s += time.perf_counter() - t_pol_end
            self.d2d_events.append((phase, ev0, ev1))
            if phase == "ar":
                self.d2d_copies_ar += 1
            else:
                self.d2d_copies_prefill += 1
        else:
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


class Exp22HybridCacheEngine(PromotedDrama3Engine):
    """Isolated Experiment 22.4A prototype implementing Comb17 on top of S4_A."""

    def __init__(
        self,
        model_dir: Path,
        audit_events: bool = False,
        audit_invariants: bool = False,
        audit_d2d: bool = False,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            io_workers=4,
            pinned_pool_size=24,
            cache_cap=160,
            audit_events=audit_events,
            audit_invariants=audit_invariants,
        )
        self.vram_cache = HybridComb17VramCache.from_existing(self.vram_cache, audit_d2d=audit_d2d)

    def _resident_cache_keys(self):
        return self.vram_cache.lfu_map
