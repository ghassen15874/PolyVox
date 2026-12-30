"""Experiment 22.2 Phases 2-5 — Deterministic Offline Cache Policy Simulator.

Replays `full_ar_trace.jsonl` (all 2,731 Prefill + 9,280 AR requests) in exact
layer/chunk batch order (`lookup` batch -> `maybe_admit` batch for misses),
validates 100% bit-exact parity against S4_A production `audit_promoted.json`
before running any ablation, then executes Phase 3 isolated policies (A-F) and
Phase 5 combined policies at fixed `cache_cap = 160`.
"""

from __future__ import annotations

import heapq
import json
import math
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

PHASE2_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE2_DIR.parents[2]
TRACE_PATH = PHASE2_DIR / "full_ar_trace.jsonl"
AUDIT_PROMOTED = REPO_ROOT / "experiments" / "optimization" / "experiment16" / "phase3" / "gate4_runs" / "audit_promoted.json"

CAP = 160


@dataclass
class Batch:
    phase: str
    frame_idx: int
    lid: int
    keys: list[tuple[int, int]]


def load_trace_batches() -> tuple[list[dict], list[Batch], dict]:
    events = [json.loads(line) for line in TRACE_PATH.read_text().splitlines() if line.strip()]
    # Build canonical lookup->miss batches directly from recorded event sequence:
    # A contiguous run of lookup events followed by admit events (or another phase/frame/layer)
    # forms one canonical batch, matching PromotedDrama3Engine exactly.
    batches: list[Batch] = []
    cur_keys: list[tuple[int, int]] = []
    cur_meta: tuple[str, int, int] | None = None
    hook_us_lookup = []
    hook_us_admit = []

    for ev in events:
        et = ev["event_type"]
        if et == "lookup":
            hook_us_lookup.append(ev["hook_overhead_us"])
            meta = (ev["phase"], ev["frame_idx"], ev["lid"])
            if cur_meta is None:
                cur_meta = meta
            elif meta != cur_meta:
                batches.append(Batch(cur_meta[0], cur_meta[1], cur_meta[2], cur_keys))
                cur_keys = []
                cur_meta = meta
            cur_keys.append((ev["lid"], ev["eid"]))
        else:
            if cur_keys and cur_meta is not None:
                batches.append(Batch(cur_meta[0], cur_meta[1], cur_meta[2], cur_keys))
                cur_keys = []
                cur_meta = None
            if et == "admit":
                hook_us_admit.append(ev["hook_overhead_us"])

    if cur_keys and cur_meta is not None:
        batches.append(Batch(cur_meta[0], cur_meta[1], cur_meta[2], cur_keys))

    overhead = {
        "n_lookups": len(hook_us_lookup),
        "sum_lookup_hook_ms": round(sum(hook_us_lookup) / 1000.0, 3),
        "mean_lookup_hook_us": round(sum(hook_us_lookup) / len(hook_us_lookup), 3),
        "n_admits": len(hook_us_admit),
        "sum_admit_hook_ms": round(sum(hook_us_admit) / 1000.0, 3),
        "mean_admit_hook_us": round(sum(hook_us_admit) / len(hook_us_admit), 3),
        "total_hook_ms": round((sum(hook_us_lookup) + sum(hook_us_admit)) / 1000.0, 3),
    }
    return events, batches, overhead


class BasePolicyCache:
    """Common instrumentation wrapper tracking exact Phase 4 metrics."""

    def __init__(self, cap: int = CAP, metadata_desc: str = ""):
        self.cap = cap
        self.metadata_desc = metadata_desc
        self.step_counter = 0
        self.ar_active = False
        self.admitted_ever: set[tuple[int, int]] = set()
        self.reset_stats()

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.admissions = 0
        self.evictions = 0
        self.admission_rejections = 0

    def on_enter_ar(self) -> None:
        self.ar_active = True
        self.reset_stats()
        self.admitted_ever = set(self.resident_keys())

    def on_frame_start(self, frame_idx: int) -> None:
        pass

    def resident_keys(self) -> set[tuple[int, int]]:
        raise NotImplementedError

    def lookup(self, key: tuple[int, int]) -> bool:
        raise NotImplementedError

    def maybe_admit(self, key: tuple[int, int]) -> None:
        raise NotImplementedError


class AdaptiveLFUCache(BasePolicyCache):
    """Exact reproduction & parameterized variants of S4_A OnlineVramExpertCache."""

    def __init__(
        self,
        cap: int = CAP,
        decay_every_frames: int = 20,
        decay_every_steps: int | None = None,
        freq_cap: int | None = None,
        reset_freq_on_ar: bool = False,
        clear_all_on_ar: bool = False,
        always_admit: bool = False,
        admit_ge_victim: bool = True,
        recency_alpha_per_frame: float = 0.0,
        lrfu_step_lambda: float | None = None,
        decay_factor: float = 0.5,
        doorkeeper: bool = False,
        metadata_desc: str = "lfu_map(160) + freq + last_used (~150 KiB CPU)",
    ):
        super().__init__(cap=cap, metadata_desc=metadata_desc)
        self.decay_every_frames = decay_every_frames
        self.decay_every_steps = decay_every_steps
        self.freq_cap = freq_cap
        self.reset_freq_on_ar = reset_freq_on_ar
        self.clear_all_on_ar = clear_all_on_ar
        self.always_admit = always_admit
        self.admit_ge_victim = admit_ge_victim
        self.recency_alpha_per_frame = recency_alpha_per_frame
        self.lrfu_step_lambda = lrfu_step_lambda
        self.decay_factor = decay_factor
        self.doorkeeper = doorkeeper

        self.free_slots = list(range(cap - 1, -1, -1))
        self.lfu_map: dict[tuple[int, int], int] = {}
        self.freq: Counter[tuple[int, int]] = Counter()
        self.last_used: dict[tuple[int, int], int] = {}
        self._min_victim: tuple[tuple[int, int], int] | None = None
        self.cur_frame = -1
        self.doorkeep_set: set[tuple[int, int]] = set()
        self.lrfu_scores: dict[tuple[int, int], float] = {}

    def resident_keys(self) -> set[tuple[int, int]]:
        return set(self.lfu_map.keys())

    def on_enter_ar(self) -> None:
        if self.clear_all_on_ar:
            self.lfu_map.clear()
            self.free_slots = list(range(self.cap - 1, -1, -1))
            self.freq.clear()
            self.last_used.clear()
            self.lrfu_scores.clear()
            self.doorkeep_set.clear()
            self._min_victim = None
        elif self.reset_freq_on_ar:
            self.freq.clear()
            for k in self.lfu_map:
                self.freq[k] = 1
            self.doorkeep_set.clear()
            self._min_victim = None
        super().on_enter_ar()

    def _decay_all(self) -> None:
        if self.decay_factor == 0.5:
            for k in list(self.freq.keys()):
                self.freq[k] //= 2
                if self.freq[k] == 0:
                    del self.freq[k]
        else:
            for k in list(self.freq.keys()):
                nv = int(self.freq[k] * self.decay_factor)
                if nv <= 0:
                    del self.freq[k]
                else:
                    self.freq[k] = nv
        self.doorkeep_set.clear()
        self._min_victim = None

    def on_frame_start(self, frame_idx: int) -> None:
        self.cur_frame = frame_idx
        if self.decay_every_frames > 0 and frame_idx > 0 and frame_idx % self.decay_every_frames == 0:
            self._decay_all()

    def _eff_score(self, k: tuple[int, int]) -> tuple[float, int]:
        lu = self.last_used.get(k, 0)
        if self.lrfu_step_lambda is not None:
            sc = self.lrfu_scores.get(k, 0.0) * (self.lrfu_step_lambda ** (self.step_counter - lu))
            return (sc, lu)
        f = float(self.freq.get(k, 0))
        if self.recency_alpha_per_frame > 0.0 and self.ar_active:
            lu_ar_step = max(0, lu - 2732)
            lu_frame = lu_ar_step // 320 if lu >= 2732 else 0
            age = max(0, self.cur_frame - lu_frame)
            return (f - age * self.recency_alpha_per_frame, lu)
        return (f, lu)

    def _bump_freq(self, key: tuple[int, int]) -> None:
        if self.doorkeeper:
            if key not in self.doorkeep_set and key not in self.lfu_map and self.freq.get(key, 0) == 0:
                self.doorkeep_set.add(key)
                return
        self.freq[key] += 1
        if self.freq_cap is not None and self.freq[key] > self.freq_cap:
            self.freq[key] = self.freq_cap
        if self.lrfu_step_lambda is not None:
            prev_lu = self.last_used.get(key, self.step_counter)
            prev_sc = self.lrfu_scores.get(key, 0.0) * (self.lrfu_step_lambda ** (self.step_counter - prev_lu))
            self.lrfu_scores[key] = prev_sc + 1.0

    def lookup(self, key: tuple[int, int]) -> bool:
        self.step_counter += 1
        if self.decay_every_steps and self.ar_active and (self.step_counter - 2731) % self.decay_every_steps == 0:
            self._decay_all()
        self._bump_freq(key)
        if key in self.lfu_map:
            self.last_used[key] = self.step_counter
            if self._min_victim is not None and key == self._min_victim[0]:
                self._min_victim = None
            self.hits += 1
            return True
        self.misses += 1
        return False

    def maybe_admit(self, key: tuple[int, int]) -> None:
        if key in self.lfu_map:
            return
        if self.free_slots:
            sid = self.free_slots.pop()
            self._min_victim = None
        else:
            if self.recency_alpha_per_frame > 0.0 or self.lrfu_step_lambda is not None:
                v_key = min(self.lfu_map.keys(), key=lambda k: self._eff_score(k))
                v_score = self._eff_score(v_key)[0]
                in_score = self._eff_score(key)[0]
                if not self.always_admit and in_score < v_score:
                    self.admission_rejections += 1
                    return
                sid = self.lfu_map.pop(v_key)
                self.evictions += 1
            else:
                if self._min_victim is None:
                    v_key = min(self.lfu_map.keys(), key=lambda k: (self.freq.get(k, 0), self.last_used.get(k, 0)))
                    self._min_victim = (v_key, self.freq.get(v_key, 0))
                v_key, v_freq = self._min_victim
                if not self.always_admit:
                    k_freq = self.freq.get(key, 0)
                    reject = (k_freq < v_freq) if self.admit_ge_victim else (k_freq <= v_freq)
                    if reject:
                        self.admission_rejections += 1
                        return
                sid = self.lfu_map.pop(v_key)
                self._min_victim = None
                self.evictions += 1

        self.lfu_map[key] = sid
        self.last_used[key] = self.step_counter
        self.admissions += 1
        if self.ar_active:
            self.admitted_ever.add(key)


class LRUCache(BasePolicyCache):
    """Pure LRU or 2-hit / Doorkeeper LRU."""

    def __init__(self, cap: int = CAP, require_second_hit: bool = False, window_reset_ar: bool = False):
        desc = "OrderedDict(160)" + (" + 2-hit Doorkeeper set" if require_second_hit else "")
        super().__init__(cap=cap, metadata_desc=desc)
        self.lru: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.free_slots = list(range(cap - 1, -1, -1))
        self.require_second_hit = require_second_hit
        self.window_reset_ar = window_reset_ar
        self.seen: set[tuple[int, int]] = set()

    def resident_keys(self) -> set[tuple[int, int]]:
        return set(self.lru.keys())

    def on_enter_ar(self) -> None:
        if self.window_reset_ar:
            self.seen.clear()
        super().on_enter_ar()

    def lookup(self, key: tuple[int, int]) -> bool:
        self.step_counter += 1
        if key in self.lru:
            self.lru.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        return False

    def maybe_admit(self, key: tuple[int, int]) -> None:
        if key in self.lru:
            return
        if self.require_second_hit and self.ar_active and key not in self.seen:
            self.seen.add(key)
            self.admission_rejections += 1
            return
        if self.free_slots:
            sid = self.free_slots.pop()
        else:
            _, sid = self.lru.popitem(last=False)
            self.evictions += 1
        self.lru[key] = sid
        self.admissions += 1
        if self.ar_active:
            self.admitted_ever.add(key)


class SLRUCache(BasePolicyCache):
    """Segmented LRU (Probationary + Protected segments)."""

    def __init__(self, cap: int = CAP, protected_frac: float = 0.5, admit_probationary_only_on_2hit: bool = False):
        self.prot_cap = int(cap * protected_frac)
        self.prob_cap = cap - self.prot_cap
        super().__init__(cap=cap, metadata_desc=f"SLRU(prob={self.prob_cap}, prot={self.prot_cap})")
        self.prob: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.prot: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.free_slots = list(range(cap - 1, -1, -1))
        self.require_2hit = admit_probationary_only_on_2hit
        self.seen: set[tuple[int, int]] = set()

    def resident_keys(self) -> set[tuple[int, int]]:
        return set(self.prob.keys()) | set(self.prot.keys())

    def lookup(self, key: tuple[int, int]) -> bool:
        self.step_counter += 1
        if key in self.prot:
            self.prot.move_to_end(key)
            self.hits += 1
            return True
        if key in self.prob:
            sid = self.prob.pop(key)
            if len(self.prot) >= self.prot_cap:
                demoted_k, demoted_sid = self.prot.popitem(last=False)
                self.prob[demoted_k] = demoted_sid
            self.prot[key] = sid
            self.hits += 1
            return True
        self.misses += 1
        return False

    def maybe_admit(self, key: tuple[int, int]) -> None:
        if key in self.prob or key in self.prot:
            return
        if self.require_2hit and self.ar_active and key not in self.seen:
            self.seen.add(key)
            self.admission_rejections += 1
            return
        if self.free_slots:
            sid = self.free_slots.pop()
        elif self.prob:
            _, sid = self.prob.popitem(last=False)
            self.evictions += 1
        else:
            _, sid = self.prot.popitem(last=False)
            self.evictions += 1
        self.prob[key] = sid
        self.admissions += 1
        if self.ar_active:
            self.admitted_ever.add(key)


class WTinyLFUCache(BasePolicyCache):
    """W-TinyLFU: LRU Admission Window + Segmented LRU Main + Resetting TinyLFU filter."""

    def __init__(
        self,
        cap: int = CAP,
        window_slots: int = 16,
        protected_frac: float = 0.8,
        reset_every_steps: int = 1600,
        reset_on_ar: bool = True,
        capped_counter: int = 15,
    ):
        self.win_cap = window_slots
        main_cap = cap - window_slots
        self.prot_cap = int(main_cap * protected_frac)
        self.prob_cap = main_cap - self.prot_cap
        super().__init__(cap=cap, metadata_desc=f"W-TinyLFU(win={self.win_cap}, prob={self.prob_cap}, prot={self.prot_cap}, W={reset_every_steps})")
        self.win: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.prob: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.prot: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.free_slots = list(range(cap - 1, -1, -1))
        self.freq: Counter[tuple[int, int]] = Counter()
        self.reset_every_steps = reset_every_steps
        self.reset_on_ar = reset_on_ar
        self.capped_counter = capped_counter

    def resident_keys(self) -> set[tuple[int, int]]:
        return set(self.win.keys()) | set(self.prob.keys()) | set(self.prot.keys())

    def on_enter_ar(self) -> None:
        if self.reset_on_ar:
            self.freq.clear()
        super().on_enter_ar()

    def lookup(self, key: tuple[int, int]) -> bool:
        self.step_counter += 1
        if self.reset_every_steps > 0 and self.step_counter % self.reset_every_steps == 0:
            for k in list(self.freq.keys()):
                nv = self.freq[k] // 2
                if nv == 0:
                    del self.freq[k]
                else:
                    self.freq[k] = nv
        if self.freq[key] < self.capped_counter:
            self.freq[key] += 1

        if key in self.win:
            self.win.move_to_end(key)
            self.hits += 1
            return True
        if key in self.prot:
            self.prot.move_to_end(key)
            self.hits += 1
            return True
        if key in self.prob:
            sid = self.prob.pop(key)
            if len(self.prot) >= self.prot_cap:
                dk, dsid = self.prot.popitem(last=False)
                self.prob[dk] = dsid
            self.prot[key] = sid
            self.hits += 1
            return True
        self.misses += 1
        return False

    def maybe_admit(self, key: tuple[int, int]) -> None:
        if key in self.win or key in self.prob or key in self.prot:
            return
        if self.free_slots:
            sid = self.free_slots.pop()
            if len(self.win) < self.win_cap:
                self.win[key] = sid
            else:
                self.prob[key] = sid
            self.admissions += 1
            if self.ar_active:
                self.admitted_ever.add(key)
            return

        # Evict LRU from window; promote it into Main if its TinyLFU frequency >= Main LRU victim
        if len(self.win) >= self.win_cap and self.win:
            cand_k, cand_sid = self.win.popitem(last=False)
            self.win[key] = cand_sid
            if self.prob:
                vic_k = next(iter(self.prob))
                if self.freq.get(cand_k, 0) >= self.freq.get(vic_k, 0):
                    del self.prob[vic_k]
                    self.prob[cand_k] = cand_sid
                    # Swap slots conceptual (1 slot freed by vic_k)
                    self.evictions += 1
                    self.admissions += 1
                    if self.ar_active:
                        self.admitted_ever.add(key)
                else:
                    # cand_k rejected from Main, key took cand_k's slot in win
                    self.evictions += 1
                    self.admissions += 1
                    self.admission_rejections += 1
                    if self.ar_active:
                        self.admitted_ever.add(key)
            else:
                self.evictions += 1
                self.admissions += 1
                if self.ar_active:
                    self.admitted_ever.add(key)
        else:
            vic_k, vic_sid = self.prob.popitem(last=False) if self.prob else self.prot.popitem(last=False)
            if self.freq.get(key, 0) < self.freq.get(vic_k, 0):
                self.prob[vic_k] = vic_sid
                self.prob.move_to_end(vic_k, last=False)
                self.admission_rejections += 1
                return
            self.prob[key] = vic_sid
            self.evictions += 1
            self.admissions += 1
            if self.ar_active:
                self.admitted_ever.add(key)


class PerLayerPartitionedCache(BasePolicyCache):
    """40 independent per-layer caches summing to total cap = 160."""

    def __init__(self, quotas: list[int], sub_factory):
        assert sum(quotas) == CAP and len(quotas) == 40
        super().__init__(cap=CAP, metadata_desc=f"40 partitioned layer caches (min={min(quotas)}, max={max(quotas)})")
        self.layers = [sub_factory(q) for q in quotas]

    def resident_keys(self) -> set[tuple[int, int]]:
        res = set()
        for lc in self.layers:
            res |= lc.resident_keys()
        return res

    def on_enter_ar(self) -> None:
        for lc in self.layers:
            lc.on_enter_ar()
        super().on_enter_ar()

    def on_frame_start(self, frame_idx: int) -> None:
        for lc in self.layers:
            lc.on_frame_start(frame_idx)

    def lookup(self, key: tuple[int, int]) -> bool:
        self.step_counter += 1
        lid = key[0]
        hit = self.layers[lid].lookup(key)
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        return hit

    def maybe_admit(self, key: tuple[int, int]) -> None:
        lid = key[0]
        lc = self.layers[lid]
        if lc.cap <= 0:
            self.admission_rejections += 1
            return
        a0, e0, r0 = lc.admissions, lc.evictions, lc.admission_rejections
        lc.maybe_admit(key)
        self.admissions += lc.admissions - a0
        self.evictions += lc.evictions - e0
        self.admission_rejections += lc.admission_rejections - r0
        if self.ar_active and lc.admissions > a0:
            self.admitted_ever.add(key)


def simulate(name: str, cache: BasePolicyCache, batches: list[Batch]) -> dict:
    in_ar = False
    last_frame = -1
    layer_hits = Counter()
    layer_misses = Counter()
    frame_hits = Counter()
    frame_misses = Counter()
    ar_miss_keys_seen: set[tuple[int, int]] = set()
    ar_miss_key_counts = Counter()
    reloads_gate_def = 0
    first_ar_miss_from_pf_res = 0
    repeated_after_prior_evict = 0
    repeated_before_admission = 0
    occupancy_snapshots = {}

    for b in batches:
        if b.phase == "ar" and not in_ar:
            in_ar = True
            cache.on_enter_ar()
            res = cache.resident_keys()
            occupancy_snapshots["ar_start"] = {
                "resident": len(res),
                "L0_7": sum(1 for k in res if k[0] < 8),
                "L8_23": sum(1 for k in res if 8 <= k[0] < 24),
                "L24_39": sum(1 for k in res if k[0] >= 24),
            }
        if in_ar and b.frame_idx != last_frame:
            last_frame = b.frame_idx
            cache.on_frame_start(b.frame_idx)

        misses_in_batch = []
        for k in b.keys:
            hit = cache.lookup(k)
            if in_ar:
                if hit:
                    layer_hits[b.lid] += 1
                    frame_hits[b.frame_idx] += 1
                else:
                    layer_misses[b.lid] += 1
                    frame_misses[b.frame_idx] += 1
                    ar_miss_key_counts[k] += 1
                    was_ever_adm = k in cache.admitted_ever
                    if was_ever_adm:
                        reloads_gate_def += 1
                    if k in ar_miss_keys_seen:
                        if was_ever_adm:
                            repeated_after_prior_evict += 1
                        else:
                            repeated_before_admission += 1
                    elif was_ever_adm:
                        first_ar_miss_from_pf_res += 1
                    ar_miss_keys_seen.add(k)
                    misses_in_batch.append(k)
            else:
                if not hit:
                    misses_in_batch.append(k)

        for k in misses_in_batch:
            cache.maybe_admit(k)
        assert len(cache.resident_keys()) <= cache.cap, f"{name}: capacity exceeded ({len(cache.resident_keys())})"

        if in_ar and b.lid == 39 and b.frame_idx in (0, 7, 14, 19, 20, 23, 28):
            res = cache.resident_keys()
            occupancy_snapshots[f"F{b.frame_idx:02d}"] = {
                "resident": len(res),
                "L0_7": sum(1 for k in res if k[0] < 8),
                "L8_23": sum(1 for k in res if 8 <= k[0] < 24),
                "L24_39": sum(1 for k in res if k[0] >= 24),
            }

    unique_miss = len(ar_miss_key_counts)
    repeated_misses = cache.misses - unique_miss
    assert repeated_after_prior_evict + repeated_before_admission == repeated_misses
    req = cache.hits + cache.misses
    return {
        "name": name,
        "metadata_overhead": cache.metadata_desc,
        "ar_requests": req,
        "ar_hits": cache.hits,
        "ar_misses": cache.misses,
        "ar_hit_rate_pct": round(100.0 * cache.hits / req, 2),
        "unique_miss_keys": unique_miss,
        "repeated_misses": repeated_misses,
        "reloads_after_eviction": reloads_gate_def,
        "first_ar_miss_from_pf_res": first_ar_miss_from_pf_res,
        "repeated_after_prior_evict": repeated_after_prior_evict,
        "repeated_misses_before_admission": repeated_before_admission,
        "ar_admissions": cache.admissions,
        "ar_evictions": cache.evictions,
        "ar_rejections": cache.admission_rejections,
        "rejection_rate_pct": round(100.0 * cache.admission_rejections / max(1, cache.misses), 2),
        "per_layer_hits": [layer_hits[l] for l in range(40)],
        "per_layer_hit_rates": [round(100.0 * layer_hits[l] / (layer_hits[l] + layer_misses[l]), 2) for l in range(40)],
        "per_frame_hits": [frame_hits[f] for f in range(29)],
        "per_frame_hit_rates": [round(100.0 * frame_hits[f] / (frame_hits[f] + frame_misses[f]), 2) for f in range(29)],
        "occupancy_snapshots": occupancy_snapshots,
    }


def validate_baseline_exact(batches: list[Batch], trace_events: list[dict]) -> dict:
    sim = AdaptiveLFUCache(cap=CAP)
    # Verify step-by-step against trace_events AND audit_promoted.json!
    audit_ref = json.loads(AUDIT_PROMOTED.read_text())
    sim_lookups = []
    sim_admits = []
    in_ar = False
    last_frame = -1
    pf_snap = None

    for b in batches:
        if b.phase == "ar" and not in_ar:
            in_ar = True
            pf_snap = {
                "step_counter": sim.step_counter,
                "hits": sim.hits,
                "misses": sim.misses,
                "admissions": sim.admissions,
                "evictions": sim.evictions,
                "admission_rejections": sim.admission_rejections,
                "resident_count": len(sim.lfu_map),
                "lfu_map": [[str(k), int(v)] for k, v in sorted(sim.lfu_map.items(), key=lambda kv: str(kv[0]))],
                "last_used": [[str(k), int(v)] for k, v in sorted(sim.last_used.items(), key=lambda kv: str(kv[0]))],
                "freq": [[str(k), int(v)] for k, v in sorted(sim.freq.items(), key=lambda kv: str(kv[0]))],
            }
            sim.on_enter_ar()
        if in_ar and b.frame_idx != last_frame:
            last_frame = b.frame_idx
            sim.on_frame_start(b.frame_idx)

        misses = []
        for k in b.keys:
            hit = sim.lookup(k)
            sim_lookups.append((sim.step_counter, b.phase, b.frame_idx, k[0], k[1], "hit" if hit else "miss", int(sim.lfu_map[k]) if hit else None))
            if not hit:
                misses.append(k)
        for k in misses:
            had_free = bool(sim.free_slots)
            vk = None
            if not had_free and k not in sim.lfu_map:
                vk = sim._min_victim[0] if sim._min_victim is not None else min(sim.lfu_map.keys(), key=lambda x: (sim.freq.get(x, 0), sim.last_used.get(x, 0)))
            sim.maybe_admit(k)
            dec = "admitted_free_slot" if had_free else ("admitted_with_eviction" if k in sim.lfu_map else "rejected")
            sim_admits.append((sim.step_counter, k[0], k[1], dec, [int(vk[0]), int(vk[1])] if vk is not None else None))

    ar_snap = {
        "step_counter": sim.step_counter,
        "hits": sim.hits,
        "misses": sim.misses,
        "admissions": sim.admissions,
        "evictions": sim.evictions,
        "admission_rejections": sim.admission_rejections,
        "resident_count": len(sim.lfu_map),
        "lfu_map": [[str(k), int(v)] for k, v in sorted(sim.lfu_map.items(), key=lambda kv: str(kv[0]))],
        "last_used": [[str(k), int(v)] for k, v in sorted(sim.last_used.items(), key=lambda kv: str(kv[0]))],
        "freq": [[str(k), int(v)] for k, v in sorted(sim.freq.items(), key=lambda kv: str(kv[0]))],
    }

    ref_lookups = [(e["req_idx"], e["phase"], e["frame_idx"], e["lid"], e["eid"], e["outcome"], e["slot_id"]) for e in trace_events if e["event_type"] == "lookup"]
    ref_admits = [(e["at_step"], e["lid"], e["eid"], e["decision"], e["victim_key"]) for e in trace_events if e["event_type"] == "admit"]

    assert sim_lookups == ref_lookups, "Lookup replay mismatch!"
    assert sim_admits == ref_admits, "Admit/evict replay mismatch!"
    assert pf_snap == audit_ref["pf_cache"], "PF final state mismatch!"
    assert ar_snap == audit_ref["ar_cache"], "AR final state mismatch!"

    return {
        "lookups_exact_match": len(sim_lookups),
        "admits_exact_match": len(sim_admits),
        "pf_cache_bit_exact": True,
        "ar_cache_bit_exact": True,
    }


def main() -> None:
    trace_events, batches, overhead = load_trace_batches()
    replay_val = validate_baseline_exact(batches, trace_events)
    print("Phase 2 Baseline Replay VALIDATED 100%:", replay_val)

    # Phase 3: Isolated Single-Change Policy Experiments (baseline control + A..F)
    isolated_specs = [
        ("Baseline_S4_A", lambda: AdaptiveLFUCache(cap=CAP)),
        # A. Prefill-to-AR state reset
        ("A1_reset_pf_freq_only", lambda: AdaptiveLFUCache(cap=CAP, reset_freq_on_ar=True, metadata_desc="Same as S4_A; resets freq at AR entry")),
        ("A2_reset_all_pf_state", lambda: AdaptiveLFUCache(cap=CAP, clear_all_on_ar=True, metadata_desc="Same as S4_A; clean cold AR start")),
        # B. Faster / configurable frequency decay
        ("B1_decay_every_1f", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=1, metadata_desc="Same as S4_A (decay_every_frames=1)")),
        ("B2_decay_every_2f", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=2, metadata_desc="Same as S4_A (decay_every_frames=2)")),
        ("B3_decay_every_4f", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=4, metadata_desc="Same as S4_A (decay_every_frames=4)")),
        ("B4_decay_every_5f", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=5, metadata_desc="Same as S4_A (decay_every_frames=5)")),
        ("B5_decay_every_8f", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=8, metadata_desc="Same as S4_A (decay_every_frames=8)")),
        ("B6_decay_every_10f", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=10, metadata_desc="Same as S4_A (decay_every_frames=10)")),
        # C. Frequency capping
        ("C1_freq_cap_2", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=2, metadata_desc="Same as S4_A (max freq=2)")),
        ("C2_freq_cap_3", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=3, metadata_desc="Same as S4_A (max freq=3)")),
        ("C3_freq_cap_4", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=4, metadata_desc="Same as S4_A (max freq=4)")),
        ("C4_freq_cap_6", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=6, metadata_desc="Same as S4_A (max freq=6)")),
        ("C5_freq_cap_8", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=8, metadata_desc="Same as S4_A (max freq=8)")),
        # D. TinyLFU-style admission
        ("D1_tinylfu_step1600_cap15", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=0, decay_every_steps=1600, freq_cap=15, doorkeeper=False, metadata_desc="Counter + step W=1600 halving, cap=15 (~150 KiB CPU)")),
        ("D2_tinylfu_doorkeeper_step1600", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=0, decay_every_steps=1600, freq_cap=15, doorkeeper=True, metadata_desc="Doorkeeper set + W=1600 halving, cap=15 (~160 KiB CPU)")),
        ("D3_wtinylfu_win16_prot80_w1600", lambda: WTinyLFUCache(cap=CAP, window_slots=16, protected_frac=0.8, reset_every_steps=1600, reset_on_ar=False)),
        ("D4_wtinylfu_win8_prot80_w1600", lambda: WTinyLFUCache(cap=CAP, window_slots=8, protected_frac=0.8, reset_every_steps=1600, reset_on_ar=False)),
        # E. Recency-aware admission & eviction
        ("E1_pure_lru", lambda: LRUCache(cap=CAP, require_second_hit=False)),
        ("E2_lfu_always_admit", lambda: AdaptiveLFUCache(cap=CAP, always_admit=True, metadata_desc="Same as S4_A; no rejection gate (always admit)")),
        ("E3_lru_2hit_doorkeeper", lambda: LRUCache(cap=CAP, require_second_hit=True, window_reset_ar=False)),
        ("E4_lrfu_frame_penalty_0.5", lambda: AdaptiveLFUCache(cap=CAP, recency_alpha_per_frame=0.5, metadata_desc="S4_A + (freq - 0.5*age_frames) score")),
        ("E5_lrfu_step_lambda_0.999", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=0, lrfu_step_lambda=0.999, metadata_desc="Continuous exp decay lambda=0.999/step (~160 KiB CPU)")),
        ("E6_slru_prob80_prot80", lambda: SLRUCache(cap=CAP, protected_frac=0.5)),
        ("E7_slru_prob32_prot128", lambda: SLRUCache(cap=CAP, protected_frac=0.8)),
        # F. Per-layer allocation vs global competition (preserving exact S4_A Adaptive LFU per layer)
        ("F1_per_layer_equal_4_lfu", lambda: PerLayerPartitionedCache([4] * 40, lambda q: AdaptiveLFUCache(cap=q))),
        ("F2_band_weighted_lfu_1_2_4_6_7", lambda: PerLayerPartitionedCache([1]*8 + [2]*8 + [4]*8 + [6]*8 + [7]*8, lambda q: AdaptiveLFUCache(cap=q))),
        ("F3_per_layer_adaptive_lfu_0_2_4_6_8", lambda: PerLayerPartitionedCache([0]*8 + [2]*8 + [4]*8 + [6]*8 + [8]*8, lambda q: AdaptiveLFUCache(cap=q))),
    ]

    isolated_results = [simulate(name, factory(), batches) for name, factory in isolated_specs]
    base = isolated_results[0]
    for r in isolated_results:
        r["delta_hits"] = r["ar_hits"] - base["ar_hits"]
        r["delta_misses"] = r["ar_misses"] - base["ar_misses"]
        r["delta_hit_rate_pp"] = round(r["ar_hit_rate_pct"] - base["ar_hit_rate_pct"], 2)
        r["rel_miss_change_pct"] = round(100.0 * (r["ar_misses"] - base["ar_misses"]) / base["ar_misses"], 2)
        r["delta_repeated_misses"] = r["repeated_misses"] - base["repeated_misses"]

    # Phase 5: Combined Policy Explorations (informed directly by Phase 3 winners F3, F2, C4, D2)
    q_band_02468 = [0]*8 + [2]*8 + [4]*8 + [6]*8 + [8]*8
    q_band_12467 = [1]*8 + [2]*8 + [4]*8 + [6]*8 + [7]*8
    combined_specs = [
        # Combining Phase 3 Winner F3 (0,2,4,6,8) & F2 (1,2,4,6,7) with C4 (fcap=6), D2, A1/A2, B5/B6, LRU/SLRU
        ("Comb01_F3_02468_plus_fcap6", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, freq_cap=6))),
        ("Comb02_F3_02468_plus_fcap4", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, freq_cap=4))),
        ("Comb02b_F3_02468_fcap4_reset_pf", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, freq_cap=4, clear_all_on_ar=True))),
        ("Comb02c_F3_02468_fcap4_decay8f", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, freq_cap=4, decay_every_frames=8))),
        ("Comb03_F3_02468_plus_decay10f_fcap6", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, decay_every_frames=10, freq_cap=6))),
        ("Comb04_F3_02468_plus_doorkeeper_w1600", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, decay_every_frames=0, decay_every_steps=1600, freq_cap=15, doorkeeper=True))),
        ("Comb05_F3_02468_plus_reset_all_pf", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: AdaptiveLFUCache(cap=q, clear_all_on_ar=True))),
        ("Comb06_F3_02468_plus_pure_lru", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: LRUCache(cap=q))),
        ("Comb07_F3_02468_plus_slru_p50", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: SLRUCache(cap=q, protected_frac=0.5))),
        ("Comb08_F3_02468_plus_lru_2hit", lambda: PerLayerPartitionedCache(q_band_02468, lambda q: LRUCache(cap=q, require_second_hit=True))),
        ("Comb09_F2_12467_plus_fcap6", lambda: PerLayerPartitionedCache(q_band_12467, lambda q: AdaptiveLFUCache(cap=q, freq_cap=6))),
        ("Comb10_F2_12467_plus_pure_lru", lambda: PerLayerPartitionedCache(q_band_12467, lambda q: LRUCache(cap=q))),
        ("Comb11_F2_12467_plus_decay10f_fcap6", lambda: PerLayerPartitionedCache(q_band_12467, lambda q: AdaptiveLFUCache(cap=q, decay_every_frames=10, freq_cap=6))),
        # Global combinations of C4 (fcap=6) & D2 (doorkeeper) & A2 (PF reset) & B6 (decay=10)
        ("Comb12_global_fcap6_plus_reset_pf_freq", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=6, reset_freq_on_ar=True, metadata_desc="Global fcap=6 + reset PF freq")),
        ("Comb13_global_fcap6_plus_reset_all_pf", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=6, clear_all_on_ar=True, metadata_desc="Global fcap=6 + clear PF state")),
        ("Comb14_global_fcap6_plus_doorkeeper", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=6, doorkeeper=True, metadata_desc="Global fcap=6 + doorkeeper")),
        ("Comb15_global_fcap6_plus_decay10f", lambda: AdaptiveLFUCache(cap=CAP, freq_cap=6, decay_every_frames=10, metadata_desc="Global fcap=6 + decay 10f")),
        ("Comb16_global_doorkeeper_step1600_fcap8", lambda: AdaptiveLFUCache(cap=CAP, decay_every_frames=0, decay_every_steps=1600, freq_cap=8, doorkeeper=True, metadata_desc="TinyLFU doorkeeper + W=1600 + fcap=8")),
        ("Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8", lambda: PerLayerPartitionedCache(
            q_band_02468,
            lambda q: (LRUCache(cap=q) if q >= 8 else AdaptiveLFUCache(cap=q, freq_cap=4, clear_all_on_ar=True)),
        )),
    ]
    combined_results = [simulate(name, factory(), batches) for name, factory in combined_specs]
    for r in combined_results:
        r["delta_hits"] = r["ar_hits"] - base["ar_hits"]
        r["delta_misses"] = r["ar_misses"] - base["ar_misses"]
        r["delta_hit_rate_pp"] = round(r["ar_hit_rate_pct"] - base["ar_hit_rate_pct"], 2)
        r["rel_miss_change_pct"] = round(100.0 * (r["ar_misses"] - base["ar_misses"]) / base["ar_misses"], 2)
        r["delta_repeated_misses"] = r["repeated_misses"] - base["repeated_misses"]

    def belady_min(seq, cap_b):
        if cap_b <= 0:
            return 0, len(seq)
        pos = defaultdict(deque)
        for i, k in enumerate(seq):
            pos[k].append(i)
        cset = set()
        heap = []
        hits = 0
        for k in seq:
            pos[k].popleft()
            nxt = pos[k][0] if pos[k] else 10**9
            if k in cset:
                hits += 1
                heapq.heappush(heap, (-nxt, k))
            else:
                if len(cset) >= cap_b:
                    while heap:
                        _, vk = heapq.heappop(heap)
                        if vk in cset:
                            cset.remove(vk)
                            break
                cset.add(k)
                heapq.heappush(heap, (-nxt, k))
        return hits, len(seq) - hits

    ar_seq = [k for b in batches if b.phase == "ar" for k in b.keys]
    opt_g_h, opt_g_m = belady_min(ar_seq, CAP)
    opt_f3_h = sum(belady_min([k for k in ar_seq if k[0] == l], q_band_02468[l])[0] for l in range(40))
    opt_eq_h = sum(belady_min([k for k in ar_seq if k[0] == l], 4)[0] for l in range(40))

    raw_metrics = {
        "baseline_replay_validation": replay_val,
        "trace_overhead": overhead,
        "clairvoyant_belady_bounds": {
            "global_opt_160": {"hits": opt_g_h, "misses": opt_g_m, "hit_rate_pct": round(100.0 * opt_g_h / len(ar_seq), 2)},
            "band_02468_opt": {"hits": opt_f3_h, "misses": len(ar_seq) - opt_f3_h, "hit_rate_pct": round(100.0 * opt_f3_h / len(ar_seq), 2)},
            "equal_4_opt": {"hits": opt_eq_h, "misses": len(ar_seq) - opt_eq_h, "hit_rate_pct": round(100.0 * opt_eq_h / len(ar_seq), 2)},
        },
        "isolated_results": isolated_results,
        "combined_results": combined_results,
    }
    (PHASE2_DIR / "raw_metrics.json").write_text(json.dumps(raw_metrics, indent=2) + "\n")

    print("\n=== PHASE 3 ISOLATED SUMMARY ===")
    for r in sorted(isolated_results, key=lambda x: -x["ar_hits"]):
        print(f"{r['name']:36s} hits={r['ar_hits']:4d} ({r['delta_hits']:+4d}) hr={r['ar_hit_rate_pct']:5.2f}% ({r['delta_hit_rate_pp']:+5.2f}pp) miss={r['ar_misses']:4d} ({r['delta_misses']:+5d}, {r['rel_miss_change_pct']:+5.2f}%) rep={r['repeated_misses']:4d} reload={r['reloads_after_eviction']:4d} pre_rej={r['repeated_misses_before_admission']:4d} rej={r['ar_rejections']:4d} ({r['rejection_rate_pct']:5.1f}%) evict={r['ar_evictions']:4d}")

    print("\n=== PHASE 5 COMBINED SUMMARY ===")
    for r in sorted(combined_results, key=lambda x: -x["ar_hits"]):
        print(f"{r['name']:46s} hits={r['ar_hits']:4d} ({r['delta_hits']:+4d}) hr={r['ar_hit_rate_pct']:5.2f}% ({r['delta_hit_rate_pp']:+5.2f}pp) miss={r['ar_misses']:4d} ({r['delta_misses']:+5d}, {r['rel_miss_change_pct']:+5.2f}%) rep={r['repeated_misses']:4d} reload={r['reloads_after_eviction']:4d} pre_rej={r['repeated_misses_before_admission']:4d} rej={r['ar_rejections']:4d} evict={r['ar_evictions']:4d}")


if __name__ == "__main__":
    main()
