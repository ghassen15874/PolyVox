"""Experiment 23.1B-2 — Isolated Coalesced Expert Read Candidate.

Subclasses Production `PromotedDrama3Engine` (`Comb17`, `cache_cap=160`) without modifying
Production, S4_A backup, `src/inference.py`, or `src/dac_codec.py`, and without changing
`io_workers=4`, pinned pool (`24`), cache policy, CPU affinity, or H2D/CUDA behavior.

Combines ONLY the proven physically contiguous `[down, gate, up]` ranges of each expert:
  - Weights: `3,145,728 B` (`0` gap across `10,240/10,240` experts) -> 1 `os.preadv` scatter
    directly into `[slot.mvs[2], slot.mvs[0], slot.mvs[1]]`.
  - Scales:  `768 B` (`0` gap across `10,240/10,240` experts) -> 1 `os.preadv` scatter
    directly into `[slot.mvs[5], slot.mvs[3], slot.mvs[4]]`.
Reduces expert `os.preadv` syscalls from 6 -> 2 per expert with 0 extra bytes read or copied.
"""

from __future__ import annotations

import os
import types
from concurrent.futures import ThreadPoolExecutor

from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_S_BYTES,
    EXPERT_W_BYTES,
    ExpertPinnedSlot,
)
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import (
    install_lockless_worker_telemetry,
)
from src.drama3_optimized_engine import PromotedDrama3Engine


class Exp23CoalescedExpertEngine(PromotedDrama3Engine):
    """Isolated candidate coalescing contiguous [down, gate, up] expert weight & scale preadvs."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._coalesced_expert_locs: dict[str, tuple[int, int, int, int, int, int]] = {}
        self._verify_and_build_coalesced_locs()
        self._install_coalesced_reader()

    def _verify_and_build_coalesced_locs(self) -> None:
        assert self.reader is not None
        expected_w = 3 * EXPERT_W_BYTES
        expected_s = 3 * EXPERT_S_BYTES
        for ep, locs in self.reader.expert_locs.items():
            gw, uw, dw, gs, us, ds = locs
            # Require identical fd, exact contiguous d -> g -> u layout, zero gaps
            assert gw[0] == uw[0] == dw[0], f"Weight shard mismatch on {ep}"
            assert dw[1] + dw[2] == gw[1] and gw[1] + gw[2] == uw[1], f"Non-contiguous weights on {ep}: {locs}"
            assert gs[0] == us[0] == ds[0], f"Scale shard mismatch on {ep}"
            assert ds[1] + ds[2] == gs[1] and gs[1] + gs[2] == us[1], f"Non-contiguous scales on {ep}: {locs}"
            assert dw[2] + gw[2] + uw[2] == expected_w
            assert ds[2] + gs[2] + us[2] == expected_s
            self._coalesced_expert_locs[ep] = (dw[0], dw[1], expected_w, ds[0], ds[1], expected_s)

    def _install_coalesced_reader(self) -> None:
        assert self.reader is not None and self.executor is not None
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
        # Restore original executor.submit method so install_lockless_worker_telemetry binds read_expert_coalesced
        self.executor.submit = types.MethodType(ThreadPoolExecutor.submit, self.executor)  # type: ignore[method-assign]
        install_lockless_worker_telemetry(self)
        self.reset_promoted_stats(clear_prefill=True)
