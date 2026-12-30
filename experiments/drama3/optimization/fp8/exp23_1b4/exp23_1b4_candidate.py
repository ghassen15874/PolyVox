"""Experiment 23.1B-4 — Isolated Combined Candidate: Comb17 + B2 Coalesced Expert I/O + B3 Pinned Dense Staging.

Combines WITHOUT modifying Production, S4_A, `src/inference.py`, `src/dac_codec.py`,
`exp23_1b2_candidate.py`, or `exp23_1b3_candidate.py`:
  1. Production `Comb17` cache policy (`cache_cap=160`, `480.12 MiB` VRAM pool, `[0, 2, 4, 6, 8]` quotas).
  2. Exp 23.1B-2 `Exp23CoalescedExpertEngine` (`6 -> 2` `os.preadv` per expert, zero extra bytes/RAM).
  3. Exp 23.1B-3 `Exp23PinnedDenseStagingEngine` (bounded `2 x 8 MiB = 16.00 MiB` pinned ping-pong
     pool for `_get_dense_gpu` tensors >= 64 KiB, zero extra CPU memcpy or dynamic `pin_memory`).

MRO `(Exp23CombinedEngine, Exp23PinnedDenseStagingEngine, Exp23CoalescedExpertEngine, PromotedDrama3Engine)`:
  - `B3.__init__` -> `B2.__init__` -> `PromotedDrama3Engine.__init__`
  - `B2` installs coalesced expert reader + lockless worker telemetry on `self.executor`
  - `B3` allocates dedicated `_dense_copy_stream` and `2 x 8 MiB` staging buffers
  - `close()` synchronizes `_dense_copy_stream`, frees dense staging buffers, then runs `PromotedDrama3Engine.close()`.
"""

from __future__ import annotations

from pathlib import Path

from experiments.exp23.phase1b2.exp23_1b2_candidate import Exp23CoalescedExpertEngine
from experiments.exp23_1b3.exp23_1b3_candidate import Exp23PinnedDenseStagingEngine


class Exp23CombinedEngine(Exp23PinnedDenseStagingEngine, Exp23CoalescedExpertEngine):
    """Combined B2 Coalesced Expert I/O + B3 16 MiB Pinned Dense H2D Staging on Comb17."""

    def __init__(self, model_dir: Path, **kwargs) -> None:
        self._combined_closed: bool = False
        super().__init__(model_dir=model_dir, **kwargs)

        # Static post-init integration invariants
        assert self.vram_cache.policy == "hybrid_comb17"
        assert self.vram_cache.cap == 160
        assert len(self._coalesced_expert_locs) == 10240
        assert len(self._dense_stage_bufs) == 2
        assert self.total_dense_stage_pinned_bytes == 16 * 1024 * 1024
        assert self.io_workers == 4
        assert self._total_pinned_pool == 24

    def close(self) -> None:
        if self._combined_closed:
            return
        self._combined_closed = True
        super().close()
