"""Experiment 21A — Isolated VRAM Expert Cache Capacity Wrapper.

Extends `PromotedDrama3Engine` (`src/drama3_optimized_engine.py`) changing ONLY
`cache_cap`. All other S4_A production parameters (`io_workers=4`,
`pinned_pool_size=24`, `cache_policy="adaptive_lfu"`, `decay_every_frames=20`,
`n_miss_slots=8`, `vram_dense_mb=2740`, S4_A Prefill lookahead, OOO_W4 AR
schedule, FP8 dequantization semantics, and CPU runtime) remain identical.
"""

from __future__ import annotations

from pathlib import Path

from src.drama3_optimized_engine import PromotedDrama3Engine


SAFE_MAX_CAP_PHASE0 = 216  # Preserves >= 64 MiB below 3788.8 MiB guard per Phase 0 audit


class Exp21ACacheCapEngine(PromotedDrama3Engine):
    """Isolated Experiment 21A engine varying only `cache_cap`."""

    def __init__(
        self,
        model_dir: Path,
        cache_cap: int = 200,
        audit_events: bool = False,
        audit_invariants: bool = False,
    ) -> None:
        if cache_cap > SAFE_MAX_CAP_PHASE0:
            raise ValueError(
                f"cache_cap={cache_cap} exceeds Phase 0 safe limit ({SAFE_MAX_CAP_PHASE0}) "
                f"required to retain >= 64 MiB headroom below 3788.8 MiB VRAM guard."
            )
        super().__init__(
            model_dir=model_dir,
            io_workers=4,
            pinned_pool_size=24,
            cache_cap=cache_cap,
            audit_events=audit_events,
            audit_invariants=audit_invariants,
        )
