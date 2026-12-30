"""Production DRAMA 3 W4A16 (Q4 G=128) runtime and Studio adapter (`e6_safe_800`)."""

from engines.drama3_q4.adapter import Drama3Q4Engine
from engines.drama3_q4.runtime import (
    E6_QUOTAS_800,
    HARD_VRAM_RESERVED_LIMIT_MIB,
    Q4_COMB17_QUOTAS,
    Drama3Q4RuntimeEngine,
)

__all__ = [
    "Drama3Q4Engine",
    "Drama3Q4RuntimeEngine",
    "E6_QUOTAS_800",
    "Q4_COMB17_QUOTAS",
    "HARD_VRAM_RESERVED_LIMIT_MIB",
]
