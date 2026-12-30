# Experiments Archive (`experiments/`)

All research, benchmarking, and validation artifacts are separated strictly by model family:

```text
experiments/
├── drama3/    # DRAMA 3 baseline, FP8 optimization (exp1..exp23), Q4 (E1..E7)
├── moss/      # MOSS-TTS v1.5 baseline, M-Exp3* co-existence, tokenizer recovery, perf
├── s2/        # Fish Audio S2-Pro CUDA PoC, long-clip codec, Studio integration checks
└── shared/    # Cross-engine comparison and unified voice reports
```

## Preservation & Runtime Rules

1. **No Production Runtime Dependencies:** `engines/` and `server/` must never import scripts or load weights from `experiments/`.
2. **Canonical Model References:** Experiments that need model checkpoints reference `models/drama3-fp8/`, `models/drama3-q4/`, `models/moss/`, or `models/s2/` instead of storing private checkpoint copies.
3. **Immutable Historical Evidence:** Preserve unique JSON telemetry, WAV outputs, reports, and `SHA256SUMS` manifests across all campaigns.
