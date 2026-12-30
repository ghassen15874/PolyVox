# Experiment 21A — Controlled VRAM Expert Cache Capacity Sweep

**Verdict (`cap = 216`):** **`PROMOTION CANDIDATE — all gates passed`** *(isolated prototype only; production `S4_A` remains untouched pending review)*.  
**Verdict (`cap = 200`):** **`NO-GO — performance threshold not met`** (`+0.4251 s` E2E median gain `< 0.50 s`).

## Summary

- **Phase 0 Audit ([phase0_vram_budget_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/phase0_vram_budget_audit.md)):** Measured `cudaMemGetInfo` (`3,817.75 MiB` free / `3,897.50 MiB` CUDA total), `S4_A` peak (`3,493.24 MiB` alloc / `3,532.00 MiB` reserved, `237.75 MiB` CUDA free), and `HARD_VRAM_RESERVED_LIMIT_MIB = 3,788.8 MiB`. Selected **`cap = 200`** (`~136.8 MiB` margin) and **`cap = 216`** (`~88.8 MiB >= 64 MiB` margin with `20 MiB` allocator cushion). **`cap = 240` was prohibited** (`16.7 MiB < 64 MiB` guard margin and physical CUDA OOM).
- **Phase 2 Correctness & Safety Gates:** Both `cap = 200` and `cap = 216` passed `319/319` exact tokens, natural EOS `248046`, WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `step_counter=12011`, `0` pinned stalls, valid cache keys/tensors, and zero swap (`VmSwap = 0`).
- **Phase 3/4 Results:**
  - `cap = 200` (`3` balanced pairs): `31.3283 -> 30.9032 s` E2E median (**`+0.4251 s`**, `< 0.50 s`), `2,002` AR hits (`21.57%`, `-260` misses).
  - **`cap = 216` (`5` balanced pairs, `10` clean runs):** `30.3642 -> 29.6852 s` E2E median (**`+0.6790 s`**, mean `+0.9200 s`; `3`-pair median `+0.6284 s`; `5/5` pairs positive; `0` swap regressions), `16.3011 -> 15.8769 s` AR median (**`+0.4242 s`**), `2,092` AR hits (**`22.54%`**, **`-350` misses**, `-440 ms` H2D DMA, `-274 ms` `.tolist()`), `peak_reserved = 3,700.0 MiB` (**`88.8 MiB` headroom `>= 64 MiB`**).

## Deliverables

- [experiment21a_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/experiment21a_report.md) — Complete Sections A–E report.
- [phase0_vram_budget_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/phase0_vram_budget_audit.md) — Mandatory pre-execution VRAM budget & headroom proof.
- [exp21a_cache_cap_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/exp21a_cache_cap_engine.py) — Isolated `Exp21ACacheCapEngine(PromotedDrama3Engine)` changing only `cache_cap`.
- [test_exp21a_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/test_exp21a_gates.py) — Phase 2 correctness, VRAM safety, and repeated-read cache audit harness.
- [exp21a_benchmark.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/exp21a_benchmark.py) — Clean balanced interleaved benchmark and separate component audit runner.
- [experiment21a_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/experiment21a_results.json) — Machine-readable Phase 2, Phase 3, and audit metrics.
- [runs/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/) — Raw per-run JSONs, WAVs, and frame tensors.
- [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/SHA256SUMS) — Checksums for all Experiment 21A deliverables.
