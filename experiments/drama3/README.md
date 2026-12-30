# DRAMA 3 Experiments (`experiments/drama3/`)

Chronological engineering campaign enabling `35.9 B` Fish Audio Drama 3 on a `4 GiB` RTX 3050 Laptop GPU (`sm_86`):

- `baseline/` — Initial checkpoint structural audit (`profile_baseline.py`), 40-layer SSD streaming PoC, early memory/inference logs (`logs/`), and `optimization_baseline/`.
- `optimization/fp8/` — FP8 E4M3 optimization progression from ~144 s (`Exp1`) down to `~30–32 s` (`Exp23.1B-4` Comb17 + coalesced `preadv` + reusable 16 MiB pinned dense staging) promoted into immutable `src/drama3_optimized_engine.py`.
- `optimization/q4/` — Local W4A16 symmetric G=128 quantization (`runtime_ref/`) and VRAM campaign:
  - `e1/` — Cache capacity sweep (`310` vs `400..1000` slots)
  - `e2/` — Async prefetch lookahead (rejected due to wasted I/O)
  - `e3/` — GPU residency placement (`embed_cand` + `audio_decoder_mtp_shared`)
  - `e4/` — Triton kernel fusion tuning
  - `e5/` — CUDA graph micro-capture evaluation
  - `e6/` — Combined **`e6_safe_800`** (`3,126–3,296 MiB` peak) vs `e6_fast_360` and multilingual/cloning quality gate
  - `e7/` — Production readiness validation (`E7-A` VRAM pressure, `E7-B` 8-cycle stability, `E7-C` FP8 vs Q4 perceptual regression, `E7-D` cold-start profiling -> [E7_STABILITY_AND_QUALITY_REPORT.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/drama3/optimization/q4/e7/E7_STABILITY_AND_QUALITY_REPORT.md))
- `reports/` — Consolidated optimization logs ([OPTIMIZATION_PROGRESS_LOG.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/drama3/reports/OPTIMIZATION_PROGRESS_LOG.md), [Q4_FEASIBILITY_AND_BENCHMARK_REPORT.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/drama3/reports/Q4_FEASIBILITY_AND_BENCHMARK_REPORT.md), [Q4_VRAM_CAMPAIGN_REPORT.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/drama3/reports/Q4_VRAM_CAMPAIGN_REPORT.md)).
