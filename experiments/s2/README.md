# Fish Audio S2-Pro Experiments (`experiments/s2/`)

Native C++/CUDA PoC and long-clip codec investigation for `fish-s2-pro` (Research Use Only):

- `baseline/phase1/` — Monitored CLI PoC (`--gpu-layers 36 --codec-cpu --threads 4`), reference WAV outputs, and initial logs.
- `optimization/phase1_5/` — Long-clip CPU codec bottleneck analysis (`--stream-decode-stride 4096` single-pass offline decode).
- `benchmarks/` — `phase2_verify/` and `phase3_verify/` integration and cross-engine voice verification runs.
- `reports/` — `S2_FEASIBILITY_AUDIT.md`, `S2_PRO_EXECUTION_PLAN.md`, `S2_PRO_PHASE1_RESULTS.md`, `S2_PRO_PHASE1_5_CODEC_RESULTS.md`, `S2_PRO_PHASE2_INTEGRATION_REPORT.md`.
