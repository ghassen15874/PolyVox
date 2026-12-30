# M-Exp 3A — Isolated FP32 LM-head validation

Generated: 2026-12-10 11:36:58 -0500

## Decision

**CONDITIONAL GO — proceed to actual MOSS hidden-state validation and controlled model-memory coexistence testing.**

The isolated result is reproducible across the tested thread counts in this run: contiguous FP32 materialization is 10.6–12.2× faster than the original FP16 mmap projection, and the tested full output vector is bit-identical to the FP16 mixed-dtype reference for the deterministic synthetic vector. The measured conversion cost is about 1.4–1.5 seconds. Peak process RSS reaches about 6.0 GiB; this must be evaluated alongside the real MOSS backbone before any runtime prototype. These results do not establish model-level quality parity or safe coexistence with the backbone.

## Environment audit

- Project: `/home/kali/Desktop/Drama3-AirLLM`
- Interpreter: `/home/kali/.pyshare/environments/drama3-airllm/bin/python`
- Python: `3.13.15 (main, Aug 11 2026, 08:30:27) [GCC 16.2.0]`
- NumPy: `2.5.5`
- BLAS: `scipy-openblas 0.3.34.237.2`
- CPU: Intel Core i5-11320H; 8 logical CPUs; affinity `[0, 1, 2, 3, 4, 5, 6, 7]`
- RAM: 15779 MiB total; 10837 MiB available at audit
- Swap: 16166 MiB total; 296 MiB used at audit
- Thread environment was unset in the parent process. Each child set all six requested thread variables before importing NumPy.
- Direct OpenBLAS runtime introspection confirmed effective thread counts 1, 2, and 4 in their corresponding child processes.

### Source matrix

- Path: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy`
- Shape: `[155648, 4096]`; source dtype FP16; 15778.84 bytes of tensor data (1.19 GiB)
- SHA256: `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166`
- The source is opened read-only via NumPy mmap. Its hash matched after all runs and report generation.

## Benchmark protocol

- Six fresh subprocesses, run sequentially: FP16 mmap and FP32 materialized at 1, 2, and 4 OpenBLAS threads.
- Each run used the same deterministic FP32 vector (`default_rng(20261210)`), 5 warmups, and 50 measured MatVec iterations.
- MatVec wall time and process CPU time were recorded separately from Argmax wall and CPU time.
- Recorded first MatVec wall/CPU time, mmap load time, FP32 conversion time, median/mean/P90/std/min/max, RSS, minor/major faults, system available RAM, swap page deltas, CPU affinity, and frequency/thermal snapshots.
- Memory guards: abort below 5 GiB system `MemAvailable`, above 8 GiB process peak RSS, or if projected conversion reserve is insufficient. No package installation or system configuration change.
- Candidate order alternated by thread count. Each run uses a new process.

## Results

| Threads | FP16 mmap median | FP32 median | Speedup | FP32 conversion | Break-even tokens | Peak RSS FP16 / FP32 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1522.86 ms | 143.10 ms | 10.64× | 1529 ms | 1.11 | 3693 / 6114 MiB |
| 2 | 1525.69 ms | 124.66 ms | 12.24× | 1509 ms | 1.08 | 3697 / 6098 MiB |
| 4 | 1472.94 ms | 127.84 ms | 11.52× | 1463 ms | 1.09 | 3701 / 6115 MiB |

### Latency details

| Candidate | Threads | Mean | P90 | Std dev | Argmax median | First MatVec | CPU median |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16_mmap | 1 | 1553.38 ms | 1625.19 ms | 75.72 ms | 0.089 ms | 2869.33 ms | 1522.24 ms |
| fp32_materialized | 1 | 144.07 ms | 149.26 ms | 4.85 ms | 0.077 ms | 156.56 ms | 143.09 ms |
| fp16_mmap | 2 | 1569.26 ms | 1713.11 ms | 114.28 ms | 0.103 ms | 1697.31 ms | 1725.34 ms |
| fp32_materialized | 2 | 128.11 ms | 142.29 ms | 10.33 ms | 0.089 ms | 118.76 ms | 248.55 ms |
| fp16_mmap | 4 | 1476.00 ms | 1508.99 ms | 23.05 ms | 0.103 ms | 1545.75 ms | 2052.01 ms |
| fp32_materialized | 4 | 127.61 ms | 130.93 ms | 2.75 ms | 0.078 ms | 123.05 ms | 510.37 ms |

The best measured steady-state configuration was FP32 with 2 threads (124.66 ms median in the main six-run matrix); 4 threads was close (127.84 ms), and 1 thread was slower (143.10 ms). The best FP16 mmap median was 4 threads (1472.94 ms), though the difference between FP16 thread settings is small relative to its latency.

## Numerical correctness

All six benchmark results reported:
- Maximum absolute output error: `0.0`
- Mean absolute output error: `0.0`
- Cosine similarity: `1.0`
- Top-1 agreement: `true` (token `151645`)
- Top-5 overlap: `5/5`
- Deterministic repeated output: `true`

The equality is for the tested deterministic synthetic input vector and the actual loaded matrix. It does not establish parity across real hidden states or generated speech.

## Memory and system behavior

- FP16 mmap runs: peak RSS 3693–3701 MiB.
- FP32 materialized runs: peak RSS 6098–6115 MiB.
- In a separate repeat diagnostic at 2 threads, post-conversion RSS was 3688 MiB, process peak RSS was 6108 MiB, and post-benchmark RSS was 3679 MiB.
- The diagnostic's source FP16 mapping reported 1198 MiB RSS / 1198 MiB PSS resident at the end. This demonstrates that the source mapping remains resident alongside the FP32 allocation (the mapped source can be partially resident, and page-cache accounting is distinct from private anonymous RSS).
- Diagnostic FP32 conversion took 1388.4 ms; swap page deltas were 0 in and 0 out.
- Main-run swap deltas were generally zero or a few hundred pages in/out depending on candidate and system activity; the system already had roughly 295 MiB swap in use before testing. These small global deltas cannot be attributed solely to the benchmark.
- The first projection was much slower than steady state (roughly 1.5–2.9 seconds), reflecting first-touch/page-fault and cache effects. This was not a rigorous cold-cache experiment: no page-cache dropping or system-wide cache manipulation was performed.
- Thermal and CPU-frequency sensors were available; values are captured per run in the JSON files.

## Amortization

Using `conversion_time / (FP16_median - FP32_median)`, break-even occurs after approximately 1.1–1.2 generated projection tokens under the isolated synthetic workload. The formula is only a steady-state estimate; it excludes runtime loading, other model memory, hidden-state distributions, and changes in end-to-end generation behavior. For longer outputs the conversion is quickly amortized if the per-token advantage holds under real inference.

## Integrity and protected files

- Source matrix before/after SHA256: `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166` / `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166` — unchanged: **True**.
- `src/drama3_optimized_engine.py` — `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` — match: **True**
- `src/inference.py` — `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` — match: **True**
- `src/dac_codec.py` — `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` — match: **True**
- `experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py` — `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` — match: **True**

The backup path supplied in the handoff was stale; the protected backup was found at `experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py` and its expected hash matched.

## Artifacts

- Script: `experiments/M-Exp3A-PyShare-and-Experiments/exp3a_isolated_fp32.py`
- Individual runs: `fp16_mmap_threads{1,2,4}.json` and `fp32_materialized_threads{1,2,4}.json`
- Additional memory diagnostic: `fp32_memory_diagnostic_threads2.json`
- Environment audit: `environment_audit.json`
- Execution order and parameters: `run_manifest.json`
- Initial corrected failure record: `fp16_mmap_threads1_FAILED.json`
- Hash checks: `hash_verification.json` and `hash_verification_final.json`
- This report: `isolated_fp32_report.md`

## Reproduction

From the project root, using the existing PyShare interpreter:

```bash
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/exp3a_isolated_fp32.py --weights experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy --output-dir experiments/moss_m_exp3a/results/isolated_fp32 --warmup 5 --iterations 50
```

The script refuses to run if protected hashes mismatch or available memory is below its configured threshold. It creates a new result directory only if it does not exist; rerunning into the same directory would overwrite matching result filenames, so use a new output directory for a repeat.

## Limitations and next decision

This validates the projection on a single deterministic synthetic FP32 vector. It does not yet establish actual MOSS hidden-state parity, autoregressive token stability over prompts, coexistence with the loaded MOSS backbone, total runtime RAM headroom, VRAM effects, or audio quality. The 6.1 GiB observed process peak plus the retained FP16 mapping is material on a 16 GiB machine. The earlier 12.72× result is directionally confirmed, but the new run measured slower FP16 baselines (about 1.47–1.53 s), so its absolute timing should be treated as machine/cache/thermal dependent.

**Recommendation: CONDITIONAL GO.** Proceed only to the next isolated research stage: collect several genuine hidden-state fixtures from the existing MOSS AR backbone and compare full vectors and top-k token selection, then measure coexistence memory with the backbone loaded. Do not integrate into the MOSS runtime until those stages pass.
