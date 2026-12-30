# Experiment 19 — Prefill Non-Blocking Indexing Prototype (`NO-GO — retain S4_A unchanged`)

**Status:** Closed (`NO-GO — retain S4_A unchanged`). Isolated research prototype only; production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`S4_A`, `SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`) remains untouched.

## Summary

- **Hypothesis Tested (from Experiment 18):** Eliminating `~2,731` blocking `torch.where(expert_mask[eid])` D2H syncs inside `PromotedDrama3Engine`'s Prefill miss loop (`L558`) was modeled at `~1.8984 s` Prefill gain via non-blocking GPU indexing.
- **Implementation:** [exp19_prefill_nonblocking_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/exp19_prefill_nonblocking_engine.py) replaces per-expert `F.one_hot` + `nonzero()` + `torch.where()` with one `top_idx.tolist()` per layer, CPU `(k_pos, tok)` grouping in exact `(k_pos, tok)` row-major order, and one non-blocking pinned-to-GPU upload (`_pf_idx_pin -> _pf_idx_gpu`) before miss execution, delegating AR Decode (`seq_len == 1`) unchanged to `S4_A`.
- **Correctness & Safety Gates:** **PASSED 100%** (bitwise equality across all `40` Prefill layers, `2,731/2,731` expert indices, `79/79` Layer-0 SwiGLU/`index_add_` outputs, `319/319` tokens, natural EOS `248046`, WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, identical cache state `step_counter=12011`, delayed H2D/worker concurrency + 3 fault-injection paths restoring `24/24` pinned slots).
- **Measured Performance:** **FAILED `>= 0.50 s` threshold (`+0.1986 s` clean Prefill median gain, `+0.0645 s` clean E2E median gain).** Removing `3.3575 s` of `torch.where()` stalls (`3.3877 s -> 0.0302 s`) exposed **`2.8082 s` of physical NVMe worker read latency** (`prefill_io_wait_s` rose `0.9007 s -> 3.7089 s` because `io_workers=4` cumulative `20.6 s` NVMe reads previously overlapped `torch.where()`), leaving only `+0.2175 s` `prefill_bb` gain.

## Directory Contents

- [experiment19_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/experiment19_report.md) — Full technical report, parity/concurrency results, clean vs instrumented benchmarks, and root-cause explanation.
- [exp19_prefill_nonblocking_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/exp19_prefill_nonblocking_engine.py) — Isolated `Exp19PrefillNonblockingEngine(PromotedDrama3Engine)` prototype.
- [test_exp19_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/test_exp19_gates.py) — Isolated Gates A (index), B (numerical/cache/E2E parity), and C (concurrency, delayed DMA/workers, fault injection).
- [exp19_benchmark.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/exp19_benchmark.py) — Clean interleaved paired benchmark & final instrumented component audit runner.
- [_step2_baseline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/_step2_baseline.py) — Initial Step 2 `S4_A` clean and sub-timed baseline script.
- [experiment19_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/experiment19_results.json) — Machine-readable summary and per-run raw telemetry.
- [runs/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/runs/) — Raw per-run JSONs, WAVs, and frame tensors.
- [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/SHA256SUMS) — Checksums for all Experiment 19 files and artifacts.
