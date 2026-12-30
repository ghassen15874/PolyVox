# Clean Read-Only S0 Baseline Validation Report (Pre-Phase 3 Reference)

**Date:** 2026-12-08  
**Target Engine (untouched):** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `SHA256: 78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`)  
**Configuration Preserved:** `io_workers=4`, `pinned_pool_size=24`, `n_miss_slots=8`, Adaptive LFU `cache_cap=160`, `prefetch_k=0` (AR), 40 dense GPU layers, Candidate A CPU runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`), Exp 9 DAC loader, `vm.swappiness=60` unmodified, zero swap/cache mutations, zero `S4_A` execution.

---

## Decision Rule Verdict: **CLEAN BASELINE CONFIRMED (`34.9263 s` E2E Median)**

With no competing game or GPU workload active, `S0` exhibits **zero swap-outs (`pswpout = 0`) across all 3 runs**, tight AR stability (`17.95–17.99 s`, range `0.0418 s`), steady-state E2E agreement (`34.9263 s` and `34.8528 s` on `r2`/`r3`), and a clean median **`34.9263 s`** (`-0.1257 s` / `-0.36%` vs. the `35.0520 s` historical reference). **`34.9263 s` E2E median (`12.5424 s` Prefill BB, `15.0802 s` Prefill total, `17.9707 s` AR)** is established as the uncontaminated reference for any re-run of Experiment 16 Phase 3 (`S4_A`).

---

## 1. Pre-Run System Cleanliness Verification

Verified cleanly immediately before each of the 3 uninstrumented subprocesses (`r1`, `r2`, `r3`):

| Pre-Run Check | Run 1 | Run 2 | Run 3 |
| :--- | :---: | :---: | :---: |
| **`MemAvailable` (MiB)** | 11,562.39 | 11,645.82 | 11,686.23 |
| **`Cached` (MiB)** | 8,062.37 | 7,923.72 | 7,953.07 |
| **Pre-existing `SwapUsed` (MiB)** | 1,886.84 | 1,885.83 | 1,885.82 |
| **CPU Utilization (`0.5 s` sample)** | 11.8% (`load 1.28`) | 6.4% (`load 2.18`) | 4.7% (`load 2.40`) |
| **GPU Utilization / Mem Util** | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| **VRAM Used / Total (MiB)** | `8.0 / 4,096.0` | `8.0 / 4,096.0` | `8.0 / 4,096.0` |
| **GPU Active Processes** | `Xorg` only (`0` compute apps) | `Xorg` only (`0` compute apps) | `Xorg` only (`0` compute apps) |
| **NVMe Pre-Run Activity (`nvme0n1`)** | `0.0 MiB/s` R/W (`0 ms` busy) | `0.0 MiB/s` R/W (`0 ms` busy) | `0.0 MiB/s` R/W (`0 ms` busy) |

---

## 2. Correctness & Memory-Pressure Verification

All 3 isolated runs passed every correctness & VRAM invariant identically:
- **Token Parity:** `319/319` exact match vs. `step4b_160_hello.frames.pt` (`29` frames, natural EOS `248046`).
- **WAV Parity:** `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` (exact match, `44.1 kHz`, `1.3468 s`, all finite, RVQ codes valid).
- **VRAM Guard:** Passed per frame (`Peak Allocated = 3,493.24 MiB`, `Peak Reserved = 3,532.00 MiB` on every run).
- **AR Cache Invariance:** `1,742` hits / `7,538` misses / `7,538` experts loaded on every run.

| Runtime Resource / Pressure Metric | Run 1 | Run 2 | Run 3 |
| :--- | :---: | :---: | :---: |
| **Peak Process RSS (MiB)** | 4,039.95 | 4,049.76 | 4,051.36 |
| **End `MemAvailable` / `Cached` (MiB)** | 9,662.52 / 7,990.50 | 9,695.84 / 8,031.99 | 9,535.99 / 7,980.55 |
| **`pswpout` delta (pages)** | **0** | **0** | **0** |
| **`pswpin` delta (pages)** | 47 | 27 | 2 |
| **`pgmajfault` delta** | 52 | 36 | 43 |
| **`pgscan_kswapd` / `pgscan_direct`** | 4,879,033 / 3,897 | 4,833,251 / 3,490 | 4,854,938 / 1,865 |
| **NVMe Reads (`nvme0n1`)** | 18,905.88 MiB (`20,024 ms`) | 18,891.93 MiB (`19,336 ms`) | 18,891.91 MiB (`19,404 ms`) |

`MemAvailable` remained above `9.5 GiB` even at end of run, `Cached` held steady at `~7.98–8.03 GiB`, and **zero pages were swapped out (`pswpout = 0`)**.

---

## 3. Clean Timing Breakdown & Comparison vs. Accepted Reference

| Stage / Metric (`s`) | Run 1 | Run 2 | Run 3 | Clean `S0` Median | Clean `S0` Mean ± Std | Accepted `35.052 s` Ref | Median Delta vs. Ref |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `init_s` (engine load) | 1.3008 | 1.0491 | 1.2352 | **1.2352** | 1.1950 ± 0.1306 | 1.0575 *(mean)* | — |
| `prefill_bb_s` (40 layers) | 13.4295 | 12.5424 | 12.4104 | **12.5424** | 12.7941 ± 0.5542 | — | — |
| `prefill_tower_s` (CPU AD) | 2.6394 | 2.5378 | 2.5672 | **2.5672** | 2.5815 ± 0.0523 | — | — |
| **`prefill_total_s`** | 16.0690 | 15.0802 | 14.9776 | **15.0802** | 15.3756 ± 0.6027 | 14.7866 *(mean)* | +0.2936 s |
| `frame0_s` | 0.2264 | 0.2755 | 0.2701 | **0.2701** | 0.2573 ± 0.0269 | — | — |
| **`ar_s` (29 AR frames)** | 17.9707 | 17.9497 | 17.9915 | **17.9707** | 17.9706 ± 0.0209 | 18.2980 *(mean)* | **-0.3273 s** |
| `dac_total_s` (load + vocode) | 1.3263 | 1.3988 | 1.3447 | **1.3447** | 1.3566 ± 0.0377 | — | — |
| **`total_generate_e2e_s`** | **35.8735** | **34.9263** | **34.8528** | **34.9263** | 35.2175 ± 0.5693 | **35.0520** *(median)* | **-0.1257 s (-0.36%)** |
| `total_with_init_s` | 37.1763 | 35.9770 | 36.0899 | **36.0899** | 36.4144 ± 0.6622 | — | — |

---

## 4. Deliverables

- **Harness Script:** [exp16_clean_s0_baseline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/exp16_clean_s0_baseline.py)
- **Raw Aggregated + Per-Run JSON:** [clean_s0_baseline_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/clean_s0_baseline_results.json) (and individual run JSONs/WAVs in `clean_s0_baseline/runs/`)
- **Report:** [clean_s0_baseline_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/clean_s0_baseline_report.md)
- **Checksums:** [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/SHA256SUMS)
