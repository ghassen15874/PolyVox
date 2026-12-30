# Experiment 22.4B — Controlled E2E Benchmark Report (`S4_A` vs. `Comb17`)

**Date:** 2026-12-08  
**Experiment Scope:** Controlled paired end-to-end latency benchmark comparing untouched production `S4_A` (`PromotedDrama3Engine`, `cache_cap=160`) against isolated prototype `Exp22HybridCacheEngine` (`Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8`, `cache_cap=160`).  
**Primary Protocol:** Uninstrumented primary runs (`audit_d2d=False`, `audit_events=False`, `audit_invariants=False`) in fresh isolated subprocesses: `2` warm-up runs (`S4_A`, `Comb17`, excluded) followed by **`8` balanced interleaved pairs** (`16` measured runs: `AB / BA / BA / AB / AB / BA / BA / AB`), plus **`1` separate labeled instrumented diagnostic pair** (`diag_instrumented_S4_A`, `diag_instrumented_Comb17`).

---

## Decision

**`REPRODUCIBLE E2E IMPROVEMENT`**

- **`Comb17` outperformed `S4_A` in `8 / 8` measured pairs (`100%` win rate; two-sided sign test `p = 0.0078`).**
- **Median paired E2E improvement (`S4_A - Comb17`):** **`+0.6888 s`** (**`+2.20%`**; bootstrap 95% CI **`[+0.6195 s, +0.7851 s]`**). Difference of medians: **`+0.7912 s`** (`31.2455 s` → `30.4543 s`).
- **Mean paired E2E improvement (`S4_A - Comb17`):** **`+0.6412 s`** (**`+2.04%`**, `std = 0.2568 s`, IQR `0.1057 s`; bootstrap 95% CI **`[+0.4498 s, +0.7745 s]`**).
- **Primary driver (`AR` stage where the cache operates):** Median paired AR improvement **`+0.6372 s`**, mean **`+0.6475 s`** (`std = 0.0756 s`, 95% CI **`[+0.5974 s, +0.6951 s]`**, min `+0.5253 s`, max `+0.7310 s` across all `8` pairs).
- **Host-pressure sensitivity (no runs dropped):** In the `7` swap-out-free pairs (`pswpout = 0`, Pairs `2–8`), `Comb17` improved E2E by **`+0.7199 s` median (`+2.31%`)** and **`+0.7260 s` mean (`+2.32%`, `std = 0.0994 s`, 95% CI `[+0.6645 s, +0.8008 s]`)**. Even in Pair 1, where `Comb17` absorbed an external host `pswpout = 4,099` / `pgmajfault = 23,168` spike during DAC tail (`dac_plus_tail_s = 2.6446 s`), `Comb17` still won E2E (`+0.0479 s`) because AR ran `+0.5955 s` faster.
- **Stop condition respected:** `Comb17` is **NOT** promoted to production; `S4_A` remains byte-identical untouched.

---

## 1. Protected Production Integrity & Isolation

Verified via SHA-256 before, during every worker run, and after all runs (`exp22_4b_results.json`):

| Protected File | Expected / Observed SHA-256 | Status |
| :--- | :--- | :--- |
| `src/drama3_optimized_engine.py` (`S4_A`, `cache_cap=160`) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | UNCHANGED (exact pre & post) |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | UNCHANGED (exact pre & post) |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | UNCHANGED (exact pre & post) |

All Phase 4B artifacts reside strictly under [experiments/exp22/phase4/phase4b/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/phase4b/run_exp22_4b.py). Both configurations ran with identical weights, FP8/BF16 precision, CPU runtime settings (`apply_accepted_cpu_runtime()`), `io_workers=4`, `pinned_pool_size=24`, `cache_cap=160` (`480.12 MiB` pool), prompt `Hello world!`, `seed=42`, and DAC loader (`codec.pth`).

---

## 2. Pre-Run System State & Environment Ranges Across All 16 Measured Runs

Checked before/after every subprocess via [run_exp22_4b.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/phase4b/run_exp22_4b.py):

- **Process isolation:** Verified zero concurrent inference/benchmark processes before every run.
- **AC / CPU Power Policy:** `ACAD` online (`1`), `BAT1` `Not charging`, governor `powersave`, EPP `balance_performance`; pre-run CPU mean frequency range `878.4 – 4,278.0 MHz`.
- **GPU Telemetry (`RTX 3050 Laptop GPU`, `4,096 MiB`):** Pre-run idle GPU util `0.0%`, pre-run temperature `47.0 – 54.0 °C`, post-run temperature `52.0 – 58.0 °C` (no thermal throttling).
- **Host Memory / Swap:** Pre-run `MemAvailable` `12,913.46 – 13,165.43 MiB`, host `SwapUsed` `3,683.46 – 3,762.87 MiB`, **`codec.pth` page-cache residency `67.33% – 67.34%`** across all `16` measured runs. Process `VmSwap = 0.0 MiB` on every run.
- **VRAM Footprint & Guard Compliance:** Identical on every single `S4_A` and `Comb17` run: `peak_ar_alloc_mib = 3,493.24 MiB`, `peak_ar_reserved_mib = 3,532.00 MiB`, **`guard_headroom_mib = 256.80 MiB`** under `3,788.8 MiB` hard guard; post-cleanup GPU memory dropped to `<= 8.189 MiB` allocated / `<= 28.0 MiB` reserved with `cache_resident_after_close = 0`.

---

## 3. Correctness Verification Across All 20 Runs

Across `2` warm-up runs, `16` primary measured runs, and `2` instrumented diagnostic runs (`20 / 20` runs):
- **Token parity:** Exact `319 / 319` tokens (`29 / 29` frames), `tokens_exact: true`, natural EOS `248046`.
- **WAV parity:** Every run produced finite audio matching exact SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
- **Cache Determinism:** Every `S4_A` run produced `pf_adm=2,731`, `ar_hits=1,742` (`18.77%`), `ar_misses=7,538`, `ar_adm=1,578`, `ar_ev=1,578`, `ar_rej=5,960`. Every `Comb17` run produced `pf_adm=2,104`, `ar_hits=2,371` (`25.55%`), `ar_misses=6,909`, `ar_adm=2,075`, `ar_ev=1,979`, `ar_rej=4,834`.
- **CUDA / Resource Safety:** `0` CUDA errors, `0` OOMs, `0` resident cache slots after `close()`, `0.0 s` `ar_pinned_slot_wait_s`.

---

## 4. Warm-Up & All Individual Paired E2E Measurements (`audit_d2d=False`)

*(Warm-up runs recorded for transparency; excluded from all paired statistics.)*

| Run | Order | Variant | `e2e_s` | `prefill_s` | `ar_s` | `dac_plus_tail_s` | `ar_io_wait_s` | `pswpout` | `pgmajfault` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `warmup_01` | — | `S4_A` | `37.1357` | `13.7768` | `19.9955` | `3.3634` | `7.2069` | `544,631` | `30,717` |
| `warmup_02` | — | `Comb17` | `31.0244` | `12.7267` | `16.2585` | `2.0392` | `4.8317` | `0` | `8,498` |

### Measured Paired Runs (`N = 8` Balanced Interleaved Pairs; `Δ = S4_A - Comb17`, positive = `Comb17` faster)

| Pair | Order | `S4_A` E2E (s) | `Comb17` E2E (s) | `Δ E2E (s)` | `S4_A` AR (s) | `Comb17` AR (s) | `Δ AR (s)` | `Δ PF (s)` | `Δ DAC+Tail (s)` | `A/B pswpout` | `A/B pgmajfault` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1** | `AB` | `31.7428` | `31.6949` | **`+0.0479`** | `17.0668` | `16.4713` | **`+0.5955`** | `+0.0206` | `-0.5683` | `0 / 4,099` | `5,883 / 23,168` |
| **P2** | `BA` | `31.6230` | `31.0035` | **`+0.6195`** | `17.0095` | `16.4842` | **`+0.5253`** | `+0.1757` | `-0.0815` | `0 / 0` | `719 / 3,455` |
| **P3** | `BA` | `31.6151` | `30.9634` | **`+0.6517`** | `16.9238` | `16.3253` | **`+0.5985`** | `+0.0636` | `-0.0104` | `0 / 0` | `431 / 717` |
| **P4** | `AB` | `31.2321` | `30.4470` | **`+0.7851`** | `16.7484` | `16.1130` | **`+0.6354`** | `+0.1219` | `+0.0279` | `0 / 0` | `480 / 504` |
| **P5** | `AB` | `31.1869` | `30.4495` | **`+0.7374`** | `16.7826` | `16.0562` | **`+0.7264`** | `+0.0868` | `-0.0759` | `0 / 0` | `365 / 343` |
| **P6** | `BA` | `31.2589` | `30.3483` | **`+0.9106`** | `16.7951` | `16.0641` | **`+0.7310`** | `+0.0998` | `+0.0796` | `0 / 0` | `364 / 430` |
| **P7** | `BA` | `31.1790` | `30.4591` | **`+0.7199`** | `16.7834` | `16.1444` | **`+0.6390`** | `+0.0286` | `+0.0524` | `0 / 0` | `374 / 1,606` |
| **P8** | `AB` | `31.0741` | `30.4164` | **`+0.6577`** | `16.6948` | `15.9661` | **`+0.7287`** | `-0.0836` | `+0.0126` | `0 / 0` | `356 / 328` |

---

## 5. Statistical Analysis & Host-Pressure Sensitivity

Bootstrap confidence intervals use `10,000` paired resamples with replacement (`np.random.default_rng(42)`, percentile 95% CI) on paired differences `A_i - B_i`:

| Metric / Subset | `S4_A` Median / Mean (Std) | `Comb17` Median / Mean (Std) | Paired Median Gain (`%`) | Paired Mean Gain (`%`, Std) | Bootstrap 95% CI (Mean) | Bootstrap 95% CI (Median) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Pairs E2E (`N=8`)** | `31.2455` / `31.3640 s` (`0.2540`) | `30.4543` / `30.7228 s` (`0.4684`) | **`+0.6888 s`** (`+2.20%`) | **`+0.6412 s`** (`+2.04%`, `0.2568`) | **`[+0.4498, +0.7745]`** | **`[+0.6195, +0.7851]`** |
| **All Pairs AR Stage (`N=8`)** | `16.7893` / `16.8506 s` (`0.1332`) | `16.1287` / `16.2031 s` (`0.1980`) | **`+0.6372 s`** | **`+0.6475 s`** (`0.0756`) | **`[+0.5974, +0.6951]`** | — |
| **All Pairs Prefill (`N=8`)** | `12.5339` / `12.5357 s` (`0.1059`) | `12.4432` / `12.4715 s` (`0.0812`) | `+0.0752 s` | `+0.0642 s` (`0.0780`) | — | — |
| **All Pairs DAC+Tail (`N=8`)** | `1.9655` / `1.9777 s` (`0.0533`) | `1.9917` / `2.0482 s` (`0.2488`) | `+0.0011 s` | `-0.0705 s` (`0.2090`) | — | — |
| **No-Swapout Pairs (`P2–P8`, `N=7`)** | `31.2321` / `31.3099 s` (`0.2190`) | `30.4495` / `30.5839 s` (`0.2757`) | **`+0.7199 s`** (`+2.31%`) | **`+0.7260 s`** (`+2.32%`, `0.0994`) | **`[+0.6645, +0.8008]`** | **`[+0.6517, +0.7851]`** |
| **Low-`pgmajfault` Pairs (`P3,4,5,6,8`, `N=5`)** | `31.2321` / `31.2734 s` (`0.2036`) | `30.4470` / `30.5249 s` (`0.2485`) | **`+0.7374 s`** (`+2.36%`) | **`+0.7485 s`** (`+2.39%`, `0.1065`) | **`[+0.6712, +0.8349]`** | **`[+0.6517, +0.9106]`** |
| **`AB`-Order Only (`N=4`)** | `31.2095` / `31.3090 s` | `30.4483` / `30.7519 s` | `+0.6976 s` | `+0.5570 s` (`0.3435`) | `[+0.2203, +0.7613]` | — |
| **`BA`-Order Only (`N=4`)** | `31.4370` / `31.4190 s` | `30.7112` / `30.6936 s` | `+0.6858 s` | `+0.7254 s` (`0.1304`) | `[+0.6356, +0.8459]` | — |

### Observations on Stability & Noise
1. **`kswapd` Page-Cache Churn:** All measured runs triggered background `pgsteal_kswapd` (~`4.00M – 4.10M` pages equally for both `S4_A` and `Comb17` per ~31 s run as OS file-backed read cache cycled `~22.6 GiB` vs `~20.7 GiB` of FP8 experts on a `16 GiB` host). Because this affects both policies symmetrically in interleaved order, paired variance in `AR` was tiny (`std = 0.0756 s`!).
2. **External Host Spike in Pair 1:** Only Pair 1 `Comb17` suffered host swap-out (`pswpout = 4,099`, `pgmajfault = 23,168`), slowing `Comb17`'s `dac_plus_tail_s` (`2.6446 s` vs normal `1.87–2.05 s`) by `~0.65 s` and compressing the pair's raw E2E win to `+0.0479 s` (while `AR` remained `+0.5955 s` faster). In the other `7` `pswpout=0` pairs, `Comb17` beat `S4_A` by `+0.6195 s` to `+0.9106 s` E2E.

---

## 6. Data Movement & Separate Instrumented Diagnostics (`[SEPARATE INSTRUMENTED PAIR]`)

### 6.1 Uninstrumented Primary Data Movement (Constant Across All `8 + 8` Measured Runs)
- **AR Cache Hits / Misses:** `S4_A`: `1,742` hits / `7,538` misses (`18.77%`); `Comb17`: **`2,371` hits / `6,909` misses (`25.55%`)** → **`-629` AR misses (`-8.34%`)**.
- **AR Expert H2D Volume:** `S4_A`: `22,619.63 MiB` (`7,538` expert misses + `29` small non-expert `h2d_calls` = `7,567` total `h2d_calls`); `Comb17`: **`20,732.17 MiB`** (`6,909` expert misses + `29` non-expert calls = `6,938`) → **`-1,887.46 MiB` AR PCIe H2D** (`-629` expert copies). *(Note: `PromotedDrama3Engine.generate()` clears `self.bytes_h2d`, `h2d_calls`, and `expert_io_wait_s` via `self.reset_stats()` at line 703 just prior to `vram_cache.reset_stats()` at line 704, so prefill `bytes_h2d` / `expert_io_wait_s` counters are already zeroed before the prefill→AR snapshot.)*
- **D2D Copies & Bytes (`admissions * 3,146,496` B):**
  - Prefill D2D: `2,731` (`8,195.00 MiB`) → **`2,104` (`6,313.54 MiB`)** (`-627` copies / `-1,881.46 MiB`).
  - AR D2D: `1,578` (`4,735.16 MiB`) → **`2,075` (`6,226.52 MiB`)** (`+497` copies / `+1,491.36 MiB`, evictions `1,578` → `1,979`).
  - Total PF+AR D2D: `4,309` (`12,930.16 MiB`) → **`4,179` (`12,540.06 MiB`)** (**`-130` copies / `-390.10 MiB`**).
- **`ar_expert_io_wait_s` & `ar_expert_compute_enqueue_s` (Native Engine Counters, Uninstrumented Runs):**
  - `ar_expert_io_wait_s`: `S4_A` median `4.4782 s` (mean `4.5050 s`) vs `Comb17` median `4.5260 s` (mean `4.6209 s`), paired diff `-0.0635 s` median (`-0.1159 s` mean).
  - `ar_expert_compute_enqueue_s`: dropped by **`-0.2796 s` median / `-0.2736 s` mean** in `Comb17`, driven by eliminating `S4_A`'s `O(160)` global LFU victim scan and skipping `629` miss-enqueue / H2D-dispatch paths.

### 6.2 Separate Labeled Instrumented Diagnostic Pair (`audit_events=True, audit_d2d=True`)
Excluded from E2E benchmark statistics (`diag_instrumented_S4_A` vs `diag_instrumented_Comb17`, `pswpout=0`):

| Diagnostic Metric (`CUDAEvent` / CPU Timer) | `S4_A` (`diag_instrumented`) | `Comb17` (`diag_instrumented`) | Delta (`Comb17 - S4_A`) |
| :--- | :---: | :---: | :---: |
| **Prefill H2D GPU DMA (`prefill_copy_dma_events`)** | `2,731` copies / `3,331.452 ms` | `2,731` copies / `3,334.344 ms` | `+2.892 ms` |
| **AR H2D GPU DMA (`copy_dma_events`)** | `7,538` copies / `8,988.728 ms` (`1,192.46 us`/copy mean) | `6,909` copies / `8,202.947 ms` (`1,187.28 us`/copy mean) | **`-785.781 ms`** (`-0.786 s`) |
| **Total PF+AR H2D GPU DMA Time** | `12,320.180 ms` | `11,537.291 ms` | **`-782.889 ms`** |
| **Prefill D2D GPU Time (`default_stream`)** | `2,731` copies / `127.409 ms` | `2,104` copies / `99.237 ms` | **`-28.172 ms`** |
| **AR D2D GPU Time (`default_stream`)** | `1,578` copies / `63.065 ms` (`39.97 us`/copy mean) | `2,075` copies / `83.498 ms` (`40.24 us`/copy mean) | **`+20.433 ms`** (`+0.020 s`) |
| **Total PF+AR D2D GPU Time** | `190.474 ms` | `182.735 ms` | **`-7.739 ms`** |
| **CPU `lookup` + `admit_policy` + `dispatch(with CUDAEvents)`** | `26.462 + 221.409 + 141.361 = 389.233 ms` | `20.004 + 24.397 + 128.336 = 172.737 ms` | **`-216.496 ms`** (`-197.012 ms` policy) |

*(Why `ar_s` drops by `~0.64–0.65 s` reliably even when `ar_expert_io_wait_s` is `~0.06–0.12 s` higher: `Comb17` saves `~0.20 s` directly in CPU LFU victim-scan overhead inside `maybe_admit()`, saves `629` AR H2D GPU transfers totaling `-785.8 ms` on `copy_stream` and `-1,887.5 MiB` PCIe traffic, shrinks miss `compute_enqueue + H2D sync` overhead by `-0.274 s` mean, and incurs only `+20.4 ms` extra AR D2D GPU copy time. Faster CPU progression shifts slightly more remaining `FIRST_COMPLETED` `pread` wait into `ar_expert_io_wait_s` without eroding the net `-0.64 s` AR wall-clock win.)*

---

## 7. Deliverables & Authorization Status

- Harness: [run_exp22_4b.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/phase4b/run_exp22_4b.py)
- Machine-readable JSON & raw run records: [exp22_4b_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/phase4b/exp22_4b_results.json) and `runs/*.json`
- Report: [exp22_4b_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/phase4b/exp22_4b_report.md)
- Checksums: [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/phase4b/SHA256SUMS)

**Next Step:** Wait for explicit authorization before promoting `Comb17` or conducting any multi-prompt Phase B/C validation. Production `S4_A` (`cache_cap=160`) remains unchanged.
