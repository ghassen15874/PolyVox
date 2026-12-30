# Experiment 16 — Phase 2: Expert I/O Scheduling Investigation

## Executive Summary & Verdict

- **Target engine (read-only audited):** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py)), `OOO_W4` (`io_workers=4`, `pinned_pool_size=24`, Adaptive LFU `cache_cap=160`, `prefetch_k=0`, 40 GPU dense layers, Candidate A CPU runtime).
- **Parity verified on both traced passes (`pass1_initial` & `pass2_warm`):** `319/319` exact frame tokens (`tokens_exact=true`) and byte-identical WAV SHA256 (`wav_sha256_exact=true`, matching `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`).
- **Key finding — AR vs. Prefill asymmetry:**
  1. **Autoregressive (AR) Decode (1,160 miss batches, 7,538 misses):** **No intra-layer scheduling change is justified.** Current `OOO_W4` already captures **-1,106.33 ms (`pass1_initial`) to -1,645.34 ms (`pass2_warm`)** across 29 frames vs. strict ordered FIFO. Both **LPT** (`+888.83 ms` / `+1,073.50 ms`) and **SPT** (`+836.82 ms` / `+825.10 ms`) **regress** end-to-end AR layer makespan because delaying short/cached reads starves H2D DMA (`copy_stream`) and GPU compute overlap during the initial NVMe wave. Theoretical zero-wakeup-lag ceiling is only **-614.23 ms / -595.85 ms** across all 29 frames (~21 ms/frame), while `6.76 s / 6.72 s` of inter-layer `QD=0` I/O idle gaps are sequentially gated on `layer l -> layer l+1 dense+router` (`3.59–3.61 ms/layer`) plus post-IO tail (`2.11–2.17 ms/layer`), which cannot be overlapped without forbidden speculative prefetching.
  2. **Prefill Backbone (360 miss chunks across 40 layers, 2,731 misses):** **One zero-extra-memory scheduling opportunity exists:** **Non-speculative intra-layer cross-chunk pinned lookahead (`S4_A`)** using the already-allocated `pinned_pool_size=24` buffer pool. Because all `hit_experts` for a Prefill layer (mean `9.0` chunks/layer at `chunk_sz=8`) are already known deterministically after `torch.topk`, draining worker queues down to zero at all `320` intra-layer chunk boundaries (`5.656 ms` / `8.397 ms` mean same-layer worker gap) leaves workers 1–3 idle unnecessarily. Calibrated discrete-event simulation projects a **-1,430.43 ms (13.8%) to -1,741.27 ms (17.0%)** reduction in Prefill miss makespan (**~4.1%–5.0% of the 35.0520 s unperturbed E2E baseline**) with **0 B extra RAM/VRAM** and **unchanged chunk-by-chunk GPU/SwiGLU/LFU execution order**.
  3. **Host Memory & Page-Cache Constraint (Investigation D):** Under the 15.78 GiB host (`MemAvailable` `8,406.9 MiB` / `6,883.2 MiB` at run start), competing host memory capped OS page cache at `5.26–5.96 GiB` post-AR with active kswapd scanning (`~8.3–9.0M` pages) and swap growth (`+254.5 MiB` during `pass2_warm`, `pgmajfault=16,239`). Consequently, `89.0%`–`93.0%` of AR misses missed OS page cache and read `18.50–20.58 GiB` from NVMe. Increasing concurrency/memory allocations is **unsafe**.
- **Phase 2 Recommendation:** **Stop here after Phase 2.** Do **not** alter AR scheduling, `io_workers`, cache capacity, or memory buffers. If a targeted Phase 3 experiment is later authorized by the user, test only `S4_A` (Prefill intra-layer `pinned_pool_size=24` lookahead preserving strict chunk GPU/LFU order).

---

## Methodology & Reference Context

- **Profiler script:** [exp16_phase2_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/exp16_phase2_investigate.py)
- **Consolidated data:** [experiment16_phase2_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_phase2_results.json)
- **Production files untouched:** Verified `src/drama3_optimized_engine.py` (`78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`) and Phase 1 `SHA256SUMS` (`4/4 OK`).
- **Two complete 29-frame passes captured (`Prompt="Hello world!"`):**
  - `pass1_initial`: Fresh process starting with `Cached=4,915.5 MiB`, `MemAvailable=8,406.9 MiB`, `SwapUsed=0.0 MiB`. Traced Prefill BB = `15,471.2 ms`; traced AR frame wall median = `1,302.13 ms` (mean `1,261.92 ms`).
  - `pass2_warm`: Immediately following `pass1_initial` (`Cached=5,699.5 MiB`, `MemAvailable=6,883.2 MiB`, `SwapUsed=638.9 MiB`). Traced Prefill BB = `16,512.7 ms`; traced AR frame wall median = `1,074.58 ms` (mean `1,227.03 ms`).
- **Calibration note vs. Phase 1 baseline (`35.0520 s` E2E, `18.28 s` unperturbed clean AR):** Phase 2 traced AR (`35.6–36.6 s` over 29 frames) is slower than Phase 1 clean steady state due to both (a) CUDA event/JSON tracing overhead inside the OOO loop and (b) tighter host page cache (`~5.3–6.0 GiB Cached`, causing `~89–93%` NVMe reads vs. warm Phase 1 runs). All counterfactual simulations inside Phase 2 compare strictly against same-trace `S0` baselines so instrumentation offset is excluded from relative scheduling deltas.

---

## Investigation A — I/O Lifecycle Decomposition (Prefill vs. AR Decode)

### 1. Stage-by-Stage Per-Miss Latencies (ms)

| Phase / Pass | Batches / Misses | Queue Depth (med / mean) | `queue_wait_ms` (med / mean / p95) | `preadv_exec_ms` (med / mean / p95) | OS Cache Hits `<2 ms` | `fut_done -> h2d_sub` (med / mean / p95) | `comp_rank0` Wake Lag (med / mean) | `h2d_dma_ms` (med / mean / p95) | `gpu_wait_for_miss` (med / mean / p95) | `gpu_comp_ms` (med / mean) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Prefill `pass1_initial`** | 360 / 2,731 | 8.0 / 7.586 | 0.665 / 6.402 / 16.150 | 11.804 / 12.720 / 17.853 | 0 (0.0%) | 1.525 / 2.097 / 6.883 | 0.070 / 0.134 | 1.020 / 1.152 / 1.933 | 0.000 / 0.185 / 1.468 | 0.411 / 0.594 |
| **Prefill `pass2_warm`** | 360 / 2,731 | 8.0 / 7.586 | 0.591 / 6.190 / 14.879 | 11.915 / 12.074 / 15.550 | 14 (0.51%) | 2.900 / 3.351 / 8.538 | 0.152 / 0.224 | 1.328 / 1.490 / 2.466 | 0.000 / 0.088 / 0.841 | 0.630 / 0.800 |
| **AR `pass1_initial`** | 1,160 / 7,538 | 7.0 / 6.498 | 0.326 / 4.649 / 14.485 | 11.827 / 10.965 / 15.183 | 528 (7.0%) | 0.801 / 1.238 / 3.750 | 0.244 / 0.414 | 1.668 / 1.704 / 2.589 | 2.411 / 2.572 / 4.543 | 0.343 / 0.345 |
| **AR `pass2_warm`** | 1,160 / 7,538 | 7.0 / 6.498 | 0.385 / 4.257 / 14.547 | 11.178 / 10.240 / 15.805 | 827 (10.97%) | 0.642 / 1.219 / 4.183 | 0.288 / 0.562 | 1.564 / 1.663 / 2.665 | 2.203 / 2.343 / 4.125 | 0.339 / 0.362 |

**Observations:**
- **NVMe `preadv` dominates miss work:** Aggregate per-thread `preadv` CPU-worker time was **34.738 s (`pass1`) / 32.975 s (`pass2`)** in Prefill and **82.658 s (`pass1`) / 77.185 s (`pass2`)** in AR across the 4 workers.
- **Wakeup vs. dispatch serialization:** True `FIRST_COMPLETED` wakeup lag (`comp_rank == 0`, when main thread is genuinely idle waiting on the first worker completion) is only **0.070–0.288 ms median**. Larger `fut_done -> h2d_sub` latencies (`1.934–3.462 ms` median Prefill, `0.785–1.075 ms` median AR on `comp_rank > 0`) happen when multiple workers complete close together and queue behind the main thread's sequential loop.
- **DMA & GPU overlap:** In Prefill, `gpu_wait_for_miss_ms` median is `0.000 ms` (`mean 0.088–0.185 ms`) because dense/expert GPU work runs longer (`0.411–0.630 ms` median per expert) and largely absorbs `h2d_dma_ms` (`1.02–1.33 ms`). In AR, each expert SwiGLU kernel takes `0.339–0.343 ms`, so GPU waits `2.20–2.41 ms` median per completion for H2D + stream handoff.

### 2. Non-Double-Counted Timeline Unions & Stream Overlaps

Intervals were merged per phase/frame after calibrating CUDA stream clocks (`perf_counter()` GPU reference points):

| Scope / Pass | `io_union_ms` | `default_gpu_union_ms` | `copy_dma_union_ms` | `overlap_io_and_gpu_ms` | `overlap_io_and_dma_ms` | `overlap_dma_and_gpu_ms` | `io_exposed_while_gpu_idle_ms` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Prefill `pass1_initial`** | 9,168.41 | 5,926.32 | 3,144.89 | 960.04 (10.5% of I/O) | 1,929.11 (21.0% of I/O) | 141.36 | **8,208.37** |
| **Prefill `pass2_warm`** | 8,742.63 | 6,955.16 | 4,069.05 | 1,376.73 (15.7% of I/O) | 2,705.10 (30.9% of I/O) | 0.86 | **7,365.90** |
| **AR Total (29f) `pass1`** | 23,979.21 | 5,465.69 | 12,843.19 | 2,616.27 (10.9% of I/O) | 8,591.81 (35.8% of I/O) | 1,879.04 | **21,362.94** |
| **AR Total (29f) `pass2`** | 22,783.31 | 5,872.15 | 12,538.58 | 2,863.16 (12.6% of I/O) | 8,655.09 (38.0% of I/O) | 1,681.49 | **19,920.15** |
| **AR Mean/Frame `pass1`** | 826.869 | 188.472 | 442.869 | 90.216 | 296.269 | 64.794 | **736.653** |
| **AR Mean/Frame `pass2`** | 785.631 | 202.488 | 432.365 | 98.730 | 298.451 | 57.982 | **686.902** |

`io_exposed_while_gpu_idle_ms` accounts for **`686.9–736.7 ms/frame` in AR** (`~19.9–21.4 s` across 29 frames) and **`7.37–8.21 s` in Prefill**. Notice that inside active batches, `OOO_W4` already overlaps **35.8%–38.0%** (`8.59–8.66 s`) of active AR I/O time with H2D DMA copies (`overlap_io_and_dma_ms`).

---

## Investigation B — Scheduling & Contention Behavior Under `OOO_W4`

### 1. Reorder Frequency & Head-of-Line Avoidance

| Metric | Prefill `pass1` | Prefill `pass2` | AR `pass1` | AR `pass2` |
| :--- | :--- | :--- | :--- | :--- |
| Batches with `start_reorder` | 226 / 360 (62.8%) | 132 / 360 (36.7%) | 545 / 1,160 (47.0%) | 552 / 1,160 (47.6%) |
| Batches with `completion_reorder` | 339 / 360 (94.2%) | 342 / 360 (95.0%) | 1,084 / 1,160 (93.4%) | 1,110 / 1,160 (95.7%) |
| Batches dispatching before `idx0` | 195 / 360 (54.2%) | 198 / 360 (55.0%) | 640 / 1,160 (55.2%) | 678 / 1,160 (58.4%) |
| Total misses dispatched before `idx0` | 236 / 2,731 | 226 / 2,731 | 921 / 7,538 | 1,124 / 7,538 |
| Intra-batch completion spread (med / mean / p95 ms) | 12.858 / 13.653 / 21.866 | 13.532 / 13.381 / 19.097 | 12.148 / 11.615 / 19.892 | 12.878 / 13.076 / 22.778 |
| Final-expert wait from submit (med / mean / p95 ms) | 24.143 / 25.639 / 36.445 | 24.748 / 24.495 / 30.817 | 21.823 / 20.871 / 29.856 | 20.090 / 19.848 / 31.687 |
| Per-batch worker max-min load imbalance (med / mean ms) | 1.539 / 2.584 | 2.095 / 2.977 | 6.290 / 6.082 | 6.263 / 6.206 |

### 2. Two Structural Saturation Regimes

1. **AR (`seq_len = 1`):** Out of 1,160 AR miss batches, **1,005 (86.6%) contain 5–8 misses** (median 7.0, mean 6.498) executed on `io_workers=4`:
   - Wave 1 saturates all 4 workers (`~10–12 ms`), while Wave 2 runs only `1–4` misses leaving **0–3 workers idle** (`6.082–6.206 ms` mean worker imbalance per batch).
   - **Inter-batch `QD=0` idle gaps (`1,131` intra-frame boundaries = `6,760.84 ms` / `6,717.42 ms`):** Direct timestamp decomposition shows every `~5.94–5.98 ms` mean gap consists strictly of:
     - Previous layer post-IO H2D/SwiGLU/LFU tail: **2.169 ms (`pass1`) / 2.106 ms (`pass2`)**
     - Between-layer Python dispatch: **0.223 ms / 0.226 ms**
     - Next layer dense attention, RMSNorm, router, and `top_idx` sync: **3.586 ms / 3.608 ms**
   - **Architectural implication:** Because layer `l+1`'s active experts are structurally unknown until `next_layer dense+router` completes (`prefetch_k=0`), AR layer boundaries are **non-overlappable without speculation**.

2. **Prefill (`seq_len = 29`):** Each layer averages **9.0 chunks** (`360` total chunks across 40 layers, `8` misses/chunk except final tail chunk). Currently every chunk drains to zero active workers, runs H2D + SwiGLU + LFU admission, and only then submits chunk `k+1`:
   - **320 same-layer chunk gaps** sum to **1,809.92 ms (`5.656 ms` mean) in `pass1`** and **2,687.08 ms (`8.397 ms` mean) in `pass2`**.
   - **39 cross-layer gaps** sum to **4,230.11 ms (`108.46 ms` mean)** in `pass1` and **4,551.67 ms (`116.71 ms` mean)** in `pass2` (representing dense attention/router/shared-expert compute + initial chunk hits across 29 tokens).
   - Unlike AR, **all miss experts across chunks `0..8` within the same Prefill layer are ALREADY known before chunk `0` starts!**

### 3. Slow-Read Distribution by Shard & Layer

- **Prefill:** Shard means span a tight band under steady warm reads (`pass2_warm`: `11.414 ms` fastest `model-00013` to `12.877 ms` slowest `model-00001`; `pass1_initial`: `11.257 ms` to `15.770 ms`, with late layers 31–37 slower on cold startup at `14.59–20.09 ms`).
- **AR:** Early layers `0–4` and shards `model-00001`/`00002` show higher mean `preadv` (`12.44–13.64 ms`, `~463–693` misses) than layers `30–36` (`7.59–9.22 ms`, `~107–151` misses) and shards `00011–00013` (`8.46–9.01 ms` in `pass2`), reflecting eviction of early-layer pages when host memory is tight plus higher page-cache hit ratios on less-evicted late layers (`11.0%` overall AR `<2 ms` hits). No localized corrupted file or extreme outlier shard exists to motivate static shard placement changes.

---

## Investigation C — Ranked Offline Counterfactual Simulations (Canonical Numerical Order Preserved)

All counterfactuals operate on exact recorded expert requests, worker read durations, H2D DMA durations, and GPU compute durations from `trace_pass1_initial.json` and `trace_pass2_warm.json`.

| Rank | Scheduling Candidate | Scope | `pass1_initial` Simulated Critical-Path Delta | `pass2_warm` Simulated Critical-Path Delta | Memory & Correctness Risk | Verdict |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Non-Speculative Cross-Chunk Sliding Pinned-Pool Lookahead (`S4_A`, 24 pinned slots)** | Prefill only (`320` intra-layer chunk boundaries) | **`-1,430.43 ms` (-13.8% miss makespan)** (`10,332.28 -> 8,901.85 ms`) | **`-1,741.27 ms` (-17.0% miss makespan)** (`10,245.21 -> 8,503.94 ms`) | **0 B extra RAM/VRAM.** Reuses `pinned_pool_size=24`, `io_workers=4`, `8` GPU slots. Preserves strict chunk `0..k` H2D, SwiGLU `index_add_`, & LFU eviction order. | **Top Candidate (Prefill only, targeted)** |
| **1b** | `S4_B` (`S4_A` + cross-chunk H2D into free GPU slots) | Prefill only | `-1,433.79 ms` (`+3.36 ms` vs `S4_A`) | `-1,746.93 ms` (`+5.66 ms` vs `S4_A`) | Unnecessary GPU-slot lifetime complexity for `< 6 ms` incremental gain over `S4_A`. | **Do Not Add Complexity (`S4_A` captures 99.7%)** |
| **2** | **Zero-Wakeup / Zero-Dispatch Lag Ceiling (`fut_done->h2d_submit = 0.02 ms`)** | Prefill + AR | Prefill `-684.96 ms`, AR `-614.23 ms` (`-1,299.19 ms` ceiling) | Prefill `-774.88 ms`, AR `-595.85 ms` (`-1,370.73 ms` ceiling) | True `comp_rank0` wake lag is already `0.07–0.29 ms` med; C++/busy-poll risks starving Cand A's 4 PyTorch threads (`t=4`). Includes trace-loop bias on `rank>0`. | **Not Justified** (high complexity for `< 0.6 s` AR ceiling) |
| **3** | **Current Production `OOO_W4` (`S0` vs. Ordered FIFO `S1`)** | Prefill + AR | **Beats `S1` by `-114.32 ms` (PF) + `-1,106.33 ms` (AR)** | **Beats `S1` by `-147.80 ms` (PF) + `-1,645.34 ms` (AR)** | Baseline validated & promoted (Exp 15). | **Keep As Is** |
| **4** | **Oracle `SPT` Worker Ordering (`S3`, shortest first)** | Prefill + AR | Regresses `+43.63 ms` (PF), **`+836.82 ms` (AR)** | Regresses `+214.77 ms` (PF), **`+825.10 ms` (AR)** | Slowest cold reads shift to Wave 2 tail; read latencies (`<2 ms` vs `12+ ms`) also unknown pre-`preadv`. | **Rejected (Regresses)** |
| **5** | **Oracle `LPT` Worker Ordering (`S2`, longest first)** | Prefill + AR | Regresses **`+268.95 ms` (PF)**, **`+888.83 ms` (AR)** | Regresses **`+377.88 ms` (PF)**, **`+1,073.50 ms` (AR)** | Despite trimming worker-only makespan slightly (`-490` to `-598 ms` AR), starting 4 slowest reads first **starves H2D Copy & GPU streams during Wave 1 (`0–16 ms`)**, serializing H2D+compute into an unhidden tail. | **Rejected (Regresses)** |

### Expected Realized E2E Benefit & Uncertainty for Top Candidate (`S4_A`)

- **Projected critical-path gain:** `-1.43 s` to `-1.74 s` on Prefill, which represents **`4.1%–5.0%` of the `35.0520 s` E2E baseline** (`~10%–13%` of unperturbed `13.21–13.34 s` Prefill Backbone).
- **Evidence & uncertainty:** Discrete-event replay uses the exact recorded per-expert worker reads, DMA times, and GPU compute durations inside `PromotedDrama3Engine` (`pinned_pool_size=24`, 8 GPU staging slots, `io_workers=4`). Realized unperturbed E2E savings may be smaller (**conservatively `0.8–1.5 s`**) if concurrent chunk `k+1` reads contend with active chunk `k` DMA transfers on the shared PCIe/DRAM bus or run faster under warmer `~8+ GiB` page cache where some chunk reads hit OS RAM. Only an isolated uninstrumented benchmark can establish net unperturbed speedup.

---

## Investigation D — Memory, Swap, & Page-Cache Safety Assessment

| Checkpoint | `pass1_initial` (`MemAvailable` / `Cached` / `SwapUsed` MiB) | `pass2_warm` (`MemAvailable` / `Cached` / `SwapUsed` MiB) | `pass1` NVMe Read / `vmstat` | `pass2` NVMe Read / `vmstat` |
| :--- | :--- | :--- | :--- | :--- |
| **Start** | 8,406.9 / 4,915.5 / **0.0** | 6,883.2 / 5,699.5 / **638.9** | — | — |
| **Post Prefill BB** | 6,206.8 / 7,382.4 / **0.0** | 6,375.9 / 8,297.3 / **730.5** | 11,253.8 MiB (111,723 reads) / kswapd 2.48M, pswpout 0 | 10,953.2 MiB (106,175 reads) / kswapd 2.28M, pswpout 23,141 |
| **Post Prefill Tower** | 4,271.1 / 5,342.8 / **0.0** | 4,319.7 / 6,265.8 / **731.5** | kswapd 1.06M, majflt 277 | kswapd 1.04M, majflt 24 |
| **Post AR (29f)** | 3,546.3 / 5,256.3 / **10.9** | 3,869.6 / 5,956.8 / **893.4** | **20,577.9 MiB** (206,803 reads) / kswapd 5.43M, **pswpout 237** | **18,502.7 MiB** (206,074 reads) / kswapd 4.97M, **pswpout 38,450, pswpin 21,775, majflt 13,142** |
| **Peak Process RSS** | **4,056.27 MiB** | **4,063.76 MiB** | — | — |

**Safety Verdict:**
1. On this 15,778 MiB host, once model state + AudioDecoder (~4.06 GiB RSS peak) coexists with OS/desktop processes, `Cached` is tightly bounded at **`5.26–6.27 GiB`** after Prefill Tower loads (`~8.30 GiB` peak page cache during Prefill BB gets trimmed by ~2 GiB when Tower/AudioDecoder initialize).
2. **`pass2_warm` swapped `+254.5 MiB`** (`pswpout=61,611`, `pswpin=25,736`, `pgmajfault=16,239` total across the pass) despite holding only `7,538` AR miss requests.
3. **Any scheduling change that increases `io_workers > 4`, allocates larger pinned/prefetch RAM pools, or pins model shards in RAM would worsen page-cache eviction and direct swap thrashing**, directly degrading steady-state AR latency.
4. Only strictly **zero-extra-memory** intra-layer Prefill worker pipelining (`S4_A` within the existing `pinned_pool_size=24` and `io_workers=4`) is memory-safe.

---

## Final Recommendation & Stop Decision

1. **AR Scheduling:** **Close AR scheduling optimization as NOT JUSTIFIED.** `OOO_W4` (`S0`) is already optimal among non-speculative intra-layer schedules (`-1.11 s` to `-1.65 s` ahead of ordered FIFO; LPT/SPT both hurt; wake-lag headroom `< 0.60 s`; inter-layer boundaries are strictly data-dependent).
2. **Prefill Intra-Layer Pinned Lookahead (`S4_A`):** **Identify as the sole justified scheduling opportunity** (~`-1.43 s` to `-1.74 s` simulated Prefill savings, `0 B` extra memory, canonical numerical order preserved).
3. **Production Code Status:** Zero production files modified. Experiment 16 is stopped cleanly after Phase 2 awaiting user review before deciding whether to run a focused Phase 3 prototype on `S4_A` or conclude Experiment 16.
