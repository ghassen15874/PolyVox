# Experiment 22.4A — Isolated `Comb17` Runtime Prototype & Correctness Validation Report

**Date:** 2026-12-08  
**Experiment Scope:** Strictly isolated runtime prototype (`Exp22HybridCacheEngine(PromotedDrama3Engine)`) implementing `Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8` (`cache_cap = 160`).  
**Baseline State:** Production `S4_A` (`src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py`) preserved byte-for-byte untouched. No E2E latency comparison performed in Phase A.

---

## Decision

**`RUNTIME PROTOTYPE CORRECT — READY FOR E2E EVALUATION`**

`Exp22HybridCacheEngine` (`HybridComb17VramCache`) achieved **0 divergences** across all `12,011` live lookups and all `9,640` live miss admissions against the offline `Comb17` simulator, produced **exact 319/319 token and bit-exact WAV parity** (`4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`), passed fault-injection cleanup and zero-allocation pool wrapping (`0` extra bytes allocated or reserved), maintained peak VRAM identical to `S4_A` (`3,493.24 MiB` allocated / `3,532.00 MiB` reserved, `256.80 MiB` below the `3,788.8 MiB` guard), and incurred only **`+20.29 ms`** (`+0.020 s`) additional AR GPU D2D execution time while saving **`-33.14 ms`** in prefill GPU D2D (`-12.85 ms` net PF+AR GPU D2D) and **`-228.51 ms`** in CPU cache-management overhead.

---

## 1. Protected Production Baseline Verification

Verified via SHA-256 before and after every Phase 4 worker run (`runs/comb17_gate.json`, `exp22_4a_results.json`):

| Protected File | Expected / Observed SHA-256 | Status |
| :--- | :--- | :--- |
| `src/drama3_optimized_engine.py` (`S4_A`, `cache_cap=160`) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | UNCHANGED (exact) |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | UNCHANGED (exact) |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | UNCHANGED (exact) |

All prototype code and validation outputs live strictly under `experiments/exp22/phase4/`:
- [exp22_hybrid_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/exp22_hybrid_cache_engine.py) (`Exp22HybridCacheEngine`, `HybridComb17VramCache`, `_LayerAdaptiveLFU`, `_LayerLRU`)
- [test_exp22_4a.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/test_exp22_4a.py) (`gate`, `fault`, `diag_d2d` workers)
- [exp22_4a_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/exp22_4a_results.json) & `runs/*.json`

---

## 2. Isolated Prototype Architecture & Stream Wiring

`Exp22HybridCacheEngine(PromotedDrama3Engine)` initializes `super().__init__(cache_cap=160, io_workers=4, pinned_pool_size=24)` and wraps `self.vram_cache` in place using `HybridComb17VramCache.from_existing(...)`:

- **Zero-Allocation Pool Reuse:** Detaches `pool` (`(160, 3_146_496) uint8` = `503,439,360` bytes = `480.12 MiB`) and the `160` `ContiguousVramExpertView` wrappers from the base `OnlineVramExpertCache` without freeing or reallocating CUDA memory (`alloc_delta_bytes = 0`, `reserved_delta_bytes = 0`).
- **Disjoint Per-Layer Partitioning (`COMB17_LAYER_QUOTAS`):**
  - `L00–L07`: `0` slots each (`0` total) — cache bypass (`None`); always miss & reject admission (`0` D2D copies).
  - `L08–L15`: `2` slots each (`16` total) — `_LayerAdaptiveLFU(freq_cap=4, decay_every_frames=20)`.
  - `L16–L23`: `4` slots each (`32` total) — `_LayerAdaptiveLFU(freq_cap=4, decay_every_frames=20)`.
  - `L24–L31`: `6` slots each (`48` total) — `_LayerAdaptiveLFU(freq_cap=4, decay_every_frames=20)`.
  - `L32–L39`: `8` slots each (`64` total) — `_LayerLRU` (`OrderedDict(cap=8)`).
- **Prefill → AR Transition Semantics:** On `PromotedDrama3Engine.generate()`'s `self.vram_cache.reset_stats()` call after prefill (`step_counter > 0 and not _ar_entered`), `_LayerAdaptiveLFU` state in `L08–L31` is cleared (`clear_all_on_ar=True`), while `L32–L39` `_LayerLRU` residency (`64` experts) is preserved warm entering AR step 0.
- **CUDA Stream Semantics Verified in Production Code:**
  - `self.copy_stream` is used exclusively for async pinned-RAM → GPU `gpu_slots[idx].buf` H2D transfers.
  - `vram_cache.maybe_admit(...)` (`self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)`) executes sequentially on **`torch.cuda.default_stream()`** (`current_stream(self.device)`), after miss FP8 dequantize/SwiGLU compute and immediately before `self.slot_compute_done[idx].record(default_stream)`.
  - Diagnostic CUDA events in `diag_d2d` therefore measure `torch.cuda.current_stream(self.device)` rather than `copy_stream`.

---

## 3. Runtime vs. Offline Policy Equivalence & Output Parity (`gate`)

Executed in isolated subprocess (`--worker gate`, `Hello world!`, `seed=42`, `audit_events=True`, `audit_invariants=True`, `audit_d2d=False`):

### 3.1 Token & Audio Parity
| Metric | Reference (`S4_A` / `gate_cap160`) | `Exp22HybridCacheEngine` (`Comb17`) | Status |
| :--- | :---: | :---: | :---: |
| Output Tokens | `319` | `319` (`tokens_exact: true`) | PASS |
| Output Frames | `29` | `29` | PASS |
| Natural EOS Token | `True` (`248046`) | `True` (`248046`) | PASS |
| Audio Finite | `True` | `True` | PASS |
| Output WAV SHA-256 | `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` | `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` | PASS (`wav_exact`) |

### 3.2 Step-by-Step Runtime vs. Offline Simulator Comparison (`Comb17`)
| Metric | Runtime (`Exp22HybridCacheEngine`) | Offline Simulator (`Exp22.2/22.3`) | Divergences / Match |
| :--- | :---: | :---: | :---: |
| Total Lookups Compared (PF + AR) | `12,011` (`2,731` PF + `9,280` AR) | `12,011` | `0` (`100%` exact) |
| Total `maybe_admit` Calls Compared (PF + AR) | `9,640` (`2,731` PF + `6,909` AR) | `9,640` | `0` (`100%` exact) |
| AR Start Residency (`total` / `L0_31` / `L32_39`) | `64` / `0` / `64` | `64` / `0` / `64` | EXACT |
| Prefill (`pf_hits` / `pf_misses`) | `0` / `2,731` | — | Matches PF trace |
| Prefill (`pf_admissions` / `pf_evictions` / `pf_rejections`) | `2,104` / `1,944` / `627` | — | `1,944 + 160 = 2,104` |
| AR Hits (`%` of `9,280` AR lookups) | `2,371` (`25.55%`) | `2,371` (`25.55%`) | EXACT (`+629` vs `S4_A` `1,742`) |
| AR Misses | `6,909` | `6,909` | EXACT (`-629` vs `S4_A` `7,538`) |
| AR Admissions | `2,075` | `2,075` | EXACT |
| AR Evictions | `1,979` | `1,979` | EXACT |
| AR Admission Rejections | `4,834` | `4,834` | EXACT |

---

## 4. Invariants, Pinned Buffers, Fault Injection, & Memory Safety

### 4.1 Runtime Invariants (`gate`)
- **Pool Allocation Delta on Wrapping:** `alloc_delta_bytes = 0`, `reserved_delta_bytes = 0` (`pool_bytes = 503,439,360`).
- **Peak Global Occupancy:** `160 / 160` (`max_layer_quota_violations = 0`).
- **End-of-Run Integrity (`resident_count = 160`):**
  - `valid_keys: true`, `unique_valid_sids: true`, `per_layer_quota_ok: true`, `all_resident_scales_finite: true`.
  - Band residency at end of AR: `L00_L07 = 0`, `L08_L15 = 16`, `L16_L23 = 32`, `L24_L31 = 48`, `L32_L39 = 64` (sum = `160`).
- **Pinned Pool Restoration:** `pinned_restored_count = 24 / 24`, `pinned_exact_set_restored = true`, `pinned_slot_sync_waits = 0`.
- **Post-Release Write Block:** `lookup() -> RuntimeError: True`, `maybe_admit() -> RuntimeError: True`.

### 4.2 Exception / Fault-Injection Recovery (`--worker fault`)
Injected `RuntimeError` during AR step `4` (`fidx = 3`) inside `Exp22HybridCacheEngine`:
- Exception caught cleanly and cleanup ran deterministically via `close()`.
- `pinned_restored_before_close`: `24 / 24` (`True`).
- `cache_released`: `True`, `cache_resident_after_close = 0`.
- Post-release `lookup` blocked (`True`) and `maybe_admit` blocked (`True`).
- Post-cleanup GPU memory dropped to `246.697 MiB` allocated / `272.00 MiB` reserved (model cache freed completely).

### 4.3 VRAM & Host Memory (`gate`)
- **GPU Peak VRAM:** `peak_ar_alloc_mib = 3,493.24 MiB`, `peak_ar_reserved_mib = 3,532.00 MiB`, **`guard_headroom_mib = 256.80 MiB`** under `3,788.8 MiB` hard limit — **identical** to `S4_A` (`3,493.24 MiB` / `3,532.00 MiB`).
- **Process Host Memory:** `VmHWM = 4,039.68 MiB`, `VmRSS = 2,573.53 MiB`, **`VmSwap = 0.0 MiB`**.
- **System Memory Telemetry During `gate` Run (Non-Benchmark Run):** `MemAvailable`: `12,048.71 MiB -> 10,077.46 MiB`, `SwapUsed`: `2,896.67 MiB -> 2,954.66 MiB`, host `vmstat` deltas: `pgsteal_kswapd = 4,388,495`, `pswpin = 230`, `pswpout = 13,724`, `pgmajfault = 986`. Process swap remained `0.0 MiB`; no E2E wall-clock claims are made from Phase A runs.

---

## 5. D2D Copy & Cache-Management Overhead Diagnostics (`diag_d2d`)

### 5.1 Standalone D2D Microbenchmark (Uninstrumented Inside Loop)
`100` sequential D2D copies of `3,146,496` bytes (`3.00 MiB`, matching `EXPERT_TOTAL_BYTES`) on `default_stream`:
- **GPU time per copy:** mean `42.92 us`, median `43.01 us`, p95 `45.06 us` (`4.613 ms` synced total including loop warm/sync boundary; **`73.16 GB/s`** effective D2D bandwidth).
- **CPU dispatch time per `buf.copy_(..., non_blocking=True)`:** **`12.30 us`**.

### 5.2 Controlled Runtime Diagnostics: `S4_A` vs. `Comb17` (`Hello world!`, `seed=42`)
Executed in two separate isolated subprocesses (`--worker diag_d2d --variant {s4a,comb17}`) with `audit_events=False`, `audit_invariants=False`, and symmetric per-admission `CUDAEvent` + `perf_counter` hooks:

| Metric | `S4_A` Control | `Exp22HybridCacheEngine` (`Comb17`) | Delta (`Comb17 - S4_A`) |
| :--- | :---: | :---: | :---: |
| **Prefill D2D Copies (`admissions`)** | `2,731` | `2,104` | **`-627`** (`L00–L07` bypass) |
| **Prefill Evictions / Rejections** | `2,571` / `0` | `1,944` / `627` | `-627` / `+627` |
| **Prefill D2D Copied MiB** | `8,195.00 MiB` | `6,313.54 MiB` | **`-1,881.46 MiB`** |
| **Prefill D2D GPU Time (CUDA events)** | `128.830 ms` (`47.17 us`/copy mean) | `95.692 ms` (`45.48 us`/copy mean) | **`-33.138 ms`** |
| **AR Hits / Misses (`9,280` lookups)** | `1,742` / `7,538` | `2,371` / `6,909` | **`+629` hits / `-629` misses** |
| **AR Admissions (`D2D Copies`)** | `1,578` | `2,075` | **`+497`** |
| **AR Evictions / Rejections** | `1,578` / `5,960` | `1,979` / `4,834` | `+401` / `-1,126` |
| **AR D2D Copied MiB** | `4,735.16 MiB` | `6,226.52 MiB` | **`+1,491.36 MiB`** |
| **AR D2D GPU Time (CUDA events)** | `63.406 ms` (`40.18 us`/copy mean) | `83.696 ms` (`40.34 us`/copy mean) | **`+20.290 ms`** (`+0.020 s`) |
| **AR D2D GPU Latency (median / p95)** | `40.96 us` / `43.01 us` | `40.96 us` / `43.01 us` | `0.00 us` / `0.00 us` |
| **Total PF+AR D2D Copies** | `4,309` | `4,179` | **`-130`** |
| **Total PF+AR D2D Copied MiB** | `12,930.16 MiB` | `12,540.06 MiB` | **`-390.10 MiB`** |
| **Total PF+AR D2D GPU Time (CUDA events)** | `192.237 ms` | `179.387 ms` | **`-12.850 ms`** |
| **CPU `lookup()` Time (PF+AR)** | `25.895 ms` | `18.836 ms` | **`-7.059 ms`** |
| **CPU Admission Policy Time (PF+AR)** | `224.470 ms` | `24.452 ms` | **`-200.018 ms`** |
| **CPU D2D Dispatch + Diagnostic Event Time** | `148.062 ms` | `126.629 ms` | **`-21.433 ms`** |
| **Total CPU Cache-Mgmt Time (PF+AR)** | `398.426 ms` | `169.917 ms` | **`-228.509 ms`** |
| **Peak VRAM (Alloc / Reserved)** | `3,493.24` / `3,532.00 MiB` | `3,493.24` / `3,532.00 MiB` | `0.00 MiB` |

### 5.3 Distinguishing Real Runtime Costs vs. Diagnostic Instrumentation Overhead
1. **D2D GPU Execution Cost (`+20.290 ms` AR, `-12.850 ms` Total):**  
   The `+497` extra AR D2D copies in `Comb17` (`+1,491.36 MiB`, caused by higher churn in bounded `L08–L31` LFU and unrejected `L32–L39` LRU) cost **`+20.290 ms`** of GPU copy engine work at `~40.3 us` per copy on `default_stream`. Meanwhile, skipping `627` prefill admissions in `L00–L07` saves **`-33.138 ms`**, yielding a net GPU D2D reduction of **`-12.850 ms`**.
2. **CPU Policy Overhead (`-200.018 ms` savings):**  
   `S4_A` spends `224.470 ms` inside admission policy logic largely because `_min_victim` recomputes `min(...)` over a global `160`-entry `lfu_map` on evictions/decays, whereas `Comb17` scans at most `2`–`6` keys in `L08–L31` and uses `O(1)` `OrderedDict.popitem(last=False)` in `L32–L39`, reducing admission policy CPU time to `24.452 ms` (**`-200.018 ms`**).
3. **Diagnostic `CUDAEvent` Dispatch Overhead (Phase A Only):**  
   Comparing the uninstrumented microbenchmark (`12.30 us`/copy CPU dispatch) to `diag_d2d` (`148.062 ms / 4,309 = 34.36 us`/copy for `S4_A`; `126.629 ms / 4,179 = 30.30 us`/copy for `Comb17`), approximately `18–22 us` per copy of CPU dispatch time came purely from diagnostic `torch.cuda.Event(enable_timing=True)` allocation and `.record()` calls (`audit_d2d=True`). Uninstrumented production/Phase B runs (`audit_d2d=False`) do not incur any `CUDAEvent` overhead.

---

## 6. Readiness Check for Phase B

1. **Correctness:** 100% verified (`0` lookup/admit divergences across `12,011`/`9,640` operations, exact `319/319` tokens and exact WAV SHA-256).
2. **Memory & Fault Safety:** `0` extra VRAM (`3,493.24` / `3,532.00 MiB`), `0` swap in process, clean exception cleanup verified.
3. **Overhead Risk:** Negligible — AR D2D increase is only `+20.29 ms` while PF+AR D2D drops by `-12.85 ms` and CPU cache management drops by `-228.51 ms`.
4. **Phase B Recommendation (Not Started Here):** Because actual E2E wall-clock speedup depends on how NVMe/H2D wait savings from the `629` avoided AR misses interact with exposed async overlap under multi-prompt host conditions, an isolated **Phase B E2E benchmark** (`S4_A` vs `Exp22HybridCacheEngine` with `audit_d2d=False`, `audit_events=False`, `audit_invariants=False`, balanced ABBA across multiple prompts and clean host memory) is warranted — keeping `S4_A` untouched in production until Phase B passes.
