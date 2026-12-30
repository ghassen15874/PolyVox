# Experiment 16 — Phase 1: Production Bottleneck Profiling Report

**Date:** 2026-12-07
**Target Engine:** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `SHA256: 78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`)
**Classification:** Strictly Read-Only Profiling (no production code changes, no optimization implementations, no config/governor changes)
**Established Baseline:** `35.0520 s` E2E median (`14.7866 s` Prefill mean, `18.2980 s` AR mean, `1.0575 s` Init mean, `29` frames, `319/319` tokens, `3,532.0 MiB` VRAM reserved)

---

## 1. Profiling Passes & Parity Verification

Implemented inside [exp16_phase1_profiler.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/exp16_phase1_profiler.py) with all raw data stored in [experiment16_phase1_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_phase1_results.json):

1. **Unperturbed Pass 1 (`43.9209 s`):** Exposed an OS page-cache / `kswapd` swap-thrashing regime triggered when `Cached` began high (`8.52 → 9.44 GiB` during Prefill) and `prefill_tower` burst `+2.17 GiB` anonymous dirty RAM.
2. **Unperturbed Pass 2 (`36.0826 s`, `pswpout = 0` during AR):** Clean steady-state profile with separated `_get_dense_gpu` vs `_get_dense_cpu` `os.preadv` load timers.
3. **CUDA-Trace Pass (`cuda-trace`):** Zero mid-layer syncs; non-blocking CUDA Events queried only at phase/frame boundaries across all `40` Prefill layers and all `1,160` (`29 × 40`) AR Decode layers.

- **Exact Parity (`3/3` Profiling Passes):** `319 / 319` exact AR tokens (`torch.equal == True`), `29` frames, natural EOS `248046`, valid RVQ `[0, 4048]`, `0` NaN/Inf, and byte-identical WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.

---

## 2. Scope A — Prefill Breakdown

`prefill_total_s`: **`15.8377 s`** (Clean Run 2) / **`17.0519 s`** (Swap-pressured Run 1)

| Component / Sub-Stage | Measured Time (`s`) | Data Volume / Calls | Hardware / Overlap Behavior |
| --- | ---: | --- | --- |
| **`prefill_backbone` (`40` layers, `S=24`)** | **`13.3402`** *(Run 2)* / `13.1804` *(CUDA trace)* | `9,049 MiB` NVMe (`0.995 GB/s`), `10,925 MiB` H2D | `cache_hits=0`, `2,731` misses, `2,571` evictions; `worker_exec = 24.82 s` cumulative (`9.26 ms` mean, `4.81 ms` queue wait, `126` OS cache hits `<0.5 ms`) |
| ↳ Sync `read_tensor_cpu()` (`_get_dense_gpu`) | **`2.5348`** *(Run 2)* | **`611` dense GPU tensors (`2,729.87 MiB`)** | **100% serialized on main thread** via single-threaded `os.preadv` before layer ops |
| ↳ `dense_gpu` (`chunk_gated_delta_rule` + GQA + router + SE) | **`4.2276`** *(CUDA trace)* | `40` layers × `S=24` | Pure GPU `default_stream`; `L00 = 398.2 ms` alone (chunked DeltaNet warmup), `L01..L39 ≈ 98 ms` avg |
| ↳ `dequantize_fp8_blockwise` (GPU) | **`1.0064`** *(CUDA trace)* | `8,193` matrices (`2,731 × 3`) | `2.23×` slower than SwiGLU GEMMs (`0.4522 s`); overlaps H2D/I/O except tail |
| ↳ `swiglu` GEMMs (`0.4522`) + `admit` D2D (`0.1689`) | **`0.6211`** *(CUDA trace)* | `2,731` experts | On `default_stream`; total Prefill GPU active = **`5.8551 s`** (**GPU idle = `55.58%`**) |
| ↳ `copy_stream` H2D DMA | `3.3423` *(overlapped)* | `2,731` transfers × `3.0 MiB` (`1.224 ms` avg) | Partially overlapped behind `default_stream` & `os.preadv` |
| ↳ Critical-path `expert_io_wait_s` (`FIRST_COMPLETED`) | **`3.7408`** *(Run 2)* / `3.6575` *(CUDA trace)* | `40` layers chunked `<=8` | Main thread blocks waiting on slow NVMe misses (`CPU idle = 57.7%`, `iowait = 15.1%`) |
| **`prefill_tower` (`13` CPU layers, `S=23`)** | **`2.4967`** *(Run 2)* / **`3.8400`** *(Run 1)* | `2,011–2,031 MiB` NVMe (`191` AD tensors) | **GPU 100% idle** |
| ↳ Sync `read_tensor_cpu()` (`_get_dense_cpu`) | **`1.7862`** *(Run 2)* | **`191` AudioDecoder tensors (`2,172.27 MiB`)** | **`71.5%`** of clean `prefill_tower_s` |
| ↳ CPU `S=23` BF16 tower compute + allocs | **`0.7105`** *(Run 2)* | `13` layers | Only `28.5%` of `prefill_tower_s` |

*(Combined main-thread synchronous `read_tensor_cpu()` across `prefill_backbone + prefill_tower` = **`4.3210 s`** reading `4,902.14 MiB` across `802` tensors!)*

---

## 3. Scope B — Autoregressive Decode Breakdown

`ar_loop_s` (`29` frames): **`18.2806 s`** (Clean Run 2; `24.1868 s` in Run 1 swap-thrash; `16.61 s` Backbone + AD in CUDA trace).

### 3.1 Frame & Component Distribution (`29` Frames)

| Metric (`ms/frame` unless noted) | Clean Run 2 Mean (`Med / p10–p95 / Max`) | Run 1 Swap-Thrash Mean (`Max`) | CUDA Trace (`1,160` layers, `audit_events=True`) |
| --- | ---: | ---: | ---: |
| **Total Frame Wall (`frame_wall_ms`)** | **`627.33`** (`629.27 / 530.3–753.7 / 827.5`) | `829.53` (`3,235.6` on `f01`) | `572.79` Backbone + AD |
| **Backbone Wall (`backbone_wall_ms`)** | **`529.74`** (`518.76 / 447.6–670.3 / 716.8`) | `714.91` (`3,096.6`) | `572.79` (`1,160` layer sum) |
| ↳ **`expert_io_wait_ms`** (`FIRST_COMPLETED`) | **`215.52`** (`205.47 / 147.9–369.5 / 381.5`) | `329.77` (`2,172.7`) | **`227.90`** (`39.8%` of BB) |
| ↳ **`top_idx_sync_ms`** (`top_idx[0].tolist()`) | **`79.72`** (`79.97 / 60.0–107.1 / 117.4`) | `69.05` (`100.6`) | **`72.38`** (`12.6%` of BB) |
| ↳ **`expert_enqueue_ms`** (`CPU dispatch`) | **`116.32`** (`121.05 / 86.5–143.2 / 149.3`) | `160.95` (`605.1`) | *(overlaps `default_stream`/DMA)* |
| ↳ `default_stream` GPU Active (`total_gpu`) | *(see CUDA trace →)* | — | **`161.09`** (`dense 33.69` + **`dequant 85.43`** + `swiglu 39.27` + `admit 2.70`) |
| ↳ `copy_stream` H2D DMA (`259.9`/f) | — | — | `317.27` (`1.221 ms/op`, `med 1.066`, `p95 1.767`) |
| **CPU AudioDecoder (`ad_internal_ms`)** | **`96.96`** (`108.25 / 70.4–120.8 / 126.0`) | `113.98` (`194.4`) | GPU 100% idle |
| **NVMe AR Throughput** | `252.37 MiB/f` @ **`0.871 GB/s`** (`8,816 ms` busy) | `269.35 MiB/f` @ `0.548 GB/s` | `779.99 MiB/f` H2D |
| **Cache & OOO Scheduling** | `1,742` hits (`18.77%`), **`1,077` OOO ahead of `idx0` (`386` L)** | Exact same (`1,023 / 367 L`) | Exact same |
| **CPU / Thermals (`AR`)** | `1.646 / 4` active cores (`60.2%` idle, `10.5%` iowait); `pre_AD 3,400 MHz → post 4,200 MHz`, `temp 47 °C` GPU | `1.391` cores (`48.4%` idle, `19.2%` iowait) | — |

### 3.2 Per-Layer Distribution (`1,160` Decode Layer Samples)
- **All `40` layers:** `min 3.56 ms`, `p10 7.41 ms`, `median 13.12 ms`, `mean 14.32 ms`, `p95 24.36 ms`, `max 217.78 ms` (`30` `linear_attention` med `13.25 ms` vs `10` `full_attention` med `12.51 ms`).
- **Top Slowest Layers Are Shallow Layers (`L00–L06`):** `L00` (`mean 25.31 ms`, `med 24.19 ms`, `io_wait 17.89 ms`, **`hits = 0.03`**), `L03` (`24.70 ms`, `hits = 0.00`), `L06` (`20.52 ms`, `hits = 0.72`), `L01` (`20.30 ms`, `hits = 0.00`), `L04` (`19.93 ms`, `hits = 0.03`), `L02` (`19.45 ms`, `hits = 0.07`), `L05` (`19.26 ms`, `hits = 0.14`) — vs `L22` (`15.19 ms`, `io_wait 4.51 ms`, `hits = 1.28`).
- **Compare vs Experiment 14 (`W2` ordered baseline):**
  - `OOO_W4` slashed AR `expert_io_wait_ms` by **`> 2×`** (`498.83 → 215.52 ms/f`).
  - As a direct consequence, **`top_idx_sync_ms` rose from `43.98 ms/f` (`W2`) → `72.38–79.72 ms/f` (`OOO_W4`)** because reducing NVMe stalls exposed the **`85.43 ms/f` eager `dequantize_fp8_blockwise` GPU queue on `default_stream`**!

---

## 4. Scope C — Resource Pressure Telemetry

- **VRAM (`3,788.8 MiB` guard):** `3,493.24 MiB` allocated / **`3,532.0 MiB` reserved** (`256.8 MiB` margin). Live `nvidia-smi` (Clean Run 2, `185` samples): `gpu_util` mean `45.2%` (`max 87%`, `p10 0.4%`), `mem_util` mean `9.1%` (`max 27%`), `gfx_mhz` mean `1,932 MHz`, `power` mean `26.9 W` (`max 33.4 W`), `temp` mean `47.1 °C` (`max 52 °C`).
- **Host RAM, Page Cache & Swap Sensitivity (`15,778 MiB` total):**
  - Clean Run 2: `MemAvailable` `11,174 → min 7,603.7 → 9,139 MiB`, `Cached` `8,363 → 8,109 MiB`, peak RSS `4,042.56 MiB`, AR `pswpout = 0`, `pgmajfault = 234`.
  - Swap-pressured Run 1 (`Cached` peaked at `9,440 MiB` right before `prefill_tower`): `prefill_tower`'s `+2.17 GiB` anonymous dirty RAM triggered **`153,774` direct-reclaim scans** and **`271,528` (`prefill_tower`) + `179,006` (`AR`) = `450,534` swapped-out pages (`1.76 GiB`)**, causing **`37,454` AR major page faults (`f01 = 3,235.6 ms`!)** and `+7.84 s` E2E degradation (`36.08 → 43.92 s`).

---

## 5. Ranked Top Three Remaining Bottlenecks

### Rank #1 — Cold NVMe Expert Miss Reads (`~10.0 s` Critical-Path Wait: `6.25 s` AR + `3.74 s` Prefill = `~28%` of `36.08 s` E2E)
1. **Measurements:** AR `expert_io_wait_ms = 215.52 ms/f` (`227.90 ms/f` CUDA trace; `252.37 MiB/f` NVMe @ `0.871 GB/s`, `81.23%` miss rate, `L00–L05` `0–1.7%` hit rate = `19–25 ms/L`); Prefill `io_wait = 3.74 s` (`9.05 GiB` NVMe @ `0.995 GB/s`, `100%` miss rate).
2. **Locations:** [PromotedDrama3Engine._run_backbone_layer](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L298-L355) (AR) & [L407-L448](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L407-L448) (Prefill); [OnlineVramExpertCache](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L139-L204) (`cap=160`).
3. **Why Critical Path:** Even with `OOO_W4`, CPU & GPU block on `wait(pending, FIRST_COMPLETED)` at every layer (`40/40` layers) until its slowest NVMe `3×1 MiB` read finishes (`GPU idle 55.6%` Prefill, `~72%` AR Backbone).
4. **Proposed Hypothesis:** Evaluate under `PromotedDrama3Engine` (`OOO_W4`) either (a) selective shallow-layer dense displacement (`Exp 4 Step 4D` idea revisited under `OOO_W4`: displacing `2–4` shallow dense layers frees `~136–272 MiB` VRAM for `+45–90` LFU expert slots focused where `hits` are `0%`), OR (b) zero-interference background/idle-window cache warming strictly excluded from active-layer worker contention.
5. **Risks:** Must keep reserved VRAM `< 3,788.8 MiB` (`256.8 MiB` headroom currently); shallow dense displacement increases dense H2D traffic if poorly sized; speculative pread risks `2C-k4`-style NVMe pollution if not throttled. Numerical parity `319/319` is trivially preserved if deterministic cache/reduction order stays intact.

### Rank #2 — Eager `dequantize_fp8_blockwise` + Downstream `top_idx[0].tolist()` Stream Drain (`~3.49 s` GPU Compute + `~2.10–2.31 s` AR CPU Sync Stall)
1. **Measurements:** `dequant_gpu_mean_ms = 85.43 ms/f` (`2.48 s` AR GPU = `53.0%` of AR GPU compute, **`2.18×` SwiGLU `39.27 ms/f`**) + `1,006.4 ms` (`1.01 s`) Prefill GPU dequant; causes **`top_idx_sync_ms = 72.38–79.72 ms/f` (`2.10–2.31 s` AR)** draining `default_stream` at Layer `L`.
2. **Locations:** `dequantize_fp8_blockwise` ([src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py)), called at [src/drama3_optimized_engine.py:317-319](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L317-L319), [:360-362](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L360-L362), [:396-398](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L396-L398), [:441-443](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L441-L443); `top_idx[0].tolist()` at [:289](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L289).
3. **Why Critical Path:** With `OOO_W4` shrinking `io_wait` by `> 2×` (`499 → 216 ms/f`), `85.4 ms/f` of `default_stream` FP8 unpacking (`960` PyTorch multi-op calls/frame allocating ~`3 GiB/f` temporary BF16 scratch) pushes `Layer L-1`'s tail right into `Layer L`'s unavoidable `top_idx[0].tolist()` sync (`72–80 ms/f`).
4. **Proposed Hypothesis:** Isolate a **single-kernel fused `sm_86` FP8→BF16 blockwise dequantizer** (Triton `Exp 3 Step 3D-B` or custom CUDA C++ kernel **only for dequantization**, keeping `cuBLAS F.linear` for exact GEMV performance & parity!). Cutting `85.4 ms/f` → `~15–20 ms/f` directly trims Prefill GPU (`~0.75 s`) and shrinks AR `top_idx_sync` (`~1.5–2.0 s` E2E gain).
5. **Risks:** Any mismatch in FP8 E4M3 NaN/denorm/exponent scaling vs `torch.float8_e4m3fn` `.to(bfloat16) * scale` could flip tokens — must enforce exact `max_abs_diff == 0.0` (bitwise BF16 equality) against `dequantize_fp8_blockwise()` before E2E testing.

### Rank #3 — Prefill Synchronous Dense/Tower Weight I/O, Chunked DeltaNet (`4.23 s`), & `kswapd` Swap Cliff (`+7.84 s` Risk)
1. **Measurements:** Sync single-threaded `read_tensor_cpu()` loads `2,729.87 MiB` (`2.5348 s`) in `prefill_backbone` + `2,172.27 MiB` (`1.7862 s`) in `prefill_tower` = **`4.3210 s`** (`12.0%` of clean E2E); Prefill `dense_gpu = 4.2276 s` (`L00 = 398.2 ms` chunked DeltaNet + `~98 ms` avg `L01..L39`). Under high `Cached` (`9.4 GiB`, Run 1), `prefill_tower`'s `+2.17 GiB` anon allocation triggered `450,534` swapped-out pages (`1.76 GiB`) and `37,454` AR major faults (`+7.84 s`: `36.08 → 43.92 s`).
2. **Locations:** `_get_dense_gpu` ([direct_pread_async_engine.py:288-308](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L288-L308)), `_get_dense_cpu` ([:310-316](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L310-L316)), `prefill_tower` ([:734-754](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L734-L754)), and `torch_chunk_gated_delta_rule` ([src/drama3_optimized_engine.py:224](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L224)).
3. **Why Critical Path:** Every one of `802` dense weights runs blocking `os.preadv` sequentially on the main thread before layer/tower execution, `4.23 s` of Prefill GPU runs pure-PyTorch chunked DeltaNet (`S=24`), and late `prefill_tower` allocation drives `kswapd`/direct reclaim into swap.
4. **Proposed Hypothesis:** (a) Parallelize dense weight `os.preadv` reading across `io_workers=4` (e.g., async pipelined dense layer prefetcher during Prefill), (b) test pre-allocating/staging `ram_dense` cleanly before `Cached` hits `9.4 GiB` watermark to eliminate swap-out cliffs, and (c) evaluate fused/`torch.compile` chunked GatedDeltaNet on `S=24` Prefill.
5. **Risks:** Preloading `2.17 GiB` `ram_dense` earlier reduces clean `Cached` headroom slightly during Prefill (`~8–9 GiB` remaining), so Prefill vs AR NVMe trade-off must be verified counterbalanced; compiled DeltaNet must preserve `319/319` exact parity.

---

*Experiment 16 Phase 1 complete. Zero production files or accepted baselines modified. Stopped and awaiting approval before designing any Phase 2 experiment.*
