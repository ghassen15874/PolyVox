# Experiment 18 — Phase 1: FP8 Dequantization & H2D Investigation Report

**Date:** 2026-12-08  
**Classification:** Strictly Read-Only Engineering Investigation (zero production edits; zero prototype code implemented)  
**Target Production Engine (`S4_A`):** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`)  
**S0 Backup Verified:** `78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`  
**Untouched Baselines Verified:** [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`), [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`)  
**Deliverables:** [experiment18_fp8_h2d_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment18/experiment18_fp8_h2d_report.md), [experiment18_source_map.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment18/experiment18_source_map.md), [experiment18_profile.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment18/experiment18_profile.json), [exp18_fp8_h2d_profile.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment18/exp18_fp8_h2d_profile.py), [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment18/SHA256SUMS)

---

## 1. Executive Summary & Decision: **`NO-GO`** *(for Standalone FP8-Dequantization Prototype)*

1. **Is FP8 dequantization expensive in isolation? Yes (`74.6%` of expert GPU compute, `3.361 s` E2E GPU kernel time, `108,099` launches, `154.25 GiB` transient CUDA allocations):**
   - Eager PyTorch `dequantize_fp8_blockwise` launches **`3` separate CUDA kernels per matrix (`9` per expert)** (`233.6 us/expert` vs `98.4 us` SwiGLU at `M=1` in standalone microbench; **`2.592 s` AR + `0.769 s` Prefill = `3.361 s` GPU** during full E2E), moving redundant intermediate BF16 buffers in DRAM and churning **`12.00 MiB/expert`** (`118.25 GiB` AR + `36.00 GiB` Prefill).
2. **Yet in AR Decode (`29` frames), FP8 dequantization is NOT the bottleneck (`~0.16–0.24 s` E2E ceiling -> `NO-GO`):**
   - Each expert miss requires a **`1.279 ms`** PCIe Gen3 x4 H2D transfer (`3,146,496 B` at `2.56 GB/s`), whereas `dequant + SwiGLU` takes only **`0.360 ms`** (`0.250 + 0.111 ms`).
   - Across `29` frames, **`59.42%` (`1.540 s`) of AR dequantization overlaps `copy_stream` H2D DMAs**, while cached hits (`0.711 s`) + early miss waves (`1.408 s`) are masked behind NVMe `io_wait` (`4.63–6.62 s`) and **`7.062 s` of H2D wait stalls** (`73.3%` of `9.639 s` H2D directly stalls `default_stream` on `wait_event(slot_copy_done)`).
   - Discrete-event counterfactual replay across all `1,160` AR layers shows eliminating FP8 dequantization completely (`0x` GPU + `0x` CPU dispatch) yields only **`0.236 s`** (`15.6884 s -> 15.4527 s`), and realistic `3x–5x` fused kernels yield **`0.158–0.189 s`**, versus **`2.513 s`** for `0x` H2D.
3. **In Prefill (`S=24`), `0.769 s` dequant exposure is an artifact of `L558 torch.where()` sync, NOT GPU dequant cost (`0.021 s` once sync is removed):**
   - Because [drama3_optimized_engine.py#L558](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L558) runs `torch.where(expert_mask[eid])` inside the miss loop after `default_stream.wait_event(slot_copy_done[idx])`, CPU synchronizes on `default_stream` per miss (`2,731` times), crushing Prefill H2D/compute overlap to **`0.44%`** (`3.702 s` serialized H2D wait stall + `0.769 s` serialized dequant).
   - Prefill replay shows fixing that single host-sync (`async_no_where`, zero FP8 math changes) saves **`~1.90 s`** (`10.243 s -> 8.344 s`), after which eliminating FP8 dequantization saves only **`0.021 s`** (`8.344 s -> 8.323 s`).
4. **Conclusion (`NO-GO` on FP8 dequantization):** An isolated FP8 dequantization prototype fails the `>= 0.50 s` threshold under clean async pipelining (`~0.19 s` AR + `~0.02 s` Prefill = `~0.21 s` E2E ceiling, carrying BF16 scale-truncation parity risk proven in Exp 3). **Safest single next experiment candidate (if pursued):** investigate **non-blocking Prefill miss dispatch** (removing the `L558 torch.where()` per-miss sync, `~1.90 s` modeled Prefill gain with zero numerical change) and **H2D miss-count reduction** (selective shallow-layer LFU cache expansion).

---

## 2. FP8 Source Representation & Exact Numerical Semantics

Verified directly across all safetensors headers in `models/drama-3/` (`62,245` tensors total):
- **MoE Experts (`40 layers × 256 experts = 10,240 experts`):** Only MoE expert weights use FP8 (`30,720` `F8_E4M3` weights + `30,720` `F32` inverse scales). All `805` non-expert tensors (attention, norms, routers, shared experts, embeddings, AudioDecoder) are native `BF16`.
- **`config.json` metadata:** `{"quant_method": "bsgemm-moe", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}`.
- **Uniform packed byte layout (`EXPERT_TOTAL_BYTES = 3,146,496 B` / `3.0007 MiB` per expert):**
  - `gate_proj.weight` (`gw`): `torch.float8_e4m3fn`, `[512, 2048]` (`1,048,576 B`) | `weight_scale_inv` (`gs`): `float32`, `[4, 16]` (`256 B`)
  - `up_proj.weight` (`uw`): `torch.float8_e4m3fn`, `[512, 2048]` (`1,048,576 B`) | `weight_scale_inv` (`us`): `float32`, `[4, 16]` (`256 B`)
  - `down_proj.weight` (`dw`): `torch.float8_e4m3fn`, `[2048, 512]` (`1,048,576 B`) | `weight_scale_inv` (`ds`): `float32`, `[16, 4]` (`256 B`)
  - Blockwise quantization (`[128, 128]` blocks), row-major contiguous layout (`gw/uw` stride `(2048, 1)`).

### Exact `dequantize_fp8_blockwise` Semantics ([src/inference.py#L61-L69](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L61-L69))
1. **FP8->BF16 cast first:** `w_fp8.to(torch.bfloat16)` converts every `float8_e4m3fn` element to `bfloat16` (exact for all `256` encodings, verified bit-identical to `w_fp8.float().to(bf16)`). Viewed as `[rows//128, 128, cols//128, 128]`.
2. **F32->BF16 scale truncation BEFORE multiply:** `scale_inv.to(torch.bfloat16)` truncates `float32` block scales (`~0.00090–0.00366` in Layer 0) to `bfloat16` (`93.75%` of scales lose precision; only `6.25%` are exact BF16!).
3. **Multiply & round:** PyTorch dispatches `BinaryFunctor<BFloat16, BFloat16, BFloat16, MulFunctor<float>>`, which promotes both BF16 operands to `float32`, multiplies `(w_bf16 * scale_bf16)`, and rounds back to **`bfloat16`** (`prod.is_contiguous() == True`, `stride=(262144, 2048, 128, 1)` -> `.reshape(rows, cols)` is a zero-copy view).
4. **Numerical sensitivity:** Because `scale_inv` is pre-truncated to `bfloat16`, multiplying in `float32` (`(w.float() * s.float()).to(bf16)`) differs on **`14.53%`** of `Layer0.Exp0` weights by up to **`0.00390625`** (matching Exp 3's finding where FP32-scale Triton shifted hidden state `0.046875` and altered greedy token paths). Any exact drop-in replacement must preserve **`scale_inv -> bf16` before `MulFunctor<float>`** semantics.

---

## 3. Dequantization & H2D Execution Measurements

### 3.1 Clean Uninstrumented vs. Instrumented Runs (`Prompt="Hello world!"`, `seed=42`)

All `6` E2E runs reproduced exact parity (`319/319` tokens, `29` frames, natural EOS `248046`, WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, AR cache `step_counter=12,011`, `hits=1,742`, `misses=7,538`, `admissions=1,578`, `evictions=1,578`, peak VRAM `3,493.24 MiB` alloc / `3,532.00 MiB` reserved, process `VmSwap = 0`).

| Run Configuration | `init_s` | `prefill_s` | `ar_s` | `dac+tail_s` | **`total_e2e_s`** | `top_idx_sync_s` | `io_wait_s` | `enqueue_s` | `ad_s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean_run1` (cold cache start) | `1.2944` | `15.6043` | `21.9735` | `2.0976` | `39.6755` | `1.5898` | `9.5885` | `3.8770` | `3.1834` |
| `clean_run2` (warm page cache) | `1.2841` | `14.2521` | `19.7287` | `2.0802` | `36.0610` | `2.2450` | `6.6158` | `3.8797` | `3.2450` |
| `clean_run3` (warm page cache) | `1.2550` | `14.0069` | `19.6040` | `2.0514` | `35.6623` | `2.1876` | `6.4409` | `3.9195` | `3.2137` |
| **Clean Median (`3` runs)** | **`1.2841`** | **`14.2521`** | **`19.7287`** | **`2.0802`** | **`36.0610`** | **`2.1876`** | **`6.6158`** | **`3.8797`** | **`3.2137`** |
| `clean_monitor` (`nvidia-smi`) | `1.2732` | `14.0760` | `19.8238` | `2.1565` | `36.0563` | `2.2331` | `6.0683` | `3.9966` | `3.5177` |
| `native_audit` (`audit_events=True`) | `1.2621` | `14.0700` | `18.8980` | `2.0631` | `35.0312` | `2.3919` | `5.4473` | `3.8546` | `3.1900` |
| `timeline` (`Exp18Fp8H2dAuditEngine`) | `1.3020` | `14.1999` | `19.6155` | `3.1020` | `36.9174` | `2.3852` | `4.7459` | `4.3397` | `3.4328` |

*(Host state: AC online, `intel_pstate powersave / balance_performance`, `MemAvailable = 11.4–12.1 GiB -> 9.4–10.1 GiB`, `SwapUsed = 1.71–1.94 GiB` system-wide before runs; `Gate 4` historical reference median was `31.7114 s` / `17.1143 s` AR on lower background CPU/swap occupancy.)*

### 3.2 Standalone Microbench & Kernel Profiler (`320` Experts = `1` Frame)

- **Kernel Count (`9` dequant kernels / expert -> `2,880` / AR frame -> `108,099` E2E):**
  1. `3 × w_fp8.to(bf16)` (`unrolled_elementwise_kernel`, `122.18 us/exp`) — reads `3.0 MiB` FP8, writes **`6.0 MiB`** intermediate BF16.
  2. `3 × scale_inv.to(bf16)` (`vectorized_elementwise_kernel`, `5.80 us/exp`) — reads `768 B` F32, writes `384 B` BF16.
  3. `3 × blocks * scale_bf16` (`elementwise_kernel<128,4,MulFunctor<float>>`, `~105.6–110 us/exp`) — reads **`6.0 MiB`** intermediate BF16, writes **`6.0 MiB`** output BF16.
  - Followed by SwiGLU (`3 × cutlass_80_*gemm` = `68.10 us/exp`, `silu` `2.66 us`, `mul` `1.82 us`, `exp_slots_buf.copy_` `1.49 us`), plus `maybe_admit` D2D (`42.6 us` median `42.0 us`).
- **GPU Kernel vs. CPU Launch (`320` Experts Async/Sync Microbench):**
  - `dequant_only`: GPU **`74.75 ms` (`233.6 us/exp`)**, CPU enqueue `48.35 ms` (`68.3 us/exp` in `cudaLaunchKernel`, total `542 us/exp` CPU wrapper stack).
  - `swiglu_m1_predequant`: GPU **`31.48 ms` (`98.4 us/exp`)**, CPU enqueue `31.27 ms`.
  - Combined `dequant + swiglu`: GPU **`100.19 ms` (`313.1 us/exp`)** (`dequant = 74.61%` of expert GPU compute).
- **Allocator Churn:** `dequantize_fp8_blockwise` allocates **`12,584,448 B` (`12.00 MiB`, `9` allocs)** per expert (`4.00 MiB`/matrix, `8.00 MiB` peak live when `wg, wu, wd` coexist) vs **`12,288 B`** (`6` allocs) for SwiGLU -> **`118.25 GiB` (`257,520` allocs)** in AR + **`36.00 GiB` (`65,976` allocs)** in Prefill = **`154.25 GiB` E2E**.
- **Standalone PCIe Gen3 x4 H2D (`100 × 3,146,496 B` pinned->GPU):** `1.1427 ms` mean (`1.0382 ms` median), **`2.8002 GB/s` mean (`3.0311 GB/s` median, `3.1277 GB/s` max)**, CPU enqueue `15.1 us`/call.

### 3.3 Full Unified GPU Timeline (`timeline` & `native_audit`)

| Metric | Prefill (`40` Layers, `2,731` Misses, `0` Hits) | AR (`29` Frames / `1,160` Layers, `7,538` Misses, `1,742` Hits) | E2E Combined |
| :--- | :---: | :---: | :---: |
| **FP8 Dequant GPU (`total_dq_gpu_ms`)** | **`769.49 ms`** (`0.2818 ms`/miss mean) | **`2,591.65 ms`** (`89.56 ms/f` med; `2.078 ms/L` med) | **`3,361.14 ms`** |
| ↳ `cached` vs. `miss` split | `0.00 / 769.49 ms` | `711.17 / 1,880.48 ms` (`early 1,407.89` / `final 472.59 ms`) | `711.17 / 2,649.97 ms` |
| **CPU `dequant` Dispatch** | `552.58 ms` (`0.202 ms`/miss) | `1,999.03 ms` (`1.642 ms/L` med) | `2,551.61 ms` |
| **SwiGLU GPU (`total_sw_gpu_ms`)** | `452.02 ms` | `1,200.93 ms` (`365.06 cached + 835.87 miss`) | `1,652.95 ms` |
| **Dense + Attn + Router + SE GPU** | `4,030.95 ms` (`3,615.86 + 415.09`) | `924.58 ms` (`832.63 + 91.95`) | `4,955.53 ms` |
| **`maybe_admit` + Residual GPU** | `192.15 ms` | `83.41 ms` (`61.61 + 21.79`) | `275.56 ms` |
| **H2D Bytes (`3.0007 MiB/expert`)** | `8.593 GB` (`8,195 MiB`) | `23.718 GB` (`22,620 MiB` + `119 KB` `cur_frame`) | **`32.311 GB`** (`10,269` xf) |
| **H2D DMA Sum / Union (`copy_stream`)** | `3,605.63 / 3,605.63 ms` *(native `3,590.25`)* | `9,638.74 / 9,638.75 ms` *(native `9,658.34`)* | **`13,244.37 ms`** |
| **Effective H2D Bandwidth** | `2.5185 GB/s` mean (`2.633` med) | `2.5642 GB/s` mean (`2.519` med) | `~2.55 GB/s` |
| **`default_stream` H2D Wait Stall** | **`3,702.42 ms`** (`1.356 ms`/miss) | **`7,061.75 ms`** (`0.937 ms`/miss) | **`10,764.17 ms`** |
| **H2D Overlapped by `default_stream`** | **`0.44%`** (`15.97 ms`) | **`23.53%`** (`2,267.76 ms`) | **`17.24%`** (`2,283.73 ms`) |
| **Dequant Overlapped by `copy_stream` H2D** | **`0.01%`** (`0.04 ms`) | **`59.42%`** (`1,540.04 ms`) | **`45.82%`** (`1,540.08 ms`) |
| **Live GPU Utilization (`clean_monitor`)** | Combined `315` samples: `gpu_util` **`48.33%` mean (`53.0%` med, `89%` max)**, `mem_util 9.39%`, `SM 1,942 MHz`, `27.97 W`, `54.2 °C` | | |
| **Pinned Pool Stalls (`24` slots, `72.02 MiB`)** | `0` stalls (`7,538/7,538` AR immediate) | `0` stalls | `100%` sync-free reuse |

---

## 4. Stream Timeline & Critical-Path Attribution

1. **Why AR Dequant (`2.592 s`) Collapses to Only `~0.236 s` Exposed Critical Path:**
   - **Sample Trace (`AR Frame 15, Layer 10`, Wave 0 `[idx 0,1,2,3,5]` wakes at `298.35 ms`):**
     - `idx=0`: `copy_stream` H2D `[298.46, 299.50]` (`1.04 ms`) -> `default_stream` waits `0.97 ms`, runs `dq+sw` `[299.51, 299.86]` (`0.35 ms`).
     - `idx=1`: `copy_stream` starts H2D `[299.51, 300.67]` (`1.16 ms`) **in parallel** with `idx=0` `dq+sw`, so `default_stream` still stalls **`0.78 ms`** (`[299.89, 300.67]`) on `slot_copy_done[1]`! This repeats across `idx=2, 3, 5` (`0.99, 0.99, 0.63 ms` stalls) because **`1.28 ms` H2D > `0.36 ms` `dq+sw` (`3.5x` slower)**.
     - Removing `dequant` (`0.25 ms`) from non-final misses merely shifts their completion inside the remaining `0.6–1.0 ms` H2D stall!
   - **What IS exposed in AR:** Only the **final arriving miss** in `final_wave_miss_dq_ms` (`472.59 ms` across `1,160` layers, of which **`317.35 ms`** spills into Layer `l+1`'s `top_idx[0].tolist()` alongside `1,082.50 ms` `h2d_stall`, `125.74 ms` `sw`, `62.51 ms` `admit_res`). Accounting for Layer `l+1` CPU dispatch slack leaves **`226–236 ms`** exposed!
2. **Why Prefill Dequant (`0.769 s`) Exposed Currently, Yet Collapses Without Math Changes:**
   - **Sample Trace (`Prefill Layer 10`, Wave 2 `[idx 0,3]` wakes together at `3,257.62 ms`):** `idx=0` runs H2D `[3,257.84, 3,259.41]` -> `dq+sw` finishes at `3,259.80 ms`; ONLY THEN does `idx=3` start H2D at **`3,259.86 ms`** (`2.23 ms` after its NVMe read completed!) because `L558` `torch.where(expert_mask[eid])` blocked CPU on `default_stream`.

### Calibrated Discrete-Event Counterfactual Replay Results

| Scenario | AR Backbone (`s`) | AR Delta (`s`) | Prefill Backbone (`s`) | Prefill Delta (`s`) | Combined E2E Delta (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Replay** *(measured match)* | **`15.6884`** | `—` | **`10.2427`** *(serialized `L558`)* | `—` | `—` |
| `dq_gpu_0x` (`cpu_1x`, `h2d_1x`) | `15.4626` | `-0.2258` | `—` | `—` | `—` |
| **`dq_0x` + `cpu_dq_0x` (`h2d_1x`)** | **`15.4527`** | **`-0.2357`** | `9.4489` *(with `L558` sync)* | `-0.7938` | `-1.0295` *(artifact of `L558`)* |
| **`dq_0.33x` (`3x` fused BF16 dequant)** | `15.5304` | **`-0.1580`** | `9.7135` *(with `L558` sync)* | `-0.5292` | `-0.6872` *(artifact of `L558`)* |
| `dq_0.20x` (`5x` fused GEMV) | `15.4993` | `-0.1891` | `—` | `—` | `—` |
| **`async_no_where` ONLY (Prefill `dq 1x`)** | `15.6884` | `0.0000` | **`8.3443`** | **`-1.8984`** | **`-1.8984`** *(zero FP8 change!)* |
| **`dq_0x` AFTER `async_no_where`** | `15.4527` | **`-0.2357`** | **`8.3233`** | **`-0.0210`** *(on top of `no_where`)* | **`-0.2567`** *(true ceiling!)* |
| `h2d_0.5x` (`2x` PCIe BW, `dq_1x`) | `13.3208` | **`-2.3676`** | `—` | `—` | `—` |
| `h2d_0x` (`dq_1x`) | `13.1758` | **`-2.5126`** | `6.7748` | `-3.4679` | **`-5.9805`** |

---

## 5. Measurement Limitations & Overhead

- **Instrumentation overhead:** `Exp18Fp8H2dAuditEngine` allocates CUDA events per expert (`~1,800`/AR frame), cleared after `L722` `cuda.synchronize()`; its `ar_s` (`19.6155 s`) sits within the clean uninstrumented range (`19.604–19.729 s` warm).
- **Replay model assumptions:** AR replay anchors NVMe wake offsets relative to `submit_done` (`Baseline = 15.6884 s` vs measured `ar_s - audio_decoder_s = 16.1827 s`, `-3.0%` conservative gap because `audio_decoder_s` excludes `decode_frame` post-stack? No, minor inter-layer Python loop overhead); Prefill replay preserves inter-wave `io_wait_ms` (`10.2427 s` vs `Gate 4` `10.1733 s`, `+0.68%`!). Counterfactuals do not model hypothetical L2/PCIe contention shifts if all Prefill H2Ds bunch back-to-back.
- **Host variance note:** Session clean E2E median (`36.061 s`, `audio_decoder_s = 3.214 s`, `io_wait = 6.616 s`) ran with `1.71–1.94 GiB` prior system `SwapUsed`, slower than `Gate 4`'s `31.7114 s` reference, though all critical-path ratios and hardware kernel/DMA timings (`1.28 ms` H2D, `0.25 ms` dequant) match prior profiles identically.

---

## 6. Final Verdict & Answers to Section 9 Questions

1. **Is FP8 dequantization on the actual critical path?** Minimally in AR (`~0.24 s`), and only artificially in Prefill (`~0.79 s` ceiling) because `L558 torch.where()` stalls `H2D/default_stream` overlap (`0.44%`).
2. **How much of its measured cost is exposed on the critical path?** Out of **`3.361 s` GPU + `2.552 s` CPU dispatch** E2E, only **`~0.236 s`** (`~0.16–0.19 s` realistic `3x–5x`) is exposed in AR, and only **`0.021 s`** remains in Prefill once `L558` is non-blocking.
3. **Is H2D a separate bottleneck or substantially overlapped?** **H2D is the dominant GPU-side bottleneck (`13.24 s` DMA across `32.31 GB`, `7.06 s` AR + `3.70 s` Prefill `default_stream` stalls)** — only `23.5%` overlapped in AR (because H2D takes `1.28 ms` vs `0.36 ms` compute) and `0.44%` overlapped in Prefill (`torch.where` stall). Keeping FP8 packed (`3.0 MiB`) across H2D is optimal; only reducing miss count or fixing `L558` reduces H2D stalls.
4. **Realistic E2E improvement ceiling (FP8 dequantization only):** **`~0.16–0.26 s`** (once Prefill is properly async, or `~0.69 s` ONLY via `L558` serialization side-effect).
5. **Is an isolated FP8 dequantization prototype justified?** **`NO-GO`** (fails `>= 0.50 s` threshold and introduces FP8 BF16 scale-truncation divergence risk).
6. **Safest single next experiment candidate:** **Prefill non-blocking miss indexing (`PROTOTYPE CANDIDATE`)** — eliminate the per-miss `torch.where()` D2H sync inside `src/drama3_optimized_engine.py#L558` (preserving exact chunked `index_add_` order and zero floating-point changes; modeled **`~1.90 s`** Prefill gain), OR **`INVESTIGATE` / revisit selective shallow-layer LFU cache expansion** to cut AR miss count (`2.37–2.51 s` AR H2D stall + `4.6–6.6 s` NVMe `io_wait`).

**Experiment 18 Phase 1 is complete and strictly read-only. Production `S4_A` untouched. Stopped and awaiting user review.**
