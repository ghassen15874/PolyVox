# Experiment 7 — Expert Dequantization Optimization Investigation

## 1. Executive Summary & Final Decision

- **Target Pipeline:** Accepted **Experiment 6 Candidate C** ([exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py), `VramCachedAsyncDrama3Engine` base with `adaptive_lfu cap=160`, all `40` dense layers in VRAM, CPU `AudioDecoder`, `io_workers=2`, `prefetch_k=0`, `fadvise=none`, per-slot CUDA events + CPU `pos_int`).
- **Profiling Suite:** Read-only profiler [exp7_profile_dequant.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dequantization/exp7_profile_dequant.py) and raw measurements [exp7_measurements.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dequantization/exp7_measurements.json). Live Candidate C profiling achieved **`319/319`** exact codebook parity on `"Hello world!"` (`29` frames).
- **Baseline Integrity:** Original [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS), `vram_expert_cache_engine.py`, and `exp6_sync_free_engines.py` verified unmodified before and after profiling.

### Final Decision: **NOT WORTH PURSUING** (as the next optimization step)

While FP8 dequantization accounts for **`74%` of isolated expert GPU execution** (`254.3 us` of `344.8 us`, `12.00 MiB/expert` temporary allocations, `9×` global-memory traffic amplification vs raw FP8 size) and **`86.97 ms/frame`** cumulative GPU time in live Candidate C:
1. **Critical-path exposure is minimal:** Live Candidate C profiling proves **`17.19 ms/f`** (`hit`) hides behind `fut0` `os.preadv` worker wait, **`61.49 ms/f`** (`miss_mid`, `~0.28 ms/expert`) runs completely shadowed behind **`1.19 ms` PCIe Gen3 x4 H2D DMA** on `copy_stream`, and only **`8.29 ms/f`** (`miss_last`, `0.21 ms/layer` across 40 layers) lacks a trailing H2D copy—and largely fits inside Candidate C's `~1.3 ms/layer` cross-layer overlap window before `top_idx[0].tolist()`.
2. **Empirical confirmation from Experiment 3:** Even replacing eager dequant + GEMVs with `triton_fp8_expert_mlp_m1_accum` (`91.1 us` vs `344.8 us` isolated = **`3.79×` faster** GPU, `45.4 us` vs `315.0 us` CUPTI = **`6.94×` faster**) produced **no end-to-end speedup** (`48.06 s` vs `42.02 s` E2E; `0.710 s/f` vs `0.705 s/f` greedy) while introducing `FP32`-vs-`BF16` scale rounding drift (`mean_abs = 0.0714`, breaking exact parity).
3. **True critical-path bottlenecks remain elsewhere:** NVMe `os.preadv` (`286.9–388.8 ms/f` wait), PCIe DMA (`~305 ms/f`), serialized CPU `AudioDecoder` (`103–108 ms/f`), and Prefill `kswapd` swap-out spikes.

---

## 2. Current Execution-Path Audit (7A)

Every Drama 3 MoE expert (`40 layers × 256 experts`) executes identically across all `320` routed slots/frame (`8` experts/layer × `40` layers) via `dequantize_fp8_blockwise` ([src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L61-L70)):

```python
blocks = w_fp8.to(out_dtype).view(rows // 128, 128, cols // 128, 128)
return (blocks * scale_inv.to(out_dtype)[:, None, :, None]).reshape(rows, cols)
```

### Exact Tensor Layout & Memory Footprint per Expert

| Tensor | Shape | Stride | Dtype | Bytes | Storage Location |
| --- | --- | --- | --- | ---: | --- |
| `gw` (`gate_proj.weight`) | `[512, 2048]` | `[2048, 1]` | `torch.float8_e4m3fn` | `1,048,576` (`1.00 MiB`) | Contiguous VRAM cache view or `gpu_slots[0..1]` |
| `uw` (`up_proj.weight`) | `[512, 2048]` | `[2048, 1]` | `torch.float8_e4m3fn` | `1,048,576` (`1.00 MiB`) | Contiguous VRAM cache view or `gpu_slots[0..1]` |
| `dw` (`down_proj.weight`) | `[2048, 512]` | `[512, 1]` | `torch.float8_e4m3fn` | `1,048,576` (`1.00 MiB`) | Contiguous VRAM cache view or `gpu_slots[0..1]` |
| `gs`, `us` (`scale_inv`) | `[4, 16]` | `[16, 1]` | `torch.float32` | `256` each | Same `EXPERT_TOTAL_BYTES` (`3,146,496 B`) buffer |
| `ds` (`scale_inv`) | `[16, 4]` | `[4, 1]` | `torch.float32` | `256` | Same `EXPERT_TOTAL_BYTES` buffer |

### Execution Sequence, CUDA Kernels & Temporary Allocations (`1` Expert = `16` Kernels, `12.01 MiB` Churn)

1. **For each of `gw`, `uw`, `dw` (`3×` per expert = `9` kernels, `12.0015 MiB` temp alloc):**
   - `w_fp8.to(torch.bfloat16)` → launches `unrolled_elementwise_kernel<direct_copy_kernel_cuda, LoadWithCast<1>, StoreWithCast<1>>` (**non-vectorized byte-cast kernel**, `~41 us`/matrix), allocates **`2.00 MiB`** temporary `BF16` tensor #1 (`aten::empty_strided`).
   - `scale_inv.to(torch.bfloat16)` → launches `vectorized_elementwise_kernel<4, bfloat16_copy_kernel_cuda>` (`~2 us`/matrix), allocates `512 B`.
   - `blocks * scale_inv_bf16[:, None, :, None]` → launches `elementwise_kernel<128, 4, MulFunctor<float>>` over 4D view `[4, 128, 16, 128]` (`~36 us`/matrix), allocates **`2.00 MiB`** temporary `BF16` tensor #2 (`aten::mul`).
2. **SwiGLU Compute & Slot Copy (`7` kernels, `0.0117 MiB` temp alloc):**
   - `F.linear(cur_in_1, wg)` & `F.linear(cur_in_1, wu)` → `2× cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8>`.
   - `F.silu(g_out)` (`vectorized_elementwise_kernel`) + `* u_out` (`vectorized_elementwise_kernel`).
   - `F.linear(mid, wd)` → `cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_64x1_tn_align8>`.
   - `* top_w_1d[k_pos]` (`elementwise_kernel`) + `exp_slots_buf[k_pos].copy_(...)` (`Memcpy DtoD`).
3. **Repeated Dequantization of VRAM Cache Hits:** `OnlineVramExpertCache` (`cap=160`, `480.1 MiB`) stores raw FP8 + F32 scales and re-dequantizes all 3 matrices on every hit (`~60` hits/frame = `17.19 ms/f` GPU). Pre-storing 160 experts in `BF16` would require `+480 MiB` (`3,992 MiB > 3,788.8 MiB` hard VRAM ceiling), or halving capacity to `80` experts (increasing NVMe traffic).

---

## 3. Detailed GPU Profiling Results (7B)

### 3.1 Isolated Microbenchmark Breakdown (`100` Iterations, RTX 3050 `sm_86`)

| Sub-Operation | Isolated GPU Mean (`ms`) | p50 / p95 (`ms`) | Scaled ×320 (`ms/frame`) | CUPTI Kernels / Expert | Temp Alloc / Expert (`MiB`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gate_proj` dequant (`[512, 2048]`) | `0.0923` | `0.0916` / `0.0996` | `29.53` | `3` | `4.0005` |
| `up_proj` dequant (`[512, 2048]`) | `0.0810` | `0.0812` / `0.0816` | `25.93` | `3` | `4.0005` |
| `down_proj` dequant (`[2048, 512]`) | `0.0810` | `0.0811` / `0.0816` | `25.93` | `3` | `4.0005` |
| **Subtotal: Eager FP8 Dequant** | **`0.2543`** (`237.8 us` CUPTI) | `0.2539` | **`81.39`** (`73.8%`) | **`9`** | **`12.0015`** |
| `gate_proj` `F.linear` | `0.0296` | `0.0294` / `0.0307` | `9.49` | `1` | `0.001` |
| `up_proj` `F.linear` | `0.0297` | `0.0294` / `0.0306` | `9.50` | `1` | `0.001` |
| `SiLU * mul` | `0.0079` | `0.0079` / `0.0086` | `2.52` | `2` | `0.002` |
| `down_proj` GEMV + scale + `slot.copy_` | `0.0233` | `0.0231` / `0.0243` | `7.46` | `3` | `0.008` |
| **Total Eager Expert (`dequant + GEMV`)** | **`0.3448`** (`315.0 us` CUPTI) | `0.3441` / `0.3538` | **`110.34`** | **`16`** | **`12.0132`** |
| ↳ CPU Enqueue (`eager_total_cpu_enq_ms`) | `0.3075` | `0.3035` / `0.3254` | `98.39` | — | — |
| **Pre-dequantized `BF16` GEMVs only** | **`0.1033`** (`75.8 us` CUPTI) | `0.1023` / `0.1048` | **`33.07`** | `7` | `0.0117` |
| **CUDA Graph Replay (Eager Expert)** | `0.3114` (`0.0330` CPU) | `0.3113` / `0.3172` | `99.64` (`10.55` CPU) | `1` graph | static |
| *Exp 3 Ref:* `triton_dequant` + `F.linear` | `0.2386` (`0.1516` dq only) | `0.2157` / `0.2574` | `76.37` (`48.53` dq) | `10` | reused scratch |
| *Exp 3 Ref:* `triton_fused_m1` | **`0.0911`** (`45.4 us` CUPTI) | `0.0901` / `0.0954` | **`29.16`** (`30.27` CPU) | **`2`** | **`0.0000`** |

### 3.2 Live `CandidateCEngine` Pipeline Breakdown (`"Hello world!"`, `29` frames, `319/319` Parity)

| Pipeline Bucket | Gate Dq (`ms/f`) | Up Dq (`ms/f`) | Down Dq (`ms/f`) | Gate+Up GEMV (`ms/f`) | SiLU+Mul (`ms/f`) | Down+Store (`ms/f`) | Total GPU (`ms/f`) | CPU Enq (`ms/f`) | Critical-Path Exposure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`hit`** (`~60.1/f`) | `7.63` | `4.92` | `4.64` | `4.66` | `1.25` | `4.54` | **`27.64`** (`17.19` dq) | `28.74` | **Overlapped** with `fut0` `os.preadv` |
| **`miss_mid`** (`idx < m-1`, `~219.9/f`) | `20.90` | `20.22` | `20.37` | `18.52` | `5.64` | `10.39` | **`96.04`** (`61.49` dq) | `111.72` | **Overlapped** behind `1.19 ms` H2D DMA (`copy_stream`) |
| **`miss_last`** (`idx == m-1`, `40/f`) | `2.79` | `2.75` | `2.74` | `1.93` | `0.29` | `0.92` | **`11.43`** (`8.29` dq) | `17.12` | **Only un-DMA-overlapped miss** (`0.21 ms/layer` dq); largely inside `L+1` attn overlap |
| **`miss_admit_d2d`** | — | — | — | — | — | — | `3.50` | incl. above | Overlapped in `miss_mid` |
| **Total Live Expert GPU** | `31.32` | `27.89` | `27.75` | `25.11` | `7.18` | `15.85` | **`138.61`** (`86.97` dq) | **`157.58`** | Event-instrumented wall mean `1,020.7 ms` (`p50=807.0`) |

### 3.3 Live Frame 14 Full CUPTI Trace (`CandidateCEngine`)

- **Total CUDA kernels in Frame 14:** `9,974` (`386.20 ms` cumulative across streams, including `238×` `Memcpy HtoD` = `273.89 ms`).
- **Dequant kernel pattern calls (`elementwise_kernel` + `unrolled_elementwise_kernel` + `vectorized_elementwise_kernel`):** `5,311` launches = `69.55 ms` GPU (`18.0%` of GPU stream time; note `unrolled_elementwise_kernel` alone was `1,626` calls = `33.27 ms`).
- **GEMM/GEMV calls (`cutlass::Kernel2` + `gemv2T`):** `1,401` launches = `34.96 ms` GPU.
- **Total temporary VRAM allocation/free churn in 1 frame:** **`4,175.20 MiB`** (`~4.08 GiB/frame`), driven almost entirely by `6.0 MiB` (`aten::empty_strided` + `aten::mul`) per matrix × `~696` matrix ops (experts + dense).

---

## 4. Memory Bandwidth, Cache, and Occupancy Analysis (7C)

1. **Profiler Availability & Limitations:** `ncu` and `nsys` are not installed (`None` in PATH); `nvprof` (`/usr/bin/nvprof`) is legacy pre-Ampere and cannot collect SM86 hardware performance counters. Hardware behavior was therefore characterized via PyTorch 2.6 CUPTI (`ProfilerActivity.CUDA`, `profile_memory=True`) plus direct GDDR6 bandwidth calibration.
2. **RTX 3050 Laptop (`sm_86`) Hardware Specs & Calibrated DRAM Roofline:**
   - `16` SMs, **`1.5 MiB` L2 cache**, `max_threads_per_sm = 1536`, `65,536` 32-bit registers/SM, `6001 MHz` GDDR6 (`192 GB/s` theoretical).
   - Measured sustained D2D `copy_` DRAM bandwidth: `2 MiB` = `147.3 GB/s`, `16 MiB` = `176.7 GB/s`, **`64 MiB` = `180.2 GB/s`**.
3. **Bandwidth-Bound & `9×` Global-Memory Amplification:**
   - One expert has only `3.00 MiB` of raw FP8 weights (`1.00 MiB` × 3).
   - Eager `dequantize_fp8_blockwise + F.linear` performs **`9.00 MiB` of DRAM transfers per matrix** (`1 MiB` FP8 read → `2 MiB` temp write → `2 MiB` temp read → `2 MiB` `BF16` write → `2 MiB` `F.linear` read) = **`27.00 MiB`/expert (`8.64 GiB/frame`)**.
   - Because each expert allocates `6.00 MiB` of live intermediate `BF16` buffers (and `12.00 MiB` cumulative per expert), **working size exceeds the `1.5 MiB` L2 cache by `4×–8×`**, forcing nearly every intermediate write and read to hit off-chip GDDR6 DRAM!
   - Across `237.8 us` CUPTI (`21.0 MiB` dequant DRAM traffic), dequant achieves **`88.3 GB/s` (`49%` of peak `180.2 GB/s`)**, held down specifically by:
     - **`unrolled_elementwise_kernel` (`LoadWithCast<1>`)**: `123.0 us` for `9.0 MiB` (`1+2 MiB` × 3) = **`73.1 GB/s`** (`~41%` of peak—non-vectorized byte-level cast!).
     - **`MulFunctor` (`elementwise_kernel<128, 4>`)**: `108.8 us` for `12.0 MiB` (`2+2 MiB` × 3) = **`110.3 GB/s`**.
   - Note on `triton_sm86` kernel metadata: Triton `device_caches` returned empty for compiled register/smem inspection after the function returned in this wrapper (documented as a limitation; `sm_86` occupancy hardware counters require `ncu`, unavailable here).
4. **Scale Loads & Repeated Reads:** Scale tensors are only `256 B` (`4×16` or `16×4` floats) per `1 MiB` weight—`0.024%` of expert bytes, fitting inside a single cache line/L1 sector once broadcast; scale loads are not a bottleneck, whereas repeated `FP8 -> BF16` DRAM writes/reads and `FP8` byte-wise `LoadWithCast<1>` dominate.
5. **Launch Overhead vs. DRAM Work (CUDA Graph Proof):** Wrapping 1 eager expert in a `torch.cuda.CUDAGraph` slashed CPU host launch from `98.39 ms` → `10.55 ms` (×320), **yet GPU execution only changed from `110.34 ms` → `99.64 ms` (`-9.7%`)**, proving `~90%` of GPU time is real kernel/memory execution rather than inter-kernel bubbles.

---

## 5. Evaluation of Optimization Candidates (7D)

| Candidate | Target Bottleneck | Traffic & Launch Delta (per Expert) | Numerical Equivalence Risk | VRAM Impact | SM86 Suitability & Complexity | Expected Real Wall Impact on `Candidate C` |
| --- | --- | --- | --- | --- | --- | --- |
| **1. Fused Dequant + Gate/Up GEMV** | Eliminates `4 MiB` intermediate writes + `4 MiB` reads; shares `x_1d` across Gate & Up | `18 MiB -> 2 MiB` DRAM (`9×`); `10 -> 1` kernel | **High:** Exp 3 `FP32` scale caused `max_abs=0.0039` weight diff & `mean_abs=0.0714` MLP diff -> lost `319/319` token parity; even matching `scale.to(bf16)` risks `1-ULP` sum-order drift vs cuBLAS | `0 MiB` (`-8 MiB` temp) | High complexity (needs custom `uint8` E4M3FN decode because `sm_86` lacks `fp8e4nv`) | **Low (`~0 to -10 ms/f`)**: `miss_mid` (`0.28 ms`) already hides behind `1.19 ms` H2D DMA; Exp 3 `3D-C` failed E2E |
| **2. Fused Dequant + Down GEMV** | Eliminates `2 MiB` temp writes/reads + Down GEMV launch | `9 MiB -> 1 MiB` DRAM (`9×`); `6 -> 1` kernel | **High:** Same reduction-order & `scale_inv` precision sensitivity vs `cutlass_80_wmma` | `0 MiB` (`-4 MiB` temp) | Medium-High complexity | **Low (`< 5 ms/f`)**: overlaps DMA on `idx < m-1` |
| **3. Dequant into Reusable GPU Scratch Buffers** (`e.g., 6 MiB` static BF16 pool + single-kernel `triton_dequant`) | Eliminates `3.84 GiB/frame` `empty_strided`/`mul` temp churn + fuses `to(bf16) + mul` | `27 MiB -> 15 MiB` DRAM (`1.8×`); `9 -> 3` dequant kernels | **Zero if `scale_inv.to(bf16)` + exact `FP8->BF16` matches** (`triton_dequant` isolated `0.152 ms`, with `F.linear` `0.239 ms`) | **`+6.0 MiB` static** (`< 3,522 MiB` res) | Low-Medium complexity (cuBLAS GEMVs unchanged) | **Negligible (`~0 to -5 ms/f`)**: saves `-34 ms` isolated GPU (`110 -> 76 ms`), nearly all shadowed by NVMe/DMA |
| **4. On-the-Fly FP8 Decode Inside GEMV** (`uint8` register decode in warp) | Eliminates ALL intermediate `BF16` writes/reads | `27 MiB -> 3 MiB` (`9×`); `16 -> 2` kernels | **High** (see Candidates 1 & 2; requires exact `scale.to(bf16)` rounding & parity verification) | `0 MiB` | High (`uint8` bit-ops per element vs `FP16`/`BF16` tensor core `M=1`) | **Negligible today** (proven by Exp 3 `Step 3D-C`: `29.2 ms` ×320 GPU still lost E2E) |
| **5. Improved Memory Layout / Vectorized FP8 Loads (`uint32`/`uint4` vector loads)** | `unrolled_elementwise_kernel` (`73.1 GB/s`, `41%` peak) | `123 us -> ~60 us` isolated if vectorized (`16 B` loads) | **Low** (if outputting bit-exact `BF16` for `F.linear`) | `0 MiB` | Medium (or `torch.uint32` packed vector loads in custom kernel) | **Negligible (`< 5 ms/f`)** while `preadv`/DMA dominate |
| **6. CUDA Graphs** | `~88 ms/f` CPU Python kernel enqueue overhead | `320 × 16 -> 320` graph launches (`98.4 -> 10.6 ms` CPU) | **Zero** | **Impractical** (`cap=160` dynamic slot addresses per layer require graph-param patching or hundreds of graphs) | **Unsuitable** for dynamic `OnlineVramExpertCache` hit/miss control flow | **Not applicable** due to dynamic routing & cache slot addresses |
| **7. Overlapping Dequantization with Other Work** | Remaining `8.29 ms/f` `miss_last` GPU (`0.21 ms/layer`) | `0` kernel savings | **Low** | `0 MiB` | **Already largely achieved** by `Experiment 6 Candidate C` (`copy_stream` + cross-layer `L->L+1` overlap) | **Already captured** in Candidate C |

---

## 6. Numerical Risks & Validation Requirements

Layer-0 real-expert precision profiling (`experts.0..7`, `exp7_measurements.json`) established:
- Casting `scale_inv` to `bfloat16` (`src/inference.py` reference) vs keeping `FP32` shifts weights by up to **`0.00390625`**, causing a **`mean_abs = 0.0714` (`max_abs = 0.500`, `cos = 0.999969`)** divergence in Layer-0 expert sum for `triton_fp8_expert_mlp_m1_accum`.
- **Mandatory requirement for any future dequantization change:** Must pass **`990/990` (`long90`)** and **`319/319` (`"Hello world!"`)** exact codebook parity (or match `FP32` ground truth without increasing NVMe cold misses or changing EOS/WAV stability), verified against [step4a_long90.frames.pt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4a_long90.frames.pt) and [step4b_160_hello.frames.pt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4b_160_hello.frames.pt).

---

## 7. Explicit Measurement Limitations

1. **No `ncu` / `nsys` Hardware Counters:** `ncu` and `nsys` are unavailable on this host, and legacy `nvprof` does not support Ampere `sm_86`. Register pressure, warp stall reasons, and exact hardware occupancy % could not be directly sampled (`triton_sm86_kernel_attrs` cache inspection also returned empty).
2. **Live Instrumentation Observer Effect:** Recording `7` pairs of `torch.cuda.Event(enable_timing=True)` per expert (`2,240` events/frame) + Frame 14 CUPTI trace raised instrumented live frame mean (`1,020.7 ms`, `p50=807.0 ms` vs `684.8 ms` uninstrumented Candidate C), though GPU kernel durations (`138.61 ms/f` total, `86.97 ms/f` dequant) and parity (`319/319`) remain exact.
3. **Host Page-Cache State:** Live `"Hello world!"` `Candidate C` ran cleanly (`p50=807.0 ms`), with an isolated initial cold-frame tail (`max=5,879.2 ms`).

---

## 8. Recommendation for Experiment 8

**Do NOT implement FP8 dequantization or fused MoE GEMV kernels for Experiment 8.** The measured critical-path gain is too small (`< 10 ms/f`) relative to the **`287–389 ms/f` NVMe `preadv` wait**, **`103–108 ms/f` serialized CPU `AudioDecoder`**, **`4.09 s` DAC `torch.load`**, and **`kswapd` Prefill swap-out spikes (`1.68 GiB`)**.

Instead, prioritize Experiment 8 on **real critical-path bottlenecks** identified across Experiments 5–7:
1. **Preventing Prefill `kswapd` eviction of `AudioDecoder` (`ram_dense`, `2.33 GiB`)** (eliminating `3–5 s` Frame `0–1` swap-in stalls while preserving OS page cache for experts), **OR**
2. **CPU `AudioDecoder` speedup (`103–108 ms/f` unoverlapped, `100%` critical path) + `Modded-DAC` `codec.pth` pre-load (`4.09 s`)**.

Revisit **Candidate 3 (`triton_dequant` with `scale.to(bf16)` + `6 MiB` reusable scratch)** only *after* storage/CPU bottlenecks shrink toward GPU compute parity.
