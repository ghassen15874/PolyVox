# Experiment 11 — CPU BF16 AudioDecoder Architecture Audit & Reference Baseline

## 1. Environment, Hardware & Cache Topology

Measured live on the target host prior to any Experiment 11 optimization:

| Component | Measured Value |
| --- | --- |
| CPU | 11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz (1 socket, 1 NUMA node, 4 physical cores / 8 logical CPUs) |
| L1d / L1i Cache | 48 KiB L1d (12-way, 64 B line, shared 2 SMT) / 32 KiB L1i (8-way, 64 B line) per core |
| L2 Cache | 1,280 KiB (1.25 MiB) unified per core (20-way, 64 B line; 5 MiB aggregate across 4 cores) |
| L3 Cache (LLC) | **8,192 KiB (8.00 MiB)** unified shared across CPUs `0–7` (8-way, 64 B line) |
| SIMD ISA Flags | `avx`, `avx2`, `fma`, `f16c`, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512_vbmi2`, `avx512_vnni` (**`avx512_bf16 = False`**) |
| System RAM / Swap | 15,778 MiB DDR4 RAM (`~7,279–8,157 MiB` available pre-decode; `~9,929 MiB` idle), 16,165 MiB swap, 4,096 B page size |
| Package Power Limits | RAPL `long_term = 60 W`, `short_term = 64 W` |
| GPU | NVIDIA RTX 3050 Laptop GPU (`4,096 MiB` VRAM, `sm_86`) |
| PyTorch / BLAS | `torch 2.6.0+cu124`, `oneMKL 2024.2`, `oneDNN v3.5.3`, OpenMP 4.5, `mkldnn = True` |
| Default Threading | `torch.get_num_threads() = 4`, `torch.get_num_interop_threads() = 4` |

---

## 2. CPU AudioDecoder Architecture, Working Set & Memory Layout Audit

Inspected live from `CandidateCEngine.ram_dense` in [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py#L525-L595) and [direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L651-L798) via [exp11_baseline_bench.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_baseline_bench.py).

### 2.1 Parameter Inventory (`192` `torch.bfloat16` Tensors = `2,332.27 MiB`, `0` Biases)

| Group | Tensor Count | Shape(s) | Total MiB | Per-Frame Access Pattern |
| --- | ---: | --- | ---: | --- |
| Dense Linears (`eh_proj`, `wqkv`, `wo`, `w1`, `w2`, `w3` × 13 layers + `heads` × 9) | `87` | `[2048,4096]`, `[9216,2048]`, `[2048,4096]`, `[6144,2048]`, `[2048,6144]`, `[4096,2048]` | **`1,964.0000`** | **100% dense stream** (`M=1` GEMV, read once per frame) |
| Global Codebook Embeddings (`audio_decoder.codebook_embeddings.weight`) | `1` | `[40960, 2048]` | `160.0000` | Sparse `F.embedding_bag` (6 rows = 24 KiB/frame) |
| Per-Layer Semantic/Codebook Embeddings (4 shared + 9 MTP) | `13` | `[4096, 2048]` | `208.0000` | Sparse `F.embedding` (1 row = 4 KiB/layer = 52 KiB/frame) |
| RMSNorm Weights (`enorm`, `hnorm`, `attention_norm`, `ffn_norm`, `final_layernorm`, `q_norm`, `k_norm` × 13) | `91` | `65 × [2048]`, `26 × [256]` | `0.2666` | Dense read (`267 KiB` total; fits inside L2/LLC) |
| **Total AudioDecoder (`ram_dense`)** | **`192`** | All `torch.bfloat16` | **`2,332.2666`** | **`1,964.34 MiB` touched per frame** |

### 2.2 Cache-Capacity Mismatch & Memory Alignment Findings

1. **Zero Weight Reuse Across L2/L3 (Pure DDR4 Streaming):**
   - Smallest dense linear weight (`[2048, 4096]` or `[4096, 2048]`): **`16.00 MiB`** = **`2.0×` the entire 8.00 MiB LLC** (`12.8×` per-core 1.25 MiB L2).
   - Largest dense linear weight (`wqkv` `[9216, 2048]`): **`36.00 MiB`** = **`4.5×` LLC**.
   - Single transformer layer (6 linears): **`140.00 MiB`** = **`17.5×` LLC** (`4` shared layers = `560.00 MiB`; `9` MTP layers + `9` heads = `1,404.00 MiB`).
   - Full decode frame linear weight stream: **`1,964.00 MiB`** = **`245.5×` LLC**.
2. **Heap/mmap Fragmentation & Alignment (`DirectSafetensorsReader.read_tensor_cpu`):**
   - `192 / 192` tensors are `is_contiguous() == True` and `64`-byte aligned (`ptr % 64 == 0`), **but only `2 / 192` are `4,096`-byte page-aligned**.
   - Each tensor is allocated independently via `torch.empty(nb, dtype=torch.uint8)` (`malloc`/anonymous mmap), creating **`86 / 86` non-zero virtual address gaps** between consecutively executed linear weights.
   - Tensors span two safetensors files (`77` in `model-00014-of-00015.safetensors`, `115` in `model-00015-of-00015.safetensors`) in non-execution file offset order.
3. **Lack of Hardware `avx512_bf16`:**
   - The i5-11320H does not have `avx512_bf16`, so BF16 `aten::mm` uses software/oneDNN/oneMKL BF16->FP32 conversion paths alongside `F.linear` on `[1, K]` inputs.
4. **Control-Flow & Intermediate Tensor Churn Inside `_run_tower_layer` and `decode_frame`:**
   - **KV cache reallocation:** `state.tower_kv[layer_idx]` uses `torch.cat([pk, k_b], dim=2)` (`26` new allocations/frame) plus `repeat_interleave(8, dim=1)` (`26` GQA copies/frame, e.g. `139 KiB` per tensor at `S=16`) before `F.scaled_dot_product_attention`.
   - **`rms_norm_zero_centered` overhead (`91` calls/frame):** Every call converts `x.float()` twice, computes `(1.0 + weight.float())` dynamically, and casts back to `bfloat16`.
   - **Redundant RoPE computation:** `self._tower_rope(positions)` recomputes `cos/sin` and `apply_partial_rope_interleaved` performs repeated FP32 splits/stacks/casts **`13` times per frame** for the exact same `[pos_int]`.
   - **Unfused SwiGLU (`w1`, `w3`):** `feed_forward.w1` (`[6144, 2048]`) and `feed_forward.w3` (`[6144, 2048]`) run as two separate `F.linear` dispatches (`26` calls) on the identical `ffn_in` vector.

---

## 3. Reproduced BF16 Reference Baseline Results

All numbers below come directly from [experiment11_baseline.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_baseline.json).

### 3.1 Standalone Warm Repeated CPU AudioDecoder Microbenchmark (`--mode micro`)

Exact parity verified against deterministic E2E greedy trace: **`297 / 297`** codebook entries (`100.0%` exact match across all 27 steps; E2E greedy matches Experiment 10 BF16 greedy reference at **`286 / 286`**).

| Benchmark Workload | Mean (ms) | Median (ms) | p95 (ms) | Min (ms) | Max (ms) | Std (ms) | Thread CPU (ms/f) | Linear BW (GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10× Real 26-Frame Trajectory (`260` frames, post-warmup) | `87.64` | `99.21` | `110.12` | `61.78` | `136.03` | `18.80` | `87.58` | `23.50` mean / `20.76` med |
| Fixed-KV `S=16` (`40` calls, identical input, post-warmup) | `88.28` | `98.91` | `113.30` | `61.97` | `127.78` | `20.76` | `88.17` | `20.82` med |

*Note on jitter:* Across the `10` trajectory runs, per-run means ranged `83.46–91.32 ms` (`mean 87.64 ± 2.75 ms`), with `453` non-voluntary context switches (`0` voluntary, `3` minor page faults, `0` major faults). A clean 20-iteration CPU frequency probe at `4.13–4.30 GHz` ran at `62.30–75.84 ms`, showing strong sensitivity between peak ~`62–65 ms` bursts and sustained `99–113 ms` OpenMP/power-budget/scheduling steady state.

### 3.2 Operator-Level & Per-Layer Breakdown (`78` Instrumented Frames)

Total instrumented frame time: **`91.41 ms/frame`**.
- **All `87` Dense Linear `F.linear` ops:** **`77.23 ms/frame` (`84.49%`)**
- **All Non-Linear ops & Python/tensor overhead:** **`14.18 ms/frame` (`15.51%`)**

| Operation Group | ms / Frame | Share (%) | Notes |
| --- | ---: | ---: | --- |
| `wqkv_linear` (13× `[9216, 2048]`) | `18.78` | `20.55%` | Largest linear (`468 MiB` read) |
| `ffn_w1_linear` (13× `[6144, 2048]`) | `11.94` | `13.06%` | Shares `ffn_in` with `w3` (`312 MiB`) |
| `ffn_w3_linear` (13× `[6144, 2048]`) | `11.71` | `12.81%` | Shares `ffn_in` with `w1` (`312 MiB`) |
| `ffn_w2_linear` (13× `[2048, 6144]`) | `11.64` | `12.73%` | `312 MiB` |
| `wo_gate_linear` (`sigmoid(gate) * attended` + `wo`) | `9.27` | `10.14%` | `208 MiB` linear + elementwise |
| `eh_proj_linear` (13× `[2048, 4096]`) | `8.22` | `8.99%` | `208 MiB` |
| `mtp_head_linear` (9× `[4096, 2048]`) | `5.67` | `6.21%` | `144 MiB` (`0.59–0.69 ms` each) |
| **91× `rms_norm` combined** (`eh_prep` `1.51` + `attn` `1.10` + `qk` `2.02` + `ffn` `1.17` + `final` `1.23`) | **`7.02`** | **`7.68%`** | Dominant non-linear overhead |
| `rope` (13× `_tower_rope` + `apply_partial_rope_interleaved`) | `2.47` | `2.71%` | Recomputed 13×/frame for same `pos` |
| `sdpa_repeat_attn` (13× `repeat_interleave` + CPU flash SDPA) | `2.31` | `2.53%` | Includes GQA 8× tensor copy |
| `embedding` (13× `F.embedding` + `where` + `shared_in` add) | `0.79` | `0.87%` | Sparse row reads |
| `ffn_silu_mul` (13×) | `0.55` | `0.61%` | Activation gating |
| `kv_cache_cat` (13× `transpose/unsqueeze/cat`) | `0.43` | `0.47%` | Reallocates `26` KV tensors/frame |
| `sampling` (9× `sample_top_k_top_p`) | `0.36` | `0.39%` | Argmax/top-p |
| `_shared_input` + `prep_cast` + `stack_output` | `0.25` | `0.27%` | Outer loop glue |

Per-layer wall time is balanced across all 13 layers:
- `4` Shared layers: `6.51–6.68 ms` each (`mean = 6.61 ms/layer`).
- `9` MTP layers (transformer only): `6.44–6.60 ms` each (`mean = 6.52 ms/layer`), plus `0.59–0.69 ms` per head (`mean = 0.63 ms/head`).

### 3.3 `torch.profiler` CPU Activity & Allocation Summary (`3` Frames, `S=16`)

Total Self CPU profiled: `67.86 ms/frame`; Total Self CPU temporary allocations: **`11.72 MiB/frame`**:

| ATen Operator | Calls / Frame | Self CPU (ms/f) | Share (%) | Self CPU Mem (KiB/f) |
| --- | ---: | ---: | ---: | ---: |
| `aten::mm` | `87.0` | `54.61` | `80.48%` | `774.0` |
| `aten::_to_copy` | `737.0` | `1.60` | `2.36%` | `14.7` |
| `aten::copy_` | `790.0` | `1.42` | `2.09%` | `0.0` |
| `aten::add` | `236.0` | `0.78` | `1.15%` | `683.8` |
| `aten::mul` | `325.0` | `0.76` | `1.12%` | `1,886.6` |
| `aten::_scaled_dot_product_flash_attention_for_cpu` | `13.0` | `0.74` | `1.09%` | `-57.6` |
| `aten::empty_strided` | `776.0` | `0.63` | `0.93%` | `3,169.2` |
| `aten::to` | `859.0` | `0.55` | `0.81%` | `0.0` |
| `aten::cat` | `92.0` | `0.46` | `0.68%` | `721.6` |
| `aten::div_` / `pow` / `mean` / `sum` (RMSNorm) | `91.0` each | `1.42` | `2.09%` | `754.8` |

Note the huge non-linear churn: **`859` `aten::to` + `737` `_to_copy` + `790` `copy_` + `776` `empty_strided` calls every single frame**.

### 3.4 End-to-End Baseline (`CandidateCEngine` + `Experiment 9` DAC, `"Hello world!"`, `seed=42`, `3` Subprocesses)

| Metric | Run 1 | Run 2 | Run 3 | 3-Run Mean ± Std (Median) |
| --- | ---: | ---: | ---: | ---: |
| Frames Generated | `29` | `29` | `29` | `29` |
| Token Parity (`step4b_160_hello`) | `319 / 319` | `319 / 319` | `319 / 319` | **`319 / 319` (`100%`)** |
| WAV SHA256 Exact vs `step4b_160_hello.wav` | Match (`4b53910a...`) | Match (`4b53910a...`) | Match (`4b53910a...`) | **Identical (`0` NaN/Inf, RMS `0.1789`)** |
| Prefill Wall Time (s) | `16.18` | `16.58` | `15.97` | `16.24 ± 0.31` (`16.18`) |
| Decode Mean Frame (ms) | `792.53` | `719.70` | `683.10` | **`731.78 ± 55.71` (`719.70`)** |
| Decode Median Frame (ms) | `773.53` | `705.89` | `661.46` | `713.62 ± 56.43` (`705.89`) |
| Decode p95 Frame (ms) | `1,048.25` | `913.35` | `918.39` | `960.00 ± 76.47` (`918.39`) |
| **AudioDecoder Time (ms/frame)** | **`107.04`** | **`103.32`** | **`98.97`** | **`103.11 ± 4.04` (`103.32`)** |
| **AudioDecoder Share of Decode (%)** | `13.51%` | `14.36%` | `14.49%` | **`14.12 ± 0.53%` (`14.36%`)** |
| Backbone + Other (ms/frame) | `685.49` | `616.38` | `584.13` | `628.67 ± 51.79` (`616.38`) |
| Cache Hit Rate / H2D / NVMe | `18.77%` / `780.0` / `344.8` | `18.77%` / `780.0` / `306.3` | `18.77%` / `780.0` / `268.8` | Page cache warmed Run 1→3 |
| Exp9 DAC Load / Vocode (s) | `2.074` / `0.386` | `1.147` / `0.185` | `1.177` / `0.181` | `1.466` / `0.251` |
| Total Runtime (s) | `43.32` | `40.50` | `38.75` | `40.86 ± 2.31` (`40.50`) |
| Peak CUDA Alloc / Reserved (MiB) | `3,475.2` / `3,512.0` | `3,475.2` / `3,512.0` | `3,475.2` / `3,512.0` | Identical |
| End Process RSS / Min RAM Avail (MiB) | `4,046.7` / `7,264.3` | `4,040.8` / `8,106.5` | `4,039.0` / `8,114.7` | Stable (`~8.1 GiB` avail) |

*(Note: `bit_exact_wav_vs_step4b` float diff before writing PCM16 WAV was `3.05e-5` = 1 PCM16 LSB; on disk after `sf.write` all 3 runs produce the exact `step4b_160_hello.wav` SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.)*

---

## 4. Proposal for the Most Promising First Candidate

**Recommendation: Start with Candidate A — CPU Threading, Core Pinning & OpenMP Execution Regime.**

**Data-driven rationale:**
1. **Fixes the execution baseline before touching layout/fusion:** The baseline shows substantial timing spread in `AudioDecoder` (`61.78 ms min` vs `99.21 ms median`, `std = 18.80–20.76 ms` standalone; `98.97–107.04 ms/frame` in E2E). Each frame executes **`87` `aten::mm` dispatches** across PyTorch's default `num_threads=4`, while E2E concurrently runs **`2` async I/O worker threads** and experiences `184–310` non-voluntary context switches during a 29-frame decode.
2. **DDR4 bandwidth & OpenMP barrier physics:** Linear GEMVs account for **`84.49%` (`77.23 ms/f`)** of AudioDecoder execution and stream `1,964 MiB` across dual-channel DDR4 (`245.5×` L3 LLC). Dual-channel DDR4 memory bandwidth often saturates at fewer than `4` active compute threads or degrades under SMT/I/O thread oversubscription and OpenMP spin-wait contention. Measuring `num_threads` (`1, 2, 3, 4, 6, 8`), interop threads, and core/affinity behavior cleanly isolates how much latency and variance comes from threading alone vs DDR4 bandwidth saturation.
3. **Zero numerical risk & clean layering:** Threading/affinity preserves **100% bit-exact BF16 semantics** (`319/319` E2E parity) and establishes the lowest-variance thread regime on which subsequent candidates (such as **Candidate C**: eliminating the `14.18 ms/frame` of `rms_norm` FP32 casts, `776` `empty_strided` allocs, `13×` redundant RoPE, and KV `cat`/`repeat_interleave`, or **fusion/packing** of `w1+w3`) can be evaluated without OpenMP jitter confounding `3–15 ms` gains.
