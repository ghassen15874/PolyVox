# MOSS-TTS — M-Exp 0: Runtime Feasibility & Bottleneck Validation

**Date:** 2026-12-10  
**Scope:** Synthetic Hardware Validation & Read-Only Source Verification (zero MOSS weights downloaded, zero packages installed, zero environments created, zero edits to PyShare, DRAMA3, S2-Pro, or Desktop UI)  
**Verified Hardware State at Preflight:**  
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` total, **`3891 MiB` free** / `8 MiB` used idle, driver `550.163.01`, CUDA `12.4`) **[Measured]**  
- **CPU:** `11th Gen Intel Core i5-11320H @ 3.20GHz` (`4` cores / `8` threads `0-7`) **[Measured]**  
- **Host RAM:** `15778 MiB` total, **`10790 MiB` available**, `0 MiB` swap used **[Measured]**  
- **Protected DRAMA3 SHA-256 Hashes:** `src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py` all verified unchanged **[Measured]**  
*(Note: `/home/kali/.pyshare/environments/drama3-airllm/bin/python3.13` symlink is currently broken due to system upgrade to `python3.14`; synthetic CUDA/CPU benchmarks were compiled and executed natively via `g++ 16.2.0` + CUDA `12.4` `cudart` + `cublas` without touching PyShare.)*

---

## 1. Corrected Architecture & Memory Assumptions

### 1.1 Why `18` vs `16` GPU Layers & Recalculated VRAM Budgets (`3,891 MiB` Idle Free)
Each `Q4_K_M` layer of `MossTTSDelay-8B` averages **`~133.8 MiB`** **[Calculated]** (`5.05 GB` / `4,816 MiB` ÷ `36`).  
Non-layer GPU allocations (`n_ctx = 2048`): CUDA context + `cublas` (`~91.8 MiB` **[Measured]** at `cudaMemGetInfo` init, growing to `~280 MiB` **[Estimated]** with `ggml-cuda` graph), KV cache (`8.0 MiB/GPU layer` **[Calculated]**), and `ggml` compute scratch (`~500 MiB` **[Estimated]**).

| GPU Layers | Weights **[Calc]** | KV Cache (`n_ctx=2048`) **[Calc]** | Compute + CUDA Init **[Est]** | Total Peak VRAM **[Est]** | Headroom (`3,891 MiB`) | Usage Scope |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **12** | `1,606 MiB` | `96 MiB` | `~780 MiB` | **`~2,482 MiB`** | `~1,409 MiB` | Safe with Desktop UI + Browser |
| **14** | `1,873 MiB` | `112 MiB` | `~780 MiB` | **`~2,765 MiB`** | `~1,126 MiB` | Safe with Desktop UI |
| **16** | `2,141 MiB` | `128 MiB` | `~780 MiB` | **`~3,049 MiB`** | `~842 MiB` | **Recommended Cap** (safe with Desktop UI `~150–250 MiB`) |
| **18** | `2,408 MiB` | `144 MiB` | `~780 MiB` | **`~3,332 MiB`** | `~559 MiB` | **Headless Only** (risks spill/OOM if Desktop UI uses `>300 MiB`) |

### 1.2 `n_vq_for_inference` Source Verification (`OpenMOSS/MOSS-TTS`)
- **Verified in `moss_tts_delay/modeling_moss_tts.py` vs `moss_tts_local/modeling_moss_tts.py`:**
  - **`n_vq_for_inference` DOES NOT EXIST in `moss_tts_delay` (`MossTTSDelay-8B`).** It is implemented only in `moss_tts_local` and `moss_tts_local_v1.5`.
  - In `moss_tts_delay/modeling_moss_tts.py`: `self.emb_ext` has `n_vq = 32` audio tables (`L175–178`, all summed at `L209`) and `self.lm_heads` has `33` heads (`1` text + `32` RVQ, all executed at `L285–294`).
  - **Does reducing VQ count change the generated representation?** **Yes.** Skipping `emb_ext[k..31]` and `lm_heads[1+k..32]` discards RVQ residual levels `k..31` (acoustic fine detail), directly altering the generated audio representation rather than skipping redundant compute.

---

## 2. PCIe & Pinned-Memory Synthetic Benchmark Results **[Measured]**

Executed on RTX 3050 Laptop (`VRAM init`: `91.8 MiB used`, `3,805.8 MiB free`):

| Transfer Mode | Buffer Size | Latency (Median) | Bandwidth | CPU Submit | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pageable H2D** (`malloc` + `cudaMemcpy`) | `128 MiB` | `44.20 ms` | **`3.037 GB/s`** | blocking | `219.8 MiB` |
| **Pinned Sync H2D** (`cudaMallocHost`) | `128 MiB` | `43.37 ms` | **`3.095 GB/s`** | blocking | `219.8 MiB` |
| **Pinned Async H2D** (`cudaMemcpyAsync`) | `128 MiB` | `43.41 ms` DMA (`43.42 ms` wall) | **`3.092 GB/s`** | **`0.004 ms`** | `219.8 MiB` |
| **Pageable H2D** (`1` Qwen3-8B BF16 layer) | `368 MiB` | `126.62 ms` | **`3.047 GB/s`** | blocking | `459.8 MiB` |
| **Pinned Sync H2D** (`1` Qwen3-8B BF16 layer) | `368 MiB` | `124.85 ms` | **`3.091 GB/s`** | blocking | `459.8 MiB` |
| **Pinned Async H2D** (`1` Qwen3-8B BF16 layer) | `368 MiB` | `124.79 ms` DMA (`124.80 ms` wall) | **`3.092 GB/s`** | **`0.008 ms`** | `459.8 MiB` |

- **Double-Buffered Overlap (`8 × 256 MiB = 2.00 GiB` H2D + batched BF16 `[128, 4096]×[4096, 12288]` compute):** **[Measured]**
  - Compute-only (`8×`): **`12.96 ms`** (`1.62 ms/layer`)
  - Overlapped H2D + Compute: **`696.03 ms`** (`3.085 GB/s` effective; **100% of GPU compute overlapped with PCIe DMA**)
  - Peak VRAM: **`807.8 MiB`**
- **Implication for AR Backbone:** Streaming `36` BF16 layers (`36 × 124.79 ms`) over PCIe every frame imposes an insurmountable **`4.49 s/frame`** H2D floor **[Calculated from Measured]**, proving DRAMA3-style per-frame layer streaming is unviable for the dense 8B AR backbone.

---

## 3. CPU/GPU Hybrid Execution Feasibility Results **[Measured + Theoretical]**

### 3.1 GPU vs. CPU 1-Layer AR Decode (`batch=1`, `192.94M` weights/layer)
- **RTX 3050 GPU (`cublasGemmEx` `batch=1`, BF16/FP16):** **`2.125 ms` (BF16)** / **`2.108 ms` (FP16)** per layer **[Measured]** (`16` GPU layers ≈ **`~34 ms/frame`** **[Estimated]**).
- **Intel i5-11320H CPU (`50.3M` `[4096×12288]` matvec, scaled `3.833×` to 1 full layer):** **[Measured]**

| Affinity | Threads | FP32 (`50.3M` / `1L`) | BF16-emu (`50.3M` / `1L`) | Scalar INT8 (`50.3M` / `1L`) |
| :--- | :---: | :---: | :---: | :---: |
| `{0,1,2,3}` | `1` | `13.47 ms` / `51.6 ms` | `45.64 ms` / `175.0 ms` | `45.62 ms` / `174.9 ms` |
| `{0,1,2,3}` | `2` | `7.42 ms` / `28.4 ms` | `23.57 ms` / `90.3 ms` | `23.05 ms` / `88.4 ms` |
| `{0,1,2,3}` | `4` | `7.38 ms` / `28.3 ms` | `16.26 ms` / `62.3 ms` | `12.96 ms` / `49.7 ms` |
| `{0..7}` | `4` | `6.39 ms` / `24.5 ms` | `11.84 ms` / `45.4 ms` | `11.95 ms` / `45.8 ms` |
| **`{0..7}`** | **`8`** | **`5.06 ms` / `19.4 ms`** | `6.36 ms` / `24.4 ms` | `6.83 ms` / `26.2 ms` |

- **Key Measured Findings:**
  1. **`threads=8` (`{0..7}`) beat `threads=4` (`{0,1,2,3}`) by `31%` on `batch=1` DRAM-bound GEMV** (`19.4 ms` vs `28.3 ms` FP32), because 8 SMT hardware threads hide DRAM latency better than 4 threads.
  2. **Measured Practical DRAM Bandwidth:** `771.8 MB / 19.4 ms` = **`~39.8 GB/s` sustained** **[Measured]**.
  3. **No `avx512_bf16` Penalty:** Unaccelerated BF16->FP32 conversion (`62.3 ms` @ 4T) is `2.2×` slower than native FP32 (`28.3 ms` @ 4T).
  4. **Projected `llama.cpp` `Q4_K_M` CPU Cost (`20` CPU layers @ `~140 MB/layer = 2.80 GB`):** At the measured `39.8 GB/s` DRAM ceiling, `20` CPU `Q4_K_M` layers have a **theoretical memory-bandwidth floor of `~70.4 ms/frame`** **[Theoretical from Measured]** (plus SIMD compute overhead, typically `~90–140 ms/frame`).
  5. **CPU `lm_heads` (`INT8` scalar, 4T):** `text_155k = 149.17 ms`, `audio_32 = 31.62 ms`, `audio_12 = 11.74 ms` **[Measured]**. Note that **`text_155k` (`155,648 × 4096`) accounts for `82.5%` of all `lm_heads` weights**; with SIMD/INT8 @ `39.8 GB/s`, `text_155k` + `32` audio heads (`~772 MB`) has a **`~19.4 ms` DRAM floor** (`~38 ms` in F16).

---

## 4. Audio Tokenizer GPU Streaming Feasibility **[Measured]**

Tested `24` synthetic `Cat` Decoder BF16 layers (`d_model=1280`, `20` heads, `FF=5120`, `200 MiB/layer` = **`4.69 GiB` streamed**) using **`2 × 200 MiB` pinned double-buffering** + `cublasGemmEx` BF16 on RTX 3050:
- **`T = 125` frames (`10.0s` audio):** **`1,631.22 ms` (`1.63 s`, `3.086 GB/s`)** **[Measured]**
- **`T = 250` frames (`20.0s` audio):** **`1,634.60 ms` (`1.63 s`, `3.079 GB/s`)** **[Measured]**
- **Peak VRAM:** **`555.8 MiB`** (`3,341.8 MiB` still free!) **[Measured]**
- **Assessment:** `MOSS-Audio-Tokenizer-v2` Decoder (`Cat` sequential Causal Transformer blocks) **can** be streamed layer-by-layer on GPU with pinned double-buffering! Intermediate activation `[1, 250, 1280]` (`0.61 MiB`) and attention map `[20, 250, 250]` (`2.38 MiB`) are tiny, `100%` of GPU BF16 compute hides behind PCIe DMA (`1.631 s` vs `1.635 s` from 10s to 20s!), and scaling to full `~7.0 GiB` Decoder BF16 weights yields **`~2.45 s` one-time decode** **[Estimated from Measured]** under **`< 650 MiB` VRAM**—completely eliminating CPU FP32 OOM/swap!

---

## 5. Runtime Alternatives Comparison

| Criterion | Official PyTorch (`moss_tts_delay`) | Official `llama.cpp` Bridge | Hybrid Custom (`llama.cpp` AR + Pinned GPU Decoder) |
| :--- | :--- | :--- | :--- |
| **AR Speed on 4 GiB RTX 3050** | Unviable (`>4.5 s/frame` PCIe floor) | Fast (`~100–170 ms/frame` est., zero per-frame PCIe) | Same fast `llama.cpp` AR + quantized `lm_heads` |
| **Phase B Audio Decode** | OOM / swaps on `16 GiB` CPU RAM (`avx512_bf16` absent) | `14 GB` FP32 ONNX swaps on `16 GiB` RAM | **`~2.45 s` @ `~556–650 MiB` VRAM** (pinned GPU streaming) |
| **Quantization Flexibility** | Limited (`bnb` NF4 still > VRAM) | `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `q8_0` KV | Full GGUF AR + BF16/INT8 Decoder |
| **Implementation Complexity** | Low (unusable on 4 GiB) | Medium (`backbone_bridge.c` + v1.5 GGUF conversion) | High (custom split `Cat` decoder layer streamer) |

---

## 6. Optimization Opportunity Ranking (Evidence-Backed)

1. **Rank 1 — Two-Phase Hybrid Runtime (`llama.cpp` `Q4_K_M` AR + Pinned GPU-Streamed `Cat` Decoder):** Solves both the `4.49 s/frame` AR PCIe bottleneck and the `16 GiB` RAM Phase B Audio Tokenizer swap bottleneck.
2. **Rank 2 — `n_gpu_layers=16` Offload (`~3.05 GiB` VRAM):** Eliminates PCIe transfer for `44%` of AR layers while keeping `~842 MiB` headroom for Desktop UI.
3. **Rank 3 — Quantize `text lm_head` (`155,648 × 4096`) to `INT8`/`Q4`:** Cuts `82.5%` of CPU head bandwidth (`~38 ms -> ~10–19 ms` DRAM floor) without touching audio codebooks.
4. **Rank 4 — `threads=8` (`{0..7}`) for CPU GEMV:** Measured `31%` faster than `threads=4` (`{0,1,2,3}`) on `batch=1` DRAM-bound matvecs.
5. **Rank 5 — `kv_cache_type_k: q8_0`:** Modest (`~64 MiB`) VRAM savings, zero downside to test.
6. **Rejected — AR Backbone Layer Streaming:** Measured `124.79 ms/layer` PCIe DMA = `4.49 s/frame` floor.
7. **Caution — RVQ `n_vq` Reduction:** Not supported in `moss_tts_delay` and directly degrades audio representation.

---

## 7. Recommended First Implementation Experiment & Verdict

- **Recommended First Experiment (after freeing disk space):**
  1. Restore/repair or isolate Python environment (note: host Python 3.13 symlink in PyShare is currently broken by Debian/Kali upgrade to Python 3.14; keep PyShare untouched and use a clean isolated venv).
  2. Free `>= 25 GiB` disk (`>= 52 GiB` total free) for `MOSS-TTS-v1.5` GGUF conversion (or validate `OpenMOSS-Team/MOSS-TTS-GGUF` v1.0 first).
  3. Benchmark `llama.cpp` `Q4_K_M` Phase A (`n_gpu_layers=16`, `threads=4` vs `8`) + **split `Cat` Decoder pinned GPU layer streaming** (`2 × 200 MiB` double-buffer) against `pswpout == 0` and DRAMA3 Arabic parity.

### Final Verdict: **CONDITIONAL GO**

Hardware measurements confirm that **MOSS-TTS v1.5 Delay 8B** CAN run efficiently on this RTX 3050 (`3.81 GiB` VRAM) + i5-11320H (`16 GiB` RAM) machine **only** using the **Hybrid (`llama.cpp` `Q4_K_M` AR + Pinned GPU-Streamed `Cat` Decoder)** architecture and **only** after freeing `>= 25 GiB` additional disk space (`>= 52 GiB` free) for v1.5 assets.
