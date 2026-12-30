# Experiment 1 Report: `tier_hybrid` (Three-Tier Pinning + Hybrid CPU/GPU Execution)

**Experimental Code:** [`tier_hybrid_engine.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/caching/tier_hybrid_engine.py)  
**Parity Reference (untouched `src/inference.py`):** [`parity_ref_greedy15.pt`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/caching/parity_ref_greedy15.pt)  
**Baseline Checksums:** Verified untouched (`sha256sum -c` on [`SHA256SUMS`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS))

---

## 1. Architecture & Incremental Variable Ablation

Prompt: `"Hello world!"` (`24` prompt rows). Steps `1A–1C2` ran deterministic greedy decoding (`temperature=0.0, top_k=1, seed=42`, `15` frames) against `parity_ref_greedy15.pt`; Step `1D` ran full end-to-end generation (`temperature=0.85, top_k=0, top_p=0.9, seed=42`) with Modded-DAC 44.1 kHz vocoding matching Baseline Config B.

| Run / Config | Variable Changed vs Prior Step | Mean Frame (s) | Prefill (s) | Decode H2D / Frame | Decode NVMe / Frame | Peak VRAM (MiB) | Min RAM Avail (MiB) | Peak Swap (MiB) | Parity Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline Config B** (`ram_cache=0`) | Untouched `src/inference.py` (`29` frames + DAC) | `3.914` | `23.14` | `5,718.4 MiB`* | ~`650 MiB`* | `325.3` AR / `1,766.3` Tot | `12,160` | `4,426` | Reference |
| **Baseline Config A** (`ram_cache=3200`) | Untouched `src/inference.py` (`120` frames + DAC) | `3.674` | `29.83` | `5,718.4 MiB`* | ~`929 MiB`* | `329.7` AR / `2,213.3` Tot | `10,063` | `4,286` | Reference |
| **Step 1A** (`step1a_vram_pin_only`) | `+vram_dense_mb=2500`, `+ram_dense_pin=1` (no dense LRU eviction) | `2.622` | `29.27` | `3,362.4 MiB` | `386.9 MiB` | `2,906.8` | `10,654` | `6,872` | **`0.0` hidden max diff; `165/165` (`100%`) tokens** |
| **Step 1B** (`step1b_cpu_tower`) | `+cpu_tower=1` (AudioDecoder `2.18 GiB` on CPU) | `1.544` | `41.06` | `1,190.2 MiB` | `374.9 MiB` | `2,795.0` | `10,347` | `6,796` | `step0=0.0` diff; Frame 0 `10/11` match; `col0 10/15` |
| **Step 1B2** (`step1b2_cpu_dense_overflow`) | `+cpu_dense_overflow=1` (`~230 MiB` overflow backbone on CPU) | `2.545` (11.13s outlier; `1.47s` median) | `22.97` | `982.2 MiB` | `416.0 MiB` | `2,795.0` | `9,071` | `5,833` | `step0=0.0` diff; `col0 11/15`; min cos `0.936` |
| **Step 1C-1** (`step1c_fp8_expert_cache`) | `+expert_cache_mb=4500` (`fp8_gpu`, `lfu`) | `6.885` (**swap thrashing!**) | `84.51` | `982.2 MiB` | `533.9 MiB` | `2,795.0` | **`3,458`** | **`12,391`** | Same as `1B2` (`57.6%` expert hit rate, negated by swap) |
| **Step 1B3** (`step1b3_vram2740_cpu_tower`) | From `1B`: `vram_dense_mb=2740` (all 40 backbone dense in VRAM) | **`1.560`** (`1.12–1.17s` steady) | `26.97` | **`960.2 MiB`** | `460.8 MiB` | `2,987.8` | **`11,233`** | **`4,898`** | Same as `1B` |
| **Step 1C-2** (`step1c2_bf16_cpu_expert_cache1800`) | From `1B3`: `+expert_cache_mb=1800` (`bf16_cpu`, `lfu`) | `5.905` (**0% hits + D2H/swap!**) | `31.66` | `960.2 MiB` | `472.9 MiB` | `2,987.8` | `5,718` | `6,847` | `0 / 4,800` hits (`300` slots < `320` experts/frame!) |
| **Step 1D** (`step1d_e2e_vram2740_cputower`) | Winning `1B3` E2E (`27` frames, EOS `248046`) + **Modded-DAC** | **`1.416`** (`1.07–1.10s` steady) | **`23.11`** | **`960.2 MiB`** | **`286.0 MiB`** | **`2,988.1` AR / `2,988.1` Tot** | **`9,950`** | **`4,983`** | Valid WAV (`1.254 s`, `44.1 kHz`, RMS `0.1117`, peak `0.451`, 0 NaN/Inf) |

*\*Baseline H2D and NVMe/frame measured in Phase 3 (`phase3_baseline_profile.json`).*

---

## 2. Key Technical Findings & Problems Uncovered

1. **Speedup & PCIe Reduction:**
   - Pinning all 40 backbone non-expert layers (`2,729.9 MiB`) in VRAM + running AudioDecoder (`2,332.3 MiB`) in CPU RAM (`Step 1B3`/`1D`) cut decode PCIe H2D traffic by **`83.2%`** (`5,718.4 MiB` → **`960.2 MiB/frame`**, strictly the `320` MoE experts).
   - End-to-end `"Hello world!"` execution dropped from **`144.31 s` (`3.914 s/frame`)** in Baseline Config B to **`68.84 s` (`1.416 s/frame`)** — **`2.76×` faster per decode frame** (`2.10×` faster total including prefill and DAC vocoder), with steady-state frames reaching **`1.07–1.10 s/frame`**.

2. **Why Explicit Python Expert RAM Caching Failed on 15 GiB RAM (`Step 1C-1` & `Step 1C-2`):**
   - `Step 1C-1` (`4,500 MiB` FP8 cache) achieved a **`57.6%` expert cache hit rate**, cutting logical tensor reads by `58%`. However, `2.56 GiB` `ram_dense` + `4.50 GiB` `.clone()` anonymous heap + `15` `mmap`ed `.safetensors` files exceeded the `~10–13 GiB` free host memory, forcing Linux `kswapd` to swap anonymous tensors to disk (`12,391 MiB` swap, `38 s` frame stall!).
   - `Step 1C-2` (`1,800 MiB` `bf16_cpu` cache @ `6 MiB/expert = 300` slots) suffered **`0 / 4,800` hits** because 1 frame accesses **`320` > `300`** experts sequentially, evicting every entry before reuse while adding `1,920 MiB/frame` D2H copies.
   - **Critical takeaway:** With `safe_open` (`mmap`), Linux's OS `buff/cache` *already* caches hot MoE expert pages in spare RAM (`~9–11 GiB` free in `Step 1B3`/`1D`) as clean file-backed pages with **zero swap writes**. An explicit application-level expert cache MUST NOT double-buffer `mmap` inside anonymous heap on a `15 GiB` machine (Experiment 2 will test direct `os.pread()` + `POSIX_FADV_DONTNEED` or bounded pinned buffers!).

3. **Numerical Parity Observations:**
   - **Step 1A** (all compute on GPU) produced **`0.0` hidden-state max abs diff** and **`165 / 165` (`100%`) token/codebook parity**.
   - **Step 1B / 1B3** (`cpu_tower=1`) showed **`0.0` max abs diff** on `step0` hidden state and **`0.000000` single-layer `M=1` CPU vs GPU tower diff**, with **`10 / 11` columns identical on Frame 0** (`col 8` / codebook 7 flipped `185 -> 639` due to `bfloat16` GEMM reduction order ULP diff `cos=0.999956` across `seq_len=23` prefill). Subsequent frames stay coherent and terminate naturally at EOS `248046` (`27` frames vs Baseline `29` frames).

4. **Remaining Bottleneck Entering Experiment 2:**
   - With dense PCIe traffic completely eliminated (`0 B/frame`), **`100%` of remaining `960.2 MiB/frame` H2D and `~286–461 MiB/frame` NVMe I/O comes strictly from the `320` synchronous `safe_open.get_tensor()` + `.to(cuda)` MoE expert calls per frame**.
