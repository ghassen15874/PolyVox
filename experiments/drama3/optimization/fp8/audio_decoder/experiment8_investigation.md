# Experiment 8 — AudioDecoder, Memory Pressure, and Codec Loading Investigation

## 1. Executive Summary & Final Decision

- **Target Pipeline:** Accepted **Experiment 6 Candidate C** ([exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py), `VramCachedAsyncDrama3Engine` with `adaptive_lfu cap=160`, all `40` dense backbone layers in VRAM, CPU `AudioDecoder`, `os.preadv` with `io_workers=2`, `prefetch_k=0`, `fadvise=none`, per-slot CUDA events + CPU `pos_int`).
- **Profiling Script & Data:** Read-only profiler [exp8_profile_cpu_mem_dac.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder/exp8_profile_cpu_mem_dac.py) and raw measurements [exp8_measurements.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder/exp8_measurements.json).
- **Parity & Integrity Verified:** Both live runs preserved exact parity (**`990/990`** on `long90`, **`319/319`** on `"Hello world!"`). Original [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS), `src/inference.py`, `vram_expert_cache_engine.py`, and `exp6_sync_free_engines.py` verified unchanged before and after.

### Final Decision: **PROMISING**

Three concrete, high-impact findings emerged from the measured data:
1. **`codec.pth` Cold Load (`3.82–4.85 s`):** `torch.load("codec.pth", mmap=True)` is NOT the bottleneck (**`0.030–0.036 s`**!). Instead, **`2.87–3.01 s` (`62–75%`)** is wasted constructing disposable CPU FP32 parameters in `DAC(...)` immediately overwritten by `load_state_dict(..., assign=True)`, and another **`0.63–1.49 s`** copies **`1,615 MiB`** to GPU—including **`551.16 MiB`** of completely unused `encoder` weights (notably a single `256 MiB` `[16384, 16384]` boolean `causal_mask`). Using `torch.device("meta")` + skipping unused `encoder` targets **`~3.2–3.8 s` E2E savings (`~80%` of DAC time)** with zero numerical risk.
2. **CPU `AudioDecoder` (`103–120 ms/frame`, `100%` unoverlapped):** Diagnosed conclusively as **DDR4 memory-bandwidth bound**, streaming **`1,964.27 MiB` (`1.92 GiB`)** of `BF16` GEMV weights per frame across `13` transformer layers + `9` heads against a calibrated `25.87 GB/s` DDR4 `copy_` ceiling (`aten::mm = 67.33 ms`, `30.6 GB/s` effective). Threading tweaks alone cannot bypass DDR4 bandwidth; meaningful gains require reducing `BF16` byte volume (`INT8` quantization if quality permits) or overlapping execution.
3. **Prefill-to-Decode Memory Pressure (`smaps_rollup` + `50 ms` timeline):** `AudioDecoder` (`2,332.27 MiB`) is NOT loaded during `prefill_backbone` (`anon = 1,281.9 MiB`); it loads lazily right after, during `prefill_tower`, jumping `Anonymous` RAM by **`+2,285 MiB`** (`1,281.9 -> 3,566.9 MiB`) and instantly evicting **`-2,351 MiB` of Linux Page Cache (`9,913 -> 7,562 MiB`)**, causing `f00` to suffer `564.3 MiB` NVMe reads (`994.5 ms`) and triggering `kswapd0` scans (`118.3%` peak 1-core CPU in prefill; `10.37M` pages scanned during decode; `1.68 GiB` swap-out spikes when starting `MemAvailable` is tighter as in Exp 5 Pass 1B).

---

## 2. Profiling Methodology

All measurements were collected inside a clean Python process in three isolated stages:
1. **Parts B & D (First, on clean process heap, `long90`):** Ran `CandidateCEngine` on the `90`-frame trace (`seed=42`, `temp=0.85`, `top_p=0.9`) while a `50 ms` background sampler polled `/proc/meminfo`, `/proc/vmstat`, `/proc/stat`, `/proc/<kswapd0_pid>/stat`, `/proc/<pid>/status`, and `/proc/diskstats`, synchronized with exact `/proc/self/smaps_rollup` phase checkpoints (`init` through `decode_f89`).
2. **Part A (`"Hello world!"` `29` frames + isolated CPU rooflines):** Calibrated CPU `64 MiB` `copy_` DDR4 bandwidth and `BF16`/`FP32` `F.linear` shapes (`torch.get_num_threads() = 4`, unchanged), inventoried `ram_dense` weights, profiled live `AudioDecoder` sub-stages (`28` clean frames + Frame 14 `ProfilerActivity.CPU`), and verified `319/319` exact parity.
3. **Part C (`codec.pth`):** Inspected `models/drama-3/codec.pth` tensor inventory via `mmap=True`, then timed every phase of `load_drama3_codec()` + `codec.from_indices()` on real `[1, 10, 29]` tokens across cold-ish (`pass1`) and warm (`pass2`) runs.

---

## 3. Part A — CPU AudioDecoder Bottleneck Breakdown

### 3.1 CPU Platform & Roofline Calibration

- **CPU:** Intel Core i5-11320H (`4C/8T`, Tiger Lake: `avx512f`, `avx512bw`, `avx512_vnni`, `fma`, `avx2`; **no `avx512_bf16`**).
- **PyTorch Runtime (unmodified):** `torch 2.6.0+cu124` (oneMKL `2024.2`, oneDNN `v3.5.3`, OpenMP `4.5`), `torch.get_num_threads() = 4`, `interop = 4`.
- **DDR4 Bandwidth Calibration:** `64 MiB` `copy_` = `5.19 ms` (**`25.87 GB/s`**). Isolated `F.linear` GEMVs at `4` threads achieve `16.4–34.0 GB/s` in `BF16` (`w1/w3 24 MiB`: `1.53 ms` = `16.4 GB/s`; `w2 24 MiB`: `1.46 ms` = `17.2 GB/s`; `wqkv 16 MiB`: `0.79 ms` = `21.2 GB/s`; `eh_proj 16 MiB`: `0.49 ms` = `34.0 GB/s`) and `21.2–39.7 GB/s` in `FP32`.

### 3.2 `AudioDecoder` Memory Inventory (`2,332.27 MiB` `ram_dense`)

| Component | Tensors | Total (`MiB`) | Touched Every `decode_frame`? |
| --- | ---: | ---: | --- |
| `audio_decoder_mtp_shared.layers.0..3` dense linears/norms (`4` layers × `140.02 MiB`) | `52` | `560.08` | **Yes (full dense GEMV scan)** |
| `audio_decoder_mtp.layers.0..8` dense linears/norms (`9` layers × `140.02 MiB`) | `117` | `1,260.18` | **Yes (full dense GEMV scan)** |
| `audio_decoder_mtp.heads.0..8` (`9 × [4096, 2048]` BF16) | `9` | `144.00` | **Yes (full dense GEMV scan)** |
| `audio_decoder_mtp_shared.*.semantic_embedding` (`4 × [4096, 2048]`) | `4` | `64.00` | Indexed (1 row/layer) |
| `audio_decoder_mtp.*.codebook_embedding` (`9 × [4096, 2048]`) | `9` | `144.00` | Indexed (1 row/layer) |
| `audio_decoder.codebook_embeddings.weight` (`[40960, 2048]`) | `1` | `160.00` | Indexed (`embedding_bag`) |
| **Total `ram_dense`** | **`192`** | **`2,332.27`** | **`1,964.27 MiB` streamed/frame** |

### 3.3 Live `AudioDecoder` Sub-Stage & CPU Kernel Breakdown (`"Hello world!"`, `28` clean frames)

- **Wall vs. Main Thread CPU:** `audiodecoder_wall_ms` mean = **`119.61 ms`** (`p50 = 122.27 ms`, `p95 = 194.68 ms`), `audiodecoder_main_thread_cpu_ms` mean = **`118.93 ms`** (`99.4%` — runs synchronously on the main CPU thread after GPU backbone finishes, with zero GPU overlap). *(Uninstrumented Candidate C baseline `AudioDecoder` wall was `103–108 ms/f`.)*
- **Stage Breakdown (Mean / p50):**
  - `lm_head` + RAS + GPU sync: `2.44 ms` / `2.16 ms` (`d2h_and_shared_input`: `0.32 ms` / `0.26 ms`)
  - **`4` Shared Enrichment Layers (`34.86 ms` / `32.16 ms`; per-layer `8.13, 8.87, 8.79, 8.71 ms`):**
    - `emb + enorm + hnorm + eh_proj`: `4.16 ms` (`3.67 ms` p50)
    - `wqkv + qk_norm + RoPE`: `9.98 ms` (`9.28 ms` p50)
    - `KV cat + SDPA + wo`: `5.21 ms` (`4.53 ms` p50)
    - **`FFN (w1, w3, SiLU, w2) + final_norm`:** **`15.29 ms`** (`14.72 ms` p50)
  - **`9` MTP Codebook Layers (`69.99 ms` / `73.81 ms`; per-layer `8.44, 8.55, 7.54, 7.53, 7.50, 7.26, 7.69, 7.27, 7.39 ms`):**
    - `emb + enorm + hnorm + eh_proj`: `8.80 ms` (`8.84 ms` p50)
    - `wqkv + qk_norm + RoPE`: `19.99 ms` (`20.88 ms` p50)
    - `KV cat + SDPA + wo`: `9.36 ms` (`9.88 ms` p50)
    - **`FFN (w1, w3, SiLU, w2) + final_norm`:** **`31.45 ms`** (`33.08 ms` p50)
  - **`9` MTP Heads + Top-K/P Sampling:** **`11.82 ms`** (`12.29 ms` p50)
  - `stack_to_gpu`: `0.15 ms`
- **Frame 14 `ProfilerActivity.CPU` Audit (`17.97 MiB` temp CPU alloc/frame):**
  - **`aten::mm` (`88` calls):** **`67.33 ms` self CPU** (`68.75 ms` inside `aten::linear`) — streaming `1,964.27 MiB` (`2.060 GB`) in `67.33 ms` = **`30.6 GB/s`**, right at this laptop's dual-channel DDR4 ceiling (`25.87 GB/s` copy, `34–39 GB/s` peak MKL GEMV).
  - **`aten::to` / `aten::_to_copy` / `aten::copy_` (`933` / `789` / `871` calls):** **`6.01 ms` (`+ 1.87 ms` `copy_`)** converting `BF16 -> FP32 -> BF16` inside `rms_norm_zero_centered`, RoPE, and `F.silu`.
  - **`aten::_scaled_dot_product_flash_attention_for_cpu` (`13` calls):** `1.81 ms`; **`aten::sort` + `aten::multinomial` (`11` calls):** `3.24 ms`; **`aten::cat` (`92` calls):** `0.87 ms`.
- **Root-Cause Conclusion:** `AudioDecoder` is **strictly DDR4 memory-bandwidth bound** (`1.92 GiB/frame` read at `~30.6 GB/s`), NOT starved for arithmetic or threads. Because `4` threads already saturate the memory controller, changing `num_threads` alone has low ceiling; meaningful reduction requires reducing bytes read from DDR4 (`< 1.92 GiB/frame`) or overlapping layers.

---

## 4. Parts B & D — Prefill Memory Pressure & Synchronized Timeline (`long90`)

Synchronized `smaps_rollup` checkpoints + `50 ms` `kswapd0` / `/proc/vmstat` telemetry across `long90` (`990/990` exact parity):

| Checkpoint / Phase | `t (s)` | `MemAvail` (`MiB`) | `Cached` (`MiB`) | Sys Swap (`MiB`) | Proc `RSS` (`MiB`) | Proc `Anon` (`MiB`) | Proc `Swap` (`MiB`) | `kswapd` Jiffies (`max%`) | `pgscan_kswapd` Δ | `pswpout` / `pswpin` Δ | NVMe Read (`MiB` Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `init_start` | `0.00` | `10,594.0` | `7,569.7` | `3,499.8` | `435.1` | `237.1` | `0.0` | `17,297` (`0%`) | `0` | `0 / 0` | `0` |
| `post_init` | `1.30` | `9,960.0` | `7,871.9` | `3,499.8` | `1,041.6` | `641.3` | `0.0` | `17,297` (`0%`) | `0` | `0 / 0` | `196.2` |
| **`post_prefill_backbone`** | `22.91` | `9,403.0` | **`9,913.1`** *(peak `10,014`)* | `3,529.8` | `1,746.1` | `1,281.9` | `0.0` | `+71` (**`118.3%`**) | **`+3,231,866`** | **`+5,959 / +596`** | **`+14,634.8`** |
| **`post_prefill_tower`** | `26.37` | **`7,365.0`** | **`7,562.5`** (`-2,351`) | `3,529.8` | **`3,794.9`** | **`3,323.8`** (`+2,042`) | `0.0` | `+19` (`39.1%`) | `+1,119,521` | `0 / +1` | `+2,028.3` |
| `post_first_frame` | `26.70` | `7,122.1` | `7,607.6` | `3,529.8` | `4,054.3` | `3,566.9` | `0.0` | `+0` (`0%`) | `+25,370` | `0 / 0` | `+144.3` |
| **`post_decode_f0`** (`dt=994.5ms`) | `27.74` | `7,121.9` | `7,676.5` | `3,529.8` | `4,054.6` | `3,567.0` | `0.0` | `+1` (`19.7%`) | `+126,854` | `0 / 0` | **`+564.3`** (`f00`) |
| **`post_decode_f1`** (`dt=876.5ms`) | `28.66` | `7,092.6` | `7,636.6` | `3,529.8` | `4,054.6` | `3,567.0` | `0.0` | `+0` (`0%`) | `+101,539` | `0 / +10` (`9` majflt) | `+357.3` (`f01`) |
| `post_decode_f2` (`dt=705.2ms`) | `29.40` | `7,103.9` | `7,668.5` | `3,529.8` | `4,061.5` | `3,572.7` | `0.0` | `+1` (`19.8%`) | `+76,171` | `0 / 0` (`4` majflt) | `+328.5` (`f02`) |
| `post_decode_f5` (`dt=698.3ms`) | `31.61` | `7,112.6` | `7,620.0` | `3,529.8` | `4,061.5` | `3,572.7` | `0.0` | `+3` | `+253,684` | `0 / +2` | `294.9` (`f05`) |
| `post_decode_f89` (steady mean `861.7ms`) | `104.60` | `7,069.9` | `7,617.3` | `3,529.7` | `4,067.8` | `3,579.0` | `0.0` | `+166` (`19.8%`) | `+9,784,465` | `+7 / +37` | `+38,159` (`f3..f89`) |

### Key Mechanism Discovered at Prefill → Decode Transition

1. **`AudioDecoder` (`ram_dense`, `2.33 GiB`) loads AFTER `prefill_backbone`, during `prefill_tower`!**
   - During `prefill_backbone` (`14.6 GiB` NVMe), `Cached` fills up to **`10.01 GiB`**, waking `kswapd0` (`118.3%` 1-core CPU, `3.23M` pages scanned, `23.3 MiB` background anon swapped out).
   - Immediately afterward, `prefill_tower` maps `2,042 MiB` of anonymous RAM (`+243 MiB` more at `first_decode_frame` = `2,285 MiB` total for `AudioDecoder`), which **instantly squeezes Linux Page Cache down by `-2,351 MiB` (`9,913 -> 7,562 MiB`)** right before Decode `f00` begins!
2. **Latency Correlation:** That `-2.35 GiB` page-cache eviction explains why `f00` spiked to **`994.5 ms` (`564.3 MiB` cold NVMe reads)** vs `f02–f05` (`692.6–705.2 ms`, `294.9–328.5 MiB` NVMe), and why `kswapd0` stayed active scanning **`10.37M` pages** across Decode.
3. **Why Exp 5 `Pass 1B` Triggered `1.68 GiB` Swap-Out & `4.03 s` / `3.22 s` Stalls:** When `MemAvailable` starts lower (`8.40 GiB` in Exp 5 Pass 1B vs `10.59 GiB` clean-heap here) or stale anonymous heap exists from prior runs, `vm.swappiness=60` evicts `AudioDecoder`'s anonymous RAM (`rss` dropped to `3,418 MiB`), causing severe major page-fault stalls (`pgmajfault=18,678`, `pswpin=28,011`) on `f00–f01`.

---

## 5. Part C — `codec.pth` Loading Breakdown (`1,784 MiB` on Disk)

### 5.1 What Is Inside `codec.pth`?

| Component | Tensors | Checkpoint Size (`MiB`) | Largest / Notable Entries | Used in TTS Vocoding (`from_indices`)? |
| --- | ---: | ---: | --- | --- |
| **`encoder`** | `158` | **`551.16`** | `encoder.block.4.block.5.causal_mask` = **`256.0 MiB` (`[16384, 16384] bool`)**, conv `32 MiB` | **NO (100% unused!)** |
| **`quantizer`** | `264` | **`1,026.63`** | `pwconv1/2` (`16 MiB` each), RVQ codebooks, `pre/post` causal masks (`32 MiB bool`) | Partial (`decode`/RVQ + `post_module` + upsample; `pre_module`/downsample unused!) |
| **`decoder`** | `119` | **`206.39`** | `decoder.model.1.block.1` (`72 MiB`), `decoder.model.0` (`42 MiB`) | **Yes (core vocoder)** |
| **Total `codec.pth`** | **`541`** | **`1,784.19`** | `1,493.2 MiB FP32` + `3.0 MiB BF16` + `288.0 MiB bool` | Loaded **fresh on every synthesis script run** |

### 5.2 Step-by-Step Timing of `load_drama3_codec()` (`src/dac_codec.py`)

| Sub-Step | `pass1_current_cache` (`s`) | `pass2_warm_cache` (`s`) | Share of Load | Root Cause |
| --- | ---: | ---: | ---: | --- |
| 1. `_load_sglang_dac_modules()` | `0.014` | `0.000` | `< 0.3%` | One-time Python module shim/import |
| 2. **`DAC(...)` FP32 instantiation** | **`3.011`** | **`2.869`** | **`62.1%–75.0%`** | Allocates & initializes disposable random FP32 weights + huge causal masks on CPU (`+120–271 MiB` RSS) before overwrite! |
| 3. **`torch.load(codec.pth, mmap=True)`** | **`0.030`** | **`0.036`** | **`0.6%–0.9%`** | Lazy `mmap` header parse only—virtually instant! |
| 4. `load_state_dict(..., assign=True)` | `0.009` | `0.017` | `0.2%–0.4%` | Pointer swap (`-72 MiB` RSS freed from discarded init tensors) |
| 5. `eval()` + `fold_weight_norm()` | `0.298` | `0.270` | `6.1%–7.1%` | Folds `weight_g`/`weight_v` across Conv1d/ConvTranspose1d |
| 6. **`codec.to("cuda:0")`** | **`1.486`** (`1,498 MiB` NVMe) | **`0.632`** (`224 MiB` NVMe) | **`16.5%–30.7%`** | Triggers fault-in of `mmap` disk pages & H2D copies **`1,615–1,617 MiB`** to GPU (incl. unused `551 MiB` `encoder`) |
| **Total `load_drama3_codec()`** | **`4.848`** | **`3.823`** | `100%` | Peak DAC VRAM = **`1,766–1,769 MiB`** (`< 3.70 GiB` after AR cleanup) |
| `codec.from_indices()` (vocode) | `0.383` *(first compile/cuDNN)* | `0.091` | — | Actual neural vocoding is **`91–383 ms`** |

*(Note: Currently `load_drama3_codec()` is called once per request in standalone benchmark scripts after `engine.close()` frees AR VRAM, so `3.82–4.85 s` repeats on every CLI synthesis invocation; in a persistent server with AR weights loaded, `3,512 MiB` AR VRAM + `1,617 MiB` full DAC VRAM exceeds 4GB unless AR cache/DAC weights are stripped or streamed.)*

---

## 6. Measurement Limitations

1. **System Page-Cache State Variance:** `Part B/D` (`init_start MemAvailable = 10.59 GiB`) did not reproduce Exp 5 Pass 1B's extreme `1.68 GiB` swap-out (`avail` was `2.2 GiB` higher than Exp 5 Pass 1B's `8.40 GiB`), though it cleanly exposed `kswapd0` (`118.3%` CPU), the `-2.35 GiB` `prefill_tower` page-cache squeeze, and continuous `10.37M`-page decode scanning.
2. **CPU Profiler Overhead:** Adding per-sub-stage Python timers + Frame 14 `ProfilerActivity.CPU` raised instrumented `AD_wall` to `119.61 ms` vs `103–108 ms` uninstrumented `Candidate C`.
3. **MKL OpenMP Spin Accounting:** `time.thread_time_ns()` (`118.93 ms`) on the main thread includes OpenMP barrier spin/coordination during `aten::mm`, so main-thread CPU time equals wall time even when 4 workers collaborate.

---

## 7. Ranked Optimization Opportunities & Recommendation for Experiment 9

| Rank | Opportunity | Target Bottleneck | Expected Mechanism & Impact Hypothesis | Parity / Quality Risk | Complexity |
| --- | --- | --- | --- | --- | --- |
| **1** | **Meta-Device `DAC` Instantiation + Prune Unused `encoder` (`dac_codec.py`)** | `codec.pth` Load (`3.82–4.85 s`) | Build `DAC()` under `with torch.device("meta"):` (eliminates `2.87–3.01 s` dummy FP32 init) and avoid `.to("cuda:0")` for unused `551 MiB` `encoder` / masks (`-0.25` to `-0.55 s` H2D/NVMe, **`-551 MiB` VRAM**). Expected **`-3.1 to -3.6 s` E2E (`~80%` faster DAC load)**! | **Zero** (bit-identical `decoder` + `quantizer` weights & `from_indices` audio!) | Low (requires careful `assign=True` handling of non-persistent `buffers` / `fold_weight_norm`) |
| **2** | **CPU `AudioDecoder` Weight-Only Quantization (`INT8` dynamic/static) or Hybrid Execution** | `AudioDecoder` DDR4 Wall (`103–108 ms/f` = `14–16%` of decode) & `2.33 GiB` RAM | Cutting `1,964 MiB` `BF16` GEMVs → `982 MiB INT8` (`2×` less DDR4 traffic) targets **`~-35 to -50 ms/frame`** AND frees **`~1.0 GiB` RAM** back to Linux Page Cache (further reducing cold NVMe reads + eliminating `kswapd` swap-out risk!). | **Medium** (changes `AudioDecoder` numerical precision; requires perceptual audio + token quality check!) | Medium |
| **3** | **Prefill Cache Protection (`mlock` only dense `ram_dense` / Lazy-Evict Prefill Experts or Avoid Re-reading `AudioDecoder`)** | `prefill_tower` `-2.35 GiB` page-cache squeeze & Exp 5 `1.68 GiB` swap-out risk | Keeping `AudioDecoder` weights out of swap *or* retaining hot prefill experts while `MemAvailable` tightens stabilizes `f00–f01` (`-250 MiB` cold read spike) and prevents multi-second swap-in stalls under lower `MemAvailable`. | **Zero** | Low–Medium |
| **4** | **Eliminate `AudioDecoder` `BF16 <-> FP32` Conversion & Cat Overhead (`rms_norm`, `RoPE`)** | `6–8 ms/frame` CPU overhead | Minor (`~3–6 ms/f`) compared to `67.3 ms` `aten::mm` DDR4 limit. | **Zero / Low** | Low |

### Recommendation for Experiment 9

Proceed with **Rank #1 (`Meta-Device Modded-DAC Init + Unused Encoder Pruning`)** as a fast, zero-risk E2E win (`-3.1 to -3.6 s` per synthesis call, zero parity risk, freeing `551 MiB` DAC VRAM), **OR** investigate **Rank #2 (`AudioDecoder` INT8 weight-only quantization / RAM reduction)** if the primary priority is steady-state **ms/frame decode throughput** (`-35 to -50 ms/f` decode + `+1.0 GiB` OS page cache headroom).

**Experiment 8 Complete.** No optimizations were implemented and all reference code/checksums remain intact. Stopping cleanly here as instructed.
