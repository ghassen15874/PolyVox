# Experiment 2 Report: `direct_pread_async` (Direct `os.preadv()` + Bounded Pinned Staging + Async CUDA Streams)

**Experimental Engine:** [`direct_pread_async_engine.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py)  
**Built Directly On:** Winning Experiment 1 (`Step 1B3 / Step 1D`: `vram_dense_mb=2740`, CPU AudioDecoder)  
**Preserved References:** Original [`src/inference.py`](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`SHA256SUMS` all `OK`) and all Experiment 1 results in `experiments/optimization/caching/`

---

## 1. Architecture & Implementation Decisions

1. **Zero-Space Safetensors Offset Indexing (`DirectSafetensorsReader`):**
   - Reads the 8-byte header size and JSON tensor metadata from the 15 existing `.safetensors` files (`0` extra disk bytes) and keeps 15 read-only file descriptors (`os.O_RDONLY`).
   - Verified `bit_diff == 0` (`uint8` equality) against `safe_open.get_tensor()` across sample expert weights and F32 scales.
   - All `10,240` experts share the exact uniform byte layout (`gate/up/down` FP8 weights `3 × 1,048,576 B` + `3 × 256 B` F32 scales = `3,146,496 B ≈ 3.0007 MiB`).

2. **Contiguous Pinned Expert Staging (`ExpertPinnedSlot`) & Ping-Pong GPU Slots (`ExpertGpuSlot`):**
   - **Step 2A (`preadv_sync`):** Eliminates `safe_open` `mmap` page-fault stalls by reading each expert's 6 tensors via zero-copy `os.preadv()` into **1 reusable `3.00 MiB` CUDA pinned buffer**, transferring all 6 tensors in **1 contiguous H2D copy** (`decode_h2d_calls` reduced `6×` per expert: `28,815 → 4,815` calls over 15 frames).
   - **Step 2B (`preadv_async`):** Uses a `ThreadPoolExecutor` (`io_workers` tested at `4` vs `2`) over stateless POSIX `os.preadv()` to fetch a layer's `8` router-selected experts concurrently (`NVMe QD=2..4`), paired with `24` bounded pinned CPU buffers (**`72.02 MiB`** total pinned RAM), **`2` ping-pong GPU slots (`6.0 MiB` VRAM total)**, and dedicated `copy_stream` / `default_stream` synchronized via `torch.cuda.Event`.
   - **Prefill Safety:** Chunked sliding submission of `<=8` experts ensures prefill layers hitting `100+` experts never exhaust the bounded `24`-slot pinned pool.
   - **Step 2C (`prefetch_k > 0`):** Speculatively schedules `prefetch_k` reads for Layer `L+1` during Layer `L` using frame `t-1`'s router history, **always strictly discarding unverified reads** against the real Layer `L+1` router output before GPU copy.

---

## 2. Incremental Ablation Results (`"Hello world!"`, `24` prompt rows)

Steps `2A`–`2B-w2` ran deterministic greedy decoding (`temperature=0.0, top_k=1, seed=42`, `15` frames) matching `Step 1B3` and `parity_ref_greedy15.pt`; `Step 2D` ran full E2E generation (`temperature=0.85, top_k=0, top_p=0.9, seed=42`) with Modded-DAC matching `Baseline Config B` and `Exp 1 Step 1D`.

| Configuration | Variable Changed vs Prior | Mean Frame (s) | Steady Frame (s) | Prefill (s) | Total Time (s) | Decode H2D / Frame | Decode NVMe / Frame | Peak VRAM (MiB) | Peak RSS (MiB) | Min RAM Avail (MiB) | Peak Swap (MiB) | CPU % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Config B** (`0` cache, `29` f + DAC) | Untouched baseline | `3.914` | — | `23.14` | `144.31` | `5,718.4 MiB`* | ~`650 MiB`* | `325.3` / `1,766.3` | `12,737` | `12,160` | `4,426` | `19.6%` |
| **Baseline Config A** (`3200` cache, `120` f + DAC) | Untouched baseline | `3.674` | — | `29.83` | `480.41` | `5,718.4 MiB`* | ~`929 MiB`* | `329.7` / `2,213.3` | `13,118` | `10,063` | `4,286` | `19.8%` |
| **Exp 1 Step 1B3** (`vram2740, cpu_tower`, `15` f) | Exp 1 greedy ref | `1.560` | — | `26.97` | `51.50` | `960.2 MiB` | `460.8 MiB` | `2,987.8` | `10,870` | `11,233` | `4,898` | `19.7%` |
| **Exp 1 Step 1D** (`27` f + DAC E2E) | Exp 1 E2E winning ref | `1.416` | — | `23.11` | `68.84` | `960.2 MiB` | `286.0 MiB` | `2,988.1` | `13,391` | `9,950` | `4,983` | `19.6%` |
| **Step 2A** (`preadv_sync`, `15` f) | `safe_open` -> `os.preadv` + 1×3 MiB pinned | `1.315` | `1.277` | `22.97` | `42.96` | `960.2 MiB` (`4,815` calls) | `278.0 MiB` | `2,990.8` | **`3,872`** | `9,500` | **`3,359`** | `18.7%` |
| **Step 2B-w4** (`preadv_async, workers=4`, `15` f) | `+ ThreadPool(4)` + CUDA ping-pong streams | `0.837` | `0.826` | **`15.36`** | `28.19` | `960.2 MiB` (`4,815` calls) | `168.4 MiB` | `2,992.8` | `3,996` | `9,330` | **`3,352`** | `28.8%` |
| **Step 2C-k4** (`+ prefetch_k=4`, `15` f) | `+ k=4` speculative cross-layer prefetch | `0.838` | `0.828` | `15.37` | `28.21` | `960.2 MiB` | `163.2 MiB` | `2,992.8` | `3,989` | `9,325` | **`3,352`** | `30.4%` |
| **Step 2B-w2** (`preadv_async, workers=2`, `15` f) | `io_workers: 4 -> 2` | **`0.773`** | **`0.776`** | `15.64` | **`27.45`** | `960.2 MiB` | **`112.4 MiB`** | `2,992.8` | `3,989` | `9,304` | **`3,351`** | `27.7%` |
| **Step 2D** (`async_w2` E2E, `27` f + **DAC**) | **Winning `2B-w2` E2E + Modded-DAC** | **`0.859`** | **`0.857`** | **`15.61`** | **`45.17`** | `960.2 MiB` | `231.3 MiB` | **`2,993.1`** | **`3,989`** | **`9,304`** | **`3,351`** | `26.3%` |

*\*Baseline per-frame H2D & NVMe measured in `logs/phase3_baseline_profile.json`.*

---

## 3. Parity, Audio Validation, & Key Findings

1. **Bit-Exact Validation Against Experiment 1 & Baseline Parity:**
   - **Greedy (`2A`, `2B-w4`, `2C-k4`, `2B-w2`):** Every single Experiment 2 variant matched `Step 1B3` **bit-for-bit identically** (`hidden_step0_max_abs_diff = 0.0`, `hidden_all_max_abs_diff = 1.599609375`, `col0 10/15`, `all 38/165` vs `parity_ref_greedy15.pt`).
   - **End-to-End (`Step 2D` vs `Step 1D`):** Compared [`step2d_hello.frames.pt`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/step2d_hello.frames.pt) and [`step2d_hello.wav`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/step2d_hello.wav) directly against Experiment 1's `step1d_hello`:
     - Generated tokens `[27, 11]` (natural EOS `248046` at frame `27`): **`torch.equal == True`** (`100%` identical tokens).
     - Output 44.1 kHz WAV waveform (`1.254 s`, `RMS = 0.11165179`, `peak = 0.45127326`, zero NaN/Inf): **`np.array_equal == True` (`max_abs_diff == 0.0`)**!

2. **Why `Step 2B-w2` Won & Why `Step 2C (prefetch_k=4)` Did Not Improve Speed:**
   - **`os.preadv()` + 1×3 MiB Pinned Buffer (`Step 2A`):** Eliminated `mmap` page-fault stalls inside H2D transfers and reduced `decode_h2d_calls` by **6×**, cutting greedy mean frame latency by **`-15.7%`** (`1.560 s → 1.315 s`) and cutting process `VmRSS` by **`-64.4%`** (`10,870 → 3,872 MiB`) with zero swap growth.
   - **Async ThreadPool + CUDA `copy_stream`/`compute_stream` (`Step 2B`):** Overlapped NVMe `preadv` + PCIe H2D + FP8 GPU compute, slashing `expert_io_wait_per_frame_ms` by **`-91%`** (`984.7 ms → 88.4 ms` at `w=2`), dropping greedy `mean_frame_time_s` to **`0.773 s`** (fastest frame `0.679 s`) and prefill from `22.97 s → 15.64 s`.
   - **`io_workers=2` Beat `io_workers=4` (`0.773 s` vs `0.837 s`):** On our 4-core/8-thread i5-11320H, `2` I/O threads saturated NVMe concurrency cleanly without contending against AudioDecoder OpenMP/PyTorch CPU threads.
   - **Negative Result — `Step 2C (prefetch_k=4)` (`0.838 s` vs `0.837 s`):** `1,095 / 2,184` (`50.1%`) speculative prefetches matched the real router (`22.8%` hit rate across 4,800 expert calls), lowering `io_wait` by `14.5 ms/frame` (`142.5 → 128.0 ms`). However, **`1,089` wasted reads (`3,267.8 MiB`)** added ThreadPool/CPU contention (`+16.2 ms/frame` in enqueue/sync), yielding **no net wall speedup** because Linux's clean `buff/cache` already retained most `t-1` experts.

3. **Overall Speedup Summary (`Step 2D` E2E Including 5.99 s Modded-DAC):**
   - **Decode mean frame time:** **`0.859 s/frame`** (`0.857 s` steady-state, fastest frame `0.681 s`) — **`4.56×` faster than Baseline Config B (`3.914 s/f`)**, **`4.28×` faster than Baseline Config A (`3.674 s/f`)**, and **`1.65×` faster than Experiment 1 (`1.416 s/f`)**.
   - **Total E2E runtime (prefill + decode + DAC):** **`45.17 s`** — **`3.19×` faster than Baseline Config B (`144.31 s`)** and **`1.52×` faster than Experiment 1 (`68.84 s`)**!
   - **Memory health:** Peak VRAM `2,993.1 MiB` (`~900 MiB` free), Peak RSS `3,989 MiB`, Min Available RAM `9,304 MiB`, Swap completely unchanged (`3,351 MiB`).

4. **Remaining Bottleneck Entering Experiment 3:**
   - Look at `Step 2D`: `expert_compute_enqueue_per_frame_ms = 488.0 ms` (`56.8%` of `858.5 ms/frame`!) now dominates because GPU executes `dequantize_fp8_blockwise` (`960` PyTorch eager pad/cast/reshape kernels/frame) + serial per-expert `F.linear` + `torch.where` synchronizations (`GPU` + `PCIe H2D 380 ms`).
