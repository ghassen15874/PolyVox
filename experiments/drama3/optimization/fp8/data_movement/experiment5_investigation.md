# Experiment 5 — Residual Bottleneck Investigation Report

## 1. Hardware and Reference Configuration

- **Host CPU & Memory:** Intel Core i5-11320H @ 3.20 GHz (`4` cores / `8` hardware threads, boost up to `4.50 GHz`), `15,778 MiB` (`15.4 GiB`) DDR4 RAM, `16,166 MiB` NVMe swap (`vm.swappiness=60`, `vfs_cache_pressure=100`).
- **GPU & PCIe Interconnect:** NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM, Ampere `sm_86`). `nvidia-smi` confirmed **PCIe Gen3 x4** active throughout Prefill, Decode, and DAC (`1`–`4` down-clocks to Gen1 x4 only when idle).
- **Storage:** NVMe block device `nvme0n1` (`mq-deadline` = `[none]`, `read_ahead_kb = 128`).
- **Reference Pipeline (Unmodified):**
  - Engine: `VramCachedAsyncDrama3Engine` ([vram_expert_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py), `SHA256: 44e1e894ac5975338c685115f278633012445b2d5a4fa8d7d83555e2d7a059c4`) on top of [direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py).
  - Policy & Residency: `Step 3D-A + Step 4B adaptive_lfu cap=160` (`decay_every=20`, `480.1 MiB` contiguous expert cache pool), all `40` dense backbone layers VRAM-resident (`2,729.9 MiB`), `AudioDecoder` 13-layer tower in CPU RAM (`2,332.3 MiB`), `24`-slot pinned host staging pool (`72.0 MiB`), `io_workers=2`, `prefetch_k=0`, `fadvise=none`, eager FP8 blockwise dequantization (`eager_no_where`), deterministic `k_pos=0..7` reduction.
- **Integrity Verification:** Original baseline `SHA256SUMS` ([SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS)) and engine SHA256 hashes verified `OK` before and after the investigation.

---

## 2. Measurement Methodology

To avoid destroying asynchronous CPU/I/O/CUDA overlap with mid-frame synchronization, profiling was split into three read-only passes implemented in [exp5_profile_pipeline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/exp5_profile_pipeline.py), with all raw outputs saved to [exp5_measurements.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/exp5_measurements.json):

1. **Pass 1 (`unperturbed_hello` & `unperturbed_long90`):** Calls `super()._run_backbone_layer` untouched while instrumenting `executor.submit` queue delays, 6-slice `os.preadv` durations inside workers, `time.thread_time_ns()` CPU busy vs sleep time, `AudioDecoder` sub-stage wall times, Modded-DAC load vs vocode time, `/proc/diskstats`, `/proc/stat` per-core CPU/iowait, `/proc/vmstat`, `/proc/meminfo`, and background `nvidia-smi` polling (`0.25 s` interval). Verified **`319/319` (`29/29` frames)** and **`990/990` (`90/90` frames)** exact codebook parity.
2. **Pass 2 (`detailed_events_hello`):** Inserts non-blocking `torch.cuda.Event(enable_timing=True)` pairs around every GPU sub-stage on `default_stream` and `copy_stream` (queried *only* after end-of-frame `torch.cuda.synchronize()`) plus CPU wall timers on the exact synchronization sites (`positions[0].item()`, `top_idx[0].tolist()`, `fut0.result()`, `fut_n.result()`, `slot_copy_done[-1].synchronize()`), and reconstructs a complete Frame 14 cross-stream hardware timeline.
3. **Pass 3 (`isolated_microbenchmarks`):** Isolated RTX 3050 kernel, PCIe DMA (`100` iterations), and `torch_recurrent_gated_delta_rule` enqueue vs kernel benchmarks.

*(Reference unperturbed Step 4B-160 baselines without per-slice profiling locks remain: `"Hello world!"` E2E = `698.3–759.0 ms/frame`, `39.37–42.67 s` total; `90`-frame trace = `779.2 ms/frame` decode, `94.17 s` total.)*

---

## 3. Decode Critical-Path Timeline (Reconstructed Frame 14 & Steady Frame)

For each decode frame (`seq_len = 1`), execution strictly follows this critical path:

```text
[1] _embed_backbone (2.0-2.5 ms): CPU embed row read (preadv 4KiB) -> H2D -> codebook F.embedding_bag (GPU)
 |
[2] Backbone Layers L = 0 .. 39 (serialized layer-by-layer; Pass 1A wall = 773.4 ms, Pass 1B = 760.8 ms):
 |   (a) Dense Attention:
 |       - RMSNorm + QKV/in_proj GEMVs (default_stream)
 |       - [30 linear_attn layers]: int(positions[0].item()) > 0  <-- EXPLICIT CUDA SYNC (7.64 ms/f across 30L)
 |       - Conv1d + Gated DeltaNet 1-step recurrence / GQA SDPA + OutProj (GPU active avg 51.15 ms/f across 40L)
 |   (b) Post-Attn Norm + Router + Shared Expert (GPU active 11.57 ms/f across 40L)
 |       - eids = top_idx[0].tolist()                             <-- EXPLICIT CUDA SYNC (1.73 ms/f across 40L)
 |   (c) Cache Lookup + Miss Submission (CPU dict + ThreadPoolExecutor.submit, 3.36 ms/f across 40L)
 |       - Cache hits (~1.5/layer) -> queue dequant + SwiGLU GEMV on default_stream (overlaps worker preadv!)
 |       - Misses (~6.5/layer)     -> 2 workers run 6x os.preadv/miss concurrently (mean queue wait 4.9-5.1 ms)
 |   (d) Miss Pipeline Loop (m misses per layer):
 |       - fut0.result()                                          <-- CPU BLOCKS on worker 0 (121.9 ms/f)
 |       - copy_stream.wait(slot_compute_done[0]) -> 3 MiB H2D DMA (1.05 ms p50) -> record slot_copy_done[0]
 |       - for idx in 0..m-1:
 |           default_stream.wait_event(slot_copy_done[idx%2])     <-- GPU stalls if DMA incomplete
 |           dequant (0.23 ms) + SwiGLU (0.08 ms) + maybe_admit D2D (0.07 ms)  [overlaps NEXT H2D & fut_n!]
 |           if idx+1 < m: fut_n.result()                         <-- CPU BLOCKS on next miss (502.7 ms/f in Pass 2)
 |                         copy_stream H2D(idx+1)
 |       - slot_copy_done[(m-1)%2].synchronize()                  <-- CPU BLOCKS end of layer (76.0 ms/f)!
 |   (e) Deterministic k_pos=0..7 reduction + residual add (0.89 ms/f GPU)
 |
[3] Final Norm + lm_head + RAS Sampling (GPU, 1.16 ms/f) -> hidden/tokens .cpu() (0.25-1.18 ms/f)
 |
[4] AudioDecoder 13-Layer CPU Tower (100% SERIALIZED on CPU, GPU IDLE! 101.0-109.8 ms/f):
 |   - 2 shared enrichment layers (28.8-31.1 ms) -> 10 MTP layers (61.5-67.9 ms) -> 10 linear heads + sample (10.7 ms)
 |   - stack tokens .to(device) (0.12 ms)
 |
[5] End-of-frame cuda.synchronize() (1.36-1.87 ms/f)
```

### Frame 14 Cross-Stream Hardware Trace (Pass 2, Layers `0..2` Typical vs Layer `3` Cold NVMe Stall)

- **Typical non-stalled layers (`L00`–`L02`):**
  - `L00`: `attn_lin` GPU `[3.79, 5.56]` (`1.77 ms`) → **5.03 ms idle gap** waiting for `fut0.result()` → `h2d_0` `[10.59, 11.63]` (`1.03 ms`) → `miss_comp_0` `[11.64, 11.91]` (`0.28 ms`) → **2.31 ms `copy_stream` idle gap** (`11.63 -> 13.94 ms`) waiting on CPU `fut_n.result()`.
  - When page cache hits occur (`L00 h2d_2/3/4`, `L02 h2d_0/1/2`), `copy_stream` runs back-to-back H2D DMA (`[66.47, 67.55]`, `[67.55, 68.57]`, `[68.57, 69.61]`) completely overlapping `default_stream` compute (`[67.56, 68.02]`, `[68.57, 68.99]`).
- **Cold NVMe / reclaim-stalled layer (`L03`):**
  - `attn_ful` `[79.30, 80.02]` (`0.71 ms`) → **`185.4 ms` idle gap** before `h2d_0` `[265.46, 266.51]` → **`277.8 ms` idle gap** before `h2d_2` `[560.16, 561.59]` → total `L03` span `654.1 ms`. Across all of Frame 14 (`2,894.9 ms` GPU span), `default_stream` had `147.1 ms` instrumented active compute vs **`2,744.0 ms` in inter-span gaps**, and `copy_stream` had `272.1 ms` DMA vs **`2,611.9 ms` idle**.

---

## 4. Stage-by-Stage Timing Table (Wall Clock vs Overlapping Timers)

> [!IMPORTANT]
> Per Constraint 9, overlapping counters below **must NOT be summed**. Only the first column's serialized wall stages add up to frame time.

| Stage (Per Decode Frame Mean) | Serialized Critical-Path Wall (`ms/f`, Pass 1A / 1B) | CPU Active Work (`ms/f`) | CUDA GPU Active (`ms/f`, Pass 2) | Sync / Wait Blocked (`ms/f`) | Worker Cumulative (`ms/f`) | Overlap Behavior |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Backbone Total (`40` layers + embed)** | **`773.4` / `760.8`** (`88.3%`/`87.1%`) | ~`279` / ~`289` | **`174.6` GPU** + `305.4` DMA | — | — | Parent of sub-stages below |
| ↳ `_embed_backbone` (`4 KiB preadv` + bag) | `2.53` / `2.02` (incl. above) | ~`2.5` | included | `~0.1` | `0` | Serialized at frame start |
| ↳ Dense Attn (`30` DeltaNet + `10` GQA) | part of backbone | ~`25–30` enqueue | **`51.15`** (`24.45` DeltaNet core) | **`7.64`** (`positions[0].item()`) | `0` | `positions.item()` syncs 30x/f |
| ↳ Post-Norm + Router + Shared Expert | part of backbone | ~`8–10` enqueue | **`11.57`** (`6.29` + `5.28`) | **`1.73`** (`top_idx.tolist()`) | `0` | `top_idx.tolist()` syncs 40x/f |
| ↳ Cache Lookup + Worker Submit (`40L`) | `3.36` (Pass 2) | `3.36` | `0` | `0` | `0` | Serialized on main thread |
| ↳ Hit Experts (`~60/f`, VRAM cache) | overlapped (`20.6` CPU enq) | `20.60` enqueue | **`21.87`** (`14.71` dq + `7.16` gemv) | `0` | `0` | **Overlaps** worker `preadv`! |
| ↳ Background I/O Workers (`2x os.preadv`) | union: **`607.0` / `574.0`** | `266.7` / `255.1` CPU | `0` | `76%` kernel sleep | **`1,121.6` / `1,048.6`** | Runs across 2 threads; partially overlaps hits & GPU compute |
| ↳ Main Thread I/O Wait (`fut0` + `fut_n`) | **`495.4` / `467.3`** (Pass 1) | `0` (sleeping) | `0` | `624.6` (Pass 2) | — | Directly stalls critical path |
| ↳ Miss H2D DMA (`~260/f`, `copy_stream`) | overlapped except stalls | enqueued inline | **`305.38`** DMA (`1.175 ms/op`) | **`76.02`** (`slot_copy_done.sync`) | `0` | Overlaps `default_stream` except first/last miss |
| ↳ Miss Compute + `maybe_admit` (`~260/f`) | overlapped (`100.3` CPU enq) | `100.3` enqueue | **`89.16`** (`60.45` dq + `25.14` gemv + `3.57` D2D) | `wait_event` | `0` | Enqueued async; overlaps next `preadv` & DMA |
| ↳ `k_pos=0..7` Reduction + Residual | part of backbone | ~`1.5` | **`0.89`** | `0` | `0` | Serialized end of layer |
| **`decode_frame` (`lm_head` + CPU Tower)** | **`102.6` / `112.3`** (`11.7%`/`12.9%`) | **`~101` / `~111`** | **`~1.16`** (`lm_head`+RAS) | GPU idle | `0` | **100% Serialized after backbone** |
| ↳ Shared Enrichment (`2` CPU layers) | `28.79` / `31.14` | `28.8` / `31.1` | `0` | GPU idle | `0` | Single-frame CPU GEMV + KV cat |
| ↳ MTP Codebooks (`10` CPU layers) | `61.52` / `67.93` | `61.5` / `67.9` | `0` | GPU idle | `0` | 10 sequential CPU layers |
| ↳ MTP Heads + Sampling + `.to(device)` | `10.82` / `10.88` | `10.8` | `0` | GPU idle | `0` | CPU logits & top-k/top-p |
| **Loop End `cuda.synchronize()`** | `1.36` / `2.84` | `~0` | drains tail | `1.36–1.87` | `0` | Drains `copy_stream`/final op |
| **TOTAL DECODE FRAME** | **`876.1` / `873.6`** *(ref 4B: `698–779`)* | **`381.3` / `401.3`** | **`174.6` GPU** / **`305.4` DMA** | — | **`1,121.6` / `1,048.6`** | **Observer effect noted in Sec. 11** |

---

## 5. NVMe and Linux Page-Cache Analysis

Every miss calls `read_expert_into_slot()`, issuing **6 sequential `os.preadv()` syscalls**: `3 × 1,048,576 B` (`1.00 MiB` FP8 weights) and `3 × 256 B` (`scale_inv`).

- **Logical vs Physical NVMe Traffic (`Decode`):**
  - Pass 1A (`hello`, `Cached = 8.15 GiB`): `779.99 MiB/f` logical SSD requested (`7,538` misses / `29` frames = `259.9` misses/f) → **`441.96 MiB/f` actual physical NVMe read** (`4,273.1` reads/f, avg physical req **`105.91 KiB`**, `576.14 ms/f` NVMe busy time).
  - Pass 1B (`long90`, `Cached = 8.43 -> 9.36 GiB`): `776.59 MiB/f` logical → **`361.90 MiB/f` actual NVMe read** (`3,714.3` reads/f, avg physical req **`99.77 KiB`**, `551.20 ms/f` NVMe busy time). Notice that previously in clean `Step 4B-160` (`Cached = 9.50–9.53 GiB`), Decode NVMe reads were lower (`321.7–345.9 MiB/f`). **Every `~1.0 GiB` drop in available Linux Page Cache adds `~80–115 MiB/f` of extra NVMe traffic.**
- **Bimodal `os.preadv` Latency Distribution (`Pass 1A` / `Pass 1B`):**
  - **All Misses (`read_expert_into_slot`):**
    - `Pass 1A`: `mean = 4.315 ms`, **`p50 = 4.945 ms`**, `p95 = 8.308 ms`, `p99 = 9.203 ms`, `max = 57.042 ms`.
    - `Pass 1B`: `mean = 4.052 ms`, **`p50 = 2.707 ms`**, `p95 = 8.109 ms`, `p99 = 9.562 ms`, `max = 512.280 ms` (during swap spike).
  - **OS Page-Cache Hits (`< 0.5 ms`):** Only **`12.2%`** (`917/7,538`, mean `0.442 ms`) in `Pass 1A` and **`15.2%`** (`3,542/23,292`, mean `0.445 ms`) in `Pass 1B` — purely Linux page-cache `memcpy` of `3 MiB` into pinned memory!
  - **Cold NVMe Misses (`>= 0.5 ms`):** **`87.8%`** (mean `4.851 ms`, `p50 = 5.915 ms`) in `Pass 1A` and **`84.8%`** (mean `4.699 ms`, `p50 = 4.608 ms`) in `Pass 1B`.
  - **Slice Size Split:** The `3 × 1.00 MiB` weights consume `99.4%` (`4.291 ms` / `3.986 ms` mean) of `read_expert_into_slot`; the `3 × 256 B` scale reads take only **`0.009–0.011 ms`** (`p50 = 0.005–0.006 ms`), already pulled into RAM by filesystem `128 KiB` readahead.
- **I/O Worker Queue Wait (`worker_start - submit_ts`):**
  - `Pass 1A`: `mean = 5.085 ms`, `p50 = 1.779 ms`, `p95 = 17.136 ms`, `p99 = 23.686 ms`, `max = 28.089 ms`.
  - `Pass 1B`: `mean = 4.850 ms`, `p50 = 1.251 ms`, `p95 = 15.909 ms`, `p99 = 23.499 ms`, `max = 695.50 ms`.
  - **Root cause:** All `m` (`6–8`) layer misses burst into `2` workers simultaneously after waiting behind `slot_copy_done.synchronize()` on layer `L-1`, creating a `17–24 ms` p95–p99 queue tail while the main thread blocks waiting on `fut0.result()` and `fut_n.result()`.
- **Storage-vs-GPU Overlap:** Total two-worker execution sums to `1,121.6 ms/f` (`607.0 ms/f` union wall), while the main thread blocks `495.4 ms/f` (`81.6%` of worker union wall) in `Pass 1A` (`467.3 / 574.0 ms = 81.4%` in `Pass 1B`). Only **`~18.5%`** (`~107–112 ms/f`) of I/O worker time successfully hides behind cached hits and GPU miss compute.

---

## 6. PCIe and CUDA Pipeline Analysis

- **PCIe H2D Volume & Size Distribution:** `259.9` expert transfers of `3.0007 MiB` (`3,146,496 B`) + `1` `_embed_backbone` row (`4,096 B`) per frame = **`779.99 MiB/frame`** (`260.9` H2D calls/f) in `hello`, `776.59 MiB/f` in `long90`.
- **PCIe Bandwidth & DMA Duration (`copy_stream`):**
  - Isolated `3.00 MiB` H2D microbenchmark (`Pass 3`): `mean = 1.080 ms` (`p50 = 1.011 ms`), **`2.914 GB/s` effective PCIe Gen3 x4**.
  - Live Decode `copy_stream` DMA (`Pass 2`, `7,538` transfers): `mean = 1.175 ms`, `p50 = 1.052 ms`, `p95 = 1.617 ms`, `max = 2.278 ms` (**`2.55 GB/s`**, `305.38 ms/frame` total DMA).
- **Admission D2D Copy (`maybe_admit`):** `54.4` admissions/frame (`1,578` total), **`0.0656 ms`** mean (`3.57 ms/frame` total on `default_stream`).
- **PCIe & Stream Saturation Verdict:** PCIe is **NOT bandwidth-saturated** (`305.4 ms` DMA out of `876–1,037 ms` frame = **`~29–35%` link duty cycle**). Instead, `copy_stream` exhibits **`2,611.9 ms` of idle gaps** on Frame 14 because it is starved waiting on `fut.result()` (NVMe reads) and serialized per-layer by **`slot_copy_done[(m-1)%2].synchronize()` (`76.02 ms/frame`, `p50 = 75.49 ms/f`)**, **`positions[0].item()` (`7.64 ms/f`)**, and **`top_idx[0].tolist()` (`1.73 ms/f`)**.

---

## 7. Expert Compute Analysis

Measured via non-blocking CUDA events (`Pass 2`) and `100`-iteration isolated microbenchmarks (`Pass 3`):

| Operation | Per-Expert GPU (`Pass 3`, `ms`) | Per-Frame GPU Sum (`Pass 2`, `ms/f`) | Share of GPU Expert Time |
| --- | ---: | ---: | ---: |
| `dequantize_fp8_blockwise` (3 tensors: `gw, uw, wd`) | **`0.234`** (`p50=0.208`) | **`75.16`** (`14.71` hit + `60.45` miss) | **`69.9%`** |
| SwiGLU `GEMV + SiLU + top_w + slot.copy_` | **`0.080`** (`p50=0.065`) | **`32.30`** (`7.16` hit + `25.14` miss) | **`30.1%`** |
| **Total 1 Expert Compute** | **`0.314`** | **`107.46`** (+ `3.57` D2D admit) | `100%` |
| Python Host Dispatch (`Pass 3`) | **`0.273`** CPU | ~`87 ms` CPU enqueue overlap | — |

- **Key Finding:** Expert computation (`107.46 ms/f` across ~320 experts) is **not ALU-bound** (`nvidia-smi` mean SM util `41.7%–43.5%`, mem util `10.1%`, `28.1–28.8 W`). Instead:
  1. `dequantize_fp8_blockwise` unpacks `FP8 -> BF16` via multiple PyTorch elementwise/view/reshape kernels and allocates temporary `1 MiB` tensors on every expert, taking **`2.93×` longer than the SwiGLU GEMVs (`0.234 ms` vs `0.080 ms`)**;
  2. When misses come fast (from OS page cache), `0.273 ms/expert` Python CPU dispatch keeps up only barely with `0.314 ms` GPU time; when cold NVMe hits (`4.6–5.9 ms`), **GPU sits idle >75% of the layer waiting for data**, as confirmed in Experiment 3 (`Step 3D-C` Triton `sm_86` fused kernel was slower end-to-end because the pipeline was still I/O-bound and Triton M=1 kernel latency was higher).

---

## 8. CPU and Memory Pressure Analysis

- **Per-Core CPU Utilization (i5-11320H `4C/8T`, Decode):**
  - Total across 8 logical CPUs: `Pass 1A = 22.1% busy / 12.1% iowait / 6.5% sys`; `Pass 1B = 23.0% busy / 13.0% iowait / 6.6% sys` (`avg_cpu_percent = 23.87%`). Balanced evenly across cores (`16.6%–26.5%` per thread).
- **Thread-Level Utilization During Decode:**
  - **Main inference thread:** `381.3 ms/f` (`43.5%`) active Python/CPU (`AudioDecoder` + Torch dispatch), **`494.8 ms/f` (`56.5%`) blocked/sleeping** on `fut.result()` and CUDA syncs.
  - **2 I/O Worker threads:** `63.9%` (`Pass 1A`) and `59.9%` (`Pass 1B`) wall utilization (`1,121.6` / `1,048.6 ms` out of `2 × frame_ms`), of which only `266.7` / `255.1 ms/f` (~`24%`) is actual CPU time (`preadv` page-cache copy + syscall) and **`~76%` is kernel NVMe block sleep**.
- **Critical Memory & Swap Discovery (`/proc/vmstat`):**
  - During `Pass 1A` (`hello`), `SwapUsed` stayed completely flat (`3,259.2 -> 3,258.9 MiB`, `pswpout = 0`).
  - During **`Pass 1B` (`long90`) Prefill**, reading `17.3 GiB` from NVMe drove `pgscan_kswapd = 5.80M`, `pgscan_direct = 354K`, and **`pswpout = 428,955` pages (`~1,675 MiB` swapped out!)**, raising `SwapUsed` from `3,258.9` to `4,962.8 MiB` and dropping our process RSS from `4,032.6` to `3,418.3 MiB` (Linux `vm.swappiness=60` swapped out dormant `AudioDecoder` anonymous pages in `ram_dense` to make room for NVMe page cache!).
  - Consequently, **`Pass 1B` Decode Frames `0` and `1` suffered `4,030.5 ms` and `3,218.6 ms` tail stalls** (`cpu0 iowait = 40.4%`, `pgmajfault = 18,678`, `pswpin = 28,011` during Decode) as `AudioDecoder` and dense weights faulted back in from swap!

---

## 9. Prefill, AudioDecoder, and Modded-DAC Analysis

| Phase | `Pass 1A` (`"Hello world!"`, `24` prompt tokens) | `Pass 1B` (`long90`, `62` prompt tokens) | Breakdown & Bottleneck |
| --- | ---: | ---: | --- |
| **Prefill Total** | **`18.31 s`** (`100%`) | **`25.93 s`** (`100%`) | **`42–46%` of short-clip E2E runtime** (`14.7–15.8 s` in unprofiled 4B) |
| ↳ `forward_backbone` | `15.00 s` (`81.9%`) | `20.40 s` (`78.7%`) | `2,731` / `4,545` experts read (`cache_hits=0`), `12.16` / `17.32 GiB` NVMe, `io_worker_union = 9.75` / `15.48 s`, `2.49` / `3.94 s` blocked in `fut0` |
| ↳ `prefill_tower` (13 CPU layers) | `3.07 s` (`16.8%`) | `5.05 s` (`19.5%`) | CPU BF16 GEMMs over `23` / `61` sequence tokens (`~2.3 GB` RAM weights) |
| ↳ First `decode_frame` | `0.233 s` (`1.3%`) | `0.482 s` (`1.9%`) | Warms initial `AudioDecoder` tensors |
| **Decode `AudioDecoder` (per frame)** | **`101.4 ms/f`** | **`111.2 ms/f`** | `2` shared (`28.8–31.1 ms`) + `10` MTP (`61.5–67.9 ms`) + `10` heads (`10.7 ms`); **GPU sits idle** |
| **Pre-DAC Cleanup** | **`0.26 s`** | **`0.56 s`** | `engine.close()` + `gc.collect()` + `empty_cache()` drops VRAM cleanly to **`8.2 MiB` alloc / `24–26 MiB` res** |
| **Modded-DAC Total** | **`4.45 s`** (`100%`) | — | **`~10–11%` of short-clip E2E runtime** |
| ↳ `load_drama3_codec("codec.pth")` | **`4.09 s`** (`91.9%`) | — | **Cold disk read + PyTorch deserialization (`torch.load`)** dominates DAC! |
| ↳ `codec.from_indices()` (GPU) | **`0.36 s`** (`8.1%`) | — | Actual neural vocoding takes only `361 ms` (`19.2%` mean GPU util, `81%` peak) |

---

## 10. Dominant Bottlenecks Ranked by Measured Critical-Path Impact

1. **Cold NVMe Expert Reads & OS Page-Cache Scarcity (`~390–495 ms/f` blocking `expert_io_wait`, `551–576 ms/f` NVMe busy, `322–442 MiB/f` NVMe reads):** `85–88%` of cache misses hit cold NVMe at `4.6–5.9 ms` median (`100–106 KiB` physical reads) because `256` experts/layer (`~30 GiB`) exceeds `9.5 GiB` Linux Page Cache + `480 MiB` VRAM cache.
2. **Synchronous CPU/CUDA Barriers & Per-Layer Queue Serialization (`~85.4 ms/f` direct CPU stalls + `5 ms` queue waits):** `slot_copy_done[-1].synchronize()` (`76.02 ms/f`) stalls Layer `L+1` start behind the last DMA; `positions[0].item()` (`7.64 ms/f`) forces 30 unnecessary stream syncs; `top_idx[0].tolist()` (`1.73 ms/f`) syncs 40x; and `fut0.result()` / in-order `miss_items` wait stalls `copy_stream` even when later misses are `0.44 ms` OS-cache hits.
3. **Unoverlapped CPU `AudioDecoder` Tower (`102.6–112.3 ms/f` = `11.7–12.9%` of decode):** Runs strictly sequentially *after* Layer 39 while the RTX 3050 GPU is completely idle.
4. **Linux `kswapd` Swapping Anonymous `AudioDecoder` Weights During Prefill (`up to 1.68 GiB pswpout` → `4.03 s` + `3.22 s` Decode Frame 0–1 stalls):** Unpinned `ram_dense` weights (`2.33 GiB`) get evicted to swap during heavy Prefill NVMe reads (`17.3 GiB`) when `Cached` fills RAM under `vm.swappiness=60`.
5. **Prefill Expert & DAC Cold Load Latency (`18.3–25.9 s` Prefill + `4.09 s` `codec.pth` load):** Dominates short-clip total time (`~48–52%` of `"Hello world!"` E2E), driven by `12–17 GiB` chunked prefill `preadv` and `torch.load` overhead.
6. **GPU FP8 Blockwise Unpacking (`75.16 ms/f` GPU = `70%` of GPU expert time + `~87 ms/f` Python dispatch):** Overlapped with I/O today, so **secondary** until bottlenecks #1 and #2 are reduced.

---

## 11. Measurement Uncertainties and Limitations

1. **System Page-Cache State Variance (`~100–150 ms/f`):** `Pass 1A` ran when system `Cached` was `8.15 GiB` (`MemAvailable = 7.60–10.55 GiB`), resulting in `442.0 MiB/f` NVMe reads (`876.1 ms/f`) vs prior clean Step 4B-160 runs at `Cached = 9.50 GiB` (`321.7–325.4 MiB/f`, `698.3–759.0 ms/f`). Absolute latency depends strongly on prior page-cache warmth and background desktop RAM usage.
2. **Profiler Observer Effect:**
   - **Pass 1:** Per-slice `time.perf_counter()` (`6×` per miss) + `threading.Lock` + `time.thread_time_ns()` + per-frame `/proc/stat` polls added modest overhead (~`90–100 ms/f` compared to clean `Step 4B-160`).
   - **Pass 2:** Creating and resolving `~1,160` `torch.cuda.Event(enable_timing=True)` objects per frame added **`+160.4 ms/f`** CPU overhead (`1,036.5 ms/f` vs `876.1 ms/f`). Consequently, Pass 2's **CUDA hardware kernel times (`174.6 ms/f` GPU, `305.4 ms/f` DMA)** and **explicit sync times (`76.0 ms`, `7.6 ms`, `1.7 ms`)** are accurate hardware figures, whereas Pass 2's `miss_fut_n_wait` (`502.7 ms/f`) includes Frame 14's heavy cold-miss tail (`2,894.9 ms`).
3. **Cross-Stream Event Drift:** `copy_stream` vs `default_stream` `elapsed_time` requires an anchor sync before Frame 14 (`~1–2 ms` frame-start boundary reset).

---

## 12. Proposed Next Experiment (Experiment 6) Candidates

Following the Final Decision Requirement, no implementation was started. Based strictly on the measured critical path above, here are **three ranked, single-variable Experiment 6 candidates**:

### Candidate A (Highest Priority, Zero Extra Hardware/RAM Risk): Eliminate Non-Essential CPU/CUDA Sync Barriers (`sync_free_layer_pipelining`)
- **Measured Problem:** `slot_copy_done[(m-1)%2].synchronize()` blocks the CPU **`76.02 ms/frame`**, `positions[0].item()` blocks **`7.64 ms/frame`**, and strictly ordered `fut0.result()`/`fut_n.result()` stalls `copy_stream` whenever a later miss (`idx > 0`) hits OS page cache (`0.44 ms`) behind a cold NVMe miss (`5.9 ms`).
- **Hypothesis:** Passing integer `pos_int` directly from Python (eliminating `positions[0].item()`), replacing the end-of-layer blocking `slot_copy_done[-1].synchronize()` with **per-pinned-slot CUDA `Event` tracking** (`slot` returned immediately with `ev`, synchronized *only when popped next from the 24-slot pool*, so layer `L+1` begins immediately while `L`'s last DMA finishes!), and draining miss futures via **`as_completed` / polling cached-hit fast-path first** will overlap Layer `L`'s final DMA and Layer `L`'s `k_pos` add with Layer `L+1`'s attention, router, and `executor.submit()`.
- **Expected Benefit:** **`-75` to `-110 ms/frame`** (`~10%–14%` Decode speedup) with **`0 MiB` extra VRAM** and **`0 MiB` extra RAM**, plus reduced worker queue wait (`-3` to `-8 ms`).
- **Known Potential Regression:** Reordering `miss` H2D arrival slightly shifts `maybe_admit()` order within a layer if `as_completed` changes admission sequence — **must keep `maybe_admit` strictly in deterministic `k_pos` order (or test sync-removal alone first as Step 6A to preserve `990/990` bit-identical parity!)**, and ensure pinned slots aren't overwritten before DMA completes (`slot.copy_done_event.synchronize()` on reuse).
- **Controlled Baseline:** `Step 4B-160` (`vram_expert_cache_engine.py`, `adaptive_lfu cap=160`) on identical `90`-frame trace & `"Hello world!"` E2E (`seed=42`, same OS warm-cache warmup).
- **Numerical Success Criterion:** `mean_frame_time_s` improves by **`>= 60 ms/frame`** on BOTH `long90` and `"Hello world!"` E2E with **`990/990` (`long90`) and `319/319` (`hello`) exact token parity**, `peak_ar_vram_reserved < 3,520 MiB`, and `0` pinned-slot data corruption.

### Candidate B: Pin `AudioDecoder` Anonymous RAM / Prevent `kswapd` Swap-Out (`mlock` / `MADV_WILLNEED` or Split Prefill Protection)
- **Measured Problem:** Prefill (`17.3 GiB` NVMe) pushed `kswapd` to swap out `428,955` anonymous pages (`~1.68 GiB`) in `Pass 1B`, hitting Decode Frames `0–1` with **`4,030.5 ms` and `3,218.6 ms`** major page-fault stalls (`pgmajfault=18,678`, `pswpin=28,011`).
- **Hypothesis:** Keeping `AudioDecoder` weights (`ram_dense`, `~2.33 GiB`) exempt from swap eviction (e.g., `mlock` only on `ram_dense` tensors or pre-faulting / touching `AudioDecoder` cleanly without touching `Cached` page cache limits beyond `2.33 GiB`) prevents `pswpout`/`pswpin` stalls at the Prefill→Decode boundary.
- **Expected Benefit:** Eliminates `~3–6 s` Prefill→Decode Frame `0–1` stall spikes (`-40` to `-70 ms/frame` amortized over `90` frames, larger on cold sessions) and guarantees deterministic TTFA.
- **Known Potential Regression:** Locking `2.33 GiB` in RAM permanently prevents Linux from swapping it even under memory pressure, potentially lowering OS `Cached` slightly (`~100–300 MiB`) if desktop apps consume RAM concurrently (`min_ram_available_mib` must stay well above `600 MiB` guard).
- **Controlled Baseline:** Matched `Pass 1B` cold-start `long90` protocol (`Step 4B-160`) monitoring `/proc/vmstat` (`pswpin`, `pswpout`, `pgmajfault`) and Frame `0–1` latency.
- **Numerical Success Criterion:** Decode `pswpout == 0`, `pgmajfault < 50`, Frame `0–1` latencies `< 1.2 s` (down from `3.2–4.0 s`), exact `990/990` parity, and `min_ram_available_mib > 3,000 MiB`.

### Candidate C: Parallelize / Overlap `AudioDecoder` or Pre-load `Modded-DAC` (`CPU AudioDecoder` Thread Scaling + `MTP` Tensor Reuse, plus `DAC` Lazy/Async Init)
- **Measured Problem:** `AudioDecoder` (`102.6–112.3 ms/frame`) runs serialized on CPU while the GPU is 100% idle, and `load_drama3_codec("codec.pth")` consumes `4.09 s` (`91.9%`) of the `4.45 s` DAC phase.
- **Hypothesis:** Testing `torch.set_num_threads` tuning cleanly inside `decode_frame` (e.g., `4` physical cores vs `8` HT threads, since `workers=2` are idle during `AudioDecoder`!) and offloading/streaming `2`-layer shared enrichment (`28.8 ms`) or inspecting `AudioDecoder` `torch.cat` KV allocations (`13` layers × `29–90` steps) may reduce CPU `AudioDecoder` wall time without competing with `os.preadv` workers (since `decode_frame` runs *between* frames when workers are 100% idle!). Separately, loading `codec.pth` on a background thread during final cleanup/decode could save `~3–4 s` E2E wall time (`VRAM` stays below `3.70 GiB` if loaded to CPU first, then `.to(gpu)` after `engine.close()`!).
- **Expected Benefit:** `-15` to `-30 ms/frame` from `AudioDecoder` CPU tuning (zero I/O worker contention because `decode_frame` runs while workers are idle) and `-3.5 s` E2E total time from pre-staging `codec.pth` to CPU RAM during decode or post-prefill.
- **Known Potential Regression:** Staging `codec.pth` on CPU RAM consumes extra RAM (`~300–400 MiB`), shrinking Linux page cache slightly; `num_threads` tuning could alter CPU reduction order unless verified deterministic (`float32`/`bfloat16` parity check required).
- **Controlled Baseline:** `Step 4B-160` `"Hello world!"` E2E (`mean_frame_time_s`, `decode_frame_wall`, `vocoder_time_s`, `total_time_s`).
- **Numerical Success Criterion:** `decode_frame_wall` drops by `>= 15 ms/f` OR `vocoder_time_s` drops by `>= 3.0 s` with zero increase in Decode NVMe MiB/frame (`<= +5 MiB/f`), `peak_ar_vram_reserved < 3,788.8 MiB`, valid 44.1 kHz WAV, and exact/equivalent token quality.

---

**Experiment 5 Complete.** No optimizations were implemented and `Step 4B-160` / `src/inference.py` remain completely unmodified. Stopping cleanly here as instructed.
