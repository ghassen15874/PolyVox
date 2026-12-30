# Experiment 13 — AudioDecoder RAM Locality & Memory-Bandwidth Investigation

**Date:** 2026-12-07
**Classification:** Strictly Read-Only Feasibility & Profiling Investigation (no production changes, no optimization promotion)
**Starting Point:** Exp 4B (`cap=160`, `40` GPU dense layers) + Exp 6 Candidate C + CPU BF16 AudioDecoder + Exp 9 DAC + Exp 11 Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`)
**Reference E2E Baseline:** Original Config B `144.3070 s` vs Accepted Best Median `42.4176 s` (`2.8615 s` AudioDecoder loop = `98.67 ms/f` median, `98.66 ms/f` mean across `29` frames; [final_baseline_vs_best_comparison.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/final_baseline_vs_best_comparison.md))

> [!IMPORTANT]
> **Final Verdict: NOT JUSTIFIED.**
> On the target Tiger Lake i5-11320H (`8 MiB` L3, dual-channel DDR4, `4` physical cores), unmodified BF16 `F.linear(M=1)` over the `87` AudioDecoder linear weights (`1,964.0 MiB`) already achieves `89%–100%` of the isolated AVX-512 read-only DRAM ceiling (`71.14 ms` vs `62.93 ms` mean; `61.35 ms` vs `61.60 ms` unthrottled run 1), executes with `0` major page faults, `99.85%` CPU utilization (`3.99 / 4.00` physical cores), `0` NUMA hops (`node0` only), and `0` hidden weight copies. The gap between the standalone unthrottled floor (`~62.0 ms/f`), standalone mean (`79.19 ms/f`), and full E2E (`98.66 ms/f`) comes from laptop thermal/power P-state modulation (`~4.3 GHz ↔ ~2.5–2.8 GHz`) and shared-bus/package competition with concurrent GPU Backbone + `os.preadv` H2D traffic — not fixable host-RAM locality. Realistic recoverable E2E latency is **`< 0.1 s` (`0–2 ms/f`, `< 0.15%` of `42.42 s`)**.

---

## 1. Environment, Hardware Topology & Measurement Limits

Measured in [exp13_profile_locality.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment13/exp13_profile_locality.py) and saved in [experiment13_profile_data.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment13/experiment13_profile_data.json):

| Hardware / OS Parameter | Observed Value | Locality Implication |
| --- | --- | --- |
| **CPU / Topology** | 11th Gen Intel i5-11320H (`core_id` `0..3` -> `{0,1,2,3}`, SMT `{4..7}`) | `{0,1,2,3}` maps `1:1` to 4 distinct physical cores (0 SMT contention) |
| **CPU Caches / Line Size** | `L1d = 48 KiB/core`, `L1i = 32 KiB/core`, `L2 = 1.25 MiB/core`, **`L3 = 8 MiB` shared**, `64 B` line | Every linear weight (`16–36 MiB`) exceeds L3 by `2×–4.5×` |
| **NUMA Topology** | `node0` only (`1` socket) | Zero cross-NUMA hop penalty; NUMA pinning has `0` headroom |
| **THP / Swappiness / `memlock`** | `THP=[always]`, `defrag=[madvise]`, `swappiness=60`, `RLIMIT_MEMLOCK=8 MiB` | OS allows auto-THP; unprivileged `2.33 GiB mlock` is OS-blocked (`8 MiB` cap) |
| **Intel RAPL / Thermals** | Package PL1/PL2 `60 W / 64 W` (`energy_uj` root-only); `x86_pkg_temp = 55–82 °C` | Power/thermal throttling governs `4.3 GHz ↔ 2.5–2.8 GHz` plateaus |
| **Hardware PMU Counters** | **`perf` binary absent; `/proc/sys/kernel/perf_event_paranoid = 3` (`perf_event_open` `EACCES`)** | **Limitation:** L1/L2/L3/DTLB hardware PMU miss counts cannot be observed directly without kernel elevation |

---

## 2. Weight Allocation Lifecycle & OS Residency Audit

From `DirectSafetensorsReader.read_tensor_cpu()` ([direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L157-L165)) and `DirectAsyncDrama3Engine` ([direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L288-L310)):

1. **Anonymous `os.preadv` Buffers (NOT File-Backed `mmap`):** `read_tensor_cpu()` allocates anonymous CPU tensors (`torch.empty(nb, dtype=torch.uint8)`) and populates every byte sequentially via `os.preadv()`. Once loaded (`192` tensors = `2,332.27 MiB`, including `87` linear weights = `1,964.00 MiB`), AudioDecoder never touches NVMe or file `mmap` again during AR decode.
   - This renders **`mmap` + `MADV_SEQUENTIAL` / `POSIX_FADV_WILLNEED` inapplicable** to AudioDecoder decode latency (and file-cache eviction during load/prefill — `-1,544.5 MiB` `Cached` here, `-2,351 MiB` in Exp 8 — only impacts subsequent Backbone `os.preadv` or cold libraries, not decode weights already in anonymous RAM).
2. **OS Faults, Swap & THP Coverage Observed in Decode (`260` uninstrumented frames, `10 × 26` steps):**
   - **`load` (`2.34 s`):** `1,849.70 MiB` NVMe read, `517,572` minor faults, `102` major faults (`MemAvailable`: `10,343.3 -> 8,232.2 MiB`).
   - **`prefill_tower` (`945.1 ms`, `S=24`):** `1,882` minor faults, `2` major faults (`1.26 MiB` NVMe); residual process swap cleared from `26.46 MiB` (`27,092 kB`) down to `5.43 MiB` (`5,564 kB`).
   - **AR Decode (`260` frames):** **`0` major page faults (`decode_majflt_total = 0`)**, `491` minor faults (`1.89/frame` scratch/KV), `40` voluntary context switches (`0.15/frame`), **`3.99 / 4.00` active cores (`99.85%` CPU utilization)**.
   - **THP Residency on `ram_dense` VMAs:** `smaps` inspection over all `192` AudioDecoder pointers measured `570.0 MiB` `AnonHugePages` out of `2,431.9 MiB` RSS (`23.44%`; initial run `16.19%`), meaning `~77%–84%` was 4 KiB pages due to glibc/host memory fragmentation — **yet Candidate B already tested `L1b_arena_thp` (`~100%` `MADV_HUGEPAGE`) vs `L1_arena_4k` (`0%` THP) and measured zero gain (`83.40 ms` vs `83.11 ms` vs `83.59 ms` baseline)** ([experiment11_cand_b_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_b_investigation.md#L73-L75)).

---

## 3. Hardware Memory-Bandwidth Ceiling vs Unmodified BF16 Execution

Using an isolated C++/OpenMP AVX-512F benchmark ([exp13_bw_probe.cpp](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment13/exp13_bw_probe.cpp)) compiled with `-O3 -march=native -fopenmp`:

### 3.1 Core-Scaling Read-Only DRAM Bandwidth (`256 MiB` Contiguous, `32×` L3)

| Thread / Pinned Physical Core Mask | Read-Only Mean `GB/s` (Run 2 / Run 1) | Median `GB/s` | Max `GB/s` | Scaling vs 1 Core |
| --- | ---: | ---: | ---: | ---: |
| `1` thread `{0}` | `14.62` (`14.79`) | `14.87` (`15.06`) | `15.26` | `1.00×` |
| `2` threads `{0,1}` | `23.28` (`24.73`) | `22.97` (`24.61`) | `25.36` | `1.59×` (`1.67×`) |
| `3` threads `{0,1,2}` | `29.14` (`28.95`) | `29.40` (`29.51`) | `30.28` | `1.99×` |
| **`4` threads `{0,1,2,3}`** *(Cand A)* | **`30.01`** (`30.49`) | `30.03` (`30.65`) | **`31.20`** | **`2.05×`** *(controller saturated)* |

### 3.2 Reconciling Exp 8 `copy_` (`25.87 GB/s`) & Comparing Real `87` Weights (`1,964.0 MiB`)

| Operation / Benchmark (`4` physical cores `{0,1,2,3}`) | Wall Time (ms) Mean (`Min–Max`) | Effective Traffic `GB/s` Mean (`Min–Max`) | Notes |
| --- | ---: | ---: | --- |
| `torch.copy_` `64 MiB` / `128 MiB` | — | `6.81 / 6.91` payload (`13.62 / 13.81` `2×` R+W) | RFO store path |
| AVX-512 RFO copy `64 MiB` / `128 MiB` | — | `14.43 / 14.45` (`2×` R+W) | Matches `torch.copy_` |
| AVX-512 NT stream copy `64 MiB` / `128 MiB` | — | **`24.68` / `22.33`** (`2×` R+W; max `25.15`) | Reconciles Exp 8's `25.87 GB/s` R+W |
| **AVX-512 Read-Only over real `87` `ram_dense` weights (`1,964 MiB`)** | **`62.93 ms`** *(50.06–78.30)* | **`33.57 GB/s`** *(26.30–41.14)* | Raw hardware DRAM floor (0 compute) |
| **PyTorch `F.linear(M=1)` over real `87` weights alone** | **`71.14 ms`** *(69.70–73.24)* | **`28.96 GB/s`** *(28.12–29.55)* | Run 1 cooler run: **`61.35 ms`** (`34.22 GB/s`), `400.2%` CPU |
| **Largest single weight (`wqkv 36 MiB`, `50` calls)** | **`1.43 ms`** *(0.94–2.43)* | **`27.75 GB/s`** *(15.50–39.98)* | >`4.5×` L3; scans cleanly |
| **Uninstrumented `StandaloneAudioDecoderRef` (`260` frames)** | **`79.19 ms`** *(61.96–106.07)* | **`26.01 GB/s`** linear (`33.24` at min) | Exact `297/297` parity |

**Key proof:** Under unthrottled thermal headroom, pure PyTorch BF16 `F.linear(M=1)` over all 87 real weight buffers hits **`61.35 ms`** (`52.38–73.01 ms`), matching the zero-compute C++ AVX-512 read-only sweep over those exact same pointers (**`61.60 ms`** Run 1 / **`62.93 ms`** Run 2). There is **no hidden copy, no scatter penalty, and no operator inefficiency** relative to Tiger Lake's DDR4 read ceiling.

---

## 4. Per-Layer, Per-Op & Chronological Telemetry Breakdown

Instrumented profiling (`130` frames across `5 × 26` steps) measured explicit instrumentation overhead of **`+1.14 ms/f` (`+1.44%`: `80.33 ms` vs `79.19 ms` uninstrumented)**:

| Category / Layer Group | Mean Time (ms/f) | Linear Weights Read (MiB) | Share of Frame | Notes |
| --- | ---: | ---: | ---: | --- |
| **All 87 Linear GEMVs (`M=1`)** | **`68.04`** | **`1,964.0`** | **`85.28%`** | `w1/w3/w2`: `32.04 ms`, `wqkv`: `16.01 ms`, `gate+wo`: `7.82 ms`, `eh_proj`: `7.20 ms`, `heads 0..8`: `4.97 ms` |
| — Shared Layers `0..3` (`4 × 140 MiB` lin) | `22.83` (`5.64–5.74` ea) | `560.0` | `28.4%` | `min = 4.37–4.41 ms/L` (`~33.3 GB/s` unthrottled) |
| — MTP Layers `0..8` (`9 × 140 MiB` lin) | `51.63` (`5.62–5.82` ea) | `1,260.0` | `64.3%` | Uniform across depths; `0` locality drift by layer |
| — MTP Heads `0..8` (`9 × 16 MiB` lin) | `4.97` (`0.54–0.57` ea) | `144.0` | `6.2%` | `~30.4 GB/s` avg (`0.41–0.43 ms` unthrottled min) |
| **All Non-Linear Ops Combined** | **`11.75`** | `(tiny norms/emb/KV)` | **`14.72%`** | `qk_norm+rope`: `3.80 ms`, `repeat+sdpa`: `2.06 ms`, `norms`: `4.40 ms`, `emb/sh`: `0.84 ms`, `kv_cat`: `0.35 ms`, `sample`: `0.31 ms` |

### Explaining Standalone Bimodality (`62 ms ↔ 86 ms`) & E2E Overhead (`79.2 -> 98.7 ms`)

1. **Position (`S=24..49`) Does NOT Cause Slowdown:** Step 1 (`pos=24`, `min=63.49 ms`, `mean=80.28 ms`) matches Step 26 (`pos=49`, `min=64.1`–`62.99 ms`, `mean=82.79 ms` in Run 1) within `~2–3 ms`. KV growth at `S <= 50` is tiny (`kv_cat = 0.35 ms/f`).
2. **Thermal/Power P-State Plateaus Cause Bimodality:** Within each chronological trajectory (`traj_details` in [experiment13_profile_data.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment13/experiment13_profile_data.json)), consecutive frames ride crisp `~0.7–1.2 s` square-wave plateaus — **either `62.0–65.5 ms/f` (`cpufreq = 4.25–4.30 GHz`) or `85.2–89.8 ms/f` (`cpufreq` drops to `2.53–2.88 GHz` under `71–82 °C` package thermal / `powersave` duty-cycling)** (`min=61.96 ms, p10=62.87 ms, median=85.94 ms`).
3. **Standalone (`79.19 ms`) vs Accepted E2E (`98.66 ms`):** The `+19.47 ms/f` E2E gap arises because full E2E runs GPU Backbone kernels, `io_workers=2` `os.preadv`, and `780 MiB/f` PCIe H2D copies concurrently inside the same `60–64 W` package thermal envelope and shared DRAM controller.

---

## 5. Hypothesis Evaluation & Realistic Headroom Under Exact BF16

| Locality Hypothesis | Applicability / Mechanism | Empirical Finding & Prior Evidence | Realistic Gain |
| --- | --- | --- | --- |
| Contiguous Weight Arena & Alignment | Pack 87 BF16 weights cleanly | Tested directly in Cand B (`L1_arena_4k`: `83.11 ms` vs `L0_ref`: `83.59 ms`) — no gain | **`~0 ms/f`** |
| Hugepages / Explicit `MADV_HUGEPAGE` | Back `2.33 GiB` by `2 MiB` THPs | Tested in Cand B (`L1b_arena_thp`: `83.40 ms` vs `83.59 ms`); sequential >16 MiB scan hides TLB via HW prefetcher | **`~0 ms/f`** |
| `mmap` + `MADV_SEQUENTIAL` / `WILLNEED` | OS file page-cache prefetch | Weights live in anonymous `os.preadv` RAM (`0` decode major faults) | **Not applicable** |
| Page-Fault / `mlock` Resident Pinning | Pin `ram_dense` in physical RAM | Decode already has **`0` major faults**; `RLIMIT_MEMLOCK=8 MiB` blocks locking `2.3 GiB` without root, and pinning would starve MoE file cache | **`0 ms/f`** *(harmful to MoE)* |
| NUMA Binding / Migration | Local socket RAM placement | Single-socket `node0` only | **Not applicable** |
| Cache Blocking / Prefetching (`M=1`) | Tile or software-prefetch weights | `M=1` AR + 9 sequential MTP steps has **zero temporal reuse** across `1,964 MiB >> 8 MiB L3`; HW stream prefetcher already hits raw AVX-512 DRAM ceiling | **`0 ms/f`** |
| OpenMP / Core Pinning / Runtime | Reduce barriers & thread skew | Cand A already achieves **`99.85%` of `4/4` physical cores** (`0.15` vol ctxt/f); Exp 11 Cand A & D/E proved other runtimes/layouts add `0` net gain | **Already captured** |

**Exact Headroom Math:**
- Under strict BF16 semantics (`1,964.0 MiB` linear weights per frame), hardware DRAM physics imposes a **`~50–63 ms` floor** at peak unthrottled boost (`33–41 GB/s`) and **`~63–71 ms`** under normal standalone clocks.
- Only `11.75 ms/f` (`14.7%`) exists outside `F.linear`, distributed across tiny non-linear ops whose micro-level reductions (Cand C1–C4, E) failed to improve E2E latency and risked numerical divergence (`C2-b`, `C3`).
- Even an idealized `0–2 ms/f` host-locality tweak (`< 0.06 s` over `29` frames) would be **`< 0.15%` of `42.42 s` E2E** — buried more than `20×` inside normal E2E run-to-run NVMe/thermal jitter (`41.46–44.07 s`, `±1.32 s`).

---

## 6. Conclusion & Recommendation

- **Verdict: NOT JUSTIFIED.**
- AudioDecoder CPU RAM locality is already operating at the physical DDR4 memory-bandwidth saturation limit of the host under `4`-physical-core AVX-512 execution (`0` major page faults, `0` NUMA penalties, `99.85%` CPU utilization, `89%–100%` of raw AVX-512 read-only DRAM ceiling).
- Further optimization effort on CPU BF16 AudioDecoder RAM locality will yield **zero repeatable E2E benefit** (`< 0.15%` E2E headroom). If E2E latency below `~42.4 s` is desired later, only workloads outside CPU AudioDecoder (`~93.25%` of E2E runtime, primarily the GPU MoE expert I/O path at `~780 MiB/f` / `18.77%` cache hit rate, or explicit architectural/precision trade-offs outside strict BF16 parity) offer meaningful leverage.

*Read-only Experiment 13 completed cleanly. Zero production code, accepted engines, baseline logs, or model files were modified.*
