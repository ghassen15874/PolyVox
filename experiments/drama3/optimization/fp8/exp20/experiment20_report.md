# Experiment 20 — NVMe Expert I/O Bottleneck Investigation Report

**Date:** 2026-12-08  
**Final Verdict:** **`BOTTLENECK IDENTIFIED — candidate for controlled optimization experiment`**  
**Target Production Engine (`S4_A`):** Untouched [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`), [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`).

---

## 1. Executive Summary

- **Clean Baseline (`3` uninstrumented `S4_A` runs, exact `319/319` tokens & WAV parity):** E2E median **`31.3995 s`** (`32.8215, 31.3995, 31.2133 s`), Prefill total **`12.3902 s`**, AR **`16.6709 s`**, DAC+tail **`2.4866 s`**, physical NVMe reads **`16.40–16.65 GB/run`** at **`0.92–0.97 GB/s`** (`avg_qd = 3.56–3.60`), peak VRAM `3,493.24 MiB` alloc / `3,532.00 MiB` reserved.
- **Root Hardware & Workload Causes Identified:**
  1. **PCIe Gen3 `x2` Hardware Ceiling + `128 KiB` Split Requests:** The storage device (`INTEL SSDPEKNW512GZL`, FW `C01C`) runs at **`8.0 GT/s × width 2` (`PCIe Gen3 x2`, half of `max_link_width = 4`)** with `max_hw_sectors_kb = 128`, capping scattered `~100 KiB` `QD=4` read throughput around **`0.96–1.06 GB/s`** (no thermal throttling: `23.9–34.9 °C`).
  2. **Cold vs. Evicted Expert I/O Split:**
     - **Prefill (`S=24`):** Reads `2,731` unique experts (`8.59 GB` logical MoE + `2.86 GB` sync dense) -> **`8.47 GB` physical NVMe reads** (`1.064 GB/s`, `76.4%` of `1 MiB` calls take `1–20 ms`), `effective_concurrency = 3.91/4.0` (`94.5%` all-4-busy). Under `S4_A`, **`5.14 s` (`87.8%`)** of its `5.86 s` makespan overlaps CPU/GPU/`torch.where`/H2D, exposing **`0.715 s`** in `wait(FIRST_COMPLETED)` (which expands to `3.71 s` when `torch.where` is removed, proving the `5.86 s` NVMe hardware makespan is Prefill's real I/O floor).
     - **AR (`29` frames):** Reads `7,538` misses (`23.72 GB` logical MoE), of which **`4,195` (`55.7%`!) are repeated reads of previously evicted experts** (`3,343` unique AR keys vs `160`-slot VRAM cache). Although `~70.9%` of AR `1 MiB` reads (`< 1 ms`) are served from Linux page cache, `kswapd` evicts **`3.85–4.42 million` pages (`14.7–16.9 GiB`) per run**, forcing **`~29.1%` (`6,574` calls)** back to NVMe and exposing **`4.208 s` (`52.9%` of `7.96 s` makespan)** directly in `FIRST_COMPLETED` CPU/GPU idle waits!
  3. **What is NOT the Bottleneck:** Python executor scheduling (`0.54%` Prefill / `1.46%` AR of worker time), `256 B` scale syscalls (`98%` page-cache hit, `58.8 ms` Prefill + `184.0 ms` AR total), `pinned_pool` stalls (`0`), or thermal throttling (`34.9 °C`).

---

## 2. Source-Level I/O Architecture Summary

Full line-by-line audit documented in [exp20_source_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/exp20_source_audit.md):
- `DirectSafetensorsReader` opens `15` shards via buffered `os.open(..., os.O_RDONLY)` and executes `6` separate `os.preadv(fd, [mv], off)` syscalls per expert (`gate_w, up_w, down_w, gate_s, up_s, down_s`) into `24` `3.00 MiB` `ExpertPinnedSlot` buffers across `ThreadPoolExecutor(max_workers=4)`.
- **Checkpoint On-Disk Layout Audit (`10,240/10,240` experts across `14` shards):**
  - Inside every expert, **`down_proj.weight + gate_proj.weight + up_proj.weight` (`3,145,728 B`) are `100%` contiguous (`10,240/10,240`)**, and **`down_s + gate_s + up_s` (`768 B`) are `100%` contiguous** (`7.50 MiB` across the entire model!), separated by `212 MB–3.75 GB` within each shard (`0/61,440` tensors `4096`- or `512`-byte aligned).
  - Across experts, safetensors' lexicographic string key sort (`experts.0, experts.1, experts.10, experts.100...`) scatters numeric expert IDs across multi-GB shard spans.

---

## 3. NVMe Hardware & OS Telemetry (Phase 2, Read-Only `sysfs` / `/proc`)

- **Model / Firmware:** `INTEL SSDPEKNW512GZL` (`476.9 GiB` / `512 GB`), firmware `C01C`, `state = live`.
- **PCIe Link:** `current_link_speed = 8.0 GT/s PCIe`, **`current_link_width = 2` (`PCIe Gen3 x2`, downgraded from `max_link_width = 4`)**, `power/control = on`, `power_state = D0`.
- **Filesystem & Queue:** `ext4` on `/dev/nvme0n1p2` (`rw,relatime,errors=remount-ro`), `scheduler = [none] mq-deadline`, `nr_requests = 255`, `read_ahead_kb = 128`, `logical/physical_block_size = 512 B`, **`max_hw_sectors_kb = 128` (`max_sectors_kb = 128`)**, `nomerges = 0`, `rq_affinity = 1`.
- **Thermals & SMART:** `hwmon2` Composite temperature **`23.85 °C` idle -> `31.85–34.85 °C` post-run** (`temp1_max = 76.85 °C`, `temp1_crit = 79.85 °C`, `temp1_alarm = 0` — no thermal throttling). `smartctl -A /dev/nvme0n1` requires root (`Permission denied` as unprivileged user; respected).

---

## 4. Controlled `S4_A` I/O Profiling, Read Distributions, & Worker Analysis (Phases 3–5)

### 4.1 Syscall Size, Alignment & Latency Distributions (`audit_io`)

| Phase | Syscalls | Logical Volume | `4K` Align | `all_lat_ms` (`p50 / mean / p95 / max`) | `1 MiB` Weight (`n` \| `p50 / mean / p95`) | `256 B` Scale (`n` \| `p50 / mean / lt_0.05ms%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`init` (dense)** | `4,098` | `176.0 MiB` | `0%` | `0.0013 / 0.0371 / 0.0070 / 133.38` | `—` | `—` |
| **`prefill_backbone`** | `17,021` | **`11.456 GB`** | `0%` | `0.1332 / 1.4765 / 4.5100 / 59.43` | `8,233` \| **`3.268 / 2.760 / 4.830 ms`** | `8,223` \| `0.0018 / 0.0071 ms` (`98.3% <50us`) |
| **`prefill_tower`** | `182` | `2.127 GB` | `0%` | `5.0893 / 9.1837 / 26.167 / 38.14` | `—` | `—` |
| **`ar_backbone`** | `45,257` | **`23.718 GB`** | `0%` | `0.1332 / 0.4834 / 2.7598 / 9.88` | `22,614` \| **`0.366 / 0.956 / 3.405 ms`** | `22,614` \| `0.0020 / 0.0081 ms` (`97.8% <50us`) |
| **`ar_decode_other`** | `9` | `151.0 MB` | `0%` | `11.040 / 10.752 / 16.952 / 19.24` | `—` | `—` |

- **Latency Buckets (`1 MiB` weights):** Prefill has **`76.4%` (`6,293 / 8,233`) `>= 1.0 ms`** (cold NVMe) and `23.6%` `< 1.0 ms`; AR has **`70.9%` (`16,040 / 22,614`) `< 1.0 ms`** (OS page cache / partial readahead) and **`29.1%` (`6,574 / 22,614`) `>= 1.0 ms`** (page-cache misses hitting NVMe!).
- **CPU Syscall vs. Python Overhead:** Prefill workers spent **`22,780.1 ms`** in `os.preadv` (`99.46%`) vs **`124.8 ms`** Python (`0.54%`); AR workers spent **`21,810.2 ms`** in `os.preadv` (`98.54%`) vs **`324.3 ms`** Python (`1.46%`).

### 4.2 Worker Concurrency, Queue Depth, & NVMe/H2D/Wait Overlap (`audit_io`)

| Metric | Prefill Backbone (`10,535.4 ms` Wall) | AR Backbone (`14,082.6 ms` across `29` Frames) |
| :--- | :---: | :---: |
| **Expert Tasks (`3.00 MiB`/task)** | `2,731` | `7,538` |
| **Cumulative Worker Exec / Makespan Busy** | `22,904.88 ms` / **`5,858.68 ms`** (`5.86 s`) | `22,134.47 ms` / **`7,958.72 ms`** (`7.96 s`) |
| **Idle I/O Span within Phase** | `4,676.73 ms` (`44.4%` dense GPU gaps) | `6,123.90 ms` (`43.5%` cached/compute/AD gaps) |
| **Effective Active Workers (during busy span)** | **`3.910 / 4.0`** (`94.50% active_4`, `2.94% a3`, `1.60% a2`, `0.97% a1`) | **`2.781 / 4.0`** (`41.20% active_4`, `17.49% a3`, `19.52% a2`, `21.78% a1`) |
| **Outstanding Queue (`mean / max`)** | `14.62` / `24` (`queue_wait p50=23.29, mean=23.05 ms`) | `3.69` / `8` (`queue_wait p50=0.17, mean=1.08 ms`) |
| **Completion Latency (`p50 / mean / p95 / max`)** | `31.78 / 31.44 / 53.39 / 70.92 ms` | `2.14 / 4.02 / 11.99 / 129.87 ms` |
| **NVMe Makespan Overlap with H2D DMA** | `3,324.80 ms` (`56.8%` of makespan; H2D union `3,613.7 ms`) | `4,644.09 ms` (`58.4%` of makespan; H2D union `8,869.4 ms`) |
| **NVMe Exposed in `FIRST_COMPLETED` (`wait`)** | **`715.20 ms`** (`1,194` calls; `5,143.5 ms` hidden!) | **`4,208.30 ms`** (`4,509` calls; `3,750.4 ms` hidden!) |
| **`/proc/diskstats` Physical NVMe Reads** | **`8.4721 GB`** (`80,452` reqs, `102.8 KiB` avg, **`1.0643 GB/s`**, `avg_qd=4.19`) | Included in E2E **`16.34 GB`** (`Prefill BB 8.47 + Tower 2.10 + ~5.77 Init/AR`) |
| **Pinned Pool Occupancy (`10,269` acquires)** | `p50 = 5.05 ms`, `mean = 14.25 ms`, `p95 = 49.13 ms`, `max = 130.13 ms`; **`0` sync stalls** | |

### 4.3 Access Pattern & Coalescing Reality (Phase 4)

- **Prefill (`2,731` reads):** `2,731` distinct keys (`0` repeats), spanning `14` shards; `99.52%` consecutive reads in same shard yet `median` offset jump **`30.0 MiB` (`mean 85.1 MiB`, `910` backward jumps)**; `137` consecutive adjacent `3 MiB` jumps (`750` adjacent pairs if offset-sorted within layer).
- **AR (`7,538` reads):** **`3,343` unique keys (`1,097` already read in Prefill!) + `4,195` (`55.7%`!) repeated reads of evicted experts**; `median` within-shard offset jump **`252.0 MiB` (`mean 309.5 MiB`, `3,237` backward jumps)**; `22` consecutive adjacent reads.
- **Coalescing Assessment:** Reading contiguous `3,145,728 B` weights (`down+gate+up`) in 1 forward `preadv` + preloading `7.50 MiB` global scales eliminates `5/6` syscalls and backward seeks inside an expert, but saves little raw device time because `256 B` scales already take `243 ms` total (`~60 ms` wall) and `max_hw_sectors_kb=128` splits every `3 MiB` read into `24` × `128 KiB` NVMe commands anyway. Cross-expert coalescing across `30–252 MiB` gaps is infeasible without changing checkpoint layout or reading wasted GBs.

---

## 5. Clean Benchmark & Memory-Pressure Correlation (Phases 6 & 8)

| Run (`PromotedDrama3Engine` `S4_A`) | `init_s` | `prefill_total_s` | `ar_s` | `dac+tail_s` | **`e2e_s`** | `phys_nvme_gb` (`GB/s`) | `pgsteal_kswapd` | `pswpout / pgmaj` | `MemAvail ->` / `Cached ->` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean_run1` | `1.2671` | `13.3400` | `16.7448` | `2.7366` | `32.8215` | `16.612` (`0.921`) | `4,423,226` | `2,324 / 3,558` | `12.40->10.44` / `11.11->9.75` |
| `clean_run2` | `1.0576` | `12.3902` | `16.6412` | `2.3681` | `31.3995` | `16.402` (`0.965`) | `4,053,104` | `0 / 1,975` | `12.39->10.48` / `9.68->9.57` |
| `clean_run3` | `1.2254` | `12.0558` | `16.6709` | `2.4866` | `31.2133` | `16.646` (`0.963`) | `4,045,039` | `0 / 2,120` | `12.42->10.37` / `9.50->9.67` |
| **Clean Median (`3` runs)** | `1.2254` | **`12.3902`** | **`16.6709`** | `2.4866` | **`31.3995`** | `16.612` (`0.963`) | `4.05M` (~`15.5 GiB`) | `0 / 2,120` | `~12.4->10.4 GiB` |
| `audit_io` (instrumented) | `2.3838` | `13.1809` (`bb 10.54`) | `16.8763` | `2.4516` | `32.5087` | `16.342` (`0.957`) | `3,852,788` | `0 / 2,086` | `12.64->10.65` / `9.15->9.76` |

- *(Compare historical `S4_A` clean reference: `31.7114 s` E2E, `12.7655 s` Prefill, `17.1143 s` AR — current session matches/slightly beats historical reference under zero `AR pswpout` on runs 2–3; `SwapUsed` remained ~`2.88 GiB` system-wide with **`VmSwap = 0.0 MiB`** on the inference process, `VmHWM = 4,033–4,092 MiB`, `VmRSS = 2,500–2,610 MiB`, peak VRAM `3,493.24 / 3,532.00 MiB`, pinned pool `72.02 MiB`.)*
- **Memory Pressure -> NVMe Latency Correlation:** `16 GiB` host RAM (`~9.5 GiB` usable page cache beside `4.0 GiB` HWM process + `~2.5 GiB` desktop/system) cannot simultaneously retain `13.55 GB` Prefill + `23.72 GB` AR working sets. `kswapd` scans & reclaims **`3.85–4.42 million` clean pages (`14.7–16.9 GiB`)** every run, directly causing the **`29.1%` (`6,574` calls, `~5.8 GB`)** AR page-cache miss rate back to NVMe!

---

## 6. Explicit Answers to Section 9 Questions & Confidence Epistemics

### Directly Measured Facts
1. **Prefill NVMe critical-path cost (`S4_A`):** `5,858.7 ms` I/O makespan (`8.47 GB` physical read at `1.064 GB/s`), of which **`715.2 ms` (`0.728 s` `expert_io_wait_s`)** is exposed in `wait(FIRST_COMPLETED)` under `S4_A` (plus **`~2.35 s` synchronous dense `read_tensor_cpu()`** before layer ops and `2.10 GB` `prefill_tower` read = `1.51 s` `io_ticks`).
2. **Workload bottleneck classification:** **Storage throughput & random-read latency bound on a `PCIe Gen3 x2` NVMe link** (`INTEL SSDPEKNW512GZL`, `128 KiB` max sector split, `0.96–1.06 GB/s` realized); **NOT** CPU-scheduling bound (`125–324 ms` Python overhead) and **NOT** small-scale-IOPS bound (`256 B` scales take `243 ms` cumulative via OS page cache).
3. **NVMe / GPU & H2D overlap:** In Prefill, `5,143.5 ms` (`87.8%`) of the `5,858.7 ms` NVMe makespan overlaps CPU/GPU/`torch.where`/H2D (`3,324.8 ms` overlapping `copy_stream` H2D). In AR, `3,750.4 ms` (`47.1%`) overlaps (`4,644.1 ms` overlapping H2D), leaving `4,208.3 ms` exposed.
4. **Read latency exposed on critical path:** **`0.715 s` (Prefill MoE)** + **`4.208 s` (AR MoE)** = **`4.92 s` MoE `io_wait`**, plus **`~2.35 s` sync Prefill backbone dense I/O + `~1.67 s` sync `prefill_tower` I/O**.
5. **Is `io_workers=4` sufficient, excessive, or undetermined?** **Sufficient/near-saturated in Prefill** (`3.91/4.0` busy concurrency, `94.5% active_4`, `avg_qd=4.19`, `1.064 GB/s`). **Undetermined for AR alone** (`2.78/4.0` busy concurrency, `41.2% active_4`, `max_qd=8`), where whether `W=6..8` gains minor extra internal flash-die overlap or increases contention on `Gen3 x2` cannot be resolved without a controlled worker sweep.
6. **Can expert reads theoretically be coalesced without changing tensor semantics?**
   - *Within an expert:* Yes — all `10,240` experts have contiguous `3.0 MiB` (`down+gate+up`) weights and contiguous `768 B` scales (`7.50 MiB` global), saving `5/6` syscalls and intra-expert backward seeks with zero numerical/cache change.
   - *Across experts:* No — keys are scattered `30–252 MiB` apart across `14` shards (`max_hw_sectors_kb = 128` still splits reads at `128 KiB`).
7. **Would increasing prefetch/buffering create unacceptable RAM pressure?** **Strongly supported YES for large host-RAM buffering:** `kswapd` already scans/reclaims `15–17 GiB` of clean file cache per run, and adding gigabytes of pinned/resident host buffers directly cannibalizes OS page cache and triggers `pswpout` spikes (`+5–8 s` AR regressions seen in Exp 16/19).

### Strongly Supported Interpretations & Proposed Next Experiment
8. **Single bottleneck to investigate next (`PROPOSED EXPERIMENT 21`):**
   **AR Repeated/Evicted Expert Miss Volume (`4,195 / 7,538 = 55.7%` repeated reads; `4.21 s` exposed `ar_io_wait` + `2.51 s` exposed AR H2D!)** AND **Serialized Synchronous Prefill Dense Reads (`~4.0 s` main-thread `read_tensor_cpu()` across `prefill_backbone` + `prefill_tower`).**
   - **Recommended Safest Next Controlled Experiment:**
     - **(Primary Candidate — Zero-RAM-Risk VRAM Miss Reduction):** Investigate **increasing effective AR VRAM expert cache residency** (reclaiming the existing `256.8 MiB` unused headroom below the `3,788.8 MiB` guard `+` selective shallow-layer dense offload `L0..L2` where cache hits are `0–2%`, under `OOO_W4`) with exact hypothesis: expanding `cache_cap` (`160 -> ~240–320`) converts repeated AR NVMe+H2D misses (`4,195` repeats) into VRAM hits (`>= 0.8–1.5 s` E2E gain) while preserving `VmSwap = 0` and exact `319/319` parity.
     - *(Unverified Hypotheses separated for clarity:* Exact speedup of `cache_cap` expansion under `OOO_W4`; whether `io_workers=6..8` helps AR on `PCIe Gen3 x2`; exact speedup of async pipelining `prefill_backbone` + `prefill_tower` dense `read_tensor_cpu()` across `io_workers=4`.)*

---

## 7. Limitations & Confidence Levels

- **Hardware access limitation:** Unprivileged `smartctl -A` returned `Permission denied`; wear-leveling and PCIe AER counters could not be queried (compensated by `hwmon2` Composite temperature and `/proc/diskstats` counters at high confidence).
- **`/proc/diskstats` granularity:** Device-wide counters include OS/desktop background reads alongside Drama3 (`nvme_phys = 16.34–16.65 GB`), though `audit_io` confirmed negligible background interference (`VmSwap = 0`, `Dirty <= 7 MiB`).
- **Confidence Levels:** High on hardware link width (`PCIe Gen3 x2`), syscall/scale cache split (`98%` scale hits), worker concurrency (`3.91` Prefill / `2.78` AR), `4.05M` `kswapd` page reclaims, and clean median `31.3995 s`.

**Final Verdict:** **`BOTTLENECK IDENTIFIED — candidate for controlled optimization experiment`**. Strictly read-only; production `S4_A` preserved verbatim.
