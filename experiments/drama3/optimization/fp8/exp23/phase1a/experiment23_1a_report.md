# Experiment 23.1A — Deep Hardware, NVMe, CPU, H2D & GPU Kernel Profiling Report

**Date:** 2026-12-09  
**Scope:** Strictly read-only hardware, I/O, CPU, pinned-memory/H2D, and GPU kernel profiling of Production `Comb17` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `cache_cap = 160`, `"Hello world!"`, `seed = 42`, `319/319` tokens, `29` frames, WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`).  
**Artifacts Root:** [experiments/exp23/phase1a/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/)  
**Machine-Readable Results:** [experiment23_1a_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/experiment23_1a_results.json)

---

## 1. Production Protection & Hash Verification

All protected files and the immutable `S4_A` backup were verified byte-identical before and after every profiling run (`0` edits, `0` parameter changes, `0` cache drops):

| File | Verified SHA-256 (Pre & Post) | Status |
| :--- | :--- | :---: |
| Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`Comb17`, `cap=160`) | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | UNCHANGED |
| Immutable `S4_A` Backup [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | UNCHANGED |
| Protected Baseline [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | UNCHANGED |
| Protected Codec [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | UNCHANGED |

---

## 2. PCIe & Hardware Topology (`Gen3 x2` vs. `Gen3 x4` Discrepancy Resolved)

Direct evidence collected in [lspci_tv.txt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/lspci_tv.txt), [nvidia_smi_q.txt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/nvidia_smi_q.txt), [lscpu.txt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/lscpu.txt), and `sysfs`:

- **GPU (`0000:01:00.0`, `NVIDIA GeForce RTX 3050 Mobile` / `GA107M`, Device ID `0x25A210DE`, Subsystem `0x3A5B17AA`):**
  - Endpoint maximum: **`16.0 GT/s PCIe x16`** (Gen4 x16).
  - Upstream PCH Root Port #5 (`0000:00:1c.0`, `0x8086:0xa0bc`): **`max = 8.0 GT/s PCIe x4`, `cur = 8.0 GT/s PCIe x4`**.
  - Negotiated link (verified by both `nvidia-smi -q` and mid-run probes at `1972 MHz`): **`PCIe Gen3 x4`** (`0` PCIe replays; measured AR pinned H2D DMA throughput = **`2.735 GB/s`**).
- **NVMe Controller (`10000:e1:00.0`, `INTEL SSDPEKNW512GZL` / Intel SSD 670p `[Keystone Harbor]`, FW `C01C`, `0x8086:0xf1aa`):**
  - Endpoint maximum: **`8.0 GT/s PCIe x4`** (Gen3 x4).
  - Upstream VMD (`0000:00:0e.0`, `0x8086:0x9a0b`) → On-Package PCH Root Port #9 (`10000:e0:1d.0`, `0x8086:0xa0b0`): **`max = 8.0 GT/s PCIe x2`, `cur = 8.0 GT/s PCIe x2`**!
  - Negotiated link: **`PCIe Gen3 x2`** — caused by **Root Port #9 (`10000:e0:1d.0`) having hardware `max_link_width = 2`**, NOT NVMe SSD capability limits. Queue parameters: `scheduler = [none] mq-deadline`, `read_ahead_kb = 128`, `max_hw_sectors_kb = 128`, `nr_requests = 255`, `rq_affinity = 1`.
- **Discrepancy Resolution:** Prior references citing `PCIe Gen3 x4` describe the **GPU's negotiated host link (`00:1c.0 -> 01:00.0`)** and the SSD endpoint's silicon spec; Exp 23.0's `PCIe Gen3 x2` accurately describes the **active NVMe storage link (`e0:1d.0 -> e1:00.0`)**. Both are true simultaneously on different PCIe root ports.
- **CPU Topology:** `11th Gen Intel Core i5-11320H @ 3.20GHz` (`4` cores / `8` HT threads, `L1d = 192 KiB`, `L2 = 5 MiB`, `L3 = 8 MiB`). `os.sched_setaffinity(0, {0,1,2,3})` pins DRAMA 3 across **4 distinct physical cores (`core_id = 0,1,2,3`)**, avoiding SMT sibling contention (`cpus 4..7`).

---

## 3. Benchmarking Passes & Tool Overhead Comparison

*(All runs executed back-to-back after 2 warmups under current host session RAM `MemAvailable ~10.08–10.31 GiB`, `MemFree ~4.87 GiB`, `AnonPages ~4.30 GiB`, explaining higher baseline NVMe churn `~21.9–25.3 GiB` vs. Exp 23.0's `18.0 GiB`.)*

| Mode (`raw/mode_*.json`) | Purpose / Probe | `e2e_s` | `pf_s` | `ar_s` | `dac+tail_s` | `ar_io_wait_s` | `nvme_MiB` | `pswpout` / `pgmaj` | Caveat / Tool Overhead Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `uninstrumented` | Clean `Comb17` reference | **`41.3620`** | `15.0293` | `24.1376` | `2.1951` | `12.0668` | `22,773.1` | `9,434 / 711` | Baseline after `warmup_1 (44.44s)` & `warmup_2 (41.58s)`; `VmSwap=0.0` |
| `io_trace` | `os.preadv` & worker wrapper (`58,672` calls) | `40.9865` | `16.1678` | `21.2361` | `3.5826` | `10.0914` | `25,285.7` | `3,277 / 3,555` | `~+0.5–1.0s` wrapper time masked by lower `ar_io_wait` as OS cache shifted; `VmSwap=0.0` |
| `cuda_events` | `audit_events=True` + D2D CUDAEvents (`13,819` events) | `41.4359` | `18.6131` | `20.8322` | `1.9906` | `10.0072` | `22,749.8` | `0 / 4,489` | CUDAEvent recording + event `wait` telemetry |
| `cpu_profile` | `cProfile` full-run Python sampler | `37.0956` | `13.9981` | `19.8301` | `3.2673` | `7.2320` | `21,134.7` | `0 / 1,224` | High `dac` (`+1.07s` cProfile call overhead); lower `ar_io` due to warmed page cache |
| `torch_profile` | `torch.profiler` (`CPU + CUDA`, Kineto) | `37.4026` | `14.0527` | `20.4062` | `2.9437` | `6.5481` | `25,694.5` | `2.13M / 252k` | Heavy Kineto RAM trace pressure (`pswpout=2.13M`); **use ONLY for GPU kernel / launch attribution** |

---

## 4. NVMe Expert & Dense I/O Profile ([mode_io_trace.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/mode_io_trace.json))

- **Total `os.preadv` syscalls traced:** **`58,672`** (`2,731` PF experts × `6` = `16,386`; `6,909` AR experts × `6` = `41,454`; `802` dense `read_tensor_cpu`; `30` `read_rows_cpu`).
- **4K / 512B Offset Alignment:** **`0 / 58,672`** aligned to `4,096 B` or `512 B` (`align_4k = {}`, `align_512 = {}`).
- **NVMe Block Activity (`uninstrumented`):** `22,773.08 MiB` physical read across `221,196` NVMe requests (`avg_req_kib = 105.43 KiB`, `io_ticks_ms = 27,216 ms`, `avg_qd_approx = 4.91`); prior clean `warmup_1`: `29,898.1 MiB` (`107.6 KiB`, `948.3 MB/s`, `QD = 4.25`).
- **Latency & Concurrency Breakdown (`mode_io_trace`):**

| Phase / Tensor Kind | Calls | Total (`s`) | `p50` | `mean` | `p90` | `p95` | `p99` | `<1ms` vs `>=1ms` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pf_bb:expert_w` (`1 MiB`)** | `8,193` | `33.000` | `3.948 ms` | `4.028 ms` | `5.020 ms` | `5.478 ms` | `6.722 ms` | `78` (`1.0%`) / `8,115` (`99.0%`) | `3.935/4.0` concurrency (`95.9%` all-4 active), `makespan = 8.4645 s` |
| **`pf_bb:expert_s` (`256 B`)** | `8,193` | `0.136` | `1.58 us` | `16.60 us` | `13.45 us` | `34.93 us` | `415.5 us` | Page-cache served | `2,731` intra-expert backward jumps (`gate->up->down` instead of `down->gate->up`) |
| **`ar_bb:expert_w` (`1 MiB`)** | `20,727` | `39.020` | `0.710 ms` | `1.883 ms` | `4.420 ms` | `4.961 ms` | `6.413 ms` | `10,742` (`51.8%`) / `9,985` (`48.2%`) | **`2.975/4.0`** concurrency (`46.7%` 4-active, `15.4%` 1-active), `makespan = 13.3111 s` |
| **`ar_bb:expert_s` (`256 B`)** | `20,727` | `0.209` | `1.78 us` | `10.09 us` | `11.15 us` | `23.28 us` | `188.7 us` | Page-cache served | `20,727` backward shard jumps (`p50 = 0.073 MiB`, `p90 = 1,916 MiB` cross-expert!) |
| **`pf_bb:dense` (sync)** | `611` | **`2.667`** | `0.580 ms` | `4.364 ms` | `13.33 ms` | `24.83 ms` | `36.98 ms` | Single-threaded main thread | Synchronous blocking (`read_tensor_cpu`), `310` backward jumps |
| **`pf_tower:dense` (sync)** | `182` | **`2.099`** | `6.138 ms` | `11.531 ms` | `26.40 ms` | `30.93 ms` | `58.08 ms` | Single-threaded main thread | Synchronous blocking (`read_tensor_cpu`), `83` backward jumps |
| **`ar_decode:dense` (sync)** | `9` | `0.116` | `12.45 ms` | `12.87 ms` | `14.51 ms` | `14.99 ms` | `15.38 ms` | Step 0 only | AudioDecoder cached in RAM for frames 1–28 (`0` later reads!) |

---

## 5. CPU Runtime, Thread Scheduling & Core Utilization ([mode_cpu_profile.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/mode_cpu_profile.json))

- **Core Utilization (`uninstrumented`, `affinity = {0,1,2,3}`):**
  - Pinned physical cores (`cpu0..cpu3`): **`45.37% / 39.39% / 41.87% / 37.66%`** (average **`41.07%`**); unpinned HT siblings (`cpu4..cpu7`): `18.64%–20.13%` background/OS load; aggregate `proc_cpu_time_s = 58.92 s` (`~1.42` active CPU cores equivalent across `41.36 s` wall).
  - Context switches: **`37,316` voluntary**, **`685` non-voluntary** (I/O-event/wait-driven, not CPU preemption).
- **Worker Core Balance (`io_trace` `sched_getcpu`):** Distributed evenly across `{0,1,2,3}` — `pf_bb`: `{0: 615, 1: 729, 2: 608, 3: 779}`; `ar_bb`: `{0: 1649, 1: 1707, 2: 1672, 3: 1881}`. Cumulative worker CPU time across all 4 threads: `4.988 s` (`pf_bb`) + `7.624 s` (`ar_bb`) = **`12.61 s` CPU vs. `72.91 s` worker wall** (`82.7%` sleeping on kernel NVMe I/O!).
- **`cProfile` Top CPU Bottlenecks (Python & Native):**
  - `posix.preadv`: `58,695` calls, **`14.751 s`** (`worker` threads releasing GIL + synchronous dense reads)
  - `threading.wait` / `futures._base.wait`: **`20.133 s` cumulative** (`6,478` calls) blocking on I/O completion
  - `torch._C._nn.linear` (`F.linear`): `50,495` calls, **`4.772 s` self-time** (`AudioDecoder` runs `~15,000` small CPU GEMMs across `30` decodes = `3.14–3.33 s` AR AudioDecoder wall!)
  - `Tensor.to` (`102,688` calls, `3.261 s`), `torch.where` (`3,457` calls, `1.791 s`), `Tensor.tolist` (`1,230` calls, `1.228 s`, matches `ar_top_idx_sync_s = 1.21–1.67 s`), `dequantize_fp8_blockwise` (`36,033` calls, **`1.040 s` self / `6.169 s` cumtime**!), `read_expert_into_slot` (`9,640` calls, `0.551 s` self), `_run_backbone_layer` (`1,200` calls, `0.627 s` self).

---

## 6. Pinned Memory, H2D/D2D Pipeline & GPU Kernel Profile

### Pinned Staging, H2D & D2D ([mode_cuda_events.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/mode_cuda_events.json))

- **Pinned Pool (`24 × 3.00 MiB = 72.02 MiB`):** **`9,640 / 9,640` (`100%`) immediately ready (`0` `pinned_slot_sync_waits`, `0.000 s` wait)**! Peak PF simultaneous pinned occupancy: `24/24` (`2,411` lookahead submissions across `360` chunks); AR `ooo_dispatched_before_idx0 = 1,150–1,256` across `542–560 / 1,160` layers.
- **Pinned H2D DMA (`copy_stream` `CUDAEvent`):**
  - `Prefill`: `2,731` copies (`8,593.18 MB`), **`3,412.2 ms`** total (`p50 = 1.074 ms`, `mean = 1.249 ms`, `p95 = 1.760 ms`).
  - `AR`: `6,909` copies (`21,739.26 MB`), **`7,948.8 ms`** total (`p50 = 1.041 ms`, `mean = 1.151 ms`, `p95 = 1.588 ms`) → **`2.735 GB/s` effective PCIe Gen3 x4 H2D**.
- **Cache D2D Admissions (`default_stream` `CUDAEvent`):**
  - `Prefill`: `2,104` admissions = **`107.2 ms`** GPU (`mean = 51 us`), CPU `admit = 87.8 ms`.
  - `AR`: `2,075` admissions = **`90.5 ms`** GPU (`mean = 44 us`), CPU `admit = 150.7 ms`, CPU `lookup = 17.9 ms`.

### GPU Kernel Profile ([mode_torch_profile.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/raw/mode_torch_profile.json) — *Micro-Profile Only*)

- **GPU Utilization (`mid_gpu_samples` in `uninstrumented`):** **`17%–59%` GPUSM util and `4%–19%` VRAM memory bandwidth util during Prefill/AR** (reaching `88%` SM only during `DAC` at `40.19 s`), running at `1,882–1,972 MHz` (`throttle_reasons = 0x24`: SW Power Cap ~`28–30 W` + SW Thermal target at `49–51 °C`). **Verdict: GPU is severely I/O-starved during Backbone Prefill & AR, NOT VRAM-bandwidth or FLOP bound.**
- **Dominant CUDA Operations (`865,104` total device events across `297,889` `cudaLaunchKernel` + `40,245` `cuLaunchKernel` calls):**
  - `Memcpy HtoD (Pinned)`: `9,640` calls, **`11,383.0 ms`** (`1,181 us` avg — matches `CUDAEvent` `11,361.0 ms` within `0.2%`!).
  - **`Memcpy HtoD (Pageable)`:** **`1,033` calls, `1,884.9 ms`** (`1,825 us` avg — dense weights & DAC tensors transferred via pageable memory!).
  - **Software FP8 Blockwise Dequantization (`36,033` calls):**
    - `direct_copy_kernel` (`fp8 -> bf16`): `36,033` launches, **`1,283.8 ms` GPU** (`35.63 us` avg).
    - `elementwise_kernel` (`blocks * scale_inv` + gating): `51,344` launches, **`1,220.4 ms` GPU** (`23.77 us` avg; `aten::mul` CPU dispatch `803.7 ms`).
    - `bfloat16_copy_kernel`: `43,533` launches, `70.2 ms` GPU.
  - **All Matrix Multiplications (`aten::mm` = `50,491` calls across GPU + CPU `AudioDecoder`):** Total GPU GEMM/GEMV execution (`cutlass::Kernel2` `~794 ms` + `gemv2T` `326.7 ms` + `gemvx` `135.9 ms`) is only **`1,287.6 ms` (`1.29 s`)**, while CPU spent **`4,373.6 ms`** inside `aten::mm`!
  - **Synchronization & Launch Overhead (CPU):** `cudaStreamSynchronize` (`5,219` calls, **`3,321.6 ms`**), `cudaMemcpyAsync` (`30,460` calls, `2,628.1 ms`), `cudaLaunchKernel` (`297,889` calls, **`1,620.1 ms`**), `empty_strided` (`126,156` calls, `504.2 ms`), `as_strided` (`339,800` calls, `188.9 ms`).

---

## 7. Bottleneck Attribution Table (`uninstrumented` `41.3620 s` E2E Reference)

*(Note: Components across streams/threads partially overlap; exposed critical-path components vs. overlapped/instrumented totals are explicitly separated.)*

| Component | Category | Measured Value (`s` or `%`) | Exposure / Overlap Status | Root Cause |
| :--- | :--- | :---: | :--- | :--- |
| **`ar_expert_io_wait_s`** | NVMe `FIRST_COMPLETED` stall | **`12.0668 s`** (`29.2%` E2E; `6.08 s` @ `12.3 GiB` Exp 23.0) | **Directly exposed on AR critical path** | Gen3 x2 RP (`#9`), scattered `105 KiB` reads, `48.2%` misses hitting SSD under page-cache churn, max `<=8` misses/layer |
| **`pf_bb` + `pf_tower` + `ar_decode` Sync Dense Reads** | Sync `read_tensor_cpu()` | **`4.881 s`** (`11.8%` E2E; `2.67 + 2.10 + 0.12 s`) | **Directly exposed on main thread** | Single-threaded synchronous `os.preadv` loop (`793` prefill calls) blocking before/between layers |
| **`pf_expert_io_wait_s`** | Prefill MoE `FIRST_COMPLETED` stall | **`2.2415 s`** (`5.4%` E2E; `1.73 s` in Exp 23.0) | **Directly exposed on PF critical path** | Lookahead covers `87.8%` of `8.46 s` busy I/O makespan, leaving `~2.2 s` NVMe tail exposed |
| **Total Exposed I/O Waiting** | Sum of exposed NVMe stalls | **`~19.19 s` (`46.4%` E2E)** *(MoE only: `14.31 s` / `34.6%`)* | **#1 Dominant System Bottleneck** | **PCIe Gen3 x2 + host RAM page-cache limit + synchronous dense reads** |
| **AR CPU `AudioDecoder`** | CPU compute (`13` MTP layers × `29` frames) | **`3.2317 s`** (`7.8%` E2E; `+0.32 s` `frame0`) | Exposed per frame (serialized after backbone) | `~15,000` tiny sequential CPU `F.linear`/norm/RoPE ops in Python (`cProfile`: `4.77 s` `linear` self-time) |
| **AR `top_idx[0].tolist()` Sync** | CPU-GPU barrier | **`1.6670 s`** (`4.0%` E2E) | Exposed every AR layer before router dispatch | `default_stream` sync after attention + shared expert + router GEMM |
| **`DAC + Tail`** | `codec.pth` load + DAC + cleanup | **`2.1951 s`** (`5.3%` E2E; `1.94 s` settled) | Exposed after AR | `torch.load` CPU unpickling/faults (`DAC` GPU convs only `~0.09 s`) |
| **FP8 Blockwise Dequantization (`GPU`)** | `fp8->bf16` + scale `mul` | **`~2.57 s`** *(instrumented `torch_profile`)* | Partially overlapped in AR miss; **exposed in PF & hits** | `36,033` unfused `dequantize_fp8_blockwise` calls creating BF16 temporaries |
| **Pageable H2D Copies (`GPU`)** | Unpinned `.to(device)` | **`1.885 s`** *(instrumented `torch_profile`)* | Exposed / serializes dense & DAC loads | `1,033` transfers use pageable staging (`_get_dense_gpu` / `codec`) |
| **Pinned Expert H2D DMA (`copy_stream`)** | Async PCIe Gen3 x4 | `11.361 s` (`2.735 GB/s` AR) | **Mostly overlapped** with NVMe/CPU | `copy_stream` overlaps cleanly except `~1 ms` on last miss/layer |
| **D2D Cache Admissions** | `Comb17` `maybe_admit` | **`0.198 s`** (`0.107 s` PF + `0.091 s` AR) | Negligible (`<0.5%` E2E) | Well worth saving `786 ms` AR H2D (`Exp 22.4B`) |

---

## 8. Final Engineering Assessment & Ranked Roadmap

### Direct Answers to Section 9 Questions

1. **Gen3 x2 vs. Gen3 x4:** **GPU runs at Gen3 x4** (`00:1c.0 -> 01:00.0`, `2.735 GB/s` H2D); **NVMe runs at Gen3 x2** (`10000:e0:1d.0 -> e1:00.0`, `~950 MB/s`) because PCH Root Port `#9` has `max_link_width = 2`.
2. **Shared upstream PCIe bottleneck?** Both sit on Intel 500-Series PCH root ports, **not currently saturated** upstream (`~0.95 GB/s` NVMe + `~1.0–1.4 GB/s` avg H2D; NVMe sustains `~950 MB/s` even when H2D is idle).
3. **% E2E attributable to exposed I/O waiting:** **`~46.4%` of E2E** (`19.19 s / 41.36 s` under `10.2 GiB` session RAM: `14.31 s` MoE wait + `4.88 s` sync dense reads), or **`~36.7%`** under `12.3 GiB` clean session RAM (`Exp 23.0`).
4. **Can async I/O materially reduce AR waiting?** **Intra-layer thread scaling alone cannot** (`ar_bb` already hits `2.98/4.0` concurrency over at most `<=8` post-router misses). **Yes** for *inter-layer speculative prefetch (`L->L+1`)* and *overlapped async dense prefill* (`4.88 s` -> hidden behind MoE I/O!).
5. **Is the current H2D pipeline sufficiently overlapped?** Pinned MoE H2D (`9,640` copies, `0` pinned stalls) is well overlapped on `copy_stream`, **except** `1,033` dense/DAC **pageable** H2D transfers (`1.885 s`) and `ar_top_idx_sync_s` (`1.21–1.67 s` GPU->CPU syncs) are not overlapped.
6. **Which CPU tasks should move to C++?** (a) Lock-free C++ `preadv` pool + coalesced `3 MiB` expert reads (`6 -> 1` syscall/expert, `0` backward seeks vs `29,200`, eliminating Python `Future`/`wait` churn); (b) **C++ `AudioDecoder` forward + backbone AR dispatch loop** (`3.23 s` AD wall / `4.77 s` `F.linear` self-time / `297k` Python CUDA launches).
7. **Which GPU operations are credible custom CUDA kernel candidates?** **Fused FP8 (`E4M3`) blockwise dequantize + SwiGLU dual-GEMV/GEMM** (`~2.57 s` dequant GPU time + `126k` `empty_strided` / `36k` `mul`), plus **CUDA Graph / fused GatedDeltaNet step** for `seq_len == 1` (`ar_bb`).
8. **Highest-value next experiment:** **Experiment 23.1B — Async Dense Prefill + Coalesced Expert Weight Reads (`3 MiB` single `preadv`, preloaded `7.5 MiB` global scales) + Pinned Staging for Dense H2D.**

### Ranked Optimization Roadmap (Experiments 23.1B, 23.2, 24, 25)

| Rank | Experiment / Target | Bounded E2E Potential | Evidence Confidence | Complexity | VRAM / RAM Cost | Correctness Risk |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Exp 23.1B:** Async `read_tensor_cpu` prefill overlap + coalesced 1-`preadv` weights + preloaded `7.5 MiB` scales + pinned dense staging *(Targets `4.88 s` sync reads + `1.89 s` pageable H2D + `5/6` syscalls)* | **`~1.5–3.0 s`** | **High** | Low–Medium | `0` VRAM / `+7.5 MiB` RAM *(or temporary pinned)* | Very Low *(exact tensor equivalence)* |
| **2** | **Exp 23.2:** VRAM `cache_cap` tuning into `256.8 MiB` unused headroom (`160 -> ~240` slots) + speculative `L->L+1` AR prefetch *(Targets `6.1–12.1 s` `ar_expert_io_wait_s`)* | **`~1.0–2.5 s`** *(largest under tight RAM)* | **High** | Medium | `+240 MiB` VRAM *(within `3,788.8` guard)* / `0` RAM | Low *(cache parity invariants)* |
| **3** | **Exp 24:** C++ / LibTorch Native Runtime (`preadv` pool + `AudioDecoder` C++ MTP + AR layer dispatch) *(Targets `3.23 s` AD + `~1.6–2.0 s` Python dispatch/`Future` overhead)* | **`~1.0–2.2 s`** | **Medium–High** | High (C++/pybind11) | `0` VRAM / minimal RAM | Medium *(FFI / state parity)* |
| **4** | **Exp 25:** Custom CUDA Kernels (Fused FP8 E4M3 blockwise dequant+SwiGLU/GEMV + fused GDN + CUDA Graphs) *(Targets `~2.57 s` dequant GPU + `~0.5–1.0 s` launches; larger gain AFTER Exp 23.1B/23.2 reduce I/O starvation)* | **`~0.8–1.8 s`** *(pre-I/O fix)* → **`~2.5 s`** *(post-I/O fix)* | **Medium–High** | High (CUDA/PTX) | Saves temporary BF16 VRAM (`0` net cost) | Medium–High *(FP8 rounding/numerical tolerances)* |

*(Note: Estimated E2E savings above are conservative non-additive bounds accounting for existing I/O–compute overlap measured in `mode_cuda_events` and `mode_io_trace`.)*
