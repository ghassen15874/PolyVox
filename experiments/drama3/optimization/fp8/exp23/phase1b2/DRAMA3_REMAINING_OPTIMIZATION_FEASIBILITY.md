# Drama 3 — Remaining Optimization Feasibility Audit & Decision Matrix

**Date:** 2026-12-09  
**Audit Type:** Strictly **READ-ONLY** Engineering Feasibility Assessment (no implementations or benchmarks executed outside Exp 23.1B-2)  
**Target Platform:** Lenovo Laptop — Intel Core i5-11320H (`4` cores / `8` threads, `{0,1,2,3}` pinned), `15,778.85 MiB` DDR4 RAM, NVIDIA RTX 3050 Mobile (`sm_86`, `4,096 MiB` total / `3,897.50 MiB` CUDA / `3,788.80 MiB` safety guard), Intel SSD 670p `512 GB` NVMe (`INTEL SSDPEKNW512GZL`, `PCIe Gen3 x2` via VMD RP `#9`, `max_hw_sectors_kb = 128`).  
**Baseline Production State:** `Comb17` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `SHA256: 047b1be...6157`, `cache_cap = 160` / `480.12 MiB` pool, `31.17–32.24 s` clean E2E on `ref_hello29` vs. `144.31 s` initial Config B = **`4.5×–4.6×`** cumulative speedup).

---

## Part C — Hardware-Grounded Read-Only Feasibility Analysis

### 1. Experiment 23.1B-3 — Pinned Dense H2D (`1,033` pageable copies, `1,884.9 ms` profiled CUDA time)

- **Exact Sources of Pageable H2D:**
  1. **Backbone Prefill Dense Tensors (`_get_dense_gpu` in `PromotedDrama3Engine`):** `611` tensors totaling **`2,729.86 MiB`** across `L0..L39` (`370` attention/norm tensors = `2,449.55 MiB`; `240` post-attn/gate/shared-expert tensors = `280.31 MiB`; `1` final `norm.weight` = `0.004 MiB`). Each tensor is read once via `read_tensor_cpu()` into a freshly allocated pageable CPU tensor and transferred once via `t_cpu.to(self.device)`.
  2. **Engine Init Constants:** `2` tensors (`lm_head_cand` `16.00 MiB` + `codebook_embeddings` `160.00 MiB` = `176.00 MiB`).
  3. **Modded-DAC Loader (`load_drama3_codec_exp9`):** `331` persistent quantizer+decoder tensors+buffers totaling **`1,279.9 MiB`** (`experiment9_report.md`), transferred once via `codec.to(dev)` in `0.6354 s` warm mean (`0.6688 s` cold) = `~1.97 GB/s`, plus `1` `codes_cpu.to(device)` (`~2 KB`) and small per-step activation scalars/KV metadata.
- **Why the Profiled `1,884.9 ms` Is Not Purely Exposed Savings:**
  1. **`t_cpu.pin_memory()` Trap:** Calling PyTorch `pin_memory()` on `2.73 GiB + 1.28 GiB = 4.01 GiB` of dense weights dynamically *allocates* pinned OS pages and performs an extra CPU `memcpy` inside a tight `15.78 GiB` host where `MemAvailable` during Prefill already triggers `~4.3–4.6M` `kswapd` page reclaims. Allocating multi-hundred-MiB non-swappable pinned pages directly risks `pswpout > 0` regressions.
  2. **Bus-Band & NVMe Contention:** At `2.735 GB/s` pinned DMA ceiling (measured in Exp 23.1A), transferring `2,729.86 MiB` (`pf_bb`) + `1,279.9 MiB` (`DAC`) still takes **`1.43 s` minimum** (`974 ms + 457 ms`), versus `~1.88 s` pageable = **`~0.45 s` theoretical raw DMA difference** across the entire run. Moreover, `_get_dense_gpu()` runs inside `pf_bb` where the `4` I/O workers (`3.935 / 4.0`) already saturate the Gen3 x2 NVMe link (`8.59 GiB` MoE experts) and overlap subsequent attention/MLP compute, while `codec.to(dev)` (`0.635 s` @ `1.97 GB/s` vs `0.457 s` @ `2.74 GB/s`) caps DAC-side gain at **`<= 0.18 s`**.
- **Assessment:** **Dynamic `pin_memory()` MUST BE SKIPPED** (high RAM/swap risk, likely negative net E2E). Only a tiny pre-allocated reusable pinned staging buffer (`e.g. 16–32 MiB`) feeding `pf_bb` `>=1 MiB` dense tensors in chunks could test safely without extra RAM, with a realistic E2E ceiling of only **`~0.2–0.5 s`** (hypothesis). **`SMALL CONTROLLED TEST` only if pursuing micro-gains; otherwise `SKIP`.**

---

### 2. Experiment 23.1B-4 — Global Scale Preloading (`10,240 × 768 B = 7.50 MiB`)

- **Measured Reality (Exp 23.1A & Exp 23.1B-2 `diag_syscalls`):**
  - Total FP8 expert scale size across the entire `40`-layer model is only **`7.50 MiB`** (`10,240 × 3 × 256 B`).
  - Under Production `Comb17`, worker threads issue `29,385` `os.preadv` scale calls totaling **`0.2346 s` cumulative thread time** (`~59 ms` wall across `4` workers; `p50 = 1.63 us`, `mean = 7.98 us`). Under Exp 23.1B-2 `Coalesced`, this drops further to `10,105` calls totaling **`0.2022 s` cumulative (`~51 ms` wall)**.
  - Median `1.63–4.70 us` proves **`~98%+` of scale reads are already served directly from Linux page cache in RAM**, never hitting NVMe flash; only `p99` (`105–282 us`) touches storage cold-page fetches.
- **Assessment:** Eliminating `100%` of runtime scale syscalls yields at most **`~0.03–0.05 s`** E2E (less init time to pre-fault/preload scales across all `14` shards into `~10–15 MiB` Python/tensor structures). **Verdict: `NOT WORTH PURSUING`.**

---

### 3. C++ Runtime & I/O Architecture (`preadv` Queue + Dispatch Overhead)

- **Measured Costs in Exp 23.1A:**
  - Worker pool (`ThreadPoolExecutor` + `FIRST_COMPLETED` + lockless `timed_worker`): `cpu_profile` shows `12.6 s` CPU time across `4` workers (`20.1 s` blocking inside `os.preadv`), meaning Python queue/lock/future bookkeeping is only **`~0.3–0.6 s` wall**, while Exp 23.1B-2 `Coalesced` already recovered **`+0.223 s`** of that VFS/worker round-trip overhead without leaving Python.
  - `ar_top_idx_sync_s` (`top_idx.tolist()`, `1.21–1.67 s` in Exp 23.1A) is **GPU stream synchronization waiting for dense attention + router GEMV completion** on CUDA before knowing which `k=8` experts to fetch — moving `.tolist()` to C++ cannot make the GPU finish attention/router earlier.
  - Full C++ re-implementation of `AudioDecoder` dispatch + AR backbone loop could shave some of the host launch gaps among `297,889` `cudaLaunchKernel` calls (`~0.3–0.7 s` hypothesis).
- **Assessment:** High engineering/maintenance complexity for **`~0.3–0.8 s`** uncertain gain while leaving the dominant `~17–20 s` NVMe + H2D physical transfer wall completely untouched. **Verdict: `SKIP`.**

---

### 4. Async NVMe I/O (`io_uring` / `libaio` vs. `4`-Thread `os.preadv`)

- **Measured Saturation:** `Exp 23.1A` & `Exp 23.1B-2` prove the `4`-thread `os.preadv` ring already drives `INTEL SSDPEKNW512GZL` (hardware-capped at **`PCIe Gen3 x2`**, `max_hw_sectors_kb = 128`) at **`948–968 MB/s`** (`avg_qd = 3.82–3.98`, `pf_bb` worker busyness **`95.9% = 3.935 / 4.0`**) with **`0` pinned-buffer starvation events**.
- **Assessment:** `io_uring` avoids thread wakeups and batches submissions, but the NVMe controller and `Gen3 x2` root port (`max ~1.6 GB/s` sequential / `~970 MB/s` scattered) are already the physical bottleneck once `2`-`preadv` coalescing trims `65.7%` of syscalls. Remaining `io_uring` ceiling is **`~0.05–0.15 s`** at high kernel/security/debugging complexity. **Verdict: `NOT WORTH PURSUING`.**

---

### 5. CUDA & GPU Optimization (`FP8 Dequant`, `GEMV/GEMM`, `CUDA Graphs`)

- **Empirical Ground Truth (`Exp 3` & `Exp 23.1A`):**
  1. **RTX 3050 (`sm_86`) Lacks Native FP8 Tensor Cores (`fp8e4nv` is `sm_89+`):** Triton `triton_fp8_expert_mlp_m1` (`Exp 3`) accelerated standalone compute `5.29×` (`98.36 -> 18.60 ms / 320 experts`), cutting enqueue overhead `488 -> 48.8 ms/frame`, **yet made E2E slower (`48.06 s` vs `42.02 s` `Step 3D-A`, `0.819 vs 0.753 s/f`)** because subtle FP32-vs-BF16 accumulation drift altered MoE router choices onto colder NVMe experts (`317.8` vs `250.8 MiB/frame`), exploding NVMe reads!
  2. **Overlap Masks GPU Compute:** In `Exp 23.1A`, `~2.57 s` GPU FP8 dequantization (`36,033` calls) and `1.29 s` GPU `aten::mm` run in `BF16` asynchronously behind `11.36 s` pinned H2D DMA (`2.735 GB/s`) + `5.8–12.1 s` AR NVMe `io_wait`. Speeding up expert compute while keeping exact `BF16` rounding only recovers unhidden Prefill/cached-AR compute (**`~0.3–0.8 s` ceiling** hypothesis) while risking bit-parity failure if scale multiplication changes.
  3. **CUDA Graphs Incompatibility:** The AR backbone branches every layer (`L0..L39`) dynamically on runtime MoE router outputs (`top_idx`), variable per-layer cache hit/miss counts (`0..8`), dynamic `direct_copy_kernel` admissions, and growing KV-cache slices. Capturing static graphs would require padding all `8` experts and disabling conditional hit/miss skipping (`8×` wasted compute/H2D) and violating the `3,788.8 MiB` VRAM guard (`256.8 MiB` headroom).
- **Assessment:** **FP8/GEMV fusion = `NOT WORTH PURSUING`**, **CUDA Graphs = `NOT WORTH PURSUING`**, **Kernel Launch / Python dispatch reduction = `SKIP`**.

---

### 6. `AudioDecoder` & CPU Runtime

- **Empirical Ground Truth (`Exp 10`, `Exp 12`, `Exp 13`, `Exp 23.1A`):**
  - `AudioDecoder` runs `29` times in AR (`3.23 s` total = `~98.7 ms/frame` wall in `Exp 23.1A`), streaming `1,964.00 MiB` (`87` linear layers, `192` total tensors = `2,332.27 MiB`) on CPU across `{0,1,2,3}`.
  - **`Exp 10` (INT8 Weight-Only):** Broke token parity (`138/261`, diverged at Frame 0).
  - **`Exp 12` (GPU Offload):** Physically impossible within `3,897.50 MiB` VRAM alongside the `2,729.87 MiB` backbone + `480.12 MiB` `Comb17` expert cache (`256.8 MiB` guard headroom).
  - **`Exp 13` (DDR4 RAM-Locality & C++ AVX-512 Roofline):** Measured PyTorch BF16 linear floor at `61.35–71.14 ms/frame` vs raw C++ AVX-512 pointer ceiling of **`61.60–62.93 ms/frame`** — **`89%–100%` of i5-11320H DDR4 memory bandwidth (`~30–33 GB/s`) is already utilized** (`99.85%` CPU utilization on `4` cores, `0` major faults). The extra `~28 ms/f` (`~0.8 s` total) in full E2E runs is shared DDR4/PCIe bus contention and power/thermal scaling during concurrent GPU/NVMe AR steps.
- **Assessment:** Mathematically & hardware-bandwidth-bound at `~3.0–3.2 s`. **Verdict: `NOT WORTH PURSUING`.**

---

### 7. Memory/Cache Architecture & Hardware Limits

- **Comb17 Cache Saturation (`cap = 160` / `480.12 MiB`):** Adaptive hybrid LFU (`0,2,4,6` at `fcap=4`) + LRU (`L32..L39`, quota `8`) achieves **`2,371` AR hits (`25.55%`)** on `Hello world!` with `0` extra VRAM, retaining `256.8 MiB` safety headroom under the `3,788.8 MiB` guard. `Exp 21A-R` proved expanding capacity to `cap = 216` drops guard headroom to `88.8 MiB` (`INSUFFICIENT EVIDENCE`, rejected for promotion). Further policy tweaks at `cap = 160` have **`< 0.2 s`** residual headroom vs offline Belady/oracle bounds.
- **True Remaining Physical Bottleneck:** Not CPU code — it is the **15.78 GiB Host RAM vs. 38.65 GiB Model Footprint (`kswapd` Page-Cache Thrashing) + PCIe Gen3 x2 NVMe (`950–968 MB/s`)**:
  - Clean `Exp 23.1B-2` runs still read **`16,767–16,781 MiB` physically from NVMe** and reclaim **`~4.3M` file-cache pages via `kswapd`** per `31.2 s` generation, because `~10.4 GiB` available page cache cannot retain the active `~13.5–16.8 GiB` working set. On a `32 GiB` host or a `Gen3 x4 / Gen4` NVMe slot, `ar_expert_io_wait_s` (`5.4–6.1 s`) and much of `pf_io_wait` (`1.6 s`) would collapse **without changing a single line of model code**.

---

## Part D — Consolidated Decision Matrix & Project Viability Assessment

### Consolidated 10-Column Optimization Decision Matrix

*(All E2E estimates are explicitly marked **[Hypothesis]** unless grounded in direct Exp 23.1B-2 / Exp 3 measurements on this machine.)*

| 1. Optimization | 2. Existing Evidence | 3. Actual Bottleneck Addressed | 4. Est. E2E Potential *(Hypothesis)* | 5. Impl. Complexity | 6. RAM Impact | 7. VRAM Impact | 8. Correctness Risk | 9. Benchmark Cost | 10. Recommendation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **23.1B-2 Expert Read Coalescing** | **Executed Exp 23.1B-2:** `6/6` wins, `58,695->20,135` syscalls, `+0.2227 s` med (`+0.71%`) | Intra-expert VFS/block syscall & backward seek overhead | **`+0.22 s` measured** (`+0.13..+0.34 s` 95% CI) | Low (`~40 LoC`, Python `preadv`) | `0 MiB` | `0 MiB` | **Zero** (`40/40` layers & `319/319` WAV verified) | Already Paid | **SKIP** standalone promotion (`<0.5s`); safe optional bundle |
| **23.1B-3 Pinned Dense H2D** | **Exp 23.1A + Exp 9:** `1,033` pageable copies (`1,885 ms` CUDA; `2.73 GiB pf_bb` + `1.28 GiB DAC`) | Pageable `t.to(cuda)` bounce buffering (`~1.9 -> 2.7 GB/s`) | **`+0.20–0.50 s`** *[Hyp.]* *(negative if dynamic `pin_memory` swaps!)* | Medium (`16–32 MiB` reusable pool needed) | `0–32 MiB` *(or `+2.7–4 GiB` unsafe)* | `0 MiB` | Low | Low (`1` AB/BA suite) | **SMALL CONTROLLED TEST** *(only via tiny reusable pool)* or **SKIP** |
| **23.1B-4 Global Scale Preloading** | **Exp 23.1A + 23.1B-2 `diag`:** `29,385->10,105` calls = **`202–235 ms` cumulative (`~51–59 ms` wall)**, `p50=1.6–4.7 us` | Tiny scale `preadv` syscalls (`98%+` already page-cached) | **`+0.03–0.05 s`** *[Hyp.]* | Low | `+10–15 MiB` | `0 MiB` | Low | Low | **NOT WORTH PURSUING** |
| **Native C++ I/O Worker Queue** | **Exp 23.1A `cpu_profile`:** `20.1 s` blocked in `preadv`, `12.6 s` worker CPU (`4` workers) | Python `ThreadPoolExecutor` & `Future` lock/wake overhead | **`+0.15–0.40 s`** *[Hyp.]* *(overlap-masked)* | High (C++/pybind11 extension) | `0 MiB` | `0 MiB` | Medium (lifecycle/fault cleanup) | Medium | **SKIP** |
| **Async NVMe I/O (`io_uring` / `libaio`)** | **Exp 23.1A / 23.1B-2:** `4` threads already at **`948–968 MB/s`**, `qd=3.88–3.98`, Gen3 x2 `max_hw_sectors=128` | Kernel thread wakeup latency at hardware saturation | **`+0.05–0.15 s`** *[Hyp.]* | High (C++/liburing, ABI/perms) | Low | `0 MiB` | Medium-High | Medium | **NOT WORTH PURSUING** |
| **FP8 Dequantization CUDA Fusion** | **Exp 3 + Exp 23.1A:** Triton `5.29×` kernel speedup **worsened E2E (`48.06 s` vs `42.02 s`)**; `2.57 s` GPU dequant largely hidden | `torch.mul` + `.to(bf16)` temporary writes (`36k` calls) | **`+0.10–0.40 s`** *[Hyp.]* *(if BF16 exact; `sm_86` lacks FP8 TC)* | High (Custom PTX/CUDA, exact BF16 parity) | `0 MiB` | `0` to `small` | **High** (Exp 3 router drift) | Medium | **NOT WORTH PURSUING** |
| **GEMV/GEMM Fusion** | **Exp 3 (`sm_86`) + Exp 23.1A:** `1.29 s` total GPU `aten::mm`; `11.36 s` H2D + NVMe dominates | Small-batch MoE/dense GEMV launch & shared mem loads | **`+0.10–0.30 s`** *[Hyp.]* | Very High (Custom Ampere kernels) | `0 MiB` | `0 MiB` | High (numerical drift) | High | **NOT WORTH PURSUING** |
| **`AudioDecoder` Optimization** | **Exp 10, 12, 13:** `61.4–71.1 ms/f` vs `61.6–62.9 ms/f` AVX-512 floor (`89–100%` DDR4 BW); INT8 failed parity; GPU OOM | `1,964 MiB` `87`-linear DDR4 bandwidth (`30–33 GB/s`) | **`+0.05–0.25 s`** *[Hyp.]* | High (C++ runtime / tiling) | `0 MiB` | Blocked (`4 GiB`) | Medium | Medium | **NOT WORTH PURSUING** |
| **CUDA Graphs** | **Exp 23.1A:** Dynamic MoE hit/miss `0..8`, conditional admits, `256.8 MiB` VRAM headroom | Kernel launch latency (`297,889` launches / `1.62 s` GPU side) | **`<= 0.00 s`** *(net negative with dynamic padding/headroom)* | Very High | `0 MiB` | **Exceeds `4 GiB` guard** | High | High | **NOT WORTH PURSUING** |
| **Python Dispatch Reduction** | **Exp 23.1A:** `1.62 s` `cudaLaunchKernel`, `3.32 s` sync, CPU AR loop across `29` frames | Host-side Python op overhead between tiny GPU ops | **`+0.25–0.65 s`** *[Hyp.]* | High (C++ forward loop rewrite) | `0 MiB` | `0 MiB` | Medium | Medium | **SKIP** |
| **Cache Policy Improvements** | **Exp 22.1–22.9 + Exp 21A-R:** `Comb17` @ `cap=160` (`2,371` hits); `cap=216` failed safe revalidation (`88.8 MiB` headroom) | Layer-wise expert miss rate at fixed `480.12 MiB` pool | **`+0.05–0.20 s`** *[Hyp.]* *(policy already saturated)* | Low-Medium | `0 MiB` | `0 MiB` *(cap fixed)* | Low | High (needs multi-workload AB/BA) | **NOT WORTH PURSUING** |
| **Memory Management (Host Page Cache)** | **Exp 23.0 (`+1.76 s` / `+3.15 s` sessions) + Exp 23.1B-2 (`16.8 GiB` reads, `4.3M` `kswapd`)** | `15.78 GiB` host RAM cannot hold `17+ GiB` active working set | **`+2.0–4.5 s` via HW `32 GiB` RAM**; **`+0.0–0.3 s` SW** *[Hyp.]* | N/A (`HW`); High (`SW` mmap hints fragile) | Host HW limit | `0 MiB` | Low | Low | **NOT WORTH PURSUING** in SW *(addressed by `32 GiB` RAM / isolation)* |
| **CPU/GPU Scheduling (`S4_A`, `OOO_W4`, `23.1B-1`)** | **Exp 15, 16 Accepted (`S4_A + OOO_W4`); Exp 23.1B-1 Failed (`+0.028 s PF`, `CI` straddles `0`)** | Inter-stage I/O overlap (`95.9%` worker util already) | **`+0.00–0.15 s`** *[Hyp.]* | Medium | `0 MiB` | `0 MiB` | Low | Medium | **NOT WORTH PURSUING** *(already saturated by `S4_A` + `OOO_W4`)* |

---

### Explicit Answers to the Five Project Viability Assessment Questions

1. **Are there still credible optimization opportunities on this hardware?**
   **Very few — and none capable of large (`>1 s`) speedups in software alone.** The Drama 3 runtime on this laptop has already achieved a **`4.5×–4.6×` speedup** (`144.31 s -> 31.17–32.24 s`), pushing the `PCIe Gen3 x2` NVMe link (`950–968 MB/s`), `4`-core DDR4 AVX-512 bandwidth (`89–100%` of ceiling during AudioDecoder), and `4 GiB` RTX 3050 VRAM (`3,532 / 3,788.8 MiB`) to their physical limits.

2. **Which opportunities have the strongest measured evidence?**
   - **Exp 23.1B-2 Expert Read Coalescing (Executed here):** Strongest verified positive result left in the pipeline (`6 / 6` paired wins, `+0.2227 s` / `+0.71%`, `-65.7%` syscalls, `0` extra bytes/RAM/VRAM, `100%` parity), though below `+0.50 s` standalone promotion size.
   - **Exp 23.1B-3 Reusable-Pool Pinned Dense H2D (Hypothesized only):** The only remaining unexecuted software candidate with a plausible `~0.2–0.5 s` ceiling (`2,730 MiB` `pf_bb` + `1,280 MiB` `DAC` pageable transfers), and *only* if implemented via small reusable pinned staging buffers rather than dynamic `pin_memory()`.
   - **Host Memory / Hardware Isolation (`Exp 23.0`):** Keeping the host free of competing RAM consumers (`MemAvailable >= 12.5 GiB`, `pswpout = 0`) preserves **`2–5 s`** more E2E latency than any remaining kernel or Python micro-optimization.

3. **Which opportunities are likely to produce negligible E2E gains (or fail)?**
   - **`23.1B-4` Scale Preloading** (`~0.03–0.05 s`, already `98%+` page-cached in `1.6–4.7 us`), **`io_uring` / Async NVMe** (`~0.05–0.15 s`, Gen3 x2 `max_hw_sectors=128` already saturated), **AudioDecoder C++/INT8/GPU** (`Exp 10/12/13` failed parity or hit DDR4 ceiling), **CUDA Graphs** (`incompatible` with dynamic MoE branching & `256.8 MiB` VRAM margin), **FP8/GEMV Fusion on `sm_86`** (`Exp 3` empirically slower due to lack of FP8 tensor cores + router drift + H2D/NVMe masking), **further `cap=160` cache policy tuning** (`Comb17` near limit), and **`23.1B-1` Async Prefill** (empirically zero gain).

4. **Is the remaining work worth its implementation and testing cost?**
   **Mostly NO — except optionally bundling the already-verified Exp 23.1B-2 `Exp23CoalescedExpertEngine` (`+0.223 s`, `40 LoC`, `0` cost) or running a tightly capped `1`-shot test of reusable-pool `23.1B-3` pinned dense H2D if an extra `~0.3–0.5 s` is specifically desired.** Major C++ or custom CUDA rewrites would demand weeks of complexity and correctness risk for **`< 1 s` total (<3%)** combined E2E return while fighting physics (`Gen3 x2` NVMe + `16 GiB` RAM + `4 GiB` VRAM).

5. **Should we continue, narrow the project scope, or stop performance optimization?**
   **NARROW AND CONCLUDE performance optimization on this target machine.** Keep **Production `Comb17` + `S4_A` + `OOO_W4`** (`31.17–32.24 s` clean E2E, `4.5×–4.6×` speedup over Config B) as the validated software plateau on `16 GiB RAM / RTX 3050 4 GiB / Gen3 x2 NVMe`, optionally bundle `23.1B-2` coalescing (or optionally run one final `23.1B-3` reusable-pinned-buffer check only if explicitly authorized), and shift any future multi-second optimization work to **hardware-class upgrades** (`32 GiB` host RAM to eliminate `kswapd` file-cache thrashing during `16.8 GiB` AR reads, and `PCIe Gen3 x4 / Gen4` NVMe).
