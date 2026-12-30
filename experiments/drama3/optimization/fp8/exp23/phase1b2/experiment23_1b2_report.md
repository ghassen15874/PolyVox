# Experiment 23.1B-2 — Expert Read Coalescing Report

**Date:** 2026-12-09  
**Candidate Verdict:** **`SAFE & REPRODUCIBLE SMALL WIN (+0.2227 s / +0.71%, 6/6 PAIRS) — BELOW 0.50 s STANDALONE THRESHOLD; DO NOT PROMOTE AUTOMATICALLY`**  
**Artifact Directory:** [experiments/exp23/phase1b2/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/)  
**Candidate Source:** [exp23_1b2_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/exp23_1b2_candidate.py) (`Exp23CoalescedExpertEngine`, `SHA256: b722d4f70596f0d0130c2e0eef11e0a20e68cfb800518b8ac0b8acd7aa878649`)  
**Machine-Readable Results:** [experiment23_1b2_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/experiment23_1b2_results.json)  
**Production Protection Status:** Strictly unchanged — `Comb17` Production (`047b1be1...`), `S4_A` backup (`48cd0b13...`), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`e792743e...`), and [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d...`) verified byte-identical before and after.

---

## 1. Executive Summary

Experiment 23.1B-2 evaluated whether coalescing physically adjacent expert tensors in the safetensors shards reduces `os.preadv` syscall overhead and improves E2E latency without changing model outputs, cache policy (`Comb17`, `cache_cap = 160`), `io_workers = 4`, pinned pool (`24` slots), CPU affinity (`{0,1,2,3}`), or VRAM allocation.

1. **Phase 1 Layout Audit ([phase1_layout_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/phase1_layout_audit.json)):** Across all **`10,240 / 10,240` experts** (`40` layers × `256` experts) in all `14` model shards:
   - Weight tensors (`down`, `gate`, `up`) are **`100%` on the same shard and `100%` physically contiguous with `0` gap bytes** (`[0, 0]`) in exact physical order **`('d', 'g', 'u')`** (`3 × 1,048,576 B = 3,145,728 B`).
   - Scale tensors (`down_scale`, `gate_scale`, `up_scale`) are **`100%` on the same shard and `100%` physically contiguous with `0` gap bytes** (`[0, 0]`) in exact physical order **`('d', 'g', 'u')`** (`3 × 256 B = 768 B`).
   - Weights and scales sit in separate regions of each shard (`215,193,344 – 3,748,276,992 B` / `205 MiB – 3.49 GiB` apart), so weight and scale reads must remain separate.
2. **Phase 2 Candidate ([exp23_1b2_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/exp23_1b2_candidate.py)):** Subclasses `PromotedDrama3Engine` and validates contiguous `[d, g, u]` offsets at init, then replaces the `6` individual `os.preadv` calls per expert with **`2` scatter-gather `os.preadv` calls**:
   - `os.preadv(w_fd, [slot.mvs[2], slot.mvs[0], slot.mvs[1]], dw_off)` (`3,145,728 B`)
   - `os.preadv(s_fd, [slot.mvs[5], slot.mvs[3], slot.mvs[4]], ds_off)` (`768 B`)
   - **Zero** extra NVMe bytes read, **zero** temporary RAM allocations, **zero** extra CPU copies, and **zero** extra VRAM.
3. **Phase 3 Correctness & Safety (`100%` PASS):** `40 / 40` sampled experts (all `40` layers) matched `DirectSafetensorsReader` byte-for-byte; short weight and short scale `os.preadv` returns raised `IOError`; injected worker `IOError` during `generate()` propagated cleanly with **`24 / 24` pinned buffers restored** and **`cache_resident_after_close = 0`**; `2` repeated E2E runs (`31.0357 s`, `31.1581 s`) matched `319 / 319` tokens, `29` frames, natural EOS `248046`, WAV SHA-256 `4b5391...1d092`, zero thread leak (`threads_before = 1`, `threads_after = 1`), and identical post-close VRAM (`8.189 MiB` allocated).
4. **Phase 4 Controlled Paired Benchmark (`6 / 6` Wins for `Coalesced`):** After `15 s` readiness (`pswpout = 0`) and `4` excluded warmups, across `6` balanced `AB/BA` pairs (`audit_d2d = False`, `audit_events = False`, `pswpout = 0` and `VmSwap = 0.0 MiB` on all `12 / 12` measured runs):
   - **`Comb17` (Prod):** E2E median **`31.4411 s`** (`mean 31.4272 s`, `std 0.1003 s`), Prefill `12.6248 s`, AR `16.8901 s`, DAC+Tail `1.9284 s`.
   - **`Coalesced` (Cand):** E2E median **`31.1717 s`** (`mean 31.1993 s`, `std 0.1230 s`), Prefill `12.5659 s`, AR `16.7368 s`, DAC+Tail `1.8895 s`.
   - **Paired Gain (`Comb17 - Coalesced`):** **`6 / 6` wins (`100%`)**, E2E median gain **`+0.2227 s` (`+0.71%`)**, mean **`+0.2279 s` (`std 0.1463 s`)**, 95% bootstrap CI **`[+0.1263, +0.3364] s`** (mean) / **`[+0.0833, +0.3777] s`** (median). AR stage median gain was **`+0.1362 s`** (`95% CI [+0.1272, +0.1731] s` mean), with `ar_io_wait_s` dropping by **`+0.3346 s`** (`5.7691 -> 5.4299 s`).
5. **Separate Syscall Diagnostic ([diag_syscall_Comb17.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/diag_syscall_Comb17.json) vs. [diag_syscall_Coalesced.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/diag_syscall_Coalesced.json)):** Cut total expert `os.preadv` syscalls **`58,695 -> 20,135` (`-38,560` / `-65.7%`)** while keeping physical NVMe reads unchanged (`16,546.65` vs `16,560.70 MiB`, `+0.08%`). Because `/sys/block/nvme0n1/queue/max_hw_sectors_kb = 128`, Linux's NVMe block layer still splits each `3 MiB` `preadv` into `24 × 128 KiB` hardware transfers, which is why the improvement is real and repeatable (`+0.22 s`) yet modest rather than transformative (`>0.5 s`).

---

## 2. Phase 1 — Read-Only Layout & Dependency Audit

Inspected `DirectSafetensorsReader.expert_locs` across all `14` model shards (`model-00001`..`model-00014` in `models/drama-3/`):

- **Total experts verified:** `10,240` (`layers 0..39`, `experts 0..255`).
- **Logical vs. Physical Tensor Order:** Caller code slices `gate` (`gw`), `up` (`uw`), `down` (`dw`) and `gs`, `us`, `ds` into `slot.mvs[0..5]`. On disk inside safetensors, **all `10,240` experts** store `down` → `gate` → `up` contiguously (`dw_end == gw_start` and `gw_end == uw_start`, gap `[0, 0]`) for weights (`3 × 1,048,576 = 3,145,728 B`) and `down_scale` → `gate_scale` → `up_scale` contiguously (`ds_end == gs_start` and `gs_end == us_start`, gap `[0, 0]`) for scales (`3 × 256 = 768 B`).
- **Example (`L0_E0`, `model-00001-of-00015.safetensors`, `fd=4`):**
  - Scales: `ds=[4, 431784, 256]`, `gs=[4, 432040, 256]`, `us=[4, 432296, 256]` (contiguous `431,784 .. 432,552`).
  - Weights: `dw=[4, 1252268840, 1048576]`, `gw=[4, 1253317416, 1048576]`, `uw=[4, 1254365992, 1048576]` (contiguous `1,252,268,840 .. 1,255,414,568`).
- **Why this works with `ExpertPinnedSlot` without copies:** POSIX `os.preadv(fd, iovecs, offset)` fills non-contiguous user buffers (`[mvs[2], mvs[0], mvs[1]]`) directly from sequential file offsets `[dw, gw, uw]` inside a single kernel syscall, leaving each tensor's `slot.mvs[i]`, shape, dtype, alignment, FP8 scale mapping, and `Future` lifetime identical to `DirectSafetensorsReader`.

---

## 3. Phase 3 — Correctness, Fault-Injection & Parity Results

Sources: [phase3_fault_and_bytes.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/phase3_fault_and_bytes.json), [phase3_parity_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/phase3_parity_results.json), [phase3.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/phase3.log).

| Check | Outcome | Measured Result |
| :--- | :---: | :--- |
| Tensor-byte equality vs `DirectSafetensorsReader` | **PASS** | `40 / 40` layers (`L0..L39`) bit-exact (`torch.equal`) across all `6` tensors (`gw, uw, dw, gs, us, ds`) |
| Short weight `os.preadv` partial-read error check | **PASS** | Raised `IOError` (`short_weight_preadv_caught = true`) |
| Short scale `os.preadv` partial-read error check | **PASS** | Raised `IOError` (`short_scale_preadv_caught = true`) |
| Worker exception propagation + resource cleanup | **PASS** | `worker_fault_propagated = true`, `24 / 24` pinned buffers restored before close, `cache_resident_after_close = 0` |
| Repeated E2E parity (Run 1 / Run 2) | **PASS** | `319 / 319` tokens, `29` frames, natural EOS `248046`, exact WAV SHA-256 `4b53910a...ca11d092` (`31.0357 s`, `31.1581 s`) |
| Thread & VRAM leak check across repeated runs | **PASS** | `threads_before = 1`, `threads_after = 1` on both runs; `post_close_alloc_mib = 8.189 MiB` identically (`reserved = 24.0 / 26.0 MiB`) |

---

## 4. Phase 4 — Controlled Benchmark (`Comb17` vs `Coalesced`)

### 4.1 Readiness, Warmups & Paired Ordering

- **Host readiness (15 s):** `MemAvailable = 12,649.94 -> 12,548.64 MiB`, `pswpout = 0`.
- **Excluded warmups (`4` runs):** `warmup_01_Comb17 = 32.0234 s`, `warmup_02_Coalesced = 31.3377 s`, `warmup_03_Comb17 = 31.3693 s`, `warmup_04_Coalesced = 31.1591 s` (all `pswpout = 0`, `VmSwap = 0.0 MiB`, `319/319` exact WAV parity).
- **Measured runs (`6` pairs, balanced `AB / BA / BA / AB / AB / BA`):** `audit_d2d = False`, `audit_events = False`, `Hello world!`, `seed = 42`, `max_new_frames = 200`. Every single run (`12 / 12`) passed `319/319` tokens, `29` frames, natural EOS `248046`, exact WAV SHA-256, `resident_after_close = 0`, `pswpout = 0`, `VmSwap = 0.0 MiB`, `peak_ar_alloc_mib = 3,493.24 MiB`, `peak_ar_reserved_mib = 3,532.0 MiB`, and `guard_headroom_mib = 256.8 MiB`.

### 4.2 Per-Pair Results (`Comb17 - Coalesced`)

| Pair | Order | `Comb17` E2E (`s`) | `Coalesced` E2E (`s`) | **E2E Gain (`s`)** | Prefill Gain (`s`) | AR Gain (`s`) | DAC+Tail Gain (`s`) | `ar_io_wait` Gain (`s`) | `Comb17` / `Coalesced` NVMe (`MiB`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `AB` | `31.5540` | `31.4162` | **`+0.1378`** | `+0.0350` | `+0.1391` | `-0.0363` | `+0.3771` | `16,776.3 / 16,826.8` *(pgmaj `152 / 4,620`)* |
| **2** | `BA` | `31.4539` | `31.1300` | **`+0.3239`** | `+0.1292` | `+0.1748` | `+0.0199` | `+0.3265` | `16,770.0 / 16,795.4` |
| **3** | `BA` | `31.4283` | `31.1207` | **`+0.3076`** | `+0.1257` | `+0.1334` | `+0.0485` | `+0.3426` | `16,764.8 / 16,781.7` |
| **4** | `AB` | `31.5056` | `31.0742` | **`+0.4314`** | `+0.1875` | `+0.1984` | `+0.0455` | `+0.3574` | `16,768.9 / 16,779.8` |
| **5** | `AB` | `31.3019` | `31.2134` | **`+0.0885`** | `-0.0804` | `+0.1157` | `+0.0534` | `+0.3161` | `16,758.2 / 16,773.6` |
| **6** | `BA` | `31.3193` | `31.2412` | **`+0.0781`** | `-0.0847` | `+0.1296` | `+0.0333` | `+0.2374` | `16,750.9 / 16,773.3` |

### 4.3 Summary Statistics & Resource Telemetry

| Metric | `Comb17` (Prod) | `Coalesced` (Cand) | Paired Delta / Notes |
| :--- | :---: | :---: | :--- |
| **E2E Median / Mean (`std`)** | `31.4411 s` / `31.4272 s` (`0.1003 s`) | **`31.1717 s`** / **`31.1993 s`** (`0.1230 s`) | **`+0.2227 s` (`+0.71%`) median**, **`+0.2279 s` (`std 0.1463 s`) mean**; **`6 / 6` wins**; 95% CI **`[+0.1263, +0.3364] s`** mean / `[+0.0833, +0.3777] s` median |
| **Prefill Median** | `12.6248 s` | `12.5659 s` | `+0.0804 s` median (`95% CI [-0.0290, +0.1324] s` mean — noisy) |
| **AR Decode Median** | `16.8901 s` | **`16.7368 s`** | **`+0.1362 s` median** (`95% CI [+0.1272, +0.1731] s` mean — strictly positive all `6/6` pairs) |
| **DAC + Tail Median** | `1.9284 s` | `1.8895 s` | `+0.0394 s` median |
| **`pf_io_wait` / `ar_io_wait` Median** | `1.6580 s` / `5.7691 s` | `1.5975 s` / **`5.4299 s`** | **`ar_io_wait` `+0.3346 s`** (`all 6/6` pairs faster by `+0.2374..+0.3771 s`) |
| **NVMe Physical Reads / BW** | `16,766.81 MiB` @ `947.92 MB/s` | `16,780.73 MiB` @ **`968.12 MB/s`** | `+13.9 MiB` (`+0.08%`), **`+20.2 MB/s` (`+2.1%`)** effective throughput; `avg_qd = 3.82–3.85 -> 3.86–3.98` |
| **CPU Util / Vol Ctxt Sw / Proc CPU** | `25.96%` / `40,342.5` / `50.5097 s` | `26.16%` / **`38,749.0`** / `50.4483 s` | `-1,593.5` voluntary context switches (fewer I/O blocks); `pgmajfault = 98–152` vs `98–205` (except `P1 Coalesced = 4,620` yet still won `+0.1378 s`) |

---

## 5. Separate Instrumented Syscall Diagnostic (`diag_syscalls`)

| Metric | `Comb17` Instrumented (`31.4467 s`) | `Coalesced` Instrumented (`31.2114 s`) | Comparison |
| :--- | :---: | :---: | :--- |
| **PF Expert Weight `os.preadv`** | `8,583` calls (`p50=3,292.8 us`, `mean=3,089.5 us`, `sum=26.5172 s`) | **`3,121` calls** (`p50=10,148.3 us`, `mean=8,443.2 us`, `sum=26.3513 s`) | **`-5,462` (`-63.6%`) calls**; cumulative thread time nearly unchanged (`-0.166 s`) |
| **AR Expert Weight `os.preadv`** | `20,727` calls (`p50=385.1 us`, `mean=1,201.8 us`, `sum=24.9098 s`) | **`6,909` calls** (`p50=1,174.9 us`, `mean=3,504.7 us`, `sum=24.2140 s`) | **`-13,818` (`-66.7%`) calls**; **`-0.696 s` cumulative thread wait (`~0.17 s` wall at `4` workers)** |
| **Expert Scale `os.preadv` (All)** | `29,385` calls (`p50=1.63 us`, `mean=7.98 us`, `sum=0.2346 s`) | **`10,105` calls** (`p50=4.70 us`, `mean=20.01 us`, `sum=0.2022 s`) | **`-19,280` (`-65.6%`) calls**; `sum` differs by `-32.4 ms` (`~8 ms` wall) |
| **Total Expert `os.preadv` Calls** | `58,695` | **`20,135`** | **`-38,560` calls (`-65.7%`)** |
| **NVMe Read / Approx QD** | `16,546.65 MiB` / `avg_qd = 3.88` | `16,560.70 MiB` / `avg_qd = 3.93` | Identical physical transfer volume (`+0.08%`) |

### Engineering Interpretation

1. **Why Coalescing Improved AR Consistently (`+0.1362 s` AR, `+0.3346 s` `ar_io_wait`):** Removing `2` of `3` intra-expert syscalls per expert eliminated `38,560` Python/VFS/block-queue submission round-trips and eliminated the backward `gate -> down` and `up -> down` intra-expert seek order within each `3 MiB` expert, boosting effective NVMe throughput from `947.92 -> 968.12 MB/s` and reducing voluntary context switches (`40,342 -> 38,749`).
2. **Why Total E2E Gain Is Bounded (`+0.2227 s`, `< 0.50 s`):** On Linux `nvme0n1` (`PCIe Gen3 x2`, `max_hw_sectors_kb = 128`), a `3.00 MiB` `os.preadv` is still segmented by the kernel block layer into `24 × 128 KiB` physical NVMe commands, so total worker I/O transfer time remains hardware-bandwidth-bound (`24.91 -> 24.21 s` cumulative AR weight read across `4` workers). Per Promotion Criteria, a `+0.2227 s` (`+0.71%`) improvement is **safe and reproducible**, so [exp23_1b2_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/exp23_1b2_candidate.py) is preserved as a clean zero-cost patch rather than promoted standalone.
