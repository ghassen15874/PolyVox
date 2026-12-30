# Experiment 23.1B-3 — Reusable Pinned Dense H2D Staging Report

**Date:** 2026-12-09  
**Verdict:** **`REPRODUCIBLE E2E GAIN VALIDATED (+0.8748 s / +2.77%, 6/6 PAIRS) — DO NOT PROMOTE; WAIT FOR ENGINEERING REVIEW`**  
**Artifact Directory:** [experiments/exp23_1b3/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/)  
**Candidate Source:** [exp23_1b3_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/exp23_1b3_candidate.py) (`Exp23PinnedDenseStagingEngine`, `SHA256: 21e9b5cce93b867746f6821c947c7296eb96dc25108da89897765143ce7bf5ff`)  
**Machine-Readable Results:** [experiment23_1b3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/experiment23_1b3_results.json)  
**Production Protection Status:** Strictly unchanged — `Comb17` Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`047b1be1...`), `S4_A` backup [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py) (`48cd0b13...`), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`e792743e...`), and [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d...`) verified byte-identical before and after. Not combined with Exp 23.1B-2 coalescing.

---

## 1. Executive Summary

Experiment 23.1B-3 audited the pageable Host-to-Device (H2D) transfer path on Production `Comb17` and tested whether a bounded, reusable **`16.00 MiB`** (`2 × 8 MiB`) pinned ping-pong staging pool speeds up E2E inference without dynamic `pin_memory()`, extra VRAM allocation, or changes to `cache_cap = 160`, `io_workers = 4`, `pinned_pool_size = 24`, CPU affinity, AudioDecoder, or DAC.

1. **Phase 1 Audit (`GO`, [phase1_h2d_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/phase1_h2d_audit.json)):** Out of `1,008` `.to(cuda)` transfers monitored (`4,186 MiB`, matching Exp 23.1A's `1,033` CUDA pageable copies), **`611` calls (`2,729.87 MiB`, `wall = 1,174.2 ms` + `read = 2,547.9 ms`)** occur sequentially on the Prefill backbone critical path (`_get_dense_gpu`), with max tensor size `32.0 MiB` (`40 × 32 MiB`, `70 × 16 MiB`, `140 × 2 MiB`, `40 × 1 MiB`, `90 × 64–128 KiB`, `231 × <= 4 KiB`). DAC (`331` calls, `1,279.94 MiB`, `479.7 ms`) and Init (`4` calls, `176.04 MiB`, `70.6 ms`) were excluded per scope and because `DAC` weights are already mmap-assigned (staging them would add CPU `memcpy`).
2. **Phase 2 Zero-Copy Design ([exp23_1b3_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/exp23_1b3_candidate.py)):** Instead of `read_tensor_cpu() -> pinned.copy_()` (which adds a CPU `memcpy`), `_get_dense_gpu` issues **`os.preadv()` directly into a reusable `2 × 8 MiB` (`16.00 MiB` bounded) pinned ping-pong pool** for all dense tensors `>= 64 KiB` (`380 / 611` tensors = **`2,729.38 MiB = 99.98%`** of backbone dense bytes, streaming `16–32 MiB` tensors across `8 MiB` chunks), and copies non-blocking via `_dense_copy_stream`. This eliminates both `2.73 GiB` of dynamic pageable allocations/`~698k` 4KB page faults *and* CUDA driver pageable→pinned bounce copies.
3. **Phase 3 Correctness & Fault Injection (`100%` PASS):** `12 / 12` sampled dense tensors (`32 MiB`, `16 MiB`, `2 MiB`, `1 MiB`, `4 KiB`, attention & MLP) matched `Comb17` bit-for-byte; chunk-2 short `os.preadv` raised `IOError`; chunk-2 injected CUDA copy failure propagated `RuntimeError` cleanly with **`0` bytes VRAM leak**; post-`close()` access raised `RuntimeError` with `0` staging buffers and `0` cache residency; `2` repeated E2E runs (`34.6157 s`, `33.8908 s`) matched `319 / 319` tokens, `29` frames, natural EOS `248046`, WAV SHA-256 `4b53910a...ca11d092`, `threads_before = 1 / threads_after = 1`, and `post_close_alloc_mib = 8.125 MiB` (`reserved = 20.0 MiB`).
4. **Phase 4 Controlled Benchmark (`6 / 6` Wins for `PinnedDense`):** Across `4` excluded warmups and `6` balanced `AB/BA` pairs (`audit_d2d = False`, `audit_events = False`; **`pswpout = 0` and `VmSwap = 0.0 MiB` on all `16 / 16` benchmark runs**):
   - **`Comb17` (Prod):** E2E median **`31.6285 s`** (`mean 31.6298 s`, `std 0.0368 s`), Prefill **`12.1684 s`**, AR **`17.6080 s`**, DAC+Tail `1.8584 s`, `proc_cpu = 50.1580 s`.
   - **`PinnedDense` (Cand):** E2E median **`30.7553 s`** (`mean 30.7542 s`, `std 0.0890 s`), Prefill **`11.2880 s`**, AR **`17.6471 s`**, DAC+Tail `1.8264 s`, `proc_cpu = 49.1307 s`.
   - **Paired Gain (`Comb17 - PinnedDense`):** **`6 / 6` wins (`100%`)**, E2E median **`+0.8748 s` (`+2.77%`)**, mean **`+0.8756 s` (`std 0.0975 s`)**, 95% bootstrap CI **`[+0.8061, +0.9434] s`** (mean) / **`[+0.7742, +0.9777] s`** (median). Prefill improved **`+0.8832 s` median** (`95% CI [+0.8564, +0.9251] s` mean), with `-1.0273 s` CPU time saved (`50.16 -> 49.13 s`), identical peak VRAM (`3,493.24` alloc / `3,532.00 MiB` reserved, **`256.8 MiB` headroom**), and identical NVMe read volume (`17,486.7` vs `17,486.6 MiB`).

---

## 2. Phase 1 — Read-Only Pageable H2D Audit Summary

Source: [phase1_h2d_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/phase1_h2d_audit.json) (`torch.Tensor.to` instrumentation on Production `Comb17`).

| Call Site / Stage | Calls | Pageable Calls | Bytes (`MiB`) | Max Single (`MiB`) | `.to(cuda)` Wall (`ms`) | CUDA Event (`ms`) | Staging Decision & Rationale |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pf_bb:_get_dense_gpu`** (`>= 64 KiB`) | `380` | `380` | `2,729.38` | `32.00` | `1,174.241` *(all `611`)* | `1,177.817` *(all `611`)* | **TARGETED:** Strictly sequential on `L0..L39` critical path; `os.preadv` writes directly into `2 × 8 MiB` pinned staging (`0` extra CPU `memcpy`). |
| **`pf_bb:_get_dense_gpu`** (`< 64 KiB`) | `231` | `231` | `0.50` | `0.004` | *(incl. above)* | *(incl. above)* | **Skip staging:** `4 KiB / 512 B / 256 B / 64 B` norms & biases (`0.02%` of bytes); per-tensor stream/event setup exceeds transfer cost. |
| **`dac:codec.to_cuda`** | `331` | `331` | `1,279.94` | `72.00` | `479.695` | `480.720` | **Excluded:** `codec.pth` is already `mmap`-assigned to `nn.Module` params (`No changes to DAC`); staging would add a CPU `memcpy`. |
| **`init:engine_init`** | `4` | `4` | `176.04` | `160.00` | `70.639` | `70.711` | **Excluded:** One-time constructor outside `generate()`. |
| **`pf_bb:_embed_backbone`** & **`ar_decode`** | `62` | `62` | `0.22` | `0.094` | `3.384` | `3.363` | **Excluded:** Dynamic tiny activation/index transfers (`~3.4 ms` total). |

- **10-Layer Microbenchmark Validation (`688.62 MiB`, `154` dense tensors):** Current pageable path `431.3–530.1 ms` vs. `2 × 8 MiB` (`16 MiB` total, `>= 64 KiB`) **`295.3 ms`** (`+136 to +235 ms` across 1/4 of layers), beating `2 × 16 MiB` (`300.7 ms`) and matching `4 × 8 MiB` (`290.6 ms`) at half the pinned RAM (`16.0 MiB`).

---

## 3. Phase 3 — Correctness, Fault-Injection & Parity Results

Sources: [phase3_fault_and_bytes.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/phase3_fault_and_bytes.json), [phase3_parity_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/phase3_parity_results.json), [phase3.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/phase3.log).

| Validation Check | Outcome | Observed Evidence |
| :--- | :---: | :--- |
| Dense GPU tensor bit-exactness vs `Comb17` | **PASS** | `12 / 12` tensors bit-exact (`torch.equal`), covering `32 MiB` (`4` chunks), `16 MiB` (`2` chunks), `2 MiB`, `1 MiB`, and `< 64 KiB` fallback |
| Chunk-2 short `os.preadv` error injection | **PASS** | Raised `IOError`, `vram_dense_used_bytes == 0`, partial entry absent from `vram_dense` |
| Chunk-2 injected CUDA copy failure (`RuntimeError`) | **PASS** | Stream synchronized, partial `out_gpu` freed (**`vram_after_cuda_err_delta_bytes = 0`**), error propagated |
| Post-`close()` access & resource cleanup | **PASS** | Post-release `_get_dense_gpu` raised `RuntimeError`, `staging_bufs_after_close = 0`, `cache_resident_after_close = 0` |
| Repeated E2E parity (2 runs) | **PASS** | Both runs (`34.6157 s`, `33.8908 s`): `319 / 319` tokens, `29` frames, natural EOS `248046`, WAV `4b53910a...ca11d092`, `380` staged calls (`2,729.38 MiB`, `570` chunks) |
| Thread & VRAM/RSS leak checks across repeats | **PASS** | `threads_before = 1`, `threads_after = 1`; `post_close_alloc_mib = 8.125 MiB` / `reserved = 20.0 MiB` identically; `RSS = 2,492.32 -> 2,514.60 MiB` |

---

## 4. Phase 4 — Controlled Benchmark (`Comb17` vs `PinnedDense`)

### 4.1 Readiness, Warmups & Host Swap Safety

- **Readiness (15 s):** `MemAvailable = 12,845.82 -> 12,803.84 MiB`, `pswpout = 0`.
- **Excluded Warmups (`4` runs):** `warmup_01_Comb17 = 32.1680 s` (`pf=12.3586`), `warmup_02_PinnedDense = 31.1678 s` (`pf=11.2699`), `warmup_03_Comb17 = 32.3004 s` (`pf=12.1710`), `warmup_04_PinnedDense = 30.8801 s` (`pf=11.2509`). All `4/4` warmups passed `pswpout = 0`, `VmSwap = 0.0 MiB`, and exact `319/319` WAV parity. *(An earlier halted attempt experienced a single transient `pswpout = 2099` on `pair01` and was superseded by a clean uninterrupted `16`-run execution where every run passed `pswpout = 0`.)*
- **Measured Pairs (`12 / 12` clean runs):** `pswpout = 0` and `VmSwap = 0.0 MiB` on all `12 / 12` runs; `pgmajfault = 85–242`; `peak_ar_alloc_mib = 3,493.24 MiB`, `peak_ar_reserved_mib = 3,532.00 MiB`, `guard_headroom_mib = 256.8 MiB` identically on every run; `319/319` tokens & exact WAV SHA-256 on all runs.

### 4.2 Per-Pair Breakdown (`Comb17 - PinnedDense`)

| Pair | Order | `Comb17` E2E (`s`) | `PinnedDense` E2E (`s`) | **E2E Gain (`s`)** | **Prefill Gain (`s`)** | AR Gain (`s`) | DAC+Tail Gain (`s`) | `Comb17` / `PinnedDense` NVMe (`MiB`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `AB` | `31.6437` | `30.7482` | **`+0.8955`** | `+0.8772` | `-0.0001` | `+0.0185` | `17,514.8 / 17,496.3` |
| **2** | `BA` | `31.6635` | `30.7038` | **`+0.9597`** | `+0.9273` | `-0.0429` | `+0.0753` | `17,481.1 / 17,507.8` |
| **3** | `BA` | `31.5971` | `30.8713` | **`+0.7258`** | `+0.8358` | `-0.0342` | `-0.0760` | `17,492.4 / 17,502.5` |
| **4** | `AB` | `31.6132` | `30.6176` | **`+0.9956`** | `+0.9628` | `-0.0226` | `+0.0555` | `17,500.3 / 17,476.9` |
| **5** | `AB` | `31.6759` | `30.8218` | **`+0.8541`** | `+0.8893` | `-0.0482` | `+0.0130` | `17,478.2 / 17,471.1` |
| **6** | `BA` | `31.5852` | `30.7625` | **`+0.8227`** | `+0.8453` | `-0.0878` | `+0.0652` | `17,448.2 / 17,462.0` |

### 4.3 Summary Statistics & Stage Comparison

| Metric | `Comb17` (Prod) | `PinnedDense` (Cand) | Paired Delta / Notes |
| :--- | :---: | :---: | :--- |
| **E2E Median / Mean (`std`)** | `31.6285 s` / `31.6298 s` (`0.0368 s`) | **`30.7553 s`** / **`30.7542 s`** (`0.0890 s`) | **`+0.8748 s` (`+2.77%`) median**, **`+0.8756 s` (`std 0.0975 s`) mean**; **`6 / 6` wins**; 95% CI **`[+0.8061, +0.9434] s`** mean / **`[+0.7742, +0.9777] s`** median |
| **Prefill Median** | `12.1684 s` | **`11.2880 s`** | **`+0.8832 s` median** (`+0.8896 s` mean, 95% CI **`[+0.8564, +0.9251] s`** mean) |
| **AR Decode Median** | `17.6080 s` | `17.6471 s` | `-0.0386 s` median (`95% CI [-0.0614, -0.0190] s` mean; `-0.0358 s` matches `ar_io_wait` `7.1739 -> 7.2097 s` from `16 MiB` tighter page cache) |
| **DAC + Tail Median** | `1.8584 s` | `1.8264 s` | `+0.0370 s` median |
| **Process CPU Time (`proc_cpu_s`)** | `50.1580 s` | **`49.1307 s`** | **`-1.0273 s` CPU time saved** (`26.16% -> 26.07%` host CPU util) |
| **NVMe Reads / Bandwidth** | `17,486.72 MiB` @ `968.33 MB/s` | `17,486.61 MiB` @ `969.97 MB/s` | Identical physical storage reads (`-0.11 MiB`) |
| **Memory & Swap Overhead** | `12,652–12,735 -> 10,684–10,771 MiB` `MemAvail` | `12,662–12,723 -> 10,694–10,715 MiB` `MemAvail` | `+16.00 MiB` bounded pinned pool; **`0` `pswpout`, `0.0 MiB` `VmSwap`**, **`0.00 MiB` extra VRAM** |

---

## 5. Separate Instrumented H2D Diagnostics ([diag_h2d_Comb17.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/diag_h2d_Comb17.json) vs. [diag_h2d_PinnedDense.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/diag_h2d_PinnedDense.json))

| Metric (Lightweight CUDA-Event Diagnostic) | `Comb17` | `PinnedDense` | Change |
| :--- | :---: | :---: | :--- |
| **Pageable `.to(cuda)` Calls / Bytes** | `1,008` / `4,186.05 MiB` | **`628`** / **`1,456.68 MiB`** | **`-380` calls (`-2,729.38 MiB` / `-65.2%` pageable bytes)** |
| **Pageable `.to(cuda)` CPU Wall / CUDA Time** | `2,285.06 ms` / `2,291.63 ms` | **`1,198.11 ms`** / **`1,129.18 ms`** | **`-1,086.9 ms` wall / `-1,162.5 ms` CUDA** |
| **Staged Pinned Dense Calls / Chunks / Bytes** | `0` / `0` / `0.0 MiB` | **`380`** / **`570`** / **`2,729.38 MiB`** | Streams `>= 64 KiB` directly into `2 × 8 MiB` pinned pool |
| **Staged `os.preadv` / Sync Wait / Submit Overhead** | `—` | `2,091.31 ms` / `102.68 ms` / `53.10 ms` | **`0.0 ms` extra CPU `memcpy`**; `os.preadv` (`2,091 ms`) dropped `-457 ms` vs Phase 1 (`2,548 ms`) by avoiding `~698k` 4KB page faults! |
| **Staged CUDA Stream Span (`e_t0 -> e_t1`)** | `—` | `2,493.95 ms` | Asynchronously overlapped with `os.preadv` & layer dispatch behind GPU stream waits |

---

## 6. Phase 5 — Final Decision & Review Recommendation

1. **Outcome:** **`Exp23PinnedDenseStagingEngine` delivers a clean, statistically decisive, zero-VRAM-cost `+0.8748 s` (`+2.77%`, `6/6` wins, `95% CI [+0.8061, +0.9434] s`) improvement over Production `Comb17`**, beating even `Comb17`'s own promotion delta (`+0.82–0.92 s` over `S4_A`), while keeping `MemAvailable` symmetric and `pswpout = 0`, `VmSwap = 0.0 MiB` across all `16 / 16` benchmark runs and consuming only **`16.00 MiB`** of bounded pinned RAM.
2. **Why It Worked Where `23.1B-1` Failed:** Reading via `os.preadv` directly into the pre-faulted `2 × 8 MiB` pinned ping-pong pool eliminated *both* `2,729.38 MiB` of pageable user-buffer allocation/page-fault churn (`-1.03 s` CPU time) *and* the synchronous CUDA driver pageable→pinned bounce copy (`-1.16 s` pageable H2D), overlapping sequential `8 MiB` DMA chunks with `os.preadv`.
3. **Scope Boundary:** Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) remains untouched on `Comb17`, and Exp 23.1B-3 was **not** combined with Exp 23.1B-2 coalescing. Any decision on whether to freeze `Comb17` as-is or open a controlled promotion gate is left to engineering review.
