# Experiment 15 — Expert I/O Scheduling & Worker-Count Optimization

**Date:** 2026-12-07
**Scope:** Strictly isolated experimental evaluation inside `experiments/optimization/audio_decoder_locality/experiment15/` ([exp15_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment15/exp15_engines.py), [exp15_benchmark.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment15/exp15_benchmark.py)). Zero modifications to `src/inference.py`, `src/dac_codec.py`, accepted Exp 4B/6/9 implementations, or baseline snapshots.
**Accepted Reference Stack:** Exp 4B (`adaptive_lfu cap=160`, `40` dense GPU layers) + Exp 6 `CandidateCEngine` (`io_workers=2`) + CPU BF16 AudioDecoder + Exp 9 DAC + Exp 11 Cand A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Historical E2E median: `42.4176 s` ([final_baseline_vs_best_comparison.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/final_baseline_vs_best_comparison.md)).

---

## Candidate Decisions Summary

| Candidate | Configuration | Parity & Cache Invariance (`23` Runs) | Decision | Justification |
| --- | --- | --- | --- | --- |
| **`W1`** | `io_workers=1`, ordered | `319/319`, bit-exact WAV, `1,742` hits | **REJECTED** | Severe NVMe starvation (`55.14 s` vs `50.30 s` `W2`, `io_wait = 734.9 ms/f`) |
| **`W2`** | `io_workers=2`, ordered | `319/319`, bit-exact WAV, `1,742` hits | **BASELINE** | Accepted `CandidateCEngine` control across cold (`50.30 s`), Block 1 (`41.33 s`), Block 2 (`38.84 s`) |
| **`W4`** | `io_workers=4`, ordered | `319/319`, bit-exact WAV, `1,742` hits | **ACCEPTED** *(subsumed by `OOO_W4`)* | Consistently beats matched `W2` (`-3.39 s` cold, `-4.49 s` Block 1 med, `-1.96 s` Block 2 med), zero extra VRAM (`3,512 MiB`) |
| **`OOO_W2`** | `io_workers=2`, OOO I/O | `319/319`, bit-exact WAV, `1,742` hits | **ACCEPTED** *(subsumed by `OOO_W4`)* | Proves OOO I/O preserves exact determinism (`560–602` HoL bypasses, `-12–13 ms/f` matched `io_wait`) |
| **`OOO_W4`** | **`io_workers=4` + OOO I/O** | **`319/319`, bit-exact WAV, `1,742` hits** | **ACCEPTED** *(Recommended — awaiting approval)* | Beats both `W2` and `W4` in every matched run: **`35.05 s` median (`-3.79 s` / `-9.76%` vs matched `W2`; `-1.83 s` / `-4.97%` vs `W4`)**, **`226.4 ms/f` `io_wait`** |

---

## 1. Phase 1 — Pipeline Safety & Determinism Audit

Inspecting [direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L78-L186), [vram_expert_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L139-L204), and [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py#L335-L517) identified **four invariants** required for safe out-of-order (`FIRST_COMPLETED`) scheduling in `Exp15OOOEngine`:

1. **`OnlineVramExpertCache.maybe_admit` Tie-Order Sensitivity:** All misses in a layer share the same `self.step_counter` set during `lookup()`. Calling `maybe_admit((lid, eid), buf)` out of order alters `self.lfu_map` key insertion and victim replacement order, drifting cache hits on subsequent layers. `Exp15OOOEngine` defers `maybe_admit()` until all `m <= 8` misses finish compute and runs **`for idx in range(m): maybe_admit(...)` in strict canonical `0..m-1` order**.
2. **Per-Miss GPU Staging Isolation (`gpu_slots[0..7]`):** `CandidateCEngine`'s `2` ping-pong GPU buffers (`6.0 MiB`) would be overwritten before canonical `maybe_admit()` if computes ran out-of-order. Expanding staging to **`8` per-miss `ExpertGpuSlot`s (`24.0 MiB`, `+18 MiB` staging / `+20 MiB` reserved -> `3,532 MiB`, still `256.8 MiB` safely under `3,788.8 MiB` guard; cache `cap=160` unchanged)** allows zero-aliasing asynchronous H2D + compute.
3. **Stream/Event Lifetime Ordering:** `self.slot_compute_done[idx].record(default_stream)` runs **after** canonical `maybe_admit()` so Layer `L+1`'s `copy_stream.wait_event(slot_compute_done[idx])` never overwrites `gpu_slots[idx]` prematurely. Every `ExpertPinnedSlot` (`24`-slot pool) preserves its per-slot `copy_stream` completion event (`0` pinned-slot sync waits across all runs).
4. **Canonical Floating-Point Accumulation (`100%` Zero-ULP Drift):**
   - **Decode (`seq_len == 1`):** Computes write into dedicated `self.exp_slots_buf[k_pos]`, then reduce canonically `for kp in range(8): exp_acc_1d.add_(self.exp_slots_buf[kp])`.
   - **Prefill (`seq_len > 1`):** `index_add_` in BF16 is non-associative, so `Exp15OOOEngine` stores per-miss outputs into `chunk_outs[idx]` (`<= 96 KiB` each) and runs canonical `for idx in range(m): exp_acc.index_add_(...)` + `maybe_admit(...)`.

---

## 2. Diagnostic Stage (`--stage diag`, Cold-to-Warm + `audit-events` H2D DMA)

All 5 diagnostic passes achieved **`319/319` tokens**, byte-identical WAVs (`4b53910a...`), `0` NaN/Inf, `0` pinned-slot sync waits, and **exact identical `cache_stats` (`hits=1,742, misses=7,538, evictions=1,578, rejections=5,960`)**:

| Diagnostic Run | E2E (`s`) | Prefill (`s`) | AR Loop (`s`) | `io_wait` (`ms/f`) | NVMe AR (`MiB/f` @ `GB/s`) | `q_wait` (`ms`) | H2D DMA Mean (`ms`) | `Cached` End (`MiB`) | HoL Bypasses | Peak VRAM Res (`MiB`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diag_0_W2` *(cold)* | `50.2966` | `18.3134` | `28.8681` | `568.09` | `525.58 @ 0.798` | `6.388` | `1.320` | `5,440.7` | `0` | `3,512.0` |
| **`diag_1_W4`** *(cold)* | **`46.9106`** | **`17.0489`** | **`27.7052`** | **`485.34`** | `546.82 @ 0.934` | **`3.203`** | `1.296` | `5,696.7` | `0` | `3,512.0` |
| `diag_2_W1` *(cold)* | `55.1426` | `19.0670` | `33.6653` | `734.92` | `506.21 @ 0.745` | `10.419` | `1.289` | `6,085.6` | `0` | `3,512.0` |
| `diag_3_OOO_W2` *(warming)* | `44.7922` | `19.6560` | `22.1886` | `388.97` | `341.38 @ 0.774` | `4.180` | `n/a` | `7,940.3` | `573` | `3,532.0` |
| **`diag_4_OOO_W4`** *(warm)* | **`35.4582`** | `15.3185` | **`18.1693`** | **`220.39`** | `262.43` | — | **`1.178`** *(`306.2/f`)* | — | **`1,114`** *(`400` L)* | `3,532.0` |

*(Note: In `diag_0..2`, `W4` outperformed `W2` by `-3.39 s` E2E and `-82.8 ms/f` `io_wait` even while reading slightly more cold NVMe `546.8 vs 525.6 MiB/f`. Because `W1` lost by `+4.85 s` vs `W2` despite less NVMe, `W1` was rejected after the diagnostic stage.)*

---

## 3. Counterbalanced E2E Validation (Blocks 1 & 2, `audit_events=False`)

Raw per-run data is saved in [experiment15_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment15/experiment15_results.json).

### 3.1 Block 1 — Phase 2/3 Counterbalanced Suite (`W2,W4,OOO_W2, OOO_W2,W4,W2, W4,OOO_W2,W2`)

| Candidate (`n=3` ea) | Individual E2E Runs (`s`) | Mean (`s`) | Median (`s`) | Prefill Med (`s`) | AR Med (`s`) | `io_wait` Med (`ms/f`) | NVMe Med (`MiB/f`) | `Cached` End (`MiB`) | Speedup vs Concurrent `W2` Med |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`W2`** *(Ref)* | `41.33, 40.76, 42.46` | `41.5153` | `41.3274` | `17.3461` | `22.0962` | `335.01` | `300.67` | `7,253–8,005` | Baseline |
| **`W4`** *(Cand A)* | **`40.55, 36.69, 36.83`** | **`38.0229`** | **`36.8348`** | `15.1953` | `19.4728` | **`287.57`** | `314.24` | `7,930–8,000` | **`-4.4926 s` (`-10.87%`)** |
| **`OOO_W2`** *(Cand B)* | `43.35, 35.31, 38.20` | `38.9555` | `38.2049` | `14.9028` | `21.2573` | `322.05` | `287.09` | `7,346–8,032` | `-3.1225 s` (`-7.56%`) |

- **`W4` beat `W2` on all 3 pairs**, lifting `ar_nvme_eff_gbps` from `0.743–0.783` → `0.811–0.941 GB/s` and halving worker queue wait (`3.78–4.27` → `1.38–1.76 ms`), even while reading more NVMe (`314.2` vs `300.7 MiB/f`).
- **`OOO_W2`** bypassed HoL waits `560–602` times per run; under matched NVMe runs (`338.8 vs 337.7` and `287.1 vs 288.7 MiB/f`), `io_wait` improved `-11.9` to `-13.0 ms/f` (`ar` `-0.99 s` at `287 MiB/f`), while one unusually fast AD (`2.11 s`) pulled run 2 down to `35.31 s`.

### 3.2 Block 2 — Phase 4/5 Combined Counterbalanced Suite (`W4,OOO_W4,W2, OOO_W4,W2,W4, W2,W4,OOO_W4`)

In warm equilibrium (`Cached` stabilized at `7.53–8.37 GiB`, matching NVMe reads within **`1%`** across all 3 configurations: `265.2–267.4 MiB/f` AR and `11.14–11.37 GiB` Prefill):

| Candidate (`n=3` ea) | Individual E2E Runs (`s`) | Mean (`s`) | Median (`s`) | Prefill Med (`s`) | AR Med (`s`) | `io_wait` Med (`ms/f`) | NVMe Med (`MiB/f` @ `GB/s`) | `AD` Med (`s`) | `q_wait` Med (`ms`) | Peak VRAM Res (`MiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`W2`** *(Ref)* | `39.9449, 37.8708, 38.8385` | `38.8847` | `38.8385` | `16.2588` | `20.4090` | `309.69` | `266.94 @ 0.776` | `2.99` | `3.38` | `3,512.0` |
| **`W4`** *(Cand A)* | `36.6584, 37.0249, 36.8785` | `36.8539` | `36.8785` | `15.1065` | `19.9906` | `248.37` | `265.19 @ 0.894` | `2.75` | `1.39` | `3,512.0` |
| **`OOO_W4`** *(Cand A+B)* | **`34.3137, 35.0462, 35.1009`** | **`34.8203`** | **`35.0462`** | **`14.8674`** | **`18.3067`** | **`226.36`** | `267.35 @ 0.901` | `2.81` | **`1.39`** | `3,532.0` |

**Key Controlled Observations (Block 2 + Full Comparison):**
1. **Strict Non-Overlapping Separation Across All `9` Runs:** Every `OOO_W4` run (`34.31, 35.05, 35.10 s`) beat every `W4` run (`36.66, 36.88, 37.02 s`), and every `W4` run beat every `W2` run (`37.87, 38.84, 39.94 s`).
2. **True Marginal Attribution at Matched `266 MiB/f` NVMe:**
   - **Worker Count (`W2 -> W4`):** **`-1.96 s` median / `-2.03 s` mean** (`-5.2%`), driven by `-1.15 s` faster Prefill + `-61.3 ms/f` lower AR `io_wait` (`0.894` vs `0.776 GB/s` effective NVMe).
   - **Out-of-Order Completion (`W4 -> OOO_W4`):** Additional **`-1.83 s` median / `-2.03 s` mean** (`-5.5%` over `W4`), driven by `1,090–1,157` HoL bypasses ahead of `idx=0` cutting `io_wait` another **`-22.0 ms/f`** (`248.4 → 226.4 ms/f`) and `ar_median` by **`-1.68 s`**.
   - **Combined (`OOO_W4` vs Concurrent `W2`):** **`-3.79 s` median (`-9.76%`) / `-4.06 s` mean (`-10.45%`)**; **`io_wait = -83.3 ms/f`**.
   - **Vs Historical Reference (`42.4176 s`, colder cache):** `W2` warmed to `38.84 s` across sequential runs (`-3.58 s` pure OS cache warmup), while `OOO_W4` reached `35.05 s` (`-7.37 s` total vs historical ref, of which **`-3.79 to -4.06 s` is isolated architectural/worker speedup** cleanly above page-cache noise).
3. **Why Exp 2 Previously Rejected `w=4` (`0.837` vs `0.773 s`):** In Exp 2 ([experiment2_direct_pread_async_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/experiment2_direct_pread_async_report.md#L35-L37)), `2B-w4` ran *cold first* (`168.4 MiB/f` NVMe) before `2B-w2` (`112.4 MiB/f` warm). Under counterbalanced trials, `w=4` decisively improves both NVMe throughput and E2E latency with zero CPU/AudioDecoder degradation (`AD = 2.75–2.81 s` vs `2.99 s`).

---

## 4. Correctness, Resource Safety & Integrity Verification

- **Token & Audio Parity (`23 / 23` Experiment 15 Runs = `100%`):** Every `W1`, `W2`, `W4`, `OOO_W2`, and `OOO_W4` run produced `29` frames, natural EOS `248046`, **`319 / 319` (`torch.equal == True`)** AR tokens, RVQ range `[0, 4048]`, `0` NaN/Inf, `1.346757 s` (`44,100 Hz`) audio, and byte-identical WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
- **Cache & Buffer Lifetime Integrity:** Every run across all `5` architectures recorded identical cache metrics (`hits=1,742, misses=7,538, evictions=1,578, rejections=5,960`) and `0` pinned-slot synchronization waits (`7,538 / 7,538` ready). Peak AR VRAM stayed `3,512.0 MiB` (`W2/W4`) and `3,532.0 MiB` (`OOO_W2/OOO_W4`), `>= 256 MiB` below the `3,788.8 MiB` guard; thermal (`71.8–76.0 °C` pkg mean) and RAM (`> 8.0 GiB` available) remained completely safe.
- **Immutability Verified:** `SHA256SUMS` and accepted Exp 4B/6/9 files untouched; manifest written to `experiments/optimization/audio_decoder_locality/experiment15/SHA256SUMS`.

---

## 5. Recommendation

**Accept `OOO_W4` (`Exp15OOOEngine`, `io_workers=4` + `FIRST_COMPLETED` OOO I/O + canonical `maybe_admit` / reduction)** as a clean, bit-exact optimization delivering **`-3.79 s` median / `-4.06 s` mean (`-9.8%` to `-10.5%` matched E2E; `35.05 s` median vs `38.84 s` concurrent `W2`, `34.31 s` best)** for `+20 MiB` GPU staging VRAM. Awaiting explicit user approval before promoting any code outside `experiment15/`.
