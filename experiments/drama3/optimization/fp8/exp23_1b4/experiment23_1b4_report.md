# Experiment 23.1B-4 — Combined Coalesced Expert I/O + Pinned Dense H2D Report

**Date:** 2026-12-09  
**Verdict:** **`PROMOTION RECOMMENDED — ALL CRITERIA PASSED (+1.4112 s / +4.26%, 6/6 PAIRS) — WAITING FOR ENGINEERING REVIEW (NOT PROMOTED)`**  
**Artifact Directory:** [experiments/exp23_1b4/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/)  
**Candidate Source:** [exp23_1b4_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/exp23_1b4_candidate.py) (`Exp23CombinedEngine`, `SHA256: e560bad46fd34d84802c7ea238245aa443b811887dbdfe55709c034f11e22a64`)  
**Machine-Readable Results:** [experiment23_1b4_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/experiment23_1b4_results.json)  
**Production Protection Status:** Strictly unchanged — `Comb17` Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`047b1be1...`), `S4_A` backup [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py) (`48cd0b13...`), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`e792743e...`), [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d...`), [exp23_1b2_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b2/exp23_1b2_candidate.py) (`b722d4f7...`), and [exp23_1b3_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b3/exp23_1b3_candidate.py) (`21e9b5cc...`) verified byte-identical before and after.

---

## 1. Executive Summary

Experiment 23.1B-4 integrated **Production `Comb17` (`cache_cap = 160`)**, **Exp 23.1B-2 Coalesced Expert Reads**, and **Exp 23.1B-3 Reusable `16 MiB` Pinned Dense H2D Staging** into a single isolated candidate ([Exp23CombinedEngine](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/exp23_1b4_candidate.py)) and benchmarked it head-to-head against untouched Production `Comb17`.

1. **Integration Audit (Clean MRO & Zero Resource Conflict):** `Exp23CombinedEngine(Exp23PinnedDenseStagingEngine, Exp23CoalescedExpertEngine)` keeps both optimization paths completely decoupled: B2 modifies only `self.reader.read_expert_into_slot` across the `24 × 3.00 MiB` MoE pinned pool (`4` executor workers, `self.copy_stream`), while B3 modifies only `_get_dense_gpu` (`>= 64 KiB`) across a dedicated `2 × 8 MiB` (`16.00 MiB`) ping-pong pool and `_dense_copy_stream`. `close()` is guarded cleanly so double-closing cannot fail.
2. **Phase 1–2 Static, Fault & Parity Gates (`100%` PASS):** Verified `hybrid_comb17` @ `cap = 160`, `16.00 MiB` dense staging (`88.02 MiB` total pinned = `72.02 MiB` MoE + `16.00 MiB` staging), `10,240` coalesced experts, `40 / 40` expert layer byte-exactness, `12 / 12` dense tensor bit-exactness, short-`preadv` (dense chunk-2, expert weight, expert scale), CUDA chunk-2 copy failure (`0` B VRAM leak), worker `IOError` propagation (`24 / 24` MoE pinned restored), post-`close()` blocking, and `2` repeated `319 / 319` WAV `4b53910a...ca11d092` runs (`0` thread/RSS/VRAM leaks).
3. **Phase 3 Controlled E2E Benchmark (`6 / 6` Wins, `+1.4112 s` / `+4.26%` Median Gain):** Across `15 s` readiness, `4` excluded warmups, and `6` balanced `AB / BA` pairs (`audit_d2d = False`, `audit_events = False`; **`pswpout = 0` and `VmSwap = 0.0 MiB` on all `12 / 12` measured pairs**):
   - **`Comb17` (Prod):** E2E median **`33.1051 s`** (`mean 33.1714 s`, `std 0.3774 s`), Prefill **`13.1625 s`**, AR **`17.9836 s`**, DAC+Tail `1.9174 s`, `ar_io_wait = 6.7569 s`, NVMe `18,507.18 MiB` @ `1,012.62 MB/s`.
   - **`Combined` (Cand):** E2E median **`31.7147 s`** (`mean 31.6756 s`, `std 0.1287 s`), Prefill **`12.1010 s`**, AR **`17.6272 s`**, DAC+Tail `1.9421 s`, `ar_io_wait = 6.2097 s`, NVMe `18,551.61 MiB` @ **`1,047.49 MB/s`**.
   - **Paired Delta (`Comb17 - Combined`):** **`6 / 6` wins (`100%`)**, median **`+1.4112 s` (`+4.26%`)**, mean **`+1.4958 s` (`std 0.3020 s`)**, 95% bootstrap CI **`[+1.3388, +1.7493] s`** (mean) / **`[+1.3050, +1.7713] s`** (median). Even on settled `Pairs 2–6`, `Combined` won `5 / 5` (`+1.2778 s` to `+1.4437 s`, median `+1.3888 s`).

---

## 2. Phase 1 & Phase 2 Validation Evidence

Sources: [phase12_audit_faults.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/phase12_audit_faults.json), [phase2_parity_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/phase2_parity_results.json), [phase12.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/phase12.log).

| Gate / Check | Result | Measured Value |
| :--- | :---: | :--- |
| Cache policy & capacity | **PASS** | `hybrid_comb17`, `cache_cap = 160`, `io_workers = 4`, `24` MoE pinned slots (`8` GPU miss slots) |
| Pinned dense staging & distinct stream | **PASS** | `2 × 8.0 MiB = 16.0 MiB` staging (`88.02 MiB` combined pinned), `_dense_copy_stream` distinct from `copy_stream` |
| Coalesced expert layout coverage | **PASS** | `10,240 / 10,240` experts contiguous `[d, g, u]` verified |
| Byte-exactness (experts & dense tensors) | **PASS** | `40 / 40` expert layers + `12 / 12` dense GPU tensors (`32 MiB`, `16 MiB`, `2 MiB`, `1 MiB`, `4 KiB`) bit-exact |
| Fault cleanup (dense `preadv`, expert w/s, CUDA copy, worker) | **PASS** | All `5` injected faults raised/propagated cleanly; `0` B VRAM delta after CUDA failure; `24 / 24` MoE slots restored |
| Lifecycle & double-close safety | **PASS** | Double `close()` idempotent; post-`close()` `_get_dense_gpu` raises `RuntimeError`; `cache_resident = 0`, `staging_bufs = 0` |
| Repeated E2E parity (`2` repeats) | **PASS** | `34.4330 s`, `33.5078 s`; `319/319` tokens, `29` frames, natural EOS, WAV `4b5391...1d092`, `380` staged calls (`2,729.38 MiB`), `threads 1->1`, `RSS = 2,499.3 -> 2,488.5 MiB`, `post_close_alloc = 8.125 MiB` (`reserved = 20.0 MiB`) |

---

## 3. Phase 3 & 4 — Controlled E2E Benchmark & Paired Analysis

Sources: [experiment23_1b4_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/experiment23_1b4_results.json), [phase3.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/phase3.log).

### 3.1 Host Readiness, Excluded Warmups & Swap Telemetry

- **Readiness (15 s):** `MemAvailable = 12,331.95 -> 12,267.93 MiB`, `pswpout = 0`.
- **Excluded Warmups (`4` runs):** `warmup_01_Comb17 = 35.4937 s`, `warmup_02_Combined = 33.7991 s`, `warmup_03_Comb17 = 35.3969 s` (`pswpout=156`, `pgmaj=2,419`), `warmup_04_Combined = 33.5956 s` (`pswpout=47`, `pgmaj=1,140`). *(All 4 warmups excluded per protocol; exact `319/319` WAV parity passed.)*
- **Measured Runs (`12 / 12` clean, uninstrumented):** **`pswpout = 0` and `VmSwap = 0.0 MiB` on all `12 / 12` measured runs**; `pgmajfault = 104–213` (`Comb17`) vs `111–328` (`Combined`); `MemAvailable` `12,448–12,550 -> 10,491–10,591 MiB` (`Comb17`) vs `12,481–12,581 -> 10,467–10,574 MiB` (`Combined`); identical VRAM peak **`3,493.24 MiB` allocated / `3,532.00 MiB` reserved (`256.8 MiB` guard headroom)**.

### 3.2 All 12 Individual Runs & 6 Paired Deltas (`Comb17 - Combined`)

| Pair | Order | `Comb17` E2E (`s`) | `Combined` E2E (`s`) | **E2E Gain (`s`)** | **Prefill Gain (`s`)** | **AR Gain (`s`)** | DAC Gain (`s`) | `ar_io_wait` Gain (`s`) | `Comb17` / `Combined` NVMe (`MiB`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `AB` | `33.8803` | `31.7815` | **`+2.0988`** | `+1.1164` | `+1.0529` | `-0.0704` | `+1.3155` | `19,636.1 / 18,608.7` |
| **2** | `BA` | `33.0062` | `31.5625` | **`+1.4437`** | `+1.1277` | `+0.3292` | `-0.0133` | `+0.5439` | `18,562.1 / 18,605.9` |
| **3** | `BA` | `33.1333` | `31.8011` | **`+1.3322`** | `+1.0532` | `+0.2670` | `+0.0121` | `+0.4861` | `18,512.0 / 18,575.8` |
| **4** | `AB` | `33.0770` | `31.6882` | **`+1.3888`** | `+1.1486` | `+0.2360` | `+0.0042` | `+0.6269` | `18,502.3 / 18,527.5` |
| **5** | `AB` | `33.1748` | `31.7412` | **`+1.4336`** | `+0.9746` | `+0.4620` | `-0.0030` | `+0.5101` | `18,489.0 / 18,501.5` |
| **6** | `BA` | `32.7568` | `31.4790` | **`+1.2778`** | `+1.0197` | `+0.2987` | `-0.0406` | `+0.5197` | `18,474.4 / 18,506.3` |

### 3.3 Aggregate Stage, I/O & Resource Summary

| Metric | `Comb17` (Prod) | `Combined` (B2 + B3) | Paired Delta / Confidence Interval |
| :--- | :---: | :---: | :--- |
| **E2E Median / Mean (`std`)** | `33.1051 s` / `33.1714 s` (`0.3774 s`) | **`31.7147 s`** / **`31.6756 s`** (`0.1287 s`) | **`+1.4112 s` (`+4.26%`) median**, **`+1.4958 s` (`std 0.3020 s`) mean**; 95% CI **`[+1.3388, +1.7493] s`** mean / **`[+1.3050, +1.7713] s`** median |
| **Prefill Median** | `13.1625 s` | **`12.1010 s`** | **`+1.0848 s` median** (`+1.0734 s` mean, 95% CI **`[+1.0207, +1.1204] s`** mean) |
| **AR Decode Median** | `17.9836 s` | **`17.6272 s`** | **`+0.3140 s` median** (`+0.4410 s` mean, 95% CI **`[+0.2774, +0.6976] s`** mean) |
| **`ar_io_wait` / `pf_io_wait` Median** | `6.7569 s` / `2.0208 s` | **`6.2097 s`** / **`1.8472 s`** | **`ar_io_wait` `+0.5318 s` median** (`all 6/6` faster) |
| **DAC + Tail Median** | `1.9174 s` | `1.9421 s` | `-0.0081 s` median (neutral) |
| **NVMe Physical Reads / BW** | `18,507.18 MiB` @ `1,012.62 MB/s` | `18,551.61 MiB` @ **`1,047.49 MB/s`** | **`+34.87 MB/s` (`+3.4%`)** effective NVMe throughput |
| **Process CPU Time (`proc_cpu_s`)** | `50.6519 s` | **`49.4758 s`** | **`-1.1761 s` CPU time saved** (`-564` voluntary context switches) |

- **Why Combined Beats Individual Components (`+1.41 s` vs `+0.22 s` B2 + `+0.87 s` B3):** B3 (`+1.08 s` Prefill) removes `698k` page faults, pageable dense bounce copies, and `~1.18 s` host CPU contention during Prefill, while B2 (`+0.53 s` `ar_io_wait` -> `+0.31 s` AR) cuts `-65.7%` of expert `os.preadv` syscalls and raises NVMe throughput to `1,047.5 MB/s` — cleanly outweighing B3's tiny `-0.039 s` standalone AR page-cache effect and cutting E2E variance nearly `3×` (`std 0.377 -> 0.129 s`).

---

## 4. Promotion Criteria Checklist

| Promotion Criterion | Status | Evidence |
| :--- | :---: | :--- |
| All correctness, parity, fault & cleanup gates pass | **PASS** | `40/40` experts, `12/12` dense tensors, `5/5` faults cleaned (`0` leak), `2/2` repeats + `16/16` benchmark parity |
| `6 / 6` paired E2E comparisons favor Combined | **PASS** | `6 / 6` wins (`+1.2778 s` to `+2.0988 s`) |
| Median paired E2E gain >= `0.50 s` | **PASS** | **`+1.4112 s`** (`+4.26%`) |
| 95% CI for mean paired gain strictly positive | **PASS** | **`[+1.3388, +1.7493] s`** |
| Zero swap / resource-safety violation | **PASS** | `pswpout = 0`, `VmSwap = 0.0 MiB` on `12/12` measured runs; `+16 MiB` pinned staging; `0` extra VRAM (`256.8 MiB` headroom) |
| Production & protected integrity intact | **PASS** | `Comb17` (`047b1be1...`), `S4_A` (`48cd0b13...`), `inference.py`, `dac_codec.py`, B2 & B3 byte-identical |

**Final Recommendation:** **`PROMOTION RECOMMENDED`** (held in [exp23_1b4_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/exp23_1b4_candidate.py); Production untouched pending engineering review).
