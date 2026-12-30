# Experiment 21A — Production Promotion (`cache_cap: 160 -> 216`) Report

**Date:** 2026-12-08  
**Promotion Outcome:** **`ROLLED BACK TO S4_A — NOT PROMOTED`**  
**Current Restored Production Engine (`S4_A` Verified Byte-Identical):**  
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
- Backup Preserved: [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

---

## 1. Pre-Promotion Safety Checkpoint
Before modifying production code:
- Verified `S4_A` production SHA256 `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` and untouched hashes for `src/inference.py` and `src/dac_codec.py`.
- Created byte-identical backup [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py).
- Verified GPU idle (`0%` util, `8 MiB / 4,096 MiB` used, `39 C`), AC power online (`1`), no compute apps running, and `MemAvailable = 12,753.72 MiB` (`13,059,812 kB`).

## 2. Single-Variable Production Change Applied & Tested
- Changed ONLY line 80 of [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py):
  - `cache_cap: int = 160` -> `cache_cap: int = 216` (`diff -u` = `+1/-1` lines).
- Tested candidate production SHA256: `a21f4ad0d222701279bce458d387d5cacc1ebef939a78531791c284fe037b461`.
- Preserved Adaptive LFU (`decay_every_frames=20`), admission/eviction, `io_workers=4`, `pinned_pool_size=24`, `n_miss_slots=8`, `vram_dense_mb=2740`, Prefill `S4_A`, AR `OOO_W4`, FP8 dequantization, CUDA streams/events, and CPU affinity unchanged.

## 3. Post-Promotion Correctness & Safety Gate (`s4b_gate.json` — PASSED)
Executed directly on `PromotedDrama3Engine(MODEL_DIR)` via [validate_s4b_promotion.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/promotion/validate_s4b_promotion.py) (`--worker gate`):
- **Token Parity:** `319/319` (`29` frames, exact `torch.equal` vs `S4_A`).
- **Natural EOS:** `True` (`eos_token_id = 248046`).
- **WAV SHA256:** `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` (exact).
- **Cache Integrity (`audit_invariants=True`):** `cache_cap = 216`, `step_counter = 12011`, `hits = 2,092 (22.54%)`, `misses = 7,188`, `admissions = 1,908`, `evictions = 1,908`, `resident_count = 216` (`6 / 75 / 135`), all keys/slot IDs valid and unique (`0..215`), all resident float scales finite.
- **Pinned-Buffer Integrity:** `24/24` exact pinned slots restored, `pinned_slot_sync_waits = 0`.
- **VRAM Safety:** `peak_ar_alloc_mib = 3,661.28 MiB`, `peak_ar_reserved_mib = 3,700.0 MiB`, **`guard_headroom_mib = 88.8 MiB >= 64.0 MiB`** below `3,788.8 MiB`, zero CUDA errors/OOMs.
- **Host Memory (`s4b_gate`):** `VmSwap = 0.0 MiB`, `VmHWM = 4,052.79 MiB`, `MemAvailable = 12,494.06 -> 10,406.64 MiB`, `pswpout = 3,610`, `pswpin = 2,125`.
- **Instrumented Component Breakdown *(separate from clean runs)*:** `prefill_bb_s = 10.2644 s`, `prefill_tower_s = 3.0726 s`, `prefill_total_s = 13.3379 s`, `ar_s = 18.9780 s`, `dac_plus_tail_s = 3.0890 s`, `e2e_s = 35.4049 s`.

## 4. Clean Uninstrumented Production Benchmark (`3` Fresh Subprocesses)

| Run / Reference | `cache_cap` | `prefill_total_s` | `ar_s` | `dac_plus_tail_s` | `e2e_s` | Peak Alloc / Res (`MiB`) | Guard Margin | `pswpout` | `VmSwap` | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S4_B` Clean Run 1** | `216` | `13.2505` | `16.6508` | `2.1106` | **`32.0120`** | `3,661.28 / 3,700.0` | `88.8 MiB` | `5,740` | `0.0 MiB` | `319/319`, WAV OK |
| **`S4_B` Clean Run 2** | `216` | `12.4542` | `15.8287` | **`7.1272`** | **`35.4101`** | `3,661.28 / 3,700.0` | `88.8 MiB` | **`38,946`** | `0.02 MiB` | `319/319`, WAV OK |
| **`S4_B` Clean Run 3** | `216` | `12.2651` | `16.0260` | **`9.2198`** | **`37.5109`** | `3,661.28 / 3,700.0` | `88.8 MiB` | **`48,362`** | **`22.2 MiB`** | `319/319`, WAV OK |
| **`S4_B` Clean Median** | `216` | `12.4542` | `16.0260` | `7.1272` | **`35.4101`** | `3,661.28 / 3,700.0` | `88.8 MiB` | `max 48,362` | `max 22.2` | `3/3` exact |
| *Historical `S4_A` (Exp 16)* | `160` | `12.7655` | `17.1143` | *~1.83* | `31.7114` | `3,493.24 / 3,532.0` | `256.8 MiB` | `0` | `0.0 MiB` | `319/319`, WAV OK |
| *Session `S4_A` (Exp 21A)* | `160` | `12.1254` | `16.3011` | `~1.95` | `30.3642` | `3,493.24 / 3,532.0` | `256.8 MiB` | `0–15,972` | `0.0 MiB` | `319/319`, WAV OK |
| *Isolated `cap=216` (Exp 21A)* | `216` | `11.9965` | `15.8769` | `~1.82` | `29.6852` | `3,661.28 / 3,700.0` | `88.8 MiB` | `0` (`5/5`) | `0.0 MiB` | `319/319`, WAV OK |

### Post-Run Root-Cause Control Pair (Same Session After Run 3)
To test whether `pswpout = 38,946–48,362` and `dac_plus_tail_s = 7.13–9.22 s` were caused by `cache_cap=216` itself (note `self.vram_cache.release()` frees the VRAM pool before `codec.pth` loads) or by transient host memory/swap activity, a single uninstrumented `S4_A` (`cache_cap=160`) control run was executed followed immediately by a clean `S4_B` (`cache_cap=216`) check:
- **Same-Session `S4_A` (`cap=160`) Control:** `prefill=13.2513 s`, `ar=16.0389 s`, `dac=2.2722 s`, **`e2e=31.5624 s`**, `VmSwap=0.0 MiB`, `pswpout=2,592`, `pswpin=13,439`, `SwapUsed: 3,201.94 -> 3,201.29 MiB`.
- **Same-Session `S4_B` (`cap=216`) Check:** `prefill=12.8914 s`, `ar=15.7439 s`, `dac=2.3596 s`, **`e2e=30.9949 s`**, `VmSwap=0.0 MiB`, **`pswpout=0`**, `pswpin=2,687`, `SwapUsed: 3,201.17 -> 3,196.36 MiB`.

**Diagnosis:** While `cache_cap=216` passed correctness, VRAM guard headroom (`88.8 MiB`), and AR latency improvement (`16.0260 s` clean median, `15.7439 s` control), during Clean Runs 2–3 the host (`SwapUsed` rising `2,974 -> 3,267 MiB`, `MemAvailable ~12.5 GiB`, active IDE/desktop memory pressure, `swappiness=60`) triggered heavy anonymous swap-out (`pswpout = 38,946–48,362`, `VmSwap = 22.2 MiB`) during the `1.8 GiB` `codec.pth` load (`dac_plus_tail_s = 7.13–9.22 s`), inflating clean median E2E to `35.4101 s`.

## 5. Rollback Execution & Verification
Per **Section 5 (Rollback conditions)** (`Unacceptable host memory pressure or swap activity appears` and `Production execution differs unexpectedly from the validated isolated candidate`):
1. Immediately restored [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) from byte-identical backup [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py).
2. Verified `diff -u` is empty (`0` differences), line 80 reads `cache_cap: int = 160`, and SHA256 matches `S4_A`: `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`.
3. Production state remains **`S4_A`** (`NOT PROMOTED` to `S4_B`). Manual recovery / rollback command:
   ```bash
   cp -a experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py src/drama3_optimized_engine.py
   sha256sum src/drama3_optimized_engine.py
   ```
