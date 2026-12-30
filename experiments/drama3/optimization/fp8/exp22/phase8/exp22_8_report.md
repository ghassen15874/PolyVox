# Experiment 22.8 — Controlled `Comb17` Production Promotion Report

**Date:** 2026-12-08  
**Final Decision:** **`PROMOTION ROLLED BACK`**  
**Active Production State:** **`S4_A`** restored byte-identically (`SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`, `cache_cap = 160`, `adaptive_lfu`).

---

## 1. Hashes & Backup Verification

| Artifact | SHA-256 | Role / Status |
| :--- | :--- | :--- |
| Original `S4_A` Production & Phase 8 Backup ([drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/promotion/drama3_optimized_engine.s4a_backup.py)) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | Immutable `chmod 444` backup; **RESTORED (`cmp -s` exact)** |
| Candidate Applied in Phase 2 ([drama3_optimized_engine.comb17_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/drama3_optimized_engine.comb17_candidate.py)) | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | Byte-identical during Phase 2 (`PROMOTED_BYTE_IDENTICAL_OK`); rolled back after Phase 3 gate stop |
| Protected [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | UNCHANGED (exact pre & post) |
| Protected [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | UNCHANGED (exact pre & post) |

---

## 2. Phase 1 & Phase 2 Summary

- **Phase 1 Pre-Promotion Audit ([pre_promotion_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/promotion/pre_promotion_audit.json)):** Verified all expected `S4_A`, candidate, and protected hashes, `NO_ACTIVE_INFERENCE_OK`, `MemAvailable = 11,042,580 kB` (`10,783.8 MiB`), `SwapFree = 13,277,996 kB`, `gpu = 0% / 8 MiB / 42 °C`, and created immutable Phase 8 `S4_A` backup (`BACKUP_IDENTICAL_OK`).
- **Phase 2 Controlled Promotion:** Applied exact candidate (`047b1be...`) into `src/drama3_optimized_engine.py` via IDE-aware edits (`PROMOTED_BYTE_IDENTICAL_OK`, `cache_cap = 160`, `480.12 MiB` pool reuse).

---

## 3. Phase 3 Correctness & Safety Gate Outcome (`FAILED — TRIGGERED ROLLBACK`)

Executed [run_exp22_8_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/run_exp22_8_gates.py) (`--phase3`, logged in [phase3.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/logs/phase3.log)):
- **Failure Point:** `worker_correctness()` exited with code `1` (`AssertionError`) at line `255`:
  `assert headroom >= 64.0 and vm_delta["pswpout"] == 0 and vm_proc.get("VmSwap_MiB", 0.0) == 0.0`
- **Assertions That Passed Prior to Line 255 (`lines 250–254`):**
  - Token parity (`319/319`), `29` frames, natural EOS `248046`, WAV SHA-256 `4b5391...1d092`, finite audio.
  - Cache invariants: global occupancy `<= 160`, `0` quota violations, finite resident scales, `24/24` pinned buffers restored, `resident_after_close == 0`, post-release `lookup()`/`maybe_admit()` both raised `RuntimeError`, and `ar_hits == 2,371` / `ar_misses == 6,909`.
- **Host Pressure Cause Observed Immediately After Failure (`free -m`, `vmstat 1 3`, `ps --sort=-rss`):**
  - `MemAvailable` was `10,913 MiB`, while competing user browser processes spawned concurrently (`889263 Isolated Web Co` `911.7 MB` RSS / `34.4%` CPU, `888777 firefox-esr` `532.7 MB` / `14.7%` CPU, plus `889440`/`889184`/`889142`/`888927`/`889266` totaling `>2.5 GiB` RSS and `>50%` CPU), causing the `pswpout == 0` / `VmSwap == 0.0` safety assertion on line `255` to fail during the Phase 3 run.
- **Immediate Gate Stop:** Per Strict Safety Rule 7 (*"Stop immediately and rollback if any safety or correctness gate fails"*), fault-injection continuation and Phase 4 smoke benchmarking were skipped, no process killing or retry was performed, and immediate rollback was executed.

---

## 4. Phase 4 Smoke Benchmark

- **Skipped** due to immediate fail-closed rollback after the Phase 3 `pswpout == 0` / `VmSwap == 0.0` gate failure.

---

## 5. Rollback Execution & Verification Evidence ([rollback_smoke.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/promotion/rollback_smoke.json))

- Restored `src/drama3_optimized_engine.py` from Phase 8 immutable backup via IDE-aware edit: `S4A_RESTORE_BYTE_IDENTICAL_OK` (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`).
- Verified `src/inference.py` and `src/dac_codec.py` unchanged.
- Post-rollback `S4_A` `Hello29` smoke run passed completely:
  - `policy = "adaptive_lfu"`, `cap = 160`
  - `tokens = 319`, `frames = 29`, `natural_eos = true`
  - `wav_sha256 = 4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`
  - `ar_hits = 1,742`, `ar_misses = 7,538`, `resident_after_close = 0`
  - `e2e_s = 37.6371 s` (confirming continued host contention during rollback smoke as well).

---

## 6. Deliverables & Documentation

- [run_exp22_8_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/run_exp22_8_gates.py)
- [pre_promotion_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/promotion/pre_promotion_audit.json), [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/promotion/drama3_optimized_engine.s4a_backup.py), [rollback_smoke.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/promotion/rollback_smoke.json)
- [phase3.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/logs/phase3.log), [phase3_hello29.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/correctness/phase3_hello29.wav)
- [exp22_8_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/exp22_8_report.md)
- [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase8/SHA256SUMS)
- Updated [OPTIMIZATION_PROGRESS_LOG.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/OPTIMIZATION_PROGRESS_LOG.md); [README.md](file:///home/kali/Desktop/Drama3-AirLLM/README.md) Section 6 (`S4_A` `48cd0b...`) remains accurate to active production.
