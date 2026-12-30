# Experiment 22.1 — Artifact Inventory

**Date:** 2026-12-08  
**Investigation Mode:** Strictly Read-Only (No inference, no benchmark, no production changes)  
**Protected Production State (`S4_A` Verified):**
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` (`cache_cap=160`)
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

---

## 1. Source Code & Policy Implementation References
- [OnlineVramExpertCache](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L86-L215): Defines `lookup`, `maybe_admit`, `maybe_decay_frame`, `step_counter`, `freq`, `last_used`, and `lfu_map`.
- [PromotedDrama3Engine](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L72-L93): Production `S4_A` instantiation (`cache_cap=160`, `cache_policy="adaptive_lfu"`, `decay_every_frames=20`, `io_workers=4`, `pinned_pool_size=24`, `vram_dense_mb=2740`).

---

## 2. Discovered Trace, Snapshot, & Aggregate Artifacts

| Artifact | Engine / Variant | Trace Scope & Granularity | Cache Coverage |
| :--- | :--- | :--- | :--- |
| [trace_pass1_initial.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass1_initial.json) (`7.24 MB`) | `S0` (Exp 16 Phase 1, bit-identical AR cache path to `S4_A`) | Unit & Miss-Event Trace (`360` PF units + `1,160` AR units = `29 × 40`) | All `2,731` PF reads (`eid`s); all `9,280` AR requests (`hits`+`misses` per `(frame_idx, lid)`); exact `7,538` AR miss `eid`s ordered by `submit_idx` & `comp_rank`. Hit `eid`s (`1,742`) are **not** stored individually. |
| [trace_pass2_warm.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass2_warm.json) (`7.24 MB`) | `S0` (Exp 16 Phase 1 warm run) | Unit & Miss-Event Trace (`360` PF + `1,160` AR units) | Confirms 100% deterministic `submit_idx`-ordered miss `eid`s and per-unit `hits`/`misses` match `trace_pass1_initial.json`. |
| [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json) (`568 KB`) | **Production `S4_A`** (Exp 16 Gate 4) | Full End-of-Prefill & End-of-AR Cache State Snapshots (`pf_cache`, `ar_cache`) | Complete `lfu_map` (`160`), `last_used` (`2,731` PF / `3,172` AR keys), `freq` (`2,731` PF / `2,668` post-decay AR keys), plus scalar counts (`step=12011, hits=1742, misses=7538, adm=1578, evict=1578, rej=5960`). |
| [audit_s0_backup.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_s0_backup.json) (`568 KB`) | `S0` Rollback Backup (Exp 16 Gate 4) | Full End-of-Prefill & End-of-AR Cache State Snapshots | Bit-identical `pf_cache` and `ar_cache` dictionaries to `audit_promoted.json` (`S4_A`). |
| [audit_S4_A.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/runs/audit_S4_A.json) | Isolated `S4_A` (Exp 16 Phase 3) | End-of-Prefill & End-of-AR Cache State Snapshots | Matching scalar & `lfu_map`/`last_used`/`freq` snapshots. |
| [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json) / [phase2_gates_summary.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/phase2_gates_summary.json) | `S4_A` (`160`) vs. Isolated `cap=200` & `S4_B` (`216`) | Instrumented Live Cache Lifecycle Audit | Direct measurement of `unique_ar_total_keys=3,343`, `unique_ar_miss_keys=3,343`, `repeated_miss_reads_within_ar=4,195`, **`reloaded_after_prior_eviction=1,388`** (`160`) / `1,454` (`200`) / `1,477` (`216`), and per-layer end residency (`40` layers). |
| [audit_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/audit_cap160.json), [audit_cap200.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/audit_cap200.json), [audit_cap216.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/audit_cap216.json) | `S4_A` (`160`) & Isolated `200`/`216` | Instrumented Audit Aggregates | Component timings (`ar_io_wait_s`, `h2d_dma_sum_ms`), aggregate cache counters, NVMe physical reads. |
| [audit_io.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/runs/audit_io.json) (`13.8 KB`) | **Production `S4_A`** (Exp 20) | Instrumented I/O & Access-Pattern Aggregates | Shard seek metrics, `prefill_and_ar_shared_expert_keys=1,097`, `ar_total_expert_reads=7,538`, `ar_unique_expert_keys=3,343`, `ar_repeated_reads=4,195`, `ar_cache_step=12,011`. |
| [timeline.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment18/runs/timeline.json) | **Production `S4_A`** (Exp 18) | Sampled GPU Layer Timelines & Aggregates | Sampled `ar_f15_l10` & `prefill_l10_first12_misses` GPU timings + aggregate hit/miss counts. |
| [exp21a_r_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/revalidation/exp21a_r_results.json) & `exp20/runs/clean_run*.json` | `S4_A` & Isolated `S4_B` | Clean Uninstrumented E2E Aggregates | E2E/Prefill/AR/DAC latency, VRAM, host swap/meminfo (no internal cache event trace). |

---

## 3. Unavailable Artifacts (Explicitly Noted)
- **Complete per-request `(frame_idx, lid, eid)` hit `eid` stream (`1,742` hits):** No saved artifact logs the individual `eid`s of the `1,742` AR hits (only per-`(frame_idx, lid)` hit counts exist in `trace_pass1_initial.json`).
- **Mid-run eviction event log `(step, evicted_key, admitted_key)`:** No artifact logs individual per-admission eviction tuples over time; only end-of-Prefill and end-of-AR `lfu_map` / `last_used` / `freq` snapshots (`audit_promoted.json`) and aggregate live counts (`reloaded_after_prior_eviction = 1,388` in `gate_cap160.json`) are recorded.
