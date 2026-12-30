# Experiment 22.6 — Controlled `Comb17` Production Promotion Gate Report

**Date:** 2026-12-08  
**Final Verdict:** **`PERFORMANCE GATE INCONCLUSIVE`**  
**Active Production State:** Safely restored (rolled back) to byte-identical **`S4_A`** (`SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`, `cache_cap = 160`, `adaptive_lfu`) per fail-closed Phase 5 policy because the Phase 4 clean performance gate was contaminated by host memory/CPU pressure and did not pass cleanly.

---

## 1. Preflight & Approval Record

- **Phase 0 Read-Only Preflight:** Verified protected baseline hashes (`S4_A` `48cd0b...`, `src/inference.py` `e79274...`, `src/dac_codec.py` `da2c1f...`), Exp 22.4 checksums (`10/10 OK`), Exp 22.5 checksums (`77/77 OK`), byte-identical Exp 21A `S4_A` backup, and staged `Comb17` candidate (`047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`) in [exp22_6_preflight_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_preflight_report.md) and [promotion_manifest.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion_manifest.json).
- **Mandatory Approval Gate:** Stopped at Phase 0 cleanly and received explicit user authorization to execute Phases 1–5 continuously.
- **Phase 1 Pre-Promotion Safety Suite (`test_exp22_4a.py` -> `logs/phase1_test_exp22_4a.log`):** Passed all isolated safety checks prior to modifying production (`0 / 12,011` lookup divergences, `0 / 9,640` admit divergences, exact `319/319` tokens / EOS `248046` / WAV parity, `0` extra VRAM allocation, `24/24` pinned restored in both `gate` and AR-step-4 `fault` injection, post-`release()` calls blocked, D2D delta `-11.074 ms` net GPU & `-223.909 ms` CPU mgmt).

---

## 2. Original `S4_A` Backup Verification

- Immutable Phase 6 backup created before promotion at [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/drama3_optimized_engine.s4a_backup.py) (`chmod 444`):
  - **SHA-256:** `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
  - **Exp 21A Backup (`experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py`):** Untouched (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`).

---

## 3. Promoted Diff Verification & Final Production Hashes

- **During Phases 2–4 (Promoted `Comb17`):**
  - `src/drama3_optimized_engine.py` matched the exact preflight-approved candidate (`047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`, `cmp -s` `CANDIDATE_BYTE_IDENTICAL_OK`) and [approved_preflight.diff](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/approved_preflight.diff) (`275` diff lines; verified active config in [promotion_verify.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/promotion_verify.json): `policy = "hybrid_comb17"`, `cap = 160`, `quotas = [0]*8 + [2]*8 + [4]*8 + [6]*8 + [8]*8`, `pool_bytes = 503,439,360`).
- **After Fail-Closed Rollback (Phase 5 Final State):**
  - [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): **`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`** (`S4_A`, `cmp -s` byte-identical to backup)
  - [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): **`e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`** (NEVER modified)
  - [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): **`da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`** (NEVER modified)

---

## 4. Phase 3 Post-Promotion Correctness Gate (All `3` Workloads Passed `100%`)

Executed via [run_exp22_6_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/run_exp22_6_gates.py) (`--phase3`, `audit_d2d=False`, `audit_events=False`, [exp22_6_correctness_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_correctness_results.json)):

| Workload | Tokens / Frames / EOS | Reference WAV SHA-256 Exact | AR Hits | Peak VRAM Alloc / Res (`Headroom`) | `VmSwap` | `resident_after_close` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`ref_hello29`** | `319` / `29` / `EOS 248046` | `4b5391...1d092` (**TRUE**) | `2,371` | `3,493.24` / `3,532.00 MiB` (`256.8 MiB`) | `0.0 MiB` | `0` |
| **`short_prompt`** | `649` / `59` / `EOS 248046` | `9f6288...997c2` (**TRUE**) | `3,787` | `3,493.91` / `3,532.00 MiB` (`256.8 MiB`) | `0.0 MiB` | `0` |
| **`long90`** | `990` / `90` / `max=90` | `e47a0d...2036c` (**TRUE**) | `6,530` | `3,495.18` / `3,534.00 MiB` (`254.8 MiB`) | `0.0 MiB` | `0` |

Zero token divergences, zero WAV mismatches, zero CUDA errors, zero OOMs, and zero resource leaks occurred in Phase 3 (nor in any of the `9` runs in Phase 4 — **`12 / 12` post-promotion runs passed correctness `100%`**).

---

## 5. Phase 4 Clean Post-Promotion E2E Results Per Workload (`9` Runs, `audit_d2d=False`)

From [exp22_6_post_promotion_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_post_promotion_results.json) & `raw_runs/phase4_*.json` compared against Exp 22.5 clean uninstrumented `S4_A` baselines:

| Workload | Phase 4 `Comb17` Runs (E2E s) | Phase 4 Med / Mean E2E (Std) | Exp 22.5 `S4_A` Med E2E | Exp 22.5 `Comb17` Med E2E | Phase 4 Med `AR` (vs `S4_A` AR) | Phase 4 `pswpout` / `pgmajfault` / `VmSwap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ref_hello29`** | `35.0075`, `34.5157`, `34.9814` | `34.9814` / `34.8349 s` (`0.2767`) | `31.2904 s` (`Δ = -3.6910 s`) | `30.4682 s` | `18.2618 s` (vs `16.6395 s`) | `0` / `1,614–1,648` / `0.0 MiB` |
| **`short_prompt`** | `61.9849`, `61.8113`, `65.2812` | `61.9849` / `63.0258 s` (`1.9552`) | `59.8588 s` (`Δ = -2.1261 s`) | `58.4552 s` | `44.6086 s` (vs `44.2908 s`) | **`625–490,219`** / **`1,907–18,992`** / **`1,112.52 MiB`** |
| **`long90`** | `85.0749`, `82.9954`, `83.6453` | `83.6453` / `83.9052 s` (`1.0638`) | `83.0910 s` (`Δ = -0.5543 s`) | `81.1518 s` | **`62.6307 s`** (vs `63.6382 s`, **`+1.0075 s`**) | **`0–116,240`** / **`2,762–20,595`** / `0.0 MiB` |

---

## 6. Host-Pressure Contamination Analysis

Objective telemetry proves the Phase 4 latency delta was caused by severe host-memory and background-CPU contention rather than a `Comb17` regression:
1. **`MemAvailable` Deficit & Background Contention:** During Exp 22.5, pre-run `MemAvailable` was `12,310.9 – 12,784.5 MiB` and idle `loadavg` was `~0.5–1.5`. During Exp 22.6 Phase 3 & Phase 4 (`19:48–20:01Z`), `firefox-esr` + child web processes (`>1.2 GiB` active RSS) and background activity held `loadavg` at **`3.56 – 4.22`** before runs started and compressed `MemAvailable` to **`10,439 – 10,607 MiB`** (`~2.0 GiB` lower than Exp 22.5) across `ref_hello29` and `short_prompt`.
2. **Swap Thrashing (`short_prompt`, `long90`):** `short_prompt` experienced `pswpout` on all three runs (`625`, `2,505`, and **`490,219`** pages), `pgmajfault` up to **`18,992`**, host `SwapUsed` jumping `3,183.8 -> 4,939.5 MiB`, and **`1,112.52 MiB` of worker `VmSwap`** on `run3`. `long90 run1` suffered `pswpout = 116,240` and `pgmajfault = 20,595`.
3. **Unchanged Subsystems Slowed Across the Board (`ref_hello29`):** Although `ref_hello29` had `pswpout = 0`, `pgmajfault` jumped to `1,614–1,648` (vs `377–720` in Exp 22.5), `ar_expert_io_wait_s` doubled from `~3.8 s` to `7.78–7.87 s`, and **even unchanged `DAC+Tail` jumped `+0.80 s`** (`1.99 s -> 2.77–2.93 s`).
4. **Post-Rollback `S4_A` Control Confirmation:** Immediately after restoring `S4_A` in Phase 5 (`20:03Z`), the clean `S4_A` `ref_hello29` smoke run (`adaptive_lfu`, `cap=160`) took **`35.1073 s` E2E** under the same host state — matching Phase 4 `Comb17` (`34.9814 s` median) and directly proving the slowdown was host-wide environmental contention rather than `Comb17`.
5. **Deterministic Cache & `long90` AR:** Even under `load = 3.8–4.0` and `pgmajfault = 2,762–20,595`, `Comb17` achieved exact `2,371` / `3,787` / `6,530` AR hits and `long90` AR median **`62.6307 s`** still beat Exp 22.5 `S4_A` (`63.6382 s`) by **`+1.0075 s`**.

Because the Phase 4 performance measurements were heavily contaminated by host swap and memory pressure, the performance gate is classified as **`PERFORMANCE GATE INCONCLUSIVE`**.

---

## 7. VRAM & Resource-Safety Results

- Peak VRAM during all `12` promoted runs (`Phase 3` + `Phase 4`) was **identical** to `S4_A`: `3,493.24` / `3,532.00 MiB` (`ref_hello29`), `3,493.91` / `3,532.00 MiB` (`short_prompt`), `3,495.18` / `3,534.00 MiB` (`long90`), maintaining `>= 254.8 MiB` headroom under `3,788.8 MiB`.
- `cache_resident_after_close = 0` on all `12 / 12` runs; post-cleanup GPU memory `<= 8.189 MiB` alloc / `<= 28.0 MiB` reserved; `0` CUDA errors; `0` OOMs.

---

## 8. Rollback Execution & Verification Evidence

Per fail-closed Phase 5 policy (`Phase 4` did not pass cleanly), `S4_A` was immediately restored via IDE-aware edit from [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/drama3_optimized_engine.s4a_backup.py) and verified in [rollback_verification.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/rollback/rollback_verification.json):
- `src/drama3_optimized_engine.py` SHA-256 == `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` (`cmp -s` `S4A_RESTORE_BYTE_IDENTICAL_OK`).
- Minimal `S4_A` smoke test (`ref_hello29`): `policy = "adaptive_lfu"`, `cap = 160`, `319` tokens (`29` frames), natural EOS `True`, WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `ar_hits = 1,742`, `ar_misses = 7,538`, `resident_after_close = 0`.
- Rollback procedure remains verified, executable, and documented in [rollback_instructions.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/rollback/rollback_instructions.md). No second promotion attempt was made.

---

## 9. Final Production Configuration

- **Active Production Engine:** **`S4_A`** (`PromotedDrama3Engine`, `cache_policy = "adaptive_lfu"`, `cache_cap = 160`, `decay_every_frames = 20`, `io_workers = 4`, `pinned_pool_size = 24`, `vram_dense_mb = 2740`).
- **SHA-256:** `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`.

---

## 10. Explicit List of Files Modified / Created

- **Production source modified & restored:** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (promoted temporarily during Phases 2–4 to `047b1be...`, then restored in Phase 5 to byte-identical `S4_A` `48cd0b...`). `src/inference.py` and `src/dac_codec.py` were NEVER modified.
- **Documentation updated:** [OPTIMIZATION_PROGRESS_LOG.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/OPTIMIZATION_PROGRESS_LOG.md).
- **Phase 6 deliverables (`experiments/exp22/phase6/`):** [exp22_6_preflight_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_preflight_report.md), [promotion_manifest.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion_manifest.json), [run_exp22_6_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/run_exp22_6_gates.py), [exp22_6_correctness_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_correctness_results.json), [exp22_6_post_promotion_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_post_promotion_results.json), [exp22_6_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/exp22_6_report.md), [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/SHA256SUMS), `promotion/*`, `rollback/*`, `raw_runs/*`, `logs/*`.
