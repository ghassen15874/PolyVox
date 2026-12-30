# Experiment 16 — `S4_A` Gated Promotion Report (Clean Gate 4 Retry: **PROMOTED**)

**Date:** 2026-12-08  
**Promoted Production File:** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`)  
**Rollback Backup Preserved:** [drama3_optimized_engine.s0_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/drama3_optimized_engine.s0_backup.py) (`SHA256: 78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`)  
**Applied Patch:** [gate3_promoted_s4a.patch](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate3_promoted_s4a.patch) (`SHA256: c047b45a5b7c09aa7f67dbfa2db5edf1dfecc0886298f34e4822bf392b61f5f2`)

## Final Verdict: **PROMOTED**

After verifying the byte-identical `S0` backup and patch checksums, terminating the frozen background `mousepad` process (`PID 124767` spinning at `99.8% CPU` on `trace_pass1_initial.json`), confirming AC power (`ACAD/online=1`, `intel_pstate`, `balance_performance` EPP, boost up to `4.30 GHz`), idle GPU (`8 MiB / 4,096 MiB`, `0%` GPU-Util), and `~12.0 GiB MemAvailable`, [gate3_promoted_s4a.patch](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate3_promoted_s4a.patch) was cleanly reapplied and **all Gate 4 acceptance criteria passed with zero defects and rock-solid repeatability**:

| Gate 4 Clean Retry Acceptance Criterion | Requirement | Observed Measurement | Status |
| :--- | :--- | :--- | :---: |
| **Token parity** | `319/319` exact tokens | `319/319` (`tokens_exact=True`) across all 5 Gate 4 runs (`s0_backup`, `promoted` audit, `prod r1..r3`) | **PASS** |
| **WAV SHA256 parity** | `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` | Identical across all 5 Gate 4 runs (`29` frames, EOS `248046`, finite audio, valid RVQ) | **PASS** |
| **Cache invariance** | Identical Prefill & AR cache snapshots | `pf_cache` (`step=2,731`) and `ar_cache` (`step=12,011`, `1,742` hits / `7,538` misses) **100% identical** | **PASS** |
| **Fault-injection safety** | `24/24` slots restored, `0` writes after release | `test_2A..2D` all passed on live `PromotedDrama3Engine._run_backbone_layer` (`0` writes after release) | **PASS** |
| **VRAM guard** | `<= 3,788.8 MiB` reserved guard respected | Identical `3,493.24 MiB` allocated, `3,532.00 MiB` reserved on every run | **PASS** |
| **Clean E2E speedup** | Median E2E improvement `>= 0.5000 s` vs. `34.9263 s` clean `S0` | **`31.7114 s` median** (**`-3.2149 s` / `-9.20%`**, `std = 0.0268 s`) | **PASS (6.43x gate)** |
| **No AR regression** | No unexplained AR regression | `ar_s` = `17.0858–17.1222 s` (median **`17.1143 s`** vs. `17.9707 s` clean `S0`) | **PASS** |

---

## Pre-Retry Host Cleanup & Integrity Checks

1. **Rollback verification before patching:** `src/drama3_optimized_engine.py` and `drama3_optimized_engine.s0_backup.py` verified at `78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`; `gate3_promoted_s4a.patch` verified at `c047b45a5b7c09aa7f67dbfa2db5edf1dfecc0886298f34e4822bf392b61f5f2`.
2. **Stuck process resolved:** Identified and terminated `PID 124767` (`/usr/bin/mousepad .../trace_pass1_initial.json` spinning at `99.8% CPU`, `412 MiB` RSS) that caused the previous Gate 4 `38.3329 s` contention rollback. Host returned to clean idle (`cpu_util = 4.4%–9.3%`, `MemAvailable = 12,034–12,050 MiB`, `Cached = 8,701–8,795 MiB`, `ACAD/online = 1`, `intel_pstate balance_performance`, `GPU 0% / 8 MiB`).
3. **Patch identity confirmed:** `patch -p0 < gate3_promoted_s4a.patch` applied cleanly with identical diff body (`PATCH_BODY_IDENTICAL`).

---

## Clean Retry Gate 4 Validation Results

Recorded in [experiment16_gate4_postmerge_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_gate4_postmerge_results.json):

### 1. Post-Merge Fault Injection & Cache-Invariance Audit

- **Fault injection (`test_2A..2D` directly on integrated `PromotedDrama3Engine._run_backbone_layer`):** Worker `OSError`, `maybe_admit` `RuntimeError` post-H2D (`8` pending DMA events preserved), `executor.submit` error, and clean post-fault recovery all passed with `24/24` unique slots restored and `0` writes after release.
- **Audit Parity Run (`s0_backup` vs. `promoted`):**
  - `s0_backup`: `prefill_bb = 12.6008 s`, `ar = 18.1742 s`, `e2e = 35.2547 s` (`pre cpu_util = 9.0%`, `Cached = 9,641.07 MiB`, `pswpout = 3,187`).
  - `promoted`: `prefill_bb = 10.0984 s` (**`-2.5024 s`**), `ar = 17.1064 s`, `e2e = 31.6435 s` (**`-3.6112 s`** vs. `s0_backup`, `pswpout = 0`), with `s4a_max_pinned_in_use = 24`, `s4a_prefill_lookahead_submitted = 2,411`, `s4a_prefill_chunks = 360`.
  - Both post-Prefill (`step_counter=2,731`) and post-AR (`step_counter=12,011`, `hits=1,742`, `misses=7,538`) cache maps (`lfu_map`, `last_used`, `freq`) matched bit-for-bit (`True`, `True`).

### 2. Clean Uninstrumented E2E Production Benchmarks (`r1..r3`)

| Run | Pre-Run `MemAvail` / `Cached` / `SwapUsed` (MiB) | Pre-Run `cpu_util` / Freq Mean (MHz) | Post-Run Freqs (MHz) | `init_s` | `prefill_bb_s` | `prefill_total_s` | `ar_s` | `dac_total_s` | **`total_generate_e2e_s`** | Peak RSS (MiB) | Swap `(in, out)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prod `r1`** | 12,034.0 / 8,701.5 / 2,707.6 | `4.4%` / 651.4 | 3,670–4,289 | 1.1534 | 10.2302 | 12.8110 | 17.1143 | 1.2202 | **31.7114** | 4,037.07 | (35, 0) |
| **Prod `r2`** | 12,050.4 / 8,794.8 / 2,707.5 | `7.1%` / 3,721.0 | 540–4,397 | 1.0360 | 10.1733 | 12.7106 | 17.1222 | 1.3638 | **31.6723** | 4,036.99 | (39, 0) |
| **Prod `r3`** | 12,040.9 / 8,754.2 / 2,707.5 | `9.3%` / 1,162.8 | 661–4,312 | 1.1790 | 10.1568 | 12.7655 | 17.0858 | 1.3411 | **31.7235** | 4,041.00 | (47, 0) |
| **Prod Median** | **12,040.9 / 8,754.2 / 2,707.5** | **`7.1%`** | — | **1.1534** | **10.1733** | **12.7655** | **17.1143** | **1.3411** | **31.7114** *(±0.0268)* | **4,037.07** | **(39, 0)** |
| **Clean `S0` Ref** | 11,645.8 / 7,923.7 / 1,885.8 | `6.4%` | — | 1.2352 | 12.5424 | 15.0802 | 17.9707 | 1.3447 | **34.9263** | 4,049.76 | (27, 0) |
| **Delta vs. `S0` Ref** | — | — | — | `-0.0818` | **`-2.3691 s`** (`-18.89%`) | **`-2.3147 s`** | `-0.8564` | `-0.0036` | **`-3.2149 s` (`-9.20%`)** | `-12.69` | **`pswpout=0`** |

*(Peak GPU VRAM identical on all runs: `3,493.24 MiB` allocated / `3,532.00 MiB` reserved.)*

---

## Overall Optimization Progression Summary

- **Original Config B Baseline:** `144.3070 s` E2E
- **Experiment 15 (`OOO_W4`) Clean Reference Baseline:** `35.0520 s` E2E (Verified clean `S0` baseline: **`34.9263 s`** E2E)
- **Experiment 16 (`S4_A` Prefill Cross-Chunk Pinned Lookahead + `OOO_W4`) Production:** **`31.7114 s` E2E median** (`4.55x` total speedup over Config B, **`-3.2149 s` / `-9.20%`** over clean `S0`, `319/319` tokens, exact WAV SHA256, `0` swap-outs).
