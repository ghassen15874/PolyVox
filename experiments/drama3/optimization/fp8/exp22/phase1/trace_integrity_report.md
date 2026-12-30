# Experiment 22.1 — Trace Integrity & Revalidation Report

**Reference Source:** [raw_analysis_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase1/raw_analysis_metrics.json)

---

## 1. Compatibility Proof: Using `S0` Event Trace (`trace_pass1_initial.json`) for Production `S4_A`

Although [trace_pass1_initial.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass1_initial.json) was captured on `S0` (`OOO_W4` before `S4_A` Prefill lookahead promotion), **its AR cache trajectory is verified bit-identical to production `S4_A`**:
1. Comparing [audit_s0_backup.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_s0_backup.json) (`S0`) vs. [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json) (`S4_A`), `pf_cache` and `ar_cache` dictionaries (`step_counter`, `hits`, `misses`, `admissions`, `evictions`, `admission_rejections`, `lfu_map`, `last_used`, `freq`) match **100% identically (`True == True`)**.
2. Across [trace_pass1_initial.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass1_initial.json) and [trace_pass2_warm.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass2_warm.json), all `1,160` `(frame_idx, lid)` AR units have **100% identical hit counts, miss counts, and `submit_idx`-ordered miss `eid` lists** (only `comp_rank` I/O completion order varies across runs; `misses_out` entries in `trace_pass1` are stored in `comp_rank` order).
3. All `2,731` Prefill expert reads in `trace_pass1_initial.json` match the `2,731` keys in `audit_promoted.json["pf_cache"]["last_used"]` identically (`100%` set equality).
4. Aggregate AR totals across `trace_pass1_initial.json` (`1,742` hits + `7,538` misses = `9,280` requests, `3,343` unique miss keys, `1,097` shared PF+AR keys) match [audit_io.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/runs/audit_io.json) (`S4_A`), [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json) (`S4_A`), and [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json) (`S4_A`) to the exact integer.

---

## 2. Revalidation of Experiment 20's Reported Metrics (Definition Audit)

| Exp 20 Claimed Figure | Revalidated Status & Exact Source Evidence |
| :--- | :--- |
| **"7,538 AR cache misses"** | **VERIFIED EXACT** (`9,280` AR requests = `1,742` hits + `7,538` misses in `audit_promoted.json` & `trace_pass1_initial.json`). |
| **"3,343 unique expert keys"** | **VERIFIED EXACT FOR BOTH MISSES AND TOTAL AR KEYS:** `gate_cap160.json` directly logged `unique_ar_miss_keys = 3,343` AND `unique_ar_total_keys = 3,343`. *(Because all `160` PF-end-resident keys in `L38–L39` are evicted during `F00 L00–L19` before `F00` reaches `L38`, every AR key misses at least once.)* |
| **"18.77% S4_A cache hit rate"** | **VERIFIED EXACT** (`1,742 / 9,280 = 18.7716%`). *(Prefill hit rate = `0.00%`, `0 / 2,731`.)* |
| **"55.7% of misses were repeated reads"** | **NUMERICALLY EXACT (`4,195 / 7,538 = 55.65%`)**, representing `total_misses - unique_miss_keys`. |
| **"4,195 repeated reads of experts previously loaded and subsequently evicted"** | **DEFINITION INACCURATE / CONFLATED:** `4,195` is `(total_AR_misses - unique_AR_miss_keys)`. Live cache instrumentation in [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json) shows **`reloaded_after_prior_eviction = 1,388`** (`33.09%` of `4,195`). The remaining **`2,807` repeated misses (`66.91%`)** occurred on misses **never yet admitted to cache** (repeated `admission_rejections`, including **`2,088`** repeated misses across `2,516` uncached keys in Groups A+B that were **never admitted into the AR cache even once**!). |

---

## 3. Trace Coverage & Analytical Boundaries
- **100% Observed Directly:**
  - Every Prefill key `(lid, eid)` (`2,731`) and Prefill-end residency (`160` keys in `L38–39`).
  - Every AR miss `(frame_idx, lid, submit_idx, eid)` (`7,538` events) and every `(frame_idx, lid)` unit hit count (`1,742` hits across `1,160` units).
  - Whether each unique AR key (`3,343`) was ever hit or admitted during AR (`last_used > 2731` in `audit_promoted.json`), its final post-frame-20 decayed `freq` (if `>= 1`), and final `160` resident keys (`ar_lfu_map`).
  - Exact live count of post-eviction reloads (`1,388` in `gate_cap160.json`), admissions (`1,578`), evictions (`1,578`), and admission rejections (`5,960`).
- **Not Directly Observed (Explicitly Bounded):**
  - Individual `eid`s of the `1,742` AR cache **hits** (only unit-level `(frame_idx, lid)` hit counts exist). Consequently, **exact hit-aware reuse distances** (hit-to-miss or miss-to-hit step gaps) cannot be observed from stored logs; Section 4 reports **directly observed miss-to-miss inter-arrival gaps** (with intra-unit step uncertainty `±7` requests) and explicitly labels per-group rejection counts.
  - Exact per-admission victim `(lid, eid)` at the moment of each of the `1,578` evictions (cannot reconstruct intermediate eviction timestamps without running a simulation, which is prohibited in Phase 1).
