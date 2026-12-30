# Experiment 22.2 — Phase 2: Baseline Offline Replay Validation

**Simulator:** [run_offline_sim.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/run_offline_sim.py) (`validate_baseline_exact`, `AdaptiveLFUCache`)  
**Ground-Truth References:** [full_ar_trace.jsonl](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/full_ar_trace.jsonl) & [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json)

---

## 1. Phase 2 Acceptance Checklist (All Must Pass Before Ablations)

| Validation Criterion | Captured Production (`S4_A`) | Baseline Offline Replay | Result |
| :--- | :---: | :---: | :---: |
| Total `lookup` requests (`Prefill + AR`) | `12,011` (`2,731 + 9,280`) | **`12,011` (`2,731 + 9,280`)** | **EXACT MATCH (`12,011 / 12,011`)** |
| Step-by-step `(req_idx, phase, frame_idx, lid, eid, outcome, slot_id)` | `12,011` lookup events | **`12,011` identical tuples** | **100% EVENT-BY-EVENT MATCH** |
| Total `maybe_admit` decisions (`Prefill + AR`) | `10,269` (`2,731 + 7,538`) | **`10,269`** | **EXACT MATCH (`10,269 / 10,269`)** |
| Step-by-step `(at_step, lid, eid, decision, victim_key)` | `10,269` admit events | **`10,269` identical tuples & victims** | **100% DECISION & VICTIM MATCH** |
| Prefill hit / miss / admit / evict | `0 / 2,731 / 2,731 / 2,571` | **`0 / 2,731 / 2,731 / 2,571`** | **EXACT MATCH** |
| AR hit / miss / unique miss / repeated miss | `1,742 / 7,538 / 3,343 / 4,195` | **`1,742 / 7,538 / 3,343 / 4,195`** | **EXACT MATCH (`18.77%`)** |
| AR admissions / evictions / rejections | `1,578 / 1,578 / 5,960` | **`1,578 / 1,578 / 5,960`** | **EXACT MATCH** |
| Live-audited `reloads_after_eviction` (`gate_cap160.json`) | `1,388` | **`1,388`** (`35` first-AR PF evict + `1,353` AR repeats) | **EXACT MATCH** |
| Per-layer (`40`) & per-frame (`29`) hits/misses | `audit_promoted` + `trace_pass1` | Identical across all `40` layers & `29` frames | **100% MATCH** |
| Final `pf_cache` & `ar_cache` snapshots (`lfu_map`, `last_used`, `freq`) | `audit_promoted.json` | **`pf_cache_bit_exact=True`, `ar_cache_bit_exact=True`** | **BIT-FOR-BIT IDENTICAL** |

*Gate Result:* Baseline offline replay satisfies every Phase 2 exactness criterion with zero divergence, unlocking Phase 3 isolated policy experiments.
