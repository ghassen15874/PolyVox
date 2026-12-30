# Experiment 22.1 — Repeated Miss & Reuse-Distance Analysis

**Sources:** [trace_pass1_initial.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass1_initial.json), [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json), [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json), [raw_analysis_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase1/raw_analysis_metrics.json).

---

## 1. Exact AR Miss Count Distribution (`3,343` Unique Keys, `7,538` Total Misses)

| AR Misses (`mc`) | Unique Keys | Total Misses (`mc × keys`) | Repeated Misses (`(mc-1) × keys`) | AR-Only Keys (`2,246`): Admitted / Never Admitted | Shared PF+AR Keys (`1,097`): AR-Touched / Untouched |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `1,539` | `1,539` | `0` | `67` / `962` | `99` / `411` |
| `2` | `753` | `1,506` | `753` | `67` / `425` | `89` / `172` |
| `3` | `448` | `1,344` | `896` | `80` / `226` | `54` / `88` |
| `4` | `243` | `972` | `729` | `51` / `118` | `32` / `42` |
| `5` | `148` | `740` | `592` | `53` / `50` | `29` / `16` |
| `6` | `99` | `594` | `495` | `39` / `24` | `33` / `3` |
| `7` | `74` | `518` | `444` | `51` / `0` | `23` / `0` |
| `8` | `27` | `216` | `189` | `22` / `0` | `5` / `0` |
| `9` | `11` | `99` | `88` | `10` / `0` | `1` / `0` |
| `10` | `1` | `10` | `9` | `1` / `0` | `0` / `0` |
| **Total** | **`3,343`** | **`7,538`** | **`4,195`** | **`441` / `1,805`** | **`365` / `732`** |

- **`1,804` unique keys (`54.0%` of unique AR keys) missed `>= 2` times**, producing `5,999` total misses (`79.6%` of all AR misses) and all **`4,195` repeated misses**.
- Every key missing `>= 7` times (`113` keys) eventually gained admission, whereas **`843` AR-only keys missing `2–6` times were NEVER admitted once**, accumulating `2,394` total misses and **`1,551` repeated misses**.

---

## 2. Disjoint Classification of All `4,195` Repeated Misses

| Disjoint Evidence Category | Unique Keys | Total Misses | Repeated Misses | Share of `4,195` | Observed Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **A. AR-Only Keys Never Admitted (`ar_last_used` absent)** | `1,805` | `3,356` | **`1,551`** | **`36.97%`** | Rejected at `maybe_admit` on **every** miss (`0` cache admissions ever) |
| **B. Shared PF+AR Evicted in PF, Never Admitted/Hit in AR (`last_used <= 2731`, not in `pf_lfu_map`)** | `711` | `1,248` | **`537`** | **`12.80%`** | Rejected on every AR miss (even with `+1` PF `freq` carryover) |
| **C. PF-End Resident (`L38–39`), Evicted at `F00`, Never Re-admitted/Hit** | `21` | `37` | **`16`** | `0.38%` | Blasted out by `F00 L00–L19` flush, then rejected on later AR misses |
| **D. Keys Admitted or Hit `>= 1×` in AR (`last_used > 2731`)** | `806` | `2,897` | **`2,091`** | **`49.85%`** | Mix of initial rejections before admission + post-eviction reloads |
| **Total Disjoint Sum** | **`3,343`** | **`7,538`** | **`4,195`** | **`100.00%`** | — |

### Cross-Check with Live `reloaded_after_prior_eviction` Measurement (`gate_cap160.json`)
- [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json) directly recorded **`reloaded_after_prior_eviction = 1,388`** (`33.09%` of `4,195`), counting every AR miss whose key was previously resident (`pf_lfu_map` or an earlier AR admission).
- By exact subtraction (`4,195 - 1,388`), **`2,807` repeated misses (`66.91%` of all repeated misses)** occurred **WITHOUT prior cache residency/eviction** (`2,088` in Groups A+B that never entered the AR cache, plus `719` pre-admission repeated rejections on Group D keys before they cleared `v_freq`).
- Therefore, **admission rejection (`5,960` total rejections; `2,807` repeated misses before admission) is `2.02×` larger than post-eviction reloads (`1,388`)** as a source of repeated AR misses.

---

## 3. Miss-to-Miss Reuse-Distance Distribution (`4,195` Consecutive Miss Pairs)

*(Limitation documented in [trace_integrity_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase1/trace_integrity_report.md): Because the `1,742` hit events lack per-`eid` logs in `trace_pass1_initial.json`, these gaps measure consecutive observed **miss-to-miss** intervals for the same `(lid, eid)` key, with intra-unit step ordering `±7`.)*

### Inter-Frame Gap Distribution (`frame_idx_curr - frame_idx_prev`)
| Inter-Miss Frame Gap | Repeated Misses | Share of `4,195` | Cumulative Share |
| :---: | :---: | :---: | :---: |
| **`1` frame (immediate next token)** | **`1,813`** | **`43.22%`** | **`43.22%`** |
| `2` frames | `435` | `10.37%` | `53.59%` |
| `3` frames | `319` | `7.60%` | **`61.19%`** |
| `4–5` frames | `414` | `9.87%` | **`71.06%`** |
| `6–10` frames | `623` | `14.85%` | `85.91%` |
| `11–28` frames | `591` | `14.09%` | `100.00%` |

- **Frame-gap summary:** Median = **`2` frames**, Mean = **`4.62` frames**.
- **Request-step gap (`320` AR requests/frame, `±7`):** Min = `313`, p10 = `319`, p25 = `320`, **Median = `641` requests**, p75 = `1,924`, p90 = `3,840`, Max = `8,965`.
- **Same-layer miss-sequence gap (within `lid`):** Min = `1` (`8` misses/frame/layer max), p10 = `4`, **Median = `15` misses**, p75 = `44`, p90 = `85`, Max = `226`.

---

## 4. Prefill-Frequency Carryover Bias (`pf_freq = 1` Not Reset at AR Entry)
All `2,731` Prefill expert keys enter AR with `pf_freq[k] = 1` retained inside `OnlineVramExpertCache.freq` ([vram_expert_cache_engine.py#L155](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L155)), whereas the `2,246` AR-only keys start at `freq = 0`:

| Total AR Misses on Key | Shared PF+AR Admission/Touch Rate | AR-Only Admission Rate | Carryover Multiplier |
| :---: | :---: | :---: | :---: |
| **`mc = 1`** | **`19.41%`** (`99 / 510`, up to `F28`) | **`6.51%`** (`67 / 1,029`, **all in `F0–F1`**) | **`2.98×`** |
| **`mc = 2`** | **`34.10%`** (`89 / 261`) | **`13.62%`** (`67 / 492`) | **`2.50×`** |
| **`mc = 3`** | **`38.03%`** (`54 / 142`) | **`26.14%`** (`80 / 306`) | `1.45×` |
| **Overall** | **`33.27%`** (`365 / 1,097`) | **`19.63%`** (`441 / 2,246`) | **`1.69×`** |

At `mc = 1`, `0 / 1,029` AR-only single-miss keys entered after `F01`, whereas `99` shared PF keys entered across `F00–F28` (and `74 / 160` end-resident `F28` keys came from Prefill) simply from carrying `pf_freq = 1` across `reset_stats()`.
