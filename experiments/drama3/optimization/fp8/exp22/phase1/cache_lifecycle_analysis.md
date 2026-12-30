# Experiment 22.1 — Observed `S4_A` Cache Lifecycle Analysis

**Sources:** [OnlineVramExpertCache](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L86-L204), [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json), [trace_pass1_initial.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass1_initial.json), [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json), [raw_analysis_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase1/raw_analysis_metrics.json).

---

## 1. End-to-End Lifecycle Counters (`step_counter = 1 .. 12,011`)

| Phase | Steps | Total Requests | Unique Keys | Hits (`%`) | Misses | Admissions | Evictions | Admission Rejections (`% of misses`) | End Resident |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill (`24` tokens, `chunk=8`)** | `1 .. 2,731` | `2,731` | `2,731` | `0` (`0.00%`) | `2,731` | `2,731` | `2,571` | `0` (`0.00%`) | `160` (`L38`: `57`, `L39`: `103`) |
| **AR Decode (`29` frames, `fidx=0..28`)** | `2,732 .. 12,011` | `9,280` | `3,343` | `1,742` (`18.77%`) | `7,538` | `1,578` | `1,578` | **`5,960` (`79.07%`)** | `160` (`L0–7/8–23/24–39 = 5/46/109`) |

*Note on `step_counter` boundary:* `reset_stats()` at [src/drama3_optimized_engine.py#L704](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L704) clears scalar counters (`hits`, `misses`, `admissions`, `evictions`, `admission_rejections`) right before AR Decode starts, **while leaving `step_counter` (`2,731`), `lfu_map` (`160` PF keys), `last_used` (`2,731` PF keys), and `freq` (`2,731` PF keys, each with `freq=1`) intact.**

---

## 2. Three Structural Phases of the Observed AR Cache Lifecycle

### Phase I — Frame 0 Total Flush of Prefill Residency (`F00`: `0 / 320` hits)
- Every one of the `2,731` Prefill accesses is unique (`pf_freq == 1`), so `pf_cache["lfu_map"]` enters AR holding `160` keys strictly from `L38` (`57`) and `L39` (`103`), all at `freq = 1` and `last_used in [2585, 2731]`.
- Because `F00` processes layers `L00 -> L39` (`8` experts/layer), `L00..L19` (`160` requests, `steps 2732..2891`) miss completely and call `maybe_admit` with `freq >= 1 >= v_freq (1)`, **evicting all `160` Prefill-end resident keys before `F00` even reaches `L20`** (`L38–39`).
- Direct verification in `audit_promoted.json` & `gate_cap160.json`: `0` keys had AR hits without missing in AR (`unique_ar_total_keys == unique_ar_miss_keys == 3,343`).

### Phase II — Early Rise & Peak Hit Rate (`F01..F19`, Before First Decay)
| Frame Range (`fidx`) | Req / Frame | Hits Range (`%`) | Misses Range | First-Time AR Miss / Frame | Repeat AR Miss / Frame | Observed Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `F00` | `320` | `0` (`0.00%`) | `320` | `320` | `0` | Complete eviction of PF `L38–39`; zero hits |
| `F01–F03` | `320` | `37–43` (`11.56–13.44%`) | `277–283` | `163–226` | `51–116` | Working set forming; `v_freq` still low (`1–2`) |
| `F04–F19` | `320` | **`56–90` (`17.50–28.12%`)** | `230–264` | `59–141` | `98–184` | Peak hit regime (`F07` & `F17` = `90 hits / 28.12%`); `decay_every_frames=20` has not fired yet, so early-frame popular experts accumulate high uncapped `freq` (`>10`) |

### Phase III — Post-Decay Lockout & Late-Frame Hit-Rate Collapse (`F20..F28`)
At `fidx = 20`, `maybe_decay_frame(20)` halves every `freq[k] //= 2` once (`decay_every_frames=20`), leaving resident keys at `freq >= 6` (verified at end of `F28`: min resident `freq = 6`, median `8`, max `19`) and removing `freq == 0` uncached keys (`3,172` keys in `last_used` vs. `2,668` remaining in `freq`). Starting at `F23`, new expert routing shifts dramatically (`first_ar_miss` surges from `63` at `F22` to `134` at `F23`), causing the cache hit rate to **collapse by ~3.5×**:

| `frame_idx` | `hits` (`%`) | `misses` | `first_ar_miss` | `repeat_ar_miss` | Policy Behavior |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `F19` (pre-decay) | `77` (`24.06%`) | `243` | `59` | `184` | High `v_freq` floor forming |
| `F20` (decay `//=2`) | `73` (`22.81%`) | `247` | `68` | `179` | First-time `F20+` miss starts at `freq=1` while resident floor stays `>= 4–6` |
| `F21` | `61` (`19.06%`) | `259` | `65` | `194` | `repeat_ar_miss` climbs |
| `F22` | `57` (`17.81%`) | `263` | `63` | `200` | Declining hit rate on shifted working set |
| `F23` | `42` (`13.12%`) | `278` | **`134`** | `144` | Routing shift doubles new keys (`63 -> 134`) |
| `F24` | `47` (`14.69%`) | `273` | `89` | `184` | New keys rejected despite repeat demand |
| `F25` | `41` (`12.81%`) | `279` | `99` | `180` | Continued starvation of late experts |
| `F26` | `28` (`8.75%`) | `292` | `117` | `175` | Hit rate below `9%` |
| `F27` | `29` (`9.06%`) | `291` | `54` | **`237`** | `74.1%` of all requests in `F27` are repeated misses |
| **`F28` (final)** | **`23` (`7.19%`)** | **`297`** | `129` | `168` | Final frame hit rate `3.9×` below `F17` peak |

---

## 3. End-of-Run Cache Residency Snapshot (`160` Resident Slots in `audit_promoted.json`)
- **Decayed `ar_freq` (`F28` end):** Minimum **`6`** (`37` keys), `7` (`33`), `8` (`24`), `9` (`21`), `10` (`19`), `11–19` (`26`); median `8.0`, max `19`.
- **Stale Resident Keys (`last_used` AR frame at end of `F28`):**
  - **`13` resident keys (`8.1%`)** had **not been accessed in `>= 10` frames** (`last_used <= F18`, including `1` untouched since `F13`).
  - **`56` resident keys (`35.0%`)** had **not been accessed in `>= 7` frames** (`last_used <= F21`).
  - **`99` resident keys (`61.9%`)** had **not been accessed in `>= 3` frames** (`last_used <= F25`).
  - Only `33 / 160` resident keys (`20.6%`) were actually hit or admitted in the final frame `F28`.
- **Late-Key Admission Lockout (`F20..F28`):** Out of **`818`** unique keys whose first AR request occurred in `F20..F28`, **`807` (`98.66%`) were NEVER admitted or hit in AR**, even though `236` of those `807` missed `2–6` times within those `9` frames (`601` misses).
