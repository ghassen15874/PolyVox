# Experiment 22.2 — Phase 5: Combined Policy Analysis & Interaction Effects

**Source:** [raw_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/raw_metrics.json) (`combined_results`), executed strictly after Phase 3 isolated ablations at fixed `cache_cap = 160`.

---

## 1. Combined Policy Performance Leaderboard (`17` Combinations vs. `Baseline_S4_A`)

| Combined Policy | Hits (`Δ`) | Hit Rate (`Δ pp`) | Misses (`Δ`, `Rel %`) | Repeated Misses | Reloads After Evict | Pre-Adm Repeats | Rejections | Evictions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8`** | **`2,371` (`+629`)** | **`25.55%` (`+6.78`)** | **`6,909` (`-629`, `-8.34%`)** | **`3,566`** | `1,250` | `2,334` | `4,834` | `1,979` |
| **`Comb06_F3_02468_plus_pure_lru`** | **`2,152` (`+410`)** | **`23.19%` (`+4.42`)** | **`7,128` (`-410`, `-5.44%`)** | `3,785` | `2,989` | `845` | `1,856` | `5,272` |
| **`Comb08_F3_02468_plus_lru_2hit`** | `2,142` (`+400`) | `23.08%` (`+4.31`) | `7,138` (`-400`, `-5.31%`) | `3,798` | `1,687` | `2,157` | `4,185` | `2,953` |
| **`Comb02b_F3_02468_fcap4_reset_pf`** | **`2,136` (`+394`)** | **`23.02%` (`+4.25`)** | **`7,144` (`-394`, `-5.23%`)** | `3,801` | `1,148` | `2,653` | `5,439` | **`1,545`** |
| **`Comb02c_F3_02468_fcap4_decay8f`** | `2,134` (`+392`) | `23.00%` (`+4.23`) | `7,146` (`-392`, `-5.20%`) | `3,804` | `1,214` | `2,638` | `5,490` | `1,656` |
| `Comb02_F3_02468_plus_fcap4` | `2,119` (`+377`) | `22.83%` (`+4.06`) | `7,161` (`-377`, `-5.00%`) | `3,819` | `1,169` | `2,698` | `5,447` | `1,714` |
| `Comb01_F3_02468_plus_fcap6` | `2,070` (`+328`) | `22.31%` (`+3.54`) | `7,210` (`-328`, `-4.35%`) | `3,869` | `948` | `2,968` | `6,008` | `1,202` |
| `Comb03_F3_02468_plus_decay10f_fcap6` | `2,050` (`+308`) | `22.09%` (`+3.32`) | `7,230` (`-308`, `-4.09%`) | `3,888` | `1,075` | `2,861` | `5,943` | `1,287` |
| `Comb07_F3_02468_plus_slru_p50` | `2,042` (`+300`) | `22.00%` (`+3.23`) | `7,238` (`-300`, `-3.98%`) | `3,897` | `3,099` | `845` | `1,856` | `5,382` |
| `Comb09_F2_12467_plus_fcap6` | `2,041` (`+299`) | `21.99%` (`+3.22`) | `7,239` (`-299`, `-3.97%`) | `3,897` | `1,078` | `2,868` | `5,845` | `1,394` |
| `Comb11_F2_12467_plus_decay10f_fcap6` | `2,022` (`+280`) | `21.79%` (`+3.02`) | `7,258` (`-280`, `-3.71%`) | `3,916` | `1,228` | `2,737` | `5,714` | `1,544` |
| `Comb10_F2_12467_plus_pure_lru` | `1,977` (`+235`) | `21.30%` (`+2.53`) | `7,303` (`-235`, `-3.12%`) | `3,960` | `4,010` | `0` | `0` | `7,303` |
| `Comb05_F3_02468_plus_reset_all_pf` | `1,963` (`+221`) | `21.15%` (`+2.38`) | `7,317` (`-221`, `-2.93%`) | `3,974` | `1,012` | `2,962` | `6,205` | `952` |
| `Comb04_F3_02468_plus_doorkeeper_w1600` | `1,895` (`+153`) | `20.42%` (`+1.65`) | `7,385` (`-153`, `-2.03%`) | `4,045` | `952` | `3,139` | `6,462` | `923` |
| `Comb14_global_fcap6_plus_doorkeeper` | `1,848` (`+106`) | `19.91%` (`+1.14`) | `7,432` (`-106`, `-1.41%`) | `4,089` | `1,320` | `2,804` | `5,850` | `1,582` |
| `Comb13_global_fcap6_plus_reset_all_pf` | `1,837` (`+95`) | `19.80%` (`+1.03`) | `7,443` (`-95`, `-1.26%`) | `4,100` | `1,616` | `2,484` | `5,434` | `1,849` |
| `Comb12_global_fcap6_plus_reset_pf_freq` | `1,831` (`+89`) | `19.73%` (`+0.96`) | `7,449` (`-89`, `-1.18%`) | `4,106` | `1,682` | `2,459` | `5,437` | `2,012` |
| `Comb16_global_doorkeeper_step1600_fcap8` | `1,806` (`+64`) | `19.46%` (`+0.69`) | `7,474` (`-64`, `-0.85%`) | `4,131` | `1,639` | `2,527` | `5,555` | `1,919` |
| `Comb15_global_fcap6_plus_decay10f` | `1,804` (`+62`) | `19.44%` (`+0.67`) | `7,476` (`-62`, `-0.82%`) | `4,133` | `1,599` | `2,569` | `5,516` | `1,960` |
| *Control: `Baseline_S4_A` (`cap=160`)* | *`1,742`* | *`18.77%`* | *`7,538`* | *`4,195`* | *`1,388`* | *`2,842`* | *`5,960`* | *`1,578`* |
| *Hardware Ref: `cap=216` (`+168 MiB`)* | *`2,092`* | *`22.54%`* | *`7,188` (`-350`)* | *`3,845`* | *`1,477`* | *`2,368`* | *`5,280`* | *`1,908`* |

---

## 2. Policy Interaction Analysis

1. **Super-Additive Synergy: Per-Layer Partitioning (`F3`) + Recency/Bounded-Freq (`Comb02b`, `Comb06`, `Comb17`):**
   - Alone in a global pool, `pure_lru` (`E1`) gets **`0` hits**, and `freq_cap=4` (`C3`) **loses `-260` hits** (`1,482`), because `320 > 160` requests/frame and weak global frequency ceilings cause cross-layer eviction churn.
   - Inside `F3` (`0/2/4/6/8` partitioned slots/layer), cross-layer eviction interference disappears: `F3 + pure_lru` jumps to **`2,152` hits (`+410`)**, and `F3 + fcap=4 + PF reset` jumps to **`2,136` hits (`+394`)** with **`1,545` evictions** (`-33` fewer than `S4_A`'s `1,578`!).
   - Combining both regimes cleanly (`Comb17`: `LFU(fcap=4)` where `q < 8`, `LRU` where `q == 8`) preserves scan resistance in `L8–L31` while unlocking instant recency adaptation in `L32–L39`, reaching **`2,371` hits (`+629`, `+6.78 pp`, `-8.34%` misses)** at `1,979` evictions (`33.4%` of the theoretical gap to `3,626` Belady OPT).
2. **Global Non-Partitioned Combinations Show Sub-Additive Tradeoffs (`Comb12–Comb16`):**
   - Combining `fcap=6` (`1,869`) with `reset_all_pf` (`1,837`), `decay_10f` (`1,804`), or `doorkeeper` (`1,848`) drops hits slightly below standalone `C4_freq_cap_6` (`1,869`), because weakening the global floor below `6` triggers mild global thrashing (`1,582 -> 2,012` evictions).
3. **Late-Frame Recovery (`F20–F28`):**
   - Baseline `S4_A` dropped to `22.81% -> 13.12% -> 8.75% -> 7.19%` across `F20 -> F23 -> F26 -> F28`.
   - `Comb02b` sustains `27.19% -> 15.31% -> 12.50% -> 9.06%`; `Comb06` sustains `27.81% -> 16.25% -> 25.00% -> 15.62%`; `Comb17` sustains **`29.06% -> 17.81% -> 20.00% -> 12.19%`**.
