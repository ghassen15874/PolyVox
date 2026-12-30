# Experiment 22.2 — Phases 3 & 4: Isolated Single-Change Policy Ablation Results

**Fixed Capacity:** `cache_cap = 160` (`480.12 MiB` VRAM cache pool unchanged) across **`9,280` AR requests** (`3,343` unique keys = `3,343` compulsory misses).  
**Source Data:** [raw_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/raw_metrics.json) (`isolated_results` & `clairvoyant_belady_bounds`).  
*(Note: No E2E speedups are inferred or projected from offline miss deltas.)*

---

## 1. Clairvoyant Theoretical Reference Bound (`cap = 160`, Offline Belady MIN)
- **Global Belady OPT (`cap = 160`):** `3,626` hits (`39.07%`), `5,654` misses (`+1,884` hits vs. `S4_A`).
- **Per-Layer Belady OPT (`0/2/4/6/8`):** `2,913` hits (`31.39%`); **Equal `4/layer`:** `2,613` hits (`28.16%`).

---

## 2. Complete Phase 3 Single-Change Policy Comparison (`A`–`F` vs. Control `Baseline_S4_A`)

| Policy Name | Family | Hits (`Δ`) | Hit Rate (`Δ pp`) | Misses (`Δ`, `Rel %`) | Repeated Misses (`Δ`) | Reloads After Evict | Pre-Adm Repeats | Rejections (`% Miss`) | Evictions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F3_per_layer_adaptive_lfu_0_2_4_6_8`** | **F** | **`1,937` (`+195`)** | **`20.87%` (`+2.10`)** | **`7,343` (`-195`, `-2.59%`)** | `4,002` (`-193`) | `953` | `3,096` | `6,327` (`86.2%`) | **`1,016`** |
| **`F2_band_weighted_lfu_1_2_4_6_7`** | **F** | **`1,897` (`+155`)** | **`20.44%` (`+1.67`)** | **`7,383` (`-155`, `-2.06%`)** | `4,042` (`-153`) | `1,080` | `3,010` | `6,205` (`84.0%`) | `1,178` |
| **`C4_freq_cap_6`** | **C** | **`1,869` (`+127`)** | **`20.14%` (`+1.37`)** | **`7,411` (`-127`, `-1.68%`)** | `4,068` (`-127`) | `1,367` | `2,736` | `5,654` (`76.3%`) | `1,757` |
| **`D2_tinylfu_doorkeeper_step1600`** | **D** | `1,806` (`+64`) | `19.46%` (`+0.69`) | `7,474` (`-64`, `-0.85%`) | `4,131` (`-64`) | `1,639` | `2,527` | `5,555` (`74.3%`) | `1,919` |
| **`C5_freq_cap_8`** | **C** | `1,802` (`+60`) | `19.42%` (`+0.65`) | `7,478` (`-60`, `-0.80%`) | `4,135` (`-60`) | `1,346` | `2,824` | `5,878` (`78.6%`) | `1,600` |
| **`Baseline_S4_A` (Control)** | **—** | **`1,742` (`+0`)** | **`18.77%` (`+0.00`)** | **`7,538` (`+0`, `+0.00%`)** | **`4,195` (`+0`)** | **`1,388`** | **`2,842`** | **`5,960` (`79.1%`)** | **`1,578`** |
| `B6_decay_every_10f` | B | `1,741` (`-1`) | `18.76%` (`-0.01`) | `7,539` (`+1`, `+0.01%`) | `4,196` (`+1`) | `1,642` | `2,589` | `5,607` (`74.4%`) | `1,932` |
| `E2_lfu_always_admit` | E | `1,739` (`-3`) | `18.74%` (`-0.03`) | `7,541` (`+3`, `+0.04%`) | `4,198` (`+3`) | `4,233` | `0` | `0` (`0.0%`) | `7,541` |
| `A2_reset_all_pf_state` | A | `1,738` (`-4`) | `18.73%` (`-0.04`) | `7,542` (`+4`, `+0.05%`) | `4,199` (`+4`) | `1,636` | `2,563` | `5,669` (`75.2%`) | `1,713` |
| `A1_reset_pf_freq_only` | A | `1,727` (`-15`) | `18.61%` (`-0.16`) | `7,553` (`+15`, `+0.20%`) | `4,210` (`+15`) | `1,710` | `2,535` | `5,674` (`75.1%`) | `1,879` |
| `B5_decay_every_8f` | B | `1,722` (`-20`) | `18.56%` (`-0.21`) | `7,558` (`+20`, `+0.27%`) | `4,215` (`+20`) | `1,795` | `2,455` | `5,337` (`70.6%`) | `2,221` |
| `B4_decay_every_5f` | B | `1,712` (`-30`) | `18.45%` (`-0.32`) | `7,568` (`+30`, `+0.40%`) | `4,225` (`+30`) | `2,421` | `1,839` | `4,291` (`56.7%`) | `3,277` |
| `D1_tinylfu_step1600_cap15` | D | `1,711` (`-31`) | `18.44%` (`-0.33`) | `7,569` (`+31`, `+0.41%`) | `4,226` (`+31`) | `2,427` | `1,834` | `4,284` (`56.6%`) | `3,285` |
| `F1_per_layer_equal_4_lfu` | F | `1,655` (`-87`) | `17.83%` (`-0.94`) | `7,625` (`+87`, `+1.15%`) | `4,286` (`+91`) | `1,286` | `3,052` | `6,158` (`80.8%`) | `1,467` |
| `E4_lrfu_frame_penalty_0.5` | E | `1,636` (`-106`) | `17.63%` (`-1.14`) | `7,644` (`+106`, `+1.41%`) | `4,301` (`+106`) | `634` | `3,702` | `7,015` (`91.8%`) | `629` |
| `B3_decay_every_4f` | B | `1,631` (`-111`) | `17.58%` (`-1.19`) | `7,649` (`+111`, `+1.47%`) | `4,306` (`+111`) | `2,931` | `1,410` | `3,135` (`41.0%`) | `4,514` |
| `C3_freq_cap_4` | C | `1,482` (`-260`) | `15.97%` (`-2.80`) | `7,798` (`+260`, `+3.45%`) | `4,455` (`+260`) | `2,029` | `2,461` | `5,070` (`65.0%`) | `2,728` |
| `D4_wtinylfu_win8_prot80_w1600` | D | `1,384` (`-358`) | `14.91%` (`-3.86`) | `7,896` (`+358`, `+4.75%`) | `4,553` (`+358`) | `4,588` | `0` | `5,876` (`74.4%`) | `7,896` |
| `D3_wtinylfu_win16_prot80_w1600` | D | `1,344` (`-398`) | `14.48%` (`-4.29`) | `7,936` (`+398`, `+5.28%`) | `4,593` (`+398`) | `4,628` | `0` | `5,919` (`74.6%`) | `7,936` |
| `C2_freq_cap_3` | C | `960` (`-782`) | `10.34%` (`-8.43`) | `8,320` (`+782`, `+10.37%`) | `4,977` (`+782`) | `2,998` | `2,014` | `4,150` (`49.9%`) | `4,170` |
| `B2_decay_every_2f` | B | `721` (`-1,021`) | `7.77%` (`-11.00`) | `8,559` (`+1,021`, `+13.54%`) | `5,216` (`+1,021`) | `5,119` | `132` | `258` (`3.0%`) | `8,301` |
| `E5_lrfu_step_lambda_0.999` | E | `687` (`-1,055`) | `7.40%` (`-11.37`) | `8,593` (`+1,055`, `+14.00%`) | `5,255` (`+1,060`) | `112` | `5,212` | `8,435` (`98.2%`) | `158` |
| `E3_lru_2hit_doorkeeper` | E | `193` (`-1,549`) | `2.08%` (`-16.69`) | `9,087` (`+1,549`, `+20.55%`) | `5,746` (`+1,551`) | `3,968` | `1,811` | `3,341` (`36.8%`) | `5,746` |
| `C1_freq_cap_2` | C | `104` (`-1,638`) | `1.12%` (`-17.65`) | `9,176` (`+1,638`, `+21.73%`) | `5,833` (`+1,638`) | `4,661` | `1,207` | `2,501` (`27.3%`) | `6,675` |
| `B1_decay_every_1f` | B | `15` (`-1,727`) | `0.16%` (`-18.61`) | `9,265` (`+1,727`, `+22.91%`) | `5,922` (`+1,727`) | `5,957` | `0` | `0` (`0.0%`) | `9,265` |
| `E1_pure_lru` | E | **`0` (`-1,742`)** | **`0.00%` (`-18.77`)** | `9,280` (`+1,742`, `+23.11%`) | `5,937` | `5,972` | `0` | `0` | `9,280` |
| `E6_slru_prob80_prot80` / `E7` | E | **`0` (`-1,742`)** | **`0.00%` (`-18.77`)** | `9,280` (`+1,742`, `+23.11%`) | `5,937` | `5,972` | `0` | `0` | `9,280` |

---

## 3. Core Physical Insights from Phase 3 Isolated Ablations

1. **Why Global Pure LRU / SLRU (`E1`, `E6`, `E7`) Collapse to `0.00%` (`0` Hits):**
   - Each AR frame issues `320` requests (`40` layers × `8` experts) across a **`160`-slot global pool (`0.50` frames of capacity!)**. Under any global pure-LRU eviction (`E1`, `E6`, `E7`), `320 > 160` steps guarantee **100% loop-thrashing eviction before the next token reaches the same layer**.
   - Therefore, **global scan resistance** (protecting hot items from unselective eviction) is mandatory in a shared `160`-slot pool. Removing admission filtering (`E2_lfu_always_admit`) causes `evictions` to jump `4.8×` (`1,578 -> 7,541`) for `-3` hits, and fast global decay (`B1–B3`) destroys scan resistance (`0.16–17.58%`).
2. **Why Skewed Per-Layer Partitioning (`F3`, `F2`) Yields the Largest Single-Change Gain (`+195` Hits):**
   - `F1` equal partitioning (`4` slots × `40` layers) **loses `-87` hits** because `L0–L7` have weak reuse skew (`126` unique keys/layer).
   - Matching cache capacity to layer skew (`F3: 0/2/4/6/8` per layer = `160` total) increases hits to **`1,937` (`+195`, `-2.59%` misses)** while cutting evictions **`35.6%` (`1,578 -> 1,016`)**, because partitioning **eliminates inter-layer interference** across the `320`-request loop.
3. **Why Frequency Capping (`C4_freq_cap_6`: `+127` Hits) Outperforms Faster Global Decay (`B`):**
   - Capping global `freq` at `6` prevents early hot experts from inflating to `12–38` while preserving strong scan resistance (`1,757` evictions vs. `1,578`), allowing `F20–F28` challengers to reach parity at `6` hits and improving late frames (`F20: 25.31% vs 22.81%`, `F23: 15.94% vs 13.12%`, `F28: 9.69% vs 7.19%`).
4. **Why Prefill Reset Alone (`A1`, `A2`) Is Neutral (`-4` to `-15` Hits):**
   - Simply resetting Prefill state (`A2`) removes Prefill carryover bias without changing the global `v_freq` runaway in `F04–F28`.

---

## 4. Frame-Level Hit-Rate Progression & Occupancy Snapshots (Selected Families)

| Policy | `F00` | `F01` | `F07` | `F17` | `F20` | `F23` | `F26` | `F28` | Band Occupancy (`L0-7/8-23/24-39` at `F07 -> F28`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Baseline_S4_A` | `0.00%` | `13.44%` | `28.12%` | `28.12%` | `22.81%` | `13.12%` | `8.75%` | `7.19%` | `6/55/99 -> 5/46/109` |
| `C4_freq_cap_6` | `0.00%` | `13.44%` | `28.12%` | `28.12%` | `25.31%` | `15.94%` | `10.31%` | `9.69%` | `6/55/99 -> 6/61/93` |
| `D2_tinylfu_doorkeeper_step1600` | `0.00%` | `13.44%` | `24.38%` | `26.88%` | `22.81%` | `12.19%` | `10.31%` | `10.94%` | `6/60/94 -> 7/59/94` |
| `F2_band_weighted_lfu_1_2_4_6_7` | `2.50%` | `17.50%` | `29.38%` | `29.69%` | `22.50%` | `12.19%` | `9.06%` | `6.88%` | Static `8 / 48 / 104` |
| `F3_per_layer_adaptive_lfu_0_2_4_6_8` | `2.19%` | `18.75%` | `29.69%` | `29.38%` | `23.44%` | `12.19%` | `8.75%` | `6.88%` | Static `0 / 48 / 112` |
| `E1_pure_lru` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0 / 32 / 128` (loops out) |

**Metadata Overhead:** `AdaptiveLFUCache` variants (`A–C`, `F`) use `lfu_map + freq + last_used` (`~150 KiB` CPU RAM, `0 B` extra VRAM); `D2` adds a `doorkeep_set` (`< 30 KiB` CPU); `F` partitioned LRU (`OrderedDict`) uses even less CPU metadata (`~40 KiB`, no `freq` or `last_used` dicts).
