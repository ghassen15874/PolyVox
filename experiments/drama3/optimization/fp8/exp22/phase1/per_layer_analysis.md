# Experiment 22.1 — Per-Layer Cache Behavior & Global Pool Imbalance

**Sources:** [trace_pass1_initial.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/trace_pass1_initial.json), [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json), [gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json), [gate_cap200.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap200.json), [gate_cap216.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap216.json), [raw_analysis_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase1/raw_analysis_metrics.json).

---

## 1. Layer-Depth Summary (`40` MoE Layers × `232` AR Requests = `9,280`)

| Layer Band | Requests | AR Hits (`%`) | AR Misses | Sum of Unique Keys / Layer | Repeated Misses | Pure Never-Admitted Repeated Misses | End Resident Slots (`160`) | Avg Slots / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L00–L07`** | `1,856` | **`31` (`1.67%`)** | `1,825` | `1,011` (`126.4/L`) | `814` | `464` *(AR-only)* | **`5`** (`3.1%`) | `0.63` |
| **`L08–L15`** | `1,856` | `167` (`9.00%`) | `1,689` | `744` (`93.0/L`) | `945` | `385` *(AR-only)* | `16` (`10.0%`) | `2.00` |
| **`L16–L23`** | `1,856` | `283` (`15.25%`) | `1,573` | `637` (`79.6/L`) | `936` | `294` *(AR-only)* | `30` (`18.8%`) | `3.75` |
| **`L24–L31`** | `1,856` | **`658` (`35.45%`)** | `1,198` | `471` (`58.9/L`) | `727` | `208` *(AR-only)* | `50` (`31.3%`) | `6.25` |
| **`L32–L39`** | `1,856` | **`603` (`32.49%`)** | `1,253` | `480` (`60.0/L`) | `773` | `200` *(AR-only)* | **`59`** (`36.9%`) | **`7.38`** |
| **All `40` Layers** | **`9,280`** | **`1,742` (`18.77%`)** | **`7,538`** | **`3,343`** | **`4,195`** | **`1,551`** | **`160` (`100%`)** | `4.00` |

### Key Structural Asymmetries Observed
1. **Routing Skew Varies Strongly With Layer Depth:** Shallow layers (`L00–L05`) touch `125–137` unique experts out of `232` requests (~`1.7–1.9` avg uses/key), whereas deep layers (`L26–L36`) concentrate on `38–65` unique experts (~`3.6–6.1` avg uses/key).
2. **Global `v_freq` Competition Starves `L00–L12`:** Because all `40` layers share one global `v_freq` admission floor (`min(lfu_map)` reaching `6` at `F28`), highly skewed deep layers (`L24–L39`) capture **`109 / 160` (`68.1%`)** of all resident slots (`L00–L04`, `L09`, `L12` end with **`0` slots**; `L01` & `L03` record `0 / 232` hits!). Consequently, even repeated short-term shallow experts missing **`6` times** (e.g., `(4, 47)`, `(8, 198)`, `(8, 23)`, `(10, 2)`, `(10, 26)`) are permanently rejected.
3. **Capacity Expansion (`160 -> 216`) Reinforces Deep/Mid Layers Only:** In [gate_cap200.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap200.json) and [gate_cap216.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap216.json), adding `+56` slots (`160 -> 216`) shifted end residency `(L0–7 / L8–23 / L24–39)` from `5 / 46 / 109` to `6 / 75 / 135` — `55 / 56` extra slots went to `L8–L39` and only `+1` slot went to `L0–L7`.

---

## 2. Complete Per-Layer Breakdown (`L00–L39`, `232` AR Requests Each)

| `lid` | PF Reads | AR Hits (`%`) | AR Misses | Unique AR Keys | Repeated Misses | Never-Admitted Keys (`Rep Misses`) | AR Touched Keys | End Resident (`160`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `79` | `1` (`0.43%`) | `231` | `133` | `98` | `111` (`69`) | `22` | `0` |
| `1` | `97` | `0` (`0.00%`) | `232` | `134` | `98` | `110` (`59`) | `24` | `0` |
| `2` | `96` | `2` (`0.86%`) | `230` | `134` | `96` | `114` (`67`) | `20` | `0` |
| `3` | `83` | `0` (`0.00%`) | `232` | `137` | `95` | `113` (`61`) | `24` | `0` |
| `4` | `85` | `1` (`0.43%`) | `231` | `129` | `102` | `108` (`72`) | `21` | `0` |
| `5` | `66` | `4` (`1.72%`) | `228` | `125` | `103` | `100` (`65`) | `25` | `1` |
| `6` | `60` | `21` (`9.05%`) | `211` | `112` | `99` | `97` (`70`) | `15` | `3` |
| `7` | `61` | `2` (`0.86%`) | `230` | `107` | `123` | `86` (`64`) | `21` | `1` |
| `8` | `66` | `12` (`5.17%`) | `220` | `99` | `121` | `77` (`68`) | `22` | `3` |
| `9` | `70` | `12` (`5.17%`) | `220` | `96` | `124` | `82` (`74`) | `14` | `0` |
| `10` | `71` | `9` (`3.88%`) | `223` | `108` | `115` | `87` (`77`) | `21` | `2` |
| `11` | `83` | `20` (`8.62%`) | `212` | `98` | `114` | `80` (`62`) | `18` | `1` |
| `12` | `80` | `12` (`5.17%`) | `220` | `102` | `118` | `80` (`67`) | `22` | `0` |
| `13` | `57` | `26` (`11.21%`) | `206` | `84` | `122` | `65` (`59`) | `19` | `2` |
| `14` | `69` | `48` (`20.69%`) | `184` | `73` | `111` | `53` (`54`) | `20` | `5` |
| `15` | `66` | `28` (`12.07%`) | `204` | `84` | `120` | `57` (`57`) | `27` | `3` |
| `16` | `57` | `48` (`20.69%`) | `184` | `72` | `112` | `52` (`50`) | `20` | `5` |
| `17` | `63` | `36` (`15.52%`) | `196` | `78` | `118` | `59` (`46`) | `19` | `5` |
| `18` | `78` | `25` (`10.78%`) | `207` | `81` | `126` | `61` (`58`) | `20` | `2` |
| `19` | `66` | `48` (`20.69%`) | `184` | `79` | `105` | `62` (`51`) | `17` | `2` |
| `20` | `69` | `36` (`15.52%`) | `196` | `69` | `127` | `48` (`52`) | `21` | `6` |
| `21` | `65` | `27` (`11.64%`) | `205` | `82` | `123` | `61` (`53`) | `21` | `3` |
| `22` | `70` | `37` (`15.95%`) | `195` | `85` | `110` | `67` (`52`) | `18` | `4` |
| `23` | `64` | `26` (`11.21%`) | `206` | `91` | `115` | `72` (`67`) | `19` | `3` |
| `24` | `65` | `43` (`18.53%`) | `189` | `74` | `115` | `56` (`52`) | `18` | `4` |
| `25` | `61` | `56` (`24.14%`) | `176` | `75` | `101` | `57` (`49`) | `18` | `3` |
| `26` | `62` | `89` (`38.36%`) | `143` | `56` | `87` | `34` (`35`) | `22` | `6` |
| `27` | `57` | `109` (`46.98%`) | `123` | `57` | `66` | `40` (`27`) | `17` | `7` |
| `28` | `59` | `45` (`19.40%`) | `187` | `68` | `119` | `46` (`46`) | `22` | `6` |
| `29` | `59` | `94` (`40.52%`) | `138` | `57` | `81` | `36` (`38`) | `21` | `8` |
| `30` | `54` | **`125` (`53.88%`)** | `107` | `38` | `69` | `21` (`20`) | `17` | `9` |
| `31` | `61` | `97` (`41.81%`) | `135` | `46` | `89` | `25` (`23`) | `21` | `7` |
| `32` | `57` | `83` (`35.78%`) | `149` | `46` | `103` | `26` (`30`) | `20` | `8` |
| `33` | `55` | `83` (`35.78%`) | `149` | `55` | `94` | `32` (`26`) | `23` | `9` |
| `34` | `58` | `69` (`29.74%`) | `163` | `65` | `98` | `46` (`44`) | `19` | `5` |
| `35` | `57` | `88` (`37.93%`) | `144` | `64` | `80` | `46` (`40`) | `18` | `8` |
| `36` | `69` | `81` (`34.91%`) | `151` | `59` | `92` | `39` (`34`) | `20` | `7` |
| `37` | `70` | `61` (`26.29%`) | `171` | `74` | `97` | `56` (`44`) | `18` | `5` |
| `38` | `63` | `53` (`22.84%`) | `179` | `61` | `118` | `37` (`39`) | `24` | `8` |
| `39` | `103` | `85` (`36.64%`) | `147` | `56` | `91` | `38` (`29`) | `18` | `9` |

*(Note: "Never-Admitted Keys (`Rep Misses`)" sums Group A + Group B per layer from [raw_analysis_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase1/raw_analysis_metrics.json).)*
