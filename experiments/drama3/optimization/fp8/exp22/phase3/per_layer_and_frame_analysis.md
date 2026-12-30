# Experiment 22.3 — Per-Layer & Frame-Horizon Analysis

**Source:** [exp22_3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/exp22_3_results.json)

---

## 1. Per-Layer Band Hit Distribution Across Both Workloads (`%` of Band Requests)

### `reference_hello29` (`1,856` Requests per `8`-Layer Band)
| Policy | `L00–L07` | `L08–L15` | `L16–L23` | `L24–L31` | `L32–L39` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S4_A_baseline_lfu` | `31` (`1.67%`) | `167` (`9.00%`) | `283` (`15.25%`) | `658` (`35.45%`) | `603` (`32.49%`) |
| `F3_per_layer_adaptive_lfu_0_2_4_6_8` | `0` (`0.00%`) | `133` (`7.17%`) | `329` (`17.73%`) | `696` (`37.50%`) | `779` (`41.97%`) |
| **`Comb17_hybrid`** | `0` (`0.00%`) | `127` (`6.84%`) | **`355` (`19.13%`)** | **`764` (`41.16%`)** | **`1,125` (`60.61%`)** |
| *`Belady_MIN_OPT`* | *`212` (`11.42%`)* | *`509` (`27.42%`)* | *`684` (`36.85%`)* | *`1,078` (`58.08%`)* | *`1,143` (`61.58%`)* |

### `long90_62prompt` (`5,760` Requests per `8`-Layer Band)
| Policy | `L00–L07` | `L08–L15` | `L16–L23` | `L24–L31` | `L32–L39` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S4_A_baseline_lfu` | `46` (`0.80%`) | `446` (`7.74%`) | `965` (`16.75%`) | `1,923` (`33.39%`) | `2,155` (`37.41%`) |
| `F3_per_layer_adaptive_lfu_0_2_4_6_8` | `0` (`0.00%`) | `345` (`5.99%`) | `1,000` (`17.36%`) | `1,985` (`34.46%`) | `2,495` (`43.32%`) |
| **`Comb17_hybrid`** | `0` (`0.00%`) | `323` (`5.61%`) | **`1,001` (`17.38%`)** | **`2,023` (`35.12%`)** | **`3,179` (`55.19%`)** |
| *`Belady_MIN_OPT`* | *`805` (`13.98%`)* | *`1,461` (`25.36%`)* | *`1,998` (`34.69%`)* | *`2,885` (`50.09%`)* | *`3,373` (`58.56%`)* |

**Cross-Workload Layer Consistency:** On both `reference_hello29` and `long90_62prompt`, **`Comb17`'s `q = 8` LRU deep band (`L32–L39`) captures `98.4%` (`1,125 / 1,143`) and `94.2%` (`3,179 / 3,373`) of the global clairvoyant Belady MIN upper bound in `L32–L39`**, driving the majority of total hit gains (`+522` on `Hello world!`, `+1,024` on `long90`), while `L16–L31` (`LFU fcap=4`) improves cleanly on both workloads (`+132` on `Hello`, `+136` on `long90`) and `L00–L15` forfeits `71` (`Hello`) and `169` (`long90`) hits due to `0/2` shallow quota sizing.

---

## 2. Frame-Horizon Progression Comparison

### `reference_hello29` (`29` Frames)
| Window | `S4_A` | `F3_lfu` | **`Comb17`** | *`Belady_MIN`* |
| :--- | :---: | :---: | :---: | :---: |
| `F00–F09` (`3,200` req) | `17.59%` | `21.59%` | **`23.56%`** (`+5.97 pp`) | *`36.62%`* |
| `F10–F19` (`3,200` req) | `24.31%` | `26.38%` | **`30.03%`** (`+5.72 pp`) | *`42.38%`* |
| `F20–F28` (`2,880` req) | `13.92%` | `13.96%` | **`22.78%`** (`+8.86 pp`) | *`38.12%`* |

### `long90_62prompt` (`90` Frames = `3 × 30` Windows)
| Window | `S4_A` | `F3_lfu` | **`Comb17`** | *`Belady_MIN`* |
| :--- | :---: | :---: | :---: | :---: |
| `F00–F28` (`first 29f` compar.) | `17.19%` | `19.50%` | **`23.50%`** (`+6.31 pp`) | *`38.43%`* |
| `F00–F29` (`9,600` req) | `17.42%` | `19.72%` | **`23.72%`** (`+6.30 pp`) | *`38.70%`* |
| `F30–F59` (`9,600` req) | `20.05%` | `20.38%` | **`22.35%`** (`+2.30 pp`) | *`35.54%`* |
| `F60–F89` (`9,600` req) | `20.19%` | `20.58%` | **`21.91%`** (`+1.72 pp`) | *`35.36%`* |

Notice two distinct behavioral regimes across `long90`:
- `Comb17` matches its `Hello world!` early-horizon lift almost identically on the first `29` frames of `long90` (`+6.31 pp` vs. `+6.78 pp`).
- Over frames `F30–F89`, `S4_A` stabilizes around `~20.1–20.2%` while `Comb17` holds `~21.9–22.4%` (`+1.72` to `+2.30 pp` sustained advantage without any decay collapse).
