# Experiment 22.3 — Per-Workload Comparison Tables (`cache_cap = 160`)

**Source:** [exp22_3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/exp22_3_results.json)

---

## 1. Cross-Workload Summary Table

| Workload | `cache_cap` | Policy | Type | Total AR Lookups | Hits | Misses | Hit Rate | `Δ` Hits vs `S4_A` (`Δ pp`) | Miss Red. vs `S4_A` | Repeated Misses | Evictions | Rejections (`%`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`reference_hello29`** | `160` | `S4_A_baseline_lfu` | Replay | `9,280` | `1,742` | `7,538` | `18.77%` | `0` (`+0.00`) | `0.00%` | `4,195` | `1,578` | `5,960` (`79.07%`) |
| **`reference_hello29`** | `160` | `F3_per_layer_adaptive_lfu` | Replay | `9,280` | `1,937` | `7,343` | `20.87%` | `+195` (`+2.10`) | `+2.59%` | `4,002` | `1,016` | `6,327` (`86.16%`) |
| **`reference_hello29`** | `160` | **`Comb17_hybrid`** | Replay | `9,280` | **`2,371`** | **`6,909`** | **`25.55%`** | **`+629` (`+6.78`)** | **`+8.34%`** | **`3,566`** | `1,979` | `4,834` (`69.97%`) |
| **`reference_hello29`** | `160` | *`Belady_MIN_OPT`* | *Bound* | *`9,280`* | *`3,626`* | *`5,654`* | *`39.07%`* | *`+1,884` (`+20.30`)* | *`+24.99%`* | *`2,311`* | *`5,494`* | *`0`* |
| **`long90_62prompt`** | `160` | `S4_A_baseline_lfu` | Replay | `28,800` | `5,535` | `23,265` | `19.22%` | `0` (`+0.00`) | `0.00%` | `17,766` | `3,103` | `20,002` (`85.97%`) |
| **`long90_62prompt`** | `160` | `F3_per_layer_adaptive_lfu` | Replay | `28,800` | `5,825` | `22,975` | `20.23%` | `+290` (`+1.01`) | `+1.25%` | `17,476` | `2,037` | `20,778` (`90.44%`) |
| **`long90_62prompt`** | `160` | **`Comb17_hybrid`** | Replay | `28,800` | **`6,526`** | **`22,274`** | **`22.66%`** | **`+991` (`+3.44`)** | **`+4.26%`** | **`16,775`** | **`6,769`** | `15,345` (`68.89%`) |
| **`long90_62prompt`** | `160` | *`Belady_MIN_OPT`* | *Bound* | *`28,800`* | *`10,522`* | *`18,278`* | *`36.53%`* | *`+4,987` (`+17.31`)* | *`+21.44%`* | *`12,779`* | *`18,118`* | *`0`* |

*(Distinct second short-prompt trace and sequential multi-prompt trace are unavailable on disk; `reference_hello29` also includes `2,731` Prefill reads -> `12,011` total lookups: `S4_A = 14.50%`, `F3 = 16.13%`, `Comb17 = 19.74%`.)*

---

## 2. Occupancy & Cache Capacity Consistency (`480.12 MiB` Fixed)
- On `reference_hello29`: `S4_A` enters AR with `160` `L38–39` slots and shifts to `5 / 46 / 109` (`L0–7 / L8–23 / L24–39`); `F3` maintains exact `0 / 48 / 112`; `Comb17` enters AR with `64` slots in `L32–39` (from LRU) and `0` in `L0–31` (clean reset), reaching `0 / 48 / 112` within `F00`.
- On `long90_62prompt` (`AR-only` trace, `ar_start=0`): `S4_A` reaches `1 / 60 / 99` by `F28`; `F3` and `Comb17` maintain `0 / 48 / 112` throughout. Total resident pool never exceeds `160` slots (`480.12 MiB`).
