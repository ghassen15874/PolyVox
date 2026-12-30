# Experiment 22.7 — Clean Paired Performance Revalidation Report (`S4_A` vs. `Comb17`)

**Date:** 2026-12-08  
**Verdict:** **`COMB17 REVALIDATED`**  
**Production State:** Strictly unchanged (`S4_A` remains active in production at `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`, `cache_cap = 160`). No promotion or code modification performed in Experiment 22.7.

---

## 1. Production & Candidate Integrity

Verified before and after benchmarking (`exp22_7_results.json`):

| Artifact | Observed SHA-256 | Status |
| :--- | :--- | :--- |
| Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`S4_A`) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | UNCHANGED (exact pre & post) |
| Protected [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | UNCHANGED (exact pre & post) |
| Protected [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | UNCHANGED (exact pre & post) |
| Candidate [drama3_optimized_engine.comb17_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/drama3_optimized_engine.comb17_candidate.py) | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | UNCHANGED (loaded read-only via `importlib`) |

---

## 2. Host Readiness Gate

Measured before starting runs ([readiness_gate.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase7/host_telemetry/readiness_gate.json)):
- `MemAvailable`: `12,492.20 → 12,533.45 MiB` across `4 s` (`SwapUsed = 3,259.86 MiB`, steady).
- `4 s` `vmstat` delta: `pswpout = 0`, `pswpin = 2`, `pgmajfault = 3`, `pgsteal_kswapd = 0`.
- GPU: `0.0%` utilization, `8.0 / 4,096 MiB` used, `40.0 °C`, `7.62 W`.
- CPU: `loadavg = 1.46 1.41 2.16`, `powersave` / `balance_performance`, `ac_online = 1`, `3,314.0 MHz` mean, zero competing inference/browser RSS processes. **Host Ready: `True`.**

---

## 3. Paired Benchmark Results (`ref_hello29`, `audit_d2d=False`, `audit_events=False`)

Warm-up runs (`warmup_01_S4_A = 34.2172 s`, `warmup_02_Comb17 = 32.8369 s`; both `pswpout = 0`, `VmSwap = 0.0`) excluded from paired statistics. All `6` balanced pairs (`AB / BA / BA / AB / AB / BA`, `gain = S4_A - Comb17`) preserved:

| Pair (Order) | `S4_A` E2E (s) | `Comb17` E2E (s) | E2E Gain (s) | AR Gain (s) | PF Gain (s) | DAC Gain (s) | `A/B pswpout` | `A/B pgmajfault` | `A/B min MemAvail (MiB)` | `A/B max GPU Temp` | Clean Pair? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1 (`AB`)** | `33.6368` | `32.6164` | **`+1.0204`** | `+0.7546` | `+0.1834` | `+0.0826` | `0 / 0` | `1,431 / 1,384` | `8,875.6 / 8,883.4` | `55 / 56 °C` | **YES** |
| **P2 (`BA`)** | `33.6572` | `32.6137` | **`+1.0435`** | `+0.8115` | `+0.0314` | `+0.2005` | `0 / 0` | **`19,798 / 1,467`** | `8,871.4 / 8,876.0` | `57 / 57 °C` | **NO** *(asymmetric `pgmajfault`)* |
| **P3 (`BA`)** | `33.5614` | `32.7398` | **`+0.8216`** | `+0.7468` | `+0.0669` | `+0.0080` | `0 / 0` | `19,984 / 19,765` | `8,942.5 / 8,932.5` | `58 / 58 °C` | **YES** |
| **P4 (`AB`)** | `33.6190` | `32.9042` | **`+0.7148`** | `+0.6557` | `+0.0403` | `+0.0189` | `0 / 0` | `19,635 / 19,858` | `8,925.8 / 8,933.5` | `58 / 58 °C` | **YES** |
| **P5 (`AB`)** | `33.6263` | `32.8327` | **`+0.7936`** | `+0.7728` | `+0.0799` | `-0.0591` | `0 / 0` | `19,785 / 19,618` | `8,921.5 / 8,954.3` | `59 / 59 °C` | **YES** |
| **P6 (`BA`)** | `33.8549` | `32.7263` | **`+1.1286`** | `+0.9420` | `+0.2001` | `-0.0134` | `0 / 0` | `19,761 / 19,777` | `8,921.6 / 8,947.1` | `59 / 59 °C` | **YES** |

All `14 / 14` runs verified exact `319/319` tokens (`29` frames), natural EOS, WAV SHA-256 `4b5391...1d092`, `resident_after_close = 0`, peak VRAM `3,493.24` / `3,532.00 MiB`, `VmSwap = 0.0 MiB`, and **`pswpout = 0`**.

---

## 4. Statistical Summary (`All 6 Pairs` vs. `5 Clean Symmetric Pairs`)

| Subset | `S4_A` E2E Med / Mean (`Std`) | `Comb17` E2E Med / Mean (`Std`) | Paired E2E Gain Med (`%`) | Paired E2E Gain Mean (`%`, `Std`) | 95% Bootstrap CI (Mean / Med, 10k resamples) | AR Gain Med / Mean (`CI Mean`) | PF / DAC Med Gain | Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Pairs (`N=6`)** | `33.6316` / `33.6593 s` (`0.1011`) | `32.7331` / `32.7388 s` (`0.1157`) | **`+0.9210 s` (`+2.74%`)** | **`+0.9204 s` (`+2.73%`, `0.1653`)** | **`[+0.8005, +1.0367]`** / **`[+0.7542, +1.0861]`** | **`+0.7637`** / `+0.7806 s` (`[+0.7177, +0.8544]`) | `+0.0734` / `+0.0134 s` | **`6 / 6`** |
| **Clean Symmetric (`N=5`, ex-P2)** | `33.6263` / `33.6597 s` (`0.1130`) | `32.7398` / `32.7639 s` (`0.1097`) | **`+0.8216 s` (`+2.44%`)** | **`+0.8958 s` (`+2.66%`, `0.1721`)** | **`[+0.7677, +1.0400]`** / **`[+0.7148, +1.1286]`** | **`+0.7546`** / `+0.7744 s` (`[+0.6989, +0.8670]`) | `+0.0799` / `+0.0080 s` | **`5 / 5`** |

### Comparison Against Experiment 22.5 (Historical Context Only — Not Pooled)
- In Experiment 22.5 (`ref_hello29`, `N=6`), `S4_A` median was `31.2904 s` vs `Comb17` `30.4682 s` (`+0.7514 s`, `+2.40%`, `6/6` wins).
- In this same-session Experiment 22.7 revalidation (`N=6`), absolute latencies shifted identically by `~+2.3 s` for **both** engines (`S4_A` `33.63 s` vs `Comb17` `32.73 s`, reflecting `~7.2 s` vs `~3.8 s` `ar_expert_io_wait_s`), while `Comb17`'s **paired E2E speedup (`+0.82 s` clean / `+0.92 s` all, `+2.44–2.74%`, `6/6` wins) and AR speedup (`+0.75–0.76 s`) reproduced and slightly exceeded Experiment 22.5**.

---

## 5. Host-Pressure Telemetry & Correlation Analysis (`12` Measured Runs)

- **`pswpout` & `VmSwap`:** `0` across all `12` measured runs (and `2` warm-up runs); `min_MemAvailable_MiB` during execution remained tight (`8,871.4 – 8,954.3 MiB`); `max_gpu_temp_c` rose monotonically and symmetrically from `55 °C` (`P1`) to `59 °C` (`P6`, `r(E2E, max_gpu_temp) = +0.0320`).
- **Major Faults Step (`~1,420` → `~19,770` starting at `P2_A`):**
  - `dac_vs_pgmajfault` Pearson **`r = +0.9534`** (`dac_plus_tail_s` shifted symmetrically from `~2.20 s` in `P1`/`P2_B` to `~2.45 s` in `P2_A` and `P3–P6`), whereas `ar_vs_pgmajfault` was weak (`r = +0.1628`) and `e2e_vs_pgmajfault` was `r = +0.2999`.
  - Other run-level correlations: `e2e_vs_min_MemAvailable = -0.1066`, `e2e_vs_pre_load1m = -0.1861` (pre-run load `2.77–4.53` reflects back-to-back benchmark worker/I/O thread loadavg), `e2e_vs_pre_cpu_freq = +0.3106`.
  - **Correlation vs. Causation Note:** Because `P2_A` (`S4_A`) incurred `19,798` faults while `P2_B` (`Comb17`) incurred `1,467`, Pair 2 was conservatively excluded from the `5`-pair clean subset (`+0.2005 s` DAC asymmetry). In `P3–P6`, both engines incurred virtually identical `19,618–19,984` file faults (`|Δ| <= 223`, `|Δ DAC| <= 0.059 s`), confirming that `pgmajfault` affected only the shared `DAC` load boundary symmetrically without driving the `+0.75 s` (`AR`) cache speedup (`std_A = 0.1011 s`, `std_B = 0.1157 s`).

---

## 6. Deliverables

- Script & Results: [run_exp22_7.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase7/run_exp22_7.py), [exp22_7_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase7/exp22_7_results.json), [exp22_7_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase7/exp22_7_report.md)
- Telemetry & Logs: `raw_runs/*.json` (`14` runs), `host_telemetry/*` (`readiness_gate.json` + `14` during-run `5s` traces), `logs/*`
- Checksums: [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase7/SHA256SUMS)
- Log updated: [OPTIMIZATION_PROGRESS_LOG.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/OPTIMIZATION_PROGRESS_LOG.md)
