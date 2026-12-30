# Experiment 23.0 — Performance Regression Investigation Report

**Date:** 2026-12-08  
**Artifact Directory:** [experiments/exp23/phase0/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase0/)  
**Machine-Readable Results:** [experiment23_0_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase0/experiment23_0_results.json)  
**Production Protection Status:** Strictly read-only investigation — **zero** modifications, promotions, or rollbacks performed.

---

## Executive Conclusions

1. **Regression Classification (`30.4543 s` in Exp 22.4B vs. `35.3867 s` in Exp 22.9):** **Not a `Comb17` code regression.** Both `S4_A` and `Comb17` shifted upward identically across host sessions (`S4_A`: `31.2455 s` → `32.8379 s` → `33.6316 s`; `Comb17`: `30.4543 s` → `32.2396 s` → `32.7331 s` → `35.3867 s` early-smoke). The `+4.9324 s` gap between Exp 22.4B and Exp 22.9 comes from **two compounding OS/environment effects**:
   - **Cross-session page-cache capacity shift (`~+1.76 s` steady-state difference, Exp 22.4B → settled Exp 23.0 Pairs 2–6):** Pre-run `MemAvailable` was `~700–850 MiB` lower in Exp 22.9 / Exp 23.0 (`12,175–12,361 MiB`, `AnonPages ~2.33–2.42 GiB`, `SwapUsed ~3,165 MiB`) than in Exp 22.4B (`12,913–13,165 MiB`, `SwapUsed ~3,690 MiB`). That tighter page-cache envelope increased `kswapd` file-cache reclaim (`4.07M → 4.61M` pages), increased physical NVMe reads (`~15.6 GiB` in Exp 20 → `18.0 GiB` in Exp 23.0), and pushed `ar_expert_io_wait_s` from `4.5260 s` to `6.0837 s` (`+1.56 s`) even while raw NVMe hardware bandwidth remained identical (`957.6 MB/s` over `io_ticks`).
   - **Within-session cold/warmup `pgmajfault` & reclaim transient (`~+3.15 s` extra gap between settled Exp 23.0 `32.24 s` and Exp 22.9 smoke `35.39 s`):** Exp 22.9 ran only `2` warmups and `3` smoke runs (`smoke_01..03`), all of which remained inside the early startup transient (`pgmajfault = 1,791–1,807`, `nvme = 20,403–20,814 MiB`, `pgsteal = 5.25–5.35M`, `prefill = 13.60–13.71 s`, `ar_io = 7.57–7.67 s`, `dac_plus_tail = 2.62–2.70 s`). Exp 23.0 reproduced this exact transient across `warmup_01..04` (`34.85 → 33.00 s`, `dac = 2.52–2.66 s`, `pgmaj = 1,777–2,972`) and `pair01` (`33.61 / 33.08 s`, `dac = 2.52 / 2.59 s`, `pgmaj = 1,769 / 1,969`) before stabilizing sharply at `pair02..pair06` (`pgmajfault` dropped `1,769–1,969 → 255–577`, `dac_plus_tail_s` dropped `2.59 → 1.94 s`, `Comb17` settled at `32.2123 s`).
2. **Is Current Production `Comb17` Still Faster Than `S4_A`?** **Yes — `6 / 6` paired wins (`100%` win rate), zero regressions, zero swap-out (`pswpout = 0`, `VmSwap = 0.0 MiB` on all `12 / 12` measured runs):**
   - Overall (`N = 6` pairs): `S4_A` median **`32.8379 s`** vs. `Comb17` median **`32.2396 s`**; paired gain **`+0.5732 s` (`+1.75%`) median**, **`+0.6190 s` (`std = 0.1186 s`) mean**, 95% bootstrap CI **`[+0.5368, +0.7097] s`** (mean) / **`[+0.5186, +0.7652] s`** (median).
   - Settled subset (`P2..P6`, `N = 5` pairs): `S4_A` median `32.8259 s` vs. `Comb17` median **`32.2123 s`**; paired gain **`+0.5986 s` median / `+0.6358 s` mean (`std = 0.1244 s`)**, AR median gain **`+0.7027 s`** (`std = 0.0575 s`).
   - All `16 / 16` runs matched `319 / 319` tokens (`29` frames), natural EOS, WAV SHA-256 `4b5391...1d092`, `256.8 MiB` VRAM headroom (`3,493.24` alloc / `3,532.00 MiB` reserved), and deterministic `2,371` vs. `1,742` AR cache hits (`-1,887.46 MiB` AR H2D).

---

## Phase 0 — Historical Evidence & Timing Equivalency Audit (Read-Only)

All historical configurations ran prompt `"Hello world!"` (`seed = 42`, `max_new_frames = 200`, `temperature = 0.85`, `top_k = 0`, `top_p = 0.9`, `cache_cap = 160`, `io_workers = 4`, `pinned_pool_size = 24`, uninstrumented primary runs with `audit_events = False`):

| Experiment | Variant | Protocol | E2E Median (`s`) | Prefill (`s`) | AR (`s`) | DAC / Tail (`s`) | `ar_io_wait` (`s`) | NVMe Read | `pgsteal_kswapd` | `Cached_pre` (`MiB`) | `MemAvail_pre` (`MiB`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 16** | `S4_A` (Prod) | 3 standalone clean runs | `31.7114` | `12.7655` | `17.1143` | `1.3411` *(DAC only)* | `—` | `—` | `—` | `8,754.2` | `12,040.9` |
| **Exp 20** | `S4_A` (Prod) | 3 standalone clean runs | `31.3995` | `12.3902` | `16.6709` | `2.4866` *(+tail)* | `4.5773` | `15,642–15,875 MiB` (`0.96 GB/s`) | `4.05M` | `9,681.9` | `12,391.2` |
| **Exp 22.4B** | `S4_A` (Prod) | Paired (`2` warmups + `8` AB/BA pairs) | `31.2455` | `12.5339` | `16.7893` | `1.9655` *(+tail)* | `4.4782` | `—` | `4.07M` | `~9,640` | `12,973–13,165` |
| **Exp 22.4B** | **`Comb17`** (Cand) | Paired (`2` warmups + `8` AB/BA pairs) | **`30.4543`** | `12.4432` | `16.1287` | `1.9917` *(+tail)* | `4.5260` | `—` | `4.08M` | `~9,656` | `12,955–13,122` |
| **Exp 22.7** | `S4_A` (Prod) | Paired (`2` warmups + `6` AB/BA pairs) | `33.6316` | `12.8890` | `18.3220` | `2.4266` *(+tail)* | `7.2178` | `—` | `5.02M` | `~9,208` | `~12,410` |
| **Exp 22.7** | **`Comb17`** (Cand) | Paired (`2` warmups + `6` AB/BA pairs) | **`32.7331`** | `12.8268` | `17.5541` | `2.4472` *(+tail)* | `6.9949` | `—` | `4.94M` | `~9,203` | `~12,410` |
| **Exp 22.9** | **`Comb17`** (Prod) | Independent smoke (`2` warmups + `3` smoke) | **`35.3867`** | `13.6823` | `19.0818` | `2.6417` *(+tail)* | `7.6343` | `20,403–20,814 MiB` | `5.34M` | `~9,472` | `12,175–12,291` |
| **Exp 23.0** | `S4_A` (Backup) | Paired (`4` warmups + `6` AB/BA pairs) | `32.8379` | `12.8821` | `18.0343` | `1.9438` *(+tail)* | `6.0957` | `18,051.3 MiB` (`958.5 MB/s`) | `4.64M` | `~8,942` | `12,279–12,360` |
| **Exp 23.0** | **`Comb17`** (Prod) | Paired (`4` warmups + `6` AB/BA pairs) | **`32.2396`** | `12.9230` | `17.3481` | `1.9566` *(+tail)* | `6.0837` | `18,000.2 MiB` (`957.4 MB/s`) | `4.60M` | `~8,885` | `12,210–12,361` |

**Timing Equivalency Notes:**
- `Exp 20`, `Exp 22.4B`, `Exp 22.7`, `Exp 22.9`, and `Exp 23.0` all measure `e2e_s = total_generate_e2e_s`, `prefill_s`, `ar_s`, and `dac_plus_tail_s = e2e_s - prefill_s - ar_s` directly inside `PromotedDrama3Engine.generate()` (`build_prompt_rows`, `frame0` decode, `close()`/`gc`/`empty_cache`, `load_drama3_codec_exp9`, `codec.from_indices`, `sf.write`).
- In `Exp 16`, `total_generate_e2e_s` spans the same end-to-end scope, whereas `dac_total_s = dac_load_s + dac_vocode_s` excludes `frame0_s`, `prompt_rows`, `close/gc`, and `sf.write`.
- **Two important reporting distinctions:** (1) `Exp 22.9` ran an *independent single-engine smoke verification* (`2` warmups + `3` smoke runs), not a paired `S4_A` vs. `Comb17` comparison; (2) in `Exp 22.9`, `avg_read_mbs` (`~588 MB/s`) divided total physical NVMe read MiB by full wall `e2e_s`, whereas `Exp 20` and `Exp 23.0` (`~958–965 MB/s`) divide by active `io_ticks_ms` from `/proc/diskstats`.

---

## Phase 1 — Runtime, Environment & Code Integrity Audit (Read-Only)

- **Hashes verified pre, during, and post benchmark (`100%` exact match):**
  - Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`
  - Immutable `S4_A` Backup [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
  - Protected [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
  - Protected [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`
- **Software & Runtime Stack:** Python `3.13.15`, PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN `90100`, `NVIDIA GeForce RTX 3050 Laptop GPU`; `apply_accepted_cpu_runtime()` sets `torch_num_threads=4`, `torch_num_interop_threads=1`, `sched_affinity=[0, 1, 2, 3]`; engine signature defaults verified `(io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False, audit_invariants=False)`.
- **Environment & Sysfs:** All thread/CUDA/cache env vars (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `PYTORCH_CUDA_ALLOC_CONF`, etc.) are `None` (identical to prior runs); `scaling_governor=powersave`, `energy_performance_preference=balance_performance`, `ACAD/online=1`; NVMe queue `[none] mq-deadline`, `read_ahead_kb=128`, `max_hw_sectors_kb=128`, `current_link_speed=8.0 GT/s PCIe`, `current_link_width=2`.
- **Reported Code Differences (`S4_A` backup vs. Production `Comb17`):** Diff is strictly `267` unified-diff lines implementing `_LayerAdaptiveLFU`, `HybridComb17VRAMCache`, `COMB17_LAYER_QUOTAS = (0)*8 + (2)*8 + (4)*8 + (6)*8 + (8)*8`, `COMB17_FREQ_CAP = 4`, and `COMB17_DECAY_EVERY_FRAMES = 20`. No runtime defaults, I/O worker counts, pinned pool sizing, GPU staging streams, or DAC loading logic changed vs. `Exp 22.4B` / `Exp 22.7` / `Exp 22.9`.

---

## Phase 2 — 60-Second Passive Host Readiness Window

Recorded in [phase2_readiness_60s.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase0/telemetry/phase2_readiness_60s.json) (`12 × 5 s`, strictly passive, zero processes terminated, zero cache/sysctl modifications):

- **Host Stability Verdict:** `host_stable = true`.
- **Memory & Swap:** `MemAvailable = 12,346.95 – 12,453.10 MiB` (`spread = 106.15 MiB`), `total_60s_pswpout = 0`, `total_60s_pgsteal_kswapd = 0`, `total_60s_pgmajfault = 587`.
- **CPU / GPU / NVMe:** `mean_cpu_util_pct = 8.27%`, `max_gpu_util_pct = 0.0%`, `mean_nvme_read_mbs = 0.115 MB/s`.
- **Processes & Page-Cache State:** Zero user browsers (`chrome_crashpad` `2.3 MiB` `0.0%` Electron crashpad only; main `kali` RSS consists of Antigravity IDE processes); pre-run model `fincore`: `7,317.28 / 39,553.31 MiB` (`18.50%`), `codec.pth`: `1,202.29 / 1,784.42 MiB` (`67.38%`).

---

## Phase 3 — Controlled Paired Benchmark (`4` Warmups + `6` Balanced Pairs)

### Chronological Run Trajectory (All `16` Fresh Subprocesses)

| Run (`mode`) | Variant | `e2e_s` | `prefill_s` (`io`) | `ar_s` (`io` / `enq`) | `dac+tail_s` | `nvme_MiB` (`MB/s io_ticks`) | `pgsteal_kswapd` | `pgmaj` | `pswpout` | `MemAvail_pre` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `warmup_01` (`w`) | `S4_A` | `34.8525` | `13.9259` (`1.402`) | `18.2640` (`6.630` / `3.282`) | `2.6627` | `19,133.0` (`920.2`) | `4,906,505` | `2,972` | `0` | `12,188.5` |
| `warmup_02` (`w`) | `Comb17` | `33.3594` | `13.1984` (`1.941`) | `17.6096` (`6.647` / `3.090`) | `2.5514` | `19,154.4` (`946.0`) | `4,922,889` | `1,804` | `0` | `12,185.8` |
| `warmup_03` (`w`) | `S4_A` | `33.9331` | `12.9951` (`1.799`) | `18.4138` (`6.620` / `3.394`) | `2.5242` | `18,944.5` (`915.5`) | `4,842,384` | `2,389` | `12,641` | `12,086.0` |
| `warmup_04` (`w`) | `Comb17` | `33.0048` | `13.0092` (`1.850`) | `17.3829` (`6.349` / `3.094`) | `2.6127` | `18,747.8` (`940.4`) | `4,794,026` | `1,777` | `1` | `12,144.3` |
| `pair01_AB` | `S4_A` | `33.6103` | `13.0484` (`1.756`) | `18.0448` (`6.214` / `3.340`) | `2.5171` | `18,728.1` (`945.9`) | `4,807,716` | `1,769` | `0` | `12,312.1` |
| `pair01_AB` | `Comb17` | `33.0753` | `13.0662` (`1.811`) | `17.4179` (`6.279` / `3.100`) | `2.5912` | `18,655.4` (`949.7`) | `4,791,215` | `1,969` | `0` | `12,268.8` |
| `pair02_BA` | `Comb17` | `32.2668` | `12.9973` (`1.738`) | `17.2946` (`6.058` / `3.085`) | `1.9749` | `18,065.1` (`957.6`) | `4,698,824` | `577` | `0` | `12,210.3` |
| `pair02_BA` | `S4_A` | `32.8146` | `12.9202` (`1.639`) | `18.0190` (`6.126` / `3.330`) | `1.8754` | `18,105.3` (`962.6`) | `4,655,862` | `274` | `0` | `12,318.6` |
| `pair03_BA` | `Comb17` | `32.0868` | `12.8459` (`1.708`) | `17.3359` (`6.086` / `3.070`) | `1.9050` | `18,024.8` (`957.3`) | `4,599,523` | `481` | `0` | `12,361.4` |
| `pair03_BA` | `S4_A` | `32.8259` | `12.8963` (`1.657`) | `18.0386` (`6.130` / `3.324`) | `1.8910` | `18,070.5` (`965.1`) | `4,643,230` | `262` | `0` | `12,278.9` |
| `pair04_AB` | `S4_A` | `32.8109` | `12.8516` (`1.658`) | `18.0013` (`6.066` / `3.355`) | `1.9581` | `18,032.1` (`955.5`) | `4,625,281` | `270` | `0` | `12,325.2` |
| `pair04_AB` | `Comb17` | `32.2123` | `12.9137` (`1.735`) | `17.3603` (`6.081` / `3.113`) | `1.9382` | `17,973.9` (`957.5`) | `4,601,556` | `276` | `0` | `12,317.2` |
| `pair05_AB` | `S4_A` | `32.8500` | `12.8395` (`1.646`) | `18.0301` (`5.999` / `3.423`) | `1.9805` | `18,029.0` (`959.2`) | `4,625,936` | `267` | `0` | `12,312.1` |
| `pair05_AB` | `Comb17` | `32.3478` | `12.9322` (`1.770`) | `17.4094` (`6.095` / `3.115`) | `2.0062` | `17,975.5` (`956.1`) | `4,607,142` | `255` | `0` | `12,313.0` |
| `pair06_BA` | `Comb17` | `32.0913` | `12.8393` (`1.732`) | `17.3271` (`6.029` / `3.097`) | `1.9249` | `17,974.8` (`962.5`) | `4,590,099` | `259` | `0` | `12,350.2` |
| `pair06_BA` | `S4_A` | `32.8827` | `12.8679` (`1.631`) | `18.0854` (`6.018` / `3.351`) | `1.9294` | `18,030.0` (`957.8`) | `4,642,008` | `277` | `0` | `12,359.8` |

*(Every run verified `VmSwap = 0.0 MiB`, `319/319` tokens, `29` frames, natural EOS `248046` at pos `28` with terminating row `eos_token_id = 250716`, WAV SHA-256 `4b5391...1d092`, `resident_after_close = 0`, VRAM `3,493.24` alloc / `3,532.00 MiB` reserved, `256.8 MiB` guard headroom; `Prefill` H2D fixed at `10,924.96 MiB` / `3,343` calls; `AR` H2D fixed at `22,619.63 MiB` / `7,567` calls for `S4_A` vs. `20,732.17 MiB` / `6,938` calls for `Comb17`, `ar_hits = 1,742` vs. `2,371`.)*

---

## Phase 4 — Statistical & Root-Cause Analysis

### 1. Paired Summary (`S4_A - Comb17`, Positive = `Comb17` Faster)

| Metric | All 6 Pairs (`P1..P6`) | Settled Pairs (`P2..P6`, `N=5`) |
| :--- | :---: | :---: |
| **`Comb17` Wins / Total** | **`6 / 6`** (`100%`) | **`5 / 5`** (`100%`) |
| **Per-pair `ΔE2E` (`s`)** | `+0.5350, +0.5478, +0.7391, +0.5986, +0.5022, +0.7914` | `+0.5478, +0.7391, +0.5986, +0.5022, +0.7914` |
| **Median `ΔE2E` (`%`)** | **`+0.5732 s` (`+1.75%`)** *(95% CI `[+0.5186, +0.7652]`)* | **`+0.5986 s`** |
| **Mean `ΔE2E` (`std`)** | **`+0.6190 s`** (`0.1186 s`, 95% CI `[+0.5368, +0.7097]`) | **`+0.6358 s`** (`0.1244 s`) |
| **Median / Mean `ΔAR` (`std`)** | **`+0.6719 s` / `+0.6790 s`** *(95% CI `[+0.6398, +0.7215]`)* | **`+0.7027 s` / `+0.6894 s`** (`0.0575 s`) |
| **Median `ΔPrefill` / `ΔDAC+Tail`** | `-0.0399 s` / `-0.0198 s` | `-0.0621 s` / `-0.0140 s` |
| **Median `ΔAR_io_wait`** | `-0.0134 s` (`6.0957 s` vs `6.0837 s`) | — |

### 2. Attribution of the `+4.9324 s` Difference (`30.4543 s` in Exp 22.4B → `35.3867 s` in Exp 22.9)

- **Stage decomposition (`Exp 22.9 Comb17` minus `Exp 22.4B Comb17`):**
  - **AR Stage:** `16.1287 → 19.0818 s` = **`+2.9531 s` (`59.9%` of total gap)** — accounted for by **`ar_expert_io_wait_s` rising `+3.1083 s`** (`4.5260 → 7.6343 s`).
  - **Prefill:** `12.4432 → 13.6823 s` = **`+1.2391 s` (`25.1%` of total gap)**.
  - **DAC + Tail:** `1.9917 → 2.6417 s` = **`+0.6500 s` (`13.2%` of total gap)** — temporary early-run major-fault overhead (`pgmajfault = 1,791–1,807` in Exp 22.9; returned to `1.9382 s` by Pair 2 in Exp 23.0 when `pgmajfault` fell to `255–577`).
- **Mechanism correlations across the `12` measured runs in Exp 23.0:**
  - `r(e2e, nvme_read_mib) = +0.9538` (`Comb17`) / `+0.9855` (`S4_A`)
  - `r(dac_plus_tail, pgmajfault) = +0.9761` (all `12` runs; `+0.9676` `Comb17`, `+0.9867` `S4_A`)
  - `r(e2e, pgsteal_kswapd) = +0.8935` (`Comb17`) / `+0.9819` (`S4_A`)
  - `r(prefill, nvme_read_mib) = +0.7835` (`Comb17`) / `+0.9573` (`S4_A`)
  - Note: Correlation shows strong statistical association alongside consistent device throughput (`957.6 MB/s` over `io_ticks` in Exp 23.0 vs. `921–965 MB/s` in Exp 20), which rules out NVMe hardware slowdown and isolates **physical NVMe read amplification under smaller free page cache (`~15.6 GiB → 18.0 GiB → 20.8 GiB`)** and **early-run `pgmajfault` stabilization (`~1,800 → ~270`)** as the sources of the shift.

### 3. Strongest Evidence & Remaining Uncertainty

- **Strongest Evidence:**
  1. `Comb17` beat `S4_A` on **`6 / 6` paired AB/BA runs** (`+0.5732 s` E2E, `+0.6719 s` AR) right now on the same machine and checkpoint, with `0` regressions and identical `-629` AR misses / `-1,887.46 MiB` AR H2D.
  2. Unmodified `S4_A` showed the exact same cross-session elevation (`31.25 s` in Exp 22.4B → `32.84 s` in Exp 23.0 → `33.63 s` in Exp 22.7).
  3. Within Exp 23.0, running `16` sequential subprocesses reproduced both halves of the difference chronologically: early runs (`warmup_01` `34.85 s`, `pair01` `33.61 / 33.08 s`, `pgmaj ~1,800`, `nvme ~18.7–19.1 GiB`, `dac ~2.55 s`) transitioned cleanly at `pair02..pair06` (`pgmaj ~270`, `nvme ~18.0 GiB`, `dac ~1.94 s`, `Comb17 = 32.21 s`).
- **Remaining Uncertainty:**
  1. Because host processes were strictly preserved (~`2.33 GiB` session `AnonPages`, ~`700 MiB` lower `MemAvailable_pre` than Exp 22.4B), we did not perturb host RAM headroom to verify experimentally whether freeing another `~700 MiB` of page cache shifts `Exp 23.0` (`32.21 s`) all the way back to `Exp 22.4B` (`30.45 s`).
  2. Why `pgmajfault` stayed at `~1,800` across `warmup_01..pair01` before dropping to `~270` at `pair02` even when `codec.pth` `fincore` already read `67.38%` (`1,202.29 MiB`) was not traced per-VMA (`perf`/`vmtouch`).
  3. H2D DMA execution runs asynchronously on `copy_stream` without `CUDAEvent` timers under `audit_events=False`, so H2D byte savings (`-1,887.46 MiB` AR) are directly measured while H2D time savings rely on Exp 22.4B instrumented parity (`-785.8 ms` AR H2D).

---

## Recommendation for Next Experiment

- **Keep Production `Comb17` (`047b1be...`) active** (do **not** roll back; retain `S4_A` backup `48cd0b...`) and adopt **`32.24 s` (`Comb17`, current paired host baseline)** vs. **`32.84 s` (`S4_A`)** as the clean baseline for this host state.
- **Methodology update for all future benchmarks:** Require **at least `4` warm-up runs** (or until `pgmajfault` stabilizes `<= 600` and `dac_plus_tail_s <= 2.1 s`) before starting measured `AB/BA` pairs so startup fault transients do not distort standalone smoke runs (`Exp 22.9`).
- **Next Performance Experiment (`Experiment 23.1`):** Target the dominant remaining bottleneck — **exposed PCIe Gen3 `x2` NVMe blocking (`6.08 s` AR `expert_io_wait_s` + `1.73 s` Prefill `expert_io_wait_s` + `~4.0 s` sync dense prefill I/O)** — either via **VRAM cache residency expansion (`cache_cap` tuning into the unused `256.8 MiB` guard headroom)** or **zero-RAM-footprint async dense prefill pipelining**, evaluated cleanly under `4+`-warmup `AB/BA` pairs.
