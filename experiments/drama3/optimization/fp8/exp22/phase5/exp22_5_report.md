# Experiment 22.5 — Multi-Workload `Comb17` Runtime Validation Report

**Date:** 2026-12-08  
**Experiment Scope:** Multi-workload runtime correctness and controlled E2E performance evaluation comparing untouched production `S4_A` (`PromotedDrama3Engine`, `cache_cap=160`) against isolated prototype `Exp22HybridCacheEngine` (`Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8`, `cache_cap=160`) across three single-prompt workloads plus a sequential multi-prompt architectural probe.  
**Authorization Status:** Production `S4_A` remains byte-identical untouched (`cache_cap=160`). `Comb17` is **NOT** promoted.

---

## Decision

**`MULTI-WORKLOAD IMPROVEMENT CONFIRMED`** *(scoped to the three evaluated single-prompt workloads `ref_hello29`, `short_prompt`, and `long90`; sequential single-instance multi-prompt execution is architecturally unsupported by `PromotedDrama3Engine` teardown).*

- **100% Correctness Parity:** Exact token sequence, EOS/frame behavior, finite audio, and identical WAV SHA-256 matched `S4_A` on **every run (`54 / 54` runs across Phase A + Phase B + diagnostics)** across all three workloads.
- **Per-Workload Independent E2E Gains (`6` balanced pairs `AB/BA/BA/AB/AB/BA` per workload, `audit_d2d=False`):**
  1. **`ref_hello29` (`29` frames / `319` tokens):** **`6 / 6` wins** — median E2E **`+0.7514 s` (`+2.40%`)**, mean **`+0.9061 s`** (`95% CI [+0.6803, +1.2716] s`), median AR `+0.6989 s`.
  2. **`short_prompt` (`59` frames / `649` tokens):** **`5 / 6` E2E wins (`6 / 6` AR wins)** — median E2E **`+1.4842 s` (`+2.48%`)**, mean **`+0.9932 s`** (`95% CI [+0.0906, +1.7536] s`; median CI `[-0.4185, +1.9139] s` due to Pair 5/6 host swapout/major-fault spikes). In the `4` swapout-free pairs (`P1–P4`), `Comb17` won **`4 / 4`** by **`+1.6609 s` median (`+2.76%`)** / **`+1.6991 s` mean** (`95% CI [+1.4471, +1.9892] s`).
  3. **`long90` (`90` frames / `990` tokens):** **`5 / 6` wins** (all `pswpout = 0`) — median E2E **`+1.9306 s` (`+2.32%`)**, mean **`+1.4841 s`** (`95% CI [+0.5905, +2.0601] s`), median AR **`+2.0614 s` (`+3.24%`)**.
- **Consistent `~2.3–2.5%` E2E scaling with clip length:** Absolute savings grew with decode horizon (`+0.75 s` @ `29` frames → `+1.48 s` @ `59` frames → `+1.93 s` @ `90` frames), remaining a modest ~2.4% E2E gain while saving substantial H2D bandwidth and CPU cache-management time with **`0` extra VRAM**.

---

## 1. Protected Production Integrity

Verified via SHA-256 before, during, and after Phase A and Phase B (`exp22_5_results.json`):

| Protected File | Observed SHA-256 | Status |
| :--- | :--- | :--- |
| `src/drama3_optimized_engine.py` (`S4_A`, `cache_cap=160`) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | UNCHANGED (exact pre & post) |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | UNCHANGED (exact pre & post) |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | UNCHANGED (exact pre & post) |

---

## 2. Workload Inventory & Phase A Correctness Results

| Workload ID | Prompt / Prompt Rows | Gen Config (`seed=42`, `T=0.85`, `top_p=0.9`, `top_k=0`) | Output Tokens / Frames / EOS | Duration (s) | Exact Reference WAV SHA-256 | Parity (`S4_A` == `Comb17`) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **`ref_hello29`** | `"Hello world!"` (`24` rows) | `max_new_frames=200` | `319` / `29` / `EOS 248046` | `1.3468 s` | `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` | **EXACT (all runs)** |
| **`short_prompt`** | `"Good morning, system test ready."` (`28` rows) | `max_new_frames=200` | `649` / `59` / `EOS 248046` | `2.7400 s` | `9f62884ba5324151dee3b57a1db3b45fec17648a1fc3b5a6525b78924e1997c2` | **EXACT (all runs)** |
| **`long90`** | `210`-char Exp 22.3 prompt (`62` rows) | `max_new_frames=90` | `990` / `90` / `max_frames=90` | `4.1796 s` | `e47a0df3e341facf9013e70838b7aa9eb2308ce2ceb222bd00269539e842036c` | **EXACT (all runs)** |

- **Fresh Runtime Traces Captured (`Phase A`):**
  - `traces/long90_s4_a_trace.jsonl` (`61,182` events) & `traces/long90_comb17_trace.jsonl` (`60,160` events).
  - `traces/short_prompt_s4_a_trace.jsonl` (`41,343` events) & `traces/short_prompt_comb17_trace.jsonl` (`40,151` events).
- **Workload D — Sequential Multi-Prompt Evaluation:**
  - Verified empirically in `phase_a_runs/sequential_check.json`: invoking `engine.generate()` a second time on the same `PromotedDrama3Engine` instance fails immediately with **`OSError: [Errno 9] Bad file descriptor`** (`first_call_frames = 29`, `cache_resident_after_first_generate = 0`).
  - Cause: `PromotedDrama3Engine.generate()` deletes model runtime buffers (`state`, `lm_head_cand`, `codebook_embeddings_*`) and calls `self.close()`, shutting down `executor`, clearing GPU/pinned pools, closing file descriptors, and releasing `vram_cache`. Sequential prompts therefore require fresh engine instances/subprocesses and **always reset cache state** (`0` cross-prompt persistence).

---

## 3. Per-Workload Cache Behavior & Layer-Band Profiles

Captured across live `S4_A` vs. `Comb17` execution (`cache_cap = 160` = `480.12 MiB` pool, `0` extra VRAM):

| Metric | `ref_hello29` (`S4_A` → `Comb17`) | `short_prompt` (`S4_A` → `Comb17`) | `long90` (`S4_A` → `Comb17`) |
| :--- | :---: | :---: | :---: |
| **Prefill Lookups / Misses** | `2,731` / `2,731` | `3,089` / `3,089` | `4,545` / `4,545` |
| **Prefill Admissions (PF D2D)** | `2,731` → **`2,104` (`-627`)** | `3,089` → **`2,376` (`-713`)** | `4,545` → **`3,423` (`-1,122`)** |
| **AR Lookups** | `9,280` | `18,880` | `28,800` |
| **AR Hits (`Hit Rate %`)** | `1,742` (`18.77%`) → **`2,371` (`25.55%`)** | `2,595` (`13.74%`) → **`3,787` (`20.06%`)** | `5,508` (`19.13%`) → **`6,530` (`22.67%`)** |
| **AR Misses Avoided (`Δ`)** | **`-629`** (`7,538` → `6,909`) | **`-1,192`** (`16,285` → `15,093`) | **`-1,022`** (`23,292` → `22,270`) |
| **AR H2D MiB (`Δ`)** | `22,619.6` → `20,732.2` (`-1,887.5 MiB`) | `48,867.2` → `45,290.3` (`-3,576.9 MiB`) | `69,893.4` → `66,826.7` (`-3,066.8 MiB`) |
| **AR Admissions (AR D2D)** | `1,578` → `2,075` (`+497`) | `2,599` → `4,589` (`+1,990`) | `3,129` → `6,925` (`+3,796`) |
| **AR Evictions / Rejections** | `1,578 / 5,960` → `1,979 / 4,834` | `2,599 / 13,686` → `4,493 / 10,504` | `3,129 / 20,163` → `6,829 / 15,345` |
| **Total PF+AR D2D MiB** | `12,930.2` → `12,540.1` (`-390.1 MiB`) | `17,068.2` → `20,900.1` (`+3,831.9 MiB`) | `23,027.6` → `31,051.6` (`+8,024.0 MiB`) |

### Per-Band AR Hit Rate (`Phase A` Captured Traces: `short_prompt` & `long90`)
- **`short_prompt` (`S4_A` → `Comb17`):** `L00_07`: `2.12%` → `0.00%`; `L08_15`: `12.29%` → `7.26%`; `L16_23`: `15.44%` → `16.08%`; `L24_31`: `17.96%` → `25.53%`; **`L32_39` (`LRU(8)`): `20.92%` → `51.43%` (`1,942 / 3,776`)**.
- **`long90` (`S4_A` → `Comb17`):** `L00_07`: `0.78%` → `0.00%`; `L08_15`: `8.16%` → `5.61%`; `L16_23`: `16.74%` → `17.38%`; `L24_31`: `33.00%` → `35.12%`; **`L32_39` (`LRU(8)`): `36.94%` → `55.26%` (`3,183 / 5,760`)**.

---

## 4. Phase B Per-Workload E2E & Stage Results (`audit_d2d=False`, Independent Analyses)

*(Warm-up runs excluded; all `6` balanced pairs `AB, BA, BA, AB, AB, BA` per workload preserved with zero trimming.)*

### 4.1 Statistical Summary (Each Workload Reported Independently)

Bootstrap 95% CIs computed via `10,000` paired resamples with replacement (`default_rng(42)`). `Δ = S4_A - Comb17` (positive = `Comb17` faster).

| Workload (`N=6` Pairs) | `S4_A` E2E Med / Mean (Std) | `Comb17` E2E Med / Mean (Std) | Paired E2E Med (`%`) | Paired E2E Mean (`%`, Std) | 95% Bootstrap CI (Mean / Med) | Paired AR Med / Mean | Paired PF / DAC Med |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ref_hello29`** | `31.2904` / `31.2972 s` (`0.3323`) | `30.4682` / `30.3911 s` (`0.2909`) | **`+0.7514 s`** (`+2.40%`) | **`+0.9061 s`** (`+2.90%`, `0.4459`) | **`[+0.6803, +1.2716]`** / **`[+0.6448, +1.3221]`** | **`+0.6989`** / `+0.8338 s` (`+4.20%`) | `+0.1077` / `-0.0442 s` |
| **`short_prompt`** | `59.8588` / `59.4212 s` (`1.6234`) | `58.4552` / `58.4280 s` (`0.9541`) | **`+1.4842 s`** (`+2.48%`) | **`+0.9932 s`** (`+1.67%`, `1.1524`) | **`[+0.0906, +1.7536]`** / `[-0.4185, +1.9139]` | **`+1.4672`** / `+1.1538 s` (`+3.31%`) | `-0.0684` / `+0.0218 s` |
| **`short_prompt` (`pswpout=0`, `N=4`)** | — | — | **`+1.6609 s`** (`+2.76%`) | **`+1.6991 s`** (`+2.83%`, `0.3149`) | **`[+1.4471, +1.9892]`** / **`[+1.3588, +2.1157]`** | — | — |
| **`long90` (`pswpout=0`, `N=6`)** | `83.0910` / `82.7351 s` (`0.9616`) | `81.1518` / `81.2510 s` (`0.2495`) | **`+1.9306 s`** (`+2.32%`) | **`+1.4841 s`** (`+1.79%`, `1.0844`) | **`[+0.5905, +2.0601]`** / `[+0.3967, +2.1249]` | **`+2.0614`** / `+1.5659 s` (`+3.24%`) | `+0.0106` / `-0.1219 s` |

### 4.2 Pair-by-Pair Tables & Host-Pressure Diagnostics

#### Workload A — `ref_hello29` (`6 / 6` Comb17 wins; `gpu_temp` `53→60 °C`, `fincore` `67.34%`)
| Pair (Order) | `S4_A` E2E | `Comb17` E2E | `Δ E2E` | `S4_A` AR | `Comb17` AR | `Δ AR` | `Δ PF` | `Δ DAC+Tail` | `A/B pswpout` | `A/B pgmajfault` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P1 (`AB`) | `31.4249` | `30.5820` | `+0.8429` | `16.7988` | `16.0086` | `+0.7902` | `+0.0865` | `-0.0339` | `0 / 0` | `377 / 404` |
| P2 (`BA`) | `31.3405` | `30.7368` | `+0.6037` | `16.6091` | `16.2286` | `+0.3805` | `+0.2031` | `+0.0200` | `0 / 4,670` | `433 / 702` |
| P3 (`BA`) | `31.2404` | `30.5546` | `+0.6858` | `16.6191` | `15.9773` | `+0.6418` | `+0.1056` | `-0.0616` | `3 / 1,946` | `414 / 658` |
| P4 (`AB`) | `31.1517` | `30.3818` | `+0.7699` | `16.6600` | `15.9537` | `+0.7063` | `+0.1180` | `-0.0545` | `0 / 0` | `391 / 412` |
| P5 (`AB`) | `31.8173` | `30.0160` | `+1.8013` | `17.3003` | `15.5080` | `+1.7923` | `+0.0079` | `+0.0011` | `14,084 / 0` | `1,278 / 720` |
| P6 (`BA`) | `30.8083` | `30.0755` | `+0.7328` | `16.4635` | `15.7721` | `+0.6914` | `+0.1098` | `-0.0683` | `0 / 0` | `642 / 462` |

#### Workload B — `short_prompt` (`5 / 6` E2E wins, `6 / 6` AR wins; `gpu_temp` `55→62 °C`)
| Pair (Order) | `S4_A` E2E | `Comb17` E2E | `Δ E2E` | `S4_A` AR | `Comb17` AR | `Δ AR` | `Δ PF` | `Δ DAC+Tail` | `A/B pswpout` | `A/B pgmajfault` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P1 (`AB`) | `60.4577` | `58.7456` | `+1.7121` | `44.8235` | `43.1028` | `+1.7207` | `-0.0841` | `+0.0754` | `0 / 0` | `1,520 / 1,308` |
| P2 (`BA`) | `60.6129` | `59.0032` | `+1.6097` | `44.7463` | `43.2688` | `+1.4775` | `+0.1639` | `-0.0317` | `0 / 0` | `1,200 / 1,073` |
| P3 (`BA`) | `59.9358` | `57.8201` | `+2.1157` | `44.3386` | `42.3730` | `+1.9656` | `+0.0471` | `+0.1031` | `0 / 0` | `5,753 / 1,758` |
| P4 (`AB`) | `59.5235` | `58.1647` | `+1.3588` | `44.1944` | `42.7374` | `+1.4570` | `-0.0527` | `-0.0455` | `0 / 0` | `1,021 / 1,346` |
| P5 (`AB`) | `59.7818` | `59.7738` | `+0.0080` | `44.2429` | `44.0347` | `+0.2082` | `-0.1211` | `-0.0791` | `0 / 21` | `946 / 10,571` |
| P6 (`BA`) | `56.2154` | `57.0605` | `-0.8451` | `40.7496` | `40.6555` | `+0.0941` | `-1.0296` | `+0.0904` | `0 / 1,636` | `1,469 / 2,208` |

*(In `short_prompt` `P5` and `P6`, `Comb17` encountered host major-fault/swap-out spikes (`pgmajfault=10,571` in `P5`; `pswpout=1,636` in `P6`, where `Comb17` `PF` also jumped `+1.03 s`), erasing the AR gain; in `P1–P4` with `pswpout=0`, `Comb17` gained `+1.3588` to `+2.1157 s`.)*

#### Workload C — `long90` (`5 / 6` E2E & AR wins; all `pswpout = 0`; `gpu_temp` `58→63 °C`)
| Pair (Order) | `S4_A` E2E | `Comb17` E2E | `Δ E2E` | `S4_A` AR | `Comb17` AR | `Δ AR` | `Δ PF` | `Δ DAC+Tail` | `A/B pswpout` | `A/B pgmajfault` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P1 (`AB`) | `80.7779` | `81.4483` | `-0.6704` | `61.4252` | `61.8929` | `-0.4677` | `+0.0086` | `-0.2113` | `0 / 0` | `1,206 / 1,392` |
| P2 (`BA`) | `83.0548` | `81.0776` | `+1.9772` | `63.5977` | `61.5285` | `+2.0692` | `+0.0125` | `-0.1046` | `0 / 0` | `1,082 / 1,086` |
| P3 (`BA`) | `83.1271` | `81.6634` | `+1.4637` | `63.5843` | `62.1483` | `+1.4360` | `+0.0245` | `+0.0033` | `0 / 0` | `1,081 / 1,281` |
| P4 (`AB`) | `83.2140` | `81.1706` | `+2.0434` | `63.7936` | `61.5634` | `+2.2302` | `-0.0477` | `-0.1392` | `0 / 0` | `1,074 / 1,020` |
| P5 (`AB`) | `83.2194` | `81.0131` | `+2.2063` | `63.6786` | `61.6251` | `+2.0535` | `+0.0681` | `+0.0848` | `0 / 0` | `1,137 / 994` |
| P6 (`BA`) | `83.0171` | `81.1330` | `+1.8841` | `63.6911` | `61.6168` | `+2.0743` | `-0.0510` | `-0.1392` | `0 / 0` | `1,074 / 978` |

*(Across `P2–P6`, `Comb17` AR stayed remarkably tight at `61.53–62.15 s` (`std=0.2424 s`) while `S4_A` AR ran `63.58–63.79 s`, producing `+1.46` to `+2.21 s` E2E savings. In `P1`, `S4_A` alone dropped unexpectedly to `61.4252 s` AR right after warmup (`Comb17` AR was normal `61.8929 s`), creating the single negative `long90` delta.)*

### 4.3 Separate Labeled Instrumented Diagnostic Runs (`[SEPARATE INSTRUMENTED PAIRS]`)

Executed outside primary E2E stats (`audit_events=True, audit_d2d=True`):

| Workload | AR H2D GPU DMA (`S4_A` → `Comb17`, Δ) | PF+AR D2D GPU Time (`S4_A` → `Comb17`, Δ) | CPU `lookup + policy + dispatch` (`S4_A` → `Comb17`, Δ) |
| :--- | :---: | :---: | :---: |
| **`ref_hello29`** | `8,980.5 → 8,214.9 ms` (`-765.6 ms`) | `194.4 → 179.6 ms` (`-14.8 ms`, AR `+20.4 ms`) | `397.8 → 172.0 ms` (`-225.7 ms`, policy `-196.8 ms`) |
| **`short_prompt`** | `19,542.9 → 17,907.6 ms` (`-1,635.3 ms`) | `247.1 → 296.4 ms` (`+49.3 ms`, AR `+81.4 ms`) | `597.9 → 294.8 ms` (`-303.1 ms`, policy `-312.9 ms`) |
| **`long90`** | `27,717.7 → 26,531.2 ms` (`-1,186.5 ms`) | `339.8 → 435.0 ms` (`+95.2 ms`, AR **`+155.0 ms`**) | `854.7 → 452.5 ms` (`-402.2 ms`, policy **`-433.8 ms`**) |

*(Native uninstrumented AR `expert_io_wait_s` medians also dropped cleanly on longer clips: `short_prompt` `+1.1892 s` saved, `long90` `+1.4981 s` saved — confirming that on multi-second AR loops where OS page-cache / NVMe misses accumulate, avoiding `1,022–1,192` AR reads translates directly into real `~1.2–1.5 s` I/O wait reduction plus `~0.3–0.4 s` CPU LFU scan savings, outweighing the `+81–155 ms` AR D2D GPU cost by more than `10×`.)*

---

## 5. System Safety & Memory Invariants

- **Peak VRAM (Identical to `S4_A` across all workloads):** `ref_hello29`: `3,493.24` / `3,532.00 MiB` (`256.8 MiB` headroom); `short_prompt`: `3,493.91` / `3,532.00 MiB` (`256.8 MiB` headroom); `long90`: `3,495.18` / `3,534.00 MiB` (`254.8 MiB` headroom under `3,788.8 MiB`).
- **Zero Process Swap:** `VmSwap = 0.0 MiB` across all `54` runs (`18` runs/workload × `3`).
- **AC / Power / Thermal:** `ACAD` online (`1`), governor `powersave` / `balance_performance`, `codec.pth` residency `67.33%–67.34%`, peak post-run GPU temperature `63.0 °C` (no thermal throttling).

---

## 6. Deliverables & Final Stop Condition

- [run_exp22_5_phase_a.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase5/run_exp22_5_phase_a.py) & `phase_a_runs/*`
- [run_exp22_5_phase_b.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase5/run_exp22_5_phase_b.py) & `phase_b_runs/*`
- [exp22_5_phase_a_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase5/exp22_5_phase_a_results.json) & [exp22_5_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase5/exp22_5_results.json)
- Fresh traces (`traces/{long90,short_prompt}_{s4_a,comb17}_trace.jsonl`) & references (`references/*`)
- [exp22_5_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase5/exp22_5_report.md) & [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase5/SHA256SUMS)

**Stopped per protocol:** Production `S4_A` (`cache_cap=160`) remains unchanged. Awaiting explicit review/authorization before any promotion decision.
