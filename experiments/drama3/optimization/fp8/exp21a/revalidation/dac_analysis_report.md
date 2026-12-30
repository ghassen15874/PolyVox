# Experiment 21A-R — Phase 3: DAC-Specific Analysis

**Objective:** Evaluate `DAC + tail` behavior independently of Prefill and AR, and assess what host or engine signals correlate with the `7.13–9.22 s` DAC tail delays observed during the earlier promotion attempt.  
**Constraint Verification:** [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`) and [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`S4_A`: `48cd0b...`) remained completely unmodified.

---

## 1. Independent DAC + Tail Comparison (`S4_A` vs. `S4_B`, Phase 2 ABBA `n = 8`)

| Metric (`dac_plus_tail_s` & Concurrent Swap) | `S4_A` (`cache_cap=160`, `n=4`) | `S4_B` (`cache_cap=216`, `n=4`) | Delta (`S4_A - S4_B`) |
| :--- | :---: | :---: | :---: |
| Raw `dac_plus_tail_s` values | `3.2942, 1.9508, 1.9198, 2.2096` | `2.9237, 1.9925, 1.9299, 2.0318` | — |
| **Median `dac_plus_tail_s`** | **`2.0802 s`** | **`2.0122 s`** | **`+0.0680 s`** *(no regression)* |
| `VmSwap` across all 4 runs | `0.00 MiB` (`4/4`) | `0.00 MiB` (`4/4`) | Identical (`0`) |
| `pswpout` across Runs 1–4 / 5–8 | `4487, 0, 0, 0` | `4284, 0, 0, 0` | Matched within host phase |

When host swap-out is absent (`pswpout = 0`, Runs 3–8), `dac_plus_tail_s` stayed tightly clustered at **`1.9198–2.2096 s`** for `S4_A` and **`1.9299–2.0318 s`** for `S4_B`, demonstrating that `cache_cap=216` does **not** reproduce the `7.13–9.22 s` DAC delay when host swap-out is inactive.

---

## 2. Phase 3 Sub-Phase Boundary Isolation (`p3_dac_s4a.json` vs. `p3_dac_s4b.json`)

*(Executed in separate diagnostic subprocesses outside Phase 2 clean timings, measuring `meminfo`, `vmstat`, and `codec.pth` `fincore` immediately before and after `load_drama3_codec_exp9`.)*

| Sub-Phase / Boundary Telemetry | `S4_A` (`cap=160`) | `S4_B` (`cap=216`) | Observation |
| :--- | :---: | :---: | :--- |
| `prefill_s` / `ar_s` / `e2e_s` | `13.9455` / `17.9531` / `34.1035 s` | `12.6264` / `16.5921` / `31.1303 s` | `S4_B` faster in both AR and DAC |
| **`dac_plus_tail_s` total** | **`2.2049 s`** | **`1.9118 s`** | `S4_B` `-0.2931 s` |
| — `codec_load_wall_s` (`load_drama3_codec_exp9`) | `1.3722 s` *(H2D `1,279.94 MiB`, `to_cuda=0.628 s`, `construct_meta=0.536 s`, `torch_load_mmap=0.047 s`)* | `1.1407 s` | Both faster than `1.4 s` |
| — `vocode_and_tail_s` | `0.8327 s` | `0.7711 s` | Normal CUDA vocode |
| `AnonPages` right BEFORE `codec_load` (`pre_dac`) | **`4,165.04 MiB`** | **`4,166.94 MiB`** | Cache already released (`0 MiB` VRAM diff, `< 2 MiB` host diff) |
| `codec.pth` `fincore` BEFORE `codec_load` | `1,200.88 MiB` (`67.30%`) | `1,200.88 MiB` (`67.30%`) | Identical page-cache residency |
| `vmstat` **during** `codec_load` | `pswpout=0, pgsteal_kswapd=0, pswpin=0, pgmajfault=11` | `pswpout=0, pgsteal_kswapd=0, pswpin=0, pgmajfault=11` | Zero reclaim/swap inside `codec_load` |
| `vmstat` **during** `Prefill+AR+Teardown` | `pswpout=0, pgsteal_kswapd=4,267,658, pgmajfault=460` | `pswpout=0, pgsteal_kswapd=4,047,574, pgmajfault=367` | All file-cache churn occurs during `9.5 GB` model streaming, **before** DAC starts |

Because `PromotedDrama3Engine.generate()` executes `self.close()` → `self.vram_cache.release()` and `torch.cuda.empty_cache()` **prior** to loading `codec.pth`, host `AnonPages` (`4,165` vs `4,167 MiB`) and `codec.pth` page-cache residency (`1,200.88 MiB`) are virtually identical for `S4_A` and `S4_B` when DAC begins.

---

## 3. Quantitative Correlation Analysis (`dac_plus_tail_s` vs. Host Signals)

Pearson correlation (`r`) computed across Phase 2 (`n = 8`) and pooled Phase 2 + Promotion Clean Runs (`n = 11`, where Runs 2–3 experienced `7.1272 s` and `9.2198 s` DAC delays alongside `pswpout = 38,946` and `48,362`):

| Explanatory Variable | `r` vs. `dac_plus_tail_s` (`Phase 2, n=8`) | `r` vs. `dac_plus_tail_s` (`Phase 2 + Promo, n=11`) | Empirical Interpretation |
| :--- | :---: | :---: | :--- |
| **`pswpout` (anonymous swap-out pages)** | **`+0.9715`** | **`+0.9888`** | Strongest association across both samples |
| **`pgmajfault` (major page faults)** | **`+0.9809`** | **`+0.7223`** | Very strong association with fault stalls |
| `pswpin` (swap-in pages) | `+0.8303` | — | Co-occurs when swapped pages are read back |
| `pgsteal_kswapd` (page-cache reclaim) | `+0.7756` | — | Present during all runs (`~4.2–6.3M` pages), spikes alongside swap pressure |
| `SwapUsed` before run | `-0.2727` | `+0.6747` | Weak/inconsistent alone; rising `SwapUsed` during pressure aligns with `pswpout` |
| `codec.pth` `fincore` before run | `-0.4993` | — | Modest (`codec.pth` stayed `~67.3%` resident across all Phase 2 runs) |
| **`cache_cap` (`160` vs. `216`)** | **`-0.1256`** | `+0.3181` *(confounded by promo Runs 2–3)* | **No intrinsic `cache_cap` effect once Phase 2 is balanced** |

### Phase 3 Analytical Conclusion (Distinguishing Correlation from Causation)
- Strong empirical correlation (`r = +0.97` to `+0.99`) links `dac_plus_tail_s` spikes directly to **anonymous memory swap-out (`pswpout`) and major page faults (`pgmajfault`)** rather than `cache_cap=216` (`r = -0.1256` in balanced ABBA).
- Correlation alone does not isolate which background or `torch.load(..., mmap=True)` allocation crossed Linux's reclaim/swap watermark during the promotion Runs 2–3 (`dac = 7.13–9.22 s`), nor was DAC code modified to test forced cache-drop interventions; however, identical `AnonPages` (`~4.17 GiB`), identical `codec.pth` residency (`67.3%`), zero `VmSwap`, and `2.0122 s` median DAC under balanced ABBA establish that **the `7.13–9.22 s` promotion regression was transient host memory/swap contention rather than an intrinsic `S4_B` DAC defect**.
