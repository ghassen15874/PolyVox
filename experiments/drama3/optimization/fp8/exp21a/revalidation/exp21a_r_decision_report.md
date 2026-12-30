# Experiment 21A-R — Controlled Host Memory Revalidation Decision Report

**Date:** 2026-12-08  
**Final Decision:** **`INSUFFICIENT EVIDENCE`** — **Keep production on byte-identical `S4_A` (`NOT PROMOTED`)**  
**Verified Production Integrity (`S4_A` Untouched):**
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` (`cache_cap=160`)
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

Related Detailed Reports:
- [host_baseline_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/revalidation/host_baseline_report.md)
- [dac_analysis_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/revalidation/dac_analysis_report.md)
- [exp21a_r_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/revalidation/exp21a_r_results.json)

---

## 1. Phase 2 — Controlled Balanced ABBA Comparison (`S4_A -> S4_B -> S4_B -> S4_A` × 2)

All 8 fresh subprocesses executed [PromotedDrama3Engine](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`S4_A`, `cap=160`) vs. isolated [Exp21ACacheCapEngine](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/exp21a_cache_cap_engine.py) (`S4_B`, `cap=216`) identically on `"Hello world!"` (`seed=42`, `audit_events=False`, `audit_invariants=False`). Every run passed `319/319` tokens, natural EOS `248046`, exact WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `0` CUDA errors/OOMs, and `VmSwap = 0.00 MiB`.

### Raw Per-Run Metrics (All 8 Runs Preserved)

| Run Tag | Variant (`cap`) | `e2e_s` | `prefill_s` | `ar_s` | `dac_plus_tail_s` | Peak VRAM Alloc / Res (`MiB`) | Guard Margin | `pswpout` / `pswpin` / `pgmaj` | `MemAvailable` (`MiB`) | `SwapUsed` (`MiB`) | `load` (`1m` pre→post) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_r1_s4a` | `S4_A` (`160`) | `36.1969` | `12.9901` | `19.9126` | `3.2942` | `3,493.24 / 3,532.0` | `256.8` | `4,487 / 1,746 / 2,669` | `12,298 -> 10,438` | `2,996 -> 3,012` | `2.10 -> 2.80` |
| `b1_r2_s4b` | `S4_B` (`216`) | `34.4287` | `13.9640` | `17.5410` | `2.9237` | `3,661.28 / 3,700.0` | `88.8` | `4,284 / 1,594 / 2,529` | `12,377 -> 10,421` | `3,012 -> 3,029` | `2.80 -> 2.96` |
| `b1_r3_s4b` | `S4_B` (`216`) | `32.0017` | `13.0286` | `16.9806` | `1.9925` | `3,661.28 / 3,700.0` | `88.8` | `0 / 587 / 420` | `12,364 -> 10,362` | `3,029 -> 3,007` | `2.88 -> 3.64` |
| `b1_r4_s4a` | `S4_A` (`160`) | `31.8283` | `12.8406` | `17.0369` | `1.9508` | `3,493.24 / 3,532.0` | `256.8` | `0 / 423 / 563` | `12,339 -> 10,346` | `3,007 -> 3,006` | `3.51 -> 4.26` |
| `b2_r5_s4a` | `S4_A` (`160`) | `31.6184` | `12.7519` | `16.9467` | `1.9198` | `3,493.24 / 3,532.0` | `256.8` | `0 / 333 / 308` | `12,396 -> 10,434` | `3,006 -> 3,006` | `4.08 -> 4.12` |
| `b2_r6_s4b` | `S4_B` (`216`) | `31.3823` | `12.7672` | `16.6852` | `1.9299` | `3,661.28 / 3,700.0` | `88.8` | `0 / 408 / 345` | `12,321 -> 10,302` | `3,006 -> 3,006` | `4.03 -> 4.43` |
| `b2_r7_s4b` | `S4_B` (`216`) | `31.2082` | `12.6158` | `16.5606` | `2.0318` | `3,661.28 / 3,700.0` | `88.8` | `0 / 319 / 289` | `12,298 -> 10,436` | `3,005 -> 2,989` | `4.16 -> 3.91` |
| `b2_r8_s4a` | `S4_A` (`160`) | `33.2930` | `12.8447` | `18.2387` | `2.2096` | `3,493.24 / 3,532.0` | `256.8` | `0 / 1,676 / 722` | `12,411 -> 10,362` | `2,989 -> 2,986` | `3.83 -> 4.80` |

### Balanced Pair Breakdown & Objective Host-Contamination Audit

| Pair | Pairing (`S4_A` vs. `S4_B`) | `S4_A -> S4_B` E2E (`s`) | **E2E Gain (`s`)** | **AR Gain (`s`)** | **Prefill Gain (`s`)** | **DAC Gain (`s`)** | Host Evidence Classification |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `b1_r1_s4a` vs `b1_r2_s4b` | `36.1969 -> 34.4287` | **`+1.7682`** | `+2.3716` | `-0.9739` | `+0.3705` | **Contaminated:** Active swap-out (`pswpout=4,487/4,284`) & `pgmajfault=2,669/2,529` in both runs |
| **2** | `b1_r4_s4a` vs `b1_r3_s4b` | `31.8283 -> 32.0017` | **`-0.1734`** | `+0.0563` | `-0.1880` | `-0.0417` | **Valid / Uncontaminated** (`pswpout=0/0`, `pswpin=423/587`, `pgmaj=563/420`) |
| **3** | `b2_r5_s4a` vs `b2_r6_s4b` | `31.6184 -> 31.3823` | **`+0.2361`** | `+0.2615` | `-0.0153` | `-0.0101` | **Valid / Uncontaminated** (`pswpout=0/0`, `pswpin=333/408`, `pgmaj=308/345`) |
| **4** | `b2_r8_s4a` vs `b2_r7_s4b` | `33.2930 -> 31.2082` | **`+2.0848`** | `+1.6781` | `+0.2289` | `+0.1778` | **Asymmetric Host Pressure:** `b2_r8_s4a` hit `pswpin=1,676` (`4–5×` peer runs), `pgmaj=722`, `loadavg=4.80`, inflating its AR to `18.2387 s` |

- **Unadjusted 4-Pair Summary (All 8 Runs):**
  - `S4_A` E2E median `32.5606 s` → `S4_B` E2E median **`31.6920 s`**; **Paired E2E median gain `+1.0022 s`** (mean `+0.9789 s`), AR median `17.6378 -> 16.8329 s` (`4/4` AR pairs positive), DAC median `2.0802 -> 2.0122 s` (`0.00 MiB VmSwap`).
- **Uncontaminated Subset Analysis (`pswpout == 0` and balanced low `pswpin/pgmajfault`):**
  - Excluding Pair 1 (`pswpout = 4,487/4,284`) leaves 3 zero-`pswpout` pairs (`-0.1734, +0.2361, +2.0848 s`), median = **`+0.2361 s`** (`< 0.50 s`).
  - Further excluding Pair 4 because `b2_r8_s4a` experienced an asymmetric swap-in burst (`pswpin = 1,676` vs `319–587`, `loadavg = 4.80`) leaves only **2 cleanly balanced pairs** (Pair 2: `-0.1734 s`, Pair 3: `+0.2361 s`; median **`+0.0314 s`**). Across the entire ABBA sequence, rising host load (`2.10 -> 4.80`) and pre-existing swap occupancy (`~3.0 GiB`) slowed both engines by `~1.4–1.6 s` relative to Exp 21A (`29.6852 s` `cap=216` / `30.3642 s` `S4_A`).

---

## 2. Phase 4 Decision Gate Assessment

| Phase 4 Promotion Requirement | Observed Result | Gate Status |
| :--- | :--- | :---: |
| Exact token (`319/319`) & WAV parity | `8/8` Phase 2 + `2/2` Phase 3 exact | **PASS** |
| No CUDA errors or OOM | `0` errors / `0` OOMs | **PASS** |
| VRAM guard headroom `>= 64 MiB` | `3,700.0 MiB` reserved (**`88.8 MiB` margin**) | **PASS** |
| No reproducible swap-related DAC regression | `S4_B` DAC `2.0122 s` vs `S4_A` `2.0802 s` (`r=-0.13` with `cap`) | **PASS** |
| No material Prefill or DAC regression | Prefill delta `-0.0553 s`; DAC `+0.0680 s` | **PASS** |
| **At least 3 valid uncontaminated balanced pairs** | **Only 2 clean pairs** (Pairs 1 & 4 had objective `pswpout`/`pswpin` bursts) | **FAIL** |
| **Stable clean paired median E2E gain `>= +0.50 s`** | Unadjusted 4-pair median `+1.0022 s`, but zero-`pswpout` median `+0.2361 s` and uncontaminated 2-pair median `+0.0314 s` | **FAIL (Host Unstable)** |

**Final Verdict:** **`INSUFFICIENT EVIDENCE`**

1. **Root cause of earlier DAC delay clarified:** Balanced ABBA + Phase 3 boundary tracing showed `cache_cap=216` does **not** cause a DAC or swap regression (`VmSwap = 0.00 MiB` on `8/8` runs, `S4_B` DAC median `2.0122 s`, `r = +0.97–0.99` linking DAC delays to host `pswpout`/`pgmajfault` bursts).
2. **Promotion blocked on clean-pair stability threshold:** Because host background pressure (`~3.0 GiB SwapUsed`, `loadavg 2.1 -> 4.8`, `pswpin` bursts) invalidated 2 of the 4 pairs, only 2 cleanly uncontaminated pairs remain and cannot confirm a stable `>= 0.50 s` E2E gain under clean production conditions.
3. **Production Status:** Remains byte-identical **`S4_A`** (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`). Do not promote `S4_B` automatically.
