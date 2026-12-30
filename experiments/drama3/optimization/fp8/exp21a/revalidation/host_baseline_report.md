# Experiment 21A-R — Phase 1: Host Memory & System Baseline Report

**Date:** 2026-12-08  
**Production Integrity Verified (`S4_A` Untouched):**
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

---

## 1. Pre-ABBA Host Memory & Swap Stability Snapshot ([phase1_stability_pre_abba.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/revalidation/phase1_stability_pre_abba.json))

A 5.0-second quiescent probe was captured immediately prior to Phase 2 ABBA execution with zero processes terminated and zero page caches cleared:

| Metric | `t0` Baseline | `t1` (`+5.0 s`) | `5s` Delta | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `MemTotal` (`MiB`) | `15,778.85` | `15,778.85` | `0.00` | `16,157,540 kB` |
| `MemFree` (`MiB`) | `2,623.09` | `2,606.28` | `-16.81` | |
| **`MemAvailable` (`MiB`)** | `12,848.64` | `12,831.88` | `-16.76` | `~12.53 GiB` available |
| `Cached` (`MiB`) | `10,685.30` | `10,681.37` | `-3.93` | |
| `SwapCached` (`MiB`) | `598.91` | `598.91` | `0.00` | |
| `AnonPages` (`MiB`) | `1,794.94` | `1,797.06` | `+2.12` | Background IDE/daemons |
| **`SwapTotal` (`MiB`)** | `16,166.00` | `16,166.00` | `0.00` | |
| **`SwapFree` (`MiB`)** | `13,169.89` | `13,169.89` | `0.00` | |
| **`SwapUsed` (`MiB`)** | **`2,996.11`** | **`2,996.11`** | **`0.00`** | Zero active swap growth |
| `vmstat pswpin` / **`pswpout`** | — | — | `56` / **`0`** | Zero active swap-out |
| `vmstat pgmajfault` / `pgsteal_kswapd` | — | — | `19` / **`0`** | Zero kswapd reclaim |

*(Initial snapshot [phase1_host_baseline.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/revalidation/phase1_host_baseline.json) recorded `MemAvailable = 12,995.18 MiB`, `SwapUsed = 3,019.76 MiB`, `vmstat` `pswpin = 1,046,686`, `pswpout = 2,136,186`, `pgmajfault = 706,857`, `pgsteal_kswapd = 442,546,573`, `pgscan_kswapd = 449,711,824`.)*

---

## 2. `codec.pth` Page-Cache Residency (`fincore`)
- File: `models/drama-3/codec.pth` (`1,784.42 MiB` / `1.7G` logical size)
- Pre-ABBA `fincore` resident: **`1,201.67 MiB`** (`1.2G`, `307,626` `4 KiB` pages, **`67.34%`** already resident in Linux page cache).

---

## 3. GPU, CPU Load, Power Profile, & Background Process RSS
- **GPU (`nvidia-smi`):** `0.0%` GPU utilization, `0.0%` memory controller utilization, **`8.0 / 4,096.0 MiB`** VRAM used, `38 C`, **`0` compute apps**.
- **CPU Load & Power:** `loadavg = 2.59 2.07 2.25`; AC online (`1`), `scaling_governor = powersave`, `energy_performance_preference = balance_performance`.
- **Top Resident Background Processes (`RSS >= 58 MiB`):**
  - `antigravity-ide`: `355.5 / 310.2 / 164.3 / 158.9 / 73.1 / 69.7 / 56.9 MiB` (`364,036 / 317,684 / 168,272 / 162,720 / 74,812 / 71,348 / 58,268 KiB`)
  - `agy`: `309.0 MiB` (`316,392 KiB`)
  - `mysqld` (`3` instances): `106.7 / 99.8 / 88.6 MiB` (`109,292 / 102,244 / 90,736 KiB`)
  - `Xorg`: `92.5 MiB` (`94,716 KiB`)
  - `pyrefly`: `76.2 MiB` (`78,008 KiB`)
  - `containerd`: `58.3 MiB` (`59,724 KiB`)
  - No competing games, browsers, or GPU workloads present.

**Phase 1 Assessment:** Host was quiescent with `pswpout = 0`, `pgsteal_kswapd = 0`, and `12.53 GiB MemAvailable` at idle, though carrying `~2.93 GiB` pre-existing `SwapUsed`, active IDE/system daemons (`~1.75 GiB` `AnonPages`), and `loadavg = 2.59` — which left modest margin once a `4.0 GiB` Python process + `~10 GiB` sequential safetensors/codec reads ran consecutively.
