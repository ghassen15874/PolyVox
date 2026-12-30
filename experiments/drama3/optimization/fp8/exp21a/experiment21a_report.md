# Experiment 21A — Controlled VRAM Expert Cache Capacity Sweep Report

**Date:** 2026-12-08  
**Protected Production State (`S4_A` Verified Untouched):**
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`
- `S0` Backup: `78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`

---

## A. Implementation

- **Isolated Files Created (`experiments/exp21a/`):**
  - [exp21a_cache_cap_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/exp21a_cache_cap_engine.py) (`Exp21ACacheCapEngine(PromotedDrama3Engine)`)
  - [phase0_vram_budget_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/phase0_vram_budget_audit.md)
  - [test_exp21a_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/test_exp21a_gates.py)
  - [exp21a_benchmark.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/exp21a_benchmark.py)
- **Cache Capacities Evaluated:**
  - `160` (`S4_A` baseline reference)
  - **`200`** (`+40` slots / `+120.03 MiB`)
  - **`216`** (`+56` slots / `+168.04 MiB`, highest conservative safe capacity retaining `>= 64 MiB` headroom below `3,788.8 MiB` per Phase 0 audit).
  - **`240` Prohibited & Not Run:** Would reserve `~3,772.1–3,792.1 MiB` (`< 64 MiB` guard margin) and exceed `237.75 MiB` measured `cudaMemGetInfo` free headroom (`-2.3 MiB` -> CUDA OOM).
- **Single-Variable Isolation Confirmed:** `Exp21ACacheCapEngine.__init__` passes ONLY `cache_cap` to `PromotedDrama3Engine.__init__`, preserving Adaptive LFU (`decay_every_frames=20`), admission/eviction policy, `io_workers=4`, `pinned_pool_size=24`, `n_miss_slots=8`, `vram_dense_mb=2740`, Prefill `S4_A`, AR `OOO_W4`, FP8 dequantization, and CPU runtime unchanged. Each run executed in a fresh subprocess.

---

## B. Memory Safety

| Candidate (`cache_cap`) | Cache Pool Alloc (`MiB`) | Pool Reserved Δ (`MiB`) | Peak AR Alloc (`MiB`) | Peak AR Reserved (`MiB`) | Guard Limit (`MiB`) | Guard Headroom (`>= 64 MiB`) | `VmSwap` / Clean `pswpout` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`160` (`S4_A`)** | `480.117` | `482.0` | `3,493.24` | **`3,532.0`** | `3,788.8` | **`256.8 MiB`** | `0.0 MiB` / `0–21,285` |
| **`200`** | `600.146` | `602.0` | `3,613.27` | **`3,652.0`** | `3,788.8` | **`136.8 MiB`** | `0.0 MiB` / `8,163–64,417` |
| **`216`** | `648.158` | `650.0` | `3,661.28` | **`3,700.0`** | `3,788.8` | **`88.8 MiB`** | `0.0 MiB` / **`0` (`5/5` + audit!)** |

- **Exact Pool Scaling:** Single `torch.empty((cap, 3_146_496), dtype=torch.uint8, device="cuda:0")` allocation during `__init__`; peak allocated and reserved VRAM match Phase 0 projections to `0.01 MiB` (`3,652.0` and `3,700.0 MiB`, leaving `136.8` and `88.8 MiB >= 64.0 MiB` below `3,788.8 MiB`). Zero CUDA OOMs, zero guard violations.
- **Host RAM & Swap Behavior (`16 GiB` Host):** `MemAvailable` remained `~12.2–12.7 GiB -> ~10.2–10.7 GiB`, `VmHWM = 4,036–4,040 MiB`, `VmSwap = 0.0 MiB`, and `pgsteal_kswapd` remained `~3.53–4.16M` clean file-cache pages/run across all capacities. Note: during the `cap=200` batch, background `Cached` levels triggered modest anonymous `pswpout` (`8k–64k` pages) across pairs, whereas ALL `5` clean `cap=216` runs and all `3` audit runs ran with **`pswpout = 0`**.

---

## C. Correctness

All Phase 2 (`test_exp21a_gates.py`), Phase 3 (`18` clean runs), and audit (`3` runs) passed identically:
- **Token Parity:** **`319/319`** exact `torch.equal` token frames (`29` frames, `"Hello world!"`, `seed=42`) vs `S4_A` on every run.
- **Natural EOS:** `248046` (`True`) on every run.
- **WAV SHA256:** `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` on every run.
- **Cache & Buffer Integrity (`audit_invariants=True`):** Identical AR `step_counter = 12,011`, `0` invalid keys, unique slot IDs `0..cap-1`, finite float32 scales on resident slots, `0` pinned-slot waits (`pinned_slot_sync_waits = 0`), `24/24` pinned slots restored.

---

## D. Performance & Cache Behavior Analysis

### D.1 Clean Uninstrumented Balanced Paired Benchmarks (`S4_A -> Cand -> Cand -> S4_A -> Cand -> S4_A`)

| Candidate & Pair | `S4_A` `e2e_s` | Cand `e2e_s` | **E2E Gain (`s`)** | `S4_A` `ar_s` | Cand `ar_s` | **AR Gain (`s`)** | `S4_A` / Cand `prefill_s` | `pswpout` (`S4_A` / Cand) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cap=200` Pair 1** | `32.2954` | `31.5070` | `+0.7884` | `16.4190` | `16.5736` | `-0.1546` | `13.1992 / 12.2542` | `36 / 64,417` |
| **`cap=200` Pair 2** | `31.3283` | `30.9032` | `+0.4251` | `16.5553` | `16.1116` | `+0.4437` | `12.0412 / 12.1783` | `21,285 / 8,163` |
| **`cap=200` Pair 3** | `30.3990` | `30.2913` | `+0.1077` | `16.4274` | `15.8305` | `+0.5969` | `12.1171 / 12.5222` | `0 / 35,104` |
| **`cap=200` 3-Pair Med.** | **`31.3283`** | **`30.9032`** | **`+0.4251 s`** *(mean `+0.4404`)* | `16.4274` | `16.1116` | `+0.3158 s` | `12.1171 / 12.2542` | Fails `< 0.50 s` bar |
| **`cap=216` Pair 1** | `31.2769` | `30.0145` | **`+1.2624`** | `16.4749` | `15.8769` | **`+0.5980`** | `13.0455 / 12.1609` | `0 / 0` |
| **`cap=216` Pair 2** | `30.1721` | `29.7358` | **`+0.4363`** | `16.1014` | `15.9424` | **`+0.1590`** | `12.1254 / 12.0008` | `0 / 0` |
| **`cap=216` Pair 3** | `30.3642` | `29.6852` | **`+0.6790`** | `16.3724` | `16.0498` | **`+0.3226`** | `12.0870 / 11.8642` | `15,972 / 0` |
| **`cap=216` Pair 4** | `31.1006` | `29.4812` | **`+1.6194`** | `16.3011` | `15.6613` | **`+0.6398`** | `12.8125 / 11.9965` | `0 / 0` |
| **`cap=216` Pair 5** | `30.1054` | `29.5024` | **`+0.6030`** | `16.0252` | `15.7059` | **`+0.3193`** | `12.1155 / 11.9424` | `0 / 0` |
| **`cap=216` 3-Pair Med.** | `30.3642` | `29.7358` | **`+0.6284 s`** *(mean `+0.7926`)* | `16.3724` | `15.9424` | `+0.4300 s` | `12.1254 / 12.0008` | `2` swap-free pairs: `+0.8494 s` |
| **`cap=216` 5-Pair Med.** | **`30.3642`** | **`29.6852`** | **`+0.6790 s`** *(mean `+0.9200`)* | **`16.3011`** | **`15.8769`** | **`+0.4242 s`** | `12.1254 / 11.9965` | `4` swap-free pairs: **`+0.9327 s`** |

*(Historical `S4_A` reference: `31.7114 s` E2E / `12.7655 s` Prefill / `17.1143 s` AR; current session clean `S4_A` `5`-run median `30.3642 s` / `16.3011 s` AR, and `cap=216` beat `S4_A` in **`5/5` E2E pairs** and **`5/5` AR pairs**, with all `cap=216` E2Es `<= 30.0145 s` and all `5` `S4_A` E2Es `>= 30.1054 s`.)*

### D.2 Cache Behavior & Component Audit Comparison (`Phase 2` + Separate Instrumented `audit` Runs)

| Metric (`audit` + Phase 2 Cache Trace) | `cap = 160` (`S4_A`) | `cap = 200` | `cap = 216` | Change (`160 -> 216`) |
| :--- | :---: | :---: | :---: | :--- |
| AR Cache Hits / Misses (`step=12,011`) | `1,742 / 7,538` (`18.77%`) | `2,002 / 7,278` (`21.57%`) | **`2,092 / 7,188` (`22.54%`)** | **`+350` hits (`-350` misses, `+3.77 pp`)** |
| Unique AR Keys / Repeated Misses | `3,343` / `4,195` | `3,343` / `3,935` | `3,343` / **`3,845`** | **`-350` repeated AR misses** |
| Admissions / Evictions / Rejections | `1,578 / 1,578 / 5,960` | `1,786 / 1,786 / 5,492` | `1,908 / 1,908 / 5,280` | `+330` admissions (`+22` net useful hits above `1,578`) |
| End Residency (`L0–7 / L8–23 / L24–39`) | `5 / 46 / 109` (`160`) | `6 / 67 / 127` (`200`) | **`6 / 75 / 135` (`216`)** | Extra slots retain mid/deep hot experts |
| Logical AR SSD/H2D Bytes | `23.7184 GB` | `22.9003 GB` | **`22.6171 GB`** | **`-1.1013 GB`** (`-4.64%`) |
| Physical NVMe Read (`audit` E2E) | `14.7884 GB` | `14.7266 GB` | **`14.6708 GB`** | **`-0.1176 GB`** *(most saved misses were Linux page-cache warm!)* |
| Audit AR `h2d_dma_sum` / `io_wait` / `.tolist()` | `8,978.4 ms / 3.389 s / 3.146 s` | `8,556.5 ms / 3.348 s / 2.888 s` | **`8,538.2 ms / 3.247 s / 2.872 s`** | **`-440.1 ms` H2D, `-141.6 ms` I/O wait, `-274.1 ms` `.tolist()`** |
| Audit `ar_s` / `prefill_bb_s` / **`e2e_s`** (`pswpout=0`) | `16.369 / 9.502 / 30.142 s` | `15.917 / 9.450 / 29.932 s` | **`15.871 / 9.467 / 29.617 s`** | **`+0.497 s` AR, `+0.525 s` E2E** |

**Distinction & Mechanism:** Because `~71%` of AR `1 MiB` reads hit the Linux page cache (Exp 20), converting `350` misses into VRAM hits reduced physical NVMe reads modestly (`-0.118 GB` / `-142 ms` `ar_io_wait`), while **eliminating `350 × 1.25 ms` PCIe H2D DMAs (`-440 ms`) and `prev_tail` `.tolist()` drain (`-274 ms`)** delivered **`+0.4242 s` paired AR median gain (`+0.497 s` in `audit`)**, alongside minor Prefill/DAC variance totaling **`+0.6790 s` paired E2E median gain** (`+0.6284 s` on 3 pairs, `+0.5254 s` on `audit`).

---

## E. Decision

- **`cache_cap = 200`:** **`NO-GO — performance threshold not met`** (`+0.4251 s` paired E2E median gain `< 0.50 s`).
- **`cache_cap = 216`:** **`PROMOTION CANDIDATE — all gates passed`**
  - Passes all `10` promotion criteria: `319/319` tokens, `EOS 248046`, exact WAV SHA256, `step_counter=12011`, `3,700.0 MiB` peak reserved VRAM (**`88.8 MiB >= 64 MiB` guard margin**), `0` `pswpout` across `5/5` clean runs + audit, `5/5` positive pairs on both AR (`+0.4242 s` median) and E2E (**`+0.6790 s` 5-pair median**, `+0.6284 s` 3-pair median, `+0.5254 s` audit E2E, `>= 0.50 s`), and `-350` verified AR misses (`18.77% -> 22.54%`).

**Stopped without modifying or promoting `S4_A`. Awaiting explicit approval before any production promotion.**
