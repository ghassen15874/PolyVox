# Experiment 14 — End-to-End CPU/GPU/DRAM Contention Investigation

**Date:** 2026-12-07
**Classification:** Strictly Read-Only Profiling & Feasibility Investigation (no production edits, no code promotion, no parameter/governor/hardware modifications)
**Reference Stack:** Exp 4B (`adaptive_lfu cap=160`, `40` GPU dense layers) + Exp 6 `CandidateCEngine` + CPU BF16 AudioDecoder + Exp 9 `load_drama3_codec_exp9` + Exp 11 Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`)
**Reference E2E Baseline:** `42.4176 s` median (`42.6481 s` mean, `29` frames; [final_baseline_vs_best_comparison.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/final_baseline_vs_best_comparison.md))

> [!IMPORTANT]
> **Final Verdict: LIMITED.**
> Cross-resource contention and scheduling gaps demonstrably exist (`81%–89%` GPU idle during decode frames, `498.8 ms/f` CPU blocking on `os.preadv` futures correlating at `r = 0.9938` with Backbone latency, `17–35/40` layers suffering head-of-line `fut0` waits behind ready OS-cache hits, `~700 ms` NVMe sleep gaps dropping Intel `powersave` CPU clocks `-654 MHz` for `+9.27 ms/f` on AudioDecoder, and concurrent PCIe H2D+AD contention measured at `+10.66 ms/f`).
> However, the overwhelming dominant bottleneck is **physical NVMe SSD capacity/bandwidth (`~24.07 GiB` of mandatory cold expert reads across Prefill + Decode on a `16 GiB RAM / 4 GiB VRAM` host at `~1.0–1.2 GB/s`)** combined with **strict layer-by-layer MoE routing and `Backbone(t) → AudioDecoder(t) → Backbone(t+1)` data dependencies**. Realistic E2E improvement from eliminating avoidable scheduling/contention overhead without hardware changes or lossy model modifications is **small (`~1.5–4.0 s` out of `42.42 s`, ≈ `3.5%–9.5%`)**.

---

## 1. Phase 1 — Synthesis of Existing Evidence & Prior Rejections

From Exp 2, 4, 5, 6, 11, 12, 13, and [final_baseline_vs_best_comparison.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/final_baseline_vs_best_comparison.md):
- **Known & Solved:** `os.preadv` + `24×3 MiB` pinned buffers + ping-pong GPU slots + `CandidateCEngine` sync elimination removed `slot_copy_done[-1].synchronize()` (`76.0 ms/f`), `positions[0].item()` (`30×/f`), and redundant encoder DAC load (`4.1 → 1.1 s`). Exp 11–13 proved CPU BF16 AudioDecoder is memory-bandwidth-bound (`89%–100%` of raw AVX-512 DRAM ceiling at `61–65 ms/f`), and Exp 12 proved GPU residency for AudioDecoder is infeasible on `3,897.5 MiB` VRAM (`4096 MiB` total).
- **Previously Rejected (Not Repeated):** `Step 4A LRU` (`0%` hits), `Step 4C POSIX_FADV_DONTNEED` (`36.8%–57.7%` of prefill experts repeat in decode; `fadvise` raised NVMe reads `+40–48 MiB/f` and slowed decode `+19–43 ms/f`; [experiment4_step4c_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment4_step4c_report.md)), `Step 2C prefetch_k=4` (`50%` wasted reads), `Exp 6 Cand D` (`top_idx[0].tolist()` cannot be removed under exact CPU cache/offset lookup), and `Exp 11 Cand B–E`.
- **Telemetry Limitations:** `perf` is unavailable and `/proc/sys/kernel/perf_event_paranoid = 3` blocks `perf_event_open` (`EACCES`); Intel RAPL `energy_uj` requires root; `nvidia-smi` reports `power.limit = [N/A]` on this RTX 3050 Laptop vBIOS (live `power.draw`, clocks, temp, utilization, and PCIe Gen/width were sampled at `200 ms`).

---

## 2. Phase 2 — Controlled E2E Timeline (`42.9301 s`, `29` Frames)

Measured via [exp14_e2e_timeline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment14/exp14_e2e_timeline.py) in two isolated passes stored in [experiment14_profile_data.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment14/experiment14_profile_data.json):
- **Unperturbed Pass Parity:** **`319 / 319`** exact tokens; **`exp14_unperturbed.wav` SHA256 = `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`** (byte-identical to `step4b_160_hello.wav`).
- **Layer-Event Pass Parity:** **`319 / 319`** exact tokens.

### 2.1 End-to-End Phase Decomposition (Strict Non-Overlapping Critical Path vs Concurrent Activity)

| Stage / Phase | Critical-Path Wall (`s`) | Share of E2E | Concurrent HW / OS Activity |
| --- | ---: | ---: | --- |
| `engine_init_s` *(external to `generate()`)* | `1.1791` | — | Preloads `160 MiB` CB emb + `480 MiB` LFU VRAM pool |
| **`prefill_backbone` (`40` layers, `S=24`)** | **`13.7179`** | **`31.95%`** | `11,389.5 MiB` NVMe (`12,672 ms` busy = `92.4%` duty); CPU `16.2% user / 12.0% iowait / 66.1% idle`; `pgscan_kswapd = 3.35M` |
| `prefill_tower` (`13` CPU layers + `preadv` load) | `2.7700` | `6.45%` | Lazy `os.preadv` load of `2,172 MiB` AD weights + `S=23` BF16 prefill |
| `frame_0` *(prefill-exit decode)* | `0.3396` | `0.79%` | Backbone + AD frame 0 (`Cached` warmup start) |
| **`ar_decode_loop` (`29` frames)** | **`23.6057`** | **`54.99%`** | Mean `811.24 ms/f` (`Backbone = 725.71 ms/f` [`89.5%`] + `AudioDecoder = 84.99 ms/f` [`10.5%`]) |
| `cleanup + Exp 9 DAC load + vocode + WAV` | `2.4921` | `5.80%` | `cleanup 0.227 s`, `dac_load 1.911 s`, `dac_vocode 0.351 s`, `wav 0.002 s` |
| **Total `generate()` E2E** | **`42.9301`** | **`100.0%`** | Peak RSS `2,564 MiB`; `MemAvailable` min `6,768 MiB`; `Cached` end `5,466 MiB`; `SwapUsed` `+113 MiB` |

### 2.2 Decode Frame Anatomy (`29`-Frame Unperturbed Mean + Frames `1, 14, 28` CUDA Event Traces)

> [!NOTE]
> Inside Backbone, H2D DMA (`copy_stream`), `os.preadv` workers, and GPU compute (`default_stream`) partially overlap; do **not** sum overlapping columns.

- **Per-Frame Serialized Wall (`811.24 ms/f` mean, `med 780.09`, `665.2–1225.4 ms`):**
  1. **`backbone_wall_ms = 725.71 ms/f` (`89.46%`):**
     - `expert_io_wait_ms` (CPU blocked in `fut0.result()` + `fut_n.result()`): **`498.83 ms/f` (`68.7%` of Backbone, `61.5%` of frame; range `320.4–911.6 ms`)**.
     - `top_idx_sync_ms` (`top_idx[0].tolist()`, absorbs prior-layer GPU tail): **`43.98 ms/f`** (`20.0–83.3 ms`).
     - `expert_enqueue_ms`: **`97.63 ms/f`** (overlaps I/O/H2D after first miss).
     - `nvme_read_mib`: **`437.26 MiB/f`** (`568.14 ms/f` SSD busy = `12,680.6 MiB` AR total; `29.3 / 259.9` misses/f = `11.3%` OS cache hits `< 0.5 ms`; `preadv` mean `4.17 ms`, `p95 8.09 ms`; worker queue wait mean `5.06 ms`, `p95 16.72 ms`; `pinned_slot_sync_waits = 0`).
  2. **`ad_internal_ms` (AudioDecoder CPU Tower, serialized after L39):** **`84.99 ms/f` mean** (`med 91.27`, range `67.82–102.22 ms`; `end_cuda_sync_ms = 0.06 ms/f`; `pending_prefetch_pre_ad = 0` on `29/29` frames).
- **Hardware Activity & Idle Gaps Across Representative Frames (`Frame 1`, `Frame 14`, `Frame 28`):**
  - `default_stream` GPU active: **`134.9 ms` (`f1`), `126.0 ms` (`f14`), `124.1 ms` (`f28`)** (`~31 ms` dense attn+router + `7–24 ms` hits + `71–90 ms` miss comp) → **GPU sits idle `80.9%–87.9%` during Backbone (`82.7%–89.0%` across full frame)**!
  - `copy_stream` H2D DMA (`236–297` misses × `3 MiB`): **`248.7–317.0 ms/f`** (`1.05–1.10 ms` per transfer ≈ `2.86–2.99 GB/s`, PCIe Gen3 x4 active).
  - System-wide E2E `nvidia-smi` (`219` samples): mean GPU util `35.5%` (`max 74%`), `mem_util 7.8%`, `gfx_clk 1,824 MHz`, `temp 47.3 °C` (`max 53 °C`), `power 23.5 W` (`max 31.9 W`).
  - System-wide CPU during AR (`ar_avg_active_cores = 1.046 / 4`): `13.4% user`, `5.2% sys`, `13.2% iowait`, **`68.0% idle`**.

---

## 3. Phase 3 & Phase 4 — Causal Contention Verification

Using [exp14_controlled_diagnostics.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment14/exp14_controlled_diagnostics.py) (`12`-frame `StandaloneAudioDecoderRef` trials + off-core `12 ms` sampler + disjoint `80`-expert NVMe `preadv` sweep), each contention hypothesis was directly tested:

| Controlled Condition (`12` frames each) | AD Mean (`ms`) | AD Med / Min–Max (`ms`) | Fast `<75` / Slow `>=80` | Mid-Frame CPU Clock (`MHz`) | Measured Causal Effect |
| --- | ---: | --- | --- | ---: | --- |
| **`A_isolated_burst`** *(baseline)* | **`65.25`** | `64.59` (`63.17–69.76`) | `12 / 0` | `4,268.2` | Reference ceiling (`T ≈ 81.6 °C`) |
| **`B_isolated_700ms_gap`** *(sleep mimics BB)* | **`74.52`** | `72.00` (`67.45–91.77`) | `8 / 2` | **`3,614.1`** *(starts `585–1,977`)* | **`+9.27 ms/f` (`+14.2%`)** from `powersave` ramp-up lag |
| **`C_with_concurrent_gpu_gemm`** *(RTX 3050 active)* | **`69.59`** | `69.31` (`68.24–72.05`) | `12 / 0` | `4,243.1` (`87 °C`) | **`+4.34 ms/f` (`+6.7%`)** minor package thermal/power delta |
| **`D1_with_concurrent_h2d_dma`** *(`3.51 GB/s` H2D)* | **`75.91`** | `73.75` (`71.52–93.79`) | `8 / 2` | `4,276.8` | **`+10.66 ms/f` (`+16.3%`)** real DRAM-bus contention |
| **`D2_with_concurrent_ram_read`** *(SMT core 6)* | **`78.79`** | `78.98` (`76.44–81.72`) | `0 / 2` | `4,145.4` | **`+13.54 ms/f` (`+20.8%`)** host RAM bandwidth contention |

### Hypothesis-by-Hypothesis Verdict

1. **`AD` vs `preadv` workers (`CPU/DRAM`): REFUTED.** `pending_prefetch_pre_ad == 0` across all `29/29` frames; workers have already joined before AudioDecoder begins.
2. **PCIe H2D vs `AD` (`DRAM`):** Avoided by design today (`H2D` finishes before `AD`). Diagnostic `D1` proves overlapping heavy H2D (`3.51 GB/s`) with `AD` would penalize `AD` by **`+10.66 ms/f`**, and strict dependency `AD(t) → Backbone(t+1)` prevents overlapping `AD(t)` with `Backbone(t+1)`.
3. **GPU activity throttling CPU clocks / `AD` latency:** Minor direct effect (`+4.34 ms/f` in `C`). Instead, the **`+9.27 ms/f` (`65.3 → 74.5 ms`, spikes to `92 ms`) bimodal jump matches `B_isolated_700ms_gap`**, caused by **`~500 ms` NVMe sleep gaps letting Intel `powersave`/HWP drop CPU frequencies to `585–1,980 MHz`** (`corr(ad, freq_pre_ad) = +0.478` in E2E because `freq` sampled post-frame always returned to `4.2 GHz`, masking the mid-frame ramp-up penalty!).
4. **NVMe serialization & Head-of-Line (`HoL`) wait stalls: CONFIRMED PRIMARY BOTTLENECK.**
   - `corr(backbone_wall_ms, expert_io_wait_ms) = 0.9938`; `corr(backbone_wall_ms, nvme_read_mib) = 0.9699`.
   - **In-Order Future Blocking:** In `frame_1 / frame_14 / frame_28`, **`17`, `17`, and `35` out of `40` layers** stalled with `fut0 > 2 ms` (`fut0_sum = 112.6–238.8 ms/f`) while a later `fut_n` in the *same layer* was already complete (`< 0.05 ms`), blocking `copy_stream` even though `self.exp_slots_buf[k_pos]` already supports out-of-order execution!
   - **Worker Concurrency (`io_workers=2` vs `4`) Re-Examined:** Across `3` disjoint cold `80`-expert (`240.06 MiB`) slices:
     - `workers=1`: `326.40 ms` (`0.771 GB/s` cold) | `32.19 ms` (`7.82 GB/s` warm)
     - `workers=2` *(accepted)*: `252.94 ms` (`0.995 GB/s` cold) | `23.36 ms` (`10.78 GB/s` warm)
     - **`workers=4`**: **`213.53 ms` (`1.179 GB/s` cold, `-15.6%` time vs `w=2`)** | `22.64 ms` (`11.12 GB/s` warm).
     *(Note: In Exp 2 `2B-w4` ran colder at `168.4 MiB/f` NVMe before `2B-w2` warmed cache to `112.4 MiB/f`, yet `2B-w4` still prefilled faster `15.36 s` vs `15.64 s`.)*

---

## 4. Phase 5 — Opportunity Assessment & Priority Ranking

| Bottleneck | Measured Cost (`E2E`) | Share of `42.9 s` | Avoidable Fraction & Mechanism | Plausible Max E2E Saving | Parity / Risk |
| --- | ---: | ---: | --- | ---: | --- |
| **1. Physical NVMe Expert Read Volume (`24.1 GiB` SSD @ `~1.0–1.2 GB/s`)** | `~27.1 s` (`12.7 s` PF + `14.5 s` AR `io_wait`) | **`~63%`** | Mostly **hardware-bound** (`30 GiB` pool > `5.5–8.6 GiB` `Cached` + `480 MiB` VRAM); Step 4C `DONTNEED` hurt. | **Bounded by hardware** | Needs more RAM/VRAM or lossy model change |
| **2. `io_workers=2` NVMe QD Limit (`0.995 -> 1.179 GB/s` in cold sweep)** | Subset of `#1` (`~27 s` SSD busy) | Subset of `63%` | Re-test `io_workers=4` counterbalanced under `Exp 6` + `Exp 9` (threads idle during `AD`). | **`~1.0–2.5 s`** *(if `-10–15%` holds at full E2E)* | `100%` BF16/FP8 exact; low complexity; risk: SSD/thread overhead if neutral |
| **3. In-Order `fut0 / fut_n` HoL Stall (`17–35/40` layers)** | `113–239 ms/f` `fut0` (`3.3–6.9 s` over 29f) | Subset of `34%` | Dispatch ready futures via `as_completed()` into `exp_slots_buf[k_pos]` (preserves `k_pos=0..7` sum). | **`~0.4–1.2 s`** (`~15–40 ms/f`; capped by per-layer straggler) | `100%` bit-exact (`exp_slots_buf` invariant); low complexity |
| **4. `powersave` Clock Drop Across I/O Sleep Gaps** | `+9.27 ms/f` AD (`+0.27 s` E2E) | `< 1%` | Requires changing CPU governor/EPP (explicitly out of scope / low payoff). | **`~0.3 s`** | Low priority (`< 1%` E2E) |
| **5. `top_idx[0].tolist()` Barrier (`44.0 ms/f`)** | `~1.28 s` over 29f | `~3%` | Unavoidable under exact CPU cache + `os.preadv` routing (Exp 6 Cand D stopped). | **`0 s`** | Cannot remove without changing routing/residency |
| **6. Prefill Tower Lazy Load + `AD` H2D Overlap** | `~1.8 s` init load + `2.46 s` AD loop | `~10%` | Preload `ram_dense`? (Steals page cache earlier → hurts Prefill `Cached`). Overlap `AD(t)` with `BB(t+1)` impossible (`cur_frame` dependency). | **`~0 s`** | Net neutral or negative |

---

## 5. Conclusion & Recommendation

- **Verdict: LIMITED.**
- The accepted `CandidateCEngine` + `Exp 4B` + `Exp 9` + `Exp 11 Cand A` configuration is **already close to the practical ceiling of the `16 GiB RAM / 4 GiB RTX 3050 / NVMe SSD` host** (`3.40×` faster than Config B `144.31 s`). Nearly two-thirds of the `~42.4–42.9 s` E2E runtime is governed by mandatory physical NVMe reads (`24.07 GiB` across Prefill + Decode) and hard sequential dependencies (`top_idx` + `40`-layer routing + `AD(t) → Backbone(t+1)`), leaving zero multi-second free lunch on CPU/RAM/GPU/PCIe scheduling.
- **If** one tiny, zero-risk exactness-preserving follow-up is ever desired (`exp_slots_buf[k_pos]` already supports out-of-order future handling + counterbalanced `io_workers=2` vs `4` under identical cache state), the combined plausible upper bound is **`~1.5–3.7 s` (`~3.5%–8.5%` E2E, bringing `42.4 s` toward `~39–41 s`)**, which may sit near run-to-run NVMe page-cache noise (`±1.3 s`). No changes are justified to CPU AudioDecoder, RAM layout, governor, or CUDA stream synchronization.

*Read-only Experiment 14 completed cleanly. Zero production code, accepted engines, baseline snapshots, or model files were modified.*
