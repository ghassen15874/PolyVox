# Experiment 17 — AR CPU/GPU Synchronization Investigation Report

**Date:** 2026-12-08  
**Classification:** Strictly Read-Only Profiling & Analysis (zero production changes; no optimization prototype implemented)  
**Target Engine (untouched):** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`)  
**Deliverables:** [exp17_sync_profile.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment17/exp17_sync_profile.py), [experiment17_sync_profile.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment17/experiment17_sync_profile.json), [experiment17_source_map.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment17/experiment17_source_map.md), [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment17/SHA256SUMS)

---

## Executive Summary & Verdict: **NO-GO** *(for a Standalone Pure-Sync AR Prototype)*

- **Observed uninstrumented `top_idx_sync_s`:** **`2.5596 s`** across `29` AR frames (`88.26 ms/frame`; `17.2421 s` total AR, `32.4205 s` E2E). Instrumented audit matched closely at **`2.5055 s`** (`86.40 ms/frame`; `17.2117 s` total AR, `31.8867 s` E2E), with identical `319/319` tokens, WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `step_counter=12,011`, `1,742` cache hits / `7,538` misses, and `3,532.0 MiB` peak VRAM reserved.
- **Root finding — `2.51 s` is GPU compute backlog, NOT D2H copy waste:** Non-blocking CUDA Event decomposition across all `1,160` (`29 x 40`) AR layers proves that when CPU blocks in `top_idx[0].tolist()` (`median = 1.7808 ms/layer`, `mean = 2.1599 ms/layer`, `p95 = 5.0780 ms/layer`), **`default_stream` is actively executing `3,082.76 ms` (`2.6575 ms/layer` mean, `p95 = 7.0739 ms`) of required upstream GPU kernels**:
  - **Layer `lid-1` residual tail (`prev_tail_gpu_ms`):** **`2,179.20 ms`** (`1.9268 ms/layer` mean, `median = 1.1459 ms`, `p95 = 6.4056 ms`) — H2D DMA + FP8 blockwise dequantization + SwiGLU + canonical `exp_slots_buf` adds + `maybe_admit` D2D copy on Layer `lid-1`'s last arriving miss(es).
  - **Layer `lid` attention & router (`cur_attn_router_gpu_ms`):** **`813.81 ms`** (`0.7016 ms/layer` mean, `median = 0.7301 ms`) — `input_layernorm` + GatedDeltaNet/Self-Attention + `post_norm` + `gate` + `softmax` + `topk`.
  - **Layer `lid` Shared Expert (`cur_se_out_gpu_ms`):** **`89.75 ms`** (`0.0774 ms/layer` mean, `median = 0.0727 ms`) — the **only** GPU kernel block queued ahead of `.tolist()` that does not depend on `top_idx`.
- **All remaining AR sync/transfer points combined total `< 0.07 s` over `29` frames:** `decode_d2h_hidden_cpu` (`56.73 ms` waiting for Layer 39 tail + `lm_head_cand` before CPU AudioDecoder), `decode_h2d_res` (`3.51 ms`), `tok_item` (`2.37 ms`), `end_of_frame_sync` (`1.75 ms`), `cur_frame_cpu` (`1.02 ms`), `decode_d2h_cb0` (`0.70 ms`), `decode_d2h_main` (`0.36 ms`), and `pos_int` sync (`0` calls).
- **Verdict (`NO-GO`):** Pure synchronization refactoring (without accelerating FP8 dequantization or shrinking NVMe miss I/O) yields a realistic critical-path ceiling of at most **`~0.10–0.15 s` (`< 0.5%` of `31.71 s` E2E)** — well below a material promotion threshold (`>= 0.50 s`). Further AR speedup requires targeting cold NVMe miss latency (`5.18–5.24 s` `expert_io_wait_s`) or FP8 blockwise dequantization (`~2.18 s` `prev_tail_gpu_ms` contributor), rather than D2H transfer mechanics.

---

## 1. Measurement Methodology & Verification

Executed [exp17_sync_profile.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment17/exp17_sync_profile.py) in two separate isolated subprocesses on clean AC host (`MemAvailable = 12,110.6–12,128.8 MiB`, `Cached = 8,728.8–8,789.8 MiB`, GPU idle `0% / 8 MiB`, `Prompt = "Hello world!"`, `seed = 42`, `io_workers = 4`, `cache_cap = 160`, `pinned_pool_size = 24`):

1. **Uninstrumented Pass (`PromotedDrama3Engine` untouched):** Captured exact E2E wall times and native internal counters (`top_idx_sync_s`, `expert_io_wait_s`, `expert_compute_enqueue_s`) without adding CUDA event hooks.
2. **Instrumented Pass (`Exp17SyncAuditEngine` read-only subclass):** Recorded zero mid-layer device syncs; inserted only `torch.cuda.Event(enable_timing=True)` timestamps (`ev_final_wake(l-1)`, `ev_entry`, `ev_topk_done`, `ev_se_done`, `ev_misses_done`, `ev_exit`) on `default_stream` and evaluated `elapsed_time()` strictly after the existing frame-end `torch.cuda.synchronize()` at `L722`.

### Instrumented vs. Uninstrumented Comparison (`319/319` Tokens, Byte-Identical WAV)

| Metric | Uninstrumented `PromotedDrama3Engine` | Instrumented `Exp17SyncAuditEngine` | Ref Baseline (`Gate 4` Median) | Parity / Cache Match |
| :--- | :---: | :---: | :---: | :--- |
| `init_s` | `1.2907 s` | `1.0853 s` | `1.1534 s` | — |
| `prefill_total_s` | `13.3126 s` (`bb 10.7831`) | `12.8129 s` (`bb 10.1950`) | `12.7655 s` (`bb 10.1733`) | `pf` untouched |
| **`ar_s` (`29` frames)** | **`17.2421 s`** | **`17.2117 s`** | `17.1143 s` | **`-0.030 s` overhead** |
| **`top_idx_sync_s`** | **`2.5596 s`** | **`2.5055 s`** | — | Comparable |
| **`expert_io_wait_s`** | **`5.1828 s`** | **`5.2368 s`** | — | Comparable |
| `expert_compute_enqueue_s` | `3.2841 s` | `3.2519 s` | — | Comparable |
| `dac_total_s` | `1.3100 s` | `1.4112 s` | `1.3411 s` | Exact WAV SHA256 |
| **`total_generate_e2e_s`** | **`32.4205 s`** | **`31.8867 s`** | **`31.7114 s`** | `319/319` tokens, EOS `248046` |
| Peak VRAM Alloc / Res | `3,493.24 / 3,532.0 MiB` | `3,493.24 / 3,532.0 MiB` | `3,493.24 / 3,532.0 MiB` | Guard `<= 3,788.8 MiB` OK |
| AR Cache (`hits / misses / evicts`) | `1,742 / 7,538 / 1,578` | `1,742 / 7,538 / 1,578` | `1,742 / 7,538 / 1,578` | **Identical** (`step=12,011`) |

---

## 2. Synchronized Latency Breakdown & Critical-Path Analysis

### 2.1 Per-Layer (`n = 1,160`) & Per-Frame (`n = 29`) Distributions

| Scope / Metric | Sum (`29` Frames) | Median | Mean | Std | p95 | Max | Critical-Path Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`top_idx_tolist_wall_ms` (layer)** | **`2,505.51 ms`** | **`1.7808`** | **`2.1599`** | `1.5724` | `5.0780` | `5.9619` | CPU stall waiting for `default_stream` drain + `64 B` D2H. |
| ↳ `linear_attention` (`n=870`) | `1,886.59 ms` | `1.7708` | `2.1685` | `1.5970` | `5.1417` | `5.9619` | Virtually identical to full attention. |
| ↳ `full_attention` (`n=290`) | `618.92 ms` | `1.7861` | `2.1342` | `1.4956` | `4.8979` | `5.9272` | Attention type is not driving variance. |
| **`prev_tail_gpu_ms`** (`lid > 0`, `n=1,131`) | **`2,179.20 ms`** | **`1.1459`** | **`1.9268`** | `1.7335` | **`6.4056`** | `8.8812` | Layer `l-1` last H2D wait + dequant + SwiGLU + add + admit + residual. **Drives `p95=5.08 ms` tail in `.tolist()`!** |
| **`cur_attn_router_gpu_ms`** (`n=1,160`) | **`813.81 ms`** | **`0.7301`** | **`0.7016`** | `0.1591` | `0.7905` | `2.0306` | Layer `l` norm + DeltaNet/Attention + router `topk` (required GPU work ahead of `eids`). |
| **`cur_se_out_gpu_ms`** (`n=1,160`) | **`89.75 ms`** | **`0.0727`** | **`0.0774`** | `0.0238` | `0.1147` | `0.4352` | Shared expert `4` GEMMs queued prematurely before `.tolist()`. |
| `gpu_window_prev_tail_to_se_done_ms` | `3,082.76 ms` | `1.9000` | `2.6575` | `1.7229` | `7.0739` | `9.6870` | Total GPU queue (`ev_final_wake(l-1) -> ev_se_done(l)`) drained before `eids` returns. |
| `cpu_entry_to_tolist_ms` | `1,673.31 ms` | `1.2805` | `1.4425` | `0.3716` | `2.2508` | `2.9315` | Python/PyTorch op enqueueing overhead from layer entry to `L318` (overlaps GPU backlog). |
| `cpu_tolist_to_miss_submit_done_ms` | `144.27 ms` | `0.1054` | `0.1244` | `0.0626` | `0.2504` | `0.8961` | Cache lookups + acquiring pinned slots + `executor.submit` (`QD <= 8`). |
| **`expert_io_wait_ms`** (`FIRST_COMPLETED`) | **`5,236.83 ms`** | **`3.3507`** | **`4.5145`** | `4.6081` | `14.1092` | `25.0973` | **Primary critical-path wait (`30.4%` of AR)** while GPU sits idle after cached experts. |
| `cached_enqueue_ms` / `miss_enqueue_ms` | `820.08 / 2,431.79` | `0.574 / 1.933` | `0.707 / 2.096` | `—` | `2.109 / 3.765` | `3.715 / 5.170` | Enqueuing H2D + dequant + SwiGLU + admit onto GPU. |
| `layer_wall_ms` / `full_gpu_layer_ms` | `14,256.75 / 14,403.68` | `11.888 / 11.742` | `12.290 / 12.417` | `—` | `20.928 / 21.038` | `30.814 / 31.744` | Sum across `1,160` layers = `14.26 s` (`82.8%` of AR). |

### 2.2 Frame-Level & `decode_frame()` Sync Costs (`29` Frames)

- **`frame_wall_ms` (AR step):** `sum = 17,195.71 ms`, `median = 584.98 ms`, `mean = 592.96 ms`, `p95 = 703.74 ms`, `max = 723.25 ms` (Frame `0`).
- **`top_idx_tolist_sum_ms` / frame:** `median = 85.90 ms`, `mean = 86.40 ms`, `min = 58.62 ms`, `max = 116.25 ms` (`frame 2`).
- **`decode_ad_tower_cpu_ms` (`13` CPU layers):** `sum = 2,742.96 ms`, `median = 104.63 ms`, `mean = 94.59 ms` (`16.0%` of AR).
- **Non-backbone sync + host transfer ops combined (`66.4 ms` total across `29` frames = `0.39%` of AR):**
  - `decode_d2h_hidden_cpu_ms` (`L629`): `56.726 ms` (`median = 1.34 ms`, `mean = 1.96 ms`, `p95 = 4.92 ms`) — waits for Layer 39 tail + RMSNorm + `lm_head_cand` + RAS sampling (`decode_head_gpu_ms = 10.226 ms` total, `0.343 ms` median).
  - `decode_h2d_res_ms` (`L664`): `3.508 ms` (`0.108 ms` median).
  - `tok_item_ms` (`L711`): `2.365 ms` (`0.064 ms` median).
  - `end_of_frame_sync_ms` (`L722`): `1.752 ms` (`0.050 ms` median).
  - `cur_frame_cpu_ms` (`L715`): `1.016 ms` (`0.028 ms` median).
  - `decode_d2h_cb0_cpu_ms` + `main_cpu_ms` (`L631-632`): `0.703 + 0.361 = 1.064 ms`.
  - `decode_shared_input_cpu_ms` (`L634`, `_shared_input`): `5.281 ms` (`0.164 ms` median, includes CPU `embedding_bag`).

### 2.3 Critical-Path Proof: Why GPU Is Active During `.tolist()`, While NVMe Waits Only Behind `cur_se_out` + Tails

1. **GPU Idle Time Attribution:** While CPU sits inside `top_idx[0].tolist()` (`2.51 s`), GPU `default_stream` is **not idle**; it retires `3.08 s` of queued kernels (`prev_tail_gpu_ms = 2.18 s` + `cur_attn_router = 0.81 s` + `cur_se_out = 0.09 s`) — overlapping `cpu_entry_to_tolist` (`1.67 s`) + `.tolist()` (`2.51 s`). GPU only sits idle **after** `.tolist()` + `cached_items` during `expert_io_wait_ms` (`5.24 s`).
2. **True Unbreakable Data Chain:** `x_l` depends on Layer `l-1`'s residual sum (`prev_tail_gpu_ms = 2.18 s`), and `top_idx_l` depends on `x_l + attn_l + router_l` (`0.81 s`). Without speculative guessing, **no transfer mechanism can obtain `eids` faster than `prev_tail + cur_attn_router` (`~2.99 s` total GPU compute + `~0.1–0.2 s` D2H/wake margin)**.
3. **Why `prev_tail_gpu_ms` reaches `6.41 ms` at `p95`:** When Wave-2 NVMe reads in Layer `l-1` complete together at the end of a batch, 2–4 serialized `1.5 ms` H2D DMAs + `dequantize_fp8_blockwise` kernels + `maybe_admit` D2D copies queue behind Layer `l-1`'s final `FIRST_COMPLETED` wake, directly inflating Layer `l`'s `.tolist()` wait (`r` correlation between heavy `prev_tail` and `p95=5.08 ms` `.tolist()`).

---

## 3. Conceptual Evaluation of Candidate Alternatives & Constraints

All alternatives evaluated strictly against exact routing (`top_idx`), Adaptive LFU (`step_counter`, `freq`, `last_used`, eviction), numerical summation (`exp_slots_buf`), `prefetch_k=0`, `cap=160`, and `3,788.8 MiB` VRAM guard:

| Rank | Optimization Hypothesis | Expected Critical-Path Benefit | Numerical & Cache Risks | Memory / VRAM Impact | Safe Verification Method | Verdict |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Defer independent ops (`se_out`, `top_w` norm/cast, `exp_acc = zeros_like`) after miss submission (`L303-311` -> after `L339`)** | **`~0.10–0.15 s` E2E ceiling** (`cur_se_out_gpu_ms = 89.75 ms` + small CPU dispatch gap pulled earlier so `io_workers=4` start ~`0.08–0.13 ms/L` sooner while `se_out` runs hidden during NVMe `io_wait`). | **Zero:** `top_idx` values, `lookup()`, `maybe_admit()`, SwiGLU, and `exp_acc + se_out` (`L605`) remain bit-identical. | `0 B` extra RAM/VRAM (`se_out` lifetime still spans single layer). | Parity check + cache snapshot diff + interleaved uninstrumented 3-run E2E benchmark. | **NO-GO** (Gain `~0.10–0.15 s` `< 0.50 s` threshold; inside run noise) |
| **2** | **Non-blocking D2H into reusable 64 B pinned buffer + `cuda.Event.synchronize()` replacing `top_idx[0].tolist()`** | **`~0.02–0.05 s` E2E ceiling** (only eliminates `.tolist()` Python list allocation/boxing; still must wait for `prev_tail + attn_router = 2.99 s`). | **Low:** Must synchronize `d2h_done.synchronize()` before CPU `lookup()` to avoid reading stale `top_idx_pin`. | `< 1 KiB` pinned host memory (`0` VRAM). | Same parity + event safety test + interleaved benchmark. | **NO-GO** (`< 0.05 s` ceiling) |
| **3** | **Eliminate redundant CPU->GPU->CPU `cur_frame` bounce (`L664`, `L711`, `L715`, `L375`, `L388`, `L722`)** | **`< 0.01 s` E2E ceiling** (`tok_item + cur_frame_cpu + end_frame_sync + d2h_cb0 + main + h2d_res` = `~9.7 ms` total across 29 frames). | **Low:** Keep dual CPU `[1, 11]` copy alongside GPU `[1, 11]` tensor. | `< 1 KiB` host RAM. | Parity + EOS check. | **NO-GO** (`< 0.01 s` ceiling) |
| **4** | **Batch/defer `top_idx` sync across layers or keep routing strictly GPU-resident without host readback** | **Not valid (`0` safe gain)** — NVMe `os.preadv` (`io_workers=4`, `3.0 MiB` experts) & Python `Adaptive LFU` (`cap=160` in VRAM, CPU `lfu_map`) strictly require exact `eids` on CPU *every* layer. Skipping host sync would require guessing experts (`prefetch_k > 0`) or over-reading NVMe. | **High (disallowed):** Breaks `prefetch_k=0`, alters Adaptive LFU `step_counter`/`evictions`, inflates NVMe bandwidth (`> 5 s` `io_wait` risk). | Would blow `3,532 MiB` VRAM or `16 GiB` host RAM page cache. | Infeasible under Experiment 17 constraints. | **REJECTED / UNSAFE** |

---

## 4. Risks, Constraints & Recommendation

- **Risks if chasing pure AR sync:** Attempting to overlap Layer `l-1` misses with Layer `l` attention without resolving data dependencies corrupts hidden state `x_l`; shifting `top_idx` out of synchronous per-layer execution compromises Adaptive LFU determinism and NVMe read volume; while micro-refactors (`se_out` deferral, pinned D2H, removing `cur_frame` bounce) total **`~0.12–0.20 s` E2E maximum** — indistinguishable from run-to-run variance (`0.03–0.50 s`).
- **Real upstream levers confirmed by data:** Notice that **`prev_tail_gpu_ms` (`2.18 s`)** — which creates almost `71%` of the `.tolist()` wait — is driven primarily by **Layer `l-1`'s final `1.5 ms` H2D DMA + eager `dequantize_fp8_blockwise` (`85.43 ms/frame` from Exp 16 Phase 1)**, and **`expert_io_wait_ms` (`5.18–5.24 s`)** remains `30%` of AR. Future optimization experiments (pending user approval) would generate far larger E2E returns by targeting **FP8 dequantization kernel fusion (Triton FP8->BF16 / fused GEMV, shrinking `prev_tail_gpu_ms`)** rather than micro-tuning D2H synchronization.
- **Experiment 17 Prototype Recommendation:** **`NO-GO` on starting an Experiment 17 AR synchronization optimization prototype.** Stopping after this read-only investigation as instructed.
