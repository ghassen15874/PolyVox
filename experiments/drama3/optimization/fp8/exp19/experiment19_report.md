# Experiment 19 — Prefill Non-Blocking Indexing Investigation & Evaluation Report

**Date:** 2026-12-08  
**Final Verdict:** **`NO-GO — retain S4_A unchanged`**  
**Production Integrity (`S4_A`):** Untouched [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`), [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (`da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`).

---

## 1. Executive Summary

- **Objective:** Validate Experiment 18's **modeled** estimate (`-1.8984 s` Prefill gain) by implementing an isolated prototype (`Exp19PrefillNonblockingEngine`) that removes the `2,731` implicit `cudaStreamSynchronize` D2H stalls caused by `torch.where(expert_mask[eid])` inside `PromotedDrama3Engine`'s Prefill miss loop (`src/drama3_optimized_engine.py#L558`).
- **Correctness & Safety (Gates A–C):** **ALL PASSED (`0.0` bitwise divergence).** All `2,731` real Prefill expert `(k_pos_t, tok_idx)` pairs across `40` layers, all `79` Layer-0 SwiGLU/`index_add_` tensors, all `40` Prefill layer hidden states, Prefill & AR Adaptive LFU caches (`step_counter=12,011`, `hits=1,742`, `misses=7,538`), `319/319` tokens (`EOS=248046`), WAV SHA256 (`4b53910add...`), delayed H2D/OOO worker stress, and 3 fault-injection scenarios (`24/24` pinned slots restored, `0` post-release writes) passed strictly.
- **Measured Performance (`3` Clean Balanced Interleaved Pairs):**
  - Clean `S4_A` vs. `Exp19` Prefill median: **`12.2082 s -> 12.0096 s` (`+0.1986 s` / `1.63%`)**; mean: **`12.2000 s -> 11.9882 s` (`+0.2118 s`)**.
  - Clean `S4_A` vs. `Exp19` E2E median: **`30.6421 s -> 30.5776 s` (`+0.0645 s`)** *(mean `+1.9694 s` was skewed by a `pswpout=135,623` AR swap event on `pair2_s4a`)*.
  - Instrumented audit `prefill_bb_s`: **`9.5422 s -> 9.3247 s` (`+0.2175 s`)**.
- **Why the Modeled `1.90 s` Gain Did Not Materialize (`NO-GO`):** While `Exp19` slashed Prefill indexing synchronization by **`-3.3575 s`** (`3.3877 s` across `2,732` `torch.where()` calls -> `0.0302 s` across `40` `top_idx.tolist()` calls), **`prefill_io_wait_s` simultaneously jumped by `+2.8082 s` (`0.9007 s -> 3.7089 s`)**. In `S4_A`, `io_workers=4` (`20.6 s` cumulative NVMe read time for `8.59 GB`, `~5.15 s` hardware floor) executed *behind* the `torch.where()` + serialized H2D stall. Removing `torch.where()` unblocked H2D/compute dispatch, causing CPU to arrive at `wait(FIRST_COMPLETED)` earlier and wait directly on NVMe storage. Because measured Prefill improvement (`+0.1986 s` median, `+0.2175 s` audit `prefill_bb`) is well below the `>= 0.50 s` threshold, the verdict is **`NO-GO — retain S4_A unchanged`**.

---

## 2. Step 2 Inspection & Baseline Verification

1. **Exact Callers & Dependencies Verified:**
   - Only `PromotedDrama3Engine.generate()` (`L691`: `h_all = self.forward_backbone(prompt_rows, pos_all, state)`) invokes `_run_backbone_layer` with `seq_len > 1` (`seq_len = 24` for `"Hello world!"`).
   - At [src/drama3_optimized_engine.py#L413-L414](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L413-L414), `expert_mask = F.one_hot(top_idx, 256).permute(2, 1, 0)` (GPU) and `(sum > 0).nonzero().squeeze(-1).tolist()` (1 GPU->CPU sync) prepare `hit_experts`.
   - At `L514` (`cached_p`) and **`L558` (`miss_p`, immediately after `L557 default_stream.wait_event(self.slot_copy_done[idx])`)**, `torch.where(expert_mask[eid])` computes dynamic-shape GPU `(k_pos_t, tok_idx)` tensors, triggering **`cudaStreamSynchronize(default_stream)`** per expert (`2,732` calls total across `40` layers) and blocking CPU from submitting `idx+1`'s H2D DMA on `copy_stream` until `idx`'s H2D + compute finish.
2. **Initial `S4_A` Step 2 Baseline (`_step2_baseline.py`):**
   - Clean uninstrumented `S4_A`: `prefill_total_s = 13.7424 s`, `ar_s = 17.6490 s`, `e2e_s = 33.8173 s` (warm follow-up subtimed: `prefill_bb_s = 10.2374 s`, `prefill_tower_s = 2.5939 s`, **`prefill_where_s = 3.3858 s` across `2,732` calls**, `prefill_total_s = 12.8315 s`, `e2e_s = 31.9981 s`), exact `319/319` tokens, WAV SHA256 `4b53910add...`, peak VRAM `3,493.24 / 3,532.00 MiB`.

---

## 3. Prototype Architecture ([exp19_prefill_nonblocking_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/exp19_prefill_nonblocking_engine.py))

- **`seq_len == 1` (AR Decode):** Unconditionally delegates to `super()._run_backbone_layer(lid, x, positions, state)` (zero AR code or schedule changes).
- **`seq_len > 1` (Prefill MoE Indexing):** `_prepare_prefill_expert_indices(top_idx)` replaces `F.one_hot`, `.nonzero()`, and all `torch.where()` calls with:
  1. **Single `top_idx.tolist()` sync per layer** (`40` syncs total instead of `2,771`), reading `[seq_len, 8]` `int64` (`1,536 B`).
  2. **Exact `(k_pos` outer, `tok` inner) CPU grouping:** Matches `F.one_hot(top_idx).permute(2, 1, 0)[eid]` row-major `[K, S]` layout identically, producing sorted `hit_experts` and exact ordered `(flat_k, flat_t)` arrays.
  3. **Single non-blocking pinned->GPU upload** into reusable `[2, cap]` buffers (`_pf_idx_pin -> _pf_idx_gpu`, guarded by `_pf_idx_ready_event`, zero mid-chunk CPU waits).
- Preserves verbatim: FP8->BF16 + `scale_inv.to(bf16)` `dequantize_fp8_blockwise`, SwiGLU, canonical `idx = 0..m-1` `index_add_` order, Adaptive LFU lookup/admission (`cap=160`), `S4_A` 24-slot lookahead, and pinned/GPU CUDA event lifetimes.

---

## 4. Correctness & Concurrency Gates ([test_exp19_gates.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp19/test_exp19_gates.py))

All checks passed in isolated subprocesses prior to benchmarking:

- **Gate A — Index Parity (`6/6` Synthetic + `40` Real Prefill Layers / `2,731` Experts):**
  - Synthetic cases (`empty`, `seq2_rand`, `seq24_rand`, `seq24_dups`, `all_same`, `seq160_growth` capacity resize): exact `hit_experts` and `torch.equal` `(k_pos_t, tok_idx)` match on all cases.
  - Real Prefill (`"Hello world!"`): `40/40` layers and **`2,731/2,731`** experts matched `S4_A`'s `hit_experts` and `(k_pos_t, tok_idx)` element-for-element and order-for-order.
- **Gate B — Numerical, Cache, & E2E Parity:**
  - Layer-0 SwiGLU & `index_add_` (`79/79` experts): `torch.equal == True` (bitwise).
  - All `40/40` Prefill layer hidden states & final normed `h_all`: `torch.equal == True` (`max_layer_abs_diff = 0.0`).
  - Prefill LFU cache (`step=2,731`, `hits=0`, `misses=2,731`, `admissions=2,731`, `evictions=2,571`) & AR LFU cache (`step=12,011`, `hits=1,742`, `misses=7,538`): **100% identical**.
  - Full E2E: `319/319` tokens (`torch.equal`), `29` frames, natural EOS `248046`, WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
- **Gate C — Concurrency, Lifetime, & Fault Injection:**
  - `test_c1`: Delayed `copy_stream` H2D (`3 ms` GPU sleep on `79` transfers) + `12 ms` OOO worker delays (`40` odd-expert hits) -> **bitwise-identical** Layer-0 output, `24/24` pinned slots restored.
  - `test_c2a/b/c`: Injected `OSError` mid-worker read (`c2a`), `maybe_admit` `RuntimeError` with `8` live pending copy DMA events (`c2b`), and `executor.submit` `RuntimeError` (`c2c`) -> **`24/24` pinned slots restored on every path, `0` post-release worker writes**, and subsequent E2E recovery (`test_c3`) passed exact `319/319` & WAV SHA256 parity.

---

## 5. Performance Results (Clean Uninstrumented vs. Instrumented Audit)

### 5.1 Clean Uninstrumented Interleaved Paired Benchmark (`exp19_benchmark.py`)

Pre-warmed with clean `smoke_exp19` (`pf=12.9656 s, ar=16.8882 s, e2e=31.7034 s`), followed by 3 balanced interleaved pairs (`P1: S4_A->Exp19`, `P2: Exp19->S4_A`, `P3: S4_A->Exp19`):

| Run / Pair | `prefill_total_s` (`S4_A` / `Exp19` / Δ) | `ar_s` (`S4_A` / `Exp19`) | `dac+tail_s` (`S4_A` / `Exp19`) | **`e2e_s`** (`S4_A` / `Exp19` / Δ) | Host Memory / Swap Flag |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pair 1** (`S4_A` -> `Exp19`) | `12.2935` / `12.0096` (**`+0.2839`**) | `16.5863` / `16.8288` | `1.7623` / `2.2598` | `30.6421` / `31.0982` (`-0.4561`) | `Exp19` `pswpout=17,617` (`pgmaj=2,050`) |
| **Pair 2** (`Exp19` -> `S4_A`) | `12.0983` / `12.1334` (**`-0.0351`**) | `21.7423` / `16.6591` | `2.5227` / `1.7851` | `36.3633` / `30.5776` (`+5.7857`) | **`S4_A` AR `pswpout=135,623`** (`pgmaj=3,256`) |
| **Pair 3** (`S4_A` -> `Exp19`) | `12.2082` / `11.8216` (**`+0.3866`**) | `16.4697` / `16.3911` | `1.9046` / `1.7913` | `30.5825` / `30.0040` (`+0.5785`) | Both `pswpout=0` (cleanest swap-free pair) |
| **Median (`3` pairs)** | **`12.2082` -> `12.0096`** (**`+0.1986 s`**) | `16.5863` -> `16.6591` | `1.9046` -> `1.7913` | **`30.6421` -> `30.5776`** (**`+0.0645 s`**) | `VRAM 3,493.24 / 3,532.00 MiB` on all runs |
| **Mean (`3` pairs)** | `12.2000` -> `11.9882` (**`+0.2118 s`**) | `18.2661` -> `16.6263` | `2.0632` -> `1.9454` | `32.5293` -> `30.5599` (`+1.9694 s`*) | *Skewed by Pair 2 `S4_A` AR swap spike |

- **Resource Telemetry (Clean Runs):** Process CPU avg `1.41–1.66` cores, `nvme0n1` reads `14.18–16.03 GiB/run`, `MemAvailable = 12.4–13.1 GiB -> 10.2–11.1 GiB`, peak VRAM invariant (`3,493.24 MiB` alloc / `3,532.00 MiB` reserved; `<100 KiB` added for `_pf_idx_pin/_pf_idx_gpu`).

### 5.2 Separate Instrumented Audit Comparison *(Not Mixed with Clean Results)*

| Metric | `audit_s4a` (Instrumented) | `audit_exp19` (Instrumented) | Delta / Explanation |
| :--- | :---: | :---: | :--- |
| **`prefill_bb_s`** | `9.5422 s` | `9.3247 s` | **`+0.2175 s`** real Prefill backbone gain |
| `prefill_tower_s` | `2.7546 s` | `2.7510 s` | Unchanged CPU AudioDecoder prefill |
| `prefill_total_s` | `12.2973 s` | `12.0763 s` | `+0.2210 s` |
| **`indexing_sync_s` (`torch.where` vs `prep`)** | **`3.3877 s`** (`2,732` syncs) | **`0.0302 s`** (`40` syncs) | **`-3.3575 s`** sync elimination confirmed! |
| **`prefill_io_wait_s` (`FIRST_COMPLETED`)** | **`0.9007 s`** | **`3.7089 s`** | **`+2.8082 s` exposed NVMe wait** |
| `prefill_h2d_dma_sum_s` (`2,731` xf) | `3.3060 s` (`1.211 ms`/xf) | `3.4268 s` (`1.255 ms`/xf) | Same H2D volume |
| `prefill_worker_exec_ms_sum` (`4` workers) | `20,584.88 ms` (`~5.15 s` floor) | `20,628.90 ms` (`~5.16 s` floor) | **Physical `4`-worker NVMe ceiling unchanged!** |
| `gpu_util` (mean / max) | `50.76% / 90.0%` | `43.35% / 87.0%` | Lower mean reflects `audit_exp19` AR swap (`pswpout=52k`, `ar_s=27.34 s`) |

---

## 6. Root Cause Analysis: Modeled (`1.90 s`) vs. Measured (`0.20 s`) & Limitations

1. **Why Experiment 18's Modeled Replay Overpredicted (`1.8984 s` -> `0.20 s` real):**
   - Experiment 18's `replay_prefill_counterfactuals` kept only the post-`torch.where` residual CPU wait (`io_wait_ms`) fixed rather than modeling the concurrent **`20.6 s` cumulative NVMe worker queue across `io_workers=4` (`~5.15 s` wall floor)**.
   - In production `S4_A`, `2,731` `torch.where()` stalls + serialized H2D overlapped the `io_workers=4` `os.preadv()` reads, leaving only `0.90 s` exposed in `expert_io_wait_s`.
   - When `Exp19` eliminated `torch.where()` (`3.3877 s -> 0.0302 s`), GPU/CPU drained ready experts rapidly and hit `wait(FIRST_COMPLETED)` before NVMe workers finished, converting `2.81 s` of saved sync wait directly into `prefill_io_wait_s` (`0.9007 s -> 3.7089 s`) and leaving only `+0.1986 s` clean Prefill median speedup (`+0.2175 s` audit `prefill_bb`).
2. **Limitations & Host Variance:** Three runs (`pair1_exp19`, `pair2_s4a`, `audit_exp19`) experienced Linux page-cache/kswapd swap-outs during `Cached ~9.1–9.8 GiB` + `prefill_tower`, perturbing `AR` latency (`21.74 s`, `27.34 s`). Even restricting to the swap-free clean pair (`Pair 3`, both `pswpout=0`), Prefill improved by only **`+0.3866 s`** (`< 0.50 s`).

---

## 7. Final Recommendation

**Verdict: `NO-GO — retain S4_A unchanged`.**  
Although `Exp19PrefillNonblockingEngine` is functionally exact (`40/40` layers bitwise equal, `319/319` tokens, `24/24` concurrency/lifetime safe), Prefill latency is governed by the `~5.15 s` (`20.6 s / 4` workers) cold NVMe read bound rather than `torch.where()` synchronization, limiting real Prefill speedup to **`~0.20 s` (`< 0.50 s` promotion threshold)**. Do not promote `Exp19` to production.
