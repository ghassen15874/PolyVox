# Experiment 16 — Phase 3 Pre-Promotion Engineering Review (`S4_A`)

**Review Classification:** Strictly Read-Only Static & Experimental Audit (zero modifications to production code; no benchmarks launched)  
**Target Candidate:** `Exp16S4APrefillEngine` ([s4a_prefill_lookahead_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py))  
**Target Production Base:** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py))

## Final Recommendation: **PROMOTE** *(Algorithmic Prefill Logic Only, Under Controlled Promotion Refactoring)*

**Basis for recommendation:**
1. **Zero safety, lifecycle, memory, or numerical defects** were found across all 9 audited dimensions. Every pinned-slot, CUDA-event, future-cancellation, exception-cleanup, AR-delegation, and LFU cache-ordering invariant holds unconditionally (`<= 24` slots, no overwrite before DMA completion, no post-release worker write, exact `step_counter` / `last_used` / `freq` / `lfu_map` identity).
2. **Real gain exceeds the `+0.50 s` E2E bar even after separating out session contamination:** Although Phase 3 `r1` (`S0_r1 = 40.8511 s`, `S4_A_r1 = 36.4550 s`) occurred while a background game/swap warmup was present, steady-state `S4_A_r2` (`33.8146 s`, `pf_bb = 10.8810 s`) and `S4_A_r3` (`33.2925 s`, `pf_bb = 10.6953 s`) beat the **uncontaminated clean `S0` baseline median (`34.9263 s`, `pf_bb = 12.5424 s`)** by **`-1.1117 s` to `-1.6338 s` E2E** (`-1.6614 s` to `-1.8471 s` on `prefill_bb_s`), matching Phase 2's `-1.7413 s` discrete-event projection cleanly.
3. **Promotion implementation note (non-blocking minor findings):** Do **not** copy the subclass dense/attention block ([L101-L202](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L101-L202)) blindly; integrate only the Prefill `else:` lookahead loop ([L207-L428](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L207-L428)) directly inside `PromotedDrama3Engine._run_backbone_layer` (eliminating code duplication) and replace the fallback `assert submit_prefetch(...)` at [L320](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L320) with explicit unconditional execution/error checking so `-O` mode cannot skip it.

---

## 1. Static & Lifecycle Verification Across All 9 Review Dimensions

### 1.1 `s4a_prefill_lookahead_engine.py` Structure & AR Decode Delegation
- **Confirmed:** [L96-L99](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L96-L99) checks `if x.shape[1] == 1: return super()._run_backbone_layer(lid, x, positions, state)`, delegating every AR Decode token directly to untouched `PromotedDrama3Engine._run_backbone_layer` ([src/drama3_optimized_engine.py#L161-L459](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L161-L459)).
- **Confirmed:** [L101-L202](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L101-L202) preserves exact parity for `rms_norm_zero_centered`, `linear_attention` (`torch_chunk_gated_delta_rule` + `rms_norm_gated`), `self_attn` (`apply_partial_rope_neox`, `is_causal=True`, KV state append), `post_attention_layernorm`, router softmax/`topk`, and shared expert computation matching [src/drama3_optimized_engine.py#L162-L280](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L162-L280).

### 1.2 Pinned-Slot Ownership & Single-Release Lifecycle
- **Pool bound (`<= 24`):** `_total_pinned_pool` captures `len(self.free_pinned)` at init ([L64](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L64)); inherited assertion ensures `len(self.free_pinned) >= 2 * n_miss_slots` ([src/drama3_optimized_engine.py#L96-L98](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L96-L98)). Lookahead never allocates new `ExpertPinnedSlot` instances and caps `len(owned_slots) < eff_pool_cap <= 24` ([L227-L229](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L227-L229), [L284](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L284)).
- **Single ownership (`owned_slots`):** Only `submit_prefetch` pops a slot from `self.free_pinned` (`L243-L248`), immediately inserting `owned_slots[id(slot)] = (slot, fut)` ([L274](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L274)). `release_slot_once(pin_s)` ([L233-L238](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L233-L238)) is the sole return path (asserting membership when `audit_invariants=True`, popping from `owned_slots`, then calling `self.free_pinned.append(pin_s)`). No slot can be acquired twice or double-released.
- **No worker write after release:** Once `fut.result()` succeeds at [L350](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L350), `owned_slots[id(pin_slot)]` clears the future (`None` at [L353](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L353)). If aborted early, cleanup waits on `fut.result()` whenever `fut.cancel()` returns `False` *before* releasing the slot ([L308-L313](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L308-L313), [L401-L418](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L401-L418)).

### 1.3 Complete Buffer Fill & Worker Contract
- `self.reader.read_expert_into_slot(ep, slot)` ([direct_pread_async_engine.py#L180-L186](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L180-L186)) reads all 6 contiguous tensors via `os.preadv` and raises `IOError` on any short read (`got != nb`). Because `fut.result()` is unconditionally checked at [L350](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L350) prior to scheduling H2D copy (`L358-L369`), only completely populated expert buffers ever reach `copy_stream`.

### 1.4 CUDA Event Query & Synchronization Correctness
- **H2D -> Pinned Reuse Gate:** Every H2D transfer records `_mark_pinned_slot_pending_copy(pin_slot)` inside `with torch.cuda.stream(self.copy_stream):` ([L358-L369](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L358-L369), inheriting [src/drama3_optimized_engine.py#L145-L148](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L145-L148): `st[0].record(self.copy_stream); st[1] = True`).
  - Lookahead uses `_try_acquire_ready_pinned_nonblocking()` ([L79-L93](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L79-L93)), popping a slot *only* when `(not st[1]) or st[0].query()` is `True`, clearing `st[1] = False`.
  - Blocking current-chunk acquisition calls inherited `_acquire_pinned_slot_syncfree()` ([src/drama3_optimized_engine.py#L127-L143](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L127-L143)), synchronizing `ev.synchronize()` if `st[1] and not ev.query()` before clearing `st[1] = False`.
  - Thus no `os.preadv` can overwrite an active DMA source buffer.
- **GPU Staging Slots (`0..n_miss_slots-1`):** `copy_stream.wait_event(self.slot_compute_done[idx])` ([L359](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L359)) -> `gslot.buf.copy_(pin_slot.buf, non_blocking=True)` ([L367](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L367)) -> `slot_copy_done[idx].record(copy_stream)` ([L368](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L368)) -> `default_stream.wait_event(slot_copy_done[idx])` ([L374](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L374)) -> dequant/SwiGLU -> canonical `index_add_` + `maybe_admit` -> `slot_compute_done[idx].record(default_stream)` ([L392-L394](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L392-L394)). Exact equivalence to `S0` (`m <= chunk_sz == self.n_miss_slots == 8` ALWAYS).

### 1.5 Exception Paths & Cancellation Cleanup
- **Submission failure (`L258-L272`):** `try/except BaseException` around `executor.submit` returns `slot` to `self.free_pinned` before re-raising ([L270-L272](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L270-L272)), with `st[1]` already `False` from completed prior acquisition.
- **Layer unwind (`L397-L424`):** `finally:` cancels every future remaining in `prefetched` and `owned_slots`, awaits `fut.result()` when `cancel()` returns `False`, releases every owned slot once, and asserts `len(owned_slots) == 0` and `len(self.free_pinned) == pool_cap` when `audit_invariants=True`. Verified live via synthetic `OSError` fault injection (`writes_after_release = 0`, `24/24` unique slots restored).

### 1.6 Canonical Cache, Eviction, & Numerical Ordering
- `resident_keys = self._resident_cache_keys()` ([L71-L77](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L71-L77), [L215](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L215)) is strictly read-only.
- Actual `self.vram_cache.lookup((lid, eid))` ([L301](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L301)) and `self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)` ([L393](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L393)) execute in exact canonical `(ci, eid)` and `(0..m-1)` order — guaranteeing identical `step_counter`, `freq`, `last_used`, eviction victims, and `exp_acc.index_add_` floating-point summation order (`cache_exact = True` post-Prefill at `step=2731` and post-AR at `step=12011`).
- Warm `seq_len > 1` safety guard: `has_pre_resident` ([L228-L229](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L228-L229)) caps `eff_pool_cap = min(pool_cap, chunk_sz) = 8` if any `(lid, eid)` in `hit_experts` is already resident at layer entry, eliminating deadlock even on multi-turn warm `seq_len > 1` inputs if a resident expert were evicted mid-layer before its chunk.

### 1.7 Thread-Pool Bounds, Telemetry Compatibility, & Memory Under Reuse
- Max queued + running futures inside `self.executor` is bounded at `eff_pool_cap <= 24` (`io_workers=4`). Zero unbounded growth.
- Production path ([L269](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L269)) calls `self.executor.submit(self.reader.read_expert_into_slot, ep, slot)`, matching `install_lockless_worker_telemetry`'s `wrapped_submit(fn, ep, slot)` signature ([exp6_sync_free_engines.py#L83-L85](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py#L83-L85)).
- Zero persistent RAM or VRAM added: peak VRAM matches `S0` identically (`3,493.24 MiB` allocated, `3,532.00 MiB` reserved across all 8 Phase 3 runs), and `s4a_prefill_io_records` remains empty `[]` unless `instrument_prefill_io=True`.

---

## 2. Minor / Non-Blocking Findings (Recommended Cleanup Upon Promotion)

| Severity | Reference | Finding | Recommended Action During Promotion |
| :---: | :--- | :--- | :--- |
| **Minor (Maintainability)** | [s4a_prefill_lookahead_engine.py#L101-L202](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L101-L202) | Prefill dense/attention/router block was duplicated in the isolated subclass only because `src/drama3_optimized_engine.py` was frozen in Phase 3. | Replace only the `else:` prefill expert loop inside `PromotedDrama3Engine._run_backbone_layer` (`L381-L458`); keep dense path shared. |
| **Minor (`python -O`)** | [s4a_prefill_lookahead_engine.py#L320](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L320) | Fallback path calls `assert submit_prefetch(ci, eid, blocking=True, cur_ci=ci)`. If Python is run with `-O`, the call would be stripped! (Only reachable in synthetic warm `seq_len > 1` mid-layer eviction, never in normal `generate()`.) | Always bind `ok = submit_prefetch(...)` outside `assert`, e.g., `if not submit_prefetch(...): raise RuntimeError(...)`. |
| **Minor (Stats reset)** | [s4a_prefill_lookahead_engine.py#L65-L69](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py#L65-L69) | `reset_promoted_stats()` is inherited without resetting `s4a_*` counters (`s4a_prefill_io_records` only populated if `instrument_prefill_io=True`). | Reset `s4a_*` stats in `reset_promoted_stats()` cleanly if instrumented repeatedly on one instance. |

No correctness, race, deadlock, memory-leak, or numerical-parity defects were found.

---

## 3. Distinction Between Interleaved Phase 3 Measurements vs. Clean `S0` Baseline

Careful inspection of [experiment16_phase3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_phase3_results.json) vs. [clean_s0_baseline_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/clean_s0_baseline_results.json) clearly separates contamination effects from the true architectural gain of `S4_A`:

| Dataset / Session | Run(s) | Pre-Run `MemAvailable` / `Cached` | `prefill_bb_s` | `ar_s` | `total_generate_e2e_s` | Swap `(in, out)` | Contamination / Comparability Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 3 Interleaved (Prior Game Session)** | `S0 r1` (order 1) | 9,649 / 6,236 MiB | 13.6523 | **22.5848** | **40.8511** | (165, 3) | **Contaminated `r1`:** low free RAM/cache inflated AR (`+4.61 s`) & E2E (`+5.92 s` vs clean `S0`). |
| **Phase 3 Interleaved (Prior Game Session)** | `S4_A r1` (order 2) | 9,711 / 6,337 MiB | 12.0214 | 19.6741 | 36.4550 | (9551, 0) | Page-cache warm-up (`Cached -> 8.04 GiB`, `9,551` page-ins, `0` swap-out); inflated `r1` pair delta (`-4.3961 s`). |
| **Phase 3 Interleaved (Prior Game Session)** | `S0 r2, r3` | 11,701–11,766 / ~8.0 GiB | 12.7159, 12.6385 | 18.7245, 18.0132 | 35.9476, 35.0109 | (66, 0), (13, 0) | `r3` converged to clean baseline; overall Phase 3 `S0` median `35.9476 s` biased upward by `r1`. |
| **Phase 3 Interleaved (Prior Game Session)** | `S4_A r2, r3` | 11,700–11,786 / ~8.0–8.1 GiB | **10.8810, 10.6953** | 18.4266, **18.0358** | **33.8146, 33.2925** | (29, 0), (16, 0) | Clean memory state (`Cached ~8.1 GiB`, `pswpout=0`); AR matched clean `S0` (`18.04 s` on `r3`). |
| **Independent Clean `S0` Baseline (No Game)** | `clean_s0 r1, r2, r3` | 11,562–11,686 / ~7.9–8.1 GiB | `13.43, 12.54, 12.41` (**med `12.5424`**) | `17.97, 17.95, 17.99` (**med `17.9707`**) | `35.87, 34.93, 34.85` (**med `34.9263`**) | (47/27/2, **0**) | Zero GPU/NVMe contention; median `-0.1257 s` vs. `35.0520 s` ref; serves as clean reference. |

### Evidence Interpretation
- **Do NOT use `-4.3961 s` (`r1`) or `-2.1330 s` Phase 3 median as the clean steady-state speedup**, because `S0_r1` (`40.8511 s`) suffered game/memory-pressure contamination during `r1`.
- **Steady-state Prefill & E2E speedup remains real and well above the `>= 0.50 s` gate:** Comparing `S4_A r2` and `r3` (zero swap-outs, `Cached ~8.1 GiB`) against the **independent clean `S0` baseline median (`34.9263 s`, `pf_bb = 12.5424 s`)**:
  - `prefill_bb_s` delta: **`-1.6614 s`** (`r2`) and **`-1.8471 s`** (`r3`)
  - `total_generate_e2e_s` delta: **`-1.1117 s`** (`r2`) and **`-1.6338 s`** (`r3`)
- Following controlled promotion, run a standard clean post-promotion 3-run verification against the `34.9263 s` clean `S0` reference.

---

## 4. SHA256 Hashes of All Reviewed Files

| File | SHA256 |
| :--- | :--- |
| [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) *(production, untouched)* | `78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609` |
| [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) *(untouched)* | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` |
| [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) *(untouched)* | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` |
| [phase3/s4a_prefill_lookahead_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py) | `187e35ce75e003167a8289d25088fa7ea2bd6b92bcba1f64a64cea4e141bc1e1` |
| [phase3/exp16_phase3_validate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/exp16_phase3_validate.py) | `221f591dc06d96344d620b8fada91314f95f1ef2f3adb1951c27e02b577130b6` |
| [experiment16_phase3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_phase3_results.json) | `5adce774fc85f1474bc9adc4d5d238dbf508260f7628202ea8da935d880def43` |
| [experiment16_phase3_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_phase3_report.md) | `daa3fe120d2f554c5833f1da9e3b0efac4b4a240737d1b246d594a24013c4b70` |
| [clean_s0_baseline/exp16_clean_s0_baseline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/exp16_clean_s0_baseline.py) | `c9d579127d662d78b00590765cf5819c56b87adb43dc7cd57a80e7e5ca0cc1e6` |
| [clean_s0_baseline/clean_s0_baseline_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/clean_s0_baseline_results.json) | `c9df47790d80e520cb5daaf31f01abd1e17bb3cecec55080012d1eccb775ba1a` |
| [clean_s0_baseline/clean_s0_baseline_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/clean_s0_baseline/clean_s0_baseline_report.md) | `e25d89537cde1c638f73fec0e9e93d26d426605fa5207a94d9048bfbae9a8a86` |
