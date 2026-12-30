# Experiment 16 — Phase 3: S4_A Prefill Sliding Pinned-Pool Lookahead Validation

## Final Verdict: **ACCEPTED** (Experimental Candidate Eligible for Promotion Review; Production Untouched)

All acceptance criteria for `Exp16S4APrefillEngine` (`S4_A`, non-speculative intra-layer cross-chunk pinned-pool lookahead) are met cleanly without modifying [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py):

| Acceptance Criterion | Requirement | Observed Measurement | Status |
| :--- | :--- | :--- | :--- |
| **Token & WAV parity** | `319/319` tokens, exact WAV SHA256, 29 frames, EOS `248046`, finite audio, valid RVQ | Verified across all `8` runs (`2` instrumented audit + `6` interleaved uninstrumented) | **PASS** |
| **Cache state invariance** | Bit-identical Adaptive LFU `step_counter`, `last_used`, `freq`, `lfu_map` | Post-Prefill (`step=2,731`) and post-AR (`step=12,011`) snapshots **100% identical** between `S0` and `S4_A` | **PASS** |
| **AR Decode unchanged** | Zero change to AR scheduling or hit/miss stats | `seq_len == 1` delegates directly to `super()._run_backbone_layer`; `1,742` hits / `7,538` misses invariant | **PASS** |
| **Buffer / lifecycle / fault safety** | Zero double-release, leak, overwrite before H2D DMA, `<= 24` pinned slots | `fault_injection_test` passed (`24/24` unique slots restored, `0` writes after release); `max_pinned_slots_in_use = 24` | **PASS** |
| **Memory & VRAM parity** | No increase in peak pinned RAM or VRAM | Peak VRAM allocated `3,493.24 MiB`, reserved `3,532.00 MiB` (identical); `pswpout = 0` on all 3 uninstrumented `S4_A` runs | **PASS** |
| **Median E2E speedup** | `>= 0.5000 s` improvement vs. matched interleaved `S0` | **`-2.1330 s` median E2E** (`35.9476 s -> 33.8146 s`; `-5.93%`) | **PASS (4.27x threshold)** |
| **Consistency across interleaved pairs** | Consistent gain across isolated runs | Paired E2E deltas: **`-4.3961 s`**, **`-2.1330 s`**, **`-1.7184 s`**; Paired Prefill BB deltas: **`-1.6309 s`**, **`-1.8349 s`**, **`-1.9432 s`** | **PASS** |

---

## Prototype Architecture & File Inventory

- **Production baseline (`S0`, untouched):** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`PromotedDrama3Engine`, SHA256 `78a834a98a91c9b841b4a8dfd978654c3c9d882a863c9e1e17dc72c41334a609`)
- **Isolated `S4_A` engine (`phase3/`):** [s4a_prefill_lookahead_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py) (`Exp16S4APrefillEngine` subclassing `PromotedDrama3Engine`)
- **Validation & benchmark runner (`phase3/`):** [exp16_phase3_validate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/exp16_phase3_validate.py)
- **Raw validation results:** [experiment16_phase3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/experiment16_phase3_results.json)
- **Checksums manifests:** [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/SHA256SUMS) & [phase3/SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/SHA256SUMS)

All baseline configuration invariants are inherited unmodified from `PromotedDrama3Engine`: `io_workers=4`, `pinned_pool_size=24`, `n_miss_slots=8`, Adaptive LFU `cache_cap=160`, `prefetch_k=0` for AR Decode, all 40 dense layers on GPU, Candidate A CPU runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`), Exp 6 synchronization (`_acquire_pinned_slot_syncfree` / `_mark_pinned_slot_pending_copy`), and Exp 9 DAC loader.

---

## Section A — Static & Buffer Lifecycle Proof

### 1. How `S4_A` Changes Prefill (`seq_len > 1`) Without Touching AR (`seq_len == 1`)

- **AR Decode (`x.shape[1] == 1`):** Immediately returns `super()._run_backbone_layer(lid, x, positions, state)` — 100% identical instruction path to `S0`.
- **Prefill (`x.shape[1] > 1`):**
  1. Computes `hit_experts` and canonical `chunks` (`chunk_sz = self.n_miss_slots = 8`).
  2. Builds an ordered per-layer FIFO `plan` of misses `[(ci, eid), ...]` using a **read-only** residency check against `self._resident_cache_keys()` (`lfu_map`/`lru_map`) without mutating `step_counter`, `freq`, or `last_used`.
  3. At each chunk `ci`, runs `pump_lookahead(ci)` up to `eff_pool_cap` (`24` in normal cold Prefill; capped at `chunk_sz=8` if an entry in `hit_experts` were already cached on synthetic warm `seq_len > 1` inputs).
  4. Executes `self.vram_cache.lookup((lid, eid))`, cached hits, H2D copies, dequantization, SwiGLU, `index_add_`, and `self.vram_cache.maybe_admit` strictly in canonical chunk order (`ci = 0 .. n_chunks-1`, `idx = 0 .. m-1`), recording `slot_compute_done[idx]` identically to `S0`.

### 2. Formal Pinned-Slot & CUDA Event Ownership Proof

Let `total_pool = len(self._pin_state) = 24`.

1. **No pinned slot reuse before prior H2D DMA completes:** Every H2D copy records `_mark_pinned_slot_pending_copy(pin_slot)` (`st[0].record(self.copy_stream); st[1] = True`). Lookahead acquisition (`_try_acquire_ready_pinned_nonblocking`) inspects `st[0].query()` and refuses to pop any slot whose DMA is still in flight; blocking current-chunk acquisition (`_acquire_pinned_slot_syncfree`) calls `st[0].synchronize()` whenever `st[1]` is `True` and `not st[0].query()`, clearing `st[1] = False` only after completion.
2. **No future writes into a slot owned by an earlier request:** Once popped from `free_pinned`, `sid = id(slot)` is inserted into `owned_slots[sid] = (slot, fut)`. Only `submit_prefetch` pops a slot from `free_pinned`, and `release_slot_once` is the sole path appending `slot` back to `free_pinned`.
3. **Single-release guarantee & leak prevention on exceptions/cancellation:** `release_slot_once(pin_s)` asserts `sid in owned_slots`, removes `sid`, and appends `pin_s` once. In `try ... finally:`, any unconsumed futures in `prefetched` or `owned_slots` are cancelled via `fut.cancel()`; whenever `fut.cancel()` returns `False` (worker already running), `fut.result()` is awaited to completion *before* `release_slot_once` returns the slot to `free_pinned`.
4. **Bounded simultaneous ownership (`<= 24`):** `submit_prefetch` checks `len(owned_slots) < eff_pool_cap <= 24`; `audit_invariants=True` explicitly asserts `len(owned_slots) + 1 <= pool_cap`, `len(owned_slots) == 0`, and `len(self.free_pinned) == 24` at every layer boundary.
5. **GPU staging-slot event chain preserved:** Only CPU `preadv` futures span across chunks; all `8` `gpu_slots[0..7]`, `slot_copy_done[0..7]`, and `slot_compute_done[0..7]` execute strictly chunk-by-chunk with identical stream synchronization to `S0`.

### 3. Algorithmic Diff (`S0` Prefill Loop vs. `S4_A` Prefill Loop)

Note: Only [s4a_prefill_lookahead_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py) introduces the experimental `Exp16S4APrefillEngine` subclass; [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) has **zero diff**. The exact behavioral change relative to [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L381-L458) is:

```diff
--- a/src/drama3_optimized_engine.py (_run_backbone_layer prefill else-branch)
+++ b/experiments/optimization/experiment16/phase3/s4a_prefill_lookahead_engine.py
@@ -383,19 +383,38 @@
         hit_experts = ...tolist()
         chunk_sz = self.n_miss_slots
-        for c_start in range(0, len(hit_experts), chunk_sz):
-            chunk_eids = hit_experts[c_start : c_start + chunk_sz]
-            cached_p = []
-            miss_p = []
-            for eid in chunk_eids:
-                view = self.vram_cache.lookup((lid, eid))
-                if view is not None:
-                    cached_p.append((eid, view))
-                else:
-                    slot = self._acquire_pinned_slot_syncfree()
-                    ep = f"{p}.mlp.experts.{eid}"
-                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
-                    self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
-                    miss_p.append((eid, fut, slot))
+        chunks = [hit_experts[c_start : c_start + chunk_sz] for c_start in range(0, len(hit_experts), chunk_sz)]
+        resident_keys = self._resident_cache_keys()
+        plan = deque(
+            (ci, eid) for ci, ceids in enumerate(chunks) for eid in ceids if (lid, eid) not in resident_keys
+        )
+        owned_slots = {}
+        prefetched = {}
+        eff_pool_cap = min(pool_cap, chunk_sz) if any((lid, eid) in resident_keys for eid in hit_experts) else pool_cap
+        try:
+            for ci, chunk_eids in enumerate(chunks):
+                pump_lookahead(ci)  # submits future misses using ready (ev.query()) slots up to eff_pool_cap=24
+                cached_p, miss_p = [], []
+                for eid in chunk_eids:
+                    view = self.vram_cache.lookup((lid, eid))  # canonical order untouched
+                    if view is not None:
+                        cached_p.append((eid, view))
+                        ... # cancel/wait/release any defensive prefetch
+                    else:
+                        pf_item = prefetched.pop((ci, eid), None) or blocking_submit(ci, eid)
+                        miss_p.append((eid, pf_item[0], pf_item[1], pf_item[2]))
+                pump_lookahead(ci)
                 ... # identical cached_p + OOO H2D + dequant + SwiGLU + while pending_p
+                ... # inside while pending_p: top-up via pump_lookahead(ci)
                 for idx in range(m):
                     exp_acc.index_add_(0, tok_idx, co_t)
                     self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                     self.slot_compute_done[idx].record(default_stream)
-                    self.free_pinned.append(pin_s)
+                    release_slot_once(pin_s)
+        finally:
+            ... # cancel/await non-cancelled futures before returning remaining owned_slots cleanly
```

---

## Section B — Fault Injection & Instrumented Audit Verification

### 1. Synthetic Fault-Injection Ownership Test

Injected `OSError` on chunk 0 (`miss (0, 3)`) while `chunks 0..2` (`24` slots) were simultaneously active on the 4-worker pool:
- `fault_triggered`: `True`
- `writes_completed`: `23`, **`writes_after_release`: `0`**
- `free_pool_restored`: `24` (`24` unique slot IDs returned cleanly, `0` leaks, `0` double-releases).

### 2. Instrumented `S0` vs. `S4_A` Lifecycle, Cache-Parity, and Prefill I/O Audit

*(Note: Instrumented runs include worker closure & cache-snapshot hooks; compared strictly against each other, never against uninstrumented runs.)*

| Audit Metric | `S0` (Instrumented) | `S4_A` (Instrumented) | Delta (`S4_A - S0`) |
| :--- | :--- | :--- | :--- |
| Token & WAV parity | `319/319`, SHA exact, 29 frames, EOS `248046` | `319/319`, SHA exact, 29 frames, EOS `248046` | Identical |
| Audio finite & RVQ valid (`0..4095`) | `True` / `True` | `True` / `True` | Identical |
| Post-Prefill cache state (`step`, `hits`, `misses`, `admits`, `evicts`, maps) | `step=2731, hits=0, misses=2731, admits=2731, evicts=2571, res=160` | **Exact bitwise dict/counter equality (`True`)** | Zero drift |
| Post-AR cache state (`step`, `hits`, `misses`, `admits`, `evicts`, `rejects`) | `step=12011, hits=1742, misses=7538, admits=1578, rejects=5960` | **Exact bitwise dict/counter equality (`True`)** | Zero drift |
| **Prefill worker idle gaps (within-layer chunk barriers)** | **`2,051.88 ms` (`320` gap events)** | **`0.00 ms` (`0` gap events)** | **`-2,051.88 ms` (-100%)** |
| **Prefill I/O makespan union (`os.preadv` span union)** | `8,629.11 ms` | `7,712.39 ms` | **`-916.72 ms`** |
| Lookahead misses queued ahead of own chunk | `0` | `2,411 / 2,731` across `360` chunks | Active |
| Max simultaneous pinned slots in use | `8` | **`24` (`<= 24` cap)** | Bound respected |

---

## Section C — Interleaved Uninstrumented E2E Benchmark (`S0, S4_A` x 3)

Six isolated subprocesses ran in interleaved order `S0 (r1) -> S4_A (r1) -> S0 (r2) -> S4_A (r2) -> S0 (r3) -> S4_A (r3)` with `audit_events=False`, `audit_invariants=False`, `instrument_prefill_io=False`. All 6 passed exact `319/319` tokens and exact WAV SHA256.

| Run | Engine | `init_s` | `prefill_bb_s` | `prefill_tower_s` | `prefill_total_s` | `ar_s` | `dac_total_s` | **`total_generate_e2e_s`** | Peak RSS (MiB) | Peak VRAM Alloc / Res (MiB) | Swap `(in, out)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **r1 (1)** | `S0` | 1.0370 | 13.6523 | 2.5741 | 16.2265 | 22.5848 | 1.5106 | **40.8511** | 4,038.55 | 3,493.24 / 3,532.0 | (165, 3) |
| **r1 (2)** | `S4_A` | 1.2631 | 12.0214 | 2.7973 | 14.8186 | 19.6741 | 1.4346 | **36.4550** (`-4.3961`) | 4,043.36 | 3,493.24 / 3,532.0 | (9551, 0) |
| **r2 (3)** | `S0` | 1.2305 | 12.7159 | 2.6139 | 15.3299 | 18.7245 | 1.3691 | **35.9476** | 4,044.45 | 3,493.24 / 3,532.0 | (66, 0) |
| **r2 (4)** | `S4_A` | 1.1124 | 10.8810 | 2.6287 | 13.5097 | 18.4266 | 1.3192 | **33.8146** (`-2.1330`) | 4,040.21 | 3,493.24 / 3,532.0 | (29, 0) |
| **r3 (5)** | `S0` | 1.0407 | 12.6385 | 2.4886 | 15.1271 | 18.0132 | 1.3265 | **35.0109** | 4,038.51 | 3,493.24 / 3,532.0 | (13, 0) |
| **r3 (6)** | `S4_A` | 1.0700 | 10.6953 | 2.6143 | 13.3096 | 18.0358 | 1.4395 | **33.2925** (`-1.7184`) | 4,040.25 | 3,493.24 / 3,532.0 | (16, 0) |
| **Median** | **`S0`** | 1.0407 | **12.7159** | 2.5741 | 15.3299 | 18.7245 | 1.3691 | **35.9476** | 4,038.55 | 3,493.24 / 3,532.0 | (66, 0) |
| **Median** | **`S4_A`** | 1.1124 | **10.8810** | 2.6287 | 13.5097 | 18.4266 | 1.4346 | **33.8146** | 4,040.25 | 3,493.24 / 3,532.0 | (29, 0) |
| **Delta** | `S4_A - S0` | +0.0717 | **`-1.8349 s`** | +0.0546 | **`-1.8202 s`** | -0.2979 | +0.0655 | **`-2.1330 s` (-5.93%)** | +1.70 MiB | **0.0 / 0.0 MiB** | `pswpout=0` |

### Key Observations

1. **Exact Phase 2 Prediction Match:** Prefill Backbone (`prefill_bb_s`) improved by **`-1.8349 s` (`-14.43%`)** at median (`-1.6309 s`, `-1.8349 s`, `-1.9432 s` across `r1..r3`), directly realizing the `-1.74 s` discrete-event projection from Phase 2 (`prefill_worker_idle_gaps_sum` dropped from `2,051.88 ms` to `0.00 ms`).
2. **Steady-State E2E Performance:** In warm steady-state pair `r3` (where `S0_r3 = 35.0109 s` matches the `35.0520 s` production reference and both `S0` and `S4_A` hit `ar_s = 18.01 s` vs `18.04 s`), `S4_A` delivers **`33.2925 s` E2E (`-1.7184 s`)**. Across all 3 interleaved runs, median E2E drops from `35.9476 s` to **`33.8146 s` (`-2.1330 s`)**. Note `r1` occurred while OS page cache warmed from `6.24 -> 8.04 GiB` (`S4_A_r1` paged back `9,551` swap pages into RAM while incurring **`0` swap-outs**; steady-state `r2/r3` saw `pswpin = 29, 16` and `pswpout = 0, 0`).
3. **Resource Invariance:** Peak GPU VRAM (`3,493.24 MiB` allocated, `3,532.0 MiB` reserved), host RSS (`~4,040 MiB`), and AR Decode execution (`ar_hits=1,742`, `ar_misses=7,538`) remain unchanged.

---

## Stop Status & Next Step

Per Phase 3 scope constraints, `S4_A` is validated strictly inside `experiments/optimization/experiment16/phase3/` and **is NOT promoted automatically**. [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) remains unmodified. Pending user review, `S4_A` is **ACCEPTED** for controlled production promotion.
