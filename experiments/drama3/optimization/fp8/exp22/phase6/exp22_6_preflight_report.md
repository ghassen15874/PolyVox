# Experiment 22.6 Phase 0 — Read-Only Preflight Report (Approval Gate)

**Date:** 2026-12-08  
**Status:** Read-Only Preflight Complete — **STOPPED AT MANDATORY APPROVAL GATE** (zero production files modified).

---

## 1. Protected Production & S4_A Backup Verification

| File | Observed SHA-256 | Expected / Status |
| :--- | :--- | :--- |
| `src/drama3_optimized_engine.py` | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | Exact `S4_A` baseline (UNTOUCHED) |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | Exact (PROTECTED) |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | Exact (PROTECTED) |
| `experiments/exp21a/promotion/drama3_optimized_engine.s4a_backup.py` | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | `cmp -s`: Byte-identical to production `src/drama3_optimized_engine.py` |

- Phase 4 checksum verification: `experiments/exp22/phase4/SHA256SUMS` (`10 / 10` `OK`).
- Phase 5 checksum verification: `experiments/exp22/phase5/SHA256SUMS` (`77 / 77` `OK`).

---

## 2. Exact Comb17 Candidate Verification & Proposed Production Diff

Candidate staged strictly outside `src/` at:
- [drama3_optimized_engine.comb17_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/drama3_optimized_engine.comb17_candidate.py)
- Candidate SHA-256: **`047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`** (`py_compile` clean)
- Exact unified diff stored at: [approved_preflight.diff](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/approved_preflight.diff) (`275` diff lines total)

### Verified Comb17 Specification Check
Checked directly against [exp22_hybrid_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase4/exp22_hybrid_cache_engine.py) (`e210e9...`) and `src/drama3_optimized_engine.py`:
- **Layer quotas (`sum = 160`):** `L00–L07: 0` (bypass `None`), `L08–L15: 2`, `L16–L23: 4`, `L24–L31: 6`, `L32–L39: 8`.
- **Policy per band:** `_LayerAdaptiveLFU(freq_cap=4, decay_every_frames=20)` cleared on Prefill → AR `reset_stats()` (`step_counter > 0 and not _ar_entered`) for `L08–L31`; `_LayerLRU(cap=8)` preserved warm across Prefill → AR (`64` experts) for `L32–L39`.
- **Zero extra VRAM:** `HybridComb17VramCache.from_existing(self.vram_cache)` detaches and reuses the existing `pool` (`503,439,360` bytes = `480.12 MiB`) and `160` views (`0` extra allocations).
- **Stream & cleanup:** `self.views[sid].buf.copy_(src_gpu_buf, non_blocking=True)` runs on `default_stream` (`current_stream`) exactly as `S4_A`; `release()` blocks post-close `lookup`/`maybe_admit` with `RuntimeError`.
- **Minimal diff hunks in `src/drama3_optimized_engine.py`:**
  1. Line `22`: `from collections import deque` → `from collections import Counter, OrderedDict, deque`.
  2. Above `class PromotedDrama3Engine`: self-contained `COMB17_LAYER_QUOTAS`, `COMB17_FREQ_CAP`, `COMB17_DECAY_EVERY_FRAMES`, `_LayerAdaptiveLFU`, `_LayerLRU`, and `HybridComb17VramCache` (identical policy to Phase 4/5 without `audit_d2d` diagnostic overhead).
  3. Inside `PromotedDrama3Engine.__init__`: if `cache_cap == 160`, call `self.vram_cache = HybridComb17VramCache.from_existing(self.vram_cache)`.
  4. Inside `PromotedDrama3Engine._resident_cache_keys()`: accept `policy in ("adaptive_lfu", "hybrid_comb17")` returning `self.vram_cache.lfu_map`.
- **Self-contained vs. importing Phase 4 module:** Avoiding an `import` from `experiments/exp22/phase4/exp22_hybrid_cache_engine.py` prevents a circular import (`exp22_hybrid_cache_engine.py` imports `PromotedDrama3Engine` from `src.drama3_optimized_engine`) and avoids runtime coupling of production `src/` to `experiments/`.

---

## 3. Clean `S4_A` Reference Baselines (Distinctly Categorized)

1. **Primary Clean Same-Protocol `S4_A` References (Exp 22.5, `audit_d2d=False`, `audit_events=False`, `N=6` pairs/workload):**
   - `ref_hello29`: median **`31.2904 s`**, mean `31.2972 s` (`std = 0.3323 s`), AR median `16.6395 s`; paired Comb17 gain `+0.7514 s` (`+2.40%`, `6/6` wins).
   - `short_prompt`: median **`59.8588 s`**, mean `59.4212 s` (`std = 1.6234 s`), AR median `44.2908 s`; paired Comb17 gain `+1.4842 s` (`+2.48%`, `5/6` wins; `4/4` swapout-free `+1.6609 s`).
   - `long90`: median **`83.0910 s`**, mean `82.7351 s` (`std = 0.9616 s`), AR median `63.6382 s`; paired Comb17 gain `+1.9306 s` (`+2.32%`, `5/6` wins).
2. **Historical Uninstrumented `ref_hello29` Reference (Exp 22.4B, `N=8` pairs):** `S4_A` median `31.2455 s`, mean `31.3640 s` (`std = 0.2540 s`), AR median `16.7893 s` (paired Comb17 gain `+0.6888 s`, `8/8` wins).
3. **Separate Instrumented Diagnostics (`audit_events=True`, `audit_d2d=True`):** Kept strictly separate from uninstrumented E2E references.

---

## 4. Proposed Rollback Procedure

Documented in [rollback_instructions.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/rollback/rollback_instructions.md) and [promotion_manifest.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion_manifest.json):
1. Restore `src/drama3_optimized_engine.py` from immutable Phase 6 backup `experiments/exp22/phase6/promotion/drama3_optimized_engine.s4a_backup.py` (or Exp 21A backup) via IDE-aware write.
2. Verify exact SHA-256 of `src/drama3_optimized_engine.py` (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`), `src/inference.py`, and `src/dac_codec.py`.
3. Run minimal `S4_A` `ref_hello29` smoke check (`319` tokens, EOS `248046`, WAV SHA-256 `4b5391...`).

---

## 5. Identified Risks & Compatibility Notes

1. **Isolated Subclass Re-wrapping After Promotion:** Existing `experiments/exp22/phase4/exp22_hybrid_cache_engine.py` (`Exp22HybridCacheEngine`) assumes `super().__init__()` populates `OnlineVramExpertCache` (which has `.lru_map`, `.freq`, `.last_used`, `.free_slots`). Once `PromotedDrama3Engine` is promoted to `Comb17`, invoking `Exp22HybridCacheEngine` directly against promoted `src/drama3_optimized_engine.py` would fail on `.lru_map.clear()` (`Phase 1` pre-promotion tests therefore run **before** promotion, and post-promotion Phases `3`/`4` test promoted `PromotedDrama3Engine` directly).
2. **Single-Use Engine Teardown Preserved:** `PromotedDrama3Engine.generate()` still calls `self.close()`, so sequential multi-prompt calls on one instance remain unsupported (unchanged from `S4_A`).
3. **Host Swap/Page-Cache Sensitivity (~16 GiB Host):** External host swapout spikes (`pswpout > 0`) can still add ~0.5–1.5 s tail jitter during post-promotion evaluation, so Phase 4 will capture all raw runs and `vmstat` deltas without filtering.
