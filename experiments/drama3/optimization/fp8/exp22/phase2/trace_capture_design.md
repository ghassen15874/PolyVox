# Experiment 22.2 — Phase 0: Complete Trace Capture Design

**Production Baseline Verified (`S4_A` Untouched):**
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` (`cache_cap=160`)
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

---

## 1. Design Requirements Derived from Experiment 22.1 & `src/drama3_optimized_engine.py`

In [PromotedDrama3Engine](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L327-L576) and [OnlineVramExpertCache](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L129-L204):
1. **Batch Lookup → Batch Admission Pattern:**
   - **Prefill (`seq_len > 1`, steps `1..2,731`):** Each layer/chunk runs `lookup((lid, eid))` sequentially for chunk experts, computes cached hits, waits for miss I/O + H2D, then calls `maybe_admit((lid, eid), gpu_slot.buf)` sequentially in canonical `miss_p` order.
   - **AR Decode (`seq_len == 1`, `29` frames `fidx=0..28`, `40` layers `lid=0..39`, `8` top-k experts/layer = `9,280` requests, steps `2,732..12,011`):**
     - At start of each frame `fidx`, `maybe_decay_frame(fidx)` runs (`fidx=20` halves all `freq` values).
     - Each layer runs `lookup((lid, eid))` for `k_pos = 0..7` in exact router order (`step_counter` advances `+1` per request).
     - After miss I/O + H2D + GPU compute complete, `maybe_admit` runs sequentially in exact `miss_items` ascending `k_pos` order (`last_used[key]` is stamped with the post-layer `step_counter`!).
2. **Non-Invasive Read-Only Instrumentation Plan ([capture_full_trace.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/capture_full_trace.py)):**
   - Wrap ONLY `engine.vram_cache.lookup`, `engine.vram_cache.maybe_admit`, `engine.vram_cache.maybe_decay_frame`, and `engine.vram_cache.reset_stats` in-memory on an unmodified `PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)` instance.
   - Append lightweight Python dicts to in-memory lists during execution, writing [full_ar_trace.jsonl](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/full_ar_trace.jsonl) strictly **after** `generate()` finishes so zero file I/O occurs during inference.
   - Record every lookup (`req_idx = 1..12,011`, `phase`, `frame_idx`, `lid`, `eid`, `k_pos`, `outcome`, `slot_id`, `freq_before/after`, `last_used_before/after`, `resident_count`), every `maybe_admit` (`decision`, `admitted_slot_id`, `victim_key`, `victim_freq`, `victim_last_used`, `victim_slot_id`, `rejection_reason`), `reset_stats` (Prefill → AR transition snapshot), and `decay` (`frame_idx=20`, before/after decayed counts).
3. **Zero-Perturbation Verification Criteria:**
   - Exact `319/319` tokens (`29` frames), natural EOS `248046`, exact WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
   - Exact equality of final `pf_cache` and `ar_cache` (`step_counter`, `hits`, `misses`, `admissions`, `evictions`, `admission_rejections`, `lfu_map`, `last_used`, `freq`) against baseline production [audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json).
