# Experiment 22.2 — Findings & Recommendation

**Date:** 2026-12-08  
**Final Decision:** **`MODEST POLICY IMPROVEMENT IDENTIFIED`** *(on isolated single-change Phase 3 ablations: `+127` to `+195` hits / `-1.68%` to `-2.59%` misses; rising to **`+394` to `+629` hits / `-5.23%` to `-8.34%` misses** in Phase 5 combined policies at fixed `cache_cap = 160`, surpassing `+168 MiB` `cap = 216` `-350` misses cleanly while remaining `-1,255` hits below clairvoyant Belady OPT)*  
**Production Integrity:** Byte-identical **`S4_A`** (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`, `cache_cap=160`); zero production changes, zero benchmarks, Experiment 22.3/next not started.

---

## 1. Summary of Verified Evidence

1. **100% Trace Capture & Exact Replay ([trace_validation_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/trace_validation_report.md), [baseline_replay_validation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/baseline_replay_validation.md)):**
   - Captured all `12,011` cache lookups (`2,731` Prefill + `9,280` AR, including all `1,742` hit `eid`s and `7,538` miss `eid`s) and `10,269` admission decisions into [full_ar_trace.jsonl](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/full_ar_trace.jsonl) (`201.367 ms` total hook time, `pf_exact=True`, `ar_exact=True`).
   - Baseline deterministic simulator matched `12,011/12,011` lookups, `10,269/10,269` admits/evictions/victims, and final `pf_cache`/`ar_cache` maps bit-for-bit.
2. **Phase 3 Single-Change Findings (`cap = 160`, [policy_ablation_results.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/policy_ablation_results.md)):**
   - **Per-layer skew-weighted allocation (`F3_per_layer_adaptive_lfu_0_2_4_6_8`)** achieved `+195` hits (`18.77% -> 20.87%`, `-2.59%` misses) and cut evictions `-35.6%` (`1,578 -> 1,016`).
   - **Global frequency capping (`C4_freq_cap_6`)** achieved `+127` hits (`18.77% -> 20.14%`, `-1.68%` misses) by capping runaway early frequencies (`6–19 -> 6`) without sacrificing global scan resistance (`1,757` evictions).
   - **Global LRU (`E1`), SLRU (`E6/E7`), and fast decay (`B1–B3`) collapsed** (`0.00–17.58%`) because `320` requests/frame exceeds `160` global slots, causing immediate loop thrashing.
3. **Phase 5 Combined Findings (`cap = 160`, [combined_policy_analysis.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/combined_policy_analysis.md), [per_layer_comparison.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/per_layer_comparison.md)):**
   - Separating layers into `0/2/4/6/8` eliminates cross-layer thrashing, enabling:
     - **`Comb02b_F3_02468_fcap4_reset_pf`:** `2,136` hits (**`+394`, `23.02%`, `-5.23%` misses**), only `1,545` evictions (fewer D2D copies than `S4_A`).
     - **`Comb06_F3_02468_plus_pure_lru`:** `2,152` hits (**`+410`, `23.19%`, `-5.44%` misses**), `5,272` evictions (`L32–39` jumps from `32.49%` to `60.61%`).
     - **`Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8`:** **`2,371` hits (`+629`, `25.55%`, `-8.34%` misses)**, `1,979` evictions — eliminating `+1.80×` as many misses as `cap=216` (`-350`) with **`0 MiB` additional VRAM** and closing `33.4%` (`629 / 1,884`) of the gap to clairvoyant Belady OPT (`3,626`).

---

## 2. Scope Limitations & Causal Caution
- All offline results come from a single `29`-frame prompt (`"Hello world!"`, `seed=42`, `3,343` compulsory misses). Wait-time and E2E latency effects depend on Linux page-cache hit rate (`~71%` warm reads in Exp 20) and D2D eviction copy overhead, so **no E2E latency gain is claimed here**.
- Static `0/2/4/6/8` band quotas should be tested across multiple prompts and longer generations (`long90`) before assuming the exact layer-band weights generalize across prompts/modalities.

---

## 3. Recommended Next Step (Do Not Start Automatically)
- **Experiment 22.3 (Read-Only Multi-Prompt Generalization Trace Audit):** Capture `full_ar_trace` on `2–3` diverse/longer prompts (e.g., `long90` `90` frames) with zero code promotion to verify whether `C4_freq_cap_6` (zero-partitioning global 1-line candidate) and `Comb02b` / `Comb17` (`0/2/4/6/8` + `fcap=4` / `LRU` at `q>=8`) retain their miss reductions (`-5%` to `-8%+` vs. `S4_A`) across longer horizons and varied layer skew before considering any isolated runtime prototype.
