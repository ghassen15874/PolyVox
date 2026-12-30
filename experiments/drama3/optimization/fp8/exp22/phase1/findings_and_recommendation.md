# Experiment 22.1 — Findings & Recommendation

**Date:** 2026-12-08  
**Final Decision:** **`POLICY OPPORTUNITY IDENTIFIED`** *(Read-only trace analysis only; Experiment 22.2 is NOT started.)*  
**Production Integrity:** Byte-identical **`S4_A`** (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`, `cache_cap=160`); zero production edits or benchmarks executed.

---

## 1. Synthesis of Observed Policy Weaknesses (`S4_A`, `cache_cap = 160`)

Across the `9,280` AR expert requests (`1,742` hits = `18.77%`, `7,538` misses, `3,343` unique keys), direct trace & cache-snapshot analysis identifies **four concrete, directly measured policy pathologies** in [OnlineVramExpertCache](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L86-L204):

### Finding 1 (Areas A, C, D — Primary): Over-Aggressive Admission Lockout & Slow Recency Aging
- **Evidence:** `maybe_admit` rejected **`5,960 / 7,538` AR misses (`79.07%`)**. Live gate instrumentation ([gate_cap160.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp21a/runs/gate_cap160.json)) plus end-state snapshots ([audit_promoted.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/experiment16/phase3/gate4_runs/audit_promoted.json)) show **`2,807` of the `4,195` repeated AR misses (`66.91%`) happened WITHOUT prior cache admission** (vs. `1,388` reloads after prior eviction = `33.09%`), including `1,551` repeated misses on `843` AR-only keys that were **never admitted once** even when missing up to `6` consecutive frames (e.g., `(32, 67)` `[F17–F22]`, `(36, 154)` `[F11–F16]`).
- **Late-Frame Collapse (`F20–F28`):** Because `decay_every_frames = 20` halves `freq` only once at `F20` while keeping resident floor `min(lfu_map) >= 6` (median `8`, max `19` at `F28`), hit rate dropped **`3.9×`** from `28.12%` (`F17`) to **`7.19%` (`F28`)**:
  - Out of `818` new keys appearing first in `F20..F28`, **`807` (`98.66%`) were never admitted**.
  - Meanwhile, **`56 / 160` resident slots (`35.0%`)** were untouched for `>= 7` frames (`<= F21`) and `13 / 160` (`8.1%`) untouched for `>= 10` frames (`<= F18`, one since `F13`).
- **Short-Term Reuse Missed:** `1,813` (`43.22%`) repeated miss pairs occurred **`1` frame later** (`~320` requests), and `2,567` (`61.19%`) occurred within **`<= 3` frames**.

### Finding 2 (Areas B & C): Prefill-to-AR State Leakage (`F00` Blind Flush + `pf_freq` Carryover Bias)
- **Evidence:** `reset_stats()` clears counters at AR entry without resetting `freq` or clearing/protecting `lfu_map`:
  1. All `160` Prefill-end resident keys (`L38–39`, `pf_freq = 1`) are **100% blindly evicted during `F00 L00–L19`** before reaching `L38`, yielding `0 / 320` hits in `F00` (`unique_ar_total_keys == unique_ar_miss_keys == 3,343`).
  2. Carrying `pf_freq = 1` forward gives the `1,097` Prefill-shared keys a **`2.98×` higher admission rate at `mc=1`** (`19.41%` up to `F28` vs. `6.51%` strictly in `F00–F01` for `AR-only`) and `2.50×` at `mc=2` (`34.10%` vs. `13.62%`), filling `74 / 160` final slots with Prefill-shared keys without measuring true AR recency.

### Finding 3 (Area E): Unbounded Global Layer Pool Starves `L00–L12`
- **Evidence:** Single global `v_freq` floor allows skewed deep layers (`L24–L39`, `38–75` unique keys/layer) to hold **`109 / 160` slots (`68.1%`)** and achieve `32–54%` hit rates, while `L00–L07` hold only **`5 / 160` slots (`3.1%`; `0` in `L00–L04`, `L09`, `L12`)** and get **`1.67%` hit rate** (`1,825` misses, `814` repeated misses) even when shallow keys repeat `6` times.

### Finding 4 (Correction to Experiment 20 Framing)
- Experiment 20 described `4,195` repeated misses as *"experts previously loaded and subsequently evicted"*. Revalidation proves only **`1,388` (`33.09%`)** were true post-eviction reloads; **`2,807` (`66.91%`)** were repeated misses caused by **admission rejection (`5,960` rejections)** before ever entering the cache.

---

## 2. Classification Against Evaluation Options
- **A. Admission decisions:** **STRONG OPPORTUNITY** (`79.07%` miss rejection rate; `66.91%` of repeated misses occur without prior admission; `pf_freq` carryover distorts admission `~3×`).
- **B. Eviction decisions:** **MODERATE OPPORTUNITY** (`35%` of resident slots idle `>= 7` frames at end-of-run; `160` PF-end keys flushed immediately at `F00 L00–19`; `1,388` post-eviction reloads).
- **C. Frequency estimation & D. Recency sensitivity:** **STRONG OPPORTUNITY** (`decay_every_frames=20` stalls adaptation, driving `28.1% -> 7.2%` late-frame hit collapse and `98.66%` `F20+` lockout).
- **E. Layer-specific cache allocation / protection:** **SECONDARY OPPORTUNITY** (`109/160` deep skew vs. `5/160` shallow allocation, though shallower layers also have flatter reuse `125–137` unique keys vs. `38–57` deep, so per-layer reservation could hurt global hit rate if mis-sized — requires simulation).
- **F. No clearly identifiable policy weakness:** **REJECTED**.

*(Explicit Scope Guard: No alternative policy was simulated here, and no claim is made about net E2E speedup — recall Exp 20/21A showed `~71%` of AR `1 MiB` expert reads hit the Linux page cache, so cache hit-rate gains must still be translated via measured H2D/I/O-wait benchmarks after offline simulation.)*

---

## 3. Recommended Next Experiment (`Experiment 22.2` — Do Not Start Yet)
1. **Capture Complete Full-Request AR Trace Once** (capturing all `9,280` `(frame_idx, lid, eid)` accesses including the `1,742` hit `eid`s missing from `trace_pass1_initial.json`, plus longer multi-prompt traces such as `long90`).
2. **Offline Trace-Driven Policy Simulation (`S4_A` `cache_cap = 160` fixed):** Evaluate exact miss-count / hit-rate impact of:
   - Resetting Prefill `freq`/`lfu_map` carryover vs. warm-keeping selectively.
   - Recency-weighted / faster-aging / capped-frequency / TinyLFU / LRU / ARC / SLRU / LIRS / probabilistic admission without `98.7%` late-frame lockout.
   - Testing whether per-layer minimum quotas or tier caps improve vs. hurt total hits compared to recency-aware global LFU/LRU.
3. Only if an offline candidate yields materially fewer AR misses (well beyond `cap=216`'s `-350` misses) under exact `cache_cap=160`, design a controlled isolated prototype gate.
