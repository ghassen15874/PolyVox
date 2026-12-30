# Experiment 22.3 — Multi-Prompt Cache Policy Robustness Report

**Date:** 2026-12-08  
**Final Decision:** **`ROBUST POLICY CANDIDATE`** *(Offline replay validation only; no runtime modifications, no E2E benchmark, no production promotion, Experiment 22.4 not started.)*

---

## 1. Exact Commands & Trace Inputs

```bash
# Integrity verification
cd /home/kali/Desktop/Drama3-AirLLM
sha256sum src/drama3_optimized_engine.py src/inference.py src/dac_codec.py
(cd experiments/exp22/phase1 && sha256sum -c SHA256SUMS)
(cd experiments/exp22/phase2 && sha256sum -c SHA256SUMS)

# Deterministic multi-workload offline replay (3x per policy/workload at cache_cap=160)
/home/kali/.pyshare/environments/drama3-airllm/bin/python \
  experiments/exp22/phase3/run_exp22_3_robustness.py
```

- **Replay Harness:** [run_exp22_3_robustness.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/run_exp22_3_robustness.py)
- **Machine-Readable Results:** [exp22_3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/exp22_3_results.json)
- **Supplementary Tables:** [per_workload_comparison.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/per_workload_comparison.md), [per_layer_and_frame_analysis.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/per_layer_and_frame_analysis.md)

---

## 2. Production Integrity Verification (`S4_A` Unmodified)

Verified identical before and after [run_exp22_3_robustness.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase3/run_exp22_3_robustness.py):
- [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py): `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` (`cache_cap=160`, `S4_A`)
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

---

## 3. Workload Coverage & Unavailable Traces

| Required Workload Category | Repository Coverage Status | Trace Artifact / Provenance & Validation Notes |
| :--- | :--- | :--- |
| **1. Original Reference Trace (Exp 22.2)** | **AVAILABLE (`Complete PF + AR`)** | [full_ar_trace.jsonl](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/full_ar_trace.jsonl) (`"Hello world!"`, `seed=42`, `24` prompt rows, `29` AR frames = `2,731` PF + `9,280` AR = `12,011` lookups). Replay matched `12,011/12,011` lookups, `10,269/10,269` admits/evictions, and `audit_promoted.json` bit-for-bit. |
| **2. Short-Prompt Workload** | **UNAVAILABLE (No separate 2nd short trace)** | Reference #1 (`12` chars, `24` prompt rows) is already a short prompt; `experiments/inference_tests/drama3_short_nocache.frames.pt` saves generated codec tokens only, not expert `(lid, eid)` requests. |
| **3. Long-Prompt Workload & 4. Long90 Workload** | **AVAILABLE (`Shared AR-only artifact`)** | [long_routing_trace.pt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/long_routing_trace.pt) (`210` chars, `62` prompt rows [`2.58×` longer than Ref #1], `90` AR frames = `28,800` AR lookups). *Limitation:* Prefill expert IDs (`4,545` misses in [step4b_160_long90_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4b_160_long90_results.json)) were not saved; cold-AR `S4_A` replay achieves `5,535/28,800` (`19.22%`, `3,103` evictions) vs. `phase1_trace_analysis.json` (`5,525` / `19.18%`, `3,113` evictions) and live `step4b_160_long90` (`5,508` / `19.125%`, `3,129` evictions). |
| **5. Multi-Prompt Workload** | **UNAVAILABLE** | No captured sequential multi-prompt trace sharing a warm VRAM cache exists in `experiments/` (`trace_pass2_warm.json` repeats `"Hello world!"` with a fresh cache). Not fabricated. |

---

## 4. Policy Comparison Results (`cache_cap = 160` = `480.12 MiB` Fixed)

### Workload A: `reference_hello29` (`9,280` AR Lookups; `2,731` PF Reads; `3,343` Unique AR Keys)

| Policy | Evidence Kind | Hits (`Δ`) | AR Hit Rate (`Δ pp`) | Misses (`Red %`) | Repeated Misses | Reloads After Evict | Admissions / Evictions / Rejections |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S4_A_baseline_lfu`** *(Control)* | Offline replay (exact) | `1,742` (`+0`) | `18.77%` (`+0.00`) | `7,538` (`+0.00%`) | `4,195` | `1,388` | `1,578 / 1,578 / 5,960` (`79.07%`) |
| **`F3_per_layer_adaptive_lfu_0_2_4_6_8`** | Offline replay (`3×` det.) | `1,937` (`+195`) | `20.87%` (`+2.10`) | `7,343` (`+2.59%`) | `4,002` | `953` | `1,016 / 1,016 / 6,327` (`86.16%`) |
| **`Comb17_hybrid_lfu_fcap4_below8_lru_at_8`** | Offline replay (`3×` det.) | **`2,371` (`+629`)** | **`25.55%` (`+6.78`)** | **`6,909` (`+8.34%`)** | **`3,566`** | `1,250` | `2,075 / 1,979 / 4,834` (`69.97%`) |
| *`Belady_MIN_OPT`* | *Theoretical upper bound* | *`3,626` (`+1,884`)* | *`39.07%` (`+20.30`)* | *`5,654` (`+24.99%`)* | *`2,311`* | *—* | *`5,654 / 5,494 / 0`* |

*(Including the `2,731` zero-hit Prefill lookups = `12,011` combined lookups: `S4_A` = `14.50%`, `F3` = `16.13%`, `Comb17` = `19.74%`.)*

### Workload B: `long90_62prompt` (`28,800` AR Lookups; `62` Prompt Rows; `90` Frames; `5,499` Unique AR Keys)

| Policy | Evidence Kind | Hits (`Δ`) | AR Hit Rate (`Δ pp`) | Misses (`Red %`) | Repeated Misses | Reloads After Evict | Admissions / Evictions / Rejections |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S4_A_baseline_lfu`** *(Control)* | Offline replay (`3×` det.) | `5,535` (`+0`) | `19.22%` (`+0.00`) | `23,265` (`+0.00%`) | `17,766` | `5,856` | `3,263 / 3,103 / 20,002` (`85.97%`) |
| **`F3_per_layer_adaptive_lfu_0_2_4_6_8`** | Offline replay (`3×` det.) | `5,825` (`+290`) | `20.23%` (`+1.01`) | `22,975` (`+1.25%`) | `17,476` | `4,350` | `2,197 / 2,037 / 20,778` (`90.44%`) |
| **`Comb17_hybrid_lfu_fcap4_below8_lru_at_8`** | Offline replay (`3×` det.) | **`6,526` (`+991`)** | **`22.66%` (`+3.44`)** | **`22,274` (`+4.26%`)** | **`16,775`** | `6,912` | **`6,929 / 6,769 / 15,345`** (`68.89%`) |
| *`Belady_MIN_OPT`* | *Theoretical upper bound* | *`10,522` (`+4,987`)* | *`36.53%` (`+17.31`)* | *`18,278` (`+21.44%`)* | *`12,779`* | *—* | *`18,278 / 18,118 / 0`* |

---

## 5. Robustness & Regression Analysis

1. **Consistent Gains Across All Available Workloads & Horizons:**
   - `Comb17` beats both `S4_A` and `F3` across **both** prompts (`+6.78 pp` / `-8.34%` misses on `Hello world!`; `+3.44 pp` / `-4.26%` misses on `long90`) and in **every temporal frame window** (`reference_hello29`: `23.56% / 30.03% / 22.78%` vs. `S4_A` `17.59% / 24.31% / 13.92%`; `long90`: `23.72% / 22.35% / 21.91%` vs. `S4_A` `17.42% / 20.05% / 20.19%`).
   - All `3×` repeated replays produced bit-exact identical hit, miss, eviction, per-layer, and per-frame outputs (`deterministic_3x_exact = True`). Cache capacity stays strictly capped at `160` slots (`480.12 MiB` VRAM pool; `0 MiB` extra VRAM).
2. **Identified Mechanistic Trade-Offs (No Unexplained Regressions):**
   - **Intentional shallow-layer forfeiture (`L00–L15`):** Allocating `0` slots to `L00–L07` and `2` to `L08–L15` drops shallow hit rate (`Hello world!`: `L00–L07` `1.67% -> 0.00%` [`-31` hits], `L08–L15` `9.00% -> 6.84%` [`-40`]; `long90`: `0.80% -> 0.00%` [`-46`], `7.74% -> 5.61%` [`-123`]), while `L16–L39` gains `+700` (`Hello`) and `+1,160` (`long90`) — notably **`L32–L39` jumps from `32.49% -> 60.61%` (`Hello`) and `37.41% -> 55.19%` (`long90`)**.
   - **`2.18×` higher eviction / D2D admission copy rate on `long90`:** Because `L32–L39` uses unfiltered `LRU` (`q = 8`), `Comb17` performs `6,769` evictions (`+118.1%` vs. `S4_A`'s `3,103`), and reloads after eviction rise from `5,856 -> 6,912` (`+18.0%`), whereas `F3` achieves `+290` hits with `-34.3%` fewer evictions (`2,037`). In any future runtime test, D2D `copy_` overhead on `copy_stream` must be verified against miss reduction (`-991` SSD/H2D reads).
   - **Diminishing late-window margin on long horizon (`long90`):** Margin over `S4_A` narrows from `+6.30 pp` (`F00–F29`) to `+2.30 pp` (`F30–F59`) and `+1.72 pp` (`F60–F89`) because `S4_A` converges slowly toward hot steady experts over `90` frames, whereas `Comb17` adapts early.

---

## 6. Final Decision & Recommended Next Experiment

**Decision:** **`ROBUST POLICY CANDIDATE`**

**Justification per Section 6 Criteria:** `Comb17_hybrid_lfu_fcap4_below8_lru_at_8` demonstrates `100%` deterministic replay invariance, consistent miss reductions across both available real workloads (`-8.34%` on `29`-frame `Hello world!` and `-4.26%` on `62`-row/`90`-frame `long90`, winning all frame windows), no unexplained regressions, exact fixed `cache_cap=160` (`480.12 MiB`) footprint, and zero production modifications. *(Explicit caveats: distinct 2nd short-prompt and sequential multi-prompt expert traces are unavailable on disk; no E2E latency gain is claimed here.)*

**Recommended Next Experiment (`Experiment 22.4` — Do Not Start Automatically):**
- Build an **isolated, non-production subclass prototype** (`Exp22HybridCacheEngine(PromotedDrama3Engine)`) implementing `Comb17` (`q = [0]*8 + [2]*8 + [4]*8 + [6]*8 + [8]*8`, `LFU(fcap=4, reset_pf)` below `8`, `LRU` at `8`, keeping `cache_cap = 160` = `480.12 MiB` untouched), run token/WAV parity & D2D copy-stream overhead checks across `Hello world!`, `long90`, an additional short prompt, and a two-prompt sequential cache-warmed session, while leaving production `S4_A` completely untouched.
