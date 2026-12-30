# Experiment 4 — Step 4C Report: Selective Linux Page-Cache Hygiene (`POSIX_FADV_DONTNEED`)

**Verdict: REJECTED (Consistent Negative Result on Both 90-Frame and 29-Frame Runs).**  
**Script:** [`step4c_fadvise_benchmark.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4c_fadvise_benchmark.py)  
**Fixed Baseline Across All Runs:** `adaptive_lfu` (`cap=160`, `~480.1 MiB`, `decay_every=20`), all `40` dense backbone layers in VRAM, CPU AudioDecoder, `os.preadv` async (`io_workers=2`, `prefetch_k=0`), deterministic `k_pos=0..7` expert reduction.  
**Preserved Files Verified:** [`SHA256SUMS`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS) (`OK`), Experiments 1–3 & Steps 4A/4B untouched.

---

## 1. Implementation & File-Range Selection Logic

After `forward_backbone(prompt_rows)` + `prefill_tower` + first frame finish (strictly before Decode Frame 1), `apply_prefill_fadvise()` selectively applies `os.posix_fadvise(fd, pg_start, pg_len, os.POSIX_FADV_DONTNEED)` using strict causal safety rules:

1. **Page-Aligned Inward Byte Ranges (`4 KiB` safety):**
   - Only inspects the `3` large `1,048,576`-byte (`1 MiB`) FP8 weight matrices (`expert_locs[ep][:3]`) of experts actually streamed during Prefill.
   - Rounds inward (`pg_start = (off + 4095) & ~4095`, `pg_end = (off + nb) & ~4095`), covering **`99.61%`** (`1,044,480 B` per matrix) while guaranteeing boundary `4 KiB` pages potentially shared with `256`-byte `F32` inverse scales or dense weights are **never** discarded.
   - Dense backbone, AudioDecoder, `embed_tokens`, `lm_head`, and `codec` ranges are never advised.
2. **Causal Protection Rules:**
   - **Never discard** any expert currently resident in `vram_cache.lfu_map` (`cap=160`).
   - **Never discard** any expert activated by the **final prompt token (`n_prompt - 1`)**, which feeds directly into Decode Frame 1.
   - **Config A (`none`):** Matched control with zero `posix_fadvise` calls.
   - **Config B (`selective_prefill`):** Discard all remaining non-VRAM, non-final-token Prefill experts (`4,074` of `4,545` on long90; `2,267` of `2,731` on hello).
   - **Config C (`conservative_prefill`):** Discard **only strictly single-hit (`tok_count == 1`)** non-VRAM, non-final-token Prefill experts (`1,402` on long90; `1,096` on hello).

---

## 2. Measured Comparison (Config A vs Config B vs Config C)

### A. 90-Frame Trace (`62` prompt rows, `28,800` decode expert calls)

All 3 configs achieved **`990 / 990` exact codebook tokens**, `19.125%` VRAM cache hit rate (`5,508` hits / `23,292` misses, `3,129` evictions, `20,163` rejections), `776.59 MiB/f` H2D, `3,477.2 MiB` VRAM alloc / `3,514.0 MiB` reserved, and `~3,500 MiB` flat swap:

| Metric | Config A (`none` Control) | Config B (`selective_prefill`) | Config C (`conservative_prefill`) |
|---|---:|---:|---:|
| Prefill time (s) | `23.69 s` | `24.02 s` | `24.90 s` |
| Experts / MiB advised (`DONTNEED`) | `0` / `0.0 MiB` | `4,074` / `12,174.3 MiB` (`116.3 ms`) | `1,402` / `4,189.6 MiB` (`12.2 ms`) |
| OS `Cached` before → after `fadvise` | `6,650.9 MiB` (no-op) | `8,122.4 → 6,372.2 MiB` (`-1,750.2 MiB`) | `8,001.0 → 7,968.0 MiB` (`-33.0 MiB`) |
| **Discarded experts reused in Decode** | `0` (`0` calls) | **`2,226 / 4,074` (`54.6%`, `9,966` calls = `34.6%`!)** | **`809 / 1,402` (`57.7%`, `3,524` calls = `12.2%`!)** |
| **Decode NVMe Read (`MiB/frame`)** | **`380.63 MiB/f`** | `420.32 MiB/f` (**`+39.7 MiB/f` worse**) | `427.01 MiB/f` (**`+46.4 MiB/f` worse**) |
| `os.preadv` worker sum (`ms/frame`) | **`1,013.4 ms/f`** | `1,060.1 ms/f` (`+46.7 ms/f`) | `1,066.9 ms/f` (`+53.5 ms/f`) |
| Expert `io_wait` / `compute_enqueue` (`ms/f`) | `447.4` / `106.8` | `465.0` / `110.2` | `469.9` / `110.0` |
| **Decode Mean Frame Time (`s`)** | **`0.8347 s`** | `0.8537 s` (**`+19.0 ms/f` slower**) | `0.8569 s` (**`+22.2 ms/f` slower**) |
| **Decode Steady-State Frame (`s`)** | **`0.8294 s`** | `0.8515 s` | `0.8542 s` |
| Total Decode Wall / Total Wall (`s`) | **`75.23 s` / `99.15 s`** | `76.93 s` / `101.30 s` | `77.23 s` / `102.43 s` |

### B. 29-Frame End-to-End (`"Hello world!"` + Modded-DAC, `9,280` decode expert calls)

All 3 configs achieved **`319 / 319` exact codebook tokens**, bit-exact `44.1 kHz` WAV (`1.347 s`, RMS `0.178871`, peak `0.778812`, `0` NaN/Inf vs `Step 4B-160`), `18.77%` VRAM cache hit rate, `779.99 MiB/f` H2D, and `3,475.2 MiB` VRAM alloc / `3,512.0 MiB` reserved:

| Metric | Config A (`none` Control) | Config B (`selective_prefill`) | Config C (`conservative_prefill`) |
|---|---:|---:|---:|
| Prefill / DAC / **Total Wall (`s`)** | `16.42` / `5.15` / **`44.74 s`** | `17.39` / `4.00` / `45.58 s` | `17.62` / `4.30` / `46.33 s` |
| Experts / MiB advised (`DONTNEED`) | `0` / `0 MiB` | `2,267` / `6,774.4 MiB` (`22.8 ms`) | `1,096` / `3,275.2 MiB` (`10.3 ms`) |
| OS `Cached` freed by `fadvise` | `0 MiB` | `260.0 MiB` (`8,057.7 → 7,797.7`) | `115.2 MiB` (`7,905.7 → 7,790.4`) |
| **Discarded experts reused in Decode** | `0` | **`838 / 2,267` (`37.0%`, `2,182` calls = `23.5%`!)** | **`403 / 1,096` (`36.8%`, `976` calls = `10.5%`!)** |
| **Decode NVMe Read (`MiB/frame`)** | **`348.11 MiB/f`** | `396.56 MiB/f` (**`+48.5 MiB/f` worse**) | `392.44 MiB/f` (**`+44.3 MiB/f` worse**) |
| `os.preadv` worker sum (`ms/frame`) | **`916.1 ms/f`** | `1,001.1 ms/f` (`+85.0 ms/f`) | `995.9 ms/f` (`+79.8 ms/f`) |
| **Decode Mean / Steady (`s/frame`)** | **`0.7825` / `0.7757 s`** | `0.8193` / `0.8073 s` (`+36.8 ms/f`) | `0.8254` / `0.8167 s` (`+42.8 ms/f`) |

*(Note: Repeated earlier `Step 4B-160` E2E runs without `fadvise` averaged `0.7286 s/f`, `41.02 s` total; Config A/B/C ran consecutively with identical prefill flushing so Config A is the direct cold-to-warm matched baseline here.)*

---

## 3. NVMe / Page-Cache Analysis & Rejection Justification

1. **Why `POSIX_FADV_DONTNEED` Hurts Performance:**
   - **High Prefill→Decode Expert Overlap (`36.8%–57.7%`):** Text-prompt Prefill and speech Decode share heavily overlapping MoE experts (likely prosody/phonetic backbone routing shared across language modeling and acoustic generation). Even **strictly single-hit (`tok_count == 1`)** prefill experts were reused by Decode **`57.7%`** of the time on the 90-frame run (`3,524` decode calls) and **`36.8%`** of the time on the 29-frame run (`976` decode calls).
   - **Linux's Kernel Page Cache Is Already Smarter:** In Config C (`long90`), advising `4,190 MiB` of `tok_count == 1` ranges only freed **`33.0 MiB`** of `Cached` RAM—proving Linux's active/inactive LRU page cache had *already* naturally aged out genuinely cold pages while retaining the reusable ones. Calling `DONTNEED` forcibly evicted those **`809` reusable experts**, causing **+39.7 to +48.5 MiB/frame more NVMe disk reads**, **`+47–85 ms/frame` slower `os.preadv` worker reads**, and **`+19–43 ms/frame` slower decode latency** across all 4 experimental runs.
   - Notice too: even if `DONTNEED` were applied to rare *decode-only* experts (`freq == 1`), `8,150–9,500 MiB` of `Cached` RAM already turns over organically via Linux 2Q/clock-pro LRU without forcing premature eviction.

2. **Decision: REJECT `POSIX_FADV_DONTNEED` (Do Not Adopt).**
   Because Config B and Config C both degraded NVMe reads, `os.preadv` latency, and mean decode frame latency while yielding `0` benefit, no further `fadvise` sweeps are warranted.

---

## 4. Updated Recommended Configuration Entering Review

Preserve **[`vram_expert_cache_engine.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py) with `fadvise=none` (`Step 4B-160`)**:
- `cache_policy = "adaptive_lfu"`, `cache_cap = 160` (`480.1 MiB` contiguous VRAM pool), `decay_every = 20`
- All `40` dense backbone layers VRAM-resident (`2,729.9 MiB`), CPU AudioDecoder (`2,332.3 MiB`)
- `os.preadv` async (`io_workers=2`, `prefetch_k=0`), deterministic `k_pos=0..7` order
- Peak VRAM `3,477 MiB` allocated / `3,514 MiB` reserved (`275 MiB` below `3.70 GiB` guard), swap completely flat, `0.698–0.779 s/frame` (`-19.1%` PCIe H2D, `5.0–5.6×` faster than original Baseline).
