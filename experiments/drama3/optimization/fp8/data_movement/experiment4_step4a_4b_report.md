# Experiment 4 Phase 2 (Steps 4A & 4B) Report: Selective VRAM Expert Caching

**Engine:** [`vram_expert_cache_engine.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py) (extends Step 3D-A; **all 40 dense backbone layers remain VRAM-resident**, 0 dense CPU displacement)  
**Scope Executed:** Strictly **Step 4A (Global LRU control, `cap=160`)** and **Step 4B (Adaptive Global LFU with admission guard + `decay_every=20`, `cap=160` and `cap=200`)** + matched `cap=0` (`none`) controls. **Steps 4C & 4D not started.**  
**Preserved Files Verified:** [`SHA256SUMS`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS) (`OK`), Experiments 1–3 untouched.

---

## 1. Implementation & Experimental Controls

1. **Zero-Fragmentation Contiguous VRAM Pool:** Pre-allocates `[cap, 3_146_496]` `uint8` (`480.1 MiB` for `cap=160`; `600.1 MiB` for `cap=200`), avoiding CUDA caching-allocator fragmentation and enforcing a hard guard (`reserved < 3,788.8 MiB` = `3.70 GiB`).
2. **Exact Byte Preservation Verified:** Direct `uint8` comparison across all 6 tensors (`gw, uw, dw, gs, us, ds`) after admit + lookup returned `0` byte differences.
3. **Cache-Invariant Deterministic Reduction Order:** Cached hits run asynchronously while misses load via `os.preadv` on 2 background threads; each expert writes to `exp_slots_buf[k_pos]` (`k_pos=0..7`) before sequential reduction, guaranteeing **`0` trajectory drift (`990/990` and `319/319` identical codebooks across every policy)**.
4. **Online Policy & Prefill Warmup Disclosure:**
   - Strictly online (`<= current` step knowledge only; zero future routing oracle).
   - **Prefill warms the cache:** Prefill (`62` rows on long90; `24` rows on hello) updates LRU/LFU and populates `160` / `200` slots before decode begins. Because prefill sees each `(lid, eid)` once per chunk (`freq=1`), prefill hit rate was `0.0%` (`4,345–4,385` evictions long90; `2,531–2,571` evictions hello), leaving the warmed cache populated cleanly at Decode Frame 1 while **Decode stats are reset and measured strictly separately**.
5. **Initial Bug Caught & Fixed During 4B:** Early `Step 4B-160` (`step4b_lfu160_long90`, before patch) scanned all 160 LFU keys via Python `min()` on every miss (`+22 ms` enqueue overhead, `0.819 s/f`) and changed `exp_acc` summation order (`5/90` col0 matches). Adding an `O(1)` cached min-victim fast-reject (`self._min_victim`) and `exp_slots_buf[k_pos]` resolved both issues completely (`990/990` exact parity, `101.9 ms/f` enqueue).

---

## 2. Measured Results — 90-Frame Long Trace (`62` prompt rows, `28,800` expert requests)

All 4 runs produced **bit-exact `990 / 990` (`90 / 90` frames)** identical tokens and ran at virtually identical `~323–346 MiB/f` cold NVMe traffic:

| Config | Cache Hits / Misses | Decode Hit Rate | Evictions / Rejections | Mean Frame (s) | Steady Frame (s) | Prefill (s) | Decode Total (s) | Total (s) | H2D / Frame (`MiB`) | NVMe / Frame (`MiB`) | `io_wait` / `enqueue` (`ms/f`) | VRAM Alloc / Reserved (`MiB`) | RSS / Min Avail / Swap (`MiB`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`Ctrl none` (`cap=0`)** | `0 / 28,800` | `0.00%` | `0 / 0` | `0.8400` | `0.8411` | `23.15` | `75.70` | `99.11` | `960.24` | `344.84` | `404.2` / `105.7` | `2,997.1` / `3,032` | `4,051` / `9,176` / `3,486` |
| **Step 4A (`lru cap=160`)** | `0 / 28,800` | **`0.00%`** | `28,800 / 0` | `0.8291` | `0.8267` | `24.53` | `74.72` | `99.55` | `960.24` | `323.16` | `384.5` / `112.1` | `3,475.8` / `3,516` | `4,055` / `9,150` / `3,530` |
| **Step 4B (`lfu cap=160`)** | `5,508 / 23,292` | **`19.13%`** (`19.18%` sim) | `3,129 / 20,163` | **`0.7792`** | **`0.7790`** | `23.71` | **`70.23`** | **`94.17`** | **`776.59`** (`-19.1%`) | `345.87` | `390.0` / `101.9` | `3,477.2` / **`3,514`** | `4,054` / `9,165` / `3,507` |
| **Step 4B (`lfu cap=200`)** | `6,232 / 22,568` | **`21.64%`** (`21.67%` sim) | `3,589 / 18,979` | `0.7827` | `0.7826` | `23.69` | `70.55` | `94.51` | **`752.45`** (`-21.6%`) | `344.21` | `386.1` / `108.2` | `3,597.2` / **`3,634`** | `4,052` / `9,164` / `3,505` |

---

## 3. Measured Results — 29-Frame End-to-End (`"Hello world!"` + Modded-DAC, `9,280` expert requests)

All runs generated **`29` frames (EOS `248046`)**, **`319 / 319` identical codebooks**, and **bit-exact (`max_diff = 0.0`, `np.array_equal = True`) 44.1 kHz WAV** (`1.347 s`, RMS `0.178871`, peak `0.778812`, zero NaN/Inf) vs `Step 3D-A`:

| Config | Decode Hit Rate | Evict / Reject | Mean Frame (s) | Steady Frame (s) | Prefill (s) | DAC (s) | Total (s) | H2D / Frame (`MiB`) | NVMe / Frame (`MiB`) | `io_wait` / `enqueue` (`ms/f`) | VRAM Alloc / Res (`MiB`) | Swap (`MiB`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| **Step 3D-A (orig, hot OS cache)** | `0.00%` | `0 / 0` | `0.7528` | `0.7539` | `14.39` | `5.42` | `42.02` | `960.24` | `250.84` | `331.3` / `99.7` | `2,993.4` / `3,030` | `3,593` |
| **Matched `Ctrl none` (`cap=0`)** | `0.00%` | `0 / 0` | `0.8138` | `0.8114` | `15.86` | `4.24` | `44.11` | `960.24` | `329.89` | `395.7` / `102.9` | `2,995.1` / `3,030` | `3,486` |
| **Step 4A (`lru cap=160`)** | **`0.00%`** | `9,280 / 0` | `0.8257` | `0.8229` | `15.74` | `5.24` | `45.33` | `960.24` | `329.71` | `393.5` / `113.6` | `3,473.5` / `3,512` | `3,530` |
| **Step 4B-160 (Run 1)** | **`18.77%`** (`1,742`) | `1,578 / 5,960` | **`0.6983`** | **`0.6951`** | `14.71` | `4.03` | **`39.37`** | **`779.99`** | `325.39` | `375.8` / `84.1` | `3,475.2` / `3,512` | `3,507` |
| **Step 4B-160 (Run 2 repeat)** | **`18.77%`** (`1,742`) | `1,578 / 5,960` | `0.7590` | `0.7529` | `15.82` | `4.36` | `42.67` | **`779.99`** | `321.67` | `365.7` / `107.4` | `3,475.2` / `3,512` | `3,486` |
| **Step 4B-200** | **`21.57%`** (`2,002`) | `1,786 / 5,492` | `0.7486` | `0.7431` | `15.84` | `4.23` | `42.21` | **`753.08`** | `319.84` | `363.0` / `107.4` | `3,595.3` / `3,632` | `3,504` |

*(Across two matched `Step 4B-160` repeats: mean `0.7286 s/f`, `41.02 s` total vs matched `Ctrl none` `0.8138 s/f`, `44.11 s`.)*

---

## 4. Does Real Inference Confirm the Investigation? — Key Conclusions

1. **Simulation Accuracy Confirmed to `< 0.06%`:**
   - **Step 4A (`LRU cap=160`)** produced **`0.00%` hits** (`28,800 / 28,800` evictions on 90f; `9,280 / 9,280` on 29f), confirming 100% scan thrashing and performing `+11.9 ms/f` slower than `cap=0` on E2E.
   - **Step 4B (`Adaptive LFU`)** achieved **`19.13%`** at `cap=160` (vs `19.18%` simulated) and **`21.64%`** at `cap=200` (vs `21.67%` simulated), eliminating **`-183.6` to `-207.8 MiB/frame`** of PCIe H2D transfers.

2. **Real End-to-End Speedup Verified (With Honest Bottleneck Context):**
   - On the **90-frame trace** at matched NVMe disk reads (`344.2–345.9 MiB/f`), `Step 4B-160` improved real decode latency from **`0.8400 s/f → 0.7792 s/f`** (**`-60.8 ms/f`**, **`-7.24%`**; `-5.4 s` decode wall time), and `Step 4B-200` achieved **`0.7827 s/f`** (**`-6.82%`**).
   - On **29-frame E2E `"Hello world!"`** at matched NVMe (`320–330 MiB/f`), `Step 4B-160` averaged **`0.7286 s/f` (`41.02 s` total; best run `0.698 s/f`, `39.37 s`)** vs matched `cap=0` control **`0.8138 s/f` (`44.11 s`)** (**`-10.5%` decode latency**) and `Step 4A LRU` **`0.8257 s/f` (`45.33 s`)** (**`-11.8%`**).
   - **Why `cap=160` matched/beat `cap=200` (`0.779s` vs `0.783s` long):** Both leave **`~344 MiB/f` of cold NVMe misses (`~386–390 ms` `expert_io_wait`)** on the critical path while `cap=200` saves only `+24 MiB/f` H2D (`~9.5 ms`) at higher eviction/lookup pressure and `120 MiB` tighter VRAM (`3,634` vs `3,514 MiB` reserved). `cap=160` provides the best latency and **`275 MiB` safety headroom below the 3.70 GiB limit** with **zero swap growth**.

3. **Why Speedup Was `~7–11%` Rather Than `~19–22%`:**
   - VRAM caching removes hot experts that were **already in Linux `Cached` RAM** (eliminating `os.preadv` memcpy + `2.52 GB/s` PCIe H2D = `-60` to `-85 ms/f`), while the remaining **`320–346 MiB/frame` of cold NVMe disk misses (`~365–390 ms`)** remain uncached on SSD. Addressing cold NVMe eviction (`Step 4C`: `POSIX_FADV_DONTNEED` on prefill reads) and/or expanding VRAM expert capacity (`Step 4D`: shallow dense displacement) directly targets that remaining bottleneck.
