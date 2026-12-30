# Experiment 4 Phase 1 Investigation: Expert Data Movement & Residency Analysis

**Investigation Only — No Optimization Experiments Launched Yet.**  
**Reference Baseline:** Experiment 3 **Step 3D-A (`eager_no_where`)** (`0.753 s/frame` mean on 29-frame `"Hello world!"`, `42.02 s` total, `960.2 MiB/frame` PCIe H2D)  
**Collected Artifacts:**
- Long-trace & stage profiler: [`trace_and_profile_path.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/trace_and_profile_path.py)
- Raw 90-frame routing trace (`[90, 40, 8]`): [`long_routing_trace.pt`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/long_routing_trace.pt)
- Per-frame data-path telemetry: [`phase1_path_profile.json`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/phase1_path_profile.json)
- Cache simulation script & output: [`analyze_trace_and_caches.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/analyze_trace_and_caches.py), [`phase1_trace_analysis.json`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/phase1_trace_analysis.json)

---

## 1. Complete Expert Data-Path Profile (90-Frame Long Trace on Step 3D-A)

Prompt: `47`-token multi-sentence prompt (`prefill = 23.68 s`), generating `90` steady frames (`28,800` expert selections total).

| Data-Path Stage / Resource Metric | Mean / Frame (`90` frames) | Notes & Physical Cause |
|---|---:|---|
| Total Decode Frame Time (`frame_s`) | **`0.8926 s`** (`steady 0.8905 s`) | Slows from `0.753 s` (short 29-frame clip) as OS cache fills on longer clips (`0.736–1.078 s/f`) |
| **PCIe H2D Volume (`h2d_mib`)** | **`960.24 MiB/frame`** | `320` experts × `3.0007 MiB`; **100% ephemeral** (`2` GPU ping-pong slots overwrite every expert) |
| **NVMe Actual Disk Read (`nvme_read_mib`)** | **`393.62 MiB/frame`** (`268–587 MiB`) | `41.0%` cold NVMe misses (`~131` experts/frame miss Linux page cache) |
| **Linux OS Page-Cache Hit Rate (`os_cache_hit_est_pct`)** | **`59.01%`** (`~566.6 MiB/frame`) | Served from Linux `Cached` RAM (`9,505 MiB`) via `os.preadv` without touching NVMe |
| Worker `os.preadv` Sum (`2` threads) | `1,041.5 ms` sum (`~521 ms/thread`) | Includes both NVMe cold reads (`~394 MiB`) and kernel page-cache copies (`~567 MiB` → pinned RAM) |
| GPU `copy_stream` H2D Sum (CUDA Events) | `571.1 ms` | `960.2 MiB / 2.52 GB/s = 381 ms` raw PCIe DMA + inter-slot compute-wait gaps |
| GPU Expert Compute Sum (CUDA Events) | `579.0 ms` | Includes `default_stream` waiting on `slot_copy_done` (`~99 ms` active GPU work + H2D stalls) |
| Backbone Dense Compute (`40` layers in VRAM) | `66.8 ms` | `2,729.9 MiB` resident in VRAM (`0` PCIe traffic) |
| AudioDecoder CPU (`13` layers) | `108.7 ms` | `2,332.3 MiB` resident in CPU RAM |
| Memory Health (90-frame peak / mean) | VRAM `2,997.1 MiB` / RSS `4,048 MiB` / Avail `9,312 MiB` / **Swap `3,547 MiB` (0 growth)** | **`~894 MiB` VRAM** unused out of `3,891 MiB` free before decode (`4,096 MiB` total)! |

### Why Step 3D-A Still Transfers `960.24 MiB/frame` to VRAM
- `Step 3D-A` keeps **zero MoE experts resident in VRAM across frames** (`gpu_slots` holds only `2` temporary `3.00 MiB` buffers overwritten after each layer's 8 experts).
- Even when an expert was used **on the immediately preceding frame** (`t-1`) and sits hot in Linux's `9.5 GiB` `Cached` RAM, `Step 3D-A` still executes:
  `Linux page cache → os.preadv memcpy into 3 MiB pinned RAM → PCIe Gen3 x4 H2D DMA (`2.52 GB/s`) → GPU ping-pong slot`.
- Meanwhile, **`~894 MiB` of VRAM (`3,891 - 2,997 MiB`) sits completely unused** during decode (Modded-DAC only needs VRAM *after* decode finishes and VRAM weights are released).

---

## 2. Long-Trace Expert Reuse & Layer-Skew Findings (`90` Frames = `28,800` Selections)

1. **Temporal Reuse & Working-Set Growth:**
   - Adjacent-frame overlap (`|E_t ∩ E_{t-1}| / 8`): **`31.84%`**
   - 4-frame sliding window overlap: **`45.66%`**
   - 8-frame sliding window overlap: **`55.98%`**
   - Unique experts visited (out of `10,240` total across 40 layers):
     - Frame 1: `320` (`3.1%`) → Frame 10: `1,627` (`15.9%`) → Frame 30: `3,520` (`34.4%`, `~10.3 GiB`) → Frame 50: `4,482` (`43.8%`, `~13.1 GiB`) → Frame 90: **`5,499` (`53.7%`, `~16.1 GiB`)**.
   - **Critical OS Page-Cache Consequence:** Once a clip exceeds `~25–30` frames (plus `~10.8 GiB` prefill prompt reads), total touched experts (`16.1 GiB` + prefill) **exceeds** Linux's `~9.5 GiB` `Cached` RAM, causing `41%` (`393.6 MiB/frame`) NVMe cache misses!

2. **Severe Depth-Dependent Layer Skew (Early vs. Deep Layers):**
   - Average `DeltaNet (30L)` top-16 coverage = `42.53%`, `GQA (10L)` = `42.81%` (almost identical by attention type), **HOWEVER skewness varies hugely by layer depth**:
     - **Uniform Early Layers (`0..4`):** `199–220` unique experts/layer out of `256`; top-8 cover only **`8.9%–11.5%`**, top-16 cover **`16.1%–19.9%`**.
     - **Middle Layers (`8..24`):** `115–162` unique experts; top-8 cover **`20.4%–39.3%`**, top-16 cover **`33.3%–52.5%`**.
     - **Hyper-Skewed Deep Layers (`26..36`):** Only **`68–91`** unique experts/layer across all 90 frames! Top-8 cover **`50.0%–61.3%`** (`~4–5` of `8` per frame!), top-16 cover **`66.0%–77.1%`**, and top-32 cover **`81.9%–90.8%`** (Layer 30: `68` unique, `61.25%` top-8, `77.08%` top-16, `90.83%` top-32!).

---

## 3. Trace-Driven Offline VRAM Cache Simulations

Evaluated across `28,800` expert requests on the real 90-frame trace (`1` FP8 expert = `3.0007 MiB` VRAM, scales included):

| Expert VRAM Budget (`cap`) | Cache VRAM (`MiB`) | Total Decode VRAM (`MiB`) & Dense Impact | Global LRU Hit Rate | **Global Adaptive LFU (Decay + Admission Guard) Hit Rate** | Per-Layer Uniform LFU | Static Oracle Top-K Ceiling | Est. PCIe H2D Saved (`AdptLFU`) |
|---:|---:|---|---:|---:|---:|---:|---:|
| **`160` experts** | `480.1` | `~3,477 MiB` (**`0` dense displaced**, `~414 MiB` free) | **`0.00%`** (`28,640` evict) | **`19.18%`** (`3,113` evict) | `16.71%` | `21.26%` | **`-184.2 MiB/frame`** |
| **`200` experts** | `600.1` | `~3,597 MiB` (**`0` dense displaced**, `~294 MiB` free) | **`0.00%`** (`28,600` evict) | **`21.67%`** (`3,549` evict) | `19.30%` | `23.90%` | **`-208.1 MiB/frame`** |
| `320` experts | `960.2` | `~3,957 MiB` (would need ~`6` dense layers `~410 MiB` → CPU) | `23.57%` (`21,693` evict) | **`27.73%`** (`5,001` evict) | `25.51%` | `30.58%` | `-266.3 MiB/frame` |
| `500` experts | `1,500.4` | Needs `~14` dense layers (`~955 MiB`) → CPU (`+~26 ms` CPU) | `31.98%` | **`34.92%`** (`6,589` evict) | `31.77%` | `38.57%` | `-335.3 MiB/frame` |
| `800` experts | `2,400.6` | Needs `~28` dense layers (`~1,910 MiB`) → CPU (`+~53 ms` CPU) | `41.01%` | **`43.40%`** (`8,457` evict) | `41.59%` | `48.85%` | `-416.7 MiB/frame` |

### Critical Findings from the Simulation Table
1. **Standard Global LRU fails completely (`0.00%`) at `cap <= 200`!** Because every single decode frame sweeps `320 > 200` experts across 40 layers, LRU evicts every entry before the next frame revisits that layer (100% scan thrashing).
2. **Global Adaptive LFU (Admission Guard + Periodic Frequency Decay) achieves `19.18%–21.67%` (`90%` of Static Oracle!) with ZERO dense-layer displacement** — and beats `Per-Layer Uniform LFU` (`16.71%–19.30%`) because it naturally allocates VRAM slots to hyper-skewed deep layers (`26..36`) instead of flat early layers (`0..4`).
3. **Note on Prefill Warmup Advantage:** When prefill (`24–47` prompt tokens) populates the frequency table *before* decode Frame 1 begins, the VRAM cache starts Frame 1 already warmed with true hot experts!

---

## 4. Comparison of Phase 2 Candidate Approaches

| Candidate | Mechanism | VRAM / RAM Impact | Expected Benefit | Risks / Limitations |
|---|---|---|---|---|
| **A. Selective VRAM Expert Cache — LRU Baseline (Control)** | Keep `160–200` experts in VRAM using LRU | `+480–600 MiB` VRAM, `0` RAM/swap | Expected `0%` hit rate (proves scan thrashing control) | Scan thrashing below `320` slots |
| **B. Adaptive Frequency-Guarded VRAM Expert Cache (Zero Dense Displacement)** | Global LFU-decay + admission guard in `~480–600 MiB` unused VRAM (`cap=160..200`), keeping all `40` dense layers in VRAM | `~3.48–3.60 GiB` peak VRAM (`0` RAM/swap increase) | **`19%–22%`** hit rate → **`-184 to -208 MiB/f` PCIe**, **`-184 to -208 MiB/f` `preadv`**, **`~15–20%` decode speedup**, `0` dense displacement risk | Must ensure total VRAM reserved stays strictly `< 3.70 GiB` (no driver/system shared-RAM spill!) |
| **C. Shallow-Dense-Displacement VRAM Expansion (`Fiddler` + Deep Expert Residency)** | Move `~8–14` shallow dense layers (`0..13`, flattest `~17%` expert reuse!) or only their `F.linear` projections (`~550–950 MiB`) to CPU (`36.3 GB/s`) → expand Adaptive VRAM expert cache from `200` → `380–500` slots | Net VRAM stays `~3.5 GiB`; `+550–950 MiB` CPU RAM (still `>8 GiB` free!) | **`~30%–35%`** hit rate → **`-288 to -335 MiB/f` PCIe & `preadv`**, minus `+15–26 ms` CPU linear time | Risk of CPU/GPU activation sync latency across `8–14` layers if done naively; test **only after** Candidate B establishes the zero-displacement baseline |
| **D. OS Page-Cache Hygiene (`posix_fadvise` on Prefill / Cold Misses)** | Call `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` after reading single-use prefill experts so `10.8 GiB` prompt reads don't evict hot decode experts from Linux's `9.5 GiB` `Cached` RAM | `0` extra VRAM, `0` extra RAM, `0` swap | Lower `nvme_read_mib` (`393 MiB/f` → lower cold misses) on long 50–100+ frame runs without any Python cache swap risk | Small syscall overhead; could backfire if prefill-to-decode expert overlap is high (measure!) |

---

## 5. Reproducible Phase 2 Benchmark Plan (One Variable at a Time)

All Phase 2 experiments will be built in `experiments/optimization/data_movement/` wrapping/extending `Step 3D-A` (`eager_no_where`, `io_workers=2`, `prefetch_k=0`), preserving `src/inference.py` and Experiments 1–3 untouched, tested on both short `"Hello world!"` (`29` frames + DAC, matching Step 3D-A reference `0.753 s/f`, `42.02 s`) and long multi-sentence `90`-frame trace (`0.893 s/f` baseline):

1. **Exp 4 Step 4A (Negative Control — `cap=160` Global LRU VRAM Cache, `480 MiB`):** Verify empirically that naive LRU gets `~0%` hits and no speedup, confirming trace simulator prediction.
2. **Exp 4 Step 4B (Candidate B — `cap=160` & `cap=200` Adaptive LFU-Decay VRAM Cache, `0` dense displacement):** Measure actual cache hit rate, eviction count, `h2d_mib/f`, `nvme_read_mib/f`, `peak_vram_reserved` (`must stay < 3.70 GiB`), swap, and greedy + E2E DAC parity (`0.0` hidden diff expected since weights are bit-identical FP8 tensors in VRAM!).
3. **Exp 4 Step 4C (Candidate D — Prefill `POSIX_FADV_DONTNEED` OS Page-Cache Hygiene):** Single variable toggled atop winning `4B`, measured specifically on the **long 90-frame prompt** where OS cache thrashing (`394 MiB/f` NVMe) occurs.
4. **Exp 4 Step 4D (Candidate C — Shallow-Layer Dense Displacement + Expanded Adaptive VRAM Expert Cache, `e.g. cap=380–480`):** Only if `4B` runs cleanly with safe VRAM margin; offload first `K` shallow layers' linear weights (`~68 MiB/layer`) to CPU `BF16` GEMV to expand VRAM expert budget from `200 → 380–480`, measuring net speedup (`saved H2D/preadv` minus `CPU linear overhead`) + numerical parity.
