# Phase 4: Prioritized Optimization Roadmap & Experiment Plan

**Goal:** Accelerate Drama 3 decoding on RTX 3050 4GB + 15 GiB RAM + 1.5 GB/s NVMe SSD from **`3.67–5.37 s/frame`** down toward **`~0.4–0.9 s/frame`** (targeting `4×–10×` speedup) while maintaining **exact mathematical equivalence** (zero quality loss, identical deterministic outputs given identical seeds/sampling).

---

## 1. Fundamental Hardware Bottleneck Budget

From Phase 3 profiling ([`baseline_performance_profile.md`](file:///home/kali/Desktop/Drama3-AirLLM/research/baseline_performance_profile.md)):
- **NVMe SSD ceiling:** `~1.5 GB/s` (`960 MiB` cold experts/frame = `~640 ms` if 0% cached; `~250–350 ms` at `50–70%` cache hit rate).
- **PCIe Gen3 x4 H2D ceiling:** **`2.52 GB/s`** (`5,718 MiB`/frame = `2,216 ms` hard minimum if streamed naively every frame!).
- **VRAM capacity:** `4,096 MiB` total (`~3,891 MiB` free before decode; `~410 MiB` peak decode state → **`~2,700–3,000 MiB` safely usable for pinned decode weights** when freed before Modded-DAC).
- **System RAM capacity:** `15 GiB` (`~10–11 GiB` safely usable across process + OS cache without swap thrashing).
- **CPU `BF16` GEMV bandwidth (`i5-11320H`):** **`36.3 GB/s`** (`14×` faster than PCIe transfer for RAM-resident `BF16` linears!).
- **GPU compute + FP8 dequant:** `321.8 ms/frame` (`96.4 ms` eager FP8 dequant + `225.4 ms` compute).

---

## 2. Ranked Optimization Directions

### Priority 1 (Highest ROI, Zero Quality Risk): 3-Tier Pinning + `Fiddler`-Style Hybrid CPU/GPU Dense Placement (Directions B + F + E)
- **What Changes:**
  1. **Eliminate the `3,200 MiB` FIFO scan thrashing (`0%` hit rate):** Pin as much dense `BF16` weight permanently in **VRAM** as safely fits (`~2,600–2,750 MiB`, e.g., **all `2,028 MiB` AudioDecoder tower weights + `~600–700 MiB` backbone layers** OR **all `2,730 MiB` backbone non-expert layers**), dynamically freeing pinned decode buffers before Modded-DAC vocoder executes.
  2. **Compute RAM-pinned dense `BF16` layers on CPU (`Fiddler`):** Any dense `BF16` layers that don't fit in VRAM (`~2,000 MiB`) stay pinned in **CPU RAM (`pin=True` not even needed!)** and execute `M=1` `F.linear` directly on CPU (`~55 ms` at `36.3 GB/s`) instead of crossing PCIe (`~800 ms` over `2.52 GB/s`!) — passing only the tiny `[1, 2048]` (`4 KiB`) activation tensor across PCIe!
  3. **Dedicate remaining `~6–7 GiB` RAM strictly to a Frequency/LRU MoE Expert Cache** (no dense eviction competition!). Note: `~6 GiB` holds **`~2,000` FP8 experts (`20%` of all 10,240 experts)** OR **`~1,000` pre-dequantized `BF16` experts** computed on CPU in `0.135 ms` each (`43 ms` total if cached)!
- **Expected Effect:**
  - Drops PCIe H2D traffic from **`5,718 MiB/frame`** to **`~0–960 MiB/frame`** (saving **`~3.0–3.8 s/frame`** alone!!).
  - Eliminates dense weight SSD re-reads completely.
- **VRAM / RAM Impact:** Decode VRAM `~3.1 GiB` (`< 3.5 GiB` safe ceiling, released before DAC); RAM `~8–9 GiB` (`> 4–5 GiB` free headroom, zero swap).
- **Complexity & Risk:** Medium complexity (`experiments/optimization/caching/` + `moe/`). **Zero correctness risk** (`torch.allclose` / exact token equivalence test against baseline).

### Priority 2 (Direct I/O & Pipeline Overlap): Double-Buffered Async Prefetch + CUDA Streams + Pinned Staging (Directions C + A)
- **What Changes:**
  1. Decouple SSD page-faults from GPU H2D: dedicate a **ThreadPoolExecutor (2–4 I/O workers)** using direct file reads (`pread` / `mmap` fault-in into reusable **CUDA pinned staging buffers**) so NVMe queue depth stays saturated while GPU computes layer `L`.
  2. Double-buffer MoE expert execution on `copy_stream` + `compute_stream` with `torch.cuda.Event` sync (overlapping Layer `L+1` expert reads/H2D behind Layer `L` shared/dense/expert compute).
  3. **Conservative Temporal Prefetching (Direction A):** Using measured `40.5%` adjacent-frame overlap + `72.7%` hot-set skew, asynchronously prefetch top-`k` hot/previous experts for Layer `L+1` during Layer `L` into pinned RAM cache without polluting the compute path; **always verify against true router output** before running any expert.
- **Expected Effect:** Hides SSD/H2D tail latency behind compute & tower steps; expected additional **`20–40%` wall-time reduction** once H2D volume is cut by Priority 1, plus eliminates `19.1%` synchronous `iowait` stalls.
- **Complexity & Risk:** Medium (`experiments/optimization/async_io/` & `prefetch/`). Correctness risk: Zero (exact Event barriers + router ground truth).

### Priority 3 (SSD Layout Optimization): Packed Contiguous Expert Record Store (`LLM in a flash` Bundling, Directions B + C)
- **What Changes:**
  - Today, reading 1 cold expert does `6` separate `safe_open.get_tensor()` calls (`gate/up/down` weights + `3` scales = `~320 * 6 = 1,920` random slice lookups/frame across 15 shard files).
  - Build an optional single-file or index-aligned **Expert Pack (`experts.bin` + JSON offset table)** only if SSD IOPS remains a bottleneck after caching (`Phase 5 benchmarked first`), storing each expert's 6 tensors contiguously in `4 KiB`-aligned `3.00 MiB` records so `1` `os.pread()` reads an entire expert sequentially at peak `1.5 GB/s` NVMe bandwidth (keeping original safetensors untouched, OR reading raw byte offsets directly from existing `.safetensors` files with `os.pread()` using parsed safetensors header offsets — **0 extra disk space!!**).
  - **Key Insight:** Parsing the existing `.safetensors` JSON headers gives exact `(shard_file, byte_offset, nbytes)` per tensor with **ZERO checkpoint duplication** (`0 GiB` extra storage)!
- **Expected Effect:** Eliminates Python `safe_open.get_tensor` bookkeeping (`~925 ms` measured `ssd_*_s` overhead!) via direct `pread()` into pre-allocated pinned buffers.
- **Complexity & Risk:** Low–Medium (`0 GiB` disk overhead). Correctness risk: Zero (bit-identical bytes).

### Priority 4 (GPU Kernel Speedup): Triton Blockwise FP8->BF16 Dequantization / Fused GEMV (`sm_86`) & DeltaNet Kernel Fusion (Direction D + F)
- **What Changes:**
  - Baseline spends **`96.4 ms/frame`** on eager FP8 dequantization (960 calls × ~5 PyTorch kernel launches = `~4,800` launches/frame!) + `225.4 ms/frame` compute (`65.6 ms` Gated DeltaNet + `85.4 ms` MoE FFN).
  - Once Priority 1–2 shrink total frame time from `~4–5 s` to `< 1 s`, `322 ms` compute+dequant becomes `35–60%` of frame time!
  - Implement a `@triton.jit` fused blockwise `[128, 128]` FP8->BF16 dequant kernel (and optionally a fused FP8 `M=1` GEMV kernel avoiding BF16 materialization in VRAM — halving VRAM bandwidth!) + batched/stacked expert GEMM via Triton or CUDA graphs on fixed-shape DeltaNet/AudioDecoder dense ops.
- **Expected Effect:** Cuts `fp8_dequant_s` from `96.4 ms` -> `~10–20 ms` and trims DeltaNet/MoE kernel-launch overhead (`~100–150 ms/frame` savings).
- **Complexity & Risk:** Medium (`experiments/optimization/dequantization/`). Verify `max_abs_diff < 1e-2` vs eager baseline BF16 reference.

### Priority 5 (Experimental Routing Analysis — Offline First): Routing Prediction & Expert Reuse Study (Direction A)
- **What Changes:**
  - Record full 100–150 frame routing traces on English & Arabic prompts to measure true long-horizon Zipf frequency distribution, cross-layer correlation (`E[L] -> E[L+1]`), and hidden-state probe accuracy.
  - Evaluate hit rate, wasted NVMe bytes, and net speedup vs simple temporal frequency/LRU caching *before* adding predictive logic into runtime.
- **Complexity & Risk:** Low (offline trace analysis script first).

---

## 3. Proposed Phase 5 Controlled Experiment Sequence

Each experiment will live strictly inside `/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/` (leaving [`src/inference.py`](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) completely untouched) and be benchmarked on the identical `"Hello world!"` prompt (fixed `seed=42`, temperature/top-k/top-p matched) + verified for exact token/audio parity:

1. **Experiment 1 (`tier_hybrid` — Priority 1):**
   - Measure optimal split between **VRAM-resident dense layers** (`~2.7 GiB` released cleanly before Modded-DAC) + **CPU-RAM-executed `BF16` dense/cached layers (`Fiddler`)** + **dedicated MoE expert RAM cache** (comparing FP8 GPU-dequant vs pre-dequantized BF16 CPU-computed cached experts).
2. **Experiment 2 (`direct_pread_async` — Priorities 2 & 3):**
   - Bypass `safe_open.get_tensor` `mmap` page-fault stalls using direct `os.pread()` from existing `.safetensors` byte offsets into reusable CUDA pinned buffers + multi-threaded prefetch + async `copy_stream`/`compute_stream` double buffering.
3. **Experiment 3 (`triton_fp8_sm86` — Priority 4):**
   - Benchmark `@triton.jit` `[128, 128]` blockwise FP8->BF16 and fused FP8 `M=1` GEMV on RTX 3050 (`sm_86`) against eager PyTorch (`fp8_dequant_s + compute_moe_experts_s`).
4. **Experiment 4 (`e2e_arabic_benchmark` — Integration):**
   - Combine winning verified optimizations into an optimized experimental runner (`experiments/optimization/run_optimized.py`), run both `"Hello world!"` and the Arabic `[confident]` prompt, and compare latency, VRAM, RAM, SSD reads, and output audio waveforms/similarity against untouched baseline [`src/inference.py`](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py).
