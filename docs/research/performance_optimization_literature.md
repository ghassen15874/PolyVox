# Literature & Systems Research: Accelerating Large MoE & Multimodal Inference on 4GB Consumer Hardware

**Target System:** Fish Audio Drama 3 (`35.902B` params, `38.65 GiB` FP8/BF16 safetensors)  
**Target Hardware:** NVIDIA RTX 3050 Laptop (`4096 MiB` VRAM, Ampere `sm_86`, PCIe), Intel Core i5-11320H (`4C/8T`), `15 GiB` system RAM, `512 GB` NVMe SSD (`~1.5 GB/s` sequential read), CUDA `12.4`, PyTorch `2.6.0+cu124`, Triton `3.2.0`.

This report surveys state-of-the-art offloading, MoE inference, caching, asynchronous I/O, and quantization-aware execution literature and open-source systems, evaluating each against Drama 3's hybrid **Gated DeltaNet + GQA + 256-expert FP8 MoE + 13-layer Codebook-MTP AudioDecoder + Modded-DAC** pipeline.

---

## 1. General LLM Offloading & Memory-Tiering Frameworks

### 1.1 DeepSpeed ZeRO-Inference (2022)
- **Reference:** Aminabadi et al., *"DeepSpeed Inference: Enabling Efficient Inference of Transformer Models at Unprecedented Scale"* ([arXiv:2207.00032](https://arxiv.org/abs/2207.00032)); [microsoft/DeepSpeed](https://github.com/microsoft/DeepSpeed)
- **Core Mechanism:** Extends ZeRO-3 parameter partitioning to inference by pinning weights in CPU DRAM or NVMe and streaming transformer layers onto GPU layer-by-layer with asynchronous prefetching and optional DeepSpeed NVMe AIO (`libaio`) pinned bounce buffers.
- **Hardware Assumptions:** Assumes large host DRAM (`>= model size`) or high-throughput NVMe arrays; relies on ZeRO module wrapping and CUDA pinned staging buffers.
- **Drama 3 Compatibility:** Does not natively support Drama 3's `FishOmniModel`, Gated DeltaNet recurrent states, or 256-expert `[128,128]` blockwise FP8 fine-grained MoE without writing custom module partitions; layer-granularity NVMe streaming without expert selectivity would read all 256 experts (`~633 MiB`/layer = `~25 GiB`/frame) instead of top-8 (`~1.48 GiB`/frame).
- **Transferable Ideas for Drama 3 (`sm_86`):** Pinned CPU staging ring buffers (`torch.empty(..., pin_memory=True)`), pre-allocated GPU bounce buffers, and async `cudaMemcpyAsync` on a dedicated copy stream.
- **Expected Impact / Complexity / Risk:** High value as a design pattern (pinned DMA + ring buffers); adopting DeepSpeed wholesale is High complexity and incompatible with per-expert sparse streaming. Correctness risk: Low if only DMA patterns are borrowed.

### 1.2 FlexGen (2023)
- **Reference:** Sheng et al., *"FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU"* ([arXiv:2303.06865](https://arxiv.org/abs/2303.06865)); [FMInference/FlexGen](https://github.com/FMInference/FlexGen)
- **Core Mechanism:** Formulates tensor placement across GPU, CPU RAM, and disk as an LP optimization over a zig-zag block schedule, amortizing disk/CPU I/O across large micro-batches (`batch_size >> 1`) alongside 4-bit weight/KV compression.
- **Hardware Assumptions:** Designed for offline batch throughput (hundreds of prompts concurrently), not single-request (`batch_size=1`) low-latency TTS generation.
- **Drama 3 Compatibility:** Poor fit for interactive TTS (`batch=1` autoregressive frames + stateful Gated DeltaNet recurrence + 13-step inner Codebook-MTP tower). Zig-zag batching cannot amortize SSD latency when `batch_size=1`.
- **Transferable Ideas:** Static hierarchical budget partitioning (pinning hottest tensors in RAM vs streaming cold weights) and asynchronous triple-tier pipelines (`disk -> pinned RAM -> GPU`).
- **Expected Impact / Complexity / Risk:** Direct adoption: Low benefit for `batch=1`. Tier budgeting concept: High value, Low complexity.

### 1.3 Hugging Face Accelerate Big Model Inference (`device_map` + `disk_offload`)
- **Reference:** Hugging Face Accelerate documentation; `init_empty_weights`, `infer_auto_device_map`, `disk_offload`.
- **Core Mechanism:** Instantiates a `meta`-device skeleton (`0` memory), maps submodules across `cuda` / `cpu` / `disk`, and registers PyTorch forward pre/post hooks to materialize offloaded weights from memory-mapped `.safetensors` or extracted numpy/raw disk arrays per module execution.
- **Hardware Assumptions:** General single/multi-GPU + host RAM + disk.
- **Drama 3 Compatibility:** Works poorly as-is for Drama 3 because standard HF hooks operate at `nn.Module` granularity (or load an entire `experts` 3D/grouped parameter tensor `[256, ...]` at once), blowing past both 4GB VRAM and 15GB RAM; also lacks Drama 3 custom architecture support in upstream `transformers`.
- **Transferable Ideas:** `safetensors` zero-copy file indexing / `mmap` slicing (reading only selected slices `[expert_id]` rather than materializing whole tensors).
- **Expected Impact / Complexity / Risk:** Direct Accelerate hooks: Negative/incompatible. Targeted slice loading from `safetensors`: already used, can be optimized further via direct `pread` / `mmap` bypass.

### 1.4 LLM in a flash (2023)
- **Reference:** Alizadeh et al., *"LLM in a flash: Efficient Large Language Model Inference with Limited Memory"* ([arXiv:2312.11514](https://arxiv.org/abs/2312.11514))
- **Core Mechanism:** Reduces NAND flash read amplification for memory-exceeding LLMs using: (1) *Windowing* (sliding window cache of recently active neurons/experts in DRAM across consecutive tokens), (2) *Row-Column Bundling* (co-locating weights accessed together into contiguous flash blocks to turn small random I/O into larger sequential reads), and (3) dynamic allocation of DRAM caches ahead of flash reads.
- **Hardware Assumptions:** Consumer devices where model > DRAM and weights reside on NVMe/NAND flash. Directly mirrors our RTX 3050 (`4GB VRAM / 15GB RAM / 38.65GB model on NVMe`) constraints!
- **Drama 3 Compatibility:** **Very High.** Drama 3's 256 experts per layer behave identically to sparse neuron blocks: each selected expert has 3 matrices (`gate_proj`, `up_proj`, `down_proj` + 3 scales). Currently stored separately in safetensors, causing `6` scattered reads per expert (`48` per layer, `1,920` per frame). Bundling an expert's 6 tensors contiguously (or grouping co-activated tensors / aligned 4KB-64KB I/O blocks) directly targets NVMe IOPS & page-fault overhead.
- **Expected Impact / Complexity / Risk:** High potential benefit for SSD-bound experts & window caching; Medium complexity (optional derived sidecar expert pack index/reordering or aligned I/O reads while preserving original checkpoints untouched). Correctness risk: Zero if read-only derived pack matches SHA/tensor values bit-for-bit.

### 1.5 TERAIO (2025)
- **Reference:** *"Cost-Efficient LLM Training with Lifetime-Aware Tensor Offloading via GPUDirect Storage"* ([arXiv:2506.06472](https://arxiv.org/abs/2506.06472))
- **Core Mechanism:** Uses tensor lifetime analysis and GPUDirect Storage (GDS) DMA directly between NVMe and GPU memory without bouncing through CPU page cache.
- **Hardware & Drama 3 Compatibility:** GDS (`nvidia-fs`) is enterprise-GPU/Quadro/Tesla/Data-Center focused and typically unsupported on GeForce RTX 3050 Laptop consumer drivers + Kali Linux without specialized kernel modules; additionally, `bf16`/pinned-RAM CPU staging is fast enough for `1.5 GB/s` NVMe (PCIe Gen3 x4 NVMe << PCIe H2D bandwidth).
- **Transferable Ideas:** Strict tensor lifetime management (freeing intermediate activations and single-use expert weights immediately rather than letting PyTorch caching allocator fragment 4GB VRAM) and explicit prefetch lookahead scheduling.

---

## 2. MoE-Specific Offloading, Caching & Orchestration Systems

### 2.1 Mixtral-offloading (2023)
- **Reference:** Eliseev & Mazur, *"Fast Inference of Mixture-of-Experts Language Models with Offloading"* ([arXiv:2312.17238](https://arxiv.org/abs/2312.17238))
- **Core Mechanism:** Runs MoE models on small GPUs by keeping attention/non-expert layers GPU-resident, maintaining an **LRU cache of hot experts in GPU VRAM**, offloading remaining experts to CPU RAM (via `mmap`), and **speculatively loading experts asynchronously** using cross-layer routing correlation and LRU eviction.
- **Hardware Assumptions:** Consumer GPU (`8-16GB`) + large CPU RAM (`>= model size`).
- **Drama 3 Compatibility:** Conceptually **directly applicable**, adapted to Drama 3's 3-tier hierarchy: `4GB VRAM` holds KV/DeltaNet state + small hot working set, `15GB RAM` holds non-expert weights (`~2.67 GiB`) + AudioDecoder (`~2.12 GiB`) + LRU/frequency cache of hot experts (`~4-5 GiB`), and `NVMe` backs cold experts. Note: Unlike Mixtral (`8` experts/layer), Drama 3 has `256` experts/layer (`10,240` total experts across 40 layers, `~3.25 MiB` each in FP8), meaning expert granularity is tiny (`~3.25 MiB` vs Mixtral's `~176 MiB`), making per-expert LRU caching in RAM/VRAM vastly more fine-grained!

### 2.2 Pre-gated MoE (2023 / ISCA 2024)
- **Reference:** Hwang et al., *"Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference"* ([arXiv:2308.12066](https://arxiv.org/abs/2308.12066))
- **Core Mechanism:** Decouples gating from layer computation by training/adding a pre-gate at layer `L` that predicts expert selections for layer `L+1`, hiding CPU-GPU expert migration latency behind layer `L` computation.
- **Drama 3 Compatibility:** Modifying Drama 3's router mathematically is **disallowed** (would alter exact routing decisions and degrade quality). However, **speculative prefetching** with mandatory verification against the *true* layer `L+1` router preserves **100% exact outputs**: prefetch predicted experts (or next-layer non-experts + predicted experts) into a staging buffer, then let the true router select which experts actually run (computing misses synchronously only when mispredicted).

### 2.3 MoE-Infinity (2024)
- **Reference:** Xue et al., *"MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache"* ([arXiv:2401.14361](https://arxiv.org/abs/2401.14361)); [TorchMoE/MoE-Infinity](https://github.com/TorchMoE/MoE-Infinity)
- **Core Mechanism:** Tracks sequence-level *Expert Activation Matrices (EAM)* to detect skewed temporal reuse and co-activation across consecutive tokens, implementing activation-aware caching and multi-step prefetching from host RAM to GPU.
- **Drama 3 Compatibility:** **Directly relevant.** Because Drama 3 decodes continuous speech tokens (`~21.5 Hz` / `46.4 ms` per frame), neighboring speech frames exhibit smooth acoustic/phonetic continuity—meaning certain `(layer, expert)` pairs may repeat frequently across consecutive frames or within a sentence. Measuring exact expert reuse in Drama 3 (Phase 3 profiler) tests this hypothesis directly!

### 2.4 Fiddler (2024 / ICLR 2025)
- **Reference:** Kamahori et al., *"Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models"* ([arXiv:2402.07033](https://arxiv.org/abs/2402.07033)); [efeslab/fiddler](https://github.com/efeslab/fiddler)
- **Core Mechanism:** Observes that at `batch_size = 1`, transferring a large expert weight matrix (`W`) from CPU to GPU over PCIe can take **longer** than computing a single vector-matrix multiply (`x @ W`) directly on the CPU! Fiddler therefore leaves cold/uncached experts in CPU RAM and executes their `M=1` GEMV on multi-core CPU (returning only tiny `[1, hidden_dim]` = `4 KB` output vectors to GPU), while hot experts cached in GPU run on GPU.
- **Hardware & Drama 3 Analysis (`sm_86` + `4C/8T i5-11320H`):**
  - Each Drama 3 expert is only `~3.25 MiB` (`3` matrices `[512, 2048]` / `[2048, 512]` FP8 + `F32` scales). Over PCIe Gen3/4 (`~10-16 GB/s`), H2D transfer of `3.25 MiB` takes only `~0.25-0.35 ms`! Whereas CPU AVX2/AVX-512 FP8->BF16/FP32 dequant + 3 GEMVs on a `4C` laptop CPU (`~50 GB/s` DDR4) takes `~0.1-0.2 ms` if already in RAM, *and* avoids GPU VRAM pressure/H2D sync.
  - **Crucial Distinction:** CPU compute helps **only if the expert is already in CPU RAM** (not cold on NVMe SSD!). If cold on SSD (`1.5 GB/s`), reading `3.25 MiB` from NVMe takes `~2.2 ms` regardless of whether CPU or GPU computes it; however, running RAM-cached experts on CPU *or* overlapping SSD reads with compute in background threads avoids blocking GPU/CPU! Worth benchmarking CPU GEMV vs H2D+GPU GEMV on our i5-11320H vs RTX 3050.

### 2.5 ProMoE (2024)
- **Reference:** Song et al., *"ProMoE: Fast MoE-based LLM Serving using Proactive Caching"* ([arXiv:2410.22134](https://arxiv.org/abs/2410.22134))
- **Core Mechanism:** Replaces reactive LRU eviction (which stalls on cache misses) with a lightweight learned predictor (`chunked` hidden-state -> next-layer expert probabilities) to prefetch experts asynchronously and manage proactive cache replacement.
- **Drama 3 Compatibility:** A tiny linear probe / logistic predictor or temporal history predictor on hidden states / previous-frame router logits can be evaluated *offline* on recorded Drama 3 routing traces (`Phase 3` & `Phase 5`) before touching the runtime path. Only beneficial if prediction precision is high enough that wasted SSD I/O does not saturate the `1.5 GB/s` NVMe bus.

### 2.6 SwapMoE (2023 / ACL 2024) & FlashMoE (2025)
- **SwapMoE** ([arXiv:2308.15030](https://arxiv.org/abs/2308.15030)): Maintains a fixed memory budget of *Virtual Experts* by dynamically swapping/clustering experts in RAM. Clustering/dropping experts risks altering Drama 3's output distribution, violating strict mathematical correctness; however, its *strict memory budgeting* across layers/components (prioritizing universally shared non-expert layers & AudioDecoder over sparse cold experts) is directly applicable.
- **FlashMoE** ([arXiv:2506.04667](https://arxiv.org/abs/2506.04667)): Fuses distributed MoE all-to-all + GEMM across multiple GPUs via NVSHMEM/RDMA; inapplicable to single-GPU 4GB consumer hardware.

### 2.7 KTransformers & llama.cpp MoE Offloading
- **KTransformers** ([kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers)): Runs hybrid CPU+GPU MoE models (e.g., DeepSeek-V3/R1) by pinning attention/shared layers in GPU VRAM and executing routed MoE experts in optimized CPU kernels (`AMX`/`AVX2`/`AVX-512`/Marlin GPU) via NUMA/pinned memory and CUDA Graphs. Note: KTransformers typically assumes host RAM (`>= 64-512 GB`) can hold all MoE weights, whereas our machine has `15 GiB` RAM and a `38.65 GiB` checkpoint—so SSD->RAM intelligent caching remains mandatory.
- **llama.cpp (`-ot` / `mmap`)**: Uses OS `mmap` for zero-copy weight access and allows tensor-pattern placement (`-ot "blk\.[0-9]+\.ffn_.*_exps\.=CPU"`). Relies on OS page cache for caching hot experts; suffers under memory pressure (`15 GiB` RAM) when OS page-cache LRU evicts hot non-expert layers alongside cold experts! Explicit application-level **tier-pinned caching** (separating always-hot non-experts/AudioDecoder from sparse cold experts) outperforms naive OS page-cache LRU.

---

## 3. Low-Level Kernels, Quantization, & Execution Engines (`sm_86` Constraints)

### 3.1 Ampere (`sm_86`) FP8 Hardware Constraint & Triton Dequantization
- **Fact Check:** NVIDIA Ampere (`sm_86`, RTX 3050) lacks native FP8 Tensor Cores (`e4m3`/`e5m2` `tcgen`/`mma` instructions were introduced in Ada `sm_89` and Hopper `sm_90`). `torch._scaled_mm` FP8 GEMM is not supported natively on `sm_86`.
- **Drama 3 Weight Format:** `weight` is `float8_e4m3fn` with `[128, 128]` `float32` `weight_scale_inv` blocks.
- **Current Baseline Behavior (`src/inference.py`):** Performs PyTorch eager block-reshape + `.to(torch.float32)` + multiply by expanded `scale_inv` + `.to(torch.bfloat16)`, executed **individually** for each of `40 * 8 * 3 = 960` expert matrices per frame (plus `1,000+` tiny PyTorch kernel launches for reshaping/padding/casting/unpadding!).
- **Optimization Literature (`DeepSeek-V3` / `SGLang` / `vLLM` Triton FP8->BF16 kernels):**
  - Instead of 5–7 PyTorch eager kernels per weight matrix (and 960 Python calls per frame), a single `@triton.jit` **blockwise FP8->BF16 dequantization kernel** (or **batched multi-expert dequant + grouped GEMM** kernel) converts `[M, N]` FP8 + `[M//128, N//128]` scales into BF16 directly in SRAM/registers with `1` kernel launch, or fuses dequantization + activation/GEMV!
  - Even better for `batch_size = 1` (memory-bandwidth bound GEMV): on `sm_86`, reading `3.25 MiB` of FP8 weights (`1 byte/elem`) and computing dequantized GEMV in registers (`BF16/FP32` accumulation) cuts global VRAM bandwidth by **2x** compared to writing out a dequantized BF16 `[512, 2048]` matrix (`2 bytes/elem`) only to immediately read it back in `F.linear`!
- **CPU / Mixed-Precision Alternatives (T-MAC, Marlin):**
  - **Marlin** ([arXiv:2408.11743](https://arxiv.org/abs/2408.11743)): FP16xINT4 GPU kernel; inapplicable directly to FP8 `e4m3fn` checkpoints without re-quantizing (which would risk quality/correctness and duplicate the `38.65 GiB` model—violating baseline integrity).
  - **T-MAC** ([arXiv:2407.00088](https://arxiv.org/abs/2407.00088)): LUT-based low-bit (`1-4 bit`) CPU GEMM; designed for `<=4-bit` weights rather than 8-bit FP8.

### 3.2 `safetensors` I/O Mechanics vs Direct File/Mmap Streaming & CUDA Async Transfers
- **`safetensors` Python `get_tensor` Overhead:** Even when backed by `mmap`, calling `safe_open(...).get_tensor(name)` inside Python thousands of times per frame (`~2,500+` calls/frame) incurs Python dictionary lookups, file-handle bookkeeping, PyTorch tensor metadata allocation, and pageable host allocations (`pageable -> CUDA` requires CUDA's internal driver staging bounce copy, serializing H2D transfers and blocking the Python thread!).
- **CUDA Pinned Memory + Multi-Stream Double Buffering:**
  - Standard CUDA optimization: allocate a reusable pool of **page-locked (pinned) host buffers** (`pin_memory=True`) on CPU, decode/read weights for layer `L+1` into pinned RAM on a background I/O worker pool while GPU computes layer `L` on `compute_stream`, and enqueue `.to('cuda', non_blocking=True)` on a dedicated `copy_stream` synchronized via lightweight `torch.cuda.Event` signals.
  - Because `3.25 MiB` per expert * `8` experts = `~26 MiB`/layer (`~1.04 GiB` for 40 layers + `~80 MiB` non-expert if cached), **two GPU layer ping-pong buffers (`2 * ~64 MiB = 128 MiB` VRAM)** comfortably fit inside our `4096 MiB` VRAM alongside KV/DeltaNet caches (`~330 MiB`), completely hiding PCIe H2D transfer latency behind compute & next-layer SSD reads!

### 3.3 Gated DeltaNet & Multimodal Audio Pipeline Optimization
- **Drama 3 Backbone (`30` `linear_attention` + `10` `full_attention`):**
  - In autoregressive single-token decode (`seq_len = 1`), Gated DeltaNet updates its fixed-size `[H_v, K_k, K_v]` recurrent state in PyTorch (`einsum` / `matmul` / `softplus` / `silu` / `RMSNormGated`). Checking exact GPU execution time via Phase 3 profiling will show whether PyTorch eager kernel-launch overhead on 30 DeltaNet + 10 GQA layers is significant relative to SSD/dequant time (and whether `torch.compile` or fused kernels help *if* compute isn't completely dwarfed by I/O).
- **13-Layer Codebook-MTP AudioDecoder + Modded-DAC:**
  - The 13-layer Codebook-MTP tower runs **once per generated frame** (`21.5 Hz`), running `4` shared backbone-width (`2048`) transformer layers + `9` residual codebook (`1024`-dim) layers! Notice its weights are **dense** (always executed on every frame, **not sparse MoE**!). Wait: let's verify exact dense size in Phase 3—if AudioDecoder weights are ~`400-800 MiB` FP8/BF16, keeping **100% of AudioDecoder weights permanently pinned in RAM (or partially resident in VRAM!)** eliminates SSD I/O on the tower completely!
  - **Overlap Vocoder with Decode:** If Modded-DAC takes `~5.5-6.2s` at the end, streaming/decoding chunks or freeing backbone VRAM cleanly before DAC ensures zero OOM, though `~6s` is tiny compared to `~440s` backbone decode (`~1.3%` of total latency).

---

## 4. Summary Relevance Matrix for Drama 3 on RTX 3050 4GB

| Technique / System | Core Mechanism | Applicability to Drama 3 (`sm_86`, 4GB VRAM, 15GB RAM) | Expected Impact | Complexity | Quality/Correctness Risk |
|---|---|---|---|---|---|
| **Tier-Pinned RAM Cache** (Non-expert + AudioDecoder pinned; LFU/LRU for experts) | Prevent cold/sparse experts from evicting always-used dense/non-expert/tower weights | **Direct & Immediate** (fixes `3200 MiB` cache thrashing!) | **High** (eliminates dense SSD re-reads) | Low | **Zero** (bit-exact weights) |
| **CUDA Pinned Staging + Double-Buffered Copy/Compute Streams + Background I/O Threads** | Overlap SSD read (`L+2`), H2D copy (`L+1`), and GPU compute (`L`) | **Direct & Immediate** (`4GB VRAM` easily holds 2-layer ping-pong buffers) | **High** (hides H2D + partial SSD latency) | Medium | **Zero** (strict Event sync) |
| **Fused Triton / Custom Blockwise FP8->BF16 / GEMV Kernel (`sm_86`)** | Replace 960+ eager reshape/pad/cast/unpad chains per frame with fused Triton/batched ops | **Direct** (`triton 3.2.0` installed on `sm_86` + `CUDA 12.4`) | **Medium–High** (once I/O drops, eliminates ~1s+ kernel overhead) | Medium | **Low** (verify max abs diff vs baseline) |
| **Contiguous / Packed Expert SSD Layout (`LLM in a flash` Bundling)** | Pack each expert's 6 tensors (`gate/up/down` + 3 scales) into 1 aligned binary record or pre-indexed direct `pread` | **Direct** (turns 1,920 scattered safetensors calls/frame into fewer contiguous reads) | **Medium–High** (reduces syscall/page-cache/IOPS overhead) | Medium | **Zero** (bit-identical packed index) |
| **MoE Expert Cache (VRAM + RAM) + Temporal/Predictive Prefetch (`MoE-Infinity` / `ProMoE`)** | Pin hottest VRAM/RAM experts (`~1.5-2.0 GiB` VRAM free!) + prefetch likely next-frame/layer experts | **Depends on Phase 3 expert reuse data** | **Medium–High** (scales with expert hit rate!) | Medium–High | **Zero** if router output always remains ground truth |
| **Hybrid CPU Execution for RAM-Resident Experts (`Fiddler`)** | Compute `M=1` RAM-cached experts on CPU AVX2 instead of H2D+GPU, or split top-8 across CPU & GPU | **Needs microbenchmark** (4C laptop DDR4 vs RTX 3050 PCIe) | **Low–Medium** (helpful if PCIe/GPU saturates) | Medium | **Low** (FP32/BF16 parity check) |
| **Model Compression / Pruning / Weight Dropping (`SwapMoE`, INT4 re-quant)** | Alter weights or router to shrink size | **Deferred / Rejected for lossless phase** | N/A | High | **High** (risks audio quality/EOS stability) |
