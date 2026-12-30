# Phase 3: Baseline Performance Profile — Fish Audio Drama 3 on RTX 3050 4GB

**Profiler Script:** [`experiments/optimization/profile_baseline.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/profile_baseline.py) (non-destructive wrapper around untouched [`src/inference.py`](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py))  
**Raw Profile Output:** [`logs/phase3_baseline_profile.json`](file:///home/kali/Desktop/Drama3-AirLLM/logs/phase3_baseline_profile.json)  
**Verified Baseline Checksums:** [`experiments/optimization/baseline_snapshot/SHA256SUMS`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS) (all `OK`)

---

## 1. Test Methodology & Exact Component Footprint

We profiled steady-state autoregressive frame decoding (`6` frames after prefill warmup, prompt `"Hello world!"`) under both baseline configurations:
- **Config B (`ram_cache_mb = 0`)**: Pure streaming with OS page cache (`mmap`).
- **Config A (`ram_cache_mb = 3200`)**: Baseline `OrderedDict` LRU Python RAM cache for `cache_eligible=True` tensors.

From [`logs/model_inspection.json`](file:///home/kali/Desktop/Drama3-AirLLM/logs/model_inspection.json) and direct safetensors inspection, Drama 3's `39,594,895,616` bytes (`36.88 GiB` raw tensor bytes; `38.65 GiB` disk files) break down per frame as follows:

| Component | Total Checkpoint Bytes | Read / Frame | Precision | Cacheable in Baseline? |
|---|---:|---:|---|---|
| Backbone non-expert dense weights (`linear_attn` `1,929.4 MiB`, `self_attn` `520.0 MiB`, `moe_router_and_shared` `280.2 MiB`, `layernorms` `0.36 MiB`, `norm` `4 KiB`) | `2,729.92 MiB` (`2.67 GiB`) | `2,729.92 MiB` | `BF16` | Yes (`OrderedDict` LRU) |
| AudioDecoder MTP tower executed per frame (`13` layers: `wqkv`, `w1`, `w2`, `w3`, `eh_proj`, `wo` = `1,820 MiB` + embeddings/norms `~208 MiB`) | `2,332.27 MiB` (`2.28 GiB` total tower; `~304 MiB` preloaded once) | `~2,028.4 MiB` | `BF16` | Yes (`OrderedDict` LRU) |
| **Total Dense Weights Re-read Every Frame** | — | **`~4,758.3 MiB` (`4.65 GiB`)** | `BF16` | **Exceeds `3,200 MiB` cache!** |
| Active MoE Experts (`40` layers × `8` top experts × `3` matrices `[512, 2048]` FP8 + F32 scales) | `30,727.4 MiB` total (`10,240` experts) | `~960.1 MiB` (`320` experts) | `F8_E4M3` + `F32` | **No** (`cache_eligible=False`) |
| `backbone.embed_tokens` + `lm_head` | `985.5 MiB` + `985.5 MiB` | Slice (`~16 MiB` head, `4 KiB` emb) | `BF16` | Partial (one-row/head slice) |
| **Total H2D Tensor Bytes Streamed / Frame** | — | **`5,718.37 MiB` (`34,310.19 MiB` / 6 frames)** | Mixed | — |

---

## 2. Measured Steady-State Decode Timings (`logs/phase3_baseline_profile.json`)

| Metric | Config B (`ram_cache=0`) | Config A (`ram_cache=3200`) | Share of Total (`ram_cache=0`) |
|---|---:|---:|---:|
| Prefill time (warmup) | `27.50 s` | `38.26 s` | — |
| **Mean decode time / frame** | **`5.372 s`** | **`6.324 s`** | **100.0%** |
| Frame wall times (s) | `[6.73, 4.54, 4.35, 5.12, 3.93, 7.54]` | `[12.79, 4.85, 4.16, 4.33, 4.66, 7.11]` | — |
| **`h2d_copy_s` (`.to(cuda:0)`)** | **`3,961.2 ms`** | **`5,040.7 ms`** | **`73.7%`** (`79.7%` in 3200) |
| `ssd_expert_s` (`safe_open.get_tensor`) | `791.2 ms` | `682.5 ms` | `14.7%` |
| `ssd_non_expert_s` (`safe_open.get_tensor`) | `75.6 ms` | `98.6 ms` | `1.4%` |
| `ssd_tower_s` (`safe_open.get_tensor`) | `57.7 ms` | `22.0 ms` | `1.1%` |
| `fp8_dequant_s` (`dequantize_fp8_blockwise`) | `96.4 ms` | `94.6 ms` | `1.8%` |
| `compute_moe_experts_s` | `85.4 ms` | `84.8 ms` | `1.6%` |
| `compute_linear_attn_s` (30 Gated DeltaNet) | `65.6 ms` | `51.8 ms` | `1.2%` |
| `compute_tower_s` (13 Codebook-MTP layers) | `28.2 ms` | `28.6 ms` | `0.5%` |
| `compute_self_attn_s` (10 GQA layers) | `13.4 ms` | `27.4 ms` | `0.25%` |
| `compute_norm_s` | `12.7 ms` | `12.3 ms` | `0.24%` |
| `compute_shared_expert_s` | `10.3 ms` | `10.2 ms` | `0.19%` |
| `compute_router_s` | `9.8 ms` | `9.5 ms` | `0.18%` |
| **All GPU compute combined** | **`225.4 ms`** | **`224.6 ms`** | **`4.2%`** |
| **GPU compute + FP8 dequantization** | **`321.8 ms`** | **`319.2 ms`** | **`6.0%`** |
| Python RAM cache hits / misses (6 frames) | `0 / 16,272` (`0.0%`) | **`0 / 16,272` (`0.0%`!)** | — |
| Actual NVMe `nvme0n1` read (6 frames) | `3,901.8 MiB` (`~650 MiB/f`) | `5,574.3 MiB` (`~929 MiB/f`) | — |
| Host CPU utilization (`user / sys / iowait`) | `17.6% / 5.0% / 19.1%` | `14.9% / 4.1% / 16.5%` | — |
| Peak GPU allocated / reserved (decode) | `247.4 MiB / 450.0 MiB` (`410.3 MiB` max alloc) | `247.4 MiB / 450.0 MiB` (`410.3 MiB` max alloc) | **`~3.3 GiB` VRAM unused!** |
| Peak process RSS / Min RAM avail / Peak swap | `10.93 GiB` / `13.03 GiB` / `6.67 GiB` | `10.83 GiB` / `13.32 GiB` / `4.72 GiB` | — |

---

## 3. Root-Cause Diagnosis: Critical Hardware & Systems Discoveries

Targeted hardware microbenchmarks immediately explained why `h2d_copy_s` dominates **`73.7% – 79.7%`** of every frame:

1. **Hardware Ceiling: RTX 3050 Laptop PCIe Link is `Gen3 x4` (`2.52 GB/s`):**
   - Verified via `nvidia-smi` under active GPU compute load: `pcie.link.gen.current = 3`, `pcie.link.width.current = 4` (`max = 3, 16`).
   - Measured large pinned H2D bandwidth: `Pinned 1 MiB = 2.50 GB/s`, `8 MiB = 2.56 GB/s`, `64 MiB = 2.52 GB/s` (pageable `1 MiB = 2.12 GB/s`).
   - **Implication:** Streaming `5,718 MiB` per frame over `2.52 GB/s` PCIe has a **hard physical lower bound of `2.21 seconds/frame`** — even with 0 ms SSD I/O and 0 ms compute! **Reducing PCIe H2D volume is therefore mandatory for >2× speedup.**

2. **`mmap` Lazy Page Faults Stall Inside `.to(cuda:0)`:**
   - Microbenchmark on a cold expert matrix (`1 MiB` `[512, 2048]` FP8):
     - `safe_open.get_tensor()`: **`0.890 ms`** (creates `mmap` view / minimal metadata copy)
     - Touching bytes on CPU (`sum()`): **`7.562 ms`** (triggers actual NVMe page faults!)
     - `to(cuda:0)` after pages are hot: **`0.990 ms`**
   - Because `src/inference.py` performs zero eager page touch on cold experts, **`.to(cuda:0)` blocks synchronously on NVMe disk page faults AND pageable bounce-buffer DMA** across **`2,712` calls/frame** (`16,272 / 6`), averaging `1.44 GB/s` (`3.96 s`) in Config B!

3. **Catastrophic LRU Cache Thrashing in Config A (`ram_cache_mb = 3200` → `0` Cache Hits!):**
   - Total `cache_eligible=True` dense weights accessed sequentially per frame = **`~4,758 MiB` (`2,730 MiB` backbone + `2,028 MiB` AudioDecoder)**, which is **`1.49×` larger than the `3,200 MiB` FIFO/LRU `OrderedDict` budget**.
   - Every frame sweeps Layers `0..39` and Tower `0..12` in fixed order, causing classic **LRU scan eviction thrashing**: `0 / 16,272` (`0.00%`) Python cache hits!
   - Worse, holding `3.2 GiB` of duplicated Python CPU tensor copies starves Linux's `mmap` OS page cache, increasing actual NVMe disk reads over 6 frames from `3,901.8 MiB` to **`5,574.3 MiB`** (`+42.9%` more SSD traffic!) and slowing `ram_cache=3200` to `6.32 s/f` vs `5.37 s/f` on short runs!

4. **`~3.3 GiB` of GPU VRAM Sits Completely Idle During Autoregressive Decode:**
   - Peak decode VRAM allocated was only `247–410 MiB` (`450 MiB` reserved out of `4,096 MiB` total / `~3,891 MiB` free before decode).
   - Keeping hot dense weights permanently resident in **`~2.5 – 2.8 GiB` of GPU VRAM** (and unloading them before Modded-DAC runs at the end) eliminates PCIe transfers entirely for those gigabytes.

5. **CPU `BF16` GEMV on `i5-11320H` (`36.3 GB/s`) is `14×` Faster than Transferring Over `Gen3 x4` PCIe (`2.52 GB/s`):**
   - Measured `F.linear` at `M = 1` on CPU:
     - `BF16 [2048, 2048]` (`8 MiB`): **`0.215 ms`** (`36.30 GB/s` effective) vs `3.10 ms` over PCIe!
     - `BF16` 1 MoE expert (`6 MiB`, 3 linears): **`0.135 ms`** (`320` experts = **`43.3 ms`**)!
   - **Important caveat:** Eager CPU FP8->BF16 dequantization is `53×` slower (`7.190 ms`/expert = `2,300 ms` for 320 experts) due to missing AVX2 FP8 instructions, so CPU execution is fast **only on native `BF16` dense weights or pre-dequantized `BF16` RAM-cached experts**, whereas FP8 experts should be dequantized on GPU!

6. **High Cross-Frame MoE Expert Locality Observed on Real Speech Decoding:**
   - Adjacent-frame expert overlap (`|E_t ∩ E_{t-1}| / 8`, averaged over all 40 layers): **`40.5%`** (`~3.24 / 8` experts identical to the previous frame!).
   - 4-frame sliding window overlap: **`46.9%`**.
   - Within the 6 profiled frames, the top-16 experts per layer covered **`72.7%`** of selections (note: over 6 frames max unique slots per layer is 48, so longer 50–150 frame traces should confirm steady-state Zipf skew in Phase 5).
