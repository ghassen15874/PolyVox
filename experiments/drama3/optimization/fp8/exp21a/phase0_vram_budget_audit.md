# Experiment 21A — Phase 0: Exact VRAM Budget Audit

**Target Engine (`S4_A` untouched):** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`)  
**Cache & Guard Source:** [vram_expert_cache_engine.py#L86-L257](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L86-L257)  
**GPU Hardware (`cuda:0`):** NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` physical; `3,897.50 MiB` CUDA-reported total, `79.75 MiB` non-PyTorch display/driver used -> **`3,817.75 MiB` free before PyTorch init**)

---

## 1. Cache Allocation Mechanics & Guard Implementation

1. **Exact Pool Allocation Formula & Dtype (`vram_expert_cache_engine.py#L101-L103`):**
   - `self.pool = torch.empty((self.cap, 3_146_496), dtype=torch.uint8, device=device)` (`3,146,496 B = 3.0007324 MiB` per slot).
   - Allocated **once** inside `OnlineVramExpertCache.__init__` via `DirectAsyncDrama3Engine` -> `VramCachedAsyncDrama3Engine` -> `PromotedDrama3Engine`; never resized or duplicated (`PromotedDrama3Engine.__init__` only recreates `gpu_slots` for `n_miss_slots=8`).
2. **LFU Metadata Scaling:**
   - `self.views = [ContiguousVramExpertView(self.pool[i]) for i in range(self.cap)]` adds `6` zero-copy PyTorch tensor views/slot on CPU (`< 100 KiB` RAM total for `+40..56` slots; `0 B` VRAM). `lfu_map`, `freq`, and `last_used` grow with unique accessed keys, unchanged by `cap`.
3. **VRAM Guard (`vram_expert_cache_engine.py#L57, L251-L257` & `drama3_optimized_engine.py#L723`):**
   - `HARD_VRAM_RESERVED_LIMIT_MIB = 3788.8` (`3.70 GiB`), enforced via `check_vram_guard(f"promoted_f{fidx}")` after `torch.cuda.synchronize(self.device)` at the end of every AR frame (`L722-L723`). Raises `RuntimeError` if `torch.cuda.memory_reserved(self.device) / 1024**2 >= 3788.8`.

---

## 2. Live `S4_A` (`cache_cap = 160`) VRAM Milestone Trace (`Prompt="Hello world!"`, `seed=42`)

| Execution Milestone | `alloc_mib` | `reserved_mib` | `max_alloc_mib` | `max_reserved_mib` | `cuda_free_mib` (`mem_get_info`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Before PyTorch CUDA init | `0.000` | `0.000` | `0.000` | `0.000` | **`3,817.75`** | `79.75 MiB` non-PyTorch / Xorg |
| `before_cache_pool_alloc` | `182.039` | `200.000` | `182.039` | `200.000` | `3,587.75` | `lm_head_cand` + `codebook_embeddings_gpu` + initial `gpu_slots` |
| `after_cache_pool_alloc_cap160` | **`662.156`** | **`682.000`** | `662.156` | `682.000` | `3,105.75` | **`+480.117 MiB`** exact alloc (`+482.00 MiB` reserved) |
| `after_engine_init` | `680.193` | `702.000` | `680.193` | `702.000` | `3,085.75` | Resized `gpu_slots` (`2 -> 8` slots = `24.01 MiB`) |
| `before_prefill_bb` (`Drama3State`) | `742.071` | `762.000` | `742.071` | `762.000` | `3,025.75` | `+61.878 MiB` persistent DeltaNet/conv state |
| `after_prefill_bb` (`40` dense GPU L) | `3,480.660` | **`3,532.000`** | `3,491.654` | **`3,532.000`** | **`239.75`** | `+2,738.59 MiB` (`vram_dense` `611` tensors + KV/temp `+11.0 MiB` peak) |
| `promoted_f0` | `3,480.591` | `3,532.000` | `3,492.693` | `3,532.000` | `237.75` | First AR frame peak temporary delta `+12.1 MiB` |
| `promoted_f10` | `3,480.786` | `3,532.000` | `3,492.892` | `3,532.000` | `237.75` | KV cache growth `+0.195 MiB` |
| **`promoted_f28` (Global Peak)** | **`3,481.138`** | **`3,532.000`** | **`3,493.244`** | **`3,532.000`** | **`237.75`** | `+12.11 MiB` temp peak (`8 MiB` BF16 dequant + SwiGLU); `38.76 MiB` allocator slack |

**Critical Observation:** Physical GPU memory becomes exhausted (`cuda_free_mib -> 0`) when PyTorch `reserved_mib` reaches `~3,769.75 MiB` (`3,532.0 + 237.75`) — **before** `HARD_VRAM_RESERVED_LIMIT_MIB = 3,788.8 MiB`!

---

## 3. Conservative Safe Capacity Calculation (`>= 64.0 MiB` Guard Margin + Allocator Variation Buffer)

Target ceiling preserving at least `64.0 MiB` below `3,788.8 MiB`:
$$\text{Max Safe Reserved} \le 3,788.8 - 64.0 = \mathbf{3,724.8\text{ MiB}} \quad (\text{headroom above current } 3,532.0 = \mathbf{192.8\text{ MiB}})$$

Allowing an additional **`20.0 MiB` block-rounding / KV / temporary-fragmentation safety cushion** (one CUDA large caching segment):

| `cache_cap` | Pool Size (`MiB`) | Delta vs `160` (`MiB`) | Projected `max_alloc` (`MiB`) | Projected `reserved` (`+0..20 MiB` var) | Guard Headroom (`3,788.8 - res`) | Projected `cuda_free` (`MiB`) | Audit Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`160` (`S4_A`)** | `480.12` | `0.00` | `3,493.24` | `3,532.0 – 3,552.0` | `236.8 – 256.8` | `237.8` | Baseline |
| **`200`** | `600.15` | `+120.03` | `3,613.27` | `3,652.0 – 3,672.0` | **`116.8 – 136.8`** | `~117.7` | **SAFE (`Candidate 1`)** |
| **`216`** | `648.16` | `+168.04` | `3,661.29` | `3,700.0 – 3,720.0` | **`68.8 – 88.8`** | `~69.7` | **HIGHEST SAFE (`Candidate 2`)** |
| `220` | `660.16` | `+180.04` | `3,673.29` | `3,712.0 – 3,732.0` | `56.8 – 76.8` | `~57.7` | Rejected (`< 64 MiB` under `+20 MiB` block) |
| `224` | `672.16` | `+192.05` | `3,685.29` | `3,724.0 – 3,744.0` | `44.8 – 64.8` | `~45.7` | Rejected (`< 64 MiB` margin) |
| `240` | `720.18` | `+240.06` | `3,733.30` | `3,772.1 – 3,792.1` | `-3.3 – 16.7` | **`-2.3`** | **PROHIBITED (Violates 64 MiB & OOMs!)** |

### Approved Experiment 21A Candidates
1. **`cache_cap = 200`** (`+40` slots / `+120.03 MiB`, projected guard margin `116.8–136.8 MiB`)
2. **`cache_cap = 216`** (`+56` slots / `+168.04 MiB`, highest conservative safe capacity preserving `>= 68.8 MiB >= 64 MiB` under a `20 MiB` allocator cushion and `~69.7 MiB` physical CUDA free VRAM). **`cap = 240` is excluded.**
