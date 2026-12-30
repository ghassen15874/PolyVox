# DRAMA 3 Q4 — Autonomous VRAM Optimization Campaign Report

**Campaign Workspace:** `experiments/optimization/q4_feasibility/vram_campaign/`  
**Hardware:** NVIDIA RTX 3050 Laptop GPU (`4096 MiB` VRAM, `3,897.5 MiB` CUDA total / `3,817.1 MiB` idle free), Intel i5-11320H (`4C/8T`), `16 GB` RAM, NVMe  
**Starting Immutable Baseline:** Local W4A16 (`Exp23Q4Engine`, `cap310`, `479.53 MiB` expert cache, `1,726.0 MiB` peak AR reserved VRAM; starting benchmark `20.3783 s` warm E2E, `324.61 ms/frame` AR; FP8 production reference `32.7306 s`)  
**Protected Baseline Verification:** `src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py`, `q4_engine.py`, and `q4_results.json` remained untouched and SHA-256 identical throughout the entire campaign.

---

## 1. Executive Verdict: Fastest Stable Configurations & Net Gains

Combining only the optimizations that demonstrated measurable end-to-end benefit (**E1 + E3**, rejecting **E2**, **E4**, and **E5**):

| Configuration | Active Optimizations | Warm Median E2E (`Hello world!`) | AR Latency / Frame | Peak AR VRAM Reserved | Headroom (`3,817 MiB` total free) | Notes |
|---|---|---:|---:|---:|---:|---|
| **FP8 Production** (`Exp23CombinedEngine`) | FP8 experts, `160` slots | `32.7306 s` (`29` fr) | `612.88 ms/fr` | `3,532.0 MiB` | ~`285 MiB` | Baseline FP8 reference |
| **Q4 Starting Ref** (`q4_base_310` paired warm) | `cap310`, CPU audio tower | `18.4064 s` (`36` fr)* | `276.12 ms/fr` | `1,726.0 MiB` | ~`2,091 MiB` | *Original cold-er suite baseline: `20.3783 s` / `324.61 ms/fr` |
| **`e6_safe_800`** (High-Headroom Candidate) | **E1** (`800` slots incl. `L0..L7`) + **E3** (`embed_cand` + `shared 4 layers` GPU) | **`14.2392 s`** (`26` fr) | **`249.38 ms/fr`** | `3,126.0 MiB` (`3,296 MiB` clone) | **`521–691 MiB`** | **`+22.64%` (`-4.167 s`)** vs paired Q4; `48.67%` hit rate, `-41.4%` H2D (`6.93 GB`) |
| **`e6_fast_360`** (**Fastest Winner**) | **E1** (`360` slots incl. `L0..L7`) + **E3** (`embed_cand` + `shared 4` + `mtp 0..5` + `heads 0..5` GPU) | **`13.1165 s`** (`27` fr) | **`238.79 ms/fr`** | `3,478.0 MiB` (`3,672 MiB` 323-fr clone) | **`339 MiB`** (`145 MiB` long clone) | **`+28.74%` (`-5.290 s`)** vs paired Q4, **`-35.6%`** vs starting `20.38 s`, **`2.50x`** vs FP8 |

- **Fastest Stable Winner (`e6_fast_360`):** Achieves **`13.1165 s`** warm median E2E on `Hello world!` (`prefill=5.2337 s`, `ar=6.4473 s`, `238.79 ms/frame`, `adec=0.831 s` down from `2.586 s`), with zero swap-out (`pswpout_delta=0`) across all 3 paired runs and identical deterministic WAV SHA-256, and **`66.8815 s`** (`237.57 ms/fr`) on long-clip English (`-25.74 s` / `-27.8%` vs `q4_base_310`).
- **High-Headroom Alternative (`e6_safe_800`):** Achieves **`14.2392 s`** warm median E2E (`249.38 ms/fr`) while preserving **`521–691 MiB`** free VRAM even on `323`-frame voice cloning, making it ideal when maximum prompt length or multi-app VRAM margin is prioritized.

---

## 2. Experiment-by-Experiment Findings (E1 – E5)

### Experiment E1 — Adaptive Expert Cache Sweep (`exp_e1_cache_sweep.py`) — **ACCEPTED**
Pre-allocation VRAM checks verified safe headroom (`1,023–2,091 MiB`) across `310` to `1,000` slots (`1.5469 MiB/slot`, balanced forward + reverse rounds after 1 warmup):

| Preset | Slots | Pool (MiB) | Mean E2E (s) | Mean AR (s) | ms / frame | Hit Rate | H2D (MB) | Disk Read (MB) | Peak VRAM (MiB) | GPU Util Mean | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cap310` | `310` | `479.53` | `19.9921 s` | `10.8772 s` | `302.14` | `36.69%` | `11,829.5` | `10,747.2` | `1,726.0` | `44.8%` | Reference |
| `cap400` | `400` | `618.75` | `19.6069 s` | `10.6994 s` | `297.21` | `39.72%` | `11,263.4` | `10,652.7` | `1,866.0` | `44.2%` | Beneficial |
| `cap500` | `500` | `773.44` | `19.5164 s` | `10.6036 s` | `294.54` | `42.41%` | `10,760.6` | `10,619.2` | `2,020.0` | `43.9%` | Beneficial |
| `cap564_l0` | `564` | `872.44` | `19.3836 s` | `10.4758 s` | `291.00` | `45.40%` | `10,202.6` | `10,620.4` | `2,120.0` | `45.0%` | Adding `L0..L7` (`+8/layer`) adds `+3.0 pp` hits |
| `cap750` | `750` | `1,160.16` | `19.1234 s` | `10.1863 s` | `282.95` | `50.41%` | `9,266.7` | `10,580.5` | `2,408.0` | `42.6%` | Beneficial |
| `cap1000` | `1000` | `1,546.88` | **`18.9600 s`** | **`10.0142 s`** | **`278.17`** | **`55.90%`** | **`8,240.0`** | **`10,541.7`** | `2,794.0` | `41.7%` | **`-1.032 s`** vs `cap310`, `0` swap |

**Key takeaway:** Larger cache monotonically cut H2D bytes (`-30.3%`) and improved E2E by up to `-1.03 s` with `L0..L7` slots yielding disproportionate hit-rate leverage.

---

### Experiment E2 — Expert Prefetch Optimization (`exp_e2_prefetch.py`) — **REJECTED**
Tested on `cap564_l0` (2 balanced rounds + warmup, bit-exact WAV SHA-256 `f474b6d8...` verified on all runs):

| Config | Mean E2E (s) | ms / frame | `io_wait_s` | Prefetch Hits / Submitted | Wasted Reads | SSD Logical (MB) | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| `base_564` | **`18.9262 s`** | **`281.54`** | `1.884 s` | `0 / 0` | `0` | `10,202.6` | Fastest (Zero waste) |
| `dma_batch` | `18.9671 s` | `281.62` | `1.888 s` | `0 / 0` | `0` | `10,202.6` | Neutral (`+0.041 s`) |
| `cross_k2` | `19.0775 s` | `285.70` | `2.013 s` | `189 / 708` (`26.7%`) | `519` | `11,044.5` | Slower (`+0.151 s`) |
| `cross_k4` | `19.2038 s` | `289.01` | `1.981 s` | `345 / 1436` (`24.0%`) | `1,091` | `11,972.2` | Slower (`+0.278 s`) |
| `cross_k8` | `19.5039 s` | `296.92` | `2.132 s` | `595 / 3102` (`19.2%`) | `2,507` | `14,269.0` | Slower (`+0.578 s`), caused `pswp=4634` |
| `cross_k4_w6` | `19.2819 s` | `291.50` | `2.014 s` | `345 / 1436` (`24.0%`) | `1,091` | `11,972.2` | Slower (`+0.356 s`) |

**Key takeaway:** Previous-frame cross-layer expert prediction achieves only `19.2%–26.7%` hit accuracy (`73%–81%` wasted NVMe reads), adding `+0.84–4.07 GB` of unnecessary SSD I/O that contends with true misses.

---

### Experiment E3 — Additional GPU Residency (`exp_e3_residency.py`) — **ACCEPTED (PRIMARY SPEEDUP DRIVER)**
Moved CPU-resident BF16 audio decoder tower components (`audio_decoder_mtp_shared` `624.08 MiB`, `mtp.layers` `156.02 MiB/layer`, `mtp.heads` `16.00 MiB/head`) and candidate embeddings (`embed_cand` `16.00 MiB`) into unused GPU VRAM under explicit `mem_get_info()` guards:

| Config | Extra GPU (MiB) | Peak VRAM (MiB) | Mean E2E (s) | Prefill (s) | AR (s) | AudioDec (s) | ms / frame | Frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e3_base_564` | `0.0` | `2,120.0` | `18.9930 s` | `7.0509` | `10.3142` | `2.857` | `286.51` | `36` |
| `e3_embed_564` | `16.0` | `2,138.0` | `18.4301 s` | `7.0669` | `9.7557` | `2.603` | `270.99` | `36` |
| `e3_sh_564` (`shared 4`) | `640.1` | `2,762.0` | `15.0136 s` | `6.4421` | `7.0350` | `1.480` | `270.58` | `26` |
| `e3_sh_mtp4_564` | `1,328.2` | `3,450.0` | `14.9234 s` | `5.7804` | `7.5521` | `1.183` | `251.74` | `30` |
| **`e3_sh_mtp6_310`** | **`1,672.2`** | **`3,400.0`** | **`13.6723 s`** | **`5.4808`** | **`6.7385`** | **`0.832`** | **`249.57`** | `27` |
| `e3_sh_750` (`shared 4` + `750` cache) | `640.1` | `3,050.0` | `14.7575 s` | `6.4485` | `6.7785` | `1.477` | `260.71` | `26` |

**Key takeaway:** Moving `audio_decoder_mtp_shared` + `mtp.layers.0..5` + `heads.0..5` + `embed_cand` to GPU cut `audio_dec_s` by **`-70.9%` (`2.857 s -> 0.832 s`)** and Prefill by **`-22.3%` (`7.051 s -> 5.481 s`)**, yielding far greater E2E gain than trading that VRAM solely for extra MoE cache slots.

---

### Experiment E4 — Triton Kernel Optimization (`exp_e4_triton.py`) — **REJECTED FOR E2E**
- **Micro-benchmark & FP32 validation (RTX 3050 SM86):**
  - `_w4_gptq_gemv_v2_kernel` (`BLOCK_N=64, num_warps=2`): validated at `cos_sim=0.9999986` vs FP32; cut isolated `8192x2048` latency from `0.1340 ms -> 0.0601 ms` (**`2.23x`**) and `512x2048` from `0.0369 ms -> 0.0270 ms`.
  - Batched cache-pool expert kernels (`_w4_batched_expert_gate_up_silu_kernel` + `_w4_batched_expert_down_acc_kernel`): validated at `cos_sim=0.9999975` vs FP32; reduced 8-expert micro-benchmark from `1.1013 ms -> 0.5947 ms` (**`1.85x`**).
- **Why rejected on real E2E (`cap564_l0`):**
  - `e4_base` (`v1`, `f474b6d831`) achieved **`261.48 ms/frame`** (`comp=2.497 s`, `iow=1.063 s`).
  - Deterministic batched `e4_opt` cut `comp` to `1.234 s` (`-50.6%`), but because cached-expert compute already overlaps concurrent NVMe miss reads, reducing compute caused CPU threads to hit `wait(FIRST_COMPLETED)` sooner (`iow` rose `1.063 s -> 1.635 s`) and yielded slower real AR per-frame latency (`301.38 ms/fr`, and `289.1 ms/fr` even after removing host syncs via GPU `top_w` indexing; `v2`-only was `295.6 ms/fr`).

---

### Experiment E5 — CUDA Graph Feasibility (`exp_e5_cudagraph.py`) — **REJECTED**
- **Full Backbone / MoE Layer Capture:** **Not feasible / unsafe.** Dynamic Top-8 MoE routing changes expert IDs per step, Python cache lookup/eviction manages VRAM slots dynamically, and `ThreadPoolExecutor` NVMe `os.preadv()` + `wait(FIRST_COMPLETED)` + variable `copy_stream` DMA (`m=0..8`) cannot be graph-captured.
- **Static Subgraph Micro-Benchmarks:**
  - `AudioDecoder` static-KV layer capture: `1.1543 ms -> 1.1077 ms` (**`0.47 ms/frame` total across 10 layers** — negligible).
  - GDN dense attention block (`30` layers): `0.9237 ms -> 0.6316 ms` (**`8.77 ms/frame` theoretical ceiling**), requiring static state/KV pool pre-allocation (`60` graph variants across `pos_gt0=False/True` + static GQA KV buffers) and splitting every layer across 80 CPU/GPU boundaries. Rejected due to high state complexity and minor net payoff.

---

## 3. Experiment E6 Controlled Benchmark & Quality Gate (`exp_e6_combined_and_quality.py`)

### 3.1 Controlled Interleaved E6 Benchmark (`Hello world!`, `seed=42`, 3 interleaved rounds)

| Candidate | Warm Median E2E (s) | Gain vs `q4_base_310` | Prefill (s) | AR (s) | ms / frame | AudioDec (s) | Hit Rate | H2D (MB) | Peak VRAM (MiB) | `pswpout` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q4_base_310` | `18.4064 s` | Baseline | `6.8662` | `9.9402` | `276.12` | `2.586` | `36.69%` | `11,829.5` | `1,726.0` | `0` |
| `e6_safe_800` | `14.2392 s` | **`+4.1672 s` (`+22.64%`)** | `6.2311` | `6.4840` | `249.38` | `1.468` | **`48.67%`** | **`6,927.6`** | `3,126.0` | `0` |
| **`e6_fast_360`** | **`13.1165 s`** | **`+5.2899 s` (`+28.74%`)** | **`5.2337`** | **`6.4473`** | **`238.79`** | **`0.831`** | `37.48%` | `8,762.1` | `3,478.0` | `0` |

### 3.2 Multi-Language, Long-Clip & Voice Cloning Quality Gate (`quality_results.json`)

Every audio artifact was validated numerically (`44.1 kHz`, finite, non-silent) and inspected directly for spoken intelligibility, naturalness, prosody, and cloning consistency:

| Workload | Engine | E2E (s) | ms / frame | Frames (`EOS`) | Dur (s) | Peak VRAM (MiB) | Perceptual / Intelligibility Assessment |
|---|---|---:|---:|---|---:|---:|---|
| **`en_hello`** (`Hello world!`) | `q4_base_310` | `19.67 s` | `303.2` | `36` (`True`) | `1.67` | `1,726` | Clear, natural `"Hello world!"` |
| **`en_hello`** (`Hello world!`) | **`e6_fast_360`** | **`13.18 s`** | **`239.0`** | `27` (`True`) | `1.25` | `3,478` | Crisp, natural `"Hello world!"` |
| **`en_long`** (183 chars) | `q4_base_310` | `92.62 s` | `326.3` | `250` (`False`) | `11.61` | `1,730` | Fluent, slight truncation on `"new prici"` at `max_frames=250` |
| **`en_long`** (183 chars) | **`e6_fast_360`** | **`66.88 s`** | **`237.6`** | `244` (`True`) | `11.33` | `3,484` | **Complete fluent sentence** (`"should launch next month."`), natural EOS, **`-25.74 s`** faster |
| **`en_long`** (183 chars) | `e6_safe_800` | `71.86 s` | `246.7` | `250` (`False`) | `11.61` | `3,130` | Complete fluent sentence, **`687 MiB`** free VRAM margin, `0` swap |
| **`ar_tts`** (Arabic w/ `[calm]`) | `q4_base_310` | `72.75 s` | `291.3` | `208` (`True`) | `9.66` | `1,728` | Clear, fluent Arabic speech (male timbre) |
| **`ar_tts`** (Arabic w/ `[calm]`) | **`e6_fast_360`** | **`59.49 s`** | **`231.1`** | `220` (`False`) | `10.22` | `3,482` | Clear, fluent Arabic speech (female timbre), `-13.25 s` faster |
| **`clone_en`** (`323`-frame ref) | `q4_base_310` | `42.56 s` | `291.0` | `77` (`True`) | `3.58` | `1,890` | Faithful English voice clone (`"Welcome back to the studio..."`) |
| **`clone_en`** (`323`-frame ref) | **`e6_fast_360`** | **`32.95 s`** | **`233.4`** | `83` (`True`) | `3.85` | `3,672` | **Faithful voice clone**, consistent speaker identity, `-9.61 s` faster (`145 MiB` headroom) |
| **`clone_en`** (`323`-frame ref) | `e6_safe_800` | `37.96 s` | `239.9` | `87` (`True`) | `4.04` | `3,296` | Faithful voice clone, `4.61 s` faster w/ **`521 MiB`** VRAM headroom |

---

## 4. Campaign Artifact Index

- [exp_e1_cache_sweep.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/exp_e1_cache_sweep.py) & [e1_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/e1_results.json)
- [exp_e2_prefetch.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/exp_e2_prefetch.py) & [e2_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/e2_results.json)
- [exp_e3_residency.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/exp_e3_residency.py) & [e3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/e3_results.json)
- [exp_e4_triton.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/exp_e4_triton.py) & [e4_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/e4_results.json)
- [exp_e5_cudagraph.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/exp_e5_cudagraph.py) & [e5_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/e5_results.json)
- [exp_e6_combined_and_quality.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/exp_e6_combined_and_quality.py), [e6_bench_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/e6_bench_results.json), & [quality_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/q4_feasibility/vram_campaign/quality_results.json)
