# Fish Audio S2-Pro — Read-Only Technical Feasibility Audit

**Date:** 2026-12-09  
**Target Machine:** NVIDIA RTX 3050 Laptop GPU (4 GiB VRAM, `3.81 GiB` CUDA usable, `PCIe Gen3 x4` host-to-device @ `2.735 GB/s`), 16 GiB RAM, Intel i5-11320H (4C/8T), NVMe SSD (`INTEL SSDPEKNW512GZL` on `PCIe Gen3 x2` Root Port #9 @ `~1.05 GB/s`), CUDA 12.4, PyTorch `2.6.0+cu124` (`/home/kali/.pyshare/environments/drama3-airllm/`), `29 GiB` free disk (`452 GiB` NVMe, `94%` full).  
**Current Production Baseline:** `PromotedDrama3Engine` (`Comb17` `cache_cap=160` + `Exp23` B2/B3 verified, untouched).  
**Constraints Respected:** Zero model weight downloads, zero package installs, zero new Python environments, zero production edits, zero GPU benchmarks executed.

---

## Executive Verdict: **NO-GO** (Production / Commercial Replacement)

**Fish Audio S2-Pro is a `NO-GO` as a commercial or drop-in replacement for Drama 3 on this machine:**

1. **License Blocker (Hard Legal Stop for a Commercial Product):** `fishaudio/s2-pro` is licensed under the **Fish Audio Research License** (`LICENSE.md`, updated March 7, 2026), which **strictly prohibits all commercial use** (`$0` threshold) without a separate written license from Fish Audio (`business@fish.audio`). By contrast, the locally deployed `models/drama-3` checkpoint carries the **Fish Audio Community License** (October 13, 2026), which permits royalty-free commercial use below `$500,000 USD` annual revenue.
2. **Official BF16 Checkpoint Cannot Run Faster (or Fit Safely) on 4 GiB VRAM / 16 GiB RAM:**
   - Official S2-Pro (`8.497 GiB` BF16 safetensors + `1.743 GiB` DAC `codec.pth` = **`10.255 GiB`**) cannot fit in `3.81 GiB` usable VRAM and leaves too little headroom inside `16 GiB` host RAM (`~10–12 GiB` free under OS/desktop) to hold the entire model resident without swap pressure.
   - Streaming BF16 weights per frame fails badly because S2-Pro is **100% dense** (`~7.7 GiB` weights touched *every* generated frame), whereas Drama 3 is **sparse MoE** (`8 / 256` FP8 experts per token + `160`-expert VRAM cache). Streaming `~7.7 GiB/frame` over `2.735 GB/s` H2D or `~1.05 GB/s` NVMe is estimated at **`~2.8–7.3 s/frame`** — **~3× to 7× slower** than Drama 3 (`~1.03 s/frame`).
3. **Only 4-bit Quantization (`~2.59 GiB` Transformer) Fits 4 GiB VRAM for Non-Commercial R&D:** Community `Q4_K_M` GGUF (`2.592 GiB` transformer + `0.885–1.743 GiB` codec in a two-phase swap, e.g. via `s2.cpp` or a custom PyTorch W4 kernel) *could* keep most/all transformer weights resident in VRAM without per-frame NVMe streaming — making it plausible solely as a **non-commercial research experiment**, not a zero-effort or commercially shippable drop-in.

---

## 1. Architecture Comparison: Drama 3 (Local) vs. S2-Pro (`fishaudio/s2-pro`)

All parameter and checkpoint facts below come directly from local [models/drama-3/config.json](file:///home/kali/Desktop/Drama3-AirLLM/models/drama-3/config.json), [models/drama-3/model.safetensors.index.json](file:///home/kali/Desktop/Drama3-AirLLM/models/drama-3/model.safetensors.index.json), and upstream `fishaudio/s2-pro` `config.json` / `model.safetensors.index.json`.

| Dimension | Drama 3 (`models/drama-3`, Observed) | Fish Audio S2-Pro (`fishaudio/s2-pro`, Observed) |
| :--- | :--- | :--- |
| **Model Type** | `fish_omni` (`fish_omni_text` + `fish_qwen3_audio_decoder`) | `fish_qwen3_omni` (`fish_qwen3` + `fish_qwen3_audio_decoder`) |
| **Total Parameters** | `~40B+` total (`39,594,895,616 B` FP8/BF16 mixed index, `62,245` tensors) | **`4,561,852,416`** (`9,123,704,832 B` BF16, `358` tensors across `2` shards) |
| **Weight Quantization (Official)** | `bsgemm-moe` FP8 (`128×128` blockwise) experts + BF16 dense/emb | **`bfloat16` dense** (`0` quantized tensors in official repo) |
| **Backbone (`Slow AR`)** | `40` layers (`30` `linear_attention` + `10` `full_attention`), `hidden=2048`, `16 Q / 2 KV` heads, `head_dim=256`, **`256` MoE experts (`8` active/tok) + `1` shared expert** (`moe_inter=512`) | `36` layers (`100%` standard `full_attention` GQA), `dim=2560`, `32 Q / 8 KV` heads, `head_dim=128`, **dense SwiGLU (`inter=9728`)**, `num_experts=1` (no MoE) |
| **Vocab & Embedding** | `vocab_size = 252,288`, **untied** `embed_tokens` + `lm_head` (`lm_head` sliced on GPU to 4,097 rows) | `vocab_size = 155,776`, **`tie_word_embeddings = true`** (`760.6 MiB` BF16 shared) |
| **Audio Decoder (`Fast AR`)** | `4` shared enrichment + `9` codebook layers (`13` layers total), `dim=2048`, `inter=6144`, `16 Q / 2 KV`, `10` codebooks (`4096` vocab) | `4` transformer layers (`n_layer=4`), `dim=2560`, `inter=9728`, `32 Q / 8 KV`, `head_dim=128`, `10` codebooks (`4096` vocab) |
| **Audio Codec (`codec.pth`)** | `1,871,099,728 B` (**`1.743 GiB`**) Modded-DAC `44.1 kHz` | `1,871,099,728 B` (**`1.743 GiB`**) Modded-DAC `44.1 kHz` |
| **Total Official Disk Size** | **`38.65 GiB`** (`36.884 GiB` safetensors + `1.743 GiB` codec) | **`10.255 GiB`** (`8.497 GiB` safetensors + `1.743 GiB` codec + tokenizer) |
| **Serving Stack Designed For** | Custom AirLLM SSD/pinned streaming + `Comb17` (`160` slots) | `sglang-omni` / `fish-speech` `DualAR` + CUDA graphs / `torch.compile` |
| **Control & Multilingual** | 83 languages (tokenizer), `[tag]` cues, `<\|speaker:N\|>` | 80+ languages, `15,000+` free-form `[tag]` controls, RL-aligned prosody |
| **License** | **Fish Audio Community License** (commercial `< $500k` rev allowed) | **Fish Audio Research License** (**strictly non-commercial**) |

---

## 2. Exact S2-Pro Checkpoint Sizes & Formats

### A. Official Repository (`fishaudio/s2-pro` — `10.255 GiB` Total)
Observed from Hugging Face API (`?blobs=true`):
- `model-00001-of-00002.safetensors`: `4,986,872,984 B` (`4.644 GiB`, `187` tensors)
- `model-00002-of-00002.safetensors`: `4,136,876,104 B` (`3.853 GiB`, `171` tensors)
- `codec.pth`: `1,871,099,728 B` (`1.743 GiB`)
- `tokenizer.json` + configs/docs: `~16.6 MiB` (`12.2 MiB` tokenizer, `3.5 MiB` `overview.png`)

Exact BF16 parameter & byte breakdown derived directly from S2-Pro's `config.json` (`2` bytes/param; verified exact sum = `4,561,852,416` params):
- **Tied Text Embedding / LM Head (`text_model.model.embeddings.weight`):** `155,776 × 2,560` = `398,786,560` params = **`760.6 MiB` BF16**.
- **Slow-AR Transformer (`36` dense layers):** `100,930,816` params/layer (**`192.5 MiB` BF16/layer**):
  - `wqkv` (`6144 × 2560`), `wo` (`2560 × 4096`), `w1/w2/w3` (`3 × 2560 × 9728`), norms.
  - All `36` layers = `3,633,509,376` params = **`6.768 GiB` BF16**.
- **Fast-AR Audio Decoder (`4` layers + embeddings + head):** `~529.55M` params = **`~1,010 MiB` (`0.986 GiB`) BF16** (`192.5 MiB/layer × 4` + codebook embeddings & output head).

### B. Community Quantized Variants (Non-Official)
Observed on Hugging Face (third-party conversions still bound to `fish-audio-research-license`):

| Repo | Format | Transformer Size | Codec Size | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `mach9243/s2-pro-gguf` | `GGUF Q4_K_M` | **`2.592 GiB`** | `0.885 GiB` | Split files (`s2.cpp` targets 4 GiB VRAM) |
| `mach9243/s2-pro-gguf` | `GGUF Q8_0` | `4.963 GiB` | `0.953 GiB` | Exceeds 4 GiB VRAM (`~7–8 GiB` needed) |
| `ggml-org/s2-pro-GGUF` | `GGUF Q8_0` / `BF16` | `3.996` / `7.517 GiB` | `1.905 GiB` | `BF16` codec (`mmproj`); exceeds 4 GiB VRAM |
| `groxaxo/s2-pro-BnB-4Bits` | `PyTorch BnB NF4` | **`2.903 GiB`** | `1.743 GiB` | Uses `dual_ar` `config.json`; requires `bitsandbytes` |
| `drbaph/s2-pro-fp8` | `FP8 safetensors` | `5.740 GiB` | `1.743 GiB` | Exceeds 4 GiB VRAM |

---

## 3. Weight-Loading, CPU RAM & PCIe Transfer Analysis on RTX 3050 (4 GiB)

Hardware facts observed in [experiment23_1a_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1a/experiment23_1a_report.md) and [experiment23_1b4_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/experiment23_1b4_report.md):
- **VRAM budget:** `4,096 MiB` physical -> **`~3,900 MiB` (`3.81 GiB`) CUDA usable** (less `~150–350 MiB` when desktop/WebKitGTK runs).
- **GPU H2D PCIe bandwidth:** **`PCIe Gen3 x4`**, measured pinned DMA = **`2.735 GB/s`**.
- **NVMe storage bandwidth:** **`PCIe Gen3 x2`** (PCH Root Port #9 hardware limit), measured = **`~948–1,047 MB/s`**.
- **System RAM:** `16 GiB` physical (`~10–12 GiB` available under normal desktop load; Drama 3 swaps above `~2.5 GiB` free guard).

### Path 1: Official BF16 (`8.497 GiB` Transformer + `1.743 GiB` Codec) — **Infeasible & Slower**
1. **Which tensors must copy / cannot fit on GPU simultaneously?**
   - `100%` of the `36` Slow-AR layers (`6.768 GiB`) + `4` Fast-AR layers (`~1.0 GiB`) + active KV cache execute **every frame** (no MoE sparsity!).
   - With `~3.81 GiB` usable VRAM, at least `4.7–5.5 GiB` of weights must remain outside VRAM.
2. **Can weights stay in CPU RAM cleanly?**
   - Attempting to keep `8.50 GiB` BF16 transformer + `1.74 GiB` DAC + PyTorch runtime (`~1.5–2.0 GiB` + `1–2 GiB` pinned staging/page cache) in `16 GiB` RAM leaves virtually zero margin under Linux desktop (`3.8–5.5 GiB` OS/GUI), triggering `kswapd` / `pswpout` thrashing.
   - Streaming from NVMe (`~1.05 GB/s`) or pinned H2D (`2.735 GB/s`):
     - Even *best-case* zero-NVMe-wait pinned H2D of `~7.7 GiB/frame` at `2.735 GB/s` = **`~2.82 s/frame` (estimate)** + compute!
     - Over NVMe (`~1.05 GB/s`), reading `~5–7 GiB/frame` = **`~5–7 s/frame` (estimate)**.
   - **Result:** Official BF16 S2-Pro is **much slower** than Drama 3 (`~1.03 s/frame`, `31.7s` for 29 frames), despite S2-Pro having ~`9×` fewer total parameters, because Drama 3 only reads/transfers sparse active MoE experts (`8/256`) and hits its `160`-slot VRAM cache rather than streaming dense BF16 weights every step.
3. **Would pinned memory + async H2D rescue BF16?**
   - No. Async H2D hides transfer *latency* only when compute > transfer or when bytes/frame are small (`< ~1 GiB/frame`). On `7.7 GiB/frame` BF16 vs `2.735 GB/s` Gen3 x4, compute on an RTX 3050 (`batch=1` GEMV) is **< 0.15 s/frame**, so `2.82 s/frame` is strictly PCIe-bandwidth-bound.

### Path 2: Hybrid / Quantized 4-Bit (`Q4_K_M` ~`2.59 GiB` Transformer) — **Fits VRAM Only Quantized**
1. **Memory Math (Estimated from Observed GGUF Sizes):**
   - **Phase A (Slow-AR + Fast-AR generation):**
     - `Q4_K_M` Slow-AR + Fast-AR GGUF: **`2,654 MiB` (`2.592 GiB`)**.
     - GQA KV Cache (`8` KV heads × `128` dim × `36` layers + `4` Fast layers): at `1,000` context tokens BF16 = `~141 MiB` (dramatically smaller than unquantized attention intermediates, though note Drama 3 has `2` KV heads across `10` full_attn layers = `~20 MiB`).
     - CUDA activations, driver context, scratchpad: `~350–500 MiB`.
     - **Total Phase A VRAM:** **`~3,150–3,300 MiB`** — fits inside `3.81 GiB` (`~3,900 MiB`) if **zero DAC codec weights** are resident at the same time (or with `~200–400 MiB` of tied embeddings kept on CPU / 2–4 layers streamed at `< 15 ms/frame`).
   - **Phase B (DAC Waveform Decode — Strict Two-Phase Swap):**
     - Unload transformer (`cuda.empty_cache()`), then load DAC `codec.pth` (`1.743 GiB` BF16/FP32 or `0.885 GiB` `Q4_K_M` GGUF) — identical lifecycle to our existing `PromotedDrama3Engine`!
2. **Which tensors stay on CPU / reuse behavior?**
   - Token embeddings (`155,776 × 2560`, only looked up once per time step) can remain on CPU RAM if tight on VRAM (`1` row copy = `5 KiB/frame`).
   - Slow-AR + Fast-AR weights are loaded **once per session / kept pinned in VRAM** across all frames — **eliminating per-frame NVMe & H2D copies entirely!**
   - **Estimated Speed (4-bit Resident vs. Drama 3):**
     - `mach9243/s2-pro-gguf` measured `RTF 1.3` on RTX 3090 (`936 GB/s` VRAM bandwidth). Scaling by memory-bandwidth ratio to RTX 3050 Mobile (~`192 GB/s`) + CPU/VRAM headroom limits yields an **estimate** of **`RTF ~4–6` (~`0.18–0.28 s/frame`)** — roughly **`4×–5×` faster than Drama 3 (`~1.03 s/frame`, RTF `22.15×`)** purely because **zero per-frame weight streaming occurs**. *(Note: This is an unmeasured estimate; quantized S2-Pro latency was not benchmarked per experiment rules.)*

---

## 4. Compatibility With Existing Environment (`drama3-airllm`)

Inspected `/home/kali/.pyshare/environments/drama3-airllm/` via `importlib.metadata`:
- **Present:** `torch==2.6.0` (CUDA 12.4), `transformers==5.19.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `accelerate==1.15.0`, `einops==0.8.2`, `soundfile==0.14.0`, `scipy==1.18.1`, `triton==3.2.0`.
- **Missing vs. Official `fishaudio/fish-speech` (`pyproject.toml`):** Upstream pins `torch==2.8.0`, `torchaudio==2.8.0`, `descript-audio-codec`, `hydra-core`, `einx==0.2.2`, `librosa`, `resampy`, `silero-vad`, `ormsgpack`, `opencc-python-reimplemented`, `tiktoken`, `modelscope`.
- **Missing for 4-bit Python Quantization:** Neither `bitsandbytes` nor `llama-cpp-python` is installed.
- **Conclusion:** Official `fish-speech` / `sglang-omni` **cannot** run in `/home/kali/.pyshare/environments/drama3-airllm/` without modifying packages (`torch` bump + 10+ dependencies). Only:
  1. A **standalone `s2.cpp` binary** (C++/CUDA external subprocess, zero Python env changes), **OR**
  2. A minimal custom PyTorch 2.6 `W4A16` / GGUF dequantizing adapter (significant engineering effort)  
  would leave the existing Python environment intact.

---

## 5. Architecture & UI/API Reuse Without Touching Drama 3

Our existing backend + Tauri 2 Stitch UI can host multiple models cleanly **without touching `src/drama3_optimized_engine.py`, `src/inference.py`, or `src/dac_codec.py`**:
- **Directly Reusable (Zero Drama 3 Impact):**
  - [engine_host/adapter.py](file:///home/kali/Desktop/Drama3-AirLLM/engine_host/adapter.py) (`AudioModelAdapter` protocol, `GenerateRequest`, `GenerateResult`, `ReferenceInput`).
  - Rust Axum API (`127.0.0.1:8765`), SQLite `voice_profiles`, consent gating, `character_profiles` (including portrait images), FIFO single-GPU lock, Linux PSI memory guard, and all 8 Stitch UI views (`Generate Audio`, `Studio / Dialogue`, `Voice Library`, `Voice Cloning`, `Characters`, `History`, `Settings`).
- **Required Glue (Small, Isolated):**
  - [server/crates/api/src/lib.rs](file:///home/kali/Desktop/Drama3-AirLLM/server/crates/api/src/lib.rs#L604) currently rejects `req.model != "drama-3"`; would need multi-model registry routing.
  - [engine_host/worker.py](file:///home/kali/Desktop/Drama3-AirLLM/engine_host/worker.py) currently instantiates one `--model-dir` with `Drama3ProductionAdapter`; supporting a second model requires switching/unloading adapters on demand (4 GiB VRAM cannot keep two engines warm).
  - **Voice Reference Compatibility Caution:** Both Drama 3 and S2-Pro use a `10`-codebook `44.1 kHz` `codec.pth` of identical byte size (`1,871,099,728 B`), **but** until SHA-256 equality of weights and semantic codebook ID alignment (`semantic_start_token_id` = `248099` in Drama 3 vs `151678` in S2-Pro!) are verified, cached `.codes.pt` files should either be re-encoded per model or validated carefully before sharing.

---

## 6. Expected Quality & Functional Trade-Offs

| Aspect | Drama 3 (Current Local FP8) | S2-Pro (`Q4_K_M` Hypothetical 4 GiB Build) |
| :--- | :--- | :--- |
| **Precision Impact** | Official `bsgemm-moe` FP8 (`40B` sparse capacity) | Lossy `4-bit` quantization of `4.56B` dense weights (higher risk of prosody/multilingual degradation, especially if `codec` is also quantized to `Q4_K_M`) |
| **Inline Controls** | `[tag]` & `<\|speaker:N\|>` pass-through | Specifically RL-aligned for `15,000+` open-ended `[tag]` prosody controls + multi-turn dialogue |
| **Multilingual Breadth** | 83 languages (`252k` vocab) | 80+ languages (`155k` vocab, Tier 1: `en/zh/ja`, Tier 2: `ar/fr/es/ko/...`) |
| **4 GiB Reference Budget** | Tight (`<= ~15s` / 323 frames safe in VRAM) | Larger KV (`8` vs `2` KV heads = `~3.5×` KV bytes/token), though lower weight footprint (~`2.6 GiB` Q4 vs `480 MiB` cache + `~1.0 GiB` embeddings) |
| **Disk Usage** | `38.65 GiB` already present | `+3.48–10.26 GiB` (manageable inside `29 GiB` free, tight if keeping both + future audio/builds) |

---

## 7. License Implications (Critical Finding)

| Clause | Drama 3 (`models/drama-3/LICENSE`) | S2-Pro (`fishaudio/s2-pro/LICENSE.md`) |
| :--- | :--- | :--- |
| **License Name** | **Fish Audio Community License Agreement (v1.0, Oct 13, 2026)** | **Fish Audio Research License Agreement (Updated Mar 7, 2026)** |
| **Research / Personal Testing** | Permitted free | Permitted free |
| **Commercial Use** | **Permitted free below `$500,000 USD` aggregate Annual Revenue** (Section III(a)) | **PROHIBITED** (Section III: *"Any use ... for a Commercial Purpose requires a separate written license agreement from Fish Audio"*) |
| **Hosting / Product SaaS / Internal Business** | Allowed under `< $500k` revenue cap | Requires prior commercial deal via `business@fish.audio` |
| **Quantized / Derivative Weights** | Same Community License terms | Bound by identical **Research-Only** restrictions (`mach9243/s2-pro-gguf`, `groxaxo/s2-pro-BnB-4Bits`, etc.) |
| **Attribution** | Notice + license copy on redistribution | Must display **"Built with Fish Audio"** prominently + Fish Audio Research License notice |

**Commercial Takeaway:** Even if `Q4_K_M` GGUF runs faster on RTX 3050 4 GiB, **you cannot legally ship or monetize S2-Pro in a commercial app or paid service without first negotiating a custom commercial license with Fish Audio.**

---

## 8. Final Recommendation & Path Forward

### Recommendation: **`NO-GO` for S2-Pro Production Adoption or Replacement of Drama 3**
- **Primary reasons:**
  1. **License incompatibility:** S2-Pro prohibits commercial usage without a negotiated license, whereas Drama 3 allows commercial usage up to `$500k` annual revenue.
  2. **Official BF16 failure on 4 GiB VRAM:** Dense `8.50 GiB` BF16 weights cannot fit in VRAM or run faster via streaming (`~2.8–7.3 s/frame` estimated vs Drama 3's `~1.03 s/frame`).
  3. **Dependency mismatch:** Upstream `fish-speech` / `sglang-omni` requires `torch==2.8.0` + `torchaudio` + 10+ uninstalled packages incompatible with the frozen PyTorch 2.6 runtime.

### Recommended Actions Instead
1. **Keep Drama 3 as the sole commercial local engine**, and consider promoting the already-validated [Exp23CombinedEngine (23.1B-4)](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/exp23_1b4_report.md) (`+1.41 s` / `+4.26%` speedup over current production `Comb17`, already passing `6/6` pairs and byte-exactness gates — kept separate and unpromoted here).
2. **Optional Non-Commercial R&D Exception (Only if you specifically need non-commercial prototyping or plan to purchase a Fish Audio S2 commercial license):**
   - Do **not** pull official BF16 `fishaudio/s2-pro` or `sglang-omni` into `drama3-airllm`.
   - Instead, evaluate an **external C++/CUDA `s2.cpp` subprocess (`Q4_K_M` GGUF `2.59 GiB` transformer + `FP16`/`Q8_0` or `Q4_K_M` codec in sequential unload-swap)** wrapped behind a thin `AudioModelAdapter` (`engine_host/s2_cpp_adapter.py`) so Drama 3's Python environment and checksums remain 100% untouched.
