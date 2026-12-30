# MOSS-TTS v1.5 Delay 8B — Phase 0: Architecture & Feasibility Audit

**Date:** 2026-12-10  
**Scope:** Read-Only Technical Feasibility Audit (zero weight downloads, zero package installs, zero environment modifications, zero inference runs, zero DRAMA3 production edits)  
**Target Model:** `OpenMOSS-Team/MOSS-TTS-v1.5` (`MossTTSDelay-8B v1.5`, **not** Local Transformer 4B)  
**Official Repository:** `https://github.com/OpenMOSS/MOSS-TTS`  
**Target Hardware:** NVIDIA RTX 3050 Laptop (`4 GiB` VRAM / `~3.81 GiB` usable, `PCIe Gen3 x4` H2D `~2.735 GB/s`), Intel i5-11320H (`4C/8T`), `16 GiB` System RAM, NVMe (`PCIe Gen3 x2` `~1.05 GB/s`, `~29 GiB` free disk), Linux, CUDA `12.4`, PyTorch `2.6.0+cu124` (`/home/kali/.pyshare/environments/drama3-airllm/`).

---

## Executive Verdict: **NO-GO for DRAMA3-Style Streaming · CONDITIONAL GO (R&D Only) for `llama.cpp` Q4_K_M**

1. **NO-GO for BF16 / INT8 / DRAMA3-Style Layer Streaming:**  
   Unlike DRAMA3 (`40B` sparse MoE with only `8/256` active experts per token), **MossTTSDelay-8B v1.5 is 100% dense** (`~8.49B` params, `15.81 GiB` BF16 across `4` safetensors shards). Every single generated frame at `12.5 Hz` touches **all 36 dense layers (`12.94 GiB` BF16)** plus `33` untied embedding/LM-head tables (`~2.87 GiB` BF16). Streaming dense BF16 weights over `2.735 GB/s` PCIe H2D incurs a **minimum `~5.08 s/frame` transfer floor** (even worse with `16 GiB` RAM swapping against NVMe `1.05 GB/s`), making it **~5×–14× slower** than DRAMA3 (`~1.03 s/frame`).
2. **NO-GO for Simultaneous Backbone + Audio Tokenizer Residency:**  
   `MOSS-Audio-Tokenizer` (`Cat` Causal Transformer) is **1.6B–2.0B parameters** (`~7.1 GB` BF16 for v1, `~8.5 GB` BF16 for v2, `~14 GB` FP32 ONNX). Combined with `MossTTSDelay-8B` (`15.81 GiB` BF16, or `~7.8–8.1 GB` in `Q4_K_M` GGUF + `.npy` heads), the two models **exceed both `3.81 GiB` VRAM and `16 GiB` host RAM**, and consume **`~22–24 GiB` of the `29 GiB` free NVMe disk**.
3. **CONDITIONAL GO (Isolated R&D Only) via Official `moss_tts_delay/llama_cpp` (`Q4_K_M` GGUF):**  
   OpenMOSS provides an official `llama.cpp` GGUF pipeline (`OpenMOSS-Team/MOSS-TTS-GGUF`) + PyTorch/ONNX audio tokenizer. Running `Q4_K_M` (`4.8–5.1 GB` backbone) with partial GPU layer offload (`~20/36` layers in `~3.0 GiB` VRAM) and strict **two-phase unloading** (Phase A: AR token generation -> unload; Phase B: Audio Tokenizer decode) is technically possible for R&D **only if** disk space is freed (`>= 30 GiB` free), a separate Python environment is used, and `16 GiB` host RAM swap pressure during the `7.1–14 GB` tokenizer decode phase is accepted.
4. **Strategic Advantage (Apache 2.0 + Explicit Arabic `language="ar"`):**  
   Unlike Fish Audio S2-Pro (`Fish Audio Research License`, non-commercial), MOSS-TTS v1.5 is licensed under **Apache 2.0** (commercially permissive) and supports explicit `language="ar"` conditioning. It is a strong candidate for a **`>= 12–16 GiB` VRAM / `32 GiB` RAM** deployment, not a fast fit for a `4 GiB` VRAM laptop.

---

## 1. Architecture Diagram (`MossTTSDelay-8B v1.5`)

```text
  [Text + Optional Language Tag (language="ar")]          [Reference Audio WAV (Optional)]
                        |                                                 |
                        v                                                 v
        Qwen3 BPE Tokenizer (vocab=155,648)             MOSS-Audio-Tokenizer Encoder (Cat)
                        |                                (~1.6B-2.0B Causal Transformer, 12.5 Hz)
                        v                                                 |
         embed_tokens (155,648 x 4096)                                    v
                        |                                    32-Channel RVQ Reference Codes
                        +------------------------+------------------------+
                                                 |
                                                 v
                     32x Audio Embeddings (emb_ext: 32 x 1024 x 4096)
                         [Summed / Projected with Delay Offsets]
                                                 |
                                                 v
               +-------------------------------------------------------------------+
               |  Qwen3-8B Dense Transformer Backbone (36 Layers, AR @ 12.5 Hz)    |
               |  hidden=4096, inter=12288 (SwiGLU), 32 Q heads / 8 KV heads (GQA) |
               |  KV Cache: 144 KiB/token (BF16) across all 36 layers              |
               +-------------------------------------------------------------------+
                                                 |
                      +--------------------------+--------------------------+
                      v                                                     v
         Text LM Head (4096 -> 155,648)                 32x Parallel Audio LM Heads (lm_heads)
                      |                                  (4096 -> 1024 each; staggered Delay Pattern)
                      v                                                     |
               Stop / Text Tokens                                           v
                                                            De-delayed 32-Channel RVQ Codes
                                                                            |
                                                                            v
                                                       MOSS-Audio-Tokenizer Decoder (Cat, Non-AR)
                                                                            |
                                                                            v
                                                                 24 kHz / 48 kHz Waveform
```

---

## 2. Exact Parameter & Checkpoint Inventory

Derived from `OpenMOSS-Team/MOSS-TTS-v1.5` `config.json`, `OpenMOSS/MOSS-TTS` (`moss_tts_delay/configuration_moss_tts.py`, `modeling_moss_tts.py`), and Hugging Face repository listings.

### 2.1 `MossTTSDelay-8B v1.5` (`OpenMOSS-Team/MOSS-TTS-v1.5`)
- **Language Backbone (`language_config` — Qwen3-8B):**
  - `num_hidden_layers`: `36`
  - `hidden_size`: `4096`
  - `intermediate_size`: `12288` (dense SwiGLU: `gate_proj`, `up_proj`, `down_proj`)
  - `num_attention_heads`: `32`, `num_key_value_heads`: `8` (4:1 GQA), `head_dim`: `128`
  - `vocab_size`: `155648` (untied `embed_tokens` + `lm_head`)
  - Per-layer params: `192,946,432` (**`368.02 MiB` BF16 / layer**)
  - All 36 layers: `6,946,071,552` params (**`12.938 GiB` BF16**)
- **Delay-Pattern Embeddings & Multi-Head Output (`moss_tts_delay`):**
  - `n_vq`: `32` (`n_vq_for_inference = 12` supported in 48 kHz local configs), `audio_vocab_size`: `1024`
  - `embed_tokens` (`155,648 × 4096`): `637.53M` params (`1,216.0 MiB` BF16)
  - Text `lm_head` (`155,648 × 4096`, untied): `637.53M` params (`1,216.0 MiB` BF16)
  - `32` Audio Embedding tables (`emb_ext`): `~134.2M` params (`~256 MiB` BF16)
  - `32` Parallel Audio LM heads (`lm_heads`): `~134.2M` params (`~256 MiB` BF16)
  - *(Verified in `OpenMOSS-Team/MOSS-TTS-GGUF`: `embeddings/` is `~1.5 GB` and `lm_heads/` is `~1.5 GB` as `.npy` matrices.)*
- **Total `MossTTSDelay-8B v1.5` Parameters & Shards:**
  - **Total Params:** `~8.49B` (`~15.81 GiB` BF16 across `4` Safetensors shards: `~4.59 + ~4.58 + ~4.64 + ~2.00 GiB`, indexed by `model.safetensors.index.json`).
  - **Sharding & Layer Independence:** Yes — `model.safetensors.index.json` maps `model.layers.{0..35}.*` cleanly per layer (`368.02 MiB` BF16/layer), enabling individual layer reads, though dense execution requires all 36 layers on every token.

### 2.2 Audio Tokenizer (`MOSS-Audio-Tokenizer` / `v2`)
- **Architecture:** `Cat` — CNN-free Causal Transformer operating at `12.5 Hz` frame rate (`32` RVQ codebooks, `24 kHz` v1 / `48 kHz` stereo v2).
- **Parameters & Checkpoint Sizes:**
  - `OpenMOSS-Team/MOSS-Audio-Tokenizer`: `~1.6B` params, **`~7.1 GB`** BF16 Safetensors.
  - `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`: up to **`2.0B`** params, **`~8.5 GB`** BF16 Safetensors (`3` shards).
  - `OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX`: **`~14 GB`** FP32 ONNX (`encoder.onnx` + `decoder.onnx`).
- **Simultaneous Residency:** Autoregressive generation uses **only** `MossTTSDelay-8B` (once reference audio is encoded); Audio Tokenizer decoding is **non-autoregressive** over the generated RVQ codes and can run in a separate phase.

---

## 3. Memory Budget Estimates (`3.81 GiB` VRAM / `16 GiB` RAM)

*(KV Cache per token in BF16 = `2 × 36 × 8 × 128 × 2 B = 144 KiB/token`; at 1,024 context = `144 MiB`, at 2,048 context = `288 MiB`. CUDA context + PyTorch runtime overhead = `~250–350 MiB`.)*

| Configuration | Model Weights | KV Cache (1K–2K ctx) | Activations + Workspace | Audio Tokenizer | CUDA Runtime | Total Peak Footprint | Fits 4 GiB VRAM / 16 GiB RAM? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Full BF16 (PyTorch)** | `15.81 GiB` | `144–288 MiB` | `~200–400 MiB` | `7.1–8.5 GB` | `~350 MiB` | **`~23.6–25.3 GiB`** | **NO** (Exceeds both VRAM & RAM) |
| **2. INT8 (W8A16)** | `~7.91 GiB` | `144–288 MiB` | `~200–400 MiB` | `~7.1 GB` (BF16) | `~350 MiB` | **`~15.7–16.0 GiB`** | **NO** (Exceeds VRAM; exhausts 16 GiB RAM) |
| **3. INT4 (`Q4_K_M` GGUF + `.npy` heads)** | `~4.8–5.1 GB` + `~3.0 GB` heads | `144–288 MiB` | `~150–300 MiB` | `~7.1 GB` (BF16) or `~14 GB` (ONNX) | `~300 MiB` | **`~8.4 GB` (Phase A) + `~7.1–14 GB` (Phase B)** | **NO simultaneously; CONDITIONAL with two-phase unload** |
| **4. CPU-Resident BF16 + GPU Layer Streaming** | `15.81 GiB` (RAM) + `0.72 GiB` (2 GPU ping-pong layers) | `144–288 MiB` | `~200 MiB` | `7.1–8.5 GB` | `~350 MiB` | **`~16.6 GiB` RAM** (Phase A) + **`8.5 GB`** (Phase B) | **NO** (15.8 GiB weights + OS/desktop swaps in 16 GiB RAM) |
| **5. Hybrid `Q4_K_M` GPU Cache + CPU Offload** | `~2.9 GiB` (`~20` layers VRAM) + `~5.0 GB` (CPU RAM) | `144–288 MiB` | `~200 MiB` | `~7.1 GB` (Phase B only) | `~300 MiB` | **`~3.6 GiB` VRAM** + **`~5.2 GiB` RAM** (Phase A) | **YES for Phase A only**; Phase B (`7.1–14 GB` tokenizer) tight on 16 GiB RAM |

---

## 4. Feasibility of CPU/GPU Streaming vs. DRAMA3 Engine

Comparing `MossTTSDelay-8B` against `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py)):

1. **Sparse MoE vs. 100% Dense Execution (Decisive Difference):**
   - DRAMA3 streams only **`8 / 256` active FP8 experts** per layer (`Comb17` caches the hottest `160` experts in `480.12 MiB` VRAM), touching `~1.1–1.3 GiB` total weights/frame.
   - MOSS-TTS-8B is **100% dense**: all `36` layers (`12.94 GiB` BF16 / `~4.8 GB` Q4_K_M) are required on **every** generated `12.5 Hz` frame. Caching a subset of layers in VRAM still leaves the remaining layers needing per-frame compute or H2D transfer.
2. **Custom Safetensors Streaming Loader + Pinned Memory:**
   - Technically feasible via `model.safetensors.index.json` (`368.02 MiB` BF16/layer), and pinned ping-pong staging (`2 × 368 MiB = 736 MiB`) could overlap layer `L+1` H2D with layer `L` compute.
   - **However, math defeats BF16 streaming:** On `PCIe Gen3 x4` (`2.735 GB/s`), transferring `12.94 GiB` + `~1.0 GiB` active heads per frame = **`~5.08 s/frame` minimum** (at `12.5 Hz`, `RTF > 63×` — 1 second of audio would take `> 63 seconds`!).
   - Even with **4-bit CPU weights + on-GPU dequantization**, `~4.8 GB / 2.735 GB/s` = `~1.75 s/frame` minimum H2D floor, slower than running `Q4_K_M` CPU layers directly in `llama.cpp` without PCIe copying!
3. **Attention & KV Cache:**
   - GQA (`8` KV heads, `head_dim = 128`) makes KV cache very small (`144 KiB/token`, `< 300 MiB` at `2048` tokens) — **not** a bottleneck.
4. **Delay-Pattern Multi-Head Scheduling:**
   - `33` heads (`1` text + `32` RVQ codebooks) run only **once per frame** after layer 35, using `~1.47 GiB` BF16 (`~0.75 GiB` INT8) weights. Running them via `llama-cpp-torch` (GPU/CPU) or quantized projection adds minimal scheduling complexity, though `1.5 GB` F16 `.npy` `lm_heads` in `OpenMOSS-Team/MOSS-TTS-GGUF` should stay on CPU or be quantized to INT8/Q4.
5. **Audio Tokenizer Strategy:**
   - Because `MOSS-Audio-Tokenizer` is `7.1–8.5 GB` BF16 (`14 GB` FP32 ONNX), it **must** use strict two-phase execution (unload AR backbone before loading Audio Tokenizer) and avoid the `14 GB` FP32 ONNX file on a `16 GiB` RAM machine.

---

## 5. Recommended Quantization Strategy

1. **Primary Candidate (R&D Only): `Q4_K_M` GGUF Backbone (`4.8–5.1 GB`) + Hybrid GPU/CPU (`llama.cpp`)**
   - Keep `~20` transformer layers (`~2.8–3.0 GiB`) + KV cache (`~0.2 GiB`) + CUDA runtime (`~0.3 GiB`) resident in `3.81 GiB` VRAM (`~3.4–3.5 GiB` peak VRAM).
   - Execute remaining `~16` layers (`~2.0 GB`) + `embeddings/` (`~1.5 GB`) + `lm_heads/` (`~1.5 GB`) on the i5-11320H CPU (`4` threads).
2. **Audio Tokenizer Phase:**
   - **Do NOT use `MOSS-Audio-Tokenizer-ONNX` (`14 GB` FP32)** on `16 GiB` RAM.
   - Use PyTorch BF16 (`~7.1 GB` v1) unloaded from CPU/disk in Phase B after unloading `llama.cpp`, or INT8 weight-only quantization on CPU if validated without RVQ degradation.

---

## 6. Main Performance & Resource Bottlenecks

1. **Disk Space (`29 GiB` free NVMe):** `MOSS-TTS-GGUF` (`~8 GB`) + `MOSS-Audio-Tokenizer` (`~7.1–14 GB`) leaves near-zero headroom alongside existing DRAMA3 (`38.65 GiB`) and S2-Pro (`3.34 GiB`).
2. **Host RAM (`16 GiB` total / `~10–12 GiB` usable):** `~8 GB` Phase A + `~7.1 GB` Phase B leaves zero margin for OS/desktop if any caching overlaps, risking `pswpout` / kswapd stalls on `PCIe Gen3 x2` NVMe (`1.05 GB/s`).
3. **CPU-Offloaded Dense Layers + `1.5 GB` `lm_heads`:** Running `~16` dense 8B layers + `33` F16 LM heads on 4 CPU cores limits AR speed compared to S2-Pro (`2.59 GiB` Q4_K_M, `36/36` layers 100% resident on RTX 3050 at `~71 ms/frame`).
4. **Audio Tokenizer Decoding Latency:** Decoding `1.6B–2.0B` causal transformer parameters on CPU (`16` threads not available; `4C/8T`) will be a major post-AR bottleneck (similar to or heavier than S2-Pro's Phase 1.5 CPU codec before stride tuning).

---

## 7. Dependency & License Audit

### 7.1 Environment Isolation Plan
- **Current Protected Environment:** `/home/kali/.pyshare/environments/drama3-airllm/` (`PyTorch 2.6.0+cu124`). **Must remain untouched.**
- **Upstream MOSS-TTS Requirements (`pyproject.toml`):**
  - `torch-runtime` specifies `torch==2.9.1+cu128`, `transformers==5.0.0`, `torchaudio==2.9.1+cu128`, `torchcodec==0.8.1`, `accelerate>=1.10.1`.
  - `llama-cpp` stack requires `numpy>=2.0`, `pyyaml>=6.0`, `tokenizers>=0.20`, `soundfile>=0.12` (+ `llama-cpp-python` / `llama.cpp` CUDA build), and optional `onnxruntime-gpu>=1.19` or `torch>=2.4` (`llama-cpp-torch`).
- **Isolation Plan:** If Phase 1 is ever approved, create a standalone venv outside PyShare (e.g. `experiments/moss_tts_phase1/.venv`, Python 3.10–3.12) using `llama-cpp` + existing CUDA 12.4 toolkit, without touching PyShare or DRAMA3.

### 7.2 License Audit
- **Code & Model Weights (`OpenMOSS/MOSS-TTS`, `OpenMOSS-Team/MOSS-TTS-v1.5`, `MOSS-Audio-Tokenizer`):** **Apache License 2.0**.
- **Commercial Implications:** **Permits commercial use, modification, and distribution** (with standard Apache 2.0 notice/attribution preservation) — no `$0` non-commercial restriction like S2-Pro's `Fish Audio Research License`.

---

## 8. Arabic Support Assessment

- **Official Support & Parameter:** MOSS-TTS v1.5 supports `31` languages including **Arabic (`ar`)**, activated explicitly via processor message construction:
  `processor.build_user_message(text=text_ar, language="Arabic")` (or `language="ar"` in pipeline configs).
- **Documented Limitations & Risks:**
  1. **MSA Bias vs. Regional Dialects (e.g. Tunisian):** Baseline multilingual training strongly favors **Modern Standard Arabic (MSA / Fusha)**. Regional dialects (Tunisian, Maghrebi, Egyptian, Levantine, Gulf) are not guaranteed to sound authentic out-of-the-box and frequently exhibit MSA accent drift without fine-tuning.
  2. **Diacritics (*Tashkeel*):** End-to-end neural tokenization helps on ambiguous homographs when lightly diacritized, but overly dense or inconsistent manual *tashkeel* can introduce unnatural pauses or prosodic artifacts.
  3. **Code-Switching:** Supports Arabic–English / Arabic–French code-switching structurally, but rapid mid-sentence switching can cause accent bleed or alignment glitches.
  4. **Voice Cloning & Long-Form:** Cross-lingual cloning (e.g. English reference -> Arabic speech) transfers speaker timbre but can leak source-language rhythm/cadence; noisy references degrade cloning quality, and long-form emotional prosody may flatten over extended passages.

---

## 9. Proposed Phase 1 Experiment Plan (Only If Disk Space Is Freed)

If you still wish to benchmark `MOSS-TTS v1.5` (`Q4_K_M`) empirically on this laptop:
1. **Prerequisite Gate:** Free `>= 25–30 GiB` NVMe space so `>= 50 GiB` is available before downloading.
2. **Isolated Setup:** Build `llama.cpp` (CUDA sm_86, reusing existing portable CMake 4.5.1) + isolated venv in `experiments/moss_tts_phase1/` (zero changes to PyShare or DRAMA3).
3. **Minimal Asset Acquisition:** Download `OpenMOSS-Team/MOSS-TTS-GGUF` (`Q4_K_M` + `embeddings/` + `lm_heads/` + `tokenizer/`) and `OpenMOSS-Team/MOSS-Audio-Tokenizer` (`~7.1 GB` BF16; skip `14 GB` ONNX).
4. **Two-Phase Smoke Benchmark:**
   - **Phase A:** Run `moss-tts-llama-cpp` with `n_gpu_layers=20`, `threads=4`, generating RVQ codes for `Hello world!` and an Arabic MSA + Tunisian dialect test prompt, then exit/unload cleanly.
   - **Phase B:** Decode RVQ codes via `MOSS-Audio-Tokenizer` alone (`device="cpu"` or chunked GPU offload if feasible), measuring `pswpout`, peak RAM, peak VRAM, total E2E latency, and Arabic perceptual quality.
5. **Decision Gate:** Compare E2E speed and Arabic quality directly against DRAMA3 (`~1.03 s/frame`, `44.1 kHz`, Apache/Community-cleared) and S2-Pro (`~0.20 s/frame` E2E, research-only).
