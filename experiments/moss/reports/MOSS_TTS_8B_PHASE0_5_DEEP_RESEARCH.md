# MOSS-TTS v1.5 Delay 8B — Phase 0.5: Deep Architecture & Optimization Research

**Date:** 2026-12-10  
**Scope:** Read-Only Architecture & Optimization Research (zero downloads, zero package installs, zero environment creation, zero edits to PyShare, DRAMA3, S2-Pro, or Desktop UI)  
**Target Model:** `OpenMOSS-Team/MOSS-TTS-v1.5` (`MossTTSDelay-8B v1.5`)  
**Target Hardware:** RTX 3050 Laptop (`3.81 GiB` usable VRAM, Ampere `sm_86`, `PCIe Gen3 x4` `~2.735 GB/s` H2D), Intel i5-11320H (`4C/8T`, Tiger Lake, AVX-512F/VNNI, **no** `avx512_bf16`), `16 GiB` DDR4 RAM (`~30 GB/s` sustained), NVMe (`PCIe Gen3 x2` `~1.05 GB/s`, `~29 GiB` free), CUDA `12.4`, PyTorch `2.6.0+cu124`.

---

## 1. Architecture Map & Execution Path (`MossTTSDelay-8B v1.5`)

### 1.1 Full Inference Execution Path (Text -> Waveform)
```text
[Stage 1: Text & Reference Conditioning — Executed Once]
  Text + language="ar" -> Qwen3 BPE Tokenizer (vocab=155,648)
  Reference WAV (opt)  -> MOSS-Audio-Tokenizer-v2 Encoder (12L Causal Transformer, d=768, 12 heads, ff=3072)
                          Downsample 3840x -> 12.5 Hz RVQ codes (32 codebooks, vocab=1024)

[Stage 2: Autoregressive Delay-Pattern Loop — Executed Every 12.5 Hz Frame]
  Input sum:  embed_tokens(x_text) + sum_{i=1..N_q} emb_ext[i](x_audio_i)   [N_q = 32, or 12 via n_vq_for_inference]
              (staggered diagonal Delay Pattern: channel c of frame t emitted at step t + c)
       |
       v
  Qwen3-8B Dense Backbone (36 layers, hidden=4096, SwiGLU inter=12288, 32 Q / 8 KV GQA, head_dim=128)
  - Weights/layer: 192.95M params = 368.02 MiB BF16 (~133.8 MiB Q4_K_M)
  - Total 36 layers: 6.946B params = 12.938 GiB BF16 (~4.70 GiB Q4_K_M)
  - KV Cache: 144 KiB/token BF16 (4 KiB/token/layer)
       |
       v
  Parallel Output Heads (33 heads: 1 text lm_head [155,648x4096] + 32 audio lm_heads [1024x4096])
  - Stopping: Text head emits EOS/stop token -> flush remaining N_q - 1 delay steps -> de-delay RVQ matrix

[Stage 3: Non-Autoregressive Audio Decoding — Executed Once (or Chunked) After AR]
  De-delayed RVQ codes (12.5 Hz) -> MOSS-Audio-Tokenizer-v2 Decoder (Causal Transformer, d=1280, 20 heads, ~1.8B params)
                                 -> 48 kHz Stereo Waveform
```

### 1.2 Component Execution Frequency & Lifecycle
- **Executed Every Frame (AR Critical Path):** `embed_tokens` + `emb_ext[1..N_q]` (O(1) row lookup), all `36` dense Qwen3-8B layers (`12.94 GiB` BF16), and all `1 + N_q` `lm_heads` (`~1.44 GiB` BF16). **Nothing in the 36-layer backbone is sparse** (unlike DRAMA3's `8/256` MoE experts).
- **Executed Once / Separately (Non-AR):** Audio Tokenizer Encoder (`12` layers, `d=768`, small) and Audio Tokenizer Decoder (`d=1280`, `20` heads, `~7.5 GB` BF16) operate **outside** the AR loop and can run in separate phases or processes.

---

## 2. Optimization Opportunity Matrix

| Optimization | Support & Implementation Path | Expected Benefit | Risks & Hardware Limits (`sm_86`, 4 GiB VRAM, 16 GiB RAM) |
| :--- | :--- | :--- | :--- |
| **BF16 / FP16** | Native PyTorch (`sdpa` / `flash_attention_2`) | Exact baseline quality | **Unviable resident** (`15.81 GiB` + `7.92 GiB` > 4 GiB VRAM & 16 GiB RAM); BF16 layer streaming = `~5.08 s/frame` H2D floor. |
| **FP8 (E4M3)** | Custom `sm_86` register dequant (like DRAMA3 `dequantize_fp8_blockwise`) | 50% weight size (`~7.9 GiB`) | RTX 3050 (`sm_86`) lacks native FP8 Tensor Cores (`sm_89+`); `~7.9 GiB` still exceeds 4 GiB VRAM and needs `~2.9 s/frame` if streamed. |
| **INT8 (W8A16)** | `bitsandbytes` / `torchao` / `GGUF Q8_0` | 50% weight size; native `sm_86` INT8 Tensor Cores | `~8.74 GB` (`Q8_0`) still exceeds `3.81 GiB` VRAM; good for **`lm_heads` (`1.44 -> 0.72 GiB`)** & **Tokenizer Decoder**. |
| **INT4 (`Q4_K_M` / AWQ / GPTQ / NF4)** | `OpenMOSS/MOSS-TTS` `llama.cpp` (`Q4_K_M` `~4.70 GiB`) or `bitsandbytes` NF4 | Fits `16–18` layers on GPU; cuts CPU RAM bandwidth 3.7× | Slight prosody/RVQ risk vs BF16; requires `MOSS-TTS-v1.5` GGUF conversion (no official v1.5 GGUF yet). |
| **Mixed Precision by Module** | `Q4_K_M`/`Q5_K_M` backbone + `INT8` `lm_heads` + `BF16` `emb_ext` | Shrinks CPU `lm_heads` matmul 2× (`~1.44 -> 0.72 GiB`) with minimal quality loss | Needs custom `.npy`/PyTorch INT8 head loader in `moss_tts_delay/llama_cpp`. |
| **CPU/GPU Hybrid + Layer Sweeps** | `llama.cpp` `n_gpu_layers` (`12, 16, 18`) | Eliminates PCIe H2D for GPU layers; scales smoothly to `3.81 GiB` | Remaining `18–24` layers run on 4C/8T CPU (`~90–140 ms/frame`). |
| **Weight Streaming + Pinned Double Buffering** | Custom Safetensors `mmap` + 2× pinned buffers (DRAMA3 pattern) | **Bad for AR backbone** (`~5.08 s/frame` BF16); **Strong for Non-AR Audio Decoder** (`~2.7 s` one-time H2D!) | AR batch=1 cannot amortize PCIe transfer; Non-AR Decoder batches all `T` frames at once, making GPU layer streaming practical! |
| **KV Cache Quantization** | `llama.cpp` `kv_cache_type_k: q8_0` | Cuts KV from `144` to `~75 KiB/token` | Modest gain (BF16 KV is already small: `128 MiB` for 16 GPU layers @ 2048 ctx). |
| **Attention / Kernels** | PyTorch `sdpa` / `flash_attention_2` (Phase B); `llama.cpp` FlashAttn (`Phase A`) | Faster prefill & lower peak activation VRAM | `flash-attn` requires matching CUDA/PyTorch build in isolated env; `sdpa` works out of box in PyTorch 2.6. |
| **CUDA Graphs** | Applicable to fixed-shape GPU layers / Audio Decoder chunks | Reduces Python/kernel launch overhead (~5–10%) | Incompatible with dynamic CPU/GPU split in `llama.cpp`; useful only for GPU-resident subgraphs. |
| **`n_vq_for_inference` Pruning** | Official v1.5 config supports `n_vq_for_inference: 12` (vs `32`) | Cuts `emb_ext` & `lm_heads` compute by **62.5%** | Must verify Arabic & voice-cloning fidelity at `12` vs `32` RVQ codebooks. |
| **CPU Thread & Affinity Tuning** | Bind 4 physical cores `{0,1,2,3}` (DRAMA3 Exp 11 pattern) | Avoids SMT/hyperthreading contention on GEMM | Essential when running `18–20` CPU layers + `lm_heads` on i5-11320H. |
| **Two-Phase Process Separation** | Subprocess A (`llama.cpp` AR) -> exit -> Subprocess B (Decoder) | Guarantees 100% VRAM & RAM release between phases | Eliminates simultaneous residency (`>15 GiB`) conflict; adds ~3–6 s phase-switch load time. |

---

## 3. Runtime Comparison

| Runtime | Upstream Repo & Status | Strengths on Our Hardware | Limitations / Blockers |
| :--- | :--- | :--- | :--- |
| **PyTorch Native (`moss_tts_delay`)** | `OpenMOSS/MOSS-TTS` (`torch==2.9.1+cu128`, `transformers==5.0.0`) | Official v1.5 `48 kHz` support, `sdpa`/`flash_attention_2`, clean module access | Cannot fit `15.81 GiB` + `7.92 GiB` on `3.81 GiB` VRAM / `16 GiB` RAM; naive layer streaming is PCIe-bound (`>5 s/frame`). |
| **`llama.cpp` Pipeline (`moss-tts-llama-cpp`)** | `OpenMOSS/MOSS-TTS` (`moss_tts_delay/llama_cpp` + `OpenMOSS/llama.cpp` or `ggerganov/llama.cpp`) | **Best AR foundation:** `Q4_K_M` hybrid `16` GPU + `20` CPU layers fits `~3.0 GiB` VRAM with zero per-frame PCIe weight streaming; built-in `low_memory` & `q8_0` KV | Pre-built `MOSS-TTS-GGUF` is v1.0 (`24 kHz`); converting v1.5 requires `~52 GiB` temp disk; `14 GB` ONNX tokenizer swaps on `16 GiB` RAM. |
| **Proposed Hybrid Custom Runtime (Best Fit)** | `llama.cpp` (`Q4_K_M` AR) + **Split PyTorch Decoder with DRAMA3-style Pinned Layer Streaming** | Combines `llama.cpp` zero-H2D hybrid AR with GPU-streamed Non-AR Decoder (`~2.7 s` one-time H2D, avoiding CPU FP32 OOM/slowness) | Requires custom split loader for `MOSS-Audio-Tokenizer-v2` decoder blocks (`encoder` vs `decoder` separation) + `>= 52 GiB` disk for v1.5 conversion. |

---

## 4. Memory & Performance Models

*Legend: **[M]** = Measured on this hardware in prior DRAMA3/S2-Pro sessions; **[C]** = Exact calculation from `config.json`; **[E]** = Theoretical estimate.*

### 4.1 Phase A (AR Generation via `llama.cpp` `Q4_K_M`, `n_ctx=2048`)
- **VRAM (`n_gpu_layers = 16`):** `2,141 MiB` weights **[C]** + `128 MiB` KV **[C]** + `~500 MiB` `ggml` compute/cuBLAS **[E]** + `~280 MiB` CUDA ctx **[M/E]** = **`~3,049 MiB` (`2.98 GiB`)** (`~852 MiB` headroom below `3,901 MiB` **[M]**).
- **Host RAM:** `~2.68 GiB` (`20` CPU layers) **[C]** + `~1.40 GiB` `embeddings/` + `~1.40 GiB` `lm_heads/` **[C]** = **`~5.5–6.2 GiB` RAM** (safe in `16 GiB` RAM).
- **AR Throughput:** `20` CPU layers @ `~30 GB/s` DDR4 (`~90–140 ms/frame` **[E]**) + `16` GPU layers (`~25 ms` **[E]**) + `33` F16 `lm_heads` on CPU (`~50–100 ms` **[E]**; reducible to `~25–50 ms` with INT8 heads or `n_vq=12`) -> **`~165–265 ms/frame`** (`RTF ~2.1×–3.3×` at `12.5 Hz`).

### 4.2 Phase B (Non-AR `MOSS-Audio-Tokenizer-v2` Decoder, Process-Isolated)
- **CPU-Only Execution (`16 GiB` RAM, no `avx512_bf16`):** `~7.92 GiB` BF16 weights **[C]** + FP32 upcast/activations (`~4–8 GiB` **[E]**) pushes against `~10–12 GiB` usable RAM -> **high swap risk (`1.05 GB/s` NVMe)**.
- **GPU Pinned-Memory Layer Streaming (`Custom Runtime`):** Keep `~0.5–1.0 GiB` pinned double-buffer in RAM + stream decoder layers (`~7.5 GiB` total) **once per utterance** over `2.735 GB/s` PCIe H2D **[M]** = **`~2.74 s` one-time transfer** **[C/E]** + GPU BF16 compute, staying under **`~1.5 GiB` VRAM** and **`~9 GiB` RAM**!

---

## 5. Experimental Benchmark Roadmap (DRAMA3 Methodology)

| Exp ID | Focus | Hypothesis | Controlled Variables | Key Metrics & Gate |
| :--- | :--- | :--- | :--- | :--- |
| **M-Exp 1** | **Precision & Quantization** (`Q4_K_M` vs `Q5_K_M` vs `Q6_K`, `n_vq=12` vs `32`) | `Q4_K_M` + `n_vq=12` preserves Arabic intelligibility while cutting head cost 62.5% | Fixed `n_gpu_layers=16`, `threads=4`, fixed seed/prompts | AR ms/frame, RAM, Arabic perceptual/WER parity |
| **M-Exp 2** | **GPU Layer Sweep** (`12, 14, 16, 18`) | `n_gpu_layers=16` maximizes GPU offload without Desktop VRAM spill | Fixed `Q4_K_M`, `n_ctx=2048` | Peak VRAM (`< 3,500 MiB`), AR ms/frame, `pswpout == 0` |
| **M-Exp 3** | **CPU Thread & Affinity Tuning** (`threads=2,4,6,8`, pinned `{0,1,2,3}`) | `4` physical cores `{0,1,2,3}` beats `8` SMT threads on `Q4_K_M` + NumPy `lm_heads` | Fixed `n_gpu_layers=16` | AR ms/frame, CPU utilization, thermal stability |
| **M-Exp 4** | **LM Head Precision (`F16` vs `INT8` vs GPU-staged)** | `INT8` quantized `lm_heads` halves CPU GEMM latency with zero audible loss | Fixed Phase A backbone | Head latency ms/frame, Arabic EOS stability |
| **M-Exp 5** | **KV Cache (`BF16` vs `Q8_0`) & `llama.cpp` FlashAttn** | `q8_0` KV saves `~60 MiB` VRAM and improves long-context stability | `n_ctx=2048`, 30s+ prompt | Peak VRAM, long-form prosody |
| **M-Exp 6** | **Audio Tokenizer Decoder Strategy (CPU vs Pinned GPU Streaming)** | Pinned double-buffered GPU layer streaming eliminates Phase B RAM swap and beats CPU FP32 decode | Identical RVQ code tensor | Phase B decode time, peak RAM/VRAM, `pswpout == 0`, WAV parity |
| **M-Exp 7** | **E2E Paired Benchmark vs DRAMA3 & S2-Pro** | Two-phase `llama.cpp` + GPU-streamed Decoder achieves competitive E2E on Apache 2.0 | Balanced `AB/BA` pairs, `pswpout == 0`, clean host | E2E s, RTF, peak VRAM/RAM, Arabic quality parity |

*Safety & Rollback across all experiments:* Isolated `experiments/moss_tts_phase1/` workspace and venv; zero edits to PyShare, DRAMA3, S2-Pro, or Desktop UI; abort immediately on `pswpout > 0` or VRAM OOM.

---

## 6. Arabic Quality Preservation Test Suite (Reference: DRAMA3 Arabic)

All speed optimizations (especially `Q4_K_M`, `n_vq=12`, `INT8` `lm_heads`, `q8_0` KV) must pass side-by-side comparison against DRAMA3 and BF16 reference on:
1. **Arabic MSA (`language="ar"`):** Short & medium formal sentences (news/narration).
2. **Tunisian Arabic:** Dialectal lexical/phonetic prompts (verify whether baseline MSA bias causes accent drift).
3. **Long Arabic Sentences:** Multi-clause passages (>15s output) checking prosody stability and EOS timing.
4. **Arabic / English Code-Switching:** Mixed technical/conversational sentences checking accent bleed and word skipping.
5. **Voice Cloning Consistency:** Cross-engine reference using the same Arabic WAV (`sound1.wav`) used in DRAMA3/S2-Pro.
6. **Diacritic & Quantization Degradation Checks:** Light vs heavy *tashkeel* sensitivity + A/B perceptual listening for RVQ metallic artifacts.

---

## 7. Risks, Blockers & Recommended First Experiment

### Technical Blockers & Risks
1. **Disk Space Blocker (`~29 GiB` free):** Converting `MOSS-TTS-v1.5` locally needs **`~51.8 GiB`** peak free disk (`15.81 GiB` BF16 + `~13 GiB` `f16` intermediate + `7.92 GiB` Tokenizer-v2 + venv/temp).
2. **No Pre-Built v1.5 GGUF:** `OpenMOSS-Team/MOSS-TTS-GGUF` only hosts v1.0 (`24 kHz`).
3. **16 GiB RAM Tightness in Phase B:** `MOSS-Audio-Tokenizer-v2` (`~7.92 GiB` BF16) on CPU without `avx512_bf16` risks swap thrashing unless streamed layer-by-layer to GPU or quantized.
4. **Tunisian Dialect Uncertainty:** Official v1.5 supports `language="ar"` (MSA-strong), but Tunisian dialect quality is unverified without empirical testing.

### Recommended First Implementation Experiment (After Freeing Disk Space)
**`M-Exp 0/1` — Isolated Two-Phase Baseline (`Q4_K_M` `n_gpu_layers=16` + Split Audio Tokenizer Probe):**  
Establish an isolated venv + CUDA `llama.cpp` build, validate `n_gpu_layers=16` VRAM headroom (`< 3.2 GiB`) and AR `ms/frame` alongside Phase B Decoder memory behavior on `Hello world!` and DRAMA3's Arabic reference prompt, before investing in custom pinned GPU decoder streaming (`M-Exp 6`).

---

## Final Verdict: **CONDITIONAL GO**

Proceeding to Phase 1 R&D is **viable only as an isolated optimization project** after clearing these exact prerequisites:
1. Free `>= 25 GiB` disk space (`>= 52 GiB` total free) for v1.5 conversion (or scope initial `M-Exp` smoke test to pre-built v1.0 `MOSS-TTS-GGUF` `~25.2 GiB`).
2. Keep PyShare, DRAMA3, S2-Pro, and the Desktop app completely untouched in a separate `experiments/moss_tts_phase1/` venv.
3. Enforce strict two-phase process unloading and `n_gpu_layers <= 16` (`3.81 GiB` VRAM safety).
