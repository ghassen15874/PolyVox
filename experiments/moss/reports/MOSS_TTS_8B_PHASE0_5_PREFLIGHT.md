# MOSS-TTS v1.5 Delay 8B — Phase 0.5: Read-Only Implementation Preflight

**Date:** 2026-12-10  
**Scope:** Read-Only Implementation Preflight (zero downloads, zero package installs, zero environment creation, zero DRAMA3/S2-Pro modifications, zero GPU runs)  
**Target:** `OpenMOSS-Team/MOSS-TTS-v1.5` (`MossTTSDelay-8B v1.5`) via `moss_tts_delay/llama_cpp` (`Q4_K_M`)  
**Hardware:** RTX 3050 Laptop (`3.81 GiB` / `~3,901 MiB` usable VRAM), Intel i5-11320H (`4C/8T`, `16 GiB` RAM), NVMe (`~29 GiB` free disk)

---

## 1. Official `llama.cpp` Compatibility (`OpenMOSS/MOSS-TTS` & `MOSS-TTS-GGUF`)

- **Implementation & Fork/Bridge Architecture:**
  - `OpenMOSS/MOSS-TTS` provides `moss_tts_delay/llama_cpp/` (`pipeline.py` `LlamaCppPipeline`, `backbone.py`, `backbone_bridge.c`, `build_bridge.sh`).
  - `backbone_bridge.c` compiles against standard **`ggerganov/llama.cpp`** (`libllama`) to load the Qwen3-8B GGUF backbone, feed prompt embeddings, run forward passes, and return hidden states. OpenMOSS also maintains **`OpenMOSS/llama.cpp`** for native C/C++ end-to-end MOSS-TTS support.
- **Asset Loading Structure (`OpenMOSS-Team/MOSS-TTS-GGUF`):**
  - `MOSS_TTS_backbone_q4km.gguf` (`~5.05 GB` / `4.70 GiB`): Qwen3-8B `Q4_K_M` transformer backbone (`n_gpu_layers` controls GPU offload `0..36`).
  - `embeddings/` (`~1.5 GB` / `1.40 GiB`): `33` `.npy` tables (`1` text + `32` audio RVQ embeddings), loaded via NumPy.
  - `lm_heads/` (`~1.5 GB` / `1.40 GiB`): `33` `.npy` matrices (`1` text + `32` audio heads), executed via NumPy or optional `torch` (`heads_backend: torch|numpy`).
  - `tokenizer/` (`<20 MiB`): Qwen3 BPE tokenizer loaded via Rust `tokenizers`.
- **CRITICAL VERSION GAP (v1.0 vs v1.5):**
  - `OpenMOSS-Team/MOSS-TTS-GGUF` hosts **`MOSS-TTS` v1.0** (`24 kHz mono`), **NOT `MOSS-TTS-v1.5`** (`48 kHz stereo` with `MOSS-Audio-Tokenizer-v2`).
  - Running **v1.5** via `llama.cpp` requires running the 3-step manual conversion in `moss_tts_delay/llama_cpp/conversion/` starting from the full `15.81 GiB` BF16 `MOSS-TTS-v1.5` checkpoint.
- **Is `n_gpu_layers=20` Supported?**
  - **API-wise:** Yes (`n_gpu_layers` accepts any integer `0..36`).
  - **Hardware-wise:** Unsafe with Desktop UI (see Section 2 — `20` layers leaves only `~285 MiB` VRAM headroom).

---

## 2. VRAM Budget Validation (`3,901 MiB` / `3.81 GiB` Usable VRAM)

Each `Q4_K_M` layer of `MossTTSDelay-8B` averages **`~133.8 MiB`** (`5.05 GB` = `4,816 MiB` / `36` layers, accounting for `Q6_K` attention/MLP mix in `Q4_K_M`).  
Mandatory non-layer GPU allocations (`n_ctx = 2048`, `n_batch = 512`):
- **CUDA Context + `ggml-cuda` init:** `~280 MiB`
- **KV Cache (GPU layers only, `4 KiB/token/layer × 2048`):** `8.0 MiB` per GPU layer
- **`ggml` Compute Graph + cuBLAS Scratch (`hidden=4096`, `inter=12288`):** `~500 MiB`

| GPU Layers (`N`) | Weights (`MiB`) | KV Cache (`MiB`) | Compute + cuBLAS (`MiB`) | CUDA Context (`MiB`) | Total Peak VRAM | Headroom (`3,901 MiB`) | Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **12** | `1,606` | `96` | `~500` | `~280` | **`~2,482 MiB` (`2.42 GiB`)** | **`~1,419 MiB`** | **Safe** (fits with Desktop UI) |
| **16** | `2,141` | `128` | `~500` | `~280` | **`~3,049 MiB` (`2.98 GiB`)** | **`~852 MiB`** | **Recommended Ceiling** (safe with Desktop UI) |
| **18** | `2,408` | `144` | `~500` | `~280` | **`~3,332 MiB` (`3.25 GiB`)** | **`~569 MiB`** | **Headless Only** (tight with Desktop UI) |
| **20** | `2,676` | `160` | `~500` | `~280` | **`~3,616 MiB` (`3.53 GiB`)** | **`~285 MiB`** | **UNSAFE** (OOM / spill risk with UI or `n_ctx>2048`) |

*(Note: `heads_backend` must remain on CPU (`numpy`) because `1.40 GiB` `lm_heads/` cannot fit on GPU alongside `12–16` backbone layers.)*

---

## 3. Audio Tokenizer Feasibility (`MOSS-Audio-Tokenizer-v2`)

- **Required Revision & Size for v1.5:**
  - `MOSS-TTS-v1.5` uses **`OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`** (`48 kHz` stereo, `Cat` pure Causal Transformer, `~2.0B` params, **`~8.5 GB` (`7.92 GiB`)** BF16 across `3` shards).
  - `OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX` (`~14 GB` FP32) targets v1 (`24 kHz` mono) and exceeds practical `16 GiB` RAM margins.
- **CPU BF16 Support on Intel i5-11320H:**
  - **No hardware `avx512_bf16`:** Tiger Lake supports AVX-512F/BW/VNNI, **not** `avx512_bf16`. PyTorch CPU `bfloat16` either runs slow software emulation or upcasts weights/activations to FP32 (`~8–16 GiB` working set), creating severe **RAM exhaustion / swap risk** on a `16 GiB` host.
- **Process Termination Between Phase A & Phase B:**
  - Running Phase A (`llama.cpp` Q4_K_M) in a child process and terminating it before spawning Phase B (`MOSS-Audio-Tokenizer-v2`) **does** guarantee 100% release of Phase A VRAM/RAM. However, Phase B alone (`~7.92 GiB` weights + FP32 CPU compute buffers + OS) still collides with `~10–12 GiB` usable host RAM.
- **Smaller / Quantized Alternative:**
  - No official quantized (`INT4`/`INT8`/`GGUF`) checkpoint exists for `MOSS-Audio-Tokenizer-v2`. (`MOSS-Audio-Tokenizer-Nano` `22M` is incompatible with 8B v1.5 RVQ codebooks.)

---

## 4. Exact Storage Accounting (Current Free Disk: `~29 GiB`)

### Scenario A — Target `MOSS-TTS-v1.5` (Requires Local Conversion from BF16)
| Component | Exact / Verified Size | Notes |
| :--- | :---: | :--- |
| Official `MOSS-TTS-v1.5` BF16 Safetensors | `15.81 GiB` | Required source for `conversion/` (can delete after quantizing) |
| Converted `Q4_K_M` GGUF + `f16` intermediate (`~13 GiB` peak) | `4.70 GiB` steady (`17.7 GiB` peak) | `f16` intermediate deleted after `llama-quantize` |
| Extracted `embeddings/` (`~1.5 GB`) + `lm_heads/` (`~1.5 GB`) + `tokenizer/` | `2.82 GiB` | Kept for runtime |
| `MOSS-Audio-Tokenizer-v2` (BF16) | `7.92 GiB` | Required for v1.5 `48 kHz` decode |
| `llama.cpp` CUDA build + `backbone_bridge` | `0.60 GiB` | Built from source |
| Isolated Python `venv` (with PyTorch for Phase B tokenizer) | `4.00 GiB` | Separate from PyShare |
| HF download cache / temp overhead | `3.00 GiB` | Transient cache |
| Mandatory OS / NVMe safety margin | `5.00 GiB` | Prevents root-FS lockup |
| **Total Required Free Disk (Peak during conversion)** | **`~51.8 GiB`** | **Current `29 GiB` free is SHORT by `~23 GiB`** |
| **Steady-State Disk After Deleting BF16 & `f16` Intermediates** | **`~23.0 GiB`** (+ `5 GiB` margin) | Only achievable if quantized externally |

### Scenario B — Pre-Built `OpenMOSS-Team/MOSS-TTS-GGUF` (v1.0 `24 kHz`, Fallback)
| Component | Size |
| :--- | :---: |
| `MOSS_TTS_backbone_q4km.gguf` + `embeddings/` + `lm_heads/` + `tokenizer/` | `7.52 GiB` |
| `MOSS-Audio-Tokenizer` v1 BF16 (`~7.1 GB`) | `6.61 GiB` |
| `llama.cpp` build (`0.6`) + isolated `venv` (`4.0`) + temp (`1.5`) + safety margin (`5.0`) | `11.10 GiB` |
| **Minimum Free Disk Required (v1.0 + BF16 v1 tokenizer)** | **`~25.23 GiB`** (fits `29 GiB` with `~3.7 GiB` margin; ONNX `14 GB` needs `~31.7 GiB`) |

---

## 5. CPU Feasibility Estimates (`Intel i5-11320H`, `4C/8T`, `16 GiB` RAM)

All figures below are **theoretical bandwidth/compute estimates** (zero inference executed):
- **20 CPU-Offloaded Q4_K_M Layers (`n_gpu_layers=16`):** `20 × 133.8 MiB = 2.68 GiB` weights read per frame. On dual-channel DDR4-3200 (`~30 GB/s` sustained practical), minimum memory-bound time = **`~90–140 ms/frame`** (+ `~25 ms` for 16 GPU layers -> `~115–165 ms/frame`).
- **CPU `embeddings/` + `33` `lm_heads` (`~1.40 GiB` F16 `.npy`):** Matrix-vector projection of `4096` -> `155,648 + 32×1024` per frame on 4 cores = **`~50–100 ms/frame`**.
- **Phase A AR Theoretical Total:** **`~165–265 ms/frame`** (`~2.1×–3.3×` slower than real-time `80 ms/frame` @ `12.5 Hz`, assuming zero swap).
- **Phase B CPU Audio Tokenizer (`~2.0B` Causal Transformer v2, no `avx512_bf16`):** FP32 CPU fallback across `2.0B` params is compute- and RAM-bound (`~8–16 GiB` working set), carrying **high swap-thrashing risk** and multi-minute decode latency on 4 CPU cores.

---

## Final Preflight Verdict: **CONDITIONAL GO**

Phase 1 R&D may proceed **only** if all four prerequisites below are satisfied first:

1. **Storage Prerequisite:** Free at least **`25 GiB` additional NVMe space** (`>= 52 GiB` total free) before starting `MOSS-TTS-v1.5` conversion — **or** explicitly scope Phase 1 to pre-built **v1.0** `OpenMOSS-Team/MOSS-TTS-GGUF` (`~25.2 GiB` total) rather than v1.5.
2. **VRAM Cap:** Use **`n_gpu_layers=16`** (`~2.98 GiB` peak VRAM, safe) instead of `20` (`~3.53 GiB`, unsafe headroom).
3. **Strict Two-Phase Process Isolation:** Terminate the Phase A `llama.cpp` worker process completely before loading the Phase B Audio Tokenizer, and **do not** use the `14 GB` FP32 ONNX tokenizer on `16 GiB` RAM.
4. **Environment Isolation:** Keep `/home/kali/.pyshare/environments/drama3-airllm/` and all DRAMA3/S2-Pro files untouched; install MOSS dependencies only in a dedicated isolated `venv` under `experiments/`.
