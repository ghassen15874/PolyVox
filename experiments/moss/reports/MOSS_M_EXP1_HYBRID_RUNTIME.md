# MOSS-TTS — M-Exp 1: Hybrid Runtime Prototype & Execution Validation

**Date:** 2026-12-10  
**Scope:** Isolated `llama.cpp` CUDA (`sm_86`) Hybrid Prototype + Synthetic Full-Shape `Q4_K_M` Qwen3-8B Validation + Hazard-Free `Cat` Decoder Streaming Validation  
**Strict Constraints Verified:** Zero MOSS checkpoint/tokenizer downloads, zero weight conversions, zero PyShare/system-Python/DRAMA3/S2-Pro/Desktop modifications; Desktop environment kept running; temporary `4.45 GiB` synthetic GGUF deleted after benchmark.

---

## 1. Exact Commands & Source Revisions

- **Isolated `llama.cpp` Runtime:**
  - Repository: `https://github.com/ggml-org/llama.cpp.git` (shallow clone in `experiments/moss_m_exp1/llama.cpp`)
  - Revision: **`758aae5ae0839f5fffb3aafc3bfa3c1da98269b0`** **[Measured]**
  - Build command (using `/home/kali/Desktop/Drama3-AirLLM/tools/cmake/bin/cmake`):
    ```bash
    cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON
    cmake --build build -j4 --target llama-bench llama-quantize llama-cli
    ```
  - OpenMOSS C bridge compatibility verified read-only against `OpenMOSS/MOSS-TTS` `moss_tts_delay/llama_cpp/backbone_bridge.c` (`176` lines): uses standard `llama_model_load_from_file`, `cp.embeddings = true`, and `llama_decode` with `batch.embd` (`4096`-dim floats), requiring zero custom `llama.cpp` patches.
- **Host State at Execution (`229 GiB` free disk, `10,969 MiB` available RAM, `0 MiB` swap used, `3,891 MiB` free VRAM):** **[Measured]**

---

## 2. Measured `llama.cpp` `Q4_K_M` Full-Shape Workload Results (`synth_qwen3_8b_q4km.gguf`)

Synthetic GGUF matched exact `MossTTSDelay-8B` Qwen3 backbone geometry (`arch=qwen3`, `36` layers, `hidden=4096`, `inter=12288`, `32 Q / 8 KV` GQA, `head_dim=128`, `n_vocab=155,648`, `Q4_K` / `Q6_K` `Q4_K_M` layout = `4,772,909,056 B` / `4.45 GiB`, `398` tensors).  
*(Note: Weights were zero-initialized; timings reflect real `ggml-cuda` and `ggml-cpu` SIMD memory/compute execution, not real-text sampling distributions.)*

### 2.1 `llama-bench` AR Decode Sweep (`n_prompt=0`, `n_gen=16`, `r=2`) **[Measured]**

| GPU Layers (`-ngl`) | Affinity | Threads | Avg Throughput (`tok/s`) | Avg Latency (`ms/tok`) | Stddev (`tok/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (CPU-only) | `{0,1,2,3}` | `4` | `6.32` | `158.2` | `0.11` |
| `0` (CPU-only) | `{0..7}` | `4` | `6.58` | `152.1` | `0.04` |
| `0` (CPU-only) | `{0..7}` | `8` | `5.52` | `181.2` | `0.10` |
| `12` | `{0,1,2,3}` | `4` | `9.02` | `110.8` | `0.98` |
| `12` | `{0..7}` | `4` | `9.45` | `105.8` | `0.99` |
| `12` | `{0..7}` | `8` | `7.35` | `136.0` | `0.13` |
| `14` | `{0,1,2,3}` | `4` | `9.87` | `101.3` | `1.11` |
| `14` | `{0..7}` | `4` | `9.54` | `104.8` | `1.20` |
| `14` | `{0..7}` | `8` | `8.02` | `124.6` | `0.82` |
| **`16`** | `{0,1,2,3}` | `4` | **`9.87`** | **`101.3`** | `0.57` |
| **`16`** | `{0..7}` | **`4`** | **`10.19`** | **`98.2`** | `1.48` |
| `16` | `{0..7}` | `8` | `8.40` | `119.0` | `0.82` |

- **Key Finding:** Contrary to raw scalar C++ GEMV (`M-Exp 0`), **real `llama.cpp` `Q4_K_M` SIMD kernels run `~18–22%` faster with `threads=4` than `threads=8`** (`10.19 tok/s` vs `8.40 tok/s` at `ngl=16`) because 4 physical-core threads avoid SMT cache thrashing during quantized dequantization.

### 2.2 `backbone_bridge`-Mode (`cp.embeddings=true`, `n_ctx=2048`, `t=4`) Memory & Lifecycle Probe **[Measured]**

| `ngl` | `CUDA0` Model (`MiB`) | `CUDA0` KV (`MiB`) | `CUDA0` Compute (`MiB`) | Total VRAM Used (`MiB`) | VRAM Free (`MiB`) | Peak RSS (`MiB`) | Load (`s`) | Teardown (`s`) | Bridge AR (`ms/tok`) | Post-Exit GPU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.0` | `0.0` (`288` CPU) | `733.4` (`CUDA` scratch) | `817.8` | `3,079.8` | `5,129.2` | `0.255` | `0.042` | `133.37` | `8 MiB used / 3891 free` |
| `12` | `1,628.34` | `88.00` | `336.00` | `2,147.8` | `1,749.8` | `4,796.1` | `0.790` | `0.050` | `95.60` | `8 MiB used / 3891 free` |
| `14` | `1,862.22` | `104.00` | `336.00` | `2,399.8` | `1,497.8` | `4,796.0` | `0.877` | `0.049` | `89.20` | `8 MiB used / 3891 free` |
| **`16`** | **`2,096.09`** | **`120.00`** | **`336.00`** | **`2,649.8`** | **`1,247.8`** | **`4,795.8`** | **`0.967`** | **`0.049`** | **`85.51`** | **`8 MiB used / 3891 free`** |
| `18` | `2,329.97` | `136.00` | `336.00` | `2,897.8` | `999.8` | `4,796.8` | `1.025` | `0.052` | `90.61` | `8 MiB used / 3891 free` |

- **Measured vs. Estimated:** Real `llama.cpp` allocated `336.00 MiB` `CUDA0` compute buffer (lower than our conservative `~500 MiB` estimate), so **`ngl=16` used only `2,649.8 MiB` VRAM (`1,247.8 MiB` free)** and even `ngl=18` fit (`2,897.8 MiB`), though **`ngl=16` was both faster (`85.51 ms` vs `90.61 ms`) and safer (`1.25 GiB` headroom)**.
- **Adding MOSS `lm_heads` (`155,648 × 4096` + `32 × 1024 × 4096`):** **[Estimated from M-Exp 0 + Measured]**
  - Backbone (`85.51 ms/tok` **[Measured]**) + CPU `lm_heads` (`~38 ms` F16 / `~19 ms` INT8 SIMD **[Estimated]**) + `emb_ext` lookup (`< 1 ms` **[Estimated]**) = **`~105–125 ms/frame`** (`~1.3×–1.6×` slower than real-time `12.5 Hz`, **faster than S2-Pro total E2E RTF `~4.4×` and DRAMA3 `~1.03 s/frame`**).

---

## 3. Cat Decoder Phase B Async DMA Overlap & Sequential Handoff **[Measured]**

After Phase A teardown released VRAM to **`8 MiB used / 3,891 MiB free`**, the isolated Phase B synthetic `Cat` Decoder (`24 × 200 MiB` BF16 = `4.69 GiB` streamed, `T = 250` frames / `20.0s` audio) ran with explicit `comp_done` / `ready` CUDA event hazards (`copy_stream` waits for `comp_done[nxt]` before overwriting ping-pong slot `nxt`):
- **Wall Time (`20s` audio):** **`1,633.24 ms`** (`3.082 GB/s` effective PCIe DMA) **[Measured]**
- **Peak VRAM:** **`549.8 MiB`** (`3,347.8 MiB` free) **[Measured]**
- **Pinned RAM:** **`400.0 MiB`** (`2 × 200 MiB` reused) **[Measured]**
- **Peak RSS:** **`802.4 MiB`** **[Measured]**
- **Post-Phase B GPU:** **`8 MiB used / 3,891 MiB free`** **[Measured]**
- *(Caveat: Validates CUDA DMA overlap, synchronization, and VRAM/RAM bounds; real `MOSS-Audio-Tokenizer-v2` PyTorch `Cat` operator execution and causal state caching must still be validated on actual `Cat` layers.)*

---

## 4. Compatibility Gaps Identified

1. **No Pre-Built v1.5 GGUF:** `OpenMOSS-Team/MOSS-TTS-GGUF` hosts v1.0 (`24 kHz`); running v1.5 (`48 kHz`) requires converting `OpenMOSS-Team/MOSS-TTS-v1.5` (`15.81 GiB` BF16 -> `~4.7 GiB` Q4_K_M + `.npy` heads), which is now **feasible** with **`229 GiB` free disk**.
2. **`33` Parallel Audio Heads (`lm_heads`) Not in `llama.cpp`:** `llama.cpp` executes the Qwen3 backbone via `cp.embeddings = true` (`85.51 ms/tok` measured), while `emb_ext` and `33` `lm_heads` run outside `llama.cpp` in Python/NumPy/PyTorch (where INT8 quantization of `text lm_head` is recommended).
3. **`MOSS-Audio-Tokenizer-v2` Custom Layer Streaming Required:** Official `MOSS-TTS` `llama_cpp` pipeline uses `ONNX`/`TRT`/`PyTorch` monolithically (`~7.9–14 GB`); our custom `2 × 200 MiB` pinned GPU layer streamer is needed to keep Phase B under `~650 MiB` VRAM and `~9 GiB` RAM.
4. **Host Python Environment Note:** `/home/kali/.pyshare/environments/drama3-airllm/bin/python3.13` remains untouched (symlink broken by OS upgrade to `python3.14`); MOSS Phase 1 must use a clean isolated `venv` (`python3.14` or standalone `uv`/`pyenv` Python 3.12).

---

## 5. Viability & Final Recommendation: **GO (Isolated Phase 1 MOSS-TTS v1.5 Acquisition & Prototype)**

The proposed **16-GPU / 20-CPU `llama.cpp` `Q4_K_M` AR (`85.51 ms/tok` measured backbone, `2,649.8 MiB` peak VRAM, `0.967 s` load, `0.049 s` teardown) + Process-Isolated Pinned GPU-Streamed `Cat` Decoder (`~550–650 MiB` VRAM, `~1.63–2.45 s` decode)** is **technically viable** on this hardware with **`229 GiB` free disk**, **`1,247.8 MiB` VRAM headroom**, and **`0 MiB` swap**.

**Recommended Next Step (Await Explicit Approval):**
Proceed to **M-Exp 2 (Isolated MOSS-TTS v1.5 Download, Conversion & Real Quality/E2E Benchmark)** in a separate `experiments/moss_m_exp2/` directory and isolated venv, leaving PyShare, DRAMA3 (`50c9570ecd...`), S2-Pro, and the Desktop app completely untouched.
