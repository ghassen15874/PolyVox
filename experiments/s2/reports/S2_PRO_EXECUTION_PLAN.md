# S2-Pro — Execution Feasibility & Integration Plan

**Status:** Read-Only Architecture & Execution Plan (No downloads, installs, code edits, or GPU runs performed)  
**Target Hardware:** NVIDIA RTX 3050 Laptop GPU (`4096 MiB` VRAM total; `3888 MiB` / `3.797 GiB` idle free observed), Intel i5-11320H (`4C/8T`), `16 GB` RAM (`~9.51 GiB` MemAvailable observed), NVMe Gen3 x2 (`29 GiB` free of `452 GiB`, 94% full), CUDA `12.4`, PyTorch `2.6.0+cu124`  
**Protected Production Engine:** `src/drama3_optimized_engine.py` (`PromotedDrama3Engine` / `Exp23CombinedEngine`, SHA256 `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`)

---

## Executive Verdict Summary

| Scope | Recommendation | Key Basis |
|---|---|---|
| **Isolated Non-Commercial Speed Benchmark** (local R&D on this laptop) | **CONDITIONAL GO** *(via native C++ `rodrigomatta/s2.cpp` CUDA + `--codec-cpu` + `-ngl` tuning)* | Avoids modifying PyShare (`torch==2.6.0+cu124`), downloads only `3.33 GiB` (`s2-pro-q4_k_m.gguf` + `tokenizer.json`), keeps `~25 GiB` disk headroom, and fits `~3.8 GiB` VRAM by placing K-quant embeddings and `F16` codec on CPU + dynamic KV sizing + layer offload control. Requires `sudo apt install cmake` (~15–30 MB) and user approval. |
| **Commercial / Production Replacement for Drama 3** | **NO-GO** | `fishaudio/s2-pro` (`LICENSE.md`, updated March 7, 2026) enforces the **Fish Audio Research License** (research/non-commercial **ONLY**; commercial use prohibited without a separate paid Fish Audio license). Third-party GGUF/BnB quantizations inherit this restriction. |

---

## 1. Recommended Implementation & Repository

### Evaluated Options

| Option | Language / Backend | Fit for RTX 3050 `3.80 GiB` + PyTorch `2.6.0` | Verdict |
|---|---|---|---|
| **[rodrigomatta/s2.cpp](https://github.com/rodrigomatta/s2.cpp)** | Pure C++17 + bundled `ggml` submodule (`-DS2_CUDA=ON`) | **Best fit.** Supports `--cuda 0`, partial transformer offload (`--gpu-layers N` / `-ngl N`), **`--codec-cpu`** (keeps `F16` codec off VRAM), CPU-resident quantized embeddings on CUDA (avoiding `get_rows` instability), `.s2voice` cache profiles, CLI + HTTP `--server` + `libs2.so` C API, exact HF GPT-2 ByteLevel `tokenizer.json`. Zero Python/PyTorch/CUDA env conflicts. | **RECOMMENDED** |
| **[mach92432/s2.cpp](https://github.com/mach92432/s2.cpp)** | Fork of `s2.cpp` (`GGML_VULKAN` hardcoded ON, Crow HTTP server only) | Splits GGUFs (`transformer-only` + `codec-only`), **loads both on GPU simultaneously** (`VRAM = sum of both + KV + workspace`), requires `libvulkan-dev` + `glslc` + Crow, and has no partial CPU-codec toggle out of the box. Combined `q4_k_m` (`2.592 + 0.885 = 3.477 GiB`) + KV + compute buffers overflows `3.80 GiB` VRAM. | Not recommended |
| **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (`llama-tts` / `ggml-org/s2-pro-GGUF`) | C++ (`llama.cpp` multimodal TTS) | Official HF repo ships only `BF16` (`7.517 GiB`) and `Q8_0` (`3.996 GiB`) + `mmproj-s2-pro-BF16.gguf` (`1.905 GiB`); no published `Q4_K_M` (would require downloading `BF16` or compiling `llama-quantize` + large download). Additionally, upstream `docs/multimodal/tts.md` documents sampling limitations on S2-Pro (`--temp`, `--top-k`, `--top-p` ignored/fixed). | Not recommended |
| **[fishaudio/fish-speech](https://github.com/fishaudio/fish-speech)** (Python) | PyTorch (`torch==2.8.0` required upstream) | BF16 checkpoint is `10.255 GiB`; requires upgrading PyTorch `2.6.0 -> 2.8.0` + `torchaudio==2.8.0` + `descript-audio-codec` + `hydra-core`, violating environment protection and far exceeding 4 GiB VRAM. | Rejected |
| **[groxaxo/s2-pro-BnB-4Bits](https://huggingface.co/groxaxo/s2-pro-BnB-4Bits)** | Python `bitsandbytes` 4-bit | Requires `bitsandbytes` (not installed in PyShare; no `pip` inside PyShare) + `codec.pth` (`1.743 GiB` FP32/FP16) alongside `2.903 GiB` LLM weights (`4.65 GiB` combined, exceeding `3.80 GiB` VRAM without sequential load/unload patches) and uses legacy `dual_ar` `config.json` keys. | Rejected |

**Primary Selection:** **`rodrigomatta/s2.cpp`** compiled natively with **`-DS2_CUDA=ON`** (`nvcc 12.4.131` already present) and running **`rodrigomt/s2-pro-gguf`** (`s2-pro-q4_k_m.gguf`).

### Verified `rodrigomatta/s2.cpp` Architectural Capabilities (`src/` Inspected)
- **Model support (`s2_model.cpp`):** Parses `"fish-speech"` GGUF architecture (`block_count=36`, `dim=2560`, `intermediate_size=9728`, `head_count=32`, `head_count_kv=8`, `head_dim=128`, `vocab_size=155776`, `num_codebooks=10`, `codebook_size=4096`, `semantic_begin_id=151678`, `semantic_end_id=155773`, Fast-AR `block_count=4`).
- **CUDA Hybrid Offload (`s2_model.cpp:481-510`):** When `backend_type == BackendType::CUDA`, `full_model_offload` is `false` intentionally (`embeddings.weight`, `codebook_embeddings.weight`, `fast_embeddings.weight`, `norm.weight` stay on CPU to avoid CUDA K-quant `get_rows` instability), while Slow-AR layers `0 .. n_gpu_layers_-1` and Fast-AR layers (`fast_layers.*`, `fast_project_in`, `fast_norm`, `fast_output`) run on CUDA.
- **Tokenizer (`s2_tokenizer.cpp`):** Implements full GPT-2 ByteLevel BPE over arbitrary UTF-8 multi-byte text from `tokenizer.json` and handles `<|speaker:N|>`, `<|im_start|>`, `<|im_end|>`, and `[tag]` style prompt control (`s2_prompt.cpp`).
- **Codec Separation (`s2_pipeline.cpp:427-490`, `main.cpp:195-197`):** `--codec-cpu` pins the 10-codebook `F16` DAC/RVQ codec (`c.*` tensors) strictly to CPU RAM without touching GPU VRAM, or defaults to `--codec-auto` which benchmarks CPU vs CUDA and falls back to CPU automatically if CUDA allocation fails.
- **Voice Reference Caching (`s2_voice.cpp`, `main.cpp:163-166`):** Persists encoded reference codes + reference transcript as reusable `.s2voice` profiles, eliminating repeat codec-encoder work on identical voices.

---

## 2. Exact Model Files Required & Verified Sizes

All byte counts below were verified directly via Hugging Face API (`?blobs=true`) without downloading weights:

### Required Minimum Download (`rodrigomt/s2-pro-gguf`)

| File | Exact Size (Bytes) | Exact Size (GiB / GB) | Contents |
|---|---:|---:|---|
| **`s2-pro-q4_k_m.gguf`** | `3,566,165,088` | **3.321 GiB** (`3.57 GB`) | 36L Slow-AR + 4L Fast-AR (`Q4_K_M` / mixed quant) **+ bundled `F16` audio codec (`c.*`)** |
| **`tokenizer.json`** | `12,217,872` | **0.011 GiB** (`12.2 MB`) | Qwen3 ByteLevel BPE tokenizer (`vocab_size=155,776`) |
| **Total Model Artifact Download** | **`3,578,382,960`** | **3.333 GiB** (`3.58 GB`) | Single-model minimum required set |

### Reference Size Comparison Across Verified Repositories

- **`rodrigomt/s2-pro-gguf`** optional fallback quant if Q4_K_M still fits tight (`--gpu-layers`):
  - `s2-pro-q3_k.gguf`: `3,029,197,408 B` (**2.821 GiB**) — fallback only if needed; README notes audible word-stretching artifacts on short words.
  - `s2-pro-q5_k_m.gguf` (`3.754 GiB`), `s2-pro-q6_k.gguf` (`4.214 GiB`), `s2-pro-q8_0.gguf` (`5.243 GiB`), `s2-pro-f16.gguf` (`9.226 GiB`) — too large for full or near-full RTX 3050 4 GiB offload.
- **`mach9243/s2-pro-gguf`** (reference showing internal codec share):
  - `s2-pro-q4_k_m-transformer-only.gguf`: `2,783,329,568 B` (**2.592 GiB**)
  - `s2-pro-f16-codec-only.gguf`: `1,389,963,072 B` (**1.295 GiB**) — confirms F16 codec inside `rodrigomt`'s bundle occupies `~1.0–1.3 GiB` depending on packing, leaving `~2.0–2.3 GiB` for Slow-AR + Fast-AR + embeddings!
- **`fishaudio/s2-pro`** (official upstream HF — **do NOT download**):
  - `model-00001-of-00002.safetensors` (`4.644 GiB`) + `model-00002-of-00002.safetensors` (`3.853 GiB`) + `codec.pth` (`1,871,099,728 B` = `1.743 GiB`) + `tokenizer.json` (`0.011 GiB`) = **10.255 GiB**.

---

## 3. Runtime & Dependency Requirements

### Local Host Audit Results (Measured Read-Only)

| Component | Current Host State | Required for `rodrigomatta/s2.cpp` (`-DS2_CUDA=ON`) | Action Needed (Only After Approval) |
|---|---|---|---|
| **Python Env** (`/home/kali/.pyshare/environments/drama3-airllm/`) | `torch==2.6.0`, `transformers==5.19.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `triton==3.2.0`; **no `pip` / `torchaudio` / `bitsandbytes`** | **Not used at all by `s2.cpp`.** Built as standalone binary (`s2`) wrapped by a thin Python stdlib adapter (no new Python packages needed). | **Zero changes to PyShare** |
| **C/C++ Compiler** | `/usr/bin/gcc`, `/usr/bin/g++` (GCC 16.2.0) | GCC `>= 10` (`C++17`) | Ready |
| **CUDA Toolkit** | `/usr/bin/nvcc` (`12.4.131`) | CUDA Toolkit `>= 12.4` | Ready |
| **Patch / Git / Make** | `/usr/bin/patch`, `/usr/bin/git`, `/usr/bin/make` | Required by `S2_AUTO_APPLY_LOCAL_PATCHES=ON` & submodule clone | Ready |
| **CMake** | **Not installed** (`which cmake` missing) | `cmake >= 3.14` (`CMakeLists.txt:1`) | `sudo apt install cmake` (~25–40 MiB installed, smallest footprint) |

*Note:* Two local patches exist in `rodrigomatta/s2.cpp/patches/` (`ggml-conv-transpose-1d-grid-fix-loop-fix.patch`, `ggml-conv2d-dw-grid-fix.patch`) and are auto-applied during CMake build using `/usr/bin/patch`. Source clone + `ggml` submodule + Release build consumes `~0.6–1.2 GiB` temporarily.

---

## 4. VRAM, RAM & Disk Budget (RTX 3050 Laptop 4 GiB)

### Measured System Envelope
- **GPU VRAM Total / Free Idle:** `4096 MiB` (`4.000 GiB`) total / **`3888 MiB` (`3.797 GiB`) free** when desktop Xorg/compositor is idle (`10 MiB` currently in use; increases to `~150–350 MiB` if Electron/Tauri desktop + browser windows are open).
- **Host RAM:** `15,778 MiB` (`15.41 GiB`) total / `~9,741 MiB` (`9.51 GiB`) `MemAvailable`, `~2,249 MiB` swap already allocated by existing sessions.
- **Disk Space (`/` NVMe):** `452 GiB` total, `401 GiB` used, **`29 GiB` available (`94%` used)**.

### Crucial Finding: Dynamic KV Cache vs Static README Estimate
Inspecting `s2_pipeline.cpp:849` and `s2_model.cpp:746-757` reveals a major difference from `rodrigomatta/s2.cpp`'s generic README warning (`~2.5 GB KV cache for 32,768 tokens`):
- **Actual code behavior:** Each request calls `clear_kv_cache()` and then `init_kv_cache(prompt.cols + params.gen.max_new_tokens)`.
- **Exact KV formula (`GGML_TYPE_F16`, 36 layers, `n_head_kv=8`, `head_dim=128`, K+V):**
  $$\text{Bytes per token} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB/token}$$
- Thus KV cache VRAM on CUDA is **small and bounded per request**:
  - Short clone prompt + `512` frames (`max_seq_len = 800`): **`~112.5 MiB`**
  - Reference voice prompt + `1024` frames (`max_seq_len = 1350`): **`~189.8 MiB`**
  - Long clip + `2048` frames (`max_seq_len = 2500`): **`~351.6 MiB`**

### Component VRAM / RAM / Disk Budget (`s2-pro-q4_k_m.gguf`)

| Component | Exact / Calculated Size | CPU RAM (`--codec-cpu`) | GPU VRAM (`--ngl 24`, `--codec-cpu`) | GPU VRAM (`--ngl 36`, `--codec-cpu`) | GPU VRAM (`all GPU + GPU codec`) |
|---|---:|---:|---:|---:|---:|
| **Embeddings (`embeddings`, `codebook_emb`, `fast_emb`, `norm`)** | `~250–330 MiB` *(est. Q4/Q6)* | **~250–330 MiB** *(forced CPU on CUDA)* | `0 MiB` | `0 MiB` | N/A *(CUDA keeps on CPU)* |
| **Slow-AR 36 Layers (`dim=2560, ff=9728`)** | `~1.85–2.05 GiB` *(est. `~55 MiB/layer` avg)* | `~660 MiB` *(12 CPU layers)* / `0 MiB` | **~1.32 GiB** *(24 layers)* | **~1.98 GiB** *(36 layers)* | `~1.98 GiB` |
| **Fast-AR 4 Layers + Head (`0.42B`)** | `~230–280 MiB` *(est.)* | `0 MiB` *(on GPU whenever `ngl > 0`)* | **~260 MiB** | **~260 MiB** | `~260 MiB` |
| **Audio Codec (`c.*` in `F16`)** | `~1.0–1.30 GiB` | **~1.0–1.30 GiB** | **`0 MiB`** *(on CPU)* | **`0 MiB`** *(on CPU)* | `~1.30 GiB` |
| **Dynamic KV Cache (`max_seq=1350`)** | `190 MiB` *(exact @ F16)* | `0 MiB` | **~190 MiB** | **~190 MiB** | `~190 MiB` |
| **CUDA Context + `ggml_backend_sched` Scratch / Graphs** | `~350–650 MiB` *(est., prefill chunks)* | `~300–500 MiB` *(CPU scratch + I/O buf)* | **~450–600 MiB** | **~450–650 MiB** | `~650–900 MiB` |
| **Desktop / Tauri WebKit Reserve** | `~150–350 MiB` *(when UI open)* | N/A | **~250 MiB** *(headroom)* | **~250 MiB** *(headroom)* | `~250 MiB` |
| **ESTIMATED PEAK TOTAL** | — | **`~2.2–2.8 GiB` RSS** | **`~2.47–2.62 GiB` VRAM** | **`~3.13–3.33 GiB` VRAM** | **`~4.63–4.88 GiB` (OOM)** |

### Disk Space Budget (Measured against `29 GiB` Available)
- `models/s2-pro/`: `s2-pro-q4_k_m.gguf` (`3.321 GiB`) + `tokenizer.json` (`0.011 GiB`) = **`3.33 GiB`**
- `tools/s2.cpp` clone + `build-cuda/` (`Release`): **`~0.8–1.2 GiB`** (source + `ggml` + compiled artifacts)
- `cmake` apt package: **`~0.04 GiB`**
- **Total new disk footprint:** **`~4.2–4.6 GiB`** -> Leaves **`~24.4–24.8 GiB` free** on `/` (stays below 95% threshold; keeps Drama 3 `38.65 GiB` checkpoint untouched).

---

## 5. Proposed Loading / Unloading Strategy

1. **Intra-Engine Strategy (S2-Pro Active): Keep Slow-AR + Fast-AR Resident in VRAM, Pin Codec to CPU (`--codec-cpu`)**
   - Attempting both Q4_K_M Transformer **and** F16 Codec (`1.30 GiB`) on GPU simultaneously totals `~4.6–4.9 GiB` VRAM and **will OOM** on a `3.80 GiB` card.
   - Sequential per-request GPU unload/reload (`unload transformer -> load codec 1.30 GiB -> decode -> unload codec -> reload transformer`) would stream `~3.3–3.6 GiB` over PCIe Gen3 x4 (`2.735 GiB/s` measured) plus CUDA buffer reallocation overhead on every single utterance (`~1.5–3+ s` per switch), degrading responsiveness.
   - **Recommended S2-Pro Layout:** Keep codec persistently on **CPU RAM (`--codec-cpu`)** (`s2_pipeline.cpp` supports this natively!) and start with `--gpu-layers 24` up to `--gpu-layers 36` on `--cuda 0`, probing actual peak VRAM safely via `nvidia-smi`:
     - If `--gpu-layers 36 --codec-cpu` stays under `~3.45 GiB` peak (`>= 350 MiB` free for desktop/WebKit), run all 36 Slow-AR + 4 Fast-AR layers resident on GPU with **zero per-request weight streaming**!
     - If `--gpu-layers 36` leaves `< 250 MiB` margin or triggers `ggml_backend_sched_alloc_graph` OOM during long prompts, drop to the highest stable layer count (`--gpu-layers 28` or `24`).
   - **Reference Audio Cache:** Use `--save-voice` / `.s2voice` profiles in `engine_host` so codec encoding runs **once per reference clip**, not on every generation.

2. **Cross-Engine Mutual Exclusion (Drama 3 vs S2-Pro): Single Active GPU Engine Worker**
   - Because Drama 3 (`Exp23CombinedEngine` / `Drama3ProductionAdapter`) consumes `~3.45–3.65 GiB` VRAM during peak inference and `s2` holds `~2.5–3.3 GiB` VRAM persistently, **both cannot stay loaded simultaneously**.
   - `WorkerManager` (`server/crates/engine-client/src/lib.rs`) will enforce **exclusive single-slot GPU residency**: switching `model` from `drama-3` to `s2-pro` cleanly shuts down the inactive worker (`shutdown` + process exit verification + CUDA VRAM release) before spawning/initializing the requested engine, serialized under the existing single-GPU FIFO scheduler (`max_concurrent_gpu_jobs = 1`).

---

## 6. Expected Performance Range (Estimates vs Measured Baseline)

### Measured Baseline (`Drama 3 Production` on This Exact Machine)
- **`Exp23CombinedEngine`** ([experiment23_1b4_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/experiment23_1b4_report.md)):
  - Workload: `Hello world!`, 29 frames (`~1.34 s` audio @ 21.54 Hz / 44.1 kHz): **E2E median `31.7147 s`** (`~1.09 s/frame` E2E, `~23.6×` RTF).
  - Workload: `8.31 s` Arabic clip observed in desktop log (`~179` frames): **`184.2 s` E2E** (`~1.03 s/frame`, `~22.2×` RTF).
  - Why it is slow: Drama 3 has to stream BF16/FP8 MoE expert weights from NVMe (`~1.05 GB/s` Gen3 x2) -> RAM -> PCIe (`2.735 GB/s`) on cache misses every AR step.

### Realistic S2-Pro Estimates on RTX 3050 Laptop 4 GiB (Do NOT Confuse with RTX 3090)
- **Why upstream benchmarks do NOT apply here:** Fish Audio reports `RTF = 0.195` on datacenter GPUs / RTX 3090 (24 GB VRAM, BF16 + FP16 codec all-resident + torch.compile + high memory bandwidth). RTX 3050 Laptop (4 GB GDDR6, `128-bit` bus `~192 GB/s`, 2048 CUDA cores, mobile TDP) has far lower compute/bandwidth and must run CPU embeddings + CPU F16 codec (and potentially partial `-ngl` CPU Slow-AR layers).
- **Theoretical Scenario Analysis (Clearly Tagged as Estimates — Unmeasured until Phase B Test):**

| Scenario | Weights Location | Per-Frame Slow-AR + Fast-AR Est. | CPU `F16` Codec Overhead Est. (`16-frame` windowed / final decode) | Est. `s/frame` (Effective) | Est. RTF (Effective @ `21.54 Hz`) | Est. Time for `30 frames` (`~1.4s` audio) | Est. Time for `180 frames` (`~8.3s` audio) |
|---|---|---:|---:|---:|---:|---:|---:|
| **A: Full Transformer GPU (`-ngl 36 --codec-cpu`)** *(if fits `<3.5 GiB`)* | Slow-AR `36/36` GPU, Fast-AR GPU, Emb CPU | `~0.03–0.07 s/fr` *(est. CUDA Q4_K_M + CPU emb gather)* | `~2–6 s` *(i5-11320H 4C/8T AVX2 F16 DAC decode)* | **`~0.06–0.15 s/fr`** | **`~1.3× – 3.2×`** | **`~3 – 6 s`** *(incl. prefill)* | **`~12 – 28 s`** |
| **B: Partial Offload (`-ngl 24 --codec-cpu`)** *(12 Slow-AR layers on CPU)* | Slow-AR `24/36` GPU + `12/36` CPU + Fast-AR GPU | `~0.14–0.30 s/fr` *(12× FFN/QKV GEMV @ DDR4 ~50 GB/s every token!)* | `~2–6 s` | **`~0.18–0.35 s/fr`** | **`~3.9× – 7.5×`** | **`~7 – 12 s`** | **`~32 – 65 s`** |
| **C: Deep CPU Offload (`-ngl 10 --codec-cpu`)** | Slow-AR `10/36` GPU + `26/36` CPU | `~0.40–0.70 s/fr` *(DDR4 bandwidth bound)* | `~2–6 s` | **`~0.45–0.75 s/fr`** | **`~9.7× – 16×`** | **`~15 – 24 s`** | **`~80 – 135 s`** |

*Note on Dual-AR DDR4 Bottleneck:* At batch size 1, each CPU-offloaded Slow-AR layer reads `~55 MiB` from host DDR4 per frame. On a dual-channel laptop i5 (`~40–50 GB/s` real stream), 12 CPU layers = `~660 MiB/step` = **`>= 13–25 ms` minimum per frame from RAM reads alone**, plus CPU-GPU synchronization stalls at layer `ngl` boundary (`cudaMemcpy` per token). **Hence `-ngl 36` (or `>= 28–32`) is critical** if VRAM allows; `-ngl 10` would lose most of the speedup advantage!

### Minimum Performance Threshold to Justify Adopting S2-Pro
Given the **non-commercial license constraint** and maintenance burden of a second C++ backend:
- **Minimum worthwhile speedup:** **At least `3.5×–4.0×` faster E2E (`<= 0.25–0.28 s/frame`, RTF `<= ~6.0×`, `30 frames <= 8–9s`, `180 frames <= 45–50s`)** while preserving clean audio and usable Arabic/English cloning quality.
- If real testing on `-ngl <= 18` yields `< 2.5×` speedup (`> 0.40 s/frame`) or hits frequent OOM/swap thrashing, **reject S2-Pro integration**.

---

## 7. Known Technical & Licensing Risks

### A. Licensing Risk (BLOCKING for Commercial Use)
- **Verified Upstream License (`fishaudio/s2-pro/LICENSE.md`, March 7, 2026):** **Fish Audio Research License Agreement**.
  - Section II grants royalty-free rights **ONLY** for `Research Purpose` or `Non-Commercial Purpose` (hobbyist/evaluation/testing).
  - Section III states explicitly: *"Any use of the Fish Audio Materials or Derivative Works for a Commercial Purpose requires a separate written license agreement from Fish Audio."*
- **Third-Party Quants Inherit Same Terms:** `rodrigomt/s2-pro-gguf` and `mach9243/s2-pro-gguf` explicitly state S2-Pro weights are covered by the Fish Audio Research License; quantization is a Derivative Work under Section I and **does not remove commercial restrictions**.
- **Contrast with Drama 3 (`models/drama-3/LICENSE`):** Drama 3 uses the **Fish Audio Community License Agreement v1.0**, which allows commercial use below `$500k` revenue thresholds. Therefore, **S2-Pro can only be tested/kept as an optional non-commercial/eval model**, never a silent drop-in commercial substitute.

### B. Technical & Behavioral Risks
1. **Strict Incompatibility with Drama 3 `.codes.pt` Files (Do NOT Reuse):**
   - Even though both `codec.pth` files share byte size `1,871,099,728 B`, weight identity is **unverified**, semantic token ranges differ completely (`S2-Pro semantic_begin_id=151678..155773` vs `Drama 3 semantic_start_token_id=248099..252194`), prompt formats differ (`s2_prompt.cpp` vs `Drama3Engine.build_prompt_rows()`), and `s2.cpp` caches encoded voices in its own `.s2voice` format (`s2_voice.cpp`). Reusing Drama 3 `.codes.pt` without proof risks corrupted audio or invalid token IDs. **Always re-encode reference audio cleanly via `s2.cpp` `--save-voice`.**
2. **VRAM Headroom & WebKit Coexistence (`3.80 GiB` Limit):**
   - If the user runs the Tauri desktop app (`webkit2gtk`) plus Chrome/IDE simultaneously, available free VRAM can drop from `3.88 GiB` down to `~3.2–3.4 GiB`. `-ngl 36` might fit cleanly headless (`sudo`/terminal benchmark) yet OOM when Desktop WebKit uses VRAM, requiring `-ngl 24–28` as the safe desktop profile.
3. **CPU `F16` CodecLatency vs `--codec-cpu`:**
   - `s2.cpp`'s default non-incremental streaming re-decodes prefix context windows (`s2_pipeline.cpp:198-280`), and even offline `--codec-cpu` runs `F16` DAC conv layers on 4 CPU cores (`i5-11320H`). We must benchmark actual `decode_ms` during testing to verify CPU DAC isn't a multi-second bottleneck on `8–30s` clips.
4. **Multilingual / Arabic & Long-Text Degradation:**
   - Although `s2_tokenizer.cpp` handles UTF-8 ByteLevel tokens correctly, `s2.cpp` docs explicitly warn voice quality/amplitude degrades past `~800` semantic tokens (`~37s`), and Q4_K_M quantization has **not** been validated on Arabic (`ar`) or mixed Arabic/English prompts in `rodrigomatta/s2.cpp` (only Russian/English anecdotes exist in README). Must test Arabic parity against Drama 3 directly before adopting even for local eval.
5. **Cancellation & Timeout Semantics:**
   - Current Drama 3 production reports cooperative cancellation (`WorkerManager` tracks child process). With standalone `s2` CLI/subprocess invocation per job (or supervised persistent `--server`), hard cancellation means terminating or interrupting the local subprocess / request cleanly without stranding VRAM.

---

## 8. Step-by-Step Implementation Plan (Only After Explicit User Approval)

### Phase 1 — Isolated Build & Headless Smoke Benchmark (Zero Platform Changes)
1. Install minimal build dependency: `sudo apt-get update && sudo apt-get install -y cmake`.
2. Clone `rodrigomatta/s2.cpp` with submodules into `/home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp` and build `Release` with `-DS2_CUDA=ON`.
3. Download ONLY `s2-pro-q4_k_m.gguf` (`3.321 GiB`) + `tokenizer.json` (`12.2 MB`) into `/home/kali/Desktop/Drama3-AirLLM/models/s2-pro/`.
4. Write a **Research-License notice** (`models/s2-pro/LICENSE_NOTICE.txt`) marking the model non-commercial/eval only.
5. Run standalone CLI feasibility matrix on `Hello world!` and 1 short Arabic reference prompt (`--prompt-audio` from `/home/kali/Desktop/chrachter/` trimmed WAV + transcript):
   - Test `-ngl 36 --codec-cpu`, `-ngl 28 --codec-cpu`, `-ngl 24 --codec-cpu`.
   - Record peak VRAM (`nvidia-smi`), RAM RSS, `pswpout`, `gen_ms`, `codec_ms`, E2E wall time, `s/frame`, RTF, and subjective audio quality vs Drama 3.
6. **Gate Decision:** Proceed to Phase 2 **ONLY** if stable peak VRAM leaves `>= 300 MiB` free for desktop AND real E2E speedup is `>= 3.5×` with acceptable Arabic/English audio quality. Otherwise stop and clean up `tools/s2.cpp` + `models/s2-pro/`.

### Phase 2 — Adapter & API Integration (Preserving `AudioModelAdapter` & Single-GPU Rule)
1. **`engine_host/s2pro_adapter.py`:** Implement `S2ProAdapter` conforming strictly to [`AudioModelAdapter`](file:///home/kali/Desktop/Drama3-AirLLM/engine_host/adapter.py#L89-L101) (`engine_name="s2-pro"`, `supports_voice_cloning=True`, `supports_emotion_tags=True`, `supports_streaming=False` initially, wrapping `/home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp/build/s2` subprocess or managed local child). Never touch `src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py`, or `engine_host/drama3_adapter.py`.
2. **Per-Model Voice Reference Isolation (`server/crates/api/src/store.rs` & API):** Keep Drama 3 `.codes.pt` untouched; add `s2_voice_path` (`.s2voice` under app-managed `voices/` storage) generated cleanly via `s2 --save-voice` when `model == "s2-pro"`, never cross-reading `.codes.pt` caches.
3. **Engine Slot Switching (`engine_host/worker.py` + `server/crates/engine-client/src/lib.rs`):** Parameterize worker spawn/switch by `model_id` (`drama-3` | `s2-pro`), strictly guaranteeing **at most 1 active GPU worker/adapter** (`shutdown()` active adapter + `torch.cuda.empty_cache()` / child exit before loading the other).
4. **Rust Validation & UI Routing ([server/crates/api/src/lib.rs](file:///home/kali/Desktop/Drama3-AirLLM/server/crates/api/src/lib.rs#L611-L619)):**
   - Replace hardcoded `if req.model != "drama-3"` check with lookup against registered/installed adapters from `models.list`.
   - Expose `"license_tier": "non_commercial_research"` metadata in `GET /v1/models` and display a clear **Non-Commercial / Research Only** badge in the Desktop UI model selector, keeping **`drama-3` as default and fallback**.

---

## 9. Rollback & Isolation Strategy

| Layer | Isolation Mechanism | Instant Rollback Procedure |
|---|---|---|
| **Drama 3 Production Engine** | `src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py` and `models/drama-3/` are **100% read-only / unmodified** (`SHA256` verified before & after). | Zero action needed — original engine files never altered. |
| **Python Environment** | `/home/kali/.pyshare/environments/drama3-airllm/` untouched (zero `pip install` or `torch` upgrades). | Zero action needed. |
| **S2-Pro Binary & Weights** | Isolated under `tools/s2.cpp/` and `models/s2-pro/` (`~4.5 GiB`). | `rm -rf tools/s2.cpp models/s2-pro` frees full `4.5 GiB` disk immediately. |
| **API / Adapter Integration** | Separate `engine_host/s2pro_adapter.py` + additive `S2_PRO_ENABLED=0/1` config toggle in Rust API/Worker. | Set `S2_PRO_ENABLED=0` (or remove `engine_host/s2pro_adapter.py` and the additive model-routing branch in `server/` & `engine_host/`) and restart API; `drama-3` remains default and immediate fallback. |

---

## 10. Final Recommendation

1. **Product / Commercial Deployment:** **NO-GO** — `fishaudio/s2-pro` (`Fish Audio Research License`, March 7, 2026) legally bars commercial use without a separate paid agreement from Fish Audio, so Drama 3 (`Community License`) must remain the primary production/commercial engine.
2. **Isolated Local Speed Evaluation (Phase 1 Test Only):** **CONDITIONAL GO** — If you want empirical numbers on this exact RTX 3050 laptop for personal/research comparison:
   - Use **`rodrigomatta/s2.cpp`** (`-DS2_CUDA=ON`) + **`rodrigomt/s2-pro-gguf` (`s2-pro-q4_k_m.gguf` + `tokenizer.json`, `3.33 GiB`)** + **`--codec-cpu`** + **`--gpu-layers` sweep (`36 -> 28 -> 24`)**.
   - **Pre-conditions requiring your approval before execution:**
     1. Allow installing `cmake` (`sudo apt install cmake`, ~40 MB) — GCC 16, `nvcc 12.4`, `patch`, `git`, and `make` are already present.
     2. Accept `~4.5 GiB` temporary disk usage (dropping free NVMe from `29 GiB` to `~24.5 GiB`).
     3. Acknowledge the **Fish Audio Research License** non-commercial restriction for any S2-Pro test artifacts.

**Execution halted here as instructed — zero downloads, installations, builds, code changes, or GPU runs were performed.**
