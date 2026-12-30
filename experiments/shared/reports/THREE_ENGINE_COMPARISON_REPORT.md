# Three-Engine Comparison Report: DRAMA3 vs. MOSS-TTS v1.5 vs. Fish S2-Pro

**Hardware:** NVIDIA RTX 3050 Laptop (4 GB / `3,897 MiB` VRAM), Intel i5-11320H (4C/8T), 16 GB RAM, PCIe Gen3 x4 + NVMe Gen3 x2  
**Date:** 2026-12-11

---

## 1. How Each Model Runs on This Hardware

| Property | `drama-3` (Comb17 + B4) | `fish-s2-pro` | `moss-tts-v1.5` |
|---|---|---|---|
| **Architecture & Size** | 30 GiB FP8 MoE + Modded-DAC (`38.65 GiB` total) | 4B Q4_K_M GGUF + CPU DAC (`3.34 GiB`) | 8B Q4_K_M GGUF (`4.70 GiB`) + Tokenizer v1 (`24 kHz`) |
| **Execution Path** | Streaming Safetensors from NVMe/RAM (`cache_cap=160`, `480.12 MiB` pool) + DAC | Native C++/CUDA `s2.cpp` (`36/36` layers GPU, CPU `F16` DAC) | Hybrid `llama.cpp` (`24–26/36` layers GPU, `10–12` CPU) -> release GPU -> GPU `FP16` Tokenizer v1 |
| **Sample Rate / Frame Rate** | `44.1 kHz` mono (`21.53 Hz`) | `44.1 kHz` mono (`21.53 Hz`) | `24 kHz` mono (`12.5 Hz`, `32`-codebook delay pattern) |
| **Voice Profile Format** | `.codes.pt` | `.s2voice` | `.moss.npy` |
| **License** | Fish Audio Community v1.0 | **Non-Commercial Research License** | **Apache License 2.0 (Commercial Allowed)** |

---

## 2. Optimizations Applied to Each Model

### 2.1 `drama-3` (`Exp23CombinedEngine`)
- **Comb17 Adaptive Hybrid Cache (`cache_cap=160`):** Per-layer adaptive LFU quotas (`0/2/4/6/8`, `fcap=4`) for layers `L0–L31` and LRU at `L32–L39`, keeping `480.12 MiB` VRAM pool fixed.
- **Exp 23.1B-2 Coalesced Expert I/O:** Merged physically adjacent expert weight reads, cutting `os.preadv` calls by `65.7%`.
- **Exp 23.1B-3 `16 MiB` Pinned Dense Staging:** Eliminated pageable H2D overhead on dense weight transfers.

### 2.2 `fish-s2-pro` (`S2ProAdapter`)
- **Q4_K_M Native C++/CUDA (`rodrigomatta/s2.cpp`):** Fit all `36/36` transformer layers into `2,864 MiB` VRAM (`--gpu-layers 36 --codec-cpu --threads 4`).
- **Single-Pass Codec (`--stream-decode-stride 4096`):** Eliminated `4×` redundant CPU DAC sliding-window re-decoding (`734` -> `206` frame decodes, cutting decode from `117.81 s` -> `28.61 s`).
- **Persistent Worker (`libs2_bridge.so`):** Keeps the model loaded in VRAM across sequential requests (`~6.57 s` init amortized).

### 2.3 `moss-tts-v1.5` (`MossTtsV15Adapter`)
- **Q4_K_M Backbone + Physical-Core Affinity (`combo24` / `combo26`):** Placed `24/36` (`3,269 MiB`) or `26/36` (`3,495 MiB`) layers on CUDA and pinned remaining CPU layers to `4` physical cores (`0,1,2,3`), cutting AR step latency from `~215 ms` -> `124.04 ms`.
- **Exact Algebraic Sparse `lm_head_text` + `torch_fp16`:** Skips `32` flush steps, computes only `[151656, 151662]` during audio steps, and uses `torch.mv` on the `1` full-vocab step (`6.66 s` -> `0.370 s`).
- **Zero-Copy `MmapEmbeddingLookup` + `madvise(MADV_WILLNEED)`:** Saved `2.55 GiB` RAM and eliminated major page faults.
- **Sequential GPU-Resident `FP16` Tokenizer v1:** Meta-device init, drops unused `3.38 GiB` `encoder`, streams `decoder` (`fp16`) + `quantizer` (`fp32`) directly to CUDA (`44.08 s` CPU -> `0.26 s` GPU decode).

---

## 3. Speed Comparison: Without Our Changes vs. With Our Changes

| Engine & Workload | Without Our Optimizations (Same Hardware) | With Our Optimizations | Speedup |
|---|---:|---:|---:|
| **`drama-3`** (`Hello world!`, 29 frames / `1.35 s`) | `144.31 s` (`--ram-cache-mb 0` / Config B) | **`31.7147 s`** (`Exp23CombinedEngine`) | **`4.55×`** |
| **`fish-s2-pro`** (`9.57 s` / 206 frames English) | `138.61 s` warm (default `stride=16`, `4` CPU decode batches) | **`48.16 s`** warm (`stride=4096`, `1` decode batch) | **`2.88×`** |
| **`fish-s2-pro`** (`1.35 s` / 29 frames English) | `~14–18 s` (`--ngl 24`, cold/unoptimized) | **`8.54 s`** warm / `15.72 s` cold (`--ngl 36`) | **`~1.7×`** |
| **`moss-tts-v1.5`** (`Hello world.`, `1.12–1.28 s`) | **`~68.8 s`** (`20.99 s` AR + `47.84 s` CPU Tok v1) | **`10.731 s`** (`combo26`) / **`10.864 s`** (`combo24`) cold E2E | **`6.41×`** |

---

## 4. Did Our Optimizations Affect Audio Quality?

- **`drama-3`:** **ZERO quality change.** All 319 tokens (`29` frames) and WAV SHA-256 (`4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`) are **bit-for-bit identical** to uncached baseline (`319/319` exact parity).
- **`fish-s2-pro`:**
  - `Q4_K_M` quantization (`4.91 BPW` vs BF16) is inherent to fitting 4B into 4 GB VRAM; natural intelligible English and Arabic verified by listening.
  - `--stream-decode-stride 4096` **improved or preserved** long-clip quality by eliminating inter-window stitching across `4` decode batches.
- **`moss-tts-v1.5`:**
  - `Q4_K_M` quantization (`4.91 BPW` vs `15.83 GiB` BF16) is required to fit the `8B` backbone on this hardware.
  - Our **runtime optimizations** (`MmapEmbeddingLookup`, sparse `lm_head_text`, `torch_fp16`, physical-core affinity, `FastGPUTokenizerDecoder` `fp16`) preserve **bit-for-bit exact AR token logic** at `ngl=24` and **`0.999997` Pearson correlation** (`0.24%` relative L2 error, zero NaNs/clipping) between GPU `FP16` Tokenizer v1 and the `FP32` CPU reference. (No precision reduction was done to the Tokenizer `quantizer` (`fp32`), and sampling hyperparameters were kept untouched.)

---

## 5. Why They Rank Differently on Quality, Features, and Speed

### Quality & Feature Ranking (`DRAMA3 > MOSS-TTS v1.5 > S2-Pro`)
1. **Why `drama-3` has top expressiveness/control:** `drama-3` is a `30+ GiB` full FP8 Mixture-of-Experts model running native `44.1 kHz` audio with native bracket emotion tags (`[calm]`, `[whisper]`, `[sigh]`), multi-speaker tags (`<|speaker:0|>`), `83` languages, and zero weight quantization loss below FP8.
2. **Why `moss-tts-v1.5` beats `fish-s2-pro` for platform use:**
   - **8B model capacity** (`Qwen3-8B` delay architecture vs 4B) + **Apache-2.0 license** (safe for commercial product deployment, unlike S2-Pro's non-commercial Research License).
   - Dedicated `Instruction` / `Language` conditioning for `31+` languages and zero-shot `.moss.npy` cloning.
   - Trade-off: `24 kHz` mono audio (vs `44.1 kHz` in `drama-3` and `fish-s2-pro`).

### Speed Ranking (`MOSS GPU Tokenizer vs S2-Pro Full-GPU AR vs DRAMA3 NVMe Streaming`)
- **Why `fish-s2-pro` and `moss-tts-v1.5` are `3×–6×` faster than `drama-3`:**
  - `drama-3` cannot fit in 16 GB RAM (`30 GiB` experts), so it is permanently **NVMe I/O bound**, streaming `~960 MiB/frame` from SSD (`1.09 s/frame`).
  - Both `fish-s2-pro` (`Q4_K_M`, `2.38 GiB` weights) and `moss-tts-v1.5` (`Q4_K_M`, `4.70 GiB` weights) keep active layers in GPU VRAM / RAM without SSD streaming per frame.
- **Why `moss-tts-v1.5` beats `fish-s2-pro` on decode & long-clip scaling (while `fish-s2-pro` wins raw short warm AR):**
  1. **Tokenizer/Codec speed (`0.26 s` GPU vs `5.44–28.61 s` CPU):** `moss-tts-v1.5` unloads AR and runs its Tokenizer v1 decoder on **GPU in `FP16`** (`0.263 s` for `1.28 s` = ~`4.9×` faster than real-time), whereas `fish-s2-pro` keeps all 36 AR layers in VRAM and runs DAC on **CPU** (`5.44 s` for `1.35 s`; `28.61 s` for `9.57 s`).
  2. **Frame rate (`12.5 Hz` vs `21.53 Hz`):** MOSS generates `12.5` frames per second of audio vs S2-Pro's `21.53` frames/sec (`1.72×` fewer frames for the same audio duration). On a ~`10 s` clip, S2-Pro (`36/36` GPU layers, `~95 ms/frame` AR + `28.61 s` CPU decode) takes **`48.16 s`** warm, whereas MOSS (`~153` steps × `~124 ms/step` AR + `~0.6 s` GPU decode) scales to **`~20 s`**.
  3. **Short-clip AR raw speed (`fish-s2-pro` vs `moss-tts-v1.5`):** Because `fish-s2-pro` is smaller (`4B`) and fits `36/36` layers on CUDA, its warm per-step AR loop (`91 ms/frame`, `8.54 s` warm for `1.35 s`) is faster than MOSS's `8B` hybrid `24–26/36` GPU + `10–12` CPU layers (`124 ms/step`, `10.73 s` cold / `~9.1 s` warm for `1.28 s`).
