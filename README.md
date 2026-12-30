<p align="center">
  <img src="docs/images/polyvox_banner.jpg" alt="PolyVox Studio — Running Frontier AI Voice Models on Weak PCs" width="100%" />
</p>

<h1 align="center">PolyVox</h1>

<p align="center">
  <strong>An open systems-optimization research project &amp; local desktop studio for running large frontier AI speech models (35B MoE, 8B, 4B) on weak PCs (4 GB VRAM · 16 GB RAM) — and scaling directly to high-VRAM GPUs without offloading.</strong>
</p>

<p align="center">
  <a href="https://github.com/ghassen15874/PolyVox">
    <img src="https://img.shields.io/badge/GitHub-ghassen15874%2FPolyVox-181717?style=flat-square&logo=github" alt="GitHub Repo" />
  </a>
  <img src="https://img.shields.io/badge/Target-4GB%20VRAM%20Laptops%20%E2%86%94%2024GB%20GPUs-00b4d8?style=flat-square" alt="4GB to 24GB+" />
  <img src="https://img.shields.io/badge/Rust%20%2B%20Tauri%202%20%2B%20Svelte%205-Desktop%20Studio-orange?style=flat-square" alt="Stack" />
  <img src="https://img.shields.io/badge/PyTorch%20%2B%20Triton%20%2B%20GGUF-Optimized%20Runtimes-purple?style=flat-square" alt="Runtimes" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Pause%20%26%20Resume%20Downloads-yellow?style=flat-square" alt="Resumable Downloads" />
  <img src="https://img.shields.io/badge/License-MIT%20(Code)%20%7C%20Model%20Terms%20Vary-blue?style=flat-square" alt="License" />
</p>

---

## What Is PolyVox?

**[PolyVox](https://github.com/ghassen15874/PolyVox)** started as a systems-optimization research project: **can massive neural TTS and multi-speaker models built for server GPUs (`16–80 GB VRAM`) run reliably offline on an ordinary laptop with only `4 GB VRAM` and `16 GB RAM`—trading real-time speed for consumer hardware compatibility?**

Through custom streaming I/O, kernel fusion, quantization, mmap weight sharing, and strict memory scheduling, **PolyVox** makes these models practical on weak hardware—and packages everything into **PolyVox Studio**, a portable local-first desktop app + HTTP API that any user can run on **any PC**:

- **Built for Weak PCs First (`4 GB VRAM / 16 GB RAM`):** Runs 35B MoE (`38.65 GiB` FP8 / `20.6 GiB` W4A16 Q4), 8B (`MOSS-TTS v1.5`), and 4B (`S2-Pro`) models via NVMe streaming, adaptive LFU/LRU expert caching, Triton W4A16 kernels, and mmap offloading.
- **Zero-Offload Scaling on Stronger PCs (`8–24 GB+ VRAM`):** Detects host GPU VRAM at runtime—if a user runs on a `16 GB` or `24 GB` GPU, models automatically keep layers/experts directly on GPU without CPU offloading bottlenecks.
- **No-Download Model-by-Model Fallback:** Every engine degrades cleanly within its own memory profiles (`e6_safe_800` → `q4_base_310`, `direct_36L` → `combo24`) or falls back only to already-installed lighter engines—never forcing unexpected extra downloads on 4 GB PCs.
- **Built-in Resumable Model Downloader:** Start with zero weights on disk and download any engine inside the app with **Pause / Stop & Resume** (HTTP `Range` `.part` files + SQLite state preserved across restarts).

---

## Measured Optimization Research (`4 GB VRAM` Reference Hardware)

All baseline and optimized numbers below were measured on an **NVIDIA RTX 3050 Laptop GPU (`4 GB` / `3,897 MiB` usable VRAM)**, **Intel Core i5-11320H (`4C/8T`)**, **16 GB RAM**, **NVMe Gen3 x2**:

| Model / Engine | Audio Duration | Unoptimized Baseline | Optimized PolyVox (`4 GB VRAM`) | Real-Time Factor (RTF) | Speedup vs Baseline | Key Techniques Engineered |
|---|---:|---:|---:|---:|---:|---|
| **Drama 3 FP8** (`38.65 GiB`, 29 fr) | `1.35 s` | `144.31 s` | **`31.71 s`** (`Exp23CombinedEngine`) | **`23.5×` slower** (`RTF 23.5`) | **`4.55×`** | `Comb17` hybrid LFU/LRU cache (`160` slots / `480 MiB`), coalesced `os.preadv` (`-65.7%` calls), `16 MiB` pinned dense H2D staging |
| **Drama 3 Q4** (`20.6 GiB` W4A16, 26 fr) | `~1.21 s` | `32.73 s` (FP8) / `20.38 s` (Q4) | **`14.24 s`** (`e6_safe_800`) · **`13.12 s`** (`e6_fast_360`) | **`~10.8×–11.8×` slower** | **`2.30×–2.50×`** vs FP8 | RTN+clip `G=128` packing, Triton fused GEMV/dequant, `800`-slot `L0–L7` VRAM cache, GPU shared MTP tower |
| **MOSS-TTS v1.5** (`8B` Q4_K_M) | `1.12 s` | `~68.8 s` (`47.84 s` CPU Tok) | **`10.86 s`** (`combo24`) · **`10.73 s`** (`combo26`) | **`~9.6×–9.7×` slower** | **`6.41×`** | Sparse `lm_head_text` (`6.66 s → 0.37 s`), mmap embeddings, CPU affinity `{0..3}`, GPU `FP16` Tokenizer v1 (`44.08 s → 0.26 s`) |
| **Fish S2-Pro** (`4B` GGUF Q4_K_M) | `9.57 s` | `138.61 s` (stride 16) | **`48.16 s`** warm (single-pass decode) | **`5.03×` slower** (`RTF 5.03`) | **`2.88×`** | Native `s2.cpp` CUDA (`36/36` GPU layers), single-pass offline codec (`stride=4096`, `117.81 s → 28.61 s`), persistent C++ bridge |

> **Honest performance expectation (`4 GB VRAM` ≠ real-time):** Offloading tens of gigabytes over NVMe and PCIe on a 4 GB laptop GPU is **not real-time**—for example, `31.71 s` for `1.35 s` of Drama 3 FP8 speech is `~23.5×` slower than real-time. Our engineering removes multi-minute OOM-prone bottlenecks (`2.3×–6.4×` faster than unoptimized offloaded baselines) so large models run predictably offline; on `16–24 GB+ VRAM` GPUs, disabling offloading avoids PCIe/NVMe streaming overhead.
>
> **Bit-accuracy & Quality:** Drama 3 FP8 (`Exp23CombinedEngine`) produces **100% bit-identical (`319/319` tokens)** audio to the uncached baseline; MOSS-TTS v1.5 GPU `FP16` Tokenizer v1 preserves **`0.999997` Pearson correlation** against the `FP32` CPU reference. Detailed reports live under [`experiments/README.md`](experiments/README.md).

### Sample Audio Outputs

Curated lightweight WAV outputs (`~2.5 MiB` total) live under [`docs/samples/`](docs/samples/) (bulk `.wav`/`.pt` benchmark dumps are excluded from Git history to keep clones lightweight):

- Drama 3 FP8 (Arabic): [`docs/samples/drama3_fp8_ar.wav`](docs/samples/drama3_fp8_ar.wav)
- Drama 3 Q4 `e6_safe_800` (English): [`docs/samples/drama3_q4_en.wav`](docs/samples/drama3_q4_en.wav)
- MOSS-TTS v1.5 `combo24` (English): [`docs/samples/moss_v15_en.wav`](docs/samples/moss_v15_en.wav)
- Fish S2-Pro Single-Pass Codec (English / Arabic): [`docs/samples/s2pro_en.wav`](docs/samples/s2pro_en.wav) · [`docs/samples/s2pro_ar.wav`](docs/samples/s2pro_ar.wav)

---

## Hardware-Adaptive Per-Model Execution (`4 GB` ↔ `16 GB+`)

PolyVox probes host GPU VRAM, CPU cores, and OS/architecture dynamically on startup (`paths.rs`) and picks the best tier per model automatically:

| Engine ID | 4 GB VRAM PC (Weak PC Mode) | 8–12 GB VRAM PC | 16–24 GB+ VRAM PC (Direct GPU Mode) |
|---|---|---|---|
| **`drama-3`** *(default)* | `Comb17` (`160` slots + pinned dense H2D) | `1,400–2,600` LRU expert slots | **`4,200–6,400` LRU expert slots in VRAM** |
| **`drama-3-q4`** | `e6_safe_800` (`800` slots, steps down to `q4_base_310` if tight) | `vram_8g_2400` / `vram_12g_4800` + GPU MTP | **`vram_16g_7200` / `direct_gpu_full` (`7,200–10,240` expert slots — zero CPU expert offload)** |
| **`moss-tts-v1.5`** | `combo24` (`24/36` GPU layers + mmap heads) | `combo30` / `direct_36L` | **`direct_36L` (`36/36` GPU layers — zero CPU backbone offload)** |
| **`fish-s2-pro`** | `36L CUDA` + CPU codec (`4` threads) | `36L CUDA` + CPU codec (up to `8` threads) | `36L CUDA` + CPU codec (up to `8` threads) |

---

## What PolyVox Studio Gives You

- **Four Model Integrations in One Desktop App:** Switch seamlessly between `moss-tts-v1.5`, `drama-3-q4`, `drama-3`, and `fish-s2-pro`—CUDA memory is automatically released cleanly between switches.
- **In-App Hugging Face Downloader (`Download · Pause/Stop · Resume · Remove`):**
  - Preserves completed shards and `.part` partial files plus SQLite state (`model_downloads`) so downloads pause cleanly and resume byte-for-byte after restarts.
  - Supports custom Hugging Face repo IDs, revisions, and optional `HF_TOKEN`.
  - Automatically symlinks `codec.pth` if FP8 is already present (`~1.74 GiB` saved), and uses HTTP `Range` safetensors slicing on MOSS v1.5 to fetch only `~2.88 GiB` of BF16 embeddings/LM-heads instead of all `15.8 GiB`.
- **Unified Voice Identity & Consent-Gated Cloning:** Upload/record a voice sample **once** under `data/voices/` with a mandatory consent record; PolyVox generates per-engine acoustic caches (`.codes.pt`, `.q4.codes.pt`, `.moss.npy`, `.s2voice`) lazily when synthesizing.
- **Character Manager & Multi-Segment Dialogue Studio:** Link characters, avatars, default instructions, and sampling parameters (`temperature`, `top_p`, `top_k`, `max_new_frames`) across multi-speaker scenes (`<|speaker:0|>`..`<|speaker:15|>`, `[calm]`, `[whisper]`).
- **83 Languages & Localized RTL UI:** Preserves arbitrary UTF-8 Unicode prompts end-to-end across **English (LTR)**, **العربية (RTL)**, and **Français (LTR)**.

---

## Real Application Screenshots

<table>
  <tr>
    <td align="center" width="33%">
      <strong>Dashboard &amp; Live GPU Telemetry</strong><br/>
      <img src="docs/images/screen_dashboard.png" alt="PolyVox Studio Dashboard" width="100%" />
    </td>
    <td align="center" width="33%">
      <strong>Generate Audio (4 Engines)</strong><br/>
      <img src="docs/images/screen_generate.png" alt="PolyVox Studio Generate Audio" width="100%" />
    </td>
    <td align="center" width="33%">
      <strong>Consent-Gated Voice Cloning</strong><br/>
      <img src="docs/images/screen_voice_cloning.png" alt="PolyVox Studio Voice Cloning" width="100%" />
    </td>
  </tr>
</table>

---

## System Architecture

<p align="center">
  <img src="docs/images/polyvox_architecture.jpg" alt="PolyVox System Architecture" width="100%" />
</p>

```text
Tauri 2 Desktop / Web UI (Svelte 5 + Tailwind)
        │  HTTP JSON & WAV on 127.0.0.1:8765 (loopback-only)
        ▼
Rust Axum Core Daemon (server/crates/api)
  ├── Portable Runtime Discovery (paths.rs: exe/cwd auto-root, Python, CUDA probe)
  ├── Single-GPU FIFO Scheduler & Linux PSI Guard (psi.rs)
  ├── Resumable HTTP Range Download Supervisor (downloads.rs -> model_downloader.py)
  └── SQLite WAL Store (store.rs: voices, consent, characters, jobs, model_downloads)
        │  stdin/stdout UTF-8 JSONL protocol (fd 1 reserved; logs on stderr)
        ▼
Persistent Python Worker (engines/worker.py)
  ├── drama3_adapter.py        (Default · Protected FP8 Comb17 / scaled LRU)
  ├── drama3_q4/adapter.py     (Drama 3 W4A16 Triton runtime · 4GB ↔ 24GB auto-tier)
  ├── moss_adapter.py          (MOSS-TTS v1.5 Q4_K_M + FP16 Tokenizer v1)
  └── s2pro_adapter.py         (Native s2.cpp CUDA bridge)
```

---

## Quick Start (Any PC)

### Prerequisites
- **OS:** Linux (`x86_64` or `arm64`, NVIDIA GPU or CPU-only)
- **Python:** 3.10–3.13 (`pip` / `uv` / `.venv`)
- **Build Tools:** Rust (`cargo` / `rustc`), Node.js + npm (`ui/`), and Tauri Linux dependencies (`libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libayatana-appindicator3-dev` on Debian/Ubuntu)

### 1. Clone & Install Python Dependencies
```bash
git clone https://github.com/ghassen15874/PolyVox.git
cd PolyVox

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
> **GPU users:** Install CUDA-enabled PyTorch matching your CUDA driver (`cu124`, etc.) for GPU inference. `drama-3-q4` and `drama-3` run directly via PyTorch/Triton with no extra native libraries. (`moss-tts-v1.5` and `fish-s2-pro` use prebuilt or release-provided `libggml-cuda` / bridge `.so` libraries placed in `engines/native/`, which are excluded from Git tracking due to GitHub's 100 MB file limit.)

### 2. Build Frontend & Rust Binaries
```bash
cd ui
npm install
npm run build
cd ..

cd server
cargo build --workspace --bins
cd ..
```

### 3. Launch PolyVox Studio
```bash
# Desktop application (starts embedded API at http://127.0.0.1:8765)
./server/target/debug/desktop

# Or standalone headless HTTP server
./server/target/debug/server
```
Open **Models** inside the app to download any model directly from Hugging Face with **Pause / Stop / Resume**.

---

## Local REST API Summary (`http://127.0.0.1:8765`)

Full OpenAPI specification: [`server/openapi.json`](server/openapi.json) (`GET /openapi.json`).

- **Health & Models:** `GET /health` · `GET /v1/models` · `POST /v1/models/select`
- **Resumable Model Downloads:** `GET /v1/models/downloads` · `POST /v1/models/:id/download` · `POST /v1/models/:id/download/pause` · `POST /v1/models/:id/download/resume` · `POST /v1/models/:id/download/cancel` · `DELETE /v1/models/:id/files`
- **Synthesis & Jobs:** `POST /v1/audio/speech` · `POST /v1/jobs/:id/cancel` · `GET /v1/jobs/:id` · `GET /v1/jobs/:id/audio`
- **Voices & Characters:** `GET /v1/voices` · `POST /v1/audio/voice-clone` · `POST /v1/voices/:id/engines/:engine_id/generate` · `DELETE /v1/voices/:id/consent` · `GET/POST/PATCH/DELETE /v1/characters`

---

## Repository Layout

- `engines/` — Unified JSONL worker, hardware-adaptive adapters, W4A16 Triton runtime, resumable HF downloader, and native bridges ([`engines/README.md`](engines/README.md))
- `server/` — Rust Cargo workspace (`api`, `engine-client`, `server`, `desktop`) & OpenAPI schema
- `ui/` — Svelte 5 + Vite frontend embedded into the Tauri 2 binary
- `experiments/` — Reproducible weak-PC optimization benchmarks & reports ([`experiments/README.md`](experiments/README.md))
- `docs/` — Architecture, storage audit, platform specs, screenshots, audio samples, and research notes ([`docs/architecture.md`](docs/architecture.md), [`docs/storage.md`](docs/storage.md))
- `src/` — Protected immutable Drama 3 FP8 Comb17 reference implementation (`drama3_optimized_engine.py`, `inference.py`, `dac_codec.py`)

---

## Security & Licenses

- **Code License:** Source code, adapters, desktop UI, and optimization scripts in this repository are licensed under the **[MIT License](LICENSE)**.
- **Privacy & Security:** Loopback-only binding (`127.0.0.1:8765`), arbitrary filesystem path rejection, and consent-gated voice cloning stored locally in SQLite.
- **Upstream Model Weights:** Model weights downloaded at runtime retain their respective third-party licenses (`Fish Audio Community License v1.0` for Drama 3 FP8/Q4, `Apache-2.0` for MOSS-TTS v1.5, and **`Fish Audio Research License` non-commercial use only for S2-Pro**). `.gitignore` excludes downloaded `models/`, `data/`, `server/target/`, `ui/node_modules/`, and bulk `.wav`/`.pt` experiment outputs.
