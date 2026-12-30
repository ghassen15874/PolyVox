# DRAMA3 — Reference Repository Research & Ecosystem Analysis (Part 3)

**Scope:** Strictly read-only inspection of upstream documentation, source layouts, licenses, and hardware footprints. **Zero repositories cloned into runtime, zero models downloaded, zero dependencies installed.**

---

## 1. Repository A: Mimvox (`tarpetos/mimvox`)

- **URL:** `https://github.com/tarpetos/mimvox` (branch `master`)
- **License:** `PolyForm-Noncommercial-1.0.0` (Cargo crates; underlying bundled ML weights such as OmniVoice & NLLB-200 carry `CC BY-NC 4.0`).

### 1.1 Architectural Findings (Verified via `Cargo.toml` & `contract/engine-protocol.md`)

1. **Cargo Workspace Separation (`6` Crates):**
   - `crates/desktop`: Native GUI container handling `cpal`/`hound` mic recording & audio playback, OS dialogs (`rfd`), onboarding, and bundled `api` startup. **Important nuance:** Unlike older summaries claiming Tauri, Mimvox currently uses **`rune` (an unreleased git revision patched locally via `crates/desktop/vendor/rune-patched`)**.
   - `crates/engine-client`: Spawns `<python> -m mimvox_engine serve` cleanly as a managed child process, sets OS parent-death signals/Job Objects, and exchanges **UTF-8 `\n`-delimited JSON Lines** over `stdin`/`stdout` while keeping `stderr` strictly for logs.
   - `crates/api` (`axum 0.8.9`, `tokio`, `tokio-util`): Local HTTP + SSE + OpenAI-compatible speech server (`127.0.0.1:8765`), upload size guards (`16 MiB` RPC / `64 MiB`–`2 GiB`), and strict **loopback security guard (`check_bind`: refuses non-loopback `0.0.0.0` binds unless a Bearer token is set, verified via `subtle` constant-time equality)**.
   - `crates/server` & `crates/mcp`: Headless CLI daemon + MCP tool/resource server reusing `mimvox-api` and `mimvox-engine-client`.
2. **Linux Memory & Swap Containment (`systemd-run` + PSI):**
   - Polls `/proc/pressure/memory`; when memory pressure stall `some` crosses `30%` while workers grow, stops the offending worker and surfaces clean `no_memory` errors rather than letting swap thrashing lock the desktop. Runs engine scopes under `systemd-run --user --scope` (`OOMPolicy=continue`, swap isolation).
3. **File-Path Audio Exchange (Zero Pipe Bloat):**
   - Large audio payloads (`WAV` 16-bit PCM) are never base64-encoded inside JSONL IPC; both Rust and Python exchange **absolute local filesystem paths** inside `data_dir`.
4. **Hardware Incompatibility for Our Machine:**
   - Mimvox recommends `8–12 GB+` VRAM and `~30 GB` free disk for its model suite (`OmniVoice = 4.5–5.7 GB` VRAM, `VoxCPM2 = 6.1 GB`, `Gemma 4 12B = 7.3 GB`; on `4 GB` laptops it restricts down to `Chatterbox` / `HolosTTS`). Its bundled non-commercial license and heavy models are **not suitable** to import wholesale.

### 1.2 Adopt vs. Reject Summary for Drama 3

- **ADOPT Patterns:** Rust `engine-client` + Python child process via JSONL; `stderr`-only logs; file-path audio handoff; `axum` `127.0.0.1:8765` + mandatory Bearer check on non-loopback (`check_bind`); Linux `/proc/pressure/memory` PSI watcher; single-GPU serialized owner queue; explicit `owner` consent gates for cloning.
- **REJECT / DO NOT ADAPT:** `PolyForm-Noncommercial-1.0.0` code copying; patched pre-release `rune` GUI toolkit (choose **Tauri 2** instead); Mimvox's multi-model `30 GB` download bundle & mandatory audio watermarking dependency chain.

---

## 2. Repository B: Duix-Avatar (`duixcom/Duix-Avatar`)

- **URL:** `https://github.com/duixcom/Duix-Avatar` (branch `main`)
- **License:** `DUIX.COM Community License` (free personal & commercial use below `100,000` users or `$10M USD` annual revenue; commercial contract required above).

### 2.1 Service & API Architecture Findings (`README.md`)

1. **Multi-Container Docker Microservices (`docker-compose` + NVIDIA Container Toolkit):**
   - `guiji2025/fun-asr`: Speech recognition & transcript alignment.
   - `guiji2025/fish-speech-ziming` (`http://127.0.0.1:18180/v1/invoke`): Voice cloning + TTS backend taking JSON `{speaker, text, format, reference_audio, reference_text, ...}`.
   - `guiji2025/duix.avatar` (`http://127.0.0.1:8383/easy/submit` & `GET /easy/query?code=...`): Async task submission coupling WAV (`audio_url`) + source video (`video_url`) -> lip-synced MP4 synthesis.
   - Desktop Client: Node.js 18 Electron/web client orchestrating `model.js`, `video.js`, and `voice.js` over shared host bind mounts (`duix_avatar_data`).
2. **Hardware Requirements vs. Our Machine:**
   - Pulls **`~70 GB`** of Docker images (`>100 GB` system disk + `>30 GB` data disk recommended), targets **Ubuntu 22.04**, **`32 GB+ RAM`**, and **RTX 4070+ class GPU** — **completely incompatible with our current `57 GiB` free disk, `16 GiB` RAM, and `4 GiB` RTX 3050 Laptop.**
3. **Integration Role (Strictly Future Phase 8 Optional Plugin):**
   - Our architecture can decouple audio synthesis (`Drama 3` -> WAV) cleanly so that if the user later attaches an external GPU box or upgrades storage, a thin `AvatarServiceClient` HTTP adapter (`POST :8383/easy/submit` + polling `/easy/query`) can send Drama 3's exported dialogue WAVs to an external/opt-in Duix-Avatar Docker host — **never bundled in Phase 1–6**.

---

## 3. Comparison Matrix: Reference Repositories vs. Proposed Drama3 Platform

| Dimension | `tarpetos/mimvox` | `duixcom/Duix-Avatar` | Proposed Drama 3 Studio Platform |
| :--- | :--- | :--- | :--- |
| **Core Focus** | Local voice clone, TTS, dubbing | Offline digital-human lip-sync video | Multi-character Drama 3 TTS, Studio dialogue & extensible audio API |
| **Desktop Stack** | Rust (`rune-patched` UI) + `axum` | Node 18 Electron client | **Rust (`Tauri 2`) + Svelte/TS + `axum`** |
| **Inference Architecture** | Rust spawns Python child (`stdin/stdout` JSONL + worker procs) | 3 heavy Docker CUDA containers | Rust spawns single-GPU Python worker (`JSONL`), reusing `/home/kali/.pyshare/environments/drama3-airllm/` |
| **Disk / VRAM Footprint** | `~30 GB` models; `8–12 GB+` VRAM rec | `~70–130 GB` Docker; `32 GB` RAM / RTX 4070 | **`0` extra weights** (`38.65 GB` Drama 3 already on disk); **`3.53 GB` fits RTX 3050 4GB** |
| **License Compatibility** | `PolyForm-Noncommercial` + NC weights | `DUIX.COM Community` (<100k users/$10M) | Original MIT/Apache platform shell; Drama 3 weights under Fish Audio Community License |

---

## 4. Survey of 5 Open-Source Audio Projects (Low-VRAM / Future Adapters Only)

**Zero downloads recommended in Phase 1–6.** All 5 below are cataloged strictly for opt-in Phase 7–8 `Model Manager` expansion:

### 1. Kokoro-82M (`hexgrad/kokoro` + `remsky/Kokoro-FastAPI`)
- **URL:** `https://github.com/hexgrad/kokoro` (API wrapper: `https://github.com/remsky/Kokoro-FastAPI`)
- **License:** **Apache-2.0** (code + weights; `espeak-ng` runtime dep is GPLv3).
- **Capabilities:** Ultra-fast, high-naturalness multi-voice TTS (`82M` params), instant sub-second streaming, non-cloning preset voices.
- **Model Size & VRAM:** `< 1 GB` weights; **`2–3 GB` peak VRAM** (GPU).
- **CPU Fallback:** **Excellent** — runs faster-than-real-time even on 4 CPU cores.
- **API / Integration:** Drop-in OpenAI `/v1/audio/speech` + SSE streaming via FastAPI or direct Python adapter.
- **Hardware Suitability (`4 GB` RTX 3050 / `16 GB` RAM):** **HIGHLY SUITABLE (Phase 7)** — best candidate for instant Studio UI voiceover/draft previews when users don't need Drama 3's slow `31 s` dramatic synthesis.

### 2. Chatterbox (`resemble-ai/chatterbox`)
- **URL:** `https://github.com/resemble-ai/chatterbox`
- **License:** **MIT License**.
- **Capabilities:** Zero-shot voice cloning, multilingual (`500M` / `350M` Turbo), emotion exaggeration control (`exaggeration` scalar), Perth watermarked outputs.
- **Model Size & VRAM:** `~1–2 GB` checkpoints; `~3.2–6 GB` VRAM (`350M` Turbo reported `~3.2 GB` peak in Mimvox table; `500M` can run around `~1.5–2 GB` with CPU offloading or `6–10 GB` unoffloaded).
- **CPU Fallback:** Supported (slow vs CUDA).
- **API / Integration:** Direct Python `generate(text, audio_prompt_path, exaggeration=...)` cleanly wraps into `AudioModelAdapter`.
- **Hardware Suitability:** **BORDERLINE / SUITABLE WITH OFFLOADING (Phase 7)** — Turbo `350M` (`3.2 GB`) fits 4 GB VRAM when Drama 3 is unloaded (`unload()`).

### 3. Applio / RVC (`IAHispano/Applio`)
- **URL:** `https://github.com/IAHispano/Applio`
- **License:** **MIT License** (with project responsible-use policy).
- **Capabilities:** Retrieval-based Voice Conversion (speech-to-speech timbre swap), pitch shifting (`rmvpe`), real-time voice transformation & custom voice fine-tuning.
- **Model Size & VRAM:** Base feature extractors (`~1–2 GB`) + user `.pth` voice checkpoints (`50–200 MB` each). **Inference fits in `3–4 GB` VRAM** (`1.9 GB` RVC peak measured in Mimvox; training prefers `8 GB+`).
- **CPU Fallback:** Supported for inference (slower than CUDA).
- **API / Integration:** Modular Python inference core + CLI/FastAPI hooks -> clean Phase 7 Voice-Conversion adapter (`convert_voice(src_wav, target_rvc_pth)`).
- **Hardware Suitability:** **SUITABLE FOR INFERENCE ONLY (Phase 7)** — fits RTX 3050 4GB comfortably; fine-tuning should be disabled/warned on 4GB VRAM.

### 4. Stable Audio Open Small (`Stability-AI/stable-audio-tools`)
- **URL:** `https://github.com/Stability-AI/stable-audio-tools` (weights: `stabilityai/stable-audio-open-small`)
- **License:** **Stability AI Community License** (free for personal/research & commercial under revenue/scale threshold).
- **Capabilities:** Text-to-audio sound effects (SFX), Foley, ambient soundscapes, and short instrumental music loops (`44.1 kHz` stereo/mono).
- **Model Size & VRAM:** Small variant `~341M–433M` params (`< 2 GB` weights); **`~1.7–2.4 GB` VRAM** (`stable-audio-open-1.0` 1.2B needs `12–24 GB` VRAM and does *not* fit).
- **CPU Fallback:** **Native CPU inference supported** on Small variant (Arm/x86 optimizations documented); `1.0` full model is too slow on CPU.
- **API / Integration:** Python `stable_audio_tools.inference.generation.generate_diffusion_cond` wraps easily as `sfx.generate` adapter.
- **Hardware Suitability:** **SMALL VARIANT SUITABLE (Phase 8)** — provides local Foley/ambient soundbeds for Drama 3 Studio scenes inside `4 GB` VRAM!

### 5. Vibe (`thewh1teagle/vibe`)
- **URL:** `https://github.com/thewh1teagle/vibe`
- **License:** **MIT License**.
- **Capabilities:** Offline privacy-first ASR transcription & SRT/timestamp export (powered by `whisper.cpp` / Vulkan / CUDA / OpenBLAS).
- **Model Size & VRAM:** Modular GGML/Whisper weights (`~75 MB` tiny, `~466 MB` small, `~1.5 GB` medium, `~3.1 GB` large-v3). Tiny/Base/Small run in **`< 2 GB` VRAM**.
- **CPU Fallback:** **Excellent native CPU (`OpenBLAS` / AVX) and Vulkan support** — zero GPU required!
- **API / Integration:** Architectural reference for **Tauri + Rust local AI packaging**, and GGML `whisper.cpp` CPU inference powers `/v1/audio/transcriptions` + auto-transcribing uploaded voice cloning clips in Phase 7 without ever touching `4 GB` CUDA VRAM!
- **Hardware Suitability:** **HIGHLY SUITABLE (Phase 7)** — CPU Whisper `tiny`/`base`/`small` auto-generates `ref_text` when users drop voice recordings into the Cloning wizard!
