# DRAMA3 — Implementation Roadmap & Engineering Strategy (Part 7)

**Guiding Constraint:** Every phase from **Phase 1 through Phase 6** runs **exclusively on the already-installed `Drama 3` Production model (`38.65 GiB`) and existing Python environment (`/home/kali/.pyshare/environments/drama3-airllm/`)** with zero model downloads, zero PyTorch reinstallation, zero Production regressions, and strict `<= 3,788.8 MiB` VRAM safety on the RTX 3050 Laptop (`4 GiB`).

---

## Phased Roadmap Summary

| Phase | Milestone | Primary Stack | Extra Disk | VRAM Ceiling |
| :---: | :--- | :--- | :---: | :---: |
| **0** | Architecture Research & Specs *(Done here)* | Docs & Audit | `0` | `0` |
| **1** | Local Python Engine Host (JSONL) + Rust `axum` API | Python + Rust | `< 20 MB` | `3,532 MiB` |
| **2** | Rust + Tauri 2 Desktop Shell & Engine Lifecycle IPC | Rust + Tauri 2 + Svelte/TS | `< 150 MB` | `3,532 MiB` |
| **3** | Voice Library + Reference Cloning + SQLite Store | Rust SQLite + DAC Encoder | `< 500 MB` user assets | `~1.8 GiB` enc / `3.53 GiB` gen |
| **4** | Character Manager + Studio Dialogue Script Editor | Svelte Canvas + Rust API | `< 100 MB` | `3,532 MiB` |
| **5** | Emotion/Bracket Controls + Multi-Turn Continuation | Adapter Prompt Builder | `0` | `3,532 MiB` |
| **6** | Segment Streaming, History, Stitching Export & Projects | SSE + Audio Stitcher (`hound`/`symphonia`) | User Quota (`5 GiB` cap) | `3,532 MiB` |
| **7** | Optional Speech/VC/ASR Adapters (`Kokoro`, `Applio`, `Vibe`/`Whisper`) | Opt-in Model Manager | User-Approved Only | `<= 3.5 GiB` (1 active model) |
| **8** | Optional Music/SFX (`Stable Audio Open Small`) & `Duix-Avatar` External Hook | Opt-in Adapter / External Docker | `>= 100 GB` external/new disk for Duix | Separate Host for Duix |

---

## Detailed Phase Breakdown

### Phase 0 — Architecture Research & Specification *(Completed)*
- **Deliverables:** [DRAMA3_GENERAL_PLATFORM_ARCHITECTURE.md](file:///home/kali/Desktop/Drama3-AirLLM/DRAMA3_GENERAL_PLATFORM_ARCHITECTURE.md), [DRAMA3_PRODUCT_UX_SPECIFICATION.md](file:///home/kali/Desktop/Drama3-AirLLM/DRAMA3_PRODUCT_UX_SPECIFICATION.md), [DRAMA3_REPOSITORY_RESEARCH.md](file:///home/kali/Desktop/Drama3-AirLLM/DRAMA3_REPOSITORY_RESEARCH.md), and this roadmap.
- **Acceptance:** Zero changes to Production [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py), [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py), or existing SHA256SUMS.

### Phase 1 — Local Inference API Around Existing Drama3
- **Deliverables:**
  - `engine_host/` (Python): `AudioModelAdapter` protocol, `Drama3ProductionAdapter` (wrapping `PromotedDrama3Engine` cleanly via wrapper/subclass to add `references[]`, `previous_takes[]`, frame-boundary `cancel_event`, and DAC reference encoding via `src/dac_codec.py`), and JSONL `stdio` worker server (`engine_host/server.py`).
  - `server/` (Rust Cargo workspace: `crates/engine-client`, `crates/api`, `crates/server`): process supervisor, FIFO single-GPU job scheduler, `/proc/pressure/memory` PSI & `pswpout` guard, loopback HTTP server (`127.0.0.1:8765`) implementing `/health`, `/metrics`, `/v1/models`, `/v1/audio/speech`, `/v1/jobs/{id}`, `/v1/jobs/{id}/cancel`, and OpenAPI JSON (`/openapi.json`).
- **Dependencies:** Existing Rust toolchain install (`rustup`/Cargo once approved to start Phase 1), existing `/home/kali/.pyshare/environments/drama3-airllm/` (`torch 2.6.0+cu124`).
- **Acceptance Criteria:**
  - `curl -X POST http://127.0.0.1:8765/v1/audio/speech -d '{"input":"Hello world!","seed":42}'` returns byte-exact WAV `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
  - Sequential `5`-request stress loop runs without CUDA OOM, VRAM leak, thread leak, or swap-out (`VmSwap=0`).
  - Mid-generation `POST /v1/jobs/{id}/cancel` aborts cleanly within `<= 1 s` and releases all pinned buffers/CUDA memory.
- **Hardware/Storage Impact:** `< 50 MB` source/target build artifacts (note Cargo `target/` can use `1–2 GB` during Rust release builds); `0` model downloads.
- **Risks & Mitigations:** Calling `PromotedDrama3Engine.generate()` closes `vram_cache` per call -> isolate engine init per job inside persistent warm Python worker (reusing `torch` + NVMe OS page cache) initially; measure reuse optimization later only if init `~1.1 s` becomes annoying.

### Phase 2 — Rust + Tauri 2 Desktop Shell & Engine Communication
- **Deliverables:**
  - `crates/desktop` (Tauri 2 backend embedding `api` / `engine-client`) + `ui/` (Svelte 5 / TypeScript + RTL/LTR i18n CSS).
  - Application shell with `64 px` navigation rail, Dashboard view (GPU VRAM gauge, Host RAM/Swap availability, Quick TTS generator), Settings screen, and live engine status pill + child process auto-cleanup on exit.
- **Dependencies:** Phase 1 Cargo crates + Linux WebKitGTK runtime libs (`libwebkit2gtk-4.1-dev`, `rustc`, Node/npm already present!).
- **Acceptance Criteria:** Launching desktop app starts local JSONL worker lazily (0 MiB VRAM at idle boot), generates audio from Dashboard Quick TTS with progress bar, plays WAV natively, and kills worker cleanly on window close (`ps` confirms 0 orphan Python processes).
- **Hardware/Storage Impact:** `~300–500 MB` frontend/node_modules + Tauri binary; `0` GPU overhead while idle.
- **Risks & Mitigations:** WebKitGTK audio autoplay quirks on Linux -> test HTML5 WebAudio + native Rust `cpal` fallback for mic & playback cleanly.

### Phase 3 — Voice Library, Cloning & Persistent SQLite Management
- **Deliverables:**
  - `crates/store` (SQLite WAL migrations for `voice_profiles`, `voice_recordings`, `voice_consent_records`, `generation_history`).
  - API endpoints `/v1/voices`, `/v1/voices/{id}`, `/v1/audio/voice-clone`.
  - UI **Voice Library Modal & Manager** (Search, Language, Gender, Style filter chips, Favorites, Recently Used, 3-column Voice Card Grid, Inline Preview).
  - UI **Voice Cloning / Add Voice Wizard** (Mic recording / WAV drop, resampling to `44.1 kHz` mono, transcript input, **mandatory ownership/consent attestation**, 1-time DAC VQ encoding to cached `.codes.pt`).
- **Dependencies:** Phase 2 + `Drama3ProductionAdapter.encode_reference()` using [load_drama3_codec](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py).
- **Acceptance Criteria:** Cloned voice creates cached `.codes.pt` cleanly inside GPU mutex, frees VRAM to `~0 MiB`, and synthesizes speech matching reference timbre without requiring re-encoding on subsequent generations. Refuses voice creation without consent flag (`HTTP 400`).
- **Hardware/Storage Impact:** `~2–10 MB` per stored voice WAV + `.codes.pt`; DAC encoder peak `~1.8 GiB` VRAM while backbone unloaded.
- **Risks & Mitigations:** Encoding reference fails if Drama 3 backbone was not unloaded first -> enforce single-GPU mutex check (`active_stage == Idle`).

### Phase 4 — Character Manager & Studio Dialogue Script Editor
- **Deliverables:**
  - SQLite schemas & APIs for `character_profiles`, `studio_projects`, `script_segments`, `generated_takes`.
  - UI **Character Manager** (distinct character profiles linked cleanly to Voice Profiles + default delivery cues).
  - UI **3-Pane Studio Editor** (Left Inspector, Center Chapter/Segment Script Canvas with drag-reorder, take versioning `Take 1 / Take 2`, single-segment Regenerate, dirty-state tracking, batch `Generate All Dirty`).
- **Dependencies:** Phase 3.
- **Acceptance Criteria:** User builds a 3-line dialogue between Character A and Character B using different cloned/default voices, renders sequentially without crashing, edits Line 2 text, regenerates *only* Line 2, and preserves Lines 1 & 3 untouched.
- **Hardware/Storage Impact:** Negligible SQLite footprint (`< 50 MB`).
- **Risks & Mitigations:** Batch queueing a 20-segment script takes `~10–12 minutes` on 4GB RTX 3050 -> show honest ETA per segment (~`31–35 s`), run cancelable background FIFO queue, save each completed segment immediately to disk so progress survives app restart.

### Phase 5 — Emotion/Delivery Controls & Multi-Speaker Consistency Workflow
- **Deliverables:**
  - SQLite `emotion_presets` seeded with Fish-style cues (`[whisper]`, `[sad]`, `[angry]`, `[laughing]`, `[excited]`, `[emphasis]`, `[sighs]`, `[nervous]`, `[shouting]`).
  - Inline tag picker + `<tag>...</tag>` selection wrapper + custom plain-language instruction box in Studio Inspector.
  - Optional **`previous_takes` continuation context** on `Regenerate` / consecutive segment generation (`prompt_builder` enforces `<= 8,192` total prompt rows and `<|speaker:0..15|>` structural token sanitization).
- **Dependencies:** Phase 4.
- **Acceptance Criteria:** Multi-character lines preserve `<|speaker:N|>` & `[Reference N]` consistency; long dialogue auto-splits cleanly within safe context bounds (`max_prompt_rows`) without silent truncation.
- **Hardware/Storage Impact:** Larger prompts increase Prefill slightly; capped at `max_prompt_rows = 2048` on 4GB VRAM (`S4_A` + KV cache headroom protection).

### Phase 6 — Segment Progress Streaming, History, Stitching Export & Project Lifecycle
- **Deliverables:**
  - Real-time SSE endpoint `/v1/audio/speech/stream` + Studio bottom **Segment Timeline & Transport** (play/pause, speed, configurable inter-segment pause gaps, auto-play ready segments during batch generation).
  - Gapless stitched project export (`WAV 44.1 kHz` in pure Rust `hound`, optional FLAC/MP3 if `ffmpeg` installed) + Generation History search & Storage Quota GC (`5 GiB` configurable limit).
  - Full project JSON+WAV backup export/import bundle.
- **Dependencies:** Phase 5.
- **Acceptance Criteria:** Complete multi-character dialogue exports cleanly to a single normalized 44.1 kHz WAV with deterministic pause gaps; disk GC safely trims old orphaned preview WAVs while never deleting active Studio takes or Voice references.

### Phase 7 — Optional Local Speech, Voice Conversion & ASR Adapters (Opt-In Only)
- **Deliverables:** **Model Manager UI** with disk-free & license verification gates before downloading any optional model:
  - **`Kokoro-82M` (`Apache-2.0`) Adapter:** Ultra-fast `< 1 s` CPU/2GB VRAM draft voice previews.
  - **`Vibe / whisper.cpp` (`MIT`) Adapter:** Pure-CPU `/v1/audio/transcriptions` + auto-transcript extraction in the Voice Cloning wizard.
  - **`Chatterbox Turbo` (`MIT`) / `Applio RVC` (`MIT`) Adapters:** Opt-in emotion-scalar TTS & speech-to-speech timbre conversion (`<= 3.5 GiB` VRAM, mutually exclusive with Drama 3).
- **Dependencies:** Phase 6 + explicit user approval per model download.
- **Acceptance Criteria:** Switching `Drama 3 <-> Kokoro` triggers clean `unload()` of active model (`cuda.empty_cache()`) before loading the next; `0` automatic downloads on boot.

### Phase 8 — Optional Music/SFX (`Stable Audio Open Small`) & `Duix-Avatar` Connector
- **Deliverables:**
  - Secondary timeline ambient/SFX track in Studio UI (`Multi-track v2` upgrade!).
  - **`Stable Audio Open Small` Adapter** (`1.7–2.4 GiB` VRAM / CPU) for local Foley/ambient soundbeds.
  - **External `Duix-Avatar` HTTP Connector** (`http://<host>:8383/easy/submit` & `/easy/query`) driving remote/external-host talking-head rendering from Studio exported dialogue WAVs (explicitly warns against running Duix Docker locally inside 4GB VRAM / 57 GiB disk!).

---

## Final Engineering Recommendation

### 1. Exact First Implementation Task (`Phase 1A`)
Build a **minimal, non-invasive Python Engine Host + Rust `axum` Local HTTP Daemon (`127.0.0.1:8765`)** around `PromotedDrama3Engine`:
1. Add a standalone Python wrapper (`engine_host/drama3_adapter.py` + `engine_host/server.py`, zero changes to `src/drama3_optimized_engine.py`, `src/inference.py`, or `src/dac_codec.py`) exposing `initialize`, `generate`, `encode_reference`, and cooperative frame-level `cancel()` over stdin/stdout JSON Lines using `/home/kali/.pyshare/environments/drama3-airllm/bin/python`.
2. Build the Rust core workspace (`crates/engine-client`, `crates/api`, `crates/server`) implementing `/health`, `/v1/models`, `/v1/voices`, `/v1/audio/speech`, `/v1/jobs/{id}/cancel`, and single-GPU FIFO serialization + Linux PSI guard.

### 2. Why Build This First
- **Immediate Value Without UI Overhead:** Validating reference encoding (`encode_reference`), cooperative cancellation, sequential request safety, and PSI swap containment via curl/OpenAI SDK proves our `4 GiB` VRAM / `16 GiB` RAM lifecycle rock-solid *before* writing any Tauri/Svelte screens.
- **Architectural Reuse:** Everything built in `Phase 1A` (`crates/engine-client`, `crates/api`, SQLite DB) embeds directly inside Tauri 2 in Phase 2 (`crates/desktop`) with zero throwaway code.

### 3. What to Deliberately Postpone
- **Zero Model Downloads & Zero PyTorch/Conda Churn (until Phase 7):** With `57 GiB` disk free and `4 GiB` VRAM, Drama 3 (`38.65 GiB`, `3.53 GiB` VRAM) already covers TTS, cloning, `[bracket]` emotions, and `<|speaker:0..15|>` dialogue.
- **Full Multi-Track Audio Mixing / DAW (postpone to Phase 8):** Build a stitched single-track Segment Timeline first; mixing buses make no sense until SFX/Music adapters exist.
- **Sub-Second Chunked Token-by-Token DAC Streaming (postpone past Phase 6):** Physically constrained by `3.53 GiB` Drama 3 residency vs `1.43 GiB` DAC decoder on a `4 GiB` card; use **frame progress telemetry + auto-playing completed dialogue segments** instead.
- **Local `Duix-Avatar` Docker Stack (postpone to Phase 8 / External Host):** `~70–130 GB` disk and `32 GB` RAM / RTX 4070 expectations exceed this laptop's hardware budget.
