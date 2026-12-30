# DRAMA3 — Local AI Voice Studio & General Inference Platform Architecture

**Document Status:** Architecture & Planning Specification (Read-Only Assessment — Zero Code/Environment Changes)  
**Target Hardware:** NVIDIA RTX 3050 Laptop GPU (`4,096 MiB` VRAM total / `3,897.50 MiB` CUDA / `3,788.80 MiB` hard safety guard), Intel Core i5-11320H (`4c/8t`), `16 GiB` DDR4 RAM (`15,778.85 MiB`), `57 GiB` free disk (`/dev/nvme0n1p2`, `PCIe Gen3 x2`), Kali Linux, CUDA `12.4`, PyTorch `2.6.0+cu124`  
**Shared Python Environment:** `/home/kali/.pyshare/environments/drama3-airllm/`  
**Protected Production Engine:** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`PromotedDrama3Engine`, `SHA256: 50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`)

---

## 1. Current Production Engine Audit (Part 1)

Inspected directly against [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py), [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py), [models/drama-3/config.json](file:///home/kali/Desktop/Drama3-AirLLM/models/drama-3/config.json), and [prompt.py](file:///home/kali/Desktop/Drama3-AirLLM/repos/sglang-omni/sglang_omni/models/fishaudio_drama3/prompt.py).

### 1.1 Existing Capabilities vs. Gaps

| Surface / Capability | Current Production (`PromotedDrama3Engine`) | Baseline / Model Support (`Drama3Engine` / `fish_omni`) | Platform Gap / Required Work |
| :--- | :--- | :--- | :--- |
| **Public Interface** | `__init__(model_dir, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False, audit_invariants=False)`<br>`generate(text, out_wav, max_new_frames=200, temperature=0.85, top_k=0, top_p=0.9, seed=42)` | `Drama3Engine.generate(...)` adds `ref_audio: Path \| None`, `ref_text: str \| None`, `monitor` | Add `references`, `previous_takes`, progress callback, and `cancel_event` in an orchestrator adapter/wrapper without breaking Production parity |
| **Voice Cloning (`encode_reference_audio`)** | **Not exposed** (`build_prompt_rows(self, text)` forwards `text` only; DAC loader is encoder-pruned `load_drama3_codec_exp9`) | **Supported** in [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L364-L421) via full `load_drama3_codec()` (`codec.encode()`) producing `[10, frames]` VQ codes + `[Reference 1]\nText: ...\nSpeech: <codes>` | **Must wire & cache `[10, frames]` VQ codes!** Encoding runs once when a voice is imported/updated, saving `.pt` codes on disk so synthesis skips reloading the DAC encoder every request |
| **Multi-Speaker Prompting** | Inherits `Drama3Engine.build_prompt_rows`, auto-prefixing `<\|speaker:0\|>` when absent | `models/drama-3/tokenizer.json` + [prompt.py](file:///home/kali/Desktop/Drama3-AirLLM/repos/sglang-omni/sglang_omni/models/fishaudio_drama3/prompt.py#L29-L162) support **`<\|speaker:0\|>`..`<\|speaker:15\|>`**, multiple `[Reference N]` blocks, & structural token sanitization (`validate_caller_text`) | Add multi-reference prompt assembly (`references: list[ReferencePart]`) + `<\|speaker:N\|>` validation & script segmentation |
| **Emotion & Bracket Control** | Raw plain-language `[bracket]` cues inside `text` pass straight through BPE tokenization | `speech_template_version = "reference-bracket-v1"`; upstream supports natural inline cues (`[whisper]`, `[sighs]`, `[barely holding it together]`) & `<tag>...</tag>` | Supported naturally in prompts; long-form `previous_takes` continuation requires passing prior turn text cleanly |
| **Streaming Audio Output** | **Not supported** (`generate()` collects all frames first, closes backbone cache, then loads `codec.pth` and vocodes once at end) | Upstream SGLang-Omni streams chunks on >=24 GiB server GPUs | Real-time *sub-second* token-by-token audio streaming is **unrealistic on 4 GiB VRAM** (~`0.55–0.60 s/frame` AR + DAC cannot stay resident alongside `3,532 MiB` backbone!). Implement **segment-level streaming** + progress SSE events first; optional chunked overlap decode post-Phase 5 |
| **Cancellation** | **Not supported** (`for fidx in range(max_new_frames)` checks EOS only) | Process kill terminates | Add frame-boundary cooperative `cancel_flag.is_set()` returning clean resource release (`close()`) + SIGTERM/SIGKILL watchdog in orchestrator |
| **Sequential Multi-Request Safety** | **NOT multi-request safe on one Python instance!** Look at [drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L1090-L1093): `generate()` executes `del state, self.lm_head_cand, self.codebook_embeddings_gpu, self.codebook_embeddings_cpu` and calls `self.close()` (destroying `executor`, `vram_cache`, `reader`, `_dense_stage_bufs`) | Identical single-use pattern in `Drama3Engine` | Must instantiate a fresh engine object per request (or create a clean `reset_session` lifecycle that retains `lm_head_cand`, `executor`, `reader`, and `vram_cache` in host/VRAM while unloading only around `load_drama3_codec_exp9`!). Fresh engine spawn inside a warm Python worker (`import torch` already loaded) keeps Linux page cache warm & avoids Python startup (~`1.0–1.2 s` init) |
| **Audio Format & Telemetry** | Writes `44.1 kHz` mono PCM float32 WAV (~`21.53 Hz` frame rate, e.g., `29` frames = `1.347 s` = `59,392` samples); returns timings + `peak_ar_alloc/reserved_mib` | Identical codec (`Modded-DAC`, `44100 Hz`) | Orchestrator transcodes on demand to MP3/Opus/FLAC/PCM16 if API callers request formats other than `wav` |

### 1.2 Memory Envelope Constraint (`4 GiB` VRAM & `16 GiB` RAM)

- **Backbone Prefill + AR Phase:** Consumes **`3,493.24 MiB` allocated / `3,532.00 MiB` reserved** (`256.8 MiB` below the `3,788.8 MiB` guard), including `2,729.87 MiB` dense backbone (`vram_dense`), `480.12 MiB` `Comb17` cache (`160` slots), `176.0 MiB` embeddings, and `~24 MiB` expert staging slots.
- **DAC Decode Phase (Mutually Exclusive with Backbone):** Runs *only after* backbone VRAM (`vram_dense`, `vram_cache`, `state`) is freed, peaking at **`~1,431.7 MiB` allocated (`Exp 9`)** for `codec.pth` decoder + quantizer.
- **DAC Encode Phase (Voice Reference Registration):** Full encoder (`codec.encode()`) fits easily alone on empty `4 GiB` GPU (`~1,767 MiB`), **never concurrently** with Drama 3 AR generation.
- **Hard Architectural Consequence:** Exactly **one** heavy GPU stage may hold VRAM at any instant. Simultaneous serving of Drama 3 + Whisper + MusicGen + Duix Avatar inside `4 GiB` VRAM is physically impossible.

---

## 2. Target System Architecture (Part 4)

### 2.1 High-Level Component Diagram

```mermaid
flowchart LR
    subgraph Desktop["Desktop App (Rust + Tauri 2 + Svelte/TS)"]
        UI["Studio UI: Library, Script Editor, Characters, Timeline"]
        AudioPlay["Native / WebAudio Player & Mic Recorder"]
    end

    subgraph Orchestrator["Local Core Daemon / Rust Backend (tokio + axum + sqlx)"]
        API["HTTP + OpenAI-Compatible API (127.0.0.1:8765)"]
        Queue["Single-GPU FIFO Job Queue & Scheduler"]
        VRAMMgr["VRAM State Machine & Model Adapter Registry"]
        Store["SQLite DB (WAL) + Media/Reference Asset Store"]
        MemWatch["Linux PSI (/proc/pressure/memory) + Swap Guard"]
    end

    subgraph PythonRuntime["Managed Python Worker Pool (/home/kali/.pyshare/environments/drama3-airllm)"]
        Supervisor["Worker Host Process (JSONL stdin/stdout; stderr logs)"]
        Drama3["Adapter #1: Drama3ProductionAdapter (Comb17 + B2 + B3)"]
        FutureAdapters["Future Optional Adapters (Phase 7/8): Kokoro / Chatterbox / Applio / StableAudio / Whisper / Duix"]
    end

    UI <-->|"Tauri IPC / HTTP SSE"| API
    AudioPlay <-->|"Local File / WAV"| Store
    API --> Queue
    API <--> Store
    Queue --> VRAMMgr
    MemWatch -.->|"Evict / Pause / SIGTERM on >30% PSI"| Supervisor
    VRAMMgr <-->|"JSON Lines (paths, progress, cancel)"| Supervisor
    Supervisor --> Drama3
    Supervisor -.->|"One model loaded at a time"| FutureAdapters
```

### 2.2 Desktop & Orchestrator Technology Choice

1. **Desktop UI Framework: Rust + Tauri 2 (Svelte 5 / TypeScript frontend)**
   - **Why not Mimvox's patched `rune` UI?** Directly inspecting `tarpetos/mimvox`'s `Cargo.toml` revealed it pins an unreleased git revision of `rune` with a local vendor patch (`crates/desktop/vendor/rune-patched`). Tauri 2 avoids maintaining custom UI toolkit forks, uses mature Linux WebKitGTK rendering, natively handles RTL/LTR bilingual (Arabic/English) scripts, waveform canvas scrubbing, drag-and-drop script segment reordering, and keeps the Rust core (`engine-client`, `api`, `sqlite`) cleanly decoupled from UI presentation.
2. **API & Orchestration Layer: Pure Rust (`axum 0.8` + `tokio` + `sqlx/rusqlite`) vs. Go**
   - **Decision: Use Rust (no Go).**
   - *Maintainability:* Keeping desktop shell, process supervisor (`engine-client`), SQLite store, and `axum` HTTP server in one Cargo workspace eliminates duplicate structs/FFI/toolchains (`rustc` + `cargo` only, zero Go toolchain needed).
   - *Concurrency & Cancellation:* `tokio::sync::Mutex`/`mpsc` + `tokio_util::sync::CancellationToken` provide deterministic single-GPU queue serialization, clean `Drop`-based child-process reaping (`PR_SET_PDEATHSIG` / Unix process groups), and lock-free `broadcast` SSE streaming (`mimvox-api` pattern).
   - *Python Integration:* Zero CGo or PyO3 ABI fragility — Rust manages the existing `/home/kali/.pyshare/environments/drama3-airllm/bin/python` worker over **stdin/stdout JSON Lines** (identical to Mimvox's battle-tested `contract/engine-protocol.md` separation).

---

## 3. Inference Orchestrator, Lifecycle & Model Adapter Contract

### 3.1 Worker & VRAM Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> IdleUnloaded : "App Boot (0 MiB GPU)"
    IdleUnloaded --> LoadingEncoder : "POST /v1/voices (encode reference)"
    LoadingEncoder --> IdleUnloaded : "Encode [10, T] codes -> free CUDA"
    IdleUnloaded --> Drama3Warm : "First /v1/audio/speech or generate"
    Drama3Warm --> BusyBackbone : "Acquire GPU Mutex (<= 3,532 MiB)"
    BusyBackbone --> BusyDAC : "Release backbone VRAM -> load codec.pth (~1,432 MiB)"
    BusyDAC --> Drama3Warm : "WAV written -> free codec"
    BusyBackbone --> Cancelled : "Cancel token / timeout / PSI abort"
    Cancelled --> IdleUnloaded : "Cleanup pinned/cache/CUDA -> Ready"
    Drama3Warm --> IdleUnloaded : "Idle TTL (e.g. 300s) or Different Model Requested"
```

### 3.2 Python Adapter Interface Contract (`engine_host/adapter.py`)

Every backend registers under a capability manifest without modifying `src/drama3_optimized_engine.py`:

```python
class AudioModelAdapter(Protocol):
    # Mandatory lifecycle & health
    def initialize(self, model_dir: Path, config: dict) -> None: ...      # Bind paths/config; NO heavy GPU alloc
    def load(self) -> None: ...                                           # Optional warm stage prep within VRAM cap
    def unload(self) -> None: ...                                         # Free CUDA, pinned RAM, open fds; empty_cache()
    def health(self) -> dict: ...                                         # {"status": "ready"|"busy"|"error", "vram_mib": ...}
    def get_capabilities(self) -> AdapterCapabilities: ...                # tts, cloning, multi_speaker, sfx, asr, stream_granularity
    def get_memory_requirements(self) -> MemorySpec: ...                  # {"min_vram_mib": ..., "peak_vram_mib": ..., "ram_mib": ..., "disk_gib": ...}
    def cancel(self, job_id: str) -> None: ...                            # Cooperative abort event for active job
    def generate(self, req: GenerateRequest, on_progress: Callable) -> GenerateResult: ...

    # Optional capabilities (gated cleanly via get_capabilities())
    def generate_stream(self, req: GenerateRequest) -> Iterator[AudioChunk]: ...  # Optional (Segment-level on Drama3; chunk-level if model fits)
    def encode_reference(self, audio_path: Path, ref_text: str) -> Path: ...      # Required only if capabilities.voice_cloning == True
```

- **Drama3 Adapter (`Drama3ProductionAdapter`):** Uses [PromotedDrama3Engine](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) for synthesis, delegates `encode_reference()` cleanly via [load_drama3_codec](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) (mirroring [Drama3Engine.encode_reference_audio](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L364-L381)) when registering a voice profile once on GPU (saving quantized codes `.codes.pt` in SQLite-indexed storage), and passes multi-speaker/bracketed prompts using the `reference-bracket-v1` template! **Important invariant:** Because `PromotedDrama3Engine.generate()` frees `lm_head_cand`/`vram_cache` before DAC runs, the adapter runs each generation with a fresh `PromotedDrama3Engine` inside a warm persistent Python worker (preserving `torch`/CUDA init + Linux NVMe page cache, while enforcing sequential GPU mutex!). Future enhancement (Phase 1B): allow cooperative `cancel_event` check per AR frame in a lightweight adapter subclass.

### 3.3 Rust ↔ Python JSON Lines Protocol

Strictly mirrors `tarpetos/mimvox`'s decoupling: **JSON Lines (`\n`-terminated UTF-8)** over pipe; **stdout = protocol only**, **stderr = logs**, **audio = absolute file paths** (`WAV 44.1 kHz` or PCM file handles — zero base64 bloat on IPC!).

- Request: `{"id": "req-01", "op": "tts.generate", "params": {"job_id": "job-42", "text": "...", "references": [...], "out_wav": "/.../take.wav", "seed": 42, "max_new_frames": 200}}`
- Progress Event: `{"event": "job.progress", "job": "job-42", "data": {"stage": "ar_decode", "frame": 12, "max_frames": 200, "elapsed_s": 8.4}}`
- Completion: `{"id": "req-01", "ok": true, "data": {"wav_path": "...", "duration_s": 1.347, "frames": 29, "natural_eos": true, "peak_vram_mib": 3532.0}}`
- Structured Errors: `no_memory` (VRAM/RAM PSI trigger), `busy`, `not_ready`, `cancelled`, `validation_error`, `internal` (human-readable `message` + technical `detail` log field).

---

## 4. Proposed Local HTTP API & OpenAPI Contract

Default bind: **`127.0.0.1:8765`** (loopback only, browser CORS denied unless explicit origin allowlist). Non-loopback LAN bind (`0.0.0.0` opt-in) **refuses to start without a generated Bearer token** (`check_bind` enforcement from Mimvox + constant-time `subtle` compare + upload size cap `64 MiB` for audio uploads).

### 4.1 Endpoint Catalog (OpenAPI 3.1 auto-generated via `utoipa` in `axum`)

| Endpoint | Method | Purpose & Notes |
| :--- | :---: | :--- |
| `/health` | `GET` | Host readiness (`vram_free_mib`, `mem_available_mib`, `psi_mem_some_avg10`, `active_model`, `queue_depth`, `pswpout_ok`) |
| `/metrics` | `GET` | Prometheus/JSON metrics (inference latencies, cache hit rate, job counts, OOM/PSI aborts) |
| `/v1/models` | `GET` | Installed models (`drama-3` installed active; optional un-downloaded catalog flagged `installed: false`) |
| `/v1/voices` | `GET`, `POST` | List/filter voices (`lang`, `gender`, `tag`, `favorite`, `origin`); `POST` registers metadata + uploads WAV for reference encoding |
| `/v1/voices/{id}` | `GET`, `PATCH`, `DELETE` | Fetch details/preview path, edit tags/favorites, delete voice & clean stored `.wav`/`.codes.pt` |
| `/v1/audio/voice-clone` | `POST` | Multipart upload (`audio_file`, `ref_text`, `voice_name`, `consent_attested=true`) -> encodes `[10, T]` DAC codes -> creates Voice |
| `/v1/audio/speech` | `POST` | **OpenAI-compatible + Drama 3 extensions**: `model="drama-3"`, `input`, `voice` (ID or speaker map), `response_format` (`wav`\|`pcm`\|`mp3`\|`flac`), `speed`, `temperature`, `top_p`, `max_new_frames`, `references`, `previous_takes`, `async` flag |
| `/v1/audio/speech/stream` | `POST` | Chunked / SSE progress + audio stream: emits `event: progress` per AR frame/segment & streams completed audio chunks (segment-streamed first for Drama 3) |
| `/v1/audio/transcriptions` | `POST` | Reserved Phase 7 (`501 Not Implemented` with clear capability message until user opts into installing local Whisper adapter) |
| `/v1/characters` & `/v1/characters/{id}` | `GET`, `POST`, `PATCH`, `DELETE` | Persistent Character definitions mapped cleanly to a Voice Profile + default delivery instructions |
| `/v1/projects`, `/v1/projects/{id}` | `GET`, `POST`, `PATCH`, `DELETE` | Create/load/export Studio dialogue projects and ordered script segments |
| `/v1/projects/{id}/generate` | `POST` | Queue sequential batch synthesis of dirty/selected script segments; returns `batch_job_id` + SSE stream URL |
| `/v1/jobs/{id}` & `/v1/jobs/{id}/cancel` | `GET`, `POST` | Poll status or trigger immediate cooperative/SIGKILL cancellation |

### 4.2 Representative Schemas & Error Model

```json
// POST /v1/audio/speech Request
{
  "model": "drama-3",
  "input": "<|speaker:0|> [whisper] I think someone is outside.",
  "voice": "voice_a1b2c3",
  "speaker_map": { "speaker:0": "voice_a1b2c3", "speaker:1": "voice_d4e5f6" },
  "response_format": "wav",
  "temperature": 0.85,
  "top_p": 0.9,
  "max_new_frames": 200,
  "previous_takes": []
}

// Uniform Error Response (400 / 409 / 429 / 503 / 507)
{
  "error": {
    "code": "no_memory",
    "message": "System memory pressure exceeded threshold; release cached apps and retry.",
    "job_id": "job-42",
    "retryable": true
  }
}
```

---

## 5. Voice & Character SQLite Data Model (WAL Mode)

Separating **Voice Identity** (acoustic biometrics, reference WAVs, cached DAC codes, legal consent) from **Character Identity** (persona in a story, language, default style instructions, speaking turn behavior) lets one voice actor profile portray multiple characters and lets a creator swap a character's voice mid-project without losing script edits or emotion directions.

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE voice_profiles (
    id              TEXT PRIMARY KEY,              -- e.g. 'voice_...' (UUIDv4)
    name            TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    origin          TEXT NOT NULL CHECK (origin IN ('builtin_prompt', 'cloned', 'custom_imported')),
    language        TEXT NOT NULL DEFAULT 'en',    -- ISO 639-1 ('en', 'ar', 'zh', 'ja', ...)
    gender          TEXT NOT NULL DEFAULT 'unspecified',
    age_group       TEXT NOT NULL DEFAULT 'adult',
    style_tags_json TEXT NOT NULL DEFAULT '[]',    -- ["dramatic","deep","narration"]
    model_id        TEXT NOT NULL DEFAULT 'drama-3',
    is_favorite     INTEGER NOT NULL DEFAULT 0,
    last_used_at    INTEGER,
    use_count       INTEGER NOT NULL DEFAULT 0,
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL
);

CREATE TABLE voice_recordings (
    id              TEXT PRIMARY KEY,
    voice_id        TEXT NOT NULL REFERENCES voice_profiles(id) ON DELETE CASCADE,
    audio_path      TEXT NOT NULL,                 -- Stored inside managed data_dir/voices/<voice_id>/
    audio_sha256    TEXT NOT NULL,
    transcript      TEXT NOT NULL,                 -- Required by Drama 3 [Reference N] Text: ...
    duration_s      REAL NOT NULL,
    sample_rate     INTEGER NOT NULL DEFAULT 44100,
    codes_path      TEXT,                          -- Cached [10, T] VQ tensor (.codes.pt) to skip re-encoding!
    is_primary      INTEGER NOT NULL DEFAULT 1,
    created_at      INTEGER NOT NULL
);

CREATE TABLE voice_consent_records (
    id              TEXT PRIMARY KEY,
    voice_id        TEXT NOT NULL UNIQUE REFERENCES voice_profiles(id) ON DELETE CASCADE,
    owner_type      TEXT NOT NULL CHECK (owner_type IN ('self', 'explicit_written_permission', 'public_domain')),
    rights_holder   TEXT NOT NULL,
    attestation_ok  INTEGER NOT NULL CHECK (attestation_ok = 1),
    notes           TEXT NOT NULL DEFAULT '',
    attested_at     INTEGER NOT NULL
);

CREATE TABLE character_profiles (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    description          TEXT NOT NULL DEFAULT '',
    voice_profile_id     TEXT REFERENCES voice_profiles(id) ON DELETE SET NULL,
    language             TEXT NOT NULL DEFAULT 'en',
    default_instructions TEXT NOT NULL DEFAULT '', -- Default bracket cue e.g. "[calm, steady]"
    settings_json        TEXT NOT NULL DEFAULT '{}', -- {"temperature": 0.85, "top_p": 0.9, "max_new_frames": 200}
    avatar_color         TEXT NOT NULL DEFAULT '#4F46E5',
    created_at           INTEGER NOT NULL,
    updated_at           INTEGER NOT NULL
);

CREATE TABLE emotion_presets (
    id              TEXT PRIMARY KEY,
    label           TEXT NOT NULL,                 -- "Whisper", "Excited", "Gritted Teeth"
    tag_syntax      TEXT NOT NULL,                 -- "[whisper]" or "<whisper>{text}</whisper>"
    category        TEXT NOT NULL DEFAULT 'emotion',
    is_builtin      INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE studio_projects (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    model_id        TEXT NOT NULL DEFAULT 'drama-3',
    pause_gap_ms    INTEGER NOT NULL DEFAULT 250,  -- Default inter-segment gap on stitched export
    export_format   TEXT NOT NULL DEFAULT 'wav',
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL
);

CREATE TABLE script_segments (
    id                    TEXT PRIMARY KEY,
    project_id            TEXT NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    order_index           INTEGER NOT NULL,
    character_id          TEXT REFERENCES character_profiles(id) ON DELETE SET NULL,
    voice_id_override     TEXT REFERENCES voice_profiles(id) ON DELETE SET NULL,
    text                  TEXT NOT NULL,           -- Raw text including inline [emotion] cues
    emotion_instructions  TEXT NOT NULL DEFAULT '',-- Inspector chip override prepended if set
    generation_cfg_json   TEXT NOT NULL DEFAULT '{}',
    active_take_id        TEXT,                    -- Points to current selected row in generated_takes
    status                TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'queued', 'running', 'ready', 'error')),
    created_at            INTEGER NOT NULL,
    updated_at            INTEGER NOT NULL
);

CREATE TABLE generated_takes (
    id              TEXT PRIMARY KEY,
    segment_id      TEXT REFERENCES script_segments(id) ON DELETE CASCADE,
    voice_id        TEXT,
    character_id    TEXT,
    model_id        TEXT NOT NULL,
    prompt_rendered TEXT NOT NULL,
    audio_path      TEXT NOT NULL,
    audio_sha256    TEXT NOT NULL,
    duration_s      REAL NOT NULL,
    frames          INTEGER NOT NULL,
    natural_eos     INTEGER NOT NULL,
    seed            INTEGER,
    prefill_s       REAL,
    ar_s            REAL,
    e2e_s           REAL,
    peak_vram_mib   REAL,
    created_at      INTEGER NOT NULL
);

CREATE TABLE generation_history (
    id              TEXT PRIMARY KEY,
    source          TEXT NOT NULL CHECK (source IN ('studio', 'quick_tts', 'api')),
    job_id          TEXT NOT NULL,
    take_id         TEXT REFERENCES generated_takes(id) ON DELETE SET NULL,
    status          TEXT NOT NULL,
    error_code      TEXT,
    error_message   TEXT,
    created_at      INTEGER NOT NULL
);
```

---

## 6. Storage, Memory & Resource Strategy (Part 6)

| Resource | Hard Limit | Policy & Controls |
| :--- | :---: | :--- |
| **Disk Space** | `57 GiB` free on `/dev/nvme0n1p2` (`models/drama-3` already `38.65 GiB`) | **Strict zero auto-download.** Only `drama-3` installed in Phase 1–6 (`0 B` extra weights). Reuse `/home/kali/.pyshare/environments/drama3-airllm/` (`0` duplicate PyTorch/venv). Cap `generated_takes` cache (default `5 GiB` soft quota; LRU prune unpinned history takes while never deleting active Studio project takes or user reference recordings!). |
| **GPU VRAM** | `3,897.5 MiB` total / `3,788.8 MiB` guard (`3,532.0 MiB` Drama 3 AR) | **Strict single-model GPU mutex.** DAC encoder (`encode_reference`) & DAC decoder run only when Backbone cache is freed (`0` concurrent residency). Optional models (`Kokoro`, `Applio`, `Stable Audio Open Small`, `Whisper`) require explicit unload of any resident model first. |
| **Host RAM & Swap** | `16 GiB` DDR4 (`~12.5–13.1 GiB` available) | Run worker inside `systemd-run --user --scope` (or soft PSI monitor polling `/proc/pressure/memory` every `250 ms`); refuse or pause new jobs with `503 no_memory` if host `MemAvailable < 11.2 GiB` or `/proc/pressure/memory` `some avg10 > 30%`; unload idle engine (`idle_ttl_s = 300`) when desktop app sits unused so system RAM stays free. |
| **Model Registry** | Explicit opt-in catalog | `models_manifest.json` lists SHA256, `disk_gib`, `min_vram_mib`, `license`, and `download_url`; **Model Manager UI requires explicit user confirmation + disk free check (>= `size + 10 GiB` buffer)** before any download starts. |
