# Drama3 Phase 1A — Local Inference API Acceptance Report

## 1. Deliverables Produced

- **Python Engine Host (`engine_host/`):**
  - `engine_host/__init__.py`
  - `engine_host/adapter.py`: `AudioModelAdapter` protocol, request/result dataclasses, and structured `AdapterError` / `JobCancelledError`.
  - `engine_host/drama3_adapter.py`: `Drama3ProductionAdapter` + `_Drama3SessionEngine(PromotedDrama3Engine)` isolating per-request engine lifecycles inside one warm persistent worker, adding cooperative layer/frame-boundary cancellation and single-reference DAC encoding (`load_drama3_codec`).
  - `engine_host/worker.py`: Persistent `stdin`/`stdout` JSON Lines worker using `/home/kali/.pyshare/environments/drama3-airllm/bin/python` (`stdout` protocol-only, `stderr` log stream, non-blocking control handling alongside single-GPU thread executor).
- **Rust Axum Server Workspace (`server/`):**
  - `server/Cargo.toml`
  - `server/crates/engine-client/src/lib.rs`: Child worker process manager (`WorkerManager`), JSONL framing, crash/EOF waiter cleanup & automatic respawn, timeout handling, graceful `shutdown`.
  - `server/crates/api/src/psi.rs`: Linux `/proc/pressure/memory` PSI, `/proc/meminfo` (`MemAvailable`), and `/proc/vmstat` (`pswpout`) telemetry and admission guard.
  - `server/crates/api/src/store.rs`: Minimal SQLite WAL metadata store (`voice_profiles` seeded with `builtin_speaker_0`, `generation_jobs`).
  - `server/crates/api/src/lib.rs`: Axum router, single-GPU FIFO queue scheduler (`max_concurrent_gpu_jobs = 1`), loopback security check, structured HTTP/JSONL error mapping.
  - `server/crates/server/src/main.rs`: Standalone daemon entrypoint (`127.0.0.1:8765` default).
- **Documentation & Verification Artifacts:**
  - `server/openapi.json` (also served at `GET /openapi.json`)
  - `server/JSONL_PROTOCOL.md`
  - `server/PHASE1A_ARCHITECTURE_NOTES.md`
  - `server/tests/verify_phase1a.py` & `server/tests/phase1a_acceptance_results.json`

## 2. Acceptance Test Results (`server/tests/verify_phase1a.py`)

| Check | Result | Observed Evidence |
| :--- | :---: | :--- |
| Localhost-only bind enforcement | **PASS** | `DRAMA3_BIND=0.0.0.0:8766` exited non-zero refusing non-loopback bind |
| Linux memory-pressure protection | **PASS** | With unreachable threshold `DRAMA3_MIN_MEM_AVAILABLE_MIB=999999`, `GET /health` reported `memory_pressure_ok: false` and `POST /v1/audio/speech` returned `HTTP 503` (`error.code = "no_memory"`) |
| Endpoints (`GET /health`, `/openapi.json`, `/v1/models`, `/v1/voices`) | **PASS** | Worker ready (`pid=435490`), `openapi="3.1.0"`, `drama-3` model active, 1 seeded SQLite voice (`builtin_speaker_0`) |
| Validation & Python->Rust error propagation | **PASS** | Empty input and missing `reference.audio_path` returned `HTTP 400` with `error.code = "validation_error"` |
| Speech synthesis parity (`"Hello world!"`, `seed=42`) | **PASS** | `HTTP 200` `audio/wav`, `118,828` bytes, `29` frames, `natural_eos=true`, `33.843s`, exact WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` |
| Sequential request + Reference audio encoding | **PASS** | Inline `reference` (`hello_baseline.wav`) encoded and synthesized sequentially (`79` prompt rows -> `25` frames, `1.161s` @ `44.1 kHz`, `peak_ar_alloc_mib=3497.62 MiB`); post-job residual CUDA memory remained flat at `8.12 MiB` allocated / `20.0 MiB` reserved across both jobs (zero leak) |
| Single-GPU FIFO serialization + Cooperative cancellation | **PASS** | Async `job_a` observed `running` while concurrent `job_b` remained `queued`; `POST /v1/jobs/{job_a}/cancel` acknowledged `cancelled=true` (`cooperative_layer_frame_boundary`), `job_a` settled to `cancelled` in `1.815s`, and `job_b` subsequently completed (`81,964` byte WAV) |
| Worker crash recovery | **PASS** | `SIGKILL` on worker `435490` updated `/health` (`worker_alive: false`); next `/v1/models` cleanly respawned worker `438797` |
| Graceful server & worker shutdown | **PASS** | `SIGTERM` exited daemon with return code `0`; `pgrep` confirmed zero lingering `engine_host.worker` processes |

## 3. Protected Production Integrity Verification

Verified via `sha256sum` after all builds and tests:
- `src/drama3_optimized_engine.py`: `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` (**unchanged**)
- `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` (**unchanged**)
- `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` (**unchanged**)

## 4. Exact Implemented vs. Unsupported Capabilities Matrix

| Capability | Phase 1A Status | Notes |
| :--- | :---: | :--- |
| **Loopback HTTP Server (`127.0.0.1:8765`)** | Implemented & Verified | Axum daemon + `GET /openapi.json` |
| **Health & Linux PSI Memory Telemetry (`GET /health`)** | Implemented & Verified | `/proc/pressure/memory`, `/proc/meminfo`, `pswpout`, worker & queue status |
| **Model Catalog (`GET /v1/models`)** | Implemented & Verified | Single installed model: `drama-3` |
| **Voice List (`GET /v1/voices`)** | Implemented & Verified | SQLite `voice_profiles` seeded with `builtin_speaker_0` |
| **Speech Generation (`POST /v1/audio/speech`)** | Implemented & Verified | Synchronous (`wav`/`json`) and asynchronous (`async: true` -> `202`) |
| **Job Polling & WAV Retrieval (`GET /v1/jobs/{id}`, `/audio`)** | Implemented & Verified | Tracks `queued`/`running`/`completed`/`cancelled`/`failed` |
| **Single-GPU FIFO Serialization** | Implemented & Verified | Strictly 1 active GPU synthesis at any time |
| **Cooperative Cancellation (`POST /v1/jobs/{id}/cancel`)** | Implemented & Verified | Queue eviction (instant) or layer/frame boundary abort (`1.815s` observed); truthful terminal-state reporting |
| **Single Reference Audio Conditioning (`reference`)** | Implemented & Verified | Inline WAV/`.codes.pt` + transcript encoded via `load_drama3_codec` & `[Reference 1]` prompt template (perceptual similarity not benchmarked) |
| **Multi-speaker (`<\|speaker:N\|>`) & Bracket Emotion Tags (`[tag]`)** | Template Pass-Through Only (Unverified) | Tokenized natively by `Drama3Engine.build_prompt_rows`, but multi-speaker separation & emotion fidelity were **not** verified or benchmarked in Phase 1A |
| **Voice Cloning Upload / Management Endpoints (`POST /v1/voices`, `/v1/audio/voice-clone`)** | Not Implemented (Phase 3) | Deferred per Phase 1A scope |
| **Audio Chunk / Token Streaming (`POST /v1/audio/speech/stream`)** | Unsupported | Returns structured `not_implemented` in adapter; backbone (`~3.53 GiB`) and DAC (`~1.43 GiB`) cannot share 4 GiB VRAM |
| **Non-WAV Formats (`mp3`/`flac`/`pcm`)** | Unsupported | Phase 1A supports `wav` and `json` metadata only |
| **Desktop Tauri UI, Other Model Adapters, Music/SFX/Avatar** | Not Implemented | Strictly excluded per Phase 1A scope |
