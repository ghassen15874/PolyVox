# S2-Pro Phase 2 — Second Inference Engine Integration Report

**Date:** 2026-12-09
**Status:** **INTEGRATION COMPLETE & VERIFIED**
**Default Engine:** `drama-3` (`Fish Audio Drama 3 (Local · Comb17)`) — preserved byte-identical
**Second Engine:** `fish-s2-pro` (`Fish Audio S2-Pro (Q4_K_M · Native CUDA)`) — non-commercial research use

---

## 1. Executive Summary

Fish Audio S2-Pro (`fish-s2-pro`) is integrated into the DRAMA3 Local API and Tauri 2 / Svelte Desktop Studio as a selectable second TTS inference engine alongside the default protected `drama-3` (`Exp23CombinedEngine`) engine.

Key verified outcomes:
- **Protected DRAMA3 Engine Unchanged:** `src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py`, and the shared PyShare Python environment (`/home/kali/.pyshare/environments/drama3-airllm/`) remain unmodified with exact matching SHA-256 checksums.
- **Persistent Native S2 Worker:** Built `rodrigomatta/s2.cpp` as a shared CUDA library (`libs2.so`) and wrapped it via `engine_host/native/s2_bridge.cpp` (`libs2_bridge.so`), driven by `engine_host/s2pro_adapter.py` inside `engine_host/worker.py --model-id fish-s2-pro`. Sequential S2 requests reuse the resident GPU model without cold restarts.
- **Single-Pass Offline Codec Path:** Exposed `stream_decode_stride_frames = 4096` through `s2_bridge_synthesize` via `s2::Pipeline::synthesize_streaming_with_prompt_codes`, completing 98-frame Arabic and 116-frame English synthesis in `stream_batches=1`.
- **Strict Exclusive GPU Ownership:** Rust `WorkerManager` (`server/crates/engine-client/src/lib.rs`) exits the active worker process and polls `nvidia-smi` until the prior worker PID disappears from GPU compute processes before spawning the requested engine (`gpu_used_mib=8.0` verified between transitions).
- **Voice Profile & Format Isolation:** `fish-s2-pro` exclusively encodes and accepts `.s2voice` profiles, while `drama-3` exclusively encodes and accepts `.codes.pt` profiles. Cross-engine requests are rejected with `400 validation_error`.
- **Cooperative Cancellation Verified:** `POST /v1/jobs/{id}/cancel` cancels active `fish-s2-pro` generation cleanly at frame boundary (`cooperative_layer_frame_boundary`), leaving the resident S2 worker healthy for immediate sequential requests.
- **Multilingual Validation:** Real Arabic (`step4_s2_arabic.wav`) and English (`step4_s2_english_long.wav`) outputs were verified via API generation and direct audio inspection.
- **Desktop UI & Licensing Compliance:** Added engine selection, active GPU status badge, license tier indicator (`Non-Commercial · Research Only` / `Fish Audio Research License`), and per-engine compatible voice/character filtering across English, Arabic (RTL), and French UI locales.

---

## 2. Protected Baseline & Model Artifact Verification

Verified with `sha256sum` after all builds and live end-to-end tests:

| File | Verified SHA-256 | Role |
|---|---|---|
| `src/drama3_optimized_engine.py` | `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` | Protected DRAMA3 Comb17 production engine |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | Protected Drama3 inference module |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | Protected Drama3 DAC codec module |
| `models/s2-pro/s2-pro-q4_k_m.gguf` | `83963e1b7cec980b41eb2163d617e2b6241bfd1564dd880e5b43fc4834807bd9` | S2-Pro Q4_K_M GGUF weights + codec |
| `models/s2-pro/tokenizer.json` | `f24e08099d45a8adf3f52f5f0b03276e433bb9d689bb15fcbcc48ce58744588b` | S2-Pro Qwen3 ByteLevel BPE UTF-8 tokenizer |
| `models/s2-pro/LICENSE.md` | `aa7d9206e9d710590987a3636934f643529c00cd490323594e6206aaa0c32d80` | Fish Audio Research License |

---

## 3. Architecture & Implemented Components

### 3.1 Native Persistent S2 Worker & C++ Bridge
- **Shared C++ Engine (`tools/s2.cpp`):** Rebuilt with CMake 4.5.1 (`-DS2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DS2_BUILD_SHARED_LIBRARIES=ON`) producing `libs2.so` (`1.6M`) and `libs2_static.a` (`2.6M`).
- **C ABI Bridge (`engine_host/native/s2_bridge.cpp` -> `engine_host/native/libs2_bridge.so`):**
  - `s2_bridge_create(model_dir, gpu_layers=36, codec_cpu=1, threads=4, stream_decode_stride_frames=4096)` loads the tokenizer, model (`Layers 0-35 on CUDA0`), and CPU codec once per worker process.
  - `s2_bridge_encode_s2voice(...)` loads reference WAV audio and saves native `s2::VoiceProfile` `.s2voice` files (`S2VoiceCache` format), isolated from DRAMA3 `.codes.pt`.
  - `s2_bridge_synthesize(...)` runs `s2::Pipeline::synthesize_streaming_with_prompt_codes` with `stream_decode_stride_frames = 4096`, cooperative frame cancellation callback (`false` aborts generation), progress callbacks, and PCM16 mono 44.1 kHz WAV export.
  - `s2_bridge_free(...)` explicitly releases pipeline resources on worker unload/exit.
- **Python Adapter (`engine_host/s2pro_adapter.py`):**
  - Implements `AudioModelAdapter`: `initialize`, `load`, `unload`, `health`, `get_capabilities`, `get_memory_requirements`, `cancel`, `generate`, `encode_reference`, and `inspect_prompt`.
  - Explicitly rejects `.codes.pt` files in `encode_reference` / `generate`.
- **Stdout Isolation & Dual-Model Worker (`engine_host/worker.py`):**
  - Redirects OS file descriptor `1` (stdout) to `2` (stderr) via `os.dup(1); os.dup2(2, 1)` before loading native libraries so `ggml`/`CUDA`/`s2` C/C++ stdout logs are captured in Rust worker stderr logs and never contaminate the JSONL IPC stream.
  - Supports `--model-id drama-3` (default) and `--model-id fish-s2-pro`, initializing and loading the selected engine on worker startup and forwarding optional `transcript` in `voice.encode_ref`.

### 3.2 Exclusive GPU Ownership & Rust Scheduler (`server/crates/`)
- **`engine-client/src/lib.rs`:**
  - Configured `s2_model_dir` (`S2PRO_MODEL_DIR` env override, default `<repo_root>/models/s2-pro`) in `server/crates/server/src/main.rs` and `server/crates/desktop/src/main.rs`.
  - `WorkerManager::get_or_spawn(model_id)` shuts down any active worker for a different `model_id`, kills leftover process if needed, and runs `verify_cuda_released(previous_pid)` via `nvidia-smi --query-compute-apps=pid,used_memory` polling until the old PID clears GPU compute processes before spawning the next engine.
  - `WorkerManager::shutdown()` also awaits clean worker exit and verifies CUDA release on server exit.
  - Added `models_list()` returning catalog entries, licensing tiers (`commercial_allowed: false` for `fish-s2-pro`), voice profile formats, and memory specs.
- **`api/src/store.rs` & `api/src/voices_characters.rs`:**
  - Migration v5 seeds protected `builtin_s2_default` (`model_id='fish-s2-pro'`) alongside `builtin_speaker_0` (`model_id='drama-3'`).
  - `GET /v1/voices`, `POST /v1/voices`, `POST /v1/audio/voice-clone`, and `POST /v1/voices/{id}/reference` store and filter `model_id` cleanly. Voice cloning routes `fish-s2-pro` to `.s2voice` encoding and `drama-3` to `.codes.pt` encoding, enforcing consent attestation in both flows.
- **`api/src/lib.rs` & `server/openapi.json` (`v0.3.0`):**
  - Added `POST /v1/models/select` (`QueuedTask::SelectModel` / `handle_select_model`) to switch active GPU engines cleanly inside the FIFO scheduler without running synthesis.
  - Updated `GET /health` to expose `active_model_id` alongside `worker_alive` and `worker_pid`.
  - Updated `POST /v1/audio/speech` to validate `model` (`drama-3` | `fish-s2-pro`), reject incompatible voice/engine combinations (`400 validation_error`), and skip DRAMA3-specific `<|speaker:0|>` auto-prepending when targeting `fish-s2-pro`.

### 3.3 Desktop UI Updates (`ui/`)
- Updated `ui/src/lib/types.ts`, `ui/src/lib/api.ts`, and `ui/src/lib/i18n.ts` (`en`, `ar`, `fr`).
- **`ui/src/App.svelte`:** Fetches live `GET /v1/models` alongside health status, exposes `selectModel` via `POST /v1/models/select`, displays active engine pill and Fish Audio Research License non-commercial warning badge when `fish-s2-pro` is active or selected.
- **`ui/src/components/GenerateAudioView.svelte`:** Added engine selector dropdown (`drama-3` vs `fish-s2-pro`), compatibility filtering for linked characters and voice profiles with automatic selection fallback, GPU active indicator badge, and model license notice.
- **`ui/src/components/VoiceCloningWizardView.svelte` & `ui/src/components/VoiceLibraryView.svelte`:** Added target engine selector (`drama-3` `.codes.pt` vs `fish-s2-pro` `.s2voice`) during cloning and engine filter tabs/badges in Voice Library.

---

## 4. Verification Results

### 4.1 Sequential Switching, Parity, Isolation & Release (`server/tests/verify_s2_phase2.py`)
Executed on `127.0.0.1:8769` against isolated `data/s2_phase2_verify` (results saved in `experiments/s2_pro_phase1/phase2_verify/phase2_verify_results.json`, logs in `experiments/s2_pro_phase1/phase2_verify/server.log`):

1. **Baseline DRAMA3 Reference (`drama-3`, `Hello world!`, seed `42`):**
   - Worker PID: `1727352`
   - Output: `29` frames, `1.3468 s`, WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` (exact baseline match), `total_e2e_s = 56.6004 s`.
2. **Switch `drama-3` -> `fish-s2-pro` + S2 Voice Clone (`.s2voice`):**
   - PID `1727352` exited cleanly; Rust logged `Verified CUDA compute process released before loading next engine previous_pid=1727352 gpu_used_mib=8.0`.
   - New S2 worker PID `1729179` spawned, loaded `s2-pro-q4_k_m.gguf` (`36 / 36` GPU layers, `CPU` codec), encoded reference Arabic WAV into `.s2voice` (`rec_97de2721f2894e93931ddf7abb1375ca.s2voice`), GPU usage `2448.0 MiB` (`nvidia-smi` single compute PID `1729179`).
3. **Cross-Engine Voice Isolation Checks:**
   - `drama-3` request with S2 `.s2voice` profile -> rejected (`validation_error`, HTTP 400).
   - `fish-s2-pro` request with DRAMA3 `builtin_speaker_0` -> rejected (`validation_error`, HTTP 400).
4. **Resident `fish-s2-pro` Arabic Synthesis (using cloned `.s2voice`):**
   - Reused resident PID `1729179` (`stream_batches=1`, `stride=4096`).
   - Output: `98` frames (`4.5511 s`), `ar_s = 8.0614 s`, `dac_s = 12.498 s`, `total_e2e_s = 20.5594 s`, peak VRAM `2648.0 MiB`.
   - Audio verified by direct inspection of `experiments/s2_pro_phase1/phase2_verify/step4_s2_arabic.wav`: clean Arabic speech matching the input text.
5. **Resident `fish-s2-pro` Long English Synthesis (`builtin_s2_default`):**
   - Reused same resident PID `1729179` (`stream_batches=1`, `stride=4096`).
   - Output: `116` frames (`5.387 s`), `ar_s = 8.0217 s`, `dac_s = 15.3276 s`, `total_e2e_s = 23.3493 s`, peak VRAM `2650.0 MiB`.
   - Audio verified by direct inspection of `experiments/s2_pro_phase1/phase2_verify/step4_s2_english_long.wav`: clean English speech matching the input text.
6. **Switch Back `fish-s2-pro` -> `drama-3` Determinism Check:**
   - PID `1729179` exited cleanly; Rust logged `Verified CUDA compute process released before loading next engine previous_pid=1729179 gpu_used_mib=8.0`.
   - New DRAMA3 worker PID `1736224` reproduced the exact baseline `Hello world!` WAV SHA-256 (`4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `sha_matches_step1: true`, `total_e2e_s = 38.5113 s`).
7. **Clean Server Shutdown GPU Check:**
   - Server exited with `rc=0`. Post-shutdown `nvidia-smi`: `8.0 MiB used`, `3891.0 MiB free`, `compute_apps: []`.

### 4.2 Cooperative Cancellation & Recovery Check (`fish-s2-pro`)
Executed against `127.0.0.1:8770` (`experiments/s2_pro_phase1/phase2_verify/cancel_test_server.log`):
- Selected `fish-s2-pro` (resident PID `1754740`).
- Submitted async long synthesis (`max_new_tokens=250`), requested `POST /v1/jobs/{id}/cancel` after 2s -> HTTP 200 `{"cancelled": true, "mode": "cooperative_layer_frame_boundary", "status": "running"}` -> terminal job status `"cancelled"`.
- Immediately submitted sequential recovery synthesis (`Quick recovery check.`) -> HTTP 200, `31` frames (`1.4396 s`) on exact same resident worker PID (`same_resident_pid: true`).
- Clean shutdown exited with `rc=0`.

### 4.3 Build & Static Checks
- `cargo test --workspace --manifest-path server/Cargo.toml`: exited `0` (all workspace targets compiled cleanly, 0 failures).
- `npx tsc --noEmit` and `vite build` (in `ui/`): exited `0`, built `ui/dist/` cleanly, and `cargo build --workspace` rebuilt `desktop` cleanly.

---

## 5. Licensing & Deployment Notes

- **Default Production (`drama-3`):** Licensed under `Fish Audio Community License v1.0` (`commercial_allowed: true`, subject to community license revenue thresholds).
- **Second Engine (`fish-s2-pro`):** Licensed under `Fish Audio Research License` (`commercial_allowed: false`, `models/s2-pro/LICENSE.md`). Intended strictly for local evaluation and research workflows unless separate commercial licensing is obtained from Fish Audio. The API `/v1/models` response and Desktop UI surface this restriction explicitly.

---

## 6. Rollback Procedure

Because `drama-3` remains the untouched default engine (`sha256` verified identical) and `fish-s2-pro` is completely isolated in separate files (`s2_bridge.cpp`, `s2pro_adapter.py`, `models/s2-pro/`):

1. **Immediate Runtime Rollback (no rebuild required):** Leave `drama-3` selected in `POST /v1/models/select` / UI settings or set `S2PRO_MODEL_DIR=/nonexistent` so `fish-s2-pro` reports `installed: false` and never loads.
2. **Complete Removal of Phase 2 Assets (optional):**
   - Revert edits in `engine_host/worker.py`, `server/crates/{engine-client,api,server,desktop}`, `server/openapi.json`, and `ui/src/`.
   - Remove `engine_host/s2pro_adapter.py`, `engine_host/native/`, `tools/s2.cpp/`, and `models/s2-pro/`.
   - Rebuild Rust workspace (`cargo build --workspace --manifest-path server/Cargo.toml`) and UI (`cd ui && npm run build`).
   - Protected files (`src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py`) and DRAMA3 `.codes.pt` profiles require zero restoration steps because they were never modified.
