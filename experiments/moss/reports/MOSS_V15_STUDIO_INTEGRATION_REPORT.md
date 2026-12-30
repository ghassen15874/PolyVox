# Desktop Studio — MOSS-TTS v1.5 + Unified Voice Cloning Integration Report

**Date:** 2026-12-11  
**Workspace:** `/home/kali/Desktop/Drama3-AirLLM/`  
**Status:** **INTEGRATED & END-TO-END VERIFIED** (Backend, Python Worker, SQLite Migration v7, Svelte UI build, and Desktop/Server Rust binaries; live Chrome DevTools screenshots skipped because Chrome remote debugging was unavailable.)

---

## 1. Implementation Summary

### 1.1 Python Worker & MOSS Engine Adapter (`engine_host/`)
- **`engine_host/moss_adapter.py` (`MossTtsV15Adapter`):** Implements `AudioModelAdapter` (`initialize`, `load`, `unload`, `shutdown`, `cancel`, `health`, `get_capabilities`, `get_memory_requirements`, `encode_reference`, `generate`):
  - **AR Runtime:** `MOSS_TTS_v15_backbone_q4km.gguf` (`libbackbone_bridge.so`), `combo24` default (`ngl=24, threads=4, affinity={0,1,2,3}, F16 KV, flash_attn=True`), with `combo26` (`ngl=26`) available via `MOSS_PROFILE=combo26`. Zero-copy `mmap` embeddings, exact sparse `lm_head_text` + `torch.mv` fallback, active-only audio heads, official `SamplingConfig`.
  - **Voice Cloning (`encode_reference`):** Uses `MOSS-Audio-Tokenizer` v1 (`encoder` FP16 + `quantizer` FP32 on CUDA, `decoder` omitted) to encode mono/resampled `24000 Hz` audio (`<= 15s`) into `(T_ref, 32)` `int64` `.moss.npy` acoustic prompt codes, freeing CUDA completely after encoding.
  - **Sequential GPU Synthesis (`generate`):** Loads/encodes `.moss.npy` reference -> frees CUDA -> runs AR backbone with cooperative cancellation & progress events -> frees AR completely -> loads `MOSS-Audio-Tokenizer` v1 (`quantizer` FP32 + `decoder` FP16 directly to CUDA, zero `encoder`) -> writes `24000 Hz` mono WAV -> calls `unload()`.
- **`engine_host/adapter.py` & `engine_host/worker.py`:** Added optional `language` and `instruction` fields to `GenerateRequest` and wired `--model-id moss-tts-v1.5`.

### 1.2 Rust Backend, Single-GPU Scheduler & API (`server/crates/`)
- **`server/crates/engine-client/src/lib.rs`:** Registered `moss-tts-v1.5` as default primary engine (`"default": true`, `Apache-2.0`, `.moss.npy`, keeping `drama-3` and `fish-s2-pro` selectable). Existing `WorkerManager` exclusive lock + `verify_cuda_released()` guarantees single-GPU ownership across engine switches.
- **`server/crates/api/src/lib.rs` & `voices_characters.rs`:**
  - `POST /v1/audio/speech` (defaults to `moss-tts-v1.5`, preserves plain text without `<|speaker:0|>` injection, passes `language` and `instruction`, validates `.moss.npy`).
  - `POST /v1/audio/voice-clone` (supports `moss-tts-v1.5`, enforces `consent_attested=true` -> `403 consent_required`).
  - `POST /v1/voices/import` (idempotent legacy voice migration trigger).
  - `GET /v1/voices/:id/compatibility` (engine compatibility matrix).
  - `GET`/`POST /v1/voices/:id/preview`.
  - `POST /v1/characters/:id/voice` (assigns voice without duplicating voice records).
  - `GET /v1/audio/jobs/:id` & `POST /v1/audio/jobs/:id/cancel`.

### 1.3 Svelte Desktop UI (`ui/src/` & `ui/dist/`)
- Updated `App.svelte`, `GenerateAudioView.svelte`, `VoiceLibraryView.svelte`, `VoiceCloningWizardView.svelte`, `SettingsView.svelte`, and `lib/api.ts` so `moss-tts-v1.5` is the default engine, Voice Library renders `MOSS v1.5`, `DRAMA3`, and `S2-Pro` status badges with one-click generation, and Voice Cloning Wizard supports `.moss.npy` encoding.
- Production bundle built cleanly (`npm run build`, `1.88 s`), and Rust `cargo build --workspace` built `server` and `desktop` (`12.98 s`).

---

## 2. Database Migration v7 & Legacy Voice Compatibility Matrix

- **SQLite Backup Created:** `data/drama3.db.pre_moss_v7.bak`.
- **Migration v7 (`moss_tts_v15_unified_voice_import` in `server/crates/api/src/store.rs`):**
  - Seeded `builtin_moss_default` (`MOSS-TTS v1.5 Default`).
  - Idempotently created `moss-tts-v1.5` (`.moss.npy`) slots in `voice_engine_profiles` for all cloned voices without modifying or deleting any existing `.wav`, `.codes.pt`, `.s2voice`, metadata, consent records, or character links. Any voice missing source WAV audio is marked `'missing_reference'` instead of falsely claiming compatibility.

| Voice ID | Name | Origin | `drama-3` | `fish-s2-pro` | `moss-tts-v1.5` |
|---|---|---|---|---|---|
| `builtin_moss_default` | MOSS-TTS v1.5 Default | `builtin_prompt` | — | — | ready (default) |
| `builtin_speaker_0` | Drama 3 Default | `builtin_prompt` | ready | — | — |
| `builtin_s2_default` | S2-Pro Default (Research Only) | `builtin_prompt` | — | ready | — |
| `voice_17887de00dd84b6aba695f35645c2d8f` | حسام | `cloned` | `ready` | `not_generated` | **`ready`** (migrated & verified E2E) |
| `voice_79c4f38a55d8476cac56ea8cc325d759` | يي | `cloned` | `ready` | `ready` | `not_generated` (source WAV ready) |
| `voice_7766416c39714e2cb3ba31d8dd262208` | mashakata | `cloned` | `ready` | `not_generated` | `not_generated` (source WAV ready) |
| `voice_5353e9d72f4846f7a318f7749ad848a7` | Andraa | `cloned` | `ready` | `ready` | `not_generated` (source WAV ready) |
| `voice_5e87f28d21214c61bb18b1279b9ef8e5` | themashakata | `cloned` | `ready` | `ready` | `not_generated` (source WAV ready) |
| `voice_08eb43db109f478e8d8f02c808b95c55` | anji | `cloned` | `ready` | `ready` | `not_generated` (source WAV ready) |
| `voice_f3c2479df56e4b11804cf2118b7e982f` | Dark | `cloned` | `ready` | `ready` | `not_generated` (source WAV ready) |
| `voice_d261adb58fb2472b9f649107c0bf13a4` | Cassandra | `cloned` | `ready` | `ready` | `not_generated` (source WAV ready) |
| `voice_4e239b77b81544b7b884c21861af0c10` | MOSS QA Voice | `cloned` | `not_generated` | `not_generated` | **`ready`** (new MOSS clone) |

---

## 3. End-to-End QA Results (`experiments/moss_performance_optimization/phase5_qa_results.json`)

| Check | Result | Measured Details |
|---|---|---|
| `/v1/models` Registry | **PASS** | `moss-tts-v1.5` (`installed=true, default=true`), `drama-3`, `fish-s2-pro` |
| Idempotent Import (`POST /v1/voices/import` ×2) | **PASS** | `total_voices=13` on both runs, `0` duplicates |
| Consent Enforcement | **PASS** | `consent_attested=false` rejected with `403 consent_required` |
| New MOSS Voice Clone (`POST /v1/audio/voice-clone`) | **PASS** | `201 Created`, `.moss.npy` encoded (`status="ready"`) |
| Voice Preview (`POST /v1/voices/:id/preview`) | **PASS** | `200 OK`, `634,924` bytes |
| Character Voice Assignment (`POST /v1/characters/:id/voice`) | **PASS** | Assigned `voice_17887de0...` without duplicating voice |
| MOSS Default Speech (`"Hello world."`, `language="en"`) | **PASS** | `natural_eos=true`, `16` frames (`1.28 s`, `24 kHz`), `total_e2e_s=20.682 s`, `wav_sha256=c8c81605...` (bit-identical to Phase 8 `combo24_r1.wav`) |
| Migrated Legacy Voice Speech (`حسام`, `"مرحبا بالعالم."`, `ar`) | **PASS** | Auto-encoded `.moss.npy` from `.wav`, `prompt_rows=190`, `natural_eos=true`, `13` frames (`1.04 s`, `24 kHz`), `total_e2e_s=22.791 s` |
| Job Cancellation (`POST /v1/audio/jobs/:id/cancel`) | **PASS** | `200 OK`, `final_status="cancelled"` |
| Restart Persistence & GPU Release | **PASS** | `.moss.npy` persisted across server restart; VRAM `8 MiB` idle |
| Protected DRAMA3 SHA-256 Verification | **PASS** | `src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py` OK |
| Live Browser UI Screenshots | **NOT RUN** | Chrome DevTools remote debugging (`DevToolsActivePort`) not active; `ui/` & `desktop` built cleanly |

---

## 4. Launch & Reproduction Instructions

**Launch Desktop Studio Application:**
```bash
/home/kali/Desktop/Drama3-AirLLM/server/target/debug/desktop
```

**Or run API daemon + QA suite independently:**
```bash
/home/kali/Desktop/Drama3-AirLLM/server/target/debug/server
/home/kali/.pyshare/environments/drama3-airllm/bin/python \
  /home/kali/Desktop/Drama3-AirLLM/experiments/moss_performance_optimization/phase5_studio_qa.py
```
