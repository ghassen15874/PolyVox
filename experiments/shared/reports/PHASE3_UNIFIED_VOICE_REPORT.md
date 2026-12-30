# Phase 3 — Unified Voice Identity & Cross-Engine Voice Availability Report

**Date:** 2026-12-09
**Status:** **COMPLETE & VERIFIED**
**Default Engine:** `drama-3` (`Fish Audio Drama 3 (Local · Comb17)`) — protected files byte-identical
**Second Engine:** `fish-s2-pro` (`Fish Audio S2-Pro (Q4_K_M · Native CUDA)`) — non-commercial research use

---

## 1. Executive Summary

Phase 3 separates a **Voice Identity** (`voice_profiles.id` / `voice_identity_id`) and its single **Original Recording** (`voice_recordings`) from engine-specific encoded representations (`voice_engine_profiles`: `.codes.pt` for `drama-3` and `.s2voice` for `fish-s2-pro`).

A user now uploads or clones a reference voice **once**. That voice identity appears **once** in the Voice Library, is accessible from both **DRAMA3** and **S2-Pro**, automatically generates any missing engine representation on demand (or via explicit pre-generation), reuses cached profiles across engine switches and restarts, enforces consent across all engines, and cleans up all derived files safely on revocation or deletion.

---

## 2. Database & Migration Architecture (`server/crates/api/src/store.rs`)

### 2.1 Normalized Tables
- **`voice_profiles` (Voice Identity):** Holds shared identity metadata (`id`, `name`, `description`, `origin`, `language`, `gender`, `age_group`, `style_tags_json`, `is_favorite`, `use_count`, `created_at`, `updated_at`). Cloned/reference identities use `model_id = 'unified'`, while built-in zero-shot prompt presets (`builtin_speaker_0`, `builtin_s2_default`) remain scoped to their respective engines.
- **`voice_recordings` (Original Audio):** Holds the single uploaded WAV/FLAC/OGG file (`audio_path`), `audio_sha256`, verbatim `transcript`, `duration_s`, and `sample_rate` under `data/voices/<voice_id>/`. Original audio is never duplicated when encoding for another engine.
- **`voice_consent_records` (Consent & Ownership):** Stores mandatory `owner_type`, `rights_holder`, `attestation_ok`, and `notes` linked to `voice_id`.
- **`voice_engine_profiles` (Engine Representations — Migration v6):**
  - Columns: `id` (`vep_...`), `voice_id` (`FK ON DELETE CASCADE`), `recording_id` (`FK ON DELETE CASCADE`), `engine_id` (`drama-3` | `fish-s2-pro`), `profile_path`, `profile_format` (`.codes.pt` | `.s2voice`), `status` (`ready` | `not_generated` | `generating` | `failed`), `error_message`, `created_at`, `updated_at`, with `UNIQUE(voice_id, engine_id)`.

### 2.2 Backward-Compatible Migration v6 (`migrate_unified_voice_profiles`)
On startup (`SqliteStore::open`), migration v6 idempotently:
1. Recovers any stale `'generating'` rows left by an unclean shutdown (`'ready'` if `profile_path` exists, else `'not_generated'`).
2. Inspects every existing cloned/reference-backed voice in `voice_profiles` without deleting any recordings, consent records, or cached `.codes.pt`/`.s2voice` files.
3. Maps any existing `voice_recordings.codes_path` to its engine (`drama-3` for `.codes.pt`, `fish-s2-pro` for `.s2voice`), verifies disk presence, inserts `'ready'` for the encoded engine and `'not_generated'` for the other engine, and sets `voice_profiles.model_id = 'unified'`.

---

## 3. API, Scheduler & Consent Enforcement (`server/crates/api/`)

- **Single Upload Cloning (`POST /v1/audio/voice-clone`, `POST /v1/voices/{id}/reference`):**
  - Persists one original recording and one consent record, encodes the selected initial engine (`drama-3` or `fish-s2-pro`), and creates both `voice_engine_profiles` rows (`initial_engine: 'ready'`, secondary engine: `'not_generated'`).
- **Unified Listing & Filtering (`GET /v1/voices`, `GET /v1/voices/{id}`):**
  - Returns each voice identity once with `voice_identity_id`, `available_engines`, and `engine_profiles`.
  - Filtering by `?model_id=drama-3` or `?model_id=fish-s2-pro` matches unified cloned voices in **both** engine libraries while keeping built-in engine prompt presets isolated to their native engine.
- **On-Demand & Explicit Profile Generation (`POST /v1/voices/{id}/engines/{engine_id}/generate`, `POST /v1/audio/speech`):**
  - Shared FIFO scheduler helper `ensure_voice_profile_on_worker` (`server/crates/api/src/lib.rs`) checks `has_valid_consent`, reuses any existing cached `.codes.pt`/`.s2voice` file on disk, or encodes the missing representation from the original recording while updating SQLite status (`generating` -> `ready` / `failed`).
  - During `POST /v1/audio/speech`, switching to an engine whose profile is still `not_generated` automatically generates and caches the profile before synthesis inside the single-GPU FIFO queue.
- **Consent Revocation & Safe Deletion:**
  - `DELETE /v1/voices/{id}/consent` (`POST /v1/voices/{id}/revoke-consent`) removes the consent record, deletes derived `.codes.pt`/`.s2voice` files, and resets `voice_engine_profiles` to `not_generated`. Any subsequent speech or profile-generation request on either engine returns `403 consent_required`.
  - `DELETE /v1/voices/{id}` cascades deletion across `voice_recordings`, `voice_consent_records`, and `voice_engine_profiles`, unlinks `character_profiles.voice_profile_id` (`SET NULL`), and removes `data/voices/<voice_id>/`.
- **OpenAPI:** Updated `server/openapi.json` to `v0.4.0`.

---

## 4. Desktop UI Updates (`ui/`)

- **`ui/src/lib/types.ts` & `ui/src/lib/api.ts`:** Added `VoiceEngineProfile`, `available_engines`, `generateVoiceEngineProfile()`, and `revokeVoiceConsent()`.
- **`ui/src/components/VoiceLibraryView.svelte`:** Displays each voice identity once with unified `DRAMA3` and `S2-Pro` status chips (`Ready`, `Not generated`, `Generating`, `Failed`) and an inline `Generate` / `Retry` action using the original recording.
- **`ui/src/components/GenerateAudioView.svelte` & `ui/src/App.svelte`:** Keeps the selected unified voice identity (and linked characters) selected when switching between `drama-3` and `fish-s2-pro`, displaying the active engine's profile status (`Ready` or `Auto-generate on synth`) alongside the `Fish Audio Research License` non-commercial notice on `fish-s2-pro`.
- **`ui/src/components/VoiceCloningWizardView.svelte`:** Updated wizard copy to reflect unified cross-engine creation on single upload.

---

## 5. Verification Results

### 5.1 Build Verification
- `npx tsc --noEmit` and `npm run build` (`ui/`): exited `0` (`dist/assets/index-D6UBPQuj.js`, `2.30s`).
- `cargo build --workspace --manifest-path server/Cargo.toml`: exited `0`.

### 5.2 Phase 3 Acceptance Suite (`server/tests/verify_phase3_unified_voices.py`)
Executed live against `127.0.0.1:8771` using `/home/kali/Desktop/chrachter/sound1.wav` (results saved in `experiments/s2_pro_phase1/phase3_verify/phase3_verify_results.json`):

1. **Single Upload (`POST /v1/audio/voice-clone`):** Created unified voice `voice_9d710145876a414989a81d3d9e425729` (`model_id: "unified"`, `available_engines: ["drama-3", "fish-s2-pro"]`, `drama-3: "ready"`, `fish-s2-pro: "not_generated"`, `original_wav_count: 1`). Appeared once in `/v1/voices` and in both `/v1/voices?model_id=drama-3` and `/v1/voices?model_id=fish-s2-pro`.
2. **DRAMA3 Speech (`drama-3`):** Synthesized `57` frames (`2.6471 s`, WAV SHA-256 `088034cd9ed40d268e2646ca4ec62ab7bc2a99138c731436e2f23fe206db4bc9`). Audio inspected directly (`step2_drama3_unified.wav`): clean Arabic speech.
3. **Cross-Engine Switch & Auto-Generation (`fish-s2-pro`):** Without re-uploading, synthesized on `fish-s2-pro`: `109` frames (`5.062 s`). Automatically created `.s2voice` alongside existing `.codes.pt` and single `.wav` (`files_in_voice_dir` has 1 `.wav`, 1 `.codes.pt`, 1 `.s2voice`). Audio inspected directly (`step5_s2_unified_autogen.wav`): clean Arabic speech.
4. **Reuse Verification:** Explicit `POST /v1/voices/{id}/engines/fish-s2-pro/generate` returned `reused: true`. Switching back to `drama-3` returned `reused: true` and reproduced exact `088034cd...` WAV SHA-256.
5. **Restart Persistence:** Stopped server (`rc=0`), restarted cleanly, and verified both `drama-3` (`ready`, `profile_cached: true`) and `fish-s2-pro` (`ready`, `profile_cached: true`) persisted.
6. **Consent Revocation & Safe Deletion:** `DELETE /v1/voices/{id}/consent` blocked `drama-3` (`403`), `fish-s2-pro` (`403`), and profile generation (`403`). `DELETE /v1/voices/{id}` removed `data/voices/{id}/` completely and unlinked the test character (`voice_profile_id: null`).
7. **DRAMA3 Baseline Parity:** `Hello world!` (seed `42`) produced exact `29` frames and WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
8. **Post-Shutdown GPU & Protected Hashes:**
   - `nvidia-smi`: `8.0 MiB used`, `3891.0 MiB free`.
   - `src/drama3_optimized_engine.py`: `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` (unchanged).
   - `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` (unchanged).
   - `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` (unchanged).

---

## 6. Rollback Instructions

1. **Non-destructive Database & File Compatibility:** Migration v6 preserves all existing `voice_profiles`, `voice_recordings`, and `voice_consent_records` rows and never deletes existing `.codes.pt` or `.s2voice` files.
2. **Code Rollback:**
   - Revert Phase 3 edits in `server/crates/api/src/{store.rs,voices_characters.rs,lib.rs}`, `server/openapi.json`, and `ui/src/`.
   - Rebuild UI (`cd ui && npm run build`) and Rust workspace (`cargo build --workspace --manifest-path server/Cargo.toml`).
   - Existing `voice_recordings.codes_path` values remain intact in SQLite for prior schema queries.
