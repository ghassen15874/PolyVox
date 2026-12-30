# Drama3 — Voice & Character Management API Documentation & Implementation Report

## 1. Architecture Summary

**Voice Identity** and **Character Identity** are separated cleanly in SQLite (`WAL` mode) and HTTP endpoints:

- **Voice Identity (`voice_profiles`, `voice_recordings`, `voice_consent_records`):** Stores acoustic identity metadata (`language`, `gender`, `age_group`, `style_tags`, `speaker_tag`, favorites, usage counts), reference audio SHA-256 + transcripts + cached 10-codebook DAC `.codes.pt` tensors under application-managed storage (`<data_dir>/voices/<voice_id>/`), and mandatory consent attestation (`owner_type` in `self | explicit_written_permission | public_domain`, `rights_holder`, `attestation_ok = 1`).
- **Character Identity (`character_profiles`):** Stores story persona metadata (`name`, `description`, `language`, `default_instructions`, `settings`, `avatar_color`) and links optionally to a voice via `voice_profile_id` (`REFERENCES voice_profiles(id) ON DELETE SET NULL`). Deleting a voice clears `voice_profile_id` cleanly without losing character profiles; deleting a character preserves the linked voice profile.
- **Single-GPU Scheduling & Storage Safety:** Reference DAC encoding (`POST /v1/audio/voice-clone`, `POST /v1/voices/{id}/reference`) runs through the same single-GPU FIFO queue (`QueuedTask::EncodeReference`) and Linux PSI memory-pressure guard as `POST /v1/audio/speech`.

## 2. SQLite Schema & Migration (`server/crates/api/src/store.rs`)

- **Migrations (`schema_migrations`):**
  - Version `1`: Phase 1A initial `voice_profiles` and `generation_jobs`.
  - Version `2`: Idempotent `ALTER TABLE` upgrades adding `gender`, `age_group`, `style_tags_json`, `is_favorite`, `last_used_at`, `use_count`, `updated_at` on `voice_profiles` and `character_id` on `generation_jobs`, plus `voice_recordings`, `voice_consent_records`, and `character_profiles`.
  - Seeds protected default system voice `builtin_speaker_0` (`<|speaker:0|>`).

## 3. API Endpoints (`server/openapi.json` v0.2.0)

### Voices & Cloning
- `GET /v1/voices` — List/filter (`language`, `gender`, `origin`, `favorite`, `tag`, `q`).
- `POST /v1/voices` — Create custom speaker-tag prompt voice (`origin="custom_preset"`, no raw filesystem paths accepted).
- `GET /v1/voices/{id}` — Inspect profile, primary recording summary (no host filesystem path leaked), and consent record.
- `PATCH /v1/voices/{id}` — Update voice metadata, tags, `is_favorite`, or `speaker_tag`.
- `DELETE /v1/voices/{id}` — Delete non-system voice, cascade recordings & consent, set linked characters' `voice_profile_id = NULL`, and delete `<data_dir>/voices/{id}/` (`409` on `builtin_speaker_0`).
- `GET /v1/voices/{id}/preview` — Stream stored reference audio (`audio/wav`, `audio/flac`, `audio/ogg`).
- `POST /v1/audio/voice-clone` — Multipart upload (`audio_file`, `voice_name`, `ref_text`, `consent_attested=true`, `owner_type`, `rights_holder`, optional `consent_notes`, metadata). Validates audio size (`128 B .. 32 MiB`), MIME type, container magic header (`RIFF/WAVE`, `fLaC`, `OggS`), and Python `soundfile` readability/finiteness/duration (`[0.2s, 60.0s]`) before committing atomically to SQLite and `<data_dir>/voices/<voice_id>/`. Rolls back staged files on any failure.
- `POST /v1/voices/{id}/reference` — Multipart upload replacing primary reference recording and consent attestation on an existing non-system voice.

### Characters
- `GET /v1/characters` — List/filter (`voice_profile_id`, `language`, `q`).
- `POST /v1/characters` — Create character profile with validated `voice_profile_id`, `settings`, `default_instructions`, and `avatar_color`.
- `GET /v1/characters/{id}` — Retrieve character and resolved `linked_voice` summary.
- `PATCH /v1/characters/{id}` — Update character fields or link/unlink `voice_profile_id`.
- `DELETE /v1/characters/{id}` — Delete character without touching its linked voice.

### Speech Integration (`POST /v1/audio/speech`)
- Accepts `voice` / `voice_id` and `character_id` / `character` (with optional `apply_character_defaults`, default `true`).
- Resolves character -> linked `voice_profile_id`, applies omitted `temperature`/`top_p`/`top_k`/`max_new_frames` from character settings, composes speaker tag and `default_instructions` cleanly, preserves inline `[emotion]` and `<|speaker:N|>` tags without claiming unverified perceptual accuracy, verifies `has_valid_consent` before reference synthesis, enforces `data_dir` path containment on any inline `reference` path, and increments `voice_profiles.use_count` upon completion.

## 4. Verification Summary (`server/tests/verify_voice_character_api.py`)

Verified cleanly against live Rust + Python GPU runtime (`server/tests/voice_character_acceptance_results.json`):
1. **Legacy DB Migration & OpenAPI 0.2.0:** Phase 1A tables migrated cleanly to v2 schema; `/openapi.json` returned v0.2.0.
2. **Consent & Audio Validation:** `consent_attested=false` rejected (`403 consent_required`); bad `owner_type`, `text/plain` masquerade, corrupt `RIFF/WAVE` bytes, and `< 0.2s` WAV all rejected (`400 validation_error`) with **zero leaked storage directories**.
3. **Live Cloning & Preview:** Uploaded WAV stored under managed path, DAC-encoded (`codes_cached=true`), committed atomically with consent record (`201 Created`), and streamed byte-identically from `/v1/voices/{id}/preview`.
4. **Voice & Character CRUD + Identity Separation:** Metadata edits, filtering, `builtin_speaker_0` deletion guard (`409`), character linking/unlinking on voice deletion (`voice_profile_id=None`, character preserved), and non-cascading character deletion verified.
5. **Security & Character Speech Generation:** Traversal path `/etc/passwd` rejected (`400 validation_error`); `POST /v1/audio/speech` with `character_id` completed `12` frames using linked cloned voice, composing `[calm] [whisper] System check.` and incrementing `use_count` to `1`.
6. **Protected Files Unchanged (`sha256sum`):**
   - `src/drama3_optimized_engine.py`: `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`
   - `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
   - `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`
