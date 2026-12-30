# Drama3 Studio — Stitch UI Fidelity & Full Multilingual Revision Report

## 1. Exact Root Causes of Previous English-Only Behavior

Audit of the entire request pipeline (`ui/` -> Rust Axum API -> SQLite -> JSONL `engine-client` -> `engine_host/worker.py` -> `Drama3ProductionAdapter` -> `models/drama-3/tokenizer.json`) found three concrete causes:

1. **Implicit Locale / Stream Encoding Risk on Subprocess Spawn:**
   `engine_host/worker.py` did not call `reconfigure(encoding="utf-8")` on `sys.stdin`, `sys.stdout`, or `sys.stderr` before redirecting stdout, and `server/crates/engine-client/src/lib.rs` did not pin `PYTHONIOENCODING=utf-8` and `LC_ALL=C.UTF-8` when spawning the Python worker from a desktop GUI environment.
2. **Hardcoded `"en"` Defaults in API, SQLite Schema & UI Controls:**
   `server/crates/api/src/voices_characters.rs` defaulted character/voice `language` fields to `"en"` via `default_lang()`, `server/crates/api/src/store.rs` seeded `builtin_speaker_0` with `language = 'en'` and omitted a `language` column on `generation_jobs`, and the initial `ui/` prototype neither exposed an `"auto"` + 83-language Speech Language selector nor passed `language` on `/v1/audio/speech`.
3. **Lack of Script-Agnostic RTL & Multi-Locale UI Support:**
   The initial pre-Stitch UI only offered LTR English chrome without `dir="rtl"` logical layout mirroring (`ar`) or localization (`en` / `ar` / `fr`). Meanwhile, `models/drama-3/tokenizer.json` and `Drama3Engine.build_prompt_rows()` already tokenized arbitrary UTF-8 Unicode natively with zero English-only filters.

---

## 2. Files Changed & Created

### Backend & Worker
- `engine_host/worker.py` — Explicit UTF-8 stream `.reconfigure()` and CPU-only `tts.inspect_prompt` handler.
- `engine_host/drama3_adapter.py` — Added `inspect_prompt(text)` tokenizer verification helper and multilingual capability notes (no unsupported engine `language` kwarg added).
- `server/crates/engine-client/src/lib.rs` — Pinned `PYTHONIOENCODING=utf-8` and `LC_ALL=C.UTF-8` on Python worker spawn.
- `server/crates/api/src/store.rs` — Schema v3 (`multilingual_auto_defaults`): defaults `builtin_speaker_0` to `'auto'` and persists `language` on `generation_jobs`.
- `server/crates/api/src/voices_characters.rs` — Changed `default_lang()` from `"en"` to `"auto"`.
- `server/crates/api/src/lib.rs` & `server/openapi.json` — Added optional informational `language` field (`"auto"` default) on `SpeechRequest` / `JobStatusSnapshot`, loopback `CorsLayer`, and `GET /v1/jobs`.
- `server/crates/desktop/Cargo.toml` & `server/crates/desktop/src/main.rs` — Fixed Tauri 2 Tokio runtime `.enter()` scope and embedded `custom-protocol` UI bundle build.

### Google Stitch Frontend (`ui/`)
- `ui/package.json`, `ui/tailwind.config.cjs`, `ui/postcss.config.cjs`, `ui/src/app.css` — Exact Stitch color palette (`#0E0E13`, `#131318`, `#1B1B20`, `#603CE2`, `#CABEFF`), spacing, radii, typography, and dark `<select>` scheme.
- `ui/src/lib/i18n.ts` — Localization tables and `dir="ltr" | "rtl"` switching for `en` (English), `ar` (العربية RTL), and `fr` (Français); UI locale switching never alters synthesis prompt text.
- `ui/src/lib/languages.ts` & `ui/src/components/LanguageSelector.svelte` — Searchable 83-language selector (`"auto"` default) and non-mutating script summary indicator.
- `ui/src/lib/types.ts` & `ui/src/lib/api.ts` — Updated types and async `/v1/audio/speech` `language` field.
- `ui/src/App.svelte` & `ui/src/components/StitchIcon.svelte` — Stitch `240px` sidebar + `52px` topbar shell with RTL logical borders (`border-e`, `ps-*`, `pe-*`) and locale toggle (`EN | عربي | FR`).
- All 8 Stitch functional views backed by live `127.0.0.1:8765` API calls:
  - `ui/src/components/DashboardView.svelte`
  - `ui/src/components/GenerateAudioView.svelte` (standalone single-voice TTS)
  - `ui/src/components/VoiceLibraryView.svelte`
  - `ui/src/components/VoiceCloningWizardView.svelte` (4-step consent-gated DAC reference flow)
  - `ui/src/components/CharacterManagerView.svelte` (master-detail CRUD + linked voice)
  - `ui/src/components/StudioDialogueEditorView.svelte` (separate 3-pane dialogue editor + audio dock)
  - `ui/src/components/GenerationHistoryView.svelte`
  - `ui/src/components/SettingsView.svelte`

### Verification Tests & Artifacts
- `server/tests/verify_multilingual.py` — Automated 8-case Unicode API/worker/DB suite + 5 real GPU WAV tests (`server/tests/multilingual_results.json`, `server/tests/multilingual_outputs/*.wav`).
- `server/tests/verify_stitch_desktop.py` — Automated X11 Tauri 2 desktop launcher, bilingual synthesis, screenshot capture across all screens (`server/screenshots/stitch_*.png`), and close cleanup check (`server/tests/stitch_desktop_results.json`).

---

## 3. Protected Production Integrity Verification

Verified via `sha256sum` after all builds and tests:

| Protected File | Verified SHA-256 |
|---|---|
| `src/drama3_optimized_engine.py` | `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` (unchanged) |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` (unchanged) |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` (unchanged) |

---

## 4. Multilingual API & Tokenizer Acceptance Results (`verify_multilingual.py`)

All 8 required Unicode cases passed end-to-end across:
1. Direct Python JSONL worker (`tts.inspect_prompt` via `models/drama-3/tokenizer.json`, exact decoded roundtrip = `true`).
2. `POST /v1/audio/speech` (`202 Accepted`, zero English-only validation errors).
3. Raw SQLite (`generation_jobs.input_text`) exact UTF-8 string preservation (`<|speaker:0|> ` + untouched user text).
4. Multilingual Character CRUD (`"نور - Nour (テスト)"` + Arabic `[هادئ]` default instructions created with HTTP `201` and verified verbatim).

| Case ID | Hint | UTF-8 Bytes | Tokens | Tokenizer Roundtrip | API & SQLite Preserved |
|---|---|---:|---:|:---:|:---:|
| `arabic` | `ar` | 117 | 22 | Yes | Yes (`202`) |
| `french` | `fr` | 89 | 20 | Yes | Yes (`202`) |
| `english` | `en` | 62 | 13 | Yes | Yes (`202`) |
| `chinese` | `zh` | 63 | 14 | Yes | Yes (`202`) |
| `japanese` | `ja` | 81 | 13 | Yes | Yes (`202`) |
| `mixed_ar_en` | `auto` | 93 | 20 | Yes | Yes (`202`) |
| `arabic_inline_cues` | `ar` | 137 | 27 | Yes | Yes (`202`) |
| `long_multilingual` | `auto` | 421 | 80 | Yes | Yes (`202`) |

---

## 5. Real GPU Audio Generation Results (`max_new_frames=24`, `seed=42`, `44.1 kHz` Mono WAV)

| Case ID | Language Hint | E2E (s) | WAV Bytes | Duration (s) | Peak | Valid Non-Silent |
|---|---|---:|---:|---:|---:|:---:|
| `arabic` | `ar` | 36.45 | 98,348 | 1.115 | 0.614 | Yes |
| `french` | `fr` | 35.80 | 98,348 | 1.115 | 0.899 | Yes |
| `japanese` | `ja` | 35.10 | 98,348 | 1.115 | 0.718 | Yes |
| `mixed_ar_en` | `auto` | 35.65 | 98,348 | 1.115 | 0.531 | Yes |
| `arabic_inline_cues` | `ar` | 37.05 | 98,348 | 1.115 | 0.954 | Yes |

*Verification scope note:* Above runs establish valid 44.1 kHz non-silent PCM WAV output without Unicode/UTF-8 errors across those 5 tested cases (plus bilingual desktop test `job-aebba285-cf85-4185-a1ee-4dc257ea605a`, 18 frames, `0.8359s`). Perceptual pronunciation fidelity across all 83 advertised Drama 3 languages has not been exhaustively evaluated.

---

## 6. Native Stitch Desktop & Localization Screenshots (`verify_stitch_desktop.py`)

Verified live native X11 Tauri 2 window (`1440x900`) connecting to embedded `127.0.0.1:8765`, live bilingual job completion (`completed`, 18 frames), and clean process teardown (`window_close_returncode = 0`, `embedded_api_stopped_on_close = true`, `zero_orphan_workers_on_close = true`):

- `server/screenshots/stitch_01_dashboard.png`
- `server/screenshots/stitch_02_generate_audio.png`
- `server/screenshots/stitch_03_voice_library.png`
- `server/screenshots/stitch_04_voice_cloning.png`
- `server/screenshots/stitch_05_characters.png`
- `server/screenshots/stitch_06_studio_dialogue.png`
- `server/screenshots/stitch_07_history.png`
- `server/screenshots/stitch_08_settings.png`
- `server/screenshots/stitch_09_arabic_rtl_generate.png` (sidebar & layout cleanly mirrored RTL, Arabic UI strings, `"Hello world!"` prompt untouched)
- `server/screenshots/stitch_10_french_ui.png` (French UI strings cleanly localized, `"Hello world!"` prompt untouched)

---

## 7. Remaining Limitations

1. **Acoustic Perceptual Verification Scope:** 5 representative scripts were synthesized to real WAV on RTX 3050 (`arabic`, `french`, `japanese`, `mixed_ar_en`, `arabic_inline_cues`), and 8 were verified end-to-end for Unicode acceptance; human listening quality across all 83 Drama 3 languages is not claimed.
2. **Engine Language Parameter:** Drama 3 inference runs strictly via `PromotedDrama3Engine.generate()` without a forced language token; the `language` selector acts as metadata/organization and never overrides model tokenization.
3. **Inline Emotion/Speaker Tag Accuracy:** Prompt `[bracket]` cues in English, Arabic, French, etc. and `<|speaker:N|>` tags pass verbatim to the model; acoustic expressiveness depends solely on the underlying checkpoint.
4. **Sequential Execution & Cancellation Granularity:** Single-GPU serialization (~35s/run on 4 GiB VRAM) means multi-segment Studio scripts execute sequentially in the FIFO queue; cancellation checks occur at cooperative layer/frame boundaries.
