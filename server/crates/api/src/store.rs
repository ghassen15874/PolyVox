//! SQLite WAL metadata store & migrations for Voice Profiles, Recordings, Consent, Characters, and Jobs.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

pub const ALL_SUPPORTED_ENGINES: [&str; 4] = ["drama-3", "moss-tts-v1.5", "fish-s2-pro", "drama-3-q4"];

pub fn engine_profile_ext(engine_id: &str) -> &'static str {
    match engine_id {
        "moss-tts-v1.5" => "moss.npy",
        "fish-s2-pro" => "s2voice",
        "drama-3-q4" => "q4.codes.pt",
        _ => "codes.pt",
    }
}

pub fn engine_profile_format(engine_id: &str) -> &'static str {
    match engine_id {
        "moss-tts-v1.5" => ".moss.npy",
        "fish-s2-pro" => ".s2voice",
        "drama-3-q4" => ".q4.codes.pt",
        _ => ".codes.pt",
    }
}

fn now_unix_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceRecordingSummary {
    pub id: String,
    pub transcript: String,
    pub audio_sha256: String,
    pub duration_s: f64,
    pub sample_rate: i64,
    pub codes_cached: bool,
    pub is_primary: bool,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceConsentRecord {
    pub id: String,
    pub voice_id: String,
    pub owner_type: String,
    pub rights_holder: String,
    pub attestation_ok: bool,
    pub notes: String,
    pub attested_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceEngineProfile {
    pub id: String,
    pub voice_identity_id: String,
    pub recording_id: Option<String>,
    pub engine_id: String,
    pub profile_format: String,
    pub status: String,
    pub profile_cached: bool,
    pub error_message: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceProfile {
    pub id: String,
    pub voice_identity_id: String,
    pub name: String,
    pub description: String,
    pub origin: String,
    pub model_id: String,
    pub available_engines: Vec<String>,
    pub engine_profiles: Vec<VoiceEngineProfile>,
    pub language: String,
    pub gender: String,
    pub age_group: String,
    pub style_tags: Vec<String>,
    pub speaker_tag: Option<String>,
    pub is_favorite: bool,
    pub last_used_at: Option<i64>,
    pub use_count: i64,
    pub has_reference: bool,
    pub preview_url: Option<String>,
    pub primary_recording: Option<VoiceRecordingSummary>,
    pub consent: Option<VoiceConsentRecord>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone)]
pub struct VoiceRuntimeTarget {
    pub id: String,
    pub voice_identity_id: String,
    pub name: String,
    pub origin: String,
    pub model_id: String,
    pub available_engines: Vec<String>,
    pub speaker_tag: Option<String>,
    pub recording_id: Option<String>,
    pub audio_path: Option<String>,
    pub codes_path: Option<String>,
    pub transcript: Option<String>,
    pub engine_profile_id: Option<String>,
    pub engine_profile_status: Option<String>,
    pub engine_profile_path: Option<String>,
    pub has_valid_consent: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VoiceListFilter {
    pub model_id: Option<String>,
    pub language: Option<String>,
    pub gender: Option<String>,
    pub origin: Option<String>,
    pub favorite: Option<bool>,
    pub query: Option<String>,
    pub tag: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct PatchVoiceInput {
    pub name: Option<String>,
    pub description: Option<String>,
    pub language: Option<String>,
    pub gender: Option<String>,
    pub age_group: Option<String>,
    pub style_tags: Option<Vec<String>>,
    pub is_favorite: Option<bool>,
    pub speaker_tag: Option<Option<String>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LinkedVoiceSummary {
    pub id: String,
    pub voice_identity_id: String,
    pub name: String,
    pub origin: String,
    pub model_id: String,
    pub available_engines: Vec<String>,
    pub has_reference: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CharacterProfile {
    pub id: String,
    pub name: String,
    pub description: String,
    pub voice_profile_id: Option<String>,
    pub linked_voice: Option<LinkedVoiceSummary>,
    pub language: String,
    pub default_instructions: String,
    pub settings: Value,
    pub avatar_color: String,
    pub avatar_url: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default)]
pub struct CharacterListFilter {
    pub voice_profile_id: Option<String>,
    pub language: Option<String>,
    pub query: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CharacterSettings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_frames: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PersistedJobRecord {
    pub id: String,
    pub status: String,
    pub model_id: String,
    pub voice_id: Option<String>,
    pub character_id: Option<String>,
    pub language: String,
    pub input_text: String,
    pub seed: Option<i64>,
    pub max_new_frames: i64,
    pub temperature: f64,
    pub top_p: f64,
    pub wav_path: Option<String>,
    pub wav_sha256: Option<String>,
    pub sample_rate: Option<i64>,
    pub duration_s: Option<f64>,
    pub generated_frames: Option<i64>,
    pub natural_eos: Option<bool>,
    pub total_e2e_s: Option<f64>,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PersistedModelDownload {
    pub model_id: String,
    pub source_repo: String,
    pub revision: String,
    pub target_dir: String,
    pub status: String,
    pub downloaded_bytes: i64,
    pub total_bytes: i64,
    pub files_done: i64,
    pub files_total: i64,
    pub current_file: String,
    pub speed_bps: f64,
    pub error_message: Option<String>,
    pub updated_at: i64,
}

pub enum StoreError {
    Validation(String),
    NotFound(String),
    Conflict(String),
    Internal(String),
}

impl StoreError {
    pub fn into_tuple(self) -> (String, String) {
        match self {
            Self::Validation(m) => ("validation_error".into(), m),
            Self::NotFound(m) => ("not_found".into(), m),
            Self::Conflict(m) => ("conflict".into(), m),
            Self::Internal(m) => ("internal".into(), m),
        }
    }
}

pub struct SqliteStore {
    conn: Mutex<Connection>,
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>, String> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| format!("PRAGMA table_info({table}) failed: {e}"))?;
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| format!("PRAGMA query failed: {e}"))?;
    let mut cols = HashSet::new();
    for r in rows {
        cols.insert(r.map_err(|e| format!("Column read error: {e}"))?);
    }
    Ok(cols)
}

fn ensure_column(conn: &Connection, table: &str, col: &str, sql_def: &str) -> Result<(), String> {
    let cols = table_columns(conn, table)?;
    if !cols.contains(col) {
        conn.execute(&format!("ALTER TABLE {table} ADD COLUMN {col} {sql_def}"), [])
            .map_err(|e| format!("ALTER TABLE {table} ADD COLUMN {col} failed: {e}"))?;
    }
    Ok(())
}

impl SqliteStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating SQLite directory {}: {e}", parent.display()))?;
        }
        let conn = Connection::open(db_path)
            .map_err(|e| format!("Failed opening SQLite database {}: {e}", db_path.display()))?;

        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    INTEGER PRIMARY KEY,
                name       TEXT NOT NULL,
                applied_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS voice_profiles (
                id              TEXT PRIMARY KEY,
                name            TEXT NOT NULL,
                description     TEXT NOT NULL DEFAULT '',
                origin          TEXT NOT NULL,
                model_id        TEXT NOT NULL DEFAULT 'drama-3',
                language        TEXT NOT NULL DEFAULT 'en',
                gender          TEXT NOT NULL DEFAULT 'unspecified',
                age_group       TEXT NOT NULL DEFAULT 'adult',
                style_tags_json TEXT NOT NULL DEFAULT '[]',
                speaker_tag     TEXT,
                ref_audio_path  TEXT,
                ref_codes_path  TEXT,
                ref_text        TEXT,
                is_favorite     INTEGER NOT NULL DEFAULT 0,
                last_used_at    INTEGER,
                use_count       INTEGER NOT NULL DEFAULT 0,
                created_at      INTEGER NOT NULL,
                updated_at      INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS voice_recordings (
                id              TEXT PRIMARY KEY,
                voice_id        TEXT NOT NULL REFERENCES voice_profiles(id) ON DELETE CASCADE,
                audio_path      TEXT NOT NULL,
                audio_sha256    TEXT NOT NULL,
                transcript      TEXT NOT NULL,
                duration_s      REAL NOT NULL,
                sample_rate     INTEGER NOT NULL DEFAULT 44100,
                codes_path      TEXT,
                is_primary      INTEGER NOT NULL DEFAULT 1,
                created_at      INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS voice_consent_records (
                id              TEXT PRIMARY KEY,
                voice_id        TEXT NOT NULL UNIQUE REFERENCES voice_profiles(id) ON DELETE CASCADE,
                owner_type      TEXT NOT NULL CHECK (owner_type IN ('self', 'explicit_written_permission', 'public_domain')),
                rights_holder   TEXT NOT NULL,
                attestation_ok  INTEGER NOT NULL CHECK (attestation_ok = 1),
                notes           TEXT NOT NULL DEFAULT '',
                attested_at     INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS voice_engine_profiles (
                id             TEXT PRIMARY KEY,
                voice_id       TEXT NOT NULL REFERENCES voice_profiles(id) ON DELETE CASCADE,
                recording_id   TEXT REFERENCES voice_recordings(id) ON DELETE CASCADE,
                engine_id      TEXT NOT NULL,
                profile_path   TEXT,
                profile_format TEXT NOT NULL,
                status         TEXT NOT NULL DEFAULT 'not_generated' CHECK (status IN ('ready', 'not_generated', 'generating', 'failed')),
                error_message  TEXT,
                created_at     INTEGER NOT NULL,
                updated_at     INTEGER NOT NULL,
                UNIQUE(voice_id, engine_id)
            );

            CREATE TABLE IF NOT EXISTS character_profiles (
                id                   TEXT PRIMARY KEY,
                name                 TEXT NOT NULL,
                description          TEXT NOT NULL DEFAULT '',
                voice_profile_id     TEXT REFERENCES voice_profiles(id) ON DELETE SET NULL,
                language             TEXT NOT NULL DEFAULT 'auto',
                default_instructions TEXT NOT NULL DEFAULT '',
                settings_json        TEXT NOT NULL DEFAULT '{}',
                avatar_color         TEXT NOT NULL DEFAULT '#4F46E5',
                avatar_image_path    TEXT,
                created_at           INTEGER NOT NULL,
                updated_at           INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS generation_jobs (
                id               TEXT PRIMARY KEY,
                status           TEXT NOT NULL,
                model_id         TEXT NOT NULL,
                voice_id         TEXT,
                character_id     TEXT,
                language         TEXT NOT NULL DEFAULT 'auto',
                input_text       TEXT NOT NULL,
                seed             INTEGER,
                max_new_frames   INTEGER NOT NULL,
                temperature      REAL NOT NULL,
                top_p            REAL NOT NULL,
                wav_path         TEXT,
                wav_sha256       TEXT,
                sample_rate      INTEGER,
                duration_s       REAL,
                generated_frames INTEGER,
                natural_eos      INTEGER,
                total_e2e_s      REAL,
                error_code       TEXT,
                error_message    TEXT,
                created_at       INTEGER NOT NULL,
                updated_at       INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_downloads (
                model_id         TEXT PRIMARY KEY,
                source_repo      TEXT NOT NULL,
                revision         TEXT NOT NULL DEFAULT 'main',
                target_dir       TEXT NOT NULL,
                status           TEXT NOT NULL DEFAULT 'idle',
                downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                total_bytes      INTEGER NOT NULL DEFAULT 0,
                files_done       INTEGER NOT NULL DEFAULT 0,
                files_total      INTEGER NOT NULL DEFAULT 0,
                current_file     TEXT NOT NULL DEFAULT '',
                speed_bps        REAL NOT NULL DEFAULT 0.0,
                error_message    TEXT,
                updated_at       INTEGER NOT NULL
            );
            ",
        )
        .map_err(|e| format!("SQLite schema setup failed: {e}"))?;

        // Idempotent upgrades from earlier Phase 1A databases.
        ensure_column(&conn, "voice_profiles", "gender", "TEXT NOT NULL DEFAULT 'unspecified'")?;
        ensure_column(&conn, "voice_profiles", "age_group", "TEXT NOT NULL DEFAULT 'adult'")?;
        ensure_column(&conn, "voice_profiles", "style_tags_json", "TEXT NOT NULL DEFAULT '[]'")?;
        ensure_column(&conn, "voice_profiles", "is_favorite", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "voice_profiles", "last_used_at", "INTEGER")?;
        ensure_column(&conn, "voice_profiles", "use_count", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "voice_profiles", "updated_at", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "generation_jobs", "character_id", "TEXT")?;
        ensure_column(&conn, "generation_jobs", "language", "TEXT NOT NULL DEFAULT 'auto'")?;
        ensure_column(&conn, "character_profiles", "avatar_image_path", "TEXT")?;

        let now = now_unix_s();
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![1, "phase1a_initial_voices_and_jobs", now],
        )
        .map_err(|e| format!("Failed recording migration v1: {e}"))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![2, "voice_recordings_consent_and_characters", now],
        )
        .map_err(|e| format!("Failed recording migration v2: {e}"))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![3, "multilingual_auto_defaults", now],
        )
        .map_err(|e| format!("Failed recording migration v3: {e}"))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![4, "character_avatar_images", now],
        )
        .map_err(|e| format!("Failed recording migration v4: {e}"))?;

        conn.execute(
            "UPDATE voice_profiles SET updated_at = created_at WHERE updated_at = 0",
            [],
        )
        .map_err(|e| format!("Failed backfilling updated_at: {e}"))?;

        conn.execute(
            "UPDATE voice_profiles SET language = 'auto' WHERE id = 'builtin_speaker_0' AND language = 'en'",
            [],
        )
        .map_err(|e| format!("Failed updating builtin_speaker_0 language to auto: {e}"))?;

        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![5, "s2_pro_second_engine_builtin_voice", now],
        )
        .map_err(|e| format!("Failed recording migration v5: {e}"))?;

        conn.execute(
            "
            INSERT OR IGNORE INTO voice_profiles
                (id, name, description, origin, model_id, language, gender, age_group, style_tags_json, speaker_tag, is_favorite, use_count, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, ?11, ?12)
            ",
            params![
                "builtin_speaker_0",
                "Drama 3 Default",
                "Default built-in Drama 3 zero-shot multilingual prompt identity (<|speaker:0|>)",
                "builtin_prompt",
                "drama-3",
                "auto",
                "unspecified",
                "adult",
                "[\"default\",\"multilingual\",\"zero_shot\"]",
                "<|speaker:0|>",
                now,
                now
            ],
        )
        .map_err(|e| format!("Failed seeding default voice: {e}"))?;

        conn.execute(
            "
            INSERT OR IGNORE INTO voice_profiles
                (id, name, description, origin, model_id, language, gender, age_group, style_tags_json, speaker_tag, is_favorite, use_count, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, ?11, ?12)
            ",
            params![
                "builtin_s2_default",
                "S2-Pro Default (Research Only)",
                "Built-in Fish Audio S2-Pro zero-shot prompt identity (non-commercial research license)",
                "builtin_prompt",
                "fish-s2-pro",
                "auto",
                "unspecified",
                "adult",
                "[\"default\",\"s2_pro\",\"research_only\"]",
                Option::<String>::None,
                now,
                now
            ],
        )
        .map_err(|e| format!("Failed seeding S2-Pro default voice: {e}"))?;

        conn.execute(
            "
            INSERT OR IGNORE INTO voice_profiles
                (id, name, description, origin, model_id, language, gender, age_group, style_tags_json, speaker_tag, is_favorite, use_count, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, ?11, ?12)
            ",
            params![
                "builtin_moss_default",
                "MOSS-TTS v1.5 Default",
                "Built-in OpenMOSS MOSS-TTS v1.5 Delay 8B default voice identity (Apache-2.0)",
                "builtin_prompt",
                "moss-tts-v1.5",
                "auto",
                "unspecified",
                "adult",
                "[\"default\",\"moss_v15\",\"multilingual\"]",
                Option::<String>::None,
                now,
                now
            ],
        )
        .map_err(|e| format!("Failed seeding MOSS default voice: {e}"))?;

        conn.execute(
            "
            INSERT OR IGNORE INTO voice_profiles
                (id, name, description, origin, model_id, language, gender, age_group, style_tags_json, speaker_tag, is_favorite, use_count, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, ?11, ?12)
            ",
            params![
                "builtin_drama3_q4_default",
                "Drama 3 Q4 Default",
                "Default built-in Drama 3 W4A16 Q4 (e6_safe_800) zero-shot multilingual identity (<|speaker:0|>)",
                "builtin_prompt",
                "drama-3-q4",
                "auto",
                "unspecified",
                "adult",
                "[\"default\",\"q4_w4a16\",\"e6_safe_800\",\"multilingual\"]",
                "<|speaker:0|>",
                now,
                now
            ],
        )
        .map_err(|e| format!("Failed seeding Drama 3 Q4 default voice: {e}"))?;

        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![6, "unified_voice_identity_and_engine_profiles", now],
        )
        .map_err(|e| format!("Failed recording migration v6: {e}"))?;

        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![7, "moss_tts_v15_unified_voice_import", now],
        )
        .map_err(|e| format!("Failed recording migration v7: {e}"))?;

        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![8, "drama3_q4_unified_voice_slot", now],
        )
        .map_err(|e| format!("Failed recording migration v8: {e}"))?;

        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![9, "resumable_model_downloads", now],
        )
        .map_err(|e| format!("Failed recording migration v9: {e}"))?;

        let _ = conn.execute(
            "DELETE FROM voice_profiles WHERE id = 'builtin_fallback_default' OR model_id = 'fallback-tts'",
            [],
        );
        let _ = conn.execute(
            "DELETE FROM voice_engine_profiles WHERE engine_id = 'fallback-tts'",
            [],
        );
        let _ = conn.execute(
            "DELETE FROM model_downloads WHERE model_id = 'fallback-tts'",
            [],
        );

        conn.execute(
            "UPDATE model_downloads SET status = 'paused', speed_bps = 0.0, updated_at = ?1 WHERE status IN ('downloading', 'queued')",
            params![now],
        )
        .map_err(|e| format!("Failed recovering interrupted model downloads: {e}"))?;

        Self::migrate_unified_voice_profiles(&conn, now)?;

        // Backfill last_used_at / updated_at from completed or historical generation jobs so recent lists stay accurate.
        let _ = conn.execute(
            "UPDATE voice_profiles
             SET last_used_at = COALESCE(
                 (SELECT MAX(created_at) FROM generation_jobs WHERE generation_jobs.voice_id = voice_profiles.id),
                 last_used_at
             ),
             use_count = MAX(
                 use_count,
                 (SELECT COUNT(*) FROM generation_jobs WHERE generation_jobs.voice_id = voice_profiles.id)
             )",
            [],
        );
        let _ = conn.execute(
            "UPDATE character_profiles
             SET updated_at = MAX(
                 updated_at,
                 COALESCE((SELECT MAX(created_at) FROM generation_jobs WHERE generation_jobs.character_id = character_profiles.id), 0)
             )",
            [],
        );

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn migrate_unified_voice_profiles(conn: &Connection, now: i64) -> Result<(), String> {
        // Recover any interrupted 'generating' status left behind by an unclean exit.
        conn.execute(
            "UPDATE voice_engine_profiles
             SET status = CASE WHEN profile_path IS NOT NULL AND profile_path != '' THEN 'ready' ELSE 'not_generated' END,
                 error_message = NULL,
                 updated_at = ?1
             WHERE status = 'generating'",
            params![now],
        )
        .map_err(|e| format!("Failed recovering stale generating profiles: {e}"))?;

        // Backfill unified voice_engine_profiles for any cloned / reference-backed voice identities.
        let mut stmt = conn
            .prepare(
                "SELECT vp.id, vp.origin, vp.model_id, vp.created_at
                 FROM voice_profiles vp
                 WHERE vp.origin = 'cloned'
                    OR EXISTS (SELECT 1 FROM voice_recordings vr WHERE vr.voice_id = vp.id)",
            )
            .map_err(|e| format!("Migration v6 select voices failed: {e}"))?;

        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })
            .map_err(|e| format!("Migration v6 map failed: {e}"))?;

        let mut legacy_voices = Vec::new();
        for r in rows {
            legacy_voices.push(r.map_err(|e| format!("Migration v6 row error: {e}"))?);
        }

        for (voice_id, _origin, orig_model_id, created_at) in legacy_voices {
            if matches!(
                voice_id.as_str(),
                "builtin_speaker_0" | "builtin_s2_default" | "builtin_moss_default" | "builtin_drama3_q4_default"
            ) {
                continue;
            }
            let rec = Self::fetch_primary_recording(conn, &voice_id)?;
            let (rec_id, has_source_audio, rec_codes_opt) = match rec {
                Some((ref summary, ref audio_path, ref cpath_opt)) => {
                    (Some(summary.id.clone()), !audio_path.is_empty() && Path::new(audio_path).exists(), cpath_opt.clone())
                }
                None => (None, false, None),
            };

            if let Some(cp) = rec_codes_opt {
                let detected_engine = if cp.ends_with(".moss.npy") {
                    "moss-tts-v1.5"
                } else if cp.ends_with(".s2voice") {
                    "fish-s2-pro"
                } else if cp.ends_with(".q4.codes.pt") {
                    "drama-3-q4"
                } else if cp.ends_with(".codes.pt") || cp.ends_with(".pt") {
                    "drama-3"
                } else if matches!(orig_model_id.as_str(), "moss-tts-v1.5" | "fish-s2-pro" | "drama-3-q4") {
                    orig_model_id.as_str()
                } else {
                    "drama-3"
                };
                let exists = Path::new(&cp).exists();
                let status = if exists { "ready" } else { "not_generated" };
                let stored_path = if exists { Some(cp.as_str()) } else { None };
                let vep_id = format!("vep_{}", Uuid::new_v4().simple());
                conn.execute(
                    "INSERT OR IGNORE INTO voice_engine_profiles
                        (id, voice_id, recording_id, engine_id, profile_path, profile_format, status, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        vep_id,
                        voice_id,
                        rec_id,
                        detected_engine,
                        stored_path,
                        engine_profile_format(detected_engine),
                        status,
                        created_at,
                        now
                    ],
                )
                .map_err(|e| format!("Migration v7 insert primary engine profile failed: {e}"))?;
            }

            // Ensure MOSS-TTS v1.5, DRAMA3, and S2-Pro slots exist for every reference-backed voice identity.
            let default_slot_status = if has_source_audio { "not_generated" } else { "missing_reference" };
            for engine_id in ALL_SUPPORTED_ENGINES {
                let vep_id = format!("vep_{}", Uuid::new_v4().simple());
                conn.execute(
                    "INSERT OR IGNORE INTO voice_engine_profiles
                        (id, voice_id, recording_id, engine_id, profile_path, profile_format, status, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, NULL, ?5, ?6, ?7, ?8)",
                    params![
                        vep_id,
                        voice_id,
                        rec_id,
                        engine_id,
                        engine_profile_format(engine_id),
                        default_slot_status,
                        created_at,
                        now
                    ],
                )
                .map_err(|e| format!("Migration v7 ensure engine slot {engine_id} failed: {e}"))?;
            }

            // Mark unified cross-engine model_id without disturbing existing metadata or recordings.
            if orig_model_id != "unified" {
                conn.execute(
                    "UPDATE voice_profiles SET model_id = 'unified', updated_at = ?2 WHERE id = ?1",
                    params![voice_id, now],
                )
                .map_err(|e| format!("Migration v6 update voice model_id failed: {e}"))?;
            }
        }
        Ok(())
    }

    fn fetch_primary_recording(conn: &Connection, voice_id: &str) -> Result<Option<(VoiceRecordingSummary, String, Option<String>)>, String> {
        conn.query_row(
            "SELECT id, transcript, audio_sha256, duration_s, sample_rate, codes_path, is_primary, created_at, audio_path
             FROM voice_recordings
             WHERE voice_id = ?1 AND is_primary = 1
             ORDER BY created_at DESC LIMIT 1",
            params![voice_id],
            |row| {
                let codes_path: Option<String> = row.get(5)?;
                let audio_path: String = row.get(8)?;
                Ok((
                    VoiceRecordingSummary {
                        id: row.get(0)?,
                        transcript: row.get(1)?,
                        audio_sha256: row.get(2)?,
                        duration_s: row.get(3)?,
                        sample_rate: row.get(4)?,
                        codes_cached: codes_path.is_some(),
                        is_primary: row.get::<_, i64>(6)? != 0,
                        created_at: row.get(7)?,
                    },
                    audio_path,
                    codes_path,
                ))
            },
        )
        .optional()
        .map_err(|e| format!("SQLite recording lookup failed: {e}"))
    }

    fn fetch_consent(conn: &Connection, voice_id: &str) -> Result<Option<VoiceConsentRecord>, String> {
        conn.query_row(
            "SELECT id, voice_id, owner_type, rights_holder, attestation_ok, notes, attested_at
             FROM voice_consent_records WHERE voice_id = ?1",
            params![voice_id],
            |row| {
                Ok(VoiceConsentRecord {
                    id: row.get(0)?,
                    voice_id: row.get(1)?,
                    owner_type: row.get(2)?,
                    rights_holder: row.get(3)?,
                    attestation_ok: row.get::<_, i64>(4)? == 1,
                    notes: row.get(5)?,
                    attested_at: row.get(6)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("SQLite consent lookup failed: {e}"))
    }

    fn fetch_engine_profiles(
        conn: &Connection,
        voice_id: &str,
        origin: &str,
        voice_model_id: &str,
        created_at: i64,
        updated_at: i64,
    ) -> Result<(Vec<VoiceEngineProfile>, Vec<(String, Option<String>)>), String> {
        let mut stmt = conn
            .prepare(
                "SELECT id, voice_id, recording_id, engine_id, profile_path, profile_format, status, error_message, created_at, updated_at
                 FROM voice_engine_profiles
                 WHERE voice_id = ?1
                 ORDER BY CASE engine_id WHEN 'drama-3' THEN 0 WHEN 'moss-tts-v1.5' THEN 1 WHEN 'fish-s2-pro' THEN 2 WHEN 'drama-3-q4' THEN 3 ELSE 4 END, engine_id ASC",
            )
            .map_err(|e| format!("SQLite prepare engine_profiles failed: {e}"))?;

        let rows = stmt
            .query_map(params![voice_id], |row| {
                let profile_path: Option<String> = row.get(4)?;
                let db_status: String = row.get(6)?;
                let (effective_status, cached) = match db_status.as_str() {
                    "ready" => match profile_path.as_ref() {
                        Some(p) if Path::new(p).exists() => ("ready".to_string(), true),
                        _ => ("not_generated".to_string(), false),
                    },
                    other => (other.to_string(), profile_path.as_ref().is_some_and(|p| Path::new(p).exists())),
                };
                Ok((
                    VoiceEngineProfile {
                        id: row.get(0)?,
                        voice_identity_id: row.get(1)?,
                        recording_id: row.get(2)?,
                        engine_id: row.get(3)?,
                        profile_format: row.get(5)?,
                        status: effective_status,
                        profile_cached: cached,
                        error_message: row.get(7)?,
                        created_at: row.get(8)?,
                        updated_at: row.get(9)?,
                    },
                    profile_path,
                ))
            })
            .map_err(|e| format!("SQLite query engine_profiles failed: {e}"))?;

        let mut items = Vec::new();
        let mut path_pairs = Vec::new();
        for r in rows {
            let (item, path_opt) = r.map_err(|e| format!("Engine profile row error: {e}"))?;
            path_pairs.push((item.engine_id.clone(), path_opt));
            items.push(item);
        }

        if items.is_empty() && (origin == "builtin_prompt" || origin == "custom_preset") {
            let target_engines: Vec<&str> = if voice_model_id == "unified" {
                ALL_SUPPORTED_ENGINES.to_vec()
            } else {
                vec![voice_model_id]
            };
            for eid in target_engines {
                items.push(VoiceEngineProfile {
                    id: format!("vep_{voice_id}_{eid}"),
                    voice_identity_id: voice_id.to_string(),
                    recording_id: None,
                    engine_id: eid.to_string(),
                    profile_format: "prompt_tag".to_string(),
                    status: "ready".to_string(),
                    profile_cached: false,
                    error_message: None,
                    created_at,
                    updated_at,
                });
                path_pairs.push((eid.to_string(), None));
            }
        }
        Ok((items, path_pairs))
    }

    fn compute_available_engines(
        origin: &str,
        model_id: &str,
        has_reference: bool,
        engine_profiles: &[VoiceEngineProfile],
    ) -> Vec<String> {
        if origin == "cloned" || has_reference || model_id == "unified" {
            let mut engines: Vec<String> = engine_profiles
                .iter()
                .filter(|p| p.status != "missing_reference")
                .map(|p| p.engine_id.clone())
                .collect();
            for eid in ALL_SUPPORTED_ENGINES {
                let explicitly_missing = engine_profiles
                    .iter()
                    .any(|p| p.engine_id == eid && p.status == "missing_reference");
                if !explicitly_missing && !engines.iter().any(|e| e == eid) {
                    engines.push(eid.to_string());
                }
            }
            return engines;
        }
        vec![model_id.to_string()]
    }

    pub fn run_legacy_voice_import(&self) -> Result<Value, String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        Self::migrate_unified_voice_profiles(&conn, now)?;
        let total_voices: i64 = conn
            .query_row("SELECT COUNT(*) FROM voice_profiles", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let moss_ready: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM voice_engine_profiles WHERE engine_id = 'moss-tts-v1.5' AND status = 'ready'",
                [],
                |r| r.get(0),
            )
            .map_err(|e| e.to_string())?;
        let moss_pending: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM voice_engine_profiles WHERE engine_id = 'moss-tts-v1.5' AND status = 'not_generated'",
                [],
                |r| r.get(0),
            )
            .map_err(|e| e.to_string())?;
        let moss_missing_ref: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM voice_engine_profiles WHERE engine_id = 'moss-tts-v1.5' AND status = 'missing_reference'",
                [],
                |r| r.get(0),
            )
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "ok": true,
            "idempotent": true,
            "total_voices": total_voices,
            "moss_ready": moss_ready,
            "moss_pending_encode": moss_pending,
            "moss_missing_reference": moss_missing_ref,
        }))
    }

    fn build_voice_profile(conn: &Connection, row: &rusqlite::Row<'_>) -> Result<VoiceProfile, String> {
        let id: String = row.get(0).map_err(|e| e.to_string())?;
        let origin: String = row.get(3).map_err(|e| e.to_string())?;
        let model_id: String = row.get(4).map_err(|e| e.to_string())?;
        let tags_raw: String = row.get(8).map_err(|e| e.to_string())?;
        let style_tags: Vec<String> = serde_json::from_str(&tags_raw).unwrap_or_default();
        let created_at: i64 = row.get(13).map_err(|e| e.to_string())?;
        let updated_at: i64 = row.get(14).map_err(|e| e.to_string())?;
        let rec_opt = Self::fetch_primary_recording(conn, &id)?;
        let has_reference = rec_opt.is_some();
        let preview_url = if has_reference {
            Some(format!("/v1/voices/{id}/preview"))
        } else {
            None
        };
        let (engine_profiles, _) =
            Self::fetch_engine_profiles(conn, &id, &origin, &model_id, created_at, updated_at)?;
        let available_engines =
            Self::compute_available_engines(&origin, &model_id, has_reference, &engine_profiles);
        let primary_recording = rec_opt.map(|(s, _, _)| s);
        let consent = Self::fetch_consent(conn, &id)?;

        Ok(VoiceProfile {
            id: id.clone(),
            voice_identity_id: id,
            name: row.get(1).map_err(|e| e.to_string())?,
            description: row.get(2).map_err(|e| e.to_string())?,
            origin,
            model_id,
            available_engines,
            engine_profiles,
            language: row.get(5).map_err(|e| e.to_string())?,
            gender: row.get(6).map_err(|e| e.to_string())?,
            age_group: row.get(7).map_err(|e| e.to_string())?,
            style_tags,
            speaker_tag: row.get(9).map_err(|e| e.to_string())?,
            is_favorite: row.get::<_, i64>(10).map_err(|e| e.to_string())? != 0,
            last_used_at: row.get(11).map_err(|e| e.to_string())?,
            use_count: row.get(12).map_err(|e| e.to_string())?,
            has_reference,
            preview_url,
            primary_recording,
            consent,
            created_at,
            updated_at,
        })
    }

    pub fn list_voices(&self, filter: &VoiceListFilter) -> Result<Vec<VoiceProfile>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, description, origin, model_id, language, gender, age_group,
                        style_tags_json, speaker_tag, is_favorite, last_used_at, use_count,
                        created_at, updated_at
                 FROM voice_profiles
                 ORDER BY COALESCE(last_used_at, 0) DESC, is_favorite DESC, updated_at DESC, created_at DESC",
            )
            .map_err(|e| format!("SQLite query failed: {e}"))?;

        let mut rows = stmt.query([]).map_err(|e| format!("SQLite list_voices failed: {e}"))?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| format!("SQLite step failed: {e}"))? {
            let vp = Self::build_voice_profile(&conn, row)?;
            if let Some(ref mid) = filter.model_id {
                let supports_model = vp.available_engines.iter().any(|e| e.eq_ignore_ascii_case(mid))
                    || vp.model_id.eq_ignore_ascii_case(mid);
                if !supports_model {
                    continue;
                }
            }
            if let Some(ref lang) = filter.language {
                if !vp.language.eq_ignore_ascii_case(lang) {
                    continue;
                }
            }
            if let Some(ref g) = filter.gender {
                if !vp.gender.eq_ignore_ascii_case(g) {
                    continue;
                }
            }
            if let Some(ref orig) = filter.origin {
                if !vp.origin.eq_ignore_ascii_case(orig) {
                    continue;
                }
            }
            if let Some(fav) = filter.favorite {
                if vp.is_favorite != fav {
                    continue;
                }
            }
            if let Some(ref tag) = filter.tag {
                let t_low = tag.to_lowercase();
                if !vp.style_tags.iter().any(|x| x.to_lowercase() == t_low) {
                    continue;
                }
            }
            if let Some(ref q) = filter.query {
                let q_low = q.to_lowercase();
                let hay = format!(
                    "{} {} {}",
                    vp.name.to_lowercase(),
                    vp.description.to_lowercase(),
                    vp.style_tags.join(" ").to_lowercase()
                );
                if !hay.contains(&q_low) {
                    continue;
                }
            }
            out.push(vp);
        }
        Ok(out)
    }

    pub fn get_voice(&self, id: &str) -> Result<Option<VoiceProfile>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, description, origin, model_id, language, gender, age_group,
                        style_tags_json, speaker_tag, is_favorite, last_used_at, use_count,
                        created_at, updated_at
                 FROM voice_profiles WHERE id = ?1",
            )
            .map_err(|e| format!("SQLite prepare failed: {e}"))?;

        let mut rows = stmt.query(params![id]).map_err(|e| format!("SQLite query failed: {e}"))?;
        if let Some(row) = rows.next().map_err(|e| format!("SQLite step failed: {e}"))? {
            Ok(Some(Self::build_voice_profile(&conn, row)?))
        } else {
            Ok(None)
        }
    }

    pub fn get_voice_runtime_target(&self, id: &str) -> Result<Option<VoiceRuntimeTarget>, String> {
        self.get_voice_runtime_target_for_engine(id, "")
    }

    pub fn get_voice_runtime_target_for_engine(
        &self,
        id: &str,
        engine_id: &str,
    ) -> Result<Option<VoiceRuntimeTarget>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let base = conn
            .query_row(
                "SELECT id, name, origin, model_id, speaker_tag, created_at, updated_at FROM voice_profiles WHERE id = ?1",
                params![id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, i64>(5)?,
                        row.get::<_, i64>(6)?,
                    ))
                },
            )
            .optional()
            .map_err(|e| format!("SQLite voice lookup error: {e}"))?;

        let Some((vid, name, origin, model_id, speaker_tag, created_at, updated_at)) = base else {
            return Ok(None);
        };

        let rec = Self::fetch_primary_recording(&conn, &vid)?;
        let consent = Self::fetch_consent(&conn, &vid)?;
        let has_valid_consent = consent.as_ref().is_some_and(|c| c.attestation_ok);

        let (recording_id, audio_path, codes_path, transcript) = match rec {
            Some((summary, a_path, c_path)) => (Some(summary.id), Some(a_path), c_path, Some(summary.transcript)),
            None => (None, None, None, None),
        };
        let has_reference = audio_path.is_some();

        let (engine_profiles, path_pairs) =
            Self::fetch_engine_profiles(&conn, &vid, &origin, &model_id, created_at, updated_at)?;
        let available_engines =
            Self::compute_available_engines(&origin, &model_id, has_reference, &engine_profiles);

        let mut engine_profile_id: Option<String> = None;
        let mut engine_profile_status: Option<String> = None;
        let mut engine_profile_path: Option<String> = None;

        if !engine_id.is_empty() {
            if let Some(ep) = engine_profiles.iter().find(|p| p.engine_id == engine_id) {
                engine_profile_id = Some(ep.id.clone());
                engine_profile_status = Some(ep.status.clone());
            }
            if let Some((_, p_opt)) = path_pairs.iter().find(|(eid, _)| eid == engine_id) {
                if let Some(p) = p_opt {
                    if Path::new(p).exists() {
                        engine_profile_path = Some(p.clone());
                    }
                }
            }
        }

        Ok(Some(VoiceRuntimeTarget {
            id: vid.clone(),
            voice_identity_id: vid,
            name,
            origin,
            model_id,
            available_engines,
            speaker_tag,
            recording_id,
            audio_path,
            codes_path,
            transcript,
            engine_profile_id,
            engine_profile_status,
            engine_profile_path,
            has_valid_consent,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_prompt_voice(
        &self,
        id: &str,
        name: &str,
        description: &str,
        model_id: &str,
        language: &str,
        gender: &str,
        age_group: &str,
        style_tags: &[String],
        speaker_tag: Option<&str>,
        is_favorite: bool,
    ) -> Result<VoiceProfile, StoreError> {
        let now = now_unix_s();
        let tags_json = serde_json::to_string(style_tags).unwrap_or_else(|_| "[]".into());
        {
            let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            conn.execute(
                "INSERT INTO voice_profiles
                    (id, name, description, origin, model_id, language, gender, age_group, style_tags_json, speaker_tag, is_favorite, use_count, created_at, updated_at)
                 VALUES (?1, ?2, ?3, 'custom_preset', ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, ?11, ?12)",
                params![
                    id,
                    name,
                    description,
                    model_id,
                    language,
                    gender,
                    age_group,
                    tags_json,
                    speaker_tag,
                    if is_favorite { 1 } else { 0 },
                    now,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(format!("SQLite insert voice failed: {e}")))?;
        }
        self.get_voice(id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::Internal("Created voice disappeared".into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_cloned_voice_atomic(
        &self,
        voice_id: &str,
        name: &str,
        description: &str,
        encoded_engine_id: &str,
        language: &str,
        gender: &str,
        age_group: &str,
        style_tags: &[String],
        recording_id: &str,
        audio_path: &str,
        audio_sha256: &str,
        transcript: &str,
        duration_s: f64,
        sample_rate: i64,
        codes_path: Option<&str>,
        consent_id: &str,
        owner_type: &str,
        rights_holder: &str,
        consent_notes: &str,
    ) -> Result<VoiceProfile, StoreError> {
        let now = now_unix_s();
        let tags_json = serde_json::to_string(style_tags).unwrap_or_else(|_| "[]".into());
        {
            let mut conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            let tx = conn
                .transaction()
                .map_err(|e| StoreError::Internal(format!("SQLite transaction start failed: {e}")))?;

            tx.execute(
                "INSERT INTO voice_profiles
                    (id, name, description, origin, model_id, language, gender, age_group, style_tags_json, speaker_tag, is_favorite, use_count, created_at, updated_at)
                 VALUES (?1, ?2, ?3, 'cloned', 'unified', ?4, ?5, ?6, ?7, '<|speaker:0|>', 0, 0, ?8, ?9)",
                params![voice_id, name, description, language, gender, age_group, tags_json, now, now],
            )
            .map_err(|e| StoreError::Internal(format!("Insert voice_profile failed: {e}")))?;

            tx.execute(
                "INSERT INTO voice_recordings
                    (id, voice_id, audio_path, audio_sha256, transcript, duration_s, sample_rate, codes_path, is_primary, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9)",
                params![
                    recording_id,
                    voice_id,
                    audio_path,
                    audio_sha256,
                    transcript,
                    duration_s,
                    sample_rate,
                    codes_path,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(format!("Insert voice_recording failed: {e}")))?;

            tx.execute(
                "INSERT INTO voice_consent_records
                    (id, voice_id, owner_type, rights_holder, attestation_ok, notes, attested_at)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5, ?6)",
                params![consent_id, voice_id, owner_type, rights_holder, consent_notes, now],
            )
            .map_err(|e| StoreError::Internal(format!("Insert voice_consent_record failed: {e}")))?;

            for engine_id in ALL_SUPPORTED_ENGINES {
                let vep_id = format!("vep_{}", Uuid::new_v4().simple());
                let (ep_path, ep_status) = if engine_id == encoded_engine_id && codes_path.is_some() {
                    (codes_path, "ready")
                } else {
                    (None, "not_generated")
                };
                tx.execute(
                    "INSERT INTO voice_engine_profiles
                        (id, voice_id, recording_id, engine_id, profile_path, profile_format, status, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        vep_id,
                        voice_id,
                        recording_id,
                        engine_id,
                        ep_path,
                        engine_profile_format(engine_id),
                        ep_status,
                        now,
                        now
                    ],
                )
                .map_err(|e| StoreError::Internal(format!("Insert voice_engine_profile failed: {e}")))?;
            }

            tx.commit()
                .map_err(|e| StoreError::Internal(format!("Commit cloned voice failed: {e}")))?;
        }

        self.get_voice(voice_id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::Internal("Created cloned voice missing".into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_voice_reference_atomic(
        &self,
        voice_id: &str,
        encoded_engine_id: &str,
        recording_id: &str,
        audio_path: &str,
        audio_sha256: &str,
        transcript: &str,
        duration_s: f64,
        sample_rate: i64,
        codes_path: Option<&str>,
        consent_id: &str,
        owner_type: &str,
        rights_holder: &str,
        consent_notes: &str,
    ) -> Result<(VoiceProfile, Vec<String>), StoreError> {
        let now = now_unix_s();
        let mut stale_paths: Vec<String> = Vec::new();
        {
            let mut conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            let exists: Option<String> = conn
                .query_row("SELECT id FROM voice_profiles WHERE id = ?1", params![voice_id], |r| r.get(0))
                .optional()
                .map_err(|e| StoreError::Internal(e.to_string()))?;
            if exists.is_none() {
                return Err(StoreError::NotFound(format!("Voice '{voice_id}' not found")));
            }
            if voice_id == "builtin_speaker_0" || voice_id == "builtin_s2_default" {
                return Err(StoreError::Conflict(format!(
                    "Cannot attach cloned reference audio to protected system voice '{voice_id}'"
                )));
            }

            {
                let mut stmt = conn
                    .prepare("SELECT profile_path FROM voice_engine_profiles WHERE voice_id = ?1 AND profile_path IS NOT NULL")
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                let rows = stmt
                    .query_map(params![voice_id], |r| r.get::<_, String>(0))
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                for r in rows {
                    stale_paths.push(r.map_err(|e| StoreError::Internal(e.to_string()))?);
                }
            }

            let tx = conn
                .transaction()
                .map_err(|e| StoreError::Internal(format!("SQLite transaction start failed: {e}")))?;

            tx.execute(
                "UPDATE voice_recordings SET is_primary = 0 WHERE voice_id = ?1",
                params![voice_id],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;

            tx.execute(
                "INSERT INTO voice_recordings
                    (id, voice_id, audio_path, audio_sha256, transcript, duration_s, sample_rate, codes_path, is_primary, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9)",
                params![
                    recording_id,
                    voice_id,
                    audio_path,
                    audio_sha256,
                    transcript,
                    duration_s,
                    sample_rate,
                    codes_path,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;

            tx.execute(
                "INSERT INTO voice_consent_records
                    (id, voice_id, owner_type, rights_holder, attestation_ok, notes, attested_at)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5, ?6)
                 ON CONFLICT(voice_id) DO UPDATE SET
                    owner_type = excluded.owner_type,
                    rights_holder = excluded.rights_holder,
                    attestation_ok = 1,
                    notes = excluded.notes,
                    attested_at = excluded.attested_at",
                params![consent_id, voice_id, owner_type, rights_holder, consent_notes, now],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;

            tx.execute(
                "UPDATE voice_profiles SET origin = 'cloned', model_id = 'unified', updated_at = ?2 WHERE id = ?1",
                params![voice_id, now],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;

            tx.execute(
                "DELETE FROM voice_engine_profiles WHERE voice_id = ?1",
                params![voice_id],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;

            for engine_id in ALL_SUPPORTED_ENGINES {
                let vep_id = format!("vep_{}", Uuid::new_v4().simple());
                let (ep_path, ep_status) = if engine_id == encoded_engine_id && codes_path.is_some() {
                    (codes_path, "ready")
                } else {
                    (None, "not_generated")
                };
                tx.execute(
                    "INSERT INTO voice_engine_profiles
                        (id, voice_id, recording_id, engine_id, profile_path, profile_format, status, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        vep_id,
                        voice_id,
                        recording_id,
                        engine_id,
                        ep_path,
                        engine_profile_format(engine_id),
                        ep_status,
                        now,
                        now
                    ],
                )
                .map_err(|e| StoreError::Internal(e.to_string()))?;
            }

            tx.commit().map_err(|e| StoreError::Internal(e.to_string()))?;
        }

        let vp = self
            .get_voice(voice_id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::NotFound(format!("Voice '{voice_id}' not found")))?;
        Ok((vp, stale_paths))
    }

    pub fn set_voice_engine_profile_status(
        &self,
        voice_id: &str,
        engine_id: &str,
        recording_id: Option<&str>,
        status: &str,
        profile_path: Option<&str>,
        error_message: Option<&str>,
    ) -> Result<(), StoreError> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
        let existing_id: Option<String> = conn
            .query_row(
                "SELECT id FROM voice_engine_profiles WHERE voice_id = ?1 AND engine_id = ?2",
                params![voice_id, engine_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| StoreError::Internal(e.to_string()))?;

        if let Some(eid) = existing_id {
            conn.execute(
                "UPDATE voice_engine_profiles
                 SET recording_id = COALESCE(?2, recording_id),
                     status = ?3,
                     profile_path = CASE WHEN ?4 IS NOT NULL THEN ?4 ELSE profile_path END,
                     error_message = ?5,
                     updated_at = ?6
                 WHERE id = ?1",
                params![eid, recording_id, status, profile_path, error_message, now],
            )
            .map_err(|e| StoreError::Internal(format!("Update voice_engine_profiles failed: {e}")))?;
        } else {
            let vep_id = format!("vep_{}", Uuid::new_v4().simple());
            conn.execute(
                "INSERT INTO voice_engine_profiles
                    (id, voice_id, recording_id, engine_id, profile_path, profile_format, status, error_message, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    vep_id,
                    voice_id,
                    recording_id,
                    engine_id,
                    profile_path,
                    engine_profile_format(engine_id),
                    status,
                    error_message,
                    now,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(format!("Insert voice_engine_profiles failed: {e}")))?;
        }
        Ok(())
    }

    pub fn revoke_voice_consent(&self, id: &str) -> Result<(VoiceProfile, Vec<String>), StoreError> {
        if id == "builtin_speaker_0" || id == "builtin_s2_default" {
            return Err(StoreError::Conflict(format!(
                "System default voice '{id}' cannot have consent revoked"
            )));
        }
        let now = now_unix_s();
        let mut removed_paths: Vec<String> = Vec::new();
        {
            let mut conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            let exists: Option<String> = conn
                .query_row("SELECT id FROM voice_profiles WHERE id = ?1", params![id], |r| r.get(0))
                .optional()
                .map_err(|e| StoreError::Internal(e.to_string()))?;
            if exists.is_none() {
                return Err(StoreError::NotFound(format!("Voice '{id}' not found")));
            }
            {
                let mut stmt = conn
                    .prepare("SELECT profile_path FROM voice_engine_profiles WHERE voice_id = ?1 AND profile_path IS NOT NULL")
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                let rows = stmt
                    .query_map(params![id], |r| r.get::<_, String>(0))
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                for r in rows {
                    removed_paths.push(r.map_err(|e| StoreError::Internal(e.to_string()))?);
                }
            }
            let tx = conn.transaction().map_err(|e| StoreError::Internal(e.to_string()))?;
            tx.execute("DELETE FROM voice_consent_records WHERE voice_id = ?1", params![id])
                .map_err(|e| StoreError::Internal(e.to_string()))?;
            tx.execute(
                "UPDATE voice_engine_profiles
                 SET profile_path = NULL,
                     status = 'not_generated',
                     error_message = 'Consent revoked',
                     updated_at = ?2
                 WHERE voice_id = ?1",
                params![id, now],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;
            tx.execute(
                "UPDATE voice_recordings SET codes_path = NULL WHERE voice_id = ?1",
                params![id],
            )
            .map_err(|e| StoreError::Internal(e.to_string()))?;
            tx.commit().map_err(|e| StoreError::Internal(e.to_string()))?;
        }
        let vp = self
            .get_voice(id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::NotFound(format!("Voice '{id}' not found")))?;
        Ok((vp, removed_paths))
    }

    pub fn update_voice(&self, id: &str, patch: PatchVoiceInput) -> Result<VoiceProfile, StoreError> {
        let now = now_unix_s();
        {
            let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            let current = conn
                .query_row(
                    "SELECT name, description, language, gender, age_group, style_tags_json, is_favorite, speaker_tag
                     FROM voice_profiles WHERE id = ?1",
                    params![id],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                            r.get::<_, String>(5)?,
                            r.get::<_, i64>(6)? != 0,
                            r.get::<_, Option<String>>(7)?,
                        ))
                    },
                )
                .optional()
                .map_err(|e| StoreError::Internal(e.to_string()))?;

            let Some((cur_name, cur_desc, cur_lang, cur_gender, cur_age, cur_tags, cur_fav, cur_tag)) = current else {
                return Err(StoreError::NotFound(format!("Voice '{id}' not found")));
            };

            let name = patch.name.unwrap_or(cur_name);
            let desc = patch.description.unwrap_or(cur_desc);
            let lang = patch.language.unwrap_or(cur_lang);
            let gender = patch.gender.unwrap_or(cur_gender);
            let age = patch.age_group.unwrap_or(cur_age);
            let tags_json = match patch.style_tags {
                Some(t) => serde_json::to_string(&t).unwrap_or_else(|_| "[]".into()),
                None => cur_tags,
            };
            let fav = patch.is_favorite.unwrap_or(cur_fav);
            let speaker_tag = patch.speaker_tag.unwrap_or(cur_tag);

            conn.execute(
                "UPDATE voice_profiles SET
                    name = ?2, description = ?3, language = ?4, gender = ?5,
                    age_group = ?6, style_tags_json = ?7, is_favorite = ?8,
                    speaker_tag = ?9, updated_at = ?10
                 WHERE id = ?1",
                params![
                    id,
                    name,
                    desc,
                    lang,
                    gender,
                    age,
                    tags_json,
                    if fav { 1 } else { 0 },
                    speaker_tag,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(format!("Update voice failed: {e}")))?;
        }
        self.get_voice(id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::NotFound(format!("Voice '{id}' not found")))
    }

    pub fn mark_voice_used(&self, id: &str) -> Result<(), String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute(
            "UPDATE voice_profiles SET use_count = use_count + 1, last_used_at = ?2 WHERE id = ?1",
            params![id, now],
        )
        .map_err(|e| format!("Failed updating voice usage: {e}"))?;
        Ok(())
    }

    pub fn delete_voice(&self, id: &str) -> Result<(), StoreError> {
        if id == "builtin_speaker_0" || id == "builtin_s2_default" {
            return Err(StoreError::Conflict(format!(
                "System default voice '{id}' cannot be deleted"
            )));
        }
        let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
        let changed = conn
            .execute("DELETE FROM voice_profiles WHERE id = ?1", params![id])
            .map_err(|e| StoreError::Internal(format!("Delete voice failed: {e}")))?;
        if changed == 0 {
            return Err(StoreError::NotFound(format!("Voice '{id}' not found")));
        }
        Ok(())
    }

    fn build_character(conn: &Connection, row: &rusqlite::Row<'_>) -> Result<CharacterProfile, String> {
        let voice_id: Option<String> = row.get(3).map_err(|e| e.to_string())?;
        let settings_raw: String = row.get(6).map_err(|e| e.to_string())?;
        let settings: Value = serde_json::from_str(&settings_raw).unwrap_or_else(|_| json!({}));

        let linked_voice = if let Some(ref vid) = voice_id {
            let v_base = conn
                .query_row(
                    "SELECT id, name, origin, model_id, created_at, updated_at FROM voice_profiles WHERE id = ?1",
                    params![vid],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, i64>(4)?,
                            r.get::<_, i64>(5)?,
                        ))
                    },
                )
                .optional()
                .map_err(|e| e.to_string())?;
            if let Some((lid, lname, lorigin, lmodel_id, lcreated, lupdated)) = v_base {
                let has_ref = Self::fetch_primary_recording(conn, &lid)?.is_some();
                let (ep, _) = Self::fetch_engine_profiles(conn, &lid, &lorigin, &lmodel_id, lcreated, lupdated)?;
                let available_engines = Self::compute_available_engines(&lorigin, &lmodel_id, has_ref, &ep);
                Some(LinkedVoiceSummary {
                    id: lid.clone(),
                    voice_identity_id: lid,
                    name: lname,
                    origin: lorigin,
                    model_id: lmodel_id,
                    available_engines,
                    has_reference: has_ref,
                })
            } else {
                None
            }
        } else {
            None
        };

        let id: String = row.get(0).map_err(|e| e.to_string())?;
        let created_at: i64 = row.get(8).map_err(|e| e.to_string())?;
        let updated_at: i64 = row.get(9).map_err(|e| e.to_string())?;
        let avatar_path: Option<String> = row.get(10).map_err(|e| e.to_string())?;
        let avatar_url = avatar_path.as_ref().map(|_| format!("/v1/characters/{id}/avatar?v={updated_at}"));

        Ok(CharacterProfile {
            id,
            name: row.get(1).map_err(|e| e.to_string())?,
            description: row.get(2).map_err(|e| e.to_string())?,
            voice_profile_id: voice_id,
            linked_voice,
            language: row.get(4).map_err(|e| e.to_string())?,
            default_instructions: row.get(5).map_err(|e| e.to_string())?,
            settings,
            avatar_color: row.get(7).map_err(|e| e.to_string())?,
            avatar_url,
            created_at,
            updated_at,
        })
    }

    pub fn list_characters(&self, filter: &CharacterListFilter) -> Result<Vec<CharacterProfile>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, description, voice_profile_id, language, default_instructions,
                        settings_json, avatar_color, created_at, updated_at, avatar_image_path
                 FROM character_profiles ORDER BY updated_at DESC, created_at DESC",
            )
            .map_err(|e| format!("SQLite list_characters failed: {e}"))?;

        let mut rows = stmt.query([]).map_err(|e| format!("SQLite query failed: {e}"))?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| format!("SQLite step failed: {e}"))? {
            let ch = Self::build_character(&conn, row)?;
            if let Some(ref vid) = filter.voice_profile_id {
                if ch.voice_profile_id.as_deref() != Some(vid.as_str()) {
                    continue;
                }
            }
            if let Some(ref lang) = filter.language {
                if !ch.language.eq_ignore_ascii_case(lang) {
                    continue;
                }
            }
            if let Some(ref q) = filter.query {
                let ql = q.to_lowercase();
                if !ch.name.to_lowercase().contains(&ql) && !ch.description.to_lowercase().contains(&ql) {
                    continue;
                }
            }
            out.push(ch);
        }
        Ok(out)
    }

    pub fn get_character(&self, id: &str) -> Result<Option<CharacterProfile>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, description, voice_profile_id, language, default_instructions,
                        settings_json, avatar_color, created_at, updated_at, avatar_image_path
                 FROM character_profiles WHERE id = ?1",
            )
            .map_err(|e| format!("SQLite prepare failed: {e}"))?;

        let mut rows = stmt.query(params![id]).map_err(|e| format!("SQLite query failed: {e}"))?;
        if let Some(row) = rows.next().map_err(|e| format!("SQLite step failed: {e}"))? {
            Ok(Some(Self::build_character(&conn, row)?))
        } else {
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_character(
        &self,
        id: &str,
        name: &str,
        description: &str,
        voice_profile_id: Option<&str>,
        language: &str,
        default_instructions: &str,
        settings: &CharacterSettings,
        avatar_color: &str,
    ) -> Result<CharacterProfile, StoreError> {
        let now = now_unix_s();
        let settings_json = serde_json::to_string(settings).unwrap_or_else(|_| "{}".into());
        {
            let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            if let Some(vid) = voice_profile_id {
                let exists: Option<String> = conn
                    .query_row("SELECT id FROM voice_profiles WHERE id = ?1", params![vid], |r| r.get(0))
                    .optional()
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                if exists.is_none() {
                    return Err(StoreError::Validation(format!(
                        "Linked voice_profile_id '{vid}' does not exist"
                    )));
                }
            }

            conn.execute(
                "INSERT INTO character_profiles
                    (id, name, description, voice_profile_id, language, default_instructions, settings_json, avatar_color, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    id,
                    name,
                    description,
                    voice_profile_id,
                    language,
                    default_instructions,
                    settings_json,
                    avatar_color,
                    now,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(format!("Insert character failed: {e}")))?;
        }

        self.get_character(id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::Internal("Created character disappeared".into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_character(
        &self,
        id: &str,
        name: Option<String>,
        description: Option<String>,
        voice_profile_id: Option<Option<String>>,
        language: Option<String>,
        default_instructions: Option<String>,
        settings: Option<CharacterSettings>,
        avatar_color: Option<String>,
    ) -> Result<CharacterProfile, StoreError> {
        let now = now_unix_s();
        {
            let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            let current = conn
                .query_row(
                    "SELECT name, description, voice_profile_id, language, default_instructions, settings_json, avatar_color
                     FROM character_profiles WHERE id = ?1",
                    params![id],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, Option<String>>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                            r.get::<_, String>(5)?,
                            r.get::<_, String>(6)?,
                        ))
                    },
                )
                .optional()
                .map_err(|e| StoreError::Internal(e.to_string()))?;

            let Some((cur_name, cur_desc, cur_vid, cur_lang, cur_instr, cur_settings, cur_color)) = current else {
                return Err(StoreError::NotFound(format!("Character '{id}' not found")));
            };

            let next_vid = match voice_profile_id {
                Some(Some(vid)) => {
                    let exists: Option<String> = conn
                        .query_row("SELECT id FROM voice_profiles WHERE id = ?1", params![vid], |r| r.get(0))
                        .optional()
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    if exists.is_none() {
                        return Err(StoreError::Validation(format!(
                            "Linked voice_profile_id '{vid}' does not exist"
                        )));
                    }
                    Some(vid)
                }
                Some(None) => None,
                None => cur_vid,
            };

            let next_name = name.unwrap_or(cur_name);
            let next_desc = description.unwrap_or(cur_desc);
            let next_lang = language.unwrap_or(cur_lang);
            let next_instr = default_instructions.unwrap_or(cur_instr);
            let next_settings = match settings {
                Some(s) => serde_json::to_string(&s).unwrap_or_else(|_| "{}".into()),
                None => cur_settings,
            };
            let next_color = avatar_color.unwrap_or(cur_color);

            conn.execute(
                "UPDATE character_profiles SET
                    name = ?2, description = ?3, voice_profile_id = ?4, language = ?5,
                    default_instructions = ?6, settings_json = ?7, avatar_color = ?8, updated_at = ?9
                 WHERE id = ?1",
                params![
                    id,
                    next_name,
                    next_desc,
                    next_vid,
                    next_lang,
                    next_instr,
                    next_settings,
                    next_color,
                    now
                ],
            )
            .map_err(|e| StoreError::Internal(format!("Update character failed: {e}")))?;
        }

        self.get_character(id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::NotFound(format!("Character '{id}' not found")))
    }

    pub fn get_character_avatar_path(&self, id: &str) -> Result<Option<String>, StoreError> {
        let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
        let row = conn
            .query_row(
                "SELECT avatar_image_path FROM character_profiles WHERE id = ?1",
                params![id],
                |r| r.get::<_, Option<String>>(0),
            )
            .optional()
            .map_err(|e| StoreError::Internal(e.to_string()))?;
        match row {
            Some(path_opt) => Ok(path_opt),
            None => Err(StoreError::NotFound(format!("Character '{id}' not found"))),
        }
    }

    pub fn set_character_avatar(
        &self,
        id: &str,
        avatar_image_path: Option<&str>,
    ) -> Result<(CharacterProfile, Option<String>), StoreError> {
        let now = now_unix_s();
        let prev_path: Option<String>;
        {
            let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
            let row = conn
                .query_row(
                    "SELECT avatar_image_path FROM character_profiles WHERE id = ?1",
                    params![id],
                    |r| r.get::<_, Option<String>>(0),
                )
                .optional()
                .map_err(|e| StoreError::Internal(e.to_string()))?;
            let Some(existing) = row else {
                return Err(StoreError::NotFound(format!("Character '{id}' not found")));
            };
            prev_path = existing;
            conn.execute(
                "UPDATE character_profiles SET avatar_image_path = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, avatar_image_path, now],
            )
            .map_err(|e| StoreError::Internal(format!("Update character avatar failed: {e}")))?;
        }
        let updated = self
            .get_character(id)
            .map_err(StoreError::Internal)?
            .ok_or_else(|| StoreError::NotFound(format!("Character '{id}' not found")))?;
        Ok((updated, prev_path))
    }

    pub fn delete_character(&self, id: &str) -> Result<Option<String>, StoreError> {
        let conn = self.conn.lock().map_err(|_| StoreError::Internal("SQLite mutex poisoned".into()))?;
        let prev = conn
            .query_row(
                "SELECT avatar_image_path FROM character_profiles WHERE id = ?1",
                params![id],
                |r| r.get::<_, Option<String>>(0),
            )
            .optional()
            .map_err(|e| StoreError::Internal(e.to_string()))?
            .flatten();
        let changed = conn
            .execute("DELETE FROM character_profiles WHERE id = ?1", params![id])
            .map_err(|e| StoreError::Internal(format!("Delete character failed: {e}")))?;
        if changed == 0 {
            return Err(StoreError::NotFound(format!("Character '{id}' not found")));
        }
        Ok(prev)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_job(
        &self,
        id: &str,
        status: &str,
        model_id: &str,
        voice_id: Option<&str>,
        character_id: Option<&str>,
        language: &str,
        input_text: &str,
        seed: Option<u64>,
        max_new_frames: u32,
        temperature: f32,
        top_p: f32,
    ) -> Result<(), String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute(
            "INSERT INTO generation_jobs
                (id, status, model_id, voice_id, character_id, language, input_text, seed, max_new_frames, temperature, top_p, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                id,
                status,
                model_id,
                voice_id,
                character_id,
                language,
                input_text,
                seed.map(|s| s as i64),
                max_new_frames as i64,
                temperature as f64,
                top_p as f64,
                now,
                now
            ],
        )
        .map_err(|e| format!("SQLite insert_job failed: {e}"))?;
        Ok(())
    }

    pub fn mark_running(&self, id: &str) -> Result<(), String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute(
            "UPDATE generation_jobs SET status = 'running', updated_at = ?2 WHERE id = ?1",
            params![id, now],
        )
        .map_err(|e| format!("SQLite mark_running failed: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mark_completed(
        &self,
        id: &str,
        wav_path: &str,
        wav_sha256: &str,
        sample_rate: i64,
        duration_s: f64,
        generated_frames: i64,
        natural_eos: bool,
        total_e2e_s: f64,
    ) -> Result<(), String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute(
            "UPDATE generation_jobs SET
                status = 'completed',
                wav_path = ?2,
                wav_sha256 = ?3,
                sample_rate = ?4,
                duration_s = ?5,
                generated_frames = ?6,
                natural_eos = ?7,
                total_e2e_s = ?8,
                updated_at = ?9
             WHERE id = ?1",
            params![
                id,
                wav_path,
                wav_sha256,
                sample_rate,
                duration_s,
                generated_frames,
                if natural_eos { 1 } else { 0 },
                total_e2e_s,
                now
            ],
        )
        .map_err(|e| format!("SQLite mark_completed failed: {e}"))?;

        if let Ok((vid, cid)) = conn.query_row(
            "SELECT voice_id, character_id FROM generation_jobs WHERE id = ?1",
            params![id],
            |r| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?)),
        ) {
            if let Some(ref v_id) = vid {
                let _ = conn.execute(
                    "UPDATE voice_profiles SET last_used_at = ?2, use_count = use_count + 1, updated_at = ?2 WHERE id = ?1",
                    params![v_id, now],
                );
            }
            if let Some(ref c_id) = cid {
                let _ = conn.execute(
                    "UPDATE character_profiles SET updated_at = ?2 WHERE id = ?1",
                    params![c_id, now],
                );
            }
        }
        Ok(())
    }

    pub fn mark_terminal_error(
        &self,
        id: &str,
        status: &str,
        error_code: &str,
        error_message: &str,
    ) -> Result<(), String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute(
            "UPDATE generation_jobs SET status = ?2, error_code = ?3, error_message = ?4, updated_at = ?5 WHERE id = ?1",
            params![id, status, error_code, error_message, now],
        )
        .map_err(|e| format!("SQLite mark_terminal_error failed: {e}"))?;
        Ok(())
    }

    pub fn get_job(&self, id: &str) -> Result<Option<PersistedJobRecord>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.query_row(
            "SELECT id, status, model_id, voice_id, character_id, language, input_text, seed, max_new_frames, temperature, top_p,
                    wav_path, wav_sha256, sample_rate, duration_s, generated_frames, natural_eos,
                    total_e2e_s, error_code, error_message, created_at, updated_at
             FROM generation_jobs WHERE id = ?1",
            params![id],
            |row| {
                let nat: Option<i64> = row.get(16)?;
                Ok(PersistedJobRecord {
                    id: row.get(0)?,
                    status: row.get(1)?,
                    model_id: row.get(2)?,
                    voice_id: row.get(3)?,
                    character_id: row.get(4)?,
                    language: row.get(5)?,
                    input_text: row.get(6)?,
                    seed: row.get(7)?,
                    max_new_frames: row.get(8)?,
                    temperature: row.get(9)?,
                    top_p: row.get(10)?,
                    wav_path: row.get(11)?,
                    wav_sha256: row.get(12)?,
                    sample_rate: row.get(13)?,
                    duration_s: row.get(14)?,
                    generated_frames: row.get(15)?,
                    natural_eos: nat.map(|v| v != 0),
                    total_e2e_s: row.get(17)?,
                    error_code: row.get(18)?,
                    error_message: row.get(19)?,
                    created_at: row.get(20)?,
                    updated_at: row.get(21)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("SQLite get_job error: {e}"))
    }

    pub fn list_jobs(&self, limit: usize) -> Result<Vec<PersistedJobRecord>, String> {
        let clamped = limit.clamp(1, 200) as i64;
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, status, model_id, voice_id, character_id, language, input_text, seed, max_new_frames, temperature, top_p,
                        wav_path, wav_sha256, sample_rate, duration_s, generated_frames, natural_eos,
                        total_e2e_s, error_code, error_message, created_at, updated_at
                 FROM generation_jobs
                 ORDER BY created_at DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("SQLite list_jobs prepare failed: {e}"))?;

        let rows = stmt
            .query_map(params![clamped], |row| {
                let nat: Option<i64> = row.get(16)?;
                Ok(PersistedJobRecord {
                    id: row.get(0)?,
                    status: row.get(1)?,
                    model_id: row.get(2)?,
                    voice_id: row.get(3)?,
                    character_id: row.get(4)?,
                    language: row.get(5)?,
                    input_text: row.get(6)?,
                    seed: row.get(7)?,
                    max_new_frames: row.get(8)?,
                    temperature: row.get(9)?,
                    top_p: row.get(10)?,
                    wav_path: row.get(11)?,
                    wav_sha256: row.get(12)?,
                    sample_rate: row.get(13)?,
                    duration_s: row.get(14)?,
                    generated_frames: row.get(15)?,
                    natural_eos: nat.map(|v| v != 0),
                    total_e2e_s: row.get(17)?,
                    error_code: row.get(18)?,
                    error_message: row.get(19)?,
                    created_at: row.get(20)?,
                    updated_at: row.get(21)?,
                })
            })
            .map_err(|e| format!("SQLite list_jobs query failed: {e}"))?;

        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("SQLite job row read error: {e}"))?);
        }
        Ok(out)
    }

    pub fn upsert_model_download(&self, rec: &PersistedModelDownload) -> Result<(), String> {
        let now = now_unix_s();
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute(
            "INSERT INTO model_downloads (
                model_id, source_repo, revision, target_dir, status,
                downloaded_bytes, total_bytes, files_done, files_total,
                current_file, speed_bps, error_message, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
             ON CONFLICT(model_id) DO UPDATE SET
                source_repo = excluded.source_repo,
                revision = excluded.revision,
                target_dir = excluded.target_dir,
                status = excluded.status,
                downloaded_bytes = excluded.downloaded_bytes,
                total_bytes = excluded.total_bytes,
                files_done = excluded.files_done,
                files_total = excluded.files_total,
                current_file = excluded.current_file,
                speed_bps = excluded.speed_bps,
                error_message = excluded.error_message,
                updated_at = excluded.updated_at",
            params![
                rec.model_id,
                rec.source_repo,
                rec.revision,
                rec.target_dir,
                rec.status,
                rec.downloaded_bytes,
                rec.total_bytes,
                rec.files_done,
                rec.files_total,
                rec.current_file,
                rec.speed_bps,
                rec.error_message,
                if rec.updated_at > 0 { rec.updated_at } else { now },
            ],
        )
        .map_err(|e| format!("SQLite upsert_model_download failed: {e}"))?;
        Ok(())
    }

    pub fn get_model_download(&self, model_id: &str) -> Result<Option<PersistedModelDownload>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.query_row(
            "SELECT model_id, source_repo, revision, target_dir, status,
                    downloaded_bytes, total_bytes, files_done, files_total,
                    current_file, speed_bps, error_message, updated_at
             FROM model_downloads WHERE model_id = ?1",
            params![model_id],
            |row| {
                Ok(PersistedModelDownload {
                    model_id: row.get(0)?,
                    source_repo: row.get(1)?,
                    revision: row.get(2)?,
                    target_dir: row.get(3)?,
                    status: row.get(4)?,
                    downloaded_bytes: row.get(5)?,
                    total_bytes: row.get(6)?,
                    files_done: row.get(7)?,
                    files_total: row.get(8)?,
                    current_file: row.get(9)?,
                    speed_bps: row.get(10)?,
                    error_message: row.get(11)?,
                    updated_at: row.get(12)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("SQLite get_model_download failed: {e}"))
    }

    pub fn list_model_downloads(&self) -> Result<Vec<PersistedModelDownload>, String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT model_id, source_repo, revision, target_dir, status,
                        downloaded_bytes, total_bytes, files_done, files_total,
                        current_file, speed_bps, error_message, updated_at
                 FROM model_downloads",
            )
            .map_err(|e| format!("SQLite list_model_downloads prepare failed: {e}"))?;
        let rows = stmt
            .query_map([], |row| {
                Ok(PersistedModelDownload {
                    model_id: row.get(0)?,
                    source_repo: row.get(1)?,
                    revision: row.get(2)?,
                    target_dir: row.get(3)?,
                    status: row.get(4)?,
                    downloaded_bytes: row.get(5)?,
                    total_bytes: row.get(6)?,
                    files_done: row.get(7)?,
                    files_total: row.get(8)?,
                    current_file: row.get(9)?,
                    speed_bps: row.get(10)?,
                    error_message: row.get(11)?,
                    updated_at: row.get(12)?,
                })
            })
            .map_err(|e| format!("SQLite list_model_downloads query failed: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("SQLite model download row read error: {e}"))?);
        }
        Ok(out)
    }

    pub fn delete_model_download(&self, model_id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| "SQLite mutex poisoned".to_string())?;
        conn.execute("DELETE FROM model_downloads WHERE model_id = ?1", params![model_id])
            .map_err(|e| format!("SQLite delete_model_download failed: {e}"))?;
        Ok(())
    }
}
