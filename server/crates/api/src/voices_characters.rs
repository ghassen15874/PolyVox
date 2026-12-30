//! Voice, Reference Cloning Upload, and Character CRUD HTTP handlers.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Multipart, Path, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use engine_client::is_supported_model_id;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

use crate::media::{
    character_managed_dir, parse_bool_field, sha256_hex, validate_hex_color, validate_owner_type,
    validate_speaker_tag, validate_uploaded_audio, validate_uploaded_image, voice_managed_dir,
};
use crate::psi::check_memory_readiness;
use crate::store::{
    engine_profile_ext, CharacterListFilter, CharacterSettings, PatchVoiceInput, StoreError,
    VoiceListFilter,
};
use crate::{api_error, AppState, EnsureVoiceProfileSpec};

#[derive(Debug, Deserialize, Default)]
pub struct VoiceQueryParams {
    pub model_id: Option<String>,
    pub language: Option<String>,
    pub gender: Option<String>,
    pub origin: Option<String>,
    pub favorite: Option<bool>,
    pub q: Option<String>,
    pub tag: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateVoiceRequest {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub model_id: Option<String>,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default = "default_gender")]
    pub gender: String,
    #[serde(default = "default_age")]
    pub age_group: String,
    #[serde(default)]
    pub style_tags: Vec<String>,
    pub speaker_tag: Option<String>,
    #[serde(default)]
    pub is_favorite: bool,
}

#[derive(Debug, Deserialize)]
pub struct PatchVoiceRequest {
    pub name: Option<String>,
    pub description: Option<String>,
    pub language: Option<String>,
    pub gender: Option<String>,
    pub age_group: Option<String>,
    pub style_tags: Option<Vec<String>>,
    pub is_favorite: Option<bool>,
    pub speaker_tag: Option<Option<String>>,
}

#[derive(Debug, Deserialize, Default)]
pub struct CharacterQueryParams {
    pub voice_profile_id: Option<String>,
    pub language: Option<String>,
    pub q: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateCharacterRequest {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub voice_profile_id: Option<String>,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub default_instructions: String,
    #[serde(default)]
    pub settings: CharacterSettings,
    #[serde(default = "default_color")]
    pub avatar_color: String,
}

#[derive(Debug, Deserialize)]
pub struct PatchCharacterRequest {
    pub name: Option<String>,
    pub description: Option<String>,
    pub voice_profile_id: Option<Option<String>>,
    pub language: Option<String>,
    pub default_instructions: Option<String>,
    pub settings: Option<CharacterSettings>,
    pub avatar_color: Option<String>,
}

fn default_lang() -> String {
    "auto".to_string()
}
fn default_gender() -> String {
    "unspecified".to_string()
}
fn default_age() -> String {
    "adult".to_string()
}
fn default_color() -> String {
    "#4F46E5".to_string()
}

fn map_store_error(err: StoreError) -> Response {
    let status = match err {
        StoreError::Validation(_) => StatusCode::BAD_REQUEST,
        StoreError::NotFound(_) => StatusCode::NOT_FOUND,
        StoreError::Conflict(_) => StatusCode::CONFLICT,
        StoreError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let (code, msg) = err.into_tuple();
    api_error(status, &code, &msg, false, None)
}

fn validate_character_settings(s: &CharacterSettings) -> Result<(), String> {
    if let Some(t) = s.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err("character settings.temperature must be in [0.0, 2.0]".into());
        }
    }
    if let Some(p) = s.top_p {
        if !(0.0..=1.0).contains(&p) || p == 0.0 {
            return Err("character settings.top_p must be in (0.0, 1.0]".into());
        }
    }
    if let Some(f) = s.max_new_frames {
        if !(1..=2000).contains(&f) {
            return Err("character settings.max_new_frames must be in [1, 2000]".into());
        }
    }
    Ok(())
}

fn parse_style_tags_field(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[') {
        if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
            return arr
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

pub async fn handle_list_voices(
    State(state): State<Arc<AppState>>,
    Query(q): Query<VoiceQueryParams>,
) -> Response {
    let filter = VoiceListFilter {
        model_id: q.model_id,
        language: q.language,
        gender: q.gender,
        origin: q.origin,
        favorite: q.favorite,
        query: q.q,
        tag: q.tag,
    };
    match state.store.list_voices(&filter) {
        Ok(voices) => (StatusCode::OK, axum::Json(json!({ "voices": voices }))).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

pub async fn handle_create_voice(
    State(state): State<Arc<AppState>>,
    axum::Json(req): axum::Json<CreateVoiceRequest>,
) -> Response {
    let name = req.name.trim();
    if name.is_empty() || name.len() > 120 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'name' must be between 1 and 120 characters",
            false,
            None,
        );
    }
    let model_id = req
        .model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("moss-tts-v1.5")
        .to_string();
    if !is_supported_model_id(&model_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Unsupported voice model_id '{model_id}'; valid values are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', and 'drama-3-q4'"),
            false,
            None,
        );
    }
    let speaker_tag = match req.speaker_tag {
        Some(ref raw) if !raw.trim().is_empty() => match validate_speaker_tag(raw) {
            Ok(t) => Some(t),
            Err(e) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &e, false, None),
        },
        _ => if model_id == "drama-3" || model_id == "drama-3-q4" {
            Some("<|speaker:0|>".to_string())
        } else {
            None
        },
    };

    let id = format!("voice_{}", Uuid::new_v4().simple());
    let tags: Vec<String> = req
        .style_tags
        .into_iter()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .take(24)
        .collect();

    match state.store.create_prompt_voice(
        &id,
        name,
        req.description.trim(),
        &model_id,
        req.language.trim(),
        req.gender.trim(),
        req.age_group.trim(),
        &tags,
        speaker_tag.as_deref(),
        req.is_favorite,
    ) {
        Ok(vp) => (StatusCode::CREATED, axum::Json(vp)).into_response(),
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_get_voice(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.get_voice(&id) {
        Ok(Some(vp)) => (StatusCode::OK, axum::Json(vp)).into_response(),
        Ok(None) => api_error(StatusCode::NOT_FOUND, "not_found", "Voice profile not found", false, None),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

pub async fn handle_patch_voice(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    axum::Json(req): axum::Json<PatchVoiceRequest>,
) -> Response {
    if let Some(ref n) = req.name {
        if n.trim().is_empty() || n.trim().len() > 120 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "'name' must be between 1 and 120 characters",
                false,
                None,
            );
        }
    }
    let speaker_tag = match req.speaker_tag {
        Some(Some(ref raw)) if !raw.trim().is_empty() => match validate_speaker_tag(raw) {
            Ok(t) => Some(Some(t)),
            Err(e) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &e, false, None),
        },
        Some(Some(_)) | Some(None) => Some(None),
        None => None,
    };

    let patch = PatchVoiceInput {
        name: req.name.map(|s| s.trim().to_string()),
        description: req.description.map(|s| s.trim().to_string()),
        language: req.language.map(|s| s.trim().to_string()),
        gender: req.gender.map(|s| s.trim().to_string()),
        age_group: req.age_group.map(|s| s.trim().to_string()),
        style_tags: req.style_tags,
        is_favorite: req.is_favorite,
        speaker_tag,
    };

    match state.store.update_voice(&id, patch) {
        Ok(vp) => (StatusCode::OK, axum::Json(vp)).into_response(),
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_delete_voice(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let managed_dir = match voice_managed_dir(&state.cfg.data_dir, &id) {
        Ok(p) => Some(p),
        Err(_) => None,
    };
    match state.store.delete_voice(&id) {
        Ok(()) => {
            if let Some(dir) = managed_dir {
                if dir.exists() {
                    let _ = tokio::fs::remove_dir_all(&dir).await;
                }
            }
            (StatusCode::OK, axum::Json(json!({ "deleted": true, "id": id }))).into_response()
        }
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_get_voice_preview(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let target = match state.store.get_voice_runtime_target(&id) {
        Ok(Some(t)) => t,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, "not_found", "Voice profile not found", false, None),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    };
    let Some(audio_path_str) = target.audio_path else {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Voice profile has no stored reference audio recording",
            false,
            None,
        );
    };
    let path = PathBuf::from(&audio_path_str);
    let bytes = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                &format!("Failed reading stored voice preview: {e}"),
                false,
                None,
            );
        }
    };
    let ct = match path.extension().and_then(|s| s.to_str()) {
        Some("flac") => "audio/flac",
        Some("ogg") => "audio/ogg",
        _ => "audio/wav",
    };
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
    resp
}

struct ParsedCloneMultipart {
    fields: HashMap<String, String>,
    audio_bytes: Vec<u8>,
    audio_content_type: Option<String>,
}

async fn read_clone_multipart(mut multipart: Multipart) -> Result<ParsedCloneMultipart, (StatusCode, String, String)> {
    let mut fields: HashMap<String, String> = HashMap::new();
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut audio_ct: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, "validation_error".into(), format!("Malformed multipart payload: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "audio_file" {
            if audio_bytes.is_some() {
                return Err((StatusCode::BAD_REQUEST, "validation_error".into(), "Multiple 'audio_file' parts are not allowed".into()));
            }
            audio_ct = field.content_type().map(|s| s.to_string());
            let bytes = field
                .bytes()
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, "validation_error".into(), format!("Failed reading uploaded 'audio_file': {e}")))?;
            audio_bytes = Some(bytes.to_vec());
        } else if !name.is_empty() {
            let txt = field
                .text()
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, "validation_error".into(), format!("Invalid UTF-8 in field '{name}': {e}")))?;
            fields.insert(name, txt);
        }
    }

    let bytes = audio_bytes.ok_or_else(|| {
        (StatusCode::BAD_REQUEST, "validation_error".into(), "Missing required multipart file field 'audio_file'".into())
    })?;

    Ok(ParsedCloneMultipart {
        fields,
        audio_bytes: bytes,
        audio_content_type: audio_ct,
    })
}

struct VerifiedConsentFields {
    owner_type: &'static str,
    rights_holder: String,
    notes: String,
}

fn require_consent_fields(fields: &HashMap<String, String>) -> Result<VerifiedConsentFields, Response> {
    let attested = fields
        .get("consent_attested")
        .and_then(|v| parse_bool_field(v))
        .unwrap_or(false);
    if !attested {
        return Err(api_error(
            StatusCode::FORBIDDEN,
            "consent_required",
            "Documented consent attestation ('consent_attested=true') is mandatory before cloning or storing voice audio",
            false,
            None,
        ));
    }

    let owner_raw = fields.get("owner_type").map(|s| s.as_str()).unwrap_or("");
    let owner_type = match validate_owner_type(owner_raw) {
        Ok(o) => o,
        Err(msg) => {
            return Err(api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                &msg,
                false,
                None,
            ));
        }
    };

    let rights_holder = fields
        .get("rights_holder")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if rights_holder.is_empty() || rights_holder.len() > 200 {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'rights_holder' is required (1..200 characters) when attesting voice consent",
            false,
            None,
        ));
    }

    let notes = fields
        .get("consent_notes")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    Ok(VerifiedConsentFields {
        owner_type,
        rights_holder,
        notes,
    })
}

pub async fn handle_voice_clone(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> Response {
    let parsed = match read_clone_multipart(multipart).await {
        Ok(p) => p,
        Err((status, code, msg)) => return api_error(status, &code, &msg, false, None),
    };

    let consent = match require_consent_fields(&parsed.fields) {
        Ok(c) => c,
        Err(resp) => return resp,
    };

    let voice_name = parsed
        .fields
        .get("voice_name")
        .or_else(|| parsed.fields.get("name"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if voice_name.is_empty() || voice_name.len() > 120 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'voice_name' is required (1..120 characters)",
            false,
            None,
        );
    }

    let ref_text = parsed
        .fields
        .get("ref_text")
        .or_else(|| parsed.fields.get("transcript"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if ref_text.is_empty() || ref_text.len() > 2000 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'ref_text' (reference transcript) is required (1..2000 characters)",
            false,
            None,
        );
    }

    let raw_model = parsed
        .fields
        .get("model_id")
        .or_else(|| parsed.fields.get("model"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let model_id = match raw_model.as_deref() {
        Some("moss-tts-v1.5") => "moss-tts-v1.5".to_string(),
        Some("drama-3") => "drama-3".to_string(),
        Some("drama-3-q4") => "drama-3-q4".to_string(),
        Some("fish-s2-pro") => "fish-s2-pro".to_string(),
        Some("unified") | None => state
            .worker
            .active_model_id()
            .await
            .filter(|m| state.worker.is_model_installed(m))
            .unwrap_or_else(|| "moss-tts-v1.5".to_string()),
        Some(other) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                &format!("Unsupported model_id '{other}'; valid values are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', 'drama-3-q4', and 'unified'"),
                false,
                None,
            );
        }
    };
    if !state.worker.is_model_installed(&model_id) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            &format!("Target engine '{model_id}' is not installed locally"),
            false,
            None,
        );
    }

    let container = match validate_uploaded_audio(
        &parsed.audio_bytes,
        parsed.audio_content_type.as_deref(),
    ) {
        Ok(c) => c,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };

    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_memory",
            &viol.reason,
            true,
            None,
        );
    }

    let voice_id = format!("voice_{}", Uuid::new_v4().simple());
    let recording_id = format!("rec_{}", Uuid::new_v4().simple());
    let consent_id = format!("con_{}", Uuid::new_v4().simple());
    let audio_sha = sha256_hex(&parsed.audio_bytes);

    let voice_dir = match voice_managed_dir(&state.cfg.data_dir, &voice_id) {
        Ok(p) => p,
        Err(msg) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &msg, false, None),
    };
    if let Err(e) = tokio::fs::create_dir_all(&voice_dir).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            &format!("Failed creating managed voice storage dir: {e}"),
            false,
            None,
        );
    }

    let audio_path = voice_dir.join(format!("{recording_id}.{}", container.ext()));
    let codes_path = voice_dir.join(format!("{recording_id}.{}", engine_profile_ext(&model_id)));
    if let Err(e) = tokio::fs::write(&audio_path, &parsed.audio_bytes).await {
        let _ = tokio::fs::remove_dir_all(&voice_dir).await;
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            &format!("Failed persisting uploaded reference audio: {e}"),
            false,
            None,
        );
    }

    let enc_meta = match state
        .enqueue_encode_reference(
            model_id.clone(),
            audio_path.to_string_lossy().into_owned(),
            codes_path.to_string_lossy().into_owned(),
            Some(ref_text.clone()),
        )
        .await
    {
        Ok(val) => val,
        Err((status, err)) => {
            tracing::error!(
                "POST /v1/audio/voice-clone encode failed: status={} code={} message={}",
                status,
                err.code,
                err.message
            );
            let _ = tokio::fs::remove_dir_all(&voice_dir).await;
            return api_error(status, &err.code, &err.message, err.retryable, None);
        }
    };

    let duration_s = enc_meta.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let sample_rate = enc_meta.get("sample_rate").and_then(|v| v.as_i64()).unwrap_or(44100);
    let description = parsed
        .fields
        .get("description")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let language = parsed
        .fields
        .get("language")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(default_lang);
    let gender = parsed
        .fields
        .get("gender")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(default_gender);
    let age_group = parsed
        .fields
        .get("age_group")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(default_age);
    let style_tags = parsed
        .fields
        .get("style_tags")
        .map(|s| parse_style_tags_field(s))
        .unwrap_or_default();

    match state.store.create_cloned_voice_atomic(
        &voice_id,
        &voice_name,
        &description,
        &model_id,
        &language,
        &gender,
        &age_group,
        &style_tags,
        &recording_id,
        &audio_path.to_string_lossy(),
        &audio_sha,
        &ref_text,
        duration_s,
        sample_rate,
        Some(&codes_path.to_string_lossy()),
        &consent_id,
        consent.owner_type,
        &consent.rights_holder,
        &consent.notes,
    ) {
        Ok(vp) => (StatusCode::CREATED, axum::Json(vp)).into_response(),
        Err(e) => {
            let _ = tokio::fs::remove_dir_all(&voice_dir).await;
            map_store_error(e)
        }
    }
}

pub async fn handle_attach_voice_reference(
    State(state): State<Arc<AppState>>,
    Path(voice_id): Path<String>,
    multipart: Multipart,
) -> Response {
    if voice_id == "builtin_speaker_0" || voice_id == "builtin_s2_default" {
        return api_error(
            StatusCode::CONFLICT,
            "conflict",
            &format!("Cannot attach cloned reference audio to system voice '{voice_id}'"),
            false,
            None,
        );
    }
    let existing_voice = match state.store.get_voice(&voice_id) {
        Ok(Some(vp)) => vp,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, "not_found", "Voice profile not found", false, None),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    };

    let parsed = match read_clone_multipart(multipart).await {
        Ok(p) => p,
        Err((status, code, msg)) => return api_error(status, &code, &msg, false, None),
    };

    let consent = match require_consent_fields(&parsed.fields) {
        Ok(c) => c,
        Err(resp) => return resp,
    };

    let ref_text = parsed
        .fields
        .get("ref_text")
        .or_else(|| parsed.fields.get("transcript"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if ref_text.is_empty() || ref_text.len() > 2000 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'ref_text' (reference transcript) is required (1..2000 characters)",
            false,
            None,
        );
    }

    let container = match validate_uploaded_audio(
        &parsed.audio_bytes,
        parsed.audio_content_type.as_deref(),
    ) {
        Ok(c) => c,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };

    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_memory",
            &viol.reason,
            true,
            None,
        );
    }

    let voice_dir = match voice_managed_dir(&state.cfg.data_dir, &voice_id) {
        Ok(p) => p,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };
    if let Err(e) = tokio::fs::create_dir_all(&voice_dir).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            &format!("Failed creating managed voice directory: {e}"),
            false,
            None,
        );
    }

    let encode_engine = parsed
        .fields
        .get("model_id")
        .or_else(|| parsed.fields.get("model"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && *s != "unified")
        .unwrap_or_else(|| {
            if is_supported_model_id(&existing_voice.model_id) {
                existing_voice.model_id.clone()
            } else {
                "moss-tts-v1.5".to_string()
            }
        });
    if !is_supported_model_id(&encode_engine) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Unsupported model_id '{encode_engine}'"),
            false,
            None,
        );
    }
    if !state.worker.is_model_installed(&encode_engine) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            &format!("Target engine '{encode_engine}' is not installed locally"),
            false,
            None,
        );
    }

    let recording_id = format!("rec_{}", Uuid::new_v4().simple());
    let consent_id = format!("con_{}", Uuid::new_v4().simple());
    let audio_sha = sha256_hex(&parsed.audio_bytes);
    let audio_path = voice_dir.join(format!("{recording_id}.{}", container.ext()));
    let codes_path = voice_dir.join(format!("{recording_id}.{}", engine_profile_ext(&encode_engine)));

    if let Err(e) = tokio::fs::write(&audio_path, &parsed.audio_bytes).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            &format!("Failed writing uploaded reference audio: {e}"),
            false,
            None,
        );
    }

    let enc_meta = match state
        .enqueue_encode_reference(
            encode_engine.clone(),
            audio_path.to_string_lossy().into_owned(),
            codes_path.to_string_lossy().into_owned(),
            Some(ref_text.clone()),
        )
        .await
    {
        Ok(val) => val,
        Err((status, err)) => {
            let _ = tokio::fs::remove_file(&audio_path).await;
            let _ = tokio::fs::remove_file(&codes_path).await;
            return api_error(status, &err.code, &err.message, err.retryable, None);
        }
    };

    let duration_s = enc_meta.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let sample_rate = enc_meta.get("sample_rate").and_then(|v| v.as_i64()).unwrap_or(44100);

    match state.store.attach_voice_reference_atomic(
        &voice_id,
        &encode_engine,
        &recording_id,
        &audio_path.to_string_lossy(),
        &audio_sha,
        &ref_text,
        duration_s,
        sample_rate,
        Some(&codes_path.to_string_lossy()),
        &consent_id,
        consent.owner_type,
        &consent.rights_holder,
        &consent.notes,
    ) {
        Ok((vp, stale_paths)) => {
            for old in stale_paths {
                let p = PathBuf::from(&old);
                if p != codes_path && p.exists() {
                    let _ = tokio::fs::remove_file(p).await;
                }
            }
            (StatusCode::OK, axum::Json(vp)).into_response()
        }
        Err(e) => {
            let _ = tokio::fs::remove_file(&audio_path).await;
            let _ = tokio::fs::remove_file(&codes_path).await;
            map_store_error(e)
        }
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct GenerateEngineProfileQuery {
    #[serde(default)]
    pub force: bool,
}

pub async fn handle_generate_voice_engine_profile(
    State(state): State<Arc<AppState>>,
    Path((voice_id, engine_id)): Path<(String, String)>,
    Query(q): Query<GenerateEngineProfileQuery>,
) -> Response {
    if !is_supported_model_id(&engine_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Unsupported engine_id '{engine_id}'; valid engines are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', and 'drama-3-q4'"),
            false,
            None,
        );
    }
    if !state.worker.is_model_installed(&engine_id) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            &format!("Engine '{engine_id}' is not installed locally"),
            false,
            None,
        );
    }

    let vt = match state.store.get_voice_runtime_target_for_engine(&voice_id, &engine_id) {
        Ok(Some(v)) => v,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, "not_found", "Voice identity not found", false, None),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    };

    if !vt.available_engines.iter().any(|e| e == &engine_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Voice '{voice_id}' is an engine-specific prompt identity and does not support '{engine_id}'"),
            false,
            None,
        );
    }
    if vt.origin != "cloned" && vt.audio_path.is_none() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "Built-in prompt voices do not use encoded reference profiles",
            false,
            None,
        );
    }
    if !vt.has_valid_consent {
        return api_error(
            StatusCode::FORBIDDEN,
            "consent_required",
            &format!("Voice '{voice_id}' does not have valid consent authorization; profile generation refused"),
            false,
            None,
        );
    }

    let (Some(rec_id), Some(audio_path)) = (vt.recording_id.clone(), vt.audio_path.clone()) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Voice '{voice_id}' has no primary audio recording to encode"),
            false,
            None,
        );
    };
    let transcript = vt.transcript.clone().unwrap_or_default();
    if transcript.trim().is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Voice '{voice_id}' is missing transcript metadata"),
            false,
            None,
        );
    }

    if !q.force
        && vt.engine_profile_status.as_deref() == Some("ready")
        && vt.engine_profile_path.as_ref().is_some_and(|p| PathBuf::from(p).exists())
    {
        match state.store.get_voice(&voice_id) {
            Ok(Some(vp)) => {
                let ep = vp.engine_profiles.iter().find(|p| p.engine_id == engine_id).cloned();
                return (
                    StatusCode::OK,
                    axum::Json(json!({
                        "reused": true,
                        "voice": vp,
                        "engine_profile": ep,
                    })),
                )
                    .into_response();
            }
            Ok(None) => return api_error(StatusCode::NOT_FOUND, "not_found", "Voice identity not found", false, None),
            Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
        }
    }

    let voice_dir = match voice_managed_dir(&state.cfg.data_dir, &voice_id) {
        Ok(d) => d,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };
    let out_profile_path = voice_dir.join(format!("{rec_id}.{}", engine_profile_ext(&engine_id)));

    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "no_memory", &viol.reason, true, None);
    }

    let spec = EnsureVoiceProfileSpec {
        voice_id: voice_id.clone(),
        recording_id: rec_id,
        engine_id: engine_id.clone(),
        audio_path,
        out_profile_path: out_profile_path.to_string_lossy().into_owned(),
        transcript,
        force: q.force,
    };

    match state.enqueue_ensure_voice_profile(spec).await {
        Ok((_, reused)) => match state.store.get_voice(&voice_id) {
            Ok(Some(vp)) => {
                let ep = vp.engine_profiles.iter().find(|p| p.engine_id == engine_id).cloned();
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "reused": reused,
                        "voice": vp,
                        "engine_profile": ep,
                    })),
                )
                    .into_response()
            }
            Ok(None) => api_error(StatusCode::NOT_FOUND, "not_found", "Voice identity not found", false, None),
            Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
        },
        Err((status, err)) => api_error(status, &err.code, &err.message, err.retryable, None),
    }
}

pub async fn handle_revoke_voice_consent(
    State(state): State<Arc<AppState>>,
    Path(voice_id): Path<String>,
) -> Response {
    match state.store.revoke_voice_consent(&voice_id) {
        Ok((vp, removed_paths)) => {
            for old in removed_paths {
                let p = PathBuf::from(&old);
                if p.exists() {
                    let _ = tokio::fs::remove_file(p).await;
                }
            }
            (
                StatusCode::OK,
                axum::Json(json!({
                    "revoked": true,
                    "voice": vp,
                })),
            )
                .into_response()
        }
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_list_characters(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CharacterQueryParams>,
) -> Response {
    let filter = CharacterListFilter {
        voice_profile_id: q.voice_profile_id,
        language: q.language,
        query: q.q,
    };
    match state.store.list_characters(&filter) {
        Ok(chars) => (StatusCode::OK, axum::Json(json!({ "characters": chars }))).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

pub async fn handle_create_character(
    State(state): State<Arc<AppState>>,
    axum::Json(req): axum::Json<CreateCharacterRequest>,
) -> Response {
    let name = req.name.trim();
    if name.is_empty() || name.len() > 120 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'name' must be between 1 and 120 characters",
            false,
            None,
        );
    }
    if let Err(msg) = validate_character_settings(&req.settings) {
        return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None);
    }
    let color = match validate_hex_color(&req.avatar_color) {
        Ok(c) => c,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };

    let id = format!("char_{}", Uuid::new_v4().simple());
    match state.store.create_character(
        &id,
        name,
        req.description.trim(),
        req.voice_profile_id.as_deref(),
        req.language.trim(),
        req.default_instructions.trim(),
        &req.settings,
        &color,
    ) {
        Ok(ch) => (StatusCode::CREATED, axum::Json(ch)).into_response(),
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_get_character(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.get_character(&id) {
        Ok(Some(ch)) => (StatusCode::OK, axum::Json(ch)).into_response(),
        Ok(None) => api_error(StatusCode::NOT_FOUND, "not_found", "Character profile not found", false, None),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

pub async fn handle_patch_character(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    axum::Json(req): axum::Json<PatchCharacterRequest>,
) -> Response {
    if let Some(ref n) = req.name {
        if n.trim().is_empty() || n.trim().len() > 120 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "'name' must be between 1 and 120 characters",
                false,
                None,
            );
        }
    }
    if let Some(ref settings) = req.settings {
        if let Err(msg) = validate_character_settings(settings) {
            return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None);
        }
    }
    let avatar_color = match req.avatar_color {
        Some(ref c) => match validate_hex_color(c) {
            Ok(v) => Some(v),
            Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
        },
        None => None,
    };

    match state.store.update_character(
        &id,
        req.name.map(|s| s.trim().to_string()),
        req.description.map(|s| s.trim().to_string()),
        req.voice_profile_id,
        req.language.map(|s| s.trim().to_string()),
        req.default_instructions.map(|s| s.trim().to_string()),
        req.settings,
        avatar_color,
    ) {
        Ok(ch) => (StatusCode::OK, axum::Json(ch)).into_response(),
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_delete_character(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.delete_character(&id) {
        Ok(prev_avatar) => {
            if let Some(p) = prev_avatar {
                let _ = tokio::fs::remove_file(&p).await;
            }
            if let Ok(cdir) = character_managed_dir(&state.cfg.data_dir, &id) {
                if cdir.exists() {
                    let _ = tokio::fs::remove_dir_all(&cdir).await;
                }
            }
            (StatusCode::OK, axum::Json(json!({ "deleted": true, "id": id }))).into_response()
        }
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_upload_character_avatar(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    mut multipart: Multipart,
) -> Response {
    if let Err(e) = state.store.get_character_avatar_path(&id) {
        return map_store_error(e);
    }

    let mut image_bytes: Option<Vec<u8>> = None;
    let mut image_ct: Option<String> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if matches!(name.as_str(), "image_file" | "file" | "avatar") {
            if image_bytes.is_some() {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "validation_error",
                    "Multiple image parts are not allowed",
                    false,
                    None,
                );
            }
            image_ct = field.content_type().map(|s| s.to_string());
            match field.bytes().await {
                Ok(b) => image_bytes = Some(b.to_vec()),
                Err(e) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "validation_error",
                        &format!("Failed reading uploaded image: {e}"),
                        false,
                        None,
                    );
                }
            }
        }
    }

    let Some(bytes) = image_bytes else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "Missing required multipart file field 'image_file'",
            false,
            None,
        );
    };

    let container = match validate_uploaded_image(&bytes, image_ct.as_deref()) {
        Ok(c) => c,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };

    let char_dir = match character_managed_dir(&state.cfg.data_dir, &id) {
        Ok(d) => d,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
    };
    if let Err(e) = tokio::fs::create_dir_all(&char_dir).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            &format!("Failed creating managed character directory: {e}"),
            false,
            None,
        );
    }

    let file_name = format!("avatar_{}.{}", Uuid::new_v4().simple(), container.ext());
    let dest_path = char_dir.join(file_name);
    if let Err(e) = tokio::fs::write(&dest_path, &bytes).await {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            &format!("Failed writing character avatar image: {e}"),
            false,
            None,
        );
    }

    let dest_str = dest_path.to_string_lossy().into_owned();
    match state.store.set_character_avatar(&id, Some(&dest_str)) {
        Ok((updated, prev_opt)) => {
            if let Some(prev) = prev_opt {
                if prev != dest_str {
                    let _ = tokio::fs::remove_file(&prev).await;
                }
            }
            (StatusCode::OK, axum::Json(updated)).into_response()
        }
        Err(e) => {
            let _ = tokio::fs::remove_file(&dest_path).await;
            map_store_error(e)
        }
    }
}

pub async fn handle_get_character_avatar(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let avatar_path = match state.store.get_character_avatar_path(&id) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "not_found",
                "Character has no uploaded avatar image",
                false,
                None,
            );
        }
        Err(e) => return map_store_error(e),
    };

    let path = PathBuf::from(&avatar_path);
    let bytes = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(_) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "not_found",
                "Stored character avatar file missing",
                false,
                None,
            );
        }
    };

    let ct = match path.extension().and_then(|s| s.to_str()) {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        _ => "image/png",
    };

    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

pub async fn handle_delete_character_avatar(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.set_character_avatar(&id, None) {
        Ok((updated, prev_opt)) => {
            if let Some(prev) = prev_opt {
                let _ = tokio::fs::remove_file(&prev).await;
            }
            (StatusCode::OK, axum::Json(updated)).into_response()
        }
        Err(e) => map_store_error(e),
    }
}

pub async fn handle_import_voices(State(state): State<Arc<AppState>>) -> Response {
    match state.store.run_legacy_voice_import() {
        Ok(summary) => (StatusCode::OK, axum::Json(summary)).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

pub async fn handle_voice_compatibility(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.store.get_voice(&id) {
        Ok(Some(vp)) => (
            StatusCode::OK,
            axum::Json(json!({
                "voice_id": vp.id,
                "name": vp.name,
                "origin": vp.origin,
                "has_reference": vp.has_reference,
                "available_engines": vp.available_engines,
                "engine_profiles": vp.engine_profiles,
                "consent_valid": vp.consent.as_ref().is_some_and(|c| c.attestation_ok),
            })),
        )
            .into_response(),
        Ok(None) => api_error(StatusCode::NOT_FOUND, "not_found", "Voice profile not found", false, None),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

#[derive(Debug, Deserialize)]
pub struct AssignCharacterVoiceRequest {
    pub voice_profile_id: Option<String>,
}

pub async fn handle_assign_character_voice(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    axum::Json(req): axum::Json<AssignCharacterVoiceRequest>,
) -> Response {
    match state
        .store
        .update_character(&id, None, None, Some(req.voice_profile_id), None, None, None, None)
    {
        Ok(ch) => (StatusCode::OK, axum::Json(ch)).into_response(),
        Err(e) => map_store_error(e),
    }
}
