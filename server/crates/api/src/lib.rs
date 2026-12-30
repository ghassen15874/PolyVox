//! Drama3 Local Inference HTTP API (Axum) + single-GPU FIFO scheduler + Linux PSI guard.

pub mod downloads;
pub mod media;
pub mod paths;
pub mod psi;
pub mod store;
pub mod voices_characters;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, Mutex};
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use downloads::DownloadManager;
use engine_client::{
    is_supported_model_id, JobProgressEvent, ProtocolError, ReferenceSpec, TtsGenerateParams,
    WorkerClientError, WorkerConfig, WorkerManager,
};
use media::{compose_character_prompt, validate_path_inside_data_dir, voice_managed_dir};
use paths::{probe_host_capabilities, resolve_runtime_paths, HostCapabilities};
use psi::{check_memory_readiness, sample_memory_snapshot, MemoryGuardConfig};
use store::{engine_profile_ext, CharacterSettings, PersistedJobRecord, SqliteStore};
use voices_characters::{
    handle_assign_character_voice, handle_attach_voice_reference, handle_create_character,
    handle_create_voice, handle_delete_character, handle_delete_character_avatar,
    handle_delete_voice, handle_generate_voice_engine_profile, handle_get_character,
    handle_get_character_avatar, handle_get_voice, handle_get_voice_preview,
    handle_import_voices, handle_list_characters, handle_list_voices, handle_patch_character,
    handle_patch_voice, handle_revoke_voice_consent, handle_upload_character_avatar,
    handle_voice_clone, handle_voice_compatibility,
};

const OPENAPI_JSON: &str = include_str!("../../../openapi.json");

#[derive(Debug, Clone)]
pub struct ApiConfig {
    pub bind_addr: SocketAddr,
    pub data_dir: PathBuf,
    pub allow_non_loopback: bool,
    pub memory_guard: MemoryGuardConfig,
    pub max_queue_depth: usize,
}

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub input: String,
    pub voice: Option<String>,
    pub voice_id: Option<String>,
    pub character_id: Option<String>,
    pub character: Option<String>,
    #[serde(default = "default_true")]
    pub apply_character_defaults: bool,
    pub language: Option<String>,
    #[serde(default = "default_format")]
    pub response_format: String,
    pub max_new_frames: Option<u32>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    #[serde(default = "default_seed")]
    pub seed: Option<u64>,
    #[serde(default = "default_max_prompt_rows")]
    pub max_prompt_rows: u32,
    #[serde(rename = "async", default)]
    pub is_async: bool,
    #[serde(default)]
    pub auto_fallback: bool,
    pub reference: Option<ReferenceSpec>,
}

fn default_true() -> bool {
    true
}
fn default_model() -> String {
    "moss-tts-v1.5".to_string()
}
fn default_format() -> String {
    "wav".to_string()
}
fn default_seed() -> Option<u64> {
    Some(42)
}
fn default_max_prompt_rows() -> u32 {
    2048
}

#[derive(Debug, Clone, Serialize)]
struct JobStatusSnapshot {
    id: String,
    status: String,
    model_id: String,
    voice_id: Option<String>,
    character_id: Option<String>,
    language: String,
    input_text: String,
    progress: Option<Value>,
    result: Option<Value>,
    error: Option<ProtocolError>,
}

struct RuntimeJob {
    id: String,
    status: String,
    model_id: String,
    voice_id: Option<String>,
    character_id: Option<String>,
    language: String,
    input_text: String,
    cancel_requested: bool,
    progress: Option<Value>,
    result: Option<Value>,
    error: Option<ProtocolError>,
    waiters: Vec<oneshot::Sender<Result<Value, (StatusCode, ProtocolError)>>>,
}

impl RuntimeJob {
    fn snapshot(&self) -> JobStatusSnapshot {
        JobStatusSnapshot {
            id: self.id.clone(),
            status: self.status.clone(),
            model_id: self.model_id.clone(),
            voice_id: self.voice_id.clone(),
            character_id: self.character_id.clone(),
            language: self.language.clone(),
            input_text: self.input_text.clone(),
            progress: self.progress.clone(),
            result: self.result.clone(),
            error: self.error.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EnsureVoiceProfileSpec {
    pub voice_id: String,
    pub recording_id: String,
    pub engine_id: String,
    pub audio_path: String,
    pub out_profile_path: String,
    pub transcript: String,
    pub force: bool,
}

enum QueuedTask {
    TtsGenerate {
        job_id: String,
        params: TtsGenerateParams,
        pending_profile: Option<EnsureVoiceProfileSpec>,
        auto_fallback: bool,
        pre_fallback_reason: Option<String>,
    },
    EncodeReference {
        model_id: String,
        audio_path: String,
        out_codes_path: String,
        transcript: Option<String>,
        reply_tx: oneshot::Sender<Result<Value, (StatusCode, ProtocolError)>>,
    },
    EnsureVoiceEngineProfile {
        spec: EnsureVoiceProfileSpec,
        reply_tx: oneshot::Sender<Result<(String, bool), (StatusCode, ProtocolError)>>,
    },
    SelectModel {
        model_id: String,
        reply_tx: oneshot::Sender<Result<Value, (StatusCode, ProtocolError)>>,
    },
}

pub struct AppState {
    pub cfg: ApiConfig,
    pub worker: Arc<WorkerManager>,
    pub store: Arc<SqliteStore>,
    pub downloads: Arc<DownloadManager>,
    pub host_caps: HostCapabilities,
    jobs: Mutex<HashMap<String, RuntimeJob>>,
    active_job: Mutex<Option<String>>,
    queue_tx: mpsc::Sender<QueuedTask>,
}

impl AppState {
    pub fn build(
        cfg: ApiConfig,
        worker_cfg: WorkerConfig,
    ) -> Result<Arc<Self>, String> {
        if !cfg.bind_addr.ip().is_loopback() && !cfg.allow_non_loopback {
            return Err(format!(
                "Security error: refusing to bind to non-loopback address {} without explicit authorization",
                cfg.bind_addr
            ));
        }

        std::fs::create_dir_all(cfg.data_dir.join("outputs"))
            .map_err(|e| format!("Failed creating outputs dir: {e}"))?;
        std::fs::create_dir_all(cfg.data_dir.join("voices"))
            .map_err(|e| format!("Failed creating voices dir: {e}"))?;
        std::fs::create_dir_all(cfg.data_dir.join("characters"))
            .map_err(|e| format!("Failed creating characters dir: {e}"))?;

        let store = Arc::new(SqliteStore::open(&cfg.data_dir.join("drama3.db"))?);
        let downloads = Arc::new(DownloadManager::new(worker_cfg.clone(), store.clone()));
        let worker = Arc::new(WorkerManager::new(worker_cfg));
        let host_caps = probe_host_capabilities(&resolve_runtime_paths());
        let (queue_tx, queue_rx) = mpsc::channel::<QueuedTask>(cfg.max_queue_depth.max(1));

        let state = Arc::new(Self {
            cfg,
            worker,
            store,
            downloads,
            host_caps,
            jobs: Mutex::new(HashMap::new()),
            active_job: Mutex::new(None),
            queue_tx,
        });

        spawn_progress_consumer(state.clone());
        spawn_fifo_scheduler(state.clone(), queue_rx);
        Ok(state)
    }

    pub async fn shutdown(&self) {
        self.downloads.shutdown_all().await;
        self.worker.shutdown().await;
    }

    pub async fn enqueue_encode_reference(
        &self,
        model_id: String,
        audio_path: String,
        out_codes_path: String,
        transcript: Option<String>,
    ) -> Result<Value, (StatusCode, ProtocolError)> {
        let (tx, rx) = oneshot::channel();
        if self
            .queue_tx
            .try_send(QueuedTask::EncodeReference {
                model_id,
                audio_path,
                out_codes_path,
                transcript,
                reply_tx: tx,
            })
            .is_err()
        {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                ProtocolError {
                    code: "busy".into(),
                    message: "GPU scheduler queue is full; try again shortly".into(),
                    detail: String::new(),
                    retryable: true,
                },
            ));
        }

        match rx.await {
            Ok(res) => res,
            Err(_) => Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ProtocolError {
                    code: "internal".into(),
                    message: "GPU reference encode channel dropped unexpectedly".into(),
                    detail: String::new(),
                    retryable: false,
                },
            )),
        }
    }

    pub async fn enqueue_ensure_voice_profile(
        &self,
        spec: EnsureVoiceProfileSpec,
    ) -> Result<(String, bool), (StatusCode, ProtocolError)> {
        let (tx, rx) = oneshot::channel();
        if self
            .queue_tx
            .try_send(QueuedTask::EnsureVoiceEngineProfile { spec, reply_tx: tx })
            .is_err()
        {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                ProtocolError {
                    code: "busy".into(),
                    message: "GPU scheduler queue is full; try again shortly".into(),
                    detail: String::new(),
                    retryable: true,
                },
            ));
        }

        match rx.await {
            Ok(res) => res,
            Err(_) => Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ProtocolError {
                    code: "internal".into(),
                    message: "Engine profile generation channel dropped unexpectedly".into(),
                    detail: String::new(),
                    retryable: false,
                },
            )),
        }
    }

    pub async fn enqueue_select_model(
        &self,
        model_id: String,
    ) -> Result<Value, (StatusCode, ProtocolError)> {
        let (tx, rx) = oneshot::channel();
        if self
            .queue_tx
            .try_send(QueuedTask::SelectModel {
                model_id,
                reply_tx: tx,
            })
            .is_err()
        {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                ProtocolError {
                    code: "busy".into(),
                    message: "GPU scheduler queue is full; try again shortly".into(),
                    detail: String::new(),
                    retryable: true,
                },
            ));
        }
        match rx.await {
            Ok(res) => res,
            Err(_) => Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ProtocolError {
                    code: "internal".into(),
                    message: "Model switch channel dropped unexpectedly".into(),
                    detail: String::new(),
                    retryable: false,
                },
            )),
        }
    }
}

fn spawn_progress_consumer(state: Arc<AppState>) {
    let (tx, mut rx) = mpsc::unbounded_channel::<JobProgressEvent>();
    let state_worker = state.clone();
    tokio::spawn(async move {
        state_worker.worker.set_progress_sink(tx).await;
    });
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            let mut jobs = state.jobs.lock().await;
            if let Some(job) = jobs.get_mut(&ev.job_id) {
                job.progress = Some(ev.data);
            }
        }
    });
}

async fn ensure_voice_profile_on_worker(
    state: &Arc<AppState>,
    spec: &EnsureVoiceProfileSpec,
) -> Result<(String, bool), (StatusCode, ProtocolError)> {
    match state
        .store
        .get_voice_runtime_target_for_engine(&spec.voice_id, &spec.engine_id)
    {
        Ok(Some(vt)) => {
            if !vt.has_valid_consent {
                return Err((
                    StatusCode::FORBIDDEN,
                    ProtocolError {
                        code: "consent_required".into(),
                        message: format!(
                            "Voice '{}' lacks valid consent authorization",
                            spec.voice_id
                        ),
                        detail: String::new(),
                        retryable: false,
                    },
                ));
            }
            if !spec.force
                && vt.engine_profile_status.as_deref() == Some("ready")
                && vt
                    .engine_profile_path
                    .as_ref()
                    .is_some_and(|p| std::path::Path::new(p).exists())
            {
                return Ok((vt.engine_profile_path.unwrap(), true));
            }
        }
        Ok(None) => {
            return Err((
                StatusCode::NOT_FOUND,
                ProtocolError {
                    code: "not_found".into(),
                    message: format!("Voice '{}' no longer exists", spec.voice_id),
                    detail: String::new(),
                    retryable: false,
                },
            ));
        }
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ProtocolError {
                    code: "internal".into(),
                    message: e,
                    detail: String::new(),
                    retryable: false,
                },
            ));
        }
    }

    let _ = state.store.set_voice_engine_profile_status(
        &spec.voice_id,
        &spec.engine_id,
        Some(&spec.recording_id),
        "generating",
        None,
        None,
    );

    match state
        .worker
        .voice_encode_ref(
            &spec.engine_id,
            &spec.audio_path,
            &spec.out_profile_path,
            Some(&spec.transcript),
        )
        .await
    {
        Ok(_) => {
            if let Err(se) = state.store.set_voice_engine_profile_status(
                &spec.voice_id,
                &spec.engine_id,
                Some(&spec.recording_id),
                "ready",
                Some(&spec.out_profile_path),
                None,
            ) {
                let (_, msg) = se.into_tuple();
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    ProtocolError {
                        code: "internal".into(),
                        message: msg,
                        detail: String::new(),
                        retryable: false,
                    },
                ));
            }
            Ok((spec.out_profile_path.clone(), false))
        }
        Err(werr) => {
            let _ = tokio::fs::remove_file(&spec.out_profile_path).await;
            let _ = state.store.set_voice_engine_profile_status(
                &spec.voice_id,
                &spec.engine_id,
                Some(&spec.recording_id),
                "failed",
                None,
                Some(werr.message()),
            );
            let (_, http_code) = map_worker_error_status(&werr);
            Err((
                http_code,
                ProtocolError {
                    code: werr.code().to_string(),
                    message: werr.message().to_string(),
                    detail: String::new(),
                    retryable: werr.retryable(),
                },
            ))
        }
    }
}

fn spawn_fifo_scheduler(state: Arc<AppState>, mut queue_rx: mpsc::Receiver<QueuedTask>) {
    tokio::spawn(async move {
        while let Some(task) = queue_rx.recv().await {
            match task {
                QueuedTask::EncodeReference {
                    model_id,
                    audio_path,
                    out_codes_path,
                    transcript,
                    reply_tx,
                } => {
                    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
                        let err = ProtocolError {
                            code: "no_memory".into(),
                            message: viol.reason,
                            detail: serde_json::to_string(&viol.snapshot).unwrap_or_default(),
                            retryable: true,
                        };
                        let _ = reply_tx.send(Err((StatusCode::SERVICE_UNAVAILABLE, err)));
                        continue;
                    }
                    {
                        let mut active = state.active_job.lock().await;
                        *active = Some("encode_reference".into());
                    }
                    let exec_res = state
                        .worker
                        .voice_encode_ref(
                            &model_id,
                            &audio_path,
                            &out_codes_path,
                            transcript.as_deref(),
                        )
                        .await;
                    {
                        let mut active = state.active_job.lock().await;
                        *active = None;
                    }
                    match exec_res {
                        Ok(data) => {
                            let _ = reply_tx.send(Ok(data));
                        }
                        Err(werr) => {
                            let (_, http_code) = map_worker_error_status(&werr);
                            let p_err = ProtocolError {
                                code: werr.code().to_string(),
                                message: werr.message().to_string(),
                                detail: String::new(),
                                retryable: werr.retryable(),
                            };
                            let _ = reply_tx.send(Err((http_code, p_err)));
                        }
                    }
                }
                QueuedTask::EnsureVoiceEngineProfile { spec, reply_tx } => {
                    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
                        let err = ProtocolError {
                            code: "no_memory".into(),
                            message: viol.reason,
                            detail: serde_json::to_string(&viol.snapshot).unwrap_or_default(),
                            retryable: true,
                        };
                        let _ = reply_tx.send(Err((StatusCode::SERVICE_UNAVAILABLE, err)));
                        continue;
                    }
                    {
                        let mut active = state.active_job.lock().await;
                        *active = Some("encode_reference".into());
                    }
                    let res = ensure_voice_profile_on_worker(&state, &spec).await;
                    {
                        let mut active = state.active_job.lock().await;
                        *active = None;
                    }
                    let _ = reply_tx.send(res);
                }
                QueuedTask::SelectModel { model_id, reply_tx } => {
                    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
                        let err = ProtocolError {
                            code: "no_memory".into(),
                            message: viol.reason,
                            detail: serde_json::to_string(&viol.snapshot).unwrap_or_default(),
                            retryable: true,
                        };
                        let _ = reply_tx.send(Err((StatusCode::SERVICE_UNAVAILABLE, err)));
                        continue;
                    }
                    {
                        let mut active = state.active_job.lock().await;
                        *active = Some("switch_model".into());
                    }
                    let res = state.worker.ensure_engine(&model_id).await;
                    {
                        let mut active = state.active_job.lock().await;
                        *active = None;
                    }
                    match res {
                        Ok(info) => {
                            let catalog = state.worker.models_list().await.unwrap_or_else(|_| json!({}));
                            let _ = reply_tx.send(Ok(json!({
                                "active_model_id": info.model_id,
                                "worker_pid": info.pid,
                                "models": catalog.get("models").cloned().unwrap_or_else(|| json!([])),
                            })));
                        }
                        Err(werr) => {
                            let (_, http_code) = map_worker_error_status(&werr);
                            let p_err = ProtocolError {
                                code: werr.code().to_string(),
                                message: werr.message().to_string(),
                                detail: String::new(),
                                retryable: werr.retryable(),
                            };
                            let _ = reply_tx.send(Err((http_code, p_err)));
                        }
                    }
                }
                QueuedTask::TtsGenerate {
                    job_id,
                    mut params,
                    pending_profile,
                    auto_fallback,
                    pre_fallback_reason,
                } => {
                    // Check if cancelled while waiting in FIFO queue before touching GPU/worker.
                    {
                        let mut jobs = state.jobs.lock().await;
                        let Some(job) = jobs.get_mut(&job_id) else {
                            continue;
                        };
                        if job.cancel_requested {
                            let err = ProtocolError {
                                code: "cancelled".into(),
                                message: "Job cancelled while queued".into(),
                                detail: String::new(),
                                retryable: true,
                            };
                            job.status = "cancelled".into();
                            job.error = Some(err.clone());
                            let waiters = std::mem::take(&mut job.waiters);
                            drop(jobs);
                            let _ = state.store.mark_terminal_error(
                                &job_id,
                                "cancelled",
                                &err.code,
                                &err.message,
                            );
                            for w in waiters {
                                let _ = w.send(Err((StatusCode::CONFLICT, err.clone())));
                            }
                            continue;
                        }
                        job.status = "running".into();
                    }

                    let requested_model_id = params.model_id.clone();
                    let mut fallback_reason = pre_fallback_reason;

                    if params.model_id != "fallback-tts" {
                        if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
                            if auto_fallback {
                                if let Some(fb) = pick_installed_fallback_engine(&state, &params.model_id) {
                                    tracing::warn!(job_id = %job_id, from = %params.model_id, to = %fb, reason = %viol.reason, "Memory guard triggered; switching to installed fallback engine");
                                    fallback_reason = Some(viol.reason);
                                    params.model_id = fb.to_string();
                                    params.reference = None;
                                } else {
                                    let err = ProtocolError {
                                        code: "no_memory".into(),
                                        message: viol.reason,
                                        detail: serde_json::to_string(&viol.snapshot).unwrap_or_default(),
                                        retryable: true,
                                    };
                                    finish_job_error(
                                        &state,
                                        &job_id,
                                        "failed",
                                        StatusCode::SERVICE_UNAVAILABLE,
                                        err,
                                    )
                                    .await;
                                    continue;
                                }
                            } else {
                                let err = ProtocolError {
                                    code: "no_memory".into(),
                                    message: viol.reason,
                                    detail: serde_json::to_string(&viol.snapshot).unwrap_or_default(),
                                    retryable: true,
                                };
                                finish_job_error(
                                    &state,
                                    &job_id,
                                    "failed",
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    err,
                                )
                                .await;
                                continue;
                            }
                        }
                    }

                    {
                        let mut active = state.active_job.lock().await;
                        *active = Some(job_id.clone());
                    }
                    let _ = state.store.mark_running(&job_id);

                    if params.model_id == requested_model_id && params.model_id != "fallback-tts" {
                        if let Some(spec) = pending_profile {
                            {
                                let mut jobs = state.jobs.lock().await;
                                if let Some(job) = jobs.get_mut(&job_id) {
                                    job.progress = Some(json!({
                                        "stage": "encoding_voice_profile",
                                        "engine_id": spec.engine_id,
                                        "voice_id": spec.voice_id,
                                    }));
                                }
                            }
                            match ensure_voice_profile_on_worker(&state, &spec).await {
                                Ok((profile_path, _reused)) => {
                                    params.reference = Some(ReferenceSpec {
                                        text: spec.transcript,
                                        audio_path: None,
                                        codes_path: Some(profile_path),
                                    });
                                }
                                Err((http_code, p_err)) => {
                                    if auto_fallback && http_code != StatusCode::CONFLICT {
                                        if let Some(fb) = pick_installed_fallback_engine(&state, &params.model_id) {
                                            tracing::warn!(job_id = %job_id, to = %fb, err = %p_err.message, "Reference encoding failed; auto-falling back");
                                            fallback_reason = Some(p_err.message);
                                            params.model_id = fb.to_string();
                                            params.reference = None;
                                        } else {
                                            {
                                                let mut active = state.active_job.lock().await;
                                                *active = None;
                                            }
                                            finish_job_error(&state, &job_id, "failed", http_code, p_err).await;
                                            continue;
                                        }
                                    } else {
                                        {
                                            let mut active = state.active_job.lock().await;
                                            *active = None;
                                        }
                                        let status_str = if http_code == StatusCode::CONFLICT {
                                            "cancelled"
                                        } else {
                                            "failed"
                                        };
                                        finish_job_error(&state, &job_id, status_str, http_code, p_err).await;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    let mut exec_res = state.worker.tts_generate(&params).await;

                    if let Err(ref werr) = exec_res {
                        let recoverable = matches!(werr.code(), "no_memory" | "not_ready" | "worker_exited" | "internal");
                        if auto_fallback && recoverable {
                            if let Some(fb) = pick_installed_fallback_engine(&state, &params.model_id) {
                                tracing::warn!(
                                    job_id = %job_id,
                                    from_model = %params.model_id,
                                    to_model = %fb,
                                    err = %werr.message(),
                                    "Engine synthesis failed; retrying on already-installed fallback engine"
                                );
                                fallback_reason = Some(werr.message().to_string());
                                params.model_id = fb.to_string();
                                params.reference = None;
                                {
                                    let mut jobs = state.jobs.lock().await;
                                    if let Some(job) = jobs.get_mut(&job_id) {
                                        job.progress = Some(json!({
                                            "stage": "engine_fallback",
                                            "requested_model_id": requested_model_id,
                                            "fallback_model_id": fb,
                                        }));
                                    }
                                }
                                exec_res = state.worker.tts_generate(&params).await;
                            }
                        }
                    }

                    {
                        let mut active = state.active_job.lock().await;
                        *active = None;
                    }

                    match exec_res {
                        Ok(mut data) => {
                            if let Some(reason) = fallback_reason {
                                if let Some(obj) = data.as_object_mut() {
                                    obj.insert("fallback_used".into(), Value::Bool(true));
                                    obj.insert("requested_model_id".into(), Value::String(requested_model_id));
                                    obj.insert("actual_model_id".into(), Value::String(params.model_id.clone()));
                                    obj.insert("fallback_reason".into(), Value::String(reason));
                                }
                            }
                            finish_job_success(&state, &job_id, data).await;
                        }
                        Err(werr) => {
                            let (status_str, http_code) = map_worker_error_status(&werr);
                            let p_err = ProtocolError {
                                code: werr.code().to_string(),
                                message: werr.message().to_string(),
                                detail: String::new(),
                                retryable: werr.retryable(),
                            };
                            finish_job_error(&state, &job_id, status_str, http_code, p_err).await;
                        }
                    }
                }
            }
        }
    });
}

fn pick_installed_fallback_engine(state: &AppState, exclude_model_id: &str) -> Option<&'static str> {
    // Prefer already-installed engines that run on the detected host hardware; never trigger extra downloads.
    let candidates: &[&str] = if state.host_caps.has_cuda {
        &["moss-tts-v1.5", "drama-3-q4", "fish-s2-pro", "drama-3", "fallback-tts"]
    } else {
        &["fallback-tts"]
    };
    candidates
        .iter()
        .copied()
        .find(|&id| id != exclude_model_id && state.worker.is_model_installed(id))
}

fn map_worker_error_status(err: &WorkerClientError) -> (&'static str, StatusCode) {
    match err.code() {
        "cancelled" => ("cancelled", StatusCode::CONFLICT),
        "validation_error" => ("failed", StatusCode::BAD_REQUEST),
        "no_memory" | "busy" | "not_ready" | "worker_exited" | "timeout" => {
            ("failed", StatusCode::SERVICE_UNAVAILABLE)
        }
        _ => ("failed", StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn finish_job_success(state: &Arc<AppState>, job_id: &str, data: Value) {
    let wav_path = data.get("wav_path").and_then(Value::as_str).unwrap_or("");
    let wav_sha = data.get("wav_sha256").and_then(Value::as_str).unwrap_or("");
    let sr = data.get("sample_rate").and_then(Value::as_i64).unwrap_or(44100);
    let dur = data.get("duration_s").and_then(Value::as_f64).unwrap_or(0.0);
    let frames = data.get("generated_frames").and_then(Value::as_i64).unwrap_or(0);
    let eos = data.get("natural_eos").and_then(Value::as_bool).unwrap_or(false);
    let e2e = data.get("total_e2e_s").and_then(Value::as_f64).unwrap_or(0.0);

    let _ = state
        .store
        .mark_completed(job_id, wav_path, wav_sha, sr, dur, frames, eos, e2e);

    let voice_id_used = {
        let mut jobs = state.jobs.lock().await;
        if let Some(job) = jobs.get_mut(job_id) {
            job.status = "completed".into();
            job.result = Some(data.clone());
            let waiters = std::mem::take(&mut job.waiters);
            for w in waiters {
                let _ = w.send(Ok(data.clone()));
            }
            job.voice_id.clone()
        } else {
            None
        }
    };
    if let Some(ref vid) = voice_id_used {
        let _ = state.store.mark_voice_used(vid);
    }
}

async fn finish_job_error(
    state: &Arc<AppState>,
    job_id: &str,
    status_str: &str,
    http_code: StatusCode,
    err: ProtocolError,
) {
    let _ = state
        .store
        .mark_terminal_error(job_id, status_str, &err.code, &err.message);

    let mut jobs = state.jobs.lock().await;
    if let Some(job) = jobs.get_mut(job_id) {
        job.status = status_str.to_string();
        job.error = Some(err.clone());
        let waiters = std::mem::take(&mut job.waiters);
        for w in waiters {
            let _ = w.send(Err((http_code, err.clone())));
        }
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let upload_routes = Router::new()
        .route("/v1/audio/voice-clone", post(handle_voice_clone))
        .route("/v1/voices/:id/reference", post(handle_attach_voice_reference))
        .route(
            "/v1/characters/:id/avatar",
            post(handle_upload_character_avatar),
        )
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(RequestBodyLimitLayer::new(64 * 1024 * 1024));

    let json_routes = Router::new()
        .route("/health", get(handle_health))
        .route("/openapi.json", get(handle_openapi))
        .route("/v1/models", get(handle_models))
        .route("/v1/models/downloads", get(handle_list_model_downloads))
        .route("/v1/models/:id/download", post(handle_start_model_download).delete(handle_cancel_model_download))
        .route("/v1/models/:id/download/pause", post(handle_pause_model_download))
        .route("/v1/models/:id/download/resume", post(handle_resume_model_download))
        .route("/v1/models/:id/download/cancel", post(handle_cancel_model_download))
        .route("/v1/models/:id/files", delete(handle_uninstall_model_files))
        .route("/v1/models/select", post(handle_select_model))
        .route("/v1/voices", get(handle_list_voices).post(handle_create_voice))
        .route("/v1/voices/import", post(handle_import_voices))
        .route(
            "/v1/voices/:id",
            get(handle_get_voice)
                .patch(handle_patch_voice)
                .delete(handle_delete_voice),
        )
        .route("/v1/voices/:id/compatibility", get(handle_voice_compatibility))
        .route(
            "/v1/voices/:id/preview",
            get(handle_get_voice_preview).post(handle_get_voice_preview),
        )
        .route(
            "/v1/voices/:id/engines/:engine_id/generate",
            post(handle_generate_voice_engine_profile),
        )
        .route("/v1/voices/:id/consent", delete(handle_revoke_voice_consent))
        .route(
            "/v1/voices/:id/revoke-consent",
            post(handle_revoke_voice_consent),
        )
        .route(
            "/v1/characters",
            get(handle_list_characters).post(handle_create_character),
        )
        .route(
            "/v1/characters/:id",
            get(handle_get_character)
                .patch(handle_patch_character)
                .delete(handle_delete_character),
        )
        .route("/v1/characters/:id/voice", post(handle_assign_character_voice))
        .route(
            "/v1/characters/:id/avatar",
            get(handle_get_character_avatar).delete(handle_delete_character_avatar),
        )
        .route("/v1/audio/speech", post(handle_audio_speech))
        .route("/v1/jobs", get(handle_list_jobs))
        .route("/v1/jobs/:id", get(handle_get_job))
        .route("/v1/jobs/:id/audio", get(handle_get_job_audio))
        .route("/v1/jobs/:id/cancel", post(handle_cancel_job))
        .route("/v1/audio/jobs/:id", get(handle_get_job))
        .route("/v1/audio/jobs/:id/cancel", post(handle_cancel_job))
        .layer(RequestBodyLimitLayer::new(2 * 1024 * 1024));

    let allowed_origins = [
        HeaderValue::from_static("http://tauri.localhost"),
        HeaderValue::from_static("https://tauri.localhost"),
        HeaderValue::from_static("tauri://localhost"),
        HeaderValue::from_static("http://localhost:1420"),
        HeaderValue::from_static("http://127.0.0.1:1420"),
        HeaderValue::from_static("http://localhost:5173"),
        HeaderValue::from_static("http://127.0.0.1:5173"),
        HeaderValue::from_static("http://localhost:8765"),
        HeaderValue::from_static("http://127.0.0.1:8765"),
    ];
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::list(allowed_origins))
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([header::CONTENT_TYPE, header::ACCEPT])
        .expose_headers([
            header::HeaderName::from_static("x-job-id"),
            header::HeaderName::from_static("x-wav-sha256"),
            header::HeaderName::from_static("x-generated-frames"),
            header::HeaderName::from_static("x-natural-eos"),
        ]);

    Router::new()
        .merge(upload_routes)
        .merge(json_routes)
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

pub fn api_error(status: StatusCode, code: &str, message: &str, retryable: bool, job_id: Option<&str>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
                "job_id": job_id,
            }
        })),
    )
        .into_response()
}

async fn handle_openapi() -> impl IntoResponse {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        OPENAPI_JSON,
    )
}

async fn handle_health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mem = sample_memory_snapshot();
    let mem_ready = check_memory_readiness(&state.cfg.memory_guard);
    let worker_pid = state.worker.pid().await;
    let active_model_id = state.worker.active_model_id().await;
    let active_job_id = state.active_job.lock().await.clone();
    let queued_count = {
        let jobs = state.jobs.lock().await;
        jobs.values().filter(|j| j.status == "queued").count()
    };

    let worker_health = if worker_pid.is_some() {
        state.worker.health().await.ok()
    } else {
        None
    };

    (
        StatusCode::OK,
        Json(json!({
            "status": if mem_ready.is_ok() { "ready" } else { "memory_pressure" },
            "memory_pressure_ok": mem_ready.is_ok(),
            "memory_pressure_reason": mem_ready.err().map(|e| e.reason),
            "memory": mem,
            "host": state.host_caps,
            "worker_alive": worker_pid.is_some(),
            "worker_pid": worker_pid,
            "active_model_id": active_model_id,
            "worker_health": worker_health,
            "gpu_scheduler": {
                "max_concurrent_gpu_jobs": 1,
                "active_job_id": active_job_id,
                "queued_jobs": queued_count,
            }
        })),
    )
}

#[derive(Debug, Deserialize)]
struct SelectModelRequest {
    model_id: String,
}

async fn handle_select_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SelectModelRequest>,
) -> Response {
    let model_id = req.model_id.trim().to_string();
    if !is_supported_model_id(&model_id) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Unsupported model '{model_id}'; valid models are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', 'drama-3-q4', and 'fallback-tts'"),
            false,
            None,
        );
    }
    if !state.worker.is_model_installed(&model_id) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            &format!("Engine '{model_id}' is not installed locally"),
            false,
            None,
        );
    }
    if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "no_memory", &viol.reason, true, None);
    }
    match state.enqueue_select_model(model_id).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, err)) => api_error(status, &err.code, &err.message, err.retryable, None),
    }
}

async fn handle_models(State(state): State<Arc<AppState>>) -> Response {
    match state.worker.models_list().await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(e) => {
            let (_, status) = map_worker_error_status(&e);
            api_error(status, e.code(), e.message(), e.retryable(), None)
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct StartModelDownloadRequest {
    source_repo: Option<String>,
    revision: Option<String>,
    hf_token: Option<String>,
}

async fn handle_list_model_downloads(State(state): State<Arc<AppState>>) -> Response {
    let payload = state.downloads.list_snapshots(&state).await;
    (StatusCode::OK, Json(payload)).into_response()
}

async fn handle_start_model_download(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let req: StartModelDownloadRequest = if body.is_empty() {
        StartModelDownloadRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "validation_error",
                    &format!("Invalid download request JSON: {e}"),
                    false,
                    None,
                );
            }
        }
    };
    match state
        .downloads
        .start_or_resume(&id, req.source_repo, req.revision, req.hf_token)
        .await
    {
        Ok(rec) => (StatusCode::ACCEPTED, Json(rec)).into_response(),
        Err((status, err)) => api_error(status, &err.code, &err.message, err.retryable, None),
    }
}

async fn handle_resume_model_download(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    handle_start_model_download(State(state), Path(id), body).await
}

async fn handle_pause_model_download(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.downloads.pause(&id).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, err)) => api_error(status, &err.code, &err.message, err.retryable, None),
    }
}

async fn handle_cancel_model_download(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.downloads.cancel(&id).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, err)) => api_error(status, &err.code, &err.message, err.retryable, None),
    }
}

async fn handle_uninstall_model_files(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.downloads.uninstall_model_files(&state, &id).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, err)) => api_error(status, &err.code, &err.message, err.retryable, None),
    }
}

async fn handle_audio_speech(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if !is_supported_model_id(&req.model) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            &format!("Unsupported model '{}'; supported models are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', 'drama-3-q4', and 'fallback-tts'", req.model),
            false,
            None,
        );
    }
    let mut effective_model = req.model.clone();
    let mut pre_fallback_reason: Option<String> = None;
    let fallback_used_upfront;
    if !state.worker.is_model_installed(&effective_model) {
        if req.auto_fallback {
            if let Some(fb) = pick_installed_fallback_engine(&state, &effective_model) {
                pre_fallback_reason = Some(format!("Requested model '{}' is not installed locally", req.model));
                effective_model = fb.to_string();
                fallback_used_upfront = true;
            } else {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "not_ready",
                    &format!("Requested model '{}' is not installed locally", req.model),
                    false,
                    None,
                );
            }
        } else {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "not_ready",
                &format!("Requested model '{}' is not installed locally", req.model),
                false,
                None,
            );
        }
    } else {
        fallback_used_upfront = false;
    }
    if req.input.trim().is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "'input' must be a non-empty string",
            false,
            None,
        );
    }
    if req.response_format != "wav" && req.response_format != "json" {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "Unsupported response_format; supported values are 'wav' and 'json'",
            false,
            None,
        );
    }

    // Resolve optional explicit voice/voice_id and character_id/character aliases.
    let explicit_voice_id = match (&req.voice, &req.voice_id) {
        (Some(a), Some(b)) if a != b => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "Conflicting 'voice' and 'voice_id' parameters supplied",
                false,
                None,
            );
        }
        (Some(a), _) | (None, Some(a)) => Some(a.clone()),
        (None, None) => None,
    };

    let selected_character_id = match (&req.character_id, &req.character) {
        (Some(a), Some(b)) if a != b => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "Conflicting 'character_id' and 'character' parameters supplied",
                false,
                None,
            );
        }
        (Some(a), _) | (None, Some(a)) => Some(a.clone()),
        (None, None) => None,
    };

    let mut character_instructions = String::new();
    let mut character_settings = CharacterSettings::default();
    let mut resolved_voice_id = explicit_voice_id;

    if let Some(ref cid) = selected_character_id {
        match state.store.get_character(cid) {
            Ok(Some(ch)) => {
                if resolved_voice_id.is_none() {
                    let Some(linked_vid) = ch.voice_profile_id else {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            &format!("Character '{cid}' has no linked voice_profile_id; link a voice or pass 'voice_id' explicitly"),
                            false,
                            None,
                        );
                    };
                    resolved_voice_id = Some(linked_vid);
                }
                if req.apply_character_defaults {
                    character_instructions = ch.default_instructions;
                    if let Ok(parsed_settings) = serde_json::from_value::<CharacterSettings>(ch.settings) {
                        character_settings = parsed_settings;
                    }
                }
            }
            Ok(None) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "validation_error",
                    &format!("Unknown character id '{cid}'"),
                    false,
                    None,
                );
            }
            Err(e) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None);
            }
        }
    }

    let max_new_frames = req.max_new_frames.or(character_settings.max_new_frames).unwrap_or(400);
    let temperature = req.temperature.or(character_settings.temperature).unwrap_or(0.85);
    let top_k = req.top_k.or(character_settings.top_k).unwrap_or(0);
    let top_p = req.top_p.or(character_settings.top_p).unwrap_or(0.9);

    if !(1..=2000).contains(&max_new_frames) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "max_new_frames must be within [1, 2000]",
            false,
            None,
        );
    }
    if !(0.0..=2.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "temperature must be in [0.0, 2.0] and top_p in (0.0, 1.0]",
            false,
            None,
        );
    }

    if effective_model != "fallback-tts" {
        if let Err(viol) = check_memory_readiness(&state.cfg.memory_guard) {
            if req.auto_fallback {
                if let Some(fb) = pick_installed_fallback_engine(&state, &effective_model) {
                    pre_fallback_reason = Some(viol.reason);
                    effective_model = fb.to_string();
                } else {
                    return api_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no_memory",
                        &viol.reason,
                        true,
                        None,
                    );
                }
            } else {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no_memory",
                    &viol.reason,
                    true,
                    None,
                );
            }
        }
    }

    // Validate caller-supplied inline reference paths strictly stay inside application-managed data_dir.
    let mut effective_ref: Option<ReferenceSpec> = None;
    if let Some(ref inline_ref) = req.reference {
        if inline_ref.text.trim().is_empty() {
            return api_error(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "reference.text must be non-empty",
                false,
                None,
            );
        }
        let validated_audio = match inline_ref.audio_path {
            Some(ref p) => match validate_path_inside_data_dir(&state.cfg.data_dir, p) {
                Ok(c) => Some(c.to_string_lossy().into_owned()),
                Err(msg) => {
                    return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None);
                }
            },
            None => None,
        };
        let validated_codes = match inline_ref.codes_path {
            Some(ref p) => match validate_path_inside_data_dir(&state.cfg.data_dir, p) {
                Ok(c) => {
                    let cs = c.to_string_lossy().into_owned();
                    if effective_model == "moss-tts-v1.5" && !cs.ends_with(".moss.npy") {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            "Engine 'moss-tts-v1.5' requires a '.moss.npy' reference file; legacy '.codes.pt' / '.s2voice' cannot be reused",
                            false,
                            None,
                        );
                    }
                    if effective_model == "fish-s2-pro" && !cs.ends_with(".s2voice") {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            "Engine 'fish-s2-pro' requires a '.s2voice' reference file; DRAMA3 '.codes.pt' cannot be reused",
                            false,
                            None,
                        );
                    }
                    if effective_model == "drama-3-q4" && !cs.ends_with(".q4.codes.pt") {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            "Engine 'drama-3-q4' requires a '.q4.codes.pt' profile",
                            false,
                            None,
                        );
                    }
                    if effective_model == "drama-3" && (cs.ends_with(".s2voice") || cs.ends_with(".moss.npy") || cs.ends_with(".q4.codes.pt")) {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            "Engine 'drama-3' requires a '.codes.pt' profile",
                            false,
                            None,
                        );
                    }
                    Some(cs)
                }
                Err(msg) => {
                    return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None);
                }
            },
            None => None,
        };
        effective_ref = Some(ReferenceSpec {
            text: inline_ref.text.clone(),
            audio_path: validated_audio,
            codes_path: validated_codes,
        });
    }

    let mut voice_speaker_tag: Option<String> = None;
    let mut pending_profile: Option<EnsureVoiceProfileSpec> = None;
    if let Some(ref voice_id) = resolved_voice_id {
        match state.store.get_voice_runtime_target_for_engine(voice_id, &effective_model) {
            Ok(Some(vt)) => {
                let engine_supported = vt.available_engines.iter().any(|e| e == &effective_model);
                if !engine_supported && (fallback_used_upfront || effective_model != req.model) {
                    // Upfront model fallback switched engines (e.g. from drama-3 builtin to moss); use target engine default voice cleanly.
                    resolved_voice_id = None;
                } else if !engine_supported {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "validation_error",
                        &format!(
                            "Voice profile '{voice_id}' belongs to engine '{}', which is incompatible with requested engine '{}'",
                            vt.model_id, effective_model
                        ),
                        false,
                        None,
                    );
                } else if vt.origin == "cloned" || vt.audio_path.is_some() || vt.engine_profile_path.is_some() {
                    if !vt.has_valid_consent {
                        return api_error(
                            StatusCode::FORBIDDEN,
                            "consent_required",
                            &format!("Voice '{voice_id}' has reference audio without a valid consent attestation record"),
                            false,
                            None,
                        );
                    }
                    if effective_ref.is_none() {
                        let ref_txt = vt.transcript.unwrap_or_default();
                        if ref_txt.trim().is_empty() {
                            return api_error(
                                StatusCode::BAD_REQUEST,
                                "validation_error",
                                &format!("Stored reference voice '{voice_id}' is missing transcript metadata"),
                                false,
                                None,
                            );
                        }
                        if let Some(ref cp) = vt.engine_profile_path {
                            if effective_model == "moss-tts-v1.5" && !cp.ends_with(".moss.npy") {
                                return api_error(
                                    StatusCode::BAD_REQUEST,
                                    "validation_error",
                                    &format!("Voice '{voice_id}' uses non-.moss.npy cache '{cp}', incompatible with 'moss-tts-v1.5'"),
                                    false,
                                    None,
                                );
                            }
                            if effective_model == "fish-s2-pro" && !cp.ends_with(".s2voice") {
                                return api_error(
                                    StatusCode::BAD_REQUEST,
                                    "validation_error",
                                    &format!("Voice '{voice_id}' uses non-.s2voice cache '{cp}', incompatible with 'fish-s2-pro'"),
                                    false,
                                    None,
                                );
                            }
                            if effective_model == "drama-3-q4" && !cp.ends_with(".q4.codes.pt") {
                                return api_error(
                                    StatusCode::BAD_REQUEST,
                                    "validation_error",
                                    &format!("Voice '{voice_id}' uses non-.q4.codes.pt cache '{cp}', incompatible with 'drama-3-q4'"),
                                    false,
                                    None,
                                );
                            }
                            if effective_model == "drama-3" && (cp.ends_with(".s2voice") || cp.ends_with(".moss.npy") || cp.ends_with(".q4.codes.pt")) {
                                return api_error(
                                    StatusCode::BAD_REQUEST,
                                    "validation_error",
                                    &format!("Voice '{voice_id}' cache is incompatible with 'drama-3'"),
                                    false,
                                    None,
                                );
                            }
                            effective_ref = Some(ReferenceSpec {
                                text: ref_txt,
                                audio_path: None,
                                codes_path: Some(cp.clone()),
                            });
                        } else if let (Some(rec_id), Some(audio_path)) = (vt.recording_id, vt.audio_path) {
                            if !std::path::Path::new(&audio_path).exists() {
                                return api_error(
                                    StatusCode::NOT_FOUND,
                                    "not_found",
                                    &format!("Original reference audio file for voice '{voice_id}' is missing on disk"),
                                    false,
                                    None,
                                );
                            }
                            let voice_dir = match voice_managed_dir(&state.cfg.data_dir, voice_id) {
                                Ok(d) => d,
                                Err(msg) => return api_error(StatusCode::BAD_REQUEST, "validation_error", &msg, false, None),
                            };
                            let out_profile_path = voice_dir.join(format!("{rec_id}.{}", engine_profile_ext(&effective_model)));
                            pending_profile = Some(EnsureVoiceProfileSpec {
                                voice_id: voice_id.clone(),
                                recording_id: rec_id,
                                engine_id: effective_model.clone(),
                                audio_path,
                                out_profile_path: out_profile_path.to_string_lossy().into_owned(),
                                transcript: ref_txt,
                                force: false,
                            });
                        } else {
                            return api_error(
                                StatusCode::BAD_REQUEST,
                                "validation_error",
                                &format!("Voice '{voice_id}' has no reference audio or encoded profile for '{}'", effective_model),
                                false,
                                None,
                            );
                        }
                    }
                } else {
                    voice_speaker_tag = vt.speaker_tag;
                }
            }
            Ok(None) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "validation_error",
                    &format!("Unknown voice id '{voice_id}'"),
                    false,
                    None,
                );
            }
            Err(e) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None);
            }
        }
    }

    let effective_text = if effective_model == "moss-tts-v1.5" {
        req.input.clone()
    } else if effective_model == "fish-s2-pro" {
        let cue = character_instructions.trim();
        let body = req.input.trim();
        if !cue.is_empty() && !body.starts_with('[') && !body.starts_with("<|speaker:") {
            format!("{cue} {body}")
        } else {
            req.input.clone()
        }
    } else {
        compose_character_prompt(
            &character_instructions,
            voice_speaker_tag.as_deref(),
            &req.input,
        )
    };

    let requested_language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_string();

    let job_id = format!("job-{}", Uuid::new_v4());
    let out_wav = state
        .cfg
        .data_dir
        .join("outputs")
        .join(format!("{job_id}.wav"));

    if let Err(e) = state.store.insert_job(
        &job_id,
        "queued",
        &effective_model,
        resolved_voice_id.as_deref(),
        selected_character_id.as_deref(),
        &requested_language,
        &effective_text,
        req.seed,
        max_new_frames,
        temperature,
        top_p,
    ) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, Some(&job_id));
    }

    let (wait_tx, wait_rx) = oneshot::channel();
    {
        let mut jobs = state.jobs.lock().await;
        jobs.insert(
            job_id.clone(),
            RuntimeJob {
                id: job_id.clone(),
                status: "queued".into(),
                model_id: req.model.clone(),
                voice_id: resolved_voice_id.clone(),
                character_id: selected_character_id.clone(),
                language: requested_language.clone(),
                input_text: effective_text.clone(),
                cancel_requested: false,
                progress: None,
                result: None,
                error: None,
                waiters: if req.is_async { Vec::new() } else { vec![wait_tx] },
            },
        );
    }

    if effective_model == "fallback-tts" {
        effective_ref = None;
        pending_profile = None;
    }

    let params = TtsGenerateParams {
        model_id: effective_model,
        job_id: job_id.clone(),
        text: effective_text,
        out_wav: out_wav.to_string_lossy().into_owned(),
        max_new_frames,
        temperature,
        top_k,
        top_p,
        seed: req.seed,
        max_prompt_rows: req.max_prompt_rows,
        reference: effective_ref,
        language: Some(requested_language),
        instruction: if character_instructions.trim().is_empty() {
            None
        } else {
            Some(character_instructions)
        },
    };

    if state
        .queue_tx
        .try_send(QueuedTask::TtsGenerate {
            job_id: job_id.clone(),
            params,
            pending_profile,
            auto_fallback: req.auto_fallback,
            pre_fallback_reason,
        })
        .is_err()
    {
        let mut jobs = state.jobs.lock().await;
        jobs.remove(&job_id);
        let _ = state.store.mark_terminal_error(&job_id, "failed", "busy", "Inference queue is full");
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            "Inference FIFO queue is full; try again shortly",
            true,
            Some(&job_id),
        );
    }

    if req.is_async {
        return (
            StatusCode::ACCEPTED,
            Json(json!({
                "job_id": job_id,
                "status": "queued",
                "job_url": format!("/v1/jobs/{job_id}"),
                "audio_url": format!("/v1/jobs/{job_id}/audio"),
                "cancel_url": format!("/v1/jobs/{job_id}/cancel"),
            })),
        )
            .into_response();
    }

    let want_json = req.response_format == "json"
        || headers
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|a| a.contains("application/json"));

    match wait_rx.await {
        Ok(Ok(data)) => {
            if want_json {
                return (StatusCode::OK, Json(data)).into_response();
            }
            stream_wav_response(&job_id, &out_wav, &data).await
        }
        Ok(Err((status, err))) => api_error(status, &err.code, &err.message, err.retryable, Some(&job_id)),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "Job notification channel dropped unexpectedly",
            false,
            Some(&job_id),
        ),
    }
}

async fn stream_wav_response(job_id: &str, wav_path: &std::path::Path, meta: &Value) -> Response {
    let bytes = match tokio::fs::read(wav_path).await {
        Ok(b) => b,
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                &format!("Failed reading synthesized WAV file: {e}"),
                false,
                Some(job_id),
            );
        }
    };

    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    if let Ok(v) = HeaderValue::from_str(job_id) {
        h.insert("x-job-id", v);
    }
    if let Some(sha) = meta.get("wav_sha256").and_then(Value::as_str) {
        if let Ok(v) = HeaderValue::from_str(sha) {
            h.insert("x-wav-sha256", v);
        }
    }
    if let Some(frames) = meta.get("generated_frames").and_then(Value::as_i64) {
        if let Ok(v) = HeaderValue::from_str(&frames.to_string()) {
            h.insert("x-generated-frames", v);
        }
    }
    if let Some(eos) = meta.get("natural_eos").and_then(Value::as_bool) {
        if let Ok(v) = HeaderValue::from_str(&eos.to_string()) {
            h.insert("x-natural-eos", v);
        }
    }
    resp
}

#[derive(Debug, Deserialize)]
struct JobsQuery {
    limit: Option<usize>,
}

async fn handle_list_jobs(
    State(state): State<Arc<AppState>>,
    Query(q): Query<JobsQuery>,
) -> Response {
    let limit = q.limit.unwrap_or(25).clamp(1, 200);
    match state.store.list_jobs(limit) {
        Ok(records) => {
            let jobs_guard = state.jobs.lock().await;
            let items: Vec<Value> = records
                .into_iter()
                .map(|r| {
                    let mut v = serde_json::to_value(&r).unwrap_or(Value::Null);
                    if let Some(rt) = jobs_guard.get(&r.id) {
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("progress".into(), rt.progress.clone().unwrap_or(Value::Null));
                        }
                    }
                    v
                })
                .collect();
            (StatusCode::OK, Json(json!({ "jobs": items }))).into_response()
        }
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, None),
    }
}

async fn handle_get_job(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    {
        let jobs = state.jobs.lock().await;
        if let Some(job) = jobs.get(&id) {
            return (StatusCode::OK, Json(job.snapshot())).into_response();
        }
    }
    match state.store.get_job(&id) {
        Ok(Some(rec)) => {
            let v: PersistedJobRecord = rec;
            (StatusCode::OK, Json(v)).into_response()
        }
        Ok(None) => api_error(StatusCode::NOT_FOUND, "not_found", "Job not found", false, Some(&id)),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, Some(&id)),
    }
}

async fn handle_get_job_audio(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    let rec = match state.store.get_job(&id) {
        Ok(Some(r)) => r,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, "not_found", "Job not found", false, Some(&id)),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, Some(&id)),
    };
    if rec.status != "completed" {
        return api_error(
            StatusCode::CONFLICT,
            "not_ready",
            &format!("Job status is '{}' (audio unavailable)", rec.status),
            true,
            Some(&id),
        );
    }
    let Some(wav_path) = rec.wav_path else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "WAV path missing for job", false, Some(&id));
    };
    let meta = json!({
        "wav_sha256": rec.wav_sha256,
        "generated_frames": rec.generated_frames,
        "natural_eos": rec.natural_eos,
    });
    stream_wav_response(&id, std::path::Path::new(&wav_path), &meta).await
}

async fn handle_cancel_job(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    let current_status = {
        let mut jobs = state.jobs.lock().await;
        let Some(job) = jobs.get_mut(&id) else {
            drop(jobs);
            return match state.store.get_job(&id) {
                Ok(Some(rec)) => (
                    StatusCode::OK,
                    Json(json!({
                        "job_id": id,
                        "status": rec.status,
                        "cancelled": false,
                        "message": "Job is already in a historical terminal state",
                    })),
                )
                    .into_response(),
                Ok(None) => api_error(StatusCode::NOT_FOUND, "not_found", "Job not found", false, Some(&id)),
                Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", &e, false, Some(&id)),
            };
        };

        if matches!(job.status.as_str(), "completed" | "cancelled" | "failed") {
            return (
                StatusCode::OK,
                Json(json!({
                    "job_id": id,
                    "status": job.status,
                    "cancelled": false,
                    "message": "Job already finished before cancellation",
                })),
            )
                .into_response();
        }

        job.cancel_requested = true;
        if job.status == "queued" {
            let err = ProtocolError {
                code: "cancelled".into(),
                message: "Job cancelled while waiting in FIFO queue".into(),
                detail: String::new(),
                retryable: true,
            };
            job.status = "cancelled".into();
            job.error = Some(err.clone());
            let waiters = std::mem::take(&mut job.waiters);
            drop(jobs);
            let _ = state.store.mark_terminal_error(&id, "cancelled", &err.code, &err.message);
            for w in waiters {
                let _ = w.send(Err((StatusCode::CONFLICT, err.clone())));
            }
            return (
                StatusCode::OK,
                Json(json!({
                    "job_id": id,
                    "status": "cancelled",
                    "cancelled": true,
                    "mode": "queue_eviction",
                })),
            )
                .into_response();
        }
        job.status.clone()
    };

    // Job is actively running on Python worker; send cooperative cancel signal out-of-band.
    match state.worker.tts_cancel(&id).await {
        Ok(val) => {
            let ack = val.get("cancelled").and_then(Value::as_bool).unwrap_or(false);
            (
                StatusCode::OK,
                Json(json!({
                    "job_id": id,
                    "status": current_status,
                    "cancelled": ack,
                    "mode": "cooperative_layer_frame_boundary",
                })),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "job_id": id,
                "status": current_status,
                "cancelled": false,
                "error": { "code": e.code(), "message": e.message() }
            })),
        )
            .into_response(),
    }
}

/// Helper to spawn server over TCP listener cleanly with graceful shutdown signal.
pub async fn serve(state: Arc<AppState>, shutdown_fut: impl std::future::Future<Output = ()> + Send + 'static) -> Result<(), String> {
    let listener = tokio::net::TcpListener::bind(state.cfg.bind_addr)
        .await
        .map_err(|e| format!("Failed binding to {}: {e}", state.cfg.bind_addr))?;

    serve_with_listener(listener, state, shutdown_fut).await
}

pub async fn serve_with_listener(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown_fut: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    tracing::info!("PolyVox Studio Local Inference API listening on http://{}", state.cfg.bind_addr);
    let router = build_router(state.clone());

    let res = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_fut)
        .await
        .map_err(|e| format!("HTTP server error: {e}"));

    state.shutdown().await;
    res
}
