//! Resumable model downloader supervision, Pause/Stop/Resume control, and disk telemetry.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use engine_client::{is_supported_model_id, ProtocolError, WorkerConfig, SUPPORTED_MODEL_IDS};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{mpsc, Mutex};

use crate::store::{PersistedModelDownload, SqliteStore};
use crate::AppState;

fn now_unix_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn default_source_repo(model_id: &str) -> &'static str {
    match model_id {
        "drama-3" => "fishaudio/drama-3",
        "drama-3-q4" => "akhaliq/drama-3-int4",
        "moss-tts-v1.5" => "OpenMOSS-Team/MOSS-TTS-v1.5 + OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "fish-s2-pro" => "rodrigomt/s2-pro-gguf",
        "fallback-tts" => "facebook/mms-tts-eng",
        _ => "",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopIntent {
    None,
    Pause,
    Cancel,
}

struct ActiveDownloadHandle {
    stdin_tx: mpsc::Sender<String>,
    stop_intent: Arc<Mutex<StopIntent>>,
    pid: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelDownloadSnapshot {
    pub model_id: String,
    pub source_repo: String,
    pub revision: String,
    pub target_dir: String,
    pub status: String,
    pub installed: bool,
    pub active: bool,
    pub can_resume: bool,
    pub has_partial_files: bool,
    pub downloaded_bytes: i64,
    pub total_bytes: i64,
    pub progress_pct: f64,
    pub files_done: i64,
    pub files_total: i64,
    pub current_file: String,
    pub speed_bps: f64,
    pub eta_seconds: Option<f64>,
    pub error_message: Option<String>,
    pub updated_at: i64,
}

pub struct DownloadManager {
    worker_cfg: WorkerConfig,
    store: Arc<SqliteStore>,
    active: Arc<Mutex<HashMap<String, ActiveDownloadHandle>>>,
    live: Arc<Mutex<HashMap<String, PersistedModelDownload>>>,
}

impl DownloadManager {
    pub fn new(worker_cfg: WorkerConfig, store: Arc<SqliteStore>) -> Self {
        let mut initial_live = HashMap::new();
        if let Ok(rows) = store.list_model_downloads() {
            for r in rows {
                initial_live.insert(r.model_id.clone(), r);
            }
        }
        Self {
            worker_cfg,
            store,
            active: Arc::new(Mutex::new(HashMap::new())),
            live: Arc::new(Mutex::new(initial_live)),
        }
    }

    pub fn model_dir_for(&self, model_id: &str) -> Result<PathBuf, (StatusCode, ProtocolError)> {
        match model_id {
            "moss-tts-v1.5" => Ok(self.worker_cfg.moss_model_dir.clone()),
            "drama-3" => Ok(self.worker_cfg.model_dir.clone()),
            "drama-3-q4" => Ok(self.worker_cfg.q4_model_dir.clone()),
            "fish-s2-pro" => Ok(self.worker_cfg.s2_model_dir.clone()),
            "fallback-tts" => Ok(self.worker_cfg.fallback_model_dir.clone()),
            _ => Err((
                StatusCode::BAD_REQUEST,
                ProtocolError {
                    code: "validation_error".into(),
                    message: format!("Unsupported model '{model_id}'"),
                    detail: String::new(),
                    retryable: false,
                },
            )),
        }
    }

    fn has_partial_on_disk(dir: &Path) -> bool {
        if dir.join(".download_incomplete").exists() {
            return true;
        }
        fn scan(p: &Path, depth: usize) -> bool {
            if depth > 4 || !p.exists() {
                return false;
            }
            let Ok(entries) = std::fs::read_dir(p) else {
                return false;
            };
            for ent in entries.flatten() {
                let path = ent.path();
                if path.is_dir() {
                    if scan(&path, depth + 1) {
                        return true;
                    }
                } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if name.ends_with(".part") || name.ends_with(".npytmp") {
                        return true;
                    }
                }
            }
            false
        }
        scan(dir, 0)
    }

    pub async fn list_snapshots(&self, state: &AppState) -> Value {
        let active_guard = self.active.lock().await;
        let live_guard = self.live.lock().await;

        let mut items = Vec::with_capacity(SUPPORTED_MODEL_IDS.len());
        for mid in SUPPORTED_MODEL_IDS {
            let installed = state.worker.is_model_installed(mid);
            let target_dir = self
                .model_dir_for(mid)
                .unwrap_or_else(|_| self.worker_cfg.repo_root.join("models"));
            let has_partial = Self::has_partial_on_disk(&target_dir);
            let is_active = active_guard.contains_key(mid);
            let rec = live_guard.get(mid).cloned();

            let (
                source_repo,
                revision,
                mut status,
                downloaded_bytes,
                total_bytes,
                files_done,
                files_total,
                current_file,
                speed_bps,
                error_message,
                updated_at,
            ) = if let Some(r) = rec {
                (
                    r.source_repo,
                    r.revision,
                    r.status,
                    r.downloaded_bytes,
                    r.total_bytes,
                    r.files_done,
                    r.files_total,
                    r.current_file,
                    r.speed_bps,
                    r.error_message,
                    r.updated_at,
                )
            } else {
                (
                    default_source_repo(mid).to_string(),
                    "main".to_string(),
                    if installed { "completed" } else { "idle" }.to_string(),
                    0,
                    0,
                    0,
                    0,
                    String::new(),
                    0.0,
                    None,
                    0,
                )
            };

            if is_active {
                status = "downloading".to_string();
            } else if status == "downloading" {
                status = if has_partial { "paused" } else { "idle" }.to_string();
            } else if installed && !has_partial && status == "idle" {
                status = "completed".to_string();
            } else if !installed && status == "completed" {
                status = if has_partial { "paused" } else { "idle" }.to_string();
            }

            let progress_pct = if installed && !is_active && !has_partial {
                100.0
            } else if total_bytes > 0 {
                ((downloaded_bytes as f64 / total_bytes as f64) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };

            let eta_seconds = if is_active && speed_bps > 1024.0 && total_bytes > downloaded_bytes {
                Some((total_bytes - downloaded_bytes) as f64 / speed_bps)
            } else {
                None
            };

            let can_resume = !is_active
                && (status == "paused" || status == "failed" || (!installed && has_partial));

            items.push(ModelDownloadSnapshot {
                model_id: mid.to_string(),
                source_repo,
                revision,
                target_dir: target_dir.to_string_lossy().into_owned(),
                status,
                installed,
                active: is_active,
                can_resume,
                has_partial_files: has_partial,
                downloaded_bytes,
                total_bytes,
                progress_pct: (progress_pct * 10.0).round() / 10.0,
                files_done,
                files_total,
                current_file,
                speed_bps,
                eta_seconds,
                error_message,
                updated_at,
            });
        }

        let disk_free_bytes = query_disk_free_bytes(&self.worker_cfg.repo_root.join("models"))
            .await
            .unwrap_or(0);

        json!({
            "downloads": items,
            "disk_free_bytes": disk_free_bytes,
        })
    }

    pub async fn start_or_resume(
        &self,
        model_id: &str,
        source_repo_opt: Option<String>,
        revision_opt: Option<String>,
        hf_token_opt: Option<String>,
    ) -> Result<PersistedModelDownload, (StatusCode, ProtocolError)> {
        if !is_supported_model_id(model_id) {
            return Err((
                StatusCode::BAD_REQUEST,
                ProtocolError {
                    code: "validation_error".into(),
                    message: format!("Unsupported model '{model_id}'"),
                    detail: String::new(),
                    retryable: false,
                },
            ));
        }

        let target_dir = self.model_dir_for(model_id)?;

        {
            let active_guard = self.active.lock().await;
            if active_guard.contains_key(model_id) {
                return Err((
                    StatusCode::CONFLICT,
                    ProtocolError {
                        code: "busy".into(),
                        message: format!("Download for '{model_id}' is already running"),
                        detail: String::new(),
                        retryable: false,
                    },
                ));
            }
        }

        let prev = {
            let live_guard = self.live.lock().await;
            live_guard.get(model_id).cloned()
        };

        let source_repo = source_repo_opt
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| prev.as_ref().map(|p| p.source_repo.clone()).filter(|s| !s.is_empty()))
            .unwrap_or_else(|| default_source_repo(model_id).to_string());

        let revision = revision_opt
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| prev.as_ref().map(|p| p.revision.clone()).filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "main".to_string());

        let initial_rec = PersistedModelDownload {
            model_id: model_id.to_string(),
            source_repo: source_repo.clone(),
            revision: revision.clone(),
            target_dir: target_dir.to_string_lossy().into_owned(),
            status: "downloading".into(),
            downloaded_bytes: prev.as_ref().map(|p| p.downloaded_bytes).unwrap_or(0),
            total_bytes: prev.as_ref().map(|p| p.total_bytes).unwrap_or(0),
            files_done: prev.as_ref().map(|p| p.files_done).unwrap_or(0),
            files_total: prev.as_ref().map(|p| p.files_total).unwrap_or(0),
            current_file: "Resolving Hugging Face manifest...".into(),
            speed_bps: 0.0,
            error_message: None,
            updated_at: now_unix_s(),
        };

        let _ = self.store.upsert_model_download(&initial_rec);
        {
            let mut live_guard = self.live.lock().await;
            live_guard.insert(model_id.to_string(), initial_rec.clone());
        }

        let mut cmd = Command::new(&self.worker_cfg.python_bin);
        cmd.arg("-u")
            .arg("-m")
            .arg("engines.model_downloader")
            .arg("--action")
            .arg("download")
            .arg("--model-id")
            .arg(model_id)
            .arg("--target-dir")
            .arg(&target_dir)
            .arg("--fp8-dir")
            .arg(&self.worker_cfg.model_dir)
            .arg("--source-repo")
            .arg(&source_repo)
            .arg("--revision")
            .arg(&revision)
            .current_dir(&self.worker_cfg.repo_root)
            .env("PYTHONPATH", &self.worker_cfg.repo_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(tok) = hf_token_opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            cmd.arg("--hf-token").arg(tok);
        }

        let mut child = cmd.spawn().map_err(|e| {
            let mut err_rec = initial_rec.clone();
            err_rec.status = "failed".into();
            err_rec.error_message = Some(format!("Failed launching downloader: {e}"));
            let _ = self.store.upsert_model_download(&err_rec);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                ProtocolError {
                    code: "internal".into(),
                    message: format!("Failed starting download worker: {e}"),
                    detail: String::new(),
                    retryable: true,
                },
            )
        })?;

        let pid = child.id().unwrap_or(0);
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let (stdin_tx, mut stdin_rx) = mpsc::channel::<String>(8);
        if let Some(mut stdin_writer) = stdin {
            tokio::spawn(async move {
                while let Some(msg) = stdin_rx.recv().await {
                    if stdin_writer.write_all(msg.as_bytes()).await.is_err() {
                        break;
                    }
                    let _ = stdin_writer.flush().await;
                }
            });
        }

        let stop_intent = Arc::new(Mutex::new(StopIntent::None));
        {
            let mut active_guard = self.active.lock().await;
            active_guard.insert(
                model_id.to_string(),
                ActiveDownloadHandle {
                    stdin_tx,
                    stop_intent: stop_intent.clone(),
                    pid,
                },
            );
        }

        if let Some(stderr_pipe) = stderr {
            let mid_err = model_id.to_string();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr_pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if !line.trim().is_empty() {
                        tracing::warn!(model_id = %mid_err, "[model-downloader] {}", line);
                    }
                }
            });
        }

        let active_map = self.active.clone();
        let live_map = self.live.clone();
        let store = self.store.clone();
        let mid = model_id.to_string();
        let spawn_rec = initial_rec.clone();

        tokio::spawn(async move {
            let mut last_db_flush = tokio::time::Instant::now();
            let mut terminal_recorded = false;

            if let Some(stdout_pipe) = stdout {
                let mut lines = BufReader::new(stdout_pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(ev) = serde_json::from_str::<Value>(trimmed) else {
                        continue;
                    };
                    let event_name = ev.get("event").and_then(Value::as_str).unwrap_or("");
                    let mut rec = {
                        let guard = live_map.lock().await;
                        guard.get(&mid).cloned().unwrap_or_else(|| spawn_rec.clone())
                    };
                    if let Some(v) = ev.get("downloaded_bytes").and_then(Value::as_i64) {
                        rec.downloaded_bytes = v;
                    }
                    if let Some(v) = ev.get("total_bytes").and_then(Value::as_i64) {
                        rec.total_bytes = v;
                    }
                    if let Some(v) = ev.get("files_done").and_then(Value::as_i64) {
                        rec.files_done = v;
                    }
                    if let Some(v) = ev.get("files_total").and_then(Value::as_i64) {
                        rec.files_total = v;
                    }
                    if let Some(v) = ev.get("current_file").and_then(Value::as_str) {
                        rec.current_file = v.to_string();
                    }
                    if let Some(v) = ev.get("speed_bps").and_then(Value::as_f64) {
                        rec.speed_bps = v;
                    }
                    rec.updated_at = now_unix_s();

                    match event_name {
                        "manifest" | "progress" => {
                            let intent = *stop_intent.lock().await;
                            rec.status = match intent {
                                StopIntent::Pause => "paused".into(),
                                StopIntent::Cancel => "cancelled".into(),
                                StopIntent::None => "downloading".into(),
                            };
                            rec.error_message = None;
                            {
                                let mut guard = live_map.lock().await;
                                guard.insert(mid.clone(), rec.clone());
                            }
                            if last_db_flush.elapsed() >= Duration::from_secs(1) {
                                let _ = store.upsert_model_download(&rec);
                                last_db_flush = tokio::time::Instant::now();
                            }
                        }
                        "paused" => {
                            let intent = *stop_intent.lock().await;
                            rec.status = if intent == StopIntent::Cancel {
                                "cancelled".into()
                            } else {
                                "paused".into()
                            };
                            rec.speed_bps = 0.0;
                            rec.error_message = None;
                            terminal_recorded = true;
                            {
                                let mut guard = live_map.lock().await;
                                guard.insert(mid.clone(), rec.clone());
                            }
                            let _ = store.upsert_model_download(&rec);
                        }
                        "completed" => {
                            rec.status = "completed".into();
                            rec.speed_bps = 0.0;
                            rec.current_file.clear();
                            rec.error_message = None;
                            terminal_recorded = true;
                            {
                                let mut guard = live_map.lock().await;
                                guard.insert(mid.clone(), rec.clone());
                            }
                            let _ = store.upsert_model_download(&rec);
                        }
                        "error" => {
                            let intent = *stop_intent.lock().await;
                            rec.speed_bps = 0.0;
                            match intent {
                                StopIntent::Pause => {
                                    rec.status = "paused".into();
                                    rec.error_message = None;
                                }
                                StopIntent::Cancel => {
                                    rec.status = "cancelled".into();
                                    rec.error_message = None;
                                }
                                StopIntent::None => {
                                    rec.status = "failed".into();
                                    rec.error_message = ev
                                        .get("message")
                                        .and_then(Value::as_str)
                                        .map(|s| s.to_string())
                                        .or_else(|| Some("Download failed".into()));
                                }
                            }
                            terminal_recorded = true;
                            {
                                let mut guard = live_map.lock().await;
                                guard.insert(mid.clone(), rec.clone());
                            }
                            let _ = store.upsert_model_download(&rec);
                        }
                        _ => {}
                    }
                }
            }

            let wait_res = child.wait().await;
            {
                let mut active_guard = active_map.lock().await;
                active_guard.remove(&mid);
            }

            if !terminal_recorded {
                let intent = *stop_intent.lock().await;
                let mut rec = {
                    let guard = live_map.lock().await;
                    guard.get(&mid).cloned().unwrap_or_else(|| spawn_rec.clone())
                };
                rec.speed_bps = 0.0;
                rec.updated_at = now_unix_s();
                match intent {
                    StopIntent::Pause => {
                        rec.status = "paused".into();
                        rec.error_message = None;
                    }
                    StopIntent::Cancel => {
                        rec.status = "cancelled".into();
                        rec.error_message = None;
                    }
                    StopIntent::None => {
                        let ok = wait_res.as_ref().is_ok_and(|st| st.success());
                        rec.status = if ok { "completed" } else { "failed" }.into();
                        if !ok {
                            rec.error_message = Some("Download process exited unexpectedly".into());
                        }
                    }
                }
                {
                    let mut guard = live_map.lock().await;
                    guard.insert(mid.clone(), rec.clone());
                }
                let _ = store.upsert_model_download(&rec);
            }
        });

        Ok(initial_rec)
    }

    async fn stop_active(&self, model_id: &str, intent: StopIntent) -> bool {
        let handle_opt = {
            let guard = self.active.lock().await;
            guard.get(model_id).map(|h| (h.stdin_tx.clone(), h.stop_intent.clone(), h.pid))
        };
        let Some((stdin_tx, intent_arc, pid)) = handle_opt else {
            return false;
        };

        {
            let mut g = intent_arc.lock().await;
            *g = intent;
        }
        let _ = stdin_tx.send("stop\n".to_string()).await;

        let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
        loop {
            {
                let guard = self.active.lock().await;
                if !guard.contains_key(model_id) {
                    break;
                }
            }
            if tokio::time::Instant::now() >= deadline {
                if pid > 0 {
                    let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).output().await;
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        true
    }

    pub async fn pause(&self, model_id: &str) -> Result<Value, (StatusCode, ProtocolError)> {
        if !is_supported_model_id(model_id) {
            return Err((
                StatusCode::BAD_REQUEST,
                ProtocolError {
                    code: "validation_error".into(),
                    message: format!("Unsupported model '{model_id}'"),
                    detail: String::new(),
                    retryable: false,
                },
            ));
        }

        let stopped = self.stop_active(model_id, StopIntent::Pause).await;
        {
            let mut guard = self.live.lock().await;
            if let Some(rec) = guard.get_mut(model_id) {
                if rec.status == "downloading" || stopped {
                    rec.status = "paused".into();
                    rec.speed_bps = 0.0;
                    rec.updated_at = now_unix_s();
                    let _ = self.store.upsert_model_download(rec);
                }
            }
        }
        Ok(json!({
            "model_id": model_id,
            "status": "paused",
            "stopped_active": stopped,
            "resumable": true,
        }))
    }

    pub async fn cancel(&self, model_id: &str) -> Result<Value, (StatusCode, ProtocolError)> {
        if !is_supported_model_id(model_id) {
            return Err((
                StatusCode::BAD_REQUEST,
                ProtocolError {
                    code: "validation_error".into(),
                    message: format!("Unsupported model '{model_id}'"),
                    detail: String::new(),
                    retryable: false,
                },
            ));
        }

        let target_dir = self.model_dir_for(model_id)?;
        let stopped = self.stop_active(model_id, StopIntent::Cancel).await;

        let _ = Command::new(&self.worker_cfg.python_bin)
            .arg("-u")
            .arg("-m")
            .arg("engines.model_downloader")
            .arg("--action")
            .arg("clean-partial")
            .arg("--model-id")
            .arg(model_id)
            .arg("--target-dir")
            .arg(&target_dir)
            .current_dir(&self.worker_cfg.repo_root)
            .env("PYTHONPATH", &self.worker_cfg.repo_root)
            .output()
            .await;

        {
            let mut guard = self.live.lock().await;
            if let Some(rec) = guard.get_mut(model_id) {
                rec.status = "cancelled".into();
                rec.downloaded_bytes = 0;
                rec.files_done = 0;
                rec.current_file.clear();
                rec.speed_bps = 0.0;
                rec.error_message = None;
                rec.updated_at = now_unix_s();
                let _ = self.store.upsert_model_download(rec);
            }
        }

        Ok(json!({
            "model_id": model_id,
            "status": "cancelled",
            "stopped_active": stopped,
        }))
    }

    pub async fn uninstall_model_files(
        &self,
        state: &AppState,
        model_id: &str,
    ) -> Result<Value, (StatusCode, ProtocolError)> {
        if !is_supported_model_id(model_id) {
            return Err((
                StatusCode::BAD_REQUEST,
                ProtocolError {
                    code: "validation_error".into(),
                    message: format!("Unsupported model '{model_id}'"),
                    detail: String::new(),
                    retryable: false,
                },
            ));
        }

        if state.active_job.lock().await.is_some() {
            return Err((
                StatusCode::CONFLICT,
                ProtocolError {
                    code: "busy".into(),
                    message: "Cannot remove model files while a GPU synthesis job is running".into(),
                    detail: String::new(),
                    retryable: true,
                },
            ));
        }

        {
            let guard = self.active.lock().await;
            if guard.contains_key(model_id) {
                return Err((
                    StatusCode::CONFLICT,
                    ProtocolError {
                        code: "busy".into(),
                        message: "Pause or cancel the active download before removing model files".into(),
                        detail: String::new(),
                        retryable: true,
                    },
                ));
            }
        }

        if state.worker.active_model_id().await.as_deref() == Some(model_id) {
            state.worker.shutdown().await;
        }

        let target_dir = self.model_dir_for(model_id)?;

        // Preserve shared codec.pth if removing drama-3 while drama-3-q4 still relies on a symlink into drama3-fp8.
        if model_id == "drama-3" {
            let fp8_codec = target_dir.join("codec.pth");
            let q4_codec = self.worker_cfg.q4_model_dir.join("codec.pth");
            if fp8_codec.exists() && q4_codec.is_symlink() {
                if let Ok(resolved) = std::fs::canonicalize(&q4_codec) {
                    if resolved.starts_with(&target_dir) {
                        let _ = std::fs::remove_file(&q4_codec);
                        if std::fs::rename(&fp8_codec, &q4_codec).is_err() {
                            let _ = std::fs::copy(&fp8_codec, &q4_codec);
                        }
                    }
                }
            }
        }

        if target_dir.exists() {
            tokio::fs::remove_dir_all(&target_dir).await.map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    ProtocolError {
                        code: "internal".into(),
                        message: format!("Failed deleting model directory {}: {e}", target_dir.display()),
                        detail: String::new(),
                        retryable: false,
                    },
                )
            })?;
        }
        let _ = self.store.delete_model_download(model_id);
        {
            let mut guard = self.live.lock().await;
            guard.remove(model_id);
        }

        let disk_free_bytes = query_disk_free_bytes(&self.worker_cfg.repo_root.join("models"))
            .await
            .unwrap_or(0);

        Ok(json!({
            "model_id": model_id,
            "removed": true,
            "disk_free_bytes": disk_free_bytes,
        }))
    }

    pub async fn shutdown_all(&self) {
        let model_ids: Vec<String> = {
            let guard = self.active.lock().await;
            guard.keys().cloned().collect()
        };
        for mid in model_ids {
            let _ = self.stop_active(&mid, StopIntent::Pause).await;
            let mut guard = self.live.lock().await;
            if let Some(rec) = guard.get_mut(&mid) {
                rec.status = "paused".into();
                rec.speed_bps = 0.0;
                rec.updated_at = now_unix_s();
                let _ = self.store.upsert_model_download(rec);
            }
        }
    }
}

pub async fn query_disk_free_bytes(path: &Path) -> Option<u64> {
    let mut check = path.to_path_buf();
    while !check.exists() {
        check = check.parent()?.to_path_buf();
    }
    let out = Command::new("df")
        .arg("-B1")
        .arg("--output=avail")
        .arg(&check)
        .output()
        .await
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    txt.lines()
        .filter_map(|l| l.trim().parse::<u64>().ok())
        .next_back()
}
