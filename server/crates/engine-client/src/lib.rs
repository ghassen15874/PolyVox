//! Async Rust client supervising the persistent Python Drama3 JSONL worker.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex, RwLock};
use uuid::Uuid;

pub const SUPPORTED_MODEL_IDS: [&str; 5] = [
    "drama-3",
    "moss-tts-v1.5",
    "fish-s2-pro",
    "drama-3-q4",
    "fallback-tts",
];

pub fn is_supported_model_id(model_id: &str) -> bool {
    SUPPORTED_MODEL_IDS.contains(&model_id)
}

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub python_bin: PathBuf,
    pub repo_root: PathBuf,
    pub model_dir: PathBuf,
    pub q4_model_dir: PathBuf,
    pub moss_model_dir: PathBuf,
    pub s2_model_dir: PathBuf,
    pub fallback_model_dir: PathBuf,
    pub startup_timeout: Duration,
    pub control_timeout: Duration,
    pub generate_timeout: Duration,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub retryable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobProgressEvent {
    pub job_id: String,
    pub request_id: String,
    pub data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceSpec {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codes_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsGenerateParams {
    #[serde(default = "default_model_id")]
    pub model_id: String,
    pub job_id: String,
    pub text: String,
    pub out_wav: String,
    pub max_new_frames: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub max_prompt_rows: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
}

fn default_model_id() -> String {
    "moss-tts-v1.5".to_string()
}

#[derive(Debug, Clone)]
pub enum WorkerClientError {
    Protocol(ProtocolError),
    WorkerExited(String),
    Timeout(String),
    Io(String),
}

impl WorkerClientError {
    pub fn code(&self) -> &str {
        match self {
            Self::Protocol(e) => &e.code,
            Self::WorkerExited(_) => "worker_exited",
            Self::Timeout(_) => "timeout",
            Self::Io(_) => "internal",
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Protocol(e) => &e.message,
            Self::WorkerExited(m) | Self::Timeout(m) | Self::Io(m) => m,
        }
    }

    pub fn retryable(&self) -> bool {
        match self {
            Self::Protocol(e) => e.retryable,
            Self::WorkerExited(_) | Self::Timeout(_) => true,
            Self::Io(_) => false,
        }
    }
}

struct WorkerProcess {
    model_id: String,
    child: Mutex<Option<Child>>,
    stdin_tx: mpsc::Sender<String>,
    pending: Arc<Mutex<HashMap<String, oneshot::Sender<Result<Value, WorkerClientError>>>>>,
    alive: Arc<std::sync::atomic::AtomicBool>,
    pid: u32,
}

async fn verify_cuda_released(previous_pid: u32) -> Result<f64, WorkerClientError> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut last_used_mib = 0.0;
    loop {
        let apps_out = Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
            .output()
            .await;
        let gpu_out = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()
            .await;

        let mut pid_still_present = false;
        if let Ok(out) = apps_out {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                for line in txt.lines() {
                    let mut parts = line.split(',').map(str::trim);
                    if let (Some(pid_s), Some(_mem_s)) = (parts.next(), parts.next()) {
                        if pid_s.parse::<u32>().ok() == Some(previous_pid) {
                            pid_still_present = true;
                        }
                    }
                }
            }
        }
        if let Ok(out) = gpu_out {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                if let Some(first) = txt.lines().next() {
                    if let Ok(val) = first.trim().parse::<f64>() {
                        last_used_mib = val;
                    }
                }
            }
        }

        if !pid_still_present {
            tracing::info!(
                previous_pid = previous_pid,
                gpu_used_mib = last_used_mib,
                "Verified CUDA compute process released before loading next engine"
            );
            return Ok(last_used_mib);
        }

        if tokio::time::Instant::now() >= deadline {
            return Err(WorkerClientError::Io(format!(
                "CUDA memory release verification timed out: previous worker pid={previous_pid} still attached (gpu_used_mib={last_used_mib})"
            )));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

pub struct WorkerManager {
    cfg: WorkerConfig,
    inner: Mutex<Option<Arc<WorkerProcess>>>,
    progress_sink: Arc<RwLock<Option<mpsc::UnboundedSender<JobProgressEvent>>>>,
}

impl WorkerManager {
    pub fn new(cfg: WorkerConfig) -> Self {
        Self {
            cfg,
            inner: Mutex::new(None),
            progress_sink: Arc::new(RwLock::new(None)),
        }
    }

    pub async fn set_progress_sink(&self, sink: mpsc::UnboundedSender<JobProgressEvent>) {
        let mut guard = self.progress_sink.write().await;
        *guard = Some(sink);
    }

    pub async fn ensure_started(&self) -> Result<Arc<WorkerProcessInfo>, WorkerClientError> {
        let proc_arc = self.get_or_spawn("moss-tts-v1.5").await?;
        Ok(Arc::new(WorkerProcessInfo {
            pid: proc_arc.pid,
            model_id: proc_arc.model_id.clone(),
        }))
    }

    pub async fn ensure_engine(&self, model_id: &str) -> Result<Arc<WorkerProcessInfo>, WorkerClientError> {
        let proc_arc = self.get_or_spawn(model_id).await?;
        Ok(Arc::new(WorkerProcessInfo {
            pid: proc_arc.pid,
            model_id: proc_arc.model_id.clone(),
        }))
    }

    pub async fn pid(&self) -> Option<u32> {
        let guard = self.inner.lock().await;
        guard.as_ref().and_then(|p| {
            if p.alive.load(std::sync::atomic::Ordering::SeqCst) {
                Some(p.pid)
            } else {
                None
            }
        })
    }

    pub async fn active_model_id(&self) -> Option<String> {
        let guard = self.inner.lock().await;
        guard.as_ref().and_then(|p| {
            if p.alive.load(std::sync::atomic::Ordering::SeqCst) {
                Some(p.model_id.clone())
            } else {
                None
            }
        })
    }

    pub fn config(&self) -> &WorkerConfig {
        &self.cfg
    }

    fn all_indexed_shards_exist(dir: &std::path::Path) -> bool {
        let index_path = dir.join("model.safetensors.index.json");
        let Ok(raw) = std::fs::read_to_string(&index_path) else {
            return false;
        };
        let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        let Some(map) = parsed.get("weight_map").and_then(Value::as_object) else {
            return false;
        };
        if map.is_empty() {
            return false;
        }
        let mut seen = std::collections::HashSet::new();
        for fname in map.values().filter_map(Value::as_str) {
            if seen.insert(fname) && !dir.join(fname).exists() {
                return false;
            }
        }
        !seen.is_empty()
    }

    pub fn is_model_installed(&self, model_id: &str) -> bool {
        match model_id {
            "moss-tts-v1.5" => {
                !self.cfg.moss_model_dir.join(".download_incomplete").exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("weights_v15/MOSS_TTS_v15_backbone_q4km.gguf")
                        .exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("weights_v15/extracted/embeddings/embed_tokens.npy")
                        .exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("weights_v15/extracted/lm_heads/lm_head_text.npy")
                        .exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("weights_v15/extracted/lm_heads/lm_head_audio_31.npy")
                        .exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("weights_v15/extracted/qwen3_backbone/tokenizer.json")
                        .exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("tokenizer_v1/config.json")
                        .exists()
                    && self
                        .cfg
                        .moss_model_dir
                        .join("tokenizer_v1/model-00002-of-00002.safetensors")
                        .exists()
                    && self
                        .cfg
                        .repo_root
                        .join("engines/native/libbackbone_bridge.so")
                        .exists()
            }
            "drama-3" => {
                !self.cfg.model_dir.join(".download_incomplete").exists()
                    && self.cfg.model_dir.join("config.json").exists()
                    && self.cfg.model_dir.join("codec.pth").exists()
                    && self.cfg.model_dir.join("tokenizer.json").exists()
                    && Self::all_indexed_shards_exist(&self.cfg.model_dir)
            }
            "drama-3-q4" => {
                !self.cfg.q4_model_dir.join(".download_incomplete").exists()
                    && self.cfg.q4_model_dir.join("config.json").exists()
                    && self.cfg.q4_model_dir.join("tokenizer.json").exists()
                    && (self.cfg.q4_model_dir.join("codec.pth").exists()
                        || self.cfg.model_dir.join("codec.pth").exists())
                    && Self::all_indexed_shards_exist(&self.cfg.q4_model_dir)
            }
            "fish-s2-pro" => {
                !self.cfg.s2_model_dir.join(".download_incomplete").exists()
                    && self.cfg.s2_model_dir.join("s2-pro-q4_k_m.gguf").exists()
                    && self.cfg.s2_model_dir.join("tokenizer.json").exists()
                    && self.cfg.repo_root.join("engines/native/libs2_bridge.so").exists()
            }
            "fallback-tts" => {
                !self.cfg.fallback_model_dir.join(".download_incomplete").exists()
                    && self.cfg.fallback_model_dir.join("config.json").exists()
                    && (self.cfg.fallback_model_dir.join("model.safetensors").exists()
                        || self.cfg.fallback_model_dir.join("pytorch_model.bin").exists())
            }
            _ => false,
        }
    }

    pub fn model_dir_for(&self, model_id: &str) -> Result<PathBuf, WorkerClientError> {
        match model_id {
            "moss-tts-v1.5" => Ok(self.cfg.moss_model_dir.clone()),
            "drama-3" => Ok(self.cfg.model_dir.clone()),
            "drama-3-q4" => Ok(self.cfg.q4_model_dir.clone()),
            "fish-s2-pro" => Ok(self.cfg.s2_model_dir.clone()),
            "fallback-tts" => Ok(self.cfg.fallback_model_dir.clone()),
            other => Err(WorkerClientError::Protocol(ProtocolError {
                code: "validation_error".into(),
                message: format!(
                    "Unsupported model '{other}'; valid models are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', 'drama-3-q4', and 'fallback-tts'"
                ),
                detail: String::new(),
                retryable: false,
            })),
        }
    }

    async fn get_or_spawn(&self, model_id: &str) -> Result<Arc<WorkerProcess>, WorkerClientError> {
        if !is_supported_model_id(model_id) {
            return Err(WorkerClientError::Protocol(ProtocolError {
                code: "validation_error".into(),
                message: format!(
                    "Unsupported model '{model_id}'; valid models are 'drama-3', 'moss-tts-v1.5', 'fish-s2-pro', 'drama-3-q4', and 'fallback-tts'"
                ),
                detail: String::new(),
                retryable: false,
            }));
        }
        if !self.is_model_installed(model_id) {
            return Err(WorkerClientError::Protocol(ProtocolError {
                code: "not_ready".into(),
                message: format!("Model '{model_id}' is not installed or native runtime is missing"),
                detail: String::new(),
                retryable: false,
            }));
        }

        let mut guard = self.inner.lock().await;
        if let Some(existing) = guard.as_ref() {
            if existing.alive.load(std::sync::atomic::Ordering::SeqCst) {
                if existing.model_id == model_id {
                    return Ok(existing.clone());
                }
                tracing::info!(
                    from_model = %existing.model_id,
                    to_model = %model_id,
                    old_pid = existing.pid,
                    "Switching exclusive GPU engine worker"
                );
            }
        }

        // Release any previous worker before spawning the new GPU owner.
        if let Some(old_proc) = guard.take() {
            let old_pid = old_proc.pid;
            Self::terminate_worker_process(old_proc).await;
            verify_cuda_released(old_pid).await?;
        }

        let spawned = self.spawn_worker(model_id).await?;
        *guard = Some(spawned.clone());
        Ok(spawned)
    }

    async fn spawn_worker(&self, model_id: &str) -> Result<Arc<WorkerProcess>, WorkerClientError> {
        let target_model_dir = self.model_dir_for(model_id)?;
        let mut cmd = Command::new(&self.cfg.python_bin);
        cmd.arg("-u")
            .arg("-m")
            .arg("engines.worker")
            .arg("--model-id")
            .arg(model_id)
            .arg("--model-dir")
            .arg(target_model_dir)
            .current_dir(&self.cfg.repo_root)
            .env("PYTHONPATH", &self.cfg.repo_root)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("LC_ALL", "C.UTF-8")
            .env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| WorkerClientError::Io(format!("Failed to spawn Python worker: {e}")))?;

        let pid = child.id().unwrap_or(0);
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| WorkerClientError::Io("Missing worker stdin pipe".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| WorkerClientError::Io("Missing worker stdout pipe".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| WorkerClientError::Io("Missing worker stderr pipe".into()))?;

        // Drain stderr cleanly so OS pipe buffers never stall the worker.
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                tracing::info!(target: "python_worker", pid = pid, "{}", line);
            }
        });

        let (stdin_tx, mut stdin_rx) = mpsc::channel::<String>(64);
        tokio::spawn(async move {
            let mut writer = stdin;
            while let Some(line) = stdin_rx.recv().await {
                if writer.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
                if writer.write_all(b"\n").await.is_err() {
                    break;
                }
                if writer.flush().await.is_err() {
                    break;
                }
            }
        });

        let pending: Arc<Mutex<HashMap<String, oneshot::Sender<Result<Value, WorkerClientError>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), WorkerClientError>>();

        let pending_reader = pending.clone();
        let alive_reader = alive.clone();
        let progress_sink = self.progress_sink.clone();

        tokio::spawn(async move {
            let mut ready_opt = Some(ready_tx);
            let mut lines = BufReader::new(stdout).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        let parsed: Value = match serde_json::from_str(&line) {
                            Ok(v) => v,
                            Err(e) => {
                                tracing::error!(pid = pid, "Invalid JSONL from worker: {} ({})", e, line);
                                continue;
                            }
                        };

                        if let Some(event_name) = parsed.get("event").and_then(Value::as_str) {
                            if event_name == "worker.ready" {
                                if let Some(tx) = ready_opt.take() {
                                    let _ = tx.send(Ok(()));
                                }
                            } else if event_name == "job.progress" {
                                if let (Some(job_id), Some(req_id)) = (
                                    parsed.get("job_id").and_then(Value::as_str),
                                    parsed.get("request_id").and_then(Value::as_str),
                                ) {
                                    let ev = JobProgressEvent {
                                        job_id: job_id.to_string(),
                                        request_id: req_id.to_string(),
                                        data: parsed.get("data").cloned().unwrap_or(Value::Null),
                                    };
                                    if let Some(sink) = progress_sink.read().await.as_ref() {
                                        let _ = sink.send(ev);
                                    }
                                }
                            }
                            continue;
                        }

                        if let Some(id) = parsed.get("id").and_then(Value::as_str) {
                            let tx_opt = {
                                let mut map = pending_reader.lock().await;
                                map.remove(id)
                            };
                            if let Some(tx) = tx_opt {
                                let ok = parsed.get("ok").and_then(Value::as_bool).unwrap_or(false);
                                if ok {
                                    let data = parsed.get("data").cloned().unwrap_or(Value::Null);
                                    let _ = tx.send(Ok(data));
                                } else {
                                    let err: ProtocolError = parsed
                                        .get("error")
                                        .cloned()
                                        .and_then(|v| serde_json::from_value(v).ok())
                                        .unwrap_or(ProtocolError {
                                            code: "internal".into(),
                                            message: "Malformed worker error payload".into(),
                                            detail: line,
                                            retryable: false,
                                        });
                                    let _ = tx.send(Err(WorkerClientError::Protocol(err)));
                                }
                            }
                        }
                    }
                    Ok(None) | Err(_) => {
                        break;
                    }
                }
            }

            alive_reader.store(false, std::sync::atomic::Ordering::SeqCst);
            if let Some(tx) = ready_opt.take() {
                let _ = tx.send(Err(WorkerClientError::WorkerExited(
                    "Python worker closed stdout before ready".into(),
                )));
            }
            let mut map = pending_reader.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(WorkerClientError::WorkerExited(
                    "Python worker process exited unexpectedly".into(),
                )));
            }
            tracing::warn!(pid = pid, "Python worker stdout reader exited");
        });

        match tokio::time::timeout(self.cfg.startup_timeout, ready_rx).await {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(e))) => {
                let _ = child.kill().await;
                return Err(e);
            }
            Ok(Err(_)) => {
                let _ = child.kill().await;
                return Err(WorkerClientError::WorkerExited(
                    "Worker ready channel dropped".into(),
                ));
            }
            Err(_) => {
                let _ = child.kill().await;
                return Err(WorkerClientError::Timeout(
                    "Timed out waiting for Python worker readiness".into(),
                ));
            }
        }

        tracing::info!(pid = pid, model_id = model_id, "Engine JSONL worker ready");
        Ok(Arc::new(WorkerProcess {
            model_id: model_id.to_string(),
            child: Mutex::new(Some(child)),
            stdin_tx,
            pending,
            alive,
            pid,
        }))
    }

    pub async fn request(
        &self,
        op: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, WorkerClientError> {
        let target = {
            let guard = self.inner.lock().await;
            guard.as_ref().and_then(|p| {
                if p.alive.load(std::sync::atomic::Ordering::SeqCst) {
                    Some(p.model_id.clone())
                } else {
                    None
                }
            })
        }
        .unwrap_or_else(|| "moss-tts-v1.5".to_string());
        self.request_for_model(&target, op, params, timeout).await
    }

    pub async fn request_for_model(
        &self,
        model_id: &str,
        op: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, WorkerClientError> {
        let proc_arc = self.get_or_spawn(model_id).await?;
        let req_id = format!("req-{}", Uuid::new_v4());
        let (tx, rx) = oneshot::channel();
        {
            let mut map = proc_arc.pending.lock().await;
            map.insert(req_id.clone(), tx);
        }

        let payload = json!({
            "id": req_id,
            "op": op,
            "params": params,
        })
        .to_string();

        if proc_arc.stdin_tx.send(payload).await.is_err() {
            let mut map = proc_arc.pending.lock().await;
            map.remove(&req_id);
            proc_arc.alive.store(false, std::sync::atomic::Ordering::SeqCst);
            return Err(WorkerClientError::WorkerExited(
                "Failed writing request to worker stdin".into(),
            ));
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(WorkerClientError::WorkerExited(
                "Worker response channel dropped".into(),
            )),
            Err(_) => {
                let mut map = proc_arc.pending.lock().await;
                map.remove(&req_id);
                // If a control or generate command timed out, terminate wedged worker so next call recovers cleanly.
                tracing::error!(op = op, "Worker request timed out after {:?}; terminating worker", timeout);
                drop(map);
                self.force_reset().await;
                Err(WorkerClientError::Timeout(format!(
                    "Worker operation '{op}' timed out after {:?}",
                    timeout
                )))
            }
        }
    }

    pub async fn hello(&self) -> Result<Value, WorkerClientError> {
        self.request("hello", json!({}), self.cfg.control_timeout).await
    }

    pub async fn health(&self) -> Result<Value, WorkerClientError> {
        self.request("health", json!({}), self.cfg.control_timeout).await
    }

    pub async fn models_list(&self) -> Result<Value, WorkerClientError> {
        let active = self.active_model_id().await;
        Ok(json!({
            "models": [
                {
                    "id": "drama-3",
                    "display_name": "Fish Audio Drama 3 FP8 (Local · Comb17)",
                    "quantization": "FP8 E4M3 / BF16",
                    "runtime_config": "Auto VRAM (Comb17 4GB ↔ High-VRAM Cache)",
                    "model_dir": self.cfg.model_dir.to_string_lossy(),
                    "default_source_repo": "fishaudio/drama-3",
                    "installed": self.is_model_installed("drama-3"),
                    "active": active.as_deref() == Some("drama-3"),
                    "default": false,
                    "license_tier": "community",
                    "license_name": "Fish Audio Community License v1.0",
                    "commercial_allowed": true,
                    "voice_profile_format": ".codes.pt",
                    "capabilities": {
                        "tts": true,
                        "voice_cloning": true,
                        "reference_conditioning": true,
                        "multi_speaker_tags": true,
                        "emotion_bracket_tags": true,
                        "streaming_granularity": "none",
                        "supports_cooperative_cancel": true,
                        "notes": {
                            "quantization": "FP8 E4M3 / BF16",
                            "runtime": "PromotedDrama3Engine Comb17 (160-slot VRAM expert cache, coalesced preadv, pinned dense H2D)",
                            "multilingual": "Drama 3 tokenizer and backbone accept arbitrary UTF-8 Unicode (reported up to 83 languages).",
                            "voice_profile_format": ".codes.pt",
                            "license": "Fish Audio Community License Agreement v1.0 (commercial permitted below revenue threshold)"
                        }
                    },
                    "memory": {
                        "min_vram_mib": 3550.0,
                        "peak_vram_mib": 3788.8,
                        "recommended_ram_mib": 12000.0,
                        "disk_gib": 38.65
                    }
                },
                {
                    "id": "moss-tts-v1.5",
                    "display_name": "MOSS-TTS v1.5 (8B Q4_K_M · GPU FP16 Tok)",
                    "quantization": "Q4_K_M + FP16 Tok",
                    "runtime_config": "Auto VRAM (combo24 4GB ↔ direct_36L 8GB+)",
                    "model_dir": self.cfg.moss_model_dir.to_string_lossy(),
                    "default_source_repo": "OpenMOSS-Team/MOSS-TTS-v1.5 + OpenMOSS-Team/MOSS-Audio-Tokenizer",
                    "installed": self.is_model_installed("moss-tts-v1.5"),
                    "active": active.as_deref() == Some("moss-tts-v1.5"),
                    "default": true,
                    "license_tier": "apache_2_0",
                    "license_name": "Apache License 2.0",
                    "commercial_allowed": true,
                    "voice_profile_format": ".moss.npy",
                    "capabilities": {
                        "tts": true,
                        "voice_cloning": true,
                        "reference_conditioning": true,
                        "multi_speaker_tags": false,
                        "emotion_bracket_tags": false,
                        "streaming_granularity": "none",
                        "supports_cooperative_cancel": true,
                        "notes": {
                            "quantization": "Q4_K_M GGUF backbone + FP16 Tokenizer v1",
                            "multilingual": "MOSS-TTS v1.5 Delay 8B Q4_K_M supports 31+ languages (English, Arabic, French, Chinese, etc.) via Language tags.",
                            "runtime": "combo24 default (24 GPU layers, 4 physical cores, F16 KV, GPU FP16 Tokenizer v1 24kHz mono)",
                            "voice_profile_format": ".moss.npy",
                            "license": "Apache License 2.0"
                        }
                    },
                    "memory": {
                        "min_vram_mib": 3269.0,
                        "peak_vram_mib": 3269.0,
                        "recommended_ram_mib": 6000.0,
                        "disk_gib": 14.3
                    }
                },
                {
                    "id": "fish-s2-pro",
                    "display_name": "Fish Audio S2-Pro (Q4_K_M · Native CUDA)",
                    "quantization": "GGUF Q4_K_M",
                    "runtime_config": "36L CUDA + CPU Codec",
                    "model_dir": self.cfg.s2_model_dir.to_string_lossy(),
                    "default_source_repo": "rodrigomt/s2-pro-gguf",
                    "installed": self.is_model_installed("fish-s2-pro"),
                    "active": active.as_deref() == Some("fish-s2-pro"),
                    "default": false,
                    "license_tier": "research_non_commercial",
                    "license_name": "Fish Audio Research License",
                    "commercial_allowed": false,
                    "voice_profile_format": ".s2voice",
                    "capabilities": {
                        "tts": true,
                        "voice_cloning": true,
                        "reference_conditioning": true,
                        "multi_speaker_tags": true,
                        "emotion_bracket_tags": true,
                        "streaming_granularity": "none",
                        "supports_cooperative_cancel": true,
                        "notes": {
                            "quantization": "GGUF Q4_K_M",
                            "multilingual": "Qwen3 ByteLevel BPE UTF-8 tokenizer; validated on English and Arabic.",
                            "runtime": "Native rodrigomatta/s2.cpp CUDA Q4_K_M (--gpu-layers 36, --codec-cpu, --threads 4, offline --stream-decode-stride 4096)",
                            "voice_profile_format": ".s2voice (isolated from DRAMA3 .codes.pt)",
                            "license": "Fish Audio Research License (Non-Commercial / Research Use Only — NOT cleared for commercial deployment)"
                        }
                    },
                    "memory": {
                        "min_vram_mib": 2400.0,
                        "peak_vram_mib": 2900.0,
                        "recommended_ram_mib": 4096.0,
                        "disk_gib": 3.34
                    }
                },
                {
                    "id": "drama-3-q4",
                    "display_name": "Fish Audio Drama 3 Q4 (W4A16 G=128 · e6_safe_800)",
                    "quantization": "W4A16 (GPTQ sym G=128)",
                    "runtime_config": "Auto VRAM (e6_safe_800 4GB ↔ direct_gpu_full 24GB)",
                    "model_dir": self.cfg.q4_model_dir.to_string_lossy(),
                    "default_source_repo": "akhaliq/drama-3-int4",
                    "installed": self.is_model_installed("drama-3-q4"),
                    "active": active.as_deref() == Some("drama-3-q4"),
                    "default": false,
                    "license_tier": "community",
                    "license_name": "Fish Audio Community License v1.0",
                    "commercial_allowed": true,
                    "voice_profile_format": ".q4.codes.pt",
                    "capabilities": {
                        "tts": true,
                        "voice_cloning": true,
                        "reference_conditioning": true,
                        "multi_speaker_tags": true,
                        "emotion_bracket_tags": true,
                        "streaming_granularity": "none",
                        "supports_cooperative_cancel": true,
                        "notes": {
                            "quantization": "W4A16 GPTQ symmetric (group_size=128) + Triton fused GEMV/dequant",
                            "runtime": "e6_safe_800 default (800-slot L0..L7 VRAM expert cache + GPU embed_cand & shared MTP tower; q4_base_310 internal fallback)",
                            "multilingual": "Drama 3 tokenizer and backbone accept arbitrary UTF-8 Unicode (reported up to 83 languages); verified on EN + AR.",
                            "voice_profile_format": ".q4.codes.pt (44.1 kHz DAC codes encoded from reference WAV)",
                            "license": "Fish Audio Community License Agreement v1.0"
                        }
                    },
                    "memory": {
                        "min_vram_mib": 3126.0,
                        "peak_vram_mib": 3296.0,
                        "recommended_ram_mib": 6000.0,
                        "disk_gib": 20.66
                    }
                },
                {
                    "id": "fallback-tts",
                    "display_name": "Universal CPU Fallback (MMS-TTS · VITS)",
                    "quantization": "FP32 VITS (Zero-CUDA)",
                    "runtime_config": "CPU Portable (Any PC)",
                    "model_dir": self.cfg.fallback_model_dir.to_string_lossy(),
                    "default_source_repo": "facebook/mms-tts-eng",
                    "installed": self.is_model_installed("fallback-tts"),
                    "active": active.as_deref() == Some("fallback-tts"),
                    "default": false,
                    "license_tier": "non_commercial",
                    "license_name": "CC-BY-NC-4.0 (Meta MMS)",
                    "commercial_allowed": false,
                    "voice_profile_format": "builtin",
                    "capabilities": {
                        "tts": true,
                        "voice_cloning": false,
                        "reference_conditioning": false,
                        "multi_speaker_tags": false,
                        "emotion_bracket_tags": false,
                        "streaming_granularity": "none",
                        "supports_cooperative_cancel": true,
                        "notes": {
                            "device": "Runs purely on CPU on any Linux/Windows/macOS machine with zero GPU or CUDA requirement.",
                            "runtime": "Hugging Face transformers VitsModel + VitsTokenizer (0 MiB VRAM, ~300 MiB RAM)",
                            "fallback": "Also acts as automatic fallback when a GPU engine is missing, out of VRAM, or running on a CPU-only PC."
                        }
                    },
                    "memory": {
                        "min_vram_mib": 0.0,
                        "peak_vram_mib": 0.0,
                        "recommended_ram_mib": 512.0,
                        "disk_gib": 0.14
                    }
                }
            ]
        }))
    }

    pub async fn tts_cancel(&self, job_id: &str) -> Result<Value, WorkerClientError> {
        self.request(
            "tts.cancel",
            json!({ "job_id": job_id }),
            self.cfg.control_timeout,
        )
        .await
    }

    pub async fn tts_generate(&self, params: &TtsGenerateParams) -> Result<Value, WorkerClientError> {
        let target_model = if params.model_id.trim().is_empty() {
            "moss-tts-v1.5"
        } else {
            params.model_id.as_str()
        };
        let val = serde_json::to_value(params)
            .map_err(|e| WorkerClientError::Io(format!("Serialization failure: {e}")))?;
        self.request_for_model(target_model, "tts.generate", val, self.cfg.generate_timeout)
            .await
    }

    pub async fn voice_encode_ref(
        &self,
        model_id: &str,
        audio_path: &str,
        out_codes_path: &str,
        transcript: Option<&str>,
    ) -> Result<Value, WorkerClientError> {
        let mut payload = json!({
            "audio_path": audio_path,
            "out_codes_path": out_codes_path,
        });
        if let Some(t) = transcript {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("transcript".into(), Value::String(t.to_string()));
            }
        }
        self.request_for_model(
            model_id,
            "voice.encode_ref",
            payload,
            self.cfg.generate_timeout,
        )
        .await
    }

    async fn terminate_worker_process(proc_arc: Arc<WorkerProcess>) {
        if proc_arc.alive.load(std::sync::atomic::Ordering::SeqCst) {
            let req_id = format!("shutdown-{}", Uuid::new_v4());
            let (tx, rx) = oneshot::channel();
            {
                let mut map = proc_arc.pending.lock().await;
                map.insert(req_id.clone(), tx);
            }
            let msg = json!({ "id": req_id, "op": "shutdown", "params": {} }).to_string();
            if proc_arc.stdin_tx.send(msg).await.is_ok() {
                let _ = tokio::time::timeout(Duration::from_secs(12), rx).await;
            }
        }

        proc_arc.alive.store(false, std::sync::atomic::Ordering::SeqCst);
        let mut child_guard = proc_arc.child.lock().await;
        if let Some(mut ch) = child_guard.take() {
            match tokio::time::timeout(Duration::from_secs(5), ch.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    tracing::warn!(pid = proc_arc.pid, "Worker did not exit cleanly; sending SIGKILL");
                    let _ = ch.kill().await;
                    let _ = ch.wait().await;
                }
            }
        }
    }

    pub async fn force_reset(&self) {
        let old = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        if let Some(proc_arc) = old {
            proc_arc.alive.store(false, std::sync::atomic::Ordering::SeqCst);
            let mut child_guard = proc_arc.child.lock().await;
            if let Some(mut ch) = child_guard.take() {
                let _ = ch.kill().await;
                let _ = ch.wait().await;
            }
        }
    }

    pub async fn shutdown(&self) {
        let proc_opt = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        let Some(proc_arc) = proc_opt else {
            return;
        };
        let pid = proc_arc.pid;
        Self::terminate_worker_process(proc_arc).await;
        let _ = verify_cuda_released(pid).await;
    }
}

#[derive(Debug, Clone)]
pub struct WorkerProcessInfo {
    pub pid: u32,
    pub model_id: String,
}
