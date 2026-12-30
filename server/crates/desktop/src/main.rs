//! PolyVox Studio Desktop (Tauri 2) wrapping the embedded Axum API & Python worker lifecycle.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use api::paths::resolve_runtime_paths;
use api::psi::MemoryGuardConfig;
use api::{serve_with_listener, ApiConfig, AppState};
use engine_client::WorkerConfig;
use serde::Serialize;
use tokio::sync::Notify;
use tracing_subscriber::EnvFilter;

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default)
}

#[derive(Debug, Clone, Serialize)]
struct BackendStatusPayload {
    mode: String,
    bind_url: String,
    owns_backend: bool,
    startup_error: Option<String>,
}

struct BackendLifecycle {
    status: BackendStatusPayload,
    shutdown_notify: Arc<Notify>,
    server_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    runtime: Arc<tokio::runtime::Runtime>,
}

impl BackendLifecycle {
    fn shutdown_blocking(&self) {
        self.shutdown_notify.notify_waiters();
        let task_opt = self.server_task.lock().ok().and_then(|mut g| g.take());
        if let Some(handle) = task_opt {
            let _ = self.runtime.block_on(async move {
                let _ = tokio::time::timeout(Duration::from_secs(15), handle).await;
            });
        }
    }
}

#[tauri::command]
fn get_backend_status(state: tauri::State<'_, Arc<BackendLifecycle>>) -> BackendStatusPayload {
    state.status.clone()
}

fn start_embedded_or_attach() -> Arc<BackendLifecycle> {
    let runtime = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed initializing Tokio runtime"),
    );

    let bind_raw = std::env::var("POLYVOX_BIND")
        .or_else(|_| std::env::var("DRAMA3_BIND"))
        .unwrap_or_else(|_| "127.0.0.1:8765".to_string());
    let bind_addr: SocketAddr = bind_raw
        .parse()
        .unwrap_or_else(|_| "127.0.0.1:8765".parse().expect("valid loopback addr"));
    let bind_url = format!("http://{bind_addr}");

    let shutdown_notify = Arc::new(Notify::new());

    if !bind_addr.ip().is_loopback() {
        return Arc::new(BackendLifecycle {
            status: BackendStatusPayload {
                mode: "error".into(),
                bind_url,
                owns_backend: false,
                startup_error: Some(format!(
                    "Refused non-loopback DRAMA3_BIND '{bind_addr}'"
                )),
            },
            shutdown_notify,
            server_task: Mutex::new(None),
            runtime,
        });
    }

    match std::net::TcpListener::bind(bind_addr) {
        Ok(std_listener) => {
            if let Err(e) = std_listener.set_nonblocking(true) {
                return Arc::new(BackendLifecycle {
                    status: BackendStatusPayload {
                        mode: "error".into(),
                        bind_url,
                        owns_backend: false,
                        startup_error: Some(format!("Listener setup failed: {e}")),
                    },
                    shutdown_notify,
                    server_task: Mutex::new(None),
                    runtime,
                });
            }

            let paths = resolve_runtime_paths();
            let api_cfg = ApiConfig {
                bind_addr,
                data_dir: paths.data_dir,
                allow_non_loopback: false,
                memory_guard: MemoryGuardConfig {
                    min_mem_available_mib: env_f64("DRAMA3_MIN_MEM_AVAILABLE_MIB", 2500.0),
                    max_psi_some_avg10: env_f64("DRAMA3_MAX_PSI_SOME_AVG10", 25.0),
                    max_psi_full_avg10: env_f64("DRAMA3_MAX_PSI_FULL_AVG10", 5.0),
                },
                max_queue_depth: 32,
            };
            let worker_cfg = WorkerConfig {
                python_bin: paths.python_bin,
                repo_root: paths.repo_root,
                model_dir: paths.drama3_fp8_dir,
                q4_model_dir: paths.drama3_q4_dir,
                moss_model_dir: paths.moss_dir,
                s2_model_dir: paths.s2_dir,
                fallback_model_dir: paths.fallback_dir,
                startup_timeout: Duration::from_secs(45),
                control_timeout: Duration::from_secs(15),
                generate_timeout: Duration::from_secs(
                    std::env::var("DRAMA3_GENERATE_TIMEOUT_SECS")
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(1800),
                ),
            };

            let _rt_guard = runtime.enter();
            match AppState::build(api_cfg, worker_cfg) {
                Ok(app_state) => {
                    let notify_wait = shutdown_notify.clone();
                    let tokio_listener = tokio::net::TcpListener::from_std(std_listener)
                        .expect("valid std TcpListener");
                    let handle = tokio::spawn(async move {
                        let shutdown_fut = async move {
                            notify_wait.notified().await;
                        };
                        if let Err(err) = serve_with_listener(tokio_listener, app_state, shutdown_fut).await {
                            tracing::error!("Embedded API server terminated with error: {err}");
                        }
                    });
                    drop(_rt_guard);

                    tracing::info!("Started embedded PolyVox Studio Axum backend on {bind_url}");
                    Arc::new(BackendLifecycle {
                        status: BackendStatusPayload {
                            mode: "embedded".into(),
                            bind_url,
                            owns_backend: true,
                            startup_error: None,
                        },
                        shutdown_notify,
                        server_task: Mutex::new(Some(handle)),
                        runtime,
                    })
                }
                Err(err) => Arc::new(BackendLifecycle {
                    status: BackendStatusPayload {
                        mode: "error".into(),
                        bind_url,
                        owns_backend: false,
                        startup_error: Some(err),
                    },
                    shutdown_notify,
                    server_task: Mutex::new(None),
                    runtime,
                }),
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            tracing::info!("Port {bind_addr} already bound; attaching cleanly to external local API");
            Arc::new(BackendLifecycle {
                status: BackendStatusPayload {
                    mode: "external".into(),
                    bind_url,
                    owns_backend: false,
                    startup_error: None,
                },
                shutdown_notify,
                server_task: Mutex::new(None),
                runtime,
            })
        }
        Err(e) => Arc::new(BackendLifecycle {
            status: BackendStatusPayload {
                mode: "error".into(),
                bind_url,
                owns_backend: false,
                startup_error: Some(format!("Failed binding {bind_addr}: {e}")),
            },
            shutdown_notify,
            server_task: Mutex::new(None),
            runtime,
        }),
    }
}

fn main() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();

    let lifecycle = start_embedded_or_attach();
    let lifecycle_exit = lifecycle.clone();

    let app = tauri::Builder::default()
        .manage(lifecycle)
        .invoke_handler(tauri::generate_handler![get_backend_status])
        .build(tauri::generate_context!())
        .expect("Failed building PolyVox Studio Tauri application");

    app.run(move |_app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            tracing::info!("PolyVox Studio exiting; cleaning up backend lifecycle");
            lifecycle_exit.shutdown_blocking();
        }
    });
}
