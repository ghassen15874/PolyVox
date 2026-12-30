//! PolyVox Studio Local Inference HTTP Daemon entrypoint.

use std::net::SocketAddr;
use std::time::Duration;

use api::paths::resolve_runtime_paths;
use api::psi::MemoryGuardConfig;
use api::{serve, ApiConfig, AppState};
use engine_client::WorkerConfig;
use tracing_subscriber::EnvFilter;

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let bind_raw = std::env::var("POLYVOX_BIND")
        .or_else(|_| std::env::var("DRAMA3_BIND"))
        .unwrap_or_else(|_| "127.0.0.1:8765".to_string());
    let bind_addr: SocketAddr = bind_raw.parse().map_err(|e| format!("Invalid bind address '{bind_raw}': {e}"))?;

    let paths = resolve_runtime_paths();
    tracing::info!(
        repo_root = %paths.repo_root.display(),
        python_bin = %paths.python_bin.display(),
        "Resolved portable runtime paths"
    );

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

    let state = AppState::build(api_cfg, worker_cfg).map_err(|e| format!("Startup error: {e}"))?;

    let shutdown_signal = async {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                sig.recv().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();

        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate => {},
        }
        tracing::info!("Shutdown signal received, stopping PolyVox Studio server and worker cleanly...");
    };

    serve(state, shutdown_signal).await?;
    Ok(())
}
