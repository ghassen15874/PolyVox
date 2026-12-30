//! Portable runtime path discovery and host CPU/GPU capability probing.
//!
//! Ensures PolyVox Studio discovers the repository root, Python environment,
//! model directories, and hardware telemetry dynamically on any user's PC
//! without hardcoded developer paths or GPU assumptions.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct HostCapabilities {
    pub os: &'static str,
    pub arch: &'static str,
    pub cpu_cores: usize,
    pub has_cuda: bool,
    pub gpu_name: Option<String>,
    pub gpu_total_mib: f64,
    pub repo_root: String,
    pub python_bin: String,
}

#[derive(Debug, Clone)]
pub struct ResolvedRuntimePaths {
    pub repo_root: PathBuf,
    pub python_bin: PathBuf,
    pub drama3_fp8_dir: PathBuf,
    pub drama3_q4_dir: PathBuf,
    pub moss_dir: PathBuf,
    pub s2_dir: PathBuf,
    pub data_dir: PathBuf,
}

fn env_first(keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Ok(val) = std::env::var(k) {
            let t = val.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn looks_like_repo_root(dir: &Path) -> bool {
    dir.join("engines/worker.py").exists() || dir.join("engines/adapter.py").exists()
}

pub fn resolve_repo_root() -> PathBuf {
    if let Some(p) = env_first(&["POLYVOX_REPO_ROOT", "DRAMA3_REPO_ROOT"]) {
        return PathBuf::from(p);
    }

    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if looks_like_repo_root(anc) {
                return anc.to_path_buf();
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if looks_like_repo_root(anc) {
                return anc.to_path_buf();
            }
        }
    }

    // Compile-time fallback: <repo>/server/crates/api -> ancestor(3) == <repo>
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors() {
        if looks_like_repo_root(anc) {
            return anc.to_path_buf();
        }
    }

    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

pub fn resolve_python_bin(repo_root: &Path) -> PathBuf {
    if let Some(p) = env_first(&["POLYVOX_PYTHON_BIN", "DRAMA3_PYTHON_BIN"]) {
        return PathBuf::from(p);
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
        let vp = PathBuf::from(venv);
        candidates.push(vp.join("bin/python"));
        candidates.push(vp.join("Scripts/python.exe"));
    }

    for folder in [".venv", "venv"] {
        candidates.push(repo_root.join(folder).join("bin/python"));
        candidates.push(repo_root.join(folder).join("bin/python3"));
        candidates.push(repo_root.join(folder).join("Scripts/python.exe"));
    }

    if let Some(home) = env_first(&["HOME", "USERPROFILE"]) {
        let home_p = PathBuf::from(home);
        candidates.push(home_p.join(".pyshare/environments/polyvox-studio/bin/python"));
        candidates.push(home_p.join(".pyshare/environments/drama3-airllm/bin/python"));
    }

    for cand in candidates {
        if cand.exists() {
            return cand;
        }
    }

    // Search system PATH for python3 / python
    let probe_cmd = if cfg!(windows) { "where" } else { "which" };
    for py in ["python3", "python"] {
        if let Ok(out) = Command::new(probe_cmd).arg(py).output() {
            if out.status.success() {
                if let Some(first_line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                    let p = PathBuf::from(first_line.trim());
                    if p.exists() {
                        return p;
                    }
                }
            }
        }
    }

    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

pub fn resolve_runtime_paths() -> ResolvedRuntimePaths {
    let repo_root = resolve_repo_root();
    let python_bin = resolve_python_bin(&repo_root);

    let pick_dir = |keys: &[&str], rel: &str| -> PathBuf {
        env_first(keys)
            .map(PathBuf::from)
            .unwrap_or_else(|| repo_root.join(rel))
    };

    ResolvedRuntimePaths {
        drama3_fp8_dir: pick_dir(&["POLYVOX_DRAMA3_FP8_DIR", "DRAMA3_MODEL_DIR"], "models/drama3-fp8"),
        drama3_q4_dir: pick_dir(&["POLYVOX_DRAMA3_Q4_DIR", "DRAMA3_Q4_MODEL_DIR"], "models/drama3-q4"),
        moss_dir: pick_dir(&["POLYVOX_MOSS_DIR", "MOSS_MODEL_DIR"], "models/moss"),
        s2_dir: pick_dir(&["POLYVOX_S2_DIR", "S2PRO_MODEL_DIR"], "models/s2"),
        data_dir: pick_dir(&["POLYVOX_DATA_DIR", "DRAMA3_DATA_DIR"], "data"),
        repo_root,
        python_bin,
    }
}

pub fn probe_host_capabilities(paths: &ResolvedRuntimePaths) -> HostCapabilities {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut has_cuda = false;
    let mut gpu_name: Option<String> = None;
    let mut gpu_total_mib = 0.0;

    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = txt.lines().next() {
                let parts: Vec<&str> = first.split(',').map(str::trim).collect();
                if let Some(name) = parts.first().filter(|s| !s.is_empty()) {
                    gpu_name = Some((*name).to_string());
                    has_cuda = true;
                }
                if let Some(mem_s) = parts.get(1) {
                    if let Ok(m) = mem_s.parse::<f64>() {
                        gpu_total_mib = m;
                    }
                }
            }
        }
    }

    HostCapabilities {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cpu_cores,
        has_cuda,
        gpu_name,
        gpu_total_mib,
        repo_root: paths.repo_root.to_string_lossy().into_owned(),
        python_bin: paths.python_bin.to_string_lossy().into_owned(),
    }
}

/// Sample live GPU VRAM (used_mib, total_mib) via `nvidia-smi` for dynamic telemetry.
pub fn sample_gpu_vram() -> Option<(f64, f64)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let first = txt.lines().next()?;
    let mut parts = first.split(',').map(str::trim);
    let used = parts.next()?.parse::<f64>().ok()?;
    let total = parts.next()?.parse::<f64>().ok()?;
    Some((used, total))
}
