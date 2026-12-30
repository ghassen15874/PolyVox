//! Linux memory pressure protection using PSI (/proc/pressure/memory), /proc/meminfo, and /proc/vmstat.

use serde::Serialize;

#[derive(Debug, Clone)]
pub struct MemoryGuardConfig {
    pub min_mem_available_mib: f64,
    pub max_psi_some_avg10: f64,
    pub max_psi_full_avg10: f64,
}

impl Default for MemoryGuardConfig {
    fn default() -> Self {
        Self {
            min_mem_available_mib: 2500.0,
            max_psi_some_avg10: 25.0,
            max_psi_full_avg10: 5.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MemorySnapshot {
    pub mem_total_mib: f64,
    pub mem_available_mib: f64,
    pub swap_total_mib: f64,
    pub swap_used_mib: f64,
    pub pswpin_pages: u64,
    pub pswpout_pages: u64,
    pub pgmajfault_count: u64,
    pub psi_available: bool,
    pub psi_some_avg10: f64,
    pub psi_some_avg60: f64,
    pub psi_full_avg10: f64,
    pub psi_full_avg60: f64,
}

#[derive(Debug, Clone)]
pub struct MemoryPressureViolation {
    pub reason: String,
    pub snapshot: MemorySnapshot,
}

fn parse_psi_avg10(line: &str) -> (f64, f64) {
    let mut avg10 = 0.0;
    let mut avg60 = 0.0;
    for tok in line.split_whitespace() {
        if let Some(v) = tok.strip_prefix("avg10=") {
            avg10 = v.parse::<f64>().unwrap_or(0.0);
        } else if let Some(v) = tok.strip_prefix("avg60=") {
            avg60 = v.parse::<f64>().unwrap_or(0.0);
        }
    }
    (avg10, avg60)
}

pub fn sample_memory_snapshot() -> MemorySnapshot {
    let mut mem_total_kib = 0.0_f64;
    let mut mem_avail_kib = 0.0_f64;
    let mut swap_total_kib = 0.0_f64;
    let mut swap_free_kib = 0.0_f64;

    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap_or("");
            let val = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            match key {
                "MemTotal:" => mem_total_kib = val,
                "MemAvailable:" => mem_avail_kib = val,
                "SwapTotal:" => swap_total_kib = val,
                "SwapFree:" => swap_free_kib = val,
                _ => {}
            }
        }
    }

    let mut pswpin = 0_u64;
    let mut pswpout = 0_u64;
    let mut pgmajfault = 0_u64;
    if let Ok(content) = std::fs::read_to_string("/proc/vmstat") {
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                if let Ok(num) = v.parse::<u64>() {
                    match k {
                        "pswpin" => pswpin = num,
                        "pswpout" => pswpout = num,
                        "pgmajfault" => pgmajfault = num,
                        _ => {}
                    }
                }
            }
        }
    }

    let mut psi_available = false;
    let mut some_10 = 0.0;
    let mut some_60 = 0.0;
    let mut full_10 = 0.0;
    let mut full_60 = 0.0;
    if let Ok(content) = std::fs::read_to_string("/proc/pressure/memory") {
        psi_available = true;
        for line in content.lines() {
            if line.starts_with("some ") {
                let (a10, a60) = parse_psi_avg10(line);
                some_10 = a10;
                some_60 = a60;
            } else if line.starts_with("full ") {
                let (a10, a60) = parse_psi_avg10(line);
                full_10 = a10;
                full_60 = a60;
            }
        }
    }

    MemorySnapshot {
        mem_total_mib: (mem_total_kib / 1024.0 * 100.0).round() / 100.0,
        mem_available_mib: (mem_avail_kib / 1024.0 * 100.0).round() / 100.0,
        swap_total_mib: (swap_total_kib / 1024.0 * 100.0).round() / 100.0,
        swap_used_mib: ((swap_total_kib - swap_free_kib).max(0.0) / 1024.0 * 100.0).round() / 100.0,
        pswpin_pages: pswpin,
        pswpout_pages: pswpout,
        pgmajfault_count: pgmajfault,
        psi_available,
        psi_some_avg10: some_10,
        psi_some_avg60: some_60,
        psi_full_avg10: full_10,
        psi_full_avg60: full_60,
    }
}

pub fn check_memory_readiness(cfg: &MemoryGuardConfig) -> Result<MemorySnapshot, MemoryPressureViolation> {
    let snap = sample_memory_snapshot();
    // On non-Linux hosts without /proc/meminfo, mem_total_mib is 0; skip Linux proc guard safely.
    if snap.mem_total_mib > 0.0 && snap.mem_available_mib < cfg.min_mem_available_mib {
        return Err(MemoryPressureViolation {
            reason: format!(
                "MemAvailable {:.1} MiB is below required minimum {:.1} MiB",
                snap.mem_available_mib, cfg.min_mem_available_mib
            ),
            snapshot: snap,
        });
    }
    if snap.psi_available && snap.psi_full_avg10 > cfg.max_psi_full_avg10 {
        return Err(MemoryPressureViolation {
            reason: format!(
                "Linux PSI memory full avg10={:.2}% exceeds threshold {:.2}%",
                snap.psi_full_avg10, cfg.max_psi_full_avg10
            ),
            snapshot: snap,
        });
    }
    if snap.psi_available && snap.psi_some_avg10 > cfg.max_psi_some_avg10 {
        return Err(MemoryPressureViolation {
            reason: format!(
                "Linux PSI memory some avg10={:.2}% exceeds threshold {:.2}%",
                snap.psi_some_avg10, cfg.max_psi_some_avg10
            ),
            snapshot: snap,
        });
    }
    Ok(snap)
}
