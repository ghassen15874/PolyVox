# Experiment 22.9 — Isolated Host Preparation & Clean Comb17 Production Promotion Report

**Final Decision:** **`COMB17 PROMOTED — ALL GATES PASSED`**  
**Artifact Root:** [experiments/exp22/phase9_isolated/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/)

---

## Executive Summary

Under a dedicated, verified-idle host environment where `firefox-esr` (`13` processes, `2,456.91 MiB` total RSS) was gracefully terminated before promotion and no browsers or background user applications ran across `60 s` of readiness monitoring or `7` subsequent inference/validation subprocesses, the exact pre-validated `Comb17` candidate (`Comb17_F3_02468_hybrid_lfu_fcap4_below8_lru_at_8`, `cache_cap = 160`) was cleanly promoted into [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) and passed **all** integrity, correctness, fault-injection, swap-freedom (`pswpout = 0`, `VmSwap = 0.0 MiB`), VRAM-guard (`256.8 MiB` headroom), and clean smoke gates.

An immutable `S4_A` rollback backup (`chmod 444`) is preserved at [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py), while [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) and [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) remain byte-identical to their protected baselines.

---

## Phase 0 — Dedicated Isolated Execution Environment

### 0.1–0.2 Process Audit & Graceful Application Cleanup

Process audits before ([processes_before.txt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/audit/processes_before.txt)), after ([processes_after.txt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/audit/processes_after.txt)), and structured cleanup metadata ([cleanup_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/audit/cleanup_audit.json)) recorded the workspace cleanup.

- **Gracefully closed via `kill -TERM 901162` (`13` processes, `2,456.91 MiB` total RSS reclaimed):**

| PID | Process / Helper | RSS (`MiB`) | CPU (`%`) | Safety Justification |
| :---: | :--- | :---: | :---: | :--- |
| `901635` | `Isolated Web Co` | `790.41` | `18.3%` | Firefox tab renderer helper; unnecessary user browser workload |
| `901162` | `firefox-esr` | `521.82` | `8.6%` | Firefox main browser process; root cause of prior Exp 22.8 RAM/CPU contention |
| `901543` | `WebExtensions` | `270.00` | `0.4%` | Firefox extension host; non-essential browser child |
| `901349` | `Privileged Cont` | `167.13` | `0.1%` | Firefox privileged content child; non-essential browser child |
| `901501` | `file:// Content` | `142.07` | `0.1%` | Firefox local-file renderer child; non-essential browser child |
| `901639` | `Isolated Web Co` | `135.75` | `0.3%` | Firefox tab renderer helper; non-essential browser child |
| `901905` | `Web Content` | `94.20` | — | Firefox preallocated content child; non-essential browser child |
| `901642` | `Web Content` | `93.70` | — | Firefox preallocated content child; non-essential browser child |
| `902150` | `Web Content` | `93.28` | — | Firefox preallocated content child; non-essential browser child |
| `901354` | `RDD Process` | `53.12` | — | Firefox remote media decoder child; non-essential browser child |
| `901332` | `Socket Process` | `48.80` | — | Firefox network socket child; non-essential browser child |
| `901598` | `Utility Process` | `43.54` | — | Firefox utility child; non-essential browser child |
| `901170` | `crashhelper` | `3.09` | — | Firefox crash helper daemon; exited with main browser |

- **Preserved processes:** All essential OS/kernel/systemd daemons, desktop session processes, the IDE ancestor chain (`qterminal (216648) -> zsh -> antigravity-ide -> agy`), and idle `qterminal (7018)`.
- **Host memory transition (`free -m`):** RAM `used` dropped from `4,502 MiB` to `3,017 MiB`; `available` rose from `11,276 MiB` to `12,761 MiB` (`SwapUsed = 3,197 MiB` dormant / unaccessed).

### 0.3–0.5 Runtime Settings & 60-Second Host Readiness Gate

Verified inside [host_readiness_60s.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/telemetry/host_readiness_60s.json) across `12 × 5 s` continuous baseline samples (`host_ready: true`):

- **Runtime & CPU controls preserved:** `torch_num_threads = 4`, `torch_num_interop_threads = 1`, `sched_affinity = [0, 1, 2, 3]`, governor `powersave`, EPP `balance_performance`.
- **Browser processes present:** `[]` (`0` browser or extension processes).
- **60s `pswpout` / `pgsteal_kswapd`:** `total_60s_pswpout = 0`, `total_60s_pgsteal_kswapd = 0`.
- **60s `MemAvailable`:** `12,436.36 – 12,529.49 MiB` (`93.13 MiB` total spread).
- **60s host utilization:** `mean_cpu_util_pct = 7.96%`, `max_gpu_util_pct = 0.0%`, `mean_nvme_read_mbs = 0.108 MB/s`.

---

## Phase 1 & Phase 2 — Immutable Audit, Backup, and Controlled Promotion

Recorded in [phase1_audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/phase1_audit.json) and [logs/phase0_phase1.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/logs/phase0_phase1.log):

| Artifact | Path | Expected / Verified SHA-256 | Status |
| :--- | :--- | :--- | :---: |
| **Pre-promotion `S4_A` Production** | [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | **VERIFIED** |
| **Immutable `S4_A` Backup (`chmod 444`)** | [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py) | `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` | **BYTE-IDENTICAL** |
| **Approved `Comb17` Candidate** | [drama3_optimized_engine.comb17_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase6/promotion/drama3_optimized_engine.comb17_candidate.py) | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | **VERIFIED** |
| **Promoted `Comb17` Production** | [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | **PROMOTED** |
| **Protected Baseline (`inference.py`)** | [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | **UNTOUCHED** |
| **Protected Codec (`dac_codec.py`)** | [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py) | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | **UNTOUCHED** |

Runtime pool configuration verified unchanged at `cache_cap = 160` (`480.12 MiB` = `503,439,360` bytes pinned pool).

---

## Phase 3 — Production Correctness & Fault-Injection Validation

Recorded in [phase3_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/phase3_results.json), [phase3_correctness.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/correctness/phase3_correctness.json), [phase3_fault.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/correctness/phase3_fault.json), and [logs/phase3_phase4.log](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/logs/phase3_phase4.log):

### 3.1 Production Parity & Cache Invariants (`"Hello world!"`, `seed=42`)

- **Policy & Capacity:** `policy = "hybrid_comb17"`, `cache_cap = 160`.
- **Exact Output Parity:** `tokens = 319` (`tokens_exact = true`), `frames = 29`, `natural_eos = true` (`eos_token_id = 248046`), `audio_finite = true`, `wav_sha256 = 4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` (`wav_exact = true`, [phase3_hello29.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/correctness/phase3_hello29.wav)).
- **Comb17 Quota & Lifecycle Invariants:** `max_global_occupancy = 160`, `quota_violations = 0`, `end_resident_count = 160` (`L00_07: 0, L08_15: 16, L16_23: 32, L24_31: 48, L32_39: 64`), `end_scales_finite = true`, `pinned_restored_before_close = 24`, `resident_after_close = 0`, `post_release_lookup_blocked = true`, `post_release_admit_blocked = true`.
- **AR Cache Telemetry:** `hits = 2,371`, `misses = 6,909`, `admissions = 2,075`, `evictions = 1,979`, `rejections = 4,834`.
- **VRAM & Cleanup:** `peak_ar_alloc_mib = 3,493.24`, `peak_ar_reserved_mib = 3,532.0`, `guard_headroom_mib = 256.8`, `post_cleanup_alloc_mib = 8.189`, `post_cleanup_reserved_mib = 28.0`.
- **Host & Swap Telemetry:** `MemAvailable: 12,203.29 -> 10,104.89 MiB`, `VmHWM = 4,044.19 MiB`, `VmRSS = 2,577.71 MiB`, `VmSwap = 0.0 MiB`, `pswpout = 0`, `pswpin = 154`, `pgmajfault = 1,882`, `nvme_read_mib = 21,925.3`, `prefill_s = 14.2123`, `ar_s = 19.4949`, `e2e_s = 36.3569`.

### 3.2 Direct Promoted Engine Fault Injection (AR Step `4` `RuntimeError`)

- `fault_caught = true` (`ar_step_at_fault = 4`), `pinned_restored_before_close = 24`, `cache_resident_after_close = 0`, `post_release_lookup_blocked = true`, `post_release_admit_blocked = true`.
- Post-cleanup VRAM: `246.697 MiB` allocated, `270.0 MiB` reserved; host swap: `VmSwap = 0.0 MiB`, `pswpout = 0`, `pgmajfault = 54`.

---

## Phase 4 — Clean Production Smoke Benchmark (`2` Warmups + `3` Smoke Runs)

Executed uninstrumented (`audit_d2d = False`, `audit_events = False`) directly against promoted `PromotedDrama3Engine` ([phase4_smoke_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/phase4_smoke_results.json)):

| Run | Prefill (`s`) | AR (`s`) | DAC+Tail (`s`) | **E2E (`s`)** | AR IO Wait (`s`) | NVMe Read (`MiB` @ `MB/s`) | `pswpout` | `VmSwap` | `pgmajfault` | GPU (`°C` / Throttle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `warmup_01` | `13.4704` | `19.0705` | `2.5383` | `35.0792` | `8.5674` | `21,857.64` (`623.09`) | `0` | `0.0` | `1,770` | `48.0→53.0` (`0x0`) |
| `warmup_02` | `13.4829` | `18.6259` | `2.7497` | `34.8585` | `8.0909` | `21,130.56` (`606.18`) | `0` | `0.0` | `1,776` | `49.0→54.0` (`0x0`) |
| **`smoke_01`** | `13.6823` | `19.0818` | `2.6226` | **`35.3867`** | `7.6744` | `20,813.77` (`588.18`) | `0` | `0.0` | `1,791` | `50.0→55.0` (`0x0`) |
| **`smoke_02`** | `13.7084` | `19.2968` | `2.7003` | **`35.7056`** | `7.6343` | `20,722.85` (`580.38`) | `0` | `0.0` | `1,796` | `51.0→56.0` (`0x0`) |
| **`smoke_03`** | `13.5956` | `18.4060` | `2.6417` | **`34.6433`** | `7.5690` | `20,403.49` (`588.96`) | `0` | `0.0` | `1,807` | `51.0→56.0` (`0x0`) |

- **Smoke Summary (`smoke_01..03`):**
  - **E2E Median / Mean / Std:** **`35.3867 s`** / `35.2452 s` / `0.5451 s` (`prefill_median = 13.6823 s`, `ar_median = 19.0818 s`, `dac_plus_tail_median = 2.6417 s`).
  - **Parity Across All 5 Runs:** `319/319` tokens, `29` frames, natural EOS `248046`, WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `2,371` AR hits, `resident_after_close = 0`.
  - **Memory & GPU Safety:** `max_pswpout = 0`, `max_proc_vmswap_mib = 0.0`, `peak_vram_alloc_mib = 3,493.24 MiB`, `peak_vram_reserved_mib = 3,532.0 MiB`, `min_guard_headroom_mib = 256.8 MiB`, `throttle = 0x0000000000000000` during active compute on all runs.
- **Contextual Note on Cross-Session Latency:** Phase 4 is a single-engine production smoke verification (`34.6433–35.7056 s`) under unpinned OS page-cache conditions (`~20.4–20.8 GiB` NVMe reads per run at `~585 MB/s`, `ar_expert_io_wait_s ~7.6 s`) with zero swap-out (`pswpout = 0`). The authoritative same-session paired speedup of `Comb17` over `S4_A` was previously established in Experiment 22.5 (`ref_hello29` `+0.7514 s` `6/6`, `short_prompt` `+1.4842 s` `5/6`, `long90` `+1.9306 s` `5/6`) and Experiment 22.7 (`6/6` wins, `+0.9210 s` / `+2.74%` median; `5/5` symmetric clean pairs `+0.8216 s` / `+2.44%`).

---

## Phase 5 & Phase 6 — Rollback Readiness, Integrity & Final State

- **Rollback Gate:** **NOT EXECUTED** (all correctness, fault-injection, host-isolation, swap, VRAM, and smoke gates passed).
- **Verified Immutable Rollback Backup:** [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py) (`48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`, `chmod 444`).
- **Active Production State:** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`PromotedDrama3Engine` running `Comb17`, `cache_cap = 160`, SHA-256 `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`).
- **Manifest Verification:** [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/SHA256SUMS) generated and verified cleanly.

**VERDICT: `COMB17 PROMOTED — ALL GATES PASSED`**
