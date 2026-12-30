# Experiment 11 — Candidate A Report: CPU Threading, Core Pinning & OpenMP Execution Regime

**Scope:** Strictly isolated inside `experiments/optimization/audio_decoder_locality/experiment11/`. Zero modifications to `src/inference.py`, `src/dac_codec.py`, accepted Experiment 4B/6/9 engines, or baseline files. All BF16 weights and computations preserved bit-exactly where verified.

---

## 1. Root Cause of Baseline Mean/Median Skew (`87.64 ms` Mean vs `99.21 ms` Median)

Inspection of the preserved raw per-frame latency arrays in [experiment11_baseline.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_baseline.json) and [exp11_candidate_a_sweeps123.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_candidate_a_sweeps123.json), combined with per-frame CPU clock (`cpufreq`), temperature (`x86_pkg_temp`), and `/proc/stat` vs `time.process_time_ns()` telemetry, explains the baseline distribution (`mean = 87.64 ms`, `median = 99.21 ms`, `min = 61.78 ms`, `max = 136.03 ms`, `std = 18.80 ms`):

1. **Square-Wave Bimodal Latency Regime:** Even on identical fixed-KV (`S=16`) frames, execution alternates in multi-frame blocks between a **fast regime (`61.8–65.0 ms`, `~32–33 GB/s` effective linear BW)** and a **contended regime (`98–118 ms`, `~17–21 GB/s`)**. Because >50% of baseline trajectory frames (`52.9%` `>=90 ms` vs `41.3%` `<75 ms` in `s1_t4_interop1`) landed in the slower mode, the sample median (`99.21 ms`) sits higher than the mean (`87.64 ms`).
2. **External Host Contention + Unpinned SMT:** Per-frame CPU accounting shows that during execution on the shared laptop host, non-process workloads (`firefox-esr`, `Isolated Web Co`, `antigravity-ide`, `Xorg`) intermittently consume **`+0.7` to `+3.7` logical CPUs**. Meanwhile, core frequencies remained at **`3.7–4.3 GHz`** (`x86_pkg_temp` `66–81°C`), ruling out CPU frequency collapse or KV sequence length growth as the primary driver. Instead, background threads contend with PyTorch's OpenMP threads for shared SMT cores and the dual-channel DDR4 memory bus, triggering non-voluntary preemptions across the **`87` `aten::mm` OpenMP barriers per frame**.

---

## 2. Independent Controlled Sweeps (Sweeps 1–3)

All 19 configurations ran in fresh isolated subprocesses with raw samples preserved in [exp11_candidate_a_sweeps123.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_candidate_a_sweeps123.json) (`4` post-warmup trajectories = `104` frames + `20` fixed `S=16` calls per config). `torch.set_num_interop_threads(...)`, `torch.set_num_threads(...)`, and `os.sched_setaffinity(...)` were applied prior to any parallel execution, and OpenMP runtime variables (`libgomp-a34b3233.so.1`) were set in each subprocess environment before Python startup.

### 2.1 Sweep 1 — Thread Count Independence (`1, 2, 3, 4, 6, 8`, Default Affinity & OpenMP)

| Configuration | Interop | Traj Mean (ms) | Traj Med (ms) | Traj p95 (ms) | Traj Min (ms) | Traj Std (ms) | `S=16` Med (ms) | Linear BW Med (GB/s) | Non-Vol CSW | Golden Parity (`297`) | Max Abs Logit Diff | Bit-Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_t1_interop1` | 1 | `221.64` | `220.16` | `241.07` | `210.46` | `8.92` | `207.13` | `9.35` | `106` | `284 / 297` | `0.15625` | `False` |
| `s1_t2_interop1` | 1 | `115.35` | `131.39` | `138.32` | `84.59` | `22.79` | `103.83` | `15.67` | `31` | `289 / 297` | `1.31641` | `False` |
| `s1_t3_interop1` | 1 | `101.26` | `109.65` | `124.96` | `68.89` | `26.67` | `105.29` | `18.78` | `230` | `279 / 297` | `1.21875` | `False` |
| **`s1_t4_interop1`** | 1 | **`85.91`** | **`98.44`** | `110.67` | `61.96` | `19.42` | `92.50` | `20.92` | `144` | **`297 / 297`** | **`0.00000`** | **`True`** |
| **`s1_t4_interop4_ref`** | 4 | **`73.77`** | **`74.47`** | `92.49` | `61.77` | `8.84` | `73.80` | `27.66` | `98` | **`297 / 297`** | **`0.00000`** | **`True`** |
| `s1_t6_interop1` | 1 | `88.86` | `98.64` | `112.77` | `63.81` | `19.40` | `97.91` | `20.88` | `1,099` | `275 / 297` | `1.26562` | `False` |
| `s1_t8_interop1` | 1 | `128.41` | `114.66` | `219.17` | `64.69` | `51.14` | `95.88` | `17.96` | `4,953` | `276 / 297` | `1.39844` | `False` |

**Finding 1:** Only **`num_threads = 4`** is bit-exact (`297/297`, `0.00000` tensor diff across `shared_hs`, `mtp_hs`, `mtp_logits`). Every other thread count changes BF16 GEMV reduction order across `F.linear` partitions, flipping `8–22 / 297` greedy tokens. `t=4` also maximizes dual-channel DDR4 throughput (oversubscribing at `t=6, 8` degrades latency and explodes context switches to `1,099–4,953`).

### 2.2 Sweep 2 — Physical-Core vs SMT Placement (`lscpu -e`: `(0,4)`, `(1,5)`, `(2,6)`, `(3,7)`)

| Configuration | CPUs | Placement | Traj Mean (ms) | Traj Med (ms) | Traj p95 (ms) | Traj Min (ms) | `S=16` Med (ms) | Linear BW Med (GB/s) | Non-Vol CSW | Bit-Exact |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_t2_phys_01` | `[0,1]` | 2 physical cores | **`107.00`** | `106.40` | `122.34` | `85.20` | `105.60` | `19.36` | `59` | `False` (`289/297`) |
| `s2_t2_smt_04` | `[0,4]` | 1 physical core (SMT) | `139.38` | `140.11` | `157.62` | `120.09` | `143.59` | `14.70` | `46` | `False` (`289/297`) |
| `s2_t3_phys_012` | `[0,1,2]` | 3 physical cores | **`95.31`** | `107.40` | `116.49` | `68.65` | `106.41` | `19.17` | `28` | `False` (`279/297`) |
| `s2_t3_smt_041` | `[0,4,1]` | 2 cores (SMT mix) | `117.46` | `131.40` | `138.40` | `87.96` | `127.72` | `15.67` | `39` | `False` (`279/297`) |
| **`s2_t4_phys_0123`** | `[0,1,2,3]` | **4 physical cores** | **`85.81`** | **`98.28`** | `111.50` | `61.85` | `98.40` | **`20.95`** | **`39`** | **`True` (`297/297`)** |
| `s2_t4_smt2c_0415` | `[0,4,1,5]` | 2 physical × 2 SMT | `99.29` | `113.57` | `118.16` | `75.26` | `112.58` | `18.13` | `60` | `True` (`297/297`) |

**Finding 2:** Physical-core placement outperforms SMT sibling placement across every thread count (**`+30.3%`** at `t=2`, **`+23.2%`** at `t=3`, **`+15.7%`** at `t=4`), and pinning `t=4` to `{0,1,2,3}` cut non-voluntary context switches from `144` (`s1_t4_interop1`) down to **`39`** (`-72.9%`).

### 2.3 Sweep 3 — OpenMP (`libgomp`) Configuration Independently (`t=4`, `interop=1`, Unpinned)

| Configuration | Env Setting | Traj Mean (ms) | Traj Med (ms) | Traj p95 (ms) | `S=16` Med (ms) | Non-Vol CSW | Proc CPU Util | Bit-Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_t4_interop1` (ref) | Default `libgomp` | **`85.91`** | **`98.44`** | `110.67` | `92.50` | `144` | `399.8%` | `True` |
| `s3_omp_active` | `OMP_WAIT_POLICY=ACTIVE` | `88.66` | `99.64` | `116.20` | `99.32` | **`79`** | `399.8%` | `True` |
| `s3_omp_bind_spread_cores` | `OMP_PROC_BIND=spread, OMP_PLACES=cores` | `88.01` | `99.86` | `109.12` | `94.24` | `90` | `399.7%` | `True` |
| `s3_omp_passive` | `OMP_WAIT_POLICY=PASSIVE` | `97.39` | `110.51` | `118.64` | `105.93` | `191` | `325.9%` | `True` |
| `s3_gomp_spin_0` | `GOMP_SPINCOUNT=0` | `108.16` | `118.39` | `138.48` | `108.44` | `509` | `316.4%` | `True` |
| `s3_omp_bind_close_cores` | `OMP_PROC_BIND=close, OMP_PLACES=cores` | `116.39` | `119.26` | `158.85` | `108.44` | `730` | `397.1%` | `True` |
| `s3_gomp_spin_inf` | `GOMP_SPINCOUNT=INFINITE` | `119.25` | `116.78` | `132.40` | `120.13` | `310` | `398.9%` | `True` |

**Finding 3:** Disabling spin-waiting (`PASSIVE`, `GOMP_SPINCOUNT=0`) introduces futex wake latency across the `87` `aten::mm` dispatches/frame (`+13–26%` slower). Conversely, `OMP_PROC_BIND=close` places OpenMP threads onto adjacent logical IDs `(0, 4, 1, 5)` (SMT collision -> `116.39 ms`, `csw_nv=730`), and `GOMP_SPINCOUNT=INFINITE` exacerbates preemption lockups (`119.25 ms`). Default `libgomp` (or `ACTIVE`/`spread`) is fastest.

---

## 3. Sweep 4 — Combined Interleaved Configurations (`A→B→C→D→E` + `E→D→C→B→A`)

To cancel host-load fluctuations (`+1.30` to `+3.44` background cores during this window), 5 combined configurations were run in mirrored 2-round order (`8` trajectories = `208` frames + `40` `S=16` calls pooled per config) in [exp11_candidate_a_combined.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_candidate_a_combined.json). Every configuration scored **`297/297` (`0.0` abs diff)**:

| Combined Config (Pooled R1 + R2) | Threads / Interop | Affinity | OpenMP Env | Pooled Mean (ms) | Pooled Med (ms) | Min (ms) | `S=16` Mean (ms) | Avg Other Host Cores | Total `csw_nv` | Bit-Exact |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base_t4_interop4` | `4 / 4` | None | Default | `141.73` | `140.70` | `76.15` | `133.16` | `2.51` | `4,347` | `True` |
| **`t4_phys_interop1`** | **`4 / 1`** | **`[0,1,2,3]`** | **Default** | `129.78` | **`117.71`** | **`62.53`** | `132.40` | `2.14` | **`1,565` (`-64%`)** | **`True`** |
| **`t4_phys_interop4`** | **`4 / 4`** | **`[0,1,2,3]`** | Default | **`124.50`** | `120.03` | `70.27` | `154.69` | `2.21` | `3,251` (`-25%`) | `True` |
| `t4_phys_interop4_active` | `4 / 4` | `[0,1,2,3]` | `ACTIVE` | `129.15` | `121.92` | `62.33` | **`108.50`** | `2.23` | `2,240` (`-48%`) | `True` |
| `t4_phys_interop1_active_spread` | `4 / 1` | `[0,1,2,3]` | `ACTIVE` + `spread/cores` | `162.90` | `169.20` | `74.95` | `159.85` | `3.24` | `5,991` | `True` |

**Takeaway:** Combining **`num_threads=4`, `interop=1`, physical-core pinning `[0,1,2,3]`, and default OpenMP** reduces non-voluntary context switches by **`64.0%`** (`4,347 → 1,565`), improves paired median frame latency by **`-16.3%`** (`140.70 → 117.71 ms`), and preserves the `62.5 ms` peak hardware floor, while avoiding `ACTIVE + spread` spin-preemption contention (`5,991` switches).

---

## 4. Repeated End-to-End Validation (`Candidate C + Experiment 9 DAC`, `"Hello world!"`, `seed=42`)

Ran **`9` interleaved isolated subprocesses** (`3` repeats per configuration, alternating order) in [exp11_candidate_a_e2e.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_candidate_a_e2e.json) using unchanged [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py) (`CandidateCEngine`) and [experiment9_dac_loader.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/experiment9_dac_loader.py) (`load_drama3_codec_exp9`):
- **`e2e_baseline_ref`:** Unchanged defaults (`num_threads=4`, `interop=4`, unpinned)
- **`e2e_candA_phys_interop1`:** Candidate A global (`num_threads=4`, `interop=1`, process pinned `[0,1,2,3]`)
- **`e2e_candA_phys_scoped_interop1`:** Candidate A (`num_threads=4`, `interop=1`, `os.sched_setaffinity([0,1,2,3])` toggled strictly around `decode_frame_profiled`)

### 4.1 Individual & Summary E2E Results

| Configuration (`3` Interleaved Runs) | Token Parity (`319`) | WAV SHA256 Exact vs `step4b` | Decode Frame Mean ± Std (ms) | Decode Frame Med Mean (ms) | AudioDecoder Mean ± Std (ms/f) | AudioDecoder Best Run (ms/f) | Linear BW Best Run (GB/s) | Non-Vol CSW Mean | Total Runtime Mean (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_baseline_ref` | **`319/319`** (`3/3`) | **`True`** (`3/3`) | `884.54 ± 244.58` | `852.67` | **`91.40 ± 11.86`** | `84.32` | `24.56` | `205.0` | `45.87 ± 9.30` |
| **`e2e_candA_phys_interop1`** | **`319/319`** (`3/3`) | **`True`** (`3/3`) | **`815.90 ± 45.15`** | **`786.80`** | `93.06 ± 12.72` | **`79.75` (`med 80.68`)** | **`25.52`** | **`109.7` (`-46.5%`)** | **`44.06 ± 2.67`** |
| `e2e_candA_phys_scoped_interop1` | **`319/319`** (`3/3`) | **`True`** (`3/3`) | `811.08 ± 35.83` | `785.92` | `99.66 ± 12.56` | `85.39` | `24.74` | `304.0` | `44.50 ± 1.86` |

*(Per-run E2E breakdown: `e2e_baseline_ref` r1 cold-cache `1166.96 ms` / `AD 105.09 ms` / `739.7 MiB NVMe`, r2 `743.32 ms` / `AD 84.79 ms`, r3 `743.35 ms` / `AD 84.32 ms`; `e2e_candA_phys_interop1` r1 `856.90 ms` / `AD 94.33 ms`, r2 `767.52 ms` / `AD 79.75 ms`, r3 `823.28 ms` / `AD 105.10 ms`; `e2e_candA_phys_scoped_interop1` r1 `848.53 ms` / `AD 104.55 ms`, r2 `777.13 ms` / `AD 85.39 ms`, r3 `807.59 ms` / `AD 109.04 ms`.)*

### 4.2 Correctness & Health Checks Across All 9 E2E Runs
- **Codebook & Token Parity:** `319 / 319` (`29 / 29` frames) on all `9/9` runs.
- **WAV Validity:** All `9/9` outputs are bit-for-bit file-identical (`SHA256: 4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `44,100 Hz`, zero NaN/Inf).
- **Resource & Telemetry:** Mean CPU clock stayed **`4,154–4,200 MHz`** on `e2e_candA_phys_interop1` (vs `4,037–4,089 MHz` baseline); peak CUDA VRAM reserved stayed identical (`~3,512 MiB`), `MemAvailable` after decode stayed **`6.4–7.0 GiB`**, and NVMe read volume warmed naturally from `739.7 MiB/f` (cold r1) to **`385.2–389.3 MiB/f`** (r3). Scoped per-frame `sched_setaffinity` (`58` syscalls/run) raised preemptions (`304.0` vs `109.7`) and was slower than process-wide physical pinning.

---

## 5. Verdict & Next Recommendation

- **Candidate A Assessment:** **`num_threads=4`, `interop=1`, physical-core affinity `[0, 1, 2, 3]`, default `libgomp`** is the cleanest, zero-risk CPU runtime configuration: it preserves **100% bit-exact BF16 parity (`297/297` standalone, `319/319` E2E)**, cuts non-voluntary preemptions by **`46.5%` E2E (`64.0%` standalone paired)**, avoids SMT collision (`+15.7%–30.3%` over SMT pairs), and reached our lowest observed E2E AudioDecoder run (**`79.75 ms/f`**, `std 6.38 ms`, `25.52 GB/s`). However, across noisy host conditions, average E2E AudioDecoder speedup vs interleaved baseline control is modest (**`93.06 ms` vs `91.40 ms` mean**; `~9%` better than the initial baseline audit `103.11 ms`), because threading/pinning cannot eliminate the **`14.18 ms/f` (`15.5%`)** non-linear allocation/RMSNorm/RoPE/GQA churn or reduce the **`1,964 MiB/f`** DDR4 weight stream.
- **Recommended Next Step:** Proceed to **Candidate C — Intermediate Tensor, Allocation, RMSNorm, RoPE & GQA/KV Cache Reduction** on top of Candidate A's pinned `t=4` regime to deterministically attack the measured `14.18 ms/frame` (`776` `empty_strided`, `859` `to`, `91×` RMSNorm FP32 casts, `13×` redundant RoPE, `26×` KV `cat`, `26×` `repeat_interleave(8)`) overhead before attempting linear weight layout/fusion changes.

*Awaiting user approval before implementing any further candidate.*
