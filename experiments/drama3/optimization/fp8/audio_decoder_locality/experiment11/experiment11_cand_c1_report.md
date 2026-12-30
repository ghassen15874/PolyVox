# Experiment 11 — Candidate C1 Report: Isolated RMSNorm Optimization (`C1-a` & `C1-b`)

**Scope & Isolation:** Implemented exclusively in [exp11_cand_c1.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_c1.py) inside `experiments/optimization/audio_decoder_locality/experiment11/` under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Did not combine with C2/C3/C4 and left `src/inference.py`, `src/dac_codec.py`, baseline snapshots, and accepted Experiment 4B/6/9 files untouched.

---

## 1. Variants Evaluated

Both variants cache `wf32 = (1.0 + weight.float()).contiguous()` once at initialization across the `91` AudioDecoder normalization weights (`0.533 MiB` FP32 total) and cast non-contiguous (`[23, 16, 256]` prefill) or contiguous (`[1, 2048]`, `[1, 16, 256]`, `[1, 2, 256]` decode) inputs `xf = x.float()` once per call without mutating caller views:

- **`C1-a` (`prew_fp32_inplace`):** `inv = xf.pow(2).mean(-1, keepdim=True); inv.add_(eps).rsqrt_(); xf.mul_(inv).mul_(wf32); return xf.to(x.dtype)`
- **`C1-b` (`f_rmsnorm_fp32_in`):** `return F.rms_norm(x.float(), (x.shape[-1],), wf32, eps).to(x.dtype)`
- **`ref` (Control):** Unchanged `rms_norm_zero_centered` (standalone) / unmodified `CandidateCEngine` (E2E).

---

## 2. Correctness Gates (100% Pass Across All Runs)

| Gate | `ref` | `C1-a` | `C1-b` |
| --- | --- | --- | --- |
| Standalone Greedy Parity (`3` rounds each) | `297 / 297` (`3/3`) | **`297 / 297` (`3/3`)** | **`297 / 297` (`3/3`)** |
| Max Abs Diff: `shared_hs` / `mtp_hs` / `mtp_logits` | Reference (`0.0`) | **`0.0` / `0.0` / `0.0`** | **`0.0` / `0.0` / `0.0`** |
| Non-Contiguous Prefill `[23,16,256]` (`stride [9216,256,1]`) Max Abs Diff | `0.0` (unmutated) | **`0.0`** (unmutated) | **`0.0`** (unmutated) |
| E2E Token Parity (`Candidate C + Exp9 DAC`, `seed=42`, `3` rounds each) | `319 / 319` (`3/3`) | **`319 / 319` (`3/3`)** | **`319 / 319` (`3/3`)** |
| E2E WAV SHA256 Exact (`4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`) | `True` (`3/3`) | **`True` (`3/3`)** | **`True` (`3/3`)** |

---

## 3. Standalone 3×3 Latin Square Microbenchmark (`9` Subprocesses)

Schedule: `[ref, c1a, c1b]`, `[c1a, c1b, ref]`, `[c1b, ref, c1a]` (`4` trajectories = `104` frames + `20` fixed `S=16` calls + `2` instrumented trajectories + `5`-frame `torch.profiler` per subprocess; `312` trajectory frames & `60` `S=16` frames pooled per variant). Raw data stored in [exp11_cand_c1_micro.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_c1_micro.json).

### 3.1 Per-Run Standalone Results

| Run | Variant | Traj Mean (ms) | Traj Med (ms) | Traj p95 (ms) | Traj Std (ms) | `S=16` Med (ms) | RMSNorm (ms/f) | Temp Alloc (MiB/f) | RSS (MiB) | Host Other Cores |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-1 | `ref` | `91.34` | `100.55` | `112.91` | `22.29` | `95.86` | `6.32` | `11.72` | `3,041.6` | `0.97` |
| R1-2 | `c1a` | `87.55` | `99.06` | `108.80` | `19.00` | `98.45` | `4.72` | `8.45` | `2,986.3` | `0.79` |
| R1-3 | `c1b` | `89.28` | `100.00` | `118.07` | `21.03` | `99.24` | `5.15` | `9.92` | `2,999.4` | `0.92` |
| R2-1 | `c1a` | `88.02` | `99.89` | `109.19` | `18.83` | `98.23` | `4.78` | `8.45` | `2,986.8` | `0.79` |
| R2-2 | `c1b` | `87.38` | `99.72` | `108.37` | `19.10` | `98.68` | `5.06` | `9.92` | `2,999.8` | `0.75` |
| R2-3 | `ref` | `88.12` | `99.94` | `112.45` | `19.75` | `99.73` | `6.19` | `11.72` | `3,040.6` | `0.78` |
| R3-1 | `c1b` | `85.78` | `99.07` | `109.10` | `19.58` | `98.64` | `5.10` | `9.92` | `2,999.9` | `0.74` |
| R3-2 | `ref` | `87.77` | `98.54` | `109.14` | `18.49` | `97.68` | `5.61` | `11.72` | `3,040.6` | `0.78` |
| R3-3 | `c1a` | `84.43` | `97.73` | `106.58` | `18.61` | `86.68` | `4.93` | `8.45` | `2,986.9` | `0.73` |

### 3.2 Pooled Standalone Summary (`312` Trajectory Frames / Variant)

| Metric | `ref` | `C1-a` (`prew_fp32_inplace`) | `C1-b` (`f_rmsnorm_fp32_in`) | `C1-a` vs `ref` |
| --- | ---: | ---: | ---: | ---: |
| Pooled Traj Mean ± Std (ms) | `89.08 ± 20.24` | **`86.67 ± 18.82`** | `87.48 ± 19.91` | `-2.41 ms` (`-2.7%`) |
| Pooled Traj Median / p95 (ms) | `99.43` / `111.39` | **`98.87` / `108.49`** | `99.50` / `110.28` | `-0.56 ms` / `-2.90 ms` |
| Pooled `S=16` Mean / Med (ms) | `86.67` / `98.26` | **`86.29` / `98.12`** | `87.10` / `98.79` | `-0.37 ms` / `-0.14 ms` |
| Instrumented RMSNorm Time (ms/f) | `6.04` (med `6.40`) | **`4.81` (med `5.31`)** | `5.10` (med `5.83`) | **`-1.23 ms` (`-20.3%`)** |
| Temp CPU Alloc (`torch.profiler`, MiB/f) | `11.72` | **`8.45`** | `9.92` | **`-3.27 MiB/f` (`-27.9%`)** |
| ATen Calls / Frame | `9,095.2` | **`7,086.9`** | `7,183.1` | **`-2,008.3` (`-22.1%`)** |
| Mean RSS (MiB) | `3,040.9` | **`2,986.7`** | `2,999.7` | `-54.2 MiB` |
| Mean Host CPU Busy (%) | `60.48%` | `59.60%` | `59.98%` | Matched (`~0.8c` other) |

---

## 4. End-to-End 3×3 Latin Square Validation (`Candidate C + Exp9 DAC`, `9` Subprocesses)

Raw telemetry preserved in [exp11_cand_c1_e2e.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_c1_e2e.json).

### 4.1 Per-Run E2E Breakdown (`29` Frames / Run, `seed=42`)

| Run | Variant | Prefill (s) | Frame Mean / Med (ms) | AudioDecoder Mean / Med / p95 (ms/f) | AD RMSNorm (ms/f) | Host Busy (%) | NVMe (MiB/f) | End RSS (MiB) | Total Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-1 | `ref` | `18.00` | `781.64` / `765.53` | `99.00` / `95.00` / `147.89` | — | `26.8%` | `381.9` | `4,037.6` | `43.83` |
| R1-2 | `c1a` | `16.57` | `691.95` / `662.88` | `77.34` / `72.42` / `96.19` | `3.71` | `19.5%` | `343.0` | `4,037.3` | `40.23` |
| R1-3 | `c1b` | `16.03` | `723.38` / `700.56` | `81.37` / `73.74` / `117.52` | `4.19` | `21.6%` | `359.9` | `4,037.2` | `40.34` |
| R2-1 | `c1a` | `16.85` | `706.65` / `675.54` | `82.47` / `79.25` / `106.95` | `4.19` | `22.6%` | `337.8` | `4,036.9` | `40.91` |
| R2-2 | `c1b` | `15.66` | `703.38` / `676.90` | `73.52` / `71.67` / `83.55` | `3.62` | `16.2%` | `362.9` | `4,037.6` | `39.21` |
| R2-3 | `ref` | `15.83` | `709.25` / `655.31` | `76.83` / `71.04` / `83.92` | — | `16.6%` | `342.2` | `4,026.5` | `39.02` |
| R3-1 | `c1b` | `17.40` | `958.48` / `823.03` | `127.80` / `126.51` / `182.48` | `7.61` | `44.7%` | `325.7` | `4,036.0` | `48.93` |
| R3-2 | `ref` | `17.06` | `767.79` / `750.29` | `107.74` / `110.92` / `161.31` | — | `31.6%` | `314.1` | `4,035.0` | `43.39` |
| R3-3 | `c1a` | `17.14` | `761.95` / `741.06` | `112.03` / `119.89` / `143.47` | `6.39` | `37.6%` | `297.3` | `4,037.3` | `42.48` |

### 4.2 Pooled E2E Summary (`87` Frames Across `3` Runs / Variant)

| Metric | `ref` | `C1-a` (`prew_fp32_inplace`) | `C1-b` (`f_rmsnorm_fp32_in`) |
| --- | ---: | ---: | ---: |
| Per-Run Decode Frame Mean ± Std (ms) | `752.89 ± 38.43` | `720.18 ± 36.91` | `795.08 ± 141.86` |
| **Per-Run AudioDecoder Mean ± Std (ms/f)** | **`94.53 ± 15.93`** | **`90.61 ± 18.73`** | `94.23 ± 29.33` |
| **Pooled 87-Frame AD Median (ms/f)** | **`79.21`** (`min 67.82`, `p95 150.62`, `std 29.51`) | **`79.30`** (`min 66.63`, `p95 135.49`, `std 24.87`) | **`79.14`** (`min 66.68`, `p95 165.05`, `std 32.96`) |
| Total E2E Runtime Mean ± Std (s) | `42.08 ± 2.66` | `41.21 ± 1.15` | `42.83 ± 5.32` |
| Mean Host CPU Busy (%) | `24.98%` | `26.57%` | `27.48%` |
| Mean End RSS (MiB) | `4,033.0` | `4,037.2` | `4,036.9` |

---

## 5. Verdict on C1 (Decision Rule Applied Strictly)

**Decision: REJECT C1 for standalone E2E promotion.**

1. **Isolated vs E2E Evidence:** Although `C1-a` (`prew_fp32_inplace`) is **100% bit-exact (`0.0` diff, `297/297`, `319/319`)** and saves **`1.23 ms/frame` (`-20.3%`)** of RMSNorm time plus **`-3.27 MiB/frame` (`-27.9%`)** temporary CPU allocations inside `AudioDecoder`, its actual ceiling reduction (~`1.2 ms/frame`) represents only **`~1.5%`** of AudioDecoder time (`~0.16%` of total `~750 ms` decode latency).
2. **No Repeatable E2E Gain Above Noise:** In the complete `3×3` Latin-square E2E benchmark:
   - Pooled 87-frame AudioDecoder medians are essentially identical across all three variants: **`79.21 ms` (`ref`) vs `79.30 ms` (`c1a`) vs `79.14 ms` (`c1b`)**.
   - Per-run AudioDecoder means (`90.61 ± 18.73 ms` for `C1-a` vs `94.53 ± 15.93 ms` for `ref`) overlap well inside run-to-run host contention noise (`±16–19 ms` std; `r2` `ref` at `16.6%` host busy reached `76.83 ms`, beating `r2` `c1a` `82.47 ms` at `22.6%` host busy).
   - `C1-b` suffered even worse `p95`/outlier sensitivity (`4.26 s` frame spike at `44.7%` host busy, mean `795.08 ms`).
3. **Rule Compliance:** Under the rule *"Accept a variant only if it preserves exact correctness and demonstrates a repeatable improvement in the complete execution path. If neither variant provides a meaningful E2E improvement, reject C1 rather than forcing an optimization,"* **C1 is rejected** as an independent accepted change and should NOT be forced.

*Stopped after C1 as instructed. Ready for approval before investigating C2 (RoPE reuse).*
