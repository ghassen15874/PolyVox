# Final Performance Comparison — Original Baseline Config B vs Best Accepted Configuration

**Goal:** Quantify the true end-to-end speedup, memory/bandwidth transformation, and correctness from the original DRAMA 3 baseline starting point (**Config B**, untouched `src/inference.py` + `src/dac_codec.py`) to the complete currently accepted stack (**Exp 4B + Exp 6 Candidate C + Exp 9 + Exp 11 Candidate A runtime**), using `3` isolated E2E repetitions on the identical `"Hello world!"` prompt.

**Isolation & Integrity:** Production files (`src/inference.py`, `src/dac_codec.py`), baseline snapshots ([SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS)), original logs, and accepted Exp 4B/6/9 engines remained 100% untouched. Raw benchmark JSON is saved in [final_compare_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/final_compare_results.json), produced by [final_compare_e2e.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/final_compare_e2e.py).

---

## 1. Original Baseline Recovered (`Config B`, Untouched `src/inference.py`)

Recovered directly from [inference_benchmark_nocache.json](file:///home/kali/Desktop/Drama3-AirLLM/logs/inference_benchmark_nocache.json), [real_inference_nocache.log](file:///home/kali/Desktop/Drama3-AirLLM/logs/real_inference_nocache.log), and `Drama3Engine.generate()` ([inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L770-L872)):

- **Configuration:** `Drama3Engine(ram_cache_mb=0)` (OS page-cache mmap streaming of all weights to GPU on every frame via `.to("cuda:0")`; GPU dense residency capped to ephemeral per-op tensors; AudioDecoder executed on GPU via streamed dense weights; Modded-DAC loaded via `load_drama3_codec()` without `meta` init or encoder pruning; unseeded stochastic sampling).
- **Prompt & Stopping Condition:** `"Hello world!"` (`prompt_rows = 24`), natural stopping at `eos_token_id = 248046` on frame `29`.
- **Timer Boundaries (`src/inference.py`):** `total_time_s` (`144.3070 s`) starts at `generate()` entry *after* `Drama3Engine.__init__()` and includes `build_prompt_rows`, `Drama3State`, `prefill_time_s` (`23.1384 s`, Backbone + Tower prefill), prefill-exit Frame 0, `29`-step AR decode loop (`mean_frame_time_s = 3.9138 s`), AR cleanup + `.frames.pt` save, `vocoder_time_s` (`5.4599 s` for `load_drama3_codec()` + `codec.from_indices()`), and `sf.write()`.
- **Output Artifacts & Memory:** [drama3_short_nocache.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/inference_tests/drama3_short_nocache.wav) (`44,100 Hz`, `59,392` samples = `1.346757 s`, `RMS = 0.146650`, `peak = 0.774475`, `0` NaN/Inf, SHA256 `8968d286a4614df2e12330cc66ad6188f271b4130fd583c33dc78a86570c42a8`); `peak_ar_vram_mib = 325.32 MiB`, `peak_total_vram_mib = 1,766.30 MiB`, `peak_proc_rss_mib = 12,737.37 MiB`, `peak_swap_used_mib = 4,426.45 MiB`, `total_ssd_bytes_read_gib = 180.97 GiB`.

---

## 2. Best Accepted Configuration Evaluated (`3` Isolated Subprocesses)

Executed strictly without modifying any accepted implementation:
- **Exp 4B (`vram_expert_cache_engine.py`):** Adaptive LFU VRAM expert cache (`cap=160`, `480.12 MiB` contiguous pool) + all `40` dense Backbone layers GPU-resident (`2,729.87 MiB`), `os.preadv` (`io_workers=2`, `pinned_pool_size=24`).
- **Exp 6 Candidate C (`exp6_sync_free_engines.py`):** Per-pinned-slot CUDA events (`copy_stream` overlap) + CPU `pos_int` sync elimination across `30` DeltaNet layers.
- **CPU AudioDecoder:** Native `torch.bfloat16` (`192` tensors = `2,332.27 MiB` in CPU RAM; `13` sequential transformer layers + `9` heads).
- **Exp 9 (`experiment9_dac_loader.py`):** `load_drama3_codec_exp9` (`meta`-device skeleton + pruned unused `551 MiB` encoder).
- **Exp 11 Candidate A Runtime:** `torch.set_num_threads(4)`, `torch.set_num_interop_threads(1)`, `os.sched_setaffinity(0, {0,1,2,3})`, default `libgomp`.
- **Input & Deterministic Controls:** Prompt `"Hello world!"` (`prompt_rows = 24`), `temperature = 0.85, top_k = 0, top_p = 0.9, seed = 42, max_new_frames = 200`.

### 2.1 Individual E2E Repetitions (All Timing Boundaries Explicitly Separated)

| Metric | Run 1 | Run 2 | Run 3 | Mean ± Std | Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `engine_init_s` *(external to `generate()`)* | `1.3271` | `1.1980` | `1.1587` | `1.2279 ± 0.0881` | `1.1980` |
| `prefill_time_s` *(Backbone + Tower)* | `18.2199` | `16.7137` | `16.5273` | `17.1536 ± 0.9281` | `16.7137` |
| `frame0_decode_s` *(pre-loop step 0)* | `0.3191` | `0.2720` | `0.2958` | `0.2956 ± 0.0236` | `0.2958` |
| `ar_decode_loop_s` *(`29` decode steps)* | `23.9699` | `23.8814` | `23.0030` | `23.6181 ± 0.5345` | `23.8814` |
| `audio_decoder_loop_s` *(CPU AD inside loop)* | `2.9206` | `2.8615` | `2.8016` | `2.8612 ± 0.0595` | `2.8615` |
| `audio_decoder_total_incl_frame0_s` | `3.2396` | `3.1334` | `3.0973` | `3.1568 ± 0.0739` | `3.1334` |
| `dac_load_s` *(Exp 9 `load_drama3_codec_exp9`)* | `1.0996` | `1.0813` | `1.2276` | `1.1362 ± 0.0797` | `1.0996` |
| `dac_vocode_s` *(`codec.from_indices`)* | `0.1822` | `0.1865` | `0.1846` | `0.1844 ± 0.0022` | `0.1846` |
| `dac_total_s` *(`dac_load` + `dac_vocode`)* | `1.2817` | `1.2679` | `1.4122` | `1.3206 ± 0.0796` | `1.2817` |
| `wav_write_s` *(`sf.write`)* | `0.0070` | `0.0068` | `0.0018` | `0.0052 ± 0.0030` | `0.0068` |
| **`total_generate_e2e_s`** *(exact `src/inference.py` timer)* | **`44.0670`** | **`42.4176`** | **`41.4599`** | **`42.6481 ± 1.3187`** | **`42.4176`** |
| `total_with_init_s` *(`engine_init` + `generate()`)* | `45.3940` | `43.6156` | `42.6185` | `43.8761 ± 1.4059` | `43.6156` |
| `generated_frames` / Natural EOS (`248046`) | `29` (`True`) | `29` (`True`) | `29` (`True`) | `29` (`3/3` True) | `29` |
| `audio_seconds` / Sample Rate | `1.3468 s` / `44.1 kHz` | `1.3468 s` / `44.1 kHz` | `1.3468 s` / `44.1 kHz` | `1.3468 s` / `44.1 kHz` | `1.3468 s` |
| **`mean_decode_ms`** *(per AR loop frame)* | `825.35 ms` | `822.46 ms` | `792.18 ms` | **`813.33 ± 18.37 ms`** | **`822.46 ms`** |
| `mean_ad_ms` *(AudioDecoder per loop frame)* | `100.71 ms` | `98.67 ms` | `96.61 ms` | `98.66 ± 2.05 ms` | `98.67 ms` |
| Expert Cache Hit Rate / H2D (`MiB/f`) | `18.77%` / `779.99` | `18.77%` / `779.99` | `18.77%` / `779.99` | `18.77%` / `779.99` | `18.77%` |
| Peak AR VRAM Alloc / Reserved (`MiB`) | `3,475.2` / `3,512.0` | `3,475.2` / `3,512.0` | `3,475.2` / `3,512.0` | `3,475.2` / `3,512.0` | `3,475.2` / `3,512.0` |
| Peak Process RSS (`MiB`) | `4,041.7` | `4,039.8` | `4,040.0` | `4,040.5 ± 1.0` | `4,040.0` |

---

## 3. Direct Baseline (`Config B`) vs Best Accepted Configuration Comparison

| Metric | Original Baseline (`Config B`, Unmodified) | Current Best Accepted (**Mean**, 3 Runs) | Current Best Accepted (**Median**, 3 Runs) | Speedup (Mean / Median) | % Reduction (Mean / Median) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Input Text / Prompt Rows** | `"Hello world!"` (`24`) | `"Hello world!"` (`24`) | `"Hello world!"` (`24`) | Matched | — |
| **Generated Frames / EOS** | `29` (`eos=248046`) | `29` (`eos=248046`) | `29` (`eos=248046`) | Matched | — |
| **Audio Duration / Sample Rate** | `1.3468 s` / `44,100 Hz` | `1.3468 s` / `44,100 Hz` | `1.3468 s` / `44,100 Hz` | Matched | — |
| **Prefill Time (s)** | `23.1384` | `17.1536` | `16.7137` | `1.35×` / `1.38×` | `-25.86%` / `-27.77%` |
| **Mean Decode Latency / Frame (ms)** | **`3,913.77`** | **`813.33`** | **`822.46`** | **`4.81×`** / **`4.76×`** | **`-79.22%`** / **`-78.99%`** |
| **AudioDecoder Time (s / ms per frame)** | *GPU-streamed* (`n/a` sep.) | `2.8612 s` (`98.66 ms/f`) | `2.8615 s` (`98.67 ms/f`) | — | Moved to CPU (`0` H2D) |
| **DAC Total Time (Load + Vocode, s)** | **`5.4599`** | **`1.3206`** *(`1.136` + `0.184`)* | **`1.2817`** *(`1.100` + `0.185`)* | **`4.13×`** / **`4.26×`** | **`-75.81%`** / **`-76.52%`** |
| **Total E2E Time (`generate()` eq., s)** | **`144.3070`** | **`42.6481`** *(`-101.66 s`)* | **`42.4176`** *(`-101.89 s`)* | **`3.38×`** / **`3.40×`** | **`-70.45%`** / **`-70.61%`** |
| **Total Time incl. `engine_init_s` (s)** | `144.3070` *(excl init)* | `43.8761` *(`+1.228 s` init)* | `43.6156` *(`+1.198 s` init)* | `3.29×` / `3.31×` | `-69.60%` / `-69.78%` |
| **Peak Process RSS (MiB)** | `12,737.37` | **`4,040.48`** *(`-8.49 GiB`)* | **`4,039.99`** | `3.15×` less | **`-68.28%`** |
| **Peak Swap Used (MiB)** | `4,426.45` | **`2,681.80`** *(`0` new swap)* | **`2,681.71`** | `-1,744.7 MiB` | `-39.41%` |
| **Peak AR VRAM Alloc / Res (MiB)** | `325.32` / `402.0` | `3,475.24` / `3,512.0` | `3,475.24` / `3,512.0` | Intended VRAM cache | Fits `< 3.70 GiB` guard |

---

## 4. Correctness & Parity Validation

| Validation Check | Result Across All 3 Current Runs | Comparison Classification |
| --- | --- | --- |
| Prompt Rows / Natural EOS (`248046`) | `24` rows / `True` on `3 / 3` runs (`frame = 29`) | Exact structural match vs Original Config B |
| Audio Duration / Sample Rate / NaN-Inf | `1.346757 s` / `44,100 Hz` / `has_nan = False, has_inf = False` (`3/3`) | Valid audio on `3 / 3` runs |
| RVQ Codebook Range (`0..4095`) | `min = 0, max = 4048` on `3 / 3` runs | `100%` valid codebook indices |
| **AR Token Parity vs Seeded Ref (`step4b_160_hello`)** | **`319 / 319` (`100.0%`) exact** on all `3 / 3` runs | **Bit-exact** discrete token sequence |
| **WAV SHA256 vs Seeded Ref (`step4b_160_hello.wav`)** | **Byte-identical** (`4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `3/3`) | **Bit-exact** PCM16 WAV file (`RMS=0.1789`) |
| Token & WAV Parity vs Original Unseeded Config B (`drama3_short_nocache`) | Distinct stochastic sample (`2/319` coincidental col/cell matches; WAV SHA256 `4b53910a...` vs `8968d286...`) | Valid, non-identical trajectory due to unseeded RNG in original `src/inference.py` (`step4b` fixed `seed=42`) |

---

## 5. Measurement Limitations & Non-Comparable Conditions

1. **Unseeded vs Seeded Stochastic Sampling (`temp=0.85, top_p=0.9`):** `src/inference.py` did not call `torch.manual_seed(42)` during the original Config B run (`drama3_short_nocache.wav`), so exact waveform/token bitwise equality holds against the `seed=42` baseline reference ([step4b_160_hello.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4b_160_hello.wav)), whereas original Config B generated a different valid 29-frame speech sample of the exact same duration (`1.346757 s`).
2. **Engine Initialization Overhead (`engine_init_s = 1.23 s`):** Original `Drama3Engine.generate()` timed strictly after `__init__()` (when `__init__` was tiny); `CandidateCEngine.__init__()` preloads `160.0 MiB` `codebook_embeddings_gpu`, `16.0 MiB` `lm_head_cand`, and `480.1 MiB` LFU pool (`682.0 MiB` reserved) in `~1.20 s` median. Both `generate()`-equivalent (`42.42 s` med, `3.40×`) and init-inclusive (`43.62 s` med, `3.31×`) comparisons are reported above.
3. **Host OS Page-Cache & System State:** Current runs executed cleanly with warm host memory (`min_ram_available = 8.22–8.26 GiB`, `4.04 GiB` RSS vs `12.74 GiB` RSS / `4.43 GiB` swap in original Config B), contributing zero swap stalls; cold-cache NVMe variance during E2E backbone misses still accounts for run-to-run decode spread (`792–825 ms/f`).

*Final performance comparison complete. Stopped cleanly and awaiting review before starting any next research direction.*
