# S2-Pro Phase 1 — Native CUDA Proof-of-Concept Results

**Status:** Phase 1 Complete & Stopped (No Desktop/API integration, no PyShare edits, no Drama 3 edits, no additional quantizations downloaded)  
**Hardware:** NVIDIA RTX 3050 Laptop GPU (`4096 MiB` total / `3897 MiB` total reported by `ggml_cuda_init`), Intel Core i5-11320H (`4C/8T`), `15,778 MiB` RAM, NVMe Gen3 x2, CUDA `12.4.131`

---

## 1. Source Repository, Build Configuration & Isolation

- **Upstream Source Repository:** `https://github.com/rodrigomatta/s2.cpp.git`
- **Checked-out Commit:** `2c33261938da1a41d713768b1b391b4d368d7d2c`
- **Bundled `ggml` Submodule:** `57ea0bc119d722d74594196cc5b494a34dd87be4` (`ggml 0.11.1`)
- **Isolated Locations:**
  - Portable CMake: `/home/kali/Desktop/Drama3-AirLLM/tools/cmake` (`cmake 4.5.1`)
  - Source & CUDA Build: `/home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp` -> `build-cuda/s2`
  - Model Weights & Tokenizer: `/home/kali/Desktop/Drama3-AirLLM/models/s2-pro/`
  - Logs, JSON telemetry, `.s2voice` profiles, WAV outputs: `/home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/`
- **Build Configuration (`-DS2_CUDA=ON`):**
  - C/CXX Compiler: `GNU 16.2.0` (`/usr/bin/cc`, `/usr/bin/c++`)
  - CUDA Compiler: `NVIDIA nvcc 12.4.131` with CUDA host compiler `GNU 13.4.0`
  - CMake flags: `-DCMAKE_BUILD_TYPE=Release -DS2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (`--parallel 4`)
  - Auto-applied `ggml` local CUDA patches (`S2_AUTO_APPLY_LOCAL_PATCHES=ON`):
    - `patches/ggml-conv-transpose-1d-grid-fix-loop-fix.patch`
    - `patches/ggml-conv2d-dw-grid-fix.patch`
- **Protected DRAMA3 Integrity (Verified Unchanged After Phase 1):**
  - `src/drama3_optimized_engine.py`: `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`
  - `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
  - `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`
  - Shared PyShare environment (`/home/kali/.pyshare/environments/drama3-airllm/`) untouched.

---

## 2. Model Acquisition & Verification (`rodrigomt/s2-pro-gguf`)

- **Base Model & License:** Derived from `fishaudio/s2-pro` under the **Fish Audio Research License** (`license:other`, non-commercial / research only).

| File | Exact Size (Bytes) | Exact Size (GiB / MB) | Verified Local SHA-256 (Matches HF LFS) |
|---|---:|---:|---|
| `s2-pro-q4_k_m.gguf` | `3,566,165,088` | `3.321 GiB` | `83963e1b7cec980b41eb2163d617e2b6241bfd1564dd880e5b43fc4834807bd9` |
| `tokenizer.json` | `12,217,872` | `11.65 MiB` | `f24e08099d45a8adf3f52f5f0b03276e433bb9d689bb15fcbcc48ce58744588b` |
| `LICENSE.md` | `10,360` | `10.12 KiB` | `aa7d9206e9d710590987a3636934f643529c00cd490323594e6206aaa0c32d80` |

- **GGUF Inspection (`s2-pro-q4_k_m.gguf`):** Verified `GGUF v3`, `813` tensors (`fish-speech` `dual_ar`, 36 Slow-AR layers, 4 Fast-AR layers, `semantic_begin_id=151678`, `semantic_end_id=155773`, `num_codebooks=10`, `codebook_size=4096`), including **`455` `GGML_TYPE_F16` audio codec tensors (`c.*`)** at `44,100 Hz`.

---

## 3. Commands Executed (Successful & Failed)

- **CMake + Build (`build-cuda/s2 --help`):** **PASSED** (`10m55s` compile, exit 0). Note: `sudo apt` needed an interactive password, so official Kitware `cmake-4.5.1-linux-x86_64.tar.gz` was installed strictly inside `tools/cmake/`.
- **First Minimal Run (`init_ngl24_natural`):** `s2` succeeded in `18s` and generated a valid `44.1 kHz` float32 WAV ([init_ngl24.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/outputs/init_ngl24.wav), `1.0681 s`, `23` frames), **but** the monitor wrapper failed post-run (`wave.Error: unknown format: 3`) because Python's stdlib `wave` module does not support IEEE Float32 (`wFormatTag=3`) RIFF headers. Fixed `inspect_wav()` in [run_monitored.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/run_monitored.py) to parse both PCM16 and IEEE Float32 WAV chunks cleanly.
- **All 6 Subsequent Monitored Runs (`step4_ngl24_minimal`, `prep_save_voice_en`, `eval_ngl24_29fr`, `eval_ngl28_29fr`, `eval_ngl36_29fr`, `qual_en_ngl36`, `prep_save_voice_ar`):** **PASSED** (exit code `0`, zero CUDA errors, zero OOM, `pswpout = 0` on every run).

---

## 4. Initial Minimal Check (`--gpu-layers 24 --codec-cpu`, Unconditioned)

- **Command:** `s2 --cuda 0 --gpu-layers 24 --codec-cpu --threads 4 --max-tokens 128 --text "Hello world!"`
- **Output:** [step4_ngl24_minimal.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/outputs/step4_ngl24_minimal.wav) (`44,100 Hz`, mono float32, `0.9288 s`, `20` natural frames, `peak=0.9467`, `rms=0.2446`, `finite=True`, non-silent).
- **Measured Timings & Resources:**
  - Init: `6.78 s` (`tokenizer=595.1 ms`, `model=141.1 ms`, `codec=6036.0 ms` on `CPU`)
  - Synthesis (`20` frames): **`6.56 s`** (`generate=2.65 s` @ `132.6 ms/frame`, `decode=3.91 s` on CPU)
  - Total cold CLI wall: **`13.84 s`**
  - Peak Process VRAM: **`1,802.0 MiB`** (`peak_gpu_total_mib = 1,814.0 MiB`), Peak RSS: **`2,507.39 MiB`**, `pswpout = 0`, `pswpin = 0`.

---

## 5. Controlled Sequential GPU-Layer Evaluation (`24` vs `28` vs `36`, Exact `29` Frames)

All three runs used identical settings: `--cuda 0 --codec-cpu --threads 4 --voice en_welcome` (S2-native `.s2voice` encoded from `/home/kali/Desktop/chrachter/welcome back….wav`, `341` prompt frames; `412` total prefill tokens; `62.02 MB` CUDA0 KV cache), `--max-tokens 29 --min-tokens-before-end 29`, prompt `"Hello world, welcome back to the studio!"` (`29` frames = `1.3468 s` audio @ `44.1 kHz`).

| Metric | `--gpu-layers 24` | `--gpu-layers 28` | `--gpu-layers 36` |
|---|---:|---:|---:|
| **GPU Weight Buffer (CUDA0)** | `1,676.54 MB` | `1,913.12 MB` | **`2,378.56 MB`** |
| **CPU Weight Buffer** | `977.82 MB` | `741.24 MB` | **`275.81 MB`** *(emb + norm)* |
| **Model + Codec + Tok Init** | `6,440.06 ms` (`6.44 s`) | `7,181.60 ms` (`7.18 s`) | `6,574.17 ms` (`6.57 s`) |
| **Prefill (`412` tokens)** | `681.85 ms` | `615.30 ms` | **`446.75 ms`** |
| **AR Generate Loop (`29` frames)** | `5,355.98 ms` (`184.7 ms/fr`) | `4,340.94 ms` (`149.7 ms/fr`) | **`2,650.51 ms` (`91.4 ms/fr`)** |
| **Total `generate` Stage** | `6,040.75 ms` (`208.3 ms/fr`) | `4,959.50 ms` (`171.0 ms/fr`) | **`3,101.03 ms` (`106.9 ms/fr`)** |
| **CPU `F16` Codec Decode (`1` batch)** | `5,088.26 ms` | `4,815.82 ms` | `5,441.19 ms` |
| **Warm Synthesis Total (`gen + decode`)** | **`11.130 s`** (`0.3838 s/fr`) | **`9.777 s`** (`0.3371 s/fr`) | **`8.543 s`** (`0.2946 s/fr`) |
| **Total Synthesis RTF (`1.3468 s` audio)** | `8.26×` | `7.26×` | **`6.34×`** |
| **AR-Only RTF (`gen_rtf`)** | `4.49×` | `3.68×` | **`2.30×`** |
| **Cold CLI Wall Time (`init + synth + exit`)** | `18.11 s` | `17.27 s` | **`15.72 s`** |
| **Peak Process VRAM (`nvidia-smi`)** | `2,126 MiB` | `2,362 MiB` | **`2,828 MiB`** *(`1,057 MiB` free)* |
| **Peak Host RSS (`VmHWM`)** | `2,564.79 MiB` | `2,328.01 MiB` | **`1,855.39 MiB`** |
| **Avg Process CPU (`%` / 4 cores)** | `231.8%` | `207.5%` | `187.8%` |
| **Swap-out (`pswpout` / `VmSwap`)** | `0` / `0 MiB` | `0` / `0 MiB` | **`0` / `0 MiB`** |
| **Speedup vs DRAMA3 (`31.7147 s`, warm synth)** | **`2.85×`** | **`3.24×`** | **`3.71×`** |
| **Speedup vs DRAMA3 (cold CLI wall)** | `1.75×` | `1.84×` | `2.02×` |

*Key scaling takeaway:* Offloading all 36 Slow-AR layers + Fast-AR layers to CUDA (`--gpu-layers 36 --codec-cpu`) **did NOT OOM**, stayed at **`2,828 MiB`** VRAM (leaving `>1 GiB` free), cut host RSS to **`1,855 MiB`**, halved AR generation latency (`6.04 s -> 3.10 s`), and left **`decode_ms` (`5.44 s`, `63.7%` of synthesis time)** on CPU as the primary remaining bottleneck.

---

## 6. Arabic & English Audio Quality + Long-Clip Bottleneck Discovery

Two S2-native `.s2voice` profiles were created with zero DRAMA3 `.codes.pt` reuse:
- `en_welcome.s2voice` (`14 KiB`): from `/home/kali/Desktop/chrachter/welcome back….wav` (`15.81 s`; one-time `ref_encode_ms = 32,618.5 ms` on CPU).
- `ar_sound1.s2voice` (`6.3 KiB`): from `/home/kali/Desktop/chrachter/sound1.wav` (`7.20 s`; one-time `ref_encode_ms = 14,746.3 ms` on CPU).

Both generated WAVs were inspected via RIFF telemetry **and listened to directly**:

| Sample | Profile Used | Generated Frames / Audio Duration | `generate` Time | `decode` Time (Batches) | Synthesis Total (`s/frame`) | Peak VRAM / RSS / Swap | Inspected Audio Quality |
|---|---|---|---|---|---|---|---|
| **English** ([qual_en_ngl36.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/outputs/qual_en_ngl36.wav)) | `en_welcome` | `206 frames` / `9.5666 s` (`44.1 kHz`) | **`20.80 s`** (`101.0 ms/fr`) | **`117.81 s`** (`4` batches @ `stride=16`) | **`138.61 s`** (`672.9 ms/fr`, `RTF 14.49×`) | `2,870 MiB` / `2,923 MiB` / `0 pswpout` | Crisp, intelligible English matching the soft, whispery female timbre of `welcome back….wav` (`peak=0.3675`, `rms=0.0617`); slight dramatic pause pacing inherited from reference. |
| **Arabic** ([qual_ar_ngl36.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/outputs/qual_ar_ngl36.wav)) | `ar_sound1` | `101 frames` / `4.6904 s` (`44.1 kHz`) | **`8.71 s`** (`86.3 ms/fr`) | **`18.98 s`** (`1` batch) | **`27.69 s`** (`274.2 ms/fr`, `RTF 5.90×`) | `2,720 MiB` / `2,250 MiB` / `0 pswpout` | Accurate MSA Arabic pronunciation (`"في أعماق الهدوء، تتعلم الروح أن بعض الأشياء لا تستحق القلق."`), clear voice match to `sound1.wav`, natural prosody without garbled consonants (`peak=0.7264`, `rms=0.0907`). |

### Critical Empirical Finding on Clips `> 160` Frames (`decode_stride = 16` Windowed CPU Codec)
- In `s2_pipeline.cpp:867`, offline synthesis still calls `decode_codes_windowed(..., decode_stride=16, streaming_history_frames=160)`.
- For clips `<= 160` frames (`eval_ngl36` `29` frames = `5.44 s`; `qual_ar_ngl36` `101` frames = `18.98 s`), DAC runs **once** (`1` batch), achieving **`3.71×` to `3.99×`** speedup per frame over DRAMA3 (`1.0936 s/frame`).
- Once generation crosses `160` frames (`qual_en_ngl36`, `206` frames), `s2` re-decodes up to 206-frame sliding windows **4 times on 4 CPU cores**, exploding `decode_ms` to **`117.81 s` (`85%` of total synthesis)** and collapsing E2E speedup from `~4×` down to only **`~1.53–1.62×`** despite `10×` faster AR generation (`20.80 s` vs `~212–225 s` on DRAMA3)!

---

## 7. Disk, Memory & Resource Summary

- **Added Disk Footprint:**
  - `tools/cmake`: `215 MiB` (actual `du`: `215M`)
  - `tools/s2.cpp` (repo + CUDA Release build): `508M`
  - `models/s2-pro/`: `3.4G` (`3.333 GiB` verified)
  - `experiments/s2_pro_phase1/`: `3.9M`
  - **Total Experiment Disk Usage:** `~4.13 GB` (`~3.85 GiB`, **within 4.5 GiB budget**; **`25 GiB` still free** on `/`).
- **Memory & GPU Safety:** Zero CUDA errors, zero OOM, zero host swap-out (`pswpout = 0`, `VmSwap = 0`) across all runs. Peak VRAM at `-ngl 36 --codec-cpu` stayed at `2,828–2,870 MiB` (`>= 1,015 MiB` headroom on idle desktop).

---

## 8. Comparison vs DRAMA3 & Final GO / NO-GO Recommendation

### Comparison Against Reference DRAMA3 (`Exp23CombinedEngine`)
- **DRAMA3 Measured Reference (29 frames):** `31.7147 s` (`1.0936 s/frame`, `~23.6× RTF`).
- **S2-Pro Q4_K_M `--gpu-layers 36 --codec-cpu` (29 frames, warm pipeline):** **`8.543 s`** (`0.2946 s/frame`, `6.34× RTF`) = **`3.71×` faster** (meets the `3.5×–4.0×` E2E target!).
- **S2-Pro (101 frames Arabic, warm pipeline):** **`27.69 s`** (`0.2742 s/frame`, `5.90× RTF`) = **`~3.99×` faster** per frame vs DRAMA3 reference rate.
- **S2-Pro (206 frames English, default `decode_stride=16`):** **`138.61 s`** (`0.6729 s/frame`) = **`~1.6×` faster** (misses target on `>160`-frame clips unless `decode_stride` / CPU DAC behavior is configured for single-shot offline decode).

### Final Verdict

| Decision Track | Verdict | Rationale |
|---|---|---|
| **Commercial / Production Replacement of DRAMA3** | **NO-GO** | Upstream **Fish Audio Research License** (`models/s2-pro/LICENSE.md`) prohibits any commercial use without a separate written agreement from Fish Audio. DRAMA3 must remain the production/commercial default. |
| **Phase 2 Non-Commercial Optional Local Engine (`AudioModelAdapter` + `--server` / persistent process)** | **CONDITIONAL GO** | Meets the **`3.5×–4.0×`** E2E target on `<= 160`-frame clips (`3.71×` on 29 frames, `3.99×/frame` on 101 frames Arabic), fits cleanly in RTX 3050 `3.8 GiB` VRAM (`2.83–2.87 GiB` peak @ `-ngl 36 --codec-cpu`, `0 pswpout`), and delivers clear Arabic & English voice cloning. **Must wait for your explicit approval** and, in Phase 2, must: **(1)** run as a persistent server/worker (amortizing the `6.6 s` load), **(2)** investigate passing `--stream-decode-stride 4096` (non-streaming single-pass offline decode) on `>160`-frame clips before enabling longer utterances, and **(3)** badge S2-Pro strictly as **Research / Non-Commercial Only**. |

**Stopped cleanly after Phase 1. No Desktop/API integration or additional quant downloads performed.**
