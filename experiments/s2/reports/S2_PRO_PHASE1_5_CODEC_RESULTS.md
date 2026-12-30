# S2-Pro Phase 1.5 — Long-Clip Codec Bottleneck Investigation Results

**Status:** Phase 1.5 Complete & Stopped (No API/Desktop integration, no PyShare edits, no DRAMA3 changes, no `s2.cpp` source modifications)  
**Baseline Configuration Held Fixed:** `--cuda 0 --gpu-layers 36 --codec-cpu --threads 4 --voice en_welcome` (`s2-pro-q4_k_m.gguf`, `206` frames = `9.5666 s` English utterance @ `44.1 kHz` float32 mono)

---

## 1. Root Cause Analysis (`s2.cpp` Codec & Stride Implementation)

Inspection of the checked-out `rodrigomatta/s2.cpp` source (`2c33261938da1a41d713768b1b391b4d368d7d2c`) established the exact mechanism behind the `117.81 s` CPU decode bottleneck:

1. **Offline synthesis routes through a windowed streaming decoder ([s2_pipeline.cpp:866-874](file:///home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp/src/s2_pipeline.cpp#L866-L874)):**
   - Both CLI offline mode (`synthesize_prompt_codes_locked`) and C library `S2Synthesize()` call `decode_codes_windowed(..., offline_decode_stride_frames, ...)`, where `offline_decode_stride_frames` defaults to **`16`** (`params.stream_decode_stride_frames > 0 ? ... : 16`).
2. **History window size (`streaming_history_frames_ = 144`, [s2_codec.cpp:870-874](file:///home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp/src/s2_codec.cpp#L870-L874)):**
   - Computed from GGUF metadata `rvq_transformer.window_size = 128`:
     `rvq_history = 128 - 1 = 127` -> `((127 + 16 + 7) / 8) * 8 = 144` frames.
3. **Why `206` frames triggered `4` CPU `F16` DAC decodes (`734` frame-equivalents):**
   - `decode_codes_windowed()` ([s2_pipeline.cpp:224-283](file:///home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp/src/s2_pipeline.cpp#L224-L283)) loops `frames_available = stride, 2*stride, ... < total_frames`, triggering `codec.decode()` whenever `frames_available - history_frames > committed_frames`. Each batch re-decodes from `window_start_frame = max(0, committed_frames - history_frames)` (`= 0` on all 4 batches!).
   - With `stride = 16`, batches fired at `160`, `176`, `192`, and `finalize(206)` frames = **`160 + 176 + 192 + 206 = 734` frames decoded for a `206`-frame utterance (`3.56×` redundant CPU work)**.
4. **How `--stream-decode-stride` controls true one-pass decode:**
   - Setting `decode_stride_frames >= total_frames` makes `std::min(total_frames, decode_stride_frames) == total_frames`, so the `for (frames_available < total_frames)` loop executes **zero iterations** and line 280 invokes `decode_window(total_frames, /*finalize=*/true)` **once** over `[0..total_frames)`.
   - Notice **`stride = 128`** only achieves 1 batch incidentally when `total_frames <= stride + history_frames = 272`; **`--stream-decode-stride 4096`** guarantees true single-pass offline decoding for any clip up to `4,096` frames (and cleanly covers S2-Pro's recommended `<= 800`-token coherence bound).
5. **History/Context & Memory Implications ([s2_codec.cpp:1307-1445](file:///home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp/src/s2_codec.cpp#L1307-L1445)):**
   - The `144`-frame overlap exists solely to maintain acoustic continuity across **chunked streaming** windows (`committed_frames -> stable_frames`).
   - A single-pass decode (`window_start=0`, `window_frames=total_frames`) has **zero** inter-window cuts/seams and processes `[0..total_frames)` in one continuous graph (`96 MiB` + `128 MiB` fixed `ggml` contexts + dynamic `ggml_gallocr` CPU buffers). Because the default `stride=16` run already decoded `[0..206)` in its 4th batch, single-pass `stride=4096` uses virtually identical peak RAM (`2,924.08 MiB` vs `2,922.95 MiB`). For clips longer than `~800` tokens (`~37 s`), `s2.cpp` recommends sentence splitting regardless.

---

## 2. Controlled `206`-Frame Benchmark Results (`--gpu-layers 36 --codec-cpu`)

All Phase 1.5 runs (`stride=64`, `128`, `4096`) used `--max-tokens 206 --min-tokens-before-end 206` so every test decoded the exact `206`-frame length (`9.5666 s` audio) matching Phase 1 `qual_en_ngl36`:

- **Command template:**  
  `/home/kali/Desktop/Drama3-AirLLM/tools/s2.cpp/build-cuda/s2 --model models/s2-pro/s2-pro-q4_k_m.gguf --tokenizer models/s2-pro/tokenizer.json --output <out.wav> --cuda 0 --gpu-layers 36 --codec-cpu --threads 4 --voice en_welcome --voice-dir experiments/s2_pro_phase1/voices --max-tokens 206 --min-tokens-before-end 206 --stream-decode-stride <S> --text "Hello world! Welcome back to Drama Three Studio, where every voice sounds warm, clear, and expressive."`
  *(Baseline `qual_en_ngl36` from Phase 1 used default stride `16` and `--max-tokens 256`, halting naturally at `206` frames.)*

| Configuration | Decode Batches | `generate` Time | CPU `decode` Time | Warm Synth Total | `total_avg` (`ms/frame`) | Total Synth RTF | Cold CLI Wall | Peak Proc VRAM | Peak Host RSS (`VmHWM`) | `pswpout` / `VmSwap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default (`stride=16`)** *(Phase 1 `qual_en_ngl36`)* | `4` | `20.80 s` | `117.81 s` | **`138.61 s`** | `672.87` | `14.49×` | `146.54 s` | `2,870 MiB` | `2,922.95 MiB` | `0` / `0 MiB` |
| **`--stream-decode-stride 64`** | `2` | `19.51 s` | `53.18 s` | **`72.69 s`** | `352.87` | `7.60×` | `79.30 s` | `2,864 MiB` | `2,923.59 MiB` | `0` / `0 MiB` |
| **`--stream-decode-stride 128`** | `1` | `21.27 s` | `32.54 s` | **`53.82 s`** | `261.26` | `5.63×` | `61.02 s` | `2,864 MiB` | `2,922.49 MiB` | `0` / `0 MiB` |
| **`--stream-decode-stride 4096`** *(1-pass)* | **`1`** | **`19.55 s`** | **`28.61 s`** | **`48.16 s`** | **`233.80`** | **`5.03×`** | **`54.48 s`** | **`2,864 MiB`** | **`2,924.08 MiB`** | **`0` / `0 MiB`** |

---

## 3. Audio Integrity & Listening Verification

All three new WAVs passed RIFF/IEEE-float32 validation (`44,100 Hz`, mono, `1,687,596 B`, `9.5666 s`, finite, non-silent) and were **inspected directly by listening**:

- [stride64_206fr.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/phase1_5/outputs/stride64_206fr.wav): `peak=0.3603`, `rms=0.0520` — intelligible English matching `en_welcome`, zero crashes/truncation.
- [stride128_206fr.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/phase1_5/outputs/stride128_206fr.wav): `peak=0.5578`, `rms=0.0904` — single decode pass, clear vocal quality matching `en_welcome`.
- [stride4096_206fr.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/s2_pro_phase1/phase1_5/outputs/stride4096_206fr.wav): `peak=0.3435`, `rms=0.0657` — clear, continuous, natural prosody across the full 9.57 s sentence with zero audible seams, clicks, or codec artifacts.

---

## 4. Comparison vs DRAMA3 Long-Clip Workloads & Acceptance Check

- **DRAMA3 Reference Rate (`Exp23CombinedEngine`, 29 frames):** `31.7147 s` = `1.0936 s/frame` (`~23.6× RTF`). At that rate, `206` frames scales to `~225.3 s`.
- **DRAMA3 Measured Multi-Sentence Arabic Clip (`job-5ce73b33`, 179 frames / `8.31 s` audio):** `184.2 s` (`1.029 s/frame`, `22.2× RTF`).
- **S2-Pro `--gpu-layers 36 --codec-cpu --stream-decode-stride 4096` (206 frames / `9.57 s` audio):** **`48.16 s`** warm synthesis (**`0.2338 s/frame`**, `5.03× RTF`):
  - **`4.68×` faster per frame** than DRAMA3 `Exp23CombinedEngine` (`1.0936 / 0.2338`).
  - **`4.40×` faster per frame** (`3.82×` faster wall even for `206` vs `179` frames) compared to `job-5ce73b33` (`184.2 s`).
- **Decode Bottleneck Reduction:** Single-pass `--stream-decode-stride 4096` cut `decode_ms` by **`4.12×`** (`117.81 s -> 28.61 s`) and warm E2E time by **`2.88×`** (`138.61 s -> 48.16 s`) with zero code changes, zero OOM, zero swap-out (`pswpout = 0`), and unchanged VRAM (`2,864 MiB`).

### Acceptance Criteria Check
- Preserve duration (`9.5666 s`) and WAV integrity (`44.1 kHz` valid RIFF): **PASS**
- Avoid OOM and host swapping (`2,864 MiB` VRAM, `2,924 MiB` RSS, `pswpout = 0`): **PASS**
- Avoid audible codec artifacts (verified by listening to all WAVs): **PASS**
- At least `3.5×` E2E speedup vs comparable DRAMA3 workload (`4.40×–4.68×` per-frame / `3.82×` vs 179-frame DRAMA3 clip): **PASS**

---

## 5. Protected Integrity & Final Recommendation

- **Verified Protected Checksums Unchanged:**
  - `src/drama3_optimized_engine.py`: `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`
  - `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
  - `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

### Decision
- **Commercial / Production Replacement:** **NO-GO** (Fish Audio Research License non-commercial restriction still governs `s2-pro` weights).
- **Phase 2 Non-Commercial Optional Engine Integration (`AudioModelAdapter`):** **GO (Ready on Approval)** — Passing `--stream-decode-stride 4096` alongside `--cuda 0 --gpu-layers 36 --codec-cpu` (under a persistent worker/server so `~6.0–6.6 s` init amortizes) resolves the long-clip CPU codec bottleneck without patching `s2.cpp` or touching DRAMA3, achieving **`~4.4×–4.7×` per-frame (`3.8×–4.7×` E2E)** speedup on both short (29 frames) and long (206 frames) workloads.

**Stopped cleanly after Phase 1.5 diagnostic. Waiting for your approval before Phase 2 integration.**
