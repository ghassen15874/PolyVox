# MOSS-TTS v1.5 — Generation Run 004

**Classification: `GENERATION_ABORTED`**

A real autoregressive MOSS-TTS v1.5 sequence was generated and decoded with the local MOSS Audio Tokenizer v2. The generated sequence reached the 1000-step cap without emitting the official `<|im_end|>` stop token. A valid, non-silent WAV was recovered from the complete audio frames in the persisted prefix. The WAV is therefore **partial**, and the run is not classified as a completed generation.

## Milestones

| Milestone | Status |
|---|---|
| Backbone loaded (Q4_K_M, ngl=16) | PASS |
| FP32 text head loaded | PASS |
| Audio heads loaded | 32/32 PASS |
| Embeddings loaded | PASS |
| Prefill completed | PASS (88 × 33 prompt) |
| First audio token generated | PASS |
| Autoregressive generation completed with official end token | FAIL — reached 1000 steps without `<|im_end|>` |
| Audio tokens persisted | PASS — 1000 rows, 31,504 valid audio IDs |
| All 32 audio heads used | PASS |
| FP32 text projection every step | PASS |
| Tokenizer v2 loaded | PASS |
| Partial WAV decoded | PASS |
| Partial WAV validated | PASS |

## Audio file

- Path: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/generation_run_004/generated_audio.wav`
- Tokenizer output: **48,000 Hz, stereo** (read from the local v2 tokenizer config)
- Duration: **77.52 seconds**
- Samples: **3,720,960 per channel**
- RMS: **0.05071197**
- Peak: **0.47070312**
- Clipped fraction: **0.000000**
- WAV size: **29,767,768 bytes** (IEEE float WAV)
- WAV SHA256: `c3c164c8685025971d63f0b38195330b92666e63ef21106cebe674029caf98da`
- The waveform passed finite-sample, non-silent and soundfile read-back checks.
- The audio contains 969 complete de-delayed frames. The final delayed tail is incomplete because generation did not emit the stop sequence.

## Runtime and resource telemetry

- Autoregressive generation: **438.586 s** for 1000 steps.
- Tokenizer v2 partial decode: **270.372 s**.
- Peak process RSS / PSS: **9137.3 / 9126.9 MiB**.
- Peak device-wide GPU VRAM used: **2436 MiB**.
- Minimum MemAvailable: **4958.7 MiB**.
- Maximum PSI full avg10: **17.25%** (diagnostic only).
- Maximum swap used: **3780.1 MiB**.
- Maximum rolling 10-second swap-in + swap-out: **1412.9 MiB** (diagnostic only).
- No swap activity, PSI, MemAvailable or VRAM abort threshold was enabled. The generation ended at the explicit token limit, not a resource guard.
- After release and tokenizer decoding, GPU use returned to **10 MiB** and MemAvailable recovered to **9178.7 MiB**.

## Integrity

The fixed backbone, bridge and text-head hashes matched their expected values. All 72 additionally hashed runtime assets (audio heads, embeddings, tokenizer files and model configs) remained unchanged. Protected production assets and prior experiment evidence remained unchanged. See `integrity_report.json` and `integrity_report.md`.

## Failure reason

The text channel selected `<|audio_assistant_gen_slot|>` for all 1000 steps; it never selected the delay-slot transition needed to flush the final delayed audio frames and terminate with `<|im_end|>`. The runner preserved all 1000 rows and classified the generation as `GENERATION_ABORTED`. No second generation attempt was started.
