# MOSS-TTS v1.5 guarded Tunisian generation — GENERATION_ABORTED

- Read-only preflight passed; model loading and prompt prefill completed. The live guard aborted before autoregressive generation started: **False**
- Audio token rows completed: **0**
- All 32 audio heads used: **False**
- FP32 text projection used on every step: **False**
- Tokenizer v2 decode completed: **False**
- WAV: `not produced`
- Sample rate / channels: `None` / `None`
- Duration: `None` s
- RMS / peak / clipped fraction: `None` / `None` / `None`
- Peak GPU used (device-wide): `2433` MiB
- Peak RSS / PSS: `9064.754` / `9059.487` MiB
- Minimum MemAvailable: `6548.6836` MiB
- Maximum PSI full avg10: `11.74`%
- Maximum swap used: `2622.425800000001` MiB
- Maximum rolling 10-second swap-in + swap-out: `2.1289` MiB
- Guard triggered: `True` (PSI full avg10 9.97% sustained for 5.000 s during post-prefill check); thresholds: MemAvailable < 3072.0 MiB, PSI full avg10 >= 8.0% for 5.0s, rolling 10s swap >= 128.0 MiB.
- Protected hashes unchanged: `True`

## Milestones

- Backbone loaded: `True`
- FP32 text head loaded: `True`
- Audio heads loaded: `32/32`
- Embeddings loaded: `True`
- Prefill completed: `True`
- First audio token generated: `False`
- Autoregressive generation completed: `False`
- Tokenizer v2 loaded: `False`
- WAV decoded: `False`
- WAV validated: `False`

## Execution details

- Prompt fixture: `tunisian_ar`; prompt: `عسلامة، شنوة أحوالك؟ نحبك تحكيلي بالتونسي على نهار عادي في صفاقس وكيفاش الواحد ينظم وقتو.`
- Seed: `20261211`; seeded official MOSS-TTS sampling defaults (text temperature 1.5, audio temperature 1.7).
- Backbone: Q4_K_M, ngl=16; text LM head materialized as independent C-contiguous FP32.
- Sampling steps: `0/1000`; stop reason: `None`.
- Backbone load / prefill / generation seconds: `3.5630290519984555` / `2.1334127669979353` / `None`.
- Tokenizer load / decode seconds: `None` / `None`.
- Minimum recovery MemAvailable: `13190.3984` MiB; post-release MemAvailable: `13281.2773` MiB; GPU used after release: `8` MiB.

## Integrity and interpretation

- Protected evidence and production asset integrity: `True`.
- Generated token rows are saved in `generated_audio_tokens/token_rows.jsonl` and `generated_audio_tokens/token_rows.npy`.
- The waveform is decoded from the generated 32-codebook tokens using the local MOSS-Audio-Tokenizer-v2 weights.
- GPU memory figures are device-wide and may include unrelated processes.
- Run directory: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/generation_run_005`.
