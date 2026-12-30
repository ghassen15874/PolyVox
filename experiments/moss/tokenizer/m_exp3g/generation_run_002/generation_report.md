# MOSS-TTS v1.5 first real generation — PREFLIGHT_FAILED

- Real autoregressive generation started: **False**
- Audio token rows completed: **0**
- All 32 audio heads used: **False**
- FP32 text projection used on every step: **False**
- Tokenizer v2 decode completed: **False**
- WAV: `not produced`
- Sample rate / channels: `None` / `None`
- Duration: `None` s
- RMS / peak / clipped fraction: `None` / `None` / `None`
- Peak GPU used (device-wide): `8` MiB
- Peak RSS / PSS: `43.84` / `33.849` MiB
- Minimum MemAvailable: `12391.9453` MiB
- Maximum PSI full avg10: `0.0`%
- Maximum rolling 10-second swap-in + swap-out: `0.0` MiB
- Guard triggered: `False`
- Protected hashes unchanged: `True`

## Execution details

- Prompt: `عسلامة، شنوة أحوالك؟ نحبك تحكيلي بالتونسي على نهار عادي في صفاقس وكيفاش الواحد ينظم وقتو.`
- Seed: `20261210`; deterministic greedy sampling (text and audio temperatures 0).
- Backbone: Q4_K_M, ngl=16; text LM head materialized as independent C-contiguous FP32.
- Sampling steps: `0/1000`; stop reason: `None`.
- Backbone load / prefill / generation seconds: `None` / `None` / `None`.
- Tokenizer load / decode seconds: `None` / `None`.
- Minimum recovery MemAvailable: `None` MiB.

## Integrity and interpretation

- Protected evidence and production asset integrity: `True`.
- Generated token rows are saved in `generated_audio_tokens/token_rows.jsonl` and `generated_audio_tokens/token_rows.npy`.
- The waveform is decoded from the generated 32-codebook tokens using the local MOSS-Audio-Tokenizer-v2 weights.
- GPU memory figures are device-wide and may include unrelated processes.
- Run directory: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/generation_run_002`.
