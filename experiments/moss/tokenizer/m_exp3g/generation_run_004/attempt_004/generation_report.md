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
- Peak GPU used (device-wide): `2422` MiB
- Peak RSS / PSS: `7482.824` / `7472.473` MiB
- Minimum MemAvailable: `6725.7109` MiB
- Maximum PSI full avg10: `23.38`%
- Maximum swap used: `3650.8945000000003` MiB
- Maximum rolling 10-second swap-in + swap-out: `2440.2929000000004` MiB
- Swap activity abort guard: **disabled; swap and PSI are diagnostic only**
- Protected hashes unchanged: `True`

## Milestones

- Backbone loaded: `True`
- FP32 text head loaded: `True`
- Audio heads loaded: `32/32`
- Embeddings loaded: `True`
- Prefill completed: `False`
- First audio token generated: `False`
- Autoregressive generation completed: `False`
- Tokenizer v2 loaded: `False`
- WAV decoded: `False`
- WAV validated: `False`

## Execution details

- Prompt: `عسلامة، اليوم باش نجربوا نظام تحويل النص إلى صوت باللهجة التونسية.`
- Seed: `20261210`; deterministic greedy sampling (text and audio temperatures 0).
- Backbone: Q4_K_M, ngl=16; text LM head materialized as independent C-contiguous FP32.
- Sampling steps: `0/1000`; stop reason: `None`.
- Backbone load / prefill / generation seconds: `3.458826690999558` / `None` / `None`.
- Tokenizer load / decode seconds: `None` / `None`.
- Minimum recovery MemAvailable: `None` MiB.

## Integrity and interpretation

- Protected evidence and production asset integrity: `True`.
- Generated token rows are saved in `audio_tokens/token_rows.jsonl` and `audio_tokens/token_rows.npy`.
- The waveform is decoded from the generated 32-codebook tokens using the local MOSS-Audio-Tokenizer-v2 weights.
- GPU memory figures are device-wide and may include unrelated processes.
- Run directory: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/generation_run_004`.
