# MOSS-TTS v1.5 first real generation — AUDIO_GENERATION_SUCCESS

- Real autoregressive generation started: **True**
- Audio token rows completed: **47**
- All 32 audio heads used: **True**
- FP32 text projection used on every step: **True**
- Tokenizer v2 decode completed: **True**
- WAV: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/hello_world_test/hello_world.wav`
- Sample rate / channels: `48000` / `2`
- Duration: `1.12` s
- RMS / peak / clipped fraction: `0.10994077233382366` / `0.765625` / `0.0`
- Peak GPU used (device-wide): `2436` MiB
- Peak RSS / PSS: `9572.473` / `9561.941` MiB
- Minimum MemAvailable: `5824.293` MiB
- Maximum PSI full avg10: `1.46`%
- Maximum swap used: `0.0` MiB
- Maximum rolling 10-second swap-in + swap-out: `0.0` MiB
- Swap activity abort guard: **disabled; swap and PSI are diagnostic only**
- Protected hashes unchanged: `True`

## Milestones

- Backbone loaded: `True`
- FP32 text head loaded: `True`
- Audio heads loaded: `32/32`
- Embeddings loaded: `True`
- Prefill completed: `True`
- First audio token generated: `True`
- Autoregressive generation completed: `True`
- Tokenizer v2 loaded: `True`
- WAV decoded: `True`
- WAV validated: `True`

## Execution details

- Prompt: `Hello world.`
- Seed: `20261211`; official MOSS-TTS sampling defaults (text temperature 1.5, audio temperature 1.7).
- Backbone: Q4_K_M, ngl=16; text LM head materialized as independent C-contiguous FP32.
- Sampling steps: `47/1000`; stop reason: `official_im_end_token`.
- Backbone load / prefill / generation seconds: `2.7102793779999956` / `1.162677642999995` / `17.117327241999988`.
- Tokenizer load / decode seconds: `1.8343466379999995` / `46.368019892999996`.
- Minimum recovery MemAvailable: `11950.6836` MiB.

## Integrity and interpretation

- Protected evidence and production asset integrity: `True`.
- Generated token rows are saved in `audio_tokens/token_rows.jsonl` and `audio_tokens/token_rows.npy`.
- The waveform is decoded from the generated 32-codebook tokens using the local MOSS-Audio-Tokenizer-v2 weights.
- GPU memory figures are device-wide and may include unrelated processes.
- Run directory: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/hello_world_test`.
