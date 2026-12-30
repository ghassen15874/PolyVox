# M-Exp3G G2 — FP32 Runtime Validation and Real MOSS Audio

**Final decision: `SAFETY_ABORT`**

## Executive result

G2-A started with the actual Q4_K_M backbone resident at `ngl=16` and the independent C-contiguous FP32 text LM head allocated. The required 30-second simultaneous-residency hold completed. Five of the 20 real M-Exp3B hidden states completed and were durably committed with exact parity. The PSI guard then triggered during state 5 (global index 5); G2-A stopped and performed ordered teardown and 60-second recovery. Because all 20 states did not complete, G2-A did not pass and G2-B/C/D were correctly withheld.

## G2-A — durable numerical validation

- Backbone: actual MOSS v1.5 Q4_K_M GGUF, `ngl=16`, existing bridge; load time `4.964s`.
- FP32 text head: `[155648, 4096]`, C-contiguous FP32, `2550136832` bytes; conversion `3814.404ms`.
- Simultaneous residency hold: `30.015s` (30s target).
- Completed committed states: **5/20**; interrupted STARTED state records: **1**.
- Completed states exact parity: `5/5`; Top-1 `5/5`; Top-5 `5/5`; Top-10 `5/5`.
- Maximum absolute / mean absolute / RMS error across completed states: `0.0` / `0.0` / `0.0`.
- Aggregate speedup (sum FP16 / sum FP32): `24.024x`; median per-state speedup `23.094x`.

### Per-state timings

| Global index | Fixture | State | FP16 ms | FP32 ms | Speedup | Exact | Top-1 | Top-5 | Top-10 |
|---:|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| 0 | short_en | 0 | 3534.701 | 140.760 | 25.112x | True | True | True | True |
| 1 | short_en | 1 | 3160.185 | 136.840 | 23.094x | True | True | True | True |
| 2 | short_en | 2 | 2886.493 | 131.400 | 21.967x | True | True | True | True |
| 3 | short_en | 3 | 2934.613 | 102.141 | 28.731x | True | True | True | True |
| 4 | long_en | 0 | 2192.021 | 101.076 | 21.687x | True | True | True | True |

### Safety abort

- Exact trigger: `MemoryError: PSI full avg10 >= 5.0% sustained 5.500s; observed 6.45%`.
- PSI full avg10: `6.45%` sustained for `5.0` seconds (observed `PSI full avg10 >= 5.0% sustained 5.500s; observed 6.45%`).
- MemAvailable at trigger: `8206.5625 MiB` (abort floor 3072 MiB).
- Rolling 10-second swap in/out at trigger: `{'in': 11.09765625, 'out': 15.5546875}`; combined below 128 MiB.
- Last successful global index: `4`. In-flight: `{'fixture_id': 'long_en', 'hidden_state_index': 1, 'global_state_index': 5}`; it remains STARTED and is not counted as complete.

## Memory, PSI, swap and recovery

- During G2-A: minimum MemAvailable `7451.2 MiB`; maximum PSI full avg10 `6.45%`; maximum rolling swap-in+out `108.36 MiB`.
- Peak process RSS/PSS: `7690.7` / `7680.3 MiB`; peak VmHWM `7862.2 MiB`.
- Peak GPU memory used: `2330 MiB` (free minimum `1568 MiB`).
- Recovery: `121` observations over `60.000s`; MemAvailable min/median/max `[12208.168, 12273.4961, 12393.0586]` MiB; last PSI full avg10 `0.01%`.
- Ordered teardown was performed by the harness: FP32 head released first, then the backbone. GPU memory returned to a low-use state.

## G2-B/C/D — actual generation and audio

- **Not run.** G2-A did not achieve `FULL_NUMERICAL_GO`, so the authorization condition for actual autoregressive generation was not met.
- FP32 was not used in autoregressive generation; no text/audio heads were used for a generation pass.
- Audio Tokenizer v2 assets were integrity-verified but the tokenizer was not loaded.
- No generated audio token IDs, decoded audio, or WAV file exist. The target `output/first_arabic_generation.wav` was not produced.
- Speech presence, Arabic intelligibility, pronunciation, prosody, naturalness, and playability are therefore unassessed.

## Integrity

- G2-A protected assets and five original fixture file/content hashes unchanged: `True`.
- Official MOSS-TTS-v1.5 files: `22/22` match manifest and unchanged.
- MOSS-Audio-Tokenizer-v2 files: `15/15` match manifest and unchanged.
- Extracted embeddings/heads: `79/79` unchanged.
- G1 artifacts: `172/172` unchanged.

## Final decision and stop

**`SAFETY_ABORT`** — this is a partial numerical result with an explicit safety stop, not a numerical pass and not an audio success. No automatic retry was performed. G2-B/C/D were not started. No M-Exp4 or production integration was started.

Evidence: `g2a_numerical_results/runs/2a5a178a-9ea4-4478-a7b4-0e24b3ac22c0`, `g2a_execution.log`, `metrics.json`, `generation.log`, and `integrity_report.md`.
