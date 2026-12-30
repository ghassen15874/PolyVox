# M-Exp3G — Durable Numerical Validation

**Final decision: `SAFETY_ABORT`**

## Execution summary

- Completed committed states: **5/20**.
- Interrupted STARTED states: **1**.
- Simultaneous-residency hold: `30.014575506000256` seconds (target 30.0).
- FP16/FP32 aggregate speedup (sum FP16 ms / sum FP32 ms): `24.024177052317253`.
- Median per-state speedup: `23.094026791767217`.
- Exact vector parity: `5/5`; Top-1: `5/5`; Top-5 full overlap: `5/5`; Top-10 full overlap: `5/5`.
- Maximum absolute / mean absolute / RMS errors: `0.0` / `0.0` / `0.0`.

## Per-state timing

| Global index | Fixture | State | FP16 ms | FP32 ms | Speedup | Exact | Top-1 | Top-5 | Top-10 |
|---:|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| 0 | short_en | 0 | 3534.701 | 140.760 | 25.112 | True | True | True | True |
| 1 | short_en | 1 | 3160.185 | 136.840 | 23.094 | True | True | True | True |
| 2 | short_en | 2 | 2886.493 | 131.400 | 21.967 | True | True | True | True |
| 3 | short_en | 3 | 2934.613 | 102.141 | 28.731 | True | True | True | True |
| 4 | long_en | 0 | 2192.021 | 101.076 | 21.687 | True | True | True | True |

## Memory, PSI, and swap timeline

- Sampler observations: `116`; minimum MemAvailable: `7451.1797 MiB`.
- Maximum memory PSI full avg10: `6.45%`.
- Maximum rolling 10-second swap-in + swap-out: `108.3633 MiB`.
- Guard abort: `True`; details: `PSI full avg10 >= 5.0% sustained 5.500s; observed 6.45%`.

## Recovery behavior

- Recovery observations: `121`.
- Recovery observed span: `60.000` seconds (target 60.0 seconds).
- Recovery MemAvailable min/median/max: `12208.168` / `12273.4961` / `12393.0586 MiB`.
- Recovery PSI full avg10 min/max: `0.01%` / `6.55%`.

## Integrity

- Preflight integrity: `True`.
- Post-run protected integrity: `True`.
- All five fixture payload/file hashes unchanged: `True`.
- Contiguous committed-state recovery: `False`; last successful global index: `4`.

## Interpretation boundary

This report evaluates numerical projection parity for the saved real hidden states and the tested resident configuration only. It does not establish full MOSS-TTS generation correctness, speech quality, Arabic/Tunisian quality, or production readiness.
No M-Exp4 or production integration is authorized or performed.

Run evidence directory: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/g2_run_001/g2a_numerical_results/runs/2a5a178a-9ea4-4478-a7b4-0e24b3ac22c0`.
