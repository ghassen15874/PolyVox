# MOSS-TTS v1.5 first real generation — GENERATION_ABORTED

**Final classification: `GENERATION_ABORTED`**

- Read-only preflight: PASS.
- Backbone: loaded successfully, Q4_K_M, `ngl=16`.
- FP32 text LM head: independently materialized as C-contiguous FP32.
- Audio prediction heads: all 32 loaded; none used because generation did not start.
- Embedding tables: loaded successfully.
- Real autoregressive generation started: **No**.
- Completed autoregressive steps: **0**.
- Audio token IDs produced: **No**.
- FP32 text projection performed during generation: **No** (no generation steps occurred).
- Tokenizer v2 decode: **Not attempted**.
- WAV: **Not produced**.

## Guard that stopped the run

The rolling 10-second system swap-in plus swap-out counter reached **173.531 MiB**, exceeding the unchanged **128 MiB** abort limit. The guard stopped preparation before prefill and before the first autoregressive step. No retry was started.

- Maximum PSI full avg10: **5.02%**, below the authorized 8% sustained-for-5-seconds threshold.
- Minimum MemAvailable: **7,122.66 MiB**, above the 3 GiB abort floor.
- Maximum rolling 10-second swap-in + swap-out: **173.531 MiB**.
- Peak device-wide GPU memory used: **2,330 MiB**.
- Peak process RSS / PSS: **8,160.27 / 8,149.996 MiB**.

## Ordered release and recovery

The FP32 head and other CPU arrays were released first; the Q4 backbone was closed second. GPU use returned to **8 MiB**. A 60-second recovery monitor captured 120 samples:

- Recovery minimum MemAvailable: **12,688.13 MiB**.
- Recovery maximum PSI full avg10: **0.55%**.
- Final MemAvailable: **12,776.33 MiB**.
- Final PSI full avg10: **0.00%**.
- Final GPU use: **8 MiB**.

## Integrity

All protected production files, historical experiment evidence, model backbone, bridge, and source text-head hashes remained unchanged. See `integrity_report.md` and `integrity_report.json`.

The original abort record is preserved as `abort_initial.json`; `abort.json` includes the corrected zero autoregressive-step count and explicitly records the sampler observation count separately.

Run directory: `experiments/moss_m_exp3g/generation_run_003`
