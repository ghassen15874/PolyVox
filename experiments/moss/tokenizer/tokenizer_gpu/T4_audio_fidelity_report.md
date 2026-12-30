# Phase T4 — Audio Fidelity & Correctness Report

All candidates decoded `experiments/moss_m_exp3g/hello_world_test/audio_tokens/audio_codes.npy` (`(14, 32)`) and were compared against `recovered_hello_world_v1.wav` (`24000 Hz`, mono, `26880` samples, `1.12 s`, `RMS=0.05852`, `peak=0.53815`).

| Candidate | Finite | Samples | RMS | Peak | Max Abs Err | Mean Abs Err | Rel L2 Err | Pearson Corr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `T2-A_fp16` | True | 26880 | 0.05854 | 0.53906 | 0.003632 | 0.000071 | 0.002420 | **0.999997** |
| `T2-A_bf16` | True | 26880 | 0.05845 | 0.53516 | 0.025879 | 0.000548 | 0.019477 | 0.999811 |
| `T2-C_hybrid_f32` | True | 26880 | 0.05852 | 0.53815 | 0.000031 | 0.000015 | 0.000303 | 1.000000 |
| `T2-B_stream_f32` | True | 26880 | 0.05852 | 0.53815 | 0.000031 | 0.000015 | 0.000303 | 1.000000 |

`T2-A_fp16` achieves `0.999997` Pearson correlation (`0.24%` relative L2 error) with zero clipping or NaNs. Note: human listening is required to confirm intelligible speech.
