# Phase T3 — Performance Comparison

| Strategy | Load (s) | Setup (s) | Warmup (s) | Decode Median (s) | Speedup vs CPU | Peak VRAM Alloc (MiB) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU Reference (`float32`, 4 threads) | 3.758 | — | — | 44.0780 | 1.0× | 0 | 4222.1 |
| **T2-A_fp16 (GPU Resident `fp16`)** | 0.885 | 1.278 | 0.371 | **0.0563** | **782.9×** | **1726.2** | **2742.0** |
| **T2-A_bf16 (GPU Resident `bf16`)** | 0.892 | 1.173 | 0.405 | **0.0571** | **771.9×** | **1726.2** | **2743.5** |
| **T2-C_hybrid_f32 (`decoder.0` GPU)** | 0.898 | 1.075 | 0.482 | **0.3241** | **136.0×** | 2477.7 | 4397.8 |
| **T2-B_stream_f32 (Layer Stream)** | 0.886 | 0.062 | 3.191 | **2.8747** | **15.3×** | 2477.7 | 7401.7 |

**Winner:** **`T2-A_fp16`** (`0.0563 s` steady-state decode, `~2.2 s` cold-start total, `1726.2 MiB` peak VRAM, `2742.0 MiB` peak RSS).
