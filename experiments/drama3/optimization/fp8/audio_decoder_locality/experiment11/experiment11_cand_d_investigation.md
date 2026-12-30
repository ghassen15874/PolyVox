# Experiment 11 — Candidate D Investigation: Operator-Level Execution Optimization

**Scope & Isolation:** Strictly read-only investigation executed inside `experiments/optimization/audio_decoder_locality/experiment11/` via [exp11_cand_d_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_d_investigate.py) under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Preserves BF16 weights and semantics (no INT8/FP8/quantization); does not modify production code, baseline snapshots, or accepted Experiment 4B/6/9 engines; does not implement Candidate E or promote any optimization.

---

## 1. Dispatched CPU Kernel Audit (`i5-11320H`, `torch 2.6.0`, `oneDNN v3.5.3`, `oneMKL 2024.2`)

Observed directly via `ONEDNN_VERBOSE=1 MKL_VERBOSE=1` and `torch.profiler` (`[exp11_cand_d_investigation.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_d_investigation.json)`):

| Path | Phase | Actual Kernel Dispatched | Compilation / Preprocessing |
| --- | --- | --- | --- |
| **`D0_ref`** (`F.linear(x, w_nk)`) | **Decode (`S=1`)** | PyTorch ATen internal C++ AVX-512 `bfloat16` GEMV (`aten::t` → `aten::mm`; `ONEDNN_VERBOSE` & `MKL_VERBOSE` both unused/silent!) | `0.00 s` |
| **`D0_ref`** (`F.linear(x, w_nk)`) | **Prefill (`S=23`)** | **oneDNN `matmul` `gemm:jit:bf16`** (`isa: Intel AVX-512 with Intel DL Boost`, `wei_bf16::blocked:ba::f0`, `16.20 ms` verbose on `23×2048:2048×6144`) | `0.00 s` |
| **`D1_fused_w13`** (`L4` `[w1;w3]` `12288×2048`) | Both | Single `F.linear(ffn_in, w13)` → `.split([6144, 6144])` (`74` `aten::mm`/frame instead of `87`) | `0.076 s` |
| **`D2_mkldnn_prefill`** (`_linear_pointwise`) | **Prefill (`S=23`)** | **oneDNN `inner_product` `x64:gemm:jit`** (`wei_bf16::blocked:ab::f0`, `6.32 ms` verbose on `mb23ic2048oc6144`); decode stays `F.linear` | `0.499 s` (`_reorder_linear_weight`) |
| **`D3_inductor_linear`** (`torch.compile`) | Both | `TorchDynamo Cache Lookup` → `Torch-Compiled Region` → **`aten::mm`** (no custom CPU GEMV codegen for eager `F.linear`) | `1.25–2.27 s` (`swiglu`: `3.17 s`) |
| **`D4_avx512f_gemv`** (Custom C++/OpenMP) | **Decode (`S=1`)** | 4-row unrolled AVX-512F + FMA (`_mm512_slli_epi32` BF16→FP32, L1d-resident `xf[K]`, `#pragma omp parallel for`) via `g++ -O3 -mavx512f -mavx512bw -mfma -fopenmp` | `0.538 s` cold (`93 µs` warm `.so` load) |

---

## 2. Representative Shape Benchmarks (Prefill vs Decode Separated)

Measured in `--mode suite` (`150` runs/shape after warmup, `L0` weights):

### 2.1 Decode (`S = 1`, Mean / Min ms)

| Shape (`Layer 0`) | `D0_F_linear` | `D2_mkldnn_pointwise` | `D3_inductor_linear` | `D4_avx512f_gemv` | `D4` Single-Call vs `D0` |
| --- | ---: | ---: | ---: | ---: | --- |
| `wqkv [9216, 2048]` (`36 MiB`) | `1.506` / **`0.900`** | `3.074` / `1.460` | `1.701` / `1.017` | `1.581` / `0.959` | `bit=True` (`0.0`) |
| `w1 [6144, 2048]` (`24 MiB`) | `1.141` / `0.591` | `1.487` / `0.897` | `1.145` / `0.665` | `0.989` / **`0.551`** | `bit=True` (`0.0`) |
| `w2 [2048, 6144]` (`24 MiB`) | `0.990` / `0.576` | `1.620` / `0.983` | `1.147` / `0.665` | `1.033` / **`0.573`** | `bit=True` (`0.0`) |
| `eh_proj [2048, 4096]` (`16 MiB`) | `0.628` / `0.380` | `0.980` / `0.473` | `0.831` / `0.459` | `0.609` / **`0.268`** | `bit=True` (`0.0`) |
| `head [4096, 2048]` (`16 MiB`) | `0.673` / `0.374` | `0.820` / `0.436` | `0.790` / `0.469` | `0.566` / **`0.288`** | `bit=False` (`1e-4`–`2e-4`) |

- **FFN Gate + Up (`w1 + w3` paired `[12288, 2048]`):** `D0_sep_w1_w3` `2.050` (`min 1.275`) vs `D1_fused_w13_F_linear` `2.135` (`min 1.313`, `bit=True`, `0.0` diff; in audit run 1: `1.573` vs `2.016 ms`, `min 1.247` vs `1.250`) vs `D3b_inductor_swiglu` `2.187` (`min 1.331`, `max_abs = 0.50`, `rel_l2 = 0.00105`) vs `D4b_avx512f_w13_split` `1.538` (`min 1.246`, `bit=False`, `max_abs = 0.00195`).

### 2.2 Prefill (`S = 23`, Mean / Min ms)

| Shape | `D0_F_linear` (`matmul gemm:jit:bf16`) | `D2_mkldnn_pointwise` (`x64:gemm:jit`) | Speedup | Error vs `D0` |
| --- | ---: | ---: | ---: | --- |
| `prefill_wqkv_S23` (`[23, 2048]`) | `20.314` / `16.312` | **`8.592` / `7.529`** | **`2.36×` (`-11.7 ms`)** | `bit=False` (`max=0.0078`, `rel_l2=5e-6`) |
| `prefill_w1_S23` (`[23, 2048]`) | `9.630` / `7.280` | **`5.533` / `5.068`** | **`1.74×` (`-4.1 ms`)** | `bit=False` (`max=0.0078`, `rel_l2=4e-6`) |

---

## 3. Full AudioDecoder Trajectory Benchmarks & Numerical Parity (`11` Isolated Subprocesses)

Mirrored 2-round schedule (`1` warmup + `4` trajectories = `104` frames/subprocess) + full `27`-step parity against [exp11_standalone_golden.pt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_standalone_golden.pt):

| Variant | Prep / Compile (s) | Prefill Time (s) | End RSS (MiB) | Mean Other Cores | Traj Mean ± Std (ms) | Med / p95 / **Min** (ms) | Parity (`297`) | Max Abs Diff (`sh`/`mtp`/`log`) | Logit `rel_l2` / Min Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `D0_ref` | `0.00` | `0.902` | `2,826` | `1.00c` | `89.31 ± 27.92` | `88.46` / `124.32` / **`62.29`** | **`297/297`** | `0.0` / `0.0` / `0.0` | `0.0` / `1.0000` |
| **`D1_fused_w13`** | `0.08` | `0.751` | `3,451` *(+w13 copy)* | `0.40c` | `72.37 ± 11.61` | `65.43` / `91.00` / **`61.91`** | **`297/297`** | **`0.0` / `0.0` / `0.0`** | `0.0` / `1.0000` |
| `D2_mkldnn_prefill` | `0.50` | **`0.442`** (`2.0×`) | **`4,646`** (`+1.82 GiB`!) | `0.55c` | `74.44 ± 14.05` | `66.59` / `101.44` / `61.71` | `284/297` | `0.031` / `0.063` / `0.156` | `0.0036` / `0.99999` |
| `D3_inductor_linear` (`r1`) | `1.25` | `2.419` | `3,036` | `1.60c` | `109.75 ± 27.69` | `114.88` / `152.60` / `68.29` | **`297/297`** | `0.0` / `0.0` / `0.0` | `0.0` / `1.0000` |
| `D4_avx512f_gemv` | `0.54` / `0.00` | `0.697` | `2,825` | `0.79c` | `79.19 ± 21.00` | `66.71` / `115.55` / **`62.54`** | `285/297` | `0.031` / `0.209` / `1.219` | `0.0098` / `0.99960` |
| `D4b_avx512f_w13` | `0.11` | `1.066` | `3,448` | `1.99c` | `107.16 ± 33.25` | `109.56` / `166.15` / `64.02` | `285/297` | `0.031` / `0.209` / `1.219` | `0.0098` / `0.99960` |

### 3.1 Classification of Numerical Divergences
1. **`D1_fused_w13` & `D3_inductor_linear`: `0.0` (`297/297`, Bit-Exact):** `F.linear` splits output rows across threads with identical per-row `K`-reduction order, and Inductor lowers single `F.linear` back to `aten::mm`.
2. **`D2_mkldnn_prefill`: Kernel Backend + Accumulation Change (`284/297`, `max_abs_logit = 0.156`):** OneDNN `inner_product x64:gemm:jit` in `S=23` prefill (`blocked:ab` vs `blocked:ba` `matmul`) introduces `~0.0078` (`~1–2` BF16 ULP) shift into prefill `tower_kv`, shifting borderline discrete token selections in decode.
3. **`D4_avx512f_gemv` / `D4b`: Different SIMD Horizontal Reduction Order (`285/297`, `max_abs_logit = 1.219`):** Accumulating 16-wide `_mm512_fmadd_ps` lanes + `_mm512_reduce_add_ps` differs by `~1` BF16 ULP from ATen's internal `bfloat16` GEMV accumulator on rare outputs (cascading across `351` residual steps).
4. **`D3b_inductor_swiglu` (`isolated FFN`): `max_abs = 0.50`, `rel_l2 = 0.00105`:** Inductor C++ fused `silu * w3` changes intermediate rounding/math path.

---

## 4. Final Technical Conclusion & Recommendation

**Decision: REJECT Candidate D (`D1`–`D4b`) as a standalone BF16 decode optimization.**

1. **Physical DDR4 Bandwidth Wall Proven Across Independent Kernels:** Both PyTorch ATen's built-in `S=1` BF16 GEMV (`D0_ref`: `62.29 ms` min floor) and a hand-written 4-row-unrolled AVX-512F + FMA + OpenMP C++ GEMV (`D4_avx512f_gemv`: `62.54 ms` min floor) hit the exact same **`~33 GB/s` dual-channel DDR4 ceiling** when streaming `1,964 MiB` of BF16 weights per frame. Therefore, no BF16 GEMV kernel replacement can significantly lower the `~62 ms` decode floor.
2. **Variant-by-Variant Rejection Rationale:**
   - **`D2_mkldnn_prefill`:** Cuts one-time prefill by `-0.46 s` (`0.902 → 0.442 s`), **but** requires `+1.82 GiB` duplicated RAM (`4.65 GiB` RSS, risking OOM/kswapd alongside backbone/page-cache pressure) and breaks parity (`284/297`).
   - **`D3_inductor_linear`:** Wraps `aten::mm`, adds `1.25–2.27 s` compilation, and is slower (`109.75 ms` mean / `68.29 ms` min).
   - **`D4_avx512f_gemv` / `D4b`:** Zero decode speedup over `D0_ref` (`62.54` vs `62.29 ms` min) while breaking bit-exactness (`285/297`).
   - **`D1_fused_w13`:** Clean and bit-exact (`297/297`, `0.0` diff, zero extra RSS if using paired views like `L4`), **but** reduces the uncontested `~62 ms` decode floor by at most **`~0.38 ms/frame` (`61.91` vs `62.29 ms`, `0.6%`)**, far too small to produce a repeatable E2E gain above host variance (`±16–30 ms`).

*Stopped after the Candidate D investigation. Ready for your approval before proceeding to **Candidate E (Layer Execution & Memory Reuse)** or concluding Experiment 11.*
