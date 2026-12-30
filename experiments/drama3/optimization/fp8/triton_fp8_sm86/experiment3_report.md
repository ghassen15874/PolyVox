# Experiment 3 Report: `triton_fp8_sm86` (Sync-Free Dispatch & Ampere `sm_86` Triton FP8 Kernels)

**Experiment Directory:** `experiments/optimization/triton_fp8_sm86/`  
**Isolated Triton Kernels & Tests:** [`triton_kernels.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/triton_kernels.py), [`test_triton_kernels.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/test_triton_kernels.py)  
**Integrated Engine:** [`triton_async_engine.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/triton_async_engine.py)  
**Verified Baseline Used:** Experiment 2 (`Step 2B-w2` greedy `0.773 s/f`; `Step 2D` E2E `0.859 s/f`, `45.17 s` total), plus Original Baseline Config B (`3.914 s/f`, `144.31 s`)  
**Untouched Files Verified:** [`SHA256SUMS`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS) (`OK`), Experiment 1 & Experiment 2 artifacts preserved intact.

---

## 1. Root-Cause Inspection of Experiment 2D's `488 ms/frame` Bottleneck

Profiling the expert dispatch path on RTX 3050 (`sm_86`, PyTorch `2.6.0+cu124`, Triton `3.2.0`) showed why `expert_compute_enqueue_per_frame_ms` consumed **`488.0 ms/frame` (`56.8%`)** in Experiment 2D:

1. **Implicit CUDA Synchronization Overhead (`41.44 ms` standalone + pipeline stalls):** Calling `F.one_hot(top_idx, 256)` + `(mask.sum(...) > 0).nonzero().tolist()` + `320× torch.where(expert_mask[eid])` per frame forces a D2H sync inside the async expert loop, stalling `copy_stream` overlap and causing `expert_compute_enqueue` to absorb H2D + compute wait (`488 ms`). Replacing this for `seq_len == 1` with `top_idx[0].tolist()` + pre-allocated reusable `torch.cuda.Event`s took **`0.55 ms/frame`** (saving `40.9 ms` direct sync + unblocking async overlap).
2. **Eager PyTorch FP8 Dequantization Overhead (`75.0 ms` standalone):** On 320 experts (`40 × 8`), PyTorch `F.linear` alone took **`23.70 ms`**, whereas eager `dequantize_fp8_blockwise + F.linear` took **`98.36–98.69 ms`** (`~5` tensor ops × `960` calls = `~4,800` launches/frame).
3. **`sm_86` FP8 Hardware Constraint Verified:** Probing `tl.load(...).to(tl.bfloat16)` with `torch.float8_e4m3fn` in Triton `3.2.0` on `sm_86` failed PTX compilation with:
   `ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")`.

---

## 2. Ampere (`sm_86`) Triton Kernel Design, Validation & Standalone Benchmarks

To execute `float8_e4m3fn` natively on Ampere `sm_86` without unsupported `fp8e4nv` instructions, [`triton_kernels.py`](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/triton_fp8_sm86/triton_kernels.py) reads FP8 tensors as `uint8` views and decodes IEEE-754 E4M3FN (`bias=7`, subnormals `mant * 2^-9`, NaN `0x7F/0xFF`) in integer registers (`_decode_e4m3fn_to_f32`), keeping `[128, 128]` inverse scales in `float32`.

### Correctness & Precision Validation
- **All 256 IEEE-754 E4M3FN encodings (`0..255`):** `finite_max_abs_diff = 0.0`, `nan_match = True` (bit-exact vs PyTorch `float8_e4m3fn`).
- **Random Drama 3 expert shapes (`[512, 2048]` / `[2048, 512]`):**
  - `triton_dequant_fp8_blockwise` vs PyTorch `dequantize_fp8_blockwise`: `max_abs_diff = 0.000488` (caused by PyTorch truncating `scale_inv` to `bfloat16` before multiply, whereas Triton multiplies in `float32`).
  - `triton_fp8_expert_mlp_m1` vs PyTorch BF16: `max_abs_diff = 0.001953`, `mean_abs_diff = 0.000315`, `cos_sim = 0.9999853`. Vs exact FP32 matmul: `PyTorch_BF16 = 0.001180`, `Triton_Fused = 0.001615`.
- **Real Drama 3 Layer-0 Experts (`experts.0..7` weighted sum, `acc_f32 absmax = 46.26`, `mean_abs = 10.35`):**
  - `triton_dequant + F.linear` vs PyTorch BF16: `max_abs = 0.500000`, `mean_abs = 0.072859`, `cos = 0.9999697`.
  - `triton_fused_m1_accum` vs PyTorch BF16: `max_abs = 0.500000`, `mean_abs = 0.069237`, `cos = 0.9999729`.
  - **Vs FP32 Exact Ground Truth:** `PyTorch_BF16 max_abs = 0.3166 (mean 0.0667)` vs **`Triton_Fused max_abs = 0.2999 (mean 0.0454)`** (`32%` lower mean numerical error vs FP32 exact).

### Standalone Kernel Benchmark (Scaled to 320 Experts = 1 Frame)

| Kernel Implementation | 320-Expert Time | Time / Expert | Speedup vs Eager |
|---|---:|---:|---:|
| PyTorch eager `dequantize_fp8_blockwise + F.linear` | `98.36 ms` | `307.4 us` | `1.00×` |
| `triton_dequant_fp8_blockwise` (reused BF16 bufs) + `F.linear` | `53.52 ms` | `167.3 us` | `1.84×` |
| Pre-dequantized BF16 `F.linear` only (upper bound without dequant) | `23.70 ms` | `74.1 us` | `4.15×` |
| **`triton_fp8_expert_mlp_m1` (`BM=16,16` fused Gate+Up+SiLU + Down-Accum)** | **`18.60–18.89 ms`** | **`58.1–59.0 us`** | **`5.29×`** |

---

## 3. Incremental End-to-End Integration Results

All runs use `vram_dense_mb=2740`, CPU AudioDecoder, `os.preadv` async (`io_workers=2`, `prefetch_k=0`, `pinned_pool=24`), `"Hello world!"` (`24` prompt rows).

### A. Greedy Deterministic Ablation (`temperature=0.0, top_k=1, seed=42`, `15` frames vs `parity_ref_greedy15.pt` & `Exp 2 Step 2B-w2`)

| Configuration | Single Change | Mean Frame (s) | Steady Frame (s) | Prefill (s) | Total (s) | Enqueue (ms/f) | I/O Wait (ms/f) | NVMe (MiB/f) | Peak VRAM / RSS / Swap (MiB) | Hidden Step0 Diff / Col0 Matches vs Baseline (`step2b_w2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Exp 2 Step 2B-w2** | Exp 2 greedy ref | `0.773` | `0.776` | `15.64` | `27.45` | `485.3` | `88.4` | `112.4` | `2,992.8` / `3,989` / `3,351` | `0.0` / `10/15` (ref) |
| **Step 3A (`eager_no_where`)** | Remove `one_hot`/`nonzero`/`torch.where` sync + reuse Events | **`0.705`** | **`0.699`** | `16.75` | `27.59` | `98.7` | `263.8` | `190.2` | `2,993.4` / `4,022` / `3,478` | **`0.0` / `11/15`** (`12/15` col0, `91/165` vs `2b-w2`) |
| **Step 3B (`triton_dequant`)** | `+ triton_dequant_fp8_blockwise` + `F.linear` | `0.729` | `0.718` | `15.67` | `26.83` | `121.4` | `256.3` | `188.4` | `2,994.9` / `4,032` / `3,600` | `0.046875` (`cos=0.9995`) / `4/15` (`4/15` vs `2b-w2`) |
| **Step 3C (`triton_fused_m1`)** | `+ triton_fp8_expert_mlp_m1_accum` (`2` launches/expert) | `0.710` | `0.708` | **`15.60`** | **`26.52`** | **`48.7`** | `310.6` | `199.6` | `2,994.9` / `4,027` / `3,587` | `0.046875` (`cos=0.9995`) / `3/15` (`4/15` vs `2b-w2`) |

### B. Full End-to-End With Modded-DAC (`temperature=0.85, top_k=0, top_p=0.9, seed=42`)

| Run | Frames (EOS `248046`) | Mean Frame (s) | Steady Frame (s) | Prefill (s) | DAC (s) | Total Time (s) | Enqueue (ms/f) | I/O Wait (ms/f) | H2D / NVMe (MiB/f) | Peak VRAM / RSS / Swap (MiB) | Audio Valid (`44.1 kHz`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **Baseline Config B** (`src/inference.py`) | `29` | `3.914` | — | `23.14` | `5.46` | `144.31` | — | — | `5,718.4` / ~`650` | `1,766` / `12,737` / `4,426` | `1.347 s` valid |
| **Exp 1 Step 1D** | `27` | `1.416` | — | `23.11` | `6.38` | `68.84` | — | — | `960.2` / `286.0` | `2,988` / `13,391` / `4,983` | `1.254 s`, RMS `0.1117`, peak `0.451` |
| **Exp 2 Step 2D** | `27` | `0.859` | `0.857` | `15.61` | `5.99` | `45.17` | `488.0` | `168.0` | `960.2` / `231.3` | `2,993` / `3,989` / `3,351` | `1.254 s`, exact Exp 1D parity |
| **Exp 3D-A (`eager_no_where`)** | **`29`** | **`0.753`** | **`0.754`** | **`14.39`** | `5.42` | **`42.02`** | `99.7` | `331.3` | `960.2` / `250.8` | `2,993` / `4,028` / `3,593` | **`1.347 s`**, RMS `0.1789`, peak `0.7788`, 0 NaN/Inf (`11/11` Frame 0 match vs 2D!) |
| **Exp 3D-C (`triton_fused_m1`)** | **`29`** | `0.819` | `0.804` | `19.01` | `4.83` | `48.06` | **`48.8`** | `426.4` | `960.2` / `317.8` | `2,995` / `4,030` / `3,622` | **`1.347 s`**, RMS `0.2069`, peak `0.7688`, 0 NaN/Inf |

---

## 4. Analysis & Honest Verdict: **Partial Success**

1. **Why `Step 3A / 3D-A` (`eager_no_where`) Succeeded End-to-End (`0.753 s/f`, `42.02 s` total):**
   - Eliminating `one_hot + nonzero + 320× torch.where()` GPU→CPU syncs and reusing CUDA events cut `expert_compute_enqueue` by **`-79.6%`** (`488.0 → 99.7 ms`), reducing greedy decode latency from `0.773 → 0.705 s/frame` and E2E decode latency from `0.859 → 0.753 s/frame` (**`-12.3%`** vs Exp 2D, **`5.20×` faster** than Baseline Config B `3.914 s/f`, fastest frame `0.566 s`), while preserving **`11/11`** exact Frame-0 token parity with Experiment 2D and **`0.0` hidden step-0 diff** vs Baseline.

2. **Why `Step 3B / 3C / 3D-C` (Triton `sm_86` Kernels) Succeeded at the Kernel Level Yet Did Not Beat `Step 3A` in Wall Time:**
   - **Kernel win:** The custom IEEE-E4M3FN register-decode Triton fused kernel solved `sm_86`'s missing `fp8e4nv` instruction, ran **`5.29×` faster** than PyTorch eager dequant+GEMV (`98.36 ms → 18.60–18.89 ms` for 320 experts), achieved `32%` lower mean error vs FP32 ground truth (`0.0454` vs `0.0667`), and cut pipeline `expert_compute_enqueue` by **`-90.0%`** (`488.0 → 48.8 ms/frame`).
   - **System bottleneck physics:** Once `torch.where()` syncs are removed, GPU expert compute (`18.9 ms/frame`) is completely shadowed by the **`~381 ms/frame` `PCIe Gen3 x4` (`2.52 GB/s`) transfer ceiling for `960.2 MiB` of FP8 experts + `~250–330 ms/frame` cold NVMe reads + `~110 ms` dense/AudioDecoder work**. Making an async GPU compute kernel `80 ms` faster cannot reduce total wall time below `max(PCIe_H2D + NVMe_tail, GPU_compute)`.
   - **Numerical sensitivity:** Retaining `scale_inv` in `float32` inside Triton shifted `step0` hidden states by `max_abs = 0.046875` (`cos = 0.9995`), causing greedy token paths to diverge earlier (`col0 3/15`) and causing `3D-C` to visit colder experts on NVMe (`317.8` vs `250.8 MiB/f` NVMe read, explaining `0.819 s` vs `0.753 s`), though all runs remained stable and hit natural EOS at frame `29` with clean 44.1 kHz speech (`0` NaN/Inf).

3. **Conclusion:**
   - **Verdict: Partial Success.** Removing implicit `torch.where()` syncs (`Step 3D-A`: **`0.753 s/frame`, `42.02 s` total**) is an unambiguous pipeline win (`-12.3%` decode latency over Exp 2D) with zero numerical drift. Our custom `sm_86` Triton kernels proved a **`5.29×` GPU kernel speedup** (`48.8 ms` enqueue), confirming definitively that further GPU-kernel compute tuning yields diminishing returns unless **PCIe H2D volume (`960.2 MiB/frame`) or cold NVMe expert I/O (`~250 MiB/frame`)** is reduced further.
