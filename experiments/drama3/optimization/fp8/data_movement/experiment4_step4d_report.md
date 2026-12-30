# Experiment 4 — Step 4D Report: Shallow Dense-Layer CPU Displacement (`Fiddler`-style Hybrid) + Expanded VRAM Expert Cache

## 1. Objective & Hypothesis

Test whether displacing the first `K` shallow dense backbone layers' large `BF16` linear weights (`linear_attn.in_proj_{qkv,z,b,a}`, `linear_attn.out_proj`, `self_attn.{q,k,v,o}_proj`, `mlp.shared_expert.{gate,up,down}_proj`, `mlp.shared_expert_gate`, `mlp.gate`) from VRAM to CPU RAM—computing them on CPU (`36.3 GB/s` `BF16` GEMV on Intel Core i5-11320H) while keeping tiny recurrent/conv/KV/norm states on GPU and issuing expert `os.preadv()` misses overlapped with CPU `shared_expert`—frees enough VRAM to expand the **Adaptive Global LFU** expert cache (`cap=160` -> `340` / `520`) and reduce decode frame latency below **Step 4B (`adaptive_lfu cap=160`)**, while preserving `< 3.70 GiB` (`3,788.8 MiB`) reserved VRAM, zero swap growth, and output parity.

- **Implementation:** [step4d_dense_displacement_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4d_dense_displacement_engine.py) (`DenseDisplacedVramCacheEngine`, built cleanly on `VramCachedAsyncDrama3Engine`).
- **Original baseline integrity (`SHA256SUMS`):** Verified `OK` before and after Step 4D (`src/inference.py` and baseline snapshot untouched).

---

## 2. VRAM Displacement Capacity Verification

Freeing the 14 large `BF16` projection tensors in shallow layers `0..K-1` (`~68.2 MiB/layer`) while keeping all recurrent/KV/norm/conv1d tensors on GPU expands the Adaptive LFU expert cache pool (`3.001 MiB/expert`):

| Config | Displaced Layers (`0..K-1`) | Resident GPU Dense (`MiB`) | Resident RAM Dense (`MiB`) | Expert Cache Cap | Cache Pool (`MiB`) | Peak AR VRAM Alloc (`MiB`) | Peak AR VRAM Reserved (`MiB`) | Hard Limit (`3,788.8 MiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Step 4B-160** (Control) | `0` | `2,729.9` | `2,332.3` | `160` | `480.1` | `3,477.2` | `3,514.0` | Pass |
| **Step 4D-K8** | `8` (`0..7`) | `2,184.3` | `2,877.9` | `340` | `1,020.2` | `3,471.8` | `3,502.0` | Pass |
| **Step 4D-K16** | `16` (`0..15`) | `1,638.8` | `3,423.5` | `520` | `1,560.4` | `3,466.4` | `3,504.0` | Pass |

During `seq_len > 1` Prefill, displaced linear weights were streamed temporarily on demand (`_run_prefill_displaced_layer`) without pinning in VRAM, followed by `torch.cuda.empty_cache()`, keeping post-prefill reserved VRAM at `3,498–3,504 MiB`.

---

## 3. Benchmark Results

### 3.1 90-Frame Long Trace (`seed=42`, `temperature=0.85`, `top_p=0.9`, `--skip-vocoder`)

| Metric | Original Baseline Config B (`K=0`, E2E ref) | Step 3D-A (`eager_no_where`, E2E ref) | Step 4B-160 (`cap=160`, Control) | **Step 4D-K8** (`K=8, cap=340`) | **Step 4D-K16** (`K=16, cap=520`) |
| --- | --- | --- | --- | --- | --- |
| Generated Frames | — | — | `90` | `90` | `90` |
| Prefill Time (`s`) | — | — | `23.71` | `26.00` | `24.20` |
| Decode Wall Time (`s`) | — | — | **`70.23`** | `76.64` | `70.37` |
| **Mean Frame Time (`s/f`)** | — | — | **`0.7792`** | `0.8506` (`+9.2%`) | `0.7808` (`+0.2%`) |
| Steady Frame Time (`s/f`) | — | — | **`0.7790`** | `0.8494` | `0.7784` |
| Total Time (`s`) | — | — | **`94.17`** | `102.88` | `94.83` |
| Decode Cache Hit Rate | `0.00%` | `0.00%` | `19.13%` | `28.44%` | **`34.52%`** |
| PCIe H2D (`MiB/frame`) | `960.2` (1D/2D/3D) | `960.2` | `776.6` | `687.1` (`-89.5`) | **`628.8`** (`-147.8`) |
| Actual NVMe Read (`MiB/frame`) | — | — | **`345.9`** | `459.3` (`+113.4`) | `384.0` (`+38.1`) |
| CPU Dense Compute (`ms/f`) | `~0` | `~0` | `~0` | `28.5` | `55.2` |
| Expert IO Wait (`ms/f`) | — | — | `390.0` | `493.1` | `388.6` |
| `preadv` Worker Sum (`ms/f`) | — | — | — | `401.2` | `549.5` |
| Expert Compute Enqueue (`ms/f`) | — | — | `101.9` | `105.0` | `116.6` |
| Process RSS Peak (`MiB`) | — | — | **`4,054.3`** | `4,594.2` | `5,140.6` |
| End OS Page Cache (`MiB`) | — | — | **`9,525.3`** | `7,487.3` | `8,223.1` |
| Peak Swap Used (`MiB`) | — | — | `3,507.2` | `3,470.8` | `3,466.0` |
| Avg CPU Util (`%`) | — | — | `22.9%` | `29.8%` | `35.1%` |

### 3.2 End-to-End `"Hello world!"` + Modded-DAC 44.1 kHz (`seed=42`, `temperature=0.85`, `top_p=0.9`)

| Metric | Original Baseline Config B (`src/inference.py`) | Step 3D-A (`eager_no_where`) | Step 4B-160 R1 | Step 4B-160 R2 | **Step 4D-K8** (`K=8, cap=340`) | **Step 4D-K16** (`K=16, cap=520`) |
| --- | --- | --- | --- | --- | --- | --- |
| Generated Frames (EOS `248046`) | `29` | `29` | `29` | `29` | `26` | `24` |
| Audio Duration (`s`) | `1.347` | `1.347` | `1.347` | `1.347` | `1.207` | `1.115` |
| Prefill Time (`s`) | `23.14` | `14.51` | `14.71` | `15.82` | `18.62` | `17.43` |
| **Mean Frame Time (`s/f`)** | `3.914` | `0.753` | **`0.6983`** | `0.7590` | `0.7901` | `0.8005` |
| Steady Frame Time (`s/f`) | — | — | **`0.6951`** | `0.7529` | `0.7770` | `0.7911` |
| Modded-DAC Time (`s`) | `5.46` | `~4.3` | `4.03` | `4.36` | `4.46` | `4.30` |
| Total Time (`s`) | `144.31` | `42.02` | **`39.37`** | `42.67` | `44.10` | `41.38` |
| Decode Cache Hit Rate | `0.00%` | `0.00%` | `18.77%` | `18.77%` | `28.77%` | **`36.02%`** |
| PCIe H2D (`MiB/frame`) | `960.2` | `960.2` | `780.0` | `780.0` | `683.9` | **`614.4`** |
| Actual NVMe Read (`MiB/frame`) | — | — | `325.4` | **`321.7`** | `338.2` | `360.2` |
| CPU Dense Compute (`ms/f`) | `~0` | `~0` | `~0` | `~0` | `34.7` | `62.5` |
| Peak AR VRAM Reserved (`MiB`) | `1,766.3` | `3,514.0` | `3,512.0` | `3,512.0` | `3,498.0` | `3,500.0` |
| WAV Valid (44.1 kHz, no NaN/Inf) | Yes | Yes | Yes (`RMS=0.1789`) | Yes (`RMS=0.1789`) | Yes (`RMS=0.1080`) | Yes (`RMS=0.1459`) |

---

## 4. Numerical Equivalence & Parity Analysis

When comparing stochastic runs (`temperature=0.85, top_p=0.9`) against the GPU `K=0` reference (`step4a_long90.frames.pt` and `step4b_160_hello.frames.pt`), both `Step 4D-K8` and `Step 4D-K16` diverged after Frame 0 (`exact_col0_token_matches = 1/90` on 90f; `2/26` and `1/24` on E2E).

To verify whether this divergence came from an implementation error or normal `bfloat16` CPU-vs-CUDA floating-point reduction differences, we ran a direct hidden-state and greedy-decoding equivalence probe (`K=0` vs `K=8` vs `K=16` on `"Hello world!"`, `temperature=0.0`):

| Engine | Prefill `h` `cos_sim` | Prefill `h` `max_abs_diff` | Greedy Frame 0 Match | Decode Frame 1 `h` `cos_sim` | Decode Frame 1 `max_abs` / `mean_abs` | Greedy Frame 1 Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Step 4D-K8** (`cpu_dense_layers=8`) | `1.000000` | `0.00000` | `11 / 11` | `0.999941` | `0.06250` / `0.003547` | `9 / 11` |
| **Step 4D-K16** (`cpu_dense_layers=16`) | `1.000000` | `0.00000` | `11 / 11` | `0.999937` | `0.06250` / `0.003617` | `9 / 11` |

- Prefill (`seq_len > 1` on GPU) is **bit-exact** (`max_abs_diff = 0.00000`, `11/11` tokens).
- During decode (`seq_len == 1`), executing `BF16` GEMVs via CPU AVX2 (`F.linear`) instead of CUDA cuBLAS introduces `mean_abs = 0.0035–0.0036` ULP rounding differences (`cos_sim = 0.99994`). Under `temperature=0.85`, that micro-perturbation flips an early sampled token and shifts the autoregressive trajectory (still producing valid 44.1 kHz audio with clean natural EOS).

---

## 5. Why Higher Cache Hits (`34.5%–36.0%`) Did Not Beat Step 4B-160

Step 4D achieved its simulated cache hit and PCIe goals almost to the digit (`28.44%` and `34.52%` actual hits on 90f vs `28.88%` and `35.47%` simulated, cutting H2D from `776.6 MiB/f` down to `628.8 MiB/f`). Yet end-to-end decode frame latency did not improve (`0.8506 s/f` for `K=8`, `0.7808 s/f` for `K=16`, and `0.7901–0.8005 s/f` E2E vs `0.7792 s/f` and `0.6983–0.7590 s/f` for `Step 4B-160`). Three hardware bottlenecks offset the PCIe savings:

1. **CPU compute & GPU↔CPU sync overhead eats the PCIe gain:** Saving `147.8 MiB/f` over PCIe Gen3 x4 (`2.52 GB/s`) saves at most `~58.6 ms/f` of theoretical H2D time (less when overlapped). In exchange, CPU `BF16` dense compute adds **`55.2–62.5 ms/f`** directly, plus per-layer GPU↔CPU activation transfers and synchronization barriers (`x.cpu()` / `.to(device)`).
2. **CPU RAM RSS vs. Linux Page Cache zero-sum squeeze:** Displacing `8`–`16` dense layers into CPU RAM increased process RSS from `4,054 MiB` (`Step 4B`) to `4,594 MiB` (`K=8`) and `5,141 MiB` (`K=16`), shrinking available Linux OS page cache (`end_os_cached_mib` dropped from `9,525 MiB` to `7,487–8,223 MiB`). Because the NVMe drive (`~1.5 GB/s`) is slower than PCIe H2D from warm RAM (`2.52 GB/s`), the resulting increase in cold NVMe reads (`345.9 MiB/f` -> `459.3 MiB/f` on `K=8`, `384.0 MiB/f` on `K=16`; `321.7–325.4` -> `338.2–360.2 MiB/f` on E2E) erased the H2D gain.
3. **4C/8T CPU contention with `os.preadv` workers:** Running heavy OpenMP `BF16` GEMVs alongside 2 background `os.preadv` threads raised average CPU usage from `22.9%` to `35.1%–37.8%` and pushed `preadv_worker_sum_per_frame_ms` to `549.5–554.2 ms/f`.

---

## 6. Verdict

- **Step 4D (`Fiddler`-style dense displacement to CPU RAM) is REJECTED** for the winning Drama 3 RTX 3050 4GB pipeline.
- **Step 4B-160 (`adaptive_lfu cap=160` in `vram_expert_cache_engine.py`, keeping all 40 dense backbone layers VRAM-resident)** remains the fastest verified configuration on this machine:
  - `90`-frame trace: **`0.7792 s/frame`** mean (`70.23 s` decode, `94.17 s` total), exact `990/990` codebook parity vs `Step 3D-A`, `3,514.0 MiB` peak VRAM reserved, `9,525 MiB` OS page cache preserved.
  - `"Hello world!"` E2E: **`0.6983–0.7590 s/frame`** (`39.37–42.67 s` total, `319/319` exact codebook parity + bit-exact WAV).
