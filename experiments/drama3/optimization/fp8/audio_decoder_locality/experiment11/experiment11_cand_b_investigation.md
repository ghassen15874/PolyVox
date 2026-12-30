# Experiment 11 — Candidate B Investigation: Weight Layout & Memory Access

**Scope & Isolation:** Strictly read-only investigation executed inside `experiments/optimization/audio_decoder_locality/experiment11/` via [exp11_cand_b_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_b_investigate.py) under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Zero optimizations implemented in production/accepted engines; no Candidate D operator changes or fused `w1+w3` execution implemented; baseline files, `src/inference.py`, `src/dac_codec.py`, and accepted Experiment 4B/6/9 engines untouched.

---

## 1. Audit of All `87` BF16 Linear Weight Tensors (`1,964.00 MiB`)

Measured live from `StandaloneAudioDecoderRef` ([exp11_cand_b_investigation.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_b_investigation.json)):

- **Composition (`87` tensors = `2,059,403,264 B` = `1,964.00 MiB`, all `torch.bfloat16`, `0` biases):**
  - `[2048, 4096]` (`16.0 MiB`): `26` tensors (`eh_proj`, `wo` × 13 layers)
  - `[9216, 2048]` (`36.0 MiB`): `13` tensors (`wqkv` × 13 layers)
  - `[6144, 2048]` (`24.0 MiB`): `26` tensors (`w1`, `w3` × 13 layers)
  - `[2048, 6144]` (`24.0 MiB`): `13` tensors (`w2` × 13 layers)
  - `[4096, 2048]` (`16.0 MiB`): `9` tensors (`heads` × 9 MTP layers)
- **Current Allocation & Alignment State (`L0_ref`):**
  - `87 / 87` tensors are contiguous (`stride = [K, 1]`, `storage_offset = 0`) and `64`-byte cache-line aligned.
  - **`0 / 87` are `4,096`-byte page aligned** and **`0 / 87` are `2 MiB` hugepage aligned** (individual `malloc`/anonymous `mmap` headers offset tensor `data_ptr()`).
  - **`86 / 86` non-zero virtual address gaps** between consecutive execution-order weights (`-1.31 GB` to `+1.90 GB`, `50` negative pointer jumps across shards `00014` and `00015`).
  - Note: `/proc/self/smaps` shows Linux `khugepaged` already backs up to `~2.0 GiB` of `L0_ref`'s large `16–36 MiB` anonymous buffers with transparent hugepages (`AnonHugePages = 2,097,152 KiB` observed in `r2`).

---

## 2. PyTorch 2.6 CPU Linear Kernel & Hidden-Copy Audit (`[1, 2048]` & `[23, 2048]` × `[6144, 2048]`)

| Path / Layout | Dispatched Kernel (`torch.profiler`) | ATen Calls / Call | Hidden Weight Copy / Reorder | Temp Output Alloc | `S=1` Profiler Self (ms) | `S=23` Profiler Self (ms) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `F.linear(x, w_nk)` (`L0`/`L1`/`L4`) | `aten::t` (view) → `aten::mm` (`transB=True`) | `9` | **None** (`0 B` weight copy) | `12 KiB` / `276 KiB` | **`0.980`** | `11.903` |
| `torch.mm(x, w_kn)` (`L2` `[K, N]`) | `aten::mm` (`transB=False`) | `5` | **None** | `12 KiB` / `276 KiB` | `1.558` (**`+59%` slower**) | `11.830` |
| `mkldnn._linear_pointwise` (`L3_bs1`) | `mkldnn::_linear_pointwise` | **`3`** | **None** (native blocked `(1,0)` pack) | `12 KiB` / `276 KiB` | `1.115` | **`6.062`** (**`1.96×` faster!**) |
| `mkldnn._linear_pointwise` (`L3b_bsNone`) | `mkldnn::_linear_pointwise` | **`3`** | **None** | `12 KiB` / `276 KiB` | `1.073` | **`6.031`** (**`1.97×` faster!**) |
| `mkl::_mkl_linear` | *Not supported for BF16* | — | — | — | `RuntimeError: weight dtype should be float` | — |

---

## 3. Alternative Layouts Compared (13 Isolated Subprocesses Under Candidate A Runtime)

2 mirrored rounds (`R1`: `L0 → L1 → L1b → L2 → L3 → L3b → L4`; `R2`: `L4 → L3 → L2 → L1b → L1 → L0`), `1` warmup + `4` trajectories (`104` frames/run) + `120` iterations per representative GEMV + full `27`-step parity:

### 3.1 Preprocessing, Persistent Memory, Trajectory Latency & Correctness

| Layout | Prep (s) | End RSS (MiB) | `AnonHugePages` End (KiB) | Mean Other Cores | Pooled Traj Mean ± Std (ms) | Med / p95 / **Min** (ms) | Parity (`297`) | Max Abs Diff (`sh`/`mtp`/`log`) | `Bit-Exact` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `L0_ref` (`[N, K]`, scattered) | `0.00` | `2,822` | `1,195,008` | `0.96c` | `83.59 ± 23.43` | `73.27` / `121.16` / **`61.79`** | **`297/297`** | `0.0` / `0.0` / `0.0` | **`True`** |
| `L1_arena_4k` (`[N, K]`, 4 KiB arena) | `0.78` | `2,813` | `1,233,920` | `1.05c` | `83.11 ± 15.52` | `80.58` / `106.98` / `62.12` | **`297/297`** | `0.0` / `0.0` / `0.0` | **`True`** |
| `L1b_arena_thp` (`2 MiB` `MADV_HUGEPAGE`) | `1.09` | `2,810` | `1,412,096` | `1.10c` | `83.40 ± 20.47` | `82.03` / `111.57` / **`61.06`** | **`297/297`** | `0.0` / `0.0` / `0.0` | **`True`** |
| `L2_transposed_kn` (`[K, N]`, `mm`) | `5.36` | `2,810` | `789,504` | `0.88c` | `93.14 ± 24.54` | `82.82` / `152.62` / **`78.25`** | `269/297` | `0.039` / `0.344` / **`1.594`** | `False` |
| `L3_mkldnn_bs1` (oneDNN packed) | `0.36` | `2,808` | `688,128` | `0.33c` | `75.86 ± 8.88` | `74.06` / `82.26` / **`70.54`** | `286/297` | `0.039` / `0.313` / **`1.314`** | `False` |
| `L3b_mkldnn_bsNone` (`r1` only) | `0.56` | `2,807` | `690,176` | `0.21c` | `70.02 ± 2.35` | `69.24` / `74.69` / **`67.56`** | `286/297` | `0.039` / `0.313` / **`1.426`** | `False` |
| `L4_paired_w1_w3_views` (`[w1;w3]` views) | `0.14` | `2,807` | `709,632` | `0.20c` | `64.06 ± 3.25` | `62.74` / `72.41` / **`61.47`** | **`297/297`** | `0.0` / `0.0` / `0.0` | **`True`** |

*(Important host-load control note: During `[7/13]` and `[8/13]` (`L4_paired_w1_w3_views`), external host activity dropped to `0.15–0.25` other cores, matching the uncontested DDR4 floor seen earlier; `L0`, `L1`, and `L1b` ran at `0.96–1.10c` and are statistically identical at `83.11–83.59 ms` mean and `61.06–62.12 ms` min. `L3_mkldnn` and `L2_transposed_kn` ran at low host load `0.21–0.37c` in `r1` yet remained slower than `L0`/`L4`'s `61.5–61.8 ms` floor!)*

### 3.2 Isolated Representative GEMV Minimums (Uncontested Ceiling, ms)

| Shape (Layer 0) | `L0_ref` | `L1_arena_4k` | `L1b_arena_thp` | `L2_transposed_kn` | `L3_mkldnn_bs1` | `L3b_mkldnn_bsNone` | `L4_paired_views` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wqkv [9216, 2048]` (`S=1`) | `0.877` | `0.869` | **`0.856`** | `1.082` (`+23%`) | `1.086` (`+24%`) | `1.148` (`+31%`) | `0.871` |
| `w1 [6144, 2048]` (`S=1`) | `0.567` | `0.567` | `0.557` | `0.593` | **`0.530`** | `0.573` | `0.566` |
| `w3 [6144, 2048]` (`S=1`) | `0.551` | `0.586` | `0.556` | `0.580` | **`0.532`** | `0.541` | `0.560` |
| `w2 [2048, 6144]` (`S=1`) | `0.553` | `0.566` | **`0.549`** | `0.638` | `0.671` | `0.533` | `0.548` |
| `eh_proj [2048, 4096]` (`S=1`) | `0.359` | **`0.342`** | `0.354` | `0.455` | `0.373` | `0.328` | `0.366` |
| `head [4096, 2048]` (`S=1`) | `0.338` | `0.360` | `0.356` | `0.381` | `0.286` | **`0.274`** | `0.352` |
| **`prefill w1 [6144, 2048]` (`S=23`)** | `7.412` | `7.227` | `6.926` | `7.478` | **`4.901`** | **`4.943`** | `8.609` |

*(Profiler memory allocations per frame stayed constant at `16.03 MiB/frame` across ALL layouts, confirming zero hidden per-frame weight copies in any tested path.)*

---

## 4. Technical Analysis & Final Recommendation

1. **Why Pure Weight Layout Changes Preserve the Same `~61–62 ms` Hardware Floor:**
   - Every `16–36 MiB` weight matrix is `2×–4.5×` larger than the 8 MiB L3 cache and scans `4,096–18,432` contiguous 4 KiB pages per `F.linear` call, where Linux already promotes large regions to `2 MiB` THPs (`1.2–2.0 GiB` in `L0_ref`). Consequently, `L1_arena_4k` (`83.11 ms`) and `L1b_arena_thp` (`83.40 ms`) match `L0_ref` (`83.59 ms`) within noise (`±0.5 ms`), confirming `L0_ref`'s scattered `malloc`s are **not** causing a measurable TLB/locality bottleneck.
2. **Why `L2_transposed_kn` (`[K, N]`) & `L3_mkldnn` (oneDNN packed) Fail for Decode:**
   - **`L2_transposed_kn`** (`[K, N]`) breaks cache-line contiguous `K`-dot-product scans at `M=1`, running slower (`78.25 ms` min vs `61.79 ms`, `5.36 s` prep) and diverging (`269/297` tokens, `min_cos = 0.986`, `logit diff 1.59`). **Reject.**
   - **`L3_mkldnn` (`_reorder_linear_weight` + `_linear_pointwise`)** halves prefill `S=23` latency (`10.3 → 5.0 ms`), **but slows decode `M=1` (`67.6–70.5 ms` min vs `61.8 ms`, `wqkv 1.09–1.15 vs 0.88 ms`)** and shifts BF16 accumulation order (`286/297` tokens, `logit diff 1.31–1.43`). **Reject for decode.** *(Only potentially interesting for prefill if ever warranted, though prefill Tower runs once vs `29–90` decode frames.)*
3. **Why `L4_paired_w1_w3_views` (`[w1; w3]`) Matters Only as Input Readiness for D/E:**
   - Storing `[w1; w3]` contiguously (`0.14 s` prep, zero extra steady-state RSS, `297/297` `0.0` diff) gives identical separate `F.linear` min ceilings (`61.47` vs `61.79 ms`). Its value is purely as **Candidate D / Candidate E preparation**: fusing `F.linear(ffn_in, w1)` and `F.linear(ffn_in, w3)` (`26 → 13` `aten::mm` barriers/frame) or evaluating custom `F.linear` / AVX-512 operator execution on `[N, K]`.

### Final Decision on Candidate B
**REJECT Candidate B (`L1`, `L1b`, `L2`, `L3`) for standalone implementation.** Existing contiguous row-major `[N, K]` layout (`L0_ref` with `F.linear`) is already optimal for CPU `M=1` BF16 `aten::mm` bandwidth streaming (`~33 GB/s` uncontested ceiling at `61.5 ms`), and layout-only changes cannot deliver a repeatable E2E gain.

*Recommended next step (awaiting approval): Proceed to **Candidate D (Operator-Level `aten::mm`/`F.linear` Execution Investigation)** and/or **Candidate E (`w1+w3` paired/layer execution reuse)**.*
