# Experiment 11 — Final Consolidation Report: CPU BF16 AudioDecoder Architecture, Runtime & Locality

**Isolation & Production State:** All Experiment 11 benchmarks, micro-optimizations, and investigations remained **strictly isolated** inside `experiments/optimization/audio_decoder_locality/experiment11/`. Zero modifications were made to production inference ([inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py), [dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py)), baseline snapshots ([SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS)), or accepted optimization engines ([vram_expert_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py) Exp 4B, [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py) Exp 6 `CandidateCEngine`, [experiment9_dac_loader.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/experiment9_dac_loader.py) Exp 9 DAC loader). Consolidated machine-readable metrics reside in [experiment11_candidate_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_candidate_results.json).

---

## 1. Executive Summary & Final Candidate Disposition

Across the entire Experiment 11 investigation (`i5-11320H`, `torch 2.6.0+cu124`, `oneMKL 2024.2`, `oneDNN v3.5.3`, `avx512_bf16 = False`), the CPU BF16 AudioDecoder (`192` parameters = `2,332.27 MiB`; **`87` dense linear weights = `1,964.00 MiB`** streamed once per decode frame) is strictly bounded by a **physical dual-channel DDR4 bandwidth ceiling of `~33 GB/s` (`~61–62 ms/frame` uncontested standalone floor)** and an immutable length-13 sequential autoregressive layer chain (`4` shared + `9` MTP layers + `9` heads). Every linear matrix (`16–36 MiB`, `140 MiB/layer`) is `2×–4.5×` larger than the `8.00 MiB` shared L3 cache (`17.5×` per layer), preventing cross-layer or cross-frame weight cache reuse under `M=1` decoding.

| Candidate | Scope & Focus | Evaluation Type | Final Disposition | Production Promoted? | Key Technical Outcome |
| --- | --- | --- | --- | --- | --- |
| **Candidate A** | CPU Threading, Physical-Core Affinity & OpenMP Regime | Executed Sweeps + 9-Run E2E | **ACCEPTED** *(Exp 11 Runtime Regime)* | No *(retained in Exp 11 runtime config)* | `num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`: only `t=4` is bit-exact (`297/297`, `319/319`); cuts non-vol CSWs `-46.5%` E2E (`-64.0%` paired standalone). E2E AD mean (`93.06 ms`) is statistically tied with interleaved control (`91.40 ms`). |
| **Candidate C1** | RMSNorm `wf32` Caching (`C1-a`, `C1-b`) | Isolated Implementation + 3×3 Latin Square Micro & E2E | **REJECTED** | No | `C1-a` is bit-exact (`297/297`, `319/319`, `0.0` diff) and saves `-1.23 ms/f` RMSNorm / `-3.27 MiB/f` allocs, but E2E pooled 87-frame AD medians are identical (`79.30` vs `79.21 ms`). |
| **Candidate C2** | RoPE Reuse (`C2-a` / `S1` & `C2-b` / `S2–S4`) | Read-Only Investigation | **NOT PROMOTED** (`C2-a` bit-exact; `C2-b` **DEFERRED**) | No | **`C2-a` (`S1`)**: per-frame `(cos, sin)` reuse across 13 layers (`0 KiB` RAM) is bit-exact (`297/297`, `0.0` diff) with `-0.178 ms` isolated / `~0.536 ms/f` in-frame ceiling (`0.50%` of AD). **`C2-b`**: table (`1 MiB`) & slice-write apply variants deferred for cache/complexity reasons. |
| **Candidate C3** | GQA `repeat_interleave(8)` Elimination | Read-Only Investigation | **DEFERRED / NOT PROMOTED** | No | No bit-exact zero-copy GQA path in PyTorch 2.6 CPU (`A2` copies `8×`, `A1_enable_gqa` falls back to `_math` with `3.3–4.2×` allocs; `A3_decode_q_head_fold_sdpa` cuts decode `KV=24..48` attention `~8×` / `-89–94%` allocs, invalid in prefill, and breaks bit-exactness at `285/297` via 1-ULP Flash-Attn tiling shift). |
| **Candidate C4** | KV Cache Allocation Reduction (`torch.cat`) | Read-Only Investigation | **REJECTED** | No | Reference `torch.cat` takes only `0.401 ms/f` (`0.46%` of AD; `0 B` in prefill). `K2_prealloc_seqfirst_512` saves `0.012 ms/f` and `-0.93 MiB/f` decode while slowing prefill `2.1×` (`1.564 -> 3.260 ms`). |
| **Candidate B** | Weight Layout (`[N,K]` Arena, THP, `[K,N]`, MKLDNN, `w1+w3`) | Read-Only Investigation | **REJECTED** | No | Arena/THP (`L1`/`L1b`) matches `L0_ref` (`~61–62 ms` floor, Linux `khugepaged` already active); `L2` `[K,N]` & `L3` oneDNN regress `M=1` decode & break parity (`269/297`, `286/297`); `L4` (`[w1;w3]`) equals `L0_ref` floor (`61.47 ms`). |
| **Candidate D** | Operator-Level Execution (`D1` `w13`, `D2` MKLDNN prefill, `D3` Inductor, `D4` AVX-512F C++) | Read-Only Investigation | **REJECTED / CLOSED** | No | Custom AVX-512F+FMA+OpenMP GEMV (`D4`, `62.54 ms` min) hits the identical `~33 GB/s` DDR4 wall as native ATen (`D0_ref`, `62.29 ms` min) while breaking parity (`285/297`); `D2` adds `+1.82 GiB` RSS & fails parity (`284/297`); `D3` slower (`109.75 ms`); `D1` saves at most `~0.38 ms/f` at floor. |
| **Candidate E** | Layer Execution & Memory Reuse (`E1`–`E4b`) | Read-Only Investigation + Trajectory + 6-Run E2E | **REJECTED / CLOSED** | No | `E4b` cuts `torch.profiler` temp allocs `-47.6%` (`13.758 -> 7.213 MiB/f`) with bit-exact parity (`297/297`, `319/319`), but mirrored trajectories tie `E0_ref` (`89.14` vs `86.76 ms` mean; `~62 ms` min) and E2E AD medians tie (`107.78` vs `108.08 ms`). |

**Accepted Baseline State:** Production and Experiment 4B/6/9 files remain completely unmodified (`SHA256SUMS` all `OK`). Within Experiment 11, **only Candidate A's runtime execution configuration** (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`) is accepted; Candidates B, C1–C4, D, and E were investigation-only or rejected for promotion.

---

## 2. Reference Baseline & Architecture Audit

Recorded in [experiment11_architecture_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_architecture_audit.md) and [experiment11_baseline.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_baseline.json):

- **Model Inventory (`ram_dense`, `192` `torch.bfloat16` tensors = `2,332.27 MiB`):**
  - `87` dense linear weights = **`1,964.00 MiB`** (`100%` streamed per frame via `F.linear`/`aten::mm`; `13×` `wqkv [9216,2048]`, `26×` `eh_proj/wo [2048,4096]`, `26×` `w1/w3 [6144,2048]`, `13×` `w2 [2048,6144]`, `9×` `heads [4096,2048]`).
  - `1` global codebook embedding (`160.00 MiB`) + `13` per-layer embeddings (`208.00 MiB`, sparse 1-row reads) + `91` RMSNorm weights (`0.2666 MiB`).
- **Standalone Microbenchmark (`10×26 = 260` trajectory frames + `40` `S=16` calls):**
  - Parity: **`297 / 297`** exact against golden trace.
  - Trajectory latency: `mean = 87.64 ms`, `median = 99.21 ms`, `p95 = 110.12 ms`, `min = 61.78 ms`, `max = 136.03 ms`, `std = 18.80 ms` (BW: `23.50` mean / `20.76 GB/s` med).
  - Operator breakdown (`78` instrumented frames = `91.41 ms/f`): `87×` `F.linear` = **`77.23 ms/f` (`84.49%`)**; non-linear + Python/tensor overhead = **`14.18 ms/f` (`15.51%`)** (`91×` RMSNorm `7.02 ms`, `13×` RoPE `2.47 ms`, `13×` SDPA/GQA `2.31 ms`, `13×` emb `0.79 ms`, `13×` SwiGLU `0.55 ms`, `13×` KV `cat` `0.43 ms`, `9×` sampling `0.36 ms`, glue `0.25 ms`).
  - Profiler (`3` frames, `S=16`): `11.72 MiB/f` temporary allocations (`776` `empty_strided`, `737` `_to_copy`, `790` `copy_`, `859` `to`, `92` `cat`).
- **E2E Baseline (`CandidateCEngine + Exp 9 DAC`, `3` runs, `"Hello world!"`, `seed=42`):**
  - `319/319` tokens (`3/3`), WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
  - Prefill `16.24 ± 0.31 s`, Decode mean `731.78 ± 55.71 ms/f`, AudioDecoder **`103.11 ± 4.04 ms/f`** (`14.12%` of decode), Total runtime `40.86 ± 2.31 s`.

---

## 3. Consolidated Candidate Findings

### 3.1 Candidate A — CPU Threading, Core Pinning & OpenMP Regime (**Accepted Runtime Configuration**)
From [experiment11_candidate_a_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_candidate_a_report.md):
- **Explaining Baseline Skew (`87.64 ms` mean vs `99.21 ms` median):** Per-frame telemetry (`cpufreq` `3.7–4.3 GHz`, `66–81°C`, `/proc/stat`) proved a square-wave bimodal regime caused by host background processes (`+0.7` to `+3.7` logical CPUs) contending with unpinned SMT OpenMP threads across `87` barriers/frame: `>50%` of frames (`52.9% >= 90 ms`) fell into the contended mode (`98–118 ms`, `17–21 GB/s`) rather than the fast mode (`61.8–65.0 ms`, `32–33 GB/s`), pulling the median above the mean.
- **Controlled Sweeps (`19` isolated configs + `5` mirrored combined configs):**
  - *Threads (`1,2,3,4,6,8`):* **Only `num_threads=4`** preserved bit-exactness (`297/297`, `0.00000` diff); `t=1,2,3,6,8` shifted BF16 GEMV reduction (`275–289/297`, logit diff `0.156–1.398`), and `t=6,8` spiked non-voluntary CSWs (`1,099–4,953`).
  - *Topology Phys vs SMT:* Physical cores outperformed SMT by `+30.3%` (`t=2`), `+23.2%` (`t=3`), and `+15.7%` (`t=4`: `85.81` vs `99.29 ms`; non-vol CSW `144 -> 39`).
  - *OpenMP:* Default `libgomp` (`85.91 ms`) outperformed `PASSIVE` (`97.39 ms`), `GOMP_SPINCOUNT=0` (`108.16 ms`), `OMP_PROC_BIND=close` (`116.39 ms`), and `GOMP_SPINCOUNT=INFINITE` (`119.25 ms`).
  - *Mirrored Combined (`208` f):* `t4_phys_interop1` achieved `129.78 ms` mean / `117.71 ms` med / `62.53 ms` min and cut non-vol CSW `-64.0%` (`4,347 -> 1,565`), `297/297` exact.
- **Repeated E2E (`9` interleaved runs):**
  - `e2e_candA_phys_interop1` (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`): `319/319` tokens (`3/3`), exact WAV (`3/3`), non-vol CSW **`109.7` (`-46.5%` vs `205.0`)**, total decode `815.90 ± 45.15 ms/f` (`44.06 ± 2.67 s`), AudioDecoder **`93.06 ± 12.72 ms/f`** (best run `79.75 ms/f`) — **statistically tied on AD mean** with interleaved `e2e_baseline_ref` (`91.40 ± 11.86 ms/f`, `884.54 ± 244.58 ms` decode, `45.87 ± 9.30 s`), and faster/less noisy than per-frame scoped affinity (`99.66 ms/f`, `304.0` CSWs).

### 3.2 Candidate B — Weight Layout & Memory Access (**Rejected — Read-Only Investigation**)
From [experiment11_cand_b_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_b_investigation.md):
- Audited `87` BF16 linears (`1,964.00 MiB`; `87/87` 64B-aligned, `0/87` 4 KiB-aligned, `86/86` VA gaps, `0` hidden per-frame copies). Linux `khugepaged` already backs `~1.2–2.0 GiB` of `L0_ref` with 2 MiB THPs.
- Across `13` mirrored subprocesses: `L1_arena_4k` (`83.11 ± 15.52 ms`, `min 62.12`) and `L1b_arena_thp` (`83.40 ± 20.47 ms`, `min 61.06`) matched `L0_ref` (`83.59 ± 23.43 ms`, `min 61.79`; all `297/297`). `L2_transposed_kn` regressed decode (`93.14 ms`, `min 78.25`) and failed parity (`269/297`). `L3`/`L3b` (`mkldnn._linear_pointwise`) halved `S=23` prefill (`10.3 -> 5.0 ms`) **but** slowed `M=1` decode floor (`min 67.56–70.54 ms`) and broke parity (`286/297`, logit diff `1.31–1.43`). `L4_paired_w1_w3_views` preserved `297/297` (`0.0` diff) at the identical separate-`F.linear` ceiling (`61.47 ms` min).

### 3.3 Candidate C1 — Isolated RMSNorm Optimization (**Rejected for Promotion — Isolated Implementation Evaluated**)
From [experiment11_cand_c1_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_c1_report.md):
- Precomputing `wf32 = (1.0 + weight.float()).contiguous()` (`0.533 MiB`) in `C1-a` (`prew_fp32_inplace`) and `C1-b` (`f_rmsnorm_fp32_in`) inside [exp11_cand_c1.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_c1.py) passed all correctness gates (`297/297`, `0.0` diff everywhere including non-contiguous prefill, E2E `319/319`, exact WAV).
- **Standalone (`312` frames):** `C1-a` cut RMSNorm `6.04 -> 4.81 ms/f` (`-1.23 ms/f`, `-20.3%`) and temp allocations `11.72 -> 8.45 MiB/f` (`-27.9%`), moving trajectory mean `89.08 -> 86.67 ms`.
- **E2E Rejection (`87` frames × 3 runs):** Pooled 87-frame AD medians were indistinguishable (`79.21` `ref` vs `79.30` `C1-a` vs `79.14 ms` `C1-b`), and per-run means (`94.53 ± 15.93` vs `90.61 ± 18.73` vs `94.23 ± 29.33 ms/f`) fell well inside host contention variance.

### 3.4 Candidate C2 — CPU AudioDecoder RoPE Reuse (**Not Promoted: `C2-a` Bit-Exact; `C2-b` Deferred**)
From [experiment11_cand_c2_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_c2_investigation.md):
- Within `StandaloneAudioDecoderRef` (`104` frames, `full_frame_ms = 117.25 ms`), `13×` `_tower_rope` costs **`0.581 ms/f` (`0.50%`)**, while `13×` `apply_partial_rope_interleaved` costs **`2.512 ms/f` (`2.14%`)**.
- **`C2-a` (`S1` — Per-frame `(cos, sin)` reuse):** Computing `_tower_rope(positions)` once per call (`0 KiB` extra RAM) is **100% bit-exact (`297/297`, `0.0` diff)**, saves `-0.178 ms` (`-14.7%`) in isolated 13× loops (`1.215 -> 1.036 ms`), cuts `228` ATen calls/f, and has a theoretical in-frame upper bound of only `~0.536 ms/f` (`<0.08%` of E2E decode). Not promoted standalone due to sub-millisecond ceiling.
- **`C2-b` (Deferred):** Precomputed `4096`-pos table (`S2`: `1,024 KiB` approaching `1,280 KiB` L2, `p95=1.53 ms`, bounds logic) and slice-write `apply` (`S3`/`S4`: `0.976–1.048 ms` isolated, defensive `.clone()` required) were **deferred**.

### 3.5 Candidate C3 — GQA `repeat_interleave(8)` Elimination (**Deferred / Not Promoted — Read-Only Investigation**)
From [experiment11_cand_c3_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_c3_investigation.md):
- In-frame cost (`104` frames): `repeat_interleave(8)` (`1.358 ms/f`) + `SDPA` (`1.745 ms/f`) + reshape (`0.212 ms/f`, `0` hidden copies) = `3.315 ms/f` (`3.16%`).
- `A2_expand_reshape` still copies all `8×` bytes via `.reshape` (`0` alloc savings); `A1_enable_gqa` falls back to `_math` (`4.2×` prefill / `3.3×` decode allocs, `271/297` parity); `A4`/`A5` manual `bmm` break parity (`268/297`, `280/297`).
- `A3_decode_q_head_fold_sdpa` (`S_q=1` decode only; invalid for causal prefill) cuts `KV=24..48` attention `~8×` (`1.81 -> 0.21 ms`) and allocs `-89–94%` (`~1.5–3.1 ms/f` decode savings) **but fails strict bit-exactness (`285/297`, `max_abs_logits=1.265625`)** due to a `1` BF16 ULP (`1.91e-6`) CPU Flash-Attention `Seq_Q=8` vs `Seq_Q=1` SGEMM tiling shift at step 0 layer 2.

### 3.6 Candidate C4 — KV Cache Allocation Reduction (**Rejected — Read-Only Investigation**)
From [experiment11_cand_c4_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_c4_investigation.md):
- `K0_ref` `torch.cat` does not execute in prefill (`0.066 ms` view ops) and costs only `0.401 ms/f` (`0.46%` of AD, `~0.05%` of E2E decode) across `KV=24..50`.
- While all alternatives preserved `297/297` parity (`0.0` diff), `K2_prealloc_seqfirst_512` saved only `0.012 ms/f` (`0.389` vs `0.401 ms`) and `-0.93 MiB/f` (`14.85` vs `15.78 MiB/f`) at the cost of `13.0 MiB` static KV buffers and a **`2.1×` prefill regression (`1.564 -> 3.260 ms`)**; `K1`/`K3` regressed decode KV updates (`0.67–0.74 ms/f`).

### 3.7 Candidate D — Operator-Level Execution Optimization (**Rejected / Closed — Read-Only Investigation**)
From [experiment11_cand_d_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_d_investigation.md):
- **Dispatch Audit:** Decode `S=1` `F.linear` bypasses oneDNN/oneMKL and invokes ATen's internal AVX-512 BF16 GEMV; Prefill `S=23` uses oneDNN `matmul gemm:jit:bf16` (`20.31 ms` `wqkv`), whereas `mkldnn::_linear_pointwise` uses `inner_product x64:gemm:jit` (`8.59 ms` `wqkv`, `2.36×` faster). `torch.compile(..., backend="inductor")` merely wraps `aten::mm` (`1.25–2.27 s` compile).
- **Bandwidth Wall Proof (`11` subprocesses):** Native ATen `S=1` GEMV (`D0_ref`: `89.31 ms` mean, `62.29 ms` min, `297/297`) and a hand-written 4-row-unrolled AVX-512F+FMA+OpenMP C++ GEMV (`D4_avx512f_gemv`: `79.19 ms` mean, `62.54 ms` min, `285/297` due to SIMD reduction order) hit the identical `~33 GB/s` DDR4 floor. `D2_mkldnn_prefill` halved prefill (`0.902 -> 0.442 s`) but cost `+1.82 GiB` RSS (`4,646 MiB`) and broke parity (`284/297`). `D1_fused_w13` (`297/297`, `0.0` diff) trimmed only `~0.38 ms/f` at the `min` floor (`61.91` vs `62.29 ms`).

### 3.8 Candidate E — Layer Execution & Memory Reuse (**Rejected / Closed — Read-Only Investigation**)
From [experiment11_cand_e_investigation.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_cand_e_investigation.md):
- **Isolated Audit & Microbenchmarks:** `E4b_full_workspace_reuse` (`LayerDescriptor` hoisting + `LayerWorkspacePool` `3,750 KiB` + eager `sigmoid_(gate)` + reusable `5D` GQA scratch) cut temporary allocations **`-47.6%` (`13.758 -> 7.213 MiB/f`)** while preserving `297/297` (`0.0` diff) and appeared faster in non-mirrored Layer 0 (`11.357 -> 7.527 ms`) and `S=23` prefill (`1,045.8 -> 858.8 ms`) checks.
- **Mirrored Trajectory Separation (`12` subprocesses, `208` f/variant):** All six variants (`E0`–`E4b`) hit the identical `~61.6–62.2 ms` floor, with `E0_ref` achieving the lowest pooled mean (`86.76 ± 19.12 ms`, `med 98.93 ms`, `4` minor faults) vs `E4b_full_workspace_reuse` (`89.14 ± 18.97 ms`, `med 98.96 ms`, `344` minor faults) because explicit `.copy_()` workspace transfers added overhead over PyTorch's C10 CPU allocator.
- **E2E Verification (`6` interleaved runs, `CandidateCEngine + Exp 9 DAC`):** All 6 runs scored **`319/319` tokens** and exact WAV SHA256 (`4b53910a...`). E2E AudioDecoder medians (`108.08` `E0_ref` vs `107.78 ms` `E4b`) and minimums (`67.89` vs `68.09 ms`) were statistically tied (`E0_ref` won balanced R1 `94.76` vs `99.75 ms`).

---

## 4. Separation of Microbenchmark, Trajectory & E2E Evidence

| Optimization Mechanism | Isolated Microbenchmark Effect | Standalone Trajectory Impact | Real E2E Impact (`Candidate C + Exp 9`) |
| --- | --- | --- | --- |
| **Candidate A** (`t=4, interop=1, {0..3}`) | Cuts `S=16` & trajectory `nonvol_csw` `-64.0%`; phys > SMT `+15.7%–30.3%` | `141.7 -> 129.8 ms` mean, `140.7 -> 117.7 ms` med under high load | **`-46.5%` CSWs** (`109.7` vs `205.0`), best AD `79.75 ms/f`; mean tied (`93.06` vs `91.40 ms`) |
| **Candidate C1-a** (`wf32` RMSNorm) | `-1.23 ms/f` (`-20.3%`), `-3.27 MiB/f` allocs (`-27.9%`) | `-2.41 ms/f` mean (`89.1 -> 86.7 ms`), `-0.56 ms` med | **Zero E2E gain** (AD med `79.30` vs `79.21 ms`) |
| **Candidate C2-a (`S1`)** (RoPE reuse) | `-0.178 ms/f` (`-14.7%`), `~0.54 ms/f` in-frame ceiling | Not run (sub-ms ceiling) | *Unwarranted* (`<0.08%` of `~750 ms` decode) |
| **Candidate C3 (`A3`)** (`q_head` fold) | `-1.5–3.1 ms/f` decode (`8×` SDPA), breaks parity (`285/297`) | Not promoted (parity fail) | Not run (parity fail + `1.5–3.1 ms/f` < host noise) |
| **Candidate D** (`D1`/`D2`/`D3`/`D4`) | `D2` `2.4×` prefill; `D4` equals `D0` `~62 ms` floor, fails parity | `D0` `89.3`, `D1` `72.4` (`min 61.9`), `D4` `79.2` (`min 62.5`) | Not run (`D1` `-0.38 ms/f` at floor cannot move E2E) |
| **Candidate E** (`E4b` workspace) | `-47.6%` allocs (`13.8 -> 7.2 MiB/f`), non-mirrored `11.4 -> 7.5 ms` L0 | **Zero gain** (`89.14` vs `86.76 ms` `E0` mean; `min 62.2` vs `62.2 ms`) | **Zero E2E gain** (`107.78` vs `108.08 ms` AD med; `68.09` vs `67.89 ms` min) |

---

## 5. Repository Integrity & Generated Deliverables Checksums

- **Production & Baseline Files (`SHA256SUMS` — All `OK`):**
  - [dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py), [download_model.py](file:///home/kali/Desktop/Drama3-AirLLM/src/download_model.py), [inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py), [memory_monitor.py](file:///home/kali/Desktop/Drama3-AirLLM/src/memory_monitor.py), [model_inspector.py](file:///home/kali/Desktop/Drama3-AirLLM/src/model_inspector.py), [dac_codec_baseline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/dac_codec_baseline.py), [inference_baseline.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/inference_baseline.py): **all `OK`** (`sha256sum -c`).
  - Accepted Exp 4B/6/9 engines verified unchanged in [experiment11_candidate_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_candidate_results.json): `vram_expert_cache_engine.py` (`44e1e894...`), `exp6_sync_free_engines.py` (`02684aa5...`), `experiment9_dac_loader.py` (`440e318a...`).
- **New Consolidated Experiment 11 Deliverables:**
  - [experiment11_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_report.md)
  - [experiment11_candidate_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_candidate_results.json)

*Experiment 11 documentation and verification complete. Stopped and awaiting your approval.*
