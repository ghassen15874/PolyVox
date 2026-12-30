# Experiment 11 — Candidate E Investigation: Layer Execution & Memory Reuse

**Scope & Isolation:** Strictly read-only investigation executed inside `experiments/optimization/audio_decoder_locality/experiment11/` via [exp11_cand_e_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_e_investigate.py) under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Preserves exact BF16 semantics (`297/297` standalone parity, `0.0` tensor diff, `319/319` E2E parity, byte-identical WAV) and keeps C1 (RMSNorm), C2 (RoPE), C3 (`expand`/GQA elimination), C4 (KV-cache `torch.cat` replacement), Candidate B, and Candidate D (`D1`–`D4b`) excluded.

---

## 1. Autoregressive Layer Dependency & Cache-Reuse Constraints

1. **Immutable Serial Layer Chain:**
   - **Decode (`S=1`):** Shared layers `0 -> 1 -> 2 -> 3` chain sequentially through `hidden_states`; MTP layers `0..8` chain sequentially through *both* `hidden_states` and sampled discrete tokens `codes[r]` emitted after `audio_decoder_mtp.heads.{r}`! Reordering or paralleling across layers violates the autoregressive dependency DAG.
   - **Cross-Frame Batching Blocked:** Each decode frame `t` depends on frame `t-1` passing through the 40-layer GPU/offloaded Backbone first; prompt `prefill_tower` (`S=23`) already batches all prompt positions `[23, 2048]` across the 13 layers.
   - **Physical Weight Reuse Ceiling:** Each dense linear tensor is `16–36 MiB` (`2.0×–4.5×` the `8.00 MiB` LLC; `140 MiB` per layer = `17.5×` LLC). Reusing intermediate activations in L1d/L2/L3 cannot avoid streaming `1,964 MiB/frame` of weights from DDR4 (`~62 ms` physical bandwidth floor at `~33 GB/s`).
2. **Candidate E Variants Evaluated Independently:**
   - **`E0_ref`:** Reference execution (`StandaloneAudioDecoderRef` / `CandidateCEngine`).
   - **`E1_layer_desc_hoist`:** One-time `LayerDescriptor` tuple binding (`0.27 ms` prep), eliminating `~195` f-string/dict lookups and `87` `.t()` view constructions per frame.
   - **`E2_activation_workspace`:** `E1` + preallocated `LayerWorkspacePool` (`74 KiB` decode, resizing to `1,702 KiB` when shared with `S=23` prefill) using `torch.mm(..., out=...)`, `eh_in` slice writes (eliminating `13` `eh_proj` `torch.cat` calls), and in-place `silu(inplace=True)` / `mul_` / `sigmoid_` / `add_` residual reuse.
   - **`E3_intra_layer_reorg`:** `E2` + eager `torch.sigmoid_(gate)` immediately after `wqkv` while `qkv_buf` is still hot in L1d before attention/SDPA.
   - **`E4_gqa_scratch_only`:** `E1` + reusable flat `k_rep_flat`/`v_rep_flat` scratch pool (`2,048 KiB` for `max_kv=128`) populated via `5D` view `copy_` (keeping the physical 8× GQA copy and contiguous SDPA inputs identical to `repeat_interleave(8)`).
   - **`E4b_full_workspace_reuse`:** Combines `E2 + E3 + E4` (`3,750 KiB` total pool after `S=23` prefill).

---

## 2. Stage 1 Audit: Allocations, Copies & Isolated Microbenchmarks

Measured via `torch.profiler(profile_memory=True)` (`S=1`, `KV len = 24`, 3 frames pooled) and isolated loops in [audit.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/candE_runs/audit.json):

### 2.1 Per-Frame Allocation & Copy Reduction (`S = 1`, `KV = 24`)

| Variant | Pool Size (`KiB`) | Total Alloc (`MiB/f`) | Δ vs `E0` | ATen Calls / Frame | `aten::empty` (`KiB` / cnt) | `empty_strided` (`KiB` / cnt) | `aten::cat` (`KiB` / cnt) | `aten::mm` (`KiB`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_ref` | `0.0` | `13.758` | `—` | `9,092.0` | `5,265` (`98`) | `3,362` (`776`) | `930` (`92`) | `774` |
| `E1_layer_desc_hoist` | `0.0` | `13.757` | `0.0%` | `8,667.3` | `5,265` (`98`) | `3,293` (`776`) | `930` (`92`) | `774` |
| `E2_activation_workspace` | `1,702.0` | `12.291` | `-10.7%` | `8,809.3` | `5,265` (`98`) | `3,341` (`776`) | `826` (`79`) | **`0`** |
| `E3_intra_layer_reorg` | `1,702.0` | `12.291` | `-10.7%` | `8,818.7` | `5,265` (`98`) | `3,295` (`776`) | `826` (`79`) | **`0`** |
| `E4_gqa_scratch_only` | `2,048.0` | **`8.679`** | **`-36.9%`** | `8,588.0` | **`65` (`72`)** | `3,288` (`776`) | `930` (`92`) | `774` |
| `E4b_full_workspace_reuse` | `3,750.0` | **`7.213`** | **`-47.6%`** | `8,737.3` | **`65` (`72`)** | `3,326` (`776`) | `826` (`79`) | **`0`** |

- Dynamic memory allocations drop by **`-6.545 MiB/frame` (`-47.6%`)** in `E4b_full_workspace_reuse`: `E4` eliminates `5,200 KiB/frame` (`-98.8%` of `aten::empty`) from `repeat_interleave`, and `E2` eliminates all `774 KiB` of `aten::mm` outputs plus `104 KiB` (`13×` `eh_proj` `torch.cat`), `156 KiB` (`silu`), and `104 KiB` (`sigmoid`).
- The remaining `7.213 MiB/frame` (`776` `empty_strided`, `737` `_to_copy`, `79` `cat`) originates from `rms_norm_zero_centered` (C1), RoPE (C2), and KV-cache `torch.cat` (C4), which were intentionally excluded.

### 2.2 Isolated Single-Layer (`S=1`) and Isolated Prefill (`S=23`) Microbenchmarks

| Variant | Isolated Layer 0 (`S=1`, 150 reps) Mean / Med / Min (ms) | Layer 0 Parity | Isolated Prefill (`S=23`, 15 reps) Mean / Med / Min (ms) | Prefill KV Max Diff (`K`/`V`) |
| --- | ---: | --- | ---: | --- |
| `E0_ref` | `11.357` / `10.574` / `7.326` | `bit=True (0.0)` | `1,045.80` / `1,059.87` / `813.87` | `0.0` / `0.0` (`bit=True`) |
| `E1_layer_desc_hoist` | `8.594` / `7.306` / `4.494` | `bit=True (0.0)` | `912.96` / `939.56` / `703.20` | `0.0` / `0.0` (`bit=True`) |
| `E2_activation_workspace` | `6.250` / `6.806` / `4.430` | `bit=True (0.0)` | `998.87` / `1,012.61` / `696.95` | `0.0` / `0.0` (`bit=True`) |
| `E3_intra_layer_reorg` | `8.074` / `7.637` / `5.224` | `bit=True (0.0)` | `865.67` / `841.80` / `669.27` | `0.0` / `0.0` (`bit=True`) |
| `E4_gqa_scratch_only` | `7.193` / `6.979` / `6.462` | `bit=True (0.0)` | `847.91` / `829.88` / `675.01` | `0.0` / `0.0` (`bit=True`) |
| `E4b_full_workspace_reuse` | `7.527` / `7.059` / `5.958` | `bit=True (0.0)` | `858.76` / `860.94` / `708.03` | `0.0` / `0.0` (`bit=True`) |

*(Note: Sequential execution order in Stage 1 placed `E0_ref` first and favored warmed allocator/clock states in subsequent microbenchmarks; Stage 2 & Stage 3 below eliminate that bias via mirrored/interleaved fresh subprocesses.)*

---

## 3. Stage 2: Full AudioDecoder Trajectory Results (`12` Mirrored Subprocesses)

Mirrored 2-round schedule (`E0..E4b` in Round 1, `E4b..E0` in Round 2; `208` real trajectory frames per variant) + full `27`-step parity against [exp11_standalone_golden.pt](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_standalone_golden.pt) recorded in [exp11_cand_e_investigation.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_cand_e_investigation.json):

| Variant | Prefill (s) | RSS (MiB) | Minor Faults | Non-Vol CSW | CPU MHz | Other Host Cores | Traj Mean ± Std (ms) | Med / p95 / **Min** (ms) | Parity (`297`) / Max Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E0_ref` | `0.724` | `2,824` | `4` | `138` | `4,201` | `0.77c` | **`86.76 ± 19.12`** | `98.93 / 110.83 / 62.17` | `297/297` (`0.0`, `bit=True`) |
| `E1_layer_desc_hoist` | `0.888` | `2,824` | `3` | `201` | `4,130` | `0.80c` | `86.77 ± 18.90` | `98.70 / 110.12 / 61.59` | `297/297` (`0.0`, `bit=True`) |
| `E2_activation_workspace` | `0.791` | `2,824` | `348` | `156` | `4,132` | `1.02c` | `92.46 ± 20.38` | `100.36 / 117.50 / 62.10` | `297/297` (`0.0`, `bit=True`) |
| `E3_intra_layer_reorg` | `0.845` | `2,823` | `200` | `194` | `4,105` | `1.02c` | `91.95 ± 21.92` | `100.07 / 120.98 / 62.23` | `297/297` (`0.0`, `bit=True`) |
| `E4_gqa_scratch_only` | `0.964` | `2,826` | `3` | `148` | `4,147` | `0.81c` | `87.68 ± 18.17` | `98.80 / 110.17 / 61.66` | `297/297` (`0.0`, `bit=True`) |
| `E4b_full_workspace_reuse` | `0.985` | `2,825` | `344` | `132` | `4,143` | `0.87c` | `89.14 ± 18.97` | `98.96 / 112.24 / 62.24` | `297/297` (`0.0`, `bit=True`) |

**Key Trajectory Observation (Microbenchmark vs Trajectory Separation):**
1. The isolated `S=1` / `S=23` microbenchmark improvements completely vanish in mirrored trajectory runs: all six variants share virtually identical medians (`98.70–100.36 ms`) and `min` floors (`61.59–62.24 ms`), and `E0_ref` achieves the lowest pooled mean (`86.76 ms`).
2. `E2_activation_workspace`, `E3_intra_layer_reorg`, and `E4b_full_workspace_reuse` increase mean trajectory time by `+2.4` to `+5.7 ms/f` due to extra explicit `.copy_()` materialization into `h_ping`/`eh_in` (`39` extra `copy_` calls/frame) and higher first-touch minor page faults (`200–348` vs `3–4`), whereas PyTorch's C10 CPU allocator already recycles small intermediate buffers efficiently.

---

## 4. Stage 3: End-to-End Verification (`CandidateCEngine` + `Experiment 9` DAC, 3 Interleaved Rounds)

Each subprocess ran `"Hello world!"`, `seed=42`, against unmodified [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py) + [experiment9_dac_loader.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/experiment9_dac_loader.py) (`29` generated frames/run):

| Variant / Round | Prefill (s) | AD Mean (ms/f) | AD Med (ms/f) | AD Min (ms/f) | Total Decode (ms/f) | NVMe (MiB/f) | Other Cores | End RSS (MiB) | Tokens / WAV SHA256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E0_ref` R1 | `17.58` | `94.76` | `105.41` | `68.29` | `1,020.42` | `613.2` | `0.62c` | `4,047.1` | `319/319`, exact (`4b53910a...`) |
| `E4b` R1 | `17.21` | `99.75` | `107.46` | `68.11` | `944.19` | `541.9` | `0.63c` | `4,043.7` | `319/319`, exact (`4b53910a...`) |
| `E4b` R2 | `17.36` | `100.22` | `106.06` | `68.09` | `1,058.38` | `652.1` | `0.74c` | `4,044.8` | `319/319`, exact (`4b53910a...`) |
| `E0_ref` R2 | `16.94` | `114.26` | `110.50` | `67.89` | `1,015.58` | `551.6` | `1.32c` | `4,048.0` | `319/319`, exact (`4b53910a...`) |
| `E0_ref` R3 | `19.23` | `116.99` | `111.63` | `73.59` | `868.26` | `417.8` | `1.67c` | `4,046.1` | `319/319`, exact (`4b53910a...`) |
| `E4b` R3 | `18.00` | `112.93` | `114.21` | `80.29` | `842.17` | `378.1` | `0.90c` | `3,718.3` | `319/319`, exact (`4b53910a...`) |
| **`E0_ref` Pooled (`87` f)** | **`17.92`** | `108.67 ± 32.53` | **`108.08`** | **`67.89`** | `968.08 ± 179.67` | `527.5` | `1.20c` | `4,047.1` | `319/319`, all match |
| **`E4b` Pooled (`87` f)** | **`17.53`** | `104.30 ± 24.44` | **`107.78`** | **`68.09`** | `948.25 ± 206.77` | `524.0` | `0.76c` | `3,935.6` | `319/319`, all match |

**E2E Analysis:**
- **Correctness:** `100%` bit-exact (`319/319` tokens and exact `step4b_160_hello.wav` SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` on all 6 runs).
- **AudioDecoder Median & Floor Tied:** E2E AudioDecoder median is `107.78 ms` vs `108.08 ms` (`-0.30 ms`, `0.28%`), and min is `68.09 ms` vs `67.89 ms`. On the cleanest paired round with matching background activity (`R1`: `0.62c` vs `0.63c`), `E0_ref` (`94.76 ms`) beat `E4b` (`99.75 ms`). The pooled mean difference (`108.67` vs `104.30 ms`) mirrors higher background host load during `E0_ref` R2/R3 (`1.32c–1.67c`).

---

## 5. Final Conclusion & Recommendation

**Decision: REJECT Candidate E (`E1`–`E4b`) for production promotion.**

1. **Structural Limit Confirmed:** Because all 13 layers + 9 heads execute sequentially and each dense linear (`16–36 MiB`) exceeds the `8.00 MiB` LLC, reorganizing layer dispatch (`E1`), reusing L2-hot scratchpads (`E2`, `E4`, `E4b`), or reordering intra-layer independent branches (`E3`) leaves the **`1,964 MiB/frame` DDR4 bandwidth wall (`~62 ms` standalone floor)** completely unchanged.
2. **Allocator Reality:** Although `E4b` cuts `torch.profiler` temporary allocations by `-47.6%` (`13.758 -> 7.213 MiB/frame`), PyTorch's CPU allocator already handles small dynamic allocations efficiently; explicit static scratchpad reuse adds `copy_` work and delivers no trajectory (`89.14` vs `86.76 ms`) or E2E median (`107.78` vs `108.08 ms`) improvement.
3. **Experiment 11 Summary:** Across Candidates **B, C (`C1–C4`), D (`D1–D4b`), and E (`E1–E4b`)**, only **Candidate A (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`)** provides a clean, validated execution regime without adding complexity or RSS pressure; meaningful reductions below the `~62 ms` BF16 AudioDecoder floor cannot come from pure CPU scheduling, weight layout, operator, or workspace-reuse changes without changing precision/bytes streamed or offloading.

*Stopped after completing the Candidate E read-only investigation. Awaiting your approval before any further action.*
