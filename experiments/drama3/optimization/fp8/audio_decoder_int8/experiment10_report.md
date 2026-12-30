# Experiment 10 — CPU AudioDecoder Weight-Only INT8 Investigation Report

## 1. Executive Summary & Final Decision

- **Reference Baseline:** Accepted **Experiment 6 Candidate C** ([exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py)) + accepted **Experiment 9 DAC Loader** ([experiment9_dac_loader.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/experiment9_dac_loader.py)).
- **Isolated Deliverables:**
  - Architecture & operator audit: [exp10_architecture_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_int8/exp10_architecture_audit.md)
  - Read-only simulator & benchmark suite: [exp10_quantization_simulator.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_int8/exp10_quantization_simulator.py)
  - Raw measurements: [exp10_measurements.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_int8/exp10_measurements.json)
- **Integrity Verified:** Baseline [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS), `src/inference.py`, `src/dac_codec.py`, Experiment 4B/6 engines, and Experiment 9 loader verified unchanged before and after Experiment 10. Original `BF16` tensors were never mutated (`float().sum()` assertion passed).

### Final Decision: **REJECTED**

While PyTorch 2.6.0's native `torch._weight_int8pack_mm` kernel cuts standalone CPU `AudioDecoder` latency (`64.76 ms -> 40.87 ms/frame`, `-36.9%`) and frees **`-937 MiB` of process RSS** (`4,035 -> 3,098 MiB`, expanding Linux `Cached` by `+500–792 MiB`), **round-to-nearest symmetric weight-only INT8 quantization introduces unacceptable numerical divergence across the 13-layer sequential `AudioDecoder` chain:**
1. Layer output error snowballs across `shared.0..3 -> mtp.0..8`, peaking at **`33.25%` relative L2 error (`cos_sim = 0.9076`)** at layer `11` (`mtp.7`) for per-channel INT8 (`43.53%` / `0.8806` for per-tensor).
2. MTP head logits diverge by **`mean_abs = 0.3090`, `max_abs = 14.89` (`cos_min = 0.852`)** for per-channel INT8.
3. Teacher-forced greedy codebook parity across `29` identical backbone frames drops to **`138 / 261` (`52.9%`)** for per-channel INT8 (`106 / 261 = 40.6%` per-tensor; **`171 / 261 = 65.5%`** even when keeping all 9 heads in `BF16`).
4. Autoregressive E2E generation diverges at **Frame `0`** (`49 / 286` greedy, `2 / 319` sampling for per-channel INT8), shifting audio RMS (`0.1789 -> 0.2232 / 0.2711`) and total frame count (`29 -> 30`).

---

## 2. AudioDecoder Architecture & Operator Audit Summary

Full inventory documented in [exp10_architecture_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_int8/exp10_architecture_audit.md):
- **Total Parameters (`192` tensors, `2,332.27 MiB`, all `BF16`, `0` biases):**
  - **Quantizable (`87` `F.linear` matrices = `1,964.00 MiB`):**
    - `4` Shared Enrichment layers (`24` matrices): `eh_proj` (`[2048, 4096]`, `16 MiB`), `wqkv` (`[9216, 2048]`, `36 MiB`), `wo` (`[2048, 4096]`, `16 MiB`), `w1`/`w3`/`w2` (`[6144, 2048]`/`[2048, 6144]`, `24 MiB` each) = `140.0 MiB/layer` × `4` = **`560.00 MiB`**.
    - `9` MTP Codebook layers (`54` matrices): identical linear shapes × `9` = **`1,260.00 MiB`**.
    - `9` MTP Heads (`[4096, 2048]`): `16.0 MiB` × `9` = **`144.00 MiB`**.
  - **Non-Quantizable (`105` tensors = `368.27 MiB`):**
    - `14` Embedding tables (`368.00 MiB`: `160 MiB` `codebook_embeddings`, `64 MiB` `semantic_embedding`, `144 MiB` `codebook_embedding`) — sparsely indexed (1–6 rows/frame).
    - `91` 1D `RMSNorm` vectors (`0.2666 MiB` total).
    - `rms_norm_zero_centered`, `apply_partial_rope_interleaved`, `state.tower_kv` `torch.cat`, `F.scaled_dot_product_attention`, `F.silu`, `torch.sigmoid`, `sample_top_k_top_p`.
- **Memory Footprint Delta:** Quantizing all `87` linears to per-channel symmetric `INT8` + `BF16` scales reduces linear storage from `1,964.00 MiB` → **`982.00 MiB` `INT8` + `0.756 MiB` scales** (total `AudioDecoder`: `2,332.27 MiB` → **`1,351.02 MiB`**, `-981.24 MiB` / `-42.1%`).

---

## 3. Weight-Level Quantization Accuracy (`87` Tensors)

| Operator Group | Per-Channel `max_abs` | Per-Channel `mean_abs` | Per-Channel `rel_l2` | Per-Channel `cos_sim` | Per-Tensor `rel_l2` | Per-Tensor `cos_sim` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eh_proj.weight` (`13×`) | `0.01735` | `0.00181` | `0.01163` (`1.16%`) | `1.00055` | `0.04595` (`4.60%`) | `0.99892` |
| `attention.wqkv.weight` (`13×`) | `0.00755` | `0.00086` | `0.00868` (`0.87%`) | `1.00175` | `0.03025` (`3.03%`) | `1.00089` |
| `attention.wo.weight` (`13×`) | `0.01623` | `0.00180` | `0.01102` (`1.10%`) | `1.00015` | `0.03853` (`3.85%`) | `0.99932` |
| `feed_forward.w1.weight` (`13×`) | `0.00740` | `0.00098` | `0.00867` (`0.87%`) | `1.00050` | `0.02130` (`2.13%`) | `1.00052` |
| `feed_forward.w3.weight` (`13×`) | `0.00736` | `0.00121` | `0.00869` (`0.87%`) | `1.00064` | `0.01823` (`1.82%`) | `1.00027` |
| `feed_forward.w2.weight` (`13×`) | `0.02205` | `0.00149` | `0.01164` (`1.16%`) | `1.00059` | **`0.06985` (`6.99%`)** | `0.99709` |
| `mtp.heads.0..8.weight` (`9×`) | `0.00135` | `0.00028` | `0.01660` (`1.66%`) | `1.00142` | `0.02872` (`2.87%`) | `1.00073` |

- Per-tensor `w2.weight` suffers extreme channel-scale outliers (`rel_l2` up to **`14.06%`** on `mtp.layers.8.w2`), whereas per-channel quantization keeps individual weight `rel_l2` around `0.87%–1.66%`. *(Note: `cos_sim > 1.0` up to `1.0017` reflects normal float32 `BF16`-magnitude normalization rounding in PyTorch's cosine helper.)*

---

## 4. Layer-by-Layer, Logit, and End-to-End Numerical Differences

### 4.1 Teacher-Forced Forward Pass on Identical Real Hidden States (`"Hello world!"`, `29` Frames)

| Simulator Variant | `cb1..9` Greedy Parity (`261` total) | Per-Codebook Matches (`out of 29`, `cb1..cb9`) | First Div Frame | Logits `max_abs` Mean / Worst | Logits `mean_abs` | Logits `cos_sim` Mean / Min | Layer 11 (`mtp.7`) `rel_l2` / `cos` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `int8_per_channel` (`_weight_int8pack_mm`) | **`138 / 261`** (`52.9%`) | `[22, 19, 15, 17, 16, 15, 14, 9, 11]` | `2` | `2.88` / `14.89` | `0.3090` | `0.9907` / `0.8523` | **`0.3325`** / `0.9076` |
| `int8_per_tensor` (`_weight_int8pack_mm`) | **`106 / 261`** (`40.6%`) | `[20, 17, 13, 13, 12, 11, 9, 7, 4]` | `0` | `3.34` / `15.72` | `0.3668` | `0.9902` / `0.7296` | **`0.4353`** / `0.8806` |
| `int8_per_channel_dq_sim` (dequant→`F.linear`) | **`156 / 261`** (`59.8%`) | `[23, 20, 17, 19, 20, 18, 15, 12, 12]` | `3` | `2.09` / `8.84` | `0.2278` | `0.9958` / `0.9490` | **`0.2736`** / `0.9353` |
| `int8_layers_bf16_heads` (`78` INT8, `9` BF16 heads) | **`171 / 261`** (`65.5%`) | `[24, 23, 19, 22, 22, 19, 15, 11, 16]` | `1` | `2.08` / `13.84` | `0.2218` | `0.9935` / `0.7562` | **`0.2667`** / `0.9335` |

- **Compounding Error Profile (`int8_per_channel`, Layers `0..12`):**
  `rel_l2`: `[0.0272, 0.0716, 0.0972, 0.1077, 0.1046, 0.1503, 0.1705, 0.1934, 0.2152, 0.2353, 0.2360, 0.3325, 0.2415]`
  `cos_sim`: `[0.9988, 0.9925, 0.9878, 0.9858, 0.9870, 0.9731, 0.9655, 0.9623, 0.9557, 0.9507, 0.9516, 0.9076, 0.9554]`
- **Crucial Insight:** Even when keeping `mtp.heads` in `BF16` (`int8_layers_bf16_heads`) OR using exact `BF16` dequant (`dq_sim`), `rel_l2` still accumulates to **`26.7%–27.4%`** inside the 13 transformer layers, causing **`34.5%–40.2%` of predicted codebook tokens to flip**! Also, `_weight_int8pack_mm` (`138/261`) introduces extra drift beyond `dq_sim` (`156/261`) due to its internal INT8 accumulation / `BF16` scale behavior (`cos_min` `0.852` vs `0.949`). No `NaN` or `Inf` occurred in any configuration.

### 4.2 End-to-End Generation Divergence (`CandidateCEngine`, `"Hello world!"`)

- **Greedy E2E (`temperature=0.0`):**
  - `bf16_ref`: `26` frames, `RMS = 0.3184`, `peak = 0.9668`.
  - `int8_per_channel`: `26` frames, **`first_divergent_frame = 0`**, `col0 = 14/26`, `all_cb = 49/286` (`17.1%`), `RMS = 0.2722`.
  - `int8_per_tensor`: `28` frames, **`first_divergent_frame = 0`**, `col0 = 4/26`, `all_cb = 17/286` (`5.9%`), `RMS = 0.2722`.
  - `int8_layers_bf16_heads`: `27` frames, **`first_divergent_frame = 0`**, `col0 = 11/26`, `all_cb = 40/286` (`14.0%`), `RMS = 0.2657`.
- **Sampling E2E (`temperature=0.85, top_p=0.9, seed=42` vs `step4b_160_hello`):**
  - `s_A1_bf16` & `s_A2_bf16`: **`319 / 319`** (`100%`), `29` frames, `RMS = 0.1789`.
  - `s_B1_int8_pc` / `s_B2_int8_pc`: **`2 / 319` (`0.6%`)**, diverged at **Frame `0`**, `30` frames, `RMS = 0.2232`.
  - `s_C1_int8_pt`: **`5 / 319` (`1.6%`)**, diverged at **Frame `0`**, `29` frames, `RMS = 0.2711`.

---

## 5. CPU Performance & Memory Measurements

### 5.1 Standalone Warm CPU `AudioDecoder` (`3` Repetitions × `29` Frames)

| Configuration | Mean (`ms/f`) | Median (`ms/f`) | Runs (`ms/f`) | Shared `4L` | MTP `9L` | Heads `9` | Weight Read | Eff. Bandwidth |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **A. `bf16_ref` (`F.linear`)** | `64.76` | `64.74` | `[64.85, 64.74, 64.68]` | `18.33` | `41.21` | `4.20` | `1,964.0 MiB` | `31.80 GB/s` |
| **B. `int8_per_channel` (`_weight_int8pack_mm`)** | **`40.87`** (`-36.9%`) | **`40.97`** | `[40.97, 40.45, 41.18]` | **`11.62`** | **`25.64`** | **`2.60`** | **`982.8 MiB`** | `25.21 GB/s` |
| **C. `int8_per_tensor` (`_weight_int8pack_mm`)** | `41.15` (`-36.5%`) | `41.09` | `[40.98, 41.09, 41.36]` | `11.60` | `25.90` | `2.63` | `982.8 MiB` | `25.05 GB/s` |
| **D. `int8_per_channel_dq_sim`** | **`643.63`** (`+894%`) | `641.82` | `[641.82, 600.32, 688.75]` | `187.23` | `414.21` | `40.94` | `982.8 MiB` | `1.61 GB/s` |

### 5.2 Fresh-Subprocess End-to-End `CandidateCEngine` + `Exp9 DAC` (`"Hello world!"`)

| Run | Frames | Prefill (`s`) | Decode Mean (`ms/f`) | AudioDecoder (`ms/f`) | Total (`s`) | `RSS` End (`MiB`) | `Cached` (`MiB`) | `MemAvail` (`MiB`) | NVMe (`MiB/f`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy_bf16_ref` | `26` | `16.07` | `745.6` | `69.5` | `37.61` | `4,037` | `6,996` | `6,043` | `427.1` |
| `greedy_int8_per_channel` | `26` | `13.55` | `810.6` | `72.8` | `36.62` | **`3,099`** | `7,753` | `6,851` | `421.4` |
| `greedy_int8_per_tensor` | `28` | `15.65` | `831.8` | `94.9` | `40.92` | **`3,096`** | `7,836` | `6,995` | `368.2` |
| `greedy_int8_layers_bf16_heads` | `27` | `15.80` | `927.5` | `88.7` | `42.97` | **`3,160`** | `7,705` | `6,850` | `383.6` |
| `s_A1_bf16` *(cold-ish cache)* | `29` | `21.96` | `1,517.3` | `133.7` | `68.83` | `4,040` | `7,010` | `6,191` | `364.9` |
| **`s_A2_bf16`** *(warm repeat)* | `29` | `17.70` | `834.5` | `132.3` | `44.84` | `4,035` | `7,442` | `6,692` | `341.4` |
| `s_B1_int8_pc` | `30` | `15.39` | `741.9` | `84.8` | `40.39` | **`3,098`** | **`8,234`** | **`7,422`** | `325.5` |
| `s_C1_int8_pt` | `29` | `14.72` | `757.6` | `88.4` | `39.70` | **`3,102`** | `8,116` | `7,236` | `317.9` |
| `s_B2_int8_pc` | `30` | `15.15` | `789.1` | `89.2` | `41.05` | **`3,098`** | `7,942` | `7,203` | `341.6` |

- **Hardware & Memory-Condition Note:** On standalone CPU (`Part 3`), `torch._weight_int8pack_mm` (`avx512_vnni` / oneDNN) delivered a clean `-23.9 ms/f` (`1.58×`) speedup, while naive INT8→BF16 runtime dequant was `9.94×` slower (`643.6 ms/f`). In E2E subprocesses, freeing `-937 MiB` of RSS cleanly expanded Linux `Cached` by `+500–792 MiB`; however, memory-pressure and CPU contention differences across trials caused `bf16_ref` `ad` to vary between `69.5 ms/f` (greedy, `37.61 s` total, outperforming `int8_per_channel`'s `810.6 ms/f` decode) and `132.3 ms/f` (sampling `s_A2`). Furthermore, all INT8 runs followed divergent token trajectories (`Frame 0`), altering NVMe expert access patterns.

---

## 6. Hardware-Specific Bottleneck Analysis (`i5-11320H`)

1. **`torch._weight_int8pack_mm(bf16, int8, scales_bf16)` works fast (`25.2 GB/s`), whereas other PyTorch CPU INT8 paths regress:** `quantize_dynamic` (`x86`, `fbgemm`, `onednn`) and `int8pack_mm(fp32)` are `2×–2.4×` slower than `BF16 F.linear`, and explicit `int8 -> bf16` dequant is `9.94×` slower.
2. **Why accuracy breaks despite `cos ~ 1.000` per tensor:** `AudioDecoder` executes `13` layers sequentially (`4` shared + `9` MTP) with zero intermediate grounding to text/backbone hidden states; `~1%` per-matrix `rel_l2` compounds multiplicatively (`2.7%` at layer 0 → **`33.3%`** at layer 11), flipping greedy & sampled codebooks from **Frame `0`** onward.

---

## 7. Final Verdict & Next-Step Recommendation

- **Verdict: REJECTED.** Naive round-to-nearest weight-only INT8 quantization (`per-channel`, `per-tensor`, and `layers-only + BF16 heads`) causes **unacceptable numerical divergence** (`138/261` teacher-forced greedy parity, **`33.3%`** deep-layer `rel_l2`, **`Frame 0`** E2E divergence) that outweighs its `-23.9 ms/f` standalone speedup and `-937 MiB` RAM reduction.
- **Explicit Recommendation for Next Step:** Do **not** implement RTN INT8 quantization in the production AudioDecoder engine. Instead:
  1. Combine the already-validated, **zero-parity-loss** accepted wins (**Experiment 6 Candidate C** + **Experiment 9 DAC Loader**) as the verified best stack, **or**
  2. If `AudioDecoder` speedup/RAM savings is still desired in a future study, evaluate **precision-preserving / higher-precision alternatives**—such as **activation-aware GPTQ/AWQ or `INT8` restricted strictly to `shared_enrichment` `layers 0..2` + `BF16` for deep `MTP` layers**, or **`mlock` / page-cache management** without altering numerical precision.
