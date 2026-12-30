# Experiment 10 — CPU AudioDecoder Architecture & Operator Audit

## 1. Execution Path in Accepted Reference (`CandidateCEngine`)

During each autoregressive decode frame (`decode_frame()` in [direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L757-L798) + CPU `pos_int` in [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py#L397-L449)):

1. **GPU Head (`cuda:0`):** `F.linear(hidden_state, lm_head_cand)` (`[1, 2048]` × `[vocab_cand, 2048]`) + top-k/top-p & RAS sampling → `main_tok` and `cb0` (`[1]`), copied to CPU (`~10 KiB`).
2. **CPU Embedding Input (`_shared_input`):** `F.embedding_bag` into `audio_decoder.codebook_embeddings.weight` (CPU).
3. **`4` Shared Enrichment Transformer Layers (`audio_decoder_mtp_shared.layers.0..3`, CPU):** Sequentially enriches `h` (`[1, 2048]` `BF16`) conditioned on semantic token `cb0_d`.
4. **`9` MTP Codebook Transformer Layers + Heads (`audio_decoder_mtp.layers.0..8` & `.heads.0..8`, CPU):** Autoregressively predicts codebooks `cb1 .. cb9`: layer `r` runs transformer forward on `(h, codes[-1])`, applies `audio_decoder_mtp.heads.{r}.weight` (`[4096, 2048]`), and calls `sample_top_k_top_p(..., top_k=30, top_p=0.9)`.
5. **Output Return:** Stacks `[main_tok, cb0..cb9]` (`[1, 11]` `int64`) and transfers to `cuda:0`.

---

## 2. Complete Parameter & Byte Inventory (`192` Tensors = `2,332.27 MiB`)

Every AudioDecoder tensor in `models/drama-3` is **`torch.bfloat16`** with **zero biases (`0` bias tensors across all 192 parameters)**:

### 2.1 Per-Layer Structure (`13` Transformer Layers: `4` Shared + `9` MTP)

| Operator / Tensor Suffix | Shape | Dtype | Bytes (`MiB`) | Calls / Frame | Execution Regime & Quantizability |
| --- | --- | --- | ---: | ---: | --- |
| `semantic_embedding.weight` *(Shared 0..3)* / `codebook_embedding.weight` *(MTP 0..8)* | `[4096, 2048]` | `bf16` | `16.0000` | `13` (`1` row lookup) | Sparse `F.embedding` (4 KiB read/step) — **Non-Quantizable** (trivial gain, high discrete-ID sensitivity) |
| `enorm.weight`, `hnorm.weight`, `attention_norm.weight`, `ffn_norm.weight`, `final_layernorm.weight` | `[2048]` | `bf16` | `0.0039` ×5 | `65` | `rms_norm_zero_centered` (`FP32` internal sqrt/mul) — **Non-Quantizable** (`0.25 MiB` total) |
| `attention.q_norm.weight`, `attention.k_norm.weight` | `[256]` | `bf16` | `0.0005` ×2 | `26` | `rms_norm_zero_centered` — **Non-Quantizable** (`0.01 MiB` total) |
| `eh_proj.weight` | `[2048, 4096]` | `bf16` | `16.0000` | `13` | `F.linear([1, 4096])` — **Bandwidth-bound — Quantizable (INT8)** |
| `attention.wqkv.weight` | `[9216, 2048]` | `bf16` | `36.0000` | `13` | `F.linear([1, 2048])` (`Q:4096 + gate:4096 + K:512 + V:512`) — **Bandwidth-bound — Quantizable (INT8)** |
| `attention.wo.weight` | `[2048, 4096]` | `bf16` | `16.0000` | `13` | `F.linear([1, 4096])` — **Bandwidth-bound — Quantizable (INT8)** |
| `feed_forward.w1.weight` (SwiGLU gate) | `[6144, 2048]` | `bf16` | `24.0000` | `13` | `F.linear([1, 2048])` — **Bandwidth-bound — Quantizable (INT8)** |
| `feed_forward.w3.weight` (SwiGLU up) | `[6144, 2048]` | `bf16` | `24.0000` | `13` | `F.linear([1, 2048])` — **Bandwidth-bound — Quantizable (INT8)** |
| `feed_forward.w2.weight` (SwiGLU down) | `[2048, 6144]` | `bf16` | `24.0000` | `13` | `F.linear([1, 6144])` — **Bandwidth-bound — Quantizable (INT8)** |

### 2.2 Global & Head Tensors

| Component | Shape | Tensors | Total (`MiB`) | Calls / Frame | Quantizability |
| --- | --- | ---: | ---: | ---: | --- |
| `audio_decoder.codebook_embeddings.weight` | `[40960, 2048]` | `1` | `160.0000` | `1` (`embedding_bag`, 6 rows) | **Non-Quantizable** (sparse row lookup) |
| `audio_decoder_mtp.heads.0..8.weight` | `[4096, 2048]` | `9` | `144.0000` | `9` (`F.linear([1, 2048])`) | **Bandwidth-bound — Quantizable (INT8)** *(sensitive: outputs directly feed softmax sampling!)* |

### 2.3 Footprint & Bandwidth Summary

- **Quantizable (`87` `F.linear` tensors):** `560.0 MiB` (`4` shared) + `1,260.0 MiB` (`9` MTP) + `144.0 MiB` (`9` heads) = **`1,964.0000 MiB`** streamed densely from DDR4 RAM every single decode frame (`2.059 GB` at `M=1`).
- **Non-Quantizable (`105` embeddings + RMSNorms):** **`368.2666 MiB`** (`368.00 MiB` embeddings sparsely indexed + `0.2666 MiB` RMSNorm scalars).
- **Non-Linear Operations (`Non-Quantizable`):** `rms_norm_zero_centered` (`FP32` cast), `apply_partial_rope_interleaved` (`FP32` trig/rotary), `state.tower_kv` `torch.cat`, `F.scaled_dot_product_attention`, `F.silu`, `torch.sigmoid`, `sample_top_k_top_p` (`softmax` + `sort` + `multinomial`).
- **Theoretical INT8 Footprint Reduction:** `1,964.00 MiB` `BF16` → **`982.00 MiB` `INT8`** + **`0.756 MiB` per-channel `BF16` scales** (`396,288` output rows × `2 B`) = **`-981.24 MiB` (`-50.0%` linear bytes, `-42.1%` total AudioDecoder RAM)**.

---

## 3. CPU Hardware & PyTorch INT8 Kernel Audit (`i5-11320H`, `PyTorch 2.6.0`)

Probing PyTorch 2.6.0 on `[1, 2048] @ [6144, 2048]` (`24 MiB BF16` / `12 MiB INT8`, `torch.get_num_threads() = 4`):

| Kernel / Execution Path | Mean (`ms`) | p50 (`ms`) | Output Dtype | Suitability |
| --- | ---: | ---: | --- | --- |
| Reference `F.linear(bf16, bf16)` | `1.360` | `1.141` | `bfloat16` | Baseline (`16–34 GB/s` DDR4) |
| Reference `F.linear(fp32, fp32)` | `2.535` | `2.539` | `float32` | `2×` slower (48 MiB read) |
| **`torch._weight_int8pack_mm(bf16, int8[M, K], scales_bf16)`** | **`0.638`** | **`0.480`** | **`bfloat16`** | **`2.13×–2.38×` FASTER** (`aten::_weight_int8pack_mm` native AVX-512/oneDNN weight-only `BF16` activation × `INT8` weight, `0` temp allocs!) |
| `torch._weight_int8pack_mm(fp32, int8[M, K], scales_fp32)` | `3.270` | `3.296` | `float32` | **`2.4×` SLOWER** (`FP32` path lacks fast packing) |
| `quantize_dynamic` (`x86`, `fbgemm`, `onednn`, `f32`) | `2.47–2.75` | `2.49–2.69` | `float32` | **`~2×` SLOWER** (`M=1` dynamic act quant overhead / fallback) |
| Naive `w_int8.to(bf16) * scales` + `F.linear` | `12.999` | `13.017` | `bfloat16` | **`9.6×` SLOWER** (runtime dequant overhead) |

**Key Hardware Finding:** `torch._weight_int8pack_mm(x_bf16, w_int8, scales_bf16)` is PyTorch 2.6.0's fast native CPU weight-only INT8 path on Tiger Lake `avx512_vnni`, keeping all activations/norms in the exact existing `BF16` pipeline while halving DDR4 linear weight traffic (`1,964 MiB -> 982 MiB`). Both **per-channel** (`scales[M]`) and **per-tensor** (`scales[M].fill_(s)`) use the exact same `_weight_int8pack_mm` interface cleanly, while naive `INT8` storage + `BF16` dequantization can also be measured separately to quantify dequantization overhead.
