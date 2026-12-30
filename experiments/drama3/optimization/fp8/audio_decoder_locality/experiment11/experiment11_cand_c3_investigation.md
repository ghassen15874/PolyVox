# Experiment 11 — Candidate C3 Investigation: GQA & `repeat_interleave(8)` Elimination

**Scope & Isolation:** Strictly read-only investigation executed inside `experiments/optimization/audio_decoder_locality/experiment11/` via [exp11_c3_gqa_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_c3_gqa_investigate.py) under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Zero optimizations implemented; `src/inference.py`, `src/dac_codec.py`, baseline snapshots, and accepted Experiment 4B/6/9 files untouched.

---

## 1. Call Sites, Role in GQA, Tensor Layouts & Downstream Flow

Inside `_run_tower_layer()` ([direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L701-L711)), all `13` AudioDecoder layers (`4` shared + `9` MTP) map `n_kv = 2` KV heads to `n_head = 16` query heads (`head_dim = 256`, `group_size = 8`):

```python
q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
if layer_idx in state.tower_kv:
    pk, pv = state.tower_kv[layer_idx]
    k_b = torch.cat([pk, k_b], dim=2)
    v_b = torch.cat([pv, v_b], dim=2)
state.tower_kv[layer_idx] = (k_b, v_b)

k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
```

### 1.1 Exact Layouts Before & After `repeat_interleave(8)` (`bfloat16`, `cpu`, [exp11_c3_investigation.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_c3_investigation.json))

| Phase | Tensor | Shape | Stride | Contiguous | Bytes / Layer | Notes |
| --- | --- | --- | --- | --- | ---: | --- |
| **Prefill (`S=23`)** | `q_b` into SDPA | `[1, 16, 23, 256]` | `[4096, 256, 4096, 1]` | `False` | `188,416 B` | Non-contiguous transpose view of `[23, 16, 256]` |
| **Prefill (`S=23`)** | `k_b`, `v_b` pre-repeat | `[1, 2, 23, 256]` | `[512, 256, 512, 1]` | `False` | `23,552 B` each | Non-contiguous transpose view |
| **Prefill (`S=23`)** | `k_rep`, `v_rep` post-repeat | `[1, 16, 23, 256]` | `[94208, 5888, 256, 1]` | `True` | **`188,416 B` each** | `8×` materialized allocation (`4.67 MiB / 13 layers`) |
| **Prefill (`S=23`)** | `attended.reshape(23, 4096)` | `[23, 4096]` | `[4096, 1]` | `True` | `188,416 B` | **Zero-copy (`ptr_diff = False`)** — SDPA writes transposed layout directly |
| **Decode (`S=1, KV=24`)** | `q_b` into SDPA | `[1, 16, 1, 256]` | `[4096, 256, 4096, 1]` | `True` | `8,192 B` | Contiguous |
| **Decode (`S=1, KV=24`)** | `k_b`, `v_b` after `cat` | `[1, 2, 24, 256]` | `[12288, 6144, 256, 1]` | `True` | `24,576 B` each | Contiguous |
| **Decode (`S=1, KV=24`)** | `k_rep`, `v_rep` post-repeat | `[1, 16, 24, 256]` | `[98304, 6144, 256, 1]` | `True` | **`196,608 B` each** | **`5.04 MiB` total temp alloc (`13` layers)** |
| **Decode (`S=1, KV=50`)** | `k_rep`, `v_rep` post-repeat | `[1, 16, 50, 256]` | `[204800, 12800, 256, 1]` | `True` | **`409,600 B` each** | **`~10.16 MiB` repeated KV / frame (`13` layers)** |

**Downstream contiguity finding:** `attended.squeeze(0).transpose(0, 1).reshape(seq_len, 4096)` does **NOT** trigger any extra downstream copy (`data_ptr()` unchanged in prefill, decode `A0_ref`, and decode `A3_decode_q_head_fold_sdpa`).

---

## 2. In-Frame Latency Breakdown (`104` Real Trajectory Frames, `KV = 24..50`)

Measured inside full `StandaloneAudioDecoderRef` execution (`full_frame_ms`: `mean = 104.75 ms`, `median = 103.96 ms`, `min = 62.57 ms`):

| Operation (`13` Calls / Frame) | Mean (ms/f) | Median (ms/f) | p95 (ms/f) | Min (ms/f) | Share of Frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| `repeat_interleave(8, dim=1)` (`k_rep` + `v_rep`) | **`1.358`** | `0.886` | `1.679` | `0.404` | `1.30%` |
| `F.scaled_dot_product_attention` | **`1.745`** | `1.498` | `3.561` | `0.895` | `1.67%` |
| `squeeze(0).transpose(0, 1).reshape(...)` | `0.212` | `0.198` | `0.364` | `0.112` | `0.20%` |
| **Total GQA Attention Path (`13` layers)** | **`3.315`** | **`2.581`** | **`7.467`** | **`1.416`** | **`3.16%`** |

---

## 3. Experimental Alternatives: Prefill vs Decode Separated

Evaluated `5` alternatives against `A0_ref` using `torch.profiler` (kernel dispatch + temp allocations) and intermediate tensor numerical checks:
- **`A1_enable_gqa`**: `F.scaled_dot_product_attention(q_b, k_b, v_b, ..., enable_gqa=True)`
- **`A2_expand_reshape`**: `k_b.unsqueeze(2).expand(1, 2, 8, KV, 256).reshape(1, 16, KV, 256)` + SDPA
- **`A3_decode_q_head_fold_sdpa`** *(Decode `S_q=1, is_causal=False` ONLY)*: `q_g = q.view(1, 2, 8, 256)` (contiguous, zero copy) -> `F.scaled_dot_product_attention(q_g, k_b, v_b, is_causal=False).reshape(1, 4096)`
- **`A4_decode_bmm_bf16` / `A5_decode_bmm_fp32`** *(Decode ONLY)*: `[2, 8, 256] @ [2, 256, KV]` manual GQA batched matmul + softmax.

### 3.1 Prefill (`S_q = 23, S_kv = 23, is_causal = True`)

| Variant | 13× Mean / Med (ms) | Temp Alloc (`13` layers) | ATen Kernel Path | Single-Call `attended` Max Abs Diff | Bit-Exact |
| --- | ---: | ---: | --- | ---: | --- |
| **`A0_ref`** (`repeat_interleave(8)`) | `1.896` / `1.835` | `8,553.6 KiB` | `_scaled_dot_product_flash_attention_for_cpu` | `0.000000` | **`True`** |
| `A1_enable_gqa` | `3.663` / `3.594` (**`1.9×` SLOWER**) | **`35,911.1 KiB`** (**`4.2×` MORE!**) | Fallback to `_scaled_dot_product_attention_math` (`bmm`+`mul`+`copy_`) | `0.015625` | `False` |
| `A2_expand_reshape` | `1.749` / `1.625` | `8,557.3 KiB` (`0` saved) | `_scaled_dot_product_flash_attention_for_cpu` + `copy_` | `0.000000` | **`True`** |

*(Prefill note: `A3_decode_q_head_fold_sdpa` is mathematically **INVALID for `S_q > 1, is_causal = True`** because folding heads into `Seq_Q` would apply causal masking across heads rather than tokens.)*

### 3.2 Decode (`S_q = 1, is_causal = False`, `13` Layers) — Context Lengths `KV = 24`, `48`, `128`

| Variant | `KV=24` Mean/Med (ms) | `KV=24` Alloc (KiB) | `KV=48` Mean/Med (ms) | `KV=48` Alloc (KiB) | `KV=128` Mean/Med (ms) | `KV=128` Alloc (KiB) | Single-Call Max / Mean Diff (`KV=24`/`48`/`128`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `A0_ref` | `1.813` / `1.576` | `5,156.5` | `1.773` / `1.844` | `10,155.4` | `4.630` / `4.614` | `26,818.8` | `0.0` / `0.0` |
| `A1_enable_gqa` (`_math` fallback) | `1.556` / `1.159` | `17,005.9` (`3.3×`) | `1.472` / `1.340` | `33,283.5` (`3.3×`) | `5.484` / `5.121` | `87,542.3` (`3.3×`) | `0.0039` / `0.00026` |
| `A2_expand_reshape` (full 8× copy) | `1.217` / `1.233` | `5,156.5` | `1.804` / `1.748` | `10,155.1` | — | — | `0.0` / `0.0` |
| **`A3_decode_q_head_fold_sdpa`** | **`0.209` / `0.205`** (`8.7×` faster) | **`556.7`** (**`-89.2%`**) | **`0.228` / `0.226`** (`8.2×` faster) | **`591.2`** (**`-94.2%`**) | **`0.463` / `0.462`** (`10.0×` faster) | **`820.0`** (**`-96.9%`**) | `0.00195` (`mean 4.8e-7`) / `0.0` / `0.0` |
| `A4_decode_bmm_bf16` | `0.955` / `0.909` | `182.0` | `1.053` / `0.970` | `260.0` | `1.427` / `1.356` | `520.0` | `0.00781` / `0.00391` / `0.00391` |
| `A5_decode_bmm_fp32` | `0.860` / `0.793` | `1,826.5` | `0.752` / `0.716` | `3,133.0` | `1.107` / `1.018` | `7,488.0` | `0.00391` / `0.00391` / `0.00195` |

### 3.3 Why 4D `expand` Cannot Avoid Copying (`n_kv = 2 → 16`)
In 4D `[1, 16, S, 256]` layout, heads `0..7` point to KV head `0` while heads `8..15` point to KV head `1` (`offset +S×256`). Because no constant stride represents a step of `(0,0,0,0,0,0,0,0,+S×256,0,...)`, `.expand` requires a 5D view `[1, 2, 8, S, 256]` whose `.reshape(1, 16, S, 256)` (`A2`) always copies all `8×` bytes. Meanwhile, PyTorch 2.6 CPU's `enable_gqa=True` (`A1`) silently falls back to `_scaled_dot_product_attention_math`, multiplying allocations by **`3.3×–4.2×` (`87.5 MiB` at `KV=128`)**.

---

## 4. Full 27-Step Intermediate Parity & Exact Divergence Root Cause

| Test Configuration (`prefill` + `decode`) | Exact Tokens (`297`) | Max Abs `shared_hs` | Max Abs `mtp_hs` | Max Abs `mtp_logits` | Cause |
| --- | ---: | ---: | ---: | ---: | --- |
| `A2_expand_reshape_both` | **`297 / 297`** | `0.000000` | `0.000000` | `0.000000` | Same `8×` contiguous buffer + `Seq_Q=1` SDPA (`0` savings) |
| **`A3_prefill_ref_decode_qfold`** (`A0_ref` prefill + `A3` decode) | **`285 / 297`** | `0.031250` | `0.210938` | `1.265625` | 1 BF16 ULP (`1.91e-6`, `1/4096` element at step 0 layer 2) from `Seq_Q=8` vs `Seq_Q=1` SGEMM tiling inside `_scaled_dot_product_flash_attention_for_cpu` |
| `A1_enable_gqa_both` | `271 / 297` | `0.039063` | `0.343750` | `1.437500` | `_scaled_dot_product_attention_math` float order + causal mask |
| `A4_prefill_ref_decode_bmm_bf16` | `268 / 297` | `0.046875` | `0.343750` | `1.355469` | Manual `bmm` BF16 accumulation differs from Flash Attention |
| `A5_prefill_ref_decode_bmm_fp32` | `280 / 297` | `0.039063` | `0.312500` | `1.390625` | Manual `bmm` FP32 accumulation differs from Flash Attention |

**Critical Correctness Risk:**
A direct layer-by-layer trace of `A3_decode_q_head_fold_sdpa` at `step 0` (`KV=24`) confirmed `0.000000` diff on layers `0, 1, 3` and **`1.91e-6` (`1` BF16 ULP) on `1` of `4,096` scalars** at layer `2`, caused by CPU Flash Attention packing `Seq_Q = 8` differently from `Seq_Q = 1`. Because greedy decoding chains ~`351` residual layers + discrete codebook argmax across 27 steps, that single 1-ULP shift triggers **`12 / 297` downstream token flips** (`285/297` greedy match; E2E `319/319` bit-exact parity is NOT preserved).

---

## 5. Summary Assessment & Recommendation

1. **Bit-exactness trade-off:** No non-copying GQA representation in PyTorch 2.6 CPU preserves `0.000000` ULP parity (`A2` is bit-exact only because `.reshape` allocates and copies the exact same `8×` KV buffer as `repeat_interleave(8)`; `A1_enable_gqa` is strictly slower/larger; `A3_decode_q_head_fold_sdpa` introduces a known 1-ULP `1.91e-6` CPU Flash Attention tiling shift causing `285/297` greedy divergence).
2. **Performance upside if 1-ULP semantic equivalence is acceptable in decode (`S_q = 1`):** `A3_decode_q_head_fold_sdpa` (`q.view(1, 2, 8, 256)` + `F.scaled_dot_product_attention(..., is_causal=False)` during decode only, keeping `A0_ref` during prefill `S_q > 1`) eliminates `repeat_interleave(8)` cleanly, **cuts `KV=24..48` attention latency `8×` (`~1.6–1.8 ms → ~0.22 ms`, saving `~1.5–3.1 ms/frame` real `KV=24..50` and `~4.2 ms/frame` at `KV=128`)**, and **cuts temporary CPU allocations by `89–97%` (`-4.5 to -26.0 MiB/frame`)**.
3. **Decision Gate:** Because `A3` does **not** meet strict bit-exactness (`285/297` greedy tokens) and its absolute speedup on 29-frame sequences (`~1.5–3.1 ms/frame`) must still clear noisy E2E detection (`±16–30 ms`), we pause cleanly for user direction: either **reject C3 on strict bit-exactness / small E2E share**, **implement & test `A3` (decode only, preserving `A0_ref` prefill) cleanly via repeated E2E + audio quality evaluation**, or proceed to **C4 (KV cache allocation reduction)** investigation.
