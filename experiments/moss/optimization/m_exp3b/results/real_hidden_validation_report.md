# M-Exp 3B — Real MOSS Hidden-State Validation

**Run timestamp:** 2026-12-10 12:17:52 -0500  
**Capture timestamp:** 2026-12-10 11:53:18 -0500  
**Status:** Completed; detailed report regenerated from saved raw JSON and fixture metadata.

## 1. Executive decision

**GO — proceed to M-Exp 3C memory-coexistence validation for the same Q4_K_M MOSS backbone path.**

Across five real MOSS prompts and four sampled autoregressive positions per prompt, the extracted FP16 text head and its FP32 materialization produced bit-identical 155,648-element output vectors. The full Top-1, Top-5, and Top-10 rankings were identical in all 20 comparisons. The median of the 20 per-position MatVec speedups was **14.606×**. A second independent model capture reproduced the prompt IDs, hidden states, native logits, and generated 33-channel token rows bit-for-bit.

This GO applies to the isolated projection and sampled-state evidence on the existing Q4_K_M backbone / Q6_K native-head path. It does not establish FP32 + backbone memory coexistence, a complete FP32-driven autoregressive continuation, BF16-backbone equivalence, audio quality, or production runtime readiness. Runtime integration remains out of scope.

## 2. Research question and scope

The experiment tests whether converting the existing extracted MOSS text LM-Head from FP16 to contiguous FP32 changes its output when the input is an actual 4096-element hidden state produced by the MOSS autoregressive backbone. It also measures the isolated projection latency using those same hidden-state fixtures.

| Item | Scope |
|---|---|
| Reference weights | Original immutable `lm_head_text.npy`, FP16, shape `(155648, 4096)` |
| Candidate weights | In-memory C-contiguous FP32 conversion of those exact FP16 values |
| Inputs | 20 real FP32 hidden states from five MOSS prompts |
| Projection | `logits = W @ hidden`, preserving `(vocab, hidden)` orientation |
| Output comparisons | Full logits vector, Top-1, Top-5, Top-10, ranks, errors, cosine |
| Performance | CPU MatVec and Argmax separately; backbone excluded |
| Not performed | Runtime integration, full TTS, BF16 backbone, simultaneous head/backbone memory test |

## 3. Environment and execution configuration

| Property | Recorded value |
|---|---|
| Python | `3.13.15 (main, Aug 11 2026, 08:30:27)` |
| Interpreter | `/home/kali/.pyshare/environments/drama3-airllm/bin/python` |
| NumPy | `2.5.5` |
| Platform | `Linux-7.2.15+kali-amd64-x86_64-with-glibc2.43` |
| BLAS | `OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64` |
| BLAS library | `/home/kali/.pyshare/environments/drama3-airllm/lib/python3.13/site-packages/numpy.libs/libscipy_openblas64_-4b78795a.so` |
| Effective BLAS threads | 2 (verified via OpenBLAS runtime API) |
| Requested projection threads | 2 |
| Backbone decode threads | 4 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| CPU | Intel Core i5-11320H, 4 physical cores / 8 logical CPUs |
| CPU frequency range | 400–4500 MHz (reported by `lscpu`; instantaneous frequency varies) |
| GPU layers offloaded | 16 |
| GGUF context / batch | 512 / 64 |
| KV cache | K=`f16`, V=`f16` |
| Flash attention | `enabled` |

Thread environment at capture and projection time:

| Variable | Value |
|---|---:|
| `OMP_NUM_THREADS` | `2` |
| `OPENBLAS_NUM_THREADS` | `2` |
| `MKL_NUM_THREADS` | `2` |
| `BLIS_NUM_THREADS` | `2` |
| `VECLIB_MAXIMUM_THREADS` | `2` |
| `NUMEXPR_NUM_THREADS` | `2` |

The projection benchmark verified the active OpenBLAS thread count at runtime. Environment variables alone were not treated as proof of thread configuration.

## 4. Model, bridge, and exact hidden-state capture point

- Model artifact: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf` (5,048,889,536 bytes).
- Model GGUF SHA256: `4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad` (computed during report expansion).
- Bridge shared library: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/bridge/libbackbone_bridge.so`.
- Bridge SHA256: `ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2`.
- GGUF configuration: Q4_K_M backbone; GGUF output.weight is Q6_K; output_norm.weight is F32.
- Model dimensions reported by the wrapper: hidden size 4096, vocabulary 155648.
- Backbone load time in primary capture: 5.083 s.

The existing compiled bridge already exposed the required APIs, so no bridge or upstream source instrumentation patch was necessary:

1. Hidden state: `llama_get_embeddings_ith(ctx, -1) via bridge_get_embeddings`.
2. Native logits: `llama_get_logits_ith(ctx, -1) via bridge_get_logits`.
3. Graph capture location: `Qwen3 graph: build_norm(last transformer output, output_norm) -> res->t_embd; immediately before build_lora_mm(model.output, cur)`.
4. Capture semantics: FP32 vector after final RMSNorm and immediately before text output projection.

The captured vector is the final Qwen3 RMSNorm output, after the last transformer block and final output normalization, immediately before the text output matrix multiply. This is the model-prepared input to the LM-Head. It is not an intermediate transformer-layer activation.

Prompt inputs followed the existing MOSS path: `build_generation_prompt` creates 33-channel rows; the text-token embedding is summed with all 32 audio-codebook embeddings; prefill runs through the existing llama.cpp wrapper; then the existing MOSS delay-state machine performs deterministic greedy decisions. After each generated row, the same 33-channel embedding sum is fed back to the backbone. Position 0 is the post-prefill output; positions 1–3 follow successive decode steps.

Embedding semantics recorded by the capture harness: MOSS 33-channel sum: token embedding plus all 32 audio-codebook embeddings; generated tokens use delay_state step.
Native reference head: GGUF output.weight Q6_K, sourced from lm_heads.0.weight via the existing MOSS extraction remap to lm_head.weight; used by the current backbone.get_logits() path.

### 4.1 Model path caveat

The actual backbone used here is the existing Q4_K_M GGUF. Its native text output head is Q6_K, and its output normalization tensor is F32. The extracted FP16 matrix used as the benchmark reference is the source `lm_heads.0.weight` tensor remapped to `lm_head_text.npy`. Thus, this experiment validates the extracted FP16 matrix and its FP32 materialization on hidden states produced by the real quantized MOSS backbone. The additional native-logit comparison includes Q6_K output-head quantization effects.

## 5. Prompt and fixture inventory

Each prompt has four hidden states (one post-prefill and three subsequent decode positions). All arrays are saved separately; no prompt or hidden state was synthesized for this experiment.

| Fixture | Language | Prompt text | Prompt rows | States |
|---|---|---|---:|---:|
| `short_en` | English | Hello there. | 61 | 4 |
| `long_en` | English | Please explain how to prepare a traditional meal, step by step, using clear and friendly language. | 77 | 4 |
| `short_ar` | Arabic | مرحبا، كيف حالك اليوم؟ | 69 | 4 |
| `long_ar` | Arabic | أريد أن تشرح لي بالتفصيل كيف أستعد ليوم عمل طويل، مع نصائح بسيطة لتنظيم الوقت والحفاظ على التركيز. | 94 | 4 |
| `tunisian_ar` | Tunisian Arabic | عسلامة، شنوة أحوالك؟ نحبك تحكيلي بالتونسي على نهار عادي في صفاقس وكيفاش الواحد ينظم وقتو. | 102 | 4 |

### 5.1 Saved data layout

| File pattern | Shape | Dtype | Meaning |
|---|---:|---|---|
| `{id}_prompt_ids.npy` | `(prompt_rows, 33)` | int64 | Actual MOSS prompt token/audio-code rows |
| `{id}_hidden.npy` | `(4, 4096)` | float32 | Captured post-RMSNorm hidden states |
| `{id}_native_logits.npy` | `(4, 155648)` | float32 | Native GGUF Q6_K-head logits |
| `{id}_generated_ids.npy` | `(4, 33)` | int64 | Delay-state generated rows used to advance capture |
| `{id}_metadata.json` | JSON | — | Prompt, model, capture point, dimensions, SHA256 |

The source matrix path is `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy`. It has shape `(155648, 4096)`, dtype `float16`, and SHA256 `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166`. The `.npy` file is 1,275,068,544 bytes including its 128-byte header; the FP16 tensor payload is 1,275,068,416 bytes. The FP32 materialized tensor payload occupies 2,550,136,832 bytes (2.375 GiB).

Fixture SHA256 values (hidden state arrays):

| Fixture | SHA256 |
|---|---|
| `short_en` | `2b54ba95402d6227608a511d9b2ea9bce93e652cd7f3a0a4f767f7e6e327d873` |
| `long_en` | `b7cf81de8cc89bb7640ac3be1f3ba71405359ffd82377f93b49feba4e840269e` |
| `short_ar` | `03a92c78f80f9d8777bb3963e34a48d1561b7f3319df5244e0f594dbc366d7e5` |
| `long_ar` | `e93417e127461b71a18ecd8a5ea9fe8e1d289d561a59cf51586ecc877149511b` |
| `tunisian_ar` | `f781be0c33fe66a8fbb7914e7a10b36c4cbdc794b614006d8617e148e52455a6` |

## 6. Projection implementation and correctness methodology

The comparison script memory-maps the original FP16 `.npy` file read-only, then creates one separate in-memory FP32 C-contiguous array using `np.asarray(w16, dtype=np.float32, order="C")`. The source matrix is never written. FP16-to-FP32 conversion is exact for every representable FP16 value; therefore both arrays encode the same matrix values, with different storage dtypes.

For every fixture position, the exact operations are:

```python
reference_logits = fp16_matrix @ hidden_state
candidate_logits = fp32_matrix @ hidden_state
```

Both produce a float32 output vector of length 155,648. The matrix is stored in `(vocabulary, hidden)` order, so the operation matches the output projection orientation. No vocabulary mask or token-selection transform is inserted into this isolated comparison. Native logits from the model are evaluated separately as a cross-check.

Metrics calculated for each state:

- Maximum and mean absolute error across all 155,648 logits.
- RMS error and relative L2 error.
- Cosine similarity using float64 accumulation for the metric calculation.
- Top-1 token equality; exact ordered Top-5 and Top-10 lists; set overlaps.
- Rank of the reference Top-1 in the candidate and vice versa.
- Rank movement for the union of both Top-5 sets.
- Reference and candidate Top-1 minus Top-2 logit margins.
- Repeatability of the measured matrix-vector output within each candidate.

## 7. Aggregate numerical results

| Metric | Result |
|---|---:|
| Full output vectors exactly equal | 20/20 |
| Maximum absolute error | 0.0 |
| Mean absolute error | 0.0 |
| RMS error | 0.0 |
| Relative L2 error | 0.0 |
| Cosine similarity | 1.0 |
| Top-1 agreement | 20/20 |
| Full Top-5 overlap | 20/20 |
| Full Top-10 overlap | 20/20 |
| Minimum reference Top-1/Top-2 margin | 12.37585 |
| Median reference Top-1/Top-2 margin | 17.43997 |

No Top-1 near-tie occurred in this sample: the smallest observed reference margin was 12.37585 logits. Because the complete FP16 and FP32 vectors are bit-identical, every token rank and every margin is identical between these two candidates for each tested state.

### 7.1 Per-position token results

The token IDs below are the actual ranked token IDs in the saved projection vectors. Each FP16 Top-5 list is exactly the same as the corresponding FP32 Top-5 list.

| Fixture | Pos. | Top-1 ID | Ordered Top-5 IDs | Ordered Top-10 IDs | Top-1/2 margin | Native Q6 Top-5 IDs | Native vs FP16 Top-5 overlap |
|---|---:|---:|---|---|---:|---|---:|
| `long_ar` | 0 | 151656 | `151656,151662,151653,151645,198` | `151656,151662,151653,151645,198,151652,51372,105661,69244,148697` | 18.01953 | `151656,151662,151653,151645,198` | 5/5 |
| `long_ar` | 1 | 151656 | `151656,151662,151645,198,151652` | `151656,151662,151645,198,151652,151653,69244,148697,51372,105661` | 23.31497 | `151656,151662,151645,198,151652` | 5/5 |
| `long_ar` | 2 | 151656 | `151656,151662,151645,151652,198` | `151656,151662,151645,151652,198,69244,148697,51372,105661,98343` | 19.67529 | `151656,151662,151645,198,151652` | 5/5 |
| `long_ar` | 3 | 151656 | `151656,151662,151645,151652,69244` | `151656,151662,151645,151652,69244,148697,105661,51372,98343,108559` | 19.12671 | `151656,151662,151645,69244,148697` | 4/5 |
| `long_en` | 0 | 151656 | `151656,151662,151653,151645,198` | `151656,151662,151653,151645,198,151652,105661,69244,51372,148697` | 18.21172 | `151656,151662,151653,151645,198` | 5/5 |
| `long_en` | 1 | 151656 | `151656,151662,151645,198,151652` | `151656,151662,151645,198,151652,69244,148697,108559,51372,105661` | 18.51630 | `151656,151662,151645,198,151652` | 5/5 |
| `long_en` | 2 | 151656 | `151656,151662,151645,151652,198` | `151656,151662,151645,151652,198,69244,148697,108559,51372,98343` | 21.06470 | `151656,151662,151645,151652,198` | 5/5 |
| `long_en` | 3 | 151656 | `151656,151662,151645,151652,69244` | `151656,151662,151645,151652,69244,148697,51372,98343,105661,108559` | 20.53241 | `151656,151662,151645,148697,69244` | 4/5 |
| `short_ar` | 0 | 151656 | `151656,151662,151653,151645,198` | `151656,151662,151653,151645,198,151652,51372,105661,148697,69244` | 14.78677 | `151656,151662,151653,151645,198` | 5/5 |
| `short_ar` | 1 | 151656 | `151656,151662,151645,198,151652` | `151656,151662,151645,198,151652,151653,69244,148697,51372,108559` | 15.53543 | `151656,151662,151645,198,151652` | 5/5 |
| `short_ar` | 2 | 151656 | `151656,151662,151645,151652,69244` | `151656,151662,151645,151652,69244,148697,198,108559,51372,98343` | 15.35974 | `151656,151662,151645,151652,69244` | 5/5 |
| `short_ar` | 3 | 151656 | `151656,151662,151645,151652,69244` | `151656,151662,151645,151652,69244,148697,108559,51372,98343,105661` | 17.65948 | `151656,151662,151645,69244,148697` | 4/5 |
| `short_en` | 0 | 151656 | `151656,151662,151653,151645,198` | `151656,151662,151653,151645,198,151652,51372,69244,148697,105661` | 16.95880 | `151656,151662,151653,151645,198` | 5/5 |
| `short_en` | 1 | 151656 | `151656,151662,151645,198,151652` | `151656,151662,151645,198,151652,151653,69244,148697,108559,51372` | 18.23517 | `151656,151662,151645,198,151652` | 5/5 |
| `short_en` | 2 | 151656 | `151656,151662,69244,148697,51372` | `151656,151662,69244,148697,51372,105661,108559,98343,79242,42626` | 12.37585 | `151656,151662,148697,69244,108559` | 4/5 |
| `short_en` | 3 | 151656 | `151656,151662,69244,148697,51372` | `151656,151662,69244,148697,51372,105661,108559,98343,152478,79242` | 14.50067 | `151656,151662,148697,69244,108559` | 4/5 |
| `tunisian_ar` | 0 | 151656 | `151656,151662,151653,151645,198` | `151656,151662,151653,151645,198,151652,51372,69244,105661,148697` | 14.90295 | `151656,151662,151653,151645,198` | 5/5 |
| `tunisian_ar` | 1 | 151656 | `151656,151662,151645,151652,198` | `151656,151662,151645,151652,198,69244,148697,51372,105661,108559` | 13.11115 | `151656,151662,151645,151652,198` | 5/5 |
| `tunisian_ar` | 2 | 151656 | `151656,151662,151645,151652,69244` | `151656,151662,151645,151652,69244,148697,105661,108559,51372,98343` | 17.22046 | `151656,151662,151645,148697,69244` | 4/5 |
| `tunisian_ar` | 3 | 151656 | `151656,151662,151645,151652,198` | `151656,151662,151645,151652,198,69244,148697,51372,105661,108559` | 14.03094 | `151656,151662,151645,151652,198` | 5/5 |

### 7.2 Native GGUF Q6_K cross-check

- Native Q6_K Top-1 agreed with extracted FP16 on 20/20 states.
- Native Q6_K Top-5 fully overlapped extracted FP16 on 14/20 states; the remaining states overlap in four of five entries.
- The native-vs-extracted-FP16 comparison is not expected to be bit-identical because the GGUF output head is Q6_K while the extracted reference is FP16.
- FP16-vs-FP32 remains bit-identical on all 20 states. The Q6_K differences do not represent FP16-to-FP32 candidate divergence.

Native Q6_K vs FP16 numerical-error range across the 20 states:

- Maximum absolute error: 0.468261719 to 1.72302246.
- Mean absolute error: 0.24470145 to 0.956204956.
- RMS error: 0.25876613 to 1.00251195.
- Relative L2 error: 0.0012694707 to 0.0017994717.
- Cosine similarity: 0.999999831 to 0.999999877.

## 8. Per-position performance results

Projection benchmark configuration: 5 warmups followed by 30 measured iterations for each candidate and each hidden state. MatVec and Argmax are timed separately. Wall-clock and process CPU time are both recorded. Fixtures run sequentially; candidate order alternates by fixture (FP16 then FP32 for alternating fixtures, FP32 then FP16 for the others). The benchmark excludes backbone execution and audio decoding.

| Fixture | Pos. | FP16 MatVec median (ms) | FP32 MatVec median (ms) | Speedup | FP16 p90 (ms) | FP32 p90 (ms) | FP16 CPU median (ms) | FP32 CPU median (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `long_ar` | 0 | 1896.236 | 112.931 | 16.79× | 2068.706 | 119.475 | 2092.493 | 224.920 |
| `long_ar` | 1 | 1764.452 | 112.420 | 15.70× | 1869.911 | 129.021 | 1962.271 | 224.423 |
| `long_ar` | 2 | 1762.432 | 112.113 | 15.72× | 1835.115 | 119.020 | 1957.830 | 224.075 |
| `long_ar` | 3 | 1768.590 | 118.426 | 14.93× | 1826.567 | 131.048 | 1962.398 | 235.915 |
| `long_en` | 0 | 1667.008 | 118.317 | 14.09× | 1806.492 | 130.964 | 1861.944 | 234.920 |
| `long_en` | 1 | 1664.612 | 120.279 | 13.84× | 1767.361 | 160.569 | 1867.802 | 240.137 |
| `long_en` | 2 | 1684.721 | 113.764 | 14.81× | 1800.352 | 121.211 | 1881.752 | 225.749 |
| `long_en` | 3 | 1670.085 | 115.960 | 14.40× | 1744.310 | 128.192 | 1867.042 | 231.893 |
| `short_ar` | 0 | 1806.252 | 128.249 | 14.08× | 1981.476 | 161.415 | 2005.676 | 255.911 |
| `short_ar` | 1 | 1829.776 | 122.323 | 14.96× | 1927.287 | 148.623 | 2024.318 | 242.415 |
| `short_ar` | 2 | 1782.954 | 113.595 | 15.70× | 1888.695 | 119.288 | 1981.975 | 225.583 |
| `short_ar` | 3 | 1853.894 | 111.905 | 16.57× | 2071.920 | 118.452 | 2047.484 | 223.897 |
| `short_en` | 0 | 1662.014 | 119.627 | 13.89× | 1843.626 | 129.383 | 1863.774 | 239.600 |
| `short_en` | 1 | 1649.847 | 115.499 | 14.28× | 1915.257 | 124.797 | 1846.515 | 231.496 |
| `short_en` | 2 | 1806.364 | 113.872 | 15.86× | 1914.758 | 121.722 | 1998.876 | 227.834 |
| `short_en` | 3 | 1620.894 | 116.058 | 13.97× | 1856.330 | 129.814 | 1814.801 | 232.016 |
| `tunisian_ar` | 0 | 1842.001 | 105.733 | 17.42× | 2287.285 | 133.423 | 2038.210 | 211.730 |
| `tunisian_ar` | 1 | 1540.791 | 191.948 | 8.03× | 1856.047 | 204.830 | 1744.458 | 384.024 |
| `tunisian_ar` | 2 | 1490.637 | 122.957 | 12.12× | 1991.099 | 183.185 | 1665.124 | 243.109 |
| `tunisian_ar` | 3 | 1518.202 | 132.682 | 11.44× | 2031.370 | 179.317 | 1725.715 | 266.369 |

### 8.1 Full wall-time distribution for every state

Each cell is `median / mean / P90 / population-SD / min / max` in milliseconds across the 30 measured MatVec iterations for that exact hidden state.

| Fixture | Pos. | FP16 wall-time distribution (ms) | FP32 wall-time distribution (ms) |
|---|---:|---|---|
| `long_ar` | 0 | 1896.24 / 1890.95 / 2068.71 / 142.22 / 1636.55 / 2235.95 | 112.93 / 114.37 / 119.48 / 4.39 / 108.58 / 127.29 |
| `long_ar` | 1 | 1764.45 / 1759.08 / 1869.91 / 95.89 / 1583.26 / 1973.55 | 112.42 / 115.87 / 129.02 / 8.59 / 107.51 / 140.24 |
| `long_ar` | 2 | 1762.43 / 1753.61 / 1835.12 / 55.87 / 1647.79 / 1862.63 | 112.11 / 113.11 / 119.02 / 4.49 / 107.30 / 128.14 |
| `long_ar` | 3 | 1768.59 / 1752.64 / 1826.57 / 64.59 / 1609.79 / 1882.57 | 118.43 / 120.61 / 131.05 / 9.58 / 107.39 / 149.60 |
| `long_en` | 0 | 1667.01 / 1689.01 / 1806.49 / 71.26 / 1563.27 / 1834.34 | 118.32 / 120.34 / 130.96 / 7.35 / 108.39 / 135.02 |
| `long_en` | 1 | 1664.61 / 1675.01 / 1767.36 / 75.28 / 1549.73 / 1866.07 | 120.28 / 124.97 / 160.57 / 18.79 / 103.40 / 178.83 |
| `long_en` | 2 | 1684.72 / 1689.77 / 1800.35 / 69.17 / 1571.07 / 1839.27 | 113.76 / 115.07 / 121.21 / 6.23 / 107.94 / 135.97 |
| `long_en` | 3 | 1670.09 / 1673.74 / 1744.31 / 56.60 / 1588.98 / 1810.13 | 115.96 / 118.70 / 128.19 / 11.15 / 108.27 / 168.13 |
| `short_ar` | 0 | 1806.25 / 1809.59 / 1981.48 / 113.21 / 1562.95 / 2011.87 | 128.25 / 133.28 / 161.42 / 18.56 / 109.92 / 173.28 |
| `short_ar` | 1 | 1829.78 / 1786.60 / 1927.29 / 126.66 / 1553.21 / 1968.79 | 122.32 / 125.07 / 148.62 / 13.43 / 109.45 / 160.44 |
| `short_ar` | 2 | 1782.95 / 1784.15 / 1888.70 / 90.68 / 1578.50 / 1984.87 | 113.60 / 113.76 / 119.29 / 4.40 / 106.61 / 125.55 |
| `short_ar` | 3 | 1853.89 / 1884.61 / 2071.92 / 136.05 / 1587.67 / 2131.49 | 111.91 / 113.30 / 118.45 / 5.47 / 107.24 / 131.59 |
| `short_en` | 0 | 1662.01 / 1688.01 / 1843.63 / 122.67 / 1523.06 / 1942.24 | 119.63 / 121.09 / 129.38 / 7.00 / 109.25 / 145.62 |
| `short_en` | 1 | 1649.85 / 1699.81 / 1915.26 / 139.21 / 1520.06 / 1985.62 | 115.50 / 116.73 / 124.80 / 5.68 / 108.97 / 129.95 |
| `short_en` | 2 | 1806.36 / 1777.72 / 1914.76 / 125.28 / 1519.15 / 1981.89 | 113.87 / 114.58 / 121.72 / 4.93 / 107.42 / 125.60 |
| `short_en` | 3 | 1620.89 / 1663.36 / 1856.33 / 126.07 / 1525.29 / 1962.34 | 116.06 / 118.80 / 129.81 / 8.36 / 108.52 / 136.55 |
| `tunisian_ar` | 0 | 1842.00 / 1889.50 / 2287.28 / 266.59 / 1471.01 / 2444.17 | 105.73 / 111.67 / 133.42 / 20.93 / 94.28 / 187.22 |
| `tunisian_ar` | 1 | 1540.79 / 1597.44 / 1856.05 / 206.50 / 1329.83 / 2146.21 | 191.95 / 178.87 / 204.83 / 33.32 / 96.00 / 208.08 |
| `tunisian_ar` | 2 | 1490.64 / 1576.53 / 1991.10 / 272.53 / 1270.52 / 2290.87 | 122.96 / 133.56 / 183.19 / 28.87 / 97.57 / 192.60 |
| `tunisian_ar` | 3 | 1518.20 / 1594.63 / 2031.37 / 251.90 / 1276.20 / 2214.90 | 132.68 / 133.26 / 179.32 / 33.26 / 93.02 / 191.86 |

### 8.2 Distribution across the 20 measured states

| Statistic across per-state summaries | FP16 mmap | FP32 materialized |
|---|---:|---:|
| Median of per-state MatVec medians (ms) | 1723.576 | 116.009 |
| Mean of per-state MatVec medians (ms) | 1714.088 | 120.933 |
| Minimum per-state MatVec median (ms) | 1490.637 | 105.733 |
| Maximum per-state MatVec median (ms) | 1896.236 | 191.948 |
| Median per-state P90 (ms) | 1879.303 | 129.598 |
| Median per-state process-CPU median (ms) | 1919.791 | 231.955 |
| Median per-state Argmax median (ms) | 0.081 | 0.077 |
| Median first-call MatVec wall time (ms) | 1785.822 | 113.902 |

The median speedup calculated per hidden state is 14.606× (minimum 8.027×, maximum 17.421×). The aggregate medians in the manifest are medians across the 20 per-state medians; they are not a single pooled timing distribution.

Argmax is negligible relative to MatVec: the median of per-state Argmax medians is approximately 0.0809 ms for FP16 and 0.0768 ms for FP32. The observed gain comes from matrix-vector execution, not token selection.

### 8.3 Cold/first-call and conversion costs

- FP32 conversion time: 2403.092 ms.
- FP16 first-call MatVec wall-time median across states: 1785.822 ms.
- FP32 first-call MatVec wall-time median across states: 113.902 ms.
- The first-call measurement is stored separately from the 5 warmups and 30 steady-state measurements.
- Conversion is a one-time initialization cost and is not included in steady-state MatVec latency.
- A rough isolated projection break-even estimate is 1.49 projected tokens, using conversion_ms divided by the difference between the median-of-state MatVec medians. This is only a projection-level estimate; real runtime initialization, memory coexistence, and model scheduling can change it.

## 9. Memory and system pressure observations

The experiment was not the M-Exp 3C coexistence test. It loaded the extracted head and benchmark fixtures in the validation process; the MOSS backbone was not resident alongside the FP32 head during projection benchmarking.

| Measurement | Before projection conversion | After conversion | End of benchmark |
|---|---:|---:|---:|
| MemAvailable (MiB) | 12544.77 | 10179.59 | 9244.91 |
| SwapFree (MiB) | 15862.4 | 15860.04 | 15441.33 |
| System pswpin pages | 128588 | 128588 | 151906 |
| System pswpout pages | 282417 | 282933 | 397101 |
| Process RSS after conversion (MiB) | — | 3670.32 | — |
| Process peak RSS (MiB) | — | — | 6125.35 |

- Physical RAM reported: 15778.84 MiB.
- FP32 matrix payload: 2432.00 MiB.
- MemAvailable fell by 3299.86 MiB between the start and end snapshots.
- SwapFree fell by 421.07 MiB over the same interval.
- `/proc/vmstat` page-in/page-out counters are system-wide. Their increase cannot be attributed exclusively to this process. The run remained above its configured 5 GiB MemAvailable guard and below its 8 GiB process peak-RSS guard.
- The 3B measurements do not establish whether the 2.37 GiB FP32 head can coexist with the loaded MOSS backbone under real inference pressure. That is the central M-Exp 3C question.

GPU during capture:

- Before capture: `NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 8, 3891, 38`.
- After backbone close: `NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 122, 3776, 44`.
- Final post-run observation: 8 MiB used / 3891 MiB free; no capture or benchmark process remained running.

## 10. Independent fixture recapture and reproducibility

A second fresh backbone process reran the same five prompts using the same GGUF, bridge binary, GPU-layer count, decode-thread setting, prompt construction, embedding tables, and deterministic delay-state configuration. The comparison script then loaded both fixture directories and compared arrays directly.

| Data type | Exact equality |
|---|---:|
| Prompt token/audio rows | PASS |
| Hidden-state arrays | PASS |
| Native logits arrays | PASS |
| Generated 33-channel rows | PASS |

Per-fixture SHA256 equality for hidden states and native logits:

| Fixture | Hidden SHA256 | Native-logits SHA256 |
|---|---|---|
| `short_en` | `2b54ba95402d6227608a511d9b2ea9bce93e652cd7f3a0a4f767f7e6e327d873` | `5d7884d82847241a6da1a0d1fc3d9cb07b1c301e0a7d812b5cf90af618fa3380` |
| `long_en` | `b7cf81de8cc89bb7640ac3be1f3ba71405359ffd82377f93b49feba4e840269e` | `b679ab49a82a3f8462d4256f7b5e7443328a9199d28ae6dbfa1d07ee0bb6f871` |
| `short_ar` | `03a92c78f80f9d8777bb3963e34a48d1561b7f3319df5244e0f594dbc366d7e5` | `7f0b9e65c1a71bc2cecdf89bf87d922f96ee25101010b195da2d754806b04202` |
| `long_ar` | `e93417e127461b71a18ecd8a5ea9fe8e1d289d561a59cf51586ecc877149511b` | `114bd7a6e37fc81393489eeb29b3110f066768a3c64a47e2bc9a642a51754f86` |
| `tunisian_ar` | `f781be0c33fe66a8fbb7914e7a10b36c4cbdc794b614006d8617e148e52455a6` | `68ea525b14b044a0f2db8731475f67876dafcbc2fda4a8a70d0afe30532ce011` |

The repeated capture is an independent process-level reproducibility check. It is not a second independently trained model or a different hardware/BLAS implementation.

## 11. Source and protected-file integrity

- Source LM-Head before: `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166`.
- Source LM-Head after:  `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166`.
- Source unchanged: **True**.

| Protected file | Expected SHA256 | Actual SHA256 | Match |
|---|---|---|---|
| `src/drama3_optimized_engine.py` | `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` | `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` | PASS |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` | PASS |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` | PASS |
| `experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py` | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157` | PASS |

All protected files unchanged: **True**.

## 12. Artifact inventory

### Scripts

- `experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py` — uses the existing bridge APIs and MOSS prompt/delay-state code to capture fixtures.
- `experiments/M-Exp3A-PyShare-and-Experiments/exp3b_real_hidden_validation.py` — validates numerical parity, native-head differences, timing, repeatability, and hashes.

### Primary fixtures

| Artifact | Contents |
|---|---|
| `capture_manifest.json` | 12,170 bytes |
| `long_ar_generated_ids.npy` | 1,184 bytes |
| `long_ar_hidden.npy` | 65,664 bytes |
| `long_ar_metadata.json` | 1,191 bytes |
| `long_ar_native_logits.npy` | 2,490,496 bytes |
| `long_ar_prompt_ids.npy` | 24,944 bytes |
| `long_en_generated_ids.npy` | 1,184 bytes |
| `long_en_hidden.npy` | 65,664 bytes |
| `long_en_metadata.json` | 1,112 bytes |
| `long_en_native_logits.npy` | 2,490,496 bytes |
| `long_en_prompt_ids.npy` | 20,456 bytes |
| `short_ar_generated_ids.npy` | 1,184 bytes |
| `short_ar_hidden.npy` | 65,664 bytes |
| `short_ar_metadata.json` | 1,056 bytes |
| `short_ar_native_logits.npy` | 2,490,496 bytes |
| `short_ar_prompt_ids.npy` | 18,344 bytes |
| `short_en_generated_ids.npy` | 1,184 bytes |
| `short_en_hidden.npy` | 65,664 bytes |
| `short_en_metadata.json` | 1,028 bytes |
| `short_en_native_logits.npy` | 2,490,496 bytes |
| `short_en_prompt_ids.npy` | 16,232 bytes |
| `tunisian_ar_generated_ids.npy` | 1,184 bytes |
| `tunisian_ar_hidden.npy` | 65,664 bytes |
| `tunisian_ar_metadata.json` | 1,194 bytes |
| `tunisian_ar_native_logits.npy` | 2,490,496 bytes |
| `tunisian_ar_prompt_ids.npy` | 27,056 bytes |

### Independent recapture

| Artifact | Contents |
|---|---|
| `capture_manifest.json` | 12,172 bytes |
| `long_ar_generated_ids.npy` | 1,184 bytes |
| `long_ar_hidden.npy` | 65,664 bytes |
| `long_ar_metadata.json` | 1,191 bytes |
| `long_ar_native_logits.npy` | 2,490,496 bytes |
| `long_ar_prompt_ids.npy` | 24,944 bytes |
| `long_en_generated_ids.npy` | 1,184 bytes |
| `long_en_hidden.npy` | 65,664 bytes |
| `long_en_metadata.json` | 1,112 bytes |
| `long_en_native_logits.npy` | 2,490,496 bytes |
| `long_en_prompt_ids.npy` | 20,456 bytes |
| `short_ar_generated_ids.npy` | 1,184 bytes |
| `short_ar_hidden.npy` | 65,664 bytes |
| `short_ar_metadata.json` | 1,056 bytes |
| `short_ar_native_logits.npy` | 2,490,496 bytes |
| `short_ar_prompt_ids.npy` | 18,344 bytes |
| `short_en_generated_ids.npy` | 1,184 bytes |
| `short_en_hidden.npy` | 65,664 bytes |
| `short_en_metadata.json` | 1,028 bytes |
| `short_en_native_logits.npy` | 2,490,496 bytes |
| `short_en_prompt_ids.npy` | 16,232 bytes |
| `tunisian_ar_generated_ids.npy` | 1,184 bytes |
| `tunisian_ar_hidden.npy` | 65,664 bytes |
| `tunisian_ar_metadata.json` | 1,194 bytes |
| `tunisian_ar_native_logits.npy` | 2,490,496 bytes |
| `tunisian_ar_prompt_ids.npy` | 27,056 bytes |

### Results

| Artifact | Contents |
|---|---|
| `fixture_repeatability.json` | 7,274 bytes |
| `hash_verification.json` | 2,214 bytes |
| `long_ar.json` | 37,740 bytes |
| `long_ar_p00_fp16_logits.npy` | 622,720 bytes |
| `long_ar_p00_fp32_logits.npy` | 622,720 bytes |
| `long_ar_p01_fp16_logits.npy` | 622,720 bytes |
| `long_ar_p01_fp32_logits.npy` | 622,720 bytes |
| `long_ar_p02_fp16_logits.npy` | 622,720 bytes |
| `long_ar_p02_fp32_logits.npy` | 622,720 bytes |
| `long_ar_p03_fp16_logits.npy` | 622,720 bytes |
| `long_ar_p03_fp32_logits.npy` | 622,720 bytes |
| `long_en.json` | 37,356 bytes |
| `long_en_p00_fp16_logits.npy` | 622,720 bytes |
| `long_en_p00_fp32_logits.npy` | 622,720 bytes |
| `long_en_p01_fp16_logits.npy` | 622,720 bytes |
| `long_en_p01_fp32_logits.npy` | 622,720 bytes |
| `long_en_p02_fp16_logits.npy` | 622,720 bytes |
| `long_en_p02_fp32_logits.npy` | 622,720 bytes |
| `long_en_p03_fp16_logits.npy` | 622,720 bytes |
| `long_en_p03_fp32_logits.npy` | 622,720 bytes |
| `real_hidden_validation_report_short_original.md` | 6,184 bytes |
| `run_manifest.json` | 13,175 bytes |
| `short_ar.json` | 37,436 bytes |
| `short_ar_p00_fp16_logits.npy` | 622,720 bytes |
| `short_ar_p00_fp32_logits.npy` | 622,720 bytes |
| `short_ar_p01_fp16_logits.npy` | 622,720 bytes |
| `short_ar_p01_fp32_logits.npy` | 622,720 bytes |
| `short_ar_p02_fp16_logits.npy` | 622,720 bytes |
| `short_ar_p02_fp32_logits.npy` | 622,720 bytes |
| `short_ar_p03_fp16_logits.npy` | 622,720 bytes |
| `short_ar_p03_fp32_logits.npy` | 622,720 bytes |
| `short_en.json` | 37,587 bytes |
| `short_en_p00_fp16_logits.npy` | 622,720 bytes |
| `short_en_p00_fp32_logits.npy` | 622,720 bytes |
| `short_en_p01_fp16_logits.npy` | 622,720 bytes |
| `short_en_p01_fp32_logits.npy` | 622,720 bytes |
| `short_en_p02_fp16_logits.npy` | 622,720 bytes |
| `short_en_p02_fp32_logits.npy` | 622,720 bytes |
| `short_en_p03_fp16_logits.npy` | 622,720 bytes |
| `short_en_p03_fp32_logits.npy` | 622,720 bytes |
| `tunisian_ar.json` | 37,754 bytes |
| `tunisian_ar_p00_fp16_logits.npy` | 622,720 bytes |
| `tunisian_ar_p00_fp32_logits.npy` | 622,720 bytes |
| `tunisian_ar_p01_fp16_logits.npy` | 622,720 bytes |
| `tunisian_ar_p01_fp32_logits.npy` | 622,720 bytes |
| `tunisian_ar_p02_fp16_logits.npy` | 622,720 bytes |
| `tunisian_ar_p02_fp32_logits.npy` | 622,720 bytes |
| `tunisian_ar_p03_fp16_logits.npy` | 622,720 bytes |
| `tunisian_ar_p03_fp32_logits.npy` | 622,720 bytes |

The five per-prompt JSON result files contain all 20 position-level correctness records, native-vs-FP16 and native-vs-FP32 metrics, timing distributions, first-call timing, and deterministic repeatability flags. Forty projection output vectors are retained as separate `.npy` files (FP16 reference and FP32 candidate for each of the 20 states).

## 13. Limitations and interpretation

1. **Backbone quantization:** hidden states were produced by the real Q4_K_M MOSS backbone. This does not establish behavior with the original BF16 Hugging Face backbone.
2. **Native head quantization:** native GGUF logits come from a Q6_K output head. Their small numerical differences versus the extracted FP16 matrix are expected quantization differences and are reported separately.
3. **Sample size:** five prompts and four positions each provide 20 real states. This is a useful representative validation set, not exhaustive coverage of all prompts, token contexts, or model states.
4. **Autoregressive continuation:** the fixture capture advanced the backbone using the existing native GGUF logits and delay-state sampler. The experiment then compared FP16 and FP32 projections offline on those captured states. It did not run two complete autoregressive loops, one driven by FP16 and one driven by FP32, and compare their resulting continuations.
5. **Token processing:** the isolated comparison checks raw text-head logits and their rankings. It does not re-run every downstream runtime vocabulary mask, sampling policy, repetition penalty, stop condition, or audio/text scheduling branch independently under both candidate heads. The capture metadata records the deterministic delay-state behavior used to produce fixtures.
6. **Audio path:** audio codebook logits were generated by the existing extracted FP32 audio heads during fixture capture. This experiment does not compare audio-head alternatives or assess decoded waveform quality.
7. **Performance scope:** timings are isolated CPU projections with two OpenBLAS threads. They exclude backbone execution, synchronization, end-to-end token loop overhead, audio decoding, and file-backed runtime initialization.
8. **Memory coexistence:** the FP32 matrix was not tested concurrently with the loaded backbone. System-wide swap counters changed during the run; attribution is not possible from these counters alone.
9. **Platform scope:** performance was measured on one machine, one NumPy/OpenBLAS build, and one thread setting. Other BLAS builds and CPU architectures may behave differently.

## 14. Reproduction commands

Run from the project root `/home/kali/Desktop/Drama3-AirLLM/`. These commands use the existing PyShare interpreter and existing model/bridge files. The capture commands require empty output directories; the existing populated directories must not be overwritten. For a fresh reproduction, choose new output directories and point the validation script at the new fixture directory, while retaining a separate results directory.

```bash
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py --output-dir experiments/moss_m_exp3b/fixtures_reproduction --positions 4 --ngl 16 --threads 4
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py --output-dir experiments/moss_m_exp3b/fixtures_reproduction_repeat --positions 4 --ngl 16 --threads 4
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/exp3b_real_hidden_validation.py --fixtures-dir experiments/moss_m_exp3b/fixtures_reproduction --results-dir experiments/moss_m_exp3b/results_reproduction --threads 2 --warmup 5 --iterations 30
```

The saved experiment has already been validated from the original `fixtures/`, `fixtures_repeat/`, and `results/` directories. The reproduction commands above use new directory names to avoid overwriting those completed artifacts.

## 15. Final engineering decision

**GO — proceed to M-Exp 3C.**

Evidence supporting this decision:

- The bridge returned the final normalized MOSS hidden state at the precise pre-output-projection graph location.
- 20/20 real hidden states yielded bit-identical FP16 and FP32 full logits vectors.
- Top-1, complete Top-5, and complete Top-10 rankings matched on 20/20 states.
- Five prompts were recaptured in an independent process with all relevant arrays bit-identical.
- The median of per-state isolated MatVec speedups was 14.606×; the FP32 conversion cost was 2.403 s.
- The original source matrix and all protected production hashes remained unchanged.

M-Exp 3C should now test the FP32 head while the same Q4_K_M backbone is loaded, with RAM headroom, peak RSS, swap behavior, GPU memory, initialization cost, and actual inference latency measured together. Keep BF16-backbone validation and a full dual-path autoregressive continuation comparison as explicit later research items. **Do not integrate into the production runtime based on M-Exp 3B alone.**
