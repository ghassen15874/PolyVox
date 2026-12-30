# M-Exp 3B — Real Hidden-State Validation

Generated: 2026-12-10 12:17:52 -0500

## Decision

**GO** — proceed to M-Exp 3C memory-coexistence validation for the existing Q4_K_M MOSS runtime path. The FP32 and FP16 projections were bit-identical on all 20 real hidden states, including complete token ranking. This decision does not authorize runtime integration.

## Capture provenance

- Fixtures: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3b/fixtures` (5 prompts, 20 hidden states).
- Capture API: `llama_get_embeddings_ith(ctx, -1)` through the existing bridge.
- Capture point: final Qwen3 RMSNorm output, immediately before the GGUF output projection.
- Backbone: existing Q4_K_M GGUF; native output head is Q6_K; output norm is F32.
- Prompt inputs: existing MOSS `build_generation_prompt`, 33-channel token rows, extracted token/audio embeddings, and the existing deterministic greedy delay-state loop.
- Native logits were saved from `llama_get_logits_ith`; they are Q6_K GGUF output-head logits sourced from `lm_heads.0.weight` through the existing extraction remap to `lm_head.weight`. They are compared separately from the extracted FP16 source head.

## Projection parity

- Exact full-vector matches: 20/20.
- Top-1 matches: 20/20.
- Full Top-5 overlaps: 20/20.
- Full Top-10 overlaps: 20/20.
- Maximum absolute error, mean absolute error, RMS error, and relative L2 error: all exactly `0.0` for every fixture.
- Cosine similarity: `1.0` within floating-point representation for every fixture.
- Top-1/top-2 reference margin: minimum `12.3759`, median `17.4400`; no near-tie top-1 cases were observed in this fixture set.
- Top-5 and Top-10 token ranks are unchanged because the complete output vectors are bit-identical.
- FP16 median MatVec across fixtures: 1723.57631 ms.
- FP32 median MatVec across fixtures: 116.00926 ms.
- Median speedup across fixtures: 14.606× (range 8.027–17.421×).
- FP16/FP32 Argmax median: `0.0809 ms` / `0.0768 ms`; Argmax is negligible compared with MatVec.
- FP16/FP32 process-CPU median: `1919.79 ms` / `231.95 ms`.

| Prompt | Language | Positions | Top-1 parity | Top-5 full overlap | FP16 median | FP32 median | Median speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| long_ar | Arabic | 4 | 4/4 | 4/4 | 1766.5210 ms | 112.6755 ms | 15.68× |
| long_en | English | 4 | 4/4 | 4/4 | 1668.5464 ms | 117.1387 ms | 14.24× |
| short_ar | Arabic | 4 | 4/4 | 4/4 | 1818.0145 ms | 117.9590 ms | 15.41× |
| short_en | English | 4 | 4/4 | 4/4 | 1655.9303 ms | 115.7787 ms | 14.30× |
| tunisian_ar | Tunisian Arabic | 4 | 4/4 | 4/4 | 1529.4962 ms | 127.8197 ms | 11.97× |

### Native GGUF head cross-check

- Native Q6_K GGUF Top-1 agreed with the extracted FP16 head on `20/20` states.
- Native Q6_K Top-5 had full `5/5` overlap on `14/20` states; the other six states had `4/5` overlap.
- Native-vs-FP16 cosine similarity ranged from `0.99999983` to `0.99999988`.
- These differences are from Q6_K output-head quantization. FP16 and FP32 candidates still match each other exactly on every state.

### Independent fixture recapture

The five prompts were run a second time in a fresh backbone process using the same GGUF, bridge, GPU-layer count, thread configuration, prompts, and greedy delay-state settings. All `20/20` hidden states, native logits, generated token rows, and prompt token IDs were bit-identical. See `fixture_repeatability.json` and `../fixtures_repeat/`.

## Interpretation and limitations

- FP16 is the reference matrix extracted from `lm_heads.0.weight`; FP32 is a value-preserving materialization of those same FP16 values.
- Native GGUF logits are retained as an additional reference. The GGUF output tensor is Q6_K, so native-vs-FP16 differences include output-head quantization.
- Hidden states come from the existing Q4_K_M quantized backbone, not the original BF16 Hugging Face backbone. This is a real MOSS AR execution path and supports the next memory-coexistence test on this same runtime path; it does not establish BF16-backbone equivalence.
- Captured continuations use deterministic greedy choices and the existing delay-state implementation. They establish projection behavior at the sampled autoregressive positions, not full continuation equivalence under stochastic production sampling.
- This stage does not test simultaneous FP32 head and backbone memory coexistence, audio quality, or end-to-end synthesis.
- Performance is isolated projection timing; backbone latency is excluded. Conversion time is reported separately.

## Memory and integrity

- FP32 conversion: 2403.092 ms; process peak RSS: 6125.4 MiB.
- MemAvailable before: 12544.8 MiB; after: 9244.9 MiB.
- Swap used before: 303.6 MiB; after: 724.7 MiB. Global swap page counters increased during the run; this activity cannot be attributed exclusively to the benchmark. The available-memory guard remained above 5 GiB throughout.
- Source matrix unchanged: True; all protected hashes match: True.
- GPU memory after backbone teardown: 8 MiB used / 3891 MiB free.

## Reproduction

```bash
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py --output-dir experiments/moss_m_exp3b/fixtures --positions 4 --ngl 16 --threads 4
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/capture_moss_real_hidden_states.py --output-dir experiments/moss_m_exp3b/fixtures_repeat --positions 4 --ngl 16 --threads 4
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/M-Exp3A-PyShare-and-Experiments/exp3b_real_hidden_validation.py --fixtures-dir experiments/moss_m_exp3b/fixtures --results-dir experiments/moss_m_exp3b/results --threads 2 --warmup 5 --iterations 30
```

## Recommendation

**GO** — proceed to M-Exp 3C to test FP32 materialization while the same Q4_K_M MOSS backbone is loaded. Keep the BF16-backbone and full TTS/audio-quality questions open for later validation. Do not integrate into runtime based on this experiment alone.
