# Alternative Inference Architectures Comparison

Evaluation of candidate approaches for running **Fish Audio Drama 3 (`35.9B` / `38.65 GiB`)** on **RTX 3050 4GB VRAM + 16GB RAM (5.6 GiB available) + 93 GiB free NVMe**.

| Approach | Drama 3 Compatibility | Peak VRAM | Peak RAM | Disk Needed | Speed | Complexity |
|---|---|---|---|---|---|---|
| **1. Stock AirLLM (`lyogavin/airllm`)** | **No** (no `FishOmniModel`, no `bsgemm-moe`, no MTP tower/DAC) | ~1–2 GiB (if adapted) | ~2–3 GiB | ~74 GiB (splits copy) | Slow (SSD-bound) | Low (fails immediately) |
| **2. SGLang-Omni (official)** | **Full** | **>40 GiB** (requires entire 36.9 GiB model + KV pool in VRAM; no disk streaming; `sm_80+` FP8/Triton) | ~10+ GiB | ~39 GiB | Fast on H100/H200 | Low (OOMs immediately on 4GB) |
| **3. vLLM-Omni (official)** | **Full** | **>40 GiB** (no layer/expert SSD streaming for 36B FP8) | ~10+ GiB | ~39 GiB | Fast on 80GB GPU | Low (OOMs immediately on 4GB) |
| **4. `accelerate` `device_map="auto"` / disk offload** | **No** (no `FishOmniModel` or `bsgemm-moe` in `transformers`; loads whole layer's 256 experts = 1.5 GiB BF16 at once, slow `dispatch_model` hooks) | ~2–3 GiB (if custom model) | **OOM risk** (accelerate CPU offload buffers + 16GB RAM limit) | ~39 GiB (+ offload dir) | Very slow | Medium |
| **5. `transformers` + `bitsandbytes` NF4** | **No** (Drama 3 experts are already FP8 `[128,128]` and `36B` NF4 still needs ~18–20 GiB VRAM; doesn't fit 4GB) | ~20 GiB | ~20+ GiB | ~50+ GiB | N/A (OOMs 4GB) | Medium |
| **6. Custom Hybrid SSD-Streamed PyTorch Engine (AirLLM-style + Expert Streaming + FP8->BF16 Dequant)** | **Full** (implements exact `FishOmniModel` math from `sglang-omni` spec: GatedDeltaNet + GQA + Top-8 FP8 experts + AudioDecoder MTP + DAC vocoder) | **< 1.8 GiB** (target < 1.0 GiB backbone, ~1.8 GiB vocoder) | **< 2.5 GiB** (streams directly via `safe_open` from 15 HF shards; optional small LRU cache) | **38.65 GiB** (zero checkpoint duplication) | Very slow (`~3–8 s/frame` SSD-bound; ~5–15 min for short clip) | High (custom PyTorch runner) |

## Architectural Choice

**Approach 6 (Custom Hybrid SSD-Streamed PyTorch Engine)** is the only technically viable path that satisfies ALL hardware constraints (`<= 4 GiB VRAM`, `<= 5.6 GiB available RAM`, `93 GiB free SSD`, `sm_86` Ampere without FP8 Tensor Cores) while preserving exact `FishOmniModel` mathematical fidelity (without lossy re-quantization).

### Key Design Decisions for Approach 6
1. **Zero Checkpoint Duplication**: Read directly from the 15 HF `.safetensors` shards using `model.safetensors.index.json` + `safetensors.safe_open(..., framework="pt")` memory-mapped random access. Saves ~37 GiB of disk space.
2. **Per-Expert On-Demand Streaming + Blockwise FP8->BF16 Dequantization**:
   - Each layer's non-expert weights (`59–71 MiB` BF16) load to GPU, compute attention + router logits, determine the `top-8` routed experts per token, and load **only those 8 experts** (`8 * 3 MiB = 24 MiB` FP8 -> `48 MiB` BF16) from NVMe!
   - During prefill of `T` prompt tokens, load only the union of active experts per layer (with a chunked or per-expert loop so VRAM never exceeds ~200 MiB for experts).
3. **Host-Side `embed_tokens` + Sliced `lm_head`**:
   - Keep `embed_tokens` (`0.962 GiB`) on disk (`safe_open.get_slice` row lookup per token ID!) or CPU mmap — zero GPU VRAM, <5 MiB RAM!
   - Slice `lm_head` (`0.962 GiB`) once at startup to ONLY the `4,097` samplable rows (`eos_token_id=248046` + `248099..252194`) -> **`16.0 MiB`**, kept resident on GPU or streamed!
4. **Audio Decoder Tower (`2.28 GiB`)**:
   - Either stream its 13 layers (`~170 MiB` each) from SSD/RAM cache per frame (`< 200 MiB` VRAM), OR keep `codebook_embeddings` (`160 MiB`) + `codebook_heads` (`144 MiB`) + tower layers streamed sequentially so total peak VRAM stays under **1.5 GiB** during generation.
5. **Sequential Phase Execution with DAC Vocoder (`codec.pth`, `1.74 GiB`)**:
   - If using reference audio, run DAC encoder first (on GPU or CPU), then free DAC before starting backbone/tower generation.
   - After all frames are generated, free backbone/tower KV/state caches (~150 MiB), load DAC decoder (`codec.pth`), and synthesize the 44.1 kHz `.wav` audio.
