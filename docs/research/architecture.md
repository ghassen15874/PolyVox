# Fish Audio Drama 3 Architecture Analysis

Inspected directly from `huggingface.co/fishaudio/drama-3` (`config.json`, `model.safetensors.index.json`, HTTP Range header inspection of all 15 `.safetensors` shards) and the official reference implementation in `sglang-omni` (`sglang_omni/models/fishaudio_drama3/`).

## 1. High-Level Overview

- **Model Class**: `FishOmniModel` (`model_type: "fish_omni"`, schema v1, `speech_template_version: "reference-bracket-v1"`)
- **Total Parameters**: **`35.902 B`** (`36.876 GiB` in 15 safetensors shards) + **`codec.pth`** (`1,784.42 MiB` / `1.74 GiB` DAC vocoder/encoder) = **`38.65 GiB`** total repository size.
- **Active Parameters per Frame**: ~**`3.1 B`** (backbone active ~`1.8–2.0 B` + 13-layer audio decoder tower ~`1.22 B`).
- **Audio Codec Frame Rate**: `sample_rate = 44100 Hz`, `hop_length = 2 * 4 * 8 * 8 = 512`, `frame_length = 512 * 4 = 2048` samples/frame (~**`21.53 Hz`** / ~`46.44 ms` per frame).
- **Codebooks**: `10` codebooks (`codebook_0` semantic in `[0, 4096)` mapped to text token IDs `248099..252194`, plus `9` residual acoustic codebooks `1..9` with codec size `1024` and decoder head vocab `4096`).

## 2. Exact Parameter & Byte Breakdown (All 15 Shards)

### By Dtype
| Dtype | Parameters | Storage Size | Role |
|---|---:|---:|---|
| `BF16` | `3.687 B` | `6.868 GiB` | Embeddings, attention, linear attention, norms, router, shared experts, `lm_head`, audio decoder tower |
| `F8_E4M3` | `32.212 B` | `30.000 GiB` | All `40 * 256 = 10,240` routed MoE experts (`gate_proj`, `up_proj`, `down_proj`) |
| `F32` | `0.002 B` | `0.007 GiB` | `[128, 128]` blockwise `weight_scale_inv` tensors for FP8 experts (`bsgemm-moe`) |
| **Total** | **`35.902 B`** | **`36.876 GiB`** | `62,245` tensors across 15 shards |

### By Component
| Component | Parameters | Storage Size | Layer Count / Notes |
|---|---:|---:|---|
| `model.language_model.embed_tokens` | `0.517 B` | `0.962 GiB` | `[252288, 2048]` BF16 |
| `lm_head` | `0.517 B` | `0.962 GiB` | `[252288, 2048]` BF16 (only 4,097 rows used at inference: EOS + 4096 semantic tokens = `16.0 MiB`) |
| `backbone.linear_attn` | `1.012 B` | `1.884 GiB` | 30 layers (`~64.3 MiB/layer`), Gated DeltaNet |
| `backbone.self_attn` | `0.273 B` | `0.508 GiB` | 10 layers (`~52.0 MiB/layer`), GQA + output gate + QK-norm |
| `backbone.moe_router_and_shared` | `0.147 B` | `0.274 GiB` | 40 layers (`~7.0 MiB/layer`): `gate`, `shared_expert`, `shared_expert_gate` |
| `backbone.moe_experts` | `32.214 B` | `30.007 GiB` | 40 layers x 256 experts (`768 MiB/layer`, **`3.0 MiB/expert`** in FP8) |
| `backbone.layernorms` + `norm` | `<0.001 B` | `<0.001 GiB` | Zero-centered RMSNorm (`1 + w` semantics: `GemmaRMSNorm`) |
| `audio_decoder_tower` | `1.223 B` | `2.278 GiB` | `codebook_embeddings` (160 MiB) + 4 `shared_layers` + 9 `residual_layers` + 9 `heads` |
| `codec.pth` (separate file) | — | `1.742 GiB` | Modded-DAC (`44.1 kHz`, RVQ 1 semantic + 9 acoustic codebooks) |

## 3. Backbone Architecture (`model.language_model`, `fish_omni_text` -> Qwen3.5 MoE)

- **Layers**: `40` layers (`hidden_size=2048`, `max_position_embeddings=262144`, `rms_norm_eps=1e-6`, `layernorm_zero_centered_gamma=true`, `tie_word_embeddings=false`).
- **Hybrid Attention (3:1 pattern)**:
  - **30 `linear_attention` layers** (indices `0,1,2`, `4,5,6`, ..., `36,37,38`): Gated DeltaNet (`linear_num_key_heads=16`, `linear_key_head_dim=128`, `linear_num_value_heads=32`, `linear_value_head_dim=128`, `linear_conv_kernel_dim=4`, `mamba_ssm_dtype=float32`).
    - Recurrent state size per layer (batch=1): `S` `[32, 128, 128]` fp32 = `2.0 MiB` + `conv1d` state `[8192, 4]` bf16 = `64 KiB`. Across all 30 layers: **`~62 MiB`** total!
  - **10 `full_attention` layers** (indices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`):
    - GQA with `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `attn_output_gate=true`, `use_qk_norm=true` (zero-centered), partial RoPE (`partial_rotary_factor=0.25` -> `rotary_dim=64`, `rope_theta=1e7`, `rotary_interleaved=false`).
    - KV cache per token across all 10 layers: `10 * 2 * 2 * 256 * 2 bytes = 20 KiB/token`.
- **MoE FFN (every layer `0..39`)**:
  - `256` routed experts per layer, `top-8` routing (`num_experts_per_tok=8`), `moe_intermediate_size=512`, `hidden_act=silu`.
  - Plus 1 `shared_expert` (`intermediate_size=512`) gated by `sigmoid(shared_expert_gate(x))`.
  - **Quantization (`bsgemm-moe`)**: Each routed expert's `gate_proj` `[512, 2048]`, `up_proj` `[512, 2048]`, and `down_proj` `[2048, 512]` is stored in `float8_e4m3fn` with `[128, 128]` blockwise `float32` `weight_scale_inv` (`[4, 16]` or `[16, 4]`). Notice `shared_expert`, `gate`, attention, norms, and `audio_decoder` remain in `BF16`.

## 4. Dual-Stage Frame Generation & Audio Decoder Tower

1. **Backbone Input Mixing (`audio_decoder.backbone_input`)**:
   - Each sequence step is a frame row `[main_token_id, code_0, ..., code_9]`.
   - For text tokens (`main_token_id` outside `[248099, 252194]`): input embedding is `embed_tokens(main_token_id)`.
   - For semantic tokens (`248099..252194`, `vq_backbone_codebooks=1`): input embedding is `(embed_tokens(main_token_id) + codebook_embeddings(4096 * 1 + code_1)) / sqrt(2)`.
2. **Semantic Token (`codebook 0` + EOS) Sampling**:
   - Backbone final `norm` hidden state `h` passes through `lm_head` sliced to `4,097` candidate IDs (`eos_token_id=248046` and `248099..252194`).
   - Sampled with Repetition Aware Sampling (RAS, window=16 frames, fallback temp=1.0, top_p=0.95, top_k=30).
3. **Codebook-MTP Audio Decoder Tower (`audio_decoder_mtp_shared` + `audio_decoder_mtp`)**:
   - **4 `shared_layers`** (`audio_decoder_mtp_shared.layers.0..3`) + **9 `residual_layers`** (`audio_decoder_mtp.layers.0..8`) + **9 `codebook_heads`** (`audio_decoder_mtp.heads.0..8`).
   - Every tower layer is a full-attention Transformer block (`dim=2048`, `n_head=16`, `n_local_heads=2`, `head_dim=256`, `intermediate_size=6144`, `attention_output_gate=true`, interleaved RoPE `rotary_percent=0.25`, `rope_base=1e7`, zero-centered `GemmaRMSNorm`) preceded by `enorm`/`hnorm`/`eh_proj` mixing the previous code's embedding with the hidden state!
   - **Crucial detail**: The tower maintains **causal cross-frame KV caches** across all 13 tower layers (`positions` = frame position in the sequence, NOT codebook index!), prefilled during prompt processing (`audio_decoder.prefill`) and extended one step per generated frame (`audio_decoder.decode_step`).
   - Tower KV cache per token across all 13 tower layers: `13 * 2 * 2 * 256 * 2 bytes = 26 KiB/token`.
4. **Audio Codec (`codec.pth`, `DAC`)**:
   - Loaded via `modded_dac_vq.yaml` (`DAC` with `DownsampleResidualVectorQuantize`, `encoder_rates=[2,4,8,8]`, `decoder_rates=[8,8,4,2]`, `downsample_factor=[2,2]`, `sample_rate=44100`).
   - Note: `audio_encoder_config` in `config.json` is `null`; reference audio encoding for voice cloning uses `codec.encode()` (if cloning) and waveform synthesis uses `codec.from_indices(codes)` on `[1, 10, num_frames]`.
