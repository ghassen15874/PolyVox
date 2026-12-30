# AirLLM Compatibility Report for Fish Audio Drama 3

Inspected directly from `github.com/lyogavin/airllm` (v4.0.1, cloned into `repos/airllm`).

## 1. How AirLLM Currently Works (Verified from Source)

- **Layer-wise streaming (`air_llm/airllm/airllm_base.py`)**:
  - `AirLLMBaseModel.init_model()` instantiates a Hugging Face model on the `meta` device via `accelerate.init_empty_weights(include_buffers=False)` using `AutoModelForImageTextToText`, `AutoModelForMultimodalLM`, `AutoModelForCausalLM`, or `AutoModel` (`_auto_model_classes()`, lines 275–303).
  - `split_and_save_layers()` (`utils.py`, lines 569–832) splits checkpoints into per-layer `.safetensors` files (`embed`, `layers.0..N-1`, `norm`, `lm_head`, `resident`, `cpu_resident`), or hardlinks single-module shards (`passthrough`).
  - `_install_streaming_hooks()` attaches `forward_pre_hook` and `forward_hook` to each module in `self.layers`.
  - Before a layer runs (`_pre_hook`, lines 897–913), weights are read from disk via `safetensors.torch.load_file(..., device="cpu")` (or `safe_open` subset), optionally pinned (`max_pinned_layer_bytes = 2 GiB`, lines 451–465), and copied to GPU via `set_module_tensor_to_device`. A `ThreadPoolExecutor(max_workers=1)` prefetches layer `idx + 1` while layer `idx` computes.
  - After a layer runs (`_post_hook`, lines 914–928), GPU weights are evicted back to `'meta'`, followed by `clean_memory()` (`gc.collect()`, `libc.malloc_trim(0)`, `torch.cuda.empty_cache()`).
- **MoE & Per-Expert Streaming (`_setup_expert_streaming`, lines 787–885)**:
  - Implemented for `KimiK3ForConditionalGeneration` (`airllm_kimi_k3.py`, `expert_prefix: 'block_sparse_moe.experts'`).
  - Uses `safetensors.safe_open(...).get_tensor(k)` (`load_layer_subset`, `utils.py:441–451`) to read **only the selected experts' tensors** from disk when each `experts_container[expert_idx]` module's forward pre-hook fires, then evicts them to `'meta'` right after that expert's forward completes.
- **Hybrid Qwen3.5 Attention (`airllm_qwen3_5.py`)**:
  - AirLLM supports `Qwen3_5ForConditionalGeneration` when `transformers` provides the model class in-tree.
- **Pre-quantized FP8 support (`_should_load_verbatim`, lines 642–657)**:
  - AirLLM keeps 8-bit floats (`element_size() == 1`) and `*_scale_inv` tensors verbatim without casting to `bf16`—**provided** the underlying `transformers` / `hf_quantizer` forward kernel executes FP8 directly.

## 2. Exact Incompatibilities with Fish Audio Drama 3

Despite AirLLM supporting Qwen3.5 hybrid attention and Kimi K3 per-expert streaming, **AirLLM cannot run Fish Audio Drama 3 out of the box** due to **5 concrete technical incompatibilities**:

1. **Unknown Architecture (`FishOmniModel` / `fish_omni`)**:
   - `fishaudio/drama-3` has `"architectures": ["FishOmniModel"]` and `"model_type": "fish_omni"`, with **no remote modeling code** (`modeling_*.py`) in the Hugging Face repository.
   - `AirLLMBaseModel._instantiate_on_meta()` calls `AutoConfig` / `AutoModel*.from_config()` in `transformers`, which raises `KeyError: 'fish_omni'` / `ValueError: Unrecognized model in ...` because `FishOmniModel` only lives in `sglang-omni` / `vllm-omni`, not upstream `transformers`.
2. **Unsupported Quantization Method (`quant_method: "bsgemm-moe"`)**:
   - `AirLLMBaseModel.init_model()` (lines 360–363) calls `AutoHfQuantizer.from_config(quantization_config, pre_quantized=True)`.
   - `transformers` has no `bsgemm-moe` quantizer (that name is specific to Fish Audio / `sglang-omni`'s `ExpertFp8Config`). `init_model()` crashes before building the model.
   - Furthermore, on **RTX 3050 (`sm_86`, Ampere)**, native FP8 matrix multiplication is unsupported in hardware—leaving FP8 weights verbatim without a `[128, 128]` blockwise dequantization (`w_fp8.to(bf16) * scale_inv`) cannot execute on `sm_86`.
3. **Incompatible Multi-Codebook Input & Audio Decoder MTP Tower**:
   - `AirLLMBaseModel.generate()` delegates to `transformers`'s `self.model.generate()`, which takes 1D `input_ids` and samples 1 token per step from `lm_head`.
   - Drama 3 requires:
     - Frame rows `[main_token_id, code_0, ..., code_9]` where `embed_backbone` mixes `embed_tokens` + `codebook_embeddings`.
     - Running the 13-layer `audio_decoder_mtp_shared` + `audio_decoder_mtp` tower (with its own cross-frame causal KV cache and interleaved RoPE) after every backbone step to sample `code_1..code_9`.
     - RAS / candidate-masked semantic sampling (`248099..252194` + `248046`).
   - AirLLM has no hooks or execution loop for `audio_decoder_mtp*` or `codec.pth`.
4. **Expert Module Structure Mismatch**:
   - AirLLM's `_setup_expert_streaming` requires `experts_container` to be an indexable `nn.ModuleList` (`experts_container[expert_idx]`) so each expert can have its own forward hook, whereas `transformers`'s `Qwen3_5MoeExperts` / `Qwen4Exp` packs routed experts or uses custom fused routing (as AirLLM itself notes in `airllm_qwen4_exp.py:39–41`).
5. **Unnecessary Disk Duplication in `split_and_save_layers`**:
   - Because Drama 3's 15 shards each contain slices of multiple layers (every shard holds ~1/13th of layers 0–39), AirLLM's `passthrough` optimization triggers `0` times and `split_and_save_layers` would copy all `36.88 GiB` into a second `splitted_model` directory (requiring ~74 GiB peak disk if `delete_original=False`), even though `safetensors.safe_open` can already seek directly to any layer or expert inside the 15 original shards with zero duplication.

## 3. Conclusion on AirLLM

- **Stock AirLLM**: **INCOMPATIBLE** with `fishaudio/drama-3`.
- **AirLLM's Core Streaming Pattern (adapted)**: **HIGHLY COMPATIBLE**. Using `safetensors.safe_open` directly against the 15 HF shards for layer-wise + per-expert streaming, combined with `bfloat16` blockwise FP8 dequantization, custom `Drama3` PyTorch forward/KV/DeltaNet state, `audio_decoder` tower, and `DAC` (`codec.pth`) vocoder makes execution on RTX 3050 4GB technically feasible!
