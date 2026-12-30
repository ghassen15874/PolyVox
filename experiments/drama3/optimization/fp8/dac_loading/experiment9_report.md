# Experiment 9 — Modded-DAC Meta Initialization and Unused Encoder Pruning Report

## 1. Executive Summary & Final Decision

- **Isolated Implementation:** [experiment9_dac_loader.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/experiment9_dac_loader.py) (`load_drama3_codec_exp9`).
- **Raw Measurements:** [exp9_measurements.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/exp9_measurements.json).
- **Isolation & Integrity:** `src/inference.py`, `src/dac_codec.py`, [vram_expert_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py), [exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py), and `models/drama-3/codec.pth` remained 100% untouched. Baseline [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/baseline_snapshot/SHA256SUMS) verified `OK` before and after.

### Final Decision: **ACCEPTED**

`load_drama3_codec_exp9` achieves **100% bit-identical tensor and waveform parity** against `src/dac_codec.py`'s reference `load_drama3_codec` while cutting Modded-DAC load time by **`3.31×` (`4.141 s -> 1.252 s` warm mean; `4.309 s -> 1.419 s` cold test; `0.995 s` E2E)** and saving **`334.9 MiB` of GPU VRAM** (`1,766.6 -> 1,431.7 MiB` peak).

---

## 2. Original vs. Experimental Architecture (Part A & B)

### 2.1 Architecture Audit Findings (`modded_dac.py` & `rvq.py`)

1. **`codec.from_indices(indices)` Call Graph:** Calls `self.quantizer.decode(indices)` → `self.decoder(z)`. Inside `DownsampleResidualVectorQuantize.decode()`, it accesses `semantic_quantizer.from_codes`, `quantizer.from_codes`, `post_module` (`WindowLimitedTransformer`), and `upsample` (`CausalTransConvNet` + `ConvNeXtBlock`). **`codec.encoder` (`158` checkpoint tensors, `551.16 MiB` on disk, including `encoder.block.4.block.5.causal_mask` `[16384, 16384]` `bool`) is completely unused during TTS vocoding.**
2. **Non-Persistent `freqs_cis` Buffers (Critical Meta-Device Discovery):** `Transformer.__init__` registers `self.register_buffer("freqs_cis", freqs_cis, persistent=False)` (`[327680, 32, 2]`, `bfloat16`, `40.00 MiB`). Because `persistent=False`, PyTorch's `load_state_dict(..., strict=False, assign=True)` ignores `quantizer.pre_module.freqs_cis` and `quantizer.post_module.freqs_cis` as `unexpected` keys! Constructing `DAC` under `torch.device("meta")` therefore leaves `freqs_cis` on `meta` unless explicitly materialized before `.to(device)`.
3. **Commented-Out Decoder Transformer:** `DecoderBlock.__init__` (`decoder_transformer_layers=[4, 0, 0, 0]`) instantiates a `WindowLimitedTransformer` whose `# transformer_module,` entry in `nn.Sequential` is commented out, wasting CPU init time in `src/dac_codec.py`. Constructing under `torch.device("meta")` reduces that wasted init to zero memory.

### 2.2 Exact Implementation Changes (`load_drama3_codec_exp9`)

| Step | Reference (`src/dac_codec.py`) | Experimental (`load_drama3_codec_exp9`) |
| --- | --- | --- |
| 1. Model Skeleton | Instantiates `DAC`, `quantizer`, `pre/post_module` on CPU in FP32 (~`3.21 s` random init). | Instantiates skeleton inside `with torch.device("meta"):` (`0`-byte tensors). |
| 2. Unused Encoder | Kept intact (`158` tensors, `295.16 MiB` persistent + `40 MiB` `freqs_cis`). | Replaces `codec.encoder = torch.nn.Identity()`. |
| 3. Checkpoint Load | `torch.load(codec.pth, map_location="cpu", mmap=True, weights_only=True)` | Identical `mmap=True, weights_only=True`; filters out `encoder.*` (`158` keys). |
| 4. Assignment Check | `load_state_dict(sd, strict=False, assign=True)` (6 unexpected ignored). | `load_state_dict(filtered_sd, strict=False, assign=True)`; asserts `missing == []` and exact 4 non-persistent keys in `unexpected`. |
| 5. RoPE Buffers | Allocated inside `Transformer.__init__` (`pre`, `post`, `encoder`). | Computes `precompute_freqs_cis(327680, 64, 10000)` once on CPU and registers cloned buffers on `quantizer.pre_module` and `quantizer.post_module`; asserts zero `meta` tensors remain. |
| 6. Fold & CUDA | `eval()`, `fold_weight_norm()` (incl. encoder), `.to(device)` (`1,613.1 MiB` H2D). | `eval()`, `fold_weight_norm()` (decoder+quantizer only), `.to(device)` (`1,279.9 MiB` H2D). |

---

## 3. State-Dict, Numerical, and Waveform Validation (Part C)

All validation checks executed against `src/dac_codec.py`'s `load_drama3_codec`:

| Validation Check | Measured Result |
| --- | --- |
| Quantizer + Decoder `named_parameters()` completeness & bit-exactness (`torch.equal`) | **`329 / 329` bit-exact** (`0` missing, `0` unexpected) |
| Quantizer + Decoder `named_buffers()` completeness & bit-exactness (`torch.equal`) | **`2 / 2` bit-exact** (`freqs_cis` on `pre_module` & `post_module`) |
| Encoder parameters / buffers remaining in `exp9` | **`0 / 0`** (`0` meta tensors anywhere) |
| `"Hello world!"` `[1, 10, 29]` `from_indices()` waveform (`[59392]`, `44.1 kHz`, `1.347 s`) | **`tensor_bit_exact = True`**, **`max_abs_diff = 0.0`**, `RMS = 0.178871`, `peak = 0.778812`, `0` NaN/Inf |
| Synthetic `[1, 10, 50]` multi-frame `from_indices()` waveform | **`tensor_bit_exact = True`**, **`max_abs_diff = 0.0`** |
| Saved `.wav` SHA256 byte-for-byte comparison ([exp9_ref_hello.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/exp9_ref_hello.wav) vs [exp9_opt_hello.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/exp9_opt_hello.wav)) | **Byte-identical:** `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092` |
| End-to-End `CandidateCEngine` (`"Hello world!"`) + `load_drama3_codec_exp9` ([exp9_e2e_hello.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/exp9_e2e_hello.wav)) | **`319/319` AR codebook parity**, load **`0.995 s`**, vocode **`0.122 s`**, **byte-identical WAV** (`4b53910a...`) |

---

## 4. Cold and Warm Performance Benchmarks (Part D)

Measured in isolated fresh subprocesses (`single_worker_bench`, `torch.cuda.init()` prior to timing, `"Hello world!"` `29`-frame codes).

### 4.1 Warm-Cache Interleaved Repetitions (`3×` Ref vs `3×` Exp9)

| Metric | Reference Mean (`med`) | Reference Runs `[1, 2, 3]` | **Exp 9 Mean (`med`)** | Exp 9 Runs `[1, 2, 3]` | Delta / Speedup |
| --- | ---: | --- | ---: | --- | --- |
| `import_modules_s` | `0.0025` (`0.0022`) | `[0.0021, 0.0022, 0.0032]` | `0.0024` (`0.0022`) | `[0.0022, 0.0021, 0.0031]` | Equal |
| **`construct` (`DAC` FP32 vs `meta`)** | `3.2077` (`3.2455`) | `[3.2662, 3.2455, 3.1115]` | **`0.4329`** (`0.4450`) | `[0.4724, 0.3813, 0.4450]` | **`-2.775 s` (`7.41×`)** |
| `torch_load_mmap_s` | `0.0325` (`0.0328`) | `[0.0330, 0.0328, 0.0317]` | `0.0312` (`0.0320`) | `[0.0335, 0.0320, 0.0281]` | `-1.3 ms` |
| `filter_and_assign_s` | `0.0729` (`0.0740`) | `[0.0691, 0.0740, 0.0756]` | **`0.0064`** (`0.0069`) | `[0.0069, 0.0069, 0.0055]` | **`-66.5 ms` (`11.4×`)** |
| `materialize_freqs_s` | `0.0000` (`0.0000`) | `[0.0, 0.0, 0.0]` | `0.0952` (`0.1038`) | `[0.1038, 0.1148, 0.0671]` | `+95.2 ms` (new step) |
| `eval_fold_weight_norm_s` | `0.0741` (`0.0741`) | `[0.0766, 0.0715, 0.0741]` | **`0.0485`** (`0.0555`) | `[0.0575, 0.0555, 0.0324]` | **`-25.6 ms` (`-34.5%`)** |
| `to_cuda_s` | `0.7510` (`0.7481`) | `[0.6950, 0.7481, 0.8097]` | **`0.6354`** (`0.6584`) | `[0.6584, 0.6604, 0.5872]` | **`-115.6 ms` (`-15.4%`)** |
| **`total_codec_load_s`** | **`4.1406`** (`4.1420`) | `[4.1420, 4.1741, 4.1058]` | **`1.2520`** (`1.2530`) | `[1.3347, 1.2530, 1.1684]` | **`-2.889 s` (`-69.8%`, `3.31×`)** |
| `vocode_from_indices_s` | `0.3318` (`0.3257`) | `[0.3715, 0.2983, 0.3257]` | `0.3645` (`0.3805`) | `[0.3244, 0.3886, 0.3805]` | Unchanged (`~0.33–0.36 s` cold-cuDNN; `0.122 s` E2E) |

### 4.2 Cold-Cache Pair (After `10.5 GiB` Shard Streaming Eviction Pass)

| Metric | Cold Ref | **Cold Exp9** | Delta / Speedup |
| --- | ---: | ---: | --- |
| `construct` (`s`) | `3.2630` | **`0.5492`** | **`-2.714 s`** |
| `to_cuda_s` (`s`) | `0.8664` | **`0.6688`** | **`-0.198 s`** |
| **`total_codec_load_s`** (`s`) | **`4.3092`** | **`1.4190`** | **`-2.890 s` (`3.04×`)** |
| `nvme_read_mib` (`MiB`) | `81.36` (`728` reads) | **`15.29`** (`529` reads) | **`-66.1 MiB` (`-81.2%`)** |

---

## 5. CPU RAM and GPU VRAM Validation (Part E)

| Memory Metric | Reference (`Ref`) | Experimental (`Exp 9`) | Delta | Explanation |
| --- | ---: | ---: | ---: | --- |
| **H2D Model Tensor Bytes (`h2d_model_mib`)** | `1,613.07 MiB` | **`1,279.94 MiB`** | **`-333.13 MiB`** (`-20.7%`) | Exact match to pruned `encoder` (`293 MiB` persistent weights + `40 MiB` `encoder` `freqs_cis` = `333.1 MiB`; note `encoder`'s `256 MiB` `causal_mask` was already uncopied `unexpected` in Ref!) |
| **GPU VRAM Allocated Post-Load (`vram_load_alloc_mib`)** | `1,615.08 MiB` | **`1,280.20 MiB`** | **`-334.88 MiB`** | `0` encoder tensors on GPU |
| **GPU Peak VRAM Allocated (`peak_vram_alloc_mib`)** | `1,766.62 MiB` | **`1,431.74 MiB`** | **`-334.88 MiB`** | Well below `3,788.8 MiB` hard limit |
| **GPU Peak VRAM Reserved (`peak_vram_res_mib`)** | `1,814.0 MiB` | **`1,480.0 MiB`** | **`-334.0 MiB`** | `-18.4%` reserved VRAM |
| **CPU RSS Post-Load (`rss_post_load_mib`, Cold pair)** | `660.09 MiB` | **`560.14 MiB`** | **`-99.95 MiB`** | No disposable FP32 weights or encoder fault-in |
| **Peak CPU RSS (`peak_rss_mib`, Warm mean)** | `1,158.78 MiB` | **`1,140.63 MiB`** | **`-18.15 MiB`** | Zero unexpected RAM growth |

And in the combined E2E run after `CandidateCEngine` released its AR state, `load_drama3_codec_exp9` completed in **`0.995 s`** (`from_indices = 0.122 s`) with zero interference (`319/319` AR parity and byte-identical WAV).

---

## 6. Limitations and Failure Cases

1. **Cold-Cache Eviction Depth:** Streaming `10.5 GiB` of model shards only partially evicted `codec.pth` from Linux's LRU cache (`81.4 MiB` vs `1,498 MiB` read in Exp 8 `pass1` after a full `long90` run) because `~9 GiB` of RAM remained free for page cache. Under a truly cold disk read of `codec.pth`, skipping `295 MiB` of `encoder` weights prevents additional NVMe fault-in in `to_cuda_s`, yielding even larger absolute savings (`~3.3–3.8 s`).
2. **Scope of Pruning (`quantizer.pre_module` & `quantizer.downsample` kept):** Per strict isolation rules (`preserve exact required quantizer and decoder state`), only `codec.encoder` was pruned; `quantizer.pre_module` (`WindowLimitedTransformer`) and `quantizer.downsample` remain intact (~`40 MiB` `pre_module.freqs_cis` + `~32–48 MiB` weights), guaranteeing `codec.encode()` isn't secretly relied upon by anything while leaving a small optional future trim if inference-only slimming is ever desired.
3. **API Contract:** Because `codec.encoder` is replaced with `nn.Identity()`, `codec.encode()` cannot be called on a model loaded by `load_drama3_codec_exp9` (intended strictly for `from_indices()` TTS vocoding).

---

## 7. Conclusion

**Verdict: ACCEPTED.** `load_drama3_codec_exp9` delivers an exact, byte-for-byte identical Modded-DAC vocoder (`329/329` parameters, `2/2` buffers, `0.0` `max_abs_diff`, identical WAV SHA256), cuts DAC loading time from **`4.141 s -> 1.252 s` (`3.31×`, `-2.889 s`; `0.995 s` E2E)**, reduces H2D transfer & GPU VRAM by **`333–335 MiB`**, and leaves all baseline/production files untouched.
