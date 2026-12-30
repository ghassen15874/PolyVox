# MOSS-TTS v1.5 — M-Exp 2: Real Model Acquisition, Q4_K_M Conversion & Smoke Validation

**Date:** 2026-12-10  
**Workspace:** `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/`  
**Status:** **PASS** (All downloads verified, `Q4_K_M` GGUF conversion completed with `0` unmapped tensors, AR bridge validated at `12`/`14`/`16` GPU layers, Audio Tokenizer v2 round-trip validated, and all protected DRAMA3 production hashes preserved byte-identical.)

---

## 1. Preflight State & Workspace Isolation

- **Working Directory (`pwd`):** `/home/kali/Desktop/Drama3` (symlink to `/home/kali/Desktop/Drama3-AirLLM`)
- **Isolated Virtual Environment:** `experiments/moss_m_exp2/.venv` (`/usr/bin/python3` 3.14.10)
  - Key packages: `torch==2.15.0`, `transformers==5.27.0`, `huggingface_hub==2.6.0`, `safetensors==0.8.0`, `tokenizers==0.23.3`, `soundfile==0.14.0`, `scipy==1.18.1`, `numpy==2.5.5`, `einops==0.8.2`
  - Shared PyShare environment (`/home/kali/.pyshare/environments/drama3-airllm/`) and system Python were **not** modified.
- **Upstream Repository:** `https://github.com/OpenMOSS/MOSS-TTS` cloned at commit `6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0` into `experiments/moss_m_exp2/MOSS-TTS`.
- **Host Resources:**
  - Initial free disk: `229G` / `452G`; post-M-Exp 2 free disk: `158G` / `452G` (`64%` used).
  - System RAM: `15778 MiB` total (`10806 MiB` available at preflight, `12281 MiB` available after tests).
  - GPU: `NVIDIA GeForce RTX 3050 Laptop GPU` (`3897 MiB` total VRAM; `8 MiB` used / `3891 MiB` free at idle).

---

## 2. Protected Production File Verification

Verified byte-identical before and after M-Exp 2:

| Protected File | SHA-256 |
|---|---|
| `src/drama3_optimized_engine.py` | `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642` |
| `src/inference.py` | `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a` |
| `src/dac_codec.py` | `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4` |

---

## 3. Pinned Model Acquisition & SHA-256 Manifest

Manifest recorded in `experiments/moss_m_exp2/download_manifest.json`. Both repositories are licensed under `apache-2.0`.

### 3.1 `OpenMOSS-Team/MOSS-TTS-v1.5` (Revision: `e67c3af90c539c7cd018ea9d11563b93126a5423`)
Total size: `16,995,761,993 B` (`15.829 GiB`).

| File | Size (Bytes) | SHA-256 |
|---|---|---|
| `config.json` | 2,275 | `214fc997d98f51ab57925a5939afc6280e76044198b664221622e70d098ed06e` |
| `model-00001-of-00004.safetensors` | 4,932,667,368 | `749b82d07cebea77dd15af365e2efeb1dc0dd54537f7010795fdf42f520743a9` |
| `model-00002-of-00004.safetensors` | 4,915,961,640 | `4d891c8adb8bf9c135e8a44cd9f003f1dbf8b09278ced48d5af1fe7d989efb39` |
| `model-00003-of-00004.safetensors` | 4,983,069,760 | `111013e05174e67748443eafdd4d64c051292d0e5fce2cac23a16988b661eea1` |
| `model-00004-of-00004.safetensors` | 2,148,040,304 | `951ee88cf85996ee5c39441ace6e50f52894adad5da42ad2314b9a9db7f940b8` |
| `model.safetensors.index.json` | 40,416 | `021ef3f74a92ee33fc076dde096d4fa9b7b45c34c9bdbfe730bf79368ac86bb2` |
| `tokenizer.json` | 11,422,691 | `cb3c8fa82993d515469c2800cc455bff4aaa3c4fed9da1f2b0c0668c304f335a` |

### 3.2 `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2` (Revision: `f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169`)
Total size: `8,498,219,165 B` (`7.915 GiB`).

| File | Size (Bytes) | SHA-256 |
|---|---|---|
| `config.json` | 10,166 | `aeb9a0e9d88c74bf9fbaa81ee54443d463e09b5f335b3306bb798e282a10e564` |
| `model-00001-of-00003.safetensors` | 3,978,639,168 | `2d9f9182f17b143a23937feb87c63c08221bd28e685e4bc2fa55dcdce17fcde7` |
| `model-00002-of-00003.safetensors` | 3,992,738,352 | `d4e48106d0254fe3b00ea0707e88fc6aee076993825e108dd9cef847f9db236e` |
| `model-00003-of-00003.safetensors` | 523,681,336 | `d0449fe1b0ef1f6045946867148d8166b9a91a58d0feca4a18b641494d0b22da` |
| `model.safetensors.index.json` | 191,718 | `912f52f053e04ff7e9abc8f05aa75dfbb40b31c86a0f4ad5c5a36e4aa28a624f` |

---

## 4. Tensor Audit, Q4_K_M GGUF Conversion & C Bridge Build

- **Tensor Audit (`463` total tensors):** `backbone = 398`, `emb_ext = 32`, `lm_heads = 33`, `unmapped = 0`.
- **Step 1 (`extract_weights.py`):** Extracted `qwen3_backbone/`, `embeddings/` (`embed_tokens.npy` `[155648, 4096]` + `emb_ext_00..31.npy` `[1025, 4096]`), and `lm_heads/` (`lm_head_text.npy` `[155648, 4096]` + `lm_head_audio_00..31.npy` `[1025, 4096]`). Source BF16 weights were preserved untouched.
- **Step 2 (`convert_hf_to_gguf.py`):** Generated `MOSS_TTS_v15_backbone_f16.gguf` (`399` tensors, `16G`), including `151,387` BPE merges (`eos=151645`, `pad/bos=151643`).
- **Step 3 (`llama-quantize` -> `Q4_K_M`):**
  - Output: `experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf` (`4.8G` / `4.70 GiB`, `4.91 BPW`)
  - SHA-256: `4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad`
  - GGUF metadata verified via `GGUFReader`: `general.architecture=qwen3`, `qwen3.block_count=36`, `qwen3.context_length=40960`, `qwen3.embedding_length=4096`, `qwen3.attention.head_count=32`, `qwen3.attention.head_count_kv=8`, tensor types `{'Q6_K': 37, 'F32': 145, 'Q4_K': 217}`.
- **C Bridge (`libbackbone_bridge.so`):** Compiled `experiments/moss_m_exp2/bridge/libbackbone_bridge.so` (`17K`) from `MOSS-TTS/moss_tts_delay/llama_cpp/backbone_bridge.c` against `experiments/moss_m_exp1/llama.cpp` (`758aae5ae0839f5fffb3aafc3bfa3c1da98269b0`).

---

## 5. AR Backbone Bridge Smoke Tests (`run_ar_smoke.py`)

Each GPU layer count (`12`, `14`, `16`) ran in an isolated subprocess with `n_ctx=512`, `n_batch=64`, `n_threads=4`, `flash_attn=1`, using real tokenized `"Hello world!"` (`3` prompt tokens) + `12` autoregressive steps with real `embed_tokens.npy`, `emb_ext_00..31.npy`, `lm_head_text.npy`, and `lm_head_audio_00..31.npy`.

| `n_gpu_layers` | `n_embd` / `n_vocab` | Load (s) | Prefill (s) | Backbone Step Median (ms) | Heads Step Median (ms, mmap float32) | Teardown (s) | VRAM Peak (MiB) | VRAM After Exit (MiB) | Peak RSS (MiB) | Swap Delta (MiB) | NaNs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **12** | 4096 / 155648 | 0.929 | 0.242 | 180.72 | 1667.34 | 0.064 | 1892 | 8 | 7477.0 | -3.9 | 0 |
| **14** | 4096 / 155648 | 1.505 | 0.236 | 176.62 | 1710.80 | 0.062 | 2118 | 8 | 7249.6 | -0.1 | 0 |
| **16** | 4096 / 155648 | 1.334 | 0.218 | **166.63** | 1710.32 | 0.065 | **2344** | 8 | 7052.8 | -1.6 | 0 |

**Key Observations:**
1. All three configurations (`12`, `14`, `16` GPU layers) passed with `0` NaNs/Infs, `0` swap-out growth, and full GPU release (`8 MiB` idle) after exit.
2. At `n_gpu_layers=16`, peak VRAM was `2344 MiB` (`1553 MiB` headroom below `3897 MiB`), and steady-state `Q4_K_M` backbone decode latency reached `166.63 ms/token` (`6.00 tok/s` backbone-only).
3. Unoptimized `float32` `mmap` projection of `lm_head_text.npy` (`155648 x 4096`) on CPU took `~1.71 s/step` — confirming that M-Exp 3 must quantize or keep `lm_head_text` / `lm_head_audio` in fast in-memory format (e.g. `bfloat16`/`Q8_0` or skipping redundant `text_head` during pure audio generation steps) so head projection does not dominate AR step time.

---

## 6. Audio Tokenizer v2 Independent Smoke Test (`run_tok_smoke.py`)

Executed in a separate clean subprocess after verifying GPU VRAM returned to `8 MiB` idle:

- **Input:** `models/MOSS-Audio-Tokenizer-v2/demo/demo_gt.wav` clipped to `2.0 s` stereo (`48000 Hz`, `96000` samples/ch).
- **Model Loaded:** `MossAudioTokenizerModel` (`2,123,701,248` parameters, `torch.float32`, CPU).
- **Load Time:** `2.132 s`
- **Encode Time:** `8.820 s` -> `codes_shape = [32, 1, 25]` (`12.5 Hz` frame rate, 32 RLFQ codebooks).
- **Decode Time:** `8.720 s` -> `output_shape = [2, 96000]` (`48000 Hz` stereo), saved to `experiments/moss_m_exp2/tok_v2_roundtrip.wav`.
- **Output Integrity:** Finite samples, `RMS = 0.08478`, `peak = 0.57031` (non-silent, valid waveform).
- **Memory & GPU Isolation:**
  - `peak_rss_mib = 10707.3 MiB` (`swap_before = 634.8 MiB`, `swap_after = 680.6 MiB`, delta `+45.8 MiB` in `float32` CPU mode).
  - GPU VRAM remained `8 MiB` before, during, and after (`0` GPU conflict).
- **Implication for M-Exp 3:** Running `MOSS-Audio-Tokenizer-v2` in `float32` on CPU consumes `10.7 GiB` RSS and `8.72 s` per `2.0 s` clip (`RTF ~ 4.36x`). Switching to `bfloat16` / GPU layer-streaming (`Cat Decoder` pinned double-buffered design) will be essential to cut both RAM footprint (~50% reduction) and decode latency.

---

## 7. Disk Footprint Summary (`experiments/moss_m_exp2/`)

| Artifact | Disk Usage |
|---|---:|
| `models/` (`MOSS-TTS-v1.5` + `MOSS-Audio-Tokenizer-v2`) | `24G` |
| `weights_v15/` (`extracted/`, `f16.gguf`, `q4km.gguf`) | `39G` |
| `MOSS-TTS/` (pinned upstream repo) | `27M` |
| `bridge/` (`libbackbone_bridge.so`) | `24K` |
| Scripts & round-trip WAV | `388K` |
| **Remaining Host Free Disk** | **`158G`** |

---

## 8. Final Verdict

**M-Exp 2 PASSED.** Real `MOSS-TTS-v1.5` (`Q4_K_M` GGUF + `32` audio embeddings/heads + text head) and `MOSS-Audio-Tokenizer-v2` are acquired, hash-verified, converted, and smoke-validated on the target RTX 3050 4GB + 16GB RAM hardware with zero impact on DRAMA3 production files.
