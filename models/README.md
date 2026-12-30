# Canonical Models Directory (`models/`)

Desktop Studio stores **one canonical copy** of every active model checkpoint, quantized weight set, tokenizer, and audio codec under `models/`:

| Directory | Engine ID | Format / Quantization | Size | Contents & Dependencies |
|---|---|---|---|---|
| `models/drama3-fp8/` | `drama-3` | FP8 E4M3 MoE + BF16 dense (`codec.pth`) | `~38.65 GiB` | 15 safetensors shards, `codec.pth`, `tokenizer.json`, `config.json` |
| `models/drama3-q4/` | `drama-3-q4` | W4A16 GPTQ sym G=128 (`e6_safe_800`) | `~20.62 GiB` | 11 Q4 safetensors shards, `tokenizer.json`, `quant_stats.json`, symlink `codec.pth -> ../drama3-fp8/codec.pth` |
| `models/moss/` | `moss-tts-v1.5` | GGUF Q4_K_M backbone + `.npy` heads/embs + FP16 Tok v1 | `~14.19 GiB` | `weights_v15/MOSS_TTS_v15_backbone_q4km.gguf`, `weights_v15/extracted/{embeddings,lm_heads,qwen3_backbone}`, `tokenizer_v1/` |
| `models/s2/` | `fish-s2-pro` | GGUF Q4_K_M (`s2.cpp`) | `~3.33 GiB` | `s2-pro-q4_k_m.gguf`, `tokenizer.json`, `LICENSE.md` |

## Storage Policy

1. **Zero Duplicate Checkpoints:** Experiments and runtime adapters must reference `models/<engine>/` rather than storing private weight copies.
2. **Symlinked Shared Codecs:** `models/drama3-q4/codec.pth` symlinks directly to `../drama3-fp8/codec.pth` to avoid duplicating the `1.74 GiB` Modded-DAC checkpoint.
3. **Immutable Original FP8 Assets:** Do not alter or re-quantize `models/drama3-fp8/` in place.
