# Project Storage Audit & Cleanup Policy (`docs/storage.md`)

## 1. Original 144.09 GiB Footprint Audit

Before reorganization and cleanup, `/home/kali/Desktop/Drama3-AirLLM` occupied **`154,714,747,262` bytes (`144.089 GiB`)** across the workspace, leaving `124 GiB` free on `/`.

| Pre-Cleanup Path | Size (Bytes) | Size (GiB) | Category & Root Cause |
|---|---:|---:|---|
| `experiments/` (Total) | `103,081,548,720` | **`96.002 GiB`** | Combined MOSS (`75.239 GiB`), DRAMA3 Q4 checkpoint (`20.609 GiB`), S2-Pro (`0.011 GiB`), and telemetry/results (`~0.143 GiB`) |
| ↳ `moss_m_exp2/models/MOSS-TTS-v1.5/` | `16,995,767,937` | `15.829 GiB` | **(4) Duplicate checkpoint** — original HF BF16 shards downloaded solely to extract weights & convert GGUF |
| ↳ `moss_m_exp2/weights_v15/extracted/qwen3_backbone/` | `16,458,246,747` | `15.328 GiB` | **(4) Duplicate checkpoint** — intermediate BF16 backbone extracted for `convert_hf_to_gguf.py` (runtime uses only `~15 MiB` tokenizer JSONs) |
| ↳ `moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_f16.gguf` | `16,448,942,272` | `15.319 GiB` | **(5) Regenerable conversion cache** — intermediate F16 GGUF before Q4_K_M quantization |
| ↳ `moss_m_exp2/models/MOSS-Audio-Tokenizer-v2/` | `8,498,223,842` | `7.915 GiB` | **(6) Unused model copy** — Audio Tokenizer v2 superseded when Phase 7 confirmed MOSS-TTS v1.5 uses v1 |
| ↳ `moss_m_exp3g/tokenizer_recovery/MOSS-Audio-Tokenizer/` | `7,101,176,635` | `6.613 GiB` | **(2) Canonical model asset** — Active Audio Tokenizer v1 (moved -> `models/moss/tokenizer_v1/`) |
| ↳ `moss_m_exp2/.venv/` | `6,027,854,468` | `5.614 GiB` | **(7) Unused environment artifact** — Superseded by shared PyShare env |
| ↳ `moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf` | `5,048,889,536` | `4.702 GiB` | **(2) Canonical model asset** — Active MOSS Q4_K_M backbone (moved -> `models/moss/weights_v15/`) |
| ↳ `moss_m_exp2/weights_v15/extracted/{embeddings,lm_heads}/` | `3,087,540,480` | `2.876 GiB` | **(1) Required runtime asset** — Active mmap embeddings & prediction heads (moved -> `models/moss/weights_v15/extracted/`) |
| ↳ `moss_m_exp1/llama.cpp/` | `1,003,353,872` | `0.934 GiB` | **(6/7) Reference repo + CMake build tree** — Runtime needs only `libllama` + `libggml*` `.so`s (copied -> `engines/native/`) |
| ↳ `moss_m_exp2/MOSS-TTS/` | `26,977,817` | `0.025 GiB` | **(6) Reference repo clone** — Runtime needs only `moss_tts_delay/` (`~0.5 MiB`, extracted -> `engines/moss_tts_delay/`) |
| ↳ `optimization/q4_feasibility/checkpoint/` | `~22,128,492,279` | `20.609 GiB` | **(2) Canonical model asset** — Validated DRAMA 3 W4A16 Q4 checkpoint stored inside experiments (moved -> `models/drama3-q4/`) |
| `models/drama-3/` | `41,502,569,692` | **`38.652 GiB`** | **(2) Canonical model asset** — DRAMA 3 FP8 + `codec.pth` (renamed -> `models/drama3-fp8/`) |
| `models/s2-pro/` | `3,578,393,320` | **`3.333 GiB`** | **(2) Canonical model asset** — S2-Pro Q4_K_M GGUF + tokenizer (renamed -> `models/s2/`) |
| `server/target/` | `5,565,768,293` | **`5.184 GiB`** | **(7) Stale Rust incremental debug artifacts** — Reclaimed via `cargo clean` + fresh `--bins` rebuild (`2.674 GiB`) |
| `tools/` (`s2.cpp/` + `cmake/`) | `737,154,355` | **`0.687 GiB`** | **(6/7) S2 build clone & CMake** — Runtime needs only `libs2.so` + `libggml*.so.0` (moved -> `engines/native/`) |
| `ui/` (`node_modules/` + `dist/` + `src/`) | `123,112,872` | `0.115 GiB` | **(1) Application frontend build/deps** |
| `data/` (`voices/`, `outputs/`, `characters/`, `drama3.db`) | `67,383,117` | `0.063 GiB` | **(1) User voice vault, outputs & SQLite state** (`~1.8 MiB` `*_verify` scratch cleaned) |
| `repos/` (`sglang-omni/` + `airllm/`) | `45,722,268` | `0.043 GiB` | **(6) Reference clones** — Removed `airllm/` and all unused `sglang-omni` files; preserved only `rvq.py` + `modded_dac.py` (`~53 KiB`) required by untouched `src/dac_codec.py` |
| `design/` + `stitch_drama3_voice_studio_ui*` | `~1,700,000` | `0.002 GiB` | **(7) Unused static design scaffolds** — Removed after confirming zero code/UI imports |

### Why MOSS Alone Accounted for ~75.2 GiB of the 96.0 GiB `experiments/` Directory

During M-Exp2 model conversion, four separate representations co-existed inside `experiments/moss_m_exp2/`: the full HF BF16 download (`15.83 GiB`), the extracted Qwen3 BF16 backbone (`15.33 GiB`), the intermediate F16 GGUF (`15.32 GiB`), and the wrong Audio Tokenizer v2 (`7.92 GiB`), alongside an isolated `.venv` (`5.61 GiB`). The actual active MOSS runtime (`GGUF Q4_K_M` + `.npy` heads/embeddings + Tokenizer v1) requires **`14.206 GiB`** total (`models/moss/`). Together with the `20.609 GiB` DRAMA 3 Q4 checkpoint sitting in `experiments/optimization/q4_feasibility/checkpoint/`, `experiments/` reached `96.002 GiB`.

---

## 2. Cleanup & Consolidation Summary

### Relocated to Canonical `models/` and `engines/`
- `models/drama-3/` -> `models/drama3-fp8/` (`38.652 GiB`)
- `models/s2-pro/` -> `models/s2/` (`3.333 GiB`)
- `experiments/optimization/q4_feasibility/checkpoint/` -> `models/drama3-q4/` (`20.609 GiB`, `codec.pth` symlinked to `../drama3-fp8/codec.pth`)
- Active MOSS assets (`backbone_q4km.gguf`, `embeddings/`, `lm_heads/`, tokenizer JSONs, `MOSS-Audio-Tokenizer` v1) -> `models/moss/` (`14.206 GiB`)
- `libbackbone_bridge.so`, `libs2_bridge.so`, `libllama.so.1`, `libs2.so`, `libggml*.so*` -> `engines/native/` (`0.481 GiB`, `$ORIGIN` RPATH verified with `ldd`)
- `MOSS-TTS/moss_tts_delay/` -> `engines/moss_tts_delay/` (`0.4 MiB`)

### Removed Duplicates, Caches & Scaffolds
- Deleted `MOSS-TTS-v1.5/` (`15.829 GiB`), `MOSS_TTS_v15_backbone_f16.gguf` (`15.319 GiB`), redundant BF16 `qwen3_backbone` shards (`15.31 GiB`), `MOSS-Audio-Tokenizer-v2/` (`7.915 GiB`), `moss_m_exp2/.venv/` (`5.614 GiB`)
- Removed `llama.cpp/` (`0.934 GiB`), `tools/s2.cpp/` (`0.503 GiB`), `tools/cmake/` (`0.184 GiB`), `MOSS-TTS/` git clone (`0.025 GiB`), `repos/airllm/` (`0.012 GiB`), `repos/sglang-omni/` `.git`/unused files (`0.030 GiB`)
- Cleaned `server/target/` incremental bloat (`5.6 GiB` removed, rebuilt cleanly to `2.674 GiB`)
- Removed `.triton_cache/`, `__pycache__/`, `design/`, `stitch_drama3_voice_studio_ui*`, and temporary `data/*_verify` folders

---

## 3. Post-Cleanup Verified Workspace Breakdown

- **Total before cleanup:** `154,714,747,262` bytes (**`144.089 GiB`**)
- **Total after cleanup & verification build/tests:** `86,441,606,720` bytes (**`80.505 GiB`**)
- **Net disk space recovered:** **`68,273,140,542` bytes (`63.584 GiB`)**

| Post-Cleanup Directory | Size (GiB) | Contents |
|---|---:|---|
| `models/` | `76.800 GiB` | All 4 canonical engines (`drama3-fp8/`, `drama3-q4/`, `moss/`, `s2/`), zero duplicate weights |
| `server/` (`target/`) | `2.811 GiB` | Rust workspace + freshly compiled `server`, `desktop`, and `cargo test` binaries |
| `engines/` | `0.482 GiB` | Unified worker, 4 adapters, Q4 runtime, MOSS delay module, portable `$ORIGIN` CUDA `.so` libs |
| `experiments/` | `0.229 GiB` | Organized `drama3/`, `moss/`, `s2/`, `shared/` unique scripts, telemetry, WAVs, reports |
| `ui/` | `0.115 GiB` | Svelte/Vite sources, `node_modules/`, embedded `dist/` |
| `data/` | `0.061 GiB` | Live `drama3.db` WAL, user voices, character portraits, WAV outputs |
| `docs/`, `src/`, `repos/` | `0.007 GiB` | Documentation (`docs/`), immutable FP8 engine (`src/`), 53 KiB DAC helper (`repos/`) |
