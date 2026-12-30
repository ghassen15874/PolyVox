# Engine Host & Runtime Adapters (`engines/`)

`engines/` hosts the persistent stdin/stdout JSON Lines worker (`engines/worker.py`) supervised by Rust `server/crates/engine-client`, implementing one unified `AudioModelAdapter` protocol (`engines/adapter.py`).

## Adapters

| File / Package | Engine ID | Role & Responsibilities |
|---|---|---|
| `engines/drama3_adapter.py` | `drama-3` | Wraps protected `src/drama3_optimized_engine.py` (`PromotedDrama3Engine Comb17`). Never modifies `src/` files. |
| `engines/moss_adapter.py` | `moss-tts-v1.5` | Drives Q4_K_M `llama.cpp` bridge + mmap numpy heads/embeddings + GPU FP16 Tokenizer v1 (`combo24` default). |
| `engines/s2pro_adapter.py` | `fish-s2-pro` | Persistent ctypes bridge to `libs2_bridge.so` (`36` GPU layers, CPU codec decoding). |
| `engines/drama3_q4/` | `drama-3-q4` | Extracted reusable W4A16 GPTQ G=128 runtime (`runtime.py`) & adapter (`adapter.py`, `Drama3Q4Engine`), defaulting strictly to `e6_safe_800` (with internal fallback `q4_base_310` if explicitly configured). |

## Shared Support & Native Libraries

- `engines/drama3_common.py` — Shared DAC `.codes.pt` / `.q4.codes.pt` audio validation, 15s VRAM cap, and CPU/CUDA OOM fallback logic for `drama-3` and `drama-3-q4`.
- `engines/moss_tts_delay/` — Self-contained MOSS delay-pattern & prompt builder extracted from the MOSS reference repo.
- `engines/native/` — `libbackbone_bridge.so`, `libs2_bridge.so`, and all required `libllama` / `libs2` / `libggml` shared objects patched with `$ORIGIN` RPATH so no runtime dependency touches `experiments/` or build directories.
