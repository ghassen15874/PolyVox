# Desktop Studio Platform Architecture (`docs/architecture.md`)

## 1. End-to-End Execution Stack

1. **Desktop UI (`ui/`, Tauri 2 + Svelte 5):**
   - Communicates exclusively over loopback `http://127.0.0.1:8765` with the Axum backend (`ui/dist/` embedded into `server/target/debug/desktop`).
   - Exposes unified 4-engine selection across Generate Audio, Voice Cloning Wizard, Voice Library, Settings, and Dashboard.
2. **Rust Control Plane & FIFO GPU Scheduler (`server/`):**
   - `server/crates/api`: HTTP REST endpoints (`/health`, `/v1/models`, `/v1/models/select`, `/v1/voices`, `/v1/characters`, `/v1/audio/speech`, `/v1/jobs/{id}/cancel`), Linux PSI + `MemAvailable` guard (`psi.rs`), and SQLite WAL persistence (`store.rs` -> `data/drama3.db`).
   - `server/crates/engine-client`: Supervises a **single exclusive Python GPU worker** at a time over stdin/stdout UTF-8 JSONL (`-m engines.worker --model-id <id> --model-dir <canonical>`). Switching engines shuts down the previous worker and verifies via `nvidia-smi` that CUDA compute memory is completely released before spawning the next engine.
3. **Python Engine Host (`engines/`):**
   - `engines/worker.py`: Redirects OS fd 1 -> fd 2 so Python/C++/CUDA logs never corrupt JSONL protocol frames.
   - `AudioModelAdapter` implementations:
     - `drama-3`: `Drama3ProductionAdapter` -> protected `src/drama3_optimized_engine.py` (`models/drama3-fp8/`)
     - `moss-tts-v1.5`: `MossTtsV15Adapter` -> `engines/moss_tts_delay/` + `engines/native/libbackbone_bridge.so` (`models/moss/`)
     - `fish-s2-pro`: `S2ProAdapter` -> `engines/native/libs2_bridge.so` (`models/s2/`)
     - `drama-3-q4`: `Drama3Q4Engine` -> `engines/drama3_q4/runtime.py` (`W4A16 G=128`, `e6_safe_800`, `models/drama3-q4/`)

## 2. Unified Voice Library & Engine Conditioning Isolation

- Voice identities (`voice_profiles`), raw consent-attested recordings (`voice_recordings`), consent records (`voice_consent_records`), and character links (`character_profiles`) live once in `data/drama3.db` and `data/voices/<voice_id>/`.
- Derived engine conditioning assets are strictly isolated per engine inside `voice_engine_profiles`:
  - `drama-3` -> `.codes.pt` (44.1 kHz DAC codes)
  - `moss-tts-v1.5` -> `.moss.npy` (24 kHz Tokenizer v1 codes)
  - `fish-s2-pro` -> `.s2voice` (S2 native voice prompt)
  - `drama-3-q4` -> `.q4.codes.pt` (44.1 kHz DAC codes encoded for Q4)
- Existing `.codes.pt`, `.moss.npy`, and `.s2voice` profiles are preserved untouched; `drama-3-q4` encodes its `.q4.codes.pt` profile from the voice's original WAV on demand without overwriting other engines' files.
