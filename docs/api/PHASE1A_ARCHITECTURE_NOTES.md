# Drama3 Phase 1A Architecture & Lifecycle Notes

## 1. Protected Production Isolation
Zero changes were made to:
- `src/drama3_optimized_engine.py` (`PromotedDrama3Engine`, `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`)
- `src/inference.py` (`e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`)
- `src/dac_codec.py` (`da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`)

All Phase 1A backend code resides strictly in:
- Python adapter & persistent JSONL worker: `engine_host/` (`__init__.py`, `adapter.py`, `drama3_adapter.py`, `worker.py`)
- Rust Axum daemon & client workspace: `server/` (`crates/engine-client`, `crates/api`, `crates/server`, `openapi.json`)

## 2. Resolving the `PromotedDrama3Engine` Lifecycle Constraint
`PromotedDrama3Engine.generate()` frees `state`, `lm_head_cand`, `codebook_embeddings_gpu`, `codebook_embeddings_cpu`, and calls `self.close()` (clearing `vram_cache`, pinned buffers, and worker executor) **before** loading `codec.pth` (~1.43 GiB VRAM) on a 4 GiB GPU. Consequently, an individual `PromotedDrama3Engine` instance is single-use.

`Drama3ProductionAdapter` resolves sequential request safety without altering Production code by:
1. Hosting **one persistent Python worker process** (`/home/kali/.pyshare/environments/drama3-airllm/bin/python -u -m engine_host.worker`), keeping Python/PyTorch/CUDA initialized and the Linux NVMe OS page cache warm.
2. Instantiating a fresh `_Drama3SessionEngine(PromotedDrama3Engine)` inside an exclusive `_busy_lock` per request.
3. Enforcing a strict `try ... finally:` cleanup block releasing `state`, intermediate tensors, dense staging buffers, pinned slots (`self.close()`), Python GC, and `torch.cuda.empty_cache()` across normal completion, validation failures, CUDA OOM, and cancellations.

## 3. Cooperative Cancellation Design
`_Drama3SessionEngine(PromotedDrama3Engine)` overrides `_run_backbone_layer()` (executed 40 times per forward pass) and wraps `generate_controlled()`:
- A thread-safe `threading.Event` is checked before and immediately after each complete `super()._run_backbone_layer()` call, before Prefill, between AR frames, and before loading the DAC codec.
- Never interrupting inside `super()._run_backbone_layer()` preserves Production's inner `finally:` block that cancels/awaits async I/O futures and returns every borrowed `ExpertPinnedSlot` back to `free_pinned`.
- While waiting in Rust's FIFO scheduler queue, `POST /v1/jobs/{id}/cancel` cancels the queued job immediately without touching Python or the GPU.
- When `JobCancelledError` unwinds, Python returns `{"error": {"code": "cancelled"}}` and Rust transitions both in-memory state and SQLite `generation_jobs` to `"cancelled"` (HTTP `409 Conflict` for sync callers).

## 4. Reference Audio Support Boundary
`Drama3ProductionAdapter` inherits `Drama3Engine.build_prompt_rows(text, ref_audio_codes, ref_text)` and supports pre-encoded `.codes.pt` tensors or WAV/FLAC resampling + 10-codebook DAC encoding via `src/dac_codec.py::load_drama3_codec`. Encoding runs exclusively when no backbone job is active so VRAM remains bounded within 4 GiB.

## 5. Single-GPU Serialization, Worker Crash Recovery & Linux PSI Protection
- **Single-GPU FIFO Scheduler (`crates/api`):** All `POST /v1/audio/speech` requests enqueue onto an internal `tokio::sync::mpsc` FIFO queue consumed by a single sequential worker task (`max_concurrent_gpu_jobs == 1`).
- **Crash & Timeout Resilience (`crates/engine-client`):** Unexpected EOF or stderr crash immediately resolves all pending oneshot waiters with `worker_exited` and cleans job state so no HTTP request or queued job remains wedged indefinitely. Subsequent requests transparently respawn a fresh Python worker.
- **Linux PSI & Memory Guard (`crates/api/src/psi.rs`):** Checks `/proc/meminfo` (`MemAvailable >= 2500 MiB`), `/proc/pressure/memory` (`some avg10 <= 25%`, `full avg10 <= 5%`), and samples `pswpout` before admitting GPU synthesis (`HTTP 503 no_memory` on pressure).
- **Localhost Security Default:** Binds strictly to `127.0.0.1:8765` and refuses non-loopback `SocketAddr` binds at startup unless explicitly overridden.
