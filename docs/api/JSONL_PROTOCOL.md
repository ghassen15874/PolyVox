# Drama3 JSON Lines Worker Protocol (`engine_host.worker`)

## Transport & Stream Isolation

- **Command:** `/home/kali/.pyshare/environments/drama3-airllm/bin/python -u -m engine_host.worker --model-dir /home/kali/Desktop/Drama3-AirLLM/models/drama-3`
- **Framing:** Newline-delimited UTF-8 JSON (`\n`-terminated, single line per message).
- **Stream Separation:**
  - `stdout`: strictly JSONL protocol messages (`worker.ready`, `job.progress`, and request replies). On worker startup, `sys.stdout` is redirected to `sys.stderr` globally so third-party libraries (PyTorch, HuggingFace Tokenizers, DAC) cannot corrupt the protocol pipe.
  - `stderr`: all worker logs, Python tracebacks, and third-party prints.
  - `stdin`: incoming JSONL requests, drained asynchronously by the main loop so `hello`, `health`, `models.list`, `tts.cancel`, and `shutdown` remain responsive while the single-GPU executor runs `tts.generate` or `voice.encode_ref`.

## Worker Lifecycle Events

### `worker.ready`
Emitted once after `Drama3ProductionAdapter.initialize()` succeeds:
```json
{"event":"worker.ready","data":{"initialized":true,"model_id":"drama-3","model_dir":"/home/kali/Desktop/Drama3-AirLLM/models/drama-3","stage":"idle","active_job_id":null,"cuda_available":true,"gpu_name":"NVIDIA GeForce RTX 3050 Laptop GPU","cuda_allocated_mib":0.0,"cuda_reserved_mib":0.0,"cache_cap":160,"jobs_completed":0,"jobs_cancelled":0,"jobs_failed":0}}
```

### `job.progress`
Emitted asynchronously during `tts.generate` (`prefill`, every frame in `ar_decode`, and `dac_decode`):
```json
{"event":"job.progress","job_id":"job-...","request_id":"req-...","data":{"stage":"ar_decode","frame":12,"max_frames":200,"elapsed_s":8.412}}
```

## Operations (`stdin` -> `stdout` Reply)

Every request contains `{"id": "<req_id>", "op": "<op>", "params": {...}}`.
Replies match `"id"`:
- Success: `{"id": "<req_id>", "ok": true, "data": {...}}`
- Failure: `{"id": "<req_id>", "ok": false, "error": {"code": "...", "message": "...", "detail": "...", "retryable": false}}`

| `op` | Params | Success `data` |
| :--- | :--- | :--- |
| `hello` | `{}` | `protocol_version`, `pid`, `model_id`, `health` |
| `health` | `{}` | Adapter telemetry (`stage`, `active_job_id`, CUDA memory, counters) |
| `models.list` | `{}` | Installed model list (`drama-3`) with verified `capabilities` and `memory` |
| `tts.generate` | `job_id`, `text`, `out_wav`, `max_new_frames`, `temperature`, `top_k`, `top_p`, `seed`, `max_prompt_rows`, optional `reference` (`text`, `audio_path` or `codes_path`) | `job_id`, `wav_path`, `wav_sha256`, `sample_rate`, `duration_s`, `generated_frames`, `prompt_rows`, `natural_eos`, `prefill_s`, `ar_s`, `dac_s`, `total_e2e_s`, `peak_ar_alloc_mib`, `peak_ar_reserved_mib` |
| `tts.cancel` | `job_id` | `{"job_id": "...", "cancelled": true\|false}` |
| `voice.encode_ref` | `audio_path`, `out_codes_path` | `codes_path`, `shape`, `frames`, `sample_rate`, `duration_s` |
| `shutdown` | `{}` | Cancels active job if any, awaits cleanup (`<= 15s`), releases CUDA cache, replies `{"shutting_down": true}`, exits `0` |

## Structured Error Codes

- `validation_error`: invalid inputs, missing audio paths, oversized prompts (`> max_prompt_rows`)
- `not_ready`: adapter not initialized or shutting down
- `busy`: single-GPU executor already running another task
- `no_memory`: CUDA OOM during execution
- `cancelled`: aborted cleanly at cooperative layer/frame boundary (`JobCancelledError`)
- `not_implemented`: unsupported operation (`generate_stream`)
- `internal`: unexpected runtime exception
