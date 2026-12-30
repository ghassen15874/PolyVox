"""Persistent stdin/stdout JSON Lines worker hosting Drama3ProductionAdapter.

Stdout is strictly reserved for UTF-8 JSONL protocol frames.
All diagnostics and library prints are redirected to stderr.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
import signal
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Reserve OS fd 1 for JSONL protocol output before redirecting fd 1 -> fd 2 (stderr)
# so C/C++ (ggml/CUDA/s2.cpp) and Python prints never contaminate stdout JSONL frames.
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="strict")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
_PROTOCOL_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", errors="strict", buffering=1, closefd=True)
sys.stdout = sys.stderr
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.adapter import AdapterError, GenerateRequest, ReferenceInput  # noqa: E402
from engines.drama3_adapter import Drama3ProductionAdapter  # noqa: E402
from engines.drama3_q4 import Drama3Q4Engine  # noqa: E402
from engines.fallback_adapter import FallbackTtsAdapter  # noqa: E402
from engines.moss_adapter import MossTtsV15Adapter  # noqa: E402
from engines.s2pro_adapter import S2ProAdapter  # noqa: E402


def _log(msg: str) -> None:
    sys.stderr.write(f"[engine-worker pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


class JsonlWorkerServer:
    def __init__(self, model_dir: Path, model_id: str = "drama-3") -> None:
        self.model_id = model_id
        self.model_dir = model_dir.resolve()
        if model_id == "fish-s2-pro":
            self.adapter: Any = S2ProAdapter()
            self.adapter.initialize(self.model_dir, {})
            self.adapter.load()
        elif model_id == "moss-tts-v1.5":
            self.adapter = MossTtsV15Adapter()
            self.adapter.initialize(self.model_dir, {})
            self.adapter.load()
        elif model_id == "drama-3-q4":
            self.adapter = Drama3Q4Engine()
            self.adapter.initialize(self.model_dir, {})
            self.adapter.load()
        elif model_id == "fallback-tts":
            self.adapter = FallbackTtsAdapter()
            self.adapter.initialize(self.model_dir, {})
            self.adapter.load()
        else:
            self.adapter = Drama3ProductionAdapter()
            self.adapter.initialize(self.model_dir, {})
        self._out_lock = threading.Lock()
        self._gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"{model_id}-gpu")
        self._gpu_busy_lock = threading.Lock()
        self._active_future: Future[Any] | None = None
        self._active_job_id: str | None = None
        self._shutdown_requested = threading.Event()

    def emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._out_lock:
            _PROTOCOL_OUT.write(line + "\n")
            _PROTOCOL_OUT.flush()

    def reply_ok(self, req_id: str, data: dict[str, Any]) -> None:
        self.emit({"id": req_id, "ok": True, "data": data})

    def reply_err(
        self,
        req_id: str,
        code: str,
        message: str,
        detail: str = "",
        retryable: bool = False,
    ) -> None:
        self.emit({
            "id": req_id,
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "detail": detail,
                "retryable": retryable,
            },
        })

    def _run_tts_generate(self, req_id: str, params: dict[str, Any]) -> None:
        job_id = str(params.get("job_id") or req_id)
        reply: dict[str, Any] | None = None
        try:
            text = params.get("text")
            out_wav = params.get("out_wav")
            if not isinstance(text, str) or not isinstance(out_wav, str):
                raise AdapterError("validation_error", "'text' and 'out_wav' strings are required")

            ref_obj = params.get("reference")
            ref: ReferenceInput | None = None
            if isinstance(ref_obj, dict):
                audio_p = Path(ref_obj["audio_path"]) if ref_obj.get("audio_path") else None
                codes_p = Path(ref_obj["codes_path"]) if ref_obj.get("codes_path") else None
                ref = ReferenceInput(
                    text=str(ref_obj.get("text") or ""),
                    audio_path=audio_p,
                    codes_path=codes_p,
                )

            seed_val = params.get("seed", 42)
            req = GenerateRequest(
                job_id=job_id,
                text=text,
                out_wav=Path(out_wav),
                max_new_frames=int(params.get("max_new_frames", 200)),
                temperature=float(params.get("temperature", 0.85)),
                top_k=int(params.get("top_k", 0)),
                top_p=float(params.get("top_p", 0.9)),
                seed=int(seed_val) if seed_val is not None else None,
                max_prompt_rows=int(params.get("max_prompt_rows", 2048)),
                reference=ref,
                language=params.get("language"),
                instruction=params.get("instruction"),
            )

            def on_progress(data: dict[str, Any]) -> None:
                self.emit({
                    "event": "job.progress",
                    "job_id": job_id,
                    "request_id": req_id,
                    "data": data,
                })

            res = self.adapter.generate(req, on_progress=on_progress)
            reply = {
                "id": req_id,
                "ok": True,
                "data": {
                    "job_id": job_id,
                    "wav_path": str(res.wav_path),
                    "wav_sha256": res.wav_sha256,
                    "sample_rate": res.sample_rate,
                    "duration_s": round(res.duration_s, 4),
                    "generated_frames": res.generated_frames,
                    "prompt_rows": res.prompt_rows,
                    "natural_eos": res.natural_eos,
                    "prefill_s": round(res.prefill_s, 4),
                    "ar_s": round(res.ar_s, 4),
                    "dac_s": round(res.dac_s, 4),
                    "total_e2e_s": round(res.total_e2e_s, 4),
                    "peak_ar_alloc_mib": round(res.peak_ar_alloc_mib, 2),
                    "peak_ar_reserved_mib": round(res.peak_ar_reserved_mib, 2),
                },
            }
        except AdapterError as exc:
            traceback.clear_frames(exc.__traceback__)
            reply = {
                "id": req_id,
                "ok": False,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "detail": exc.detail,
                    "retryable": exc.retryable,
                },
            }
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            traceback.clear_frames(exc.__traceback__)
            reply = {
                "id": req_id,
                "ok": False,
                "error": {
                    "code": "internal",
                    "message": f"Unhandled worker error: {exc}",
                    "detail": str(exc),
                    "retryable": False,
                },
            }
        finally:
            self._active_job_id = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            self._gpu_busy_lock.release()
        if reply is not None:
            self.emit(reply)

    def _run_encode_ref(self, req_id: str, params: dict[str, Any]) -> None:
        reply: dict[str, Any] | None = None
        try:
            audio_path = params.get("audio_path")
            out_codes_path = params.get("out_codes_path")
            transcript = str(params.get("transcript") or "")
            if not isinstance(audio_path, str) or not isinstance(out_codes_path, str):
                raise AdapterError("validation_error", "'audio_path' and 'out_codes_path' strings are required")
            if self.model_id == "fish-s2-pro":
                data = self.adapter.encode_reference(
                    Path(audio_path),
                    Path(out_codes_path),
                    transcript=transcript,
                )
            else:
                data = self.adapter.encode_reference(Path(audio_path), Path(out_codes_path))
            reply = {"id": req_id, "ok": True, "data": data}
        except AdapterError as exc:
            reply = {
                "id": req_id,
                "ok": False,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "detail": exc.detail,
                    "retryable": exc.retryable,
                },
            }
        except Exception as exc:
            reply = {
                "id": req_id,
                "ok": False,
                "error": {
                    "code": "internal",
                    "message": f"Unhandled encode error: {exc}",
                    "detail": str(exc),
                    "retryable": False,
                },
            }
        finally:
            self._active_job_id = None
            self._gpu_busy_lock.release()
        if reply is not None:
            self.emit(reply)

    def handle_message(self, raw_line: str) -> None:
        try:
            msg = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            self.reply_err("unknown", "validation_error", f"Malformed JSON line: {exc}")
            return

        if not isinstance(msg, dict):
            self.reply_err("unknown", "validation_error", "Message must be a JSON object")
            return

        req_id = str(msg.get("id") or "")
        op = msg.get("op")
        params = msg.get("params") or {}
        if not req_id:
            self.reply_err("unknown", "validation_error", "Missing 'id' field")
            return
        if not isinstance(params, dict):
            self.reply_err(req_id, "validation_error", "'params' must be a JSON object")
            return

        if op == "hello":
            self.reply_ok(
                req_id,
                {
                    "protocol_version": "1.0",
                    "pid": os.getpid(),
                    "model_id": self.model_id,
                    "health": self.adapter.health(),
                },
            )
        elif op == "health":
            self.reply_ok(req_id, self.adapter.health())
        elif op == "models.list":
            self.reply_ok(
                req_id,
                {
                    "models": [
                        {
                            "id": self.model_id,
                            "installed": True,
                            "capabilities": asdict(self.adapter.get_capabilities()),
                            "memory": asdict(self.adapter.get_memory_requirements()),
                        }
                    ]
                },
            )
        elif op == "tts.inspect_prompt":
            text = str(params.get("text") or "")
            self.reply_ok(req_id, self.adapter.inspect_prompt(text))
        elif op == "tts.cancel":
            job_id = str(params.get("job_id") or "")
            cancelled = self.adapter.cancel(job_id) if job_id else False
            self.reply_ok(req_id, {"job_id": job_id, "cancelled": cancelled})
        elif op == "tts.generate":
            if self._shutdown_requested.is_set():
                self.reply_err(req_id, "not_ready", "Worker is shutting down")
                return
            if not self._gpu_busy_lock.acquire(blocking=False):
                self.reply_err(req_id, "busy", "Worker GPU executor is busy", retryable=True)
                return
            self._active_job_id = str(params.get("job_id") or req_id)
            self._active_future = self._gpu_exec.submit(self._run_tts_generate, req_id, params)
        elif op == "voice.encode_ref":
            if self._shutdown_requested.is_set():
                self.reply_err(req_id, "not_ready", "Worker is shutting down")
                return
            if not self._gpu_busy_lock.acquire(blocking=False):
                self.reply_err(req_id, "busy", "Worker GPU executor is busy", retryable=True)
                return
            self._active_job_id = f"encode-{req_id}"
            self._active_future = self._gpu_exec.submit(self._run_encode_ref, req_id, params)
        elif op == "shutdown":
            self._shutdown_requested.set()
            if self._active_job_id:
                self.adapter.cancel(self._active_job_id)
            fut = self._active_future
            if fut is not None and not fut.done():
                try:
                    fut.result(timeout=15.0)
                except Exception as exc:
                    _log(f"Active task error during shutdown: {exc}")
            self.adapter.unload()
            self.reply_ok(req_id, {"shutting_down": True})
        else:
            self.reply_err(req_id, "validation_error", f"Unsupported op: {op!r}")

    def run(self) -> int:
        _log(f"Worker started with model_dir={self.model_dir}")
        self.emit({"event": "worker.ready", "data": self.adapter.health()})

        try:
            for line in sys.stdin:
                stripped = line.strip()
                if not stripped:
                    continue
                self.handle_message(stripped)
                if self._shutdown_requested.is_set():
                    break
        except KeyboardInterrupt:
            self._shutdown_requested.set()
        finally:
            if self._active_job_id:
                self.adapter.cancel(self._active_job_id)
            fut = self._active_future
            if fut is not None and not fut.done():
                try:
                    fut.result(timeout=15.0)
                except Exception:
                    pass
            self.adapter.unload()
            self._gpu_exec.shutdown(wait=True)
            _log("Worker exited cleanly")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PolyVox Studio Multi-Engine Persistent JSONL Worker")
    parser.add_argument(
        "--model-id",
        default="moss-tts-v1.5",
        choices=["drama-3", "moss-tts-v1.5", "fish-s2-pro", "drama-3-q4", "fallback-tts"],
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    if args.model_dir is not None:
        model_dir = args.model_dir
    elif args.model_id == "fish-s2-pro":
        model_dir = REPO_ROOT / "models" / "s2"
    elif args.model_id == "moss-tts-v1.5":
        model_dir = REPO_ROOT / "models" / "moss"
    elif args.model_id == "drama-3-q4":
        model_dir = REPO_ROOT / "models" / "drama3-q4"
    elif args.model_id == "fallback-tts":
        model_dir = REPO_ROOT / "models" / "fallback"
    else:
        model_dir = REPO_ROOT / "models" / "drama3-fp8"

    def _sig_handler(signum: int, _frame: Any) -> None:
        _log(f"Received signal {signum}, requesting clean shutdown")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sig_handler)
    server = JsonlWorkerServer(model_dir, model_id=args.model_id)
    return server.run()


if __name__ == "__main__":
    raise SystemExit(main())
