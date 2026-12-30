"""Native C++/CUDA Fish Audio S2-Pro adapter for Drama3 Engine Host."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Iterator

from engines.adapter import (
    AdapterCapabilities,
    AdapterError,
    GenerateRequest,
    GenerateResult,
    JobCancelledError,
    MemorySpec,
    ProgressCallback,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BRIDGE_SO = REPO_ROOT / "engines" / "native" / "libs2_bridge.so"
DEFAULT_NGPUS = 36
DEFAULT_THREADS = 4
OFFLINE_SINGLE_PASS_STRIDE = 4096

_PROGRESS_CB = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_void_p)
_CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)


class _S2BridgeMetrics(ctypes.Structure):
    _fields_ = [
        ("sample_rate", ctypes.c_int32),
        ("generated_frames", ctypes.c_int32),
        ("prompt_frames", ctypes.c_int32),
        ("duration_s", ctypes.c_double),
        ("ar_s", ctypes.c_double),
        ("dac_s", ctypes.c_double),
        ("total_e2e_s", ctypes.c_double),
        ("natural_eos", ctypes.c_int32),
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _query_process_vram_mib() -> tuple[bool, str | None, float]:
    pid = os.getpid()
    gpu_name: str | None = None
    cuda_ok = False
    vram_mib = 0.0
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=1.5,
        ).strip()
        if q:
            gpu_name = q.splitlines()[0].strip()
            cuda_ok = True
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.5,
        )
        for line in apps.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                vram_mib = float(parts[1])
                break
    except Exception:
        pass
    return cuda_ok, gpu_name, vram_mib


def _bind_bridge(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int32 = ctypes.c_int32
    c_float = ctypes.c_float
    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)

    lib.s2_bridge_create.argtypes = [c_char_p, c_char_p, c_int32, c_int32, c_int32, c_char_p, c_int32]
    lib.s2_bridge_create.restype = c_void_p

    lib.s2_bridge_free.argtypes = [c_void_p]
    lib.s2_bridge_free.restype = None

    lib.s2_bridge_sample_rate.argtypes = [c_void_p]
    lib.s2_bridge_sample_rate.restype = c_int32

    lib.s2_bridge_encode_s2voice.argtypes = [
        c_void_p, c_char_p, c_char_p, c_char_p, c_int32,
        c_double_p, c_int32_p, c_int32_p, c_char_p, c_int32,
    ]
    lib.s2_bridge_encode_s2voice.restype = c_int32

    lib.s2_bridge_synthesize.argtypes = [
        c_void_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_int32,
        c_float,
        c_float,
        c_int32,
        c_int32,
        c_int32,
        c_char_p,
        _PROGRESS_CB,
        _CANCEL_CB,
        c_void_p,
        ctypes.POINTER(_S2BridgeMetrics),
        c_char_p,
        c_int32,
    ]
    lib.s2_bridge_synthesize.restype = c_int32
    return lib


class S2ProAdapter:
    """Adapter hosting persistent native CUDA s2.cpp pipeline via libs2_bridge.so."""

    def __init__(self) -> None:
        self._model_dir: Path | None = None
        self._config: dict[str, Any] = {}
        self._initialized = False
        self._loaded = False
        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self._gguf_path: Path | None = None
        self._tokenizer_path: Path | None = None
        self._gpu_layers = DEFAULT_NGPUS
        self._n_threads = DEFAULT_THREADS
        self._busy_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._active_job_id: str | None = None
        self._active_stage: str = "idle"
        self._cancel_event: threading.Event | None = None
        self._jobs_completed = 0
        self._jobs_cancelled = 0
        self._jobs_failed = 0

    def initialize(self, model_dir: Path, config: dict[str, Any] | None = None) -> None:
        resolved = model_dir.resolve()
        gguf_path = resolved / "s2-pro-q4_k_m.gguf"
        tok_path = resolved / "tokenizer.json"
        if not gguf_path.exists():
            raise AdapterError("not_ready", f"Missing required S2-Pro GGUF model: {gguf_path}")
        if not tok_path.exists():
            raise AdapterError("not_ready", f"Missing required S2-Pro tokenizer: {tok_path}")

        bridge_so = Path(str((config or {}).get("bridge_so") or DEFAULT_BRIDGE_SO))
        if not bridge_so.exists():
            raise AdapterError("not_ready", f"Missing native S2 bridge library: {bridge_so}")

        try:
            self._lib = _bind_bridge(ctypes.CDLL(str(bridge_so)))
        except OSError as exc:
            raise AdapterError(
                "not_ready",
                f"Native S2 CUDA bridge failed to load on this host ({exc}); use 'fallback-tts' or enable Auto-Fallback on CPU-only systems.",
            ) from None
        self._model_dir = resolved
        self._gguf_path = gguf_path
        self._tokenizer_path = tok_path
        self._config = dict(config or {})
        self._gpu_layers = int(self._config.get("gpu_layers", DEFAULT_NGPUS))
        self._n_threads = min(int(self._config.get("threads", DEFAULT_THREADS)), os.cpu_count() or 1)
        self._initialized = True

    def load(self) -> None:
        if not self._initialized or self._lib is None or self._gguf_path is None or self._tokenizer_path is None:
            raise AdapterError("not_ready", "S2ProAdapter is not initialized")
        if self._loaded and self._handle:
            return

        self._active_stage = "loading_model"
        err_buf = ctypes.create_string_buffer(512)
        try:
            handle = self._lib.s2_bridge_create(
                str(self._gguf_path).encode("utf-8"),
                str(self._tokenizer_path).encode("utf-8"),
                0,
                self._gpu_layers,
                self._n_threads,
                err_buf,
                len(err_buf),
            )
            if not handle:
                msg = err_buf.value.decode("utf-8", errors="replace") or "Failed initializing CUDA S2 pipeline"
                code = "no_memory" if ("out of memory" in msg.lower() or "alloc" in msg.lower()) else "not_ready"
                raise AdapterError(code, msg)
            self._handle = int(handle)
            self._loaded = True
        finally:
            self._active_stage = "idle"

    def unload(self) -> None:
        if self._lib is not None and self._handle:
            try:
                self._lib.s2_bridge_free(ctypes.c_void_p(self._handle))
            finally:
                self._handle = None
                self._loaded = False

    def health(self) -> dict[str, Any]:
        cuda_ok, gpu_name, vram_mib = _query_process_vram_mib()
        return {
            "initialized": self._initialized and self._loaded,
            "model_id": "fish-s2-pro",
            "model_dir": str(self._model_dir) if self._model_dir else None,
            "stage": self._active_stage,
            "active_job_id": self._active_job_id,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "cuda_allocated_mib": round(vram_mib, 2),
            "cuda_reserved_mib": round(vram_mib, 2),
            "cache_cap": 0,
            "gpu_layers": self._gpu_layers,
            "codec_backend": "CPU",
            "offline_decode_stride": OFFLINE_SINGLE_PASS_STRIDE,
            "jobs_completed": self._jobs_completed,
            "jobs_cancelled": self._jobs_cancelled,
            "jobs_failed": self._jobs_failed,
        }

    def get_capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            tts=True,
            voice_cloning=True,
            reference_conditioning=True,
            multi_speaker_tags=True,
            emotion_bracket_tags=True,
            streaming_granularity="none",
            supports_cooperative_cancel=True,
            notes={
                "license": "Fish Audio Research License (Non-Commercial / Research Use Only — NOT cleared for commercial deployment)",
                "runtime": "Native rodrigomatta/s2.cpp CUDA Q4_K_M (--gpu-layers 36, --codec-cpu, --threads 4, offline --stream-decode-stride 4096)",
                "voice_profile_format": ".s2voice (S2-Pro isolated; DRAMA3 .codes.pt profiles are incompatible)",
                "multilingual": "Qwen3 ByteLevel BPE UTF-8 tokenizer; validated on English and Arabic in Phase 1/1.5",
                "determinism": "s2.cpp uses std::random_device internally; seed is logged for audit parity",
            },
        )

    def get_memory_requirements(self) -> MemorySpec:
        return MemorySpec(
            min_vram_mib=2400.0,
            peak_vram_mib=2900.0,
            recommended_ram_mib=4096.0,
            disk_gib=3.34,
        )

    def cancel(self, job_id: str) -> bool:
        with self._cancel_lock:
            if self._active_job_id == job_id and self._cancel_event is not None:
                self._cancel_event.set()
                return True
            return False

    def inspect_prompt(self, text: str) -> dict[str, Any]:
        if not self._initialized or self._tokenizer_path is None:
            raise AdapterError("not_ready", "S2ProAdapter not initialized")
        if not text.strip():
            raise AdapterError("validation_error", "Input text must be non-empty")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self._tokenizer_path))
        enc = tok.encode(text)
        roundtrip = tok.decode(enc.ids, skip_special_tokens=False)
        return {
            "original_text": text,
            "prompt_user_text": text,
            "token_count": len(enc.ids),
            "decoded_roundtrip": roundtrip,
            "exact_unicode_preserved": (text.strip() in roundtrip) or (roundtrip.strip() == text.strip()),
        }

    def encode_reference(
        self,
        audio_path: Path,
        out_codes_path: Path,
        transcript: str = "",
    ) -> dict[str, Any]:
        if not self._initialized:
            raise AdapterError("not_ready", "S2ProAdapter not initialized")
        if not self._loaded or not self._handle:
            self.load()
        assert self._lib is not None and self._handle is not None
        if not audio_path.exists():
            raise AdapterError("validation_error", f"Reference audio not found: {audio_path}")
        if out_codes_path.suffix.lower() == ".pt" or out_codes_path.name.endswith(".codes.pt"):
            raise AdapterError(
                "validation_error",
                "fish-s2-pro requires '.s2voice' reference files; refusing DRAMA3 '.codes.pt' path",
            )
        if not self._busy_lock.acquire(blocking=False):
            raise AdapterError("busy", "S2 worker is busy with another operation", retryable=True)

        try:
            self._active_stage = "encoding_reference"
            out_codes_path.parent.mkdir(parents=True, exist_ok=True)
            dur_s = ctypes.c_double(0.0)
            sr = ctypes.c_int32(44100)
            frames = ctypes.c_int32(0)
            err_buf = ctypes.create_string_buffer(512)
            rc = self._lib.s2_bridge_encode_s2voice(
                ctypes.c_void_p(self._handle),
                str(audio_path).encode("utf-8"),
                (transcript or " ").encode("utf-8"),
                str(out_codes_path).encode("utf-8"),
                self._n_threads,
                ctypes.byref(dur_s),
                ctypes.byref(sr),
                ctypes.byref(frames),
                err_buf,
                len(err_buf),
            )
            if rc != 0:
                msg = err_buf.value.decode("utf-8", errors="replace") or f"encode failed (rc={rc})"
                raise AdapterError("validation_error" if rc == -3 else "internal", msg)
            return {
                "codes_path": str(out_codes_path),
                "format": "s2voice",
                "audio_sha256": _sha256_file(audio_path),
                "frames": int(frames.value),
                "sample_rate": int(sr.value),
                "duration_s": round(float(dur_s.value), 4),
            }
        finally:
            self._active_stage = "idle"
            self._busy_lock.release()

    def generate(
        self,
        req: GenerateRequest,
        on_progress: ProgressCallback | None = None,
    ) -> GenerateResult:
        if not self._initialized:
            raise AdapterError("not_ready", "S2ProAdapter not initialized")
        if not req.text or not req.text.strip():
            raise AdapterError("validation_error", "Input text must be non-empty")
        if req.max_new_frames < 1 or req.max_new_frames > 2000:
            raise AdapterError("validation_error", f"max_new_frames={req.max_new_frames} outside [1, 2000]")

        s2voice_path = ""
        ref_audio_path = ""
        ref_text = ""
        if req.reference is not None:
            if req.reference.codes_path is not None:
                if req.reference.codes_path.name.endswith(".codes.pt") or req.reference.codes_path.suffix.lower() != ".s2voice":
                    raise AdapterError(
                        "validation_error",
                        f"Incompatible reference profile '{req.reference.codes_path.name}': fish-s2-pro requires '.s2voice'",
                    )
                if not req.reference.codes_path.exists():
                    raise AdapterError(
                        "validation_error",
                        f"Missing .s2voice profile: {req.reference.codes_path}",
                    )
                s2voice_path = str(req.reference.codes_path)
            elif req.reference.audio_path is not None:
                if not req.reference.text.strip():
                    raise AdapterError("validation_error", "reference.text is required when passing reference audio")
                ref_audio_path = str(req.reference.audio_path)
                ref_text = req.reference.text.strip()

        if not self._busy_lock.acquire(blocking=False):
            raise AdapterError("busy", "S2 GPU worker is busy with an active generation job", retryable=True)

        cancel_evt = threading.Event()
        with self._cancel_lock:
            self._active_job_id = req.job_id
            self._cancel_event = cancel_evt

        t0 = time.monotonic()
        try:
            if not self._loaded or not self._handle:
                if on_progress:
                    on_progress({"stage": "loading_model", "elapsed_s": 0.0})
                self.load()
            assert self._lib is not None and self._handle is not None

            req.out_wav.parent.mkdir(parents=True, exist_ok=True)
            self._active_stage = "generating"
            if on_progress:
                on_progress({
                    "stage": "prefill",
                    "max_frames": int(req.max_new_frames),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                })

            @_PROGRESS_CB
            def _on_prog(frame: int, max_f: int, stage_bytes: bytes, _ud: int | None) -> None:
                stage_s = stage_bytes.decode("utf-8", errors="replace") if stage_bytes else "generating"
                self._active_stage = stage_s
                if on_progress:
                    on_progress({
                        "stage": stage_s,
                        "frame": int(frame),
                        "max_frames": int(max_f),
                        "elapsed_s": round(time.monotonic() - t0, 3),
                    })

            @_CANCEL_CB
            def _is_cancelled(_ud: int | None) -> int:
                return 1 if cancel_evt.is_set() else 0

            metrics = _S2BridgeMetrics()
            err_buf = ctypes.create_string_buffer(512)
            rc = self._lib.s2_bridge_synthesize(
                ctypes.c_void_p(self._handle),
                req.text.encode("utf-8"),
                s2voice_path.encode("utf-8"),
                ref_audio_path.encode("utf-8"),
                ref_text.encode("utf-8"),
                int(req.max_new_frames),
                float(req.temperature),
                float(req.top_p),
                int(req.top_k),
                self._n_threads,
                OFFLINE_SINGLE_PASS_STRIDE,
                str(req.out_wav).encode("utf-8"),
                _on_prog,
                _is_cancelled,
                None,
                ctypes.byref(metrics),
                err_buf,
                len(err_buf),
            )

            if rc == 1 or cancel_evt.is_set():
                if req.out_wav.exists():
                    req.out_wav.unlink(missing_ok=True)
                self._jobs_cancelled += 1
                raise JobCancelledError()

            if rc != 0:
                msg = err_buf.value.decode("utf-8", errors="replace") or f"S2 synthesis failed (rc={rc})"
                self._jobs_failed += 1
                code = "no_memory" if "out of memory" in msg.lower() else ("validation_error" if rc in (-2, -3, -4) else "internal")
                raise AdapterError(code, msg)

            if not req.out_wav.exists():
                self._jobs_failed += 1
                raise AdapterError("internal", f"S2 synthesis did not produce WAV file: {req.out_wav}")

            with wave.open(str(req.out_wav), "rb") as w:
                sr = w.getframerate()
                n_frames = w.getnframes()
                dur_s = float(n_frames) / float(sr) if sr > 0 else float(metrics.duration_s)

            _, _, vram_mib = _query_process_vram_mib()
            self._jobs_completed += 1
            return GenerateResult(
                wav_path=req.out_wav,
                wav_sha256=_sha256_file(req.out_wav),
                sample_rate=int(sr or metrics.sample_rate or 44100),
                duration_s=round(dur_s, 4),
                generated_frames=int(metrics.generated_frames),
                prompt_rows=int(metrics.prompt_frames),
                natural_eos=bool(metrics.natural_eos),
                prefill_s=0.0,
                ar_s=round(float(metrics.ar_s), 4),
                dac_s=round(float(metrics.dac_s), 4),
                total_e2e_s=round(float(metrics.total_e2e_s), 4),
                peak_ar_alloc_mib=round(vram_mib, 2),
                peak_ar_reserved_mib=round(vram_mib, 2),
            )
        except AdapterError:
            raise
        except Exception as exc:
            self._jobs_failed += 1
            sys.stderr.write(f"[s2pro-adapter] Unexpected error: {exc}\n")
            sys.stderr.flush()
            raise AdapterError("internal", f"Unexpected S2 synthesis failure: {exc}", detail=str(exc)) from exc
        finally:
            with self._cancel_lock:
                self._active_job_id = None
                self._cancel_event = None
            self._active_stage = "idle"
            self._busy_lock.release()

    def generate_stream(self, req: GenerateRequest) -> Iterator[bytes]:
        raise AdapterError("unsupported_operation", "Chunk streaming is not enabled on this adapter")
