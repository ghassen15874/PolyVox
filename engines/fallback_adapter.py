"""Universal Zero-CUDA CPU Fallback TTS Adapter (`fallback-tts`).

Runs purely via PyTorch + Hugging Face `transformers` (`VitsModel` + `VitsTokenizer`),
requiring no CUDA GPU, no Triton, no compiled C++ bridges, and no system `espeak-ng` binary.
Works on any x86_64/arm64 CPU-only or GPU computer with ~145 MB disk and ~300 MiB RAM.
"""

from __future__ import annotations

import gc
import hashlib
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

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
DEFAULT_FALLBACK_DIR = REPO_ROOT / "models" / "fallback"
MARKUP_RE = re.compile(r"<\|speaker:\d+\|>|\[[^\]]{1,48}\]")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _clean_text_for_vits(text: str) -> str:
    """Strip Drama3 speaker/emotion tags so the CPU fallback speaks clean prose."""
    cleaned = MARKUP_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or text.strip()


def _split_sentences(text: str, max_chars: int = 220) -> list[str]:
    parts = re.split(r"(?<=[.!?؟،;:\n])\s+", text)
    chunks: list[str] = []
    cur = ""
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = f"{cur} {p}".strip() if cur else p
        else:
            if cur:
                chunks.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                words = p.split()
                cur = ""
                for w in words:
                    if len(cur) + len(w) + 1 <= max_chars:
                        cur = f"{cur} {w}".strip() if cur else w
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = w
    if cur:
        chunks.append(cur)
    return chunks or [text[:max_chars]]


class FallbackTtsAdapter:
    """Lightweight CPU-only VITS TTS fallback adapter compatible with any PC."""

    def __init__(self) -> None:
        self._model_dir: Path = DEFAULT_FALLBACK_DIR
        self._initialized = False
        self._loaded = False
        self._tokenizer: VitsTokenizer | None = None
        self._model: VitsModel | None = None
        self._sample_rate = 16000
        self._busy_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._active_job_id: str | None = None
        self._cancel_event: threading.Event | None = None
        self._stage = "idle"
        self._jobs_completed = 0
        self._jobs_cancelled = 0
        self._jobs_failed = 0

    def initialize(self, model_dir: Path, config: dict[str, Any] | None = None) -> None:
        resolved = Path(model_dir).resolve()
        if not (resolved / "config.json").exists():
            raise AdapterError(
                "not_ready",
                f"Fallback TTS model not installed in {resolved}. Download 'fallback-tts' from Models first.",
            )
        if not (resolved / "model.safetensors").exists() and not (resolved / "pytorch_model.bin").exists():
            raise AdapterError(
                "not_ready",
                f"Missing weights inside fallback model directory: {resolved}",
            )
        self._model_dir = resolved
        self._initialized = True

    def load(self) -> None:
        if not self._initialized:
            self.initialize(self._model_dir, {})
        if self._loaded and self._model is not None and self._tokenizer is not None:
            return
        self._stage = "loading_model"
        try:
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            self._tokenizer = VitsTokenizer.from_pretrained(str(self._model_dir), local_files_only=True)
            self._model = VitsModel.from_pretrained(str(self._model_dir), local_files_only=True)
            self._model.eval()
            self._model.to("cpu")
            self._sample_rate = int(getattr(self._model.config, "sampling_rate", 16000) or 16000)
            self._loaded = True
        except Exception as exc:
            raise AdapterError("not_ready", f"Failed loading CPU fallback TTS model: {exc}") from None
        finally:
            self._stage = "idle"

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        gc.collect()

    def shutdown(self) -> None:
        self.unload()

    def cancel(self, job_id: str) -> bool:
        with self._cancel_lock:
            if self._active_job_id == job_id and self._cancel_event is not None:
                self._cancel_event.set()
                return True
            return False

    def health(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        gpu_name = None
        if cuda_ok:
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                pass
        return {
            "initialized": self._initialized and self._loaded,
            "model_id": "fallback-tts",
            "model_dir": str(self._model_dir),
            "stage": self._stage,
            "active_job_id": self._active_job_id,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "device": "cpu",
            "cuda_allocated_mib": 0.0,
            "cuda_reserved_mib": 0.0,
            "cache_cap": 0,
            "jobs_completed": self._jobs_completed,
            "jobs_cancelled": self._jobs_cancelled,
            "jobs_failed": self._jobs_failed,
        }

    def get_capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            tts=True,
            voice_cloning=False,
            reference_conditioning=False,
            multi_speaker_tags=False,
            emotion_bracket_tags=False,
            streaming_granularity="none",
            supports_cooperative_cancel=True,
            notes={
                "device": "CPU (runs on any host without NVIDIA GPU or CUDA)",
                "architecture": "VitsModel (facebook/mms-tts-eng · ~145 MB)",
                "runtime": "Pure PyTorch + transformers (no C++ bridges, Triton, or espeak-ng required)",
                "license": "CC-BY-NC-4.0 (Meta MMS-TTS)",
            },
        )

    def get_memory_requirements(self) -> MemorySpec:
        return MemorySpec(
            min_vram_mib=0.0,
            peak_vram_mib=0.0,
            recommended_ram_mib=512.0,
            disk_gib=0.14,
        )

    def encode_reference(
        self,
        audio_path: Path,
        out_codes_path: Path,
        transcript: str | None = None,
    ) -> dict[str, Any]:
        raise AdapterError(
            "unsupported",
            "The universal CPU fallback engine does not perform voice cloning encoding; select a cloning engine or use built-in fallback voice.",
        )

    def inspect_prompt(self, text: str, reference: Any = None) -> dict[str, Any]:
        cleaned = _clean_text_for_vits(text)
        return {
            "text": text,
            "cleaned_text": cleaned,
            "chunks": len(_split_sentences(cleaned)),
            "exact_unicode_preserved": True,
        }

    def generate(
        self,
        req: GenerateRequest,
        on_progress: ProgressCallback | None = None,
    ) -> GenerateResult:
        if not self._loaded or self._model is None or self._tokenizer is None:
            self.load()

        with self._busy_lock:
            cancel_ev = threading.Event()
            with self._cancel_lock:
                self._active_job_id = req.job_id
                self._cancel_event = cancel_ev
            self._stage = "running"

            t0 = time.perf_counter()
            try:
                if req.seed is not None:
                    torch.manual_seed(int(req.seed))

                cleaned = _clean_text_for_vits(req.text)
                chunks = _split_sentences(cleaned)
                wav_pieces: list[np.ndarray] = []
                gap = np.zeros(int(self._sample_rate * 0.06), dtype=np.float32)

                for idx, chunk in enumerate(chunks):
                    if cancel_ev.is_set():
                        raise JobCancelledError()
                    if on_progress:
                        on_progress({
                            "stage": "cpu_synthesis",
                            "chunk": idx + 1,
                            "total_chunks": len(chunks),
                        })

                    inputs = self._tokenizer(chunk, return_tensors="pt")
                    if inputs["input_ids"].shape[1] == 0:
                        continue
                    with torch.no_grad():
                        out = self._model(**inputs)
                    seg = out.waveform[0].detach().cpu().float().numpy()
                    if seg.size > 0:
                        wav_pieces.append(seg)
                        if idx + 1 < len(chunks):
                            wav_pieces.append(gap)

                if not wav_pieces:
                    raise AdapterError(
                        "validation_error",
                        "Fallback TTS produced no audio tokens for this input (check supported alphabet or language).",
                    )

                wav = np.concatenate(wav_pieces, axis=0)
                peak = float(np.max(np.abs(wav)))
                if peak > 0.99:
                    wav = (wav / peak) * 0.95

                req.out_wav.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_wav = tempfile.mkstemp(
                    prefix=".fallback_", suffix=".wav.tmp", dir=str(req.out_wav.parent)
                )
                os.close(fd)
                try:
                    sf.write(tmp_wav, wav, self._sample_rate, format="WAV")
                    os.replace(tmp_wav, req.out_wav)
                finally:
                    Path(tmp_wav).unlink(missing_ok=True)

                e2e_s = time.perf_counter() - t0
                dur_s = len(wav) / float(self._sample_rate)
                self._jobs_completed += 1
                return GenerateResult(
                    wav_path=req.out_wav,
                    wav_sha256=_sha256_file(req.out_wav),
                    sample_rate=self._sample_rate,
                    duration_s=round(dur_s, 4),
                    generated_frames=len(chunks),
                    prompt_rows=len(chunks),
                    natural_eos=True,
                    prefill_s=0.0,
                    ar_s=round(e2e_s, 4),
                    dac_s=0.0,
                    total_e2e_s=round(e2e_s, 4),
                    peak_ar_alloc_mib=0.0,
                    peak_ar_reserved_mib=0.0,
                )
            except JobCancelledError:
                self._jobs_cancelled += 1
                raise
            except AdapterError:
                self._jobs_failed += 1
                raise
            except Exception as exc:
                self._jobs_failed += 1
                raise AdapterError("internal", f"Fallback TTS synthesis failure: {exc}") from None
            finally:
                with self._cancel_lock:
                    self._active_job_id = None
                    self._cancel_event = None
                self._stage = "idle"

    def generate_stream(self, req: GenerateRequest) -> Iterator[bytes]:
        raise AdapterError("unsupported", "Streaming not supported on FallbackTtsAdapter")
