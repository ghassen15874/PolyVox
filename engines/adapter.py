"""Model adapter protocol and shared request/response types for Drama3 Engine Host."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol


class AdapterError(Exception):
    """Structured adapter error translated to JSONL error codes."""

    def __init__(self, code: str, message: str, detail: str = "", retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail
        self.retryable = retryable


class JobCancelledError(AdapterError):
    """Raised when an active synthesis or encode job is cancelled cooperatively."""

    def __init__(self, message: str = "Job cancelled cleanly at cooperative boundary") -> None:
        super().__init__(code="cancelled", message=message, retryable=True)


@dataclass(frozen=True)
class AdapterCapabilities:
    tts: bool
    voice_cloning: bool
    reference_conditioning: bool
    multi_speaker_tags: bool
    emotion_bracket_tags: bool
    streaming_granularity: str  # "none", "segment", "chunk"
    supports_cooperative_cancel: bool
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemorySpec:
    min_vram_mib: float
    peak_vram_mib: float
    recommended_ram_mib: float
    disk_gib: float


@dataclass
class ReferenceInput:
    text: str
    audio_path: Path | None = None
    codes_path: Path | None = None


@dataclass
class GenerateRequest:
    job_id: str
    text: str
    out_wav: Path
    max_new_frames: int = 200
    temperature: float = 0.85
    top_k: int = 0
    top_p: float = 0.9
    seed: int | None = 42
    max_prompt_rows: int = 2048
    reference: ReferenceInput | None = None
    language: str | None = None
    instruction: str | None = None


@dataclass
class GenerateResult:
    wav_path: Path
    wav_sha256: str
    sample_rate: int
    duration_s: float
    generated_frames: int
    prompt_rows: int
    natural_eos: bool
    prefill_s: float
    ar_s: float
    dac_s: float
    total_e2e_s: float
    peak_ar_alloc_mib: float
    peak_ar_reserved_mib: float


ProgressCallback = Callable[[dict[str, Any]], None]


class AudioModelAdapter(Protocol):
    """Contract implemented by model runtime adapters in engines."""

    def initialize(self, model_dir: Path, config: dict[str, Any]) -> None: ...
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def health(self) -> dict[str, Any]: ...
    def get_capabilities(self) -> AdapterCapabilities: ...
    def get_memory_requirements(self) -> MemorySpec: ...
    def cancel(self, job_id: str) -> bool: ...
    def generate(self, req: GenerateRequest, on_progress: ProgressCallback | None = None) -> GenerateResult: ...
    def encode_reference(self, audio_path: Path, out_codes_path: Path) -> dict[str, Any]: ...
    def generate_stream(self, req: GenerateRequest) -> Iterator[bytes]: ...
