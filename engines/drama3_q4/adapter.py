"""Desktop Studio adapter for DRAMA 3 Q4 (`W4A16 G=128`, `e6_safe_800` default)."""

from __future__ import annotations

import gc
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Iterator

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.adapter import (  # noqa: E402
    AdapterCapabilities,
    AdapterError,
    GenerateRequest,
    GenerateResult,
    JobCancelledError,
    MemorySpec,
    ProgressCallback,
)
from engines.drama3_common import (  # noqa: E402
    apply_accepted_cpu_runtime,
    cap_reference_for_vram,
    encode_mono_to_dac_codes,
    inspect_drama3_prompt,
    read_and_validate_reference_audio,
    resolve_drama3_codec_path,
    sha256_file,
    validate_drama3_generate_params,
)
from engines.drama3_q4.runtime import (  # noqa: E402
    Q4_RUNTIME_CONFIGS,
    Drama3Q4RuntimeEngine,
    select_q4_runtime_config,
)


class Drama3Q4Engine:
    """Adapter hosting DRAMA 3 Q4 W4A16 (`e6_safe_800` default, `q4_base_310` fallback)."""

    def __init__(self) -> None:
        self._model_dir: Path | None = None
        self._codec_path: Path | None = None
        self._config: dict[str, Any] = {}
        self._runtime_config: str = "e6_safe_800"
        self._initialized = False
        self._loaded = False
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
        for required in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
            if not (resolved / required).exists():
                raise AdapterError("not_ready", f"Missing required Q4 model file: {resolved / required}")

        codec_path = resolve_drama3_codec_path(resolved)
        if not codec_path.exists():
            raise AdapterError("not_ready", f"Missing required DAC codec file for DRAMA 3 Q4: {codec_path}")

        cfg = dict(config or {})
        req_rt = str(cfg.get("runtime_config") or "auto").strip()
        if req_rt == "auto":
            self._auto_scale = True
            self._runtime_config = select_q4_runtime_config()
        else:
            if req_rt not in Q4_RUNTIME_CONFIGS:
                raise AdapterError(
                    "validation_error",
                    f"Unsupported Q4 runtime_config '{req_rt}'; allowed configs: auto, {sorted(Q4_RUNTIME_CONFIGS)}",
                )
            self._auto_scale = False
            self._runtime_config = req_rt

        apply_accepted_cpu_runtime()
        self._model_dir = resolved
        self._codec_path = codec_path
        self._config = cfg
        self._initialized = True

    def load(self) -> None:
        if not self._initialized:
            raise AdapterError("not_ready", "DRAMA 3 Q4 adapter not initialized")
        # Like PromotedDrama3Engine, the Q4 engine allocates its hybrid expert pool
        # cleanly per synthesis request so all AR VRAM is released strictly before DAC decode.
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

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
        total_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 2) if cuda_ok else 0.0
        alloc_mib = round(torch.cuda.memory_allocated(0) / (1024.0 ** 2), 2) if cuda_ok else 0.0
        reserved_mib = round(torch.cuda.memory_reserved(0) / (1024.0 ** 2), 2) if cuda_ok else 0.0
        quotas = Q4_RUNTIME_CONFIGS[self._runtime_config]["cache_quotas"]
        return {
            "initialized": self._initialized,
            "loaded": self._loaded,
            "model_id": "drama-3-q4",
            "model_dir": str(self._model_dir) if self._model_dir else None,
            "codec_path": str(self._codec_path) if self._codec_path else None,
            "quantization": "W4A16 (GPTQ sym G=128)",
            "runtime_config": self._runtime_config,
            "cache_cap": sum(quotas),
            "stage": self._active_stage,
            "active_job_id": self._active_job_id,
            "cuda_available": cuda_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
            "cuda_total_mib": total_mib,
            "cuda_allocated_mib": alloc_mib,
            "cuda_reserved_mib": reserved_mib,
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
                "quantization": "W4A16 (GPTQ symmetric, group_size=128) + Triton fused GEMV/dequant",
                "runtime_config": f"{self._runtime_config} default (800-slot L0..L7 cache + GPU shared MTP tower; internal fallback: q4_base_310)",
                "voice_profile_format": ".q4.codes.pt (44.1 kHz DAC codes encoded from reference WAV)",
                "multilingual": "Drama 3 tokenizer and backbone accept arbitrary UTF-8 Unicode (up to 83 languages).",
                "speaker_tags": "Prompt pass-through for <|speaker:0..15|> prefixes.",
                "emotion_tags": "Prompt pass-through for inline [bracket] cues in any language.",
                "license": "Fish Audio Community License Agreement v1.0",
            },
        )

    def get_memory_requirements(self) -> MemorySpec:
        if self._runtime_config == "q4_base_310":
            return MemorySpec(
                min_vram_mib=1726.0,
                peak_vram_mib=1750.0,
                recommended_ram_mib=6000.0,
                disk_gib=20.66,
            )
        return MemorySpec(
            min_vram_mib=3126.0,
            peak_vram_mib=3296.0,
            recommended_ram_mib=6000.0,
            disk_gib=20.66,
        )

    def inspect_prompt(self, text: str) -> dict[str, Any]:
        if not self._initialized or self._model_dir is None:
            raise AdapterError("not_ready", "DRAMA 3 Q4 adapter not initialized")
        return inspect_drama3_prompt(self._model_dir, text)

    def encode_reference(self, audio_path: Path, out_codes_path: Path) -> dict[str, Any]:
        if not self._initialized or self._model_dir is None or self._codec_path is None:
            raise AdapterError("not_ready", "DRAMA 3 Q4 adapter not initialized")
        if not torch.cuda.is_available():
            raise AdapterError(
                "not_ready",
                "Drama 3 Q4 requires a CUDA-capable NVIDIA GPU (enable Auto-Fallback or select 'fallback-tts' on CPU-only systems).",
            )
        if not audio_path.exists():
            raise AdapterError("validation_error", f"Reference audio not found: {audio_path}")
        if not self._busy_lock.acquire(blocking=False):
            raise AdapterError("busy", "GPU worker is busy with another operation", retryable=True)

        try:
            self._active_stage = "encoding_reference"
            mono, sr, raw_duration_s = read_and_validate_reference_audio(audio_path)
            codes_cpu, target_sr = encode_mono_to_dac_codes(self._codec_path, mono, sr, log_tag="drama3-q4")
            out_codes_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(codes_cpu, out_codes_path)
            duration_s = float(codes_cpu.shape[1] * 2048) / float(target_sr) if target_sr > 0 else raw_duration_s
            return {
                "codes_path": str(out_codes_path),
                "audio_sha256": sha256_file(audio_path),
                "shape": list(codes_cpu.shape),
                "frames": int(codes_cpu.shape[1]),
                "sample_rate": target_sr,
                "duration_s": round(duration_s, 4),
            }
        except AdapterError:
            raise
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            raise AdapterError("internal", f"DRAMA 3 Q4 reference encoding failed: {exc}", detail=str(exc)) from exc
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._active_stage = "idle"
            self._busy_lock.release()

    def _load_or_encode_reference(self, req: GenerateRequest) -> tuple[torch.Tensor | None, str | None]:
        ref = req.reference
        if ref is None:
            return None, None
        assert self._codec_path is not None
        if not ref.text.strip():
            raise AdapterError("validation_error", "reference.text is required when passing reference audio")
        if ref.codes_path is not None and ref.codes_path.exists():
            codes_t = torch.load(ref.codes_path, map_location="cpu", weights_only=True)
            if not isinstance(codes_t, torch.Tensor) or codes_t.ndim != 2:
                raise AdapterError("validation_error", f"Invalid cached codes tensor shape in {ref.codes_path}")
            return cap_reference_for_vram(codes_t.to(torch.long), ref.text, log_tag="drama3-q4")
        if ref.audio_path is None or not ref.audio_path.exists():
            raise AdapterError("validation_error", f"Reference audio path missing or unreadable: {ref.audio_path}")

        mono, sr, _ = read_and_validate_reference_audio(ref.audio_path)
        codes_cpu, _ = encode_mono_to_dac_codes(self._codec_path, mono, sr, log_tag="drama3-q4")
        return cap_reference_for_vram(codes_cpu, ref.text, log_tag="drama3-q4")

    def generate(
        self,
        req: GenerateRequest,
        on_progress: ProgressCallback | None = None,
    ) -> GenerateResult:
        if not self._initialized or self._model_dir is None or self._codec_path is None:
            raise AdapterError("not_ready", "DRAMA 3 Q4 adapter not initialized")
        if not torch.cuda.is_available():
            raise AdapterError(
                "not_ready",
                "Drama 3 Q4 requires a CUDA-capable NVIDIA GPU (enable Auto-Fallback or select 'fallback-tts' on CPU-only systems).",
            )

        validate_drama3_generate_params(
            req.text,
            req.max_new_frames,
            req.temperature,
            req.top_p,
            req.top_k,
        )

        if not self._busy_lock.acquire(blocking=False):
            raise AdapterError("busy", "GPU worker already executing another synthesis job", retryable=True)

        cancel_ev = threading.Event()
        with self._cancel_lock:
            self._active_job_id = req.job_id
            self._cancel_event = cancel_ev
            self._active_stage = "initializing"

        engine: Drama3Q4RuntimeEngine | None = None
        try:
            ref_codes, ref_text = self._load_or_encode_reference(req)
            if cancel_ev.is_set():
                raise JobCancelledError("Cancelled before engine initialization")

            self._active_stage = "running"
            active_rt = select_q4_runtime_config() if getattr(self, "_auto_scale", True) else self._runtime_config
            tiers: list[str] = [active_rt]
            for fb_tier in ("e6_safe_800", "q4_base_310"):
                if fb_tier not in tiers and tiers[0] not in ("e6_safe_800", "q4_base_310"):
                    tiers.append(fb_tier)
                elif tiers[0] == "e6_safe_800" and "q4_base_310" not in tiers and getattr(self, "_auto_scale", False):
                    pass

            last_no_mem: AdapterError | None = None
            stats: dict[str, Any] | None = None
            for idx, rt_name in enumerate(tiers):
                try:
                    self._runtime_config = rt_name
                    engine = Drama3Q4RuntimeEngine(
                        model_dir=self._model_dir,
                        codec_path=self._codec_path,
                        io_workers=int(self._config.get("io_workers", 4)),
                        pinned_pool_size=int(self._config.get("pinned_pool_size", 24)),
                        runtime_config=rt_name,
                    )
                    stats = engine.generate_controlled(
                        text=req.text,
                        out_wav=req.out_wav,
                        max_new_frames=req.max_new_frames,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        seed=req.seed,
                        max_prompt_rows=req.max_prompt_rows,
                        ref_audio_codes=ref_codes,
                        ref_text=ref_text,
                        cancel_event=cancel_ev,
                        on_progress=on_progress,
                    )
                    break
                except AdapterError as exc:
                    if exc.code == "no_memory" and idx + 1 < len(tiers):
                        last_no_mem = exc
                        if engine is not None:
                            try:
                                engine.close()
                            finally:
                                engine = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    raise
            if stats is None:
                assert last_no_mem is not None
                raise last_no_mem
            self._jobs_completed += 1
            return GenerateResult(
                wav_path=req.out_wav,
                wav_sha256=sha256_file(req.out_wav),
                sample_rate=int(stats["sample_rate"]),
                duration_s=float(stats["duration_s"]),
                generated_frames=int(stats["generated_frames"]),
                prompt_rows=int(stats["prompt_rows"]),
                natural_eos=bool(stats["natural_eos"]),
                prefill_s=float(stats["prefill_s"]),
                ar_s=float(stats["ar_s"]),
                dac_s=float(stats["dac_s"]),
                total_e2e_s=float(stats["total_e2e_s"]),
                peak_ar_alloc_mib=float(stats["peak_ar_alloc_mib"]),
                peak_ar_reserved_mib=float(stats["peak_ar_reserved_mib"]),
            )
        except JobCancelledError as exc:
            self._jobs_cancelled += 1
            traceback.clear_frames(exc.__traceback__)
            raise
        except AdapterError as exc:
            self._jobs_failed += 1
            traceback.clear_frames(exc.__traceback__)
            raise
        except torch.cuda.OutOfMemoryError as exc:
            self._jobs_failed += 1
            traceback.print_exc(file=sys.stderr)
            traceback.clear_frames(exc.__traceback__)
            raise AdapterError("no_memory", "CUDA out of memory during DRAMA 3 Q4 inference", detail=str(exc), retryable=True) from None
        except RuntimeError as exc:
            self._jobs_failed += 1
            msg = str(exc)
            traceback.print_exc(file=sys.stderr)
            traceback.clear_frames(exc.__traceback__)
            if "out of memory" in msg.lower():
                raise AdapterError("no_memory", "CUDA out of memory during DRAMA 3 Q4 inference", detail=msg, retryable=True) from None
            raise AdapterError("internal", f"Drama3 Q4 runtime failure: {msg}", detail=msg) from None
        except Exception as exc:
            self._jobs_failed += 1
            traceback.print_exc(file=sys.stderr)
            raise AdapterError("internal", f"DRAMA 3 Q4 synthesis error: {exc}", detail=str(exc)) from exc
        finally:
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass
                del engine
            with self._cancel_lock:
                self._active_job_id = None
                self._cancel_event = None
                self._active_stage = "idle"
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._busy_lock.release()

    def generate_stream(self, req: GenerateRequest) -> Iterator[bytes]:
        raise AdapterError(
            "not_implemented",
            "Chunked DAC waveform streaming is not supported on 4 GiB VRAM; use /v1/audio/speech with progress polling.",
        )
