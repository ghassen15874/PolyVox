"""Production-preserving Drama3 adapter wrapping PromotedDrama3Engine."""

from __future__ import annotations

import gc
import hashlib
import math
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.drama3_compat import install_legacy_fp8_module_aliases  # noqa: E402

install_legacy_fp8_module_aliases()

from src.dac_codec import load_drama3_codec  # noqa: E402
from src.drama3_optimized_engine import (  # noqa: E402
    COMB17_LAYER_QUOTAS,
    PromotedDrama3Engine,
    apply_accepted_cpu_runtime,
    load_drama3_codec_exp9,
)

DEFAULT_CACHE_CAP: int = sum(COMB17_LAYER_QUOTAS)
MAX_SAFE_REF_FRAMES: int = 323  # ~15.0s at 44.1 kHz; keeps full-prompt prefill safely under 4 GiB VRAM
from src.inference import Drama3Engine, Drama3State, RAS_WINDOW_FRAMES  # noqa: E402

from engines.adapter import (  # noqa: E402
    AdapterCapabilities,
    AdapterError,
    GenerateRequest,
    GenerateResult,
    JobCancelledError,
    MemorySpec,
    ProgressCallback,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _Drama3SessionEngine(PromotedDrama3Engine):
    """Per-request subclass adding cooperative cancellation, progress events, and reference prompts.

    Inherits all cache, I/O coalescing, pinned-staging, numeric sampling, and lifecycle cleanup
    behavior from ``PromotedDrama3Engine`` without modifying any protected production file.
    """

    def __init__(self, model_dir: Path, **kwargs: Any) -> None:
        self._cancel_event: threading.Event | None = None
        super().__init__(model_dir=model_dir, **kwargs)

    def _check_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise JobCancelledError("Cancelled cleanly at cooperative layer/frame boundary")

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        self._check_cancelled()
        out = super()._run_backbone_layer(lid, x, positions, state)
        self._check_cancelled()
        return out

    @torch.no_grad()
    def generate_controlled(
        self,
        text: str,
        out_wav: Path,
        *,
        max_new_frames: int = 200,
        temperature: float = 0.85,
        top_k: int = 0,
        top_p: float = 0.9,
        seed: int | None = 42,
        max_prompt_rows: int = 2048,
        ref_audio_codes: torch.Tensor | None = None,
        ref_text: str | None = None,
        cancel_event: threading.Event | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> GenerateResult:
        self._cancel_event = cancel_event
        t0 = time.perf_counter()

        state: Drama3State | None = None
        prompt_rows: torch.Tensor | None = None
        pos_all: torch.Tensor | None = None
        h_all: torch.Tensor | None = None
        h_t: torch.Tensor | None = None
        cur_frame: torch.Tensor | None = None
        ras_window: torch.Tensor | None = None
        codes: torch.Tensor | None = None
        codec: Any = None

        try:
            self._check_cancelled()

            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

            if ref_audio_codes is not None and ref_text is not None:
                prompt_rows_cpu = Drama3Engine.build_prompt_rows(
                    self,
                    text,
                    ref_audio_codes=ref_audio_codes,
                    ref_text=ref_text,
                )
            else:
                prompt_rows_cpu = self.build_prompt_rows(text)
            n_prompt = int(prompt_rows_cpu.shape[0])
            if n_prompt <= 0 or n_prompt > max_prompt_rows:
                raise AdapterError(
                    "validation_error",
                    f"Prompt length {n_prompt} rows exceeds allowed range [1, {max_prompt_rows}]",
                )

            if on_progress is not None:
                on_progress({
                    "stage": "prefill",
                    "prompt_rows": n_prompt,
                    "frame": 0,
                    "max_frames": max_new_frames,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                })

            prompt_rows = prompt_rows_cpu.to(self.device)
            del prompt_rows_cpu

            state = Drama3State(self.config, self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

            t_pf0 = time.perf_counter()
            pos_all = torch.arange(n_prompt, dtype=torch.int64, device=self.device)
            h_all = self.forward_backbone(prompt_rows, pos_all, state)
            self._check_cancelled()
            self.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
            torch.cuda.synchronize(self.device)
            prefill_s = time.perf_counter() - t_pf0
            self._check_cancelled()

            ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=self.device)
            cur_frame = self.decode_frame(
                h_all[-1:],
                pos_all[-1:],
                prompt_rows[-1:],
                ras_window,
                state,
                temperature,
                top_k,
                top_p,
                pos_int=n_prompt - 1,
            )
            torch.cuda.synchronize(self.device)
            h_all = None

            self.reset_stats()
            self.vram_cache.reset_stats()
            self.reset_promoted_stats(clear_prefill=False)

            t_ar0 = time.perf_counter()
            generated: list[torch.Tensor] = []
            pos = n_prompt
            for fidx in range(max_new_frames):
                self._check_cancelled()
                tok_id = int(cur_frame[0, 0].item())
                if tok_id == self.eos_token_id:
                    break
                self.vram_cache.maybe_decay_frame(fidx)
                generated.append(cur_frame[0].cpu())
                if on_progress is not None:
                    on_progress({
                        "stage": "ar_decode",
                        "frame": fidx + 1,
                        "max_frames": max_new_frames,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                    })
                ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
                p_t = torch.tensor([pos], dtype=torch.int64, device=self.device)
                h_t = self.forward_backbone(cur_frame, p_t, state, pos_int=pos)
                self._check_cancelled()
                cur_frame = self.decode_frame(
                    h_t,
                    p_t,
                    cur_frame,
                    ras_window,
                    state,
                    temperature,
                    top_k,
                    top_p,
                    pos_int=pos,
                )
                h_t = None
                torch.cuda.synchronize(self.device)
                self.check_vram_guard(f"promoted_f{fidx}")
                pos += 1
            ar_s = time.perf_counter() - t_ar0
            natural_eos = int(cur_frame[0, 0].item()) == self.eos_token_id

            if not generated:
                raise AdapterError(
                    "internal",
                    "Model emitted EOS before generating any audio frames",
                )

            peak_ar_alloc_mib = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
            peak_ar_reserved_mib = torch.cuda.max_memory_reserved(self.device) / (1024.0 ** 2)

            # Release backbone VRAM strictly before loading DAC codec (matching PromotedDrama3Engine).
            state = None
            prompt_rows = None
            pos_all = None
            ras_window = None
            cur_frame = None
            for attr in ("lm_head_cand", "codebook_embeddings_gpu", "codebook_embeddings_cpu"):
                if hasattr(self, attr):
                    delattr(self, attr)
            self.close()
            gc.collect()
            torch.cuda.empty_cache()

            self._check_cancelled()
            if on_progress is not None:
                on_progress({
                    "stage": "dac_decode",
                    "frame": len(generated),
                    "max_frames": max_new_frames,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                })

            t_dac0 = time.perf_counter()
            frames_t = torch.stack(generated, dim=0)
            codes = frames_t[:, 1:].T.unsqueeze(0).to(self.device)
            codec, _, _, _ = load_drama3_codec_exp9(
                self.model_dir / "codec.pth",
                device=str(self.device),
                return_timings=True,
            )
            with torch.no_grad():
                audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
            sr = int(codec.sample_rate)
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav), audio, sr)
            dac_s = time.perf_counter() - t_dac0
            total_e2e_s = time.perf_counter() - t0

            wav_sha = _sha256_file(out_wav)
            duration_s = float(len(audio)) / float(sr) if sr > 0 else 0.0
            return GenerateResult(
                wav_path=out_wav,
                wav_sha256=wav_sha,
                sample_rate=sr,
                duration_s=duration_s,
                generated_frames=int(frames_t.shape[0]),
                prompt_rows=n_prompt,
                natural_eos=natural_eos,
                prefill_s=prefill_s,
                ar_s=ar_s,
                dac_s=dac_s,
                total_e2e_s=total_e2e_s,
                peak_ar_alloc_mib=peak_ar_alloc_mib,
                peak_ar_reserved_mib=peak_ar_reserved_mib,
            )
        except JobCancelledError as exc:
            traceback.clear_frames(exc.__traceback__)
            raise
        except AdapterError as exc:
            traceback.clear_frames(exc.__traceback__)
            raise
        except torch.cuda.OutOfMemoryError as exc:
            traceback.print_exc(file=sys.stderr)
            traceback.clear_frames(exc.__traceback__)
            raise AdapterError("no_memory", "CUDA out of memory during inference", detail=str(exc), retryable=True) from None
        except RuntimeError as exc:
            msg = str(exc)
            traceback.print_exc(file=sys.stderr)
            traceback.clear_frames(exc.__traceback__)
            if "out of memory" in msg.lower():
                raise AdapterError("no_memory", "CUDA out of memory during inference", detail=msg, retryable=True) from None
            raise AdapterError("internal", f"Drama3 runtime failure: {msg}", detail=msg) from None
        finally:
            state = prompt_rows = pos_all = h_all = h_t = cur_frame = ras_window = codes = codec = None
            for attr in ("lm_head_cand", "codebook_embeddings_gpu", "codebook_embeddings_cpu"):
                if hasattr(self, attr):
                    try:
                        delattr(self, attr)
                    except Exception:
                        pass
            try:
                self.close()
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class Drama3ProductionAdapter:
    """Adapter managing the lifecycle of PromotedDrama3Engine inside the persistent worker."""

    def __init__(self) -> None:
        self._model_dir: Path | None = None
        self._config: dict[str, Any] = {}
        self._initialized = False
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
        for required in ("config.json", "codec.pth", "tokenizer.json"):
            if not (resolved / required).exists():
                raise AdapterError(
                    "not_ready",
                    f"Missing required model file: {resolved / required}",
                )
        apply_accepted_cpu_runtime()
        self._model_dir = resolved
        self._config = dict(config or {})
        self._initialized = True

    def load(self) -> None:
        if not self._initialized:
            raise AdapterError("not_ready", "Adapter not initialized")
        # PromotedDrama3Engine is instantiated cleanly per request inside generate()
        # because its upstream design releases vram_cache and pinned buffers before DAC runs.

    def unload(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def health(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        total_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 2) if cuda_ok else 0.0
        alloc_mib = round(torch.cuda.memory_allocated(0) / (1024.0 ** 2), 2) if cuda_ok else 0.0
        reserved_mib = round(torch.cuda.memory_reserved(0) / (1024.0 ** 2), 2) if cuda_ok else 0.0
        return {
            "initialized": self._initialized,
            "model_id": "drama-3",
            "model_dir": str(self._model_dir) if self._model_dir else None,
            "stage": self._active_stage,
            "active_job_id": self._active_job_id,
            "cuda_available": cuda_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
            "cuda_total_mib": total_mib,
            "cuda_allocated_mib": alloc_mib,
            "cuda_reserved_mib": reserved_mib,
            "cache_cap": DEFAULT_CACHE_CAP,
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
                "multilingual": "Drama 3 tokenizer and backbone accept arbitrary UTF-8 Unicode (reported up to 83 languages); language defaults to automatic detection with no engine-level language override parameter.",
                "single_reference_prompt": "Supported via Drama3Engine.build_prompt_rows([Reference 1]); cloning/reproduction requires documented consent in API",
                "speaker_tags": "Prompt pass-through for <|speaker:0..15|> prefixes; perceptual speaker consistency is model-dependent and not evaluated here",
                "emotion_tags": "Prompt pass-through for inline [bracket] cues in any language; emotional accuracy is not claimed or evaluated in this milestone",
                "dac_streaming": "Not supported on 4 GiB VRAM (backbone ~3.53 GiB and DAC ~1.43 GiB cannot coexist); frame progress events are emitted",
            },
        )

    def get_memory_requirements(self) -> MemorySpec:
        return MemorySpec(
            min_vram_mib=3550.0,
            peak_vram_mib=3788.8,
            recommended_ram_mib=12000.0,
            disk_gib=38.65,
        )

    def cancel(self, job_id: str) -> bool:
        with self._cancel_lock:
            if self._active_job_id == job_id and self._cancel_event is not None:
                self._cancel_event.set()
                return True
            return False

    def inspect_prompt(self, text: str) -> dict[str, Any]:
        """CPU-only inspection of exact Drama 3 Unicode tokenization and prompt row preservation."""
        if not self._initialized or self._model_dir is None:
            raise AdapterError("not_ready", "Adapter not initialized")
        if not torch.cuda.is_available():
            raise AdapterError(
                "not_ready",
                "Drama 3 FP8 requires a CUDA-capable NVIDIA GPU (enable Auto-Fallback or select 'fallback-tts' on CPU-only systems).",
            )
        if not text.strip():
            raise AdapterError("validation_error", "Input text must be non-empty")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self._model_dir / "tokenizer.json"))
        # Mirror Drama3Engine.build_prompt_rows structure identically without allocating GPU buffers.
        effective = text if text.lstrip().startswith("<|speaker:") else f"<|speaker:0|> {text}"
        enc_input = tok.encode(effective)
        roundtrip = tok.decode(enc_input.ids, skip_special_tokens=False)
        return {
            "original_text": text,
            "prompt_user_text": effective,
            "token_count": len(enc_input.ids),
            "decoded_roundtrip": roundtrip,
            "exact_unicode_preserved": (text.strip() in roundtrip) or (roundtrip.strip() == effective.strip()),
        }

    def _read_and_validate_reference_audio(self, audio_path: Path) -> tuple[np.ndarray, int, float]:
        if not audio_path.exists():
            raise AdapterError("validation_error", f"Reference audio not found: {audio_path}")
        try:
            audio_np, sr = sf.read(str(audio_path), always_2d=True)
        except Exception as exc:
            raise AdapterError(
                "validation_error",
                f"Malformed or unreadable reference audio file: {exc}",
                detail=str(exc),
            ) from exc

        if sr <= 0:
            raise AdapterError("validation_error", f"Invalid audio sample rate: {sr}")
        if audio_np.ndim != 2 or audio_np.shape[1] < 1 or audio_np.shape[1] > 8:
            raise AdapterError("validation_error", "Reference audio must have between 1 and 8 channels")
        mono = audio_np.mean(axis=1).astype("float32")
        if mono.size == 0:
            raise AdapterError("validation_error", "Reference audio file contains zero samples")
        if not bool(np.isfinite(mono).all()):
            raise AdapterError("validation_error", "Reference audio contains non-finite NaN/Inf samples")
        duration_s = float(mono.size) / float(sr)
        if duration_s < 0.2 or duration_s > 60.0:
            raise AdapterError(
                "validation_error",
                f"Reference audio duration {duration_s:.2f}s outside supported [0.2s, 60.0s] range",
            )
        return mono, int(sr), duration_s

    def _encode_mono_to_codes(self, mono: np.ndarray, sr: int) -> tuple[torch.Tensor, int]:
        assert self._model_dir is not None
        from scipy.signal import resample_poly

        mono_f32 = np.ascontiguousarray(mono, dtype="float32")
        target_sr = 44100
        if sr != target_sr:
            g = math.gcd(sr, target_sr)
            mono_f32 = np.ascontiguousarray(
                resample_poly(mono_f32, target_sr // g, sr // g), dtype="float32"
            )

        duration_s = float(len(mono_f32)) / float(target_sr)
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_mib = free_bytes / (1024.0 ** 2)
                est_needed_mib = 1750.0 + duration_s * 75.0
                if free_mib < est_needed_mib:
                    sys.stderr.write(
                        f"[drama3-adapter] Reference {duration_s:.1f}s estimated {est_needed_mib:.0f} MiB "
                        f"> free VRAM {free_mib:.0f} MiB; encoding DAC codes on CPU.\n"
                    )
                    sys.stderr.flush()
                    use_cuda = False
            except Exception:
                pass

        for attempt_device in (["cuda", "cpu"] if use_cuda else ["cpu"]):
            codec: Any = None
            wav_t: torch.Tensor | None = None
            codes: torch.Tensor | None = None
            try:
                codec, _, _ = load_drama3_codec(self._model_dir / "codec.pth", device=attempt_device)
                codec_sr = int(codec.sample_rate)
                if codec_sr != target_sr:
                    g = math.gcd(target_sr, codec_sr)
                    mono_f32 = np.ascontiguousarray(
                        resample_poly(mono_f32, codec_sr // g, target_sr // g), dtype="float32"
                    )
                    target_sr = codec_sr
                wav_t = torch.from_numpy(mono_f32).unsqueeze(0).to(attempt_device)
                with torch.no_grad():
                    codes, _ = codec.encode(wav_t)
                return codes[0].cpu().to(torch.long), target_sr
            except Exception as exc:
                is_oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
                if attempt_device == "cuda" and is_oom:
                    sys.stderr.write(
                        f"[drama3-adapter] CUDA OOM during DAC encode ({duration_s:.1f}s); retrying cleanly on CPU.\n"
                    )
                    sys.stderr.flush()
                    continue
                raise
            finally:
                del codec, wav_t, codes
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        raise RuntimeError("DAC reference encoding exhausted available devices")

    def encode_reference(self, audio_path: Path, out_codes_path: Path) -> dict[str, Any]:
        if not self._initialized or self._model_dir is None:
            raise AdapterError("not_ready", "Adapter not initialized")
        if not torch.cuda.is_available():
            raise AdapterError(
                "not_ready",
                "Drama 3 FP8 requires a CUDA-capable NVIDIA GPU (enable Auto-Fallback or select 'fallback-tts' on CPU-only systems).",
            )
        if not audio_path.exists():
            raise AdapterError("validation_error", f"Reference audio not found: {audio_path}")
        if not self._busy_lock.acquire(blocking=False):
            raise AdapterError("busy", "GPU worker is busy with another operation", retryable=True)

        try:
            self._active_stage = "encoding_reference"
            mono, sr, raw_duration_s = self._read_and_validate_reference_audio(audio_path)
            codes_cpu, target_sr = self._encode_mono_to_codes(mono, sr)
            out_codes_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(codes_cpu, out_codes_path)
            duration_s = float(codes_cpu.shape[1] * 2048) / float(target_sr) if target_sr > 0 else raw_duration_s
            return {
                "codes_path": str(out_codes_path),
                "audio_sha256": _sha256_file(audio_path),
                "shape": list(codes_cpu.shape),
                "frames": int(codes_cpu.shape[1]),
                "sample_rate": target_sr,
                "duration_s": round(duration_s, 4),
            }
        except AdapterError:
            raise
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            raise AdapterError("internal", f"Reference audio encoding failed: {exc}", detail=str(exc)) from exc
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._active_stage = "idle"
            self._busy_lock.release()

    def _cap_reference_for_vram(self, codes: torch.Tensor, ref_text: str) -> tuple[torch.Tensor, str]:
        orig_frames = int(codes.shape[1])
        if orig_frames <= MAX_SAFE_REF_FRAMES:
            return codes, ref_text

        ratio = float(MAX_SAFE_REF_FRAMES) / float(orig_frames)
        capped_codes = codes[:, :MAX_SAFE_REF_FRAMES]
        stripped = ref_text.strip()
        prefix = ""
        body = stripped
        import re

        m = re.match(r"^(<\|speaker:\d+\|>\s*)", stripped)
        if m:
            prefix = m.group(1)
            body = stripped[len(prefix):]
        words = body.split()
        if len(words) > 4:
            keep_words = max(1, int(round(len(words) * ratio)))
            capped_text = f"{prefix}{' '.join(words[:keep_words])}"
        else:
            keep_chars = max(1, int(round(len(body) * ratio)))
            capped_text = f"{prefix}{body[:keep_chars]}"

        sys.stderr.write(
            f"[drama3-adapter] Reference audio {orig_frames} frames ({orig_frames * 2048 / 44100:.1f}s) "
            f"trimmed to {MAX_SAFE_REF_FRAMES} frames ({MAX_SAFE_REF_FRAMES * 2048 / 44100:.1f}s) "
            f"to fit within 4 GiB VRAM prefill budget.\n"
        )
        sys.stderr.flush()
        return capped_codes, capped_text

    def _load_or_encode_reference(self, req: GenerateRequest) -> tuple[torch.Tensor | None, str | None]:
        ref = req.reference
        if ref is None:
            return None, None
        if not ref.text.strip():
            raise AdapterError("validation_error", "reference.text is required when passing reference audio")
        if ref.codes_path is not None and ref.codes_path.exists():
            codes_t = torch.load(ref.codes_path, map_location="cpu", weights_only=True)
            if not isinstance(codes_t, torch.Tensor) or codes_t.ndim != 2:
                raise AdapterError("validation_error", f"Invalid cached codes tensor shape in {ref.codes_path}")
            return self._cap_reference_for_vram(codes_t.to(torch.long), ref.text)
        if ref.audio_path is None or not ref.audio_path.exists():
            raise AdapterError("validation_error", f"Reference audio path missing or unreadable: {ref.audio_path}")

        mono, sr, _ = self._read_and_validate_reference_audio(ref.audio_path)
        codes_cpu, _ = self._encode_mono_to_codes(mono, sr)
        return self._cap_reference_for_vram(codes_cpu, ref.text)

    def generate(
        self,
        req: GenerateRequest,
        on_progress: ProgressCallback | None = None,
    ) -> GenerateResult:
        if not self._initialized or self._model_dir is None:
            raise AdapterError("not_ready", "Adapter not initialized")
        if not torch.cuda.is_available():
            raise AdapterError(
                "not_ready",
                "Drama 3 FP8 requires a CUDA-capable NVIDIA GPU (enable Auto-Fallback or select 'fallback-tts' on CPU-only systems).",
            )
        if not req.text.strip():
            raise AdapterError("validation_error", "Input text must be non-empty")
        if not (1 <= req.max_new_frames <= 2000):
            raise AdapterError("validation_error", "max_new_frames must be between 1 and 2000")
        if req.temperature < 0.0 or req.temperature > 2.0:
            raise AdapterError("validation_error", "temperature must be between 0.0 and 2.0")
        if req.top_p <= 0.0 or req.top_p > 1.0:
            raise AdapterError("validation_error", "top_p must be in (0.0, 1.0]")
        if req.top_k < 0:
            raise AdapterError("validation_error", "top_k must be >= 0")

        if not self._busy_lock.acquire(blocking=False):
            raise AdapterError("busy", "GPU worker already executing another synthesis job", retryable=True)

        cancel_ev = threading.Event()
        with self._cancel_lock:
            self._active_job_id = req.job_id
            self._cancel_event = cancel_ev
            self._active_stage = "initializing"

        engine: _Drama3SessionEngine | None = None
        try:
            ref_codes, ref_text = self._load_or_encode_reference(req)
            if cancel_ev.is_set():
                raise JobCancelledError("Cancelled before engine initialization")

            self._active_stage = "running"
            free_mib = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
            # Keep validated Comb17 (160) on <= 6 GiB GPUs; scale expert cache on 8-24 GiB+ GPUs.
            if free_mib >= 19500.0:
                target_cap = 6400
            elif free_mib >= 13500.0:
                target_cap = 4200
            elif free_mib >= 9500.0:
                target_cap = 2600
            elif free_mib >= 7000.0:
                target_cap = 1400
            else:
                target_cap = DEFAULT_CACHE_CAP

            engine = _Drama3SessionEngine(
                self._model_dir,
                io_workers=int(self._config.get("io_workers", 4)),
                pinned_pool_size=int(self._config.get("pinned_pool_size", 24)),
                cache_cap=target_cap,
                audit_events=False,
                audit_invariants=bool(self._config.get("audit_invariants", False)),
            )
            res = engine.generate_controlled(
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
            self._jobs_completed += 1
            return res
        except JobCancelledError:
            self._jobs_cancelled += 1
            raise
        except AdapterError:
            self._jobs_failed += 1
            raise
        except Exception as exc:
            self._jobs_failed += 1
            raise AdapterError("internal", f"Synthesis error: {exc}", detail=str(exc)) from exc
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
