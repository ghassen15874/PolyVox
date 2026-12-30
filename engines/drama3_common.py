"""Shared reference-audio, DAC encoding, and prompt helpers for Drama 3 engines."""

from __future__ import annotations

import functools
import gc
import hashlib
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.adapter import AdapterError  # noqa: E402
from src.dac_codec import _load_sglang_dac_modules, load_drama3_codec  # noqa: E402

MAX_SAFE_REF_FRAMES: int = 323  # ~15.0s at 44.1 kHz; keeps full-prompt prefill safely under 4 GiB VRAM


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_drama3_codec_path(model_dir: Path) -> Path:
    """Resolve `codec.pth` from `model_dir` or fallback canonical FP8 directory without duplicating 1.8 GiB."""
    candidates = (
        model_dir / "codec.pth",
        REPO_ROOT / "models" / "drama3-fp8" / "codec.pth",
        REPO_ROOT / "models" / "drama-3" / "codec.pth",
    )
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return candidates[0]


def validate_drama3_generate_params(
    text: str,
    max_new_frames: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> None:
    if not text.strip():
        raise AdapterError("validation_error", "Input text must be non-empty")
    if not (1 <= max_new_frames <= 2000):
        raise AdapterError("validation_error", "max_new_frames must be between 1 and 2000")
    if temperature < 0.0 or temperature > 2.0:
        raise AdapterError("validation_error", "temperature must be between 0.0 and 2.0")
    if top_p <= 0.0 or top_p > 1.0:
        raise AdapterError("validation_error", "top_p must be in (0.0, 1.0]")
    if top_k < 0:
        raise AdapterError("validation_error", "top_k must be >= 0")


def inspect_drama3_prompt(model_dir: Path, text: str) -> dict[str, Any]:
    """CPU-only inspection of exact Drama 3 Unicode tokenization and prompt row preservation."""
    if not text.strip():
        raise AdapterError("validation_error", "Input text must be non-empty")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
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


def read_and_validate_reference_audio(audio_path: Path) -> tuple[np.ndarray, int, float]:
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


def encode_mono_to_dac_codes(codec_path: Path, mono: np.ndarray, sr: int, log_tag: str = "drama3") -> tuple[torch.Tensor, int]:
    from scipy.signal import resample_poly

    mono_f32 = np.ascontiguousarray(mono, dtype="float32")
    target_sr = 44100
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        mono_f32 = np.ascontiguousarray(resample_poly(mono_f32, target_sr // g, sr // g), dtype="float32")

    duration_s = float(len(mono_f32)) / float(target_sr)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        try:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_mib = free_bytes / (1024.0 ** 2)
            est_needed_mib = 1750.0 + duration_s * 75.0
            if free_mib < est_needed_mib:
                sys.stderr.write(
                    f"[{log_tag}] Reference {duration_s:.1f}s estimated {est_needed_mib:.0f} MiB "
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
            codec, _, _ = load_drama3_codec(codec_path, device=attempt_device)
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
                    f"[{log_tag}] CUDA OOM during DAC encode ({duration_s:.1f}s); retrying cleanly on CPU.\n"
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


def cap_reference_for_vram(codes: torch.Tensor, ref_text: str, log_tag: str = "drama3") -> tuple[torch.Tensor, str]:
    orig_frames = int(codes.shape[1])
    if orig_frames <= MAX_SAFE_REF_FRAMES:
        return codes, ref_text

    ratio = float(MAX_SAFE_REF_FRAMES) / float(orig_frames)
    capped_codes = codes[:, :MAX_SAFE_REF_FRAMES]
    stripped = ref_text.strip()
    prefix = ""
    body = stripped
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
        f"[{log_tag}] Reference audio {orig_frames} frames ({orig_frames * 2048 / 44100:.1f}s) "
        f"trimmed to {MAX_SAFE_REF_FRAMES} frames ({MAX_SAFE_REF_FRAMES * 2048 / 44100:.1f}s) "
        f"to fit within 4 GiB VRAM prefill budget.\n"
    )
    sys.stderr.flush()
    return capped_codes, capped_text


EXPECTED_QUANTIZER_UNEXPECTED = {
    "quantizer.pre_module.causal_mask",
    "quantizer.pre_module.freqs_cis",
    "quantizer.post_module.causal_mask",
    "quantizer.post_module.freqs_cis",
}


def apply_accepted_cpu_runtime() -> None:
    """Apply portable CPU thread count and core affinity bounded by the host's online CPUs."""
    cpu_n = os.cpu_count() or 1
    torch.set_num_interop_threads(1)
    torch.set_num_threads(min(4, cpu_n))
    try:
        allowed = sorted(os.sched_getaffinity(0))
        if allowed:
            os.sched_setaffinity(0, set(allowed[: min(4, len(allowed))]))
    except (AttributeError, OSError):
        pass


def load_drama3_codec_exp9(
    codec_path: str | Path,
    device: str | torch.device = "cpu",
    return_timings: bool = False,
):
    """Meta-device DAC codec construction with encoder pruning and weight_norm folding."""
    t_start = time.perf_counter()
    dac_mod, rvq_mod = _load_sglang_dac_modules()
    DAC = dac_mod.DAC
    ModelArgs = dac_mod.ModelArgs
    WindowLimitedTransformer = dac_mod.WindowLimitedTransformer
    precompute_freqs_cis = dac_mod.precompute_freqs_cis
    DownsampleResidualVectorQuantize = rvq_mod.DownsampleResidualVectorQuantize
    t_import = time.perf_counter()

    with torch.device("meta"):
        transformer_cfg = ModelArgs(
            block_size=2048,
            n_layer=8,
            n_head=16,
            dim=1024,
            intermediate_size=3072,
            n_local_heads=-1,
            head_dim=64,
            rope_base=10000,
            norm_eps=1e-5,
            dropout_rate=0.1,
            attn_dropout_rate=0.1,
            channels_first=True,
        )
        pre_module = WindowLimitedTransformer(
            config=transformer_cfg,
            input_dim=1024,
            window_size=128,
            causal=True,
        )
        post_module = WindowLimitedTransformer(
            config=transformer_cfg,
            input_dim=1024,
            window_size=128,
            causal=True,
        )
        quantizer = DownsampleResidualVectorQuantize(
            input_dim=1024,
            n_codebooks=9,
            codebook_size=1024,
            codebook_dim=8,
            quantizer_dropout=0.5,
            downsample_factor=(2, 2),
            pre_module=pre_module,
            post_module=post_module,
            semantic_codebook_size=4096,
        )
        general_cfg = functools.partial(
            ModelArgs,
            block_size=8192,
            n_local_heads=-1,
            head_dim=64,
            rope_base=10000,
            norm_eps=1e-5,
            dropout_rate=0.1,
            attn_dropout_rate=0.1,
            channels_first=True,
        )
        codec = DAC(
            sample_rate=44100,
            encoder_dim=64,
            encoder_rates=[2, 4, 8, 8],
            decoder_dim=1536,
            decoder_rates=[8, 8, 4, 2],
            encoder_transformer_layers=[0, 0, 0, 4],
            decoder_transformer_layers=[4, 0, 0, 0],
            quantizer=quantizer,
            transformer_general_config=general_cfg,
        )
    codec.encoder = nn.Identity()
    t_construct = time.perf_counter()

    state_dict = torch.load(str(codec_path), map_location="cpu", mmap=True, weights_only=True)
    t_mmap = time.perf_counter()

    filtered_sd = {k: v for k, v in state_dict.items() if not k.startswith("encoder.")}
    del state_dict

    missing, unexpected = codec.load_state_dict(filtered_sd, strict=False, assign=True)
    del filtered_sd
    if missing:
        raise RuntimeError(f"Unexpected missing keys in quantizer+decoder: {missing}")
    if set(unexpected) != EXPECTED_QUANTIZER_UNEXPECTED:
        raise RuntimeError(f"Unexpected non-standard keys in filtered state_dict: {unexpected}")
    t_assign = time.perf_counter()

    shared_freqs = precompute_freqs_cis(327680, transformer_cfg.head_dim, transformer_cfg.rope_base)
    for tr_mod in (codec.quantizer.pre_module, codec.quantizer.post_module):
        tr_mod.register_buffer("freqs_cis", shared_freqs.clone(), persistent=False)
    del shared_freqs
    t_freqs = time.perf_counter()

    leftover_meta = [
        n for n, t in [*codec.named_parameters(), *codec.named_buffers()] if t.device.type == "meta"
    ]
    if leftover_meta:
        raise RuntimeError(f"Leftover meta tensors after Exp9 load: {leftover_meta}")

    codec.eval()
    codec.fold_weight_norm()
    t_fold = time.perf_counter()

    target_dev = torch.device(device)
    h2d_bytes = sum(
        t.numel() * t.element_size() for t in [*codec.parameters(), *codec.buffers()]
    )
    codec = codec.to(target_dev)
    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    t_to_dev = time.perf_counter()

    if return_timings:
        timings = {
            "import_modules_s": t_import - t_start,
            "construct_meta_s": t_construct - t_import,
            "torch_load_mmap_s": t_mmap - t_construct,
            "filter_and_assign_s": t_assign - t_mmap,
            "materialize_freqs_s": t_freqs - t_assign,
            "eval_fold_weight_norm_s": t_fold - t_freqs,
            "to_cuda_s": t_to_dev - t_fold,
            "total_codec_load_s": t_to_dev - t_start,
            "h2d_model_mib": h2d_bytes / (1024 ** 2),
        }
        return codec, missing, unexpected, timings
    return codec, missing, unexpected
