"""MOSS-TTS v1.5 Delay 8B Q4_K_M + GPU FP16 Tokenizer v1 adapter for Drama3 Engine Host."""

from __future__ import annotations

import gc
import hashlib
import json
import mmap
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from math import gcd
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
from safetensors import safe_open
from scipy.signal import resample_poly
from transformers import AutoConfig, AutoModel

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
DEFAULT_MOSS_ROOT = REPO_ROOT / "models" / "moss"
DEFAULT_GGUF = DEFAULT_MOSS_ROOT / "weights_v15" / "MOSS_TTS_v15_backbone_q4km.gguf"
DEFAULT_BRIDGE = REPO_ROOT / "engines" / "native" / "libbackbone_bridge.so"
DEFAULT_EXTRACTED = DEFAULT_MOSS_ROOT / "weights_v15" / "extracted"
DEFAULT_TOK_V1 = DEFAULT_MOSS_ROOT / "tokenizer_v1"

LANG_MAP = {
    "en": "English",
    "english": "English",
    "ar": "Arabic",
    "arabic": "Arabic",
    "fr": "French",
    "french": "French",
    "zh": "Chinese",
    "chinese": "Chinese",
    "es": "Spanish",
    "spanish": "Spanish",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "it": "Italian",
    "italian": "Italian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "russian": "Russian",
    "tr": "Turkish",
    "turkish": "Turkish",
}


def _map_language(lang: str | None) -> str | None:
    if not lang:
        return None
    s = lang.strip()
    if not s or s.lower() == "auto":
        return None
    return LANG_MAP.get(s.lower(), s)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _madvise_willneed(path: Path) -> None:
    try:
        sz = path.stat().st_size
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), sz, access=mmap.ACCESS_READ)
            mm.madvise(mmap.MADV_WILLNEED)
            mm.close()
    except Exception:
        pass


def _query_process_vram_mib() -> tuple[bool, str | None, float]:
    pid = os.getpid()
    gpu_name: str | None = None
    cuda_ok = torch.cuda.is_available()
    vram_mib = 0.0
    if not cuda_ok:
        return False, None, 0.0
    try:
        gpu_name = torch.cuda.get_device_name(0)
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


def _ensure_moss_imports(bridge_path: Path) -> None:
    engines_root = str(REPO_ROOT / "engines")
    if engines_root not in sys.path:
        sys.path.insert(0, engines_root)
    import moss_tts_delay.llama_cpp.backbone as backbone_module

    backbone_module._find_bridge_lib = lambda: str(bridge_path)


class _MmapEmbeddingLookup:
    def __init__(self, emb_dir: Path, n_vq: int = 32) -> None:
        self.n_vq = n_vq
        self.text_emb = np.load(emb_dir / "embed_tokens.npy", mmap_mode="r")
        self.audio_embs = [
            np.load(emb_dir / f"emb_ext_{i:02d}.npy", mmap_mode="r") for i in range(n_vq)
        ]

    def lookup_batch(self, ids_2d: np.ndarray) -> np.ndarray:
        out = self.text_emb[ids_2d[:, 0]].astype(np.float32, copy=True)
        for q in range(self.n_vq):
            out += self.audio_embs[q][ids_2d[:, 1 + q]]
        return out

    def lookup_row(self, ids_1d: np.ndarray) -> np.ndarray:
        out = self.text_emb[int(ids_1d[0])].astype(np.float32, copy=True)
        for q in range(self.n_vq):
            out += self.audio_embs[q][int(ids_1d[1 + q])]
        return out


MOSS_PROFILES: dict[str, int] = {
    "direct_36L": 36,
    "combo30": 30,
    "combo26": 26,
    "combo24": 24,
}


def _select_moss_profile() -> tuple[str, int, bool]:
    env_p = os.environ.get("MOSS_PROFILE", "auto").strip().lower()
    if env_p in MOSS_PROFILES:
        return env_p, MOSS_PROFILES[env_p], False
    free_mib = 0.0
    if torch.cuda.is_available():
        try:
            free_mib = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
        except Exception:
            free_mib = 0.0
    if free_mib >= 7500.0:
        return "direct_36L", 36, True
    if free_mib >= 5500.0:
        return "combo30", 30, True
    return "combo24", 24, True


class MossTtsV15Adapter:
    """Adapter for MOSS-TTS v1.5 Delay 8B Q4_K_M + GPU FP16 Tokenizer v1."""

    def __init__(self) -> None:
        self.model_dir = DEFAULT_MOSS_ROOT
        self.gguf_path = DEFAULT_GGUF
        self.bridge_path = DEFAULT_BRIDGE
        self.extracted_dir = DEFAULT_EXTRACTED
        self.tok_v1_dir = DEFAULT_TOK_V1
        self.profile_name, self.n_gpu_layers, self._auto_scale = _select_moss_profile()
        self.n_threads = min(8 if self.n_gpu_layers < 36 else 4, os.cpu_count() or 1)
        try:
            allowed = sorted(os.sched_getaffinity(0))
            self.affinity = set(allowed[: min(self.n_threads, len(allowed))]) if allowed else set(range(self.n_threads))
        except (AttributeError, OSError):
            self.affinity = set(range(self.n_threads))
        self._loaded = False
        self._cancel_lock = threading.Lock()
        self._cancelled_jobs: set[str] = set()
        self._active_job_id: str | None = None

    def initialize(self, model_dir: Path, config: dict[str, Any]) -> None:
        if model_dir and (model_dir / "weights_v15").exists():
            self.model_dir = model_dir
            self.gguf_path = model_dir / "weights_v15" / "MOSS_TTS_v15_backbone_q4km.gguf"
            self.extracted_dir = model_dir / "weights_v15" / "extracted"
            if (model_dir / "tokenizer_v1" / "config.json").exists():
                self.tok_v1_dir = model_dir / "tokenizer_v1"
        if config.get("tok_v1_dir"):
            self.tok_v1_dir = Path(config["tok_v1_dir"])
        req_p = str(config.get("profile") or "").strip().lower()
        if req_p in MOSS_PROFILES:
            self.profile_name = req_p
            self.n_gpu_layers = MOSS_PROFILES[req_p]
            self._auto_scale = False
        elif self._auto_scale:
            self.profile_name, self.n_gpu_layers, _ = _select_moss_profile()

    def load(self) -> None:
        if not torch.cuda.is_available():
            raise AdapterError(
                "not_ready",
                "MOSS-TTS v1.5 GPU engine requires a CUDA-capable NVIDIA GPU (switch to 'fallback-tts' or enable Auto-Fallback on CPU-only PCs).",
            )
        for p, label in [
            (self.gguf_path, "MOSS Q4_K_M GGUF"),
            (self.bridge_path, "libbackbone_bridge.so"),
            (self.extracted_dir / "lm_heads" / "lm_head_text.npy", "lm_head_text.npy"),
            (self.tok_v1_dir / "config.json", "MOSS-Audio-Tokenizer v1"),
        ]:
            if not p.exists():
                raise AdapterError("not_ready", f"Missing MOSS asset ({label}): {p}")
        _ensure_moss_imports(self.bridge_path)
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
            self._cancelled_jobs.add(job_id)
            return self._active_job_id == job_id

    def _is_cancelled(self, job_id: str) -> bool:
        with self._cancel_lock:
            return job_id in self._cancelled_jobs

    def health(self) -> dict[str, Any]:
        cuda_ok, gpu_name, vram_mib = _query_process_vram_mib()
        return {
            "model_id": "moss-tts-v1.5",
            "profile": self.profile_name,
            "n_gpu_layers": self.n_gpu_layers,
            "loaded": self._loaded,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "vram_allocated_mib": vram_mib,
        }

    def get_capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            tts=True,
            voice_cloning=True,
            reference_conditioning=True,
            multi_speaker_tags=False,
            emotion_bracket_tags=False,
            streaming_granularity="none",
            supports_cooperative_cancel=True,
            notes={
                "profile": self.profile_name,
                "n_gpu_layers": self.n_gpu_layers,
                "voice_profile_format": ".moss.npy",
                "sample_rate": 24000,
                "channels": 1,
                "instruction_support": True,
                "license": "Apache-2.0",
            },
        )

    def get_memory_requirements(self) -> MemorySpec:
        peak = 3495.0 if self.profile_name == "combo26" else 3269.0
        return MemorySpec(
            min_vram_mib=peak,
            peak_vram_mib=peak,
            recommended_ram_mib=6000.0,
            disk_gib=29.0,
        )

    def _load_tokenizer_v1(self, mode: str) -> tuple[Any, list[Any], int]:
        """Meta-init + direct-to-CUDA-FP16 load for either 'encode' or 'decode'."""
        cfg = AutoConfig.from_pretrained(str(self.tok_v1_dir), trust_remote_code=True)
        with torch.device("meta"):
            model = AutoModel.from_config(cfg, trust_remote_code=True)
        model.eval()
        if mode == "decode" and hasattr(model, "encoder"):
            del model.encoder
        elif mode == "encode" and hasattr(model, "decoder"):
            del model.decoder

        with open(self.tok_v1_dir / "model.safetensors.index.json", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]

        keep_prefix = ("quantizer.", "decoder.") if mode == "decode" else ("quantizer.", "encoder.")
        shards: dict[str, list[str]] = {}
        for k, fn in weight_map.items():
            if k.startswith(keep_prefix):
                shards.setdefault(fn, []).append(k)

        state: dict[str, torch.Tensor] = {}
        for fn, keys in shards.items():
            with safe_open(str(self.tok_v1_dir / fn), framework="pt", device="cpu") as sf_obj:
                for k in keys:
                    t = sf_obj.get_tensor(k)
                    if k.startswith("decoder.") or k.startswith("encoder."):
                        state[k] = t.to(device="cuda", dtype=torch.float16)
                    else:
                        state[k] = t.to(device="cuda", dtype=torch.float32)

        model.load_state_dict(state, strict=False, assign=True)
        del state

        hooks: list[Any] = []
        if mode == "decode":
            hooks.append(
                model.decoder[0].register_forward_pre_hook(
                    lambda m, inp: (inp[0].to(torch.float16), *inp[1:])
                )
            )
        else:
            hooks.append(
                model.encoder[0].register_forward_pre_hook(
                    lambda m, inp: (inp[0].to(torch.float16), *inp[1:])
                )
            )
            hooks.append(
                model.encoder[-1].register_forward_hook(
                    lambda m, inp, out: tuple(o.float() if torch.is_tensor(o) else o for o in out)
                    if isinstance(out, tuple)
                    else out.float()
                )
            )
        torch.cuda.synchronize()
        sr = int(getattr(cfg, "sampling_rate", 24000))
        return model, hooks, sr

    def encode_reference(self, audio_path: Path, out_codes_path: Path) -> dict[str, Any]:
        if not self._loaded:
            self.load()
        if not audio_path.exists():
            raise AdapterError("not_found", f"Reference audio not found: {audio_path}")

        t0 = time.perf_counter()
        wav, sr = sf.read(str(audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) == 0:
            raise AdapterError("validation_error", "Reference audio contains zero samples")
        # Cap reference duration cleanly at 15s
        max_in = int(15.0 * sr)
        if len(wav) > max_in:
            wav = wav[:max_in]
        if sr != 24000:
            g = gcd(int(sr), 24000)
            wav = resample_poly(wav, 24000 // g, int(sr) // g).astype(np.float32)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tok_model = None
        hooks: list[Any] = []
        try:
            tok_model, hooks, target_sr = self._load_tokenizer_v1("encode")
            wt = torch.from_numpy(wav).unsqueeze(0).unsqueeze(0).to("cuda")
            with torch.no_grad():
                enc = tok_model.encode(wt, return_dict=True)
            torch.cuda.synchronize()
            codes = enc.audio_codes.squeeze(1).T.cpu().numpy().astype(np.int64)
            out_codes_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".moss_ref.", suffix=".npy.tmp", dir=str(out_codes_path.parent)
            )
            os.close(fd)
            try:
                with open(tmp_name, "wb") as f:
                    np.save(f, codes, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_name, out_codes_path)
            finally:
                Path(tmp_name).unlink(missing_ok=True)
            return {
                "codes_path": str(out_codes_path),
                "frames": int(codes.shape[0]),
                "codebooks": int(codes.shape[1]),
                "sample_rate": target_sr,
                "duration_s": round(len(wav) / float(target_sr), 3),
                "encode_s": round(time.perf_counter() - t0, 3),
            }
        finally:
            for h in hooks:
                h.remove()
            if tok_model is not None:
                del tok_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    def generate(
        self, req: GenerateRequest, on_progress: ProgressCallback | None = None
    ) -> GenerateResult:
        if not self._loaded:
            self.load()

        with self._cancel_lock:
            self._active_job_id = req.job_id

        try:
            os.sched_setaffinity(0, self.affinity)
        except Exception:
            pass
        torch.set_num_threads(self.n_threads)

        _ensure_moss_imports(self.bridge_path)
        from moss_tts_delay.llama_cpp.backbone import LlamaCppBackbone
        from moss_tts_delay.llama_cpp.delay_state import (
            INT64_MAX,
            SamplingConfig,
            extract_audio_segments,
            init_delay_state,
            step as delay_step,
        )
        from moss_tts_delay.llama_cpp._constants import (
            AUDIO_ASSISTANT_DELAY_SLOT_TOKEN_ID,
            AUDIO_ASSISTANT_GEN_SLOT_TOKEN_ID,
            N_VQ,
        )
        from moss_tts_delay.llama_cpp.processor import Tokenizer, build_generation_prompt

        language_arg = _map_language(getattr(req, "language", None))
        instruction_arg = getattr(req, "instruction", None)
        if isinstance(instruction_arg, str) and not instruction_arg.strip():
            instruction_arg = None

        t_e2e0 = time.perf_counter()
        backbone = None
        embedder = None
        audio_heads = None
        text_head_mmap = None
        tok_model = None
        tok_hooks: list[Any] = []
        ref_codes: np.ndarray | None = None

        try:
            # 1. Load or encode reference codes if present
            if req.reference is not None:
                if req.reference.codes_path and req.reference.codes_path.exists():
                    ref_codes = np.load(req.reference.codes_path, allow_pickle=False).astype(np.int64)
                elif req.reference.audio_path and req.reference.audio_path.exists():
                    tmp_codes = req.out_wav.with_suffix(".moss.npy")
                    self.encode_reference(req.reference.audio_path, tmp_codes)
                    ref_codes = np.load(tmp_codes, allow_pickle=False).astype(np.int64)

            if self._is_cancelled(req.job_id):
                raise JobCancelledError()

            # Start background MADV_WILLNEED prefetch
            prefetch_threads = []
            for p in [
                self.extracted_dir / "lm_heads" / "lm_head_text.npy",
                self.tok_v1_dir / "model-00001-of-00002.safetensors",
                self.tok_v1_dir / "model-00002-of-00002.safetensors",
            ]:
                if p.exists():
                    th = threading.Thread(target=_madvise_willneed, args=(p,), daemon=True)
                    th.start()
                    prefetch_threads.append(th)

            if req.seed is not None:
                np.random.seed(int(req.seed))

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if self._auto_scale:
                self.profile_name, self.n_gpu_layers, _ = _select_moss_profile()

            if on_progress:
                on_progress({"stage": "loading_backbone", "profile": self.profile_name, "n_gpu_layers": self.n_gpu_layers})

            try:
                backbone = LlamaCppBackbone(
                    str(self.gguf_path),
                    n_ctx=2048,
                    n_batch=64,
                    n_threads=self.n_threads,
                    n_gpu_layers=self.n_gpu_layers,
                    type_k="f16",
                    type_v="f16",
                    flash_attn=True,
                )
            except Exception as exc:
                if self.n_gpu_layers > 24:
                    # Intra-model VRAM step-down to safe 4 GiB offload tier without switching/downloading models
                    self.profile_name = "combo24"
                    self.n_gpu_layers = 24
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    backbone = LlamaCppBackbone(
                        str(self.gguf_path),
                        n_ctx=2048,
                        n_batch=64,
                        n_threads=self.n_threads,
                        n_gpu_layers=24,
                        type_k="f16",
                        type_v="f16",
                        flash_attn=True,
                    )
                else:
                    raise exc

            text_head_mmap = np.load(
                self.extracted_dir / "lm_heads" / "lm_head_text.npy", mmap_mode="r"
            )
            audio_slot_ids = np.array(
                [AUDIO_ASSISTANT_GEN_SLOT_TOKEN_ID, AUDIO_ASSISTANT_DELAY_SLOT_TOKEN_ID],
                dtype=np.int64,
            )
            text_two_rows = np.array(
                text_head_mmap[audio_slot_ids], dtype=np.float32, copy=True
            )
            audio_heads = np.empty((N_VQ, 1025, 4096), dtype=np.float32)
            for i in range(N_VQ):
                audio_heads[i] = np.load(
                    self.extracted_dir / "lm_heads" / f"lm_head_audio_{i:02d}.npy",
                    mmap_mode="r",
                )
            embedder = _MmapEmbeddingLookup(self.extracted_dir / "embeddings")
            tokenizer = Tokenizer(str(self.extracted_dir / "qwen3_backbone"))

            prompt = build_generation_prompt(
                tokenizer,
                text=req.text,
                reference_codes=ref_codes,
                instruction=instruction_arg,
                language=language_arg,
            )
            state = init_delay_state(prompt)
            sampling = SamplingConfig(
                text_temperature=1.5,
                text_top_p=1.0,
                text_top_k=50,
                audio_temperature=1.7,
                audio_top_p=0.8,
                audio_top_k=25,
                audio_repetition_penalty=1.0,
            )

            if self._is_cancelled(req.job_id):
                raise JobCancelledError()

            backbone.clear_kv()
            t_pre0 = time.perf_counter()
            prompt_embeds = embedder.lookup_batch(prompt)
            backbone.decode_batch(prompt_embeds, pos_start=0, output_last=True)
            prefill_s = time.perf_counter() - t_pre0
            del prompt_embeds

            text_logits_sparse = np.full(155648, -np.inf, dtype=np.float32)
            text_logits_full = np.empty(155648, dtype=np.float32)
            audio_logits_buf = np.zeros((N_VQ, 1025), dtype=np.float32)
            rows: list[np.ndarray] = []
            pos = int(prompt.shape[0])
            max_steps = min(max(36, int(req.max_new_frames) + N_VQ + 8), 1600)

            t_ar0 = time.perf_counter()
            for step_idx in range(max_steps):
                if self._is_cancelled(req.job_id):
                    raise JobCancelledError()

                hidden = backbone.get_hidden_state(-1)
                if state.delayed_length <= N_VQ:
                    cur_text_logits = text_logits_sparse
                elif state.is_audio:
                    text_logits_sparse[audio_slot_ids] = text_two_rows @ hidden
                    cur_text_logits = text_logits_sparse
                else:
                    h_t = torch.from_numpy(hidden)
                    for start in range(0, 155648, 16384):
                        end = min(start + 16384, 155648)
                        w_t = torch.from_numpy(np.array(text_head_mmap[start:end], copy=False)).float()
                        text_logits_full[start:end] = torch.mv(w_t, h_t).numpy()
                    cur_text_logits = text_logits_full

                pre_mask = np.arange(N_VQ) < state.audio_length
                post_mask = (
                    np.ones(N_VQ, dtype=bool)
                    if state.delayed_length == INT64_MAX
                    else np.arange(N_VQ) > (state.delayed_length - 1)
                )
                active = np.where(pre_mask & post_mask)[0]
                if len(active) > 0:
                    lo, hi = int(active[0]), int(active[-1]) + 1
                    audio_logits_buf[lo:hi] = (
                        audio_heads[lo:hi].reshape(-1, 4096) @ hidden
                    ).reshape(hi - lo, 1025)

                next_ids = delay_step(state, cur_text_logits, audio_logits_buf, sampling)
                rows.append(next_ids.copy())
                if state.is_stopping:
                    break

                embd = embedder.lookup_row(next_ids)
                backbone.decode_single(embd, pos=pos, output=True)
                pos += 1

                if on_progress and (step_idx % 8 == 0):
                    on_progress(
                        {"stage": "ar_generation", "step": step_idx + 1, "max_steps": max_steps}
                    )

            ar_s = time.perf_counter() - t_ar0
            _, _, peak_ar_vram = _query_process_vram_mib()

            for th in prefetch_threads:
                th.join(timeout=1.0)

            # Release AR GPU memory completely before loading GPU FP16 tokenizer
            del backbone, embedder, audio_heads, text_head_mmap, text_two_rows
            backbone = None
            embedder = None
            audio_heads = None
            text_head_mmap = None
            gc.collect()

            if self._is_cancelled(req.job_id):
                raise JobCancelledError()

            token_matrix = np.stack(rows, axis=0)
            audio_segments = extract_audio_segments(token_matrix[:, 1:])
            if not audio_segments:
                raise AdapterError(
                    "generation_error", "MOSS-TTS generated no complete audio frames"
                )
            audio_codes = np.concatenate(audio_segments, axis=0)

            if on_progress:
                on_progress({"stage": "decoding_audio", "frames": int(audio_codes.shape[0])})

            t_tok0 = time.perf_counter()
            tok_model, tok_hooks, sr = self._load_tokenizer_v1("decode")
            codes_t = torch.from_numpy(audio_codes.T.copy()).unsqueeze(1).long().to("cuda")
            with torch.no_grad():
                dec = tok_model.decode(codes_t, return_dict=True)
                torch.cuda.synchronize()
            wav = dec.audio.squeeze().detach().cpu().float().numpy()
            tok_s = time.perf_counter() - t_tok0

            if wav.ndim != 1 or len(wav) == 0 or not np.all(np.isfinite(wav)):
                raise AdapterError("generation_error", "Decoded MOSS audio waveform is invalid")

            req.out_wav.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_wav = tempfile.mkstemp(
                prefix=".moss_wav.", suffix=".wav.tmp", dir=str(req.out_wav.parent)
            )
            os.close(fd)
            try:
                sf.write(tmp_wav, wav, sr, format="WAV")
                os.replace(tmp_wav, req.out_wav)
            finally:
                Path(tmp_wav).unlink(missing_ok=True)

            total_e2e_s = time.perf_counter() - t_e2e0
            return GenerateResult(
                wav_path=req.out_wav,
                wav_sha256=_sha256_file(req.out_wav),
                sample_rate=sr,
                duration_s=round(len(wav) / float(sr), 4),
                generated_frames=int(audio_codes.shape[0]),
                prompt_rows=int(prompt.shape[0]),
                natural_eos=bool(state.is_stopping),
                prefill_s=round(prefill_s, 4),
                ar_s=round(ar_s, 4),
                dac_s=round(tok_s, 4),
                total_e2e_s=round(total_e2e_s, 4),
                peak_ar_alloc_mib=float(peak_ar_vram),
                peak_ar_reserved_mib=float(peak_ar_vram),
            )
        finally:
            with self._cancel_lock:
                self._active_job_id = None
                self._cancelled_jobs.discard(req.job_id)
            for h in tok_hooks:
                h.remove()
            for obj in (backbone, tok_model, embedder, audio_heads, text_head_mmap):
                if obj is not None:
                    del obj
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    def generate_stream(self, req: GenerateRequest) -> Iterator[bytes]:
        raise AdapterError(
            "unsupported", "Streaming chunks are not supported on MossTtsV15Adapter"
        )
