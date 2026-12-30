import gc
import resource
import time
import numpy as np
import torch
from transformers import AutoModel

DEFAULT_TOK_DIR = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/"
    "tokenizer_recovery/MOSS-Audio-Tokenizer"
)


class GPUTokenizerAdapter:
    """Isolated GPU-resident FP16 (or CPU FP32) adapter for MOSS-Audio-Tokenizer v1."""

    def __init__(self, model_dir: str = DEFAULT_TOK_DIR):
        self.model_dir = model_dir
        self.model = None
        self.device = None
        self.precision = None
        self.sample_rate = 24000
        self._hooks = []

    def load(self, device: str = "cuda", precision: str = "fp16") -> dict:
        if self.model is not None:
            self.unload()

        self.device = device
        self.precision = precision

        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
            torch.cuda.reset_peak_memory_stats()

        t_load0 = time.perf_counter()
        model = AutoModel.from_pretrained(
            self.model_dir, trust_remote_code=True, torch_dtype="auto"
        )
        model.eval()
        # Encoder is not used during decoding; omit to save RAM.
        if hasattr(model, "encoder"):
            del model.encoder
        load_s = time.perf_counter() - t_load0

        t_setup0 = time.perf_counter()
        if device == "cuda":
            if precision == "fp16":
                dtype = torch.float16
            elif precision == "bf16":
                dtype = torch.bfloat16
            elif precision == "fp32":
                dtype = torch.float32
            else:
                raise ValueError(f"Unsupported precision: {precision}")

            model.quantizer.to(device="cuda", dtype=torch.float32)
            model.decoder.to(device="cuda", dtype=dtype)
            if dtype != torch.float32:
                h = model.decoder[0].register_forward_pre_hook(
                    lambda m, inp, _dt=dtype: (inp[0].to(_dt), *inp[1:])
                )
                self._hooks.append(h)
            torch.cuda.synchronize()
        elif device == "cpu":
            if precision != "fp32":
                raise ValueError("CPU reference only supports fp32")
            model.quantizer.to(device="cpu", dtype=torch.float32)
            model.decoder.to(device="cpu", dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported device: {device}")
        setup_s = time.perf_counter() - t_setup0

        self.model = model
        self.sample_rate = int(getattr(model.config, "sampling_rate", 24000))
        return {"load_s": round(load_s, 4), "setup_s": round(setup_s, 4)}

    @staticmethod
    def _validate_and_format_codes(audio_codes) -> torch.Tensor:
        if isinstance(audio_codes, np.ndarray):
            arr = audio_codes
        elif torch.is_tensor(audio_codes):
            arr = audio_codes.detach().cpu().numpy()
        else:
            raise TypeError(f"Unsupported audio_codes type: {type(audio_codes)}")

        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"audio_codes must have integer dtype, got {arr.dtype}")

        if arr.ndim == 2:
            if arr.shape[1] != 32:
                raise ValueError(f"Expected (T, 32) audio_codes, got {arr.shape}")
            if arr.shape[0] == 0:
                raise ValueError("audio_codes has 0 frames")
            arr_3d = arr.T.copy()[None, :, :]  # (32, 1, T) -> wait: (32, 1, T)
            arr_3d = np.expand_dims(arr.T.copy(), axis=1)
        elif arr.ndim == 3:
            if arr.shape[0] != 32 or arr.shape[1] != 1:
                raise ValueError(f"Expected (32, 1, T) audio_codes, got {arr.shape}")
            if arr.shape[2] == 0:
                raise ValueError("audio_codes has 0 frames")
            arr_3d = arr.copy()
        else:
            raise ValueError(f"Expected 2D or 3D audio_codes, got {arr.ndim}D")

        min_v = int(arr_3d.min())
        max_v = int(arr_3d.max())
        if min_v < 0 or max_v >= 1024:
            raise ValueError(f"audio_codes out of valid range [0, 1023]: [{min_v}, {max_v}]")

        return torch.from_numpy(arr_3d).long()

    def decode(self, audio_codes):
        if self.model is None:
            raise RuntimeError("Adapter is not loaded; call load() first")

        codes_tensor = self._validate_and_format_codes(audio_codes).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            dec = self.model.decode(codes_tensor, return_dict=True)
            if self.device == "cuda":
                torch.cuda.synchronize()
        decode_s = time.perf_counter() - t0

        wav = dec.audio.squeeze().detach().cpu().float().numpy()
        if wav.ndim != 1:
            raise RuntimeError(f"Expected mono 1D waveform, got shape {wav.shape}")
        if not np.all(np.isfinite(wav)):
            raise RuntimeError("Decoded waveform contains NaN or Inf")
        return wav, self.sample_rate, {"decode_s": round(decode_s, 4)}

    def unload(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.device = None
        self.precision = None

    def get_memory_stats(self) -> dict:
        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        stats = {"peak_rss_mib": round(rss_mib, 1)}
        if torch.cuda.is_available():
            stats.update(
                {
                    "cuda_allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 2),
                    "cuda_reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 2),
                    "cuda_max_allocated_mib": round(
                        torch.cuda.max_memory_allocated() / (1024**2), 2
                    ),
                    "cuda_max_reserved_mib": round(
                        torch.cuda.max_memory_reserved() / (1024**2), 2
                    ),
                }
            )
        return stats
