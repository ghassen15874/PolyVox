import gc
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModel

DEFAULT_TOK_DIR = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/"
    "tokenizer_recovery/MOSS-Audio-Tokenizer"
)


class FastGPUTokenizerDecoder:
    """Zero-encoder, direct-to-CUDA-FP16 loader for MOSS-Audio-Tokenizer v1."""

    def __init__(self, model_dir: str = DEFAULT_TOK_DIR):
        self.model_dir = Path(model_dir)
        self.model = None
        self.sample_rate = 24000
        self._hooks = []

    def load(self) -> dict:
        if self.model is not None:
            self.unload()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        cfg = AutoConfig.from_pretrained(str(self.model_dir), trust_remote_code=True)
        # Instantiate empty structure on meta device (0 RAM!), drop encoder, then populate directly onto CUDA!
        with torch.device("meta"):
            model = AutoModel.from_config(cfg, trust_remote_code=True)
        model.eval()
        if hasattr(model, "encoder"):
            del model.encoder

        import json
        with open(self.model_dir / "model.safetensors.index.json") as f:
            weight_map = json.load(f)["weight_map"]

        shards = {}
        for k, fn in weight_map.items():
            if k.startswith("quantizer.") or k.startswith("decoder."):
                shards.setdefault(fn, []).append(k)

        state = {}
        for fn, keys in shards.items():
            with safe_open(str(self.model_dir / fn), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k)
                    if k.startswith("decoder."):
                        state[k] = t.to(device="cuda", dtype=torch.float16)
                    else:
                        state[k] = t.to(device="cuda", dtype=torch.float32)

        model.load_state_dict(state, strict=False, assign=True)
        del state

        # Also materialize any non-persistent buffers if left on meta device
        for name, buf in model.named_buffers():
            if buf.device.type == "meta":
                parts = name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], torch.zeros(buf.shape, dtype=buf.dtype, device="cuda"))

        h = model.decoder[0].register_forward_pre_hook(
            lambda m, inp: (inp[0].to(torch.float16), *inp[1:])
        )
        self._hooks.append(h)
        torch.cuda.synchronize()
        load_setup_s = time.perf_counter() - t0

        self.model = model
        self.sample_rate = int(getattr(cfg, "sampling_rate", 24000))
        return {"load_setup_s": round(load_setup_s, 4)}

    def decode(self, audio_codes: np.ndarray):
        codes_tensor = torch.from_numpy(audio_codes.T.copy()).unsqueeze(1).long().to("cuda")
        t0 = time.perf_counter()
        with torch.no_grad():
            dec = self.model.decode(codes_tensor, return_dict=True)
            torch.cuda.synchronize()
        decode_s = time.perf_counter() - t0
        wav = dec.audio.squeeze().detach().cpu().float().numpy()
        return wav, self.sample_rate, {"decode_s": round(decode_s, 4)}

    def unload(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
