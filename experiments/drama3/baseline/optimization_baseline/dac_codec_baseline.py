"""Standalone loader & runner for Fish Audio Drama 3's Modded-DAC vocoder (codec.pth).

Avoids pulling heavy optional packages (torchaudio/tensorboard/audiotools/hydra) by
providing minimal, exact-signature shims for `audiotools.ml.BaseModel` and `dac.*`
before importing `modded_dac` and `rvq` from the official `sglang-omni` checkout.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.utils import weight_norm


def _install_dac_shims() -> None:
    if "dac.nn.quantize" in sys.modules and "audiotools.ml" in sys.modules:
        return

    # 1. audiotools.ml.BaseModel
    audiotools_mod = types.ModuleType("audiotools")
    audiotools_ml = types.ModuleType("audiotools.ml")

    class BaseModel(nn.Module):
        pass

    class AudioSignal:
        pass

    audiotools_mod.AudioSignal = AudioSignal
    audiotools_ml.BaseModel = BaseModel
    sys.modules.setdefault("audiotools", audiotools_mod)
    sys.modules.setdefault("audiotools.ml", audiotools_ml)

    # 2. dac.model.base.CodecMixin
    dac_mod = types.ModuleType("dac")
    dac_model = types.ModuleType("dac.model")
    dac_model_base = types.ModuleType("dac.model.base")

    class CodecMixin:
        def get_delay(self):
            return 0

    dac_model_base.CodecMixin = CodecMixin

    # 3. dac.nn.layers (Snake1d, WNConv1d, WNConvTranspose1d)
    dac_nn = types.ModuleType("dac.nn")
    dac_nn_layers = types.ModuleType("dac.nn.layers")

    def WNConv1d(*args, **kwargs):
        return weight_norm(nn.Conv1d(*args, **kwargs))

    def WNConvTranspose1d(*args, **kwargs):
        return weight_norm(nn.ConvTranspose1d(*args, **kwargs))

    def snake(x, alpha):
        shape = x.shape
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
        return x.reshape(shape)

    class Snake1d(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.alpha = nn.Parameter(torch.ones(1, channels, 1))

        def forward(self, x):
            return snake(x, self.alpha)

    dac_nn_layers.WNConv1d = WNConv1d
    dac_nn_layers.WNConvTranspose1d = WNConvTranspose1d
    dac_nn_layers.Snake1d = Snake1d

    # 4. dac.nn.quantize (VectorQuantize, ResidualVectorQuantize)
    dac_nn_quantize = types.ModuleType("dac.nn.quantize")

    class VectorQuantize(nn.Module):
        def __init__(self, input_dim: int, codebook_size: int, codebook_dim: int):
            super().__init__()
            self.codebook_size = codebook_size
            self.codebook_dim = codebook_dim
            self.in_proj = WNConv1d(input_dim, codebook_dim, kernel_size=1)
            self.out_proj = WNConv1d(codebook_dim, input_dim, kernel_size=1)
            self.codebook = nn.Embedding(codebook_size, codebook_dim)

        def embed_code(self, embed_id):
            return F.embedding(embed_id, self.codebook.weight)

        def decode_code(self, embed_id):
            return self.embed_code(embed_id).transpose(1, 2)

        def decode_latents(self, latents):
            encodings = rearrange(latents, "b d t -> (b t) d")
            codebook = self.codebook.weight
            encodings = F.normalize(encodings)
            codebook = F.normalize(codebook)
            dist = (
                encodings.pow(2).sum(1, keepdim=True)
                - 2 * encodings @ codebook.t()
                + codebook.pow(2).sum(1, keepdim=True).t()
            )
            indices = rearrange((-dist).max(1)[1], "(b t) -> b t", b=latents.size(0))
            z_q = self.decode_code(indices)
            return z_q, indices

        def forward(self, z):
            z_e = self.in_proj(z)
            z_q, indices = self.decode_latents(z_e)
            commitment_loss = F.mse_loss(z_e, z_q.detach(), reduction="none").mean([1, 2])
            codebook_loss = F.mse_loss(z_q, z_e.detach(), reduction="none").mean([1, 2])
            z_q = z_e + (z_q - z_e).detach()
            z_q = self.out_proj(z_q)
            return z_q, commitment_loss, codebook_loss, indices, z_e

    class ResidualVectorQuantize(nn.Module):
        def __init__(
            self,
            input_dim: int = 512,
            n_codebooks: int = 9,
            codebook_size: int = 1024,
            codebook_dim: int | list = 8,
            quantizer_dropout: float = 0.0,
        ):
            super().__init__()
            if isinstance(codebook_dim, int):
                codebook_dim = [codebook_dim for _ in range(n_codebooks)]
            self.n_codebooks = n_codebooks
            self.codebook_dim = codebook_dim
            self.codebook_size = codebook_size
            self.quantizers = nn.ModuleList(
                [VectorQuantize(input_dim, codebook_size, codebook_dim[i]) for i in range(n_codebooks)]
            )
            self.quantizer_dropout = quantizer_dropout

        def from_codes(self, codes: torch.Tensor):
            z_q = 0.0
            z_p = []
            for i in range(codes.shape[1]):
                z_p_i = self.quantizers[i].decode_code(codes[:, i, :])
                z_p.append(z_p_i)
                z_q = z_q + self.quantizers[i].out_proj(z_p_i)
            return z_q, torch.cat(z_p, dim=1), codes

    dac_nn_quantize.VectorQuantize = VectorQuantize
    dac_nn_quantize.ResidualVectorQuantize = ResidualVectorQuantize

    sys.modules["dac"] = dac_mod
    sys.modules["dac.model"] = dac_model
    sys.modules["dac.model.base"] = dac_model_base
    sys.modules["dac.nn"] = dac_nn
    sys.modules["dac.nn.layers"] = dac_nn_layers
    sys.modules["dac.nn.quantize"] = dac_nn_quantize


def _load_sglang_dac_modules():
    _install_dac_shims()
    dac_dir = Path(
        "/home/kali/Desktop/Drama3-AirLLM/repos/sglang-omni/sglang_omni/models/"
        "fishaudio_s2_pro/fish_speech/models/dac"
    )
    # Provide package hierarchy so modded_dac's relative/absolute import of rvq works
    pkg_prefixes = [
        "sglang_omni",
        "sglang_omni.models",
        "sglang_omni.models.fishaudio_s2_pro",
        "sglang_omni.models.fishaudio_s2_pro.fish_speech",
        "sglang_omni.models.fishaudio_s2_pro.fish_speech.models",
        "sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac",
    ]
    for pkg in pkg_prefixes:
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(dac_dir)]
            sys.modules[pkg] = m

    def load_sub(name: str, filepath: Path):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, str(filepath))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    rvq_mod = load_sub(
        "sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.rvq",
        dac_dir / "rvq.py",
    )
    dac_mod = load_sub(
        "sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.modded_dac",
        dac_dir / "modded_dac.py",
    )
    return dac_mod, rvq_mod


def load_drama3_codec(codec_path: str | Path, device: str | torch.device = "cpu"):
    """Instantiate Modded-DAC from `modded_dac_vq.yaml` spec and load `codec.pth`."""
    dac_mod, rvq_mod = _load_sglang_dac_modules()
    DAC = dac_mod.DAC
    ModelArgs = dac_mod.ModelArgs
    WindowLimitedTransformer = dac_mod.WindowLimitedTransformer
    DownsampleResidualVectorQuantize = rvq_mod.DownsampleResidualVectorQuantize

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
    state_dict = torch.load(str(codec_path), map_location="cpu", mmap=True, weights_only=True)
    missing, unexpected = codec.load_state_dict(state_dict, strict=False, assign=True)
    codec.eval()
    codec.fold_weight_norm()
    codec = codec.to(device)
    return codec, missing, unexpected
