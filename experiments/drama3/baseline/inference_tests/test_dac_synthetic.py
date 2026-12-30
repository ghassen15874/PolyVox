"""Verify Modded-DAC vocoder architecture, VRAM footprint, and WAV synthesis on RTX 3050 4GB."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import _load_sglang_dac_modules
from src.memory_monitor import MemoryMonitor
import functools


def main() -> None:
    dac_mod, rvq_mod = _load_sglang_dac_modules()
    monitor = MemoryMonitor()
    monitor.sample("before_dac")

    t_cfg = dac_mod.ModelArgs(
        block_size=2048, n_layer=8, n_head=16, dim=1024, intermediate_size=3072,
        n_local_heads=-1, head_dim=64, rope_base=10000, norm_eps=1e-5,
        dropout_rate=0.1, attn_dropout_rate=0.1, channels_first=True,
    )
    quantizer = rvq_mod.DownsampleResidualVectorQuantize(
        input_dim=1024, n_codebooks=9, codebook_size=1024, codebook_dim=8,
        quantizer_dropout=0.5, downsample_factor=(2, 2),
        pre_module=dac_mod.WindowLimitedTransformer(config=t_cfg, input_dim=1024, window_size=128, causal=True),
        post_module=dac_mod.WindowLimitedTransformer(config=t_cfg, input_dim=1024, window_size=128, causal=True),
        semantic_codebook_size=4096,
    )
    gen_cfg = functools.partial(
        dac_mod.ModelArgs, block_size=8192, n_local_heads=-1, head_dim=64,
        rope_base=10000, norm_eps=1e-5, dropout_rate=0.1, attn_dropout_rate=0.1, channels_first=True,
    )
    codec = dac_mod.DAC(
        sample_rate=44100, encoder_dim=64, encoder_rates=[2, 4, 8, 8],
        decoder_dim=1536, decoder_rates=[8, 8, 4, 2],
        encoder_transformer_layers=[0, 0, 0, 4], decoder_transformer_layers=[4, 0, 0, 0],
        quantizer=quantizer, transformer_general_config=gen_cfg,
    ).eval()
    codec.fold_weight_norm()

    param_bytes = sum(p.numel() * p.element_size() for p in codec.parameters())
    print(f"Modded-DAC fp32 weight size: {param_bytes / 1024**3:.3f} GiB", flush=True)

    torch.cuda.reset_peak_memory_stats(0)
    codec_gpu = codec.to("cuda:0")
    monitor.sample("dac_on_gpu")

    # Decode 50 frames (~2.32 s of 44.1 kHz audio)
    codes = torch.randint(0, 1024, (1, 10, 50), dtype=torch.long, device="cuda:0")
    codes[:, 0] = torch.randint(0, 4096, (1, 50), dtype=torch.long, device="cuda:0")

    t0 = time.perf_counter()
    with torch.no_grad():
        audio = codec_gpu.from_indices(codes)
        torch.cuda.synchronize(0)
    dt = time.perf_counter() - t0
    monitor.sample("after_decode_50_frames")

    wav_path = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/inference_tests/dac_synthetic_test.wav")
    sf.write(str(wav_path), audio[0, 0].float().cpu().numpy(), 44100)

    res = {
        "dac_fp32_weights_gib": param_bytes / (1024 ** 3),
        "frames_decoded": 50,
        "audio_samples": int(audio.shape[-1]),
        "audio_seconds": float(audio.shape[-1]) / 44100.0,
        "decode_time_s": dt,
        "memory_summary": monitor.summary(),
    }
    print(json.dumps(res, indent=2), flush=True)
    Path("/home/kali/Desktop/Drama3-AirLLM/logs/dac_synthetic_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
