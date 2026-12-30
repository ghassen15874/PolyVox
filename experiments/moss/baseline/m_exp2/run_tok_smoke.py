import json
import os
import resource
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

BASE = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2"
TOK_MODEL_DIR = f"{BASE}/models/MOSS-Audio-Tokenizer-v2"
DEMO_WAV = f"{TOK_MODEL_DIR}/demo/demo_gt.wav"
OUT_WAV = f"{BASE}/tok_v2_roundtrip.wav"

def get_gpu_mem_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used, free = [int(x.strip()) for x in out.split(",")]
    return used, free

def get_swap_mib():
    with open("/proc/meminfo") as f:
        info = {}
        for line in f:
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])
    return (info["SwapTotal"] - info["SwapFree"]) / 1024.0, info["MemAvailable"] / 1024.0

def main():
    torch.set_num_threads(4)
    vram_before, _ = get_gpu_mem_mib()
    swap_before, avail_before = get_swap_mib()

    t_load0 = time.perf_counter()
    model = AutoModel.from_pretrained(TOK_MODEL_DIR, trust_remote_code=True, torch_dtype="auto")
    model.eval()
    load_s = time.perf_counter() - t_load0

    param_dtypes = {str(p.dtype) for p in model.parameters()}
    param_devices = {str(p.device) for p in model.parameters()}
    num_params = sum(p.numel() for p in model.parameters())

    wav, sr = sf.read(DEMO_WAV, dtype="float32")
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=1)  # (T, 2)
    elif wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    # Use first 2.0 seconds if longer
    target_sr = int(getattr(model.config, "sampling_rate", 48000))
    if sr != target_sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g, axis=0).astype(np.float32)
        sr = target_sr
    max_samples = int(2.0 * sr)
    wav_clip = wav[:max_samples]  # (T, 2)
    wav_tensor = torch.from_numpy(wav_clip.T).unsqueeze(0).contiguous()  # (1, 2, T)

    with torch.no_grad():
        t_enc0 = time.perf_counter()
        enc_out = model.encode(wav_tensor, return_dict=True)
        enc_s = time.perf_counter() - t_enc0
        codes = enc_out.audio_codes

        t_dec0 = time.perf_counter()
        dec_out = model.decode(codes, return_dict=True)
        dec_s = time.perf_counter() - t_dec0
        rec = dec_out.audio.squeeze(0).cpu().float().numpy()  # (C, T)

    assert np.all(np.isfinite(rec)), "Non-finite samples in decoded audio!"
    rms = float(np.sqrt(np.mean(rec ** 2)))
    peak = float(np.max(np.abs(rec)))
    assert rms > 1e-4, f"Decoded audio is near-silent: rms={rms}"
    sf.write(OUT_WAV, rec.T if rec.ndim == 2 else rec, sr)

    vram_after, _ = get_gpu_mem_mib()
    swap_after, avail_after = get_swap_mib()
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    res = {
        "device": sorted(param_devices),
        "dtypes": sorted(param_dtypes),
        "num_params": num_params,
        "sample_rate": sr,
        "input_samples": int(wav_clip.shape[0]),
        "input_duration_s": round(wav_clip.shape[0] / sr, 3),
        "codes_shape": list(codes.shape),
        "output_shape": list(rec.shape),
        "output_rms": round(rms, 5),
        "output_peak": round(peak, 5),
        "load_s": round(load_s, 3),
        "encode_s": round(enc_s, 3),
        "decode_s": round(dec_s, 3),
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "peak_rss_mib": round(peak_rss_mib, 1),
        "swap_before_mib": round(swap_before, 1),
        "swap_after_mib": round(swap_after, 1),
        "avail_before_mib": round(avail_before, 1),
        "avail_after_mib": round(avail_after, 1),
    }
    print("TOK_V2_SMOKE_RESULT=" + json.dumps(res))

if __name__ == "__main__":
    main()
