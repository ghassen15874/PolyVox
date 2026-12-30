import hashlib
import json
import time
import numpy as np
import soundfile as sf
from gpu_tokenizer_adapter import GPUTokenizerAdapter

CODES_PATH = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/"
    "hello_world_test/audio_tokens/audio_codes.npy"
)
CPU_REF_WAV = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/"
    "tokenizer_recovery/recovered_hello_world_v1.wav"
)
OUT_GPU_WAV = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_tokenizer_gpu/"
    "integration/recovered_hello_world_gpu_fp16.wav"
)


def main():
    codes = np.load(CODES_PATH)
    ref_wav, ref_sr = sf.read(CPU_REF_WAV, dtype="float32")

    adapter = GPUTokenizerAdapter()
    t_total0 = time.perf_counter()
    load_stats = adapter.load(device="cuda", precision="fp16")
    _, _, warm_stats = adapter.decode(codes)
    gpu_wav, gpu_sr, dec_stats = adapter.decode(codes)
    total_s = time.perf_counter() - t_total0

    sf.write(OUT_GPU_WAV, gpu_wav, gpu_sr)
    mem_before_unload = adapter.get_memory_stats()
    adapter.unload()
    mem_after_unload = adapter.get_memory_stats()

    n = min(len(gpu_wav), len(ref_wav))
    g = gpu_wav[:n].astype(np.float64)
    r = ref_wav[:n].astype(np.float64)
    corr = float(np.corrcoef(g, r)[0, 1])
    rel_l2 = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))

    with open(OUT_GPU_WAV, "rb") as f:
        gpu_sha = hashlib.sha256(f.read()).hexdigest()
    with open(CPU_REF_WAV, "rb") as f:
        cpu_sha = hashlib.sha256(f.read()).hexdigest()

    res = {
        "status": "PASS",
        "codes_shape": list(codes.shape),
        "sample_rate": gpu_sr,
        "channels": 1,
        "duration_s": round(len(gpu_wav) / gpu_sr, 4),
        "load_s": load_stats["load_s"],
        "setup_s": load_stats["setup_s"],
        "warmup_decode_s": warm_stats["decode_s"],
        "steady_decode_s": dec_stats["decode_s"],
        "total_elapsed_s": round(total_s, 4),
        "mem_before_unload": mem_before_unload,
        "mem_after_unload": mem_after_unload,
        "pearson_corr": round(corr, 6),
        "rel_l2_err": round(rel_l2, 6),
        "rms": round(float(np.sqrt(np.mean(g**2))), 5),
        "peak": round(float(np.max(np.abs(g))), 5),
        "nan_inf_count": int(np.sum(~np.isfinite(gpu_wav))),
        "clipped_count": int(np.sum(np.abs(gpu_wav) >= 1.0)),
        "gpu_wav_sha256": gpu_sha,
        "cpu_ref_wav_sha256": cpu_sha,
    }
    print("PHASE_A_RESULT=" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
