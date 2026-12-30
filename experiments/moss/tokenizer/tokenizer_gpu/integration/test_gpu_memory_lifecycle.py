import ctypes
import gc
import json
import subprocess
import numpy as np
import torch
from gpu_tokenizer_adapter import GPUTokenizerAdapter

GGUF_PATH = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/"
    "weights_v15/MOSS_TTS_v15_backbone_q4km.gguf"
)
BRIDGE_PATH = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/"
    "bridge/libbackbone_bridge.so"
)
CODES_PATH = (
    "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/"
    "hello_world_test/audio_tokens/audio_codes.npy"
)


def nvidia_smi_used_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def main():
    vram_idle_start = nvidia_smi_used_mib()

    lib = ctypes.CDLL(BRIDGE_PATH)
    lib.bridge_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.bridge_create.restype = ctypes.c_void_p
    lib.bridge_free.argtypes = [ctypes.c_void_p]
    lib.bridge_free.restype = None

    h = lib.bridge_create(GGUF_PATH.encode(), 512, 64, 4, 16, -1, -1, 1)
    assert h, "bridge_create failed"
    vram_ar_active = nvidia_smi_used_mib()

    lib.bridge_free(h)
    gc.collect()
    torch.cuda.empty_cache()
    vram_after_ar_free = nvidia_smi_used_mib()

    adapter = GPUTokenizerAdapter()
    adapter.load(device="cuda", precision="fp16")
    codes = np.load(CODES_PATH)
    wav, sr, _ = adapter.decode(codes)
    tok_mem = adapter.get_memory_stats()
    vram_tok_active = nvidia_smi_used_mib()

    adapter.unload()
    tok_mem_after = adapter.get_memory_stats()
    vram_after_tok_unload = nvidia_smi_used_mib()

    res = {
        "status": "PASS",
        "vram_idle_start_mib": vram_idle_start,
        "vram_ar_active_mib": vram_ar_active,
        "vram_after_ar_free_mib": vram_after_ar_free,
        "vram_tok_active_mib": vram_tok_active,
        "vram_after_tok_unload_mib": vram_after_tok_unload,
        "torch_mem_tok_active": tok_mem,
        "torch_mem_tok_after_unload": tok_mem_after,
        "decoded_samples": int(len(wav)),
        "sample_rate": sr,
    }
    print("PHASE_B_RESULT=" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
