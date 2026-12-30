import json
import resource
import time
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoModel

TOK_DIR = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/tokenizer_recovery/MOSS-Audio-Tokenizer"
CODES_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/hello_world_test/audio_tokens/audio_codes.npy"


def main():
    torch.set_num_threads(4)
    codes_np = np.load(CODES_PATH)  # (14, 32)
    codes_tensor = torch.from_numpy(codes_np.T.copy()).unsqueeze(1).long()  # (32, 1, 14)

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(TOK_DIR, trust_remote_code=True, torch_dtype="auto")
    model.eval()
    load_s = time.perf_counter() - t0

    # Parameter & memory breakdown by top-level module
    module_stats = {}
    for name, mod in model.named_children():
        n_params = sum(p.numel() for p in mod.parameters())
        n_bytes = sum(p.numel() * p.element_size() for p in mod.parameters())
        dtypes = sorted({str(p.dtype) for p in mod.parameters()})
        module_stats[name] = {
            "params": n_params,
            "size_mib": round(n_bytes / (1024 * 1024), 2),
            "dtypes": dtypes,
        }

    # Hook-based timing of decoder submodules
    timings = defaultdict(float)
    call_counts = defaultdict(int)
    starts = {}

    def make_pre(name):
        def hook(mod, inp):
            starts[name] = time.perf_counter()
        return hook

    def make_post(name):
        def hook(mod, inp, out):
            timings[name] += time.perf_counter() - starts[name]
            call_counts[name] += 1
        return hook

    hooks = []
    # Register hooks on top-level children and decoder's direct children
    for name, mod in model.named_children():
        hooks.append(mod.register_forward_pre_hook(make_pre(f"top.{name}")))
        hooks.append(mod.register_forward_hook(make_post(f"top.{name}")))
    if hasattr(model, "decoder"):
        for idx, blk in enumerate(model.decoder.named_children()):
            bname, bmod = blk
            hooks.append(bmod.register_forward_pre_hook(make_pre(f"decoder.{bname}")))
            hooks.append(bmod.register_forward_hook(make_post(f"decoder.{bname}")))

    t_dec0 = time.perf_counter()
    with torch.no_grad():
        dec = model.decode(codes_tensor, return_dict=True)
    decode_s = time.perf_counter() - t_dec0

    for h in hooks:
        h.remove()

    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    res = {
        "load_s": round(load_s, 3),
        "decode_s": round(decode_s, 3),
        "peak_rss_mib": round(peak_rss_mib, 1),
        "output_shape": list(dec.audio.shape),
        "module_stats": module_stats,
        "timings_s": {k: round(v, 4) for k, v in sorted(timings.items(), key=lambda x: -x[1])},
        "call_counts": dict(call_counts),
    }
    print("T1_PROFILE=" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
