import json
import resource
import sys
import time
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

TOK_DIR = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/tokenizer_recovery/MOSS-Audio-Tokenizer"
CODES_PATH = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/hello_world_test/audio_tokens/audio_codes.npy"
REF_WAV = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/tokenizer_recovery/recovered_hello_world_v1.wav"
OUT_DIR = "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_tokenizer_gpu"


def eval_fidelity(wav, ref):
    n = min(len(wav), len(ref))
    w = wav[:n].astype(np.float64)
    r = ref[:n].astype(np.float64)
    diff = np.abs(w - r)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    rel_l2 = float(np.linalg.norm(w - r) / (np.linalg.norm(r) + 1e-12))
    corr = float(np.corrcoef(w, r)[0, 1])
    rms = float(np.sqrt(np.mean(w ** 2)))
    peak = float(np.max(np.abs(w)))
    return {
        "finite": bool(np.all(np.isfinite(w))),
        "samples": int(len(wav)),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "max_abs_err": round(max_abs, 6),
        "mean_abs_err": round(mean_abs, 6),
        "rel_l2_err": round(rel_l2, 6),
        "pearson_corr": round(corr, 6),
    }


def decode_with_model(model, codes_tensor, device, cast_dtype=None):
    with torch.no_grad():
        # Quantizer decode_code
        codes = codes_tensor.to(device)
        latents = model.quantizer.decode_code(codes)
        if cast_dtype is not None:
            latents = latents.to(dtype=cast_dtype)
        # Decoder forward (MOSS-Audio-Tokenizer v1 decoder takes (B, C, T) or (B, T, C)? Let's use model.decode!)
        # Actually model.decode(codes) calls quantizer.decode_code + decoder!
    return None


def run_strategy(mode):
    torch.set_num_threads(4)
    codes_np = np.load(CODES_PATH)
    codes_tensor = torch.from_numpy(codes_np.T.copy()).unsqueeze(1).long()  # (32, 1, 14)
    ref_wav, sr = sf.read(REF_WAV, dtype="float32")

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(TOK_DIR, trust_remote_code=True, torch_dtype="auto")
    model.eval()
    # Drop encoder to save RAM
    if hasattr(model, "encoder"):
        del model.encoder
    load_s = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    t_move0 = time.perf_counter()

    if mode == "T2-A_bf16":
        model.quantizer.to(device="cuda", dtype=torch.float32)
        model.decoder.to(device="cuda", dtype=torch.bfloat16)
        model.decoder[0].register_forward_pre_hook(lambda m, inp: (inp[0].to(torch.bfloat16), *inp[1:]))
        dev = "cuda"
    elif mode == "T2-A_fp16":
        model.quantizer.to(device="cuda", dtype=torch.float32)
        model.decoder.to(device="cuda", dtype=torch.float16)
        model.decoder[0].register_forward_pre_hook(lambda m, inp: (inp[0].to(torch.float16), *inp[1:]))
        dev = "cuda"
    elif mode == "T2-B_stream_f32":
        # Keep on CPU, stream decoder submodules one-by-one
        dev = "cpu"
        orig_forwards = {}
        for name, mod in model.decoder.named_children():
            orig_fwd = mod.forward
            def make_stream_fwd(m, f):
                def stream_fwd(x, *args, **kwargs):
                    m.to("cuda")
                    x_gpu = x.to("cuda", non_blocking=True) if torch.is_tensor(x) else x
                    out = f(x_gpu, *args, **kwargs)
                    out_cpu = out.to("cpu") if torch.is_tensor(out) else out
                    m.to("cpu")
                    torch.cuda.empty_cache()
                    return out_cpu
                return stream_fwd
            mod.forward = make_stream_fwd(mod, orig_fwd)
    elif mode == "T2-C_hybrid_f32":
        # decoder.0 (66% of CPU time) on GPU in float32, rest on CPU
        dev = "cpu"
        model.decoder[0].to("cuda")
        orig_fwd0 = model.decoder[0].forward
        def hybrid_fwd0(x, *args, **kwargs):
            x_gpu = x.to("cuda", non_blocking=True)
            args_gpu = tuple(a.to("cuda") if torch.is_tensor(a) else a for a in args)
            out = orig_fwd0(x_gpu, *args_gpu, **kwargs)
            if isinstance(out, tuple):
                return tuple(o.to("cpu") if torch.is_tensor(o) else o for o in out)
            return out.to("cpu")
        model.decoder[0].forward = hybrid_fwd0
    else:
        raise ValueError(mode)

    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t_move0

    def do_decode():
        with torch.no_grad():
            c = codes_tensor.to(dev)
            dec = model.decode(c, return_dict=True)
            if dev == "cuda":
                torch.cuda.synchronize()
            return dec.audio.squeeze().cpu().float().numpy()

    # 1 warmup + 3 measured
    t_w0 = time.perf_counter()
    wav = do_decode()
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(3):
        t1 = time.perf_counter()
        wav = do_decode()
        times.append(time.perf_counter() - t1)

    sf.write(f"{OUT_DIR}/{mode}.wav", wav, sr)
    peak_vram_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
    peak_vram_res = torch.cuda.max_memory_reserved() / (1024 * 1024)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    fid = eval_fidelity(wav, ref_wav)

    res = {
        "mode": mode,
        "load_s": round(load_s, 3),
        "setup_s": round(setup_s, 3),
        "warmup_s": round(warmup_s, 3),
        "decode_median_s": round(float(np.median(times)), 4),
        "decode_mean_s": round(float(np.mean(times)), 4),
        "decode_times_s": [round(t, 4) for t in times],
        "peak_vram_alloc_mib": round(peak_vram_alloc, 1),
        "peak_vram_reserved_mib": round(peak_vram_res, 1),
        "peak_rss_mib": round(peak_rss, 1),
        "fidelity": fid,
    }
    print(f"T2_RESULT={json.dumps(res)}")


if __name__ == "__main__":
    run_strategy(sys.argv[1])
