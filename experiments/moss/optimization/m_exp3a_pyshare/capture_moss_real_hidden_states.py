#!/usr/bin/env python3
"""Capture real MOSS-TTS AR hidden states through the existing llama.cpp bridge.

The bridge's llama_get_embeddings_ith() output is the Qwen3 final RMSNorm
result immediately before the output projection. No bridge or model source
modification is required. Fixtures follow the existing MOSS llama.cpp
processor, embedding lookup, delay state machine, and greedy decode path.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"

import numpy as np

PROJECT = Path("/home/kali/Desktop/Drama3-AirLLM")
BASE = PROJECT / "experiments/moss_m_exp2"
PYTHON = Path("/home/kali/.pyshare/environments/drama3-airllm/bin/python")
GGUF = BASE / "weights_v15/MOSS_TTS_v15_backbone_q4km.gguf"
BRIDGE = BASE / "bridge/libbackbone_bridge.so"
EXT = BASE / "weights_v15/extracted"
TOKENIZER_DIR = BASE / "models/MOSS-TTS-v1.5"
SOURCE_HEAD = EXT / "lm_heads/lm_head_text.npy"
OUT_DEFAULT = PROJECT / "experiments/moss_m_exp3b/fixtures"
MIB = 1024 * 1024

PROTECTED = {
    "src/drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
    "src/inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    "src/dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
    "experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py": "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157",
}
SOURCE_SHA256 = "8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166"

PROMPTS = [
    {"id": "short_en", "language": "English", "text": "Hello there."},
    {"id": "long_en", "language": "English", "text": "Please explain how to prepare a traditional meal, step by step, using clear and friendly language."},
    {"id": "short_ar", "language": "Arabic", "text": "مرحبا، كيف حالك اليوم؟"},
    {"id": "long_ar", "language": "Arabic", "text": "أريد أن تشرح لي بالتفصيل كيف أستعد ليوم عمل طويل، مع نصائح بسيطة لتنظيم الوقت والحفاظ على التركيز."},
    {"id": "tunisian_ar", "language": "Tunisian Arabic", "text": "عسلامة، شنوة أحوالك؟ نحبك تحكيلي بالتونسي على نهار عادي في صفاقس وكيفاش الواحد ينظم وقتو."},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def meminfo() -> dict:
    result = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            result[key + "_MiB"] = round(int(value.split()[0]) / 1024, 2)
    vm = {p[0]: int(p[1]) for p in (x.split() for x in Path("/proc/vmstat").read_text().splitlines()) if len(p) == 2}
    result["pswpin_pages"] = vm.get("pswpin")
    result["pswpout_pages"] = vm.get("pswpout")
    return result


def gpu_info() -> dict:
    try:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu",
            "--format=csv,noheader,nounits",
        ], text=True, stderr=subprocess.STDOUT).strip()
        return {"raw": raw}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def protected_hashes() -> dict:
    return {name: {"expected": expected, "actual": sha256(PROJECT / name), "match": sha256(PROJECT / name) == expected}
            for name, expected in PROTECTED.items()}


def assert_integrity() -> dict:
    if not PYTHON.is_file() or not GGUF.is_file() or not BRIDGE.is_file() or not SOURCE_HEAD.is_file():
        raise FileNotFoundError("One or more required PyShare/model/bridge/head paths are missing")
    actual = sha256(SOURCE_HEAD)
    if actual != SOURCE_SHA256:
        raise RuntimeError(f"Source LM-Head SHA256 mismatch: {actual}")
    protected = protected_hashes()
    bad = [k for k, v in protected.items() if not v["match"]]
    if bad:
        raise RuntimeError(f"Protected-file hash mismatch: {bad}")
    return {"source_lm_head_sha256": actual, "protected_files": protected}


def load_tables():
    text = np.load(EXT / "embeddings/embed_tokens.npy", mmap_mode="r", allow_pickle=False)
    audio_embeddings = [np.load(EXT / f"embeddings/emb_ext_{q:02d}.npy", mmap_mode="r", allow_pickle=False) for q in range(32)]
    audio_heads = [np.load(EXT / f"lm_heads/lm_head_audio_{q:02d}.npy", mmap_mode="r", allow_pickle=False).astype(np.float32) for q in range(32)]
    if text.shape[1] != 4096 or len(audio_embeddings) != 32 or len(audio_heads) != 32:
        raise ValueError("Unexpected MOSS embedding/head dimensions")
    return text, audio_embeddings, audio_heads


def embed_rows(rows: np.ndarray, text_embeddings: np.ndarray, audio_embeddings: list[np.ndarray]) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty((rows.shape[0], 4096), dtype=np.float32)
    for i, row in enumerate(rows):
        value = np.asarray(text_embeddings[int(row[0])], dtype=np.float32).copy()
        for q in range(32):
            value += np.asarray(audio_embeddings[q][int(row[q + 1])], dtype=np.float32)
        out[i] = value
    return out


def audio_logits(hidden: np.ndarray, audio_heads: list[np.ndarray]) -> np.ndarray:
    logits = np.empty((32, 1025), dtype=np.float32)
    for q, weight in enumerate(audio_heads):
        logits[q] = weight @ hidden
    logits[:, 1024] = -np.inf
    return logits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--positions", type=int, default=4, help="Number of pre-head states per prompt (including prefill output).")
    parser.add_argument("--ngl", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-available-mib", type=float, default=5120)
    args = parser.parse_args()
    if args.positions < 2 or args.positions > 16:
        parser.error("--positions must be between 2 and 16")
    outdir = args.output_dir.resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty fixture directory: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    integrity_before = assert_integrity()
    mem_before = meminfo()
    if mem_before["MemAvailable_MiB"] < args.min_available_mib:
        raise MemoryError(f"Pre-load RAM guard: {mem_before['MemAvailable_MiB']} MiB available")
    gpu_before = gpu_info()

    sys.path.insert(0, str(BASE / "MOSS-TTS"))
    from moss_tts_delay.llama_cpp import backbone as backbone_module
    from moss_tts_delay.llama_cpp.processor import Tokenizer, build_generation_prompt
    from moss_tts_delay.llama_cpp.delay_state import SamplingConfig, init_delay_state, step as delay_step

    # The existing compiled bridge lives in experiments/moss_m_exp2/bridge,
    # outside the package's default lookup candidates. Point the existing
    # wrapper at that verified artifact without changing its source.
    backbone_module._find_bridge_lib = lambda: BRIDGE
    LlamaCppBackbone = backbone_module.LlamaCppBackbone

    tokenizer = Tokenizer(TOKENIZER_DIR)
    text_embeddings, audio_embeddings, audio_heads = load_tables()
    sampling = SamplingConfig(
        text_temperature=0.0, text_top_p=1.0, text_top_k=50,
        audio_temperature=0.0, audio_top_p=1.0, audio_top_k=25,
        audio_repetition_penalty=1.0,
    )

    model_cfg = {
        "gguf": str(GGUF), "gguf_file_size_bytes": GGUF.stat().st_size,
        "gguf_sha256": None, "bridge": str(BRIDGE), "bridge_sha256": sha256(BRIDGE),
        "quantization": "Q4_K_M backbone; GGUF output.weight is Q6_K; output_norm.weight is F32",
        "n_ctx": 512, "n_batch": 64, "n_threads": args.threads,
        "n_gpu_layers": args.ngl, "kv_type_k": "f16", "kv_type_v": "f16", "flash_attn": "enabled",
        "hidden_capture_api": "llama_get_embeddings_ith(ctx, -1) via bridge_get_embeddings",
        "capture_point": "Qwen3 graph: build_norm(last transformer output, output_norm) -> res->t_embd; immediately before build_lora_mm(model.output, cur)",
        "capture_semantics": "FP32 vector after final RMSNorm and immediately before text output projection",
        "native_logits_api": "llama_get_logits_ith(ctx, -1) via bridge_get_logits",
        "native_logits_head": "GGUF output.weight Q6_K, sourced from lm_heads.0.weight via the existing MOSS extraction remap to lm_head.weight; used by the current backbone.get_logits() path",
        "source_head": str(SOURCE_HEAD), "source_head_sha256": integrity_before["source_lm_head_sha256"],
        "embedding_semantics": "MOSS 33-channel sum: token embedding plus all 32 audio-codebook embeddings; generated tokens use delay_state step",
    }

    results = []
    backbone = None
    t_load = time.perf_counter()
    try:
        backbone = LlamaCppBackbone(
            GGUF, n_ctx=512, n_batch=64, n_threads=args.threads,
            n_gpu_layers=args.ngl, type_k="f16", type_v="f16", flash_attn="enabled",
        )
        model_cfg["load_seconds"] = round(time.perf_counter() - t_load, 3)
        model_cfg["n_embd"] = backbone.n_embd
        model_cfg["n_vocab"] = backbone.n_vocab
        after_load = meminfo()
        if after_load["MemAvailable_MiB"] < 4096:
            raise MemoryError(f"Post-backbone RAM guard: {after_load['MemAvailable_MiB']} MiB available")

        for prompt in PROMPTS:
            input_ids = build_generation_prompt(
                tokenizer, text=prompt["text"], language=prompt["language"],
            )
            if input_ids.ndim != 2 or input_ids.shape[1] != 33:
                raise ValueError(f"Unexpected processor output shape: {input_ids.shape}")
            if input_ids.shape[0] >= backbone.n_ctx:
                raise ValueError(f"Prompt {prompt['id']} exceeds context: {input_ids.shape[0]}")

            backbone.clear_kv()
            prefill_embeds = embed_rows(input_ids, text_embeddings, audio_embeddings)
            backbone.decode_batch(prefill_embeds, pos_start=0, output_last=True)
            state = init_delay_state(input_ids)
            hidden_rows, native_rows, generated_rows = [], [], []
            pos = int(input_ids.shape[0])

            for position in range(args.positions):
                hidden = backbone.get_hidden_state(-1)
                native = backbone.get_logits(-1)
                if hidden.shape != (4096,) or native.shape != (155648,):
                    raise ValueError(f"Unexpected bridge output shapes: {hidden.shape}, {native.shape}")
                if not np.all(np.isfinite(hidden)) or not np.all(np.isfinite(native)):
                    raise FloatingPointError(f"Non-finite model output in {prompt['id']} position {position}")
                hidden_rows.append(hidden.astype(np.float32, copy=False))
                native_rows.append(native.astype(np.float32, copy=False))

                next_ids = delay_step(state, native.copy(), audio_logits(hidden, audio_heads), sampling)
                generated_rows.append(next_ids.copy())
                if state.is_stopping:
                    break
                next_emb = embed_rows(next_ids.reshape(1, 33), text_embeddings, audio_embeddings)[0]
                backbone.decode_single(next_emb, pos=pos, output=True)
                pos += 1

            stem = prompt["id"]
            hidden_arr = np.stack(hidden_rows).astype(np.float32, copy=False)
            native_arr = np.stack(native_rows).astype(np.float32, copy=False)
            generated_arr = np.stack(generated_rows).astype(np.int64, copy=False)
            np.save(outdir / f"{stem}_hidden.npy", hidden_arr, allow_pickle=False)
            np.save(outdir / f"{stem}_native_logits.npy", native_arr, allow_pickle=False)
            np.save(outdir / f"{stem}_generated_ids.npy", generated_arr, allow_pickle=False)
            np.save(outdir / f"{stem}_prompt_ids.npy", input_ids.astype(np.int64), allow_pickle=False)
            meta = {
                **prompt, "fixture_id": stem,
                "prompt_tokens": int(input_ids.shape[0]),
                "positions_captured": int(hidden_arr.shape[0]),
                "hidden_shape": list(hidden_arr.shape), "hidden_dtype": str(hidden_arr.dtype),
                "native_logits_shape": list(native_arr.shape), "native_logits_dtype": str(native_arr.dtype),
                "generated_ids_shape": list(generated_arr.shape),
                "prompt_ids_sha256": hashlib.sha256(input_ids.tobytes()).hexdigest(),
                "hidden_sha256": hashlib.sha256(hidden_arr.tobytes()).hexdigest(),
                "native_logits_sha256": hashlib.sha256(native_arr.tobytes()).hexdigest(),
                "capture_point": model_cfg["capture_point"],
                "model_quantization": model_cfg["quantization"],
                "generation": "Existing MOSS delay-state machine; deterministic greedy text/audio decisions; GGUF native text logits and extracted FP32 audio heads",
            }
            (outdir / f"{stem}_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
            results.append(meta)
            print(f"captured {stem}: prompt={input_ids.shape[0]} tokens, states={hidden_arr.shape[0]}", flush=True)

    finally:
        if backbone is not None:
            backbone.close()
            backbone = None

    integrity_after = assert_integrity()
    if integrity_before["source_lm_head_sha256"] != integrity_after["source_lm_head_sha256"]:
        raise RuntimeError("Source LM-Head hash changed during fixture capture")
    if any(not item["match"] for item in integrity_after["protected_files"].values()):
        raise RuntimeError("A protected file hash changed during fixture capture")

    manifest = {
        "experiment": "M-Exp 3B — real hidden-state capture",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version, "python_executable": sys.executable,
        "numpy": np.__version__, "platform": platform.platform(),
        "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "model": model_cfg, "prompts": results,
        "memory_before": mem_before, "memory_after": meminfo(),
        "gpu_before": gpu_before, "gpu_after": gpu_info(),
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        "integrity_before": integrity_before, "integrity_after": integrity_after,
        "fixture_files": sorted(p.name for p in outdir.iterdir()),
    }
    (outdir / "capture_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "complete", "output_dir": str(outdir), "prompt_count": len(results),
                      "hidden_state_count": sum(x["positions_captured"] for x in results),
                      "peak_rss_mib": manifest["process_peak_rss_mib"],
                      "source_unchanged": integrity_after["source_lm_head_sha256"] == SOURCE_SHA256,
                      "protected_hashes_match": all(x["match"] for x in integrity_after["protected_files"].values())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
