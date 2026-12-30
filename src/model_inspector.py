"""Inspect Fish Audio Drama 3 checkpoint structure from config and index/headers."""

from __future__ import annotations

import argparse
import json
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path


def fetch_remote_safetensors_header(repo_id: str, filename: str) -> dict:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        header_len = struct.unpack("<Q", resp.read(8))[0]
    req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read(header_len))


def read_local_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(header_len))


def inspect_model(metadata_dir: Path, checkpoint_dir: Path | None = None, repo_id: str = "fishaudio/drama-3") -> dict:
    cfg = json.loads((metadata_dir / "config.json").read_text())
    idx = json.loads((metadata_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))

    dtype_bytes: dict[str, int] = defaultdict(int)
    dtype_params: dict[str, int] = defaultdict(int)
    comp_bytes: dict[str, int] = defaultdict(int)
    comp_params: dict[str, int] = defaultdict(int)
    layer_bytes: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for shard in shards:
        if checkpoint_dir is not None and (checkpoint_dir / shard).exists():
            hdr = read_local_safetensors_header(checkpoint_dir / shard)
        else:
            hdr = fetch_remote_safetensors_header(repo_id, shard)
        hdr.pop("__metadata__", None)
        for name, info in hdr.items():
            dt = info["dtype"]
            shape = info["shape"]
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            numel = 1
            for d in shape:
                numel *= d
            dtype_bytes[dt] += nbytes
            dtype_params[dt] += numel

            if name.startswith("model.language_model.embed_tokens"):
                comp = "backbone.embed_tokens"
            elif name.startswith("lm_head"):
                comp = "lm_head"
            elif name.startswith("model.language_model.norm"):
                comp = "backbone.norm"
            elif ".mlp.experts." in name:
                comp = "backbone.moe_experts"
            elif ".mlp.shared_expert" in name or ".mlp.gate." in name:
                comp = "backbone.moe_router_and_shared"
            elif ".linear_attn." in name:
                comp = "backbone.linear_attn"
            elif ".self_attn." in name:
                comp = "backbone.self_attn"
            elif "layernorm" in name:
                comp = "backbone.layernorms"
            elif name.startswith("audio_decoder"):
                comp = "audio_decoder_tower"
            else:
                comp = "other"
            comp_bytes[comp] += nbytes
            comp_params[comp] += numel

            if name.startswith("model.language_model.layers."):
                lid = int(name.split(".")[3])
                bucket = "experts" if ".mlp.experts." in name else "non_expert"
                layer_bytes[lid][bucket] += nbytes

    return {
        "architecture": cfg.get("architectures"),
        "model_type": cfg.get("model_type"),
        "quantization_config": cfg.get("quantization_config"),
        "total_tensors": len(wm),
        "total_params": sum(dtype_params.values()),
        "total_bytes": sum(dtype_bytes.values()),
        "by_dtype": {
            k: {"params": dtype_params[k], "bytes": dtype_bytes[k]} for k in sorted(dtype_bytes)
        },
        "by_component": {
            k: {"params": comp_params[k], "bytes": comp_bytes[k]} for k in sorted(comp_bytes)
        },
        "layer_0_non_expert_mib": layer_bytes[0]["non_expert"] / (1024 ** 2),
        "layer_0_experts_mib": layer_bytes[0]["experts"] / (1024 ** 2),
        "layer_3_non_expert_mib": layer_bytes[3]["non_expert"] / (1024 ** 2),
        "layer_3_experts_mib": layer_bytes[3]["experts"] / (1024 ** 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("/home/kali/Desktop/Drama3-AirLLM/research/hf_metadata"),
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = inspect_model(args.metadata_dir, args.checkpoint_dir)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
