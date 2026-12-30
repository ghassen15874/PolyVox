"""Resumable, disk-checked Hugging Face downloader for Fish Audio Drama 3."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

REPO_ID = "fishaudio/drama-3"
META_FILES = [
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "README.md",
    "LICENSE",
]


def fetch_file_sizes(repo_id: str = REPO_ID) -> dict[str, int]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.load(resp)
    return {s["rfilename"]: int(s.get("size") or 0) for s in data.get("siblings", [])}


def curl_resume(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-4", "-C", "-", "-L", "--retry", "5", "--progress-bar", url, "-o", str(dest)]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable downloader for fishaudio/drama-3")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3"),
    )
    parser.add_argument("--only-metadata-and-codec", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    args = parser.parse_args()

    sizes = fetch_file_sizes(REPO_ID)
    if args.only_metadata_and_codec:
        targets = [*META_FILES, "codec.pth"]
    else:
        targets = [*META_FILES, "codec.pth", *(f"model-{i:05d}-of-00015.safetensors" for i in range(1, 16))]

    needed_bytes = 0
    for fn in targets:
        p = args.dest / fn
        have = p.stat().st_size if p.exists() else 0
        needed_bytes += max(0, sizes.get(fn, 0) - have)

    _, _, free_bytes = shutil.disk_usage(args.dest.parent if not args.dest.exists() else args.dest)
    free_gib = free_bytes / (1024 ** 3)
    needed_gib = needed_bytes / (1024 ** 3)
    print(f"Remaining download: {needed_gib:.2f} GiB | Free disk: {free_gib:.2f} GiB", flush=True)
    if free_gib - needed_gib < args.min_free_gib:
        raise RuntimeError(
            f"Insufficient disk space: need {needed_gib:.2f} GiB + {args.min_free_gib:.2f} GiB safety margin, "
            f"only {free_gib:.2f} GiB free."
        )

    for fn in targets:
        url = f"https://huggingface.co/{REPO_ID}/resolve/main/{fn}"
        dest = args.dest / fn
        expected = sizes.get(fn, 0)
        if dest.exists() and expected > 0 and dest.stat().st_size == expected:
            print(f"[skip] {fn} ({expected / 1024**2:.1f} MiB complete)", flush=True)
            continue
        print(f"[get ] {fn} ({expected / 1024**2:.1f} MiB)", flush=True)
        curl_resume(url, dest)


if __name__ == "__main__":
    main()
