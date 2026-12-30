"""Resumable HTTP Range model downloader & MOSS shard-slice extractor for Desktop Studio.

Supports:
- Curated recipes for all four engines: `fish-s2-pro`, `drama-3-q4`, `drama-3`, `moss-tts-v1.5`
- Custom Hugging Face repository (`owner/repo`) and revision overrides
- Cooperative Pause/Stop (stdin `stop` or SIGTERM/SIGINT) preserving `.part` files for byte-exact resume
- Clean partial cleanup (`--action clean-partial`) or model uninstall (`--action clean-all`)
- Safe disk-space pre-checks before transfer
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi

DEFAULT_REPOS: dict[str, str] = {
    "fish-s2-pro": "rodrigomt/s2-pro-gguf",
    "drama-3-q4": "akhaliq/drama-3-int4",
    "drama-3": "fishaudio/drama-3",
    "moss-tts-v1.5": "OpenMOSS-Team/MOSS-TTS-v1.5 + OpenMOSS-Team/MOSS-Audio-Tokenizer",
    "fallback-tts": "facebook/mms-tts-eng",
}

S2_FILES = ("s2-pro-q4_k_m.gguf", "tokenizer.json", "LICENSE.md")
FALLBACK_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "vocab.json",
    "special_tokens_map.json",
    "README.md",
)
MOSS_TOK_FILES = (
    "__init__.py",
    "config.json",
    "configuration_moss_audio_tokenizer.py",
    "modeling_moss_audio_tokenizer.py",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "README.md",
)
MOSS_QWEN_TOK_FILES = (
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

CHUNK_SIZE = 512 * 1024  # 512 KiB
DISK_SAFETY_MARGIN_BYTES = 512 * 1024 * 1024  # 512 MiB
INCOMPLETE_MARKER = ".download_incomplete"

_STOP_EVENT = threading.Event()


@dataclass
class DownloadItem:
    kind: str  # "file" | "bf16_slice_to_fp16_npy" | "moss_qwen_config" | "symlink"
    url: str
    dest_path: Path
    size_bytes: int
    range_start: int = 0
    range_end: int = 0  # exclusive
    shape: tuple[int, ...] = ()
    symlink_target: str = ""
    label: str = ""


def _emit(event: str, **payload: Any) -> None:
    msg = {"event": event, **payload}
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _install_signal_and_stdin_watcher() -> None:
    def _handle_sig(signum, _frame):
        _STOP_EVENT.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def _watch_stdin() -> None:
        try:
            for line in sys.stdin:
                cmd = line.strip().lower()
                if cmd in ("stop", "pause", "cancel", "quit"):
                    _STOP_EVENT.set()
                    break
        except Exception:
            pass

    t = threading.Thread(target=_watch_stdin, daemon=True)
    t.start()


def _hf_resolve_url(repo_id: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}?download=true"


def _build_ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context()


def _make_headers(hf_token: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {
        "User-Agent": "Drama3-Studio-Downloader/1.0",
    }
    tok = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if extra:
        headers.update(extra)
    return headers


def _fetch_bytes(url: str, hf_token: str | None, byte_range: tuple[int, int] | None = None, timeout: float = 30.0) -> bytes:
    extra = {"Range": f"bytes={byte_range[0]}-{byte_range[1] - 1}"} if byte_range else None
    req = urllib.request.Request(url, headers=_make_headers(hf_token, extra))
    with urllib.request.urlopen(req, context=_build_ssl_context(), timeout=timeout) as resp:
        return resp.read()


def _fetch_safetensors_header(url: str, hf_token: str | None) -> tuple[dict[str, Any], int]:
    """Fetch only the JSON header + data_start offset of a remote .safetensors file via HTTP Range."""
    prefix = _fetch_bytes(url, hf_token, (0, 65536))
    if len(prefix) < 8:
        raise RuntimeError(f"Invalid safetensors header response from {url}")
    header_len = struct.unpack("<Q", prefix[:8])[0]
    if header_len <= 0 or header_len > 100 * 1024 * 1024:
        raise RuntimeError(f"Suspicious safetensors header size {header_len} for {url}")
    total_needed = 8 + header_len
    if len(prefix) < total_needed:
        rest = _fetch_bytes(url, hf_token, (len(prefix), total_needed))
        prefix = prefix + rest
    header = json.loads(prefix[8:total_needed].decode("utf-8"))
    return header, total_needed


def _list_hf_siblings(repo_id: str, revision: str, hf_token: str | None) -> list[tuple[str, int]]:
    tok = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=tok)
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    out: list[tuple[str, int]] = []
    for s in sorted(info.siblings or [], key=lambda x: x.rfilename):
        out.append((s.rfilename, int(s.size or 0)))
    return out


def _should_include_drama3_q4_file(filename: str) -> bool:
    if filename in {
        "LICENSE",
        "README.md",
        "chat_template.jinja",
        "config.json",
        "model.safetensors.index.json",
        "quant_stats.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "codec.pth",
    }:
        return True
    return filename.startswith("model-") and filename.endswith(".safetensors")


def _should_include_drama3_fp8_file(filename: str) -> bool:
    if filename in {".gitattributes"}:
        return False
    return True


def _build_moss_plan(
    target_dir: Path,
    revision: str,
    hf_token: str | None,
    source_repo: str | None,
) -> list[DownloadItem]:
    items: list[DownloadItem] = []

    # Custom HuggingFace repo override containing pre-packaged layout, if supplied cleanly
    if source_repo and source_repo.strip() and "+" not in source_repo and source_repo.strip() != DEFAULT_REPOS["moss-tts-v1.5"]:
        repo = source_repo.strip()
        for fname, fsize in _list_hf_siblings(repo, revision, hf_token):
            if fname in {".gitattributes"}:
                continue
            items.append(
                DownloadItem(
                    kind="file",
                    url=_hf_resolve_url(repo, fname, revision),
                    dest_path=target_dir / fname,
                    size_bytes=fsize,
                    label=fname,
                )
            )
        return items

    gguf_repo = "bombman/MOSS-TTS-v1.5-GGUF"
    gguf_sizes = dict(_list_hf_siblings(gguf_repo, "main", hf_token))
    gguf_name = "MOSS_TTS_Q4_K_M.gguf"
    items.append(
        DownloadItem(
            kind="file",
            url=_hf_resolve_url(gguf_repo, gguf_name, "main"),
            dest_path=target_dir / "weights_v15" / "MOSS_TTS_v15_backbone_q4km.gguf",
            size_bytes=gguf_sizes.get(gguf_name, 5048889408),
            label="weights_v15/MOSS_TTS_v15_backbone_q4km.gguf",
        )
    )

    # Audio Tokenizer v1
    tok_repo = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
    tok_sizes = dict(_list_hf_siblings(tok_repo, "main", hf_token))
    for fname in MOSS_TOK_FILES:
        if fname in tok_sizes:
            items.append(
                DownloadItem(
                    kind="file",
                    url=_hf_resolve_url(tok_repo, fname, "main"),
                    dest_path=target_dir / "tokenizer_v1" / fname,
                    size_bytes=tok_sizes[fname],
                    label=f"tokenizer_v1/{fname}",
                )
            )

    # Qwen3 tokenizer files + config from OpenMOSS-Team/MOSS-TTS-v1.5
    base_repo = "OpenMOSS-Team/MOSS-TTS-v1.5"
    base_sizes = dict(_list_hf_siblings(base_repo, revision, hf_token))
    qwen_dir = target_dir / "weights_v15" / "extracted" / "qwen3_backbone"
    for fname in MOSS_QWEN_TOK_FILES:
        if fname in base_sizes:
            items.append(
                DownloadItem(
                    kind="file",
                    url=_hf_resolve_url(base_repo, fname, revision),
                    dest_path=qwen_dir / fname,
                    size_bytes=base_sizes[fname],
                    label=f"qwen3_backbone/{fname}",
                )
            )

    items.append(
        DownloadItem(
            kind="moss_qwen_config",
            url=_hf_resolve_url(base_repo, "config.json", revision),
            dest_path=qwen_dir / "config.json",
            size_bytes=2048,
            label="qwen3_backbone/config.json",
        )
    )

    # Extracted BF16 -> FP16 numpy embeddings & LM heads fetched by exact HTTP byte Range!
    emb_dir = target_dir / "weights_v15" / "extracted" / "embeddings"
    lm_dir = target_dir / "weights_v15" / "extracted" / "lm_heads"
    all_extracted_present = (
        (emb_dir / "embed_tokens.npy").exists()
        and (lm_dir / "lm_head_text.npy").exists()
        and all((emb_dir / f"emb_ext_{i:02d}.npy").exists() for i in range(32))
        and all((lm_dir / f"lm_head_audio_{i:02d}.npy").exists() for i in range(32))
    )
    if not all_extracted_present:
        shard1_url = _hf_resolve_url(base_repo, "model-00001-of-00004.safetensors", revision)
        shard4_url = _hf_resolve_url(base_repo, "model-00004-of-00004.safetensors", revision)
        hdr1, data_start1 = _fetch_safetensors_header(shard1_url, hf_token)
        hdr4, data_start4 = _fetch_safetensors_header(shard4_url, hf_token)

        if "language_model.embed_tokens.weight" in hdr1:
            meta = hdr1["language_model.embed_tokens.weight"]
            b0, b1 = meta["data_offsets"]
            items.append(
                DownloadItem(
                    kind="bf16_slice_to_fp16_npy",
                    url=shard1_url,
                    dest_path=emb_dir / "embed_tokens.npy",
                    size_bytes=int(b1 - b0),
                    range_start=data_start1 + int(b0),
                    range_end=data_start1 + int(b1),
                    shape=tuple(int(x) for x in meta["shape"]),
                    label="embeddings/embed_tokens.npy",
                )
            )

        for i in range(32):
            k = f"emb_ext.{i}.weight"
            if k in hdr4:
                meta = hdr4[k]
                b0, b1 = meta["data_offsets"]
                items.append(
                    DownloadItem(
                        kind="bf16_slice_to_fp16_npy",
                        url=shard4_url,
                        dest_path=emb_dir / f"emb_ext_{i:02d}.npy",
                        size_bytes=int(b1 - b0),
                        range_start=data_start4 + int(b0),
                        range_end=data_start4 + int(b1),
                        shape=tuple(int(x) for x in meta["shape"]),
                        label=f"embeddings/emb_ext_{i:02d}.npy",
                    )
                )

        if "lm_heads.0.weight" in hdr4:
            meta = hdr4["lm_heads.0.weight"]
            b0, b1 = meta["data_offsets"]
            items.append(
                DownloadItem(
                    kind="bf16_slice_to_fp16_npy",
                    url=shard4_url,
                    dest_path=lm_dir / "lm_head_text.npy",
                    size_bytes=int(b1 - b0),
                    range_start=data_start4 + int(b0),
                    range_end=data_start4 + int(b1),
                    shape=tuple(int(x) for x in meta["shape"]),
                    label="lm_heads/lm_head_text.npy",
                )
            )

        for i in range(32):
            k = f"lm_heads.{i + 1}.weight"
            if k in hdr4:
                meta = hdr4[k]
                b0, b1 = meta["data_offsets"]
                items.append(
                    DownloadItem(
                        kind="bf16_slice_to_fp16_npy",
                        url=shard4_url,
                        dest_path=lm_dir / f"lm_head_audio_{i:02d}.npy",
                        size_bytes=int(b1 - b0),
                        range_start=data_start4 + int(b0),
                        range_end=data_start4 + int(b1),
                        shape=tuple(int(x) for x in meta["shape"]),
                        label=f"lm_heads/lm_head_audio_{i:02d}.npy",
                    )
                )

    return items


def build_plan(
    model_id: str,
    target_dir: Path,
    fp8_dir: Path,
    source_repo: str | None = None,
    revision: str = "main",
    hf_token: str | None = None,
) -> list[DownloadItem]:
    rev = (revision or "main").strip() or "main"
    if model_id == "fish-s2-pro":
        repo = (source_repo or DEFAULT_REPOS["fish-s2-pro"]).strip()
        sizes = dict(_list_hf_siblings(repo, rev, hf_token))
        if source_repo and source_repo.strip() != DEFAULT_REPOS["fish-s2-pro"]:
            files = [(f, sz) for f, sz in sizes.items() if f not in {".gitattributes"}]
        else:
            files = [(f, sizes[f]) for f in S2_FILES if f in sizes]
        return [
            DownloadItem(
                kind="file",
                url=_hf_resolve_url(repo, fname, rev),
                dest_path=target_dir / fname,
                size_bytes=fsize,
                label=fname,
            )
            for fname, fsize in files
        ]

    if model_id == "drama-3":
        repo = (source_repo or DEFAULT_REPOS["drama-3"]).strip()
        return [
            DownloadItem(
                kind="file",
                url=_hf_resolve_url(repo, fname, rev),
                dest_path=target_dir / fname,
                size_bytes=fsize,
                label=fname,
            )
            for fname, fsize in _list_hf_siblings(repo, rev, hf_token)
            if _should_include_drama3_fp8_file(fname)
        ]

    if model_id == "drama-3-q4":
        repo = (source_repo or DEFAULT_REPOS["drama-3-q4"]).strip()
        items: list[DownloadItem] = []
        fp8_codec = fp8_dir / "codec.pth"
        for fname, fsize in _list_hf_siblings(repo, rev, hf_token):
            if not _should_include_drama3_q4_file(fname):
                continue
            if fname == "codec.pth" and fp8_codec.exists() and not (target_dir / "codec.pth.part").exists():
                items.append(
                    DownloadItem(
                        kind="symlink",
                        url="",
                        dest_path=target_dir / "codec.pth",
                        size_bytes=0,
                        symlink_target=os.path.relpath(fp8_codec, start=target_dir),
                        label="codec.pth (symlinked to drama3-fp8)",
                    )
                )
                continue
            items.append(
                DownloadItem(
                    kind="file",
                    url=_hf_resolve_url(repo, fname, rev),
                    dest_path=target_dir / fname,
                    size_bytes=fsize,
                    label=fname,
                )
            )
        return items

    if model_id == "moss-tts-v1.5":
        return _build_moss_plan(target_dir, rev, hf_token, source_repo)

    if model_id == "fallback-tts":
        repo = (source_repo or DEFAULT_REPOS["fallback-tts"]).strip()
        sizes = dict(_list_hf_siblings(repo, rev, hf_token))
        if source_repo and source_repo.strip() != DEFAULT_REPOS["fallback-tts"]:
            files = [(f, sz) for f, sz in sizes.items() if f not in {".gitattributes", "pytorch_model.bin"}]
        else:
            files = [(f, sizes[f]) for f in FALLBACK_FILES if f in sizes]
        return [
            DownloadItem(
                kind="file",
                url=_hf_resolve_url(repo, fname, rev),
                dest_path=target_dir / fname,
                size_bytes=fsize,
                label=fname,
            )
            for fname, fsize in files
        ]

    raise ValueError(f"Unsupported model_id '{model_id}'")


def _item_already_complete(item: DownloadItem) -> bool:
    if item.kind == "symlink":
        return item.dest_path.exists()
    if not item.dest_path.exists():
        return False
    if item.kind == "bf16_slice_to_fp16_npy":
        # BF16 (2 bytes) -> FP16 .npy (same payload bytes + npy header)
        return item.dest_path.stat().st_size >= item.size_bytes
    if item.size_bytes > 0:
        return item.dest_path.stat().st_size == item.size_bytes
    return item.dest_path.stat().st_size > 0


def _current_item_bytes(item: DownloadItem) -> int:
    if _item_already_complete(item):
        return item.size_bytes
    part = item.dest_path.with_name(item.dest_path.name + ".part")
    if part.exists():
        sz = part.stat().st_size
        return min(sz, item.size_bytes) if item.size_bytes > 0 else sz
    return 0


def _stream_range_to_part(
    url: str,
    part_path: Path,
    expected_len: int,
    hf_token: str | None,
    remote_base_offset: int,
    remote_end_exclusive: int | None,
    progress_cb,
) -> bool:
    """Stream `[remote_base_offset, remote_end_exclusive)` into `part_path` with HTTP Range resume.

    Returns True if completed cleanly, False if stopped via `_STOP_EVENT`.
    """
    part_path.parent.mkdir(parents=True, exist_ok=True)
    local_offset = part_path.stat().st_size if part_path.exists() else 0

    if expected_len > 0 and local_offset >= expected_len:
        if local_offset > expected_len:
            with part_path.open("r+b") as f:
                f.truncate(expected_len)
        return True

    req_start = remote_base_offset + local_offset
    range_hdr = (
        f"bytes={req_start}-{remote_end_exclusive - 1}"
        if remote_end_exclusive is not None
        else f"bytes={req_start}-"
    )

    extra = {"Range": range_hdr} if (req_start > 0 or remote_end_exclusive is not None) else None
    req = urllib.request.Request(url, headers=_make_headers(hf_token, extra))

    try:
        resp = urllib.request.urlopen(req, context=_build_ssl_context(), timeout=45.0)
    except urllib.error.HTTPError as e:
        if e.code == 416 and expected_len > 0 and local_offset == expected_len:
            return True
        if e.code == 416 and local_offset > 0 and remote_end_exclusive is None:
            part_path.unlink(missing_ok=True)
            return _stream_range_to_part(
                url, part_path, expected_len, hf_token, remote_base_offset, remote_end_exclusive, progress_cb
            )
        raise

    with resp:
        status = getattr(resp, "status", 200)
        if status == 200 and local_offset > 0 and remote_end_exclusive is None:
            # Server ignored Range header; restart clean from byte 0
            local_offset = 0
            mode = "wb"
        elif status == 206 or local_offset > 0:
            mode = "ab"
        else:
            mode = "wb"

        with part_path.open(mode) as out_f:
            while True:
                if _STOP_EVENT.is_set():
                    out_f.flush()
                    return False
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                if remote_end_exclusive is not None and local_offset + len(chunk) > expected_len:
                    chunk = chunk[: max(0, expected_len - local_offset)]
                if not chunk:
                    break
                out_f.write(chunk)
                local_offset += len(chunk)
                progress_cb(len(chunk))
                if remote_end_exclusive is not None and local_offset >= expected_len:
                    break
            out_f.flush()

    if expected_len > 0 and part_path.stat().st_size != expected_len:
        if _STOP_EVENT.is_set():
            return False
        raise IOError(
            f"Incomplete transfer for {part_path.name}: got {part_path.stat().st_size} / {expected_len} bytes"
        )
    return True


def _bf16_raw_to_fp16_npy(raw_part: Path, dest_npy: Path, shape: tuple[int, ...]) -> None:
    """Convert raw BF16 bytes (`uint16` views) to exact float16 `.npy` cleanly without huge RAM spikes."""
    tmp_npy = dest_npy.with_name(dest_npy.name + ".npytmp")
    dest_npy.parent.mkdir(parents=True, exist_ok=True)
    raw_mm = np.memmap(raw_part, dtype=np.uint16, mode="r", shape=shape)
    fp16_out = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float16, shape=shape)
    rows = shape[0]
    block_rows = 4096
    for start in range(0, rows, block_rows):
        end = min(rows, start + block_rows)
        u32 = raw_mm[start:end].astype(np.uint32) << 16
        f32 = u32.view(np.float32)
        fp16_out[start:end] = f32.astype(np.float16)
    fp16_out.flush()
    del fp16_out
    del raw_mm
    os.replace(tmp_npy, dest_npy)
    raw_part.unlink(missing_ok=True)


def run_download(
    model_id: str,
    target_dir: Path,
    fp8_dir: Path,
    source_repo: str | None,
    revision: str,
    hf_token: str | None,
) -> int:
    _install_signal_and_stdin_watcher()
    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / INCOMPLETE_MARKER
    marker.write_text(json.dumps({"model_id": model_id, "started_at": int(time.time())}), encoding="utf-8")

    try:
        items = build_plan(model_id, target_dir, fp8_dir, source_repo=source_repo, revision=revision, hf_token=hf_token)
    except Exception as e:
        _emit("error", code="plan_failed", message=f"Failed resolving model files: {e}")
        return 1

    total_bytes = sum(max(0, it.size_bytes) for it in items)
    already_bytes = sum(_current_item_bytes(it) for it in items)
    remaining_bytes = max(0, total_bytes - already_bytes)

    usage = shutil.disk_usage(target_dir)
    if remaining_bytes > 0 and usage.free < remaining_bytes + DISK_SAFETY_MARGIN_BYTES:
        need_gib = (remaining_bytes + DISK_SAFETY_MARGIN_BYTES) / (1024**3)
        free_gib = usage.free / (1024**3)
        _emit(
            "error",
            code="disk_full",
            message=f"Insufficient free disk space: need ~{need_gib:.2f} GiB (including 0.5 GiB margin), have {free_gib:.2f} GiB free.",
        )
        return 1

    files_total = len(items)
    files_done = sum(1 for it in items if _item_already_complete(it))
    downloaded_bytes = already_bytes
    window_bytes = 0
    last_emit = time.monotonic()
    last_speed_t = last_emit
    speed_bps = 0.0

    _emit(
        "manifest",
        model_id=model_id,
        files_total=files_total,
        files_done=files_done,
        total_bytes=total_bytes,
        downloaded_bytes=downloaded_bytes,
        disk_free_bytes=usage.free,
    )

    def emit_progress(current_label: str, force: bool = False) -> None:
        nonlocal last_emit, last_speed_t, window_bytes, speed_bps
        now = time.monotonic()
        dt_speed = now - last_speed_t
        if dt_speed >= 0.8:
            speed_bps = window_bytes / max(dt_speed, 1e-6)
            window_bytes = 0
            last_speed_t = now
        if force or (now - last_emit) >= 0.35:
            last_emit = now
            _emit(
                "progress",
                model_id=model_id,
                current_file=current_label,
                files_done=files_done,
                files_total=files_total,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
                speed_bps=round(speed_bps, 1),
            )

    try:
        for item in items:
            if _STOP_EVENT.is_set():
                break
            if _item_already_complete(item):
                continue

            emit_progress(item.label or item.dest_path.name, force=True)

            if item.kind == "symlink":
                item.dest_path.parent.mkdir(parents=True, exist_ok=True)
                if item.dest_path.is_symlink() or item.dest_path.exists():
                    item.dest_path.unlink(missing_ok=True)
                os.symlink(item.symlink_target, item.dest_path)
                files_done += 1
                continue

            if item.kind == "moss_qwen_config":
                raw = _fetch_bytes(item.url, hf_token)
                cfg_obj = json.loads(raw.decode("utf-8"))
                lang_cfg = cfg_obj.get("language_config", cfg_obj)
                lang_cfg.setdefault("torch_dtype", "bfloat16")
                item.dest_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_cfg = item.dest_path.with_name(item.dest_path.name + ".tmp")
                tmp_cfg.write_text(json.dumps(lang_cfg, indent=2), encoding="utf-8")
                os.replace(tmp_cfg, item.dest_path)
                downloaded_bytes += item.size_bytes
                files_done += 1
                continue

            part_path = item.dest_path.with_name(item.dest_path.name + ".part")

            def _on_chunk(n: int) -> None:
                nonlocal downloaded_bytes, window_bytes
                downloaded_bytes += n
                window_bytes += n
                emit_progress(item.label or item.dest_path.name, force=False)

            remote_end = item.range_end if item.kind == "bf16_slice_to_fp16_npy" else None
            ok = _stream_range_to_part(
                url=item.url,
                part_path=part_path,
                expected_len=item.size_bytes,
                hf_token=hf_token,
                remote_base_offset=item.range_start,
                remote_end_exclusive=remote_end,
                progress_cb=_on_chunk,
            )
            if not ok or _STOP_EVENT.is_set():
                emit_progress(item.label or item.dest_path.name, force=True)
                _emit(
                    "paused",
                    model_id=model_id,
                    current_file=item.label or item.dest_path.name,
                    files_done=files_done,
                    files_total=files_total,
                    downloaded_bytes=downloaded_bytes,
                    total_bytes=total_bytes,
                )
                return 0

            if item.kind == "bf16_slice_to_fp16_npy":
                _bf16_raw_to_fp16_npy(part_path, item.dest_path, item.shape)
            else:
                item.dest_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(part_path, item.dest_path)

            files_done += 1
            emit_progress(item.label or item.dest_path.name, force=True)

        if _STOP_EVENT.is_set():
            _emit(
                "paused",
                model_id=model_id,
                files_done=files_done,
                files_total=files_total,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
            )
            return 0

        marker.unlink(missing_ok=True)
        _emit(
            "completed",
            model_id=model_id,
            files_done=files_total,
            files_total=files_total,
            downloaded_bytes=total_bytes,
            total_bytes=total_bytes,
        )
        return 0
    except Exception as e:
        _emit(
            "error",
            code="download_failed",
            message=str(e),
            files_done=files_done,
            files_total=files_total,
            downloaded_bytes=downloaded_bytes,
            total_bytes=total_bytes,
        )
        return 1


def clean_partial(target_dir: Path) -> None:
    if not target_dir.exists():
        return
    (target_dir / INCOMPLETE_MARKER).unlink(missing_ok=True)
    for pat in ("*.part", "*.tmp", "*.npytmp"):
        for p in target_dir.rglob(pat):
            p.unlink(missing_ok=True)


def clean_all(target_dir: Path) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description="Drama3 Studio resumable model downloader")
    ap.add_argument("--action", choices=["plan", "download", "clean-partial", "clean-all"], required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--fp8-dir", default="")
    ap.add_argument("--source-repo", default="")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--hf-token", default="")
    args = ap.parse_args()

    target_dir = Path(args.target_dir).resolve()
    fp8_dir = Path(args.fp8_dir).resolve() if args.fp8_dir else (target_dir.parent / "drama3-fp8")

    if args.action == "clean-partial":
        clean_partial(target_dir)
        _emit("cleaned_partial", model_id=args.model_id)
        return 0

    if args.action == "clean-all":
        clean_all(target_dir)
        _emit("cleaned_all", model_id=args.model_id)
        return 0

    if args.action == "plan":
        items = build_plan(
            args.model_id,
            target_dir,
            fp8_dir,
            source_repo=args.source_repo or None,
            revision=args.revision,
            hf_token=args.hf_token or None,
        )
        total = sum(max(0, it.size_bytes) for it in items)
        partial = sum(_current_item_bytes(it) for it in items)
        _emit(
            "plan",
            model_id=args.model_id,
            files_total=len(items),
            total_bytes=total,
            downloaded_bytes=partial,
            files=[{"label": it.label, "size_bytes": it.size_bytes, "kind": it.kind} for it in items],
        )
        return 0

    return run_download(
        model_id=args.model_id,
        target_dir=target_dir,
        fp8_dir=fp8_dir,
        source_repo=args.source_repo or None,
        revision=args.revision,
        hf_token=args.hf_token or None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
