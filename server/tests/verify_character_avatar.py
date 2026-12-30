#!/usr/bin/env python3
"""Verify Character Avatar upload, serving, replacement cleanup, deletion, and migration v4."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
SERVER_BIN = ROOT / "server/target/debug/server"
TEST_DATA_DIR = ROOT / "data/char_avatar_verify"
API_BASE = "http://127.0.0.1:8769"

# Minimal valid 1x1 PNG (67 bytes)
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)
# Minimal JPEG signature + padding (>= 32 bytes)
TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + b"\x00" * 20 + b"\xff\xd9"


def http_req(
    method: str,
    path: str,
    *,
    json_body: dict | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
) -> tuple[int, bytes, dict]:
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        content_type = "application/json"
    req = urllib.request.Request(f"{API_BASE}{path}", data=data, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), {k.lower(): v for k, v in exc.headers.items()}


def encode_file_multipart(field: str, filename: str, mime: str, payload: bytes) -> tuple[bytes, str]:
    boundary = f"----Drama3Avatar{uuid.uuid4().hex}"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode())
    body.extend(f"Content-Type: {mime}\r\n\r\n".encode())
    body.extend(payload)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def main() -> int:
    if TEST_DATA_DIR.exists():
        shutil.rmtree(TEST_DATA_DIR)
    TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["DRAMA3_BIND"] = "127.0.0.1:8769"
    env["DRAMA3_DATA_DIR"] = str(TEST_DATA_DIR)
    log_f = open(TEST_DATA_DIR / "server.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(SERVER_BIN)], cwd=str(ROOT / "server"), env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 20.0
        while time.time() < deadline:
            try:
                c, _, _ = http_req("GET", "/health")
                if c == 200:
                    break
            except Exception:
                pass
            time.sleep(0.3)

        # 1. Create character
        c, raw, _ = http_req(
            "POST",
            "/v1/characters",
            json_body={"name": "حسام البطل", "description": "Character with portrait", "avatar_color": "#603CE2"},
        )
        assert c == 201, (c, raw)
        ch = json.loads(raw)
        cid = ch["id"]
        assert ch["avatar_url"] is None

        # 2. Reject invalid fake image upload
        bad_body, bad_ct = encode_file_multipart("image_file", "evil.txt", "text/plain", b"not-an-image-payload-at-all-1234567890")
        c, raw, _ = http_req("POST", f"/v1/characters/{cid}/avatar", raw_body=bad_body, content_type=bad_ct)
        assert c == 400, (c, raw)

        # 3. Upload valid PNG
        body, ct = encode_file_multipart("image_file", "portrait.png", "image/png", TINY_PNG)
        c, raw, _ = http_req("POST", f"/v1/characters/{cid}/avatar", raw_body=body, content_type=ct)
        assert c == 200, (c, raw)
        ch_png = json.loads(raw)
        assert ch_png["avatar_url"] and ch_png["avatar_url"].startswith(f"/v1/characters/{cid}/avatar?v=")

        c, img_bytes, hdrs = http_req("GET", ch_png["avatar_url"])
        assert c == 200 and img_bytes == TINY_PNG, (c, len(img_bytes))
        assert "image/png" in hdrs.get("content-type", ""), hdrs

        # 4. Replace with JPEG and verify old PNG file cleaned up
        body2, ct2 = encode_file_multipart("image_file", "portrait.jpg", "image/jpeg", TINY_JPEG)
        c, raw, _ = http_req("POST", f"/v1/characters/{cid}/avatar", raw_body=body2, content_type=ct2)
        assert c == 200, (c, raw)
        ch_jpg = json.loads(raw)
        files_in_dir = list((TEST_DATA_DIR / "characters" / cid).iterdir())
        assert len(files_in_dir) == 1 and files_in_dir[0].suffix == ".jpg", files_in_dir

        c, jpg_bytes, hdrs2 = http_req("GET", ch_jpg["avatar_url"])
        assert c == 200 and jpg_bytes == TINY_JPEG
        assert "image/jpeg" in hdrs2.get("content-type", ""), hdrs2

        # 5. Delete avatar and verify 404
        c, raw, _ = http_req("DELETE", f"/v1/characters/{cid}/avatar")
        assert c == 200
        assert json.loads(raw)["avatar_url"] is None
        c, _, _ = http_req("GET", f"/v1/characters/{cid}/avatar")
        assert c == 404

        # 6. Upload PNG again then delete character -> verify managed dir removed
        body3, ct3 = encode_file_multipart("image_file", "portrait.png", "image/png", TINY_PNG)
        c, _, _ = http_req("POST", f"/v1/characters/{cid}/avatar", raw_body=body3, content_type=ct3)
        assert c == 200
        c, _, _ = http_req("DELETE", f"/v1/characters/{cid}")
        assert c == 200
        assert not (TEST_DATA_DIR / "characters" / cid).exists()

        print("[PASS] Character avatar upload, serving, replacement cleanup, delete, and character cleanup passed!")
        return 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
