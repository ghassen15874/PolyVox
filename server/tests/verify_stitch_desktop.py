#!/usr/bin/env python3
"""End-to-end live verification for Google Stitch UI + Native Tauri 2 Desktop + Multilingual Support."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
DESKTOP_BIN = REPO_ROOT / "server" / "target" / "debug" / "desktop"
DATA_DIR = REPO_ROOT / "data" / "stitch_desktop_verify"
SHOT_DIR = REPO_ROOT / "server" / "screenshots"
ARTIFACT_DIR = Path("/home/kali/.gemini/antigravity/brain/3ded215e-289e-4fed-80dc-57c1dffc980d")


def make_test_wav(duration_s: float = 1.0, sample_rate: int = 44100, freq_hz: float = 220.0) -> bytes:
    buf = io.BytesIO()
    n_samples = int(duration_s * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000.0 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def encode_multipart(fields: dict[str, str], files: dict[str, tuple[str, str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----Drama3Boundary{uuid.uuid4().hex}"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        body.extend(v.encode("utf-8"))
        body.extend(b"\r\n")
    for k, (fname, ctype, raw) in files.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'.encode())
        body.extend(f"Content-Type: {ctype}\r\n\r\n".encode())
        body.extend(raw)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def http_req(
    url: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        content_type = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def wait_for_health(base: str, timeout: float = 25.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            c, raw = http_req(f"{base}/health", timeout=2.0)
            if c == 200:
                return json.loads(raw)
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("Embedded API inside desktop app failed to become healthy")


def find_desktop_window(env: dict[str, str], timeout: float = 25.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = subprocess.run(
            ["xdotool", "search", "--onlyvisible", "--name", "^Drama3 Studio$"],
            env=env,
            capture_output=True,
            text=True,
        )
        ids = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if ids:
            return ids[-1]
        time.sleep(0.3)
    raise RuntimeError("Native Drama3 Studio X11 window did not appear")


def xdo(env: dict[str, str], *args: str) -> None:
    subprocess.run(["xdotool", *args], env=env, check=True)


def get_window_origin(env: dict[str, str], win_id: str) -> tuple[int, int]:
    res = subprocess.run(["xwininfo", "-id", win_id], env=env, capture_output=True, text=True, check=True)
    ax, ay = 0, 0
    for line in res.stdout.splitlines():
        s = line.strip()
        if s.startswith("Absolute upper-left X:"):
            ax = int(s.split(":", 1)[1].strip())
        elif s.startswith("Absolute upper-left Y:"):
            ay = int(s.split(":", 1)[1].strip())
    return ax, ay


def click_in_window(env: dict[str, str], win_id: str, rel_x: int, rel_y: int) -> None:
    wx, wy = get_window_origin(env, win_id)
    xdo(env, "mousemove", "--sync", str(wx + rel_x), str(wy + rel_y), "click", "1")


def capture_window(env: dict[str, str], win_id: str, out_name: str) -> Path:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SHOT_DIR / out_name
    subprocess.run(["import", "-window", win_id, str(out_path)], env=env, check=True)
    shutil.copy2(out_path, ARTIFACT_DIR / out_name)
    return out_path


def main() -> int:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0.0")
    env["DRAMA3_BIND"] = "127.0.0.1:8765"
    env["DRAMA3_DATA_DIR"] = str(DATA_DIR)

    desktop_log = open(DATA_DIR / "desktop.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(DESKTOP_BIN)], env=env, stdout=desktop_log, stderr=subprocess.STDOUT, text=True)

    results: dict[str, Any] = {"checks": {}, "screenshots": []}
    base = "http://127.0.0.1:8765"

    try:
        h0 = wait_for_health(base, timeout=30.0)
        assert h0["status"] == "ready"
        win_id = find_desktop_window(env, timeout=25.0)
        xdo(env, "windowsize", win_id, "1440", "900")
        xdo(env, "windowactivate", "--sync", win_id)
        time.sleep(2.5)

        h_warm = wait_for_health(base, timeout=30.0)
        worker_pid = h_warm.get("worker_pid")
        assert h_warm["worker_alive"] is True and worker_pid, f"Expected live worker: {h_warm}"
        results["checks"]["desktop_launched"] = {"window_id": win_id, "worker_pid": worker_pid}

        # Populate realistic multilingual voice + character + completed job in DB so screenshots show real live API state
        wav_bytes = make_test_wav(duration_s=1.0)
        body, ct = encode_multipart(
            {
                "voice_name": "Nadia Storytelling",
                "ref_text": "مرحباً بكم في هذا العرض التجريبي لصناعة الأصوات.",
                "consent_attested": "true",
                "owner_type": "public_domain",
                "rights_holder": "Stitch Verification",
                "language": "auto",
                "style_tags": "warm,narrative,bilingual",
                "description": "Clean multilingual narrative voice profile",
            },
            {"audio_file": ("nadia_ref.wav", "audio/wav", wav_bytes)},
        )
        c, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 201, (c, raw)
        vid = json.loads(raw)["id"]

        c, raw = http_req(
            f"{base}/v1/characters",
            method="POST",
            json_body={
                "name": "Nadia (نادية)",
                "description": "Bilingual narrator character linked to reference voice",
                "voice_profile_id": vid,
                "language": "auto",
                "default_instructions": "[هادئ] بصوت واضح ودافئ.",
                "settings": {"temperature": 0.85, "top_p": 0.9, "max_new_frames": 18},
                "avatar_color": "#603CE2",
            },
        )
        assert c == 201, (c, raw)
        cid = json.loads(raw)["id"]

        # Trigger one real bilingual GPU job through the API so Generation History + Dashboard reflect real data
        c, raw = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            json_body={
                "model": "drama-3",
                "character_id": cid,
                "language": "auto",
                "input": "[هادئ] مرحباً! Welcome to Drama3 Studio.",
                "async": True,
                "max_new_frames": 18,
                "seed": 42,
            },
        )
        assert c in (200, 202), (c, raw)
        job_id = json.loads(raw)["job_id"]
        deadline = time.time() + 180.0
        while time.time() < deadline:
            cj, raw_j = http_req(f"{base}/v1/jobs/{job_id}")
            assert cj == 200
            jobj = json.loads(raw_j)
            if jobj["status"] == "completed":
                break
            if jobj["status"] == "failed":
                raise RuntimeError(f"Desktop speech job failed: {jobj}")
            time.sleep(0.8)
        jres = jobj.get("result") or {}
        results["checks"]["live_job"] = {
            "id": job_id,
            "status": jobj["status"],
            "generated_frames": jobj.get("generated_frames") or jres.get("generated_frames"),
            "duration_s": jobj.get("duration_s") or jres.get("duration_s"),
        }

        # Refresh Dashboard to reflect created voice/character/job (top nav item 0: y=90, wait 6s for poll or click)
        time.sleep(5.5)
        xdo(env, "windowactivate", "--sync", win_id)
        click_in_window(env, win_id, 110, 90)
        time.sleep(0.8)
        results["screenshots"].append(str(capture_window(env, win_id, "stitch_01_dashboard.png")))

        # Navigate across all Stitch views in 240px sidebar (x=110, y=130, 170, 210, 250, 290, 330, 370)
        views = [
            ("stitch_02_generate_audio.png", 130),
            ("stitch_03_voice_library.png", 170),
            ("stitch_04_voice_cloning.png", 210),
            ("stitch_05_characters.png", 250),
            ("stitch_06_studio_dialogue.png", 290),
            ("stitch_07_history.png", 330),
            ("stitch_08_settings.png", 370),
        ]
        for fname, y in views:
            click_in_window(env, win_id, 110, y)
            time.sleep(0.8)
            results["screenshots"].append(str(capture_window(env, win_id, fname)))

        # Test Arabic RTL locale toggle in Topbar (`عربي` button around x=1332, y=26) -> verify RTL mirrored layout!
        click_in_window(env, win_id, 1332, 26)
        time.sleep(0.7)
        # In RTL mode the sidebar moves to the right edge (x=1320); click Generate Audio (y=130)
        click_in_window(env, win_id, 1320, 130)
        time.sleep(0.7)
        results["screenshots"].append(str(capture_window(env, win_id, "stitch_09_arabic_rtl_generate.png")))

        # Test French locale toggle: in Arabic RTL topbar, justify-between mirrors the locale group to the top-left (`FR` is ~x=74, y=26)
        click_in_window(env, win_id, 74, 26)
        time.sleep(0.6)
        results["screenshots"].append(str(capture_window(env, win_id, "stitch_10_french_ui.png")))

        # Reset UI back to EN (in LTR topbar, EN is ~x=1305, y=26) so localStorage stays clean English default
        click_in_window(env, win_id, 1305, 26)
        time.sleep(0.4)

        # Clean window close verification
        xdo(env, "windowclose", win_id)
        rc = proc.wait(timeout=20)
        assert rc == 0, f"Expected exit 0 on windowclose, got {rc}"
        results["checks"]["window_close_returncode"] = rc

        time.sleep(1.0)
        api_down = False
        try:
            http_req(f"{base}/health", timeout=1.5)
        except Exception:
            api_down = True
        assert api_down, "Embedded API still reachable after window close!"
        results["checks"]["embedded_api_stopped_on_close"] = True

        pg = subprocess.run(["pgrep", "-af", "[e]ngine_host.worker"], capture_output=True, text=True)
        assert pg.returncode != 0, f"Orphan worker left running: {pg.stdout}"
        results["checks"]["zero_orphan_workers_on_close"] = True
        print("[PASS] Stitch Desktop verification completed cleanly with all 10 screenshots!")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        desktop_log.close()

    out_json = REPO_ROOT / "server" / "tests" / "stitch_desktop_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
