"""End-to-end live verification for Phase 2A Native Tauri 2 Desktop Application (DISPLAY=:0.0)."""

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
DATA_DIR = REPO_ROOT / "data" / "phase2a_desktop_verify"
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
        data = json.dumps(json_body).encode("utf-8")
        content_type = "application/json"
    req = urllib.request.Request(url, data=data, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def wait_for_health(base: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            c, raw = http_req(f"{base}/health", timeout=2.0)
            if c == 200:
                return json.loads(raw)
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Embedded API inside desktop app failed to become healthy")


def find_desktop_window(env: dict[str, str], timeout: float = 20.0) -> str:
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


def xdo_window(env: dict[str, str], *args: str) -> None:
    subprocess.run(["xdotool", *args], env=env, check=True)


def capture_window(env: dict[str, str], win_id: str, out_name: str) -> Path:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SHOT_DIR / out_name
    subprocess.run(["import", "-window", win_id, str(out_path)], env=env, check=True)
    shutil.copy2(out_path, ARTIFACT_DIR / out_name)
    return out_path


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
    xdo_window(env, "mousemove", "--sync", str(wx + rel_x), str(wy + rel_y), "click", "1")


def main() -> int:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0.0")
    env["DRAMA3_BIND"] = "127.0.0.1:8765"
    env["DRAMA3_DATA_DIR"] = str(DATA_DIR)

    desktop_log = open(DATA_DIR / "desktop.log", "w")
    proc = subprocess.Popen([str(DESKTOP_BIN)], env=env, stdout=desktop_log, stderr=subprocess.STDOUT, text=True)

    results: dict[str, Any] = {"checks": {}, "screenshots": []}
    base = "http://127.0.0.1:8765"

    try:
        # 1. Confirm desktop embeds/launches Axum API + native window
        h0 = wait_for_health(base, timeout=25.0)
        assert h0["status"] == "ready"
        win_id = find_desktop_window(env, timeout=25.0)
        xdo_window(env, "windowsize", win_id, "1240", "820")
        xdo_window(env, "windowactivate", "--sync", win_id)
        time.sleep(2.2)  # Allow WebKitGTK initial render + /v1/models load

        h_warm = wait_for_health(base, timeout=30.0)
        worker_pid = h_warm.get("worker_pid")
        assert h_warm["worker_alive"] is True and worker_pid, f"Expected live worker spawned by desktop: {h_warm}"
        results["checks"]["desktop_launched"] = {"window_id": win_id, "worker_pid": worker_pid}

        # Create cloned voice + linked character (with max_new_frames=12) via desktop-owned local API
        wav_bytes = make_test_wav(duration_s=1.0)
        body, ct = encode_multipart(
            {
                "voice_name": "Studio Narrator",
                "ref_text": "Hello world!",
                "consent_attested": "true",
                "owner_type": "public_domain",
                "rights_holder": "Phase 2A Verification",
                "style_tags": "warm,studio",
                "description": "Verification cloned voice for Drama3 Studio",
            },
            {"audio_file": ("studio_ref.wav", "audio/wav", wav_bytes)},
        )
        c, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 201, (c, raw)
        voice_obj = json.loads(raw)
        vid = voice_obj["id"]

        c, raw = http_req(
            f"{base}/v1/characters",
            method="POST",
            json_body={
                "name": "Mira Vance",
                "description": "Studio lead character linked to cloned voice",
                "voice_profile_id": vid,
                "language": "en",
                "default_instructions": "[calm]",
                "settings": {"temperature": 0.85, "top_p": 0.9, "max_new_frames": 12},
                "avatar_color": "#0EA5E9",
            },
        )
        assert c == 201, (c, raw)
        char_obj = json.loads(raw)
        cid = char_obj["id"]

        # Navigate via real XTEST pointer clicks inside the active desktop window!
        xdo_window(env, "windowactivate", "--sync", win_id)
        time.sleep(0.3)

        # 1. Voices tab (x=38, y=146)
        click_in_window(env, win_id, 38, 146)
        time.sleep(1.2)
        p2 = capture_window(env, win_id, "phase2a_voices.png")
        results["screenshots"].append(str(p2))

        # Open "+ Clone New Voice" modal (x=1140, y=94) to verify dark <select> contrast, then close via Close button
        click_in_window(env, win_id, 1140, 94)
        time.sleep(0.6)
        p_modal = capture_window(env, win_id, "phase2a_clone_modal.png")
        results["screenshots"].append(str(p_modal))
        click_in_window(env, win_id, 875, 92)  # Close modal button top-right inside centered modal
        time.sleep(0.5)

        # 2. Characters tab (x=38, y=194)
        click_in_window(env, win_id, 38, 194)
        time.sleep(1.2)
        p3 = capture_window(env, win_id, "phase2a_characters.png")
        results["screenshots"].append(str(p3))

        # Click "Speak" on the first character card ("Mira Vance", x=255, y=385) -> jumps cleanly to Studio preselected to Character!
        click_in_window(env, win_id, 255, 385)
        time.sleep(0.8)

        # Trigger live generation cleanly from Studio UI using Character defaults (max_new_frames=12 -> fast) via XTEST Ctrl+Return!
        click_in_window(env, win_id, 700, 300)
        time.sleep(0.2)
        xdo_window(env, "key", "ctrl+Return")

        ui_job_id = None
        deadline = time.time() + 180.0
        while time.time() < deadline:
            cj, raw_j = http_req(f"{base}/v1/jobs?limit=5")
            assert cj == 200
            jlist = json.loads(raw_j)["jobs"]
            if jlist:
                ui_job_id = jlist[0]["id"]
                if jlist[0]["status"] == "completed":
                    break
                if jlist[0]["status"] == "failed":
                    raise RuntimeError(f"UI-triggered speech job failed: {jlist[0]}")
            time.sleep(0.5)
        assert ui_job_id is not None, "UI Ctrl+Return did not trigger a live POST /v1/audio/speech job!"
        results["checks"]["ui_triggered_speech_job_id"] = ui_job_id
        results["checks"]["desktop_backend_workflows"] = {
            "cloned_voice_id": vid,
            "character_id": cid,
            "ui_speech_job_id": ui_job_id,
            "generated_frames": jlist[0].get("generated_frames"),
        }
        time.sleep(1.2)
        p4 = capture_window(env, win_id, "phase2a_studio.png")
        results["screenshots"].append(str(p4))

        # 3. Home/Dashboard tab (x=38, y=97) + Refresh Status (x=1160, y=94)
        click_in_window(env, win_id, 38, 97)
        time.sleep(0.5)
        click_in_window(env, win_id, 1160, 94)
        time.sleep(1.2)
        p1 = capture_window(env, win_id, "phase2a_dashboard.png")
        results["screenshots"].append(str(p1))

        # Verify GUI window close cleans up embedded backend + Python worker cleanly!
        xdo_window(env, "windowclose", win_id)
        rc = proc.wait(timeout=20)
        assert rc == 0, f"Expected desktop process exit 0 on windowclose, got {rc}"
        results["checks"]["window_close_returncode"] = rc

        time.sleep(1.0)
        # Confirm 127.0.0.1:8765 is offline
        api_down = False
        try:
            http_req(f"{base}/health", timeout=1.5)
        except Exception:
            api_down = True
        assert api_down, "Embedded API remained reachable after desktop close!"
        results["checks"]["embedded_api_stopped_on_close"] = True

        # Confirm zero lingering python worker processes
        pg = subprocess.run(["pgrep", "-af", "[e]ngine_host.worker"], capture_output=True, text=True)
        assert pg.returncode != 0, f"Orphan python worker remained after desktop close: {pg.stdout}"
        results["checks"]["zero_orphan_workers_on_close"] = True
        print("[PASS] Native Tauri 2 app launched, ran live workflows, captured 4 screenshots, and cleaned up worker & API cleanly on close!")

    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        desktop_log.close()

    out_json = REPO_ROOT / "server" / "tests" / "phase2a_desktop_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
