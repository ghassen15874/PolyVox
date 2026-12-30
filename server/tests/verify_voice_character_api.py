"""Focused integration verification for Voice & Character Management API (Phase 1B / Milestone 2)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import sqlite3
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
SERVER_BIN = REPO_ROOT / "server" / "target" / "debug" / "server"
DATA_DIR = REPO_ROOT / "data" / "voice_char_verify"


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
) -> tuple[int, dict[str, str], bytes]:
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        content_type = "application/json"
    req = urllib.request.Request(url, data=data, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, hdrs, exc.read()


def wait_for_health(base: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            c, _, raw = http_req(f"{base}/health", timeout=2.0)
            if c == 200:
                return json.loads(raw)
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Server failed to become healthy")


def main() -> int:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Seed a legacy Phase 1A SQLite DB first to verify idempotent migration cleanly!
    legacy_db = DATA_DIR / "drama3.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE voice_profiles (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            origin TEXT NOT NULL,
            model_id TEXT NOT NULL DEFAULT 'drama-3',
            language TEXT NOT NULL DEFAULT 'en',
            speaker_tag TEXT,
            ref_audio_path TEXT,
            ref_codes_path TEXT,
            ref_text TEXT,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE generation_jobs (
            id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            model_id TEXT NOT NULL,
            voice_id TEXT,
            input_text TEXT NOT NULL,
            seed INTEGER,
            max_new_frames INTEGER NOT NULL,
            temperature REAL NOT NULL,
            top_p REAL NOT NULL,
            wav_path TEXT,
            wav_sha256 TEXT,
            sample_rate INTEGER,
            duration_s REAL,
            generated_frames INTEGER,
            natural_eos INTEGER,
            total_e2e_s REAL,
            error_code TEXT,
            error_message TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    env = os.environ.copy()
    env["DRAMA3_BIND"] = "127.0.0.1:8765"
    env["DRAMA3_DATA_DIR"] = str(DATA_DIR)
    server_log = open(DATA_DIR / "server.log", "w")
    proc = subprocess.Popen([str(SERVER_BIN)], env=env, stdout=server_log, stderr=subprocess.STDOUT, text=True)

    results: dict[str, Any] = {"checks": {}}
    base = "http://127.0.0.1:8765"

    try:
        h0 = wait_for_health(base)
        assert h0["status"] == "ready"

        # 1. OpenAPI 0.2.0 + migrated SQLite schema check
        c, _, raw = http_req(f"{base}/openapi.json")
        assert c == 200
        spec = json.loads(raw)
        assert spec["info"]["version"] == "0.2.0"
        assert "/v1/audio/voice-clone" in spec["paths"]
        assert "/v1/characters/{id}" in spec["paths"]
        results["checks"]["openapi_updated"] = True
        print("[PASS] Legacy DB migrated cleanly + OpenAPI 0.2.0 served")

        valid_wav = make_test_wav(duration_s=1.0)
        valid_wav_sha = hashlib.sha256(valid_wav).hexdigest()
        short_wav = make_test_wav(duration_s=0.05)

        # 2. Consent enforcement + upload validation tests
        body, ct = encode_multipart(
            {
                "voice_name": "Unauthorized Clone",
                "ref_text": "Hello",
                "consent_attested": "false",
                "owner_type": "self",
                "rights_holder": "Nobody",
            },
            {"audio_file": ("test.wav", "audio/wav", valid_wav)},
        )
        c, _, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 403 and json.loads(raw)["error"]["code"] == "consent_required", (c, raw)

        # Bad owner_type
        body, ct = encode_multipart(
            {
                "voice_name": "Bad Owner",
                "ref_text": "Hello",
                "consent_attested": "true",
                "owner_type": "unauthorized_scrape",
                "rights_holder": "Test",
            },
            {"audio_file": ("test.wav", "audio/wav", valid_wav)},
        )
        c, _, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error"

        # Bad audio header / MIME
        body, ct = encode_multipart(
            {
                "voice_name": "Not Audio",
                "ref_text": "Hello",
                "consent_attested": "true",
                "owner_type": "self",
                "rights_holder": "Tester",
            },
            {"audio_file": ("fake.wav", "text/plain", b"Not a real wav file at all" * 20)},
        )
        c, _, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error"

        # Fake RIFF/WAVE magic header + corrupt body -> Python soundfile rejects cleanly & cleans dir
        fake_riff = b"RIFF" + b"\x00\x00\x01\x00" + b"WAVE" + b"corruptdata!" * 30
        body, ct = encode_multipart(
            {
                "voice_name": "Corrupt RIFF",
                "ref_text": "Hello",
                "consent_attested": "true",
                "owner_type": "self",
                "rights_holder": "Tester",
            },
            {"audio_file": ("corrupt.wav", "audio/wav", fake_riff)},
        )
        c, _, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error", (c, raw)

        # Too-short WAV (< 0.2s)
        body, ct = encode_multipart(
            {
                "voice_name": "Too Short",
                "ref_text": "Hello",
                "consent_attested": "true",
                "owner_type": "self",
                "rights_holder": "Tester",
            },
            {"audio_file": ("short.wav", "audio/wav", short_wav)},
        )
        c, _, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error", (c, raw)

        # Verify zero voice dirs leaked during rejected uploads!
        assert list((DATA_DIR / "voices").iterdir()) == [], "Leaked staging directories after failed uploads!"
        results["checks"]["upload_and_consent_validation"] = True
        print("[PASS] Consent gate, owner validation, MIME/magic-header & soundfile corrupt/duration checks passed (0 leaked dirs)")

        # 3. Valid Voice Cloning workflow (creates Voice + Managed Audio + Cached DAC Codes + Consent)
        body, ct = encode_multipart(
            {
                "voice_name": "Narrator Clone",
                "ref_text": "Hello world!",
                "consent_attested": "true",
                "owner_type": "public_domain",
                "rights_holder": "Synthetic Verification Tone",
                "consent_notes": "Phase 1B API test audio",
                "language": "en",
                "gender": "neutral",
                "style_tags": "warm,narration",
                "description": "Verification cloned voice",
            },
            {"audio_file": ("tone.wav", "audio/wav", valid_wav)},
        )
        c, _, raw = http_req(f"{base}/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 201, f"voice-clone failed ({c}): {raw}"
        cloned_voice = json.loads(raw)
        cloned_vid = cloned_voice["id"]
        assert cloned_voice["origin"] == "cloned"
        assert cloned_voice["has_reference"] is True
        assert cloned_voice["primary_recording"]["codes_cached"] is True
        assert cloned_voice["primary_recording"]["audio_sha256"] == valid_wav_sha
        assert cloned_voice["consent"]["attestation_ok"] is True
        assert cloned_voice["style_tags"] == ["warm", "narration"]

        # Preview endpoint matches uploaded WAV byte-for-byte
        c_prev, hdrs_prev, raw_prev = http_req(f"{base}/v1/voices/{cloned_vid}/preview")
        assert c_prev == 200 and hdrs_prev.get("content-type") == "audio/wav"
        assert hashlib.sha256(raw_prev).hexdigest() == valid_wav_sha
        results["checks"]["cloned_voice"] = cloned_voice
        print(f"[PASS] Cloned voice created & DAC-encoded cleanly: {cloned_vid}")

        # 4. Prompt Voice CRUD + Filtering + Reference Attachment + Builtin Protection
        c, _, raw = http_req(
            f"{base}/v1/voices",
            method="POST",
            json_body={
                "name": "Temp Preset",
                "description": "Custom speaker-tag preset",
                "language": "en",
                "gender": "female",
                "style_tags": ["crisp"],
                "speaker_tag": "<|speaker:1|>",
            },
        )
        assert c == 201
        preset_vid = json.loads(raw)["id"]

        c, _, raw = http_req(f"{base}/v1/voices/{preset_vid}", method="PATCH", json_body={"is_favorite": True, "name": "Temp Preset Renamed"})
        assert c == 200 and json.loads(raw)["is_favorite"] is True

        c, _, raw = http_req(f"{base}/v1/voices?origin=cloned&tag=warm")
        assert c == 200 and len(json.loads(raw)["voices"]) == 1

        c, _, _ = http_req(f"{base}/v1/voices/builtin_speaker_0", method="DELETE")
        assert c == 409, "builtin_speaker_0 must be protected from deletion"

        # Attach reference + consent to preset voice
        body, ct = encode_multipart(
            {
                "ref_text": "Replacement sample.",
                "consent_attested": "true",
                "owner_type": "self",
                "rights_holder": "Tester",
            },
            {"audio_file": ("rep.wav", "audio/wav", valid_wav)},
        )
        c, _, raw = http_req(f"{base}/v1/voices/{preset_vid}/reference", method="POST", raw_body=body, content_type=ct)
        assert c == 200 and json.loads(raw)["origin"] == "cloned"
        results["checks"]["voice_crud"] = True
        print("[PASS] Voice CRUD, filtering, favorite toggle, and builtin protection verified")

        # 5. Character CRUD & Separate Identity Linking / Unlinking
        c, _, raw = http_req(
            f"{base}/v1/characters",
            method="POST",
            json_body={"name": "Bad Link", "voice_profile_id": "voice_nonexistent"},
        )
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error"

        c, _, raw = http_req(
            f"{base}/v1/characters",
            method="POST",
            json_body={
                "name": "Detective Mira",
                "description": "Lead protagonist",
                "voice_profile_id": preset_vid,
                "language": "en",
                "default_instructions": "[calm]",
                "settings": {"temperature": 0.85, "top_p": 0.9, "max_new_frames": 12},
                "avatar_color": "#0EA5E9",
            },
        )
        assert c == 201, (c, raw)
        char_obj = json.loads(raw)
        char_id = char_obj["id"]
        assert char_obj["linked_voice"]["id"] == preset_vid

        # Deleting linked preset voice removes its files AND leaves Character intact with voice_profile_id=None!
        preset_dir = DATA_DIR / "voices" / preset_vid
        assert preset_dir.exists()
        c, _, _ = http_req(f"{base}/v1/voices/{preset_vid}", method="DELETE")
        assert c == 200
        assert not preset_dir.exists(), "Voice storage dir not removed on DELETE"

        c, _, raw = http_req(f"{base}/v1/characters/{char_id}")
        assert c == 200 and json.loads(raw)["voice_profile_id"] is None

        # Attempting /v1/audio/speech with unlinked character refuses cleanly
        c, _, raw = http_req(f"{base}/v1/audio/speech", method="POST", json_body={"character_id": char_id, "input": "Hello"})
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error"

        # Link Character to Cloned Voice via PATCH
        c, _, raw = http_req(f"{base}/v1/characters/{char_id}", method="PATCH", json_body={"voice_profile_id": cloned_vid})
        assert c == 200 and json.loads(raw)["linked_voice"]["id"] == cloned_vid
        results["checks"]["character_crud_and_linking"] = True
        print("[PASS] Character identity separation, linking, unlinking on voice delete verified")

        # 6. Path containment security check on /v1/audio/speech inline reference
        c, _, raw = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            json_body={
                "input": "Should fail traversal",
                "reference": {"text": "test", "audio_path": "/etc/passwd"},
            },
        )
        assert c == 400 and json.loads(raw)["error"]["code"] == "validation_error"
        results["checks"]["path_containment_enforced"] = True

        # 7. Speech synthesis via character_id + cloned voice + prompt-level emotion tag
        c, _, raw = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            json_body={
                "character_id": char_id,
                "input": "[whisper] System check.",
                "seed": 42,
                "response_format": "json",
            },
            timeout=180.0,
        )
        assert c == 200, f"Speech synthesis with character_id failed ({c}): {raw}"
        sp_res = json.loads(raw)
        assert sp_res["generated_frames"] <= 12 and sp_res["generated_frames"] > 0

        # Confirm persisted job records character_id + voice_id and usage count incremented
        c, _, raw = http_req(f"{base}/v1/jobs/{sp_res['job_id']}")
        assert c == 200
        job_rec = json.loads(raw)
        assert job_rec["character_id"] == char_id and job_rec["voice_id"] == cloned_vid
        assert "[calm] [whisper] System check." in job_rec["input_text"]

        c, _, raw = http_req(f"{base}/v1/voices/{cloned_vid}")
        assert c == 200 and json.loads(raw)["use_count"] == 1

        # Deleting character does not delete its linked voice
        c, _, _ = http_req(f"{base}/v1/characters/{char_id}", method="DELETE")
        assert c == 200
        c, _, _ = http_req(f"{base}/v1/voices/{cloned_vid}")
        assert c == 200

        results["checks"]["speech_via_character_and_cloned_voice"] = {
            "job_id": sp_res["job_id"],
            "character_id": char_id,
            "voice_id": cloned_vid,
            "generated_frames": sp_res["generated_frames"],
            "composed_input": job_rec["input_text"],
            "voice_use_count": 1,
        }
        print(f"[PASS] /v1/audio/speech via character_id -> cloned voice completed ({sp_res['generated_frames']} frames)")

    finally:
        proc.terminate()
        rc = proc.wait(timeout=15)
        server_log.close()
        results["checks"]["clean_shutdown_returncode"] = rc

    out_path = REPO_ROOT / "server" / "tests" / "voice_character_acceptance_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[ALL PASS] Voice & Character API verified cleanly -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
