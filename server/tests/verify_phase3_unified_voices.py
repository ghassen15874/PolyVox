#!/usr/bin/env python3
"""Phase 3 Acceptance Suite: Unified Voice Identity & Cross-Engine Voice Availability."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sqlite3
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
DATA_DIR = REPO_ROOT / "data" / "phase3_unified_verify"
OUT_DIR = REPO_ROOT / "experiments" / "s2_pro_phase1" / "phase3_verify"
REF_WAV = Path("/home/kali/Desktop/chrachter/sound1.wav")
REF_TEXT = "تنظيم الوقت ليس أن تجعل كل دقيقة منتجة، بل أن تعرف ما الذي يستحق وقتك وتمنحه الأولوية."
BASELINE_WAV_SHA = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
PORT = 8771
BASE = f"http://127.0.0.1:{PORT}"

PROTECTED_HASHES = {
    "src/drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
    "src/inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    "src/dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def encode_multipart(fields: dict[str, str], files: dict[str, tuple[str, str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----Phase3Boundary{uuid.uuid4().hex}"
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
    path: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, bytes]:
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        content_type = "application/json; charset=utf-8"
    req = urllib.request.Request(f"{BASE}{path}", data=data, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def wait_ready(timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            c, raw = http_req("/health", timeout=2.0)
            if c == 200:
                d = json.loads(raw)
                if d.get("status") == "ready":
                    return d
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Server failed to reach ready state")


def start_server(log_path: Path) -> tuple[subprocess.Popen[str], Any]:
    env = os.environ.copy()
    env["DRAMA3_BIND"] = f"127.0.0.1:{PORT}"
    env["DRAMA3_DATA_DIR"] = str(DATA_DIR)
    env["DRAMA3_PYTHON"] = "/home/kali/.pyshare/environments/drama3-airllm/bin/python"
    env["DRAMA3_PYSHARE_DIR"] = "/home/kali/.pyshare/environments/drama3-airllm"
    env["DRAMA3_STARTUP_ENGINE"] = "none"
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([str(SERVER_BIN)], env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    wait_ready(30.0)
    return proc, lf


def stop_server(proc: subprocess.Popen[str], lf: Any) -> int:
    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=30)
    lf.close()
    return rc


def query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    u, f = [float(x.strip()) for x in out.split(",")]
    return {"used_mib": u, "free_mib": f}


def main() -> int:
    assert REF_WAV.exists(), f"Missing reference WAV: {REF_WAV}"
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    proc, lf = start_server(OUT_DIR / "server_boot1.log")

    try:
        # 1. Upload reference voice ONCE (initial encode on drama-3)
        body, ct = encode_multipart(
            {
                "voice_name": "Hossam Unified",
                "ref_text": REF_TEXT,
                "model_id": "drama-3",
                "consent_attested": "true",
                "owner_type": "self",
                "rights_holder": "Hossam Owner",
                "consent_notes": "Phase 3 unified voice test",
                "language": "ar",
                "gender": "male",
            },
            {"audio_file": ("hossam_reference.wav", "audio/wav", REF_WAV.read_bytes())},
        )
        c, raw = http_req("/v1/audio/voice-clone", method="POST", raw_body=body, content_type=ct)
        assert c == 201, (c, raw)
        voice = json.loads(raw)
        vid = voice["id"]
        assert voice["voice_identity_id"] == vid
        assert voice["model_id"] == "unified"
        assert set(voice["available_engines"]) == {"drama-3", "fish-s2-pro"}
        ep_map = {ep["engine_id"]: ep for ep in voice["engine_profiles"]}
        assert ep_map["drama-3"]["status"] == "ready"
        assert ep_map["fish-s2-pro"]["status"] == "not_generated"
        assert ep_map["drama-3"]["id"] != ep_map["fish-s2-pro"]["id"]

        # Appears ONCE in full list, and present in BOTH engine-filtered lists
        all_voices = json.loads(http_req("/v1/voices")[1])["voices"]
        drama_voices = json.loads(http_req("/v1/voices?model_id=drama-3")[1])["voices"]
        s2_voices = json.loads(http_req("/v1/voices?model_id=fish-s2-pro")[1])["voices"]
        assert sum(1 for v in all_voices if v["id"] == vid) == 1
        assert any(v["id"] == vid for v in drama_voices)
        assert any(v["id"] == vid for v in s2_voices)

        voice_dir = DATA_DIR / "voices" / vid
        wav_files = list(voice_dir.glob("*.wav"))
        assert len(wav_files) == 1, f"Expected 1 original WAV, got {wav_files}"

        results["step1_upload_once"] = {
            "voice_id": vid,
            "model_id": voice["model_id"],
            "available_engines": voice["available_engines"],
            "drama3_status": ep_map["drama-3"]["status"],
            "s2_status": ep_map["fish-s2-pro"]["status"],
            "original_wav_count": len(wav_files),
        }

        # 2. Generate speech on DRAMA3 using unified voice identity
        c, raw = http_req(
            "/v1/audio/speech",
            method="POST",
            json_body={
                "model": "drama-3",
                "voice_id": vid,
                "input": "مرحباً بكم في الاختبار الأول.",
                "max_new_tokens": 90,
                "seed": 42,
                "response_format": "json",
            },
        )
        assert c == 200, (c, raw)
        d3_speech = json.loads(raw)
        shutil.copy2(d3_speech["wav_path"], OUT_DIR / "step2_drama3_unified.wav")
        results["step2_drama3_speech"] = {
            "job_id": d3_speech["job_id"],
            "generated_frames": d3_speech["generated_frames"],
            "duration_s": d3_speech["duration_s"],
            "wav_sha256": d3_speech["wav_sha256"],
        }

        # 3 & 4 & 5. Switch to S2-Pro WITHOUT re-uploading; speech auto-generates .s2voice from original WAV
        c, raw = http_req(
            "/v1/audio/speech",
            method="POST",
            json_body={
                "model": "fish-s2-pro",
                "voice_id": vid,
                "input": "في أعماق الهدوء، تتعلم الروح أن بعض الأشياء لا تستحق القلق.",
                "max_new_frames": 150,
                "seed": 42,
                "response_format": "json",
            },
        )
        assert c == 200, (c, raw)
        s2_speech = json.loads(raw)
        shutil.copy2(s2_speech["wav_path"], OUT_DIR / "step5_s2_unified_autogen.wav")

        # Verify S2-Pro profile is now 'ready' and original WAV was NOT duplicated
        voice_after_s2 = json.loads(http_req(f"/v1/voices/{vid}")[1])
        ep_after = {ep["engine_id"]: ep for ep in voice_after_s2["engine_profiles"]}
        assert ep_after["drama-3"]["status"] == "ready"
        assert ep_after["fish-s2-pro"]["status"] == "ready"
        assert len(list(voice_dir.glob("*.wav"))) == 1
        assert len(list(voice_dir.glob("*.codes.pt"))) == 1
        assert len(list(voice_dir.glob("*.s2voice"))) == 1

        # Verify explicit generate endpoint reports reused=true on S2-Pro
        c_gen, raw_gen = http_req(f"/v1/voices/{vid}/engines/fish-s2-pro/generate", method="POST")
        assert c_gen == 200, (c_gen, raw_gen)
        s2_reuse = json.loads(raw_gen)
        assert s2_reuse["reused"] is True

        results["step5_s2_autogen_and_reuse"] = {
            "job_id": s2_speech["job_id"],
            "generated_frames": s2_speech["generated_frames"],
            "duration_s": s2_speech["duration_s"],
            "s2_reused_on_explicit_generate": s2_reuse["reused"],
            "files_in_voice_dir": sorted(p.name for p in voice_dir.iterdir()),
        }

        # 6. Switch back to DRAMA3 and verify existing .codes.pt profile is reused
        c_d3_reuse, raw_d3_reuse = http_req(f"/v1/voices/{vid}/engines/drama-3/generate", method="POST")
        assert c_d3_reuse == 200, (c_d3_reuse, raw_d3_reuse)
        d3_reuse = json.loads(raw_d3_reuse)
        assert d3_reuse["reused"] is True

        c, raw = http_req(
            "/v1/audio/speech",
            method="POST",
            json_body={
                "model": "drama-3",
                "voice_id": vid,
                "input": "مرحباً بكم في الاختبار الأول.",
                "max_new_tokens": 90,
                "seed": 42,
                "response_format": "json",
            },
        )
        assert c == 200, (c, raw)
        d3_speech2 = json.loads(raw)
        assert d3_speech2["wav_sha256"] == d3_speech["wav_sha256"]

        # 9. Check DRAMA3 baseline Hello world! parity
        c_base, raw_base = http_req(
            "/v1/audio/speech",
            method="POST",
            json_body={
                "model": "drama-3",
                "voice": "builtin_speaker_0",
                "input": "Hello world!",
                "seed": 42,
                "max_new_frames": 400,
                "temperature": 0.85,
                "top_p": 0.9,
                "response_format": "json",
            },
        )
        assert c_base == 200, (c_base, raw_base)
        base_res = json.loads(raw_base)
        assert base_res["generated_frames"] == 29
        assert base_res["wav_sha256"] == BASELINE_WAV_SHA

        results["step6_and_9_drama3_reuse_and_baseline"] = {
            "d3_reused": d3_reuse["reused"],
            "d3_repeat_sha_matches": d3_speech2["wav_sha256"] == d3_speech["wav_sha256"],
            "baseline_frames": base_res["generated_frames"],
            "baseline_wav_sha256": base_res["wav_sha256"],
            "baseline_parity_ok": base_res["wav_sha256"] == BASELINE_WAV_SHA,
        }

        # Create a linked character to test safe unlinking on deletion
        c_ch, raw_ch = http_req(
            "/v1/characters",
            method="POST",
            json_body={
                "name": "Hossam Char",
                "voice_profile_id": vid,
                "language": "ar",
            },
        )
        assert c_ch == 201, (c_ch, raw_ch)
        cid = json.loads(raw_ch)["id"]
    finally:
        rc1 = stop_server(proc, lf)
        assert rc1 == 0, f"First server shutdown returned {rc1}"

    # 7. Restart application and verify both profiles remain available
    proc2, lf2 = start_server(OUT_DIR / "server_boot2.log")
    try:
        c_get, raw_get = http_req(f"/v1/voices/{vid}")
        assert c_get == 200, (c_get, raw_get)
        v_persist = json.loads(raw_get)
        ep_persist = {ep["engine_id"]: ep for ep in v_persist["engine_profiles"]}
        assert ep_persist["drama-3"]["status"] == "ready"
        assert ep_persist["fish-s2-pro"]["status"] == "ready"
        assert ep_persist["drama-3"]["profile_cached"] is True
        assert ep_persist["fish-s2-pro"]["profile_cached"] is True

        # 8a. Revoke consent -> verify BOTH DRAMA3 & S2-Pro block synthesis and profile generation
        c_rev, raw_rev = http_req(f"/v1/voices/{vid}/consent", method="DELETE")
        assert c_rev == 200, (c_rev, raw_rev)
        rev_data = json.loads(raw_rev)
        assert rev_data["revoked"] is True
        assert rev_data["voice"]["consent"] is None

        c_b1, _ = http_req(
            "/v1/audio/speech",
            method="POST",
            json_body={"model": "drama-3", "voice_id": vid, "input": "Blocked test"},
        )
        c_b2, _ = http_req(
            "/v1/audio/speech",
            method="POST",
            json_body={"model": "fish-s2-pro", "voice_id": vid, "input": "Blocked test"},
        )
        c_b3, _ = http_req(f"/v1/voices/{vid}/engines/fish-s2-pro/generate", method="POST")
        assert c_b1 == 403 and c_b2 == 403 and c_b3 == 403, (c_b1, c_b2, c_b3)

        # 8b. Delete voice identity -> verify all files & profiles removed and character safely unlinked
        c_del, _ = http_req(f"/v1/voices/{vid}", method="DELETE")
        assert c_del == 200
        c_404, _ = http_req(f"/v1/voices/{vid}")
        assert c_404 == 404
        assert not (DATA_DIR / "voices" / vid).exists()
        ch_after = json.loads(http_req(f"/v1/characters/{cid}")[1])
        assert ch_after["voice_profile_id"] is None

        results["step7_and_8_restart_revoke_delete"] = {
            "persisted_after_restart": {
                "drama3_status": ep_persist["drama-3"]["status"],
                "s2_status": ep_persist["fish-s2-pro"]["status"],
            },
            "consent_revoked_blocks": {"drama3": c_b1, "fish_s2_pro": c_b2, "generate_profile": c_b3},
            "voice_dir_removed": not (DATA_DIR / "voices" / vid).exists(),
            "character_unlinked_voice_id": ch_after["voice_profile_id"],
        }
    finally:
        rc2 = stop_server(proc2, lf2)
        assert rc2 == 0, f"Second server shutdown returned {rc2}"

    time.sleep(0.5)
    gpu_after = query_gpu()
    hashes_ok = all(sha256_file(REPO_ROOT / rel) == exp for rel, exp in PROTECTED_HASHES.items())
    results["post_shutdown_gpu"] = gpu_after
    results["protected_hashes_unchanged"] = hashes_ok
    assert hashes_ok, "Protected DRAMA3 hash mismatch!"

    (OUT_DIR / "phase3_verify_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
