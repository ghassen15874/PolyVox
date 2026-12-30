#!/usr/bin/env python3
"""Phase 2 end-to-end verification: DRAMA3 <-> Fish-S2-Pro exclusive GPU engine switching."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
SERVER_BIN = ROOT / "server" / "target" / "debug" / "server"
DATA_DIR = ROOT / "data" / "s2_phase2_verify"
PORT = 8769
BASE = f"http://127.0.0.1:{PORT}"
AR_REF_WAV = Path("/home/kali/Desktop/chrachter/sound1.wav")

PROTECTED = {
    ROOT / "src" / "drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
    ROOT / "src" / "inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    ROOT / "src" / "dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 300) -> tuple[int, dict]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def http_bytes(path: str, timeout: int = 60) -> tuple[int, bytes]:
    req = urllib.request.Request(f"{BASE}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def http_multipart_clone(fields: dict[str, str], audio_path: Path, timeout: int = 240) -> tuple[int, dict]:
    boundary = "----Drama3S2VerifyBoundary"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio_file\"; "
            f"filename=\"{audio_path.name}\"\r\nContent-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + audio_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(parts)
    req = urllib.request.Request(
        f"{BASE}/v1/audio/voice-clone",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def nvidia_compute_apps() -> list[tuple[int, float]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps: list[tuple[int, float]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            apps.append((int(parts[0]), float(parts[1])))
    return apps


def nvidia_gpu_mem() -> tuple[float, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    used, free = [float(x.strip()) for x in out.split(",")]
    return used, free


def validate_wav_bytes(wav_bytes: bytes, out_path: Path) -> dict[str, object]:
    out_path.write_bytes(wav_bytes)
    with wave.open(str(out_path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        nf = w.getnframes()
        return {"sample_rate": sr, "channels": ch, "n_pcm_samples": nf, "duration_s": round(nf / sr, 4)}


def main() -> int:
    for p, expected in PROTECTED.items():
        actual = sha256_file(p)
        assert actual == expected, f"Protected checksum altered BEFORE test: {p} ({actual} != {expected})"

    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_verify = ROOT / "experiments" / "s2_pro_phase1" / "phase2_verify"
    out_verify.mkdir(parents=True, exist_ok=True)
    server_log = out_verify / "server.log"

    env = os.environ.copy()
    env["DRAMA3_BIND"] = f"127.0.0.1:{PORT}"
    env["DRAMA3_DATA_DIR"] = str(DATA_DIR)
    env["RUST_LOG"] = "info"

    results: dict[str, object] = {}
    with server_log.open("w", encoding="utf-8") as lf:
        srv = subprocess.Popen([str(SERVER_BIN)], env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            # Wait for HTTP server readiness
            for _ in range(40):
                try:
                    code, h = http_json("GET", "/health")
                    if code == 200:
                        break
                except Exception:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Server did not become healthy on port 8769")

            # 1. Inspect models & voices
            c, models_res = http_json("GET", "/v1/models")
            assert c == 200
            m_map = {m["id"]: m for m in models_res["models"]}
            assert "drama-3" in m_map and "fish-s2-pro" in m_map
            assert m_map["drama-3"]["default"] is True and m_map["drama-3"]["commercial_allowed"] is True
            assert m_map["fish-s2-pro"]["installed"] is True and m_map["fish-s2-pro"]["commercial_allowed"] is False
            results["models_catalog"] = models_res

            c, voices_res = http_json("GET", "/v1/voices")
            assert c == 200
            v_ids = {v["id"]: v for v in voices_res["voices"]}
            assert "builtin_speaker_0" in v_ids and v_ids["builtin_speaker_0"]["model_id"] == "drama-3"
            assert "builtin_s2_default" in v_ids and v_ids["builtin_s2_default"]["model_id"] == "fish-s2-pro"

            # 2. Step 1 of Switching Test: DRAMA3 default generation
            c, job_d1 = http_json("POST", "/v1/audio/speech", {
                "model": "drama-3",
                "input": "Hello world!",
                "voice_id": "builtin_speaker_0",
                "max_new_frames": 35,
                "response_format": "json",
                "seed": 42,
            }, timeout=240)
            assert c == 200, f"DRAMA3 failed: {c} {job_d1}"
            _, h_after_d1 = http_json("GET", "/health")
            pid_d1 = h_after_d1["worker_pid"]
            apps_d1 = nvidia_compute_apps()
            assert h_after_d1["active_model_id"] == "drama-3"
            assert len([a for a in apps_d1 if a[0] == pid_d1]) <= 1
            _, d1_wav = http_bytes(f"/v1/jobs/{job_d1['job_id']}/audio")
            d1_wav_info = validate_wav_bytes(d1_wav, out_verify / "step1_drama3.wav")
            results["step1_drama3"] = {"job": job_d1, "worker_pid": pid_d1, "gpu_apps": apps_d1, "wav": d1_wav_info}

            # 3. Step 2-3: Switch DRAMA3 -> Fish-S2-Pro via Arabic Voice Clone (.s2voice)
            c, s2_voice = http_multipart_clone({
                "model_id": "fish-s2-pro",
                "voice_name": "S2 Arabic Sound1",
                "ref_text": "تنظيم الوقت ليس أن تجعل كل دقيقة منتجة، بل أن تعرف ما الذي يستحق وقتك وتمنحه الأولوية.",
                "language": "ar",
                "gender": "male",
                "consent_attested": "true",
                "owner_type": "self",
                "rights_holder": "Drama3 Test Owner",
            }, AR_REF_WAV, timeout=240)
            assert c == 201, f"S2 voice clone failed: {c} {s2_voice}"
            assert s2_voice["model_id"] == "fish-s2-pro"
            assert s2_voice["primary_recording"]["codes_cached"] is True

            _, h_after_clone = http_json("GET", "/health")
            pid_s2 = h_after_clone["worker_pid"]
            apps_s2 = nvidia_compute_apps()
            assert h_after_clone["active_model_id"] == "fish-s2-pro"
            assert pid_s2 != pid_d1, "Expected new S2 worker process after exclusive GPU switch"
            assert not any(a[0] == pid_d1 for a in apps_s2), f"DRAMA3 pid={pid_d1} leaked on GPU!"
            assert len(apps_s2) == 1 and apps_s2[0][0] == pid_s2

            # Verify .s2voice on disk (not .codes.pt!)
            s2voice_files = list((DATA_DIR / "voices" / s2_voice["id"]).glob("*.s2voice"))
            codespt_files = list((DATA_DIR / "voices" / s2_voice["id"]).glob("*.codes.pt"))
            assert len(s2voice_files) == 1 and len(codespt_files) == 0
            results["s2_cloned_voice"] = {"voice": s2_voice, "s2voice_file": str(s2voice_files[0]), "worker_pid": pid_s2, "gpu_apps": apps_s2}

            # 4. Verify strict cross-engine voice incompatibility rejection
            c_bad1, err_bad1 = http_json("POST", "/v1/audio/speech", {
                "model": "drama-3",
                "input": "Should fail",
                "voice_id": s2_voice["id"],
            })
            assert c_bad1 == 400 and err_bad1["error"]["code"] == "validation_error", f"Expected 400: {c_bad1} {err_bad1}"

            c_bad2, err_bad2 = http_json("POST", "/v1/audio/speech", {
                "model": "fish-s2-pro",
                "input": "Should fail",
                "voice_id": "builtin_speaker_0",
            })
            assert c_bad2 == 400 and err_bad2["error"]["code"] == "validation_error", f"Expected 400: {c_bad2} {err_bad2}"
            results["voice_isolation_checks"] = {"drama3_rejects_s2_voice": err_bad1, "s2_rejects_drama3_voice": err_bad2}

            # 5. Step 4a: S2 Arabic generation using cloned .s2voice on resident S2 worker
            c, job_s2_ar = http_json("POST", "/v1/audio/speech", {
                "model": "fish-s2-pro",
                "input": "في أعماق الهدوء، تتعلم الروح أن بعض الأشياء لا تستحق القلق.",
                "voice_id": s2_voice["id"],
                "max_new_frames": 150,
                "temperature": 0.8,
                "top_p": 0.85,
                "response_format": "json",
            }, timeout=240)
            assert c == 200, f"S2 Arabic failed: {c} {job_s2_ar}"
            _, h_after_s2ar = http_json("GET", "/health")
            assert h_after_s2ar["worker_pid"] == pid_s2, "Expected S2 worker to stay resident without respawn"
            _, s2_ar_wav = http_bytes(f"/v1/jobs/{job_s2_ar['job_id']}/audio")
            s2_ar_info = validate_wav_bytes(s2_ar_wav, out_verify / "step4_s2_arabic.wav")
            results["step4_s2_arabic"] = {"job": job_s2_ar, "worker_pid": h_after_s2ar["worker_pid"], "wav": s2_ar_info}

            # 6. Step 4b: S2 Long English offline synthesis (stride 4096) on same resident S2 worker
            c, job_s2_en = http_json("POST", "/v1/audio/speech", {
                "model": "fish-s2-pro",
                "input": "Hello world! Welcome back to Drama Three Studio, where every voice sounds warm, clear, and expressive.",
                "voice_id": "builtin_s2_default",
                "max_new_frames": 230,
                "temperature": 0.8,
                "top_p": 0.85,
                "response_format": "json",
            }, timeout=240)
            assert c == 200, f"S2 English failed: {c} {job_s2_en}"
            _, h_after_s2en = http_json("GET", "/health")
            assert h_after_s2en["worker_pid"] == pid_s2
            _, s2_en_wav = http_bytes(f"/v1/jobs/{job_s2_en['job_id']}/audio")
            s2_en_info = validate_wav_bytes(s2_en_wav, out_verify / "step4_s2_english_long.wav")
            results["step4_s2_english_long"] = {"job": job_s2_en, "worker_pid": h_after_s2en["worker_pid"], "wav": s2_en_info}

            # 7. Step 5-7: Release S2 -> Reload DRAMA3 -> DRAMA3 generation again
            c, job_d2 = http_json("POST", "/v1/audio/speech", {
                "model": "drama-3",
                "input": "Hello world!",
                "voice_id": "builtin_speaker_0",
                "max_new_frames": 35,
                "response_format": "json",
                "seed": 42,
            }, timeout=240)
            assert c == 200, f"DRAMA3 reload failed: {c} {job_d2}"
            _, h_after_d2 = http_json("GET", "/health")
            pid_d2 = h_after_d2["worker_pid"]
            apps_d2 = nvidia_compute_apps()
            assert h_after_d2["active_model_id"] == "drama-3"
            assert pid_d2 != pid_s2
            assert not any(a[0] == pid_s2 for a in apps_d2), f"S2 pid={pid_s2} leaked on GPU!"
            assert job_d2["wav_sha256"] == job_d1["wav_sha256"], "DRAMA3 determinism mismatch after switch cycle!"
            results["step7_drama3_reloaded"] = {"job": job_d2, "worker_pid": pid_d2, "gpu_apps": apps_d2, "sha_matches_step1": True}

            # 8. OpenAPI check
            c, openapi = http_json("GET", "/openapi.json")
            assert c == 200 and "/v1/models/select" in openapi["paths"]

        finally:
            srv.send_signal(signal.SIGTERM)
            rc = srv.wait(timeout=20)
            results["server_shutdown_rc"] = rc

    time.sleep(0.5)
    gpu_used, gpu_free = nvidia_gpu_mem()
    apps_final = nvidia_compute_apps()
    assert len(apps_final) == 0, f"Compute process still lingering after shutdown: {apps_final}"
    results["post_shutdown_gpu"] = {"used_mib": gpu_used, "free_mib": gpu_free, "compute_apps": apps_final}

    for p, expected in PROTECTED.items():
        actual = sha256_file(p)
        assert actual == expected, f"Protected checksum altered AFTER test: {p}"
    results["protected_hashes_unchanged"] = True

    (out_verify / "phase2_verify_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
