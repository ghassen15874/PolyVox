import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
import urllib.request
import urllib.error

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
SERVER_BIN = ROOT / "server/target/debug/server"
BASE_URL = "http://127.0.0.1:18766"
OUT_JSON = ROOT / "experiments/moss_performance_optimization/phase5_qa_results.json"


def http_json(method: str, path: str, body=None, timeout: int = 120):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def http_bytes(method: str, path: str, data=None, content_type=None, timeout: int = 120):
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def multipart_voice_clone(name: str, audio_path: Path, transcript: str, consent: bool, model_id: str = "moss-tts-v1.5"):
    boundary = "----MOSSQA7e1b2c"
    parts = []
    fields = {
        "name": name,
        "model_id": model_id,
        "language": "en",
        "transcript": transcript,
        "owner_type": "self",
        "rights_holder": "QA Engineer",
        "consent_attested": "true" if consent else "false",
        "consent_notes": "Automated MOSS QA validation",
    }
    for k, v in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio_file\"; filename=\"{audio_path.name}\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
        + audio_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    st, raw, _ = http_bytes(
        "POST",
        "/v1/audio/voice-clone",
        data=body,
        content_type=f"multipart/form-data; boundary={boundary}",
        timeout=120,
    )
    return st, json.loads(raw.decode("utf-8"))


def wait_server():
    for _ in range(60):
        try:
            st, data = http_json("GET", "/health", timeout=2)
            if st == 200:
                return data
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server did not become healthy in time")


def wait_job(job_id: str, timeout_s: int = 180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st, data = http_json("GET", f"/v1/audio/jobs/{job_id}")
        assert st == 200
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.5)
    raise TimeoutError(f"Job {job_id} timed out")


def main():
    db_path = ROOT / "data/drama3.db"
    bak_path = ROOT / "data/drama3.db.pre_moss_v7.bak"
    if not bak_path.exists():
        shutil.copy2(db_path, bak_path)

    env = os.environ.copy()
    env["DRAMA3_BIND"] = "127.0.0.1:18766"
    proc = subprocess.Popen(
        [str(SERVER_BIN)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=open(ROOT / "experiments/moss_performance_optimization/phase5_server.log", "w"),
    )

    results = {}
    try:
        health = wait_server()
        results["health"] = health

        st_m, models = http_json("GET", "/v1/models")
        assert st_m == 200
        results["models"] = [
            {"id": m["id"], "installed": m["installed"], "default": m["default"]}
            for m in models["models"]
        ]

        # 1. Idempotent legacy import check (twice)
        st_i1, imp1 = http_json("POST", "/v1/voices/import")
        st_i2, imp2 = http_json("POST", "/v1/voices/import")
        assert st_i1 == 200 and st_i2 == 200 and imp1["total_voices"] == imp2["total_voices"]
        results["import_idempotent"] = {"run1": imp1, "run2": imp2}

        # 2. Legacy voice compatibility matrix check (voice حسام)
        legacy_id = "voice_17887de00dd84b6aba695f35645c2d8f"
        st_c, compat = http_json("GET", f"/v1/voices/{legacy_id}/compatibility")
        assert st_c == 200 and compat["has_reference"] and compat["consent_valid"]
        results["legacy_compat"] = compat

        # 3. Consent enforcement check
        clip_wav = Path("/home/kali/Desktop/chrachter/sound1.wav")
        st_bad, bad_resp = multipart_voice_clone("Rejected No Consent", clip_wav, "Hello", consent=False)
        assert st_bad in (400, 403), f"Expected 400/403, got {st_bad}"
        results["consent_enforcement_status"] = st_bad

        # 4. New MOSS voice creation
        st_vc, new_voice = multipart_voice_clone("MOSS QA Voice", clip_wav, "Hello world test reference", consent=True)
        assert st_vc == 201, f"voice-clone failed: {st_vc} {new_voice}"
        new_voice_id = new_voice["id"]
        moss_ep = [ep for ep in new_voice["engine_profiles"] if ep["engine_id"] == "moss-tts-v1.5"][0]
        assert moss_ep["status"] == "ready"
        results["new_moss_voice"] = {"id": new_voice_id, "moss_profile": moss_ep}

        # 5. Preview check
        st_pv, pv_bytes, pv_hdrs = http_bytes("POST", f"/v1/voices/{new_voice_id}/preview")
        assert st_pv == 200 and len(pv_bytes) > 1000
        results["voice_preview_bytes"] = len(pv_bytes)

        # 6. Character creation + assignment without duplicating voice
        st_ch, ch_obj = http_json("POST", "/v1/characters", {
            "name": "MOSS QA Character",
            "language": "en",
            "voice_profile_id": new_voice_id,
        })
        assert st_ch == 201
        char_id = ch_obj["id"]
        st_assign, ch_assigned = http_json("POST", f"/v1/characters/{char_id}/voice", {"voice_profile_id": legacy_id})
        assert st_assign == 200 and ch_assigned["voice_profile_id"] == legacy_id
        results["character_assignment"] = {"char_id": char_id, "assigned_voice_id": legacy_id}

        # 7. Speech generation with builtin MOSS default ("Hello world.")
        for _ in range(15):
            st_j1, j1 = http_json("POST", "/v1/audio/speech", {
                "model": "moss-tts-v1.5",
                "input": "Hello world.",
                "voice_id": "builtin_moss_default",
                "language": "en",
                "max_new_frames": 150,
                "seed": 20261211,
                "async": True,
            })
            if st_j1 != 503:
                break
            time.sleep(2.0)
        assert st_j1 == 202, f"j1 failed: {st_j1} {j1}"
        j1_done = wait_job(j1["job_id"])
        assert j1_done["status"] == "completed", j1_done
        results["moss_default_gen"] = j1_done["result"]

        # 8. Speech generation with migrated legacy voice (حسام - auto-encodes .moss.npy from legacy .wav!)
        for _ in range(15):
            st_j2, j2 = http_json("POST", "/v1/audio/speech", {
                "model": "moss-tts-v1.5",
                "input": "مرحبا بالعالم.",
                "voice_id": legacy_id,
                "language": "ar",
                "max_new_frames": 180,
                "seed": 20261211,
                "async": True,
            })
            if st_j2 != 503:
                break
            time.sleep(2.0)
        assert st_j2 == 202, f"j2 failed: {st_j2} {j2}"
        j2_done = wait_job(j2["job_id"])
        assert j2_done["status"] == "completed", j2_done
        results["migrated_legacy_gen"] = j2_done["result"]

        # 9. Cancellation test
        st_j3, j3 = http_json("POST", "/v1/audio/speech", {
            "model": "moss-tts-v1.5",
            "input": "This is a cancellation test sentence with enough length to allow cooperative cancel.",
            "voice_id": "builtin_moss_default",
            "language": "en",
            "max_new_frames": 300,
            "async": True,
        })
        assert st_j3 == 202
        time.sleep(0.5)
        st_can, can_resp = http_json("POST", f"/v1/audio/jobs/{j3['job_id']}/cancel")
        j3_done = wait_job(j3["job_id"])
        results["cancel_test"] = {"cancel_http": st_can, "final_status": j3_done["status"]}

        # Clean up temporary QA character & voice so user's library stays tidy? Wait: keep QA or verify persistence!
        # Let's keep them for restart persistence check, then report IDs cleanly.
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)

    # 10. Restart persistence check + GPU idle check
    vram_after = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    results["vram_after_shutdown_mib"] = int(vram_after.splitlines()[0].strip())

    proc2 = subprocess.Popen(
        [str(SERVER_BIN)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_server()
        st_v, v_persisted = http_json("GET", f"/v1/voices/{legacy_id}")
        assert st_v == 200
        moss_ready = any(
            ep["engine_id"] == "moss-tts-v1.5" and ep["status"] == "ready"
            for ep in v_persisted["engine_profiles"]
        )
        assert moss_ready, "Migrated legacy voice .moss.npy did not persist across restart!"
        results["restart_persistence_ok"] = True
    finally:
        proc2.send_signal(signal.SIGTERM)
        proc2.wait(timeout=20)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("PHASE5_QA_PASS=" + json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
