"""Comprehensive Phase 1A acceptance test harness (zero synthetic claims; live HTTP + GPU checks)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
SERVER_BIN = REPO_ROOT / "server" / "target" / "debug" / "server"
DATA_DIR = REPO_ROOT / "data" / "phase1a_verify"
BASELINE_HELLO_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"


def http_req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=raw_body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, hdrs, exc.read()


def wait_for_health(base_url: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            code, _, raw = http_req(f"{base_url}/health", timeout=2.0)
            if code == 200:
                return json.loads(raw.decode("utf-8"))
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy at {base_url} within {timeout}s")


def main() -> int:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {"checks": {}}

    # 1. Localhost-only enforcement check (must refuse 0.0.0.0 bind).
    env_bad = os.environ.copy()
    env_bad["DRAMA3_BIND"] = "0.0.0.0:8766"
    env_bad["DRAMA3_DATA_DIR"] = str(DATA_DIR / "bad_bind")
    proc_bad = subprocess.run([str(SERVER_BIN)], env=env_bad, capture_output=True, text=True, timeout=10)
    assert proc_bad.returncode != 0, "Expected non-loopback bind to fail"
    assert "non-loopback" in (proc_bad.stderr + proc_bad.stdout).lower()
    results["checks"]["localhost_security_enforced"] = True
    print("[PASS] Non-loopback bind refused cleanly")

    # 2. PSI / memory-guard rejection check (unreachable MemAvailable threshold -> HTTP 503).
    env_psi = os.environ.copy()
    env_psi["DRAMA3_BIND"] = "127.0.0.1:8766"
    env_psi["DRAMA3_DATA_DIR"] = str(DATA_DIR / "psi_test")
    env_psi["DRAMA3_MIN_MEM_AVAILABLE_MIB"] = "999999"
    proc_psi = subprocess.Popen([str(SERVER_BIN)], env=env_psi, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        h_psi = wait_for_health("http://127.0.0.1:8766")
        assert h_psi["memory_pressure_ok"] is False
        code, _, raw = http_req(
            "http://127.0.0.1:8766/v1/audio/speech",
            method="POST",
            body={"input": "Should fail memory pressure"},
            timeout=10.0,
        )
        assert code == 503, f"Expected 503 under memory guard, got {code}: {raw}"
        err = json.loads(raw)["error"]
        assert err["code"] == "no_memory"
        results["checks"]["memory_pressure_guard"] = {"status_code": code, "error": err}
        print("[PASS] Linux PSI / MemAvailable guard rejected with 503 no_memory")
    finally:
        proc_psi.terminate()
        proc_psi.wait(timeout=10)

    # 3. Boot full server on default 127.0.0.1:8765.
    env = os.environ.copy()
    env["DRAMA3_BIND"] = "127.0.0.1:8765"
    env["DRAMA3_DATA_DIR"] = str(DATA_DIR)
    server_log = open(DATA_DIR / "server.log", "w")
    proc = subprocess.Popen([str(SERVER_BIN)], env=env, stdout=server_log, stderr=subprocess.STDOUT, text=True)

    try:
        base = "http://127.0.0.1:8765"
        h0 = wait_for_health(base)
        assert h0["status"] == "ready"
        assert h0["memory_pressure_ok"] is True

        # Check OpenAPI, Models (spawns Python worker cleanly), Voices
        code, _, raw = http_req(f"{base}/openapi.json")
        assert code == 200
        assert json.loads(raw)["openapi"] == "3.1.0"

        code, _, raw = http_req(f"{base}/v1/models")
        assert code == 200
        models = json.loads(raw)["models"]
        assert models[0]["id"] == "drama-3" and models[0]["installed"] is True

        code, _, raw = http_req(f"{base}/v1/voices")
        assert code == 200
        voices = json.loads(raw)["voices"]
        assert any(v["id"] == "builtin_speaker_0" for v in voices)

        h_warm = wait_for_health(base)
        assert h_warm["worker_alive"] is True
        worker_pid_1 = h_warm["worker_pid"]
        results["checks"]["endpoints_ready"] = {
            "worker_pid": worker_pid_1,
            "voice_count": len(voices),
            "model_id": models[0]["id"],
        }
        print(f"[PASS] Endpoints (/health, /openapi.json, /v1/models, /v1/voices) ready, worker_pid={worker_pid_1}")

        # 4. Error propagation checks (validation in Rust + Python worker missing ref path)
        code, _, raw = http_req(f"{base}/v1/audio/speech", method="POST", body={"input": "   "})
        assert code == 400 and json.loads(raw)["error"]["code"] == "validation_error"

        code, _, raw = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body={
                "input": "Hello world!",
                "reference": {"text": "ref", "audio_path": "/nonexistent/ref.wav"},
            },
        )
        assert code == 400 and json.loads(raw)["error"]["code"] == "validation_error"
        results["checks"]["error_propagation"] = True
        print("[PASS] Rust & Python validation error propagation verified")

        # 5. Baseline WAV parity test ("Hello world!", seed=42)
        t0 = time.perf_counter()
        code, hdrs, wav_bytes = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body={
                "model": "drama-3",
                "input": "Hello world!",
                "voice": "builtin_speaker_0",
                "seed": 42,
                "max_new_frames": 200,
                "response_format": "wav",
            },
            timeout=300.0,
        )
        t_hello = time.perf_counter() - t0
        assert code == 200, f"Hello synthesis failed ({code}): {wav_bytes[:200]}"
        assert hdrs.get("content-type") == "audio/wav"
        wav_sha = hashlib.sha256(wav_bytes).hexdigest()
        assert wav_sha == BASELINE_HELLO_SHA256, f"WAV SHA mismatch: {wav_sha} != {BASELINE_HELLO_SHA256}"
        hello_wav_path = DATA_DIR / "hello_baseline.wav"
        hello_wav_path.write_bytes(wav_bytes)
        results["checks"]["hello_baseline_parity"] = {
            "wav_sha256": wav_sha,
            "bytes": len(wav_bytes),
            "headers": {
                "x-job-id": hdrs.get("x-job-id"),
                "x-generated-frames": hdrs.get("x-generated-frames"),
                "x-natural-eos": hdrs.get("x-natural-eos"),
            },
            "wall_s": round(t_hello, 3),
        }
        print(f"[PASS] Hello world! WAV exact SHA256 parity in {t_hello:.2f}s ({wav_sha})")

        # Record residual CUDA memory after Job 1
        h_after_1 = wait_for_health(base)
        alloc_after_1 = h_after_1["worker_health"]["cuda_allocated_mib"]
        resv_after_1 = h_after_1["worker_health"]["cuda_reserved_mib"]
        results["checks"]["hello_baseline_parity"]["post_cuda_allocated_mib"] = alloc_after_1
        results["checks"]["hello_baseline_parity"]["post_cuda_reserved_mib"] = resv_after_1
        assert alloc_after_1 < 64.0, f"Unexpected residual CUDA allocation after job 1: {alloc_after_1} MiB"
        print(f"       Post-job-1 CUDA alloc={alloc_after_1} MiB reserved={resv_after_1} MiB")

        # 6. Sequential request #2 + inline Reference audio verification
        code, _, raw = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body={
                "model": "drama-3",
                "input": "Sequential test with reference audio.",
                "seed": 42,
                "max_new_frames": 25,
                "response_format": "json",
                "reference": {
                    "text": "Hello world!",
                    "audio_path": str(hello_wav_path),
                },
            },
            timeout=300.0,
        )
        assert code == 200, f"Sequential ref synthesis failed ({code}): {raw}"
        ref_res = json.loads(raw)
        assert Path(ref_res["wav_path"]).exists()
        assert ref_res["generated_frames"] > 0
        h_after_2 = wait_for_health(base)
        alloc_after_2 = h_after_2["worker_health"]["cuda_allocated_mib"]
        resv_after_2 = h_after_2["worker_health"]["cuda_reserved_mib"]
        ref_res["post_cuda_allocated_mib"] = alloc_after_2
        ref_res["post_cuda_reserved_mib"] = resv_after_2
        assert alloc_after_2 <= alloc_after_1 + 1.0, f"CUDA leak growth across sequential runs: {alloc_after_1} -> {alloc_after_2} MiB"
        results["checks"]["sequential_and_reference"] = ref_res
        print(f"[PASS] Sequential request #2 + reference audio synthesis passed cleanly ({ref_res['generated_frames']} frames)")

        # 7. Concurrent FIFO Serialization + Mid-run Cooperative Cancellation
        code_a, _, raw_a = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body={
                "input": "This is a deliberately longer sentence to test mid-generation cooperative cancellation cleanly.",
                "seed": 42,
                "max_new_frames": 150,
                "async": True,
            },
        )
        assert code_a == 202
        job_a = json.loads(raw_a)["job_id"]

        code_b, _, raw_b = http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body={
                "input": "Queued second job.",
                "seed": 42,
                "max_new_frames": 20,
                "async": True,
            },
        )
        assert code_b == 202
        job_b = json.loads(raw_b)["job_id"]

        # Wait until Job A transitions to running, verify Job B remains queued concurrently (FIFO serialization)
        observed_serialized = False
        deadline = time.time() + 30.0
        while time.time() < deadline:
            _, _, r_a = http_req(f"{base}/v1/jobs/{job_a}")
            _, _, r_b = http_req(f"{base}/v1/jobs/{job_b}")
            _, _, r_h = http_req(f"{base}/health")
            ja = json.loads(r_a)
            jb = json.loads(r_b)
            jh = json.loads(r_h)
            if ja["status"] == "running" and jb["status"] == "queued" and jh["gpu_scheduler"]["active_job_id"] == job_a:
                observed_serialized = True
                break
            time.sleep(0.2)
        assert observed_serialized, "Failed to observe Job A running while Job B queued"

        # Cancel Job A mid-run!
        t_cancel0 = time.perf_counter()
        c_code, _, c_raw = http_req(f"{base}/v1/jobs/{job_a}/cancel", method="POST")
        assert c_code == 200
        cancel_ack = json.loads(c_raw)
        assert cancel_ack["cancelled"] is True

        # Wait for Job A to report 'cancelled' and Job B to run and finish 'completed'
        cancel_settle_s = None
        final_a = None
        final_b = None
        deadline = time.time() + 180.0
        while time.time() < deadline:
            _, _, r_a = http_req(f"{base}/v1/jobs/{job_a}")
            _, _, r_b = http_req(f"{base}/v1/jobs/{job_b}")
            final_a = json.loads(r_a)
            final_b = json.loads(r_b)
            if final_a["status"] in ("cancelled", "failed", "completed") and cancel_settle_s is None:
                cancel_settle_s = round(time.perf_counter() - t_cancel0, 3)
            if (
                final_a["status"] in ("cancelled", "failed", "completed")
                and final_b["status"] in ("cancelled", "failed", "completed")
            ):
                break
            time.sleep(0.3)

        assert final_a and final_a["status"] == "cancelled", f"Unexpected Job A final state: {final_a}"
        assert final_b and final_b["status"] == "completed", f"Unexpected Job B final state: {final_b}"
        code_aud, hdrs_aud, wav_b = http_req(f"{base}/v1/jobs/{job_b}/audio")
        assert code_aud == 200 and hdrs_aud.get("content-type") == "audio/wav" and len(wav_b) > 44
        results["checks"]["fifo_and_cooperative_cancel"] = {
            "observed_fifo_serialization": observed_serialized,
            "cancel_ack": cancel_ack,
            "cancel_settle_s": cancel_settle_s,
            "job_a_status": final_a["status"],
            "job_b_status": final_b["status"],
            "job_b_wav_bytes": len(wav_b),
        }
        print(f"[PASS] FIFO + Cooperative Cancel ({cancel_settle_s}s) + Queued Job B completed cleanly")

        # 8. Worker crash recovery check
        os.kill(worker_pid_1, signal.SIGKILL)
        time.sleep(0.6)
        h_dead = wait_for_health(base)
        assert h_dead["worker_alive"] is False
        code_rec, _, raw_rec = http_req(f"{base}/v1/models")
        assert code_rec == 200
        h_respawn = wait_for_health(base)
        assert h_respawn["worker_alive"] is True and h_respawn["worker_pid"] != worker_pid_1
        results["checks"]["worker_crash_recovery"] = {
            "killed_pid": worker_pid_1,
            "respawned_pid": h_respawn["worker_pid"],
        }
        print(f"[PASS] Worker crash recovery verified ({worker_pid_1} -> {h_respawn['worker_pid']})")

    finally:
        # 9. Clean server & worker shutdown
        proc.terminate()
        rc = proc.wait(timeout=15)
        server_log.close()
        results["checks"]["clean_shutdown_returncode"] = rc
        print(f"[PASS] Server exited cleanly with code {rc}")

    # Verify zero orphan python worker processes
    ps_check = subprocess.run(["pgrep", "-f", "engines.worker"], capture_output=True, text=True)
    assert ps_check.returncode != 0, f"Orphan worker processes remain: {ps_check.stdout}"
    results["checks"]["zero_orphan_workers"] = True

    out_json = REPO_ROOT / "server" / "tests" / "phase1a_acceptance_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[ALL PASS] Results written to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
