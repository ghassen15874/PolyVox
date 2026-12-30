#!/usr/bin/env python3
"""
Experiment: Critical Revision — Multilingual Unicode Pipeline & Real Audio Verification.

Tests:
1. All 8 required Unicode cases through:
   a) Local Axum HTTP API (`POST /v1/audio/speech?async=true`, `GET /v1/jobs/{id}`) -> SQLite UTF-8 preservation
   b) Real Python JSONL worker (`engine_host/worker.py` with `tts.inspect_prompt`) -> exact UTF-8 & Drama3 BPE tokenizer roundtrip
   c) Character/Voice Unicode persistence (`POST /v1/characters`)
2. Real GPU WAV audio generation (`POST /v1/audio/speech?async=true`, waited to `completed`, verified finite 44.1 kHz PCM WAV)
   on representative multilingual cases:
   - Arabic (`ar`)
   - French (`fr`)
   - Arabic with inline performance directions (`[هادئ] ... [sigh]`)
   - Mixed Arabic + English (`auto`)
   - Japanese (`ja`)
"""

from __future__ import annotations

import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
SERVER_BIN = ROOT / "server/target/debug/server"
WORKER_PY = ROOT / "engines/worker.py"
PYTHON_BIN = "/home/kali/.pyshare/environments/drama3-airllm/bin/python"
TEST_DATA_DIR = ROOT / "data/multilingual_verify"
DB_PATH = TEST_DATA_DIR / "drama3.db"
OUT_DIR = ROOT / "server/tests/multilingual_outputs"
RESULTS_PATH = ROOT / "server/tests/multilingual_results.json"
API_BASE = "http://127.0.0.1:8765"

CASES = [
    {
        "id": "arabic",
        "language_hint": "ar",
        "real_gpu": True,
        "text": "مرحباً بكم في استوديو دراما ثري، هذه تجربة صوتية باللغة العربية.",
    },
    {
        "id": "french",
        "language_hint": "fr",
        "real_gpu": True,
        "text": "Bonjour à tous, bienvenue dans Drama trois Studio pour une synthèse vocale multilingue.",
    },
    {
        "id": "english",
        "language_hint": "en",
        "real_gpu": False,
        "text": "Hello world! Local Drama3 multilingual speech generation test.",
    },
    {
        "id": "chinese",
        "language_hint": "zh",
        "real_gpu": False,
        "text": "你好世界，欢迎使用本地多语言语音合成引擎。",
    },
    {
        "id": "japanese",
        "language_hint": "ja",
        "real_gpu": True,
        "text": "こんにちは世界、ローカル音声合成スタジオのテストです。",
    },
    {
        "id": "mixed_ar_en",
        "language_hint": "auto",
        "real_gpu": True,
        "text": "مرحباً بكم! Welcome to Drama3 Studio مع دعم العربية و English معاً.",
    },
    {
        "id": "arabic_inline_cues",
        "language_hint": "ar",
        "real_gpu": True,
        "text": "[هادئ] أهلاً يا صديقي، [sigh] هذه الجملة تحتوي على توجيهات أداء باللغة العربية.",
    },
    {
        "id": "long_multilingual",
        "language_hint": "auto",
        "real_gpu": False,
        "text": (
            "مرحباً بكم في الاختبار الطويل متعدد اللغات. "
            "Ceci est une phrase en français avec accents café et résumé. "
            "This English clause preserves mixed cadence cleanly. "
            "这是一段用于验证本地语音分词完整性的中文测试文本。"
            "これは日本語のマルチリンガルテスト文です。"
            "한국어 문장도 함께 포함됩니다. "
            "¡Y terminamos con una frase en español!"
        ),
    },
]


def http_json(method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{API_BASE}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def inspect_via_jsonl_worker(cases: list[dict]) -> dict[str, dict]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["LC_ALL"] = "C.UTF-8"
    proc = subprocess.Popen(
        [PYTHON_BIN, str(WORKER_PY), "--model-dir", str(ROOT / "models" / "drama3-fp8")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=env,
    )
    results: dict[str, dict] = {}
    try:
        assert proc.stdin and proc.stdout
        ready_line = proc.stdout.readline()
        if not ready_line:
            stderr_out = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Worker exited before ready. stderr={stderr_out}")
        ready_msg = json.loads(ready_line)
        if ready_msg.get("event") != "worker.ready":
            raise RuntimeError(f"Worker did not send worker.ready: {ready_msg}")

        for idx, case in enumerate(cases):
            req = {
                "id": f"inspect_{case['id']}_{idx}",
                "op": "tts.inspect_prompt",
                "params": {
                    "text": case["text"],
                    "language": case["language_hint"],
                },
            }
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Worker EOF during inspect_prompt")
                msg = json.loads(line)
                if msg.get("id") == req["id"]:
                    if not msg.get("ok"):
                        raise RuntimeError(f"inspect_prompt failed for {case['id']}: {msg}")
                    results[case["id"]] = msg["data"]
                    break

        shutdown_req = {"id": "shutdown_1", "op": "shutdown", "params": {}}
        proc.stdin.write(json.dumps(shutdown_req) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    return results


def validate_wav(wav_bytes: bytes, out_path: Path) -> dict:
    out_path.write_bytes(wav_bytes)
    with wave.open(str(out_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        frames_bytes = wf.readframes(nframes)
    duration_s = nframes / float(framerate) if framerate else 0.0
    # Compute simple RMS energy to ensure audio is non-silent finite PCM
    if sampwidth == 2 and len(frames_bytes) >= 2:
        import struct
        samples = struct.unpack(f"<{len(frames_bytes)//2}h", frames_bytes)
        rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples))) / 32768.0
        peak = max(abs(s) for s in samples) / 32768.0
    else:
        rms = 0.0
        peak = 0.0
    return {
        "wav_path": str(out_path),
        "bytes": len(wav_bytes),
        "channels": channels,
        "sample_width_bytes": sampwidth,
        "sample_rate": framerate,
        "pcm_frames": nframes,
        "duration_s": round(duration_s, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "valid_non_silent": nframes > 0 and framerate == 44100 and peak > 0.001,
    }


def wait_for_health(timeout_s: float = 20.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            code, data = http_json("GET", "/health", timeout=2.0)
            if code == 200:
                return data
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("API did not become healthy in time")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "worker_inspect_results": {},
        "api_unicode_acceptance": [],
        "character_unicode_test": {},
        "real_gpu_audio_results": [],
    }

    print("[1/4] Verifying JSONL worker + Drama3 tokenizer Unicode roundtrip across all 8 cases...")
    worker_inspect = inspect_via_jsonl_worker(CASES)
    for case in CASES:
        res = worker_inspect[case["id"]]
        exact_match = res["original_text"] == case["text"]
        roundtrip_ok = res["exact_unicode_preserved"] is True
        if not exact_match or not roundtrip_ok:
            raise AssertionError(f"Worker Unicode mismatch for {case['id']}: {res}")
        print(
            f"  OK {case['id']:18s} | chars={len(case['text']):3d} | utf8={len(case['text'].encode('utf-8')):3d}B "
            f"| tokens={res['token_count']:3d} | roundtrip={roundtrip_ok}"
        )
    report["worker_inspect_results"] = worker_inspect

    print("[2/4] Starting local Rust Axum server for full HTTP + SQLite + GPU end-to-end checks...")
    started_server = None
    try:
        try:
            wait_for_health(timeout_s=1.0)
            print("  Using already running server on 127.0.0.1:8765")
        except Exception:
            TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
            server_log = open(OUT_DIR / "server_multilingual_test.log", "w", encoding="utf-8")
            srv_env = os.environ.copy()
            srv_env["DRAMA3_DATA_DIR"] = str(TEST_DATA_DIR)
            started_server = subprocess.Popen(
                [str(SERVER_BIN)],
                cwd=str(ROOT / "server"),
                env=srv_env,
                stdout=server_log,
                stderr=subprocess.STDOUT,
            )
            wait_for_health(timeout_s=20.0)
            print(f"  Spawned server pid={started_server.pid}")

        # Test multilingual character creation/cleanup
        print("[3/4] Testing multilingual Character Unicode CRUD persistence...")
        st_char, char_resp = http_json(
            "POST",
            "/v1/characters",
            {
                "name": "نور - Nour (テスト)",
                "description": "Multilingual test character: العربية / Français / 日本語",
                "voice_profile_id": "builtin_speaker_0",
                "language": "auto",
                "default_instructions": "[هادئ] تحدثي بوضوح مع [emphasis] نبرة دافئة.",
            },
        )
        if st_char not in (200, 201):
            raise AssertionError(f"Character create failed: {st_char} {char_resp}")
        char_id = char_resp["id"]
        st_del, _ = http_json("DELETE", f"/v1/characters/{char_id}")
        report["character_unicode_test"] = {
            "status": st_char,
            "name_preserved": char_resp["name"] == "نور - Nour (テスト)",
            "instructions_preserved": char_resp["default_instructions"]
            == "[هادئ] تحدثي بوضوح مع [emphasis] نبرة دافئة.",
            "deleted_status": st_del,
        }
        print(f"  OK character Unicode preserved={report['character_unicode_test']['name_preserved']}")

        print("[4/4] Testing /v1/audio/speech Unicode acceptance (all 8) + real GPU WAV synthesis (5 cases)...")
        gpu_cases = [c for c in CASES if c["real_gpu"]]
        queue_only_cases = [c for c in CASES if not c["real_gpu"]]

        # Submit first GPU case so the single-GPU lock is busy while queue-only cases are verified & cancelled cleanly
        first_gpu = gpu_cases[0]
        st0, first_job = http_json(
            "POST",
            "/v1/audio/speech",
            {
                "model": "drama-3",
                "voice_id": "builtin_speaker_0",
                "language": first_gpu["language_hint"],
                "input": first_gpu["text"],
                "async": True,
                "max_new_frames": 24,
                "seed": 42,
            },
        )
        if st0 not in (200, 202):
            raise AssertionError(f"HTTP speech submit failed for {first_gpu['id']}: {st0} {first_job}")

        for qcase in queue_only_cases:
            st, created = http_json(
                "POST",
                "/v1/audio/speech",
                {
                    "model": "drama-3",
                    "voice_id": "builtin_speaker_0",
                    "language": qcase["language_hint"],
                    "input": qcase["text"],
                    "async": True,
                    "max_new_frames": 24,
                    "seed": 42,
                },
            )
            if st not in (200, 202):
                raise AssertionError(f"HTTP speech submit failed for {qcase['id']}: {st} {created}")
            jid = created["job_id"]
            expected_effective = f"<|speaker:0|> {qcase['text']}"
            _, fetched = http_json("GET", f"/v1/jobs/{jid}")
            if fetched["input_text"] != expected_effective:
                raise AssertionError(f"Fetched job input_text mutated for {qcase['id']}: {fetched['input_text']!r}")
            http_json("POST", f"/v1/jobs/{jid}/cancel")
            conn = sqlite3.connect(str(DB_PATH))
            row = conn.execute(
                "SELECT input_text, language FROM generation_jobs WHERE id = ?",
                (jid,),
            ).fetchone()
            conn.close()
            db_exact = row is not None and row[0] == expected_effective
            if not db_exact:
                raise AssertionError(f"SQLite text mismatch for {qcase['id']}: {row}")
            report["api_unicode_acceptance"].append(
                {
                    "case_id": qcase["id"],
                    "language_hint": qcase["language_hint"],
                    "http_status": st,
                    "job_id": jid,
                    "api_text_preserved": True,
                    "sqlite_text_preserved": db_exact,
                    "sqlite_language": row[1] if row else None,
                    "real_gpu_synthesized": False,
                }
            )
            print(f"  API+DB OK {qcase['id']:16s} | lang={qcase['language_hint']:4s} | status={st}")

        for idx, case in enumerate(gpu_cases):
            t0 = time.time()
            if idx == 0:
                st, created = st0, first_job
            else:
                st, created = http_json(
                    "POST",
                    "/v1/audio/speech",
                    {
                        "model": "drama-3",
                        "voice_id": "builtin_speaker_0",
                        "language": case["language_hint"],
                        "input": case["text"],
                        "async": True,
                        "max_new_frames": 24,
                        "seed": 42,
                    },
                )
            if st not in (200, 202):
                raise AssertionError(f"HTTP speech submit failed for {case['id']}: {st} {created}")

            job_id = created["job_id"]
            _, final_job = http_json("GET", f"/v1/jobs/{job_id}")
            while final_job["status"] in ("queued", "running"):
                if time.time() - t0 > 240.0:
                    raise TimeoutError(f"Timed out waiting for GPU job {job_id} ({case['id']})")
                time.sleep(1.0)
                _, final_job = http_json("GET", f"/v1/jobs/{job_id}")
            if final_job["status"] != "completed":
                raise AssertionError(f"Real GPU job {case['id']} failed: {final_job}")
            expected_effective = f"<|speaker:0|> {case['text']}"
            if final_job["input_text"] != expected_effective:
                raise AssertionError(f"Job input_text mutated for {case['id']}: {final_job['input_text']!r}")
            with urllib.request.urlopen(f"{API_BASE}/v1/jobs/{job_id}/audio", timeout=30.0) as resp:
                wav_bytes = resp.read()
            wav_meta = validate_wav(wav_bytes, OUT_DIR / f"{case['id']}.wav")
            if not wav_meta["valid_non_silent"]:
                raise AssertionError(f"Invalid/silent WAV for {case['id']}: {wav_meta}")
            res_meta = final_job.get("result") or {}
            e2e_val = final_job.get("total_e2e_s") or res_meta.get("total_e2e_s") or (time.time() - t0)
            gen_frames = final_job.get("generated_frames") or res_meta.get("generated_frames")
            wav_sha = final_job.get("wav_sha256") or res_meta.get("wav_sha256")
            gpu_rec = {
                "case_id": case["id"],
                "language_hint": case["language_hint"],
                "job_id": job_id,
                "status": final_job["status"],
                "text_preserved_exact": final_job["input_text"] == expected_effective,
                "generated_frames": gen_frames,
                "total_e2e_s": round(float(e2e_val), 3),
                "wav_sha256": wav_sha,
                "wav": wav_meta,
            }
            report["real_gpu_audio_results"].append(gpu_rec)
            print(
                f"  GPU OK {case['id']:18s} | lang={case['language_hint']:4s} | e2e={gpu_rec['total_e2e_s']:.2f}s "
                f"| dur={wav_meta['duration_s']:.2f}s | peak={wav_meta['peak']:.3f}"
            )

            conn = sqlite3.connect(str(DB_PATH))
            row = conn.execute(
                "SELECT input_text, language FROM generation_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            conn.close()
            db_exact = row is not None and row[0] == expected_effective
            if not db_exact:
                raise AssertionError(f"SQLite text mismatch for {case['id']}: {row}")
            report["api_unicode_acceptance"].append(
                {
                    "case_id": case["id"],
                    "language_hint": case["language_hint"],
                    "http_status": st,
                    "job_id": job_id,
                    "api_text_preserved": True,
                    "sqlite_text_preserved": db_exact,
                    "sqlite_language": row[1] if row else None,
                    "real_gpu_synthesized": True,
                }
            )

        RESULTS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nALL MULTILINGUAL TESTS PASSED. Report written to {RESULTS_PATH}")
        return 0
    finally:
        if started_server is not None and started_server.poll() is None:
            started_server.send_signal(signal.SIGTERM)
            try:
                started_server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                started_server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
