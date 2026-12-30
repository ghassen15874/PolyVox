#!/usr/bin/env python3
"""Isolated monitor wrapper for S2-Pro Phase 1 CLI runs."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
S2_BIN = ROOT / "tools" / "s2.cpp" / "build-cuda" / "s2"
MODEL_GGUF = ROOT / "models" / "s2-pro" / "s2-pro-q4_k_m.gguf"
TOKENIZER_JSON = ROOT / "models" / "s2-pro" / "tokenizer.json"


def read_vmstat() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()[:2]
        if k in ("pswpin", "pswpout", "pgmajfault"):
            out[k] = int(v)
    return out


def read_meminfo_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, rest = line.split(":", 1)
        if k in ("MemAvailable", "SwapTotal", "SwapFree"):
            out[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0), 2)
    return out


def query_gpu_mib(pid: int | None = None) -> dict[str, float | int | None]:
    res: dict[str, float | int | None] = {"gpu_mem_used_mib": None, "gpu_util_pct": None, "proc_vram_mib": None}
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip().splitlines()[0]
        mem_s, util_s = [x.strip() for x in q.split(",")]
        res["gpu_mem_used_mib"] = float(mem_s)
        res["gpu_util_pct"] = float(util_s)
    except Exception:
        pass
    if pid is not None:
        try:
            pq = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            )
            for line in pq.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    res["proc_vram_mib"] = float(parts[1])
        except Exception:
            pass
    return res


def read_proc_status(pid: int) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            for k in ("VmRSS", "VmHWM", "VmSwap"):
                if line.startswith(k + ":"):
                    val_kb = int(line.split(":", 1)[1].strip().split()[0])
                    out[k + "_mib"] = round(val_kb / 1024.0, 2)
    except FileNotFoundError:
        pass
    return out


def read_proc_cpu_ticks(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        rparen = stat.rfind(")")
        fields = stat[rparen + 2 :].split()
        # utime is field 14 overall (idx 11 after state), stime is 15 (idx 12)
        return int(fields[11]) + int(fields[12])
    except Exception:
        return None


def inspect_wav(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"exists": False}
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return {"exists": True, "valid_riff": False, "bytes": len(data)}
    pos = 12
    fmt_tag = None
    ch = sr = bits = 0
    pcm_bytes = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        chunk = data[pos : pos + csz]
        pos += csz + (csz & 1)
        if cid == b"fmt " and len(chunk) >= 16:
            fmt_tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk, 0)
        elif cid == b"data":
            pcm_bytes = chunk
    n_samples = len(pcm_bytes) // max(1, (bits // 8) * max(1, ch))
    samples: list[float] = []
    if fmt_tag == 1 and bits == 16:
        raw_i16 = struct.unpack(f"<{len(pcm_bytes) // 2}h", pcm_bytes)
        samples = [s / 32768.0 for s in raw_i16]
    elif fmt_tag == 3 and bits == 32:
        samples = list(struct.unpack(f"<{len(pcm_bytes) // 4}f", pcm_bytes))
    finite_ok = all(math.isfinite(x) for x in samples) if samples else False
    peak = max((abs(x) for x in samples if math.isfinite(x)), default=0.0)
    rms = math.sqrt(sum(x * x for x in samples if math.isfinite(x)) / max(1, len(samples))) if samples else 0.0
    return {
        "exists": True,
        "valid_riff": True,
        "format_tag": fmt_tag,
        "bits_per_sample": bits,
        "bytes": len(data),
        "channels": ch,
        "sample_rate": sr,
        "duration_s": round(n_samples / sr, 4) if sr else 0.0,
        "finite": finite_ok,
        "peak_norm": round(peak, 4),
        "rms_norm": round(rms, 4),
        "non_silent": finite_ok and peak > 0.005 and rms > 0.001,
    }


def parse_s2_metrics(text: str) -> dict[str, object]:
    parsed: dict[str, object] = {}
    m_init = re.search(
        r"\[Metrics\] Init: tokenizer=([\d.]+) ms, model=([\d.]+) ms, codec=([\d.]+) ms \(([^)]+)\), total=([\d.]+) ms, max_rss=([\d.]+) MB",
        text,
    )
    if m_init:
        parsed["init"] = {
            "tokenizer_ms": float(m_init.group(1)),
            "model_ms": float(m_init.group(2)),
            "codec_ms": float(m_init.group(3)),
            "codec_backend": m_init.group(4),
            "total_ms": float(m_init.group(5)),
            "max_rss_mb": float(m_init.group(6)),
        }
    m_syn = re.search(
        r"\[Metrics\] Synthesis: frames=(\d+), audio_s=([\d.]+), ref_encode=([\d.]+) ms, kv_init=([\d.]+) ms, generate=([\d.]+) ms, decode=([\d.]+) ms, decode_wall=([\d.]+) ms, decode_batches=(\d+), decode_stride=(\d+) frames, total=([\d.]+) ms, gen_avg=([\d.]+) ms/frame, total_avg=([\d.]+) ms/frame, gen_rtf=([\d.]+), total_rtf=([\d.]+), max_rss=([\d.]+) MB",
        text,
    )
    if m_syn:
        parsed["synthesis"] = {
            "frames": int(m_syn.group(1)),
            "audio_s": float(m_syn.group(2)),
            "ref_encode_ms": float(m_syn.group(3)),
            "kv_init_ms": float(m_syn.group(4)),
            "generate_ms": float(m_syn.group(5)),
            "decode_ms": float(m_syn.group(6)),
            "decode_wall_ms": float(m_syn.group(7)),
            "decode_batches": int(m_syn.group(8)),
            "decode_stride": int(m_syn.group(9)),
            "total_ms": float(m_syn.group(10)),
            "gen_avg_ms_per_frame": float(m_syn.group(11)),
            "total_avg_ms_per_frame": float(m_syn.group(12)),
            "gen_rtf": float(m_syn.group(13)),
            "total_rtf": float(m_syn.group(14)),
            "max_rss_mb": float(m_syn.group(15)),
        }
    return parsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("s2_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    s2_extra = list(args.s2_args)
    if s2_extra and s2_extra[0] == "--":
        s2_extra = s2_extra[1:]

    out_wav = Path(args.output)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists():
        out_wav.unlink()

    cmd = [
        str(S2_BIN),
        "--model",
        str(MODEL_GGUF),
        "--tokenizer",
        str(TOKENIZER_JSON),
        "--output",
        str(out_wav),
        *s2_extra,
    ]

    vm_before = read_vmstat()
    mem_before = read_meminfo_mib()
    gpu_before = query_gpu_mib()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
        peak_gpu_total = gpu_before["gpu_mem_used_mib"] or 0.0
        peak_proc_vram = 0.0
        peak_rss = 0.0
        peak_hwm = 0.0
        peak_vmswap = 0.0
        gpu_utils: list[float] = []
        last_cpu_ticks = 0
        clk_tck = 100

        while proc.poll() is None:
            g = query_gpu_mib(proc.pid)
            if g["gpu_mem_used_mib"] is not None:
                peak_gpu_total = max(peak_gpu_total, float(g["gpu_mem_used_mib"]))
            if g["proc_vram_mib"] is not None:
                peak_proc_vram = max(peak_proc_vram, float(g["proc_vram_mib"]))
            if g["gpu_util_pct"] is not None:
                gpu_utils.append(float(g["gpu_util_pct"]))
            ps = read_proc_status(proc.pid)
            if ps:
                peak_rss = max(peak_rss, ps.get("VmRSS_mib", 0.0))
                peak_hwm = max(peak_hwm, ps.get("VmHWM_mib", 0.0))
                peak_vmswap = max(peak_vmswap, ps.get("VmSwap_mib", 0.0))
            ct = read_proc_cpu_ticks(proc.pid)
            if ct is not None:
                last_cpu_ticks = ct
            time.sleep(0.15)

        rc = proc.wait()
    wall_s = time.monotonic() - t0
    vm_after = read_vmstat()
    mem_after = read_meminfo_mib()
    gpu_after = query_gpu_mib()

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_s2_metrics(log_text)
    wav_info = inspect_wav(out_wav)

    summary = {
        "tag": args.tag,
        "cmd": cmd,
        "returncode": rc,
        "wall_s": round(wall_s, 4),
        "gpu_before_mib": gpu_before["gpu_mem_used_mib"],
        "gpu_after_mib": gpu_after["gpu_mem_used_mib"],
        "peak_gpu_total_mib": round(peak_gpu_total, 2),
        "peak_proc_vram_mib": round(peak_proc_vram, 2),
        "gpu_delta_mib": round(peak_gpu_total - (gpu_before["gpu_mem_used_mib"] or 0.0), 2),
        "avg_gpu_util_pct": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
        "peak_rss_mib": round(peak_rss, 2),
        "peak_hwm_mib": round(peak_hwm, 2),
        "peak_vmswap_mib": round(peak_vmswap, 2),
        "proc_cpu_time_s": round(last_cpu_ticks / clk_tck, 2),
        "avg_cpu_cores_pct": round((last_cpu_ticks / clk_tck) / max(0.01, wall_s) * 100.0, 1),
        "mem_available_before_mib": mem_before["MemAvailable"],
        "mem_available_after_mib": mem_after["MemAvailable"],
        "vmstat_delta": {k: vm_after.get(k, 0) - vm_before.get(k, 0) for k in ("pswpin", "pswpout", "pgmajfault")},
        "parsed_metrics": parsed,
        "wav": wav_info,
    }
    Path(args.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
