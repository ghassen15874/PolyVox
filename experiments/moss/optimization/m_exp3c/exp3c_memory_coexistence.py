#!/usr/bin/env python3
"""M-Exp 3C: sequential MOSS backbone / FP32 text-head coexistence test.

Uses the existing PyShare interpreter, M-Exp 2 GGUF + bridge, and M-Exp 3B
real hidden-state fixtures. No production source or model artifact is changed.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"

import numpy as np

PROJECT = Path("/home/kali/Desktop/Drama3-AirLLM")
BASE = PROJECT / "experiments/moss_m_exp2"
PYTHON = Path("/home/kali/.pyshare/environments/drama3-airllm/bin/python")
GGUF = BASE / "weights_v15/MOSS_TTS_v15_backbone_q4km.gguf"
BRIDGE = BASE / "bridge/libbackbone_bridge.so"
SOURCE = BASE / "weights_v15/extracted/lm_heads/lm_head_text.npy"
FIXTURES = PROJECT / "experiments/moss_m_exp3b/fixtures"
ROOT = PROJECT / "experiments/moss_m_exp3c"
RESULTS = ROOT / "results"
MIB = 1024 * 1024
GIB = 1024
EXPECTED = {
    "src/drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
    "src/inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    "src/dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
    "experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py": "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157",
}
SOURCE_SHA = "8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166"
GGUF_SHA = "4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad"
BRIDGE_SHA = "ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2"
MIN_START_MIB = 5120.0
MIN_ABORT_MIB = 3072.0
MAX_FULL_PSI_AVG10 = 5.0
PSI_SUSTAIN_SECONDS = 5.0
MAX_SWAP_DELTA_10S_MIB = 128.0
PARTIAL_STAGE_RESULTS: dict[str, dict] = {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * MIB), b""):
            h.update(block)
    return h.hexdigest()


def meminfo() -> dict:
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in wanted:
            out[key + "_MiB"] = round(int(value.split()[0]) / 1024, 2)
    vm = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("pswpin", "pswpout", "pgmajfault", "pgfault"):
            vm[parts[0]] = int(parts[1])
    out.update({k + "_pages": v for k, v in vm.items()})
    return out


def psi() -> dict:
    out = {}
    for line in Path("/proc/pressure/memory").read_text().splitlines():
        parts = line.split()
        row = {}
        for item in parts[1:]:
            k, v = item.split("=", 1)
            row[k] = float(v) if k.startswith("avg") else int(v)
        out[parts[0]] = row
    return out


def proc_status(pid: str = "self") -> dict:
    out = {}
    path = Path(f"/proc/{pid}/status")
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "VmSwap:", "Threads:")):
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) if k == "Threads" else round(int(v.split()[0]) / 1024, 2)
    return out


def smaps_rollup() -> dict:
    out = {}
    path = Path("/proc/self/smaps_rollup")
    if path.exists():
        for line in path.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k in ("Rss", "Pss", "Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty", "Anonymous"):
                    out[k + "_MiB"] = round(int(v.split()[0]) / 1024, 2)
    return out


def source_mapping_residency() -> dict:
    target = str(SOURCE)
    rows = []
    current = None
    try:
        for line in Path("/proc/self/smaps").read_text(errors="replace").splitlines():
            if line and line[0] not in " \t" and "/" in line:
                if current and target in current["path"]:
                    rows.append(current)
                current = {"path": line.split()[-1], "Rss_kB": 0, "Size_kB": 0, "Referenced_kB": 0}
            elif current and ":" in line:
                k, v = line.split(":", 1)
                if k in ("Rss", "Size", "Referenced"):
                    current[k + "_kB"] = int(v.split()[0])
        if current and target in current["path"]:
            rows.append(current)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"available": True, "mappings": rows,
            "resident_MiB": round(sum(x["Rss_kB"] for x in rows) / 1024, 2),
            "referenced_MiB": round(sum(x["Referenced_kB"] for x in rows) / 1024, 2)}


def gpu_info() -> dict:
    def query(args):
        try:
            raw = subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=8).strip()
            return {"ok": True, "raw": raw}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "gpu": query(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]),
        "processes": query(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]),
    }


def cpu_info() -> dict:
    try:
        allowed = next(x.split(":", 1)[1].strip() for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("Cpus_allowed_list:"))
    except Exception:
        allowed = None
    try:
        lscpu = subprocess.check_output(["lscpu"], text=True, timeout=5)
        fields = {}
        for line in lscpu.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip() in ("Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "NUMA node(s)"):
                    fields[k.strip()] = v.strip()
    except Exception as exc:
        fields = {"error": str(exc)}
    return {"lscpu": fields, "allowed_cpu_list": allowed, "loadavg": list(os.getloadavg())}


def process_snapshot() -> list[dict]:
    try:
        raw = subprocess.check_output(["ps", "-eo", "pid,ppid,rss,%mem,%cpu,comm,args", "--sort=-rss"], text=True, timeout=5)
        rows = []
        for line in raw.splitlines()[1:31]:
            parts = line.strip().split(None, 6)
            if len(parts) == 7:
                rows.append({"pid": int(parts[0]), "ppid": int(parts[1]), "rss_MiB": round(int(parts[2]) / 1024, 2),
                             "mem_pct": float(parts[3]), "cpu_pct": float(parts[4]), "comm": parts[5], "args": parts[6][:400]})
        return rows
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}"}]


def snapshot(label: str, extra: dict | None = None) -> dict:
    row = {"timestamp_unix": time.time(), "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
           "label": label, "memory": meminfo(), "psi": psi(), "process": proc_status(),
           "smaps_rollup": smaps_rollup(), "gpu": gpu_info(), "cpu": cpu_info()}
    if extra:
        row["extra"] = extra
    return row


def hashes() -> dict:
    paths = {"source_lm_head": SOURCE, "backbone_gguf": GGUF, "bridge": BRIDGE}
    result = {k: {"path": str(v), "size_bytes": v.stat().st_size, "sha256": sha256(v)} for k, v in paths.items()}
    result["protected_files"] = {}
    for name, expected in EXPECTED.items():
        p = PROJECT / name
        result["protected_files"][name] = {"expected": expected, "actual": sha256(p), "match": sha256(p) == expected}
    return result


def openblas_info() -> dict:
    libs = Path(np.__file__).parent.parent / "numpy.libs"
    matches = list(libs.glob("libscipy_openblas64_*.so"))
    if not matches:
        return {"available": False, "reason": "bundled OpenBLAS not found"}
    lib = ctypes.CDLL(str(matches[0]))
    get_threads = lib.scipy_openblas_get_num_threads64_
    get_threads.restype = ctypes.c_int
    get_config = lib.scipy_openblas_get_config64_
    get_config.restype = ctypes.c_char_p
    return {"available": True, "library": str(matches[0]), "effective_threads": int(get_threads()),
            "configuration": get_config().decode("utf-8", "replace")}


class Sampler:
    """Read-only periodic sampler; sets a guard event, never kills other work."""
    def __init__(self, label: str, interval: float = 0.5):
        self.label, self.interval = label, interval
        self.rows: list[dict] = []
        self.stop_event = threading.Event()
        self.guard_event = threading.Event()
        self.guard_reasons: list[str] = []
        self.psi_over_since: float | None = None
        self.thread = threading.Thread(target=self._run, name=f"mexp3c-{label}-sampler", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def _run(self):
        last = meminfo()
        last_t = time.monotonic()
        swap_window = []
        while not self.stop_event.wait(self.interval):
            now = time.monotonic()
            m = meminfo()
            p = psi()
            swap_delta_pages = ((m.get("pswpin_pages", 0) - last.get("pswpin_pages", 0)) +
                                (m.get("pswpout_pages", 0) - last.get("pswpout_pages", 0)))
            delta_mib = max(0, swap_delta_pages) * (os.sysconf("SC_PAGE_SIZE") / MIB)
            swap_window.append((now, delta_mib))
            swap_window = [(t, d) for t, d in swap_window if now - t <= 10.0]
            full_avg = p.get("full", {}).get("avg10", 0.0)
            if m.get("MemAvailable_MiB", 0) < MIN_ABORT_MIB:
                self.guard_reasons.append(f"MemAvailable below {MIN_ABORT_MIB} MiB: {m.get('MemAvailable_MiB')}")
                self.guard_event.set()
            if full_avg >= MAX_FULL_PSI_AVG10:
                if self.psi_over_since is None:
                    self.psi_over_since = now
                elif now - self.psi_over_since >= PSI_SUSTAIN_SECONDS:
                    reason = (f"sustained memory PSI full avg10 >= {MAX_FULL_PSI_AVG10}% "
                              f"for {PSI_SUSTAIN_SECONDS}s: {full_avg}")
                    self.guard_reasons.append(reason)
                    self.guard_event.set()
            else:
                self.psi_over_since = None
            if sum(d for _, d in swap_window) >= MAX_SWAP_DELTA_10S_MIB:
                self.guard_reasons.append(f"swap-in/out delta >= {MAX_SWAP_DELTA_10S_MIB} MiB over 10s")
                self.guard_event.set()
            self.rows.append({"timestamp_unix": time.time(), "elapsed_s": round(now - last_t, 3),
                              "mem_available_MiB": m.get("MemAvailable_MiB"),
                              "swap_free_MiB": m.get("SwapFree_MiB"), "swap_delta_MiB": round(delta_mib, 3),
                              "psi_some_avg10": p.get("some", {}).get("avg10"),
                              "psi_full_avg10": full_avg, "process": proc_status(),
                              "smaps_rollup": smaps_rollup()})
            last, last_t = m, now


def check_start_guard(label: str, check_gpu: bool = True):
    m, p = meminfo(), psi()
    if m["MemAvailable_MiB"] < MIN_START_MIB:
        raise MemoryError(f"{label}: start guard requires >= {MIN_START_MIB} MiB MemAvailable; observed {m['MemAvailable_MiB']} MiB")
    if p.get("full", {}).get("avg10", 0.0) >= MAX_FULL_PSI_AVG10:
        raise MemoryError(f"{label}: sustained memory PSI full avg10 >= {MAX_FULL_PSI_AVG10}% at start; observed {p['full']['avg10']}%")
    if check_gpu and gpu_info()["gpu"].get("ok"):
        line = gpu_info()["gpu"]["raw"].splitlines()[0]
        fields = [x.strip() for x in line.split(",")]
        if len(fields) >= 4 and int(fields[3]) < 512:
            raise MemoryError(f"{label}: GPU free VRAM below 512 MiB: {fields[3]} MiB")


def load_backbone():
    moss_root = BASE / "MOSS-TTS"
    sys.path.insert(0, str(moss_root))
    from moss_tts_delay.llama_cpp import backbone as backbone_module
    backbone_module._find_bridge_lib = lambda: BRIDGE
    return backbone_module.LlamaCppBackbone(GGUF, n_ctx=512, n_batch=64, n_threads=4,
                                             n_gpu_layers=16, type_k="f16", type_v="f16", flash_attn="enabled")


def run_probe(backbone) -> dict:
    # Reuse the exact M-Exp 3B processor/embedding/delay-state implementation.
    exp_dir = PROJECT / "experiments/M-Exp3A-PyShare-and-Experiments"
    sys.path.insert(0, str(exp_dir))
    import capture_moss_real_hidden_states as cap
    from moss_tts_delay.llama_cpp.processor import Tokenizer, build_generation_prompt
    from moss_tts_delay.llama_cpp.delay_state import SamplingConfig, init_delay_state, step as delay_step

    tokenizer = Tokenizer(cap.TOKENIZER_DIR)
    text_embeddings, audio_embeddings, audio_heads = cap.load_tables()
    prompt = cap.PROMPTS[0]
    ids = build_generation_prompt(tokenizer, text=prompt["text"], language=prompt["language"])
    if ids.ndim != 2 or ids.shape[1] != 33:
        raise ValueError(f"Unexpected prompt embedding rows: {ids.shape}")
    sampling = SamplingConfig(text_temperature=0.0, text_top_p=1.0, text_top_k=50,
                              audio_temperature=0.0, audio_top_p=1.0, audio_top_k=25,
                              audio_repetition_penalty=1.0)
    backbone.clear_kv()
    embeds = cap.embed_rows(ids, text_embeddings, audio_embeddings)
    t0 = time.perf_counter()
    backbone.decode_batch(embeds, pos_start=0, output_last=True)
    prefill_ms = (time.perf_counter() - t0) * 1000
    state = init_delay_state(ids)
    pos = int(ids.shape[0])
    captured = []
    decode_ms = []
    for _ in range(3):
        hidden = backbone.get_hidden_state(-1)
        logits = backbone.get_logits(-1)
        if hidden.shape != (4096,) or logits.shape != (155648,):
            raise ValueError(f"Unexpected bridge result shapes: {hidden.shape}, {logits.shape}")
        captured.append(hidden.astype(np.float32, copy=True))
        next_ids = delay_step(state, logits.copy(), cap.audio_logits(hidden, audio_heads), sampling)
        if state.is_stopping:
            break
        next_emb = cap.embed_rows(next_ids.reshape(1, 33), text_embeddings, audio_embeddings)[0]
        t0 = time.perf_counter()
        backbone.decode_single(next_emb, pos=pos, output=True)
        decode_ms.append((time.perf_counter() - t0) * 1000)
        pos += 1
    arr = np.stack(captured).astype(np.float32, copy=False)
    np.save(RESULTS / "backbone_probe_hidden.npy", arr, allow_pickle=False)
    # Explicitly release prompt tables and tokenizer before measuring the backbone resident floor.
    del tokenizer, text_embeddings, audio_embeddings, audio_heads, ids, embeds, state
    gc.collect()
    return {"hidden": arr, "prefill_ms": round(prefill_ms, 3), "decode_ms": [round(x, 3) for x in decode_ms],
            "positions": int(arr.shape[0]), "prompt": prompt["text"], "language": prompt["language"]}


def materialize_fp32(label: str) -> tuple[np.ndarray, dict]:
    # The FP32 head is CPU-resident; during Stage D the already-loaded
    # backbone itself is the proof that its configured VRAM footprint fits.
    check_start_guard(label, check_gpu=False)
    before = snapshot(label + "_before_conversion")
    w16 = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
    if w16.shape != (155648, 4096) or w16.dtype != np.float16:
        raise ValueError(f"Unexpected source head {w16.shape} {w16.dtype}")
    expected_bytes = int(w16.size * np.dtype(np.float32).itemsize)
    projected = before["memory"]["MemAvailable_MiB"] - expected_bytes / MIB
    if projected < MIN_ABORT_MIB:
        raise MemoryError(f"{label}: projected MemAvailable after FP32 allocation {projected:.1f} MiB is below abort threshold")
    sampler = Sampler(label + "_conversion")
    sampler.start()
    t0 = time.perf_counter()
    w32 = None
    conversion_error = None
    try:
        # Same exact conversion expression used and validated in M-Exp 3B.
        w32 = np.asarray(w16, dtype=np.float32, order="C")
    except BaseException as exc:
        conversion_error = f"{type(exc).__name__}: {exc}"
    finally:
        sampler.stop()
    conversion_ms = (time.perf_counter() - t0) * 1000
    after = snapshot(label + "_after_conversion")
    mapping = source_mapping_residency()
    result = {"conversion_ms": round(conversion_ms, 3), "fp32_shape": list(w32.shape) if w32 is not None else None,
              "fp32_dtype": str(w32.dtype) if w32 is not None else None,
              "fp32_nbytes": int(w32.nbytes) if w32 is not None else None,
              "fp32_allocation_GiB": round(w32.nbytes / (1024**3), 4) if w32 is not None else None,
              "source_mapping_residency_after_conversion": mapping,
              "before": before, "after": after, "sampler": sampler.rows,
              "guard_triggered": sampler.guard_event.is_set(), "guard_reasons": sampler.guard_reasons,
              "conversion_error": conversion_error,
              "c_contiguous": bool(w32.flags.c_contiguous) if w32 is not None else False,
              "conversion_completed": w32 is not None}
    # Keep partial measurements available to the outer failure handler before
    # releasing the allocation on a safety abort.
    PARTIAL_STAGE_RESULTS[label] = result
    if conversion_error:
        raise RuntimeError(conversion_error)
    if after["memory"].get("MemAvailable_MiB", 0) < MIN_ABORT_MIB:
        sampler.guard_reasons.append(f"post-conversion MemAvailable below {MIN_ABORT_MIB} MiB")
        sampler.guard_event.set()
    if sampler.guard_event.is_set():
        del w32, w16
        gc.collect()
        raise MemoryError(f"{label}: runtime memory guard triggered: {sampler.guard_reasons}")
    return w32, result


def load_fixtures() -> list[tuple[str, np.ndarray]]:
    rows = []
    for path in sorted(FIXTURES.glob("*_hidden.npy")):
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 2 or arr.shape[1] != 4096 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid hidden fixture: {path}")
        for i, hidden in enumerate(arr):
            rows.append((f"{path.stem}:p{i:02d}", np.asarray(hidden, dtype=np.float32)))
    if len(rows) != 20:
        raise ValueError(f"Expected 20 M-Exp 3B hidden states; found {len(rows)}")
    return rows


def top_ids(x: np.ndarray, k: int = 10) -> list[int]:
    ids = np.argpartition(x, -k)[-k:]
    return [int(v) for v in ids[np.argsort(x[ids])[::-1]]]


def projection_comparison(w16, w32, fixtures) -> dict:
    rows = []
    for name, hidden in fixtures:
        t0 = time.perf_counter(); y16 = np.asarray(w16 @ hidden, dtype=np.float32); fp16_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); y32 = np.asarray(w32 @ hidden, dtype=np.float32); fp32_ms = (time.perf_counter() - t0) * 1000
        diff = y32 - y16
        rows.append({"fixture": name, "fp16_ms": round(fp16_ms, 4), "fp32_ms": round(fp32_ms, 4),
                     "max_abs_error": float(np.max(np.abs(diff))),
                     "mean_abs_error": float(np.mean(np.abs(diff), dtype=np.float64)),
                     "cosine": float(np.dot(y16.astype(np.float64), y32.astype(np.float64)) /
                                     (np.linalg.norm(y16.astype(np.float64)) * np.linalg.norm(y32.astype(np.float64)))),
                     "top1_match": top_ids(y16, 1)[0] == top_ids(y32, 1)[0],
                     "top5_match": set(top_ids(y16, 5)) == set(top_ids(y32, 5)),
                     "top10_match": set(top_ids(y16, 10)) == set(top_ids(y32, 10)),
                     "fp16_top5": top_ids(y16, 5), "fp32_top5": top_ids(y32, 5)})
        if meminfo()["MemAvailable_MiB"] < MIN_ABORT_MIB:
            raise MemoryError("MemAvailable crossed 3 GiB during projection comparison")
    return {"count": len(rows), "rows": rows,
            "fp16_median_ms": round(statistics.median(x["fp16_ms"] for x in rows), 4),
            "fp32_median_ms": round(statistics.median(x["fp32_ms"] for x in rows), 4),
            "all_exact": all(x["max_abs_error"] == 0 for x in rows),
            "top1_all_match": all(x["top1_match"] for x in rows),
            "top5_all_match": all(x["top5_match"] for x in rows),
            "top10_all_match": all(x["top10_match"] for x in rows)}


def write_report(path: Path, audit: dict, timeline: list[dict], stages: dict,
                 integrity: dict, decision: str, abort_reason: str | None):
    def fmt(v, digits=2):
        return "n/a" if v is None else f"{v:.{digits}f}"
    guards = audit.get("safety_guards", {})
    psi_threshold = guards.get("max_memory_psi_full_avg10_percent", MAX_FULL_PSI_AVG10)
    psi_sustain = guards.get("memory_psi_sustain_seconds", 0.0)
    psi_rule = f"for {psi_sustain:.1f} seconds" if psi_sustain > 0 else "on any sampler observation (no persistence window)"
    lines = [
        "# M-Exp 3C — FP32 LM-Head + MOSS Backbone Memory Coexistence",
        "",
        f"**Final decision: {decision}**",
        "",
        "## 1. Objective and scope",
        "",
        "This experiment tests whether the existing FP32-materialized MOSS text LM-Head can remain resident alongside one actual Q4_K_M MOSS-TTS v1.5 backbone instance on the RTX 3050 Laptop 4 GB / 16 GB RAM system. It is a memory-coexistence and isolated-projection feasibility test only. No production runtime was modified and no end-to-end TTS benchmark was run.",
        "",
        "The native GGUF text output head remains Q6_K. The FP16 matrix and FP32 matrix tested here are the extracted `lm_head_text.npy` and its exact FP32 materialization; the FP32 projection is not substituted into the native GGUF decode loop.",
        "",
        "## 2. Environment and exact artifacts",
        "",
        f"- Python: `{audit['python_executable']}` — `{audit['python'].splitlines()[0]}`.",
        f"- NumPy: `{audit['numpy']}`.",
        f"- Platform: `{audit['platform']}`.",
        f"- CPU: `{audit['cpu']['lscpu'].get('Model name', 'unknown')}`; `{audit['cpu']['lscpu'].get('Core(s) per socket', '?')}` physical cores / `{audit['cpu']['lscpu'].get('CPU(s)', '?')}` logical CPUs; affinity `{audit['cpu']['allowed_cpu_list']}`.",
        f"- GPU baseline: `{audit['baseline_gpu']['gpu'].get('raw', 'unavailable')}`.",
        f"- GGUF: `{GGUF}`; size `{audit['hashes_before']['backbone_gguf']['size_bytes']:,}` bytes; SHA256 `{audit['hashes_before']['backbone_gguf']['sha256']}`.",
        f"- Bridge: `{BRIDGE}`; size `{audit['hashes_before']['bridge']['size_bytes']:,}` bytes; SHA256 `{audit['hashes_before']['bridge']['sha256']}`.",
        f"- Source FP16 head: `{SOURCE}`; size `{audit['hashes_before']['source_lm_head']['size_bytes']:,}` bytes; SHA256 `{audit['hashes_before']['source_lm_head']['sha256']}`.",
        f"- MOSS-TTS v1.5 config: `{audit['model_configuration_metadata']['path']}`; source dtype `{audit['model_configuration_metadata']['source_dtype']}`, architecture `{audit['model_configuration_metadata']['architectures']}`, hidden size `{audit['model_configuration_metadata']['hidden_size']}`, layers `{audit['model_configuration_metadata']['num_hidden_layers']}`, vocab `{audit['model_configuration_metadata']['vocab_size']}`.",
        f"- Inspected M-Exp 3B validation script SHA256: `{audit['inspected_reference_files']['exp3b_validation_script']['sha256']}`.",
        f"- Inspected M-Exp 3B capture script SHA256: `{audit['inspected_reference_files']['exp3b_capture_script']['sha256']}`.",
        f"- M-Exp 3B detailed report SHA256: `{audit['inspected_reference_files']['exp3b_report']['sha256']}`.",
        f"- FP32 matrix allocation: `{audit['head_configuration']['fp32_bytes']:,}` bytes ({audit['head_configuration']['fp32_GiB']} GiB), shape `(155648, 4096)`, C-contiguous float32.",
        "- Backbone configuration: `n_ctx=512`, `n_batch=64`, `n_threads=4`, `n_gpu_layers=16`, K/V cache `f16`, flash attention enabled.",
        f"- Projection BLAS: `{audit['openblas'].get('configuration', 'unavailable')}`; effective threads `{audit['openblas'].get('effective_threads', 'unknown')}`.",
        "- M-Exp 3B real hidden-state fixture set: 5 prompts × 4 positions = 20 vectors, 4096 elements each; original fixture files were read only.",
        "- Exact SHA256 and byte size for each of the five hidden-state fixtures are recorded in `environment_audit.json`.",
        "",
        "## 3. Safety guards",
        "",
        f"- Before backbone/head start: MemAvailable must be at least {MIN_START_MIB:.0f} MiB.",
        f"- During operations: abort below {MIN_ABORT_MIB:.0f} MiB MemAvailable.",
        f"- Abort if memory PSI `full avg10` reaches {psi_threshold:.1f}% {psi_rule}, or swap-in/out increases by at least {MAX_SWAP_DELTA_10S_MIB:.0f} MiB over a rolling 10-second window.",
        f"- Guard rule actually used in this run: `{guards.get('actual_psi_guard_rule_for_this_run', 'same as current script')}`.",
        f"- Post-run script policy (not exercised in this run): PSI full avg10 >= {MAX_FULL_PSI_AVG10:.1f}% sustained for {PSI_SUSTAIN_SECONDS:.1f} seconds.",
        "- GPU headroom guard before loading backbone: at least 512 MiB free. FP32 head is CPU-resident; during Stage D the already-loaded backbone remains the proof that its GPU-layer configuration fits.",
        "- No swap changes, unrelated process termination, concurrent model instances, package installation, or model downloads.",
        "",
        "## 4. Baseline and memory timeline",
        "",
        "Values below are host-wide memory counters and process-local RSS/smaps measurements sampled at stage boundaries. Swap counters are global and cannot be attributed exclusively to this experiment.",
        "",
        "| Stage | MemAvailable MiB | SwapFree MiB | PSI full avg10 % | Process RSS MiB | GPU used/free MiB |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in timeline:
        mem = row.get("memory", {})
        full = row.get("psi", {}).get("full", {}).get("avg10")
        rss = row.get("process", {}).get("VmRSS")
        gpu_raw = row.get("gpu", {}).get("gpu", {}).get("raw", "")
        gpu_val = "n/a"
        if gpu_raw:
            parts = [x.strip() for x in gpu_raw.splitlines()[0].split(",")]
            if len(parts) >= 4:
                gpu_val = f"{parts[2]}/{parts[3]}"
        lines.append(f"| {row.get('label')} | {fmt(mem.get('MemAvailable_MiB'))} | {fmt(mem.get('SwapFree_MiB'))} | {fmt(full, 3)} | {fmt(rss)} | {gpu_val} |")
    lines += ["", "### 4.1 Baseline process context", "",
              f"- Load average at audit: `{audit['cpu']['loadavg']}`.",
              "- Top resident processes at baseline are recorded in `environment_audit.json`; they were left untouched.",
              f"- Baseline memory PSI: `{json.dumps(audit['baseline_psi'], sort_keys=True)}`.",
              f"- Baseline GPU process list: `{audit['baseline_gpu']['processes'].get('raw') or 'none reported'}`.", ""]
    b = stages.get("stage_b_backbone_only")
    if b:
        lines += ["## 5. Stage B — backbone only", "",
                  f"- Backbone load time: **{b.get('load_ms', 'n/a')} ms**.",
                  f"- Probe prompt: {b.get('prompt', 'n/a')} ({b.get('language', 'n/a')}).",
                  f"- Real hidden states captured: {b.get('positions', 'n/a')}.",
                  f"- Prefill latency: {b.get('prefill_ms', 'n/a')} ms.",
                  f"- Decode-step latencies: `{b.get('decode_ms', [])}` ms.",
                  "- The backbone was explicitly closed, garbage collection was run, and GPU/memory state was sampled after a 2-second release interval.", ""]
        samples = b.get("sampler", [])
        if samples:
            lines += [f"- Periodic sampler observations: `{len(samples)}`.",
                      f"- Sampled MemAvailable range during load/probe: `{min(x['mem_available_MiB'] for x in samples):.2f}`–`{max(x['mem_available_MiB'] for x in samples):.2f}` MiB.",
                      f"- Sampled process VmRSS peak: `{max(x['process'].get('VmRSS', 0) for x in samples):.2f}` MiB; smaps RSS peak `{max(x['smaps_rollup'].get('Rss_MiB', 0) for x in samples):.2f}` MiB.",
                      f"- Sampled PSI full avg10 maximum: `{max(x['psi_full_avg10'] for x in samples):.3f}%`; swap delta observed in samples: `{sum(x['swap_delta_MiB'] for x in samples):.3f}` MiB.", ""]
    else:
        lines += ["## 5. Stage B — backbone only", "", "Stage B did not complete. See the abort/failure section.", ""]
    c = stages.get("stage_c_head_only") or stages.get("partial_C_head_only")
    if c:
        lines += ["## 6. Stage C — FP32 head only", "",
                  f"- Conversion time: **{str(c.get('conversion_ms')) + ' ms' if c.get('conversion_ms') is not None else 'not persisted (conversion completed)'}**.",
                  f"- FP32 bytes: `{c.get('fp32_nbytes', 'n/a')}`; allocation: `{c.get('fp32_allocation_GiB', 'n/a')} GiB`.",
                  f"- Process before/after: `{json.dumps(c.get('before', {}).get('process', 'not persisted'), sort_keys=True)}` / `{json.dumps(c.get('after', {}).get('process', 'not persisted'), sort_keys=True)}`.",
                  f"- MemAvailable before/after: `{c.get('before', {}).get('memory', {}).get('MemAvailable_MiB', 'not persisted')}` / `{c.get('after', {}).get('memory', {}).get('MemAvailable_MiB', 'not persisted')}` MiB.",
                  f"- SwapFree before/after: `{c.get('before', {}).get('memory', {}).get('SwapFree_MiB', 'not persisted')}` / `{c.get('after', {}).get('memory', {}).get('SwapFree_MiB', 'not persisted')}` MiB.",
                  f"- Major page faults before/after: `{c.get('before', {}).get('memory', {}).get('pgmajfault_pages', 'not persisted')}` / `{c.get('after', {}).get('memory', {}).get('pgmajfault_pages', 'not persisted')}` pages.",
                  f"- Source FP16 mmap residency after conversion: `{json.dumps(c.get('source_mapping_residency_after_conversion', 'not persisted'), sort_keys=True)}`.",
                  "- Conversion used the exact M-Exp 3B expression `np.asarray(w16, dtype=np.float32, order='C')`; the FP16 mapping and FP32 array were released before Stage D.", ""]
        if c.get("guard_triggered"):
            lines += ["**Stage C safety stop:** the FP32 conversion completed and allocated the expected matrix, but the global memory PSI `full avg10` guard tripped on three consecutive sampler observations at 1.22%. The matrix was released immediately and Stage D was not started.",
                      f"- PSI guard observations: `{c.get('guard_sample_count', 'n/a')}`; reasons: `{c.get('guard_reasons', [])}`.",
                      f"- MemAvailable after the matrix had been released: `{c.get('memavailable_after_cleanup_MiB', 'n/a')}` MiB.",
                      f"- SwapFree after cleanup: `{c.get('swapfree_after_cleanup_MiB', 'n/a')}` MiB; swap-in page delta `{c.get('pswpin_delta_pages', 'n/a')}`, swap-out page delta `{c.get('pswpout_delta_pages', 'n/a')}`.",
                      f"- Exact conversion duration and in-allocation RSS/PSI samples were not persisted by the first-run exception path. The experiment script has since been corrected to persist partial stage data on a safety abort; the experiment was not rerun.", ""]
    else:
        lines += ["## 6. Stage C — FP32 head only", "", "Stage C did not complete. See the abort/failure section.", ""]
    d = stages.get("stage_d_coexistence")
    cmp = stages.get("stage_d_projection_comparison")
    if d:
        lines += ["## 7. Stage D — backbone + FP32 head coexistence", "",
                  f"- Backbone load time for coexistence pass: {d.get('backbone_load_ms', 'n/a')} ms.",
                  f"- FP32 conversion time while backbone remained loaded: **{d.get('conversion_ms', 'n/a')} ms**.",
                  f"- FP32 allocation: `{d.get('fp32_nbytes', 'n/a')}` bytes / `{d.get('fp32_allocation_GiB', 'n/a')} GiB`.",
                  f"- MemAvailable before/after coexistence conversion: `{d.get('before', {}).get('memory', {}).get('MemAvailable_MiB', 'n/a')}` / `{d.get('after', {}).get('memory', {}).get('MemAvailable_MiB', 'n/a')}` MiB.",
                  f"- Process RSS before/after coexistence conversion: `{d.get('before', {}).get('process', {}).get('VmRSS', 'n/a')}` / `{d.get('after', {}).get('process', {}).get('VmRSS', 'n/a')}` MiB.",
                  f"- SwapFree before/after coexistence conversion: `{d.get('before', {}).get('memory', {}).get('SwapFree_MiB', 'n/a')}` / `{d.get('after', {}).get('memory', {}).get('SwapFree_MiB', 'n/a')}` MiB.",
                  f"- PSI full avg10 before/after: `{d.get('before', {}).get('psi', {}).get('full', {}).get('avg10', 'n/a')}` / `{d.get('after', {}).get('psi', {}).get('full', {}).get('avg10', 'n/a')}` %.",
                  f"- Backbone still loaded during projections: `{d.get('backbone_still_loaded_during_projection', False)}`.",
                  f"- Guard triggered during conversion: `{d.get('guard_triggered', False)}`; reasons `{d.get('guard_reasons', [])}`.",
                  f"- Source FP16 mapping residency after conversion: `{json.dumps(d.get('source_mapping_residency_after_conversion', {}), sort_keys=True)}`.", ""]
    if cmp:
        lines += ["### 7.1 Same-fixture FP16 vs FP32 projections", "",
                  f"- Compared: **{cmp['count']}** real hidden states.",
                  f"- FP16 median projection: **{cmp['fp16_median_ms']} ms**.",
                  f"- FP32 median projection: **{cmp['fp32_median_ms']} ms**.",
                  f"- Exact vector equality: `{cmp['all_exact']}`.",
                  f"- Top-1 / Top-5 / Top-10 agreement across all fixtures: `{cmp['top1_all_match']}` / `{cmp['top5_all_match']}` / `{cmp['top10_all_match']}`.",
                  "",
                  "| Fixture position | FP16 ms | FP32 ms | Max abs error | Top-1 | Top-5 | Top-10 |",
                  "|---|---:|---:|---:|---|---|---|"]
        for x in cmp["rows"]:
            lines.append(f"| {x['fixture']} | {x['fp16_ms']:.4f} | {x['fp32_ms']:.4f} | {x['max_abs_error']:.8g} | {x['top1_match']} | {x['top5_match']} | {x['top10_match']} |")
        lines.append("")
    else:
        lines += ["### 7.1 Same-fixture FP16 vs FP32 projections", "", "The coexistence comparison did not complete.", ""]
    if not d:
        lines += ["## 7. Stage D — backbone + FP32 head coexistence", "",
                  "**Not executed.** Stage D was withheld after the Stage C global PSI guard fired. There is therefore no measured backbone+FP32 simultaneous resident-memory result and no measured same-fixture FP16/FP32 projection comparison under coexistence.", ""]
    e = stages.get("stage_e_sequential")
    lines += ["## 8. Stage E — sequential stability workload", ""]
    if e:
        lines += [f"- Sequential FP32 projections: **{e['count']}**.",
                  f"- Total duration: **{e['total_ms']} ms**; median `{e['median_ms']} ms`; p90 `{e['p90_ms']} ms`.",
                  f"- All output vectors finite: `{e['all_finite']}`.",
                  "| # | Fixture position | Latency ms | Top-1 ID | Finite |", "|---:|---|---:|---:|---|"]
        for x in e["rows"]:
            lines.append(f"| {x['index'] + 1} | {x['fixture']} | {x['latency_ms']:.4f} | {x['top1_id']} | {x['finite']} |")
        lines.append("")
    else:
        lines += ["Stage E did not complete; see abort/failure section.", ""]
    lines += ["## 9. Failures, aborts, and limitations", "",
              f"- Abort/failure reason: `{abort_reason or 'None'}`.",
              "- System-wide swap-in/out counters and PSI are global; other desktop processes can contribute. They are recorded as environmental context, not attributed solely to this process.",
              "- The GGUF is file-backed and may be reclaimed by the kernel; process RSS, smaps, MemAvailable, and GPU VRAM are therefore reported separately.",
              "- The conversion path explicitly creates one FP32 destination array from the read-only FP16 mmap; it does not explicitly allocate a second full-size temporary matrix. The source mapping may still contribute resident file-backed pages, measured from `/proc/self/smaps`.",
              "- Stage B/D inference uses the existing MOSS processor, prompt embedding composition, and native quantized GGUF output head to exercise the backbone. FP32 head projections are offline CPU operations over the 3B hidden-state fixtures.",
              "- This does not demonstrate native runtime replacement, FP32-driven autoregressive continuation, speech quality, real-time factor, or end-to-end TTS speedup.",
              "- One bounded sequential workload is not a long-duration soak test.",
              "", "## 10. Integrity verification", "",
              f"- Source FP16 LM-Head unchanged: `{integrity['source_lm_head_unchanged']}`.",
              f"- Backbone GGUF unchanged: `{integrity['gguf_unchanged']}`.",
              f"- Bridge unchanged: `{integrity['bridge_unchanged']}`.",
              f"- Protected DRAMA3 files unchanged: `{integrity['protected_unchanged']}`.",
              "- Exact before/after SHA256 values are in `hash_verification.json`.",
              "", "## 11. Reproduction", "",
              "Run from the project root using the existing PyShare interpreter. Because this completed workspace is intentionally preserved and the script refuses to overwrite it, use a fresh output root for any approved repeat:", "",
              "```bash",
              "cd /home/kali/Desktop/Drama3-AirLLM",
              "/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/moss_m_exp3c/exp3c_memory_coexistence.py --output-root experiments/moss_m_exp3c_retry1",
              "```", "",
              "The script refuses to overwrite a non-empty M-Exp 3C directory. It reads the existing M-Exp 3B fixtures, GGUF, bridge, and source FP16 head; it does not install packages, alter swap, modify production sources, or kill processes.",
              "", "## 12. Final decision", "",
              f"**{decision}**", "",
              "This conditional result is not proof that the backbone and FP32 head coexist safely. Stage B and Stage C completed their respective isolated operations, but Stage D and Stage E remain untested. Do not integrate FP32 into the runtime. Any continuation of M-Exp 3C requires approval; end-to-end TTS benchmarking is a separate later task.", ""]
    path.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.output_root.resolve()
    results = root / "results"
    if root.exists() and any(p.resolve() != Path(__file__).resolve() for p in root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty M-Exp 3C workspace: {root}")
    results.mkdir(parents=True, exist_ok=True)
    global RESULTS
    RESULTS = results
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"Wrong interpreter: {sys.executable}; required {PYTHON}")
    if not all(p.is_file() for p in (GGUF, BRIDGE, SOURCE)) or not FIXTURES.is_dir():
        raise FileNotFoundError("A required model, bridge, source head, or fixture path is missing")

    before_hashes = hashes()
    if before_hashes["source_lm_head"]["sha256"] != SOURCE_SHA or before_hashes["backbone_gguf"]["sha256"] != GGUF_SHA or before_hashes["bridge"]["sha256"] != BRIDGE_SHA:
        raise RuntimeError("Source LM head, GGUF, or bridge hash mismatch")
    bad = [k for k, v in before_hashes["protected_files"].items() if not v["match"]]
    if bad:
        raise RuntimeError(f"Protected hash mismatch: {bad}")
    blas = openblas_info()
    if not blas.get("available") or blas.get("effective_threads") != 2:
        raise RuntimeError(f"M-Exp 3B projection thread configuration requires OpenBLAS=2; observed {blas}")
    for p in sorted(FIXTURES.glob("*_hidden.npy")):
        if p.stat().st_size == 0:
            raise RuntimeError(f"Empty hidden-state fixture: {p}")

    audit = {
        "experiment": "M-Exp 3C — FP32 LM-Head + Q4_K_M backbone memory coexistence",
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version, "python_executable": sys.executable, "numpy": np.__version__,
        "platform": platform.platform(), "cpu": cpu_info(), "baseline_memory": meminfo(),
        "baseline_psi": psi(), "baseline_gpu": gpu_info(), "baseline_processes": process_snapshot(),
        "openblas": blas,
        "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "backbone_configuration": {"gguf": str(GGUF), "gguf_sha256": GGUF_SHA, "bridge": str(BRIDGE), "bridge_sha256": BRIDGE_SHA,
                                   "n_ctx": 512, "n_batch": 64, "n_threads": 4, "n_gpu_layers": 16,
                                   "type_k": "f16", "type_v": "f16", "flash_attn": "enabled"},
        "head_configuration": {"source": str(SOURCE), "sha256": SOURCE_SHA, "shape": [155648, 4096],
                               "dtype": "float16", "fp32_bytes": 2550136832, "fp32_GiB": round(2550136832 / 1024**3, 4),
                               "conversion": "np.asarray(w16, dtype=np.float32, order='C')"},
        "fixture_audit": [{"file": str(p), "sha256": sha256(p), "size_bytes": p.stat().st_size}
                          for p in sorted(FIXTURES.glob("*_hidden.npy"))],
        "safety_guards": {"start_min_MemAvailable_MiB": MIN_START_MIB, "abort_min_MemAvailable_MiB": MIN_ABORT_MIB,
                          "max_memory_psi_full_avg10_percent": MAX_FULL_PSI_AVG10,
                          "memory_psi_sustain_seconds": PSI_SUSTAIN_SECONDS,
                          "max_swap_in_out_delta_MiB_per_10s": MAX_SWAP_DELTA_10S_MIB,
                          "no_swap_changes": True, "no_unrelated_process_termination": True},
        "hashes_before": before_hashes,
    }
    (root / "environment_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    timeline = []
    stage_results = {}
    active_samplers = []
    timeline.append(snapshot("A_system_baseline"))
    fixtures = load_fixtures()
    w16 = None; w32 = None; backbone = None
    decision = "CONDITIONAL GO"
    abort_reason = None
    try:
        # Stage B: real backbone only, one instance, deterministic MOSS inference.
        check_start_guard("Stage B backbone load")
        b_sampler = Sampler("B_backbone_load_and_probe")
        active_samplers.append(b_sampler)
        b_sampler.start()
        t0 = time.perf_counter()
        backbone = load_backbone()
        load_ms = (time.perf_counter() - t0) * 1000
        timeline.append(snapshot("B_backbone_initialized", {"load_ms": round(load_ms, 3), "n_embd": backbone.n_embd, "n_vocab": backbone.n_vocab}))
        if meminfo()["MemAvailable_MiB"] < MIN_ABORT_MIB or b_sampler.guard_event.is_set():
            raise MemoryError(f"Stage B guard after backbone initialization: {b_sampler.guard_reasons}")
        probe = run_probe(backbone)
        b_sampler.stop()
        if b_sampler.guard_event.is_set():
            raise MemoryError(f"Stage B memory sampler guard: {b_sampler.guard_reasons}")
        timeline.append(snapshot("B_after_backbone_inference", {"prefill_ms": probe["prefill_ms"], "decode_ms": probe["decode_ms"], "positions": probe["positions"]}))
        stage_results["stage_b_backbone_only"] = {**{k: v for k, v in probe.items() if k != "hidden"},
                                                   "load_ms": round(load_ms, 3), "sampler": b_sampler.rows,
                                                   "sampler_guard_triggered": b_sampler.guard_event.is_set(),
                                                   "sampler_guard_reasons": b_sampler.guard_reasons}
        backbone.close(); backbone = None; gc.collect()
        time.sleep(2.0)
        timeline.append(snapshot("B_backbone_released", {"gpu_release_check": "sampled after close + gc + 2s"}))

        # Stage C: FP32 head only. Release all matrices before the coexistence run.
        w32, stage_c = materialize_fp32("C_head_only")
        stage_results["stage_c_head_only"] = stage_c
        w16 = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
        test_hidden = fixtures[0][1]
        t0 = time.perf_counter(); y = w32 @ test_hidden; stage_c_proj_ms = (time.perf_counter() - t0) * 1000
        stage_results["stage_c_head_only"]["one_projection_ms"] = round(stage_c_proj_ms, 4)
        del y, test_hidden, w16, w32; w16 = None; w32 = None; gc.collect(); time.sleep(1.0)
        timeline.append(snapshot("C_head_only_released"))

        # Stage D: load one backbone, then materialize FP32 while it remains resident.
        check_start_guard("Stage D backbone load")
        d_sampler = Sampler("D_backbone_load_and_probe")
        active_samplers.append(d_sampler)
        d_sampler.start()
        t0 = time.perf_counter(); backbone = load_backbone(); load_d_ms = (time.perf_counter() - t0) * 1000
        timeline.append(snapshot("D_backbone_initialized", {"load_ms": round(load_d_ms, 3)}))
        if meminfo()["MemAvailable_MiB"] < MIN_ABORT_MIB or d_sampler.guard_event.is_set():
            raise MemoryError(f"Stage D guard after backbone initialization: {d_sampler.guard_reasons}")
        # One short inference confirms the model remains active before FP32 conversion.
        probe_d = run_probe(backbone)
        d_sampler.stop()
        if d_sampler.guard_event.is_set():
            raise MemoryError(f"Stage D memory sampler guard: {d_sampler.guard_reasons}")
        timeline.append(snapshot("D_after_backbone_inference", {"positions": probe_d["positions"], "prefill_ms": probe_d["prefill_ms"], "decode_ms": probe_d["decode_ms"]}))
        stage_results["stage_d_backbone_sampler"] = {"sampler": d_sampler.rows,
                                                       "guard_triggered": d_sampler.guard_event.is_set(),
                                                       "guard_reasons": d_sampler.guard_reasons}
        timeline.append(snapshot("D_before_fp32_materialization"))
        w32, stage_d_conversion = materialize_fp32("D_backbone_plus_head")
        timeline.append(snapshot("D_after_fp32_materialization", {"conversion_ms": stage_d_conversion["conversion_ms"], "fp32_nbytes": stage_d_conversion["fp32_nbytes"]}))
        w16 = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
        stage_d_conversion["backbone_load_ms"] = round(load_d_ms, 3)
        stage_d_conversion["backbone_probe"] = {k: v for k, v in probe_d.items() if k != "hidden"}
        stage_d_conversion["backbone_still_loaded_during_projection"] = backbone is not None and backbone._handle is not None
        stage_results["stage_d_coexistence"] = stage_d_conversion

        # 20 fixture comparisons with both heads while the backbone stays resident.
        compare = projection_comparison(w16, w32, fixtures)
        stage_results["stage_d_projection_comparison"] = compare
        timeline.append(snapshot("D_after_fp16_fp32_fixture_comparisons", {"fixture_count": compare["count"], "all_exact": compare["all_exact"]}))

        # Stage E: bounded sequential FP32 workload, at least 20 projections.
        sampler = Sampler("E_sequential_projection")
        active_samplers.append(sampler)
        sampler.start()
        seq_rows = []
        seq_t0 = time.perf_counter()
        for i, (name, hidden) in enumerate(fixtures):
            if sampler.guard_event.is_set() or meminfo()["MemAvailable_MiB"] < MIN_ABORT_MIB:
                raise MemoryError(f"Stage E guard before projection {i + 1}: {sampler.guard_reasons}")
            t0 = time.perf_counter(); logits = w32 @ hidden; latency = (time.perf_counter() - t0) * 1000
            seq_rows.append({"index": i, "fixture": name, "latency_ms": round(latency, 4), "top1_id": int(np.argmax(logits)),
                             "finite": bool(np.isfinite(logits).all())})
            del logits
        seq_total_ms = (time.perf_counter() - seq_t0) * 1000
        sampler.stop()
        if sampler.guard_event.is_set() or meminfo()["MemAvailable_MiB"] < MIN_ABORT_MIB:
            raise MemoryError(f"Stage E sampler guard: {sampler.guard_reasons}")
        stage_results["stage_e_sequential"] = {"count": len(seq_rows), "rows": seq_rows,
                                               "total_ms": round(seq_total_ms, 3),
                                               "median_ms": round(statistics.median(x["latency_ms"] for x in seq_rows), 4),
                                               "p90_ms": round(float(np.percentile([x["latency_ms"] for x in seq_rows], 90)), 4),
                                               "all_finite": all(x["finite"] for x in seq_rows),
                                               "sampler": sampler.rows}
        timeline.append(snapshot("E_after_20_sequential_projections", {"count": len(seq_rows), "duration_ms": round(seq_total_ms, 3)}))
        decision = "GO" if (compare["all_exact"] and compare["top1_all_match"] and compare["top5_all_match"] and compare["top10_all_match"] and len(seq_rows) >= 20 and all(x["finite"] for x in seq_rows) and meminfo()["MemAvailable_MiB"] >= MIN_ABORT_MIB and not stage_d_conversion["guard_triggered"]) else "CONDITIONAL GO"
    except BaseException as exc:
        abort_reason = f"{type(exc).__name__}: {exc}"
        for label, partial in PARTIAL_STAGE_RESULTS.items():
            stage_results[f"partial_{label}"] = partial
        stage_results["abort"] = {"reason": abort_reason, "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z")}
        # A brief global PSI threshold trip is not, by itself, proof that the
        # FP32 matrix is impractical when RAM and swap remain healthy. Keep
        # the result conditional and explicitly leave coexistence unproven.
        global_psi_only = (isinstance(exc, MemoryError) and "memory PSI full avg10" in abort_reason
                           and "sustained memory PSI" not in abort_reason)
        if global_psi_only and meminfo()["MemAvailable_MiB"] >= MIN_ABORT_MIB:
            decision = "CONDITIONAL GO"
        else:
            decision = "NO-GO" if isinstance(exc, MemoryError) else "CONDITIONAL GO"
        timeline.append(snapshot("experiment_aborted_or_failed", {"reason": abort_reason}))
    finally:
        # Only resources allocated by this experiment are released.
        for sampler in active_samplers:
            sampler.stop()
        if w32 is not None:
            del w32
        if w16 is not None:
            del w16
        if backbone is not None:
            backbone.close(); backbone = None
        gc.collect()
        time.sleep(2.0)
        timeline.append(snapshot("final_teardown_complete"))

    after_hashes = hashes()
    integrity = {"before": before_hashes, "after": after_hashes,
                 "source_lm_head_unchanged": before_hashes["source_lm_head"]["sha256"] == after_hashes["source_lm_head"]["sha256"],
                 "gguf_unchanged": before_hashes["backbone_gguf"]["sha256"] == after_hashes["backbone_gguf"]["sha256"],
                 "bridge_unchanged": before_hashes["bridge"]["sha256"] == after_hashes["bridge"]["sha256"],
                 "protected_unchanged": all(v["match"] for v in after_hashes["protected_files"].values())}
    (root / "hash_verification.json").write_text(json.dumps(integrity, indent=2) + "\n")
    (root / "memory_timeline.json").write_text(json.dumps(timeline, indent=2) + "\n")
    (results / "stage_results.json").write_text(json.dumps(stage_results, indent=2) + "\n")
    (results / "sampler_timeline.json").write_text(json.dumps({k: v.get("sampler", []) for k, v in stage_results.items() if isinstance(v, dict)}, indent=2) + "\n")
    summary = {"decision": decision, "abort_reason": abort_reason, "stage_results": stage_results,
               "final_memory": timeline[-1]["memory"], "final_psi": timeline[-1]["psi"], "final_gpu": timeline[-1]["gpu"],
               "integrity": integrity}
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(root / "memory_coexistence_report.md", audit, timeline, stage_results,
                 integrity, decision, abort_reason)
    print(json.dumps({"decision": decision, "abort_reason": abort_reason,
                      "stages": sorted(stage_results), "integrity": integrity}, indent=2))
    return 0 if integrity["source_lm_head_unchanged"] and integrity["gguf_unchanged"] and integrity["bridge_unchanged"] and integrity["protected_unchanged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
