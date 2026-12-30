"""Experiment 18 — Phase 1: Strictly Read-Only FP8 Dequantization & H2D Profiler.

Isolated diagnostic suite for `PromotedDrama3Engine` (`src/drama3_optimized_engine.py`).
Preserves all production source files, runtime configurations, cache policies,
thread/worker settings, pinned pools, and numerical semantics untouched.

Modes (each invoked in a fresh subprocess by `--run-all` for full isolation):
  - `clean`: Untouched `PromotedDrama3Engine(..., audit_events=False)` E2E reference run.
  - `clean_monitor`: Untouched `PromotedDrama3Engine` with lightweight `nvidia-smi` polling.
  - `native_audit`: Untouched `PromotedDrama3Engine(..., audit_events=True)` capturing native H2D DMA events.
  - `micro`: Standalone micro-benchmarks, PyTorch `torch.profiler` kernel/CPU dispatch audit,
             allocator byte accounting, PCIe pinned->GPU H2D bandwidth, and FP8 numerical checks.
  - `timeline`: Subclass `Exp18Fp8H2dAuditEngine(PromotedDrama3Engine)` capturing unified per-frame
                and prefill GPU/CPU timelines (`copy_stream` + `default_stream`), overlap intervals,
                exposed vs overlapped H2D/dequant, and counterfactual critical-path replay.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.profiler import ProfilerActivity, profile

EXP18_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP18_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
RUNS_DIR = EXP18_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS = 248046
EXPECTED_FRAMES = 29
EXPECTED_CACHE_STEP = 12011
EXPECTED_PROD_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime  # noqa: E402
from src.inference import (  # noqa: E402
    CODEBOOK_TOP_K,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    Drama3State,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    sample_top_k_top_p,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from experiments.optimization.async_io.direct_pread_async_engine import (  # noqa: E402
    EXPERT_S_BYTES,
    EXPERT_TOTAL_BYTES,
    EXPERT_W_BYTES,
    ExpertPinnedSlot,
)
from experiments.optimization.data_movement.vram_expert_cache_engine import ContiguousVramExpertView  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_meminfo_mib() -> dict[str, float]:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("MemAvailable", "Cached", "SwapTotal", "SwapFree"):
            d[k] = int(rest.strip().split()[0]) / 1024.0
    d["SwapUsed"] = max(0.0, d["SwapTotal"] - d["SwapFree"])
    return {k: round(v, 2) for k, v in d.items()}


def read_vm_pinned_kib() -> dict[str, int]:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmPin", "VmLck", "VmHWM", "VmSwap"):
            parts = rest.strip().split()
            if parts:
                out[k] = int(parts[0])
    return out


def probe_gpu_clean() -> dict:
    q = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,clocks.gr,clocks.mem,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gu, mu, vu, vt, cg, cm, pw, tc = [float(x.strip()) for x in q.split(",")]
    return {
        "gpu_util_pct": gu,
        "mem_util_pct": mu,
        "vram_used_mib": vu,
        "vram_total_mib": vt,
        "sm_clock_mhz": cg,
        "mem_clock_mhz": cm,
        "power_w": pw,
        "temp_c": tc,
    }


def dist_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "sum": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "sum": round(float(arr.sum()), 4),
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    clean = sorted((s, e) for s, e in intervals if e > s)
    if not clean:
        return []
    merged = [clean[0]]
    for s, e in clean[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def interval_union_len(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in merge_intervals(intervals))


def interval_intersection_len(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    i, j = 0, 0
    total = 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def verify_run_parity(res: dict, wav_path: Path) -> dict:
    wav_sha = sha256_file(wav_path)
    frames_t = res["frames"]
    audio = res["audio"]
    codes = frames_t[:, 1:]
    parity_ok = (
        int(frames_t.shape[0]) == EXPECTED_FRAMES
        and int(frames_t.numel()) == 319
        and bool(res["natural_eos"])
        and wav_sha == EXPECTED_WAV_SHA256
        and bool(np.isfinite(audio).all())
        and int(codes.min()) >= 0
        and int(codes.max()) <= 4048
    )
    return {
        "parity_ok": parity_ok,
        "generated_frames": int(frames_t.shape[0]),
        "total_tokens": int(frames_t.numel()),
        "natural_eos": bool(res["natural_eos"]),
        "wav_sha256": wav_sha,
        "audio_rms": round(float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))), 6),
        "audio_peak": round(float(np.max(np.abs(audio))), 6),
        "code_min": int(codes.min()),
        "code_max": int(codes.max()),
        "frame0": frames_t[0].tolist(),
        "frame_last": frames_t[-1].tolist(),
    }


def run_clean_or_native(mode: str, out_json: Path, out_wav: Path, tag: str) -> dict:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    mem_before = read_meminfo_mib()
    gpu_before = probe_gpu_clean()

    stop_mon = threading.Event()
    gpu_samples: list[dict] = []
    mon_thread: threading.Thread | None = None
    if mode == "clean_monitor":
        def _poll_gpu():
            t_m0 = time.perf_counter()
            while not stop_mon.is_set():
                try:
                    s = probe_gpu_clean()
                    s["t_s"] = round(time.perf_counter() - t_m0, 3)
                    gpu_samples.append(s)
                except Exception:
                    pass
                stop_mon.wait(0.10)

        mon_thread = threading.Thread(target=_poll_gpu, daemon=True)
        mon_thread.start()

    audit_events = mode == "native_audit"
    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, audit_events=audit_events)
    init_s = time.perf_counter() - t_init0
    vm_after_init = read_vm_pinned_kib()

    # Instrument only non-intrusive prefill boundary hooks cleanly when clean_monitor/clean:
    # We keep PromotedDrama3Engine totally untouched and snapshot pre-AR and post-AR allocator stats.
    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    stop_mon.set()
    if mon_thread is not None:
        mon_thread.join(timeout=1.0)

    mem_after = read_meminfo_mib()
    gpu_after = probe_gpu_clean()
    peak_rss_mib = psutil.Process().memory_info().rss / (1024.0 ** 2)
    # peak HWM from /proc/self/status
    vm_end = read_vm_pinned_kib()
    peak_hwm_mib = vm_end.get("VmHWM", 0) / 1024.0

    parity = verify_run_parity(res, out_wav)
    if not parity["parity_ok"]:
        raise RuntimeError(f"Parity verification failed in mode={mode}: {parity}")

    native_dma = {}
    if audit_events:
        pf_dma_ms = [float(e0.elapsed_time(e1)) for e0, e1 in engine.prefill_copy_dma_events]
        ar_dma_ms = [float(e0.elapsed_time(e1)) for e0, e1 in engine.copy_dma_events]
        pf_bw = [(EXPERT_TOTAL_BYTES / 1e9) / (ms / 1000.0) for ms in pf_dma_ms if ms > 0]
        ar_bw = [(EXPERT_TOTAL_BYTES / 1e9) / (ms / 1000.0) for ms in ar_dma_ms if ms > 0]
        native_dma = {
            "prefill_dma_ms": dist_stats(pf_dma_ms),
            "prefill_dma_gbps": dist_stats(pf_bw),
            "ar_dma_ms": dist_stats(ar_dma_ms),
            "ar_dma_gbps": dist_stats(ar_bw),
        }

    ar_cache = {
        "step_counter": int(engine.vram_cache.step_counter),
        "hits": int(engine.vram_cache.hits),
        "misses": int(engine.vram_cache.misses),
        "admissions": int(engine.vram_cache.admissions),
        "evictions": int(engine.vram_cache.evictions),
        "admission_rejections": int(engine.vram_cache.admission_rejections),
    }

    payload = {
        "mode": mode,
        "tag": tag,
        "prod_sha256": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "parity": parity,
        "timings": {
            "init_s": round(init_s, 4),
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "total_generate_e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "top_idx_sync_s": round(float(engine.top_idx_sync_s), 4),
            "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
            "audio_decoder_s": round(float(engine.audio_decoder_s), 4),
        },
        "ar_io": {
            "bytes_h2d": int(engine.bytes_h2d),
            "h2d_calls": int(engine.h2d_calls),
            "bytes_ssd_logical": int(engine.bytes_ssd_logical),
            "experts_loaded": int(engine.experts_loaded),
            "pinned_slot_acquires": int(engine.pinned_slot_acquires),
            "pinned_slot_ready_immediately": int(engine.pinned_slot_ready_immediately),
            "pinned_slot_sync_waits": int(engine.pinned_slot_sync_waits),
            "pinned_slot_wait_s": round(float(engine.pinned_slot_wait_s), 6),
        },
        "ar_cache": ar_cache,
        "memory": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "peak_hwm_mib": round(peak_hwm_mib, 2),
            "pinned_pool_slots": int(engine._total_pinned_pool),
            "pinned_pool_mib": round(engine._total_pinned_pool * EXPERT_TOTAL_BYTES / (1024.0 ** 2), 2),
            "gpu_miss_slots": int(engine.n_miss_slots),
            "gpu_miss_slots_mib": round(engine.n_miss_slots * EXPERT_TOTAL_BYTES / (1024.0 ** 2), 2),
            "vram_cache_cap": int(engine.vram_cache.cap),
            "vram_cache_mib": round(engine.vram_cache.cap * EXPERT_TOTAL_BYTES / (1024.0 ** 2), 2),
            "vram_dense_mib": round(engine.vram_dense_used_bytes / (1024.0 ** 2), 2),
            "ram_dense_mib": round(engine.ram_dense_used_bytes / (1024.0 ** 2), 2),
            "vm_after_init_kib": vm_after_init,
            "vm_end_kib": vm_end,
            "mem_before_mib": mem_before,
            "mem_after_mib": mem_after,
        },
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "native_dma": native_dma,
        "gpu_samples_summary": {
            "n": len(gpu_samples),
            "gpu_util_pct": dist_stats([s["gpu_util_pct"] for s in gpu_samples]),
            "mem_util_pct": dist_stats([s["mem_util_pct"] for s in gpu_samples]),
            "sm_clock_mhz": dist_stats([s["sm_clock_mhz"] for s in gpu_samples]),
            "power_w": dist_stats([s["power_w"] for s in gpu_samples]),
            "temp_c": dist_stats([s["temp_c"] for s in gpu_samples]),
        } if gpu_samples else {},
    }
    out_json.write_text(json.dumps(payload, indent=2))
    return payload


def run_micro_audit(out_json: Path) -> dict:
    """Isolated kernel, memory traffic, H2D DMA, launch overhead, and FP8 numerical audit."""
    apply_accepted_cpu_runtime()
    dev = torch.device("cuda:0")
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())

    def load_gpu(k: str) -> torch.Tensor:
        with safe_open(str(MODEL_DIR / idx["weight_map"][k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to(dev)

    # 1. Inspect real Layer 0 Expert 0..3 weights & scales
    sample_stats = []
    for eid in range(4):
        ep = f"model.language_model.layers.0.mlp.experts.{eid}"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w = load_gpu(f"{ep}.{proj}.weight")
            s = load_gpu(f"{ep}.{proj}.weight_scale_inv")
            ref_bf16 = dequantize_fp8_blockwise(w, s)
            r, c = w.shape
            ref_f32_rounded = (
                w.float().view(r // 128, 128, c // 128, 128) * s.float()[:, None, :, None]
            ).reshape(r, c).to(torch.bfloat16)
            diff = (ref_bf16.float() - ref_f32_rounded.float()).abs()
            sample_stats.append({
                "eid": eid,
                "proj": proj,
                "w_shape": list(w.shape),
                "s_shape": list(s.shape),
                "w_bytes": int(w.numel() * w.element_size()),
                "s_bytes": int(s.numel() * s.element_size()),
                "s_min": float(s.min().item()),
                "s_max": float(s.max().item()),
                "s_exact_bf16_frac": float((s == s.to(torch.bfloat16).float()).float().mean().item()),
                "bf16_vs_f32_max_abs_diff": float(diff.max().item()),
                "bf16_vs_f32_nonzero_frac": float((diff > 0).float().mean().item()),
                "w_nan_count": int(torch.isnan(w.float()).sum().item()),
            })

    # 2. Check all 256 E4M3FN byte encodings against PyTorch .to(bf16)
    all_u8 = torch.arange(256, dtype=torch.uint8, device=dev)
    all_fp8_bf16 = all_u8.view(torch.float8_e4m3fn).to(torch.bfloat16)
    all_fp8_f32 = all_u8.view(torch.float8_e4m3fn).to(torch.float32)
    e4m3_to_bf16_exact_vs_f32 = bool(torch.equal(all_fp8_bf16.view(torch.uint16), all_fp8_f32.to(torch.bfloat16).view(torch.uint16)))

    # 3. Kernel/op breakdown & memory allocator churn per expert (1 expert, warmup then measure)
    ep0 = "model.language_model.layers.0.mlp.experts.0"
    gw, gs = load_gpu(f"{ep0}.gate_proj.weight"), load_gpu(f"{ep0}.gate_proj.weight_scale_inv")
    uw, us = load_gpu(f"{ep0}.up_proj.weight"), load_gpu(f"{ep0}.up_proj.weight_scale_inv")
    dw, ds = load_gpu(f"{ep0}.down_proj.weight"), load_gpu(f"{ep0}.down_proj.weight_scale_inv")
    x1 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    x24 = torch.randn((24, 2048), device=dev, dtype=torch.bfloat16)
    exp_slot_out = torch.empty((2048,), device=dev, dtype=torch.bfloat16)
    tw = torch.tensor(0.25, device=dev, dtype=torch.bfloat16)

    for _ in range(10):
        wg = dequantize_fp8_blockwise(gw, gs)
        wu = dequantize_fp8_blockwise(uw, us)
        wd = dequantize_fp8_blockwise(dw, ds)
        co = F.linear(F.silu(F.linear(x1, wg)) * F.linear(x1, wu), wd).squeeze(0)
        exp_slot_out.copy_((co * tw).to(torch.bfloat16))
    torch.cuda.synchronize(dev)

    # Exact CUDA caching allocator churn for 1 expert
    st0 = torch.cuda.memory_stats(dev)
    wg = dequantize_fp8_blockwise(gw, gs)
    wu = dequantize_fp8_blockwise(uw, us)
    wd = dequantize_fp8_blockwise(dw, ds)
    st1 = torch.cuda.memory_stats(dev)
    co = F.linear(F.silu(F.linear(x1, wg)) * F.linear(x1, wu), wd).squeeze(0)
    exp_slot_out.copy_((co * tw).to(torch.bfloat16))
    st2 = torch.cuda.memory_stats(dev)
    del wg, wu, wd, co
    torch.cuda.synchronize(dev)

    dq_alloc_bytes_1exp = st1["allocated_bytes.all.allocated"] - st0["allocated_bytes.all.allocated"]
    dq_alloc_count_1exp = st1["allocation.all.allocated"] - st0["allocation.all.allocated"]
    sw_alloc_bytes_1exp = st2["allocated_bytes.all.allocated"] - st1["allocated_bytes.all.allocated"]
    sw_alloc_count_1exp = st2["allocation.all.allocated"] - st1["allocation.all.allocated"]

    # PyTorch profiler on 10 sequential experts (for steady-state kernel counts & timings)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            wg = dequantize_fp8_blockwise(gw, gs)
            wu = dequantize_fp8_blockwise(uw, us)
            wd = dequantize_fp8_blockwise(dw, ds)
            co = F.linear(F.silu(F.linear(x1, wg)) * F.linear(x1, wu), wd).squeeze(0)
            exp_slot_out.copy_((co * tw).to(torch.bfloat16))
        torch.cuda.synchronize(dev)

    prof_rows = []
    for evt in prof.key_averages():
        if evt.self_device_time_total > 0 or evt.count >= 10:
            prof_rows.append({
                "key": evt.key,
                "count": int(evt.count),
                "calls_per_expert": round(evt.count / 10.0, 2),
                "self_cpu_us_total": round(evt.self_cpu_time_total, 2),
                "cpu_total_us": round(evt.cpu_time_total, 2),
                "self_cuda_us_total": round(evt.self_device_time_total, 2),
                "cuda_us_per_expert": round(evt.self_device_time_total / 10.0, 3),
                "cpu_us_per_expert": round(evt.cpu_time_total / 10.0, 3),
            })
    prof_rows.sort(key=lambda r: r["self_cuda_us_total"], reverse=True)

    # Separate isolated CPU dispatch vs GPU kernel timing for 320 experts (1 frame worth)
    # 1) Back-to-back async (GPU kernel pipeline latency vs CPU enqueue)
    N_BENCH = 320
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Pre-dequantized weights baseline
    wg_b = dequantize_fp8_blockwise(gw, gs)
    wu_b = dequantize_fp8_blockwise(uw, us)
    wd_b = dequantize_fp8_blockwise(dw, ds)
    torch.cuda.synchronize(dev)

    t_dq_cpu0 = time.perf_counter()
    ev_s.record()
    for _ in range(N_BENCH):
        a = dequantize_fp8_blockwise(gw, gs)
        b = dequantize_fp8_blockwise(uw, us)
        c = dequantize_fp8_blockwise(dw, ds)
    ev_e.record()
    t_dq_enqueue_ms = (time.perf_counter() - t_dq_cpu0) * 1000.0
    torch.cuda.synchronize(dev)
    t_dq_wall_sync_ms = (time.perf_counter() - t_dq_cpu0) * 1000.0
    t_dq_gpu_ms = float(ev_s.elapsed_time(ev_e))

    t_sw1_cpu0 = time.perf_counter()
    ev_s.record()
    for _ in range(N_BENCH):
        co = F.linear(F.silu(F.linear(x1, wg_b)) * F.linear(x1, wu_b), wd_b).squeeze(0)
        exp_slot_out.copy_((co * tw).to(torch.bfloat16))
    ev_e.record()
    t_sw1_enqueue_ms = (time.perf_counter() - t_sw1_cpu0) * 1000.0
    torch.cuda.synchronize(dev)
    t_sw1_wall_sync_ms = (time.perf_counter() - t_sw1_cpu0) * 1000.0
    t_sw1_gpu_ms = float(ev_s.elapsed_time(ev_e))

    t_full1_cpu0 = time.perf_counter()
    ev_s.record()
    for _ in range(N_BENCH):
        a = dequantize_fp8_blockwise(gw, gs)
        b = dequantize_fp8_blockwise(uw, us)
        c = dequantize_fp8_blockwise(dw, ds)
        co = F.linear(F.silu(F.linear(x1, a)) * F.linear(x1, b), c).squeeze(0)
        exp_slot_out.copy_((co * tw).to(torch.bfloat16))
    ev_e.record()
    t_full1_enqueue_ms = (time.perf_counter() - t_full1_cpu0) * 1000.0
    torch.cuda.synchronize(dev)
    t_full1_wall_sync_ms = (time.perf_counter() - t_full1_cpu0) * 1000.0
    t_full1_gpu_ms = float(ev_s.elapsed_time(ev_e))

    # Standalone H2D DMA microbench on copy_stream (EXPERT_TOTAL_BYTES = 3,146,496)
    pin_slots = [torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(8)]
    for ps in pin_slots:
        ps.fill_(42)
    gpu_buf = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, device=dev)
    vram_cache_row = torch.empty(EXPERT_TOTAL_BYTES, dtype=torch.uint8, device=dev)
    copy_s = torch.cuda.Stream(device=dev)
    for _ in range(10):
        with torch.cuda.stream(copy_s):
            gpu_buf.copy_(pin_slots[0], non_blocking=True)
    torch.cuda.synchronize(dev)

    h2d_events = []
    t_h2d_cpu0 = time.perf_counter()
    with torch.cuda.stream(copy_s):
        for i in range(100):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(copy_s)
            gpu_buf.copy_(pin_slots[i % 8], non_blocking=True)
            e1.record(copy_s)
            h2d_events.append((e0, e1))
    t_h2d_enq_ms = (time.perf_counter() - t_h2d_cpu0) * 1000.0
    torch.cuda.synchronize(dev)
    h2d_durs = [float(a.elapsed_time(b)) for a, b in h2d_events]
    h2d_bws = [(EXPERT_TOTAL_BYTES / 1e9) / (ms / 1000.0) for ms in h2d_durs]

    # Standalone maybe_admit D2D copy_ microbench
    d2d_events = []
    for _ in range(100):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        vram_cache_row.copy_(gpu_buf, non_blocking=True)
        e1.record()
        d2d_events.append((e0, e1))
    torch.cuda.synchronize(dev)
    d2d_durs = [float(a.elapsed_time(b)) for a, b in d2d_events]

    payload = {
        "mode": "micro",
        "e4m3_to_bf16_exact_vs_f32_to_bf16_for_all_256_codes": e4m3_to_bf16_exact_vs_f32,
        "expert_sample_semantics": sample_stats,
        "allocator_per_expert": {
            "dequant_alloc_bytes": int(dq_alloc_bytes_1exp),
            "dequant_alloc_mib": round(dq_alloc_bytes_1exp / (1024.0 ** 2), 4),
            "dequant_alloc_count": int(dq_alloc_count_1exp),
            "swiglu_alloc_bytes": int(sw_alloc_bytes_1exp),
            "swiglu_alloc_count": int(sw_alloc_count_1exp),
        },
        "profiler_top_events_per_expert": prof_rows[:25],
        "bench_320_experts": {
            "dequant_only": {
                "enqueue_ms": round(t_dq_enqueue_ms, 3),
                "wall_sync_ms": round(t_dq_wall_sync_ms, 3),
                "gpu_ms": round(t_dq_gpu_ms, 3),
                "per_expert_us": round(t_dq_gpu_ms * 1000.0 / N_BENCH, 2),
            },
            "swiglu_m1_predequant": {
                "enqueue_ms": round(t_sw1_enqueue_ms, 3),
                "wall_sync_ms": round(t_sw1_wall_sync_ms, 3),
                "gpu_ms": round(t_sw1_gpu_ms, 3),
                "per_expert_us": round(t_sw1_gpu_ms * 1000.0 / N_BENCH, 2),
            },
            "dequant_plus_swiglu_m1": {
                "enqueue_ms": round(t_full1_enqueue_ms, 3),
                "wall_sync_ms": round(t_full1_wall_sync_ms, 3),
                "gpu_ms": round(t_full1_gpu_ms, 3),
                "per_expert_us": round(t_full1_gpu_ms * 1000.0 / N_BENCH, 2),
            },
            "dequant_share_of_expert_gpu_pct": round(100.0 * t_dq_gpu_ms / t_full1_gpu_ms, 2),
        },
        "standalone_h2d_100x": {
            "bytes_per_transfer": EXPERT_TOTAL_BYTES,
            "enqueue_ms_total_100x": round(t_h2d_enq_ms, 3),
            "dma_ms": dist_stats(h2d_durs),
            "bandwidth_gbps": dist_stats(h2d_bws),
        },
        "standalone_d2d_admit_100x": {
            "bytes_per_transfer": EXPERT_TOTAL_BYTES,
            "dma_ms": dist_stats(d2d_durs),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))
    return payload


class Exp18Fp8H2dAuditEngine(PromotedDrama3Engine):
    """Strictly read-only instrumented subclass of PromotedDrama3Engine.

    Records non-blocking CUDA Events on BOTH `default_stream` and `copy_stream`
    relative to a single phase/frame origin event, evaluating all events only AFTER
    PromotedDrama3Engine's existing phase/frame `torch.cuda.synchronize()`.
    Zero mid-layer/mid-frame CPU synchronization is added.
    """

    def __init__(self, model_dir: Path) -> None:
        super().__init__(model_dir, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False)
        self._trace_mode: str | None = None  # "prefill" | "ar" | None
        self._cur_frame_idx = -1
        self._ev_origin: torch.cuda.Event | None = None
        self._t_cpu_origin: float = 0.0
        self._alloc_origin_bytes: int = 0
        self._alloc_origin_count: int = 0
        self._cur_layer_recs: list[dict] = []
        self._prefill_record: dict | None = None
        self._ar_frame_records: list[dict] = []

    def reset_promoted_stats(self, clear_prefill: bool = True) -> None:
        # `generate()` calls this at L705 cleanly AFTER prefill + first decode_frame sync (L693, L700).
        if not clear_prefill and self._cur_layer_recs and self._prefill_record is None:
            self._prefill_record = self._finalize_phase_events("prefill", frame_idx=-1)
        super().reset_promoted_stats(clear_prefill=clear_prefill)

    def check_vram_guard(self, tag: str) -> float:
        res_mib = super().check_vram_guard(tag)
        # Called right after L722 torch.cuda.synchronize(self.device) at end of each AR frame
        if tag.startswith("promoted_f") and self._cur_layer_recs:
            fidx = int(tag.split("promoted_f")[1])
            self._ar_frame_records.append(self._finalize_phase_events("ar", frame_idx=fidx))
        return res_mib

    def _finalize_phase_events(self, kind: str, frame_idx: int) -> dict:
        assert self._ev_origin is not None
        origin = self._ev_origin
        st_now = torch.cuda.memory_stats(self.device)
        alloc_delta_bytes = st_now["allocated_bytes.all.allocated"] - self._alloc_origin_bytes
        alloc_delta_count = st_now["allocation.all.allocated"] - self._alloc_origin_count

        h2d_intervals: list[tuple[float, float]] = []
        dq_intervals: list[tuple[float, float]] = []
        dq_cached_intervals: list[tuple[float, float]] = []
        dq_miss_intervals: list[tuple[float, float]] = []
        sw_intervals: list[tuple[float, float]] = []
        admit_intervals: list[tuple[float, float]] = []
        dense_intervals: list[tuple[float, float]] = []
        all_default_intervals: list[tuple[float, float]] = []

        layers_summary = []
        for rec in self._cur_layer_recs:
            e_ent = float(origin.elapsed_time(rec["ev_entry"]))
            e_topk = float(origin.elapsed_time(rec["ev_topk"]))
            e_se = float(origin.elapsed_time(rec["ev_se"]))
            e_exit = float(origin.elapsed_time(rec["ev_exit"]))

            dense_ms = max(0.0, e_topk - e_ent)
            se_ms = max(0.0, e_se - e_topk)
            dense_intervals.append((e_ent, e_se))
            all_default_intervals.append((e_ent, e_se))

            cached_dq_ms = 0.0
            cached_sw_ms = 0.0
            cached_ops = []
            for cd in rec["cached_events"]:
                t0 = float(origin.elapsed_time(cd["ev_dq0"]))
                t1 = float(origin.elapsed_time(cd["ev_dq1"]))
                t2 = float(origin.elapsed_time(cd["ev_comp1"]))
                dq_ms = max(0.0, t1 - t0)
                sw_ms = max(0.0, t2 - t1)
                cached_dq_ms += dq_ms
                cached_sw_ms += sw_ms
                dq_intervals.append((t0, t1))
                dq_cached_intervals.append((t0, t1))
                sw_intervals.append((t1, t2))
                all_default_intervals.append((t0, t2))
                cached_ops.append({"eid": cd["eid"], "dq_s": t0, "dq_e": t1, "comp_e": t2, "dq_ms": dq_ms, "sw_ms": sw_ms})

            miss_h2d_sum_ms = 0.0
            miss_h2d_wait_stall_ms = 0.0
            miss_dq_ms = 0.0
            miss_sw_ms = 0.0
            miss_ops = []
            for md in rec["miss_events"]:
                hs = float(origin.elapsed_time(md["ev_h2d_0"]))
                he = float(origin.elapsed_time(md["ev_h2d_1"]))
                ws = float(origin.elapsed_time(md["ev_wait_start"]))
                t0 = float(origin.elapsed_time(md["ev_dq0"]))
                t1 = float(origin.elapsed_time(md["ev_dq1"]))
                t2 = float(origin.elapsed_time(md["ev_comp1"]))

                hd_ms = max(0.0, he - hs)
                wait_stall_ms = max(0.0, t0 - ws)
                dq_ms = max(0.0, t1 - t0)
                sw_ms = max(0.0, t2 - t1)

                miss_h2d_sum_ms += hd_ms
                miss_h2d_wait_stall_ms += wait_stall_ms
                miss_dq_ms += dq_ms
                miss_sw_ms += sw_ms

                h2d_intervals.append((hs, he))
                dq_intervals.append((t0, t1))
                dq_miss_intervals.append((t0, t1))
                sw_intervals.append((t1, t2))
                all_default_intervals.append((t0, t2))
                miss_ops.append({
                    "idx": md["idx"],
                    "eid": md["eid"],
                    "wave": md["wave"],
                    "is_final_wave": md["is_final_wave"],
                    "h2d_s": round(hs, 4),
                    "h2d_e": round(he, 4),
                    "h2d_ms": round(hd_ms, 4),
                    "wait_start": round(ws, 4),
                    "wait_stall_ms": round(wait_stall_ms, 4),
                    "dq_s": round(t0, 4),
                    "dq_e": round(t1, 4),
                    "dq_ms": round(dq_ms, 4),
                    "comp_e": round(t2, 4),
                    "sw_ms": round(sw_ms, 4),
                    "io_wake_rel_ms": round(md["io_wake_rel_ms"], 4),
                })

            admit_ms = 0.0
            admit_s = e_se
            for ad_s, ad_e in rec["admit_events"]:
                ts = float(origin.elapsed_time(ad_s))
                te = float(origin.elapsed_time(ad_e))
                admit_ms += max(0.0, te - ts)
                admit_s = ts
                admit_intervals.append((ts, te))
                all_default_intervals.append((ts, te))

            # Residual/final add on default_stream
            res_start = e_se
            if rec["admit_events"]:
                res_start = float(origin.elapsed_time(rec["admit_events"][-1][1]))
            elif rec["miss_events"]:
                res_start = float(origin.elapsed_time(rec["miss_events"][-1]["ev_comp1"]))
            elif rec["cached_events"]:
                res_start = float(origin.elapsed_time(rec["cached_events"][-1]["ev_comp1"]))
            res_add_ms = max(0.0, e_exit - res_start)
            all_default_intervals.append((res_start, e_exit))

            layers_summary.append({
                "lid": rec["lid"],
                "seq_len": rec["seq_len"],
                "hits": rec["hits"],
                "misses": rec["misses"],
                "entry_gpu_ms": round(e_ent, 4),
                "se_done_gpu_ms": round(e_se, 4),
                "exit_gpu_ms": round(e_exit, 4),
                "dense_attn_router_gpu_ms": round(dense_ms, 4),
                "se_gpu_ms": round(se_ms, 4),
                "cached_dq_gpu_ms": round(cached_dq_ms, 4),
                "cached_sw_gpu_ms": round(cached_sw_ms, 4),
                "miss_h2d_sum_ms": round(miss_h2d_sum_ms, 4),
                "miss_h2d_wait_stall_ms": round(miss_h2d_wait_stall_ms, 4),
                "miss_dq_gpu_ms": round(miss_dq_ms, 4),
                "miss_sw_gpu_ms": round(miss_sw_ms, 4),
                "admit_gpu_ms": round(admit_ms, 4),
                "res_add_gpu_ms": round(res_add_ms, 4),
                "total_dq_gpu_ms": round(cached_dq_ms + miss_dq_ms, 4),
                "total_sw_gpu_ms": round(cached_sw_ms + miss_sw_ms, 4),
                "cpu_entry_rel_ms": round(rec["cpu_entry_rel_ms"], 4),
                "cpu_before_tolist_rel_ms": round(rec["cpu_before_tolist_rel_ms"], 4),
                "cpu_after_tolist_rel_ms": round(rec["cpu_after_tolist_rel_ms"], 4),
                "tolist_wall_ms": round(rec["tolist_wall_ms"], 4),
                "cpu_submit_done_rel_ms": round(rec["cpu_submit_done_rel_ms"], 4),
                "cpu_dq_dispatch_ms": round(rec["cpu_dq_dispatch_ms"], 4),
                "cpu_sw_dispatch_ms": round(rec["cpu_sw_dispatch_ms"], 4),
                "io_wait_wall_ms": round(rec["io_wait_wall_ms"], 4),
                "cpu_exit_rel_ms": round(rec["cpu_exit_rel_ms"], 4),
                "waves": rec["waves"],
                "miss_ops": miss_ops,
            })

        h2d_union = interval_union_len(h2d_intervals)
        dq_union = interval_union_len(dq_intervals)
        def_union = interval_union_len(all_default_intervals)
        ov_h2d_dq = interval_intersection_len(h2d_intervals, dq_intervals)
        ov_h2d_def = interval_intersection_len(h2d_intervals, all_default_intervals)

        self._cur_layer_recs.clear()
        self._ev_origin = None
        return {
            "kind": kind,
            "frame_idx": frame_idx,
            "alloc_delta_bytes": int(alloc_delta_bytes),
            "alloc_delta_count": int(alloc_delta_count),
            "h2d_union_ms": round(h2d_union, 4),
            "dq_union_ms": round(dq_union, 4),
            "default_stream_busy_ms": round(def_union, 4),
            "overlap_h2d_dq_ms": round(ov_h2d_dq, 4),
            "overlap_h2d_default_ms": round(ov_h2d_def, 4),
            "h2d_overlapped_by_default_pct": round(100.0 * ov_h2d_def / h2d_union, 2) if h2d_union > 0 else 0.0,
            "dq_overlapped_by_h2d_pct": round(100.0 * ov_h2d_dq / dq_union, 2) if dq_union > 0 else 0.0,
            "layers": layers_summary,
        }

    @torch.no_grad()
    def forward_backbone(
        self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State, pos_int: int | None = None
    ) -> torch.Tensor:
        seq_len = int(frames.shape[0])
        default_stream = torch.cuda.current_stream(self.device)
        self._ev_origin = torch.cuda.Event(enable_timing=True)
        self._ev_origin.record(default_stream)
        self._t_cpu_origin = time.perf_counter()
        st0 = torch.cuda.memory_stats(self.device)
        self._alloc_origin_bytes = st0["allocated_bytes.all.allocated"]
        self._alloc_origin_count = st0["allocation.all.allocated"]
        self._cur_layer_recs = []
        self._trace_mode = "ar" if seq_len == 1 else "prefill"
        try:
            return super().forward_backbone(frames, positions, state, pos_int=pos_int)
        finally:
            self._trace_mode = None

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if self._trace_mode is None:
            return super()._run_backbone_layer(lid, x, positions, state)

        t_layer_entry_rel = (time.perf_counter() - self._t_cpu_origin) * 1000.0
        default_stream = torch.cuda.current_stream(self.device)
        ev_entry = torch.cuda.Event(enable_timing=True)
        ev_topk = torch.cuda.Event(enable_timing=True)
        ev_se = torch.cuda.Event(enable_timing=True)
        ev_exit = torch.cuda.Event(enable_timing=True)
        ev_entry.record(default_stream)

        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            in_qkv = self._get_dense_gpu(f"{p}.linear_attn.in_proj_qkv.weight")
            in_z = self._get_dense_gpu(f"{p}.linear_attn.in_proj_z.weight")
            in_b = self._get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight")
            in_a = self._get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight")
            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")
            out_proj = self._get_dense_gpu(f"{p}.linear_attn.out_proj.weight")

            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            conv_state = state.conv_states[lid]

            if seq_len == 1:
                if self._use_cpu_pos and self._cur_decode_pos is not None:
                    pos_gt0 = self._cur_decode_pos > 0
                else:
                    ts0 = time.perf_counter()
                    pos_gt0 = int(positions[0].item()) > 0
                    self.positions_sync_s += time.perf_counter() - ts0
            else:
                pos_gt0 = False

            if seq_len == 1 and pos_gt0:
                cat_qkv = torch.cat([conv_state, mixed_qkv], dim=-1).to(conv_w.dtype)
                conv_state.copy_(cat_qkv[:, :, -conv_state.shape[-1] :])
                mixed_qkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=conv_w.shape[0])[:, :, -1:])
            else:
                k_dim = conv_state.shape[-1]
                conv_state.copy_(F.pad(mixed_qkv, (max(0, k_dim - seq_len), 0))[:, :, -k_dim:])
                mixed_qkv = F.silu(
                    F.conv1d(mixed_qkv.to(conv_w.dtype), conv_w.unsqueeze(1), None, padding=k_dim - 1, groups=conv_w.shape[0])[:, :, :seq_len]
                )
            mixed_qkv = mixed_qkv.transpose(1, 2)
            key_dim = self.tc["linear_num_key_heads"] * self.tc["linear_key_head_dim"]
            val_dim = self.tc["linear_num_value_heads"] * self.tc["linear_value_head_dim"]
            q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, val_dim], dim=-1)
            q = q.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            k = k.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            v = v.reshape(bsz, seq_len, self.tc["linear_num_value_heads"], self.tc["linear_value_head_dim"])
            n_rep = self.tc["linear_num_value_heads"] // self.tc["linear_num_key_heads"]
            q = q.repeat_interleave(n_rep, dim=2)
            k = k.repeat_interleave(n_rep, dim=2)
            beta = b.sigmoid()
            g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
            if seq_len == 1:
                core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
            else:
                core_out, new_rec = torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state.recurrent_states[lid])
            state.recurrent_states[lid].copy_(new_rec)
            core_out = rms_norm_gated(
                core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                g_norm_w,
                z.reshape(-1, self.tc["linear_value_head_dim"]),
                eps,
            ).reshape(bsz, seq_len, -1)
            attn_out = F.linear(core_out, out_proj)
            del mixed_qkv, z, b, a, q, k, v, core_out
        else:
            q_w = self._get_dense_gpu(f"{p}.self_attn.q_proj.weight")
            k_w = self._get_dense_gpu(f"{p}.self_attn.k_proj.weight")
            v_w = self._get_dense_gpu(f"{p}.self_attn.v_proj.weight")
            o_w = self._get_dense_gpu(f"{p}.self_attn.o_proj.weight")
            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_states, gate = torch.chunk(F.linear(h, q_w).view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(F.linear(h, k_w).view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = F.linear(h, v_w).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
            cos, sin = self._backbone_rope(positions)
            q_states, k_states = apply_partial_rope_neox(q_states, k_states, cos, sin)
            if lid in state.backbone_kv:
                pk, pv = state.backbone_kv[lid]
                k_states = torch.cat([pk, k_states], dim=2)
                v_states = torch.cat([pv, v_states], dim=2)
            state.backbone_kv[lid] = (k_states, v_states)
            k_rep = k_states.repeat_interleave(n_heads // n_kv, dim=1)
            v_rep = v_states.repeat_interleave(n_heads // n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=(seq_len > 1))
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
            attn_out = F.linear(attn_out, o_w)
            del q_states, k_states, v_states, k_rep, v_rep, gate

        x = residual + attn_out
        del residual, attn_out

        post_norm_w = self._get_dense_gpu(f"{p}.post_attention_layernorm.weight")
        residual = x
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        gate_w = self._get_dense_gpu(f"{p}.mlp.gate.weight")
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
        del router_probs
        ev_topk.record(default_stream)

        se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )
        exp_acc = torch.zeros_like(h_mlp)
        ev_se.record(default_stream)

        assert self.executor is not None and self.copy_stream is not None
        cached_events: list[dict] = []
        miss_events: list[dict] = []
        admit_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        waves_info: list[dict] = []
        cpu_dq_dispatch_ms = 0.0
        cpu_sw_dispatch_ms = 0.0
        io_wait_wall_ms = 0.0

        if seq_len == 1:
            t_b4 = time.perf_counter()
            eids = top_idx[0].tolist()
            t_af = time.perf_counter()
            self.top_idx_sync_s += t_af - t_b4

            top_w_1d = top_w[0]
            h_mlp_1d = h_mlp[0]
            exp_acc_1d = exp_acc[0]

            cached_items: list[tuple[int, int, ContiguousVramExpertView]] = []
            miss_eids: list[tuple[int, int]] = []
            for k_pos, eid in enumerate(eids):
                view = self.vram_cache.lookup((lid, eid))
                if view is not None:
                    cached_items.append((k_pos, eid, view))
                else:
                    miss_eids.append((k_pos, eid))

            miss_items = []
            for k_pos, eid in miss_eids:
                slot = self._acquire_pinned_slot_syncfree()
                ep = f"{p}.mlp.experts.{eid}"
                fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                miss_items.append((k_pos, eid, fut, slot))
            t_sub_done = time.perf_counter()

            cur_in_1 = h_mlp_1d.unsqueeze(0)
            if cached_items:
                t_c0 = time.perf_counter()
                for k_pos, eid, view in cached_items:
                    ev_dq0 = torch.cuda.Event(enable_timing=True)
                    ev_dq1 = torch.cuda.Event(enable_timing=True)
                    ev_comp1 = torch.cuda.Event(enable_timing=True)
                    ev_dq0.record(default_stream)
                    td0 = time.perf_counter()
                    wg = dequantize_fp8_blockwise(view.gw, view.gs)
                    wu = dequantize_fp8_blockwise(view.uw, view.us)
                    wd = dequantize_fp8_blockwise(view.dw, view.ds)
                    td1 = time.perf_counter()
                    ev_dq1.record(default_stream)
                    co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                    self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                    td2 = time.perf_counter()
                    ev_comp1.record(default_stream)
                    cpu_dq_dispatch_ms += (td1 - td0) * 1000.0
                    cpu_sw_dispatch_ms += (td2 - td1) * 1000.0
                    cached_events.append({"eid": eid, "ev_dq0": ev_dq0, "ev_dq1": ev_dq1, "ev_comp1": ev_comp1})
                self.expert_compute_enqueue_s += time.perf_counter() - t_c0

            m = len(miss_items)
            if m > 0:
                pending: dict[Future, int] = {miss_items[idx][2]: idx for idx in range(m)}
                idx0_dispatched = False
                layer_saw_ooo = False
                wave_idx = 0

                while pending:
                    t_io0 = time.perf_counter()
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    t_io1 = time.perf_counter()
                    io_dt_ms = (t_io1 - t_io0) * 1000.0
                    io_wait_wall_ms += io_dt_ms
                    self.expert_io_wait_s += t_io1 - t_io0

                    woken_indices = sorted(pending.pop(f) for f in done)
                    is_final_wave = len(pending) == 0
                    wake_rel_ms = (t_io1 - self._t_cpu_origin) * 1000.0
                    waves_info.append({
                        "wave": wave_idx,
                        "io_wait_ms": round(io_dt_ms, 4),
                        "wake_rel_ms": round(wake_rel_ms, 4),
                        "idxs": woken_indices,
                        "is_final": is_final_wave,
                    })

                    for idx in woken_indices:
                        k_pos, eid, fut, pin_slot = miss_items[idx]
                        fut.result()
                        if idx == 0:
                            idx0_dispatched = True
                        elif not idx0_dispatched:
                            self.ooo_dispatched_before_idx0 += 1
                            layer_saw_ooo = True

                        gslot = self.gpu_slots[idx]
                        ev_h2d_0 = torch.cuda.Event(enable_timing=True)
                        ev_h2d_1 = torch.cuda.Event(enable_timing=True)
                        with torch.cuda.stream(self.copy_stream):
                            self.copy_stream.wait_event(self.slot_compute_done[idx])
                            ev_h2d_0.record(self.copy_stream)
                            gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                            ev_h2d_1.record(self.copy_stream)
                            self.slot_copy_done[idx].record(self.copy_stream)
                            self._mark_pinned_slot_pending_copy(pin_slot)
                        self.bytes_h2d += EXPERT_TOTAL_BYTES
                        self.h2d_calls += 1
                        self.experts_loaded += 1

                        t_c = time.perf_counter()
                        ev_wait_start = torch.cuda.Event(enable_timing=True)
                        ev_dq0 = torch.cuda.Event(enable_timing=True)
                        ev_dq1 = torch.cuda.Event(enable_timing=True)
                        ev_comp1 = torch.cuda.Event(enable_timing=True)
                        ev_wait_start.record(default_stream)
                        default_stream.wait_event(self.slot_copy_done[idx])
                        ev_dq0.record(default_stream)
                        td0 = time.perf_counter()
                        wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                        wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                        wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                        td1 = time.perf_counter()
                        ev_dq1.record(default_stream)
                        co = F.linear(F.silu(F.linear(cur_in_1, wg)) * F.linear(cur_in_1, wu), wd).squeeze(0)
                        self.exp_slots_buf[k_pos].copy_((co * top_w_1d[k_pos]).to(self.dtype))
                        td2 = time.perf_counter()
                        ev_comp1.record(default_stream)
                        cpu_dq_dispatch_ms += (td1 - td0) * 1000.0
                        cpu_sw_dispatch_ms += (td2 - td1) * 1000.0
                        self.expert_compute_enqueue_s += td2 - t_c

                        miss_events.append({
                            "idx": idx,
                            "eid": eid,
                            "wave": wave_idx,
                            "is_final_wave": is_final_wave,
                            "ev_h2d_0": ev_h2d_0,
                            "ev_h2d_1": ev_h2d_1,
                            "ev_wait_start": ev_wait_start,
                            "ev_dq0": ev_dq0,
                            "ev_dq1": ev_dq1,
                            "ev_comp1": ev_comp1,
                            "io_wake_rel_ms": wake_rel_ms,
                        })
                    wave_idx += 1

                if layer_saw_ooo:
                    self.layers_with_ooo += 1

                t_adm = time.perf_counter()
                ev_ad_s = torch.cuda.Event(enable_timing=True)
                ev_ad_e = torch.cuda.Event(enable_timing=True)
                ev_ad_s.record(default_stream)
                for idx in range(m):
                    _, eid, _, pin_s = miss_items[idx]
                    self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                    self.slot_compute_done[idx].record(default_stream)
                    self.free_pinned.append(pin_s)
                ev_ad_e.record(default_stream)
                admit_events.append((ev_ad_s, ev_ad_e))
                self.expert_compute_enqueue_s += time.perf_counter() - t_adm

            for kp in range(len(eids)):
                exp_acc_1d.add_(self.exp_slots_buf[kp])
            hits_cnt = len(cached_items)
            miss_cnt = len(miss_items)
        else:
            t_b4 = time.perf_counter()
            expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
            hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            t_af = time.perf_counter()
            chunk_sz = self.n_miss_slots
            chunks = [hit_experts[c_start : c_start + chunk_sz] for c_start in range(0, len(hit_experts), chunk_sz)]
            self.s4a_prefill_chunks += len(chunks)

            resident_keys = self._resident_cache_keys()
            plan: deque[tuple[int, int]] = deque(
                (ci, eid)
                for ci, chunk_eids in enumerate(chunks)
                for eid in chunk_eids
                if (lid, eid) not in resident_keys
            )

            owned_slots: dict[int, tuple[ExpertPinnedSlot, Future | None]] = {}
            prefetched: dict[tuple[int, int], tuple[Future, ExpertPinnedSlot]] = {}
            pool_cap = self._total_pinned_pool
            has_pre_resident = any((lid, eid) in resident_keys for eid in hit_experts)
            eff_pool_cap = min(pool_cap, chunk_sz) if has_pre_resident else pool_cap

            def release_slot_once(pin_s: ExpertPinnedSlot) -> None:
                sid = id(pin_s)
                owned_slots.pop(sid, None)
                self.free_pinned.append(pin_s)

            def submit_prefetch(ci: int, eid: int, blocking: bool, cur_ci: int) -> bool:
                if (ci, eid) in prefetched:
                    return True
                if blocking:
                    slot = self._acquire_pinned_slot_syncfree()
                else:
                    slot = self._try_acquire_ready_pinned_nonblocking()
                    if slot is None:
                        return False
                sid = id(slot)
                ep = f"{p}.mlp.experts.{eid}"
                try:
                    fut = self.executor.submit(self.reader.read_expert_into_slot, ep, slot)
                except BaseException:
                    self.free_pinned.append(slot)
                    raise
                owned_slots[sid] = (slot, fut)
                if len(owned_slots) > self.s4a_max_pinned_in_use:
                    self.s4a_max_pinned_in_use = len(owned_slots)
                if ci > cur_ci:
                    self.s4a_prefill_lookahead_submitted += 1
                self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
                prefetched[(ci, eid)] = (fut, slot)
                return True

            def pump_lookahead(cur_ci: int) -> None:
                while plan and len(owned_slots) < eff_pool_cap:
                    next_ci, next_eid = plan[0]
                    blocking = next_ci <= cur_ci
                    if not submit_prefetch(next_ci, next_eid, blocking=blocking, cur_ci=cur_ci):
                        break
                    plan.popleft()

            t_sub_done = time.perf_counter()
            hits_cnt = 0
            miss_cnt = 0
            global_wave = 0
            try:
                for ci, chunk_eids in enumerate(chunks):
                    pump_lookahead(ci)
                    cached_p = []
                    miss_p = []
                    for eid in chunk_eids:
                        view = self.vram_cache.lookup((lid, eid))
                        if view is not None:
                            cached_p.append((eid, view))
                            leftover = prefetched.pop((ci, eid), None)
                            if leftover is not None:
                                f_left, s_left = leftover
                                if not f_left.cancel():
                                    try:
                                        f_left.result()
                                    except BaseException:
                                        pass
                                release_slot_once(s_left)
                        else:
                            pf_item = prefetched.pop((ci, eid), None)
                            if pf_item is None:
                                if (ci, eid) in plan:
                                    plan.remove((ci, eid))
                                if not submit_prefetch(ci, eid, blocking=True, cur_ci=ci):
                                    raise RuntimeError(
                                        f"Failed blocking pinned-slot acquisition at prefill layer {lid}, chunk {ci}, expert {eid}"
                                    )
                                pf_item = prefetched.pop((ci, eid))
                            miss_p.append((eid, pf_item[0], pf_item[1]))

                    pump_lookahead(ci)
                    hits_cnt += len(cached_p)
                    miss_cnt += len(miss_p)

                    for eid, view in cached_p:
                        ev_dq0 = torch.cuda.Event(enable_timing=True)
                        ev_dq1 = torch.cuda.Event(enable_timing=True)
                        ev_comp1 = torch.cuda.Event(enable_timing=True)
                        k_pos_t, tok_idx = torch.where(expert_mask[eid])
                        ev_dq0.record(default_stream)
                        td0 = time.perf_counter()
                        wg = dequantize_fp8_blockwise(view.gw, view.gs)
                        wu = dequantize_fp8_blockwise(view.uw, view.us)
                        wd = dequantize_fp8_blockwise(view.dw, view.ds)
                        td1 = time.perf_counter()
                        ev_dq1.record(default_stream)
                        cur_in = h_mlp[tok_idx]
                        cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                        cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                        exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
                        del cur_out
                        td2 = time.perf_counter()
                        ev_comp1.record(default_stream)
                        cpu_dq_dispatch_ms += (td1 - td0) * 1000.0
                        cpu_sw_dispatch_ms += (td2 - td1) * 1000.0
                        cached_events.append({"eid": eid, "ev_dq0": ev_dq0, "ev_dq1": ev_dq1, "ev_comp1": ev_comp1})

                    m = len(miss_p)
                    if m > 0:
                        self.s4a_prefill_miss_units += 1
                        pending_p: dict[Future, int] = {miss_p[idx][1]: idx for idx in range(m)}
                        chunk_outs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * m

                        while pending_p:
                            t_io0 = time.perf_counter()
                            done_p, _ = wait(pending_p.keys(), return_when=FIRST_COMPLETED)
                            t_io1 = time.perf_counter()
                            io_dt_ms = (t_io1 - t_io0) * 1000.0
                            io_wait_wall_ms += io_dt_ms
                            self.expert_io_wait_s += t_io1 - t_io0

                            woken_p = sorted(pending_p.pop(f) for f in done_p)
                            is_final_wave = len(pending_p) == 0 and ci == len(chunks) - 1
                            wake_rel_ms = (t_io1 - self._t_cpu_origin) * 1000.0
                            waves_info.append({
                                "chunk": ci,
                                "wave": global_wave,
                                "io_wait_ms": round(io_dt_ms, 4),
                                "wake_rel_ms": round(wake_rel_ms, 4),
                                "idxs": woken_p,
                                "is_final": is_final_wave,
                            })

                            for idx in woken_p:
                                eid, fut, pin_slot = miss_p[idx]
                                fut.result()
                                if id(pin_slot) in owned_slots:
                                    owned_slots[id(pin_slot)] = (pin_slot, None)

                                gslot = self.gpu_slots[idx]
                                ev_h2d_0 = torch.cuda.Event(enable_timing=True)
                                ev_h2d_1 = torch.cuda.Event(enable_timing=True)
                                with torch.cuda.stream(self.copy_stream):
                                    self.copy_stream.wait_event(self.slot_compute_done[idx])
                                    ev_h2d_0.record(self.copy_stream)
                                    gslot.buf.copy_(pin_slot.buf, non_blocking=True)
                                    ev_h2d_1.record(self.copy_stream)
                                    self.slot_copy_done[idx].record(self.copy_stream)
                                    self._mark_pinned_slot_pending_copy(pin_slot)
                                self.bytes_h2d += EXPERT_TOTAL_BYTES
                                self.h2d_calls += 1
                                self.experts_loaded += 1

                                ev_wait_start = torch.cuda.Event(enable_timing=True)
                                ev_dq0 = torch.cuda.Event(enable_timing=True)
                                ev_dq1 = torch.cuda.Event(enable_timing=True)
                                ev_comp1 = torch.cuda.Event(enable_timing=True)
                                ev_wait_start.record(default_stream)
                                default_stream.wait_event(self.slot_copy_done[idx])
                                k_pos_t, tok_idx = torch.where(expert_mask[eid])
                                ev_dq0.record(default_stream)
                                td0 = time.perf_counter()
                                wg = dequantize_fp8_blockwise(gslot.gw, gslot.gs)
                                wu = dequantize_fp8_blockwise(gslot.uw, gslot.us)
                                wd = dequantize_fp8_blockwise(gslot.dw, gslot.ds)
                                td1 = time.perf_counter()
                                ev_dq1.record(default_stream)
                                cur_in = h_mlp[tok_idx]
                                cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
                                cur_out = cur_out * top_w[tok_idx, k_pos_t, None]
                                chunk_outs[idx] = (tok_idx, cur_out.to(exp_acc.dtype))
                                td2 = time.perf_counter()
                                ev_comp1.record(default_stream)
                                cpu_dq_dispatch_ms += (td1 - td0) * 1000.0
                                cpu_sw_dispatch_ms += (td2 - td1) * 1000.0

                                miss_events.append({
                                    "idx": idx,
                                    "eid": eid,
                                    "wave": global_wave,
                                    "is_final_wave": is_final_wave,
                                    "ev_h2d_0": ev_h2d_0,
                                    "ev_h2d_1": ev_h2d_1,
                                    "ev_wait_start": ev_wait_start,
                                    "ev_dq0": ev_dq0,
                                    "ev_dq1": ev_dq1,
                                    "ev_comp1": ev_comp1,
                                    "io_wake_rel_ms": wake_rel_ms,
                                })

                            if plan and len(owned_slots) < eff_pool_cap:
                                pump_lookahead(ci)
                            global_wave += 1

                        ev_ad_s = torch.cuda.Event(enable_timing=True)
                        ev_ad_e = torch.cuda.Event(enable_timing=True)
                        ev_ad_s.record(default_stream)
                        for idx in range(m):
                            eid, _, pin_s = miss_p[idx]
                            tok_idx, co_t = chunk_outs[idx]  # type: ignore[misc]
                            exp_acc.index_add_(0, tok_idx, co_t)
                            self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)
                            self.slot_compute_done[idx].record(default_stream)
                            release_slot_once(pin_s)
                        ev_ad_e.record(default_stream)
                        admit_events.append((ev_ad_s, ev_ad_e))
                        del chunk_outs
            finally:
                for _, (f_rem, s_rem) in prefetched.items():
                    if not f_rem.cancel():
                        try:
                            f_rem.result()
                        except BaseException:
                            pass
                    if id(s_rem) in owned_slots:
                        release_slot_once(s_rem)
                prefetched.clear()
                for sid in list(owned_slots.keys()):
                    s_rem, f_rem = owned_slots[sid]
                    if f_rem is not None and not f_rem.done():
                        if not f_rem.cancel():
                            try:
                                f_rem.result()
                            except BaseException:
                                pass
                    release_slot_once(s_rem)

        out = residual + (exp_acc + se_out).view_as(residual)
        ev_exit.record(default_stream)
        t_layer_exit_rel = (time.perf_counter() - self._t_cpu_origin) * 1000.0

        self._cur_layer_recs.append({
            "lid": lid,
            "seq_len": seq_len,
            "hits": hits_cnt,
            "misses": miss_cnt,
            "ev_entry": ev_entry,
            "ev_topk": ev_topk,
            "ev_se": ev_se,
            "ev_exit": ev_exit,
            "cached_events": cached_events,
            "miss_events": miss_events,
            "admit_events": admit_events,
            "waves": waves_info,
            "cpu_entry_rel_ms": t_layer_entry_rel,
            "cpu_before_tolist_rel_ms": (t_b4 - self._t_cpu_origin) * 1000.0,
            "cpu_after_tolist_rel_ms": (t_af - self._t_cpu_origin) * 1000.0,
            "tolist_wall_ms": (t_af - t_b4) * 1000.0,
            "cpu_submit_done_rel_ms": (t_sub_done - self._t_cpu_origin) * 1000.0,
            "cpu_dq_dispatch_ms": cpu_dq_dispatch_ms,
            "cpu_sw_dispatch_ms": cpu_sw_dispatch_ms,
            "io_wait_wall_ms": io_wait_wall_ms,
            "cpu_exit_rel_ms": t_layer_exit_rel,
        })
        return out


def replay_ar_counterfactuals(ar_frames: list[dict], scale_dq: float, scale_h2d: float, scale_cpu_dq: float | None = None) -> dict:
    """Discrete-event timeline replay across all 29 AR frames (1,160 layers).

    Models exact 3-resource dependencies (`t_cpu`, `t_gpu` on default_stream, `t_copy` on copy_stream)
    using exact per-layer measured CPU dispatch times (`cpu_dq_dispatch_ms`, `cpu_sw_dispatch_ms`),
    GPU kernel durations, H2D DMA durations, and NVMe wake offsets relative to `submit_done`.
    """
    if scale_cpu_dq is None:
        scale_cpu_dq = scale_dq
    frame_bb_totals = []
    for fr in ar_frames:
        t_cpu = fr["layers"][0]["cpu_entry_rel_ms"] if fr["layers"] else 0.0
        t_gpu = 0.0
        t_copy = 0.0
        for lrec in fr["layers"]:
            cpu_dense_enq = max(0.0, lrec["cpu_before_tolist_rel_ms"] - lrec["cpu_entry_rel_ms"])
            t_gpu = max(t_gpu, t_cpu) + lrec["dense_attn_router_gpu_ms"] + lrec["se_gpu_ms"]
            t_cpu = t_cpu + cpu_dense_enq
            t_cpu = max(t_cpu, t_gpu) + 0.035

            sub_dt = max(0.0, lrec["cpu_submit_done_rel_ms"] - lrec["cpu_after_tolist_rel_ms"])
            t_submit_done = t_cpu + sub_dt
            t_cpu = t_submit_done

            n_exp = max(1, lrec["hits"] + lrec["misses"])
            cpu_per_exp_dq = lrec["cpu_dq_dispatch_ms"] / n_exp
            cpu_per_exp_sw = lrec["cpu_sw_dispatch_ms"] / n_exp

            hits = lrec["hits"]
            if hits > 0:
                c_dq = lrec["cached_dq_gpu_ms"] * scale_dq
                c_sw = lrec["cached_sw_gpu_ms"]
                t_gpu = max(t_gpu, t_cpu) + c_dq + c_sw
                t_cpu += hits * (cpu_per_exp_dq * scale_cpu_dq + cpu_per_exp_sw)

            waves = {}
            for mo in lrec["miss_ops"]:
                waves.setdefault(mo["wave"], []).append(mo)
            for w_id in sorted(waves.keys()):
                w_ops = waves[w_id]
                orig_nvme_off = max(0.0, w_ops[0]["io_wake_rel_ms"] - lrec["cpu_submit_done_rel_ms"])
                t_nvme_ready = t_submit_done + orig_nvme_off
                t_cpu = max(t_cpu, t_nvme_ready)
                for mo in w_ops:
                    t_copy = max(t_copy, t_cpu) + mo["h2d_ms"] * scale_h2d
                    t_gpu = max(t_gpu, t_cpu, t_copy) + mo["dq_ms"] * scale_dq + mo["sw_ms"]
                    t_cpu += cpu_per_exp_dq * scale_cpu_dq + cpu_per_exp_sw

            if lrec["misses"] > 0:
                t_gpu = max(t_gpu, t_cpu) + lrec["admit_gpu_ms"] + lrec["res_add_gpu_ms"]
                t_cpu += 0.12
            else:
                t_gpu = max(t_gpu, t_cpu) + lrec["res_add_gpu_ms"]
        frame_bb_totals.append(max(t_cpu, t_gpu))
    return {
        "scale_dq": round(scale_dq, 4),
        "scale_cpu_dq": round(scale_cpu_dq, 4),
        "scale_h2d": round(scale_h2d, 4),
        "sum_29f_bb_s": round(sum(frame_bb_totals) / 1000.0, 4),
        "mean_frame_bb_ms": round(float(np.mean(frame_bb_totals)), 3),
    }


def replay_prefill_counterfactuals(pf_rec: dict, scale_dq: float, scale_h2d: float, scale_cpu_dq: float | None = None, async_no_where: bool = False) -> dict:
    """Discrete-event timeline replay across all 40 Prefill layers (`2,731` misses).

    Models Prefill's current serialized per-miss `torch.where()` sync (`async_no_where=False`)
    vs removing `torch.where()` sync so `copy_stream` overlaps `default_stream` (`async_no_where=True`).
    Note: `S4_A` lookahead (`24` pinned slots, `io_workers=4`) reads future experts asynchronously;
    each wave's NVMe completion time `t_nvme_ready` is anchored to its measured offset from layer start.
    """
    if scale_cpu_dq is None:
        scale_cpu_dq = scale_dq
    t_cpu = 0.0
    t_gpu = 0.0
    t_copy = 0.0
    for lrec in pf_rec["layers"]:
        # Dense backbone attention/router/SE runs on default_stream
        t_layer0 = t_cpu
        t_gpu = max(t_gpu, t_cpu) + lrec["dense_attn_router_gpu_ms"] + lrec["se_gpu_ms"]
        cpu_dense_enq = max(0.0, lrec["cpu_before_tolist_rel_ms"] - lrec["cpu_entry_rel_ms"])
        t_cpu = t_cpu + cpu_dense_enq
        t_cpu = max(t_cpu, t_gpu) + max(0.0, lrec["tolist_wall_ms"] - (lrec["dense_attn_router_gpu_ms"] + lrec["se_gpu_ms"])) * 0.1
        sub_dt = max(0.0, lrec["cpu_submit_done_rel_ms"] - lrec["cpu_after_tolist_rel_ms"])
        t_cpu += sub_dt
        t_submit = t_cpu

        n_miss = max(1, lrec["misses"])
        cpu_dq_op = lrec["cpu_dq_dispatch_ms"] / n_miss
        cpu_sw_op = lrec["cpu_sw_dispatch_ms"] / n_miss

        wave_io_wait = {w["wave"]: w["io_wait_ms"] for w in lrec["waves"]}
        waves = {}
        for mo in lrec["miss_ops"]:
            waves.setdefault(mo["wave"], []).append(mo)
        for w_id in sorted(waves.keys()):
            w_ops = waves[w_id]
            orig_nvme_off = max(0.0, w_ops[0]["io_wake_rel_ms"] - lrec["cpu_submit_done_rel_ms"])
            t_cpu = max(t_cpu, t_submit + orig_nvme_off) if w_id == 0 else (t_cpu + wave_io_wait.get(w_id, 0.0))
            for mo in w_ops:
                t_copy = max(t_copy, t_cpu) + mo["h2d_ms"] * scale_h2d
                t_gpu = max(t_gpu, t_cpu, t_copy) + mo["dq_ms"] * scale_dq + mo["sw_ms"]
                t_cpu += cpu_dq_op * scale_cpu_dq + cpu_sw_op
                if not async_no_where:
                    # Current L558 `torch.where()` forces CPU wait on default_stream per miss!
                    t_cpu = max(t_cpu, t_gpu)
        t_gpu = max(t_gpu, t_cpu) + lrec["admit_gpu_ms"] + lrec["res_add_gpu_ms"]
        t_cpu += 0.2
    return {
        "scale_dq": round(scale_dq, 4),
        "scale_cpu_dq": round(scale_cpu_dq, 4),
        "scale_h2d": round(scale_h2d, 4),
        "async_no_where": async_no_where,
        "prefill_bb_s": round(max(t_cpu, t_gpu) / 1000.0, 4),
    }


def run_timeline_audit(out_json: Path, out_wav: Path) -> dict:
    assert sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py") == EXPECTED_PROD_SHA256
    apply_accepted_cpu_runtime()
    mem_before = read_meminfo_mib()
    gpu_before = probe_gpu_clean()

    t_init0 = time.perf_counter()
    engine = Exp18Fp8H2dAuditEngine(MODEL_DIR)
    init_s = time.perf_counter() - t_init0

    res = engine.generate(PROMPT_TEXT, out_wav=out_wav, seed=42)
    mem_after = read_meminfo_mib()
    gpu_after = probe_gpu_clean()
    peak_rss_mib = psutil.Process().memory_info().rss / (1024.0 ** 2)
    parity = verify_run_parity(res, out_wav)
    if not parity["parity_ok"]:
        raise RuntimeError(f"Parity verification failed in timeline mode: {parity}")

    pf = engine._prefill_record
    ar = engine._ar_frame_records
    assert pf is not None and len(ar) == EXPECTED_FRAMES

    # Aggregate Prefill metrics
    pf_layers = pf["layers"]
    pf_agg = {
        "alloc_delta_gib": round(pf["alloc_delta_bytes"] / (1024.0 ** 3), 4),
        "alloc_delta_count": pf["alloc_delta_count"],
        "hits_total": sum(l["hits"] for l in pf_layers),
        "misses_total": sum(l["misses"] for l in pf_layers),
        "dense_attn_router_gpu_ms": round(sum(l["dense_attn_router_gpu_ms"] for l in pf_layers), 3),
        "se_gpu_ms": round(sum(l["se_gpu_ms"] for l in pf_layers), 3),
        "cached_dq_gpu_ms": round(sum(l["cached_dq_gpu_ms"] for l in pf_layers), 3),
        "miss_dq_gpu_ms": round(sum(l["miss_dq_gpu_ms"] for l in pf_layers), 3),
        "total_dq_gpu_ms": round(sum(l["total_dq_gpu_ms"] for l in pf_layers), 3),
        "total_sw_gpu_ms": round(sum(l["total_sw_gpu_ms"] for l in pf_layers), 3),
        "admit_gpu_ms": round(sum(l["admit_gpu_ms"] for l in pf_layers), 3),
        "h2d_sum_ms": round(sum(l["miss_h2d_sum_ms"] for l in pf_layers), 3),
        "h2d_union_ms": pf["h2d_union_ms"],
        "h2d_wait_stall_gpu_ms": round(sum(l["miss_h2d_wait_stall_ms"] for l in pf_layers), 3),
        "default_stream_busy_ms": pf["default_stream_busy_ms"],
        "overlap_h2d_dq_ms": pf["overlap_h2d_dq_ms"],
        "overlap_h2d_default_ms": pf["overlap_h2d_default_ms"],
        "h2d_overlapped_by_default_pct": pf["h2d_overlapped_by_default_pct"],
        "dq_overlapped_by_h2d_pct": pf["dq_overlapped_by_h2d_pct"],
        "io_wait_wall_ms": round(sum(l["io_wait_wall_ms"] for l in pf_layers), 3),
        "cpu_dq_dispatch_ms": round(sum(l["cpu_dq_dispatch_ms"] for l in pf_layers), 3),
        "cpu_sw_dispatch_ms": round(sum(l["cpu_sw_dispatch_ms"] for l in pf_layers), 3),
        "all_h2d_ms": dist_stats([m["h2d_ms"] for l in pf_layers for m in l["miss_ops"]]),
        "all_miss_dq_ms": dist_stats([m["dq_ms"] for l in pf_layers for m in l["miss_ops"]]),
        "all_miss_wait_stall_ms": dist_stats([m["wait_stall_ms"] for l in pf_layers for m in l["miss_ops"]]),
        # Exposed final-wave Prefill tail GPU work after last wave's FIRST_COMPLETED wake
        "final_wave_dq_gpu_ms": round(sum(m["dq_ms"] for l in pf_layers for m in l["miss_ops"] if m["is_final_wave"]), 3),
        "final_wave_sw_gpu_ms": round(sum(m["sw_ms"] for l in pf_layers for m in l["miss_ops"] if m["is_final_wave"]), 3),
        "final_wave_wait_stall_ms": round(sum(m["wait_stall_ms"] for l in pf_layers for m in l["miss_ops"] if m["is_final_wave"]), 3),
    }

    # Aggregate AR metrics (29 frames, 1,160 layers)
    ar_layers = [l for fr in ar for l in fr["layers"]]
    ar_miss_ops = [m for l in ar_layers for m in l["miss_ops"]]

    # Track how much dequant runs in Cached vs Early-Wave Miss vs Final-Wave Miss
    # AND distinguish Layer l-1 final tail impact on Layer l's top_idx[0].tolist()!
    final_wave_dq_ms = sum(m["dq_ms"] for m in ar_miss_ops if m["is_final_wave"])
    final_wave_sw_ms = sum(m["sw_ms"] for m in ar_miss_ops if m["is_final_wave"])
    final_wave_h2d_stall_ms = sum(m["wait_stall_ms"] for m in ar_miss_ops if m["is_final_wave"])
    early_wave_dq_ms = sum(m["dq_ms"] for m in ar_miss_ops if not m["is_final_wave"])
    early_wave_h2d_stall_ms = sum(m["wait_stall_ms"] for m in ar_miss_ops if not m["is_final_wave"])

    # Compute exact inter-layer tail spilling past Layer l's cpu_before_tolist (l > 0)
    tail_overlap_tolist_ms = 0.0
    prev_tail_breakdown = {"h2d_stall": 0.0, "dq": 0.0, "sw": 0.0, "admit_res": 0.0}
    for fr in ar:
        fl = fr["layers"]
        for i in range(1, len(fl)):
            prev_l = fl[i - 1]
            cur_l = fl[i]
            # Wait in cur_l.tolist = max(0, cur_l.se_done_gpu_ms - cur_l.cpu_before_tolist_rel_ms)
            # And prev_l finished GPU at prev_l.exit_gpu_ms.
            # How much of prev_l's FINAL WAVE + admit + res occurred after max(prev_l.final_wake_gpu_eq, ...)?
            prev_final_ops = [m for m in prev_l["miss_ops"] if m["is_final_wave"]]
            if prev_final_ops:
                # Start of final wave GPU impact: wait_start of first op in final wave
                fin_start = prev_final_ops[0]["wait_start"]
                fin_end = prev_l["exit_gpu_ms"]
                # If cur_l CPU reached before_tolist earlier than cur_l.se_done, that tail delayed tolist!
                # Specifically, Layer l-1's tail delayed Layer l's se_done by up to (fin_end - fin_start),
                # capped by actual tolist stall window:
                tolist_gap = max(0.0, cur_l["se_done_gpu_ms"] - cur_l["cpu_before_tolist_rel_ms"])
                exposed_prev = min(max(0.0, fin_end - fin_start), tolist_gap)
                tail_overlap_tolist_ms += exposed_prev
                # Attribute proportionally across the components inside prev_l's final tail
                comp_sum = sum(m["wait_stall_ms"] + m["dq_ms"] + m["sw_ms"] for m in prev_final_ops) + prev_l["admit_gpu_ms"] + prev_l["res_add_gpu_ms"]
                if comp_sum > 0:
                    ratio = exposed_prev / comp_sum
                    prev_tail_breakdown["h2d_stall"] += ratio * sum(m["wait_stall_ms"] for m in prev_final_ops)
                    prev_tail_breakdown["dq"] += ratio * sum(m["dq_ms"] for m in prev_final_ops)
                    prev_tail_breakdown["sw"] += ratio * sum(m["sw_ms"] for m in prev_final_ops)
                    prev_tail_breakdown["admit_res"] += ratio * (prev_l["admit_gpu_ms"] + prev_l["res_add_gpu_ms"])

    ar_h2d_union_sum = sum(fr["h2d_union_ms"] for fr in ar)
    ar_dq_union_sum = sum(fr["dq_union_ms"] for fr in ar)
    ar_def_busy_sum = sum(fr["default_stream_busy_ms"] for fr in ar)
    ar_ov_h2d_dq_sum = sum(fr["overlap_h2d_dq_ms"] for fr in ar)
    ar_ov_h2d_def_sum = sum(fr["overlap_h2d_default_ms"] for fr in ar)

    ar_agg = {
        "frames": len(ar),
        "layers": len(ar_layers),
        "alloc_delta_bytes_sum": sum(fr["alloc_delta_bytes"] for fr in ar),
        "alloc_delta_gib_sum": round(sum(fr["alloc_delta_bytes"] for fr in ar) / (1024.0 ** 3), 4),
        "alloc_delta_count_sum": sum(fr["alloc_delta_count"] for fr in ar),
        "hits_total": sum(l["hits"] for l in ar_layers),
        "misses_total": sum(l["misses"] for l in ar_layers),
        "dense_attn_router_gpu_ms": dist_stats([l["dense_attn_router_gpu_ms"] for l in ar_layers]),
        "se_gpu_ms": dist_stats([l["se_gpu_ms"] for l in ar_layers]),
        "cached_dq_gpu_ms": dist_stats([l["cached_dq_gpu_ms"] for l in ar_layers]),
        "cached_sw_gpu_ms": dist_stats([l["cached_sw_gpu_ms"] for l in ar_layers]),
        "miss_dq_gpu_ms": dist_stats([l["miss_dq_gpu_ms"] for l in ar_layers]),
        "miss_sw_gpu_ms": dist_stats([l["miss_sw_gpu_ms"] for l in ar_layers]),
        "total_dq_gpu_ms_per_layer": dist_stats([l["total_dq_gpu_ms"] for l in ar_layers]),
        "total_dq_gpu_ms_per_frame": dist_stats([sum(l["total_dq_gpu_ms"] for l in fr["layers"]) for fr in ar]),
        "total_sw_gpu_ms_per_layer": dist_stats([l["total_sw_gpu_ms"] for l in ar_layers]),
        "admit_gpu_ms_per_layer": dist_stats([l["admit_gpu_ms"] for l in ar_layers]),
        "res_add_gpu_ms_per_layer": dist_stats([l["res_add_gpu_ms"] for l in ar_layers]),
        "h2d_per_transfer_ms": dist_stats([m["h2d_ms"] for m in ar_miss_ops]),
        "h2d_per_transfer_gbps": dist_stats([(EXPERT_TOTAL_BYTES / 1e9) / (m["h2d_ms"] / 1000.0) for m in ar_miss_ops if m["h2d_ms"] > 0]),
        "h2d_wait_stall_per_miss_ms": dist_stats([m["wait_stall_ms"] for m in ar_miss_ops]),
        "miss_dq_per_expert_ms": dist_stats([m["dq_ms"] for m in ar_miss_ops]),
        "miss_sw_per_expert_ms": dist_stats([m["sw_ms"] for m in ar_miss_ops]),
        "cpu_dq_dispatch_ms_per_layer": dist_stats([l["cpu_dq_dispatch_ms"] for l in ar_layers]),
        "cpu_sw_dispatch_ms_per_layer": dist_stats([l["cpu_sw_dispatch_ms"] for l in ar_layers]),
        "tolist_wall_ms_per_layer": dist_stats([l["tolist_wall_ms"] for l in ar_layers]),
        "io_wait_wall_ms_per_layer": dist_stats([l["io_wait_wall_ms"] for l in ar_layers]),
        "timeline_overlap_29f": {
            "h2d_sum_ms": round(sum(m["h2d_ms"] for m in ar_miss_ops), 3),
            "h2d_union_ms": round(ar_h2d_union_sum, 3),
            "dq_union_ms": round(ar_dq_union_sum, 3),
            "default_stream_busy_ms": round(ar_def_busy_sum, 3),
            "overlap_h2d_dq_ms": round(ar_ov_h2d_dq_sum, 3),
            "overlap_h2d_default_ms": round(ar_ov_h2d_def_sum, 3),
            "h2d_overlapped_by_default_pct": round(100.0 * ar_ov_h2d_def_sum / ar_h2d_union_sum, 2) if ar_h2d_union_sum > 0 else 0.0,
            "dq_overlapped_by_h2d_pct": round(100.0 * ar_ov_h2d_dq_sum / ar_dq_union_sum, 2) if ar_dq_union_sum > 0 else 0.0,
            "h2d_wait_stall_sum_ms": round(sum(m["wait_stall_ms"] for m in ar_miss_ops), 3),
        },
        "dequant_phase_split_ms": {
            "cached_dq_ms": round(sum(l["cached_dq_gpu_ms"] for l in ar_layers), 3),
            "early_wave_miss_dq_ms": round(early_wave_dq_ms, 3),
            "final_wave_miss_dq_ms": round(final_wave_dq_ms, 3),
            "early_wave_h2d_stall_ms": round(early_wave_h2d_stall_ms, 3),
            "final_wave_h2d_stall_ms": round(final_wave_h2d_stall_ms, 3),
            "final_wave_sw_ms": round(final_wave_sw_ms, 3),
        },
        "inter_layer_tail_exposed_in_tolist_ms": {
            "total_exposed_prev_tail_ms": round(tail_overlap_tolist_ms, 3),
            "breakdown": {k: round(v, 3) for k, v in prev_tail_breakdown.items()},
        },
    }

    # Discrete-event counterfactual simulations on exact 29-frame AR trace & 40-layer Prefill trace
    cf_base = replay_ar_counterfactuals(ar, scale_dq=1.0, scale_h2d=1.0, scale_cpu_dq=1.0)
    cf_results = {
        "baseline_replay": cf_base,
        "dq_gpu_0x_cpu_1x_h2d_1x": replay_ar_counterfactuals(ar, scale_dq=0.0, scale_h2d=1.0, scale_cpu_dq=1.0),
        "dq_gpu_0x_cpu_0x_h2d_1x": replay_ar_counterfactuals(ar, scale_dq=0.0, scale_h2d=1.0, scale_cpu_dq=0.0),
        "dq_0_33x_cpu_0_33x_h2d_1x": replay_ar_counterfactuals(ar, scale_dq=1.0 / 3.0, scale_h2d=1.0, scale_cpu_dq=1.0 / 3.0),
        "dq_0_20x_cpu_0_20x_h2d_1x": replay_ar_counterfactuals(ar, scale_dq=0.2, scale_h2d=1.0, scale_cpu_dq=0.2),
        "dq_1x_h2d_0x": replay_ar_counterfactuals(ar, scale_dq=1.0, scale_h2d=0.0, scale_cpu_dq=1.0),
        "dq_1x_h2d_0_5x": replay_ar_counterfactuals(ar, scale_dq=1.0, scale_h2d=0.5, scale_cpu_dq=1.0),
        "dq_0x_cpu_0x_h2d_0x": replay_ar_counterfactuals(ar, scale_dq=0.0, scale_h2d=0.0, scale_cpu_dq=0.0),
    }

    pf_cf_results = {
        "baseline_replay_serialized": replay_prefill_counterfactuals(pf, scale_dq=1.0, scale_h2d=1.0, scale_cpu_dq=1.0, async_no_where=False),
        "dq_0x_cpu_0x_serialized": replay_prefill_counterfactuals(pf, scale_dq=0.0, scale_h2d=1.0, scale_cpu_dq=0.0, async_no_where=False),
        "dq_0_33x_cpu_0_33x_serialized": replay_prefill_counterfactuals(pf, scale_dq=1.0 / 3.0, scale_h2d=1.0, scale_cpu_dq=1.0 / 3.0, async_no_where=False),
        "async_no_where_dq_1x_h2d_1x": replay_prefill_counterfactuals(pf, scale_dq=1.0, scale_h2d=1.0, scale_cpu_dq=1.0, async_no_where=True),
        "async_no_where_dq_0x_h2d_1x": replay_prefill_counterfactuals(pf, scale_dq=0.0, scale_h2d=1.0, scale_cpu_dq=0.0, async_no_where=True),
        "dq_1x_h2d_0x_serialized": replay_prefill_counterfactuals(pf, scale_dq=1.0, scale_h2d=0.0, scale_cpu_dq=1.0, async_no_where=False),
    }

    sample_layers = {
        "ar_f15_l10": ar[15]["layers"][10],
        "prefill_l10_first12_misses": {
            "lid": pf_layers[10]["lid"],
            "misses": pf_layers[10]["misses"],
            "h2d_wait_stall_gpu_ms": pf_layers[10]["miss_h2d_wait_stall_ms"],
            "miss_dq_gpu_ms": pf_layers[10]["miss_dq_gpu_ms"],
            "miss_ops_head12": pf_layers[10]["miss_ops"][:12],
        },
    }

    payload = {
        "mode": "timeline",
        "prod_sha256": sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py"),
        "parity": parity,
        "timings": {
            "init_s": round(init_s, 4),
            "prefill_total_s": round(float(res["prefill_s"]), 4),
            "ar_s": round(float(res["ar_s"]), 4),
            "dac_plus_tail_s": round(float(res["total_generate_e2e_s"] - res["prefill_s"] - res["ar_s"]), 4),
            "total_generate_e2e_s": round(float(res["total_generate_e2e_s"]), 4),
            "top_idx_sync_s": round(float(engine.top_idx_sync_s), 4),
            "expert_io_wait_s": round(float(engine.expert_io_wait_s), 4),
            "expert_compute_enqueue_s": round(float(engine.expert_compute_enqueue_s), 4),
            "audio_decoder_s": round(float(engine.audio_decoder_s), 4),
        },
        "ar_cache": {
            "step_counter": int(engine.vram_cache.step_counter),
            "hits": int(engine.vram_cache.hits),
            "misses": int(engine.vram_cache.misses),
            "admissions": int(engine.vram_cache.admissions),
            "evictions": int(engine.vram_cache.evictions),
            "admission_rejections": int(engine.vram_cache.admission_rejections),
        },
        "memory": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "mem_before_mib": mem_before,
            "mem_after_mib": mem_after,
        },
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "prefill_agg": pf_agg,
        "ar_agg": ar_agg,
        "ar_counterfactuals": cf_results,
        "prefill_counterfactuals": pf_cf_results,
        "sample_layers": sample_layers,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    return payload


def run_all() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("clean", "clean_run1", RUNS_DIR / "clean_run1.json", RUNS_DIR / "clean_run1.wav"),
        ("clean", "clean_run2", RUNS_DIR / "clean_run2.json", RUNS_DIR / "clean_run2.wav"),
        ("clean", "clean_run3", RUNS_DIR / "clean_run3.json", RUNS_DIR / "clean_run3.wav"),
        ("clean_monitor", "clean_monitor", RUNS_DIR / "clean_monitor.json", RUNS_DIR / "clean_monitor.wav"),
        ("native_audit", "native_audit", RUNS_DIR / "native_audit.json", RUNS_DIR / "native_audit.wav"),
        ("micro", "micro", RUNS_DIR / "micro.json", RUNS_DIR / "unused.wav"),
        ("timeline", "timeline", RUNS_DIR / "timeline.json", RUNS_DIR / "timeline.wav"),
    ]
    results = {}
    for mode, tag, jp, wp in jobs:
        print(f"[Exp18] Launching subprocess mode={mode} tag={tag} ...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "--mode",
                mode,
                "--tag",
                tag,
                "--out-json",
                str(jp),
                "--out-wav",
                str(wp),
            ],
            check=True,
        )
        print(f"[Exp18] Completed {tag} in {time.perf_counter() - t0:.2f}s", flush=True)
        results[tag] = json.loads(jp.read_text())

    clean_runs = [results["clean_run1"], results["clean_run2"], results["clean_run3"]]
    summary = {
        "clean_reference_summary": {
            "e2e_s": [r["timings"]["total_generate_e2e_s"] for r in clean_runs],
            "e2e_median_s": round(statistics.median(r["timings"]["total_generate_e2e_s"] for r in clean_runs), 4),
            "ar_s": [r["timings"]["ar_s"] for r in clean_runs],
            "ar_median_s": round(statistics.median(r["timings"]["ar_s"] for r in clean_runs), 4),
            "prefill_s": [r["timings"]["prefill_total_s"] for r in clean_runs],
            "prefill_median_s": round(statistics.median(r["timings"]["prefill_total_s"] for r in clean_runs), 4),
            "top_idx_sync_median_s": round(statistics.median(r["timings"]["top_idx_sync_s"] for r in clean_runs), 4),
            "expert_io_wait_median_s": round(statistics.median(r["timings"]["expert_io_wait_s"] for r in clean_runs), 4),
            "expert_compute_enqueue_median_s": round(statistics.median(r["timings"]["expert_compute_enqueue_s"] for r in clean_runs), 4),
            "audio_decoder_median_s": round(statistics.median(r["timings"]["audio_decoder_s"] for r in clean_runs), 4),
        },
        "runs": results,
    }
    out_path = EXP18_DIR / "experiment18_profile.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[Exp18] Wrote {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--mode", choices=["clean", "clean_monitor", "native_audit", "micro", "timeline"])
    p.add_argument("--tag", default="run")
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-wav", type=Path)
    args = p.parse_args()

    if not args.worker:
        run_all()
        return

    assert args.mode and args.out_json and args.out_wav
    if args.mode in ("clean", "clean_monitor", "native_audit"):
        run_clean_or_native(args.mode, args.out_json, args.out_wav, args.tag)
    elif args.mode == "micro":
        run_micro_audit(args.out_json)
    elif args.mode == "timeline":
        run_timeline_audit(args.out_json, args.out_wav)


if __name__ == "__main__":
    main()
