"""Experiment 23.1B-3 — Phase 3 Correctness/Fault Suite & Phase 4 Controlled Benchmark."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
REF_FRAMES_PT = REPO_ROOT / "experiments" / "exp21a" / "runs" / "gate_cap160_frames.pt"
PROD_PATH = REPO_ROOT / "src" / "drama3_optimized_engine.py"
S4A_BACKUP_PATH = REPO_ROOT / "experiments" / "exp22" / "phase9_isolated" / "promotion" / "drama3_optimized_engine.s4a_backup.py"
CAND_PATH = EXP_DIR / "exp23_1b3_candidate.py"
RAW_DIR = EXP_DIR / "raw_runs"
RAW_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_PROD_SHA = "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157"
EXPECTED_S4A_SHA = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"
EXPECTED_WAV_SHA = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8

sys.path.insert(0, str(REPO_ROOT))
from experiments.exp23_1b3.exp23_1b3_candidate import Exp23PinnedDenseStagingEngine
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_protected_hashes() -> dict[str, str]:
    hashes = {
        "src_drama3_optimized_engine.py": sha256_file(PROD_PATH),
        "s4a_immutable_backup.py": sha256_file(S4A_BACKUP_PATH),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
        "candidate_exp23_1b3.py": sha256_file(CAND_PATH),
    }
    assert hashes["src_drama3_optimized_engine.py"] == EXPECTED_PROD_SHA, f"Prod hash mismatch: {hashes}"
    assert hashes["s4a_immutable_backup.py"] == EXPECTED_S4A_SHA, f"S4_A backup hash mismatch: {hashes}"
    assert hashes["src_inference.py"] == EXPECTED_INF_SHA, f"inference.py hash mismatch: {hashes}"
    assert hashes["src_dac_codec.py"] == EXPECTED_DAC_SHA, f"dac_codec.py hash mismatch: {hashes}"
    return hashes


def read_meminfo_mib() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "SwapFree", "AnonPages"}
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, rest = line.split(":", 1)
        if k in wanted:
            out[k] = round(float(rest.strip().split()[0]) / 1024.0, 2)
    out["SwapUsed"] = round(out["SwapTotal"] - out["SwapFree"], 2)
    return out


def read_vmstat() -> dict[str, int]:
    wanted = {"pgsteal_kswapd", "pgsteal_direct", "pswpin", "pswpout", "pgmajfault"}
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in wanted:
            out[k] = int(v)
    return out


def read_proc_status_vm() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmHWM:", "VmRSS:", "VmSwap:")):
            k, rest = line.split(":", 1)
            out[k + "_MiB"] = round(float(rest.strip().split()[0]) / 1024.0, 2)
    return out


def read_nvme_stat() -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == "nvme0n1":
            return {
                "reads": int(parts[3]),
                "sectors_read": int(parts[5]),
                "rd_ticks_ms": int(parts[6]),
                "io_ticks_ms": int(parts[12]),
                "time_in_queue_ms": int(parts[13]),
            }
    return {}


def read_cpu_stat() -> tuple[int, int]:
    parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in parts[:8]]
    idle = vals[3] + vals[4]
    total = sum(vals)
    return total, idle


def read_proc_ctxt_switches() -> dict[str, int]:
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("voluntary_ctxt_switches:", "nonvoluntary_ctxt_switches:")):
            k, v = line.split(":", 1)
            out[k] = int(v.strip())
    return out


def read_gpu_query() -> dict:
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,clocks.current.sm,clocks_throttle_reasons.active",
        "--format=csv,noheader,nounits",
    ]
    line = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    p = [x.strip() for x in line.split(",")]
    return {
        "util_gpu_pct": float(p[0]),
        "util_mem_pct": float(p[1]),
        "vram_used_mib": float(p[2]),
        "temp_c": float(p[3]),
        "power_w": float(p[4]) if p[4] != "[N/A]" else None,
        "sm_clock_mhz": float(p[5]),
        "throttle_reasons": p[6],
    }


def phase3_fault_and_bytes_worker() -> None:
    apply_accepted_cpu_runtime()
    hashes = verify_protected_hashes()
    ref_engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    cand_engine = Exp23PinnedDenseStagingEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
    try:
        # 1. Bit-exactness across multi-chunk (>=16M/32M), 2M, 1M, and <64K dense tensors
        test_keys = [
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",  # 32 MiB (4x8M)
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",    # 16 MiB (2x8M)
            "model.language_model.layers.0.linear_attn.out_proj.weight",     # 16 MiB (2x8M)
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",  # 2 MiB
            "model.language_model.layers.0.mlp.gate.weight",                 # 1 MiB
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",   # 4 KiB (<64K fallback)
            "model.language_model.layers.3.self_attn.q_proj.weight",         # full-attn layer (32 or 16 MiB)
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "model.language_model.layers.3.self_attn.v_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.39.self_attn.q_proj.weight",
            "model.language_model.layers.39.mlp.shared_expert.down_proj.weight",
        ]
        exact_count = 0
        for k in test_keys:
            t_ref = ref_engine._get_dense_gpu(k)
            t_cand = cand_engine._get_dense_gpu(k)
            assert t_ref.shape == t_cand.shape and t_ref.dtype == t_cand.dtype, f"Shape/dtype mismatch on {k}"
            assert torch.equal(t_ref, t_cand), f"Tensor value mismatch on {k}"
            exact_count += 1

        # Verify staging counters updated appropriately
        assert cand_engine.staged_dense_calls == 11, f"Expected 11 staged >=64K calls, got {cand_engine.staged_dense_calls}"
        assert cand_engine.staged_dense_chunks > 11, "Multi-chunk streaming not exercised!"

        # Clear those test keys cleanly to test failure injection next
        cand_engine.vram_dense.clear()
        cand_engine.vram_dense_used_bytes = 0
        torch.cuda.empty_cache()

        # 2. Inject short preadv on chunk 2 of a 32 MiB tensor
        orig_preadv = os.preadv
        preadv_calls = {"n": 0}
        short_caught = False

        def failing_preadv(fd, buffers, offset):
            preadv_calls["n"] += 1
            if preadv_calls["n"] == 2:
                return 123  # short read mid-tensor
            return orig_preadv(fd, buffers, offset)

        os.preadv = failing_preadv  # type: ignore[assignment]
        try:
            cand_engine._get_dense_gpu("model.language_model.layers.4.linear_attn.in_proj_qkv.weight")
        except IOError:
            short_caught = True
        finally:
            os.preadv = orig_preadv  # type: ignore[assignment]
        assert short_caught, "Short staged preadv did not raise IOError!"
        assert "model.language_model.layers.4.linear_attn.in_proj_qkv.weight" not in cand_engine.vram_dense
        assert cand_engine.vram_dense_used_bytes == 0

        # 3. Inject CUDA copy failure mid-tensor on chunk 2 of a 32 MiB tensor
        torch.cuda.empty_cache()
        alloc_before_cuda_err = torch.cuda.memory_allocated(cand_engine.device)
        orig_copy = torch.Tensor.copy_
        copy_calls = {"n": 0}
        cuda_err_caught = False

        def failing_copy(self_t, src, *args, **kwargs):
            copy_calls["n"] += 1
            if copy_calls["n"] == 2:
                raise RuntimeError("Injected CUDA H2D copy failure")
            return orig_copy(self_t, src, *args, **kwargs)

        torch.Tensor.copy_ = failing_copy  # type: ignore[method-assign]
        try:
            cand_engine._get_dense_gpu("model.language_model.layers.5.linear_attn.in_proj_qkv.weight")
        except RuntimeError as exc:
            if "Injected CUDA H2D copy failure" in str(exc):
                cuda_err_caught = True
        finally:
            torch.Tensor.copy_ = orig_copy  # type: ignore[method-assign]
        gc.collect()
        torch.cuda.empty_cache()
        alloc_after_cuda_err = torch.cuda.memory_allocated(cand_engine.device)
        assert cuda_err_caught, "Injected CUDA H2D copy failure was not propagated!"
        assert abs(alloc_after_cuda_err - alloc_before_cuda_err) < 4096, (
            f"VRAM leaked after CUDA copy error: before={alloc_before_cuda_err}, after={alloc_after_cuda_err}"
        )
    finally:
        ref_engine.close()
        cand_engine.close()

    # 4. Verify post-release safety blocks _get_dense_gpu and clears staging/pinned state
    post_release_blocked = False
    try:
        cand_engine._get_dense_gpu("model.language_model.layers.6.linear_attn.in_proj_qkv.weight")
    except RuntimeError:
        post_release_blocked = True
    assert post_release_blocked, "Released engine must block further _get_dense_gpu calls!"
    assert len(cand_engine._dense_stage_bufs) == 0, "Staging buffers were not freed on close()"
    assert cand_engine.vram_cache.resident_count() == 0, "Cache resident count != 0 after close()"

    res = {
        "bit_exact_dense_tensors_tested": exact_count,
        "staged_calls_checked": 11,
        "short_preadv_chunk2_caught": short_caught,
        "cuda_copy_failure_chunk2_caught": cuda_err_caught,
        "vram_after_cuda_err_delta_bytes": int(alloc_after_cuda_err - alloc_before_cuda_err),
        "post_release_blocked": post_release_blocked,
        "cache_resident_after_close": cand_engine.vram_cache.resident_count(),
        "staging_bufs_after_close": len(cand_engine._dense_stage_bufs),
        "hashes": hashes,
    }
    (EXP_DIR / "phase3_fault_and_bytes.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def phase3_repeated_parity_worker() -> None:
    apply_accepted_cpu_runtime()
    verify_protected_hashes()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    proc = psutil.Process()
    threads_before = threading.active_count()
    rss_before = round(proc.memory_info().rss / (1024 ** 2), 2)

    runs = []
    for idx in range(2):
        eng = Exp23PinnedDenseStagingEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
        out_wav = EXP_DIR / f"phase3_cand_rep{idx + 1}.wav"
        res = eng.generate(
            "Hello world!",
            out_wav=out_wav,
            max_new_frames=200,
            temperature=0.85,
            top_k=0,
            top_p=0.9,
            seed=42,
        )
        wav_sha = sha256_file(out_wav)
        frames = res["frames"]
        assert int(frames.numel()) == 319, f"Token mismatch: {frames.numel()}"
        assert int(res["generated_frames"]) == 29, f"Frame mismatch: {res['generated_frames']}"
        assert bool(res["natural_eos"]), "Missing natural EOS!"
        assert torch.equal(frames.cpu(), ref_frames), "Token tensor differs from reference!"
        assert wav_sha == EXPECTED_WAV_SHA, f"WAV SHA mismatch: {wav_sha}"
        assert eng.vram_cache.resident_count() == 0, "Cache leak!"
        assert len(eng._dense_stage_bufs) == 0, "Staging buffer leak!"
        staged_calls = eng.staged_dense_calls
        staged_mib = round(eng.staged_dense_bytes / (1024 ** 2), 2)
        staged_chunks = eng.staged_dense_chunks
        del eng
        gc.collect()
        torch.cuda.empty_cache()
        runs.append(
            {
                "repeat_idx": idx + 1,
                "tokens": int(frames.numel()),
                "frames": int(res["generated_frames"]),
                "natural_eos": bool(res["natural_eos"]),
                "wav_sha256": wav_sha,
                "e2e_s": round(res["total_generate_e2e_s"], 4),
                "prefill_s": round(res["prefill_s"], 4),
                "ar_s": round(res["ar_s"], 4),
                "staged_dense_calls": staged_calls,
                "staged_dense_mib": staged_mib,
                "staged_dense_chunks": staged_chunks,
                "post_close_alloc_mib": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 3),
                "post_close_reserved_mib": round(torch.cuda.memory_reserved(0) / (1024 ** 2), 3),
                "post_close_rss_mib": round(proc.memory_info().rss / (1024 ** 2), 2),
                "active_threads": threading.active_count(),
            }
        )

    out = {
        "threads_before": threads_before,
        "threads_after": threading.active_count(),
        "rss_before_mib": rss_before,
        "rss_after_mib": round(proc.memory_info().rss / (1024 ** 2), 2),
        "runs": runs,
        "hashes": verify_protected_hashes(),
    }
    assert out["threads_before"] == out["threads_after"] == 1, f"Thread leak: {out}"
    (EXP_DIR / "phase3_parity_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def single_run_worker(variant: str, mode: str, run_tag: str) -> None:
    apply_accepted_cpu_runtime()
    verify_protected_hashes()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)

    nv0 = read_nvme_stat()
    vm0 = read_vmstat()
    mem_pre = read_meminfo_mib()
    cpu0 = read_cpu_stat()
    ctx0 = read_proc_ctxt_switches()
    gpu_pre = read_gpu_query()
    pcpu0 = time.process_time()

    eng = (
        PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
        if variant == "Comb17"
        else Exp23PinnedDenseStagingEngine(MODEL_DIR, audit_events=False, audit_invariants=False)
    )
    snap = {"pf": {"hits": 0, "misses": 0, "expert_io_wait_s": 0.0}, "ar": {"hits": 0, "misses": 0, "expert_io_wait_s": 0.0}, "res_after_close": -1}
    orig_reset, orig_close = eng.reset_stats, eng.close

    def _on_res():
        if eng.vram_cache.step_counter > 0:
            snap["pf"] = {
                "hits": int(eng.vram_cache.hits),
                "misses": int(eng.vram_cache.misses),
                "expert_io_wait_s": round(float(eng.expert_io_wait_s), 4),
            }
        orig_reset()

    def _on_cls():
        snap["ar"] = {
            "hits": int(eng.vram_cache.hits),
            "misses": int(eng.vram_cache.misses),
            "expert_io_wait_s": round(float(eng.expert_io_wait_s), 4),
        }
        orig_close()
        snap["res_after_close"] = int(eng.vram_cache.resident_count())

    eng.reset_stats, eng.close = _on_res, _on_cls  # type: ignore[method-assign]

    gpu_samples = []
    stop_evt = threading.Event()

    def sampler():
        while not stop_evt.wait(2.5):
            try:
                gpu_samples.append(read_gpu_query())
            except Exception:
                pass

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out_wav = RAW_DIR / f"{run_tag}.wav"
        res = eng.generate(
            "Hello world!",
            out_wav=out_wav,
            max_new_frames=200,
            temperature=0.85,
            top_k=0,
            top_p=0.9,
            seed=42,
        )
    finally:
        stop_evt.set()
        th.join(timeout=2.0)

    pcpu1 = time.process_time()
    nv1 = read_nvme_stat()
    vm1 = read_vmstat()
    mem_post = read_meminfo_mib()
    cpu1 = read_cpu_stat()
    gpu_post = read_gpu_query()
    proc_vm = read_proc_status_vm()
    ctx1 = read_proc_ctxt_switches()
    ctx = {k: ctx1[k] - ctx0[k] for k in ctx1}
    wav_sha = sha256_file(out_wav)
    out_wav.unlink(missing_ok=True)

    frames = res["frames"]
    assert int(frames.numel()) == 319 and int(res["generated_frames"]) == 29
    assert bool(res["natural_eos"]) is True
    assert torch.equal(frames.cpu(), ref_frames)
    assert wav_sha == EXPECTED_WAV_SHA
    assert snap["res_after_close"] == 0

    tot_d = max(1, cpu1[0] - cpu0[0])
    idl_d = max(0, cpu1[1] - cpu0[1])
    io_ticks = max(1, nv1["io_ticks_ms"] - nv0["io_ticks_ms"])
    nvme_mib = (nv1["sectors_read"] - nv0["sectors_read"]) * 512.0 / (1024 ** 2)
    e2e_s = float(res["total_generate_e2e_s"])
    pf_s = float(res["prefill_s"])
    ar_s = float(res["ar_s"])

    rec = {
        "variant": variant,
        "mode": mode,
        "run_tag": run_tag,
        "timings_s": {
            "prefill_s": round(pf_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_plus_tail_s": round(e2e_s - pf_s - ar_s, 4),
            "e2e_s": round(e2e_s, 4),
            "proc_cpu_time_s": round(pcpu1 - pcpu0, 4),
            "pf_expert_io_wait_s": snap["pf"]["expert_io_wait_s"],
            "ar_expert_io_wait_s": snap["ar"]["expert_io_wait_s"],
        },
        "cache": {
            "pf": snap["pf"],
            "ar": snap["ar"],
        },
        "staging": {
            "staged_dense_calls": getattr(eng, "staged_dense_calls", 0),
            "staged_dense_mib": round(getattr(eng, "staged_dense_bytes", 0) / (1024 ** 2), 2),
            "staged_dense_chunks": getattr(eng, "staged_dense_chunks", 0),
            "total_dense_stage_pinned_mib": round(getattr(eng, "total_dense_stage_pinned_bytes", 0) / (1024 ** 2), 2),
        },
        "nvme": {
            "read_mib": round(nvme_mib, 2),
            "reads_completed": nv1["reads"] - nv0["reads"],
            "io_ticks_ms": nv1["io_ticks_ms"] - nv0["io_ticks_ms"],
            "bw_over_io_ticks_mbs": round((nvme_mib * 1.048576) / (io_ticks / 1000.0), 2),
            "avg_qd_approx": round((nv1["time_in_queue_ms"] - nv0["time_in_queue_ms"]) / io_ticks, 2),
        },
        "cpu_util_pct": round(100.0 * (1.0 - idl_d / tot_d), 2),
        "context_switches": ctx,
        "gpu": {
            "pre": gpu_pre,
            "post": gpu_post,
            "max_util_gpu_pct": max([s["util_gpu_pct"] for s in gpu_samples] or [gpu_post["util_gpu_pct"]]),
        },
        "vram": {
            "peak_ar_alloc_mib": round(float(res["peak_ar_alloc_mib"]), 2),
            "peak_ar_reserved_mib": round(float(res["peak_ar_reserved_mib"]), 2),
            "guard_headroom_mib": round(HARD_VRAM_GUARD_MIB - float(res["peak_ar_reserved_mib"]), 2),
        },
        "parity": {
            "tokens": 319,
            "frames": 29,
            "natural_eos": True,
            "wav_sha256": wav_sha,
            "resident_after_close": eng.vram_cache.resident_count(),
        },
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "proc_vm": proc_vm,
        "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
    }
    (RAW_DIR / f"{run_tag}.json").write_text(json.dumps(rec, indent=2))
    print(f"JSON_OUTPUT:{RAW_DIR / f'{run_tag}.json'}")


def lightweight_h2d_diag_worker(variant: str) -> None:
    """Lightweight CUDA-event H2D diagnostic (no kineto memory bloat)."""
    apply_accepted_cpu_runtime()
    verify_protected_hashes()
    out_wav = EXP_DIR / f"diag_{variant}.wav"
    vm0 = read_vmstat()
    nv0 = read_nvme_stat()

    pageable_stats = {"count": 0, "bytes": 0, "wall_ms": 0.0, "events": []}
    staged_stats = {"calls": 0, "chunks": 0, "bytes": 0, "preadv_ms": 0.0, "sync_wait_ms": 0.0, "cpu_submit_ms": 0.0, "events": []}
    orig_to = torch.Tensor.to
    orig_preadv = os.preadv

    def hooked_to(self_t: torch.Tensor, *args, **kwargs):
        src_dev = self_t.device
        dst_dev = None
        if args and isinstance(args[0], (torch.device, str)):
            try:
                dst_dev = torch.device(args[0])
            except Exception:
                dst_dev = None
        elif "device" in kwargs and kwargs["device"] is not None:
            try:
                dst_dev = torch.device(kwargs["device"])
            except Exception:
                dst_dev = None
        if src_dev.type == "cpu" and not self_t.is_pinned() and dst_dev is not None and dst_dev.type == "cuda":
            nb = int(self_t.numel() * self_t.element_size())
            st = torch.cuda.current_stream(dst_dev)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(st)
            t0 = time.perf_counter()
            out = orig_to(self_t, *args, **kwargs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            e1.record(st)
            pageable_stats["count"] += 1
            pageable_stats["bytes"] += nb
            pageable_stats["wall_ms"] += dt_ms
            pageable_stats["events"].append((e0, e1))
            return out
        return orig_to(self_t, *args, **kwargs)

    torch.Tensor.to = hooked_to  # type: ignore[method-assign]
    try:
        eng = (
            PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
            if variant == "Comb17"
            else Exp23PinnedDenseStagingEngine(MODEL_DIR, audit_events=False, audit_invariants=False)
        )
        if variant == "PinnedDense":
            orig_get_dense = eng._get_dense_gpu
            def hooked_get_dense(name: str) -> torch.Tensor:
                if name in eng.vram_dense or eng._dense_stage_released or name in eng.ram_dense:
                    return orig_get_dense(name)
                fd, off, nb, dt, shape = eng.reader.tensor_locs[name]
                if nb < eng._dense_stage_min_bytes or (eng.vram_dense_used_bytes + nb > eng.vram_dense_limit):
                    return orig_get_dense(name)
                default_stream = torch.cuda.current_stream(eng.device)
                out_gpu = torch.empty(nb, dtype=torch.uint8, device=eng.device)
                out_gpu.record_stream(eng._dense_copy_stream)
                eng._dense_copy_stream.wait_stream(default_stream)
                pos = 0
                last_bi = 0
                e_t0 = torch.cuda.Event(enable_timing=True)
                e_t1 = torch.cuda.Event(enable_timing=True)
                e_t0.record(eng._dense_copy_stream)
                while pos < nb:
                    chunk = min(eng._dense_stage_chunk_bytes, nb - pos)
                    bi = eng._dense_stage_cursor % eng._dense_stage_num_bufs
                    eng._dense_stage_cursor += 1
                    ts0 = time.perf_counter()
                    eng._dense_stage_events[bi].synchronize()
                    ts1 = time.perf_counter()
                    got = orig_preadv(fd, [eng._dense_stage_mvs[bi][:chunk]], off + pos)
                    ts2 = time.perf_counter()
                    if got != chunk:
                        raise IOError(f"Short staged preadv for {name}@{pos}: {got} != {chunk}")
                    with torch.cuda.stream(eng._dense_copy_stream):
                        ts3 = time.perf_counter()
                        out_gpu[pos : pos + chunk].copy_(eng._dense_stage_bufs[bi][:chunk], non_blocking=True)
                        eng._dense_stage_events[bi].record(eng._dense_copy_stream)
                        ts4 = time.perf_counter()
                    staged_stats["sync_wait_ms"] += (ts1 - ts0) * 1000.0
                    staged_stats["preadv_ms"] += (ts2 - ts1) * 1000.0
                    staged_stats["cpu_submit_ms"] += (ts4 - ts3) * 1000.0
                    staged_stats["chunks"] += 1
                    last_bi = bi
                    pos += chunk
                e_t1.record(eng._dense_copy_stream)
                staged_stats["events"].append((e_t0, e_t1))
                default_stream.wait_event(eng._dense_stage_events[last_bi])
                t_gpu = out_gpu.view(dt).reshape(shape)
                eng.vram_dense[name] = t_gpu
                eng.vram_dense_used_bytes += nb
                eng.bytes_h2d += nb
                eng.h2d_calls += 1
                eng.staged_dense_calls += 1
                eng.staged_dense_bytes += nb
                eng.staged_dense_chunks += (nb + eng._dense_stage_chunk_bytes - 1) // eng._dense_stage_chunk_bytes
                staged_stats["calls"] += 1
                staged_stats["bytes"] += nb
                return t_gpu
            eng._get_dense_gpu = hooked_get_dense  # type: ignore[method-assign]

        t0 = time.perf_counter()
        res = eng.generate(
            "Hello world!",
            out_wav=out_wav,
            max_new_frames=200,
            temperature=0.85,
            top_k=0,
            top_p=0.9,
            seed=42,
        )
        torch.cuda.synchronize()
        # Drain event elapsed times BEFORE close destroys streams/contexts (events stay valid until read)
        pg_cuda_ms = sum(float(a.elapsed_time(b)) for a, b in pageable_stats["events"])
        st_cuda_ms = sum(float(a.elapsed_time(b)) for a, b in staged_stats["events"])
    finally:
        torch.Tensor.to = orig_to  # type: ignore[method-assign]

    nv1 = read_nvme_stat()
    vm1 = read_vmstat()
    out_wav.unlink(missing_ok=True)
    out = {
        "variant": variant,
        "e2e_s": round(res["total_generate_e2e_s"], 4),
        "prefill_s": round(res["prefill_s"], 4),
        "ar_s": round(res["ar_s"], 4),
        "pageable_to_calls": pageable_stats["count"],
        "pageable_to_mib": round(pageable_stats["bytes"] / (1024 ** 2), 2),
        "pageable_to_wall_ms": round(pageable_stats["wall_ms"], 3),
        "pageable_to_cuda_ms": round(pg_cuda_ms, 3),
        "staged_dense_calls": staged_stats["calls"],
        "staged_dense_chunks": staged_stats["chunks"],
        "staged_dense_mib": round(staged_stats["bytes"] / (1024 ** 2), 2),
        "staged_preadv_ms": round(staged_stats["preadv_ms"], 3),
        "staged_sync_wait_ms": round(staged_stats["sync_wait_ms"], 3),
        "staged_cpu_submit_ms": round(staged_stats["cpu_submit_ms"], 3),
        "staged_cuda_dma_ms": round(st_cuda_ms, 3),
        "nvme_read_mib": round((nv1["sectors_read"] - nv0["sectors_read"]) * 512.0 / (1024 ** 2), 2),
        "pswpout": vm1["pswpout"] - vm0["pswpout"],
        "pgmajfault": vm1["pgmajfault"] - vm0["pgmajfault"],
    }
    (EXP_DIR / f"diag_h2d_{variant}.json").write_text(json.dumps(out, indent=2))
    print(f"[DIAG {variant}]", json.dumps(out))


def finalize_phase4_from_raw() -> None:
    """Aggregate already-recorded clean raw_runs/*.json + lightweight diag_h2d_*.json without rerunning pairs."""
    warmups = [
        json.loads((RAW_DIR / t).read_text())
        for t in ("warmup_01_Comb17.json", "warmup_02_PinnedDense.json", "warmup_03_Comb17.json", "warmup_04_PinnedDense.json")
    ]
    schedule = ["AB", "BA", "BA", "AB", "AB", "BA"]
    pairs, comb_runs, cand_runs = [], [], []
    for idx, order in enumerate(schedule, start=1):
        ra = json.loads((RAW_DIR / f"pair0{idx}_{order}_Comb17.json").read_text())
        rb = json.loads((RAW_DIR / f"pair0{idx}_{order}_PinnedDense.json").read_text())
        comb_runs.append(ra)
        cand_runs.append(rb)
        pairs.append(
            {
                "pair_idx": idx,
                "order": order,
                "Comb17_e2e_s": ra["timings_s"]["e2e_s"],
                "PinnedDense_e2e_s": rb["timings_s"]["e2e_s"],
                "delta_e2e_s": round(ra["timings_s"]["e2e_s"] - rb["timings_s"]["e2e_s"], 4),
                "delta_pf_s": round(ra["timings_s"]["prefill_s"] - rb["timings_s"]["prefill_s"], 4),
                "delta_ar_s": round(ra["timings_s"]["ar_s"] - rb["timings_s"]["ar_s"], 4),
                "delta_dac_s": round(ra["timings_s"]["dac_plus_tail_s"] - rb["timings_s"]["dac_plus_tail_s"], 4),
                "Comb17_nvme_mib": ra["nvme"]["read_mib"],
                "PinnedDense_nvme_mib": rb["nvme"]["read_mib"],
            }
        )

    d_e2e = [p["delta_e2e_s"] for p in pairs]
    d_pf = [p["delta_pf_s"] for p in pairs]
    d_ar = [p["delta_ar_s"] for p in pairs]
    d_dac = [p["delta_dac_s"] for p in pairs]

    def agg(runs):
        return {
            "e2e_median_s": round(statistics.median([r["timings_s"]["e2e_s"] for r in runs]), 4),
            "e2e_mean_s": round(statistics.mean([r["timings_s"]["e2e_s"] for r in runs]), 4),
            "e2e_std_s": round(statistics.stdev([r["timings_s"]["e2e_s"] for r in runs]), 4),
            "prefill_median_s": round(statistics.median([r["timings_s"]["prefill_s"] for r in runs]), 4),
            "ar_median_s": round(statistics.median([r["timings_s"]["ar_s"] for r in runs]), 4),
            "dac_plus_tail_median_s": round(statistics.median([r["timings_s"]["dac_plus_tail_s"] for r in runs]), 4),
            "pf_io_wait_median_s": round(statistics.median([r["timings_s"]["pf_expert_io_wait_s"] for r in runs]), 4),
            "ar_io_wait_median_s": round(statistics.median([r["timings_s"]["ar_expert_io_wait_s"] for r in runs]), 4),
            "nvme_read_mib_median": round(statistics.median([r["nvme"]["read_mib"] for r in runs]), 2),
            "nvme_bw_median_mbs": round(statistics.median([r["nvme"]["bw_over_io_ticks_mbs"] for r in runs]), 2),
            "proc_cpu_median_s": round(statistics.median([r["timings_s"]["proc_cpu_time_s"] for r in runs]), 4),
            "cpu_util_median_pct": round(statistics.median([r["cpu_util_pct"] for r in runs]), 2),
            "vol_ctxt_switches_median": round(statistics.median([r["context_switches"]["voluntary_ctxt_switches"] for r in runs]), 1),
            "nonvol_ctxt_switches_median": round(statistics.median([r["context_switches"]["nonvoluntary_ctxt_switches"] for r in runs]), 1),
        }

    diag_comb_lw = json.loads((EXP_DIR / "diag_h2d_Comb17.json").read_text())
    diag_cand_lw = json.loads((EXP_DIR / "diag_h2d_PinnedDense.json").read_text())
    summary = {
        "n_pairs": len(pairs),
        "wins_pinned_dense": sum(1 for x in d_e2e if x > 0),
        "Comb17": agg(comb_runs),
        "PinnedDense": agg(cand_runs),
        "paired_deltas_Comb17_minus_PinnedDense": {
            "e2e_s": d_e2e,
            "e2e_median_gain_s": round(statistics.median(d_e2e), 4),
            "e2e_mean_gain_s": round(statistics.mean(d_e2e), 4),
            "e2e_std_s": round(statistics.stdev(d_e2e), 4),
            "e2e_ci95": bootstrap_ci(d_e2e),
            "prefill_median_gain_s": round(statistics.median(d_pf), 4),
            "prefill_mean_gain_s": round(statistics.mean(d_pf), 4),
            "prefill_ci95": bootstrap_ci(d_pf),
            "ar_median_gain_s": round(statistics.median(d_ar), 4),
            "ar_ci95": bootstrap_ci(d_ar),
            "dac_median_gain_s": round(statistics.median(d_dac), 4),
        },
        "diag_h2d_lightweight": {"Comb17": diag_comb_lw, "PinnedDense": diag_cand_lw},
    }
    full = {"hashes": verify_protected_hashes(), "warmups": warmups, "pairs": pairs, "summary": summary}
    (EXP_DIR / "experiment23_1b3_results.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(summary, indent=2))


def bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 2313) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    samples = arr[idx]
    means = np.sort(samples.mean(axis=1))
    meds = np.sort(np.median(samples, axis=1))
    return {
        "mean_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "median_ci95": [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)],
    }


def run_phase3() -> None:
    py = sys.executable
    script = str(Path(__file__).resolve())
    r1 = subprocess.run([py, script, "--worker-fault-bytes"], check=True, capture_output=True, text=True)
    r2 = subprocess.run([py, script, "--worker-repeated-parity"], check=True, capture_output=True, text=True)
    (EXP_DIR / "phase3.log").write_text(r1.stdout + "\n" + r2.stdout)
    print(r1.stdout)
    print(r2.stdout)


def run_phase4() -> None:
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    m0 = read_meminfo_mib()
    v0 = read_vmstat()
    time.sleep(15)
    m1 = read_meminfo_mib()
    v1 = read_vmstat()
    assert v1["pswpout"] - v0["pswpout"] == 0, f"Host pswpout during readiness: {v1['pswpout'] - v0['pswpout']}"
    assert m1["MemAvailable"] >= 11500.0, f"MemAvailable too low: {m1['MemAvailable']}"
    log(f"[READINESS 15s] MemAvailable={m0['MemAvailable']}->{m1['MemAvailable']} MiB, pswpout=0")

    py = sys.executable
    script = str(Path(__file__).resolve())

    def call_run(variant: str, mode: str, tag: str) -> dict:
        subprocess.run([py, script, "--worker-run", variant, mode, tag], check=True)
        d = json.loads((RAW_DIR / f"{tag}.json").read_text())
        log(
            f"[RUN] {tag} ({variant}): e2e={d['timings_s']['e2e_s']:.4f}s "
            f"(pf={d['timings_s']['prefill_s']:.4f}, ar={d['timings_s']['ar_s']:.4f}, dac={d['timings_s']['dac_plus_tail_s']:.4f}) "
            f"nvme={d['nvme']['read_mib']:.1f}MiB@{d['nvme']['bw_over_io_ticks_mbs']:.1f}MB/s "
            f"pswpout={d['vmstat_deltas']['pswpout']} pgmaj={d['vmstat_deltas']['pgmajfault']} VmSwap={d['proc_vm']['VmSwap_MiB']}"
        )
        return d

    warmups = [
        call_run("Comb17", "warmup", "warmup_01_Comb17"),
        call_run("PinnedDense", "warmup", "warmup_02_PinnedDense"),
        call_run("Comb17", "warmup", "warmup_03_Comb17"),
        call_run("PinnedDense", "warmup", "warmup_04_PinnedDense"),
    ]

    schedule = ["AB", "BA", "BA", "AB", "AB", "BA"]
    pairs = []
    comb_runs, cand_runs = [], []
    for idx, order in enumerate(schedule, start=1):
        if order == "AB":
            ra = call_run("Comb17", "measured", f"pair0{idx}_AB_Comb17")
            rb = call_run("PinnedDense", "measured", f"pair0{idx}_AB_PinnedDense")
        else:
            rb = call_run("PinnedDense", "measured", f"pair0{idx}_BA_PinnedDense")
            ra = call_run("Comb17", "measured", f"pair0{idx}_BA_Comb17")
        sw_flag = (ra["vmstat_deltas"]["pswpout"] != 0 or rb["vmstat_deltas"]["pswpout"] != 0 or ra["proc_vm"]["VmSwap_MiB"] != 0.0 or rb["proc_vm"]["VmSwap_MiB"] != 0.0)
        if sw_flag:
            log(f"[WARN PAIR {idx}] non-zero swap telemetry: Comb17 pswpout={ra['vmstat_deltas']['pswpout']} VmSwap={ra['proc_vm']['VmSwap_MiB']}, PinnedDense pswpout={rb['vmstat_deltas']['pswpout']} VmSwap={rb['proc_vm']['VmSwap_MiB']}")
        comb_runs.append(ra)
        cand_runs.append(rb)
        pairs.append(
            {
                "pair_idx": idx,
                "order": order,
                "Comb17_e2e_s": ra["timings_s"]["e2e_s"],
                "PinnedDense_e2e_s": rb["timings_s"]["e2e_s"],
                "delta_e2e_s": round(ra["timings_s"]["e2e_s"] - rb["timings_s"]["e2e_s"], 4),
                "delta_pf_s": round(ra["timings_s"]["prefill_s"] - rb["timings_s"]["prefill_s"], 4),
                "delta_ar_s": round(ra["timings_s"]["ar_s"] - rb["timings_s"]["ar_s"], 4),
                "delta_dac_s": round(ra["timings_s"]["dac_plus_tail_s"] - rb["timings_s"]["dac_plus_tail_s"], 4),
                "Comb17_nvme_mib": ra["nvme"]["read_mib"],
                "PinnedDense_nvme_mib": rb["nvme"]["read_mib"],
            }
        )

    # Separate diagnostic H2D profiler runs (after benchmark so profiler never affects benchmark)
    subprocess.run([py, script, "--worker-diag", "Comb17"], check=True)
    subprocess.run([py, script, "--worker-diag", "PinnedDense"], check=True)
    diag_comb = json.loads((EXP_DIR / "diag_h2d_Comb17.json").read_text())
    diag_cand = json.loads((EXP_DIR / "diag_h2d_PinnedDense.json").read_text())

    d_e2e = [p["delta_e2e_s"] for p in pairs]
    d_pf = [p["delta_pf_s"] for p in pairs]
    d_ar = [p["delta_ar_s"] for p in pairs]
    d_dac = [p["delta_dac_s"] for p in pairs]

    def agg(runs):
        return {
            "e2e_median_s": round(statistics.median([r["timings_s"]["e2e_s"] for r in runs]), 4),
            "e2e_mean_s": round(statistics.mean([r["timings_s"]["e2e_s"] for r in runs]), 4),
            "e2e_std_s": round(statistics.stdev([r["timings_s"]["e2e_s"] for r in runs]), 4),
            "prefill_median_s": round(statistics.median([r["timings_s"]["prefill_s"] for r in runs]), 4),
            "ar_median_s": round(statistics.median([r["timings_s"]["ar_s"] for r in runs]), 4),
            "dac_plus_tail_median_s": round(statistics.median([r["timings_s"]["dac_plus_tail_s"] for r in runs]), 4),
            "nvme_read_mib_median": round(statistics.median([r["nvme"]["read_mib"] for r in runs]), 2),
            "nvme_bw_median_mbs": round(statistics.median([r["nvme"]["bw_over_io_ticks_mbs"] for r in runs]), 2),
            "proc_cpu_median_s": round(statistics.median([r["timings_s"]["proc_cpu_time_s"] for r in runs]), 4),
        }

    summary = {
        "n_pairs": len(pairs),
        "wins_pinned_dense": sum(1 for x in d_e2e if x > 0),
        "Comb17": agg(comb_runs),
        "PinnedDense": agg(cand_runs),
        "paired_deltas_Comb17_minus_PinnedDense": {
            "e2e_s": d_e2e,
            "e2e_median_gain_s": round(statistics.median(d_e2e), 4),
            "e2e_mean_gain_s": round(statistics.mean(d_e2e), 4),
            "e2e_std_s": round(statistics.stdev(d_e2e), 4),
            "e2e_ci95": bootstrap_ci(d_e2e),
            "prefill_median_gain_s": round(statistics.median(d_pf), 4),
            "prefill_ci95": bootstrap_ci(d_pf),
            "ar_median_gain_s": round(statistics.median(d_ar), 4),
            "ar_ci95": bootstrap_ci(d_ar),
            "dac_median_gain_s": round(statistics.median(d_dac), 4),
        },
        "diag_h2d": {"Comb17": diag_comb, "PinnedDense": diag_cand},
    }
    full = {"hashes": verify_protected_hashes(), "warmups": warmups, "pairs": pairs, "summary": summary}
    (EXP_DIR / "experiment23_1b3_results.json").write_text(json.dumps(full, indent=2))
    (EXP_DIR / "phase4.log").write_text("\n".join(log_lines) + "\n")
    log(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--phase4", action="store_true")
    ap.add_argument("--worker-fault-bytes", action="store_true")
    ap.add_argument("--worker-repeated-parity", action="store_true")
    ap.add_argument("--worker-run", nargs=3, metavar=("VAR", "MODE", "TAG"))
    ap.add_argument("--worker-diag", metavar="VAR")
    ap.add_argument("--finalize-phase4", action="store_true")
    args = ap.parse_args()
    if args.worker_fault_bytes:
        phase3_fault_and_bytes_worker()
    elif args.worker_repeated_parity:
        phase3_repeated_parity_worker()
    elif args.worker_run:
        single_run_worker(*args.worker_run)
    elif args.worker_diag:
        lightweight_h2d_diag_worker(args.worker_diag)
    elif args.finalize_phase4:
        finalize_phase4_from_raw()
    elif args.phase3:
        run_phase3()
    elif args.phase4:
        run_phase4()


if __name__ == "__main__":
    main()
