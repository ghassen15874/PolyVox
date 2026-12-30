"""Experiment 23.1B-4 — Phase 1/2 Audit/Fault/Parity & Phase 3 Controlled E2E Benchmark."""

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
B2_PATH = REPO_ROOT / "experiments" / "exp23" / "phase1b2" / "exp23_1b2_candidate.py"
B3_PATH = REPO_ROOT / "experiments" / "exp23_1b3" / "exp23_1b3_candidate.py"
CAND_PATH = EXP_DIR / "exp23_1b4_candidate.py"
RAW_DIR = EXP_DIR / "raw_runs"
RAW_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_HASHES = {
    "src_drama3_optimized_engine.py": "047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157",
    "s4a_immutable_backup.py": "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402",
    "src_inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
    "src_dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
    "standalone_b2_exp23_1b2_candidate.py": "b722d4f70596f0d0130c2e0eef11e0a20e68cfb800518b8ac0b8acd7aa878649",
    "standalone_b3_exp23_1b3_candidate.py": "21e9b5cce93b867746f6821c947c7296eb96dc25108da89897765143ce7bf5ff",
}
EXPECTED_WAV_SHA = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
HARD_VRAM_GUARD_MIB = 3788.8

sys.path.insert(0, str(REPO_ROOT))
from experiments.optimization.async_io.direct_pread_async_engine import ExpertPinnedSlot
from experiments.exp23_1b4.exp23_1b4_candidate import Exp23CombinedEngine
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


def verify_all_hashes() -> dict[str, str]:
    actual = {
        "src_drama3_optimized_engine.py": sha256_file(PROD_PATH),
        "s4a_immutable_backup.py": sha256_file(S4A_BACKUP_PATH),
        "src_inference.py": sha256_file(REPO_ROOT / "src" / "inference.py"),
        "src_dac_codec.py": sha256_file(REPO_ROOT / "src" / "dac_codec.py"),
        "standalone_b2_exp23_1b2_candidate.py": sha256_file(B2_PATH),
        "standalone_b3_exp23_1b3_candidate.py": sha256_file(B3_PATH),
        "combined_exp23_1b4_candidate.py": sha256_file(CAND_PATH),
    }
    for k, exp in EXPECTED_HASHES.items():
        assert actual[k] == exp, f"Hash mismatch for {k}: got {actual[k]} != {exp}"
    return actual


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
    return sum(vals), vals[3] + vals[4]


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
    p = [x.strip() for x in subprocess.check_output(cmd, text=True).strip().splitlines()[0].split(",")]
    return {
        "util_gpu_pct": float(p[0]),
        "util_mem_pct": float(p[1]),
        "vram_used_mib": float(p[2]),
        "temp_c": float(p[3]),
        "power_w": float(p[4]) if p[4] != "[N/A]" else None,
        "sm_clock_mhz": float(p[5]),
        "throttle_reasons": p[6],
    }


def worker_phase12_audit_and_faults() -> None:
    apply_accepted_cpu_runtime()
    hashes = verify_all_hashes()

    ref_engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
    comb_engine = Exp23CombinedEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
    try:
        # Phase 1 Static & Resource Audit
        phase1_audit = {
            "cache_policy": comb_engine.vram_cache.policy,
            "cache_cap": comb_engine.vram_cache.cap,
            "io_workers": comb_engine.io_workers,
            "pinned_pool_moe_slots": comb_engine._total_pinned_pool,
            "n_miss_gpu_slots": comb_engine.n_miss_slots,
            "dense_stage_num_bufs": len(comb_engine._dense_stage_bufs),
            "dense_stage_chunk_mib": round(comb_engine._dense_stage_chunk_bytes / (1024 ** 2), 2),
            "dense_stage_total_mib": round(comb_engine.total_dense_stage_pinned_bytes / (1024 ** 2), 2),
            "total_pinned_pool_plus_stage_mib": round(comb_engine.total_pinned_bytes / (1024 ** 2), 2),
            "coalesced_experts_verified": len(comb_engine._coalesced_expert_locs),
            "vram_dense_limit_mib": round(comb_engine.vram_dense_limit / (1024 ** 2), 2),
            "copy_stream_distinct_from_moe": id(comb_engine._dense_copy_stream) != id(comb_engine.copy_stream),
        }
        assert phase1_audit["cache_policy"] == "hybrid_comb17" and phase1_audit["cache_cap"] == 160
        assert phase1_audit["dense_stage_total_mib"] == 16.0
        assert phase1_audit["coalesced_experts_verified"] == 10240
        assert phase1_audit["copy_stream_distinct_from_moe"]

        # Phase 2A: 40-layer expert byte-exactness
        s_ref = ExpertPinnedSlot()
        s_comb = ExpertPinnedSlot()
        expert_exact = 0
        for lid in range(40):
            eid = (lid * 7) % 256
            ep = f"model.language_model.layers.{lid}.mlp.experts.{eid}"
            ref_engine.reader.read_expert_into_slot(ep, s_ref)
            comb_engine.reader.read_expert_into_slot(ep, s_comb)
            assert torch.equal(s_ref.buf, s_comb.buf), f"Expert byte mismatch on {ep}"
            expert_exact += 1
        del s_ref, s_comb

        # Phase 2B: Dense GPU tensor bit-exactness across sizes (<64K, 1M, 2M, 16M, 32M)
        dense_keys = [
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",  # 32 MiB
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",    # 16 MiB
            "model.language_model.layers.0.linear_attn.out_proj.weight",     # 16 MiB
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",  # 2 MiB
            "model.language_model.layers.0.mlp.gate.weight",                 # 1 MiB
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",   # 4 KiB
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "model.language_model.layers.3.self_attn.v_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.39.self_attn.q_proj.weight",
            "model.language_model.layers.39.mlp.shared_expert.down_proj.weight",
        ]
        dense_exact = 0
        for k in dense_keys:
            t_r = ref_engine._get_dense_gpu(k)
            t_c = comb_engine._get_dense_gpu(k)
            assert t_r.shape == t_c.shape and t_r.dtype == t_c.dtype and torch.equal(t_r, t_c), f"Dense mismatch on {k}"
            dense_exact += 1
        assert comb_engine.staged_dense_calls == 11 and comb_engine.staged_dense_chunks > 11

        # Release ref_engine before running fault injection + generate() on 4 GiB GPU
        ref_engine.close()
        del ref_engine
        ref_engine = None
        gc.collect()
        torch.cuda.empty_cache()

        # Reset dense dict cleanly before fault tests
        comb_engine.vram_dense.clear()
        comb_engine.vram_dense_used_bytes = 0
        torch.cuda.empty_cache()

        # Phase 2C: Short preadv on dense staging chunk 2 AND expert coalesced weights/scales
        orig_preadv = os.preadv
        calls = {"n": 0}
        short_dense_caught = False

        def fail_2nd_preadv(fd, bufs, off):
            calls["n"] += 1
            if calls["n"] == 2:
                return 77
            return orig_preadv(fd, bufs, off)

        os.preadv = fail_2nd_preadv  # type: ignore[assignment]
        try:
            comb_engine._get_dense_gpu("model.language_model.layers.4.linear_attn.in_proj_qkv.weight")
        except IOError:
            short_dense_caught = True
        finally:
            os.preadv = orig_preadv  # type: ignore[assignment]
        assert short_dense_caught and comb_engine.vram_dense_used_bytes == 0

        # Expert short weight & short scale
        slot_t = ExpertPinnedSlot()
        short_exp_w = False
        short_exp_s = False

        def fail_w(fd, bufs, off):
            return 123

        os.preadv = fail_w  # type: ignore[assignment]
        try:
            comb_engine.reader.read_expert_into_slot("model.language_model.layers.0.mlp.experts.0", slot_t)
        except IOError:
            short_exp_w = True
        finally:
            os.preadv = orig_preadv  # type: ignore[assignment]

        s_cnt = {"n": 0}

        def fail_s(fd, bufs, off):
            s_cnt["n"] += 1
            if s_cnt["n"] == 2:
                return 7
            return orig_preadv(fd, bufs, off)

        os.preadv = fail_s  # type: ignore[assignment]
        try:
            comb_engine.reader.read_expert_into_slot("model.language_model.layers.0.mlp.experts.0", slot_t)
        except IOError:
            short_exp_s = True
        finally:
            os.preadv = orig_preadv  # type: ignore[assignment]
        del slot_t
        assert short_exp_w and short_exp_s

        # Phase 2D: CUDA copy failure mid-tensor on chunk 2 of 32 MiB tensor
        torch.cuda.empty_cache()
        alloc0 = torch.cuda.memory_allocated(comb_engine.device)
        orig_copy = torch.Tensor.copy_
        c_cnt = {"n": 0}
        cuda_err_caught = False

        def fail_cuda_copy(self_t, src, *args, **kwargs):
            c_cnt["n"] += 1
            if c_cnt["n"] == 2:
                raise RuntimeError("Injected CUDA H2D copy error")
            return orig_copy(self_t, src, *args, **kwargs)

        torch.Tensor.copy_ = fail_cuda_copy  # type: ignore[method-assign]
        try:
            comb_engine._get_dense_gpu("model.language_model.layers.5.linear_attn.in_proj_qkv.weight")
        except RuntimeError as exc:
            if "Injected CUDA H2D copy error" in str(exc):
                cuda_err_caught = True
        finally:
            torch.Tensor.copy_ = orig_copy  # type: ignore[method-assign]
        gc.collect()
        torch.cuda.empty_cache()
        alloc1 = torch.cuda.memory_allocated(comb_engine.device)
        assert cuda_err_caught and abs(alloc1 - alloc0) < 4096

        # Phase 2E: Worker IOError fault propagation during generate() -> verify cleanup
        # Note: install_lockless_worker_telemetry binds read_expert_coalesced at init, so inject on executor.submit!
        from concurrent.futures import ThreadPoolExecutor
        orig_submit = comb_engine.executor.submit
        exp_n = {"n": 0}
        worker_fault_caught = False

        def failing_worker_task():
            raise IOError("Injected B2+B3 worker IOError")

        def boom_submit(fn, *args, **kwargs):
            exp_n["n"] += 1
            if exp_n["n"] == 15:
                return ThreadPoolExecutor.submit(comb_engine.executor, failing_worker_task)
            return orig_submit(fn, *args, **kwargs)

        comb_engine.executor.submit = boom_submit  # type: ignore[method-assign]
        try:
            comb_engine.generate("Hello world!", out_wav=EXP_DIR / "tmp_fault.wav", seed=42)
        except IOError as exc:
            if "Injected B2+B3 worker IOError" in str(exc):
                worker_fault_caught = True
        finally:
            comb_engine.executor.submit = orig_submit  # type: ignore[method-assign]
            (EXP_DIR / "tmp_fault.wav").unlink(missing_ok=True)
        assert worker_fault_caught
        assert len(comb_engine.free_pinned) == 24, f"MoE pinned leak: {len(comb_engine.free_pinned)}"
    finally:
        if ref_engine is not None:
            ref_engine.close()
        comb_engine.close()
        # Verify idempotent double-close is harmless
        comb_engine.close()

    # Post-release checks
    post_release_blocked = False
    try:
        comb_engine._get_dense_gpu("model.language_model.layers.6.linear_attn.in_proj_qkv.weight")
    except RuntimeError:
        post_release_blocked = True
    assert post_release_blocked
    assert len(comb_engine._dense_stage_bufs) == 0
    assert comb_engine.vram_cache.resident_count() == 0

    out = {
        "phase1_static_audit": phase1_audit,
        "phase2_fault_and_bytes": {
            "expert_layers_byte_exact": expert_exact,
            "dense_tensors_bit_exact": dense_exact,
            "short_dense_preadv_caught": short_dense_caught,
            "short_expert_weight_preadv_caught": short_exp_w,
            "short_expert_scale_preadv_caught": short_exp_s,
            "cuda_copy_failure_caught": cuda_err_caught,
            "vram_after_cuda_err_delta_bytes": int(alloc1 - alloc0),
            "worker_fault_propagated": worker_fault_caught,
            "moe_pinned_restored_after_fault": 24,
            "post_release_blocked": post_release_blocked,
            "double_close_safe": True,
            "cache_resident_after_close": comb_engine.vram_cache.resident_count(),
            "staging_bufs_after_close": len(comb_engine._dense_stage_bufs),
        },
        "hashes": hashes,
    }
    (EXP_DIR / "phase12_audit_faults.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def worker_phase2_repeated_parity() -> None:
    apply_accepted_cpu_runtime()
    hashes = verify_all_hashes()
    ref_frames = torch.load(REF_FRAMES_PT, map_location="cpu", weights_only=True)
    proc = psutil.Process()
    t_before = threading.active_count()
    rss_before = round(proc.memory_info().rss / (1024 ** 2), 2)

    runs = []
    for idx in range(2):
        eng = Exp23CombinedEngine(MODEL_DIR, audit_events=False, audit_invariants=True)
        wav = EXP_DIR / f"phase2_comb_rep{idx + 1}.wav"
        res = eng.generate(
            "Hello world!",
            out_wav=wav,
            max_new_frames=200,
            temperature=0.85,
            top_k=0,
            top_p=0.9,
            seed=42,
        )
        eng.close()  # Test idempotent close after generate() already closed
        wsha = sha256_file(wav)
        frames = res["frames"]
        assert int(frames.numel()) == 319 and int(res["generated_frames"]) == 29
        assert bool(res["natural_eos"])
        assert torch.equal(frames.cpu(), ref_frames)
        assert wsha == EXPECTED_WAV_SHA
        assert eng.vram_cache.resident_count() == 0
        assert len(eng._dense_stage_bufs) == 0
        staged_calls, staged_mib, staged_chunks = (
            eng.staged_dense_calls,
            round(eng.staged_dense_bytes / (1024 ** 2), 2),
            eng.staged_dense_chunks,
        )
        del eng
        gc.collect()
        torch.cuda.empty_cache()
        runs.append(
            {
                "repeat_idx": idx + 1,
                "tokens": int(frames.numel()),
                "frames": int(res["generated_frames"]),
                "natural_eos": True,
                "wav_sha256": wsha,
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
        "threads_before": t_before,
        "threads_after": threading.active_count(),
        "rss_before_mib": rss_before,
        "rss_after_mib": round(proc.memory_info().rss / (1024 ** 2), 2),
        "runs": runs,
        "hashes": hashes,
    }
    assert out["threads_before"] == out["threads_after"] == 1
    (EXP_DIR / "phase2_parity_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def single_run_worker(variant: str, mode: str, run_tag: str) -> None:
    apply_accepted_cpu_runtime()
    verify_all_hashes()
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
        else Exp23CombinedEngine(MODEL_DIR, audit_events=False, audit_invariants=False)
    )
    snap = {
        "pf": {"hits": 0, "misses": 0, "expert_io_wait_s": 0.0},
        "ar": {"hits": 0, "misses": 0, "expert_io_wait_s": 0.0},
        "res_after_close": -1,
    }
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
        "cache": {"pf": snap["pf"], "ar": snap["ar"]},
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
            "resident_after_close": snap["res_after_close"],
        },
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "proc_vm": proc_vm,
        "vmstat_deltas": {k: vm1[k] - vm0[k] for k in vm0},
    }
    (RAW_DIR / f"{run_tag}.json").write_text(json.dumps(rec, indent=2))
    print(f"JSON_OUTPUT:{RAW_DIR / f'{run_tag}.json'}")


def bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 2314) -> dict[str, list[float]]:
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


def run_phase12() -> None:
    py = sys.executable
    script = str(Path(__file__).resolve())
    r1 = subprocess.run([py, script, "--worker-audit-faults"], capture_output=True, text=True)
    if r1.returncode != 0:
        print(r1.stdout)
        print(r1.stderr, file=sys.stderr)
        raise SystemExit(r1.returncode)
    r2 = subprocess.run([py, script, "--worker-repeated-parity"], capture_output=True, text=True)
    if r2.returncode != 0:
        print(r2.stdout)
        print(r2.stderr, file=sys.stderr)
        raise SystemExit(r2.returncode)
    (EXP_DIR / "phase12.log").write_text(r1.stdout + "\n" + r2.stdout)
    print(r1.stdout)
    print(r2.stdout)


def run_phase3() -> None:
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    m0 = read_meminfo_mib()
    v0 = read_vmstat()
    time.sleep(15)
    m1 = read_meminfo_mib()
    v1 = read_vmstat()
    if v1["pswpout"] - v0["pswpout"] != 0 or m1["MemAvailable"] < 11000.0:
        raise RuntimeError(
            f"Host readiness gate failed: MemAvailable={m0['MemAvailable']}->{m1['MemAvailable']} MiB, pswpout={v1['pswpout'] - v0['pswpout']}"
        )
    log(f"[READINESS 15s] MemAvailable={m0['MemAvailable']}->{m1['MemAvailable']} MiB, pswpout=0")

    py = sys.executable
    script = str(Path(__file__).resolve())

    def call_run(variant: str, mode: str, tag: str) -> dict:
        subprocess.run([py, script, "--worker-run", variant, mode, tag], check=True)
        d = json.loads((RAW_DIR / f"{tag}.json").read_text())
        log(
            f"[RUN] {tag} ({variant}): e2e={d['timings_s']['e2e_s']:.4f}s "
            f"(pf={d['timings_s']['prefill_s']:.4f}, ar={d['timings_s']['ar_s']:.4f}, dac={d['timings_s']['dac_plus_tail_s']:.4f}, ar_io={d['timings_s']['ar_expert_io_wait_s']:.4f}) "
            f"nvme={d['nvme']['read_mib']:.1f}MiB@{d['nvme']['bw_over_io_ticks_mbs']:.1f}MB/s "
            f"pswpout={d['vmstat_deltas']['pswpout']} pgmaj={d['vmstat_deltas']['pgmajfault']} VmSwap={d['proc_vm']['VmSwap_MiB']}"
        )
        return d

    warmups = [
        call_run("Comb17", "warmup", "warmup_01_Comb17"),
        call_run("Combined", "warmup", "warmup_02_Combined"),
        call_run("Comb17", "warmup", "warmup_03_Comb17"),
        call_run("Combined", "warmup", "warmup_04_Combined"),
    ]

    schedule = ["AB", "BA", "BA", "AB", "AB", "BA"]
    pairs = []
    comb_runs, cand_runs = [], []
    for idx, order in enumerate(schedule, start=1):
        if order == "AB":
            ra = call_run("Comb17", "measured", f"pair0{idx}_AB_Comb17")
            rb = call_run("Combined", "measured", f"pair0{idx}_AB_Combined")
        else:
            rb = call_run("Combined", "measured", f"pair0{idx}_BA_Combined")
            ra = call_run("Comb17", "measured", f"pair0{idx}_BA_Comb17")
        if ra["vmstat_deltas"]["pswpout"] != 0 or rb["vmstat_deltas"]["pswpout"] != 0 or ra["proc_vm"]["VmSwap_MiB"] != 0.0 or rb["proc_vm"]["VmSwap_MiB"] != 0.0:
            log(
                f"[WARN PAIR {idx}] non-zero swap activity: Comb17 pswpout={ra['vmstat_deltas']['pswpout']} VmSwap={ra['proc_vm']['VmSwap_MiB']}, Combined pswpout={rb['vmstat_deltas']['pswpout']} VmSwap={rb['proc_vm']['VmSwap_MiB']}"
            )
        comb_runs.append(ra)
        cand_runs.append(rb)
        pairs.append(
            {
                "pair_idx": idx,
                "order": order,
                "Comb17_e2e_s": ra["timings_s"]["e2e_s"],
                "Combined_e2e_s": rb["timings_s"]["e2e_s"],
                "delta_e2e_s": round(ra["timings_s"]["e2e_s"] - rb["timings_s"]["e2e_s"], 4),
                "delta_pf_s": round(ra["timings_s"]["prefill_s"] - rb["timings_s"]["prefill_s"], 4),
                "delta_ar_s": round(ra["timings_s"]["ar_s"] - rb["timings_s"]["ar_s"], 4),
                "delta_dac_s": round(ra["timings_s"]["dac_plus_tail_s"] - rb["timings_s"]["dac_plus_tail_s"], 4),
                "delta_ar_io_s": round(ra["timings_s"]["ar_expert_io_wait_s"] - rb["timings_s"]["ar_expert_io_wait_s"], 4),
                "Comb17_nvme_mib": ra["nvme"]["read_mib"],
                "Combined_nvme_mib": rb["nvme"]["read_mib"],
            }
        )

    d_e2e = [p["delta_e2e_s"] for p in pairs]
    d_pf = [p["delta_pf_s"] for p in pairs]
    d_ar = [p["delta_ar_s"] for p in pairs]
    d_dac = [p["delta_dac_s"] for p in pairs]
    d_ar_io = [p["delta_ar_io_s"] for p in pairs]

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

    e2e_ci = bootstrap_ci(d_e2e)
    all_pswpout_zero = all(r["vmstat_deltas"]["pswpout"] == 0 and r["proc_vm"]["VmSwap_MiB"] == 0.0 for r in comb_runs + cand_runs)
    summary = {
        "n_pairs": len(pairs),
        "wins_combined": sum(1 for x in d_e2e if x > 0),
        "all_measured_swap_free": all_pswpout_zero,
        "Comb17": agg(comb_runs),
        "Combined": agg(cand_runs),
        "paired_deltas_Comb17_minus_Combined": {
            "e2e_s": d_e2e,
            "e2e_median_gain_s": round(statistics.median(d_e2e), 4),
            "e2e_mean_gain_s": round(statistics.mean(d_e2e), 4),
            "e2e_std_s": round(statistics.stdev(d_e2e), 4),
            "e2e_ci95": e2e_ci,
            "prefill_median_gain_s": round(statistics.median(d_pf), 4),
            "prefill_mean_gain_s": round(statistics.mean(d_pf), 4),
            "prefill_ci95": bootstrap_ci(d_pf),
            "ar_median_gain_s": round(statistics.median(d_ar), 4),
            "ar_mean_gain_s": round(statistics.mean(d_ar), 4),
            "ar_ci95": bootstrap_ci(d_ar),
            "ar_io_wait_median_gain_s": round(statistics.median(d_ar_io), 4),
            "dac_median_gain_s": round(statistics.median(d_dac), 4),
        },
        "promotion_gate_check": {
            "all_6_wins": sum(1 for x in d_e2e if x > 0) == 6,
            "median_gain_ge_0_5s": statistics.median(d_e2e) >= 0.5,
            "mean_ci95_positive": e2e_ci["mean_ci95"][0] > 0.0,
            "swap_free": all_pswpout_zero,
            "vram_headroom_ok": all(r["vram"]["guard_headroom_mib"] >= 200.0 for r in cand_runs),
        },
    }
    full = {"hashes": verify_all_hashes(), "warmups": warmups, "pairs": pairs, "summary": summary}
    (EXP_DIR / "experiment23_1b4_results.json").write_text(json.dumps(full, indent=2))
    (EXP_DIR / "phase3.log").write_text("\n".join(log_lines) + "\n")
    log(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase12", action="store_true")
    ap.add_argument("--phase3", action="store_true")
    ap.add_argument("--worker-audit-faults", action="store_true")
    ap.add_argument("--worker-repeated-parity", action="store_true")
    ap.add_argument("--worker-run", nargs=3, metavar=("VAR", "MODE", "TAG"))
    args = ap.parse_args()
    if args.worker_audit_faults:
        worker_phase12_audit_and_faults()
    elif args.worker_repeated_parity:
        worker_phase2_repeated_parity()
    elif args.worker_run:
        single_run_worker(*args.worker_run)
    elif args.phase12:
        run_phase12()
    elif args.phase3:
        run_phase3()


if __name__ == "__main__":
    main()
