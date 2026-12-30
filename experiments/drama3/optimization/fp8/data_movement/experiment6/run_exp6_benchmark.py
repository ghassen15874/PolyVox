"""Experiment 6 Benchmark Suite: Controlled A / B / C Sync-Reduction Evaluation.

Runs the exact Experiment 4B methodology on:
  - Fixed 90-frame trace (`seed=42`, `temp=0.85`, `top_p=0.9`, `--skip-vocoder`)
  - End-to-End `"Hello world!"` + Modded-DAC 44.1 kHz (`seed=42`, `temp=0.85`, `top_p=0.9`)
  - Optional CUDA copy-event & nvidia-smi audit pass (`--audit`)

Validates strict 990/990 (`long90`) and 319/319 (`hello`) codebook parity, WAV
validity, `/proc/diskstats` NVMe telemetry, `/proc/vmstat` swap counters,
`/proc/meminfo`, `/proc/stat`, lockless worker queue wait / preadv latency
quantiles, and per-slot pinned-buffer event reuse statistics.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.inference import Drama3State, RAS_WINDOW_FRAMES
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import EXPERT_TOTAL_BYTES
from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import (
    CandidateAEngine,
    CandidateBEngine,
    CandidateCEngine,
    collect_lockless_worker_telemetry,
    reset_lockless_worker_telemetry,
)

MODEL_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
DATA_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
EXP6_DIR = DATA_DIR / "experiment6"

LONG90_TEXT = (
    "Hello! Today we are profiling Fish Audio Drama 3 streaming across forty mixture "
    "of experts layers on a four gigabyte graphics card, measuring expert reuse and "
    "NVMe page cache behavior across a long speech clip."
)
HELLO_TEXT = "Hello world!"

CANDIDATE_MAP = {
    "A": CandidateAEngine,
    "B": CandidateBEngine,
    "C": CandidateCEngine,
}


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "sectors_read": int(parts[5]),
                "read_time_ms": int(parts[6]),
                "io_time_ms": int(parts[12]),
            }
    return {"reads_completed": 0, "sectors_read": 0, "read_time_ms": 0, "io_time_ms": 0}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    reads = max(0, b["reads_completed"] - a["reads_completed"])
    sectors = max(0, b["sectors_read"] - a["sectors_read"])
    read_mib = sectors * 512.0 / (1024.0 ** 2)
    return {
        "reads_completed": reads,
        "read_mib": read_mib,
        "avg_phys_req_kib": (read_mib * 1024.0 / reads) if reads > 0 else 0.0,
        "nvme_busy_ms": max(0, b["io_time_ms"] - a["io_time_ms"]),
    }


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in wanted:
            out[parts[0]] = int(parts[1])
    return out


def diff_vmstat(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in a}


def read_cpu_total() -> tuple[int, int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            iowait = vals[4] if len(vals) > 4 else 0
            total = sum(vals)
            return total, total - idle, iowait
    return 1, 0, 0


def quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "sum": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "sum": float(arr.sum()),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


class GpuSampler:
    def __init__(self) -> None:
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        self._th.join(timeout=2.0)
        return self.samples

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,pcie.link.gen.current,pcie.link.width.current",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.0,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [float(p.strip()) for p in res.stdout.strip().split(",")]
                    if len(parts) >= 4:
                        self.samples.append(
                            {"gpu_util": parts[0], "mem_util": parts[1], "pcie_gen": int(parts[2]), "pcie_w": int(parts[3])}
                        )
            except Exception:
                pass
            self._stop.wait(0.25)


def run_single(
    label: str,
    candidate_key: str,
    text: str,
    max_frames: int,
    skip_vocoder: bool,
    parity_ref: Path,
    audit_events: bool = False,
) -> dict:
    cls = CANDIDATE_MAP[candidate_key]
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    engine = cls(MODEL_DIR, audit_events=audit_events)
    init_res_mib = engine.check_vram_guard(f"{label}_init")

    prompt_rows = engine.build_prompt_rows(text).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    # 1. Prefill
    ds_pre0 = read_diskstats()
    vm_pre0 = read_vmstat()
    t0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t0
    ds_pre = diff_diskstats(ds_pre0, read_diskstats())
    vm_pre = diff_vmstat(vm_pre0, read_vmstat())
    pre_res_mib = engine.check_vram_guard(f"{label}_post_prefill")
    pre_pinned_stats = {
        "acquires": engine.pinned_slot_acquires,
        "ready_immediately": engine.pinned_slot_ready_immediately,
        "sync_waits": engine.pinned_slot_sync_waits,
        "wait_ms": engine.pinned_slot_wait_s * 1000.0,
    }
    del h_all

    # 2. Decode
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    ds_dec0 = read_diskstats()
    vm_dec0 = read_vmstat()
    cpu_dec0 = read_cpu_total()
    mem_dec0 = read_meminfo()
    gpu_sampler = GpuSampler() if audit_events else None
    if gpu_sampler is not None:
        gpu_sampler.start()

    main_cpu0 = time.thread_time_ns()
    t_dec0 = time.perf_counter()
    generated = []
    frame_times_s = []
    pos = n_prompt

    for fidx in range(max_frames):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        t_f0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t_f0
        frame_times_s.append(dt)
        engine.check_vram_guard(f"{label}_f{fidx}")
        monitor.check_safety(f"f{fidx}")
        pos += 1

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    main_cpu_ms = (time.thread_time_ns() - main_cpu0) / 1e6
    gpu_samples = gpu_sampler.stop() if gpu_sampler is not None else []
    ds_dec = diff_diskstats(ds_dec0, read_diskstats())
    vm_dec = diff_vmstat(vm_dec0, read_vmstat())
    cpu_dec1 = read_cpu_total()
    mem_dec1 = read_meminfo()
    c_tot = max(1, cpu_dec1[0] - cpu_dec0[0])
    cpu_busy_pct = (cpu_dec1[1] - cpu_dec0[1]) * 100.0 / c_tot
    cpu_iowait_pct = (cpu_dec1[2] - cpu_dec0[2]) * 100.0 / c_tot

    nf = max(1, len(generated))
    worker_tel = collect_lockless_worker_telemetry(engine)
    copy_dma_ms = [e0.elapsed_time(e1) for e0, e1 in engine.copy_dma_events] if audit_events else []
    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_res_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)

    dec_stats = {
        "frames": nf,
        "decode_wall_s": decode_s,
        "mean_frame_ms": (sum(frame_times_s) / nf) * 1000.0,
        "steady_mean_frame_ms": (sum(frame_times_s[1:]) / max(1, len(frame_times_s) - 1)) * 1000.0,
        "frame_times_q_ms": quantiles([x * 1000.0 for x in frame_times_s]),
        "frame_times_ms": [x * 1000.0 for x in frame_times_s],
        "cache_hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
        "cache_hits": engine.vram_cache.hits,
        "cache_misses": engine.vram_cache.misses,
        "h2d_mib_per_frame": (engine.bytes_h2d / (1024 ** 2)) / nf,
        "nvme_mib_per_frame": ds_dec["read_mib"] / nf,
        "nvme_reads_per_frame": ds_dec["reads_completed"] / nf,
        "nvme_busy_ms_per_frame": ds_dec["nvme_busy_ms"] / nf,
        "expert_io_wait_ms_per_frame": (engine.expert_io_wait_s / nf) * 1000.0,
        "expert_compute_enqueue_ms_per_frame": (engine.expert_compute_enqueue_s / nf) * 1000.0,
        "audio_decoder_ms_per_frame": (engine.audio_decoder_s / nf) * 1000.0,
        "main_thread_cpu_ms_per_frame": main_cpu_ms / nf,
        "worker_cpu_ms_per_frame": worker_tel["worker_cpu_ms"] / nf,
        "worker_queue_wait_ms": quantiles(worker_tel["queue_waits_ms"]),
        "worker_preadv_ms": quantiles(worker_tel["io_execs_ms"]),
        "sync_stats": {
            "pinned_slot_acquires": engine.pinned_slot_acquires,
            "pinned_slot_ready_immediately": engine.pinned_slot_ready_immediately,
            "pinned_slot_sync_waits": engine.pinned_slot_sync_waits,
            "pinned_slot_wait_ms_per_frame": (engine.pinned_slot_wait_s / nf) * 1000.0,
            "positions_sync_ms_per_frame": (engine.positions_sync_s / nf) * 1000.0,
            "top_idx_sync_ms_per_frame": (engine.top_idx_sync_s / nf) * 1000.0,
        },
        "copy_dma_per_transfer_ms": quantiles(copy_dma_ms) if copy_dma_ms else {},
        "nvidia_smi_gpu_util_mean_pct": float(np.mean([s["gpu_util"] for s in gpu_samples])) if gpu_samples else None,
        "cpu_busy_pct": cpu_busy_pct,
        "cpu_iowait_pct": cpu_iowait_pct,
        "vmstat": vm_dec,
        "mem_before": mem_dec0,
        "mem_after": mem_dec1,
        "end_rss_mib": proc.memory_info().rss / (1024 ** 2),
    }

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    wav_path = EXP6_DIR / f"{label}.wav"
    torch.save(frames_t, wav_path.with_suffix(".frames.pt"))

    dac_s = 0.0
    dac_load_s = 0.0
    dac_infer_s = 0.0
    audio_info = {}
    if not skip_vocoder:
        t_dac0 = time.perf_counter()
        codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
        codec, _, _ = load_drama3_codec(MODEL_DIR / "codec.pth", device=torch.device("cuda:0"))
        t_dac1 = time.perf_counter()
        with torch.no_grad():
            audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
        torch.cuda.synchronize(0)
        t_dac2 = time.perf_counter()
        dac_s = t_dac2 - t_dac0
        dac_load_s = t_dac1 - t_dac0
        dac_infer_s = t_dac2 - t_dac1
        sf.write(str(wav_path), audio, int(codec.sample_rate))
        audio_info = {
            "audio_seconds": len(audio) / int(codec.sample_rate),
            "sample_rate": int(codec.sample_rate),
            "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
            "waveform_peak_abs": float(np.max(np.abs(audio))),
            "waveform_has_nan_or_inf": bool(not np.all(np.isfinite(audio))),
        }
        ref_wav = DATA_DIR / "step4b_160_hello.wav"
        if ref_wav.exists():
            ref_a, _ = sf.read(str(ref_wav), dtype="float32")
            audio_info["max_abs_diff_vs_step4b_wav"] = (
                float(np.max(np.abs(audio - ref_a))) if len(audio) == len(ref_a) else -1.0
            )
            audio_info["bit_exact_wav"] = bool(len(audio) == len(ref_a) and np.array_equal(audio, ref_a))
        del codec, codes
        gc.collect()
        torch.cuda.empty_cache()

    ref_f = torch.load(parity_ref, map_location="cpu", weights_only=True)
    if isinstance(ref_f, dict):
        ref_f = ref_f["frames"]
    nf_p = min(ref_f.shape[0], frames_t.shape[0])
    parity = {
        "frames_compared": int(nf_p),
        "ref_total_frames": int(ref_f.shape[0]),
        "cur_total_frames": int(frames_t.shape[0]),
        "exact_col0_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
        "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
        "total_codebook_entries": int(nf_p * frames_t.shape[1]),
    }

    total_s = time.perf_counter() - t0
    peak_tot_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label,
        "candidate": candidate_key,
        "prefill_s": prefill_s,
        "prefill_nvme_mib": ds_pre["read_mib"],
        "prefill_vmstat": vm_pre,
        "prefill_pinned_stats": pre_pinned_stats,
        "decode": dec_stats,
        "dac_total_s": dac_s,
        "dac_load_s": dac_load_s,
        "dac_infer_s": dac_infer_s,
        "total_s": total_s,
        "init_res_mib": init_res_mib,
        "pre_res_mib": pre_res_mib,
        "peak_ar_alloc_mib": peak_ar_alloc_mib,
        "peak_ar_res_mib": peak_ar_res_mib,
        "peak_tot_res_mib": peak_tot_res_mib,
        "audio_validation": audio_info,
        "parity": parity,
        "memory_summary": monitor.summary(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["long90", "hello", "audit"], required=True)
    args = p.parse_args()
    EXP6_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    if args.suite == "long90":
        # Run A -> B -> C -> A_r2 (control repeat cancels warm-cache ordering bias)
        for lbl, cand in [("A1_long90", "A"), ("B1_long90", "B"), ("C1_long90", "C"), ("A2_long90", "A")]:
            print(f"\n=== Running {lbl} (Candidate {cand}, long90) ===", flush=True)
            r = run_single(
                lbl, cand, LONG90_TEXT, max_frames=90, skip_vocoder=True, parity_ref=DATA_DIR / "step4a_long90.frames.pt"
            )
            results[lbl] = r
            d = r["decode"]
            print(
                f"[{lbl}] mean={d['mean_frame_ms']:.2f}ms steady={d['steady_mean_frame_ms']:.2f}ms "
                f"nvme={d['nvme_mib_per_frame']:.1f}MiB/f h2d={d['h2d_mib_per_frame']:.1f}MiB/f "
                f"parity={r['parity']['exact_all_codebook_matches']}/{r['parity']['total_codebook_entries']} "
                f"pin_wait={d['sync_stats']['pinned_slot_wait_ms_per_frame']:.2f}ms",
                flush=True,
            )
            assert r["parity"]["exact_all_codebook_matches"] == 990, f"PARITY FAILED on {lbl}: {r['parity']}"
        out_p = EXP6_DIR / "exp6_long90_results.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_p}", flush=True)

    elif args.suite == "hello":
        # Counterbalanced sequence A1 -> B1 -> C1 -> C2 -> B2 -> A2
        seq = [("A1_hello", "A"), ("B1_hello", "B"), ("C1_hello", "C"), ("C2_hello", "C"), ("B2_hello", "B"), ("A2_hello", "A")]
        for lbl, cand in seq:
            print(f"\n=== Running {lbl} (Candidate {cand}, hello E2E) ===", flush=True)
            r = run_single(
                lbl, cand, HELLO_TEXT, max_frames=80, skip_vocoder=False, parity_ref=DATA_DIR / "step4b_160_hello.frames.pt"
            )
            results[lbl] = r
            d = r["decode"]
            print(
                f"[{lbl}] total={r['total_s']:.2f}s dec_mean={d['mean_frame_ms']:.2f}ms "
                f"steady={d['steady_mean_frame_ms']:.2f}ms nvme={d['nvme_mib_per_frame']:.1f}MiB/f "
                f"parity={r['parity']['exact_all_codebook_matches']}/{r['parity']['total_codebook_entries']} "
                f"wav_ok={not r['audio_validation']['waveform_has_nan_or_inf']}",
                flush=True,
            )
            assert r["parity"]["exact_all_codebook_matches"] == 319, f"PARITY FAILED on {lbl}: {r['parity']}"
        out_p = EXP6_DIR / "exp6_hello_results.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_p}", flush=True)

    elif args.suite == "audit":
        for lbl, cand in [("A_audit", "A"), ("B_audit", "B"), ("C_audit", "C")]:
            print(f"\n=== Running {lbl} (Candidate {cand}, CUDA event + nvidia-smi audit) ===", flush=True)
            r = run_single(
                lbl,
                cand,
                HELLO_TEXT,
                max_frames=80,
                skip_vocoder=True,
                parity_ref=DATA_DIR / "step4b_160_hello.frames.pt",
                audit_events=True,
            )
            results[lbl] = r
            d = r["decode"]
            print(
                f"[{lbl}] dec_mean={d['mean_frame_ms']:.2f}ms gpu_util={d['nvidia_smi_gpu_util_mean_pct']:.1f}% "
                f"sync={d['sync_stats']}",
                flush=True,
            )
            assert r["parity"]["exact_all_codebook_matches"] == 319, f"PARITY FAILED on {lbl}: {r['parity']}"
        out_p = EXP6_DIR / "exp6_audit_results.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
