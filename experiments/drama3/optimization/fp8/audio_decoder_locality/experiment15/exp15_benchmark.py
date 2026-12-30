"""Experiment 15 — Controlled Benchmark Runner (Phases 2–5).

Runs every candidate strictly inside an isolated subprocess under Exp 11 Candidate A
runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default libgomp),
enforcing exact Parity (`319/319`, WAV SHA256) and Hardware/Memory safety checks.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
EXP15_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment15"
EXP15_RUNS_DIR = EXP15_DIR / "runs"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
PROMPT_TEXT = "Hello world!"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EXP15_DIR))


def apply_candidate_a_runtime() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    os.sched_setaffinity(0, {0, 1, 2, 3})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cpu_freqs_mhz() -> list[float]:
    vals = []
    for c in range(4):
        p = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        if p.exists():
            vals.append(int(p.read_text().strip()) / 1000.0)
    return vals


def read_pkg_temp_c() -> float | None:
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        tp, tv = z / "type", z / "temp"
        if tp.exists() and tv.exists() and tp.read_text().strip() == "x86_pkg_temp":
            return int(tv.read_text().strip()) / 1000.0
    return None


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {"reads": int(parts[3]), "sectors": int(parts[5]), "io_ms": int(parts[12])}
    return {"reads": 0, "sectors": 0, "io_ms": 0}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    reads = max(0, b["reads"] - a["reads"])
    sectors = max(0, b["sectors"] - a["sectors"])
    return {
        "reads": reads,
        "read_mib": (sectors * 512.0) / (1024.0 ** 2),
        "io_busy_ms": max(0, b["io_ms"] - a["io_ms"]),
    }


def read_vmstat_subset() -> dict[str, int]:
    keys = {"pgfault", "pgmajfault", "pswpin", "pswpout", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in keys:
            out[k] = int(v)
    return out


def diff_dict(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in a}


def read_proc_stat_cpu() -> dict[str, int]:
    fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in fields]
    return {"user": vals[0] + vals[1], "system": vals[2], "idle": vals[3], "iowait": vals[4], "total": sum(vals)}


def diff_proc_stat_pct(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    dt = max(1, b["total"] - a["total"])
    return {
        "user_pct": round(100.0 * (b["user"] - a["user"]) / dt, 2),
        "system_pct": round(100.0 * (b["system"] - a["system"]) / dt, 2),
        "iowait_pct": round(100.0 * (b["iowait"] - a["iowait"]) / dt, 2),
        "idle_pct": round(100.0 * (b["idle"] - a["idle"]) / dt, 2),
    }


def build_engine(candidate: str, audit_events: bool):
    from exp15_engines import Exp15OOOEngine, Exp15WorkerEngine

    if candidate == "W1":
        return Exp15WorkerEngine(MODEL_DIR, io_workers=1, audit_events=audit_events)
    if candidate == "W2":
        return Exp15WorkerEngine(MODEL_DIR, io_workers=2, audit_events=audit_events)
    if candidate == "W4":
        return Exp15WorkerEngine(MODEL_DIR, io_workers=4, audit_events=audit_events)
    if candidate == "OOO_W2":
        return Exp15OOOEngine(MODEL_DIR, io_workers=2, audit_events=audit_events)
    if candidate == "OOO_W4":
        return Exp15OOOEngine(MODEL_DIR, io_workers=4, audit_events=audit_events)
    raise ValueError(f"Unknown candidate: {candidate}")


def run_single(candidate: str, tag: str, audit_events: bool = False) -> dict:
    apply_candidate_a_runtime()
    EXP15_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from src.memory_monitor import MemoryMonitor
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import collect_lockless_worker_telemetry
    from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    mi_start = read_meminfo()
    t_init0 = time.perf_counter()
    engine = build_engine(candidate, audit_events=audit_events)
    torch.cuda.synchronize(engine.device)
    engine_init_s = time.perf_counter() - t_init0

    # Match exact Drama3Engine.generate() / final_compare_e2e.py timer boundary
    t0 = time.perf_counter()
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)
    monitor.check_safety("prefill_start")

    dk_pf0 = read_diskstats()
    t_pf0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    prefill_time_s = time.perf_counter() - t_pf0
    dk_pf1 = read_diskstats()

    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    t_f0 = time.perf_counter()
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    frame0_decode_s = time.perf_counter() - t_f0
    del h_all

    # Reset AR loop stats matching final_compare_e2e.py
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    if audit_events:
        engine.copy_dma_events.clear()

    t_ar0 = time.perf_counter()
    dk_ar0 = read_diskstats()
    vm_ar0 = read_vmstat_subset()
    cpu_ar0 = read_proc_stat_cpu()
    ru_ar0 = resource.getrusage(resource.RUSAGE_SELF)

    generated = []
    frame_times_s = []
    backbone_times_s = []
    ad_times_s = []
    freqs_per_frame = []
    temps_per_frame = []
    pos = n_prompt

    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        t_step = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        t_after_bb = time.perf_counter()
        ad_before = engine.audio_decoder_s
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos
        )
        torch.cuda.synchronize(engine.device)
        t_end = time.perf_counter()

        frame_times_s.append(t_end - t_step)
        backbone_times_s.append(t_after_bb - t_step)
        ad_times_s.append(engine.audio_decoder_s - ad_before)
        freqs_per_frame.append(float(np.mean(read_cpu_freqs_mhz())))
        tp = read_pkg_temp_c()
        if tp is not None:
            temps_per_frame.append(tp)

        engine.check_vram_guard(f"{tag}_f{fidx}")
        monitor.check_safety(f"{tag}_f{fidx}")
        pos += 1

    ar_decode_loop_s = time.perf_counter() - t_ar0
    ru_ar1 = resource.getrusage(resource.RUSAGE_SELF)
    dk_ar1 = read_diskstats()
    vm_ar1 = read_vmstat_subset()
    cpu_ar1 = read_proc_stat_cpu()
    natural_eos = int(cur_frame[0, 0].item()) == engine.eos_token_id

    nf = len(generated)
    wt = collect_lockless_worker_telemetry(engine)
    ar_expert_io_wait_ms = (engine.expert_io_wait_s * 1000.0) / max(1, nf)
    ar_expert_enq_ms = (engine.expert_compute_enqueue_s * 1000.0) / max(1, nf)
    ar_top_sync_ms = (engine.top_idx_sync_s * 1000.0) / max(1, nf)
    ar_h2d_mib_per_f = (engine.bytes_h2d / (1024.0 ** 2)) / max(1, nf)
    ad_loop_s = float(engine.audio_decoder_s)

    cache_stats = {
        "hits": int(engine.vram_cache.hits),
        "misses": int(engine.vram_cache.misses),
        "evictions": int(engine.vram_cache.evictions),
        "rejections": int(engine.vram_cache.admission_rejections),
        "admissions": int(engine.vram_cache.admissions),
        "hit_rate_pct": round(100.0 * engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses), 3),
    }
    pinned_stats = {
        "acquires": int(engine.pinned_slot_acquires),
        "ready_immediately": int(engine.pinned_slot_ready_immediately),
        "sync_waits": int(engine.pinned_slot_sync_waits),
        "wait_ms": round(engine.pinned_slot_wait_s * 1000.0, 3),
    }
    ooo_stats = {
        "dispatched_before_idx0": int(getattr(engine, "exp15_ooo_dispatched_before_idx0", 0)),
        "layers_with_ooo": int(getattr(engine, "exp15_layers_with_ooo", 0)),
    }

    dma_durs = []
    if audit_events and engine.copy_dma_events:
        for ev0, ev1 in engine.copy_dma_events:
            dma_durs.append(float(ev0.elapsed_time(ev1)))

    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024.0 ** 2)
    peak_ar_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024.0 ** 2)

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    frames_path = EXP15_RUNS_DIR / f"{tag}.frames.pt"
    wav_path = EXP15_RUNS_DIR / f"{tag}.wav"
    torch.save(frames_t, frames_path)
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")

    t_dac0 = time.perf_counter()
    codec, _, _, _ = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    torch.cuda.synchronize(0)
    dac_load_s = time.perf_counter() - t_dac0

    t_voc0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_vocode_s = time.perf_counter() - t_voc0
    sr = int(codec.sample_rate)

    t_w0 = time.perf_counter()
    sf.write(str(wav_path), audio, sr)
    wav_write_s = time.perf_counter() - t_w0
    total_generate_e2e_s = time.perf_counter() - t0

    peak_total_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024.0 ** 2)
    peak_total_reserved_mib = torch.cuda.max_memory_reserved(0) / (1024.0 ** 2)
    mem_sum = monitor.summary()
    peak_rss_mib = max(float(mem_sum["peak_proc_rss_mib"]), proc.memory_info().rss / (1024.0 ** 2))
    mi_end = read_meminfo()

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    ref_sha = sha256_file(DATA_DIR / "step4b_160_hello.wav")
    cur_sha = sha256_file(wav_path)

    codes_cpu = frames_t[:, 1:]
    has_nan = bool(np.isnan(audio).any())
    has_inf = bool(np.isinf(audio).any())
    audio_dur_s = float(len(audio) / sr)

    dk_pf = diff_diskstats(dk_pf0, dk_pf1)
    dk_ar = diff_diskstats(dk_ar0, dk_ar1)
    ar_cpu_s = (ru_ar1.ru_utime - ru_ar0.ru_utime) + (ru_ar1.ru_stime - ru_ar0.ru_stime)

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "candidate": candidate,
        "tag": tag,
        "audit_events": audit_events,
        "engine_init_s": round(engine_init_s, 4),
        "prefill_time_s": round(prefill_time_s, 4),
        "frame0_decode_s": round(frame0_decode_s, 4),
        "ar_decode_loop_s": round(ar_decode_loop_s, 4),
        "audio_decoder_loop_s": round(ad_loop_s, 4),
        "dac_load_s": round(dac_load_s, 4),
        "dac_vocode_s": round(dac_vocode_s, 4),
        "wav_write_s": round(wav_write_s, 4),
        "total_generate_e2e_s": round(total_generate_e2e_s, 4),
        "generated_frames": nf,
        "natural_eos": natural_eos,
        "sample_rate": sr,
        "audio_duration_s": round(audio_dur_s, 6),
        "mean_frame_ms": round(float(np.mean(frame_times_s)) * 1000.0, 3),
        "median_frame_ms": round(float(np.median(frame_times_s)) * 1000.0, 3),
        "mean_backbone_ms": round(float(np.mean(backbone_times_s)) * 1000.0, 3),
        "mean_ad_ms": round(float(np.mean(ad_times_s)) * 1000.0, 3),
        "ar_expert_io_wait_ms_per_f": round(ar_expert_io_wait_ms, 3),
        "ar_expert_enq_ms_per_f": round(ar_expert_enq_ms, 3),
        "ar_top_idx_sync_ms_per_f": round(ar_top_sync_ms, 3),
        "ar_h2d_mib_per_f": round(ar_h2d_mib_per_f, 2),
        "prefill_nvme_read_mib": round(dk_pf["read_mib"], 2),
        "prefill_nvme_busy_ms": int(dk_pf["io_busy_ms"]),
        "ar_nvme_read_mib_total": round(dk_ar["read_mib"], 2),
        "ar_nvme_read_mib_per_f": round(dk_ar["read_mib"] / max(1, nf), 2),
        "ar_nvme_busy_ms": int(dk_ar["io_busy_ms"]),
        "ar_nvme_eff_gbps": round((dk_ar["read_mib"] * 1024 * 1024 / max(1e-3, dk_ar["io_busy_ms"] * 1e-3)) / 1e9, 3),
        "worker_preadv_exec_mean_ms": round(float(np.mean(wt["io_execs_ms"])), 3) if wt["io_execs_ms"] else 0.0,
        "worker_preadv_exec_p95_ms": round(float(np.percentile(wt["io_execs_ms"], 95)), 3) if wt["io_execs_ms"] else 0.0,
        "worker_queue_wait_mean_ms": round(float(np.mean(wt["queue_waits_ms"])), 3) if wt["queue_waits_ms"] else 0.0,
        "worker_queue_wait_p95_ms": round(float(np.percentile(wt["queue_waits_ms"], 95)), 3) if wt["queue_waits_ms"] else 0.0,
        "worker_os_cache_hits_lt_0_5ms": int(sum(1 for x in wt["io_execs_ms"] if x < 0.5)),
        "worker_cpu_ms_per_f": round(wt["worker_cpu_ms"] / max(1, nf), 3),
        "h2d_dma_events_count": len(dma_durs),
        "h2d_dma_mean_ms": round(float(np.mean(dma_durs)), 3) if dma_durs else None,
        "h2d_dma_total_per_f_ms": round(sum(dma_durs) / max(1, nf), 3) if dma_durs else None,
        "ar_active_cores": round(ar_cpu_s / max(1e-6, ar_decode_loop_s), 3),
        "ar_cpu_stat_pct": diff_proc_stat_pct(cpu_ar0, cpu_ar1),
        "ar_vmstat_diff": diff_dict(vm_ar0, vm_ar1),
        "mean_cpu_freq_mhz": round(float(np.mean(freqs_per_frame)), 1) if freqs_per_frame else None,
        "mean_pkg_temp_c": round(float(np.mean(temps_per_frame)), 1) if temps_per_frame else None,
        "max_pkg_temp_c": round(float(np.max(temps_per_frame)), 1) if temps_per_frame else None,
        "peak_ar_alloc_mib": round(peak_ar_alloc_mib, 2),
        "peak_ar_reserved_mib": round(peak_ar_reserved_mib, 2),
        "peak_total_alloc_mib": round(peak_total_alloc_mib, 2),
        "peak_total_reserved_mib": round(peak_total_reserved_mib, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "mem_start_mib": {k: round(v, 1) for k, v in mi_start.items()},
        "mem_end_mib": {k: round(v, 1) for k, v in mi_end.items()},
        "min_avail_ram_mib": round(float(mem_sum["min_ram_available_mib"]), 1),
        "cache_stats": cache_stats,
        "pinned_stats": pinned_stats,
        "ooo_stats": ooo_stats,
        "parity": {
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "tokens_total": int(ref_frames.numel()),
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
            "wav_sha256": cur_sha,
            "wav_sha256_exact": cur_sha == ref_sha,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "rvq_min": int(codes_cpu.min().item()),
            "rvq_max": int(codes_cpu.max().item()),
        },
    }


def run_subprocess(cand: str, tag: str, audit_events: bool) -> dict:
    cmd = [sys.executable, __file__, "--run-single", cand, "--tag", tag]
    if audit_events:
        cmd.append("--audit-events")
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"Subprocess {tag} failed ({cp.returncode}):\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
    return json.loads(cp.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-single", type=str, default=None)
    parser.add_argument("--tag", type=str, default="test")
    parser.add_argument("--audit-events", action="store_true")
    parser.add_argument("--stage", choices=["diag", "e2e"], default=None)
    parser.add_argument("--schedule", type=str, default="W2,W4,OOO_W2,OOO_W2,W4,W2,W2,W4,OOO_W2")
    parser.add_argument("--out-name", type=str, default="exp15_e2e_results.json")
    parser.add_argument("--tag-prefix", type=str, default="e2e")
    args = parser.parse_args()

    if args.run_single:
        print(json.dumps(run_single(args.run_single, args.tag, audit_events=args.audit_events)))
        return

    if args.stage == "diag":
        # Phase 2 & Phase 3 single-run controlled parity + DMA event diagnostic stage
        order = ["W2", "W4", "W1", "OOO_W2"]
        res = []
        for idx, c in enumerate(order):
            r = run_subprocess(c, f"diag_{idx}_{c}", audit_events=True)
            res.append(r)
            assert r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"], f"Parity failed on {c}!"
            assert r["cache_stats"] == res[0]["cache_stats"], f"Cache stats drifted on {c} vs W2: {r['cache_stats']} vs {res[0]['cache_stats']}"
            time.sleep(2.0)
        out_path = EXP15_DIR / "exp15_diag_results.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(
            json.dumps(
                [
                    {
                        "cand": r["candidate"],
                        "e2e_s": r["total_generate_e2e_s"],
                        "prefill_s": r["prefill_time_s"],
                        "ar_s": r["ar_decode_loop_s"],
                        "io_wait_ms_f": r["ar_expert_io_wait_ms_per_f"],
                        "nvme_mib_f": r["ar_nvme_read_mib_per_f"],
                        "h2d_dma_ms": r["h2d_dma_mean_ms"],
                        "ad_ms": r["mean_ad_ms"],
                        "cache_hits": r["cache_stats"]["hits"],
                        "ooo_before0": r["ooo_stats"]["dispatched_before_idx0"],
                        "parity_ok": r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"],
                    }
                    for r in res
                ],
                indent=2,
            )
        )
        return

    if args.stage == "e2e":
        cands = [x.strip() for x in args.schedule.split(",") if x.strip()]
        runs = []
        counts: dict[str, int] = {}
        for c in cands:
            counts[c] = counts.get(c, 0) + 1
            tag = f"{args.tag_prefix}_{c}_r{counts[c]}"
            r = run_subprocess(c, tag, audit_events=False)
            assert r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"], f"E2E Parity failed on {tag}!"
            assert r["cache_stats"] == runs[0]["cache_stats"] if runs else True, f"Cache stats drifted on {tag}!"
            runs.append(r)
            time.sleep(2.0)
        out_path = EXP15_DIR / args.out_name
        out_path.write_text(json.dumps(runs, indent=2) + "\n")

        grouped: dict[str, list[dict]] = {}
        for r in runs:
            grouped.setdefault(r["candidate"], []).append(r)
        summary = {}
        for c, lst in grouped.items():
            e2es = [x["total_generate_e2e_s"] for x in lst]
            ars = [x["ar_decode_loop_s"] for x in lst]
            pfs = [x["prefill_time_s"] for x in lst]
            iows = [x["ar_expert_io_wait_ms_per_f"] for x in lst]
            nvmes = [x["ar_nvme_read_mib_per_f"] for x in lst]
            summary[c] = {
                "n": len(lst),
                "e2e_runs_s": e2es,
                "e2e_mean_s": round(float(np.mean(e2es)), 4),
                "e2e_median_s": round(float(np.median(e2es)), 4),
                "prefill_median_s": round(float(np.median(pfs)), 4),
                "ar_median_s": round(float(np.median(ars)), 4),
                "io_wait_ms_f_median": round(float(np.median(iows)), 2),
                "nvme_mib_f_median": round(float(np.median(nvmes)), 2),
            }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
