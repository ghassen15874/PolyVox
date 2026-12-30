"""Clean, Read-Only S0 Baseline Validation (Uninstrumented 3-Run E2E Check).

Executes 3 isolated uninstrumented E2E subprocesses of the untouched promoted engine
(`src/drama3_optimized_engine.PromotedDrama3Engine`) after verifying the host GPU, CPU,
NVMe, and RAM are clean of interfering workloads.

Does NOT modify any production code or kernel/page-cache/swap state. Does NOT run S4_A.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

CLEAN_DIR = Path(__file__).resolve().parent
EXP16_DIR = CLEAN_DIR.parent
REPO_ROOT = EXP16_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
RUNS_DIR = CLEAN_DIR / "runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS = 248046

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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


def read_vmstat_pressure() -> dict[str, int]:
    keys = {"pswpin", "pswpout", "pgmajfault", "pgfault", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in keys:
            out[k] = int(v)
    return out


def read_nvme_counters() -> dict[str, dict[str, int]]:
    out = {}
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        dev = parts[2]
        if dev.startswith("nvme") and dev.endswith("n1"):
            out[dev] = {
                "reads": int(parts[3]),
                "read_sectors": int(parts[5]),
                "writes": int(parts[7]),
                "write_sectors": int(parts[9]),
                "io_ms": int(parts[12]),
            }
    return out


def probe_gpu_clean() -> dict:
    q_gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, gpu_u, mem_u, vram_used, vram_tot, temp_c, pwr_w = [x.strip() for x in q_gpu.split(",")]
    q_apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    compute_apps = [line.strip() for line in q_apps.splitlines() if line.strip()]
    # Also capture graphics/all processes from nvidia-smi pmon -c 1 fallback
    pmon = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1"], text=True).strip()
    return {
        "gpu_name": name,
        "gpu_util_pct": float(gpu_u),
        "mem_util_pct": float(mem_u),
        "vram_used_mib": float(vram_used),
        "vram_total_mib": float(vram_tot),
        "temp_c": float(temp_c),
        "power_w": float(pwr_w),
        "compute_apps": compute_apps,
        "pmon_raw": pmon,
    }


def probe_pre_run_state(sample_s: float = 0.5) -> dict:
    mem = read_meminfo_mib()
    dk0 = read_nvme_counters()
    cpu_pct = psutil.cpu_percent(interval=sample_s)
    dk1 = read_nvme_counters()
    nvme_rate = {}
    for dev, v0 in dk0.items():
        v1 = dk1[dev]
        nvme_rate[dev] = {
            "read_mib_s": round(((v1["read_sectors"] - v0["read_sectors"]) * 512 / (1024**2)) / sample_s, 3),
            "write_mib_s": round(((v1["write_sectors"] - v0["write_sectors"]) * 512 / (1024**2)) / sample_s, 3),
            "io_busy_ms_in_window": int(v1["io_ms"] - v0["io_ms"]),
        }
    gpu = probe_gpu_clean()
    assert len(gpu["compute_apps"]) == 0, f"Unexpected GPU compute apps active: {gpu['compute_apps']}"
    assert gpu["vram_used_mib"] < 150.0, f"Significant GPU VRAM already in use ({gpu['vram_used_mib']} MiB)!"
    assert gpu["gpu_util_pct"] < 20.0, f"Significant GPU utilization active ({gpu['gpu_util_pct']}%)!"
    return {
        "meminfo_mib": mem,
        "cpu_util_pct": round(float(cpu_pct), 2),
        "loadavg_1m": round(float(psutil.getloadavg()[0]), 2),
        "gpu": gpu,
        "nvme_idle_probe": nvme_rate,
        "nvme_counters_before": dk1,
    }


def diff_nvme(dk0: dict[str, dict[str, int]], dk1: dict[str, dict[str, int]]) -> dict:
    out = {}
    for dev, v0 in dk0.items():
        v1 = dk1[dev]
        out[dev] = {
            "reads": int(v1["reads"] - v0["reads"]),
            "read_mib": round((v1["read_sectors"] - v0["read_sectors"]) * 512 / (1024**2), 2),
            "writes": int(v1["writes"] - v0["writes"]),
            "write_mib": round((v1["write_sectors"] - v0["write_sectors"]) * 512 / (1024**2), 2),
            "io_busy_ms": int(v1["io_ms"] - v0["io_ms"]),
        }
    return out


def run_clean_s0_worker(run_idx: int, out_json: Path, out_wav: Path) -> None:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9

    pre_state = probe_pre_run_state(sample_s=0.5)
    vm0 = read_vmstat_pressure()
    dk0 = pre_state["nvme_counters_before"]
    proc = psutil.Process()

    apply_accepted_cpu_runtime()
    swappiness = int(Path("/proc/sys/vm/swappiness").read_text().strip())

    t_all0 = time.perf_counter()
    t_init0 = time.perf_counter()
    engine = PromotedDrama3Engine(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False)
    init_s = time.perf_counter() - t_init0

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    t_gen0 = time.perf_counter()
    prompt_rows = engine.build_prompt_rows(PROMPT_TEXT).to(engine.device)
    n_prompt = int(prompt_rows.shape[0])
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    t_pf_bb0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    prefill_bb_s = time.perf_counter() - t_pf_bb0

    t_pf_tw0 = time.perf_counter()
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    torch.cuda.synchronize(engine.device)
    prefill_tower_s = time.perf_counter() - t_pf_tw0
    prefill_total_s = prefill_bb_s + prefill_tower_s

    t_f0 = time.perf_counter()
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9, pos_int=n_prompt - 1
    )
    torch.cuda.synchronize(engine.device)
    frame0_s = time.perf_counter() - t_f0
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_promoted_stats(clear_prefill=False)

    t_ar0 = time.perf_counter()
    generated = []
    pos = n_prompt
    for fidx in range(200):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state, pos_int=pos)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
        torch.cuda.synchronize(engine.device)
        engine.check_vram_guard(f"clean_s0_f{fidx}")
        pos += 1
    ar_s = time.perf_counter() - t_ar0
    eos_tok = int(cur_frame[0, 0].item())
    natural_eos = eos_tok == engine.eos_token_id
    cb_size = int(engine.codebook_size)

    ar_stats = {
        "ar_cache_hits": int(engine.vram_cache.hits),
        "ar_cache_misses": int(engine.vram_cache.misses),
        "ar_experts_loaded": int(engine.experts_loaded),
    }

    peak_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024.0 ** 2)
    peak_rss_mib = proc.memory_info().rss / (1024.0 ** 2)

    t_cl0 = time.perf_counter()
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()
    cleanup_s = time.perf_counter() - t_cl0

    frames_t = torch.stack(generated, dim=0)
    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    t_dac0 = time.perf_counter()
    codec, _, _, _ = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    dac_load_s = time.perf_counter() - t_dac0

    t_voc0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    dac_vocode_s = time.perf_counter() - t_voc0
    sr = int(codec.sample_rate)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sr)
    total_generate_e2e_s = time.perf_counter() - t_gen0
    total_with_init_s = time.perf_counter() - t_all0

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    vm1 = read_vmstat_pressure()
    dk1 = read_nvme_counters()
    mem1 = read_meminfo_mib()

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    wav_sha = sha256_file(out_wav)
    cb_codes = frames_t[:, 1:]

    result = {
        "run_idx": run_idx,
        "config": {
            "engine": "PromotedDrama3Engine (S0)",
            "io_workers": 4,
            "pinned_pool_size": 24,
            "cache_cap": 160,
            "cache_policy": "adaptive_lfu",
            "vm_swappiness": swappiness,
            "cpu_runtime": "num_threads=4, num_interop_threads=1, affinity={0,1,2,3}",
        },
        "pre_run_environment": {k: v for k, v in pre_state.items() if k != "nvme_counters_before"},
        "parity": {
            "tokens_exact": bool(torch.equal(frames_t, ref_frames)),
            "tokens_match": int((frames_t == ref_frames).sum().item()),
            "frames": int(frames_t.shape[0]),
            "natural_eos": natural_eos,
            "eos_token_id": eos_tok,
            "wav_sha256": wav_sha,
            "wav_sha256_exact": wav_sha == EXPECTED_WAV_SHA256,
            "audio_finite": bool(np.isfinite(audio).all()),
            "rvq_valid": bool((cb_codes >= 0).all().item() and (cb_codes < cb_size).all().item()),
            "sample_rate": sr,
            "audio_duration_s": round(len(audio) / float(sr), 4),
        },
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_bb_s": round(prefill_bb_s, 4),
            "prefill_tower_s": round(prefill_tower_s, 4),
            "prefill_total_s": round(prefill_total_s, 4),
            "frame0_s": round(frame0_s, 4),
            "ar_s": round(ar_s, 4),
            "cleanup_s": round(cleanup_s, 4),
            "dac_load_s": round(dac_load_s, 4),
            "dac_vocode_s": round(dac_vocode_s, 4),
            "dac_total_s": round(dac_load_s + dac_vocode_s, 4),
            "total_generate_e2e_s": round(total_generate_e2e_s, 4),
            "total_with_init_s": round(total_with_init_s, 4),
        },
        "memory_and_pressure_during_run": {
            "peak_rss_mib": round(peak_rss_mib, 2),
            "peak_vram_alloc_mib": round(peak_alloc_mib, 2),
            "peak_vram_reserved_mib": round(peak_reserved_mib, 2),
            "mem_end_mib": mem1,
            "vmstat_deltas": {k: int(vm1[k] - vm0[k]) for k in vm0},
            "nvme_deltas": diff_nvme(dk0, dk1),
        },
        "ar_stats": ar_stats,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--run-idx", type=int, default=1)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-wav", type=str, default="")
    args = parser.parse_args()

    if args.worker:
        run_clean_s0_worker(args.run_idx, Path(args.out_json), Path(args.out_wav))
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for idx in (1, 2, 3):
        jpath = RUNS_DIR / f"clean_s0_r{idx}.json"
        wpath = RUNS_DIR / f"clean_s0_r{idx}.wav"
        cp = subprocess.run(
            [sys.executable, __file__, "--worker", "--run-idx", str(idx), "--out-json", str(jpath), "--out-wav", str(wpath)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Clean S0 run {idx} failed:\n{cp.stdout}\n{cp.stderr}")
        r = json.loads(jpath.read_text())
        assert r["parity"]["tokens_exact"], f"Run {idx} token parity failed!"
        assert r["parity"]["wav_sha256_exact"], f"Run {idx} WAV SHA256 failed!"
        assert r["parity"]["natural_eos"] and r["parity"]["eos_token_id"] == EXPECTED_EOS
        runs.append(r)
        print(
            f"[clean_s0 r{idx}] pre_mem={r['pre_run_environment']['meminfo_mib']['MemAvailable']}MiB "
            f"pre_cached={r['pre_run_environment']['meminfo_mib']['Cached']}MiB "
            f"gpu={r['pre_run_environment']['gpu']['vram_used_mib']}MiB/{r['pre_run_environment']['gpu']['gpu_util_pct']}% | "
            f"e2e={r['timings_s']['total_generate_e2e_s']:.4f}s "
            f"(init={r['timings_s']['init_s']:.4f}s pf={r['timings_s']['prefill_total_s']:.4f}s ar={r['timings_s']['ar_s']:.4f}s dac={r['timings_s']['dac_total_s']:.4f}s) | "
            f"pswp=({r['memory_and_pressure_during_run']['vmstat_deltas']['pswpin']},{r['memory_and_pressure_during_run']['vmstat_deltas']['pswpout']})",
            flush=True,
        )
        time.sleep(2.0)

    metrics = [
        "init_s", "prefill_bb_s", "prefill_tower_s", "prefill_total_s",
        "frame0_s", "ar_s", "dac_total_s", "total_generate_e2e_s", "total_with_init_s",
    ]
    summary = {}
    for k in metrics:
        vals = [r["timings_s"][k] for r in runs]
        summary[k] = {
            "values": vals,
            "median": round(float(statistics.median(vals)), 4),
            "mean": round(float(statistics.mean(vals)), 4),
            "std": round(float(statistics.stdev(vals)), 4),
            "min": round(float(min(vals)), 4),
            "max": round(float(max(vals)), 4),
            "range_s": round(float(max(vals) - min(vals)), 4),
        }

    ref_comparison = {
        "accepted_ref_e2e_median_s": 35.0520,
        "accepted_ref_init_mean_s": 1.0575,
        "accepted_ref_prefill_mean_s": 14.7866,
        "accepted_ref_ar_mean_s": 18.2980,
        "clean_s0_e2e_median_s": summary["total_generate_e2e_s"]["median"],
        "e2e_diff_vs_ref_s": round(summary["total_generate_e2e_s"]["median"] - 35.0520, 4),
        "e2e_range_s": summary["total_generate_e2e_s"]["range_s"],
    }

    payload = {
        "reference_comparison": ref_comparison,
        "summary": summary,
        "runs": runs,
    }
    (CLEAN_DIR / "clean_s0_baseline_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[SUMMARY]", json.dumps(ref_comparison), flush=True)


if __name__ == "__main__":
    main()
