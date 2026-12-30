"""Experiment 16 — Gate 4: Post-Merge Validation of Integrated PromotedDrama3Engine.

1. Real implementation fault-injection against integrated `PromotedDrama3Engine._run_backbone_layer`.
2. Bitwise cache-invariance & parity audit comparing `drama3_optimized_engine.s0_backup.py` vs
   integrated `src/drama3_optimized_engine.py`.
3. Three clean, uninstrumented E2E production subprocesses compared against the clean S0
   reference median (34.9263 s).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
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

PHASE3_DIR = Path(__file__).resolve().parent
EXP16_DIR = PHASE3_DIR.parent
REPO_ROOT = EXP16_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
RUNS_DIR = PHASE3_DIR / "gate4_runs"
BACKUP_PATH = PHASE3_DIR / "drama3_optimized_engine.s0_backup.py"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS = 248046
CLEAN_S0_REF_MEDIAN_S = 34.9263

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PHASE3_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE3_DIR))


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


def read_vmstat_swap() -> dict[str, int]:
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in ("pswpin", "pswpout", "pgmajfault"):
            out[k] = int(v)
    return out


def probe_gpu_clean() -> dict:
    q_gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gpu_u, mem_u, vram_used, vram_tot, temp_c = [float(x.strip()) for x in q_gpu.split(",")]
    q_apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps = [line.strip() for line in q_apps.splitlines() if line.strip()]
    assert len(apps) == 0, f"Competing GPU workload detected: {apps}"
    assert vram_used < 150.0 and gpu_u < 20.0
    return {"gpu_util_pct": gpu_u, "mem_util_pct": mem_u, "vram_used_mib": vram_used, "vram_total_mib": vram_tot, "temp_c": temp_c}


def cache_snap(cache) -> dict:
    return {
        "step_counter": int(cache.step_counter),
        "hits": int(cache.hits),
        "misses": int(cache.misses),
        "admissions": int(cache.admissions),
        "evictions": int(cache.evictions),
        "admission_rejections": int(cache.admission_rejections),
        "resident_count": int(cache.resident_count()),
        "lfu_map": sorted((str(k), int(v)) for k, v in cache.lfu_map.items()),
        "last_used": sorted((str(k), int(v)) for k, v in cache.last_used.items()),
        "freq": sorted((str(k), int(v)) for k, v in cache.freq.items()),
    }


def load_s0_backup_cls():
    spec = importlib.util.spec_from_file_location("s0_backup_mod", str(BACKUP_PATH))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.PromotedDrama3Engine, mod.apply_accepted_cpu_runtime


def run_worker(kind: str, audit: bool, out_json: Path, out_wav: Path) -> None:
    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9

    if kind == "s0_backup":
        cls, apply_rt = load_s0_backup_cls()
        engine = None
    else:
        from src.drama3_optimized_engine import PromotedDrama3Engine as cls, apply_accepted_cpu_runtime as apply_rt

    gpu_pre = probe_gpu_clean()
    mem_pre = read_meminfo_mib()
    vm0 = read_vmstat_swap()
    cpu_pre = round(float(psutil.cpu_percent(interval=0.5)), 2)
    freqs_pre = [round(float(f.current), 1) for f in psutil.cpu_freq(percpu=True)[:4]]
    acad_online = Path("/sys/class/power_supply/ACAD/online").read_text().strip()
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    epp_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    epp = epp_path.read_text().strip() if epp_path.exists() else "n/a"

    apply_rt()
    proc = psutil.Process()

    t_all0 = time.perf_counter()
    t_init0 = time.perf_counter()
    if kind == "promoted":
        engine = cls(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False, audit_invariants=audit)
    else:
        engine = cls(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False)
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

    pf_cache = cache_snap(engine.vram_cache) if audit else None
    s4a_telemetry = (
        {
            "s4a_max_pinned_in_use": int(engine.s4a_max_pinned_in_use),
            "s4a_prefill_lookahead_submitted": int(engine.s4a_prefill_lookahead_submitted),
            "s4a_prefill_chunks": int(engine.s4a_prefill_chunks),
            "s4a_prefill_miss_units": int(engine.s4a_prefill_miss_units),
        }
        if (audit and kind == "promoted")
        else None
    )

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
        engine.check_vram_guard(f"gate4_f{fidx}")
        pos += 1
    ar_s = time.perf_counter() - t_ar0
    eos_tok = int(cur_frame[0, 0].item())
    natural_eos = eos_tok == engine.eos_token_id
    cb_size = int(engine.codebook_size)

    ar_cache = cache_snap(engine.vram_cache) if audit else None
    ar_stats = {
        "ar_cache_hits": int(engine.vram_cache.hits),
        "ar_cache_misses": int(engine.vram_cache.misses),
        "ar_experts_loaded": int(engine.experts_loaded),
        "free_pinned_after_ar": int(len(engine.free_pinned)),
    }

    peak_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(engine.device) / (1024.0 ** 2)
    peak_rss_mib = proc.memory_info().rss / (1024.0 ** 2)

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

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
    total_e2e_s = time.perf_counter() - t_gen0
    total_with_init_s = time.perf_counter() - t_all0

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    vm1 = read_vmstat_swap()
    mem_post = read_meminfo_mib()
    freqs_post = [round(float(f.current), 1) for f in psutil.cpu_freq(percpu=True)[:4]]

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    wav_sha = sha256_file(out_wav)
    cb_codes = frames_t[:, 1:]

    out = {
        "kind": kind,
        "audit": audit,
        "pre_run_host": {
            "meminfo_mib": mem_pre,
            "cpu_util_pct": cpu_pre,
            "cpu_freq_mhz": freqs_pre,
            "cpu_freq_mean_mhz": round(sum(freqs_pre) / max(1, len(freqs_pre)), 1),
            "acad_online": acad_online,
            "governor": governor,
            "epp": epp,
            "gpu": gpu_pre,
        },
        "post_run_cpu_freq_mhz": freqs_post,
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
        },
        "timings_s": {
            "init_s": round(init_s, 4),
            "prefill_bb_s": round(prefill_bb_s, 4),
            "prefill_tower_s": round(prefill_tower_s, 4),
            "prefill_total_s": round(prefill_total_s, 4),
            "frame0_s": round(frame0_s, 4),
            "ar_s": round(ar_s, 4),
            "dac_total_s": round(dac_load_s + dac_vocode_s, 4),
            "total_generate_e2e_s": round(total_e2e_s, 4),
            "total_with_init_s": round(total_with_init_s, 4),
        },
        "resources": {
            "peak_rss_mib": round(peak_rss_mib, 2),
            "peak_vram_alloc_mib": round(peak_alloc_mib, 2),
            "peak_vram_reserved_mib": round(peak_reserved_mib, 2),
            "mem_end_mib": mem_post,
            "pswpin_delta": int(vm1["pswpin"] - vm0["pswpin"]),
            "pswpout_delta": int(vm1["pswpout"] - vm0["pswpout"]),
            "pgmajfault_delta": int(vm1["pgmajfault"] - vm0["pgmajfault"]),
        },
        "ar_stats": ar_stats,
    }
    if audit:
        out["pf_cache"] = pf_cache
        out["ar_cache"] = ar_cache
        if s4a_telemetry is not None:
            out["s4a_telemetry"] = s4a_telemetry
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--kind", choices=["s0_backup", "promoted"], default="promoted")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-wav", type=str, default="")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.kind, args.audit, Path(args.out_json), Path(args.out_wav))
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Real Fault-Injection against integrated src/drama3_optimized_engine.py!
    cp_fi = subprocess.run(
        [sys.executable, str(PHASE3_DIR / "exp16_gate1_gate2.py"), "--mode", "gate2_only", "--target", "promoted"],
        capture_output=True,
        text=True,
    )
    if cp_fi.returncode != 0:
        raise RuntimeError(f"Post-merge fault injection failed:\n{cp_fi.stdout}\n{cp_fi.stderr}")
    fault_res = json.loads(cp_fi.stdout)
    assert fault_res["passed"] and fault_res["target"] == "promoted"
    print("[GATE 4 Fault-Injection] PASSED on integrated PromotedDrama3Engine!", flush=True)

    # 2. Cache-Invariance & Full Correctness Audit (s0_backup vs integrated promoted)
    audit_res = {}
    for kind in ("s0_backup", "promoted"):
        jpath = RUNS_DIR / f"audit_{kind}.json"
        wpath = RUNS_DIR / f"audit_{kind}.wav"
        cp = subprocess.run(
            [sys.executable, __file__, "--worker", "--kind", kind, "--audit", "--out-json", str(jpath), "--out-wav", str(wpath)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Gate 4 audit {kind} failed:\n{cp.stdout}\n{cp.stderr}")
        audit_res[kind] = json.loads(jpath.read_text())
        assert audit_res[kind]["parity"]["tokens_exact"]
        assert audit_res[kind]["parity"]["wav_sha256_exact"]
        assert audit_res[kind]["parity"]["natural_eos"] and audit_res[kind]["parity"]["eos_token_id"] == EXPECTED_EOS
        assert audit_res[kind]["parity"]["audio_finite"] and audit_res[kind]["parity"]["rvq_valid"]
        time.sleep(2.0)

    pf_cache_exact = audit_res["s0_backup"]["pf_cache"] == audit_res["promoted"]["pf_cache"]
    ar_cache_exact = audit_res["s0_backup"]["ar_cache"] == audit_res["promoted"]["ar_cache"]
    assert pf_cache_exact and ar_cache_exact, "Cache state diverged after production merge!"
    # Strip verbose map arrays before storing concise audit summary
    for kind in ("s0_backup", "promoted"):
        for k in ("pf_cache", "ar_cache"):
            audit_res[kind][k] = {sk: sv for sk, sv in audit_res[kind][k].items() if sk not in ("lfu_map", "last_used", "freq")}
    print("[GATE 4 Cache-Parity] EXACT=(pf:", pf_cache_exact, "ar:", ar_cache_exact, ")", audit_res["promoted"]["s4a_telemetry"], flush=True)

    # 3. Three Clean Uninstrumented E2E Production Runs
    prod_runs = []
    for idx in (1, 2, 3):
        jpath = RUNS_DIR / f"prod_e2e_r{idx}.json"
        wpath = RUNS_DIR / f"prod_e2e_r{idx}.wav"
        cp = subprocess.run(
            [sys.executable, __file__, "--worker", "--kind", "promoted", "--out-json", str(jpath), "--out-wav", str(wpath)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Gate 4 prod run {idx} failed:\n{cp.stdout}\n{cp.stderr}")
        r = json.loads(jpath.read_text())
        assert r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"]
        assert r["parity"]["natural_eos"] and r["parity"]["eos_token_id"] == EXPECTED_EOS
        assert r["ar_stats"]["free_pinned_after_ar"] == 24
        prod_runs.append(r)
        pre = r["pre_run_host"]["meminfo_mib"]
        print(
            f"[GATE 4 Prod r{idx}] pre=(Avail={pre['MemAvailable']:.0f},Cached={pre['Cached']:.0f}) "
            f"e2e={r['timings_s']['total_generate_e2e_s']:.4f}s "
            f"(init={r['timings_s']['init_s']:.4f}s pf_bb={r['timings_s']['prefill_bb_s']:.4f}s "
            f"pf_tot={r['timings_s']['prefill_total_s']:.4f}s ar={r['timings_s']['ar_s']:.4f}s) "
            f"vram_res={r['resources']['peak_vram_reserved_mib']:.1f}MiB "
            f"pswp=({r['resources']['pswpin_delta']},{r['resources']['pswpout_delta']})",
            flush=True,
        )
        time.sleep(2.0)

    summary = {}
    for k in ("init_s", "prefill_bb_s", "prefill_tower_s", "prefill_total_s", "frame0_s", "ar_s", "dac_total_s", "total_generate_e2e_s"):
        vals = [r["timings_s"][k] for r in prod_runs]
        summary[k] = {
            "values": vals,
            "median": round(float(statistics.median(vals)), 4),
            "mean": round(float(statistics.mean(vals)), 4),
            "std": round(float(statistics.stdev(vals)), 4),
            "min": round(float(min(vals)), 4),
            "max": round(float(max(vals)), 4),
        }

    delta_vs_clean_s0_median = round(CLEAN_S0_REF_MEDIAN_S - summary["total_generate_e2e_s"]["median"], 4)
    delta_pf_bb_vs_clean_s0_median = round(12.5424 - summary["prefill_bb_s"]["median"], 4)

    promote_ok = (
        fault_res["passed"]
        and pf_cache_exact
        and ar_cache_exact
        and all(r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"] for r in prod_runs)
        and all(r["resources"]["peak_vram_reserved_mib"] <= 3532.0 for r in prod_runs)
        and all(r["resources"]["pswpout_delta"] == 0 for r in prod_runs)
        and delta_vs_clean_s0_median >= 0.5
    )
    verdict = "PROMOTE" if promote_ok else "ROLLBACK"

    payload = {
        "verdict": verdict,
        "clean_s0_reference_median_s": CLEAN_S0_REF_MEDIAN_S,
        "clean_s0_reference_prefill_bb_median_s": 12.5424,
        "e2e_improvement_vs_clean_s0_median_s": delta_vs_clean_s0_median,
        "prefill_bb_improvement_vs_clean_s0_median_s": delta_pf_bb_vs_clean_s0_median,
        "post_merge_fault_injection": fault_res,
        "post_merge_cache_parity": {
            "prefill_cache_state_identical": pf_cache_exact,
            "ar_cache_state_identical": ar_cache_exact,
            "s0_backup": audit_res["s0_backup"],
            "promoted": audit_res["promoted"],
        },
        "post_merge_uninstrumented_summary": summary,
        "post_merge_runs": prod_runs,
    }
    (EXP16_DIR / "experiment16_gate4_postmerge_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[GATE 4 VERDICT] {verdict} | prod_med_e2e={summary['total_generate_e2e_s']['median']:.4f}s "
        f"(vs clean S0 {CLEAN_S0_REF_MEDIAN_S:.4f}s => -{delta_vs_clean_s0_median:.4f}s) | "
        f"prod_med_pf_bb={summary['prefill_bb_s']['median']:.4f}s (vs 12.5424s => -{delta_pf_bb_vs_clean_s0_median:.4f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
