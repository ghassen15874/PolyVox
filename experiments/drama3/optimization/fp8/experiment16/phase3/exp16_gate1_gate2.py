"""Experiment 16 Gates 1 & 2 Verification Harness.

Gate 2: Real implementation fault-injection tests exercising the ACTUAL
`_run_backbone_layer` (and its internal `pump_lookahead`, `submit_prefetch`,
`release_slot_once`, `owned_slots`, `prefetched`, and `finally:` cleanup) on
`Exp16S4APrefillEngine` (and post-merge `PromotedDrama3Engine`).

Gate 1: Clean 3-pair balanced interleaved benchmark (`S0->S4_A`, `S4_A->S0`, `S0->S4_A`)
comparing isolated `Exp16S4APrefillEngine` vs untouched `PromotedDrama3Engine`.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import soundfile as sf
import torch

PHASE3_DIR = Path(__file__).resolve().parent
EXP16_DIR = PHASE3_DIR.parent
REPO_ROOT = EXP16_DIR.parents[2]
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
RUNS_DIR = PHASE3_DIR / "gate1_runs"

PROMPT_TEXT = "Hello world!"
EXPECTED_WAV_SHA256 = "4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092"
EXPECTED_EOS = 248046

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


def read_vmstat_pressure() -> dict[str, int]:
    keys = {"pswpin", "pswpout", "pgmajfault", "pgfault", "pgscan_kswapd", "pgscan_direct"}
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in keys:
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
    compute_apps = [line.strip() for line in q_apps.splitlines() if line.strip()]
    assert len(compute_apps) == 0, f"Competing GPU compute app detected: {compute_apps}"
    assert vram_used < 150.0, f"Unexpected GPU VRAM used before clean run: {vram_used} MiB"
    assert gpu_u < 20.0, f"Unexpected GPU load before clean run: {gpu_u}%"
    return {
        "gpu_util_pct": gpu_u,
        "mem_util_pct": mem_u,
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_tot,
        "temp_c": temp_c,
    }


def make_lightweight_real_engine(target_kind: str):
    """Instantiate the real Engine class without loading 15 safetensors shards,
    preserving genuine CUDA events, pinned pool, executor, and `_run_backbone_layer`."""
    from experiments.optimization.async_io.direct_pread_async_engine import ExpertGpuSlot, ExpertPinnedSlot
    from experiments.optimization.data_movement.vram_expert_cache_engine import OnlineVramExpertCache
    from experiments.optimization.experiment16.phase3.s4a_prefill_lookahead_engine import Exp16S4APrefillEngine
    from src.drama3_optimized_engine import PromotedDrama3Engine

    cls = Exp16S4APrefillEngine if target_kind == "isolated_s4a" else PromotedDrama3Engine
    eng = cls.__new__(cls)
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    eng.config = cfg
    eng.tc = cfg["text_config"]
    eng.device = torch.device("cuda:0")
    eng.dtype = torch.bfloat16
    eng.n_miss_slots = max(8, int(eng.tc["num_experts_per_tok"]))
    eng.executor = ThreadPoolExecutor(max_workers=4)
    eng.copy_stream = torch.cuda.Stream(device=eng.device)
    eng.free_pinned = deque(ExpertPinnedSlot() for _ in range(24))
    eng._total_pinned_pool = len(eng.free_pinned)
    eng.gpu_slots = [ExpertGpuSlot(eng.device) for _ in range(eng.n_miss_slots)]
    eng.slot_copy_done = [torch.cuda.Event() for _ in range(eng.n_miss_slots)]
    eng.slot_compute_done = [torch.cuda.Event() for _ in range(eng.n_miss_slots)]
    eng._pin_state = {id(s): [torch.cuda.Event(enable_timing=False), False] for s in eng.free_pinned}
    eng.vram_cache = OnlineVramExpertCache(cap=32, policy="adaptive_lfu", device=eng.device, decay_every_frames=20)

    eng.audit_events = False
    eng.audit_invariants = True
    eng.instrument_prefill_io = False
    eng.pinned_slot_acquires = 0
    eng.pinned_slot_ready_immediately = 0
    eng.pinned_slot_sync_waits = 0
    eng.pinned_slot_wait_s = 0.0
    eng.positions_sync_s = 0.0
    eng.top_idx_sync_s = 0.0
    eng.bytes_ssd_logical = 0
    eng.bytes_h2d = 0
    eng.h2d_calls = 0
    eng.experts_loaded = 0
    eng.expert_io_wait_s = 0.0
    eng.s4a_max_pinned_in_use = 0
    eng.s4a_prefill_lookahead_submitted = 0
    eng.s4a_prefill_chunks = 0
    eng.s4a_prefill_miss_units = 0
    eng.s4a_prefill_io_records = []

    h_sz = int(eng.tc["hidden_size"])
    kh = int(eng.tc["linear_num_key_heads"])
    kd = int(eng.tc["linear_key_head_dim"])
    vh = int(eng.tc["linear_num_value_heads"])
    vd = int(eng.tc["linear_value_head_dim"])
    conv_k = int(eng.tc["linear_conv_kernel_dim"])
    key_dim = kh * kd
    val_dim = vh * vd
    qkv_dim = 2 * key_dim + val_dim
    n_exp = int(eng.tc["num_experts"])

    # Dense weights tuned so gate logits select diverse experts (spread across >= 4 chunks)
    torch.manual_seed(7)
    gate_w = torch.randn((n_exp, h_sz), dtype=torch.bfloat16, device=eng.device) * 0.5
    dense_cache = {
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(h_sz, dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros((qkv_dim, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.zeros((val_dim, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": torch.zeros((vh, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.zeros((vh, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.zeros((qkv_dim, 1, conv_k), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.dt_bias": torch.zeros(vh, dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.A_log": torch.zeros(vh, dtype=torch.float32, device=eng.device),
        "model.language_model.layers.0.linear_attn.norm.weight": torch.ones(vd, dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.zeros((h_sz, val_dim), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.ones(h_sz, dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.mlp.gate.weight": gate_w,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": torch.zeros((1, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.zeros((512, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.zeros((512, h_sz), dtype=torch.bfloat16, device=eng.device),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.zeros((h_sz, 512), dtype=torch.bfloat16, device=eng.device),
    }
    eng._get_dense_gpu = lambda name: dense_cache[name]
    state = SimpleNamespace(
        conv_states={0: torch.zeros((1, qkv_dim, conv_k), dtype=torch.bfloat16, device=eng.device)},
        recurrent_states={0: torch.zeros((1, vh, kd, vd), dtype=torch.float32, device=eng.device)},
    )
    x = torch.randn((1, 29, h_sz), dtype=torch.bfloat16, device=eng.device)
    positions = torch.arange(29, dtype=torch.int64, device=eng.device)
    return eng, x, positions, state


def run_gate2_real_fault_injection(target_kind: str = "isolated_s4a") -> dict:
    """Test real `_run_backbone_layer` failure paths:
    2A: worker read OSError while lookahead chunks are queued/active in executor
    2B: maybe_admit RuntimeError AFTER _mark_pinned_slot_pending_copy on chunk 0
    2C: executor.submit RuntimeError mid-pump_lookahead
    Plus normal recovery pass immediately after fault tests!
    """
    eng, x, positions, state = make_lightweight_real_engine(target_kind)
    orig_pool_ids = {id(s) for s in eng.free_pinned}
    assert len(orig_pool_ids) == 24

    lock = threading.Lock()
    writes_after_release = 0
    writes_on_dma_active = 0
    total_reads = 0

    def guarded_read_factory(fail_on_call: int | None = None):
        cnt = {"n": 0}
        def read_fn(ep: str, slot) -> None:
            nonlocal writes_after_release, writes_on_dma_active, total_reads
            with lock:
                cnt["n"] += 1
                my_n = cnt["n"]
                in_free_pre = any(s is slot for s in list(eng.free_pinned))
                dma_flag_pre = eng._pin_state[id(slot)][1]
                if in_free_pre:
                    writes_after_release += 1
                if dma_flag_pre:
                    writes_on_dma_active += 1
            time.sleep(0.012)
            with lock:
                in_free_mid = any(s is slot for s in list(eng.free_pinned))
                if in_free_mid:
                    writes_after_release += 1
            if fail_on_call is not None and my_n == fail_on_call:
                raise OSError(f"Injected worker OSError at read #{my_n} ({ep})")
            # Fill slot buffers safely
            slot.buf.fill_(1)
            with lock:
                in_free_post = any(s is slot for s in list(eng.free_pinned))
                if in_free_post:
                    writes_after_release += 1
                total_reads += 1
        return read_fn

    results = {}
    try:
        # ---- 2A: Worker OSError at call #4 (inside chunk 0 while chunk 1 & 2 lookahead are in executor) ----
        eng.reader = SimpleNamespace(read_expert_into_slot=guarded_read_factory(fail_on_call=4))
        caught_2a = False
        try:
            eng._run_backbone_layer(0, x.clone(), positions, state)
        except OSError:
            caught_2a = True
        assert caught_2a, "Test 2A expected OSError"
        assert len(eng.free_pinned) == 24 and {id(s) for s in eng.free_pinned} == orig_pool_ids
        assert writes_after_release == 0 and writes_on_dma_active == 0
        results["test_2A_worker_oserror"] = {
            "caught": caught_2a,
            "pool_restored": len(eng.free_pinned),
            "unique_ids_match": {id(s) for s in eng.free_pinned} == orig_pool_ids,
            "writes_after_release": writes_after_release,
            "writes_on_dma_active": writes_on_dma_active,
            "max_pinned_in_use": int(eng.s4a_max_pinned_in_use),
        }

        # ---- 2B: CUDA / maybe_admit RuntimeError on 3rd admission in chunk 0 after H2D copy recorded ----
        eng.reader = SimpleNamespace(read_expert_into_slot=guarded_read_factory(fail_on_call=None))
        orig_admit = eng.vram_cache.maybe_admit
        admit_cnt = {"n": 0}
        def failing_admit(key, buf):
            admit_cnt["n"] += 1
            if admit_cnt["n"] == 3:
                raise RuntimeError("Injected maybe_admit failure after H2D pending copy")
            return orig_admit(key, buf)
        eng.vram_cache.maybe_admit = failing_admit  # type: ignore[method-assign]
        caught_2b = False
        try:
            eng._run_backbone_layer(0, x.clone(), positions, state)
        except RuntimeError:
            caught_2b = True
        eng.vram_cache.maybe_admit = orig_admit  # type: ignore[method-assign]
        assert caught_2b, "Test 2B expected RuntimeError"
        assert len(eng.free_pinned) == 24 and {id(s) for s in eng.free_pinned} == orig_pool_ids
        assert writes_after_release == 0 and writes_on_dma_active == 0
        pending_dma_count = sum(1 for st in eng._pin_state.values() if st[1])
        results["test_2B_admit_runtime_error"] = {
            "caught": caught_2b,
            "pool_restored": len(eng.free_pinned),
            "unique_ids_match": {id(s) for s in eng.free_pinned} == orig_pool_ids,
            "pending_dma_events_preserved": pending_dma_count,
            "writes_after_release": writes_after_release,
        }

        # ---- 2C: executor.submit RuntimeError mid-pump_lookahead (call #12 during chunk 1 prefetch) ----
        orig_sub = eng.executor.submit
        sub_cnt = {"n": 0}
        def failing_submit(*a, **kw):
            sub_cnt["n"] += 1
            if sub_cnt["n"] == 12:
                raise RuntimeError("Injected executor.submit failure at lookahead #12")
            return orig_sub(*a, **kw)
        eng.executor.submit = failing_submit  # type: ignore[method-assign]
        caught_2c = False
        try:
            eng._run_backbone_layer(0, x.clone(), positions, state)
        except RuntimeError:
            caught_2c = True
        eng.executor.submit = orig_sub  # type: ignore[method-assign]
        assert caught_2c, "Test 2C expected RuntimeError"
        assert len(eng.free_pinned) == 24 and {id(s) for s in eng.free_pinned} == orig_pool_ids
        assert writes_after_release == 0 and writes_on_dma_active == 0
        results["test_2C_submit_error"] = {
            "caught": caught_2c,
            "pool_restored": len(eng.free_pinned),
            "unique_ids_match": {id(s) for s in eng.free_pinned} == orig_pool_ids,
            "writes_after_release": writes_after_release,
        }

        # ---- 2D: Clean full recovery run immediately after all 3 faults ----
        eng.vram_cache.reset_stats()
        eng.vram_cache.lfu_map.clear()
        eng.vram_cache.freq.clear()
        eng.vram_cache.last_used.clear()
        out_ok = eng._run_backbone_layer(0, x.clone(), positions, state)
        torch.cuda.synchronize(eng.device)
        assert torch.isfinite(out_ok).all().item()
        assert len(eng.free_pinned) == 24 and {id(s) for s in eng.free_pinned} == orig_pool_ids
        assert writes_after_release == 0 and writes_on_dma_active == 0
        results["test_2D_post_fault_recovery"] = {
            "passed": True,
            "output_finite": True,
            "pool_restored": len(eng.free_pinned),
            "max_pinned_in_use": int(eng.s4a_max_pinned_in_use),
            "lookahead_submitted": int(eng.s4a_prefill_lookahead_submitted),
            "total_writes_after_release": writes_after_release,
            "total_writes_on_dma_active": writes_on_dma_active,
        }
    finally:
        torch.cuda.synchronize(eng.device)
        eng.executor.shutdown(wait=True)
        eng.vram_cache.release()
        torch.cuda.empty_cache()

    return {"target": target_kind, "passed": True, **results}


def run_single_uninstrumented_worker(engine_kind: str, out_json: Path, out_wav: Path) -> None:
    from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime
    from src.inference import Drama3State, RAS_WINDOW_FRAMES
    from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
    from experiments.optimization.experiment16.phase3.s4a_prefill_lookahead_engine import Exp16S4APrefillEngine

    gpu_pre = probe_gpu_clean()
    mem_pre = read_meminfo_mib()
    vm0 = read_vmstat_pressure()
    cpu_pre = round(float(psutil.cpu_percent(interval=0.5)), 2)

    apply_accepted_cpu_runtime()
    proc = psutil.Process()

    t_all0 = time.perf_counter()
    t_init0 = time.perf_counter()
    if engine_kind == "S0":
        engine = PromotedDrama3Engine(MODEL_DIR, io_workers=4, pinned_pool_size=24, cache_cap=160, audit_events=False)
    elif engine_kind == "S4_A":
        engine = Exp16S4APrefillEngine(
            MODEL_DIR,
            io_workers=4,
            pinned_pool_size=24,
            cache_cap=160,
            audit_events=False,
            audit_invariants=False,
            instrument_prefill_io=False,
        )
    else:
        raise ValueError(engine_kind)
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
        engine.check_vram_guard(f"gate1_f{fidx}")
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
    total_e2e_s = time.perf_counter() - t_gen0
    total_with_init_s = time.perf_counter() - t_all0

    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    vm1 = read_vmstat_pressure()
    mem_post = read_meminfo_mib()

    ref_frames = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_frames, dict):
        ref_frames = ref_frames["frames"]
    wav_sha = sha256_file(out_wav)
    cb_codes = frames_t[:, 1:]

    out = {
        "engine": engine_kind,
        "pre_run_host": {"meminfo_mib": mem_pre, "cpu_util_pct": cpu_pre, "gpu": gpu_pre},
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
            "cleanup_s": round(cleanup_s, 4),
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
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")


def summarize(runs: list[dict]) -> dict:
    s = {}
    for k in ("init_s", "prefill_bb_s", "prefill_tower_s", "prefill_total_s", "frame0_s", "ar_s", "dac_total_s", "total_generate_e2e_s"):
        vals = [r["timings_s"][k] for r in runs]
        s[k] = {
            "values": vals,
            "median": round(float(statistics.median(vals)), 4),
            "mean": round(float(statistics.mean(vals)), 4),
            "std": round(float(statistics.stdev(vals)), 4),
            "min": round(float(min(vals)), 4),
            "max": round(float(max(vals)), 4),
        }
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all_g1_g2", "gate2_only", "worker"], default="all_g1_g2")
    parser.add_argument("--target", choices=["isolated_s4a", "promoted"], default="isolated_s4a")
    parser.add_argument("--engine", choices=["S0", "S4_A"], default="S0")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-wav", type=str, default="")
    args = parser.parse_args()

    if args.mode == "worker":
        run_single_uninstrumented_worker(args.engine, Path(args.out_json), Path(args.out_wav))
        return

    if args.mode == "gate2_only":
        g2 = run_gate2_real_fault_injection(args.target)
        print(json.dumps(g2, indent=2), flush=True)
        return

    # Gate 2 first (subprocess so CUDA state stays isolated before Gate 1!)
    cp_g2 = subprocess.run(
        [sys.executable, __file__, "--mode", "gate2_only", "--target", "isolated_s4a"],
        capture_output=True,
        text=True,
    )
    if cp_g2.returncode != 0:
        raise RuntimeError(f"Gate 2 failed:\n{cp_g2.stdout}\n{cp_g2.stderr}")
    gate2_res = json.loads(cp_g2.stdout)
    assert gate2_res["passed"]
    print("[GATE 2] PASSED:", json.dumps({k: v for k, v in gate2_res.items() if k != "target"}), flush=True)

    # Gate 1: Clean 3-pair balanced interleaved benchmark:
    # Pair 1: S0 -> S4_A, Pair 2: S4_A -> S0, Pair 3: S0 -> S4_A
    schedule = [(1, ("S0", "S4_A")), (2, ("S4_A", "S0")), (3, ("S0", "S4_A"))]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = []
    s0_runs, s4a_runs = [], []
    paired_deltas = []

    for pair_idx, order in schedule:
        pair_map = {}
        for eng in order:
            jpath = RUNS_DIR / f"g1_p{pair_idx}_{eng}.json"
            wpath = RUNS_DIR / f"g1_p{pair_idx}_{eng}.wav"
            cp = subprocess.run(
                [sys.executable, __file__, "--mode", "worker", "--engine", eng, "--out-json", str(jpath), "--out-wav", str(wpath)],
                capture_output=True,
                text=True,
            )
            if cp.returncode != 0:
                raise RuntimeError(f"Gate 1 worker p{pair_idx} {eng} failed:\n{cp.stdout}\n{cp.stderr}")
            r = json.loads(jpath.read_text())
            r["pair_idx"] = pair_idx
            r["run_order"] = len(all_runs) + 1
            r["pair_position"] = 1 if eng == order[0] else 2
            assert r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"]
            all_runs.append(r)
            pair_map[eng] = r
            if eng == "S0":
                s0_runs.append(r)
            else:
                s4a_runs.append(r)
            pre = r["pre_run_host"]["meminfo_mib"]
            res = r["resources"]
            print(
                f"[GATE 1 p{pair_idx} #{r['run_order']} {eng}] "
                f"pre=(Avail={pre['MemAvailable']:.0f},Cached={pre['Cached']:.0f},Swap={pre['SwapUsed']:.0f}) "
                f"e2e={r['timings_s']['total_generate_e2e_s']:.4f}s "
                f"pf_bb={r['timings_s']['prefill_bb_s']:.4f}s pf_tot={r['timings_s']['prefill_total_s']:.4f}s "
                f"ar={r['timings_s']['ar_s']:.4f}s pswp=({res['pswpin_delta']},{res['pswpout_delta']})",
                flush=True,
            )
            time.sleep(2.0)

        paired_deltas.append({
            "pair_idx": pair_idx,
            "order": "->".join(order),
            "e2e_diff_s0_minus_s4a": round(pair_map["S0"]["timings_s"]["total_generate_e2e_s"] - pair_map["S4_A"]["timings_s"]["total_generate_e2e_s"], 4),
            "prefill_bb_diff_s0_minus_s4a": round(pair_map["S0"]["timings_s"]["prefill_bb_s"] - pair_map["S4_A"]["timings_s"]["prefill_bb_s"], 4),
            "ar_diff_s0_minus_s4a": round(pair_map["S0"]["timings_s"]["ar_s"] - pair_map["S4_A"]["timings_s"]["ar_s"], 4),
        })

    s0_sum = summarize(s0_runs)
    s4a_sum = summarize(s4a_runs)
    med_e2e_delta = round(s0_sum["total_generate_e2e_s"]["median"] - s4a_sum["total_generate_e2e_s"]["median"], 4)
    med_pf_delta = round(s0_sum["prefill_bb_s"]["median"] - s4a_sum["prefill_bb_s"]["median"], 4)
    med_vs_clean_ref = round(34.9263 - s4a_sum["total_generate_e2e_s"]["median"], 4)

    g1_pass = (
        all(r["parity"]["tokens_exact"] and r["parity"]["wav_sha256_exact"] for r in all_runs)
        and med_e2e_delta >= 0.5
        and all(d["e2e_diff_s0_minus_s4a"] >= 0.5 for d in paired_deltas)
        and all(r["resources"]["pswpout_delta"] == 0 for r in all_runs)
    )
    payload = {
        "gate2_fault_injection": gate2_res,
        "gate1_passed": g1_pass,
        "gate1_summary": {
            "S0": s0_sum,
            "S4_A": s4a_sum,
            "paired_deltas": paired_deltas,
            "median_e2e_improvement_vs_matched_s0_s": med_e2e_delta,
            "median_prefill_bb_improvement_s": med_pf_delta,
            "median_e2e_improvement_vs_clean_ref_34_9263s": med_vs_clean_ref,
        },
        "runs": all_runs,
    }
    (EXP16_DIR / "experiment16_gate1_gate2_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[GATE 1] PASSED=" + str(g1_pass), "med_e2e_delta=", med_e2e_delta, "vs_34.9263=", med_vs_clean_ref, "med_pf_bb_delta=", med_pf_delta, flush=True)


if __name__ == "__main__":
    main()
