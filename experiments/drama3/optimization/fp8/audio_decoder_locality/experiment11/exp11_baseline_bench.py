"""Experiment 11 — BF16 CPU AudioDecoder Architecture Audit & Reference Baseline Suite.

Runs completely isolated subprocess stages:
  1. `audit`: Inspects live CandidateCEngine AudioDecoder tensors (192 BF16 params),
     shapes, strides, contiguity, alignment (64B / 4KiB), virtual address scatter,
     safetensors storage order vs runtime execution order, and CPU cache hierarchy.
  2. `e2e-greedy`: Runs deterministic greedy CandidateCEngine + Exp9 DAC on "Hello world!"
     and saves exact per-frame inputs & golden intermediate/final AudioDecoder tensors.
  3. `micro`: Standalone CPU BF16 AudioDecoder microbenchmark replaying real trace
     inputs (warmup + 10x multi-frame trajectories + S=16 steady-state + per-op
     instrumentation + torch.profiler CPU/memory trace).
  4. `e2e`: Full CandidateCEngine + Exp9 DAC end-to-end runs ("Hello world!", seed=42)
     verifying 319/319 token parity and bit-exact WAV output against step4b_160_hello.
  5. `all`: Orchestrates all stages sequentially in fresh subprocesses and writes
     `experiment11_baseline.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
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
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))

from src.inference import (
    CODEBOOK_TOP_K,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    Drama3State,
    apply_partial_rope_interleaved,
    rms_norm_zero_centered,
    sample_top_k_top_p,
)
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import DirectSafetensorsReader
from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine
from experiments.optimization.data_movement.vram_expert_cache_engine import read_meminfo

MODEL_DIR = REPO_ROOT / "models" / "drama-3"
DATA_DIR = REPO_ROOT / "experiments" / "optimization" / "data_movement"
EXP10_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_int8"
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
HELLO_TEXT = "Hello world!"


def read_proc_status_ctxt() -> dict[str, int]:
    vol, nonvol = 0, 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split(":")[1].strip())
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split(":")[1].strip())
    return {"voluntary": vol, "nonvoluntary": nonvol}


def read_diskstats(dev: str = "nvme0n1") -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == dev:
            return {
                "reads_completed": int(parts[3]),
                "sectors_read": int(parts[5]),
                "io_time_ms": int(parts[12]),
            }
    return {"reads_completed": 0, "sectors_read": 0, "io_time_ms": 0}


def diff_diskstats(a: dict[str, int], b: dict[str, int]) -> dict[str, float]:
    reads = max(0, b["reads_completed"] - a["reads_completed"])
    sectors = max(0, b["sectors_read"] - a["sectors_read"])
    return {
        "reads_completed": reads,
        "read_mib": sectors * 512.0 / (1024.0 ** 2),
        "nvme_busy_ms": max(0, b["io_time_ms"] - a["io_time_ms"]),
    }


def read_vmstat() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgscan_kswapd", "pgscan_direct"}
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in wanted:
            out[parts[0]] = int(parts[1])
    return out


def diff_vmstat(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in a}


def stats_summary(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_hw_runtime_info() -> dict:
    caches = []
    for p in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        caches.append(
            {
                "index": p.name,
                "level": int((p / "level").read_text().strip()),
                "type": (p / "type").read_text().strip(),
                "size": (p / "size").read_text().strip(),
                "ways": int((p / "ways_of_associativity").read_text().strip()),
                "line_size": int((p / "coherency_line_size").read_text().strip()),
                "shared_cpu_list": (p / "shared_cpu_list").read_text().strip(),
            }
        )
    cpu_model = ""
    flags = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name") and not cpu_model:
            cpu_model = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip()
    relevant_flags = [
        f
        for f in flags.split()
        if f in {
            "avx", "avx2", "fma", "f16c", "avx512f", "avx512dq", "avx512bw",
            "avx512vl", "avx512_vnni", "avx512_bf16", "avx512_vbmi", "avx512_vbmi2",
        }
    ]
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "caches": caches,
        "simd_flags": relevant_flags,
        "has_avx512_bf16": "avx512_bf16" in relevant_flags,
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": torch.backends.mkldnn.is_available(),
        "page_size_bytes": os.sysconf("SC_PAGE_SIZE"),
    }


# ---------------------------------------------------------------------------
# Stage 1: Live Architecture & Locality Audit
# ---------------------------------------------------------------------------
def run_audit() -> dict:
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    prompt_rows = engine.build_prompt_rows(HELLO_TEXT).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.0, 1, 1.0
    )
    torch.cuda.synchronize(engine.device)

    # All 192 AudioDecoder tensors should now be materialized in engine.ram_dense
    runtime_keys = list(engine.ram_dense.keys())
    all_ad_keys = sorted(k for k in engine.reader.tensor_locs if k.startswith("audio_decoder"))

    tensor_records = []
    aligned_64 = 0
    aligned_4096 = 0
    contiguous_cnt = 0
    total_bytes = 0
    linear_bytes = 0
    emb_bytes = 0
    norm_bytes = 0

    ptrs = []
    for order_idx, name in enumerate(runtime_keys):
        t = engine.ram_dense[name]
        ptr = int(t.data_ptr())
        nb = int(t.numel() * t.element_size())
        fd, file_off, file_nb, dt, _ = engine.reader.tensor_locs[name]
        shard = None
        for s_name, s_fd in engine.reader.fds.items():
            if s_fd == fd:
                shard = s_name
                break
        is_64 = (ptr % 64) == 0
        is_4096 = (ptr % 4096) == 0
        if is_64:
            aligned_64 += 1
        if is_4096:
            aligned_4096 += 1
        if t.is_contiguous():
            contiguous_cnt += 1
        total_bytes += nb
        if name.endswith("weight") and (
            ".eh_proj." in name
            or ".wqkv." in name
            or ".wo." in name
            or ".feed_forward." in name
            or "audio_decoder_mtp.heads." in name
        ):
            linear_bytes += nb
        elif "embedding" in name:
            emb_bytes += nb
        else:
            norm_bytes += nb
        ptrs.append(ptr)
        tensor_records.append(
            {
                "runtime_order": order_idx,
                "name": name,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "bytes": nb,
                "strides": list(t.stride()),
                "is_contiguous": bool(t.is_contiguous()),
                "data_ptr_hex": hex(ptr),
                "align_mod_64": ptr % 64,
                "align_mod_4096": ptr % 4096,
                "shard": shard,
                "file_offset": int(file_off),
            }
        )

    # Check virtual address scatter between consecutive runtime-loaded linears
    linear_recs = [
        r for r in tensor_records
        if any(p in r["name"] for p in (".eh_proj.", ".wqkv.", ".wo.", ".feed_forward.", ".heads."))
    ]
    vaddr_gaps = []
    for a, b in zip(linear_recs[:-1], linear_recs[1:]):
        va = int(a["data_ptr_hex"], 16)
        vb = int(b["data_ptr_hex"], 16)
        vaddr_gaps.append(vb - (va + a["bytes"]))

    # Also check intermediate tensor contiguity inside one _run_tower_layer step
    h_test = torch.randn(1, 2048, dtype=torch.bfloat16)
    pos_t = torch.tensor([n_prompt], dtype=torch.int64)
    w_qkv = engine.ram_dense["audio_decoder_mtp_shared.layers.0.transformer_layer.attention.wqkv.weight"]
    q, gate, k, v = F.linear(h_test, w_qkv).split([4096, 4096, 512, 512], dim=-1)
    q_v = q.view(1, 16, 256)
    k_v = k.view(1, 2, 256)
    v_v = v.view(1, 2, 256)
    q_b, k_b, v_b = q_v.transpose(0, 1).unsqueeze(0), k_v.transpose(0, 1).unsqueeze(0), v_v.transpose(0, 1).unsqueeze(0)
    pk = torch.randn(1, 2, 16, 256, dtype=torch.bfloat16)
    pv = torch.randn(1, 2, 16, 256, dtype=torch.bfloat16)
    k_cat = torch.cat([pk, k_b], dim=2)
    k_rep = k_cat.repeat_interleave(8, dim=1)
    intermediate_shapes = {
        "wqkv_q_contig": bool(q.is_contiguous()),
        "wqkv_q_b_contig_before_sdpa": bool(q_b.is_contiguous()),
        "wqkv_q_b_stride": list(q_b.stride()),
        "k_cat_contig": bool(k_cat.is_contiguous()),
        "k_rep_contig": bool(k_rep.is_contiguous()),
        "k_rep_stride": list(k_rep.stride()),
        "k_rep_bytes": int(k_rep.numel() * k_rep.element_size()),
    }

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu, cur_frame, h_all
    engine.close()

    return {
        "hardware_runtime": collect_hw_runtime_info(),
        "total_ad_keys_in_index": len(all_ad_keys),
        "materialized_ram_dense_count": len(runtime_keys),
        "all_materialized_present": sorted(runtime_keys) == all_ad_keys,
        "total_bytes": total_bytes,
        "total_mib": total_bytes / (1024 ** 2),
        "linear_mib": linear_bytes / (1024 ** 2),
        "embedding_mib": emb_bytes / (1024 ** 2),
        "norm_mib": norm_bytes / (1024 ** 2),
        "aligned_64_count": aligned_64,
        "aligned_4096_count": aligned_4096,
        "contiguous_count": contiguous_cnt,
        "linear_count": len(linear_recs),
        "non_zero_vaddr_gaps_between_consecutive_linears": sum(1 for g in vaddr_gaps if g != 0),
        "shard_distribution": {
            s: sum(1 for r in tensor_records if r["shard"] == s)
            for s in sorted({r["shard"] for r in tensor_records})
        },
        "intermediate_contiguity_probe": intermediate_shapes,
        "tensors": tensor_records,
    }


# ---------------------------------------------------------------------------
# Stage 2: Deterministic Greedy E2E & Input/Golden Capture
# ---------------------------------------------------------------------------
def run_e2e_greedy() -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    prompt_rows = engine.build_prompt_rows(HELLO_TEXT).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)

    t0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    prefill_args = {
        "hidden_states": h_all[:-1].cpu().clone(),
        "positions": pos_all[:-1].cpu().clone(),
        "input_frames": prompt_rows[:-1].cpu().clone(),
        "next_frames": prompt_rows[1:].cpu().clone(),
    }
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)

    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    # Capture first frame decode inputs
    captured_steps = [
        {
            "is_prefill_step": True,
            "hidden_state": h_all[-1:].cpu().clone(),
            "pos_int": int(n_prompt - 1),
            "input_frame": prompt_rows[-1:].cpu().clone(),
            "ras_window": ras_window.cpu().clone(),
        }
    ]
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.0, 1, 1.0
    )
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t0
    del h_all

    generated = []
    frame_times_s = []
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    pos = n_prompt

    for fidx in range(60):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        t_f0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        captured_steps.append(
            {
                "is_prefill_step": False,
                "hidden_state": h_t.cpu().clone(),
                "pos_int": pos,
                "input_frame": cur_frame.cpu().clone(),
                "ras_window": ras_window.cpu().clone(),
            }
        )
        cur_frame = engine.decode_frame_profiled(
            h_t, p_t, cur_frame, ras_window, state, 0.0, 1, 1.0, pos_int=pos
        )
        torch.cuda.synchronize(engine.device)
        frame_times_s.append(time.perf_counter() - t_f0)
        pos += 1

    # Also capture lm_head greedy outputs for each decode step in captured_steps
    # using engine's own lm_head_cand & _is_semantic (so microbench exercises pure CPU AudioDecoder
    # with exact main_tok / cb0 inputs!).
    # Wait: let's re-compute main_tok & cb0 purely cleanly during greedy capture:
    # We already know generated[1:] (Wait: captured_steps[0] produced generated[0]!).
    # Wait: step 0 of decode loop used captured_steps[1] -> produced generated[1].
    # Better yet: save exact pre-AudioDecoder cpu inputs (`hidden_state_cpu`, `cb0_d`, `main_d`, `label_is_sem`, `input_frame_cpu`, `pos_int`) alongside `frames_t`!
    frames_t = torch.stack(generated, dim=0)
    # Build exact CPU inputs for each step i in range(len(captured_steps)-1)
    # Actually at step k, cur_frame returned by decode_frame_profiled IS the exact [1, 11] frame!
    # Wait: the last call produced EOS so cur_frame[0,0]==eos_token_id.
    eos_frame_cpu = cur_frame.cpu()
    all_out_frames = [g.unsqueeze(0) for g in generated] + [eos_frame_cpu]
    trace_steps = [
        {
            "hidden_state": st_in["hidden_state"],
            "pos_int": st_in["pos_int"],
            "input_frame": st_in["input_frame"],
            "expected_out_frame": all_out_frames[k],
        }
        for k, st_in in enumerate(captured_steps)
    ]

    nf = max(1, len(generated))
    audio_dec_ms = (engine.audio_decoder_s / nf) * 1000.0

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    codec, _, _, dac_timings = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    t_v0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    voc_s = time.perf_counter() - t_v0
    wav_path = EXP11_DIR / "exp11_greedy_ref.wav"
    sf.write(str(wav_path), audio, int(codec.sample_rate))
    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    trace_path = EXP11_DIR / "exp11_greedy_trace.pt"
    torch.save(
        {
            "n_prompt": n_prompt,
            "prefill_args": prefill_args,
            "trace_steps": trace_steps,
            "frames": frames_t,
        },
        trace_path,
    )

    ref_cmp = {}
    exp10_ref = EXP10_DIR / "e2e_greedy_bf16_ref.frames.pt"
    if exp10_ref.exists():
        rf = torch.load(exp10_ref, map_location="cpu", weights_only=True)
        if isinstance(rf, dict):
            rf = rf["frames"]
        nc = min(rf.shape[0], frames_t.shape[0])
        ref_cmp = {
            "vs_exp10_greedy_frames_match": int((rf[:nc] == frames_t[:nc]).sum().item()),
            "vs_exp10_greedy_total_entries": int(nc * frames_t.shape[1]),
        }

    return {
        "frames": int(frames_t.shape[0]),
        "prefill_s": prefill_s,
        "decode_frame_ms": stats_summary([x * 1000.0 for x in frame_times_s]),
        "audio_decoder_ms_per_frame": audio_dec_ms,
        "dac_load_s": dac_timings["total_codec_load_s"],
        "dac_vocode_s": voc_s,
        "wav_sha256": sha256_file(wav_path),
        "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
        "waveform_peak_abs": float(np.max(np.abs(audio))),
        "parity": ref_cmp,
    }


# ---------------------------------------------------------------------------
# Standalone CPU AudioDecoder Reference Executor (Exact CandidateC Semantics)
# ---------------------------------------------------------------------------
class StandaloneAudioDecoderRef:
    """Exact CPU BF16 AudioDecoder mirroring CandidateCEngine without GPU/MoE."""

    def __init__(self, model_dir: Path) -> None:
        cfg = json.loads((model_dir / "config.json").read_text())
        self.tc = cfg["text_config"]
        self.ad = cfg["audio_decoder_config"]
        self.num_codebooks = int(self.ad["num_codebooks"])
        self.codebook_size = int(self.ad["vocab_size"])
        self.semantic_start_id = int(cfg["semantic_start_token_id"])
        self.semantic_end_id = int(cfg["semantic_end_token_id"])
        self.backbone_cb_count = int(self.ad["vq_backbone_codebooks"])
        self.eps = float(self.ad["norm_eps"])
        self.n_head = int(self.ad["n_head"])
        self.n_kv = int(self.ad["n_local_heads"])
        self.head_dim = int(self.ad["head_dim"])
        self.n_shared = int(self.ad["shared_enrichment_layers"])

        t_rot_dim = int(self.ad["head_dim"] * self.ad["rotary_percent"])
        t_theta = float(self.ad["rope_base"])
        self.tower_inv_freq = 1.0 / (t_theta ** (torch.arange(0, t_rot_dim, 2, dtype=torch.float32) / t_rot_dim))
        self.cb_offsets_cpu = torch.arange(self.num_codebooks, dtype=torch.int64, device="cpu") * self.codebook_size

        reader = DirectSafetensorsReader(model_dir)
        self.ram_dense: dict[str, torch.Tensor] = {}
        # Load in exact runtime order matching CandidateCEngine
        self.codebook_embeddings_cpu = reader.read_tensor_cpu("audio_decoder.codebook_embeddings.weight")
        self.ram_dense["audio_decoder.codebook_embeddings.weight"] = self.codebook_embeddings_cpu
        ad_keys = sorted(k for k in reader.tensor_locs if k.startswith("audio_decoder") and k != "audio_decoder.codebook_embeddings.weight")
        for k in ad_keys:
            self.ram_dense[k] = reader.read_tensor_cpu(k)
        reader.close()

    def _get_dense_cpu(self, name: str) -> torch.Tensor:
        return self.ram_dense[name]

    def _is_semantic(self, token_ids: torch.Tensor) -> torch.Tensor:
        return (token_ids >= self.semantic_start_id) & (token_ids <= self.semantic_end_id)

    def _tower_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = positions.unsqueeze(-1).float() * self.tower_inv_freq.unsqueeze(0)
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    def _shared_input(self, frames: torch.Tensor) -> torch.Tensor:
        start = 1 + self.backbone_cb_count
        f_cpu = frames
        cb_rows = f_cpu[:, 1 + start : 1 + self.num_codebooks].clamp(0, self.codebook_size - 1) + self.cb_offsets_cpu[start : self.num_codebooks]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_cpu, mode="sum")
        return torch.where(self._is_semantic(f_cpu[:, 0]).unsqueeze(-1), cb_emb, 0.0)

    def _run_tower_layer(
        self,
        layer_idx: int,
        prefix: str,
        emb_key: str,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        tower_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        eps = self.eps
        seq_len = hidden_states.shape[0]
        tok_emb_w = self._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)
        mixed = F.linear(
            torch.cat(
                [
                    rms_norm_zero_centered(emb, self._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, self._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
                ],
                dim=-1,
            ),
            self._get_dense_cpu(f"{prefix}.eh_proj.weight"),
        )
        normed_in = rms_norm_zero_centered(mixed, self._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        n_head, n_kv, hd = self.n_head, self.n_kv, self.head_dim
        q_w_dim, kv_w_dim = n_head * hd, n_kv * hd
        q, gate, k, v = F.linear(normed_in, self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in tower_kv:
            pk, pv = tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        tower_kv[layer_idx] = (k_b, v_b)

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = F.linear(attended * torch.sigmoid(gate), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, self._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        w1 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        return rms_norm_zero_centered(res2, self._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

    def prefill_tower(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, input_frames: torch.Tensor, next_frames: torch.Tensor, tower_kv: dict
    ) -> None:
        h = hidden_states
        pos = positions
        nf = next_frames
        sh_in = self._shared_input(input_frames)
        label_is_sem = self._is_semantic(nf[:, 0])
        for i in range(self.n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, nf[:, 1], label_is_sem, sh_in if i == 0 else None, pos, tower_kv,
            )
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                self.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, nf[:, 1 + r], label_is_sem, None, pos, tower_kv,
            )

    def decode_cpu_tower(
        self,
        hidden_state: torch.Tensor,
        pos_int: int,
        input_frame: torch.Tensor,
        main_tok: torch.Tensor,
        tower_kv: dict,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        record_golden: bool = False,
    ):
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu")
        cb0_d = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)
        label_is_sem = self._is_semantic(main_tok)
        sh_in = self._shared_input(input_frame)
        h = hidden_state
        shared_hs = []
        for i in range(self.n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, cb0_d, label_is_sem, sh_in if i == 0 else None, pos, tower_kv,
            )
            if record_golden:
                shared_hs.append(h.clone())
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        mtp_hs = []
        mtp_logits = []
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                self.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, codes[-1], label_is_sem, None, pos, tower_kv,
            )
            cb_logits = F.linear(h, self._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
            if record_golden:
                mtp_hs.append(h.clone())
                mtp_logits.append(cb_logits.clone())
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        out_f = torch.stack([main_tok, *codes], dim=-1)
        if record_golden:
            return out_f, {"shared_hs": shared_hs, "mtp_hs": mtp_hs, "mtp_logits": mtp_logits}
        return out_f


# ---------------------------------------------------------------------------
# Stage 3: Standalone CPU Microbenchmark + Instrumented Breakdown + Profiler
# ---------------------------------------------------------------------------
def run_microbenchmark() -> dict:
    trace_path = EXP11_DIR / "exp11_greedy_trace.pt"
    if not trace_path.exists():
        raise FileNotFoundError(f"Missing trace file {trace_path}; run e2e-greedy first.")
    trace = torch.load(trace_path, map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]  # step 0 = prefill decode frame, steps 1..26 = AR decode frames

    dec = StandaloneAudioDecoderRef(MODEL_DIR)

    # 1. Verify bit-exact equivalence against E2E greedy output frames
    kv0: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv0,
    )
    exact_matches = 0
    total_entries = 0
    golden_records = []
    for k, st in enumerate(steps):
        main_tok = st["expected_out_frame"][:, 0]
        rec_g = k in (0, 1, 2)
        res = dec.decode_cpu_tower(
            st["hidden_state"], st["pos_int"], st["input_frame"], main_tok, kv0,
            temperature=0.0, top_k=1, top_p=1.0, record_golden=rec_g,
        )
        if rec_g:
            out_f, g_data = res
            golden_records.append({"step": k, "out_frame": out_f, **g_data})
        else:
            out_f = res
        m = int((out_f == st["expected_out_frame"]).sum().item())
        exact_matches += m
        total_entries += int(out_f.numel())
    torch.save({"golden_steps": golden_records, "full_frames": trace["frames"]}, EXP11_DIR / "exp11_standalone_golden.pt")

    # 2. Trajectory benchmark (3 warmup full passes + 10 measured full passes over steps[1:])
    def copy_kv(src: dict) -> dict:
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    kv_post_prefill: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv_post_prefill,
    )
    # Run step 0 (post-prefill frame) into kv_post_prefill to match start of decode loop
    dec.decode_cpu_tower(
        steps[0]["hidden_state"], steps[0]["pos_int"], steps[0]["input_frame"],
        steps[0]["expected_out_frame"][:, 0], kv_post_prefill,
    )
    ar_steps = steps[1:]

    for _ in range(2):
        kv_w = copy_kv(kv_post_prefill)
        for st in ar_steps:
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    traj_frame_ms = []
    traj_thread_ms = []
    traj_run_means = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    for _ in range(10):
        kv_r = copy_kv(kv_post_prefill)
        run_times = []
        t_cpu0 = time.thread_time_ns()
        for st in ar_steps:
            mt = st["expected_out_frame"][:, 0]
            t0 = time.perf_counter()
            _ = dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv_r)
            dt = (time.perf_counter() - t0) * 1000.0
            traj_frame_ms.append(dt)
            run_times.append(dt)
        t_cpu1 = time.thread_time_ns()
        traj_thread_ms.append(((t_cpu1 - t_cpu0) / 1e6) / len(ar_steps))
        traj_run_means.append(float(np.mean(run_times)))
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt1 = read_proc_status_ctxt()

    # 3. Constant-KV (S=16 after 16 steps) microbenchmark: 5 warmup + 40 timed frames
    st_const = ar_steps[0]
    kv_s16 = copy_kv(kv_post_prefill)
    # Warmup / run to S=16..20 baseline KV length, freeze KV copy per call
    kv_frozen = {
        layer_id: (torch.randn(1, 2, 16, 256, dtype=torch.bfloat16), torch.randn(1, 2, 16, 256, dtype=torch.bfloat16))
        for layer_id in range(13)
    }
    mt_c = st_const["expected_out_frame"][:, 0]
    for _ in range(5):
        dec.decode_cpu_tower(st_const["hidden_state"], st_const["pos_int"], st_const["input_frame"], mt_c, copy_kv(kv_frozen))
    const_ms = []
    const_cpu_ms = []
    for _ in range(40):
        kv_tmp = copy_kv(kv_frozen)
        tc0 = time.thread_time_ns()
        t0 = time.perf_counter()
        _ = dec.decode_cpu_tower(st_const["hidden_state"], st_const["pos_int"], st_const["input_frame"], mt_c, kv_tmp)
        const_ms.append((time.perf_counter() - t0) * 1000.0)
        const_cpu_ms.append((time.thread_time_ns() - tc0) / 1e6)

    # 4. Instrumented Per-Operator & Per-Layer Breakdown (across 3 full 26-step passes = 78 frames)
    op_totals = {
        "shared_input": 0.0,
        "lm_head_prep_cast": 0.0,
        "embedding": 0.0,
        "eh_prep_norm_cat": 0.0,
        "eh_proj_linear": 0.0,
        "attn_norm": 0.0,
        "wqkv_linear": 0.0,
        "qk_norm": 0.0,
        "rope": 0.0,
        "kv_cache_cat": 0.0,
        "sdpa_repeat_attn": 0.0,
        "wo_gate_linear": 0.0,
        "ffn_norm": 0.0,
        "ffn_w1_linear": 0.0,
        "ffn_w3_linear": 0.0,
        "ffn_silu_mul": 0.0,
        "ffn_w2_linear": 0.0,
        "final_norm": 0.0,
        "mtp_head_linear": 0.0,
        "sampling": 0.0,
        "stack_output": 0.0,
    }
    layer_totals = [0.0 for _ in range(13)]
    head_totals = [0.0 for _ in range(9)]

    def run_instrumented_layer(
        layer_idx: int, prefix: str, emb_key: str, hidden_states: torch.Tensor, code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor, shared_input: torch.Tensor | None, positions: torch.Tensor, tower_kv: dict,
    ) -> torch.Tensor:
        eps = dec.eps
        seq_len = hidden_states.shape[0]
        tl0 = time.perf_counter()

        ta = time.perf_counter()
        tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(label_is_semantic.unsqueeze(-1), F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w), 0.0)
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)
        tb = time.perf_counter()
        op_totals["embedding"] += tb - ta

        en_w = dec._get_dense_cpu(f"{prefix}.enorm.weight")
        hn_w = dec._get_dense_cpu(f"{prefix}.hnorm.weight")
        cat_in = torch.cat([rms_norm_zero_centered(emb, en_w, eps), rms_norm_zero_centered(hidden_states, hn_w, eps)], dim=-1)
        tc = time.perf_counter()
        op_totals["eh_prep_norm_cat"] += tc - tb

        eh_w = dec._get_dense_cpu(f"{prefix}.eh_proj.weight")
        mixed = F.linear(cat_in, eh_w)
        td = time.perf_counter()
        op_totals["eh_proj_linear"] += td - tc

        an_w = dec._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight")
        normed_in = rms_norm_zero_centered(mixed, an_w, eps)
        te = time.perf_counter()
        op_totals["attn_norm"] += te - td

        n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
        q_w_dim, kv_w_dim = n_head * hd, n_kv * hd
        wqkv_w = dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")
        q, gate, k, v = F.linear(normed_in, wqkv_w).split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)
        tf = time.perf_counter()
        op_totals["wqkv_linear"] += tf - te

        qn_w = dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight")
        kn_w = dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight")
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), qn_w, eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), kn_w, eps)
        v = v.view(seq_len, n_kv, hd)
        tg = time.perf_counter()
        op_totals["qk_norm"] += tg - tf

        cos, sin = dec._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)
        th = time.perf_counter()
        op_totals["rope"] += th - tg

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in tower_kv:
            pk, pv = tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        tower_kv[layer_idx] = (k_b, v_b)
        ti = time.perf_counter()
        op_totals["kv_cache_cat"] += ti - th

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        tj = time.perf_counter()
        op_totals["sdpa_repeat_attn"] += tj - ti

        wo_w = dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight")
        attn_out = F.linear(attended * torch.sigmoid(gate), wo_w)
        res1 = mixed + attn_out
        tk = time.perf_counter()
        op_totals["wo_gate_linear"] += tk - tj

        fn_w = dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight")
        ffn_in = rms_norm_zero_centered(res1, fn_w, eps)
        tl = time.perf_counter()
        op_totals["ffn_norm"] += tl - tk

        w1 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = dec._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        f1 = F.linear(ffn_in, w1)
        tm = time.perf_counter()
        op_totals["ffn_w1_linear"] += tm - tl
        f3 = F.linear(ffn_in, w3)
        tn = time.perf_counter()
        op_totals["ffn_w3_linear"] += tn - tm
        f_act = F.silu(f1) * f3
        to = time.perf_counter()
        op_totals["ffn_silu_mul"] += to - tn
        res2 = res1 + F.linear(f_act, w2)
        tp = time.perf_counter()
        op_totals["ffn_w2_linear"] += tp - to

        out = rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)
        tq = time.perf_counter()
        op_totals["final_norm"] += tq - tp
        layer_totals[layer_idx] += tq - tl0
        return out

    n_inst_passes = 3
    inst_frames = n_inst_passes * len(ar_steps)
    for _ in range(n_inst_passes):
        kv_inst = copy_kv(kv_post_prefill)
        for st in ar_steps:
            main_tok = st["expected_out_frame"][:, 0]
            t0 = time.perf_counter()
            pos = torch.tensor([st["pos_int"]], dtype=torch.int64, device="cpu")
            cb0_d = (main_tok - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
            label_is_sem = dec._is_semantic(main_tok)
            t1 = time.perf_counter()
            op_totals["lm_head_prep_cast"] += t1 - t0
            sh_in = dec._shared_input(st["input_frame"])
            t2 = time.perf_counter()
            op_totals["shared_input"] += t2 - t1
            h = st["hidden_state"]
            for i in range(dec.n_shared):
                h = run_instrumented_layer(
                    i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                    h, cb0_d, label_is_sem, sh_in if i == 0 else None, pos, kv_inst,
                )
            codes = [cb0_d]
            for r in range(dec.num_codebooks - 1):
                h = run_instrumented_layer(
                    dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                    h, codes[-1], label_is_sem, None, pos, kv_inst,
                )
                th0 = time.perf_counter()
                cb_logits = F.linear(h, dec._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                th1 = time.perf_counter()
                op_totals["mtp_head_linear"] += th1 - th0
                head_totals[r] += th1 - th0
                codes.append(sample_top_k_top_p(cb_logits, 0.0, 1, 1.0, keep_crossing=False))
                th2 = time.perf_counter()
                op_totals["sampling"] += th2 - th1
            ts0 = time.perf_counter()
            _ = torch.stack([main_tok, *codes], dim=-1)
            op_totals["stack_output"] += time.perf_counter() - ts0

    op_ms_per_frame = {k: (v / inst_frames) * 1000.0 for k, v in op_totals.items()}
    layer_ms_per_frame = [v / inst_frames * 1000.0 for v in layer_totals]
    head_ms_per_frame = [v / inst_frames * 1000.0 for v in head_totals]

    # 5. PyTorch CPU Profiler + CPU allocation measurement on 3 steady-state calls
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=True,
    ) as prof:
        for _ in range(3):
            kv_tmp = copy_kv(kv_frozen)
            dec.decode_cpu_tower(st_const["hidden_state"], st_const["pos_int"], st_const["input_frame"], mt_c, kv_tmp)

    key_avgs = prof.key_averages()
    total_self_cpu_us = sum(e.self_cpu_time_total for e in key_avgs)
    total_self_alloc_bytes = sum(max(0, e.self_cpu_memory_usage) for e in key_avgs)
    top_aten_ops = []
    for e in sorted(key_avgs, key=lambda x: x.self_cpu_time_total, reverse=True)[:18]:
        top_aten_ops.append(
            {
                "name": e.key,
                "count": int(e.count),
                "count_per_frame": round(e.count / 3.0, 1),
                "self_cpu_ms_per_frame": (e.self_cpu_time_total / 3000.0),
                "self_cpu_pct": (e.self_cpu_time_total * 100.0 / max(1, total_self_cpu_us)),
                "self_cpu_mem_kib_per_frame": (e.self_cpu_memory_usage / (3.0 * 1024.0)),
            }
        )

    linear_mib = 1964.0
    traj_med_s = float(np.median(traj_frame_ms)) / 1000.0
    traj_mean_s = float(np.mean(traj_frame_ms)) / 1000.0
    const_med_s = float(np.median(const_ms)) / 1000.0

    # Aggregate linear vs non-linear breakdown
    linear_op_keys = [
        "eh_proj_linear", "wqkv_linear", "wo_gate_linear",
        "ffn_w1_linear", "ffn_w3_linear", "ffn_w2_linear", "mtp_head_linear",
    ]
    linear_total_ms = sum(op_ms_per_frame[k] for k in linear_op_keys)
    inst_total_ms = sum(op_ms_per_frame.values())

    return {
        "hardware_runtime": collect_hw_runtime_info(),
        "parity_exact_entries": exact_matches,
        "parity_total_entries": total_entries,
        "ar_steps_per_trajectory": len(ar_steps),
        "trajectory_benchmark": {
            "runs": 10,
            "frames_per_run": len(ar_steps),
            "per_frame_ms": stats_summary(traj_frame_ms),
            "per_run_mean_ms": stats_summary(traj_run_means),
            "thread_cpu_ms_per_frame": float(np.mean(traj_thread_ms)),
            "effective_linear_bw_gbps_mean": (linear_mib * 1048576.0 / 1e9) / traj_mean_s,
            "effective_linear_bw_gbps_median": (linear_mib * 1048576.0 / 1e9) / traj_med_s,
            "voluntary_ctxt_switches": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
            "nonvoluntary_ctxt_switches": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "minor_page_faults": int(ru1.ru_minflt - ru0.ru_minflt),
            "major_page_faults": int(ru1.ru_majflt - ru0.ru_majflt),
        },
        "constant_kv_s16_benchmark": {
            "runs": 40,
            "per_frame_ms": stats_summary(const_ms),
            "thread_cpu_ms_per_frame": float(np.mean(const_cpu_ms)),
            "effective_linear_bw_gbps_median": (linear_mib * 1048576.0 / 1e9) / const_med_s,
        },
        "operator_breakdown": {
            "instrumented_frames": inst_frames,
            "op_ms_per_frame": op_ms_per_frame,
            "op_pct": {k: (v * 100.0 / inst_total_ms) for k, v in op_ms_per_frame.items()},
            "linear_total_ms": linear_total_ms,
            "non_linear_total_ms": inst_total_ms - linear_total_ms,
            "linear_pct": linear_total_ms * 100.0 / inst_total_ms,
            "non_linear_pct": (inst_total_ms - linear_total_ms) * 100.0 / inst_total_ms,
            "inst_total_ms": inst_total_ms,
            "shared_layers_ms": layer_ms_per_frame[:4],
            "mtp_layers_ms": layer_ms_per_frame[4:],
            "mtp_heads_ms": head_ms_per_frame,
        },
        "profiler_cpu_summary": {
            "total_self_cpu_ms_per_frame": total_self_cpu_us / 3000.0,
            "total_self_cpu_alloc_mib_per_frame": total_self_alloc_bytes / (3.0 * 1024.0 ** 2),
            "top_aten_ops": top_aten_ops,
        },
    }


# ---------------------------------------------------------------------------
# Stage 4: E2E CandidateCEngine + Exp9 DAC Run (Fresh Subprocess)
# ---------------------------------------------------------------------------
def run_e2e_single(run_idx: int) -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    t_init0 = time.perf_counter()
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    init_s = time.perf_counter() - t_init0
    init_alloc_mib = torch.cuda.memory_allocated(engine.device) / (1024 ** 2)
    init_res_mib = engine.check_vram_guard(f"exp11_r{run_idx}_init")

    prompt_rows = engine.build_prompt_rows(HELLO_TEXT).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    ds_pre0 = read_diskstats()
    vm_pre0 = read_vmstat()
    t_pre0 = time.perf_counter()
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t_pre0
    ds_pre = diff_diskstats(ds_pre0, read_diskstats())
    vm_pre = diff_vmstat(vm_pre0, read_vmstat())
    del h_all

    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    ds_dec0 = read_diskstats()
    vm_dec0 = read_vmstat()
    mem_dec0 = read_meminfo()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    main_cpu0 = time.thread_time_ns()
    t_dec0 = time.perf_counter()

    generated = []
    frame_times_s = []
    pos = n_prompt

    for fidx in range(60):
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
        frame_times_s.append(time.perf_counter() - t_f0)
        engine.check_vram_guard(f"exp11_r{run_idx}_f{fidx}")
        monitor.check_safety(f"f{fidx}")
        pos += 1

    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    main_cpu_ms = (time.thread_time_ns() - main_cpu0) / 1e6
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt1 = read_proc_status_ctxt()
    ds_dec = diff_diskstats(ds_dec0, read_diskstats())
    vm_dec = diff_vmstat(vm_dec0, read_vmstat())
    mem_dec1 = read_meminfo()

    nf = max(1, len(generated))
    peak_ar_alloc_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    peak_ar_res_mib = torch.cuda.max_memory_reserved(engine.device) / (1024 ** 2)
    frame_ms_list = [x * 1000.0 for x in frame_times_s]
    steady_ms_list = frame_ms_list[1:] if len(frame_ms_list) > 1 else frame_ms_list
    audio_dec_ms = (engine.audio_decoder_s / nf) * 1000.0
    mean_frame_ms = float(np.mean(frame_ms_list))
    end_rss_mib = proc.memory_info().rss / (1024 ** 2)

    decode_metrics = {
        "frames": nf,
        "decode_wall_s": decode_s,
        "frame_ms": stats_summary(frame_ms_list),
        "steady_frame_ms": stats_summary(steady_ms_list),
        "frame_times_ms": frame_ms_list,
        "audio_decoder_ms_per_frame": audio_dec_ms,
        "audio_decoder_share_pct": (audio_dec_ms * 100.0 / max(1e-6, mean_frame_ms)),
        "backbone_and_other_ms_per_frame": mean_frame_ms - audio_dec_ms,
        "cache_hit_rate": engine.vram_cache.hits / max(1, engine.vram_cache.hits + engine.vram_cache.misses),
        "cache_hits": engine.vram_cache.hits,
        "cache_misses": engine.vram_cache.misses,
        "h2d_mib_per_frame": (engine.bytes_h2d / (1024 ** 2)) / nf,
        "nvme_mib_per_frame": ds_dec["read_mib"] / nf,
        "nvme_reads_per_frame": ds_dec["reads_completed"] / nf,
        "main_thread_cpu_ms_per_frame": main_cpu_ms / nf,
        "voluntary_ctxt_switches": int(ctxt1["voluntary"] - ctxt0["voluntary"]),
        "nonvoluntary_ctxt_switches": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
        "minor_page_faults": int(ru1.ru_minflt - ru0.ru_minflt),
        "major_page_faults": int(ru1.ru_majflt - ru0.ru_majflt),
        "vmstat": vm_dec,
        "mem_before": mem_dec0,
        "mem_after": mem_dec1,
        "end_rss_mib": end_rss_mib,
    }

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(generated, dim=0)
    frames_path = EXP11_DIR / f"exp11_e2e_r{run_idx}.frames.pt"
    wav_path = EXP11_DIR / f"exp11_e2e_r{run_idx}.wav"
    torch.save(frames_t, frames_path)

    codes = frames_t[:, 1:].T.unsqueeze(0).to("cuda:0")
    codec, _, _, dac_timings = load_drama3_codec_exp9(MODEL_DIR / "codec.pth", device="cuda:0", return_timings=True)
    t_v0 = time.perf_counter()
    with torch.no_grad():
        audio = codec.from_indices(codes)[0, 0].detach().float().cpu().numpy()
    torch.cuda.synchronize(0)
    dac_infer_s = time.perf_counter() - t_v0
    sf.write(str(wav_path), audio, int(codec.sample_rate))
    sr = int(codec.sample_rate)
    del codec, codes
    gc.collect()
    torch.cuda.empty_cache()

    peak_tot_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    peak_tot_res_mib = torch.cuda.max_memory_reserved(0) / (1024 ** 2)

    ref_wav = DATA_DIR / "step4b_160_hello.wav"
    ref_a, _ = sf.read(str(ref_wav), dtype="float32")
    wav_max_diff = float(np.max(np.abs(audio - ref_a))) if len(audio) == len(ref_a) else -1.0
    bit_exact_wav = bool(len(audio) == len(ref_a) and np.array_equal(audio, ref_a))

    ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    if isinstance(ref_f, dict):
        ref_f = ref_f["frames"]
    nf_p = min(ref_f.shape[0], frames_t.shape[0])

    total_wall_s = time.perf_counter() - t_init0

    return {
        "run_idx": run_idx,
        "init_s": init_s,
        "init_alloc_mib": init_alloc_mib,
        "init_res_mib": init_res_mib,
        "prefill_s": prefill_s,
        "prefill_nvme_mib": ds_pre["read_mib"],
        "prefill_vmstat": vm_pre,
        "decode": decode_metrics,
        "dac_load_s": dac_timings["total_codec_load_s"],
        "dac_vocode_s": dac_infer_s,
        "total_runtime_s": total_wall_s,
        "peak_ar_alloc_mib": peak_ar_alloc_mib,
        "peak_ar_res_mib": peak_ar_res_mib,
        "peak_tot_alloc_mib": peak_tot_alloc_mib,
        "peak_tot_res_mib": peak_tot_res_mib,
        "parity": {
            "frames_compared": int(nf_p),
            "exact_col0_matches": int((ref_f[:nf_p, 0] == frames_t[:nf_p, 0]).sum().item()),
            "exact_all_codebook_matches": int((ref_f[:nf_p] == frames_t[:nf_p]).sum().item()),
            "total_codebook_entries": int(nf_p * frames_t.shape[1]),
        },
        "audio_validation": {
            "sample_rate": sr,
            "audio_seconds": len(audio) / sr,
            "waveform_rms": float(np.sqrt(np.mean(audio ** 2))),
            "waveform_peak_abs": float(np.max(np.abs(audio))),
            "waveform_has_nan_or_inf": bool(not np.all(np.isfinite(audio))),
            "max_abs_diff_vs_step4b_wav": wav_max_diff,
            "bit_exact_wav_vs_step4b": bit_exact_wav,
            "wav_sha256": sha256_file(wav_path),
            "step4b_wav_sha256": sha256_file(ref_wav),
        },
        "memory_summary": monitor.summary(),
    }


def run_child(mode: str, extra_args: list[str], out_json: Path) -> dict:
    cmd = [sys.executable, __file__, "--mode", mode, "--out-json", str(out_json), *extra_args]
    res = subprocess.run(cmd, check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Child mode={mode} failed")
    return json.loads(out_json.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["audit", "e2e-greedy", "micro", "e2e", "all"], required=True)
    p.add_argument("--run-idx", type=int, default=1)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    EXP11_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "audit":
        res = run_audit()
        out_p = args.out_json or (EXP11_DIR / "stage_audit.json")
        out_p.write_text(json.dumps(res, indent=2))
    elif args.mode == "e2e-greedy":
        res = run_e2e_greedy()
        out_p = args.out_json or (EXP11_DIR / "stage_e2e_greedy.json")
        out_p.write_text(json.dumps(res, indent=2))
    elif args.mode == "micro":
        res = run_microbenchmark()
        out_p = args.out_json or (EXP11_DIR / "stage_micro.json")
        out_p.write_text(json.dumps(res, indent=2))
    elif args.mode == "e2e":
        res = run_e2e_single(args.run_idx)
        out_p = args.out_json or (EXP11_DIR / f"stage_e2e_r{args.run_idx}.json")
        out_p.write_text(json.dumps(res, indent=2))
    elif args.mode == "all":
        print("=== [1/4] Architecture & Locality Audit ===", flush=True)
        audit_res = run_child("audit", [], EXP11_DIR / "stage_audit.json")
        print(
            f"  Tensors: {audit_res['materialized_ram_dense_count']}, "
            f"Total MiB: {audit_res['total_mib']:.2f}, Linear MiB: {audit_res['linear_mib']:.2f}, "
            f"Threads: {audit_res['hardware_runtime']['num_threads']}",
            flush=True,
        )

        print("=== [2/4] Deterministic Greedy Capture & Golden Ref ===", flush=True)
        greedy_res = run_child("e2e-greedy", [], EXP11_DIR / "stage_e2e_greedy.json")
        print(
            f"  Greedy frames={greedy_res['frames']}, AudioDec={greedy_res['audio_decoder_ms_per_frame']:.2f} ms/f, "
            f"Total frame={greedy_res['decode_frame_ms']['mean']:.2f} ms/f, parity={greedy_res['parity']}",
            flush=True,
        )

        print("=== [3/4] Standalone CPU BF16 Microbenchmark & Profiler ===", flush=True)
        micro_res = run_child("micro", [], EXP11_DIR / "stage_micro.json")
        t_q = micro_res["trajectory_benchmark"]["per_frame_ms"]
        c_q = micro_res["constant_kv_s16_benchmark"]["per_frame_ms"]
        print(
            f"  Standalone parity={micro_res['parity_exact_entries']}/{micro_res['parity_total_entries']}, "
            f"Traj mean={t_q['mean']:.2f} med={t_q['median']:.2f} p95={t_q['p95']:.2f} ms "
            f"({micro_res['trajectory_benchmark']['effective_linear_bw_gbps_median']:.2f} GB/s), "
            f"S=16 med={c_q['median']:.2f} ms",
            flush=True,
        )

        print("=== [4/4] E2E Candidate C + Exp9 DAC Reference Runs (x3) ===", flush=True)
        e2e_runs = []
        for r_idx in (1, 2, 3):
            er = run_child("e2e", ["--run-idx", str(r_idx)], EXP11_DIR / f"stage_e2e_r{r_idx}.json")
            e2e_runs.append(er)
            d = er["decode"]
            print(
                f"  Run {r_idx}: frames={d['frames']}, frame_mean={d['frame_ms']['mean']:.2f}ms, "
                f"frame_med={d['frame_ms']['median']:.2f}ms, AD={d['audio_decoder_ms_per_frame']:.2f}ms "
                f"({d['audio_decoder_share_pct']:.1f}%), parity={er['parity']['exact_all_codebook_matches']}/{er['parity']['total_codebook_entries']}, "
                f"wav_exact={er['audio_validation']['bit_exact_wav_vs_step4b']}",
                flush=True,
            )

        e2e_summary = {
            "runs": 3,
            "decode_frame_mean_ms": stats_summary([r["decode"]["frame_ms"]["mean"] for r in e2e_runs]),
            "decode_frame_median_ms": stats_summary([r["decode"]["frame_ms"]["median"] for r in e2e_runs]),
            "decode_frame_p95_ms": stats_summary([r["decode"]["frame_ms"]["p95"] for r in e2e_runs]),
            "audio_decoder_ms_per_frame": stats_summary([r["decode"]["audio_decoder_ms_per_frame"] for r in e2e_runs]),
            "audio_decoder_share_pct": stats_summary([r["decode"]["audio_decoder_share_pct"] for r in e2e_runs]),
            "backbone_and_other_ms_per_frame": stats_summary([r["decode"]["backbone_and_other_ms_per_frame"] for r in e2e_runs]),
            "prefill_s": stats_summary([r["prefill_s"] for r in e2e_runs]),
            "dac_load_s": stats_summary([r["dac_load_s"] for r in e2e_runs]),
            "dac_vocode_s": stats_summary([r["dac_vocode_s"] for r in e2e_runs]),
            "total_runtime_s": stats_summary([r["total_runtime_s"] for r in e2e_runs]),
        }

        combined = {
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "audit": audit_res,
            "e2e_greedy": greedy_res,
            "microbenchmark": micro_res,
            "e2e_runs": e2e_runs,
            "e2e_summary": e2e_summary,
        }
        final_path = EXP11_DIR / "experiment11_baseline.json"
        final_path.write_text(json.dumps(combined, indent=2))
        print(f"\nSaved combined baseline JSON -> {final_path}", flush=True)


if __name__ == "__main__":
    main()
