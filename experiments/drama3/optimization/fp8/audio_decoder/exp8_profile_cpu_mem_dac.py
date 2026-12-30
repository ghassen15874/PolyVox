"""Experiment 8: Read-Only AudioDecoder, Prefill Memory Pressure & Codec Loading Profiler.

Strictly read-only profiling atop accepted Experiment 6 Candidate C
(`CandidateCEngine`, `adaptive_lfu cap=160`). Zero optimizations implemented;
`src/inference.py`, `vram_expert_cache_engine.py`, `exp6_sync_free_engines.py`,
`torch.get_num_threads()`, and kernel VM settings remain untouched.

Measures:
  Part A: Complete CPU `AudioDecoder` path on `"Hello world!"` (`29` frames,
          `319/319` parity verified), per-stage breakdown, CPU thread utilization,
          exact weight inventory, CPU CUPTI/Kineto kernel profile, and isolated
          CPU BF16 vs FP32 GEMV / DDR4 bandwidth rooflines.
  Part B & D: Synchronized 50ms OS memory/swap/`kswapd0`/NVMe/`smaps_rollup`
          timeline across `long90` (`90` frames, `990/990` parity verified)
          from Init -> Prefill Backbone -> Prefill Tower -> Decode Frames 0..89.
  Part C: Step-by-step profiling of `load_drama3_codec("codec.pth")` (`DAC()`,
          `torch.load`, `load_state_dict`, `fold_weight_norm`, `.to("cuda:0")`,
          `from_indices`), plus `codec.pth` component weight breakdown.
"""

from __future__ import annotations

import functools
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import _load_sglang_dac_modules, load_drama3_codec
from src.inference import (
    CODEBOOK_TOP_K,
    Drama3State,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_interleaved,
    rms_norm_zero_centered,
    sample_top_k_top_p,
)
from experiments.optimization.data_movement.experiment6.exp6_sync_free_engines import CandidateCEngine

MODEL_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
DATA_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
OUT_DIR = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder")
LONG90_TEXT = (
    "Hello! Today we are profiling Fish Audio Drama 3 streaming across forty mixture "
    "of experts layers on a four gigabyte graphics card, measuring expert reuse and "
    "NVMe page cache behavior across a long speech clip."
)


def qstats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "sum": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "sum": float(arr.sum()),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def read_smaps_rollup() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if ":" not in line or not line.strip().endswith("kB"):
            continue
        k, v = line.split(":", 1)
        val_kb = float(v.strip().split()[0])
        out[k.strip()] = val_kb / 1024.0
    return out


def read_proc_status_mib(pid: int) -> dict[str, float]:
    wanted = {"VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap"}
    out: dict[str, float] = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        if k in wanted:
            out[k] = float(v.strip().split()[0]) / 1024.0
    return out


def read_meminfo_full() -> dict[str, float]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "Active(file)", "Inactive(file)", "Active(anon)", "Inactive(anon)", "SwapTotal", "SwapFree"}
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in wanted:
            out[k] = float(v.strip().split()[0]) / 1024.0
    out["SwapUsed"] = out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)
    return out


def read_vmstat_full() -> dict[str, int]:
    wanted = {"pswpin", "pswpout", "pgmajfault", "pgfault", "pgscan_kswapd", "pgscan_direct", "pgsteal_kswapd", "pgsteal_direct", "pgrefill"}
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in wanted:
            out[parts[0]] = int(parts[1])
    return out


def read_diskstats_nvme() -> dict[str, int]:
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 14 and parts[2] == "nvme0n1":
            return {
                "reads": int(parts[3]),
                "sectors_read": int(parts[5]),
                "writes": int(parts[7]),
                "sectors_written": int(parts[9]),
                "io_time_ms": int(parts[12]),
            }
    return {"reads": 0, "sectors_read": 0, "writes": 0, "sectors_written": 0, "io_time_ms": 0}


def find_kswapd_pid() -> int | None:
    r = subprocess.run(["pgrep", "-x", "kswapd0"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return int(r.stdout.strip().splitlines()[0])
    return None


def read_pid_jiffies(pid: int | None) -> int:
    if pid is None:
        return 0
    try:
        txt = Path(f"/proc/{pid}/stat").read_text()
        rp = txt.rfind(")")
        fields = txt[rp + 2 :].split()
        return int(fields[11]) + int(fields[12])  # utime + stime
    except Exception:
        return 0


def read_total_cpu_jiffies() -> tuple[int, int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            iowait = vals[4] if len(vals) > 4 else 0
            return sum(vals), sum(vals) - idle, iowait
    return 1, 0, 0


# ---------------------------------------------------------------------------
# PART A: CPU Hardware Roofline + Live AudioDecoder Sub-Stage Profiling
# ---------------------------------------------------------------------------

def benchmark_cpu_gemv_roofline() -> dict:
    """Measure CPU DDR4 bandwidth & BF16 vs FP32 GEMV throughput with current default threads."""
    n_threads = torch.get_num_threads()
    # 1. Sustained CPU RAM copy bandwidth (64 MiB tensor, 20 iters)
    sz = 64 * 1024 * 1024
    src = torch.empty(sz, dtype=torch.uint8)
    dst = torch.empty(sz, dtype=torch.uint8)
    for _ in range(3):
        dst.copy_(src)
    cp_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        dst.copy_(src)
        cp_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_cp = float(np.mean(cp_ms))
    ddr_gbps = (2.0 * sz / (mean_cp * 1e-3)) / 1e9
    del src, dst

    # 2. Typical AudioDecoder F.linear shapes on CPU in BF16 vs FP32 (keeping default torch.get_num_threads())
    shapes = [
        ("eh_proj_2048x4096", 2048, 4096),
        ("wqkv_4096x2048", 4096, 2048),
        ("wo_2048x2048", 2048, 2048),
        ("w1_w3_6144x2048", 6144, 2048),
        ("w2_2048x6144", 2048, 6144),
        ("mtp_head_1024x2048", 1024, 2048),
    ]
    gemv_res = {}
    for name, M, K in shapes:
        x_bf = torch.randn((1, K), dtype=torch.bfloat16)
        w_bf = torch.randn((M, K), dtype=torch.bfloat16)
        x_f32 = x_bf.float()
        w_f32 = w_bf.float()
        for _ in range(5):
            F.linear(x_bf, w_bf)
            F.linear(x_f32, w_f32)
        t_bf, t_f32 = [], []
        for _ in range(40):
            t0 = time.perf_counter()
            F.linear(x_bf, w_bf)
            t_bf.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            F.linear(x_f32, w_f32)
            t_f32.append((time.perf_counter() - t1) * 1000.0)
        m_bf = float(np.mean(t_bf))
        m_f32 = float(np.mean(t_f32))
        gemv_res[name] = {
            "bf16_weight_mib": (M * K * 2) / (1024 ** 2),
            "bf16_mean_ms": m_bf,
            "bf16_p50_ms": float(np.percentile(t_bf, 50)),
            "bf16_eff_gbps": ((M * K * 2) / (m_bf * 1e-3)) / 1e9,
            "fp32_weight_mib": (M * K * 4) / (1024 ** 2),
            "fp32_mean_ms": m_f32,
            "fp32_p50_ms": float(np.percentile(t_f32, 50)),
            "fp32_eff_gbps": ((M * K * 4) / (m_f32 * 1e-3)) / 1e9,
        }
    return {
        "torch_num_threads": n_threads,
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cpu_64mib_copy_mean_ms": mean_cp,
        "cpu_ddr_copy_bandwidth_gbps": ddr_gbps,
        "gemv_shapes": gemv_res,
    }


class AudioDecoderProfiledCandidateCEngine(CandidateCEngine):
    """Instruments CPU AudioDecoder sub-stages WITHOUT changing behavior or thread count."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(model_dir=model_dir, audit_events=False)
        self.ad_stage_ms: dict[str, list[float]] = {}
        self.ad_layer_ms: list[list[float]] = []  # per-frame 12 layers
        self.ad_cpu_thread_ms: list[float] = []
        self.ad_wall_ms: list[float] = []

    def _rec(self, k: str, dt_s: float) -> None:
        self.ad_stage_ms.setdefault(k, []).append(dt_s * 1000.0)

    def _profiled_tower_layer(
        self,
        layer_idx: int,
        prefix: str,
        emb_key: str,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        state: Drama3State,
        bucket: str,  # "shared" | "mtp"
    ) -> tuple[torch.Tensor, dict[str, float]]:
        eps = float(self.ad["norm_eps"])
        n_head = int(self.ad["n_head"])
        n_kv = int(self.ad["n_local_heads"])
        hd = int(self.ad["head_dim"])
        q_w_dim = n_head * hd
        kv_w_dim = n_kv * hd
        seq_len = hidden_states.shape[0]
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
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
        t1 = time.perf_counter()
        timings[f"{bucket}_emb_eh_proj"] = (t1 - t0) * 1000.0

        normed_in = rms_norm_zero_centered(mixed, self._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        q, gate, k, v = F.linear(normed_in, self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)
        t2 = time.perf_counter()
        timings[f"{bucket}_wqkv_rope"] = (t2 - t1) * 1000.0

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in state.tower_kv:
            pk, pv = state.tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        state.tower_kv[layer_idx] = (k_b, v_b)
        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = F.linear(attended * torch.sigmoid(gate), self._get_dense_cpu(f"{prefix}.transformer_layer.attention.wo.weight"))
        t3 = time.perf_counter()
        timings[f"{bucket}_kv_sdpa_wo"] = (t3 - t2) * 1000.0

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, self._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        w1 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = self._get_dense_cpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        out = rms_norm_zero_centered(res2, self._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)
        t4 = time.perf_counter()
        timings[f"{bucket}_ffn_w123_norm"] = (t4 - t3) * 1000.0
        timings["layer_total"] = (t4 - t0) * 1000.0
        return out, timings

    @torch.no_grad()
    def decode_frame_detailed(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        pos_int: int,
    ) -> torch.Tensor:
        t_all0 = time.perf_counter()
        tc_all0 = time.thread_time_ns()

        t0 = time.perf_counter()
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, 0.85, 0, 0.9, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        self._rec("lm_head_ras_gpu_sync", t1 - t0)

        h = hidden_state.cpu()
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu")
        cb0_d = cb0.cpu()
        main_d = main_tok.cpu()
        label_is_sem = self._is_semantic(main_d)
        sh_in = self._shared_input(input_frame)
        t2 = time.perf_counter()
        self._rec("d2h_and_shared_input", t2 - t1)

        n_shared = int(self.ad["shared_enrichment_layers"])
        frame_sub: dict[str, float] = {}
        layer_totals: list[float] = []

        for i in range(n_shared):
            h, tm = self._profiled_tower_layer(
                i,
                f"audio_decoder_mtp_shared.layers.{i}",
                "semantic_embedding.weight",
                h,
                cb0_d,
                label_is_sem,
                sh_in if i == 0 else None,
                pos,
                state,
                "shared",
            )
            layer_totals.append(tm.pop("layer_total"))
            for k, v in tm.items():
                frame_sub[k] = frame_sub.get(k, 0.0) + v
        t3 = time.perf_counter()
        self._rec("shared_enrichment_2l", t3 - t2)

        codes = [cb0_d]
        cb_top_k = CODEBOOK_TOP_K
        mtp_layer_s = 0.0
        heads_s = 0.0
        for r in range(self.num_codebooks - 1):
            tm0 = time.perf_counter()
            h, tm = self._profiled_tower_layer(
                n_shared + r,
                f"audio_decoder_mtp.layers.{r}",
                "codebook_embedding.weight",
                h,
                codes[-1],
                label_is_sem,
                None,
                pos,
                state,
                "mtp",
            )
            tm1 = time.perf_counter()
            layer_totals.append(tm.pop("layer_total"))
            for k, v in tm.items():
                frame_sub[k] = frame_sub.get(k, 0.0) + v
            cb_logits = F.linear(h, self._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
            codes.append(sample_top_k_top_p(cb_logits, 0.85, cb_top_k, 0.9, keep_crossing=False))
            tm2 = time.perf_counter()
            mtp_layer_s += tm1 - tm0
            heads_s += tm2 - tm1

        for k, v in frame_sub.items():
            self.ad_stage_ms.setdefault(k, []).append(v)
        self.ad_layer_ms.append(layer_totals)
        self._rec("mtp_10l", mtp_layer_s)
        self._rec("mtp_heads_and_sample", heads_s)

        t4 = time.perf_counter()
        res = torch.stack([main_d, *codes], dim=-1).to(self.device)
        t5 = time.perf_counter()
        self._rec("stack_to_gpu", t5 - t4)
        self.ad_wall_ms.append((t5 - t_all0) * 1000.0)
        self.ad_cpu_thread_ms.append((time.thread_time_ns() - tc_all0) / 1e6)
        return res


def profile_part_a_audiodecoder() -> dict:
    roofline = benchmark_cpu_gemv_roofline()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    engine = AudioDecoderProfiledCandidateCEngine(MODEL_DIR)
    prompt_rows = engine.build_prompt_rows("Hello world!").to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(
        h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9
    )
    torch.cuda.synchronize(engine.device)
    del h_all

    # Inventory exact AudioDecoder ram_dense bytes
    ram_groups: dict[str, dict[str, float]] = {}
    total_ad_bytes = 0
    for k, t in engine.ram_dense.items():
        nb = t.numel() * t.element_size()
        total_ad_bytes += nb
        grp = k.split(".")[0]
        if len(k.split(".")) >= 3 and k.split(".")[1] == "heads":
            grp = "audio_decoder_mtp.heads"
        g = ram_groups.setdefault(grp, {"tensors": 0, "bytes": 0, "mib": 0.0})
        g["tensors"] += 1
        g["bytes"] += nb
        g["mib"] = g["bytes"] / (1024 ** 2)

    pos = n_prompt
    generated = []
    frame_walls_ms = []
    cupti_cpu_summary = {}

    for fidx in range(80):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        tf0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        if fidx == 14:
            with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as prof:
                cur_frame = engine.decode_frame_detailed(h_t, p_t, cur_frame, ras_window, state, pos_int=pos)
            ops = []
            cpu_alloc = 0
            for a in prof.key_averages():
                if a.self_cpu_memory_usage > 0:
                    cpu_alloc += int(a.self_cpu_memory_usage)
                if a.self_cpu_time_total > 100.0:  # > 0.1ms
                    ops.append(
                        {
                            "op": a.key,
                            "count": int(a.count),
                            "self_cpu_ms": a.self_cpu_time_total / 1000.0,
                            "cpu_ms": a.cpu_time_total / 1000.0,
                            "self_cpu_mem_kib": a.self_cpu_memory_usage / 1024.0,
                        }
                    )
            ops.sort(key=lambda r: r["self_cpu_ms"], reverse=True)
            cupti_cpu_summary = {
                "frame_idx": 14,
                "total_cpu_temp_alloc_mib": cpu_alloc / (1024 ** 2),
                "top_20_cpu_ops": ops[:20],
            }
        else:
            cur_frame = engine.decode_frame_detailed(h_t, p_t, cur_frame, ras_window, state, pos_int=pos)
        torch.cuda.synchronize(engine.device)
        frame_walls_ms.append((time.perf_counter() - tf0) * 1000.0)
        pos += 1

    frames_t = torch.stack(generated, dim=0)
    ref_f = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    nf = min(ref_f.shape[0], frames_t.shape[0])
    parity = {
        "exact_all_codebook_matches": int((ref_f[:nf] == frames_t[:nf]).sum().item()),
        "total_codebook_entries": int(nf * frames_t.shape[1]),
    }

    # Per-layer means across 29 frames
    arr_layers = np.asarray(engine.ad_layer_ms, dtype=np.float64)
    per_layer_mean = [float(x) for x in arr_layers.mean(axis=0)]

    # Exclude Frame 14 (CUPTI overhead) from clean per-frame AudioDecoder stats
    clean_idx = [i for i in range(len(engine.ad_wall_ms)) if i != 14]
    clean_ad_wall = [engine.ad_wall_ms[i] for i in clean_idx]
    clean_thread_cpu = [engine.ad_cpu_thread_ms[i] for i in clean_idx]
    clean_stages = {k: qstats([v[i] for i in clean_idx if i < len(v)]) for k, v in engine.ad_stage_ms.items()}

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "cpu_roofline": roofline,
        "frames": len(generated),
        "parity": parity,
        "ram_dense_inventory": {"total_mib": total_ad_bytes / (1024 ** 2), "groups": ram_groups},
        "total_frame_wall_ms": qstats(frame_walls_ms),
        "audiodecoder_wall_ms": qstats(clean_ad_wall),
        "audiodecoder_main_thread_cpu_ms": qstats(clean_thread_cpu),
        "audiodecoder_stages_ms": clean_stages,
        "per_layer_mean_ms_shared0_1_then_mtp0_9": per_layer_mean,
        "frame14_cpu_profiler": cupti_cpu_summary,
    }


# ---------------------------------------------------------------------------
# PART C: Modded-DAC `codec.pth` Loading & Initialization Breakdown
# ---------------------------------------------------------------------------

def profile_part_c_codec() -> dict:
    codec_path = MODEL_DIR / "codec.pth"
    file_size_mib = codec_path.stat().st_size / (1024 ** 2)

    # 1. Inspect codec.pth tensor inventory via mmap
    sd_inv = torch.load(str(codec_path), map_location="cpu", mmap=True, weights_only=True)
    comp_stats: dict[str, dict[str, float]] = {}
    dtypes_seen: dict[str, int] = {}
    for k, t in sd_inv.items():
        if isinstance(t, torch.Tensor):
            top = k.split(".")[0]
            nb = t.numel() * t.element_size()
            c = comp_stats.setdefault(top, {"tensors": 0, "bytes": 0, "mib": 0.0})
            c["tensors"] += 1
            c["bytes"] += nb
            c["mib"] = c["bytes"] / (1024 ** 2)
            dt = str(t.dtype)
            dtypes_seen[dt] = dtypes_seen.get(dt, 0) + nb
    del sd_inv
    gc.collect()

    # 2. Step-by-step load timing (measured cleanly across two passes: current cache state + warm repeat)
    runs = []
    frames_t = torch.load(DATA_DIR / "step4b_160_hello.frames.pt", map_location="cpu", weights_only=True)
    codes_cpu = frames_t[:, 1:].T.unsqueeze(0)

    for run_name in ("pass1_current_cache", "pass2_warm_cache"):
        torch.cuda.reset_peak_memory_stats(0)
        ds0 = read_diskstats_nvme()
        rss0 = read_proc_status_mib(os.getpid())["VmRSS"]
        t0 = time.perf_counter()
        dac_mod, rvq_mod = _load_sglang_dac_modules()
        t1 = time.perf_counter()

        DAC = dac_mod.DAC
        ModelArgs = dac_mod.ModelArgs
        WindowLimitedTransformer = dac_mod.WindowLimitedTransformer
        DownsampleResidualVectorQuantize = rvq_mod.DownsampleResidualVectorQuantize
        t_cfg0 = time.perf_counter()
        transformer_cfg = ModelArgs(
            block_size=2048, n_layer=8, n_head=16, dim=1024, intermediate_size=3072,
            n_local_heads=-1, head_dim=64, rope_base=10000, norm_eps=1e-5,
            dropout_rate=0.1, attn_dropout_rate=0.1, channels_first=True,
        )
        pre_module = WindowLimitedTransformer(config=transformer_cfg, input_dim=1024, window_size=128, causal=True)
        post_module = WindowLimitedTransformer(config=transformer_cfg, input_dim=1024, window_size=128, causal=True)
        quantizer = DownsampleResidualVectorQuantize(
            input_dim=1024, n_codebooks=9, codebook_size=1024, codebook_dim=8,
            quantizer_dropout=0.5, downsample_factor=(2, 2), pre_module=pre_module, post_module=post_module,
            semantic_codebook_size=4096,
        )
        general_cfg = functools.partial(
            ModelArgs, block_size=8192, n_local_heads=-1, head_dim=64, rope_base=10000,
            norm_eps=1e-5, dropout_rate=0.1, attn_dropout_rate=0.1, channels_first=True,
        )
        codec = DAC(
            sample_rate=44100, encoder_dim=64, encoder_rates=[2, 4, 8, 8],
            decoder_dim=1536, decoder_rates=[8, 8, 4, 2],
            encoder_transformer_layers=[0, 0, 0, 4], decoder_transformer_layers=[4, 0, 0, 0],
            quantizer=quantizer, transformer_general_config=general_cfg,
        )
        t_inst = time.perf_counter()
        rss_after_inst = read_proc_status_mib(os.getpid())["VmRSS"]

        state_dict = torch.load(str(codec_path), map_location="cpu", mmap=True, weights_only=True)
        t_load = time.perf_counter()
        rss_after_load = read_proc_status_mib(os.getpid())["VmRSS"]

        missing, unexpected = codec.load_state_dict(state_dict, strict=False, assign=True)
        t_assign = time.perf_counter()
        del state_dict
        rss_after_assign = read_proc_status_mib(os.getpid())["VmRSS"]

        codec.eval()
        codec.fold_weight_norm()
        t_fold = time.perf_counter()

        vram_before_to = torch.cuda.memory_allocated(0) / (1024 ** 2)
        codec = codec.to(torch.device("cuda:0"))
        torch.cuda.synchronize(0)
        t_to_gpu = time.perf_counter()
        vram_after_to = torch.cuda.memory_allocated(0) / (1024 ** 2)
        ds1 = read_diskstats_nvme()

        codes_gpu = codes_cpu.to("cuda:0")
        t_voc0 = time.perf_counter()
        with torch.no_grad():
            audio = codec.from_indices(codes_gpu)[0, 0].detach().float().cpu().numpy()
        torch.cuda.synchronize(0)
        t_voc1 = time.perf_counter()
        peak_vram_voc = torch.cuda.max_memory_allocated(0) / (1024 ** 2)

        runs.append(
            {
                "run": run_name,
                "nvme_read_mib": (ds1["sectors_read"] - ds0["sectors_read"]) * 512 / (1024 ** 2),
                "nvme_reads": ds1["reads"] - ds0["reads"],
                "import_modules_s": t1 - t0,
                "dac_instantiate_fp32_s": t_inst - t_cfg0,
                "torch_load_mmap_s": t_load - t_inst,
                "load_state_dict_assign_s": t_assign - t_load,
                "eval_fold_weight_norm_s": t_fold - t_assign,
                "to_cuda_s": t_to_gpu - t_fold,
                "total_codec_load_s": t_to_gpu - t0,
                "vocode_from_indices_s": t_voc1 - t_voc0,
                "rss_delta_instantiate_mib": rss_after_inst - rss0,
                "rss_delta_torch_load_mib": rss_after_load - rss_after_inst,
                "rss_delta_assign_mib": rss_after_assign - rss_after_load,
                "codec_vram_allocated_mib": vram_after_to - vram_before_to,
                "peak_vram_during_vocode_mib": peak_vram_voc,
                "audio_samples": int(len(audio)),
            }
        )
        del codec, codes_gpu, audio
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "codec_pth_size_mib": file_size_mib,
        "checkpoint_components": comp_stats,
        "checkpoint_dtypes_mib": {k: v / (1024 ** 2) for k, v in dtypes_seen.items()},
        "load_runs": runs,
    }


# ---------------------------------------------------------------------------
# PART B & D: Synchronized Prefill-to-Decode Memory Pressure & kswapd Timeline
# ---------------------------------------------------------------------------

class MemoryTimelineSampler:
    """50ms background sampler capturing RAM, Cached, Swap, kswapd0 CPU, fault & NVMe rates."""

    def __init__(self, target_pid: int, kswapd_pid: int | None, interval_s: float = 0.05) -> None:
        self.target_pid = target_pid
        self.kswapd_pid = kswapd_pid
        self.interval_s = interval_s
        self.t0 = time.perf_counter()
        self.samples: list[dict] = []
        self.phase = "init"
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.t0 = time.perf_counter()
        self._th.start()

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def stop(self) -> list[dict]:
        self._stop.set()
        self._th.join(timeout=2.0)
        return self.samples

    def _loop(self) -> None:
        prev_t = time.perf_counter()
        prev_cpu = read_total_cpu_jiffies()
        prev_kj = read_pid_jiffies(self.kswapd_pid)
        prev_vm = read_vmstat_full()
        prev_ds = read_diskstats_nvme()
        clk_tck = float(os.sysconf(os.sysconf_names["SC_CLK_TCK"]))
        n_cpus = float(os.cpu_count() or 8)

        while not self._stop.is_set():
            self._stop.wait(self.interval_s)
            now = time.perf_counter()
            dt = max(1e-4, now - prev_t)
            mem = read_meminfo_full()
            st = read_proc_status_mib(self.target_pid)
            vm = read_vmstat_full()
            ds = read_diskstats_nvme()
            cpu = read_total_cpu_jiffies()
            kj = read_pid_jiffies(self.kswapd_pid)

            dtot_j = max(1, cpu[0] - prev_cpu[0])
            kswapd_pct_1core = ((kj - prev_kj) / clk_tck / dt) * 100.0
            self.samples.append(
                {
                    "t_s": now - self.t0,
                    "phase": self.phase,
                    "mem_avail_mib": mem["MemAvailable"],
                    "cached_mib": mem["Cached"],
                    "active_file_mib": mem.get("Active(file)", 0.0),
                    "inactive_file_mib": mem.get("Inactive(file)", 0.0),
                    "swap_used_mib": mem["SwapUsed"],
                    "proc_rss_mib": st.get("VmRSS", 0.0),
                    "proc_anon_mib": st.get("RssAnon", 0.0),
                    "proc_file_mib": st.get("RssFile", 0.0),
                    "proc_swap_mib": st.get("VmSwap", 0.0),
                    "kswapd_cpu_pct_1core": kswapd_pct_1core,
                    "sys_iowait_pct": (cpu[2] - prev_cpu[2]) * 100.0 / dtot_j,
                    "pgmajfault_delta": vm["pgmajfault"] - prev_vm["pgmajfault"],
                    "pswpin_delta": vm["pswpin"] - prev_vm["pswpin"],
                    "pswpout_delta": vm["pswpout"] - prev_vm["pswpout"],
                    "pgscan_kswapd_delta": vm["pgscan_kswapd"] - prev_vm["pgscan_kswapd"],
                    "nvme_read_mib": (ds["sectors_read"] - prev_ds["sectors_read"]) * 512.0 / (1024 ** 2),
                    "nvme_read_mib_s": ((ds["sectors_read"] - prev_ds["sectors_read"]) * 512.0 / (1024 ** 2)) / dt,
                }
            )
            prev_t, prev_cpu, prev_kj, prev_vm, prev_ds = now, cpu, kj, vm, ds


def profile_part_bd_memory_timeline() -> dict:
    """Part B & D: 50ms synchronized timeline across long90 init -> prefill -> 90 decode frames."""
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    kswapd_pid = find_kswapd_pid()
    sampler = MemoryTimelineSampler(os.getpid(), kswapd_pid=kswapd_pid, interval_s=0.05)
    sampler.start()
    t0_ref = sampler.t0

    checkpoints = []

    def mark(name: str, extra: dict | None = None) -> None:
        rec = {
            "event": name,
            "t_s": time.perf_counter() - t0_ref,
            "meminfo": read_meminfo_full(),
            "vmstat": read_vmstat_full(),
            "status": read_proc_status_mib(os.getpid()),
            "smaps_rollup": read_smaps_rollup(),
            "diskstats": read_diskstats_nvme(),
            "kswapd_jiffies": read_pid_jiffies(kswapd_pid),
        }
        if extra:
            rec.update(extra)
        checkpoints.append(rec)

    sampler.set_phase("init")
    mark("init_start")
    engine = CandidateCEngine(MODEL_DIR, audit_events=False)
    prompt_rows = engine.build_prompt_rows(LONG90_TEXT).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    mark("post_init")

    # Prefill Backbone
    sampler.set_phase("prefill_backbone")
    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    h_all = engine.forward_backbone_profiled(prompt_rows, pos_all, state)
    torch.cuda.synchronize(engine.device)
    mark("post_prefill_backbone")

    # Prefill Tower
    sampler.set_phase("prefill_tower")
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    mark("post_prefill_tower")

    # First Decode Frame inside prefill phase
    sampler.set_phase("first_decode_frame")
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame_profiled(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9)
    torch.cuda.synchronize(engine.device)
    mark("post_first_frame")
    del h_all

    # 90 Decode Frames
    engine.reset_stats()
    engine.vram_cache.reset_stats()
    engine.reset_exp6_stats()
    pos = n_prompt
    generated = []
    frame_records = []

    for fidx in range(90):
        sampler.set_phase(f"decode_f{fidx}" if fidx < 5 else "decode_steady")
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            break
        engine.vram_cache.maybe_decay_frame(fidx)
        generated.append(cur_frame[0].cpu())
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)

        vm0 = read_vmstat_full()
        ds0 = read_diskstats_nvme()
        t_f0 = time.perf_counter()
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        t_bb0 = time.perf_counter()
        h_t = engine.forward_backbone_profiled(cur_frame, p_t, state, pos_int=pos)
        t_bb1 = time.perf_counter()
        ad_before = engine.audio_decoder_s
        cur_frame = engine.decode_frame_profiled(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9, pos_int=pos)
        torch.cuda.synchronize(engine.device)
        t_f1 = time.perf_counter()
        vm1 = read_vmstat_full()
        ds1 = read_diskstats_nvme()

        frec = {
            "fidx": fidx,
            "t_start_s": t_f0 - t0_ref,
            "t_end_s": t_f1 - t0_ref,
            "dt_ms": (t_f1 - t_f0) * 1000.0,
            "backbone_ms": (t_bb1 - t_bb0) * 1000.0,
            "audiodecoder_ms": (engine.audio_decoder_s - ad_before) * 1000.0,
            "pgmajfault": vm1["pgmajfault"] - vm0["pgmajfault"],
            "pswpin": vm1["pswpin"] - vm0["pswpin"],
            "pswpout": vm1["pswpout"] - vm0["pswpout"],
            "pgscan_kswapd": vm1["pgscan_kswapd"] - vm0["pgscan_kswapd"],
            "nvme_read_mib": (ds1["sectors_read"] - ds0["sectors_read"]) * 512.0 / (1024 ** 2),
        }
        frame_records.append(frec)
        if fidx in (0, 1, 2, 5, 10, 30, 60, 89):
            mark(f"post_decode_f{fidx}", {"frame_rec": frec})
        pos += 1

    samples = sampler.stop()

    frames_t = torch.stack(generated, dim=0)
    ref_f = torch.load(DATA_DIR / "step4a_long90.frames.pt", map_location="cpu", weights_only=True)
    nf = min(ref_f.shape[0], frames_t.shape[0])
    parity = {
        "exact_all_codebook_matches": int((ref_f[:nf] == frames_t[:nf]).sum().item()),
        "total_codebook_entries": int(nf * frames_t.shape[1]),
    }

    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "kswapd_pid": kswapd_pid,
        "parity": parity,
        "checkpoints": checkpoints,
        "frame_records": frame_records,
        "timeline_samples_50ms": samples,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Experiment 8 Part B & D: Prefill Memory Pressure & kswapd Timeline (long90, clean heap) ===", flush=True)
    part_bd = profile_part_bd_memory_timeline()
    print(
        f"[Part B/D] parity={part_bd['parity']} checkpoints={len(part_bd['checkpoints'])} "
        f"samples={len(part_bd['timeline_samples_50ms'])}",
        flush=True,
    )

    print("=== Experiment 8 Part A: CPU Roofline & AudioDecoder Profiling (Hello) ===", flush=True)
    part_a = profile_part_a_audiodecoder()
    print(
        f"[Part A] parity={part_a['parity']} AD_wall={part_a['audiodecoder_wall_ms']['mean']:.2f}ms "
        f"thread_cpu={part_a['audiodecoder_main_thread_cpu_ms']['mean']:.2f}ms "
        f"ram_dense={part_a['ram_dense_inventory']['total_mib']:.1f}MiB",
        flush=True,
    )

    print("=== Experiment 8 Part C: Modded-DAC codec.pth Loading Breakdown ===", flush=True)
    part_c = profile_part_c_codec()
    for r in part_c["load_runs"]:
        print(
            f"[Part C - {r['run']}] total_load={r['total_codec_load_s']:.3f}s "
            f"(inst={r['dac_instantiate_fp32_s']:.3f}s load={r['torch_load_mmap_s']:.3f}s "
            f"assign={r['load_state_dict_assign_s']:.3f}s fold={r['eval_fold_weight_norm_s']:.3f}s "
            f"to_gpu={r['to_cuda_s']:.3f}s) vocode={r['vocode_from_indices_s']:.3f}s "
            f"vram={r['codec_vram_allocated_mib']:.1f}MiB",
            flush=True,
        )

    out = {
        "part_a_audiodecoder": part_a,
        "part_c_codec_loading": part_c,
        "part_bd_memory_timeline": part_bd,
    }
    out_p = OUT_DIR / "exp8_measurements.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved Experiment 8 measurements to {out_p}", flush=True)


if __name__ == "__main__":
    main()
