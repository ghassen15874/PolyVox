"""Experiment 11 — Candidate B (Weight Layout and Memory Access) Read-Only Investigation.

Strictly read-only investigation under accepted Candidate A runtime
(`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`).
Does NOT modify `src/inference.py`, `src/dac_codec.py`, accepted Exp 4B/6/9 engines,
or baseline files. Preserves BF16 semantics without INT8/FP8/fused w1+w3/Cand D/E.

Layouts investigated (all weights preserve exact 16-bit BF16 values or native oneDNN pack):
  - `L0_ref`: Existing [N, K] per-tensor heap allocations (`F.linear`)
  - `L1_arena_4k`: [N, K] copied in exact execution order into single 4 KiB-aligned arena (`F.linear`)
  - `L1b_arena_thp`: [N, K] in 2 MiB-aligned / MADV_HUGEPAGE mmap arena (`F.linear`)
  - `L2_transposed_kn`: [K, N] contiguous transposed weights (`torch.mm`)
  - `L3_mkldnn_bs1`: `torch.ops.mkldnn._reorder_linear_weight(w, batch_size=1)` (`_linear_pointwise`)
  - `L3b_mkldnn_bsNone`: `torch.ops.mkldnn._reorder_linear_weight(w, batch_size=None)` (`_linear_pointwise`)
  - `L4_paired_w1_w3_views`: Paired contiguous `[w1; w3]` storage viewed as separate `w1`, `w3` (`F.linear`, NO fused execution)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import mmap
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
MODEL_DIR = REPO_ROOT / "models" / "drama-3"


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


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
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


def read_cpu_freqs_mhz() -> list[float]:
    return [
        int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text().strip()) / 1000.0
        for c in range(8)
    ]


def read_proc_stat_cpu() -> tuple[int, int]:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return sum(vals), sum(vals) - idle
    return 1, 0


def read_proc_status_ctxt() -> dict[str, int]:
    vol, nonvol = 0, 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split(":")[1].strip())
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split(":")[1].strip())
    return {"voluntary": vol, "nonvoluntary": nonvol}


def read_smaps_thp_kib() -> int:
    total = 0
    try:
        for line in Path("/proc/self/smaps").read_text().splitlines():
            if line.startswith("AnonHugePages:"):
                total += int(line.split()[1])
    except Exception:
        pass
    return total


def is_linear_key(name: str) -> bool:
    return name.endswith("weight") and (
        ".eh_proj." in name
        or ".wqkv." in name
        or ".wo." in name
        or ".feed_forward." in name
        or "audio_decoder_mtp.heads." in name
    )


def execution_order_linear_keys() -> list[str]:
    keys = []
    for i in range(4):
        p = f"audio_decoder_mtp_shared.layers.{i}"
        keys.extend([
            f"{p}.eh_proj.weight",
            f"{p}.transformer_layer.attention.wqkv.weight",
            f"{p}.transformer_layer.attention.wo.weight",
            f"{p}.transformer_layer.feed_forward.w1.weight",
            f"{p}.transformer_layer.feed_forward.w3.weight",
            f"{p}.transformer_layer.feed_forward.w2.weight",
        ])
    for r in range(9):
        p = f"audio_decoder_mtp.layers.{r}"
        keys.extend([
            f"{p}.eh_proj.weight",
            f"{p}.transformer_layer.attention.wqkv.weight",
            f"{p}.transformer_layer.attention.wo.weight",
            f"{p}.transformer_layer.feed_forward.w1.weight",
            f"{p}.transformer_layer.feed_forward.w3.weight",
            f"{p}.transformer_layer.feed_forward.w2.weight",
            f"audio_decoder_mtp.heads.{r}.weight",
        ])
    return keys


# ---------------------------------------------------------------------------
# Stage 1: Detailed Audit of All 87 Linear Weights + Operator Profiler Check
# ---------------------------------------------------------------------------
def run_audit() -> dict:
    apply_candidate_a_runtime()
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )
    from experiments.optimization.async_io.direct_pread_async_engine import DirectSafetensorsReader

    reader = DirectSafetensorsReader(MODEL_DIR)
    dec = StandaloneAudioDecoderRef(MODEL_DIR)

    lin_keys = execution_order_linear_keys()
    records = []
    shape_counts: dict[str, int] = {}
    align64, align4k, align2m = 0, 0, 0
    total_bytes = 0
    ptrs = []
    for idx, k in enumerate(lin_keys):
        t = dec.ram_dense[k]
        ptr = int(t.data_ptr())
        nb = int(t.numel() * t.element_size())
        fd, file_off, _, _, _ = reader.tensor_locs[k]
        shard = next(sn for sn, sfd in reader.fds.items() if sfd == fd)
        a64 = (ptr % 64) == 0
        a4k = (ptr % 4096) == 0
        a2m = (ptr % (2 * 1024 * 1024)) == 0
        align64 += int(a64)
        align4k += int(a4k)
        align2m += int(a2m)
        total_bytes += nb
        ptrs.append((ptr, nb))
        sk = str(list(t.shape))
        shape_counts[sk] = shape_counts.get(sk, 0) + 1
        records.append({
            "exec_idx": idx,
            "name": k,
            "shape": list(t.shape),
            "stride": list(t.stride()),
            "storage_offset": int(t.storage_offset()),
            "contiguous": bool(t.is_contiguous()),
            "dtype": str(t.dtype),
            "bytes": nb,
            "data_ptr_hex": hex(ptr),
            "mod_64": ptr % 64,
            "mod_4096": ptr % 4096,
            "mod_2m": ptr % (2 * 1024 * 1024),
            "shard": shard,
            "file_offset": int(file_off),
        })
    reader.close()

    gaps = [ptrs[i + 1][0] - (ptrs[i][0] + ptrs[i][1]) for i in range(len(ptrs) - 1)]

    # Operator profiler check on [1, 2048] @ [6144, 2048] and [23, 2048] @ [6144, 2048]
    def prof_op(fn, n=20):
        for _ in range(5):
            fn()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as p:
            for _ in range(n):
                fn()
        kavgs = p.key_averages()
        return {
            "self_cpu_ms_per_call": sum(e.self_cpu_time_total for e in kavgs) / (n * 1000.0),
            "temp_alloc_kib_per_call": sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (n * 1024.0),
            "aten_calls_per_call": sum(e.count for e in kavgs) / n,
            "ops": [
                {
                    "op": e.key,
                    "count": round(e.count / n, 1),
                    "self_ms": round(e.self_cpu_time_total / (n * 1000.0), 4),
                    "mem_kib": round(e.self_cpu_memory_usage / (n * 1024.0), 2),
                }
                for e in sorted(kavgs, key=lambda x: x.self_cpu_time_total, reverse=True)[:8]
            ],
        }

    x1 = torch.randn(1, 2048, dtype=torch.bfloat16)
    x23 = torch.randn(23, 2048, dtype=torch.bfloat16)
    w_nk = dec.ram_dense["audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w1.weight"]
    w_kn = w_nk.t().contiguous()
    w_mk1 = torch.ops.mkldnn._reorder_linear_weight(w_nk, batch_size=1)
    w_mkN = torch.ops.mkldnn._reorder_linear_weight(w_nk, batch_size=None)

    op_profiles = {
        "S1_F_linear_nk": prof_op(lambda: F.linear(x1, w_nk)),
        "S1_mm_kn": prof_op(lambda: torch.mm(x1, w_kn)),
        "S1_mkldnn_bs1": prof_op(lambda: torch.ops.mkldnn._linear_pointwise(x1, w_mk1, None, "none", [], "")),
        "S1_mkldnn_bsNone": prof_op(lambda: torch.ops.mkldnn._linear_pointwise(x1, w_mkN, None, "none", [], "")),
        "S23_F_linear_nk": prof_op(lambda: F.linear(x23, w_nk)),
        "S23_mm_kn": prof_op(lambda: torch.mm(x23, w_kn)),
        "S23_mkldnn_bs1": prof_op(lambda: torch.ops.mkldnn._linear_pointwise(x23, w_mk1, None, "none", [], "")),
        "S23_mkldnn_bsNone": prof_op(lambda: torch.ops.mkldnn._linear_pointwise(x23, w_mkN, None, "none", [], "")),
    }

    return {
        "linear_count": len(records),
        "total_bytes": total_bytes,
        "total_mib": total_bytes / (1024 ** 2),
        "shape_counts": shape_counts,
        "aligned_64_count": align64,
        "aligned_4096_count": align4k,
        "aligned_2m_count": align2m,
        "non_zero_vaddr_gaps_count": sum(1 for g in gaps if g != 0),
        "vaddr_gaps_summary_bytes": {
            "min": int(min(gaps)),
            "max": int(max(gaps)),
            "negative_jumps": sum(1 for g in gaps if g < 0),
        },
        "op_profiles": op_profiles,
        "tensors": records,
    }


# ---------------------------------------------------------------------------
# Stage 2: Isolated Layout Worker (Preprocessing + GEMVs + Parity + Trajectory)
# ---------------------------------------------------------------------------
def build_layout_executor(layout: str):
    from experiments.optimization.audio_decoder_locality.experiment11.exp11_baseline_bench import (
        StandaloneAudioDecoderRef,
    )
    from src.inference import apply_partial_rope_interleaved, rms_norm_zero_centered

    proc = psutil.Process()
    rss_before_load = proc.memory_info().rss / (1024 ** 2)
    dec = StandaloneAudioDecoderRef(MODEL_DIR)
    rss_after_load = proc.memory_info().rss / (1024 ** 2)
    thp_before_kib = read_smaps_thp_kib()

    lin_keys = execution_order_linear_keys()
    lin_mode = "linear_nk"
    arena_holder = []
    preproc_extra = {}

    t_prep0 = time.perf_counter()
    if layout == "L0_ref":
        pass
    elif layout in ("L1_arena_4k", "L1b_arena_thp"):
        align = 4096
        padded_bytes = sum(((dec.ram_dense[k].numel() * 2 + align - 1) // align) * align for k in lin_keys)
        if layout == "L1b_arena_thp":
            extra_pad = 2 * 1024 * 1024
            mm_buf = mmap.mmap(-1, padded_bytes + extra_pad, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            base_u8 = torch.frombuffer(mm_buf, dtype=torch.uint8)
            base_ptr = int(base_u8.data_ptr())
            shift = (extra_pad - (base_ptr % extra_pad)) % extra_pad
            # Issue madvise(MADV_HUGEPAGE=14) on 2 MiB aligned region
            libc = ctypes.CDLL("libc.so.6")
            madv_rc = libc.madvise(ctypes.c_void_p(base_ptr + shift), ctypes.c_size_t(padded_bytes), ctypes.c_int(14))
            arena_u8 = base_u8[shift : shift + padded_bytes]
            arena_holder.append((mm_buf, base_u8))
            preproc_extra["madvise_hugepage_rc"] = int(madv_rc)
            preproc_extra["arena_aligned_2m"] = (int(arena_u8.data_ptr()) % extra_pad) == 0
        else:
            # 4 KiB aligned allocation via oversized uint8 tensor
            raw_u8 = torch.empty(padded_bytes + 4096, dtype=torch.uint8)
            shift = (4096 - (int(raw_u8.data_ptr()) % 4096)) % 4096
            arena_u8 = raw_u8[shift : shift + padded_bytes]
            arena_holder.append(raw_u8)

        off = 0
        for k in lin_keys:
            orig = dec.ram_dense[k]
            nb = orig.numel() * orig.element_size()
            dst = arena_u8[off : off + nb].view(torch.bfloat16).view(orig.shape)
            dst.copy_(orig)
            assert torch.equal(dst, orig)
            dec.ram_dense[k] = dst
            off += ((nb + align - 1) // align) * align
        del orig
        gc.collect()
        preproc_extra["arena_mib"] = padded_bytes / (1024 ** 2)
    elif layout == "L2_transposed_kn":
        lin_mode = "mm_kn"
        for k in lin_keys:
            orig = dec.ram_dense[k]
            w_kn = orig.t().contiguous()
            assert torch.equal(w_kn.t(), orig)
            dec.ram_dense[k] = w_kn
        del orig
        gc.collect()
    elif layout in ("L3_mkldnn_bs1", "L3b_mkldnn_bsNone"):
        lin_mode = "mkldnn"
        bs = 1 if layout == "L3_mkldnn_bs1" else None
        for k in lin_keys:
            orig = dec.ram_dense[k]
            dec.ram_dense[k] = torch.ops.mkldnn._reorder_linear_weight(orig, batch_size=bs)
        del orig
        gc.collect()
    elif layout == "L4_paired_w1_w3_views":
        # Paired contiguous [w1; w3] storage per layer; separate F.linear on zero-copy views
        for lid in range(4):
            p = f"audio_decoder_mtp_shared.layers.{lid}.transformer_layer.feed_forward"
            w1_o = dec.ram_dense[f"{p}.w1.weight"]
            w3_o = dec.ram_dense[f"{p}.w3.weight"]
            w13 = torch.cat([w1_o, w3_o], dim=0).contiguous()
            dec.ram_dense[f"{p}.w1.weight"] = w13[:6144]
            dec.ram_dense[f"{p}.w3.weight"] = w13[6144:]
        for r in range(9):
            p = f"audio_decoder_mtp.layers.{r}.transformer_layer.feed_forward"
            w1_o = dec.ram_dense[f"{p}.w1.weight"]
            w3_o = dec.ram_dense[f"{p}.w3.weight"]
            w13 = torch.cat([w1_o, w3_o], dim=0).contiguous()
            dec.ram_dense[f"{p}.w1.weight"] = w13[:6144]
            dec.ram_dense[f"{p}.w3.weight"] = w13[6144:]
        del w1_o, w3_o
        gc.collect()
    else:
        raise ValueError(layout)

    prep_s = time.perf_counter() - t_prep0
    rss_after_prep = proc.memory_info().rss / (1024 ** 2)
    thp_after_kib = read_smaps_thp_kib()

    def lin_fn(x: torch.Tensor, key: str) -> torch.Tensor:
        w = dec.ram_dense[key]
        if lin_mode == "linear_nk":
            return F.linear(x, w)
        if lin_mode == "mm_kn":
            return torch.mm(x, w)
        return torch.ops.mkldnn._linear_pointwise(x, w, None, "none", [], "")

    def custom_run_tower_layer(layer_idx, prefix, emb_key, hidden_states, code_ids, label_is_semantic, shared_input, positions, tower_kv):
        eps = dec.eps
        seq_len = hidden_states.shape[0]
        tok_emb_w = dec._get_dense_cpu(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)
        mixed = lin_fn(
            torch.cat(
                [
                    rms_norm_zero_centered(emb, dec._get_dense_cpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, dec._get_dense_cpu(f"{prefix}.hnorm.weight"), eps),
                ],
                dim=-1,
            ),
            f"{prefix}.eh_proj.weight",
        )
        normed_in = rms_norm_zero_centered(mixed, dec._get_dense_cpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        n_head, n_kv, hd = dec.n_head, dec.n_kv, dec.head_dim
        q_w_dim, kv_w_dim = n_head * hd, n_kv * hd
        q, gate, k, v = lin_fn(normed_in, f"{prefix}.transformer_layer.attention.wqkv.weight").split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), dec._get_dense_cpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = dec._tower_rope(positions)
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
        attn_out = lin_fn(attended * torch.sigmoid(gate), f"{prefix}.transformer_layer.attention.wo.weight")

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, dec._get_dense_cpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        res2 = res1 + lin_fn(
            F.silu(lin_fn(ffn_in, f"{prefix}.transformer_layer.feed_forward.w1.weight"))
            * lin_fn(ffn_in, f"{prefix}.transformer_layer.feed_forward.w3.weight"),
            f"{prefix}.transformer_layer.feed_forward.w2.weight",
        )
        return rms_norm_zero_centered(res2, dec._get_dense_cpu(f"{prefix}.final_layernorm.weight"), eps)

    dec._run_tower_layer = custom_run_tower_layer

    def custom_decode_cpu_tower(hidden_state, pos_int, input_frame, main_tok, tower_kv, temperature=0.0, top_k=1, top_p=1.0, record_golden=False):
        from src.inference import CODEBOOK_TOP_K, sample_top_k_top_p
        pos = torch.tensor([pos_int], dtype=torch.int64, device="cpu")
        cb0_d = (main_tok - dec.semantic_start_id).clamp(0, dec.codebook_size - 1)
        label_is_sem = dec._is_semantic(main_tok)
        sh_in = dec._shared_input(input_frame)
        h = hidden_state
        shared_hs = []
        for i in range(dec.n_shared):
            h = dec._run_tower_layer(i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", h, cb0_d, label_is_sem, sh_in if i == 0 else None, pos, tower_kv)
            if record_golden:
                shared_hs.append(h.clone())
        codes = [cb0_d]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        mtp_hs, mtp_logits = [], []
        for r in range(dec.num_codebooks - 1):
            h = dec._run_tower_layer(dec.n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", h, codes[-1], label_is_sem, None, pos, tower_kv)
            cb_logits = lin_fn(h, f"audio_decoder_mtp.heads.{r}.weight")
            if record_golden:
                mtp_hs.append(h.clone())
                mtp_logits.append(cb_logits.clone())
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
        out_f = torch.stack([main_tok, *codes], dim=-1)
        if record_golden:
            return out_f, {"shared_hs": shared_hs, "mtp_hs": mtp_hs, "mtp_logits": mtp_logits}
        return out_f

    dec.decode_cpu_tower = custom_decode_cpu_tower
    prep_info = {
        "prep_s": prep_s,
        "rss_before_load_mib": rss_before_load,
        "rss_after_load_mib": rss_after_load,
        "rss_after_prep_mib": rss_after_prep,
        "prep_rss_delta_mib": rss_after_prep - rss_after_load,
        "thp_before_kib": thp_before_kib,
        "thp_after_kib": thp_after_kib,
        **preproc_extra,
    }
    return dec, lin_fn, prep_info, arena_holder


def run_worker(layout: str, round_idx: int) -> dict:
    apply_candidate_a_runtime()
    dec, lin_fn, prep_info, _holder = build_layout_executor(layout)
    trace = torch.load(EXP11_DIR / "exp11_greedy_trace.pt", map_location="cpu", weights_only=True)
    golden = torch.load(EXP11_DIR / "exp11_standalone_golden.pt", map_location="cpu", weights_only=True)
    prefill_args = trace["prefill_args"]
    steps = trace["trace_steps"]

    # 1. Exact 27-step standalone parity + tensor error metrics
    kv0: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv0,
    )
    exact_tokens = 0
    total_tokens = 0
    golden_map = {g["step"]: g for g in golden["golden_steps"]}
    err_accum = {k: {"diffs": [], "ref_norms": [], "cos": []} for k in ("shared_hs", "mtp_hs", "mtp_logits")}

    for k, st in enumerate(steps):
        mt = st["expected_out_frame"][:, 0]
        rec_g = k in golden_map
        res = dec.decode_cpu_tower(
            st["hidden_state"], st["pos_int"], st["input_frame"], mt, kv0,
            temperature=0.0, top_k=1, top_p=1.0, record_golden=rec_g,
        )
        if rec_g:
            out_f, gc_d = res
            gr = golden_map[k]
            for key_n in ("shared_hs", "mtp_hs", "mtp_logits"):
                for a, b in zip(gc_d[key_n], gr[key_n]):
                    af, bf = a.float(), b.float()
                    err_accum[key_n]["diffs"].append((af - bf).abs())
                    err_accum[key_n]["ref_norms"].append(bf)
                    err_accum[key_n]["cos"].append(float(F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()))
        else:
            out_f = res
        exact_tokens += int((out_f == st["expected_out_frame"]).sum().item())
        total_tokens += int(out_f.numel())

    parity_metrics = {}
    for key_n in ("shared_hs", "mtp_hs", "mtp_logits"):
        d_all = torch.cat([x.flatten() for x in err_accum[key_n]["diffs"]])
        r_all = torch.cat([x.flatten() for x in err_accum[key_n]["ref_norms"]])
        parity_metrics[key_n] = {
            "max_abs_diff": float(d_all.max().item()),
            "mean_abs_diff": float(d_all.mean().item()),
            "rel_l2": float(torch.linalg.norm(d_all) / max(1e-12, float(torch.linalg.norm(r_all)))),
            "min_cos_sim": float(min(err_accum[key_n]["cos"])),
        }

    # 2. Isolated representative GEMVs using actual layer-0 weights in current layout
    rep_shapes = [
        ("wqkv_9216x2048", "audio_decoder_mtp_shared.layers.0.transformer_layer.attention.wqkv.weight", 1, 2048),
        ("w1_6144x2048", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w1.weight", 1, 2048),
        ("w3_6144x2048", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w3.weight", 1, 2048),
        ("w2_2048x6144", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w2.weight", 1, 6144),
        ("eh_2048x4096", "audio_decoder_mtp_shared.layers.0.eh_proj.weight", 1, 4096),
        ("head_4096x2048", "audio_decoder_mtp.heads.0.weight", 1, 2048),
        ("prefill_w1_S23", "audio_decoder_mtp_shared.layers.0.transformer_layer.feed_forward.w1.weight", 23, 2048),
    ]
    gemv_bench = {}
    for tag, w_key, s_len, in_k in rep_shapes:
        x_in = torch.randn(s_len, in_k, dtype=torch.bfloat16)
        for _ in range(20):
            _ = lin_fn(x_in, w_key)
        ts = []
        for _ in range(120):
            t0 = time.perf_counter()
            _ = lin_fn(x_in, w_key)
            ts.append((time.perf_counter() - t0) * 1000.0)
        gemv_bench[tag] = stats_summary(ts)

    # 3. Full AudioDecoder Trajectory Benchmark (1 warmup + 4 timed 26-frame trajectories = 104 frames)
    def copy_kv(src: dict) -> dict:
        return {k: (v[0].clone(), v[1].clone()) for k, v in src.items()}

    kv_post_prefill: dict = {}
    dec.prefill_tower(
        prefill_args["hidden_states"], prefill_args["positions"],
        prefill_args["input_frames"], prefill_args["next_frames"], kv_post_prefill,
    )
    dec.decode_cpu_tower(
        steps[0]["hidden_state"], steps[0]["pos_int"], steps[0]["input_frame"],
        steps[0]["expected_out_frame"][:, 0], kv_post_prefill,
    )
    ar_steps = steps[1:]

    kv_w = copy_kv(kv_post_prefill)
    for st in ar_steps:
        dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_w)

    raw_traj_ms = []
    traj_run_means = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    ctxt0 = read_proc_status_ctxt()
    cpu0 = read_proc_stat_cpu()
    t0_all = time.perf_counter()
    for _ in range(4):
        kv_r = copy_kv(kv_post_prefill)
        rms = []
        for st in ar_steps:
            t0 = time.perf_counter()
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_r)
            dt = (time.perf_counter() - t0) * 1000.0
            raw_traj_ms.append(dt)
            rms.append(dt)
        traj_run_means.append(float(np.mean(rms)))
    t1_all = time.perf_counter()
    cpu1 = read_proc_stat_cpu()
    ctxt1 = read_proc_status_ctxt()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    rss_end = psutil.Process().memory_info().rss / (1024 ** 2)
    tot_j = max(1, cpu1[0] - cpu0[0])
    host_cpu_busy = (cpu1[1] - cpu0[1]) * 100.0 / tot_j
    proc_cpu_util = (((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / max(1e-9, t1_all - t0_all)) * 100.0

    # Torch profiler on 1 trajectory (26 frames) checking temp allocs & hidden copies
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        kv_p = copy_kv(kv_post_prefill)
        for st in ar_steps:
            dec.decode_cpu_tower(st["hidden_state"], st["pos_int"], st["input_frame"], st["expected_out_frame"][:, 0], kv_p)
    kavgs = prof.key_averages()
    temp_alloc_mib_f = sum(max(0, e.self_cpu_memory_usage) for e in kavgs) / (len(ar_steps) * 1024.0 ** 2)
    top_ops = [
        {
            "op": e.key,
            "count_per_f": round(e.count / len(ar_steps), 1),
            "self_ms_per_f": round(e.self_cpu_time_total / (len(ar_steps) * 1000.0), 3),
            "mem_kib_per_f": round(e.self_cpu_memory_usage / (len(ar_steps) * 1024.0), 1),
        }
        for e in sorted(kavgs, key=lambda x: x.self_cpu_time_total, reverse=True)[:8]
    ]

    return {
        "layout": layout,
        "round_idx": round_idx,
        "preprocessing_and_mem": {**prep_info, "rss_end_mib": rss_end},
        "correctness": {
            "exact_tokens": exact_tokens,
            "total_tokens": total_tokens,
            "bit_exact": (
                exact_tokens == total_tokens
                and parity_metrics["shared_hs"]["max_abs_diff"] == 0.0
                and parity_metrics["mtp_hs"]["max_abs_diff"] == 0.0
                and parity_metrics["mtp_logits"]["max_abs_diff"] == 0.0
            ),
            **parity_metrics,
        },
        "isolated_gemvs": gemv_bench,
        "trajectory_ms": stats_summary(raw_traj_ms),
        "traj_run_means_ms": traj_run_means,
        "profiler": {
            "temp_alloc_mib_per_frame": temp_alloc_mib_f,
            "aten_calls_per_frame": sum(e.count for e in kavgs) / len(ar_steps),
            "top_ops": top_ops,
        },
        "system": {
            "host_cpu_busy_pct": host_cpu_busy,
            "proc_cpu_util_pct": proc_cpu_util,
            "other_host_cores": (host_cpu_busy / 100.0) * 8.0 - (proc_cpu_util / 100.0),
            "nonvoluntary_csw": int(ctxt1["nonvoluntary"] - ctxt0["nonvoluntary"]),
            "minor_faults": int(ru1.ru_minflt - ru0.ru_minflt),
            "major_faults": int(ru1.ru_majflt - ru0.ru_majflt),
            "mean_cpu_mhz_end": float(np.mean(read_cpu_freqs_mhz())),
        },
        "raw_traj_ms": raw_traj_ms,
    }


def spawn_child(mode: str, extra: list[str], out_json: Path) -> dict:
    env = os.environ.copy()
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES",
        "GOMP_SPINCOUNT", "GOMP_CPU_AFFINITY",
    ]:
        env.pop(k, None)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    subprocess.run([sys.executable, __file__, "--mode", mode, "--out-json", str(out_json), *extra], env=env, check=True)
    return json.loads(out_json.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["audit", "worker", "suite"], required=True)
    p.add_argument("--layout", type=str, default="L0_ref")
    p.add_argument("--round-idx", type=int, default=1)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    EXP11_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = EXP11_DIR / "candB_runs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "audit":
        res = run_audit()
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "worker":
        res = run_worker(args.layout, args.round_idx)
        args.out_json.write_text(json.dumps(res, indent=2))
        return

    if args.mode == "suite":
        print("=== [1/2] Candidate B Weight & Kernel Audit ===", flush=True)
        audit_res = spawn_child("audit", [], tmp_dir / "candB_audit.json")
        print(
            f"  Linears: {audit_res['linear_count']} ({audit_res['total_mib']:.2f} MiB), "
            f"64B={audit_res['aligned_64_count']}/87, 4KiB={audit_res['aligned_4096_count']}/87, "
            f"2MiB={audit_res['aligned_2m_count']}/87, gaps={audit_res['non_zero_vaddr_gaps_count']}/86",
            flush=True,
        )

        # 2 mirrored rounds across the 6 primary layouts (+ L3b_mkldnn_bsNone in R1)
        layouts_r1 = [
            "L0_ref", "L1_arena_4k", "L1b_arena_thp",
            "L2_transposed_kn", "L3_mkldnn_bs1", "L3b_mkldnn_bsNone", "L4_paired_w1_w3_views",
        ]
        layouts_r2 = [
            "L4_paired_w1_w3_views", "L3_mkldnn_bs1", "L2_transposed_kn",
            "L1b_arena_thp", "L1_arena_4k", "L0_ref",
        ]
        schedule = [(1, l) for l in layouts_r1] + [(2, l) for l in layouts_r2]

        print(f"\n=== [2/2] Candidate B Layout Suite ({len(schedule)} isolated subprocesses) ===", flush=True)
        runs = []
        by_layout: dict[str, list[dict]] = {}
        for idx, (ri, lay) in enumerate(schedule):
            res = spawn_child("worker", ["--layout", lay, "--round-idx", str(ri)], tmp_dir / f"{lay}_r{ri}.json")
            runs.append(res)
            by_layout.setdefault(lay, []).append(res)
            t = res["trajectory_ms"]
            pm = res["preprocessing_and_mem"]
            c = res["correctness"]
            print(
                f"  [{idx+1}/{len(schedule)}] {lay:22s} r{ri} | prep={pm['prep_s']:.2f}s rss={pm['rss_end_mib']:.0f}MiB thp={pm['thp_after_kib']}KiB | "
                f"traj mean={t['mean']:6.2f} med={t['median']:6.2f} p95={t['p95']:6.2f} min={t['min']:5.2f} | "
                f"other={res['system']['other_host_cores']:4.2f}c | exact={c['exact_tokens']}/{c['total_tokens']} "
                f"bit={c['bit_exact']} log_max={c['mtp_logits']['max_abs_diff']:.5f}",
                flush=True,
            )
            if idx + 1 < len(schedule):
                time.sleep(1.5)

        pooled = {}
        for lay, rs in by_layout.items():
            raw_t = [x for r in rs for x in r["raw_traj_ms"]]
            pooled[lay] = {
                "runs": len(rs),
                "pooled_traj_ms": stats_summary(raw_t),
                "prep_s_mean": float(np.mean([r["preprocessing_and_mem"]["prep_s"] for r in rs])),
                "rss_end_mib_mean": float(np.mean([r["preprocessing_and_mem"]["rss_end_mib"] for r in rs])),
                "thp_after_kib_mean": float(np.mean([r["preprocessing_and_mem"]["thp_after_kib"] for r in rs])),
                "other_host_cores_mean": float(np.mean([r["system"]["other_host_cores"] for r in rs])),
                "exact_tokens": rs[0]["correctness"]["exact_tokens"],
                "total_tokens": rs[0]["correctness"]["total_tokens"],
                "bit_exact": rs[0]["correctness"]["bit_exact"],
                "max_abs_shared_hs": rs[0]["correctness"]["shared_hs"]["max_abs_diff"],
                "max_abs_mtp_hs": rs[0]["correctness"]["mtp_hs"]["max_abs_diff"],
                "max_abs_mtp_logits": rs[0]["correctness"]["mtp_logits"]["max_abs_diff"],
            }

        out_all = EXP11_DIR / "exp11_cand_b_investigation.json"
        out_all.write_text(json.dumps({
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "audit": audit_res,
            "pooled": pooled,
            "runs": runs,
        }, indent=2))
        print(f"\nSaved -> {out_all}", flush=True)


if __name__ == "__main__":
    main()
