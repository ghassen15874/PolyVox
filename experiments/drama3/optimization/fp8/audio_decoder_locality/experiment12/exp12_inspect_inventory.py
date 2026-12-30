"""Experiment 12 — Strictly Read-Only Checkpoint & VRAM Inventory Diagnostic.

Reads safetensors headers (metadata only, zero tensor data loaded for backbone),
`models/drama-3/config.json`, existing Experiment 4B/5/6/8/9/11 JSON telemetry,
and idle CUDA device properties (`torch.cuda.mem_get_info` + context init)
to compute exact byte-accurate VRAM budgets and AudioDecoder placement models.

Does NOT modify any source file, checkpoint, baseline, or accepted engine,
and does NOT run inference or generation benchmarks.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
MODEL_DIR = REPO_ROOT / "models" / "drama-3"
EXP11_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment11"
EXP12_DIR = REPO_ROOT / "experiments" / "optimization" / "audio_decoder_locality" / "experiment12"

DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F8_E4M3": 1,
    "I64": 8,
    "I32": 4,
    "BOOL": 1,
    "U8": 1,
}


def read_safetensors_headers(model_dir: Path) -> dict[str, dict]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    headers: dict[str, dict] = {}
    for shard in shards:
        with open(model_dir / shard, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = v["data_offsets"]
            headers[k] = {
                "shard": shard,
                "dtype": v["dtype"],
                "shape": v["shape"],
                "bytes": int(off1 - off0),
            }
    return headers


def main() -> None:
    EXP12_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((MODEL_DIR / "config.json").read_text())
    headers = read_safetensors_headers(MODEL_DIR)
    exp11_base = json.loads((EXP11_DIR / "experiment11_baseline.json").read_text())
    exp6_audit = json.loads((REPO_ROOT / "experiments/optimization/data_movement/experiment6/exp6_audit_results.json").read_text())
    exp5 = json.loads((REPO_ROOT / "experiments/optimization/data_movement/exp5_measurements.json").read_text())
    exp8 = json.loads((REPO_ROOT / "experiments/optimization/audio_decoder/exp8_measurements.json").read_text())
    exp9 = json.loads((REPO_ROOT / "experiments/optimization/dac_loading/exp9_measurements.json").read_text())

    # 1. Idle GPU + minimal CUDA context measurement (without loading any model)
    props = torch.cuda.get_device_properties(0)
    free_before_b, total_b = torch.cuda.mem_get_info(0)
    # Trigger PyTorch CUDA context creation with a 4-byte tensor
    _t = torch.empty(1, dtype=torch.float32, device="cuda:0")
    torch.cuda.synchronize(0)
    free_after_ctx_b, _ = torch.cuda.mem_get_info(0)
    py_alloc_b = torch.cuda.memory_allocated(0)
    py_res_b = torch.cuda.memory_reserved(0)
    del _t

    cuda_info = {
        "device_name": torch.cuda.get_device_name(0),
        "total_memory_bytes": int(total_b),
        "total_memory_mib": total_b / (1024 ** 2),
        "idle_free_before_pytorch_ctx_mib": free_before_b / (1024 ** 2),
        "non_pytorch_display_used_mib": (total_b - free_before_b) / (1024 ** 2),
        "free_after_pytorch_ctx_mib": free_after_ctx_b / (1024 ** 2),
        "pytorch_cuda_context_overhead_mib": (free_before_b - free_after_ctx_b - py_res_b) / (1024 ** 2),
        "hard_vram_reserved_limit_mib": 3788.8,
        "pcie_isolated_3mib_gbps": exp5["pass3_microbenchmarks"]["pcie_h2d_effective_gbps"],
        "pcie_live_decode_c_audit_mean_dma_ms": exp6_audit["C_audit"]["decode"]["copy_dma_per_transfer_ms"]["mean"],
        "pcie_live_decode_c_audit_gbps": (3_146_496 / 1e9) / (exp6_audit["C_audit"]["decode"]["copy_dma_per_transfer_ms"]["mean"] / 1000.0),
    }

    # 2. Backbone checkpoint & GPU-resident budget breakdown
    # Match exact CandidateCEngine / DirectAsyncDrama3Engine GPU-resident tensors:
    # - 40 dense backbone layers (excluding `.mlp.experts.` and `embed_tokens` and `lm_head`)
    # - `audio_decoder.codebook_embeddings.weight` GPU copy (160 MiB)
    # - `lm_head_cand` subset (`candidate_ids` rows from lm_head.weight)
    eos_id = int(config["eos_token_id"])
    sem_s = int(config["semantic_start_token_id"])
    sem_e = int(config["semantic_end_token_id"])
    cand_count = len(sorted({eos_id, *range(sem_s, sem_e + 1)}))
    lm_head_cols = headers["lm_head.weight"]["shape"][1]
    lm_head_cand_bytes = cand_count * lm_head_cols * DTYPE_BYTES[headers["lm_head.weight"]["dtype"]]

    bb_dense_bytes = 0
    bb_dense_count = 0
    bb_expert_bytes = 0
    bb_expert_count = 0
    bb_layer_dense_bytes = defaultdict(int)
    bb_layer_dense_nonproj_bytes = defaultdict(int)

    for k, info in headers.items():
        if k.startswith("audio_decoder"):
            continue
        if k == "lm_head.weight" or k == "model.language_model.embed_tokens.weight":
            continue
        if ".mlp.experts." in k:
            bb_expert_bytes += info["bytes"]
            bb_expert_count += 1
        else:
            bb_dense_bytes += info["bytes"]
            bb_dense_count += 1
            if k.startswith("model.language_model.layers."):
                lid = int(k.split(".")[3])
                bb_layer_dense_bytes[lid] += info["bytes"]
                if k.endswith("norm.weight") or "A_log" in k or "dt_bias" in k or "conv1d" in k:
                    bb_layer_dense_nonproj_bytes[lid] += info["bytes"]

    tc = config["text_config"]
    n_bb_layers = int(tc["num_hidden_layers"])
    # Drama3State sizes for B=1, S_max~52 (hello) or 114 (long90)
    n_lin = sum(1 for t in tc["layer_types"] if t == "linear_attention")
    n_full = sum(1 for t in tc["layer_types"] if t == "full_attention")
    head_v = int(tc["linear_num_value_heads"])
    k_dim = int(tc["linear_key_head_dim"])
    v_dim = int(tc["linear_value_head_dim"])
    conv_dim = int(tc["linear_num_key_heads"]) * k_dim * 2 + head_v * v_dim
    conv_k = int(tc["linear_conv_kernel_dim"])
    # recurrent state [1, head_v, k_dim, v_dim] fp32 + conv [1, conv_dim, conv_k] bf16 per linear layer
    rec_bytes = n_lin * (head_v * k_dim * v_dim * 4 + conv_dim * conv_k * 2)
    kv_hd = int(tc["head_dim"])
    kv_nkv = int(tc["num_key_value_heads"])

    def bb_kv_bytes(seq_len: int) -> int:
        return n_full * 2 * (1 * kv_nkv * seq_len * kv_hd * 2)

    expert_total_bytes = 3_146_496
    gpu_pingpong_bytes = 2 * expert_total_bytes
    exp_slots_bytes = int(tc["num_experts_per_tok"]) * int(tc["hidden_size"]) * 2

    backbone_budget = {
        "dense_40_layers_plus_norm": {"count": bb_dense_count, "bytes": bb_dense_bytes, "mib": bb_dense_bytes / (1024 ** 2)},
        "codebook_embeddings_gpu": {"bytes": headers["audio_decoder.codebook_embeddings.weight"]["bytes"], "mib": headers["audio_decoder.codebook_embeddings.weight"]["bytes"] / (1024 ** 2)},
        "lm_head_cand_subset": {"rows": cand_count, "bytes": lm_head_cand_bytes, "mib": lm_head_cand_bytes / (1024 ** 2)},
        "routed_experts_total_on_disk": {"count": bb_expert_count, "bytes": bb_expert_bytes, "mib": bb_expert_bytes / (1024 ** 2)},
        "expert_lfu_cache_cap160": {"bytes": 160 * expert_total_bytes, "mib": (160 * expert_total_bytes) / (1024 ** 2)},
        "gpu_pingpong_slots_2x": {"bytes": gpu_pingpong_bytes, "mib": gpu_pingpong_bytes / (1024 ** 2)},
        "exp_slots_buf": {"bytes": exp_slots_bytes, "mib": exp_slots_bytes / (1024 ** 2)},
        "backbone_recurrent_state": {"linear_layers": n_lin, "full_attn_layers": n_full, "bytes": rec_bytes, "mib": rec_bytes / (1024 ** 2)},
        "backbone_kv_cache_S52_mib": bb_kv_bytes(52) / (1024 ** 2),
        "backbone_kv_cache_S114_mib": bb_kv_bytes(114) / (1024 ** 2),
        "measured_e2e_vram": {
            "init_alloc_mib": exp11_base["e2e_runs"][0]["init_alloc_mib"],
            "init_res_mib": exp11_base["e2e_runs"][0]["init_res_mib"],
            "ctrl_none_cap0_alloc_mib": 2995.1,
            "ctrl_none_cap0_res_mib": 3030.0,
            "accepted_exp6_c_audit_steady_alloc_mib": exp6_audit["C_audit"]["memory_summary"]["peak_gpu_allocated_mib"],
            "accepted_exp6_c_audit_max_alloc_mib": exp6_audit["C_audit"]["memory_summary"]["peak_gpu_max_allocated_mib"],
            "accepted_exp6_c_audit_reserved_mib": exp6_audit["C_audit"]["memory_summary"]["peak_gpu_reserved_mib"],
            "dac_exp9_post_load_alloc_mib": exp9["benchmarks"]["warm_pair"]["exp9_r1"]["vram_load_alloc_mib"] if "warm_pair" in exp9["benchmarks"] else 1280.20,
            "dac_exp9_peak_alloc_mib": 1431.74,
            "dac_exp9_peak_reserved_mib": 1480.0,
        },
    }

    # 3. Complete AudioDecoder 192-tensor inventory (cross-check audit tensors vs safetensors headers)
    ad_headers = {k: v for k, v in headers.items() if k.startswith("audio_decoder")}
    ad_audit = {r["name"]: r for r in exp11_base["audit"]["tensors"]}
    assert len(ad_headers) == 192 and len(ad_audit) == 192
    for k, h in ad_headers.items():
        assert h["bytes"] == ad_audit[k]["bytes"] and h["shape"] == ad_audit[k]["shape"]

    def is_linear_weight(name: str) -> bool:
        return any(s in name for s in (".eh_proj.", ".wqkv.", ".wo.", ".feed_forward.", ".heads."))

    tensor_inventory = []
    layer_groups = []

    # Global embedding
    ge_name = "audio_decoder.codebook_embeddings.weight"
    ge = ad_headers[ge_name]
    tensor_inventory.append({
        "group": "global_codebook_embedding",
        "layer_order": -1,
        "name": ge_name,
        "shape": ge["shape"],
        "dtype": ge["dtype"],
        "bytes": ge["bytes"],
        "mib": ge["bytes"] / (1024 ** 2),
        "category": "embedding_sparse",
        "is_linear": False,
        "every_frame_touch": "Sparse F.embedding_bag (6 rows = 24 KiB/f); already duplicated on GPU in CandidateCEngine",
        "resident_across_frames": True,
        "depends_on": [],
    })
    layer_groups.append({
        "group": "global_codebook_embedding",
        "layer_order": -1,
        "tensor_count": 1,
        "total_bytes": ge["bytes"],
        "total_mib": ge["bytes"] / (1024 ** 2),
        "linear_bytes": 0,
        "linear_mib": 0.0,
        "embedding_bytes": ge["bytes"],
        "norm_bytes": 0,
        "depends_on": "input_frame (prior frame or prompt)",
        "emits": "shared_input for shared.layers.0",
    })

    # 4 Shared enrichment layers + 9 MTP layers + 9 MTP heads
    suffix_order = [
        ("semantic_embedding.weight", "embedding_sparse", False, "Sparse 1 row (4 KiB/f)"),
        ("codebook_embedding.weight", "embedding_sparse", False, "Sparse 1 row (4 KiB/f)"),
        ("enorm.weight", "rmsnorm", False, "Dense vector (4 KiB/f)"),
        ("hnorm.weight", "rmsnorm", False, "Dense vector (4 KiB/f)"),
        ("eh_proj.weight", "linear", True, "Dense 100% GEMV scan every frame"),
        ("transformer_layer.attention_norm.weight", "rmsnorm", False, "Dense vector (4 KiB/f)"),
        ("transformer_layer.attention.wqkv.weight", "linear", True, "Dense 100% GEMV scan every frame"),
        ("transformer_layer.attention.q_norm.weight", "rmsnorm", False, "Dense vector (512 B/f)"),
        ("transformer_layer.attention.k_norm.weight", "rmsnorm", False, "Dense vector (512 B/f)"),
        ("transformer_layer.attention.wo.weight", "linear", True, "Dense 100% GEMV scan every frame"),
        ("transformer_layer.ffn_norm.weight", "rmsnorm", False, "Dense vector (4 KiB/f)"),
        ("transformer_layer.feed_forward.w1.weight", "linear", True, "Dense 100% GEMV scan every frame"),
        ("transformer_layer.feed_forward.w3.weight", "linear", True, "Dense 100% GEMV scan every frame"),
        ("transformer_layer.feed_forward.w2.weight", "linear", True, "Dense 100% GEMV scan every frame"),
        ("final_layernorm.weight", "rmsnorm", False, "Dense vector (4 KiB/f)"),
    ]

    for i in range(4):
        prefix = f"audio_decoder_mtp_shared.layers.{i}"
        tot_b = lin_b = emb_b = norm_b = 0
        cnt = 0
        for sfx, cat, is_lin, touch in suffix_order:
            k = f"{prefix}.{sfx}"
            if k not in ad_headers:
                continue
            info = ad_headers[k]
            cnt += 1
            tot_b += info["bytes"]
            if cat == "linear":
                lin_b += info["bytes"]
            elif cat == "embedding_sparse":
                emb_b += info["bytes"]
            else:
                norm_b += info["bytes"]
            tensor_inventory.append({
                "group": prefix,
                "layer_order": i,
                "name": k,
                "shape": info["shape"],
                "dtype": info["dtype"],
                "bytes": info["bytes"],
                "mib": info["bytes"] / (1024 ** 2),
                "category": cat,
                "is_linear": is_lin,
                "every_frame_touch": touch,
                "resident_across_frames": True,
                "depends_on": [f"audio_decoder_mtp_shared.layers.{i-1}"] if i > 0 else ["backbone_h", "cb0", "shared_input"],
            })
        layer_groups.append({
            "group": prefix,
            "layer_order": i,
            "tensor_count": cnt,
            "total_bytes": tot_b,
            "total_mib": tot_b / (1024 ** 2),
            "linear_bytes": lin_b,
            "linear_mib": lin_b / (1024 ** 2),
            "embedding_bytes": emb_b,
            "norm_bytes": norm_b,
            "depends_on": f"shared.layers.{i-1}" if i > 0 else "Backbone hidden_state + cb0 + shared_input",
            "emits": f"h_shared_{i} + state.tower_kv[{i}]",
        })

    for r in range(9):
        prefix = f"audio_decoder_mtp.layers.{r}"
        tot_b = lin_b = emb_b = norm_b = 0
        cnt = 0
        for sfx, cat, is_lin, touch in suffix_order:
            k = f"{prefix}.{sfx}"
            if k not in ad_headers:
                continue
            info = ad_headers[k]
            cnt += 1
            tot_b += info["bytes"]
            if cat == "linear":
                lin_b += info["bytes"]
            elif cat == "embedding_sparse":
                emb_b += info["bytes"]
            else:
                norm_b += info["bytes"]
            tensor_inventory.append({
                "group": prefix,
                "layer_order": 4 + r,
                "name": k,
                "shape": info["shape"],
                "dtype": info["dtype"],
                "bytes": info["bytes"],
                "mib": info["bytes"] / (1024 ** 2),
                "category": cat,
                "is_linear": is_lin,
                "every_frame_touch": touch,
                "resident_across_frames": True,
                "depends_on": [f"audio_decoder_mtp.layers.{r-1}", f"audio_decoder_mtp.heads.{r-1}"] if r > 0 else ["audio_decoder_mtp_shared.layers.3", "cb0"],
            })
        layer_groups.append({
            "group": prefix,
            "layer_order": 4 + r,
            "tensor_count": cnt,
            "total_bytes": tot_b,
            "total_mib": tot_b / (1024 ** 2),
            "linear_bytes": lin_b,
            "linear_mib": lin_b / (1024 ** 2),
            "embedding_bytes": emb_b,
            "norm_bytes": norm_b,
            "depends_on": f"mtp.layers.{r-1} h + sample(heads.{r-1})" if r > 0 else "shared.layers.3 h + cb0",
            "emits": f"h_mtp_{r} + state.tower_kv[{4+r}] -> heads.{r}",
        })

        hk = f"audio_decoder_mtp.heads.{r}.weight"
        hinfo = ad_headers[hk]
        tensor_inventory.append({
            "group": "audio_decoder_mtp.heads",
            "layer_order": 4 + r,
            "name": hk,
            "shape": hinfo["shape"],
            "dtype": hinfo["dtype"],
            "bytes": hinfo["bytes"],
            "mib": hinfo["bytes"] / (1024 ** 2),
            "category": "linear_head",
            "is_linear": True,
            "every_frame_touch": "Dense 100% GEMV scan every frame (precedes codebook r+1 sample)",
            "resident_across_frames": True,
            "depends_on": [f"audio_decoder_mtp.layers.{r}"],
        })
        layer_groups.append({
            "group": f"audio_decoder_mtp.heads.{r}",
            "layer_order": 4 + r,
            "tensor_count": 1,
            "total_bytes": hinfo["bytes"],
            "total_mib": hinfo["bytes"] / (1024 ** 2),
            "linear_bytes": hinfo["bytes"],
            "linear_mib": hinfo["bytes"] / (1024 ** 2),
            "embedding_bytes": 0,
            "norm_bytes": 0,
            "depends_on": f"h_mtp_{r} (mtp.layers.{r})",
            "emits": f"cb_{r+1} token via sample_top_k_top_p",
        })

    # Totals verification
    tot_ad_b = sum(r["bytes"] for r in tensor_inventory)
    lin_ad_b = sum(r["bytes"] for r in tensor_inventory if r["is_linear"])
    emb_ad_b = sum(r["bytes"] for r in tensor_inventory if r["category"] == "embedding_sparse")
    norm_ad_b = sum(r["bytes"] for r in tensor_inventory if r["category"] == "rmsnorm")

    ad_totals = {
        "tensor_count": len(tensor_inventory),
        "total_bytes": tot_ad_b,
        "total_mib": tot_ad_b / (1024 ** 2),
        "linear_count": sum(1 for r in tensor_inventory if r["is_linear"]),
        "linear_bytes": lin_ad_b,
        "linear_mib": lin_ad_b / (1024 ** 2),
        "non_linear_count": sum(1 for r in tensor_inventory if not r["is_linear"]),
        "non_linear_bytes": tot_ad_b - lin_ad_b,
        "non_linear_mib": (tot_ad_b - lin_ad_b) / (1024 ** 2),
        "embedding_count": sum(1 for r in tensor_inventory if r["category"] == "embedding_sparse"),
        "embedding_bytes": emb_ad_b,
        "embedding_mib": emb_ad_b / (1024 ** 2),
        "norm_count": sum(1 for r in tensor_inventory if r["category"] == "rmsnorm"),
        "norm_bytes": norm_ad_b,
        "norm_mib": norm_ad_b / (1024 ** 2),
        "non_duplicated_cpu_only_mib": (tot_ad_b - ge["bytes"]) / (1024 ** 2),
    }

    # 4. Architecture budget & transfer lower bounds
    # Real VRAM numbers:
    # Total GPU physical memory: 3,897.5 MiB
    # Accepted Engine peak AR reserved: 3,512.0 MiB (alloc 3,475.2-3,477.1 MiB)
    # Hard safety guard: 3,788.8 MiB (leaving ~108.7 MiB for display/Xorg ~80 MiB + PyTorch CUDA ctx)
    guard_mib = 3788.8
    accepted_res_mib = 3512.0
    headroom_to_guard_mib = guard_mib - accepted_res_mib  # 276.8 MiB
    cache_pool_mib = (160 * expert_total_bytes) / (1024 ** 2)  # 480.08 MiB
    headroom_with_cache_disabled_mib = guard_mib - 3030.0  # 758.8 MiB (ctrl_none reserved 3,030 MiB)

    pcie_iso_gbps = cuda_info["pcie_isolated_3mib_gbps"]  # 2.9135 GB/s
    pcie_live_gbps = cuda_info["pcie_live_decode_c_audit_gbps"]  # ~2.626 GB/s (or 2.55 GB/s Exp5)
    pcie_exp5_live_gbps = 2.55

    # Per-frame transfer times for 1,964 MiB linear weights (Architecture E)
    ad_lin_gb_decimal = lin_ad_b / 1e9
    arch_e_h2d_iso_ms = (ad_lin_gb_decimal / pcie_iso_gbps) * 1000.0
    arch_e_h2d_live_ms = (ad_lin_gb_decimal / pcie_exp5_live_gbps) * 1000.0

    # Baseline AudioDecoder metrics:
    # Exp11 Candidate A E2E mean AD = 93.06 ms/f (best 79.75 ms/f); Exp11 Baseline = 103.11 ms/f; Exp11 Cand E control = 108.67 ms/f
    # Standalone floor = 61.8-62.5 ms/f (~86-93 ms/f mean)
    architectures = {
        "Baseline_CPU_AudioDecoder": {
            "vram_required_mib": 3512.0,
            "vram_deficit_mib": 0.0,
            "cpu_ram_ad_mib": 2332.27,
            "h2d_ad_mib_per_frame": 0.0,
            "ad_latency_ms": "61.8-62.5 ms floor; 86-93 ms standalone mean; 93.1-108.7 ms E2E",
            "feasible": True,
        },
        "Arch_A_Full_GPU_Residency": {
            "vram_added_all_192_mib": tot_ad_b / (1024 ** 2),
            "vram_added_minus_dup_emb_mib": (tot_ad_b - ge["bytes"]) / (1024 ** 2),
            "vram_added_linears_only_mib": lin_ad_b / (1024 ** 2),
            "total_vram_required_all_mib": accepted_res_mib + tot_ad_b / (1024 ** 2),
            "total_vram_required_minus_dup_emb_mib": accepted_res_mib + (tot_ad_b - ge["bytes"]) / (1024 ** 2),
            "deficit_vs_guard_full_mib": (accepted_res_mib + tot_ad_b / (1024 ** 2)) - guard_mib,
            "deficit_vs_guard_minus_dup_mib": (accepted_res_mib + (tot_ad_b - ge["bytes"]) / (1024 ** 2)) - guard_mib,
            "deficit_vs_physical_total_minus_dup_mib": (3475.24 + (tot_ad_b - ge["bytes"]) / (1024 ** 2)) - (total_b / (1024 ** 2)),
            "feasible": False,
        },
        "Arch_B_Partial_Persistent_GPU": {
            "safe_headroom_below_guard_mib": headroom_to_guard_mib,
            "option_b1_last_1_layer_plus_last_head_mib": 140.02 + 16.0,  # 156.02 MiB
            "option_b2_first_1_layer_plus_second_shared_mib": 2 * 140.02,  # 280.04 MiB (exceeds 276.8 guard!)
            "option_b3_all_9_mtp_heads_mib": 144.0,  # +18 GPU<->CPU sync barriers if MTP layers stay on CPU
            "max_transformer_layers_fitting_under_guard": 1,  # 140 MiB fits; 2x140=280 > 276.8 MiB; or 1 layer + 9 heads = 284 > 276.8
            "linear_bytes_moved_b1_pct": (156.0 / 1964.0) * 100.0,
            "estimated_cpu_ad_saved_b1_ms": 7.15,  # ~1 layer (6.5 ms) + 1 head (0.63 ms) minus GPU compute/sync ~1-2 ms -> ~5-6 ms
            "feasible_under_guard_b1": True,
            "e2e_pct_impact_b1": "< 1% (~5-6 ms out of 732-816 ms)",
        },
        "Arch_C_Displace_Expert_Cache": {
            "freed_vram_cap160_to_0_mib": cache_pool_mib,
            "total_vram_budget_below_guard_mib": headroom_with_cache_disabled_mib,
            "full_ad_deficit_even_at_cap0_mib": (3030.0 + (tot_ad_b - ge["bytes"]) / (1024 ** 2)) - guard_mib,
            "max_ad_layers_at_758mib": 5,  # 5 * 140 = 700 MiB (5 of 13 layers = 35.6% of linear bytes)
            "cpu_ad_layers_saved_est_ms": 5 * 6.55,  # ~32.8 ms CPU work removed
            "measured_backbone_penalty_cap0_long90_ms": 840.0 - 779.2,  # +60.8 ms/f (Step 4B report)
            "measured_backbone_penalty_cap0_hello_e2e_ms": 813.8 - 728.6,  # +85.2 ms/f (Step 4B report)
            "net_e2e_delta_est_ms": "+28 to +55 ms/f SLOWER",
            "feasible_net_win": False,
        },
        "Arch_D_Phase_Aware_Memory_Reuse": {
            "can_share_backbone_and_ad_across_decode": False,
            "can_share_ar_and_dac_across_phases": True,  # Already done via engine.close() before DAC!
            "prefill_vs_decode_temp_activation_delta_mib": exp6_audit["C_audit"]["memory_summary"]["peak_gpu_max_allocated_mib"] - exp6_audit["C_audit"]["memory_summary"]["peak_gpu_allocated_mib"],
            "feasible": False,
        },
        "Arch_E_PCIE_Streaming_Hybrid": {
            "h2d_bytes_per_frame_linears": lin_ad_b,
            "h2d_mib_per_frame_linears": lin_ad_b / (1024 ** 2),
            "transfer_lower_bound_isolated_2_914gbps_ms": arch_e_h2d_iso_ms,
            "transfer_lower_bound_live_2_55gbps_ms": arch_e_h2d_live_ms,
            "vs_cpu_ad_floor_ratio_live": arch_e_h2d_live_ms / 62.0,
            "vs_cpu_ad_e2e_ratio_live": arch_e_h2d_live_ms / 95.0,
            "pinned_host_ram_needed_mib": lin_ad_b / (1024 ** 2),
            "feasible_net_win": False,
        },
    }

    out = {
        "cuda_device_and_pcie": cuda_info,
        "backbone_and_dac_budget": backbone_budget,
        "audiodecoder_totals": ad_totals,
        "audiodecoder_layer_groups": layer_groups,
        "audiodecoder_all_192_tensors": tensor_inventory,
        "architectures_A_to_E": architectures,
    }
    out_path = EXP12_DIR / "exp12_feasibility_data.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    print("CUDA:", json.dumps(cuda_info, indent=2))
    print("Backbone summary dense MiB:", round(backbone_budget["dense_40_layers_plus_norm"]["mib"], 2),
          "codebook_emb:", round(backbone_budget["codebook_embeddings_gpu"]["mib"], 2),
          "lm_head_cand:", round(backbone_budget["lm_head_cand_subset"]["mib"], 2),
          "rec_state:", round(backbone_budget["backbone_recurrent_state"]["mib"], 2))
    print("AD totals:", json.dumps(ad_totals, indent=2))
    print("Architectures:", json.dumps(architectures, indent=2))


if __name__ == "__main__":
    main()
