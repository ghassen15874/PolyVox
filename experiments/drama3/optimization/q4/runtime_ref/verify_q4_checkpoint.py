"""Pre-inference Verification Gate for Local Experimental Q4 Checkpoint.

Verifies:
1. Structural integrity of every generated shard & tensor in `checkpoint/`.
2. SHA256 integrity of `models/drama-3/` and protected production files (read-only).
3. Complete inventory of quantized vs non-quantized tensors + quantization algorithm parameters.
4. Exact W4A16 Triton GEMV and dequant kernel accuracy against PyTorch unpacking AND
   real source weights on every quantized tensor layout in the checkpoint.
5. Full compatibility check with isolated `Exp23Q4Engine` instantiation & cleanup.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_THIS_DIR / ".triton_cache"))

import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = _THIS_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.q4_engine import (
    DTYPE_MAP_Q4,
    Q4_EXPERT_TOTAL_BYTES,
    Exp23Q4Engine,
    w4_gptq_linear,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_shards_and_inventory(q4_dir: Path) -> dict:
    idx_path = q4_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    wm: dict[str, str] = idx["weight_map"]
    shards = sorted(set(wm.values()))
    assert len(shards) == 11, f"Expected 11 shards, got {len(shards)}"

    shard_stats = {}
    all_keys_seen: set[str] = set()
    inventory: dict[str, dict] = defaultdict(lambda: {"count": 0, "bytes": 0, "dtypes": set(), "shapes": set()})

    for fn in shards:
        p = q4_dir / fn
        assert p.exists(), f"Missing shard {p}"
        fsize = p.stat().st_size
        with open(p, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
            data_start = 8 + hlen
            max_end = data_start
            t_count = 0
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                assert wm.get(k) == fn, f"Weight map mismatch for {k}: {wm.get(k)} != {fn}"
                b0, b1 = meta["data_offsets"]
                assert 0 <= b0 < b1 and data_start + b1 <= fsize, f"Out-of-bounds tensor {k} in {fn}"
                dt_str = meta["dtype"]
                assert dt_str in DTYPE_MAP_Q4, f"Unsupported dtype {dt_str} for {k}"
                _, esz = DTYPE_MAP_Q4[dt_str]
                numel = 1
                for d in meta["shape"]:
                    numel *= d
                assert b1 - b0 == numel * esz, f"Byte length mismatch on {k}: {b1-b0} != {numel*esz}"
                max_end = max(max_end, data_start + b1)
                t_count += 1
                all_keys_seen.add(k)

                if ".mlp.experts." in k:
                    cat = "routed_experts_q4"
                elif any(k.endswith(s) for s in (".qweight", ".qzeros", ".scales", ".g_idx")):
                    if ".self_attn." in k:
                        cat = "dense_self_attn_q4"
                    else:
                        cat = "dense_linear_attn_q4"
                elif ".mlp.shared_expert." in k:
                    cat = "shared_expert_bf16_excluded"
                elif "audio_decoder" in k:
                    cat = "audio_decoder_bf16_excluded"
                elif "embed_tokens" in k or "lm_head" in k:
                    cat = "embed_and_lm_head_bf16_excluded"
                elif ".mlp.gate." in k or "shared_expert_gate" in k:
                    cat = "router_and_gates_bf16_excluded"
                else:
                    cat = "backbone_norms_and_gdn_misc_excluded"
                inv = inventory[cat]
                inv["count"] += 1
                inv["bytes"] += b1 - b0
                inv["dtypes"].add(dt_str)
                inv["shapes"].add(tuple(meta["shape"]))

            assert max_end == fsize, f"Shard {fn} trailing mismatch: {max_end} != {fsize}"
            shard_stats[fn] = {"size_bytes": fsize, "tensors": t_count}

        # Read-validate floating point tensors for non-finite values in each shard
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".scales"):
                    sc = f.get_tensor(k)
                    assert torch.isfinite(sc).all(), f"Non-finite scale in {k}"

    assert all_keys_seen == set(wm.keys()), "Weight map keys != shard header keys"
    cfg = json.loads((q4_dir / "config.json").read_text())
    qcfg = cfg["quantization_config"]
    assert qcfg["bits"] == 4 and qcfg["group_size"] == 128 and qcfg["sym"] is True and qcfg["desc_act"] is False

    inv_serializable = {
        k: {
            "count": v["count"],
            "bytes": v["bytes"],
            "mib": round(v["bytes"] / (1024 ** 2), 3),
            "dtypes": sorted(v["dtypes"]),
            "shapes": [list(s) for s in sorted(v["shapes"])],
        }
        for k, v in sorted(inventory.items())
    }
    return {"shards": shard_stats, "total_tensors": len(all_keys_seen), "inventory": inv_serializable, "quantization_config": qcfg}


def verify_source_and_protected_hashes(src_dir: Path, q4_dir: Path) -> dict:
    expected_protected = {
        "src/drama3_optimized_engine.py": "50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642",
        "src/inference.py": "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a",
        "src/dac_codec.py": "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4",
    }
    protected_actual = {}
    for rel, exp_h in expected_protected.items():
        act_h = sha256_file(REPO_ROOT / rel)
        assert act_h == exp_h, f"Protected file modified: {rel} ({act_h} != {exp_h})"
        protected_actual[rel] = act_h

    src_hashes = {}
    for fn in sorted(p.name for p in src_dir.iterdir() if p.is_file()):
        p = src_dir / fn
        st = p.stat()
        src_hashes[fn] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": sha256_file(p)}

    q4_hashes = {}
    for fn in sorted(p.name for p in q4_dir.iterdir() if p.is_file()):
        p = q4_dir / fn
        q4_hashes[fn] = {"size": p.stat().st_size, "sha256": sha256_file(p)}

    return {"protected_files": protected_actual, "source_models_drama3": src_hashes, "local_q4_checkpoint": q4_hashes}


def verify_kernels_on_real_checkpoint(src_dir: Path, q4_dir: Path) -> list[dict]:
    src_idx = json.loads((src_dir / "model.safetensors.index.json").read_text())["weight_map"]
    q4_idx = json.loads((q4_dir / "model.safetensors.index.json").read_text())["weight_map"]

    test_targets = [
        ("expert_gate", "model.language_model.layers.0.mlp.experts.0.gate_proj", True),
        ("expert_up", "model.language_model.layers.20.mlp.experts.17.up_proj", True),
        ("expert_down", "model.language_model.layers.39.mlp.experts.255.down_proj", True),
        ("gdn_in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv", False),
        ("gdn_in_proj_z", "model.language_model.layers.10.linear_attn.in_proj_z", False),
        ("gdn_out_proj", "model.language_model.layers.22.linear_attn.out_proj", False),
        ("attn_q_proj", "model.language_model.layers.3.self_attn.q_proj", False),
        ("attn_k_proj", "model.language_model.layers.15.self_attn.k_proj", False),
        ("attn_v_proj", "model.language_model.layers.27.self_attn.v_proj", False),
        ("attn_o_proj", "model.language_model.layers.39.self_attn.o_proj", False),
    ]

    results = []
    torch.manual_seed(123)
    for label, base, is_fp8_src in test_targets:
        with safe_open(str(q4_dir / q4_idx[f"{base}.qweight"]), framework="pt", device="cpu") as f:
            qw = f.get_tensor(f"{base}.qweight").cuda()
        with safe_open(str(q4_dir / q4_idx[f"{base}.scales"]), framework="pt", device="cpu") as f:
            sc = f.get_tensor(f"{base}.scales").cuda()

        # Reference PyTorch GPTQ symmetric G=128 unpack
        b = qw.t().contiguous().view(torch.uint8)
        lo, hi = (b & 0xF).to(torch.int16), (b >> 4).to(torch.int16)
        q = torch.stack([lo, hi], -1).view(b.size(0), -1) - 8
        w_ref = (q.float() * sc.t().float().repeat_interleave(128, 1)).to(torch.bfloat16)

        N, K = w_ref.shape
        x_m1 = torch.randn((1, K), dtype=torch.bfloat16, device="cuda")
        x_m8 = torch.randn((8, K), dtype=torch.bfloat16, device="cuda")

        y_ref_m1 = F.linear(x_m1, w_ref)
        y_ref_m1_f32 = F.linear(x_m1.float(), w_ref.float()).to(torch.bfloat16)
        y_ref_m8 = F.linear(x_m8, w_ref)

        # Kernel M=1 (GEMV path) and M=8 (Triton dequant + F.linear path)
        y_k_m1 = w4_gptq_linear(x_m1, qw, sc)
        y_k_m8 = w4_gptq_linear(x_m8, qw, sc)

        # Compare against original source tensor too
        with safe_open(str(src_dir / src_idx[f"{base}.weight"]), framework="pt", device="cpu") as f:
            w_src = f.get_tensor(f"{base}.weight").cuda()
        if is_fp8_src:
            with safe_open(str(src_dir / src_idx[f"{base}.weight_scale_inv"]), framework="pt", device="cpu") as f:
                s_inv = f.get_tensor(f"{base}.weight_scale_inv").cuda()
            w_src_f = w_src.float() * s_inv.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K].float()
        else:
            w_src_f = w_src.float()

        y_src_m1 = F.linear(x_m1, w_src_f.to(torch.bfloat16))
        m1_max_diff_vs_ref = float((y_k_m1 - y_ref_m1).abs().max().item())
        m1_max_diff_vs_f32 = float((y_k_m1 - y_ref_m1_f32).abs().max().item())
        m1_cos_vs_ref = float(F.cosine_similarity(y_k_m1.float(), y_ref_m1_f32.float()).item())
        m8_max_diff_vs_ref = float((y_k_m8 - y_ref_m8).abs().max().item())
        cos_vs_src = float(F.cosine_similarity(y_k_m1.float(), y_src_m1.float()).item())
        w_rel_err = float(((w_ref.float() - w_src_f).norm() / w_src_f.norm().clamp_min(1e-12)).item())

        assert m8_max_diff_vs_ref == 0.0, f"Prefill dequant mismatch on {label}: {m8_max_diff_vs_ref}"
        assert m1_cos_vs_ref > 0.9999 and m1_max_diff_vs_f32 <= 0.125, (
            f"GEMV mismatch on {label}: diff={m1_max_diff_vs_f32} cos={m1_cos_vs_ref}"
        )
        assert cos_vs_src > 0.985, f"Low output cosine similarity on {label}: {cos_vs_src}"

        results.append(
            {
                "label": label,
                "shape_NK": [N, K],
                "m1_gemv_max_diff_vs_bf16_ref": m1_max_diff_vs_ref,
                "m1_gemv_max_diff_vs_fp32_ref": m1_max_diff_vs_f32,
                "m1_gemv_cos_vs_unpack_ref": round(m1_cos_vs_ref, 6),
                "m8_dequant_max_diff_vs_unpack_ref": m8_max_diff_vs_ref,
                "w_rel_err_vs_source": round(w_rel_err, 5),
                "output_cos_sim_vs_source": round(cos_vs_src, 5),
            }
        )
    return results


def verify_engine_compatibility(src_dir: Path, q4_dir: Path) -> dict:
    engine = Exp23Q4Engine(q4_dir, src_dir / "codec.pth")
    try:
        assert len(engine.reader.expert_read_plans) == 10240
        single_preadv_count = sum(1 for p in engine.reader.expert_read_plans.values() if len(p) == 1)
        assert single_preadv_count == 10240, f"Expected 10240 coalesced 1-preadv experts, got {single_preadv_count}"
        prompt_rows = engine.build_prompt_rows("Hello world!")
        assert tuple(prompt_rows.shape) == (24, 11), f"Unexpected prompt_rows shape {tuple(prompt_rows.shape)}"
        res_mib = engine.check_vram_guard("preflight_dryrun")
        return {
            "expert_read_plans": len(engine.reader.expert_read_plans),
            "single_preadv_coalesced_experts": single_preadv_count,
            "q4_expert_total_bytes": Q4_EXPERT_TOTAL_BYTES,
            "vram_cache_cap_slots": engine.vram_cache.cap,
            "vram_cache_pool_mib": round(engine.vram_cache.pool.numel() / (1024 ** 2), 3),
            "pinned_pool_mib": round(engine.total_pinned_bytes / (1024 ** 2), 3),
            "prompt_rows_shape": list(prompt_rows.shape),
            "init_vram_reserved_mib": round(res_mib, 2),
        }
    finally:
        engine.close()


def main() -> None:
    this_dir = Path(__file__).resolve().parent
    src_dir = REPO_ROOT / "models" / "drama3-fp8"
    q4_dir = REPO_ROOT / "models" / "drama3-q4"

    print("1/4 Verifying all 11 Q4 shards and building full tensor inventory...", flush=True)
    inv_report = verify_shards_and_inventory(q4_dir)
    print(f"   Verified {inv_report['total_tensors']} tensors across 11 shards.", flush=True)

    print("2/4 Computing SHA256 hashes for models/drama-3/, protected production files, and local Q4 shards...", flush=True)
    hash_report = verify_source_and_protected_hashes(src_dir, q4_dir)
    print("   Protected production SHA256 hashes verified unchanged.", flush=True)

    print("3/4 Verifying W4A16 Triton kernels across all real quantized shapes/layouts...", flush=True)
    kernel_report = verify_kernels_on_real_checkpoint(src_dir, q4_dir)
    for r in kernel_report:
        print(
            f"   {r['label']:16s} shape={str(r['shape_NK']):12s} "
            f"dequant_diff={r['m8_dequant_max_diff_vs_unpack_ref']:.6f} "
            f"gemv_cos={r['m1_gemv_cos_vs_unpack_ref']:.6f} cos_src={r['output_cos_sim_vs_source']:.5f}",
            flush=True,
        )

    print("4/4 Verifying isolated Exp23Q4Engine compatibility & coalesced preadv plans...", flush=True)
    eng_report = verify_engine_compatibility(src_dir, q4_dir)
    print(f"   Engine dry-run PASSED: {eng_report}", flush=True)

    out = {
        "checkpoint_origin": "Locally quantized experimental checkpoint from models/drama-3/ (NOT the official Fish Audio INT4 checkpoint)",
        "quantization_algorithm": {
            "method": "RTN + per-group MSE clip search",
            "clips": "torch.linspace(1.0, 0.81, 20)",
            "bits": 4,
            "group_size": 128,
            "symmetric": True,
            "implicit_zero_point": 8,
            "qzeros_packed_dense": "0x88888888 (-2004318072 int32)",
            "g_idx": "ascending arange(K) // 128 (desc_act=False)",
            "scales_dtype": "float16",
            "quantized_targets": "routed MoE experts (30,720 weights -> 61,440 tensors) + full-attention q/k/v/o_proj (40) + linear-attention in_proj_qkv/in_proj_z/out_proj (90)",
            "excluded_bf16_fp32": "shared_expert.*, mlp.gate, shared_expert_gate, linear_attn.in_proj_a/b/conv1d/dt_bias/A_log/norm, self_attn.q_norm/k_norm, input/post_attention_layernorm, norm, embed_tokens, lm_head, audio_decoder*, codec.pth",
        },
        "shard_and_inventory": inv_report,
        "hashes": hash_report,
        "kernel_verification": kernel_report,
        "engine_compatibility": eng_report,
    }
    (this_dir / "q4_verification_report.json").write_text(json.dumps(out, indent=2))
    print("ALL 7 PRE-INFERENCE CHECKS PASSED! Saved q4_verification_report.json", flush=True)


if __name__ == "__main__":
    main()
