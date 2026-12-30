"""Phase B PoC: Layer-wise + Per-Expert SSD Streaming & FP8->BF16 Dequant on RTX 3050 4GB.

Creates a representative multi-layer safetensors shard on NVMe with exact Drama 3
layer dimensions (256 FP8 E4M3 experts per layer with [128,128] blockwise F32 scales,
BF16 attention + router + shared_expert), then streams layers & top-8 experts from SSD
to RTX 3050 4GB VRAM and verifies memory bounds, SSD throughput, and numerical accuracy.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.memory_monitor import MemoryMonitor

HIDDEN_SIZE = 2048
MOE_INTER = 512
NUM_EXPERTS = 256
TOP_K = 8
BLOCK_SIZE = 128
NUM_TEST_LAYERS = 4  # Representative layers written to SSD (~3.3 GiB total if all 256 experts/layer)
SIMULATED_PASS_LAYERS = 40  # Replay the 4 SSD layers 10x to simulate full 40-layer pass


def quantize_fp8_blockwise(weight_bf16: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [out, in] weight into F8_E4M3 + F32 [out//128, in//128] scale_inv."""
    rows, cols = weight_bf16.shape
    assert rows % block_size == 0 and cols % block_size == 0
    finfo = torch.finfo(torch.float8_e4m3fn)
    w_blocks = weight_bf16.float().view(rows // block_size, block_size, cols // block_size, block_size)
    amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale_inv = amax / finfo.max
    q_blocks = (w_blocks / scale_inv[:, None, :, None]).clamp(-finfo.max, finfo.max)
    q = q_blocks.reshape(rows, cols).to(torch.float8_e4m3fn)
    return q, scale_inv.to(torch.float32)


def dequantize_fp8_blockwise(w_fp8: torch.Tensor, scale_inv: torch.Tensor, block_size: int = 128, out_dtype=torch.bfloat16) -> torch.Tensor:
    """Dequantize [out, in] F8_E4M3 with [out//128, in//128] F32 scale_inv on GPU."""
    rows, cols = w_fp8.shape
    w_bf16 = w_fp8.to(out_dtype)
    blocks = w_bf16.view(rows // block_size, block_size, cols // block_size, block_size)
    scaled = blocks * scale_inv.to(out_dtype)[:, None, :, None]
    return scaled.reshape(rows, cols)


def build_synthetic_shards(shard_dir: Path) -> list[Path]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Remove old monolithic file if left behind
    (shard_dir / "drama3_poc_4layers.safetensors").unlink(missing_ok=True)
    shard_paths = [shard_dir / f"drama3_poc_layer_{i}.safetensors" for i in range(NUM_TEST_LAYERS)]
    if all(p.exists() for p in shard_paths):
        total_gib = sum(p.stat().st_size for p in shard_paths) / 1024**3
        print(f"Reusing existing PoC shards ({total_gib:.2f} GiB total)", flush=True)
        return shard_paths

    print("Generating 4 representative Drama 3 layer shards on NVMe (256 FP8 experts/layer)...", flush=True)
    t0 = time.perf_counter()
    for layer_idx in range(NUM_TEST_LAYERS):
        shard_path = shard_paths[layer_idx]
        if shard_path.exists():
            continue
        tensors: dict[str, torch.Tensor] = {}
        prefix = f"model.language_model.layers.{layer_idx}"
        if layer_idx % 4 == 3:
            tensors[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(8192, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
            tensors[f"{prefix}.self_attn.k_proj.weight"] = torch.randn(512, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
            tensors[f"{prefix}.self_attn.v_proj.weight"] = torch.randn(512, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
            tensors[f"{prefix}.self_attn.o_proj.weight"] = torch.randn(HIDDEN_SIZE, 4096, dtype=torch.bfloat16) * 0.02
        else:
            tensors[f"{prefix}.linear_attn.in_proj_qkv.weight"] = torch.randn(8192, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
            tensors[f"{prefix}.linear_attn.in_proj_z.weight"] = torch.randn(4096, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
            tensors[f"{prefix}.linear_attn.out_proj.weight"] = torch.randn(HIDDEN_SIZE, 4096, dtype=torch.bfloat16) * 0.02

        tensors[f"{prefix}.mlp.gate.weight"] = torch.randn(NUM_EXPERTS, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
        tensors[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = torch.randn(MOE_INTER, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
        tensors[f"{prefix}.mlp.shared_expert.up_proj.weight"] = torch.randn(MOE_INTER, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
        tensors[f"{prefix}.mlp.shared_expert.down_proj.weight"] = torch.randn(HIDDEN_SIZE, MOE_INTER, dtype=torch.bfloat16) * 0.02
        tensors[f"{prefix}.mlp.shared_expert_gate.weight"] = torch.randn(1, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02

        base_gu = torch.randn(MOE_INTER, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.02
        base_d = torch.randn(HIDDEN_SIZE, MOE_INTER, dtype=torch.bfloat16) * 0.02
        q_gu, s_gu = quantize_fp8_blockwise(base_gu)
        q_d, s_d = quantize_fp8_blockwise(base_d)
        for e in range(NUM_EXPERTS):
            tensors[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = q_gu.clone()
            tensors[f"{prefix}.mlp.experts.{e}.gate_proj.weight_scale_inv"] = s_gu.clone()
            tensors[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = q_gu.clone()
            tensors[f"{prefix}.mlp.experts.{e}.up_proj.weight_scale_inv"] = s_gu.clone()
            tensors[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = q_d.clone()
            tensors[f"{prefix}.mlp.experts.{e}.down_proj.weight_scale_inv"] = s_d.clone()

        save_file(tensors, str(shard_path))
        del tensors
        gc.collect()
        print(f"  Saved layer {layer_idx}: {shard_path.stat().st_size / 1024**2:.1f} MiB", flush=True)

    dt = time.perf_counter() - t0
    total_gib = sum(p.stat().st_size for p in shard_paths) / 1024**3
    print(f"Generated {NUM_TEST_LAYERS} shards ({total_gib:.2f} GiB) in {dt:.2f}s", flush=True)
    return shard_paths


def verify_fp8_dequant_accuracy(device: torch.device) -> float:
    w_ref = torch.randn(MOE_INTER, HIDDEN_SIZE, dtype=torch.bfloat16, device=device) * 0.02
    q, s = quantize_fp8_blockwise(w_ref.cpu())
    w_dq = dequantize_fp8_blockwise(q.to(device), s.to(device), out_dtype=torch.bfloat16)
    rel_err = ((w_ref - w_dq).float().norm() / w_ref.float().norm()).item()
    return rel_err


def run_poc() -> dict:
    assert torch.cuda.is_available(), "CUDA is required for this experiment"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Properties: {props}")
    print(f"Initial memory allocated={torch.cuda.memory_allocated()}, reserved={torch.cuda.memory_reserved()}")

    rel_err = verify_fp8_dequant_accuracy(device)
    print(f"FP8 E4M3 [128,128] -> BF16 dequant relative L2 error: {rel_err:.5f}")

    shard_dir = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/layer_streaming/tmp_shards")
    shard_paths = build_synthetic_shards(shard_dir)

    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    monitor.sample("startup")

    torch.cuda.reset_peak_memory_stats(0)
    x = torch.randn(1, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

    total_bytes_read = 0
    t_total_start = time.perf_counter()
    layer_times = []

    handles = [safe_open(str(p), framework="pt", device="cpu") for p in shard_paths]
    all_keys_per_shard = [list(h.keys()) for h in handles]
    try:
        for step_layer in range(SIMULATED_PASS_LAYERS):
            lid = step_layer % NUM_TEST_LAYERS
            f = handles[lid]
            all_keys = all_keys_per_shard[lid]
            prefix = f"model.language_model.layers.{lid}."
            t_layer = time.perf_counter()

            # 1. Load non-expert weights for this layer
            non_exp_keys = [k for k in all_keys if k.startswith(prefix) and ".experts." not in k]
            gpu_weights = {}
            for k in non_exp_keys:
                t_cpu = f.get_tensor(k)
                total_bytes_read += t_cpu.numel() * t_cpu.element_size()
                gpu_weights[k] = t_cpu.to(device, non_blocking=True)

            # 2. Simulate attention + router + shared_expert compute
            if f"{prefix}self_attn.q_proj.weight" in gpu_weights:
                q = F.linear(x, gpu_weights[f"{prefix}self_attn.q_proj.weight"])
                k_proj = F.linear(x, gpu_weights[f"{prefix}self_attn.k_proj.weight"])
                v_proj = F.linear(x, gpu_weights[f"{prefix}self_attn.v_proj.weight"])
                attn_out = F.linear(q[:, :4096], gpu_weights[f"{prefix}self_attn.o_proj.weight"])
                del q, k_proj, v_proj
            else:
                qkv = F.linear(x, gpu_weights[f"{prefix}linear_attn.in_proj_qkv.weight"])
                z = F.linear(x, gpu_weights[f"{prefix}linear_attn.in_proj_z.weight"])
                attn_out = F.linear(z, gpu_weights[f"{prefix}linear_attn.out_proj.weight"])
                del qkv, z

            h = x + attn_out
            router_logits = F.linear(h, gpu_weights[f"{prefix}mlp.gate.weight"])
            topk_weights, topk_idx = torch.topk(F.softmax(router_logits.float(), dim=-1), TOP_K, dim=-1)
            topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

            se_gate = torch.sigmoid(F.linear(h, gpu_weights[f"{prefix}mlp.shared_expert_gate.weight"]))
            se_out = se_gate * F.linear(
                F.silu(F.linear(h, gpu_weights[f"{prefix}mlp.shared_expert.gate_proj.weight"]))
                * F.linear(h, gpu_weights[f"{prefix}mlp.shared_expert.up_proj.weight"]),
                gpu_weights[f"{prefix}mlp.shared_expert.down_proj.weight"],
            )
            del gpu_weights, attn_out, router_logits

            # 3. Stream ONLY top-8 experts from NVMe, dequantize FP8->BF16 on GPU, execute, release
            exp_acc = torch.zeros_like(h)
            for rank_i in range(TOP_K):
                eid = int(topk_idx[0, rank_i].item())
                w_rank = topk_weights[0, rank_i]
                ep = f"{prefix}mlp.experts.{eid}."
                tensors_cpu = {
                    sub: f.get_tensor(ep + sub)
                    for sub in (
                        "gate_proj.weight", "gate_proj.weight_scale_inv",
                        "up_proj.weight", "up_proj.weight_scale_inv",
                        "down_proj.weight", "down_proj.weight_scale_inv",
                    )
                }
                for tv in tensors_cpu.values():
                    total_bytes_read += tv.numel() * tv.element_size()

                w_g = dequantize_fp8_blockwise(tensors_cpu["gate_proj.weight"].to(device), tensors_cpu["gate_proj.weight_scale_inv"].to(device))
                w_u = dequantize_fp8_blockwise(tensors_cpu["up_proj.weight"].to(device), tensors_cpu["up_proj.weight_scale_inv"].to(device))
                w_d = dequantize_fp8_blockwise(tensors_cpu["down_proj.weight"].to(device), tensors_cpu["down_proj.weight_scale_inv"].to(device))
                del tensors_cpu

                e_out = F.linear(F.silu(F.linear(h, w_g)) * F.linear(h, w_u), w_d)
                exp_acc = exp_acc + w_rank * e_out
                del w_g, w_u, w_d, e_out

            x = h + se_out + exp_acc
            del h, se_out, exp_acc

            torch.cuda.synchronize(0)
            layer_times.append(time.perf_counter() - t_layer)
            if step_layer in (0, 3, 19, 39):
                snap = monitor.check_safety(f"layer_{step_layer}")
                print(
                    f"Layer {step_layer:2d} | {layer_times[-1]*1000:6.1f} ms | "
                    f"VRAM alloc={snap.gpu_allocated_mib:5.1f} MiB, peak={snap.gpu_max_allocated_mib:5.1f} MiB | "
                    f"RAM avail={snap.ram_available_mib:6.1f} MiB, RSS={snap.proc_rss_mib:6.1f} MiB",
                    flush=True,
                )
    finally:
        del handles
        for p in shard_paths:
            p.unlink(missing_ok=True)

    total_time = time.perf_counter() - t_total_start
    summary = monitor.summary()
    results = {
        "device_name": torch.cuda.get_device_name(0),
        "fp8_dequant_rel_l2_error": rel_err,
        "simulated_layers": SIMULATED_PASS_LAYERS,
        "total_time_s": total_time,
        "mean_layer_ms": (total_time / SIMULATED_PASS_LAYERS) * 1000.0,
        "total_bytes_read_gib": total_bytes_read / (1024 ** 3),
        "effective_read_throughput_mbs": (total_bytes_read / (1024 ** 2)) / total_time,
        **summary,
    }
    print("\n=== Phase B PoC Summary ===")
    print(json.dumps(results, indent=2))
    out_path = Path("/home/kali/Desktop/Drama3-AirLLM/logs/poc_layer_streaming_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_poc()
