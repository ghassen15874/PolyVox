"""Benchmark memory optimization techniques & full 40-layer + 13-tower Drama 3 pass on RTX 3050 4GB.

Measures:
  1. Actual 40-layer Drama3State footprint (30 GatedDeltaNet recurrent+conv states + 10 GQA + 13 tower KV caches).
  2. Pageable vs pinned host->GPU transfer speed for Drama 3 layer/expert tensors.
  3. Per-layer `empty_cache() + gc.collect()` overhead vs reference-counted VRAM cleanup.
  4. Full 40-layer backbone + 13-layer tower execution (mapping 4 physical NVMe shards across 40 layers)
     with and without RAM caching for non-expert weights.
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.inference import Drama3Engine, Drama3State
from src.memory_monitor import MemoryMonitor


def quantize_fp8_blockwise(weight_bf16: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight_bf16.shape
    finfo = torch.finfo(torch.float8_e4m3fn)
    w_blocks = weight_bf16.float().view(rows // block_size, block_size, cols // block_size, block_size)
    amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale_inv = amax / finfo.max
    q = (w_blocks / scale_inv[:, None, :, None]).clamp(-finfo.max, finfo.max).reshape(rows, cols).to(torch.float8_e4m3fn)
    return q, scale_inv.to(torch.float32)


def bench_pinned_vs_pageable(device: torch.device) -> dict:
    # Representative 64 MiB layer attention tensor + 24 MiB (8 FP8 experts)
    t_page = torch.randn(16384, 2048, dtype=torch.bfloat16)  # 64 MiB
    t_pin = t_page.pin_memory()

    # Warmup
    _ = t_page.to(device)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(10):
        g = t_page.to(device)
        torch.cuda.synchronize(device)
        del g
    dt_page = (time.perf_counter() - t0) / 10

    t0 = time.perf_counter()
    for _ in range(10):
        g = t_pin.to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        del g
    dt_pin = (time.perf_counter() - t0) / 10

    mb = t_page.numel() * t_page.element_size() / (1024 ** 2)
    return {
        "tensor_mib": mb,
        "pageable_ms": dt_page * 1000,
        "pageable_gbs": (mb / 1024) / dt_page,
        "pinned_ms": dt_pin * 1000,
        "pinned_gbs": (mb / 1024) / dt_pin,
    }


def bench_state_footprint(config: dict, device: torch.device) -> dict:
    results = {}
    for seq_len in (512, 2048):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        state = Drama3State(config, device)
        for lid, lt in enumerate(config["text_config"]["layer_types"]):
            if lt == "full_attention":
                state.backbone_kv[lid] = (
                    torch.zeros((1, 2, seq_len, 256), dtype=torch.bfloat16, device=device),
                    torch.zeros((1, 2, seq_len, 256), dtype=torch.bfloat16, device=device),
                )
        for tid in range(state.num_tower_layers):
            state.tower_kv[tid] = (
                torch.zeros((1, 2, seq_len, 256), dtype=torch.bfloat16, device=device),
                torch.zeros((1, 2, seq_len, 256), dtype=torch.bfloat16, device=device),
            )
        alloc_mib = (torch.cuda.memory_allocated(device) - base) / (1024 ** 2)
        results[f"seq_{seq_len}_mib"] = alloc_mib
        del state
        gc.collect()
        torch.cuda.empty_cache()
    return results


def build_40layer_virtual_ckpt(test_dir: Path) -> None:
    """Create 4 physical layer shards + tower shards, plus a wrapper index for 40 layers."""
    if (test_dir / "model.safetensors.index.json").exists():
        return
    test_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(meta_dir / fn, test_dir / fn)

    cfg = json.loads((test_dir / "config.json").read_text())
    tc = cfg["text_config"]
    ad = cfg["audio_decoder_config"]
    H = tc["hidden_size"]
    V = tc["vocab_size"]
    E = tc["num_experts"]
    MI = tc["moe_intermediate_size"]

    weight_map: dict[str, str] = {}
    emb_tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
        "lm_head.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
        "model.language_model.norm.weight": torch.zeros(H, dtype=torch.bfloat16),
    }
    save_file(emb_tensors, str(test_dir / "shard_emb.safetensors"))
    for k in emb_tensors:
        weight_map[k] = "shard_emb.safetensors"
    del emb_tensors
    gc.collect()

    q_gu, s_gu = quantize_fp8_blockwise(torch.randn(MI, H, dtype=torch.bfloat16) * 0.02)
    q_d, s_d = quantize_fp8_blockwise(torch.randn(H, MI, dtype=torch.bfloat16) * 0.02)
    for phys_idx in range(4):
        shard_name = f"shard_layer_{phys_idx}.safetensors"
        lt_tensors: dict[str, torch.Tensor] = {}
        p = f"model.language_model.layers.{phys_idx}"
        lt_tensors[f"{p}.input_layernorm.weight"] = torch.zeros(H, dtype=torch.bfloat16)
        lt_tensors[f"{p}.post_attention_layernorm.weight"] = torch.zeros(H, dtype=torch.bfloat16)
        if phys_idx % 4 == 3:
            lt_tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn(tc["num_attention_heads"] * tc["head_dim"] * 2, H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn(tc["num_key_value_heads"] * tc["head_dim"], H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn(tc["num_key_value_heads"] * tc["head_dim"], H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn(H, tc["num_attention_heads"] * tc["head_dim"], dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.self_attn.q_norm.weight"] = torch.zeros(tc["head_dim"], dtype=torch.bfloat16)
            lt_tensors[f"{p}.self_attn.k_norm.weight"] = torch.zeros(tc["head_dim"], dtype=torch.bfloat16)
        else:
            kdim = tc["linear_num_key_heads"] * tc["linear_key_head_dim"]
            vdim = tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
            lt_tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = torch.randn(kdim * 2 + vdim, H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.linear_attn.in_proj_z.weight"] = torch.randn(vdim, H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.linear_attn.in_proj_b.weight"] = torch.randn(tc["linear_num_value_heads"], H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.linear_attn.in_proj_a.weight"] = torch.randn(tc["linear_num_value_heads"], H, dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.linear_attn.conv1d.weight"] = torch.randn(kdim * 2 + vdim, 1, tc["linear_conv_kernel_dim"], dtype=torch.bfloat16) * 0.02
            lt_tensors[f"{p}.linear_attn.dt_bias"] = torch.ones(tc["linear_num_value_heads"], dtype=torch.bfloat16)
            lt_tensors[f"{p}.linear_attn.A_log"] = torch.zeros(tc["linear_num_value_heads"], dtype=torch.bfloat16)
            lt_tensors[f"{p}.linear_attn.norm.weight"] = torch.ones(tc["linear_value_head_dim"], dtype=torch.bfloat16)
            lt_tensors[f"{p}.linear_attn.out_proj.weight"] = torch.randn(H, vdim, dtype=torch.bfloat16) * 0.02

        lt_tensors[f"{p}.mlp.gate.weight"] = torch.randn(E, H, dtype=torch.bfloat16) * 0.02
        lt_tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = torch.randn(MI, H, dtype=torch.bfloat16) * 0.02
        lt_tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = torch.randn(MI, H, dtype=torch.bfloat16) * 0.02
        lt_tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = torch.randn(H, MI, dtype=torch.bfloat16) * 0.02
        lt_tensors[f"{p}.mlp.shared_expert_gate.weight"] = torch.randn(1, H, dtype=torch.bfloat16) * 0.02
        for e in range(E):
            lt_tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = q_gu.clone()
            lt_tensors[f"{p}.mlp.experts.{e}.gate_proj.weight_scale_inv"] = s_gu.clone()
            lt_tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = q_gu.clone()
            lt_tensors[f"{p}.mlp.experts.{e}.up_proj.weight_scale_inv"] = s_gu.clone()
            lt_tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = q_d.clone()
            lt_tensors[f"{p}.mlp.experts.{e}.down_proj.weight_scale_inv"] = s_d.clone()
        save_file(lt_tensors, str(test_dir / shard_name))
        for k in lt_tensors:
            weight_map[k] = shard_name
        del lt_tensors
        gc.collect()

    D = ad["dim"]
    AI = ad["intermediate_size"]
    CV = ad["vocab_size"]
    n_q_dim = ad["n_head"] * ad["head_dim"]
    n_kv_dim = ad["n_local_heads"] * ad["head_dim"]
    wqkv_dim = 2 * n_q_dim + 2 * n_kv_dim

    sh_tensors: dict[str, torch.Tensor] = {
        "audio_decoder.codebook_embeddings.weight": torch.randn(CV * ad["num_codebooks"], D, dtype=torch.bfloat16) * 0.02
    }
    for i in range(ad["shared_enrichment_layers"]):
        tp = f"audio_decoder_mtp_shared.layers.{i}"
        sh_tensors[f"{tp}.semantic_embedding.weight"] = torch.randn(CV, D, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.enorm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        sh_tensors[f"{tp}.hnorm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        sh_tensors[f"{tp}.eh_proj.weight"] = torch.randn(D, 2 * D, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.transformer_layer.attention_norm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        sh_tensors[f"{tp}.transformer_layer.attention.wqkv.weight"] = torch.randn(wqkv_dim, D, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.transformer_layer.attention.wo.weight"] = torch.randn(D, n_q_dim, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.transformer_layer.attention.q_norm.weight"] = torch.zeros(ad["head_dim"], dtype=torch.bfloat16)
        sh_tensors[f"{tp}.transformer_layer.attention.k_norm.weight"] = torch.zeros(ad["head_dim"], dtype=torch.bfloat16)
        sh_tensors[f"{tp}.transformer_layer.ffn_norm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        sh_tensors[f"{tp}.transformer_layer.feed_forward.w1.weight"] = torch.randn(AI, D, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.transformer_layer.feed_forward.w2.weight"] = torch.randn(D, AI, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.transformer_layer.feed_forward.w3.weight"] = torch.randn(AI, D, dtype=torch.bfloat16) * 0.02
        sh_tensors[f"{tp}.final_layernorm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
    save_file(sh_tensors, str(test_dir / "shard_tower_shared.safetensors"))
    for k in sh_tensors:
        weight_map[k] = "shard_tower_shared.safetensors"
    del sh_tensors
    gc.collect()

    res_tensors: dict[str, torch.Tensor] = {}
    for r in range(ad["num_codebooks"] - 1):
        tp = f"audio_decoder_mtp.layers.{r}"
        res_tensors[f"{tp}.codebook_embedding.weight"] = torch.randn(CV, D, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.enorm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        res_tensors[f"{tp}.hnorm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        res_tensors[f"{tp}.eh_proj.weight"] = torch.randn(D, 2 * D, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.transformer_layer.attention_norm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        res_tensors[f"{tp}.transformer_layer.attention.wqkv.weight"] = torch.randn(wqkv_dim, D, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.transformer_layer.attention.wo.weight"] = torch.randn(D, n_q_dim, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.transformer_layer.attention.q_norm.weight"] = torch.zeros(ad["head_dim"], dtype=torch.bfloat16)
        res_tensors[f"{tp}.transformer_layer.attention.k_norm.weight"] = torch.zeros(ad["head_dim"], dtype=torch.bfloat16)
        res_tensors[f"{tp}.transformer_layer.ffn_norm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        res_tensors[f"{tp}.transformer_layer.feed_forward.w1.weight"] = torch.randn(AI, D, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.transformer_layer.feed_forward.w2.weight"] = torch.randn(D, AI, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.transformer_layer.feed_forward.w3.weight"] = torch.randn(AI, D, dtype=torch.bfloat16) * 0.02
        res_tensors[f"{tp}.final_layernorm.weight"] = torch.zeros(D, dtype=torch.bfloat16)
        res_tensors[f"audio_decoder_mtp.heads.{r}.weight"] = torch.randn(CV, D, dtype=torch.bfloat16) * 0.02
    save_file(res_tensors, str(test_dir / "shard_tower_res.safetensors"))
    for k in res_tensors:
        weight_map[k] = "shard_tower_res.safetensors"
    del res_tensors
    gc.collect()

    (test_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


class Virtual40LayerEngine(Drama3Engine):
    """Maps layers 0..39 onto physical shards 0..3 while preserving full 40-layer state & caches."""

    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        phys_lid = lid % 4
        # Temporarily alias weight_map lookup while keeping state[lid] distinct!
        orig_get = self.streamer.get_tensor
        src_prefix = f"model.language_model.layers.{lid}."
        dst_prefix = f"model.language_model.layers.{phys_lid}."

        def mapped_get(name: str, cache_eligible: bool = False) -> torch.Tensor:
            if name.startswith(src_prefix):
                name = dst_prefix + name[len(src_prefix) :]
            return orig_get(name, cache_eligible=cache_eligible)

        self.streamer.get_tensor = mapped_get
        try:
            return super()._run_backbone_layer(lid, x, positions, state)
        finally:
            self.streamer.get_tensor = orig_get


def main() -> None:
    device = torch.device("cuda:0")
    cfg = json.loads(Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3/config.json").read_text())

    print("=== 1. Pinned vs Pageable Transfer ===", flush=True)
    xfer = bench_pinned_vs_pageable(device)
    print(json.dumps(xfer, indent=2), flush=True)

    print("=== 2. Full 40-Layer + 13-Tower State Footprint ===", flush=True)
    state_fp = bench_state_footprint(cfg, device)
    print(json.dumps(state_fp, indent=2), flush=True)

    test_dir = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/layer_streaming/tmp_40layer_ckpt")
    try:
        build_40layer_virtual_ckpt(test_dir)
        configs = [
            {"name": "no_ram_cache", "ram_cache_mb": 0},
            {"name": "ram_cache_2400mb", "ram_cache_mb": 2400},
        ]
        runs = {}
        for c in configs:
            monitor = MemoryMonitor(min_available_ram_mib=600.0)
            engine = Virtual40LayerEngine(test_dir, device="cuda:0", ram_cache_mb=c["ram_cache_mb"])
            prompt_rows = engine.build_prompt_rows("Testing full 40-layer Drama 3 execution.").to(engine.device)
            state = Drama3State(engine.config, engine.device)
            torch.cuda.reset_peak_memory_stats(engine.device)

            t_pre = time.perf_counter()
            pos_all = torch.arange(prompt_rows.shape[0], dtype=torch.int64, device=engine.device)
            h_all = engine.forward_backbone(prompt_rows, pos_all, state)
            engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
            torch.cuda.synchronize(engine.device)
            pre_s = time.perf_counter() - t_pre
            monitor.sample("after_prefill")

            ras_window = torch.full((1, 16), -1, dtype=torch.int64, device=engine.device)
            frame = engine.decode_frame(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 1.0, 30, 0.9)
            del h_all

            step_times = []
            for step in range(3):
                t_s = time.perf_counter()
                p_t = torch.tensor([prompt_rows.shape[0] + step], dtype=torch.int64, device=engine.device)
                h_t = engine.forward_backbone(frame, p_t, state)
                frame = engine.decode_frame(h_t, p_t, frame, ras_window, state, 1.0, 30, 0.9)
                torch.cuda.synchronize(engine.device)
                step_times.append(time.perf_counter() - t_s)
                monitor.sample(f"step_{step}")

            runs[c["name"]] = {
                "prefill_40layers_13tower_s": pre_s,
                "decode_frame_times_s": step_times,
                "mean_frame_s": sum(step_times) / len(step_times),
                "total_bytes_read_gib": engine.streamer.bytes_read / (1024 ** 3),
                "memory_summary": monitor.summary(),
            }
            engine.streamer.close()
            del engine, state
            gc.collect()
            torch.cuda.empty_cache()

        results = {"transfer": xfer, "state_footprint": state_fp, "full_40_layer_runs": runs}
        print("=== 3. Full 40-Layer Benchmark ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)
        Path("/home/kali/Desktop/Drama3-AirLLM/logs/benchmark_40layer_results.json").write_text(json.dumps(results, indent=2))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
