"""Experiment E5 — CUDA Graph Feasibility Audit & Micro-Benchmark.

Evaluates whether repeated static operations in Q4 Drama 3 inference can safely use
CUDA Graphs, and quantifies exact eager vs graph-replay savings on RTX 3050 SM86:
  1. Dynamic Routing & I/O Barriers Audit (why full-backbone / full-layer capture is unsafe).
  2. Static-state GDN dense attention block (`30` layers/frame) capture test & Triton compatibility check.
  3. Static-KV GPU AudioDecoder shared layer (`4` layers/frame) capture test & overhead check.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import torch
import torch.nn.functional as F

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.q4_engine import w4_gptq_linear
from src.inference import rms_norm_gated, rms_norm_zero_centered, torch_recurrent_gated_delta_rule


def test_gdn_dense_cudagraph() -> dict:
    """Test whether a Triton-W4 + GDN-recurrent dense attention block can be CUDA-Graph captured."""
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(0)

    # Exact Drama 3 Layer-0 GDN shapes (M=1 decode)
    h = torch.randn((1, 1, 2048), dtype=dtype, device=device)
    w_norm = torch.ones(2048, dtype=dtype, device=device)
    qw_qkv = torch.randint(-2**31, 2**31 - 1, (2048 // 8, 8192), dtype=torch.int32, device=device)
    sc_qkv = (torch.randn(2048 // 128, 8192, device=device) * 0.01).half()
    qw_z = torch.randint(-2**31, 2**31 - 1, (2048 // 8, 4096), dtype=torch.int32, device=device)
    sc_z = (torch.randn(2048 // 128, 4096, device=device) * 0.01).half()
    qw_o = torch.randint(-2**31, 2**31 - 1, (4096 // 8, 2048), dtype=torch.int32, device=device)
    sc_o = (torch.randn(4096 // 128, 2048, device=device) * 0.01).half()
    in_b = torch.randn((32, 2048), dtype=dtype, device=device) * 0.02
    in_a = torch.randn((32, 2048), dtype=dtype, device=device) * 0.02
    conv_w = torch.randn((8192, 4), dtype=dtype, device=device) * 0.02
    dt_bias = torch.randn(32, dtype=dtype, device=device)
    a_log = torch.randn(32, dtype=dtype, device=device)
    g_norm_w = torch.randn(128, dtype=dtype, device=device)
    gate_w = torch.randn((256, 2048), dtype=dtype, device=device) * 0.02

    conv_state = torch.zeros((1, 8192, 4), dtype=dtype, device=device)
    rec_state = torch.zeros((1, 32, 128, 128), dtype=torch.float32, device=device)

    def run_gdn_step(x_in: torch.Tensor):
        hn = rms_norm_zero_centered(x_in, w_norm, 1e-6)
        mqkv = w4_gptq_linear(hn, qw_qkv, sc_qkv).transpose(1, 2)
        z = w4_gptq_linear(hn, qw_z, sc_z).reshape(1, 1, 32, 128)
        b = F.linear(hn, in_b)
        a = F.linear(hn, in_a)
        cat_qkv = torch.cat([conv_state, mqkv], dim=-1).to(conv_w.dtype)
        conv_state.copy_(cat_qkv[:, :, -4:])
        mqkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=8192)[:, :, -1:]).transpose(1, 2)
        q, k, v = torch.split(mqkv, [2048, 2048, 4096], dim=-1)
        q = q.reshape(1, 1, 16, 128).repeat_interleave(2, dim=2)
        k = k.reshape(1, 1, 16, 128).repeat_interleave(2, dim=2)
        v = v.reshape(1, 1, 32, 128)
        beta = b.sigmoid()
        g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
        core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, rec_state)
        rec_state.copy_(new_rec)
        core_out = rms_norm_gated(core_out.reshape(-1, 128), g_norm_w, z.reshape(-1, 128), 1e-6).reshape(1, 1, -1)
        out = x_in + w4_gptq_linear(core_out, qw_o, sc_o)
        h_mlp = rms_norm_zero_centered(out, w_norm, 1e-6).view(-1, 2048)
        probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(probs, 8, dim=-1)
        return out, top_w, top_idx

    # Eager benchmark (30 calls = 1 frame of GDN dense blocks)
    for _ in range(10):
        run_gdn_step(h)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        out_eager, tw_e, ti_e = run_gdn_step(h)
    torch.cuda.synchronize()
    eager_1layer_ms = (time.perf_counter() - t0) / 100 * 1000

    # CUDA Graph capture attempt
    try:
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                run_gdn_step(h)
        torch.cuda.current_stream(device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        static_in = h.clone()
        conv_state.zero_()
        rec_state.zero_()
        with torch.cuda.graph(g, stream=s):
            static_out, static_tw, static_ti = run_gdn_step(static_in)
        torch.cuda.synchronize()

        for _ in range(10):
            static_in.copy_(h)
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            static_in.copy_(h)
            g.replay()
        torch.cuda.synchronize()
        graph_1layer_ms = (time.perf_counter() - t0) / 100 * 1000
        return {
            "gdn_dense_capture_ok": True,
            "eager_1layer_ms": round(eager_1layer_ms, 4),
            "graph_1layer_ms": round(graph_1layer_ms, 4),
            "saved_per_frame_30layers_ms": round((eager_1layer_ms - graph_1layer_ms) * 30.0, 2),
        }
    except Exception as e:
        return {
            "gdn_dense_capture_ok": False,
            "error": f"{type(e).__name__}: {e}",
            "eager_1layer_ms": round(eager_1layer_ms, 4),
        }


def test_tower_shared_cudagraph() -> dict:
    """Measure eager vs CUDA Graph replay for static-KV AudioDecoder shared layer block (4 layers)."""
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    h = torch.randn((1, 2048), dtype=dtype, device=device)
    w2 = torch.randn((2048, 2048), dtype=dtype, device=device) * 0.02
    wqkv = torch.randn((2 * 4096 + 2 * 512, 2048), dtype=dtype, device=device) * 0.02
    wo = torch.randn((2048, 4096), dtype=dtype, device=device) * 0.02
    w1 = torch.randn((6144, 2048), dtype=dtype, device=device) * 0.02
    w3 = torch.randn((6144, 2048), dtype=dtype, device=device) * 0.02
    wd = torch.randn((2048, 6144), dtype=dtype, device=device) * 0.02
    norm_w = torch.ones(2048, dtype=dtype, device=device)
    kv_k = torch.zeros((1, 2, 64, 256), dtype=dtype, device=device)
    kv_v = torch.zeros((1, 2, 64, 256), dtype=dtype, device=device)

    def run_1_tower_layer(x):
        m = F.linear(torch.cat([x, x], dim=-1), torch.cat([w2, w2], dim=-1))
        n = rms_norm_zero_centered(m, norm_w, 1e-6)
        q, gate, k, v = F.linear(n, wqkv).split([4096, 4096, 512, 512], dim=-1)
        # Update slot 10 statically (simulating ring buffer)
        kv_k[:, :, 10:11, :] = k.view(1, 2, 1, 256)
        kv_v[:, :, 10:11, :] = v.view(1, 2, 1, 256)
        att = F.scaled_dot_product_attention(q.view(1, 16, 1, 256), kv_k.repeat_interleave(8, dim=1), kv_v.repeat_interleave(8, dim=1))
        r1 = m + F.linear(att.view(1, 4096) * torch.sigmoid(gate), wo)
        fn = rms_norm_zero_centered(r1, norm_w, 1e-6)
        return r1 + F.linear(F.silu(F.linear(fn, w1)) * F.linear(fn, w3), wd)

    for _ in range(10):
        run_1_tower_layer(h)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        run_1_tower_layer(h)
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) / 100 * 1000

    g = torch.cuda.CUDAGraph()
    static_x = h.clone()
    with torch.cuda.graph(g):
        static_y = run_1_tower_layer(static_x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        static_x.copy_(h)
        g.replay()
    torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) / 100 * 1000
    return {
        "tower_shared_capture_ok": True,
        "eager_1layer_ms": round(eager_ms, 4),
        "graph_1layer_ms": round(graph_ms, 4),
        "saved_per_frame_10layers_ms": round((eager_ms - graph_ms) * 10.0, 2),
    }


def main() -> None:
    gdn = test_gdn_dense_cudagraph()
    tower = test_tower_shared_cudagraph()
    report = {
        "full_backbone_or_moe_capture": {
            "feasible": False,
            "reasons": [
                "Dynamic Top-8 MoE expert routing changes active expert IDs every layer and frame.",
                "CPU-side HybridComb17 cache lookup/eviction/admission controls execution flow dynamically.",
                "ThreadPoolExecutor NVMe os.preadv + wait(FIRST_COMPLETED) + variable m (0..8) H2D copy_stream DMA cannot occur inside a CUDA Graph.",
                "Even if split around MoE (80 separate graphs/frame across 40 layers), Python must interrupt between every graph for router tolist() + preadv + DMA.",
            ],
        },
        "gdn_dense_subgraph_microbench": gdn,
        "tower_static_kv_subgraph_microbench": tower,
    }
    (_THIS_DIR / "e5_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
