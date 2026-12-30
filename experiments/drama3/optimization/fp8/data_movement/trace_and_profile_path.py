"""Phase 1 Investigation: Profile expert data path & capture long routing trace on Step 3D-A.

Does NOT implement any optimization. Instruments Step 3D-A (`eager_no_where`)
non-invasively to measure per-frame:
  - NVMe actual disk reads (`/proc/diskstats` nvme0n1)
  - OS page-cache stats (`/proc/meminfo` Cached/Active/Inactive/MemAvailable/Swap)
  - Worker `os.preadv()` wall duration vs main-thread wait
  - CUDA Event `copy_stream` H2D duration vs `default_stream` compute duration
  - Complete `[T, 40, 8]` routing trace (`expert_id` + `router_weight`) across ~80 frames.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.inference import (
    Drama3State,
    RAS_WINDOW_FRAMES,
    apply_partial_rope_neox,
    dequantize_fp8_blockwise,
    rms_norm_gated,
    rms_norm_zero_centered,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from src.memory_monitor import MemoryMonitor
from experiments.optimization.async_io.direct_pread_async_engine import (
    EXPERT_TOTAL_BYTES,
    read_nvme_sectors,
)
from experiments.optimization.triton_fp8_sm86.triton_async_engine import TritonAsyncDrama3Engine


def read_meminfo() -> dict[str, float]:
    wanted = {"MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree", "Active(file)", "Inactive(file)"}
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, rest = line.split(":", 1)
        if k in wanted:
            out[k] = float(rest.strip().split()[0]) / 1024.0  # MiB
    out["SwapUsed"] = out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)
    return out


class InstrumentedStep3AEngine(TritonAsyncDrama3Engine):
    """Non-invasive Phase 1 instrumentation of Step 3D-A (`eager_no_where`)."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(
            model_dir=model_dir,
            vram_dense_mb=2740,
            io_workers=2,
            pinned_pool_size=24,
            expert_mode="eager_no_where",
        )
        self.trace_cur_experts: list[list[int]] = []
        self.trace_cur_weights: list[list[float]] = []
        self.frame_preadv_worker_s = 0.0
        self.frame_h2d_gpu_ms = 0.0
        self.frame_expert_gpu_ms = 0.0
        self.frame_dense_backbone_ms = 0.0

    def reset_frame_prof(self) -> None:
        self.trace_cur_experts = [[] for _ in range(40)]
        self.trace_cur_weights = [[] for _ in range(40)]
        self.frame_preadv_worker_s = 0.0
        self.frame_h2d_gpu_ms = 0.0
        self.frame_expert_gpu_ms = 0.0
        self.frame_dense_backbone_ms = 0.0

    def _timed_preadv(self, ep: str, slot) -> float:
        t0 = time.perf_counter()
        self.reader.read_expert_into_slot(ep, slot)
        return time.perf_counter() - t0

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        if x.shape[1] > 1:
            # Prefill uses standard Step 3A path untouched
            return super()._run_backbone_layer(lid, x, positions, state)

        t_dense_start = time.perf_counter()
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        w_in_norm = self._get_dense_gpu(f"{p}.input_layernorm.weight")
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        bsz, seq_len, _ = h.shape

        if lt == "linear_attention":
            in_qkv = self._get_dense_gpu(f"{p}.linear_attn.in_proj_qkv.weight")
            in_z = self._get_dense_gpu(f"{p}.linear_attn.in_proj_z.weight")
            in_b = self._get_dense_gpu(f"{p}.linear_attn.in_proj_b.weight")
            in_a = self._get_dense_gpu(f"{p}.linear_attn.in_proj_a.weight")
            conv_w = self._get_dense_gpu(f"{p}.linear_attn.conv1d.weight").squeeze(1)
            dt_bias = self._get_dense_gpu(f"{p}.linear_attn.dt_bias")
            a_log = self._get_dense_gpu(f"{p}.linear_attn.A_log")
            g_norm_w = self._get_dense_gpu(f"{p}.linear_attn.norm.weight")
            out_proj = self._get_dense_gpu(f"{p}.linear_attn.out_proj.weight")

            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            conv_state = state.conv_states[lid]
            if int(positions[0].item()) > 0:
                cat_qkv = torch.cat([conv_state, mixed_qkv], dim=-1).to(conv_w.dtype)
                conv_state.copy_(cat_qkv[:, :, -conv_state.shape[-1] :])
                mixed_qkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=conv_w.shape[0])[:, :, -1:])
            mixed_qkv = mixed_qkv.transpose(1, 2)
            key_dim = self.tc["linear_num_key_heads"] * self.tc["linear_key_head_dim"]
            val_dim = self.tc["linear_num_value_heads"] * self.tc["linear_value_head_dim"]
            q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, val_dim], dim=-1)
            q = q.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            k = k.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            v = v.reshape(bsz, seq_len, self.tc["linear_num_value_heads"], self.tc["linear_value_head_dim"])
            n_rep = self.tc["linear_num_value_heads"] // self.tc["linear_num_key_heads"]
            q = q.repeat_interleave(n_rep, dim=2)
            k = k.repeat_interleave(n_rep, dim=2)
            beta = b.sigmoid()
            g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
            core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
            state.recurrent_states[lid].copy_(new_rec)
            core_out = rms_norm_gated(
                core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                g_norm_w,
                z.reshape(-1, self.tc["linear_value_head_dim"]),
                eps,
            ).reshape(bsz, seq_len, -1)
            attn_out = F.linear(core_out, out_proj)
        else:
            q_w = self._get_dense_gpu(f"{p}.self_attn.q_proj.weight")
            k_w = self._get_dense_gpu(f"{p}.self_attn.k_proj.weight")
            v_w = self._get_dense_gpu(f"{p}.self_attn.v_proj.weight")
            o_w = self._get_dense_gpu(f"{p}.self_attn.o_proj.weight")
            qn_w = self._get_dense_gpu(f"{p}.self_attn.q_norm.weight")
            kn_w = self._get_dense_gpu(f"{p}.self_attn.k_norm.weight")
            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_states, gate = torch.chunk(F.linear(h, q_w).view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(F.linear(h, k_w).view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = F.linear(h, v_w).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
            cos, sin = self._backbone_rope(positions)
            q_states, k_states = apply_partial_rope_neox(q_states, k_states, cos, sin)
            if lid in state.backbone_kv:
                pk, pv = state.backbone_kv[lid]
                k_states = torch.cat([pk, k_states], dim=2)
                v_states = torch.cat([pv, v_states], dim=2)
            state.backbone_kv[lid] = (k_states, v_states)
            k_rep = k_states.repeat_interleave(n_heads // n_kv, dim=1)
            v_rep = v_states.repeat_interleave(n_heads // n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=False)
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
            attn_out = F.linear(attn_out, o_w)

        x = residual + attn_out
        post_norm_w = self._get_dense_gpu(f"{p}.post_attention_layernorm.weight")
        residual = x
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        gate_w = self._get_dense_gpu(f"{p}.mlp.gate.weight")
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)

        se_out = F.sigmoid(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert_gate.weight"))) * F.linear(
            F.silu(F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.gate_proj.weight")))
            * F.linear(h_mlp, self._get_dense_gpu(f"{p}.mlp.shared_expert.up_proj.weight")),
            self._get_dense_gpu(f"{p}.mlp.shared_expert.down_proj.weight"),
        )
        torch.cuda.synchronize(self.device)
        self.frame_dense_backbone_ms += (time.perf_counter() - t_dense_start) * 1000.0

        exp_acc = torch.zeros_like(h_mlp)
        eids = top_idx[0].tolist()
        self.trace_cur_experts[lid] = eids
        self.trace_cur_weights[lid] = [float(w) for w in top_w[0].float().tolist()]
        top_w_1d = top_w[0]
        h_mlp_1d = h_mlp[0]
        exp_acc_1d = exp_acc[0]

        assert self.executor is not None and self.copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)
        items = []
        for k_pos, eid in enumerate(eids):
            slot = self.free_pinned.popleft()
            fut = self.executor.submit(self._timed_preadv, f"{p}.mlp.experts.{eid}", slot)
            self.bytes_ssd_logical += EXPERT_TOTAL_BYTES
            items.append((k_pos, eid, fut, slot))

        h2d_s_ev = torch.cuda.Event(enable_timing=True)
        h2d_e_ev = torch.cuda.Event(enable_timing=True)
        comp_s_ev = torch.cuda.Event(enable_timing=True)
        comp_e_ev = torch.cuda.Event(enable_timing=True)

        t_io = time.perf_counter()
        self.frame_preadv_worker_s += items[0][2].result()
        self.expert_io_wait_s += time.perf_counter() - t_io
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.slot_compute_done[0])
            h2d_s_ev.record(self.copy_stream)
            self.gpu_slots[0].buf.copy_(items[0][3].buf, non_blocking=True)
            self.slot_copy_done[0].record(self.copy_stream)
        self.bytes_h2d += EXPERT_TOTAL_BYTES
        self.h2d_calls += 1
        self.experts_loaded += 1

        m = len(items)
        comp_s_ev.record(default_stream)
        for idx in range(m):
            k_pos, eid, _, _ = items[idx]
            s_cur = idx % 2
            gslot = self.gpu_slots[s_cur]
            t_c = time.perf_counter()
            default_stream.wait_event(self.slot_copy_done[s_cur])
            self._compute_one_expert_decode(gslot, top_w_1d, k_pos, h_mlp_1d, exp_acc_1d)
            self.slot_compute_done[s_cur].record(default_stream)
            self.expert_compute_enqueue_s += time.perf_counter() - t_c

            if idx + 1 < m:
                s_nxt = (idx + 1) % 2
                t_io2 = time.perf_counter()
                self.frame_preadv_worker_s += items[idx + 1][2].result()
                self.expert_io_wait_s += time.perf_counter() - t_io2
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(self.slot_compute_done[s_nxt])
                    self.gpu_slots[s_nxt].buf.copy_(items[idx + 1][3].buf, non_blocking=True)
                    self.slot_copy_done[s_nxt].record(self.copy_stream)
                self.bytes_h2d += EXPERT_TOTAL_BYTES
                self.h2d_calls += 1
                self.experts_loaded += 1

        with torch.cuda.stream(self.copy_stream):
            h2d_e_ev.record(self.copy_stream)
        comp_e_ev.record(default_stream)
        self.slot_copy_done[(m - 1) % 2].synchronize()
        comp_e_ev.synchronize()
        h2d_e_ev.synchronize()
        self.frame_h2d_gpu_ms += h2d_s_ev.elapsed_time(h2d_e_ev)
        self.frame_expert_gpu_ms += comp_s_ev.elapsed_time(comp_e_ev)
        for _, _, _, pin_s in items:
            self.free_pinned.append(pin_s)

        return residual + (exp_acc + se_out).view_as(residual)


def main() -> None:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    out_dir = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
    prompt = (
        "Hello! Today we are profiling Fish Audio Drama 3 streaming across forty mixture of experts layers "
        "on a four gigabyte graphics card, measuring expert reuse and NVMe page cache behavior across a long speech clip."
    )
    max_frames = 90
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    proc = psutil.Process()

    engine = InstrumentedStep3AEngine(model_dir)
    prompt_rows = engine.build_prompt_rows(prompt).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)
    torch.cuda.reset_peak_memory_stats(engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    t_pre = time.perf_counter()
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    cur_frame = engine.decode_frame(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.85, 0, 0.9)
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t_pre
    del h_all

    engine.reset_stats()
    trace_experts: list[list[list[int]]] = []
    trace_weights: list[list[list[float]]] = []
    per_frame_metrics: list[dict] = []

    pos = n_prompt
    for fidx in range(max_frames):
        tok_id = int(cur_frame[0, 0].item())
        if tok_id == engine.eos_token_id:
            print(f"[eos] Reached eos at frame {fidx}", flush=True)
            break
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        engine.reset_frame_prof()
        nvme_0 = read_nvme_sectors()
        h2d_0 = engine.bytes_h2d
        t_f0 = time.perf_counter()

        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        t_tower0 = time.perf_counter()
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.85, 0, 0.9)
        torch.cuda.synchronize(engine.device)
        tower_ms = (time.perf_counter() - t_tower0) * 1000.0
        frame_s = time.perf_counter() - t_f0
        nvme_mib = (read_nvme_sectors() - nvme_0) * 512 / (1024 ** 2)
        h2d_mib = (engine.bytes_h2d - h2d_0) / (1024 ** 2)
        mem = read_meminfo()
        snap = monitor.check_safety(f"frame_{fidx}")

        trace_experts.append(engine.trace_cur_experts)
        trace_weights.append(engine.trace_cur_weights)
        per_frame_metrics.append({
            "frame": fidx,
            "frame_s": frame_s,
            "nvme_read_mib": nvme_mib,
            "h2d_mib": h2d_mib,
            "os_cache_hit_est_pct": max(0.0, (960.2 - nvme_mib) / 960.2 * 100.0),
            "preadv_worker_sum_ms": engine.frame_preadv_worker_s * 1000.0,
            "h2d_copy_stream_sum_ms": engine.frame_h2d_gpu_ms,
            "expert_gpu_compute_sum_ms": engine.frame_expert_gpu_ms,
            "dense_backbone_ms": engine.frame_dense_backbone_ms,
            "tower_cpu_ms": tower_ms,
            "mem_avail_mib": mem["MemAvailable"],
            "os_cached_mib": mem["Cached"],
            "swap_used_mib": mem["SwapUsed"],
            "rss_mib": proc.memory_info().rss / (1024 ** 2),
        })
        if fidx == 0 or (fidx + 1) % 10 == 0:
            print(
                f"[frame {fidx+1:3d}/{max_frames}] dt={frame_s:.3f}s nvme={nvme_mib:5.1f}MiB "
                f"cached={mem['Cached']:.0f}MiB avail={mem['MemAvailable']:.0f}MiB swap={mem['SwapUsed']:.0f}MiB",
                flush=True,
            )
        pos += 1

    peak_ar_vram = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    del state, engine.lm_head_cand, engine.codebook_embeddings_gpu, engine.codebook_embeddings_cpu
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "prompt": prompt,
            "n_prompt": n_prompt,
            "frames_captured": len(trace_experts),
            "experts": torch.tensor(trace_experts, dtype=torch.int16),  # [T, 40, 8]
            "weights": torch.tensor(trace_weights, dtype=torch.float32),
        },
        out_dir / "long_routing_trace.pt",
    )
    summary = {
        "prompt": prompt,
        "n_prompt": n_prompt,
        "prefill_s": prefill_s,
        "frames_captured": len(per_frame_metrics),
        "peak_ar_vram_mib": peak_ar_vram,
        "memory_summary": monitor.summary(),
        "per_frame_metrics": per_frame_metrics,
    }
    (out_dir / "phase1_path_profile.json").write_text(json.dumps(summary, indent=2))
    print(f"Done: captured {len(per_frame_metrics)} frames, peak_ar_vram={peak_ar_vram:.1f} MiB")


if __name__ == "__main__":
    main()
