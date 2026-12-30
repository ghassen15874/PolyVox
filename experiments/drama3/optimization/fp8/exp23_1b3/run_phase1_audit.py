"""Phase 1 — Lightweight Read-Only Pageable H2D Audit on Production Comb17."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(ROOT))

import src.drama3_optimized_engine as doe
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

MODEL_DIR = ROOT / "models" / "drama-3"
OUT_DIR = ROOT / "experiments" / "exp23_1b3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_audit() -> None:
    apply_accepted_cpu_runtime()

    stage = {"phase": "init", "site": "unknown"}
    to_records = []
    cuda_events_pending = []
    site_stats: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "bytes": 0, "read_ms": 0.0, "h2d_wall_ms": 0.0, "cuda_ms": 0.0, "sizes": []}
    )

    orig_tensor_to = torch.Tensor.to

    def tracked_tensor_to(self_t: torch.Tensor, *args, **kwargs):
        # Detect CPU -> CUDA transfers accurately
        src_dev = self_t.device
        dst_dev = None
        if args and isinstance(args[0], (torch.device, str)):
            try:
                dst_dev = torch.device(args[0])
            except Exception:
                dst_dev = None
        elif "device" in kwargs and kwargs["device"] is not None:
            try:
                dst_dev = torch.device(kwargs["device"])
            except Exception:
                dst_dev = None

        is_cpu_to_cuda = src_dev.type == "cpu" and dst_dev is not None and dst_dev.type == "cuda"
        if not is_cpu_to_cuda:
            return orig_tensor_to(self_t, *args, **kwargs)

        nb = int(self_t.numel() * self_t.element_size())
        is_pin = bool(self_t.is_pinned())
        s_tag = f"{stage['phase']}:{stage['site']}"
        stream = torch.cuda.current_stream(dst_dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(stream)
        t0 = time.perf_counter()
        out = orig_tensor_to(self_t, *args, **kwargs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        e1.record(stream)
        cuda_events_pending.append((s_tag, is_pin, nb, list(self_t.shape), str(self_t.dtype), dt_ms, e0, e1))
        return out

    torch.Tensor.to = tracked_tensor_to  # type: ignore[method-assign]
    try:
        stage["site"] = "engine_init"
        t_init0 = time.perf_counter()
        engine = PromotedDrama3Engine(MODEL_DIR, audit_events=False, audit_invariants=False)
        init_wall_ms = (time.perf_counter() - t_init0) * 1000.0

        orig_read_tensor_cpu = engine.reader.read_tensor_cpu
        orig_embed_backbone = engine._embed_backbone
        orig_forward_bb = engine.forward_backbone
        orig_prefill_tower = engine.prefill_tower
        orig_decode_frame = engine.decode_frame
        orig_dac_loader = doe.load_drama3_codec_exp9

        dense_samples = []

        def audited_get_dense_gpu(name: str) -> torch.Tensor:
            if name in engine.vram_dense:
                return engine.vram_dense[name]
            prev_site = stage["site"]
            stage["site"] = "_get_dense_gpu"
            try:
                if name in engine.ram_dense:
                    t_cpu = engine.ram_dense[name]
                    nb = t_cpu.numel() * t_cpu.element_size()
                    t1 = time.perf_counter()
                    t_gpu = t_cpu.to(engine.device)
                    dt_h2d = (time.perf_counter() - t1) * 1000.0
                    rec = site_stats[f"{stage['phase']}:_get_dense_gpu_ram"]
                    rec["calls"] += 1
                    rec["bytes"] += nb
                    rec["h2d_wall_ms"] += dt_h2d
                    rec["sizes"].append(nb)
                    engine.bytes_h2d += nb
                    engine.h2d_calls += 1
                    return t_gpu

                t0 = time.perf_counter()
                t_cpu = orig_read_tensor_cpu(name)
                t1 = time.perf_counter()
                nb = t_cpu.numel() * t_cpu.element_size()
                if engine.vram_dense_used_bytes + nb <= engine.vram_dense_limit:
                    t_gpu = t_cpu.to(engine.device)
                    t2 = time.perf_counter()
                    read_ms = (t1 - t0) * 1000.0
                    h2d_ms = (t2 - t1) * 1000.0
                    rec = site_stats[f"{stage['phase']}:_get_dense_gpu"]
                    rec["calls"] += 1
                    rec["bytes"] += nb
                    rec["read_ms"] += read_ms
                    rec["h2d_wall_ms"] += h2d_ms
                    rec["sizes"].append(nb)
                    _, _, _, dt, shape = engine.reader.tensor_locs[name]
                    if len(dense_samples) < 25 or nb >= 16 * 1024 * 1024:
                        dense_samples.append(
                            {
                                "name": name,
                                "bytes": nb,
                                "mib": round(nb / (1024 ** 2), 3),
                                "dtype": str(dt),
                                "shape": list(shape),
                                "read_ms": round(read_ms, 3),
                                "h2d_wall_ms": round(h2d_ms, 3),
                            }
                        )
                    engine.bytes_h2d += nb
                    engine.h2d_calls += 1
                    engine.vram_dense[name] = t_gpu
                    engine.vram_dense_used_bytes += nb
                    return t_gpu

                engine.ram_dense[name] = t_cpu
                engine.ram_dense_used_bytes += nb
                t_gpu = t_cpu.to(engine.device)
                engine.bytes_h2d += nb
                engine.h2d_calls += 1
                return t_gpu
            finally:
                stage["site"] = prev_site

        def wrap_embed(frames: torch.Tensor) -> torch.Tensor:
            prev_site = stage["site"]
            stage["site"] = "_embed_backbone"
            try:
                return orig_embed_backbone(frames)
            finally:
                stage["site"] = prev_site

        def wrap_bb(h: torch.Tensor, positions: torch.Tensor, kv_cache: list, **kwargs) -> torch.Tensor:
            stage["phase"] = "pf_bb" if h.shape[1] > 1 else "ar_bb"
            stage["site"] = "forward_backbone"
            return orig_forward_bb(h, positions, kv_cache, **kwargs)

        def wrap_pf_tower(*args, **kwargs):
            stage["phase"] = "pf_tower"
            stage["site"] = "prefill_tower"
            return orig_prefill_tower(*args, **kwargs)

        def wrap_decode_frame(*args, **kwargs):
            stage["phase"] = "ar_decode"
            stage["site"] = "decode_frame"
            return orig_decode_frame(*args, **kwargs)

        def wrapped_dac_loader(*args, **kwargs):
            stage["phase"] = "dac"
            stage["site"] = "codec.to_cuda"
            codec, missing, unexpected, timings = orig_dac_loader(*args, **kwargs)
            site_stats["dac:codec_loader"]["calls"] += 1
            site_stats["dac:codec_loader"]["bytes"] += int(float(timings.get("h2d_model_mib", 0.0)) * (1024 ** 2))
            site_stats["dac:codec_loader"]["h2d_wall_ms"] += float(timings.get("to_cuda_s", 0.0)) * 1000.0
            return codec, missing, unexpected, timings

        engine._get_dense_gpu = audited_get_dense_gpu  # type: ignore[method-assign]
        engine._embed_backbone = wrap_embed  # type: ignore[method-assign]
        engine.forward_backbone = wrap_bb  # type: ignore[method-assign]
        engine.prefill_tower = wrap_pf_tower  # type: ignore[method-assign]
        engine.decode_frame = wrap_decode_frame  # type: ignore[method-assign]
        doe.load_drama3_codec_exp9 = wrapped_dac_loader

        stage["phase"] = "generate_setup"
        stage["site"] = "generate_prompt"
        try:
            res = engine.generate(
                "Hello world!",
                out_wav=OUT_DIR / "phase1_audit.wav",
                max_new_frames=200,
                temperature=0.85,
                top_k=0,
                top_p=0.9,
                seed=42,
            )
            torch.cuda.synchronize()
        finally:
            doe.load_drama3_codec_exp9 = orig_dac_loader
            engine.close()
    finally:
        torch.Tensor.to = orig_tensor_to  # type: ignore[method-assign]

    # Collect per-site pageable vs pinned Tensor.to counts, bytes, wall ms, CUDA ms
    by_tag: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "pinned_calls": 0, "pageable_calls": 0, "bytes": 0, "wall_ms": 0.0, "cuda_ms": 0.0, "max_bytes": 0}
    )
    large_non_bb = []
    for s_tag, is_pin, nb, shape, dtype, dt_ms, e0, e1 in cuda_events_pending:
        try:
            cu_ms = float(e0.elapsed_time(e1))
        except Exception:
            cu_ms = 0.0
        rec = by_tag[s_tag]
        rec["calls"] += 1
        rec["pinned_calls" if is_pin else "pageable_calls"] += 1
        rec["bytes"] += nb
        rec["wall_ms"] += dt_ms
        rec["cuda_ms"] += cu_ms
        rec["max_bytes"] = max(rec["max_bytes"], nb)
        if not is_pin and not s_tag.endswith("_get_dense_gpu") and nb >= 1024 and len(large_non_bb) < 25:
            large_non_bb.append({"tag": s_tag, "bytes": nb, "shape": shape, "dtype": dtype, "wall_ms": round(dt_ms, 3), "cuda_ms": round(cu_ms, 3)})

    bb_sizes = site_stats["pf_bb:_get_dense_gpu"]["sizes"]
    size_counts = sorted([[s, round(s / (1024 ** 2), 4), bb_sizes.count(s)] for s in set(bb_sizes)], key=lambda x: -x[0])
    hist = {
        "total_tensors": len(bb_sizes),
        "total_bytes": sum(bb_sizes),
        "total_mib": round(sum(bb_sizes) / (1024 ** 2), 2),
        "min_bytes": min(bb_sizes) if bb_sizes else 0,
        "max_bytes": max(bb_sizes) if bb_sizes else 0,
        "max_mib": round(max(bb_sizes) / (1024 ** 2), 2) if bb_sizes else 0.0,
        "gt_32mib_count": sum(1 for s in bb_sizes if s > 32 * 1024 * 1024),
        "gt_16mib_count": sum(1 for s in bb_sizes if s > 16 * 1024 * 1024),
        "ge_1mib_count": sum(1 for s in bb_sizes if s >= 1024 * 1024),
        "ge_1mib_mib": round(sum(s for s in bb_sizes if s >= 1024 * 1024) / (1024 ** 2), 2),
        "lt_1mib_count": sum(1 for s in bb_sizes if s < 1024 * 1024),
        "lt_1mib_mib": round(sum(s for s in bb_sizes if s < 1024 * 1024) / (1024 ** 2), 2),
        "size_counts": size_counts,
    }

    wav_sha = hashlib.sha256((OUT_DIR / "phase1_audit.wav").read_bytes()).hexdigest()
    e2e_s = res["total_generate_e2e_s"]
    out = {
        "init_wall_ms": round(init_wall_ms, 2),
        "result_summary": {
            "e2e_s": round(e2e_s, 4),
            "prefill_s": round(res["prefill_s"], 4),
            "ar_s": round(res["ar_s"], 4),
            "dac_plus_tail_s": round(e2e_s - res["prefill_s"] - res["ar_s"], 4),
            "tokens": int(res["frames"].numel()),
            "frames": int(res["generated_frames"]),
            "natural_eos": bool(res["natural_eos"]),
            "wav_sha256": wav_sha,
        },
        "tensor_to_cuda_by_site": {
            k: {
                **{sk: sv for sk, sv in v.items() if sk not in ("wall_ms", "cuda_ms")},
                "mib": round(v["bytes"] / (1024 ** 2), 2),
                "wall_ms": round(v["wall_ms"], 3),
                "cuda_ms": round(v["cuda_ms"], 3),
            }
            for k, v in sorted(by_tag.items(), key=lambda x: -x[1]["bytes"])
        },
        "dense_and_dac_site_stats": {
            k: {
                "calls": v["calls"],
                "mib": round(v["bytes"] / (1024 ** 2), 2),
                "read_ms": round(v["read_ms"], 3),
                "h2d_wall_ms": round(v["h2d_wall_ms"], 3),
            }
            for k, v in site_stats.items()
        },
        "pf_bb_dense_histogram": hist,
        "sample_large_non_bb": large_non_bb,
        "sample_dense_tensors": dense_samples[:20],
    }
    (OUT_DIR / "phase1_h2d_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run_audit()
