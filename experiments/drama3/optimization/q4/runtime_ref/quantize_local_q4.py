"""Materialize `drama-3-int4` (W4A16 GPTQ sym G=128) locally from read-only `models/drama-3/`.

Uses the exact deterministic RTN + per-group clip-search algorithm (`linspace(1.0, 0.81, 20)`)
and binary GPTQ tensor layout from `fishaudio/drama-3-int4/quantize.py` (`--dense attn,gdn`),
without copying or modifying `models/drama-3/` or any production files.

Additionally writes each expert's 6 tensors contiguously in `(gw, uw, dw, gs, us, ds)` order
within the same shard so `Q4DirectSafetensorsReader` reads every expert in a single `os.preadv`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

G = 128
QUANT_METHOD = "drama3-int4"
_ST_DTYPE = {
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
}

EXPERT_RE = re.compile(r"^(model\.language_model\.layers\.\d+\.mlp\.experts\.\d+)\.(gate|up|down)_proj\.weight$")
DENSE_SELF_ATTN = re.compile(
    r"^model\.language_model\.layers\.(3|7|11|15|19|23|27|31|35|39)\.self_attn\.(q|k|v|o)_proj\.weight$"
)
DENSE_LINEAR_ATTN = re.compile(
    r"^model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"
)


def write_safetensors(tensors: dict[str, torch.Tensor], path: Path, metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    blobs: list[bytes] = []
    offset = 0
    for k, t in tensors.items():
        t = t.contiguous()
        dt = t.dtype
        if dt == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        elif dt == torch.float8_e4m3fn:
            raw = t.view(torch.uint8).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        header[k] = {"dtype": _ST_DTYPE[dt], "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    if metadata:
        header["__metadata__"] = metadata
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - (len(hj) % 8)) % 8)
    with open(path, "wb") as fh:
        fh.write(len(hj).to_bytes(8, "little"))
        fh.write(hj)
        for b in blobs:
            fh.write(b)


def dequant_fp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    N, K = w.shape
    s_exp = s.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K]
    return w.float() * s_exp.float()


@torch.no_grad()
def quant_rtn_and_pack(W: torch.Tensor, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact match to `quantize.py`: RTN + 20-step clip search, packed into int32 [K//8, N] & fp16 [K//G, N]."""
    N, K = W.shape
    Wg = W.view(N, K // G, G)
    amax = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full(amax.shape, float("inf"), device=W.device, dtype=torch.float32)
    best_s = amax / 7.0
    for c in clips:
        s = amax * c / 7.0
        q = (Wg / s).round().clamp(-8, 7)
        err = ((q * s - Wg) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    q_int = (Wg / best_s).round().clamp(-8, 7)
    rec = (q_int * best_s).view(N, K)
    rel = float(((rec - W).norm() / W.norm().clamp_min(1e-12)).item())

    q_u8 = (q_int + 8).view(N, K).to(torch.uint8)
    # Pack 8 nibbles along K into int32 [K//8, N]
    qt = q_u8.t().contiguous().view(K // 8, 8, N).to(torch.int64)
    shifts = torch.arange(8, device=W.device, dtype=torch.int64).view(1, 8, 1) * 4
    word = (qt << shifts).sum(dim=1)
    qw = (word - (word >= 2**31).to(torch.int64) * 2**32).to(torch.int32)
    scl = best_s.squeeze(-1).t().contiguous().half()
    return qw, scl, rel


def main() -> None:
    this_dir = Path(__file__).resolve().parent
    src_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama3-fp8")
    dst_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama3-q4")
    dst_dir.mkdir(parents=True, exist_ok=True)

    cache_tmp = dst_dir / ".cache"
    if cache_tmp.exists():
        shutil.rmtree(cache_tmp)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    clips = torch.linspace(1.0, 0.81, 20, device=device)

    src_idx = json.loads((src_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = src_idx["weight_map"]

    shard_handles: dict[str, object] = {}
    for fn in sorted(set(wm.values())):
        shard_handles[fn] = safe_open(str(src_dir / fn), framework="pt", device="cpu")

    def get_src(key: str) -> torch.Tensor:
        return shard_handles[wm[key]].get_tensor(key)

    stats = {
        "dense": {"tensors": 0, "rel_err_sum": 0.0, "rel_err_max": 0.0, "src_bytes": 0, "int4_bytes": 0},
        "experts": {"tensors": 0, "rel_err_sum": 0.0, "rel_err_max": 0.0, "src_bytes": 0, "int4_bytes": 0},
    }

    out_tensors: dict[str, torch.Tensor] = {}
    out_bytes = 0
    shard_id = 0
    tmp_map: dict[str, str] = {}
    shard_limit = int(2.0 * 1e9)
    t0 = time.time()

    def flush() -> None:
        nonlocal out_tensors, out_bytes, shard_id
        if not out_tensors:
            return
        shard_id += 1
        name = f"model-{shard_id:05d}.safetensors"
        write_safetensors(out_tensors, dst_dir / name, metadata={"format": "pt"})
        for k in out_tensors:
            tmp_map[k] = name
        out_tensors.clear()
        out_bytes = 0

    def put_tensor(k: str, t: torch.Tensor) -> None:
        nonlocal out_bytes
        tc = t.contiguous().cpu()
        out_tensors[k] = tc
        out_bytes += tc.numel() * tc.element_size()

    def put_expert_bundle(items: list[tuple[str, torch.Tensor]]) -> None:
        for k, t in items:
            put_tensor(k, t)
        if out_bytes >= shard_limit:
            flush()

    # 1. Process all non-expert tensors in canonical order
    non_expert_keys = [k for k in sorted(wm.keys()) if ".mlp.experts." not in k]
    for k in non_expert_keys:
        t = get_src(k)
        if DENSE_SELF_ATTN.match(k) or DENSE_LINEAR_ATTN.match(k):
            W = t.to(device).float()
            N, K = W.shape
            qw, scl, rel = quant_rtn_and_pack(W, clips)
            qz = torch.full((K // G, math.ceil(N / 8)), -2004318072, dtype=torch.int32)
            gi = torch.arange(K, dtype=torch.int32) // G
            st = stats["dense"]
            st["tensors"] += 1
            st["rel_err_sum"] += rel
            st["rel_err_max"] = max(st["rel_err_max"], rel)
            st["src_bytes"] += t.numel() * t.element_size()
            st["int4_bytes"] += qw.numel() * 4 + qz.numel() * 4 + scl.numel() * 2 + gi.numel() * 4
            base = k[: -len(".weight")]
            put_tensor(base + ".qweight", qw)
            put_tensor(base + ".qzeros", qz)
            put_tensor(base + ".scales", scl)
            put_tensor(base + ".g_idx", gi)
        else:
            put_tensor(k, t)
        if out_bytes >= shard_limit:
            flush()

    print(
        f"[{time.time()-t0:6.1f}s] Non-expert tensors complete: dense quantized={stats['dense']['tensors']} "
        f"mean_rel_err={stats['dense']['rel_err_sum']/max(1, stats['dense']['tensors']):.4f}",
        flush=True,
    )

    # 2. Process all 40 * 256 MoE experts cleanly, packing (gw, uw, dw, gs, us, ds) contiguously per expert
    for lid in range(40):
        for eid in range(256):
            ep = f"model.language_model.layers.{lid}.mlp.experts.{eid}"
            bundle: list[tuple[str, torch.Tensor]] = []
            scales_bundle: list[tuple[str, torch.Tensor]] = []
            for proj in ("gate_proj", "up_proj", "down_proj"):
                wk = f"{ep}.{proj}.weight"
                sk = f"{ep}.{proj}.weight_scale_inv"
                wt = get_src(wk)
                st_inv = get_src(sk)
                W = dequant_fp8(wt.to(device), st_inv.to(device))
                qw, scl, rel = quant_rtn_and_pack(W, clips)
                st = stats["experts"]
                st["tensors"] += 1
                st["rel_err_sum"] += rel
                st["rel_err_max"] = max(st["rel_err_max"], rel)
                st["src_bytes"] += wt.numel() + st_inv.numel() * 4
                st["int4_bytes"] += qw.numel() * 4 + scl.numel() * 2
                bundle.append((f"{ep}.{proj}.qweight", qw))
                scales_bundle.append((f"{ep}.{proj}.scales", scl))
            put_expert_bundle(bundle + scales_bundle)
        ex = stats["experts"]
        print(
            f"[{time.time()-t0:6.1f}s] Layer {lid:02d}/39 complete: "
            f"experts={ex['tensors']} mean_rel_err={ex['rel_err_sum']/ex['tensors']:.5f}",
            flush=True,
        )

    flush()
    for h in shard_handles.values():
        pass  # context-free safe_open handles GC cleanly when dict clears
    shard_handles.clear()

    n_shards = shard_id
    final_map: dict[str, str] = {}
    for i in range(1, n_shards + 1):
        src_name = f"model-{i:05d}.safetensors"
        dst_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        os.replace(dst_dir / src_name, dst_dir / dst_name)
    for k, v in tmp_map.items():
        final_map[k] = v.replace(".safetensors", f"-of-{n_shards:05d}.safetensors")

    total = sum((dst_dir / fn).stat().st_size for fn in set(final_map.values()))
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": final_map}, indent=2)
    )

    cfg = json.loads((src_dir / "config.json").read_text())
    cfg["quantization_config"] = {
        "quant_method": QUANT_METHOD,
        "bits": 4,
        "group_size": G,
        "sym": True,
        "desc_act": False,
        "experts": {"quant_method": "gptq", "bits": 4, "group_size": G, "sym": True},
        "dense": {
            "quant_method": "gptq_marlin",
            "bits": 4,
            "group_size": G,
            "sym": True,
            "desc_act": False,
            "targets": [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.out_proj",
            ],
        },
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_f = src_dir / fn
        if src_f.exists():
            shutil.copy2(src_f, dst_dir / fn)

    for st in stats.values():
        st["mean_rel_err"] = st["rel_err_sum"] / max(1, st["tensors"])
    (dst_dir / "quant_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"COMPLETE in {time.time()-t0:.1f}s | shards={n_shards} | total={total/(1024**3):.3f} GiB", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
