"""Phase 1 Offline Analysis: Routing Reuse, Layer Skew, Data Path & VRAM Cache Simulations.

Reads `long_routing_trace.pt` and `phase1_path_profile.json` captured from
Step 3D-A (without implementing/running any optimization experiment yet).
"""

from __future__ import annotations

import json
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import torch


def simulate_global_lru(trace: list[list[list[int]]], cap: int) -> dict:
    if cap <= 0:
        total = sum(len(exps) for fr in trace for exps in fr)
        return {"hits": 0, "misses": total, "hit_rate": 0.0, "evictions": 0}
    cache: OrderedDict[tuple[int, int], int] = OrderedDict()
    hits = misses = evictions = 0
    for fr in trace:
        for lid, exps in enumerate(fr):
            for eid in exps:
                key = (lid, eid)
                if key in cache:
                    cache.move_to_end(key)
                    hits += 1
                else:
                    misses += 1
                    if len(cache) >= cap:
                        cache.popitem(last=False)
                        evictions += 1
                    cache[key] = 1
    return {"hits": hits, "misses": misses, "hit_rate": hits / max(1, hits + misses), "evictions": evictions}


def simulate_global_lfu_decay(trace: list[list[list[int]]], cap: int, decay_every: int = 20) -> dict:
    """Adaptive frequency+recency cache: admits after seen >=2 times (or fills empty), decays counts periodically."""
    if cap <= 0:
        total = sum(len(exps) for fr in trace for exps in fr)
        return {"hits": 0, "misses": total, "hit_rate": 0.0, "evictions": 0}
    cache: dict[tuple[int, int], float] = {}
    freq: Counter[tuple[int, int]] = Counter()
    last_used: dict[tuple[int, int], int] = {}
    hits = misses = evictions = 0
    step = 0
    for fidx, fr in enumerate(trace):
        if fidx > 0 and fidx % decay_every == 0:
            for k in list(freq.keys()):
                freq[k] = freq[k] // 2
                if freq[k] == 0:
                    del freq[k]
            for k in list(cache.keys()):
                cache[k] = float(freq.get(k, 0))
        for lid, exps in enumerate(fr):
            for eid in exps:
                step += 1
                key = (lid, eid)
                freq[key] += 1
                if key in cache:
                    cache[key] = float(freq[key])
                    last_used[key] = step
                    hits += 1
                else:
                    misses += 1
                    if len(cache) < cap:
                        cache[key] = float(freq[key])
                        last_used[key] = step
                    else:
                        # Only replace lowest-score entry if incoming candidate frequency >= victim frequency
                        victim = min(cache.keys(), key=lambda k: (freq.get(k, 0), last_used.get(k, 0)))
                        if freq[key] >= freq.get(victim, 0):
                            del cache[victim]
                            cache[key] = float(freq[key])
                            last_used[key] = step
                            evictions += 1
    return {"hits": hits, "misses": misses, "hit_rate": hits / max(1, hits + misses), "evictions": evictions}


def simulate_per_layer_uniform(trace: list[list[list[int]]], total_cap: int, policy: str = "lru") -> dict:
    per_layer = max(1, total_cap // 40)
    caches: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(40)]
    freqs: list[Counter[int]] = [Counter() for _ in range(40)]
    hits = misses = evictions = 0
    for fr in trace:
        for lid, exps in enumerate(fr):
            c = caches[lid]
            fq = freqs[lid]
            for eid in exps:
                fq[eid] += 1
                if eid in c:
                    c.move_to_end(eid)
                    hits += 1
                else:
                    misses += 1
                    if len(c) < per_layer:
                        c[eid] = 1
                    else:
                        if policy == "lru":
                            c.popitem(last=False)
                            c[eid] = 1
                            evictions += 1
                        else:
                            # LFU admission-guarded
                            victim = min(c.keys(), key=lambda e: fq[e])
                            if fq[eid] >= fq[victim]:
                                del c[victim]
                                c[eid] = 1
                                evictions += 1
    return {"hits": hits, "misses": misses, "hit_rate": hits / max(1, hits + misses), "evictions": evictions}


def simulate_static_oracle_top_k(trace: list[list[list[int]]], cap: int) -> dict:
    """Upper-bound theoretical hit rate for `cap` static pinned experts across entire trace."""
    counts: Counter[tuple[int, int]] = Counter()
    for fr in trace:
        for lid, exps in enumerate(fr):
            for eid in exps:
                counts[(lid, eid)] += 1
    pinned = {k for k, _ in counts.most_common(cap)}
    hits = sum(1 for fr in trace for lid, exps in enumerate(fr) for eid in exps if (lid, eid) in pinned)
    total = sum(len(exps) for fr in trace for exps in fr)
    return {"hits": hits, "misses": total - hits, "hit_rate": hits / max(1, total), "pinned_layers_dist": dict(Counter(k[0] for k in pinned).most_common(10))}


def main() -> None:
    d = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement")
    prof = json.loads((d / "phase1_path_profile.json").read_text())
    tr_obj = torch.load(d / "long_routing_trace.pt", weights_only=True)
    trace = tr_obj["experts"].tolist()  # [T, 40, 8]
    T = len(trace)
    metrics = prof["per_frame_metrics"]

    # 1. Data-path timing & OS cache summary (frames 1..T-1 steady state + frame 0)
    mean_m = {k: sum(m[k] for m in metrics) / len(metrics) for k in metrics[0] if k != "frame"}
    steady = metrics[1:] if len(metrics) > 1 else metrics
    steady_m = {k: sum(m[k] for m in steady) / len(steady) for k in steady[0] if k != "frame"}

    # 2. Reuse & skewness analysis across T frames
    adj_overlaps = []
    win4_overlaps = []
    win8_overlaps = []
    per_layer_counts = [Counter() for _ in range(40)]
    global_counts: Counter[tuple[int, int]] = Counter()
    unique_growth = []
    seen_global: set[tuple[int, int]] = set()
    for fi, fr in enumerate(trace):
        for lid, exps in enumerate(fr):
            per_layer_counts[lid].update(exps)
            for eid in exps:
                seen_global.add((lid, eid))
                global_counts[(lid, eid)] += 1
            if fi > 0:
                cur = set(exps)
                adj_overlaps.append(len(cur & set(trace[fi - 1][lid])) / 8.0)
                w4 = set().union(*(trace[b][lid] for b in range(max(0, fi - 4), fi)))
                w8 = set().union(*(trace[b][lid] for b in range(max(0, fi - 8), fi)))
                win4_overlaps.append(len(cur & w4) / 8.0)
                win8_overlaps.append(len(cur & w8) / 8.0)
        if fi in (0, 4, 9, 19, 29, 49, T - 1):
            unique_growth.append({"after_frame": fi + 1, "unique_experts": len(seen_global), "pct_of_10240": len(seen_global) / 10240.0 * 100.0})

    # Per-layer concentration: top-8 & top-16 & top-32 share per layer
    layer_stats = []
    for lid in range(40):
        tot = sum(per_layer_counts[lid].values())
        uniq = len(per_layer_counts[lid])
        top8 = sum(c for _, c in per_layer_counts[lid].most_common(8)) / max(1, tot)
        top16 = sum(c for _, c in per_layer_counts[lid].most_common(16)) / max(1, tot)
        top32 = sum(c for _, c in per_layer_counts[lid].most_common(32)) / max(1, tot)
        layer_stats.append({"layer": lid, "unique": uniq, "top8_cov": top8, "top16_cov": top16, "top32_cov": top32})

    # 3. Cache capacity sweeps
    # Note: 1 expert FP8 = 3.0007 MiB.
    # Base Step 3D-A VRAM = 2993.4 MiB -> ~500-600 MiB free cleanly (< 3600 MiB) = ~160-200 experts WITHOUT moving any dense layers!
    # Displacing K backbone layers (~68.25 MiB/layer) adds ~22.7 experts/layer to VRAM at ~1.88 ms CPU GEMV cost/layer.
    sims = {}
    for cap in [160, 200, 320, 500, 800, 1200]:
        sims[str(cap)] = {
            "vram_mib": cap * 3.000732421875,
            "global_lru": simulate_global_lru(trace, cap),
            "global_adaptive_lfu": simulate_global_lfu_decay(trace, cap),
            "per_layer_uniform_lru": simulate_per_layer_uniform(trace, cap, "lru"),
            "per_layer_uniform_lfu": simulate_per_layer_uniform(trace, cap, "lfu"),
            "static_oracle_top_k": simulate_static_oracle_top_k(trace, cap),
        }

    out = {
        "frames_analyzed": T,
        "prefill_s": prof["prefill_s"],
        "peak_ar_vram_mib": prof["peak_ar_vram_mib"],
        "data_path_means": mean_m,
        "data_path_steady_means": steady_m,
        "reuse_stats": {
            "adj_frame_overlap_mean": sum(adj_overlaps) / max(1, len(adj_overlaps)),
            "win4_overlap_mean": sum(win4_overlaps) / max(1, len(win4_overlaps)),
            "win8_overlap_mean": sum(win8_overlaps) / max(1, len(win8_overlaps)),
            "unique_growth": unique_growth,
            "mean_unique_per_layer": sum(x["unique"] for x in layer_stats) / 40.0,
            "mean_top8_cov": sum(x["top8_cov"] for x in layer_stats) / 40.0,
            "mean_top16_cov": sum(x["top16_cov"] for x in layer_stats) / 40.0,
            "mean_top32_cov": sum(x["top32_cov"] for x in layer_stats) / 40.0,
            "most_skewed_layers_top5": sorted(layer_stats, key=lambda x: -x["top16_cov"])[:5],
            "least_skewed_layers_top5": sorted(layer_stats, key=lambda x: x["top16_cov"])[:5],
        },
        "cache_simulations": sims,
    }
    (d / "phase1_trace_analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "cache_simulations"}, indent=2))
    print("\n=== CACHE SIMULATIONS ===")
    for cap, res in sims.items():
        print(
            f"cap={cap:4s} ({res['vram_mib']:6.1f} MiB) | "
            f"LRU={res['global_lru']['hit_rate']*100:5.2f}% (ev={res['global_lru']['evictions']:5d}) | "
            f"AdptLFU={res['global_adaptive_lfu']['hit_rate']*100:5.2f}% (ev={res['global_adaptive_lfu']['evictions']:5d}) | "
            f"PerLayerLFU={res['per_layer_uniform_lfu']['hit_rate']*100:5.2f}% | "
            f"OracleTopK={res['static_oracle_top_k']['hit_rate']*100:5.2f}%"
        )


if __name__ == "__main__":
    main()
