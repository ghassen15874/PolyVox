"""Experiment 22.3 — Multi-Prompt Cache Policy Robustness (Strictly Read-Only).

Replays the two verified real captured expert traces available on disk:
  1. Workload A (`ref_hello29`): `experiments/exp22/phase2/full_ar_trace.jsonl`
     ("Hello world!", seed=42, 24 prompt rows, 2,731 PF + 9,280 AR = 12,011 lookups)
  2. Workload B (`long90_62prompt`): `experiments/optimization/data_movement/long_routing_trace.pt`
     (210-char prompt, 62 prompt rows, 90 AR frames = 28,800 AR lookups; PF trace unavailable)

Distinct extra short-prompt and sequential multi-prompt expert traces are unavailable on disk
and are explicitly reported as unavailable (no synthetic traces fabricated).

Compares ONLY the required policies at fixed `cache_cap = 160`:
  - `S4_A_baseline_lfu`
  - `F3_per_layer_adaptive_lfu_0_2_4_6_8`
  - `Comb17_hybrid_lfu_fcap4_below8_lru_at_8`
  - `Belady_MIN_OPT` (clairvoyant theoretical offline upper bound)

Verifies repeated-replay determinism (3 runs each), per-layer/per-frame breakdowns,
and production S4_A integrity hashes before and after execution.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import torch

PHASE3_DIR = Path(__file__).resolve().parent
EXP22_DIR = PHASE3_DIR.parent
REPO_ROOT = EXP22_DIR.parents[1]
TRACE_HELLO = EXP22_DIR / "phase2" / "full_ar_trace.jsonl"
TRACE_LONG90 = REPO_ROOT / "experiments" / "optimization" / "data_movement" / "long_routing_trace.pt"
REF_LONG90_STATS = REPO_ROOT / "experiments" / "optimization" / "data_movement" / "step4b_160_long90_results.json"
REF_LONG90_SIM = REPO_ROOT / "experiments" / "optimization" / "data_movement" / "phase1_trace_analysis.json"

EXPECTED_S4A_SHA256 = "48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402"
EXPECTED_INF_SHA256 = "e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a"
EXPECTED_DAC_SHA256 = "da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp22.phase2.run_offline_sim import (  # noqa: E402
    CAP,
    AdaptiveLFUCache,
    Batch,
    LRUCache,
    PerLayerPartitionedCache,
    load_trace_batches,
    simulate,
    validate_baseline_exact,
)

Q_BAND_02468 = [0] * 8 + [2] * 8 + [4] * 8 + [6] * 8 + [8] * 8


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protected() -> dict[str, str]:
    h_prod = sha256_file(REPO_ROOT / "src" / "drama3_optimized_engine.py")
    h_inf = sha256_file(REPO_ROOT / "src" / "inference.py")
    h_dac = sha256_file(REPO_ROOT / "src" / "dac_codec.py")
    assert h_prod == EXPECTED_S4A_SHA256
    assert h_inf == EXPECTED_INF_SHA256
    assert h_dac == EXPECTED_DAC_SHA256
    return {
        "src_drama3_optimized_engine.py": h_prod,
        "src_inference.py": h_inf,
        "src_dac_codec.py": h_dac,
    }


def load_long90_batches() -> tuple[dict, list[Batch]]:
    obj = torch.load(TRACE_LONG90, map_location="cpu", weights_only=False)
    exp_t = obj["experts"]
    n_frames, n_layers, n_k = [int(x) for x in exp_t.shape]
    assert n_frames == 90 and n_layers == 40 and n_k == 8
    batches: list[Batch] = []
    for fidx in range(n_frames):
        for lid in range(n_layers):
            eids = [int(x) for x in exp_t[fidx, lid].tolist()]
            assert all(0 <= e < 256 for e in eids)
            batches.append(Batch("ar", fidx, lid, [(lid, eid) for eid in eids]))
    meta = {
        "trace_path": str(TRACE_LONG90.relative_to(REPO_ROOT)),
        "trace_sha256": sha256_file(TRACE_LONG90),
        "prompt": str(obj["prompt"]),
        "prompt_chars": len(str(obj["prompt"])),
        "n_prompt_rows": int(obj["n_prompt"]),
        "frames_captured": n_frames,
        "ar_lookups": n_frames * n_layers * n_k,
        "prefill_lookups_in_trace": 0,
        "note": "Prefill expert trace (4,545 reads in step4b_160_long90_results.json) is absent from long_routing_trace.pt; replay evaluates the 28,800 AR lookups directly.",
    }
    return meta, batches


def belady_min_detailed(batches: list[Batch], cap: int = CAP) -> dict:
    ar_batches = [b for b in batches if b.phase == "ar"]
    ar_seq = [(b.frame_idx, b.lid, k) for b in ar_batches for k in b.keys]
    pos = defaultdict(deque)
    for idx, (_, _, k) in enumerate(ar_seq):
        pos[k].append(idx)

    cset: set[tuple[int, int]] = set()
    heap: list[tuple[int, tuple[int, int]]] = []
    hits = 0
    misses = 0
    evictions = 0
    layer_hits = Counter()
    layer_misses = Counter()
    frame_hits = Counter()
    frame_misses = Counter()
    seen_miss = set()

    for fidx, lid, k in ar_seq:
        pos[k].popleft()
        nxt = pos[k][0] if pos[k] else 10 ** 9
        if k in cset:
            hits += 1
            layer_hits[lid] += 1
            frame_hits[fidx] += 1
            heapq.heappush(heap, (-nxt, k))
        else:
            misses += 1
            layer_misses[lid] += 1
            frame_misses[fidx] += 1
            seen_miss.add(k)
            if len(cset) >= cap:
                while heap:
                    _, vk = heapq.heappop(heap)
                    if vk in cset:
                        cset.remove(vk)
                        evictions += 1
                        break
            cset.add(k)
            heapq.heappush(heap, (-nxt, k))

    n_frames = len({b.frame_idx for b in ar_batches})
    req = hits + misses
    return {
        "name": "Belady_MIN_OPT",
        "kind": "theoretical_clairvoyant_upper_bound",
        "ar_requests": req,
        "ar_hits": hits,
        "ar_misses": misses,
        "ar_hit_rate_pct": round(100.0 * hits / req, 2),
        "unique_miss_keys": len(seen_miss),
        "repeated_misses": misses - len(seen_miss),
        "ar_admissions": misses,
        "ar_evictions": evictions,
        "ar_rejections": 0,
        "rejection_rate_pct": 0.0,
        "per_layer_hits": [layer_hits[l] for l in range(40)],
        "per_layer_hit_rates": [round(100.0 * layer_hits[l] / (layer_hits[l] + layer_misses[l]), 2) for l in range(40)],
        "per_frame_hits": [frame_hits[f] for f in range(n_frames)],
        "per_frame_hit_rates": [round(100.0 * frame_hits[f] / (frame_hits[f] + frame_misses[f]), 2) for f in range(n_frames)],
    }


def simulate_extended(name: str, factory, batches: list[Batch]) -> dict:
    # Run 3 independent replays to verify 100% deterministic invariance
    runs = [simulate(name, factory(), batches) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2], f"Non-deterministic replay detected for {name}!"

    # Also compute exact per-frame total horizon summary (all n_frames, since simulate() stops at 29 for per_frame_hits)
    cache = factory()
    in_ar = False
    last_frame = -1
    f_hits = Counter()
    f_misses = Counter()
    all_frames = sorted({b.frame_idx for b in batches if b.phase == "ar"})
    for b in batches:
        if b.phase == "ar" and not in_ar:
            in_ar = True
            cache.on_enter_ar()
        if in_ar and b.frame_idx != last_frame:
            last_frame = b.frame_idx
            cache.on_frame_start(b.frame_idx)
        misses_in_batch = []
        for k in b.keys:
            hit = cache.lookup(k)
            if in_ar:
                if hit:
                    f_hits[b.frame_idx] += 1
                else:
                    f_misses[b.frame_idx] += 1
                    misses_in_batch.append(k)
            elif not hit:
                misses_in_batch.append(k)
        for k in misses_in_batch:
            cache.maybe_admit(k)

    r = runs[0]
    r["deterministic_3x_exact"] = True
    r["kind"] = "offline_replay"
    r["per_frame_hits"] = [f_hits[f] for f in all_frames]
    r["per_frame_hit_rates"] = [round(100.0 * f_hits[f] / (f_hits[f] + f_misses[f]), 2) for f in all_frames]
    r["prefill_plus_ar_total_lookups"] = sum(len(b.keys) for b in batches)
    r["prefill_lookups_in_trace"] = sum(len(b.keys) for b in batches if b.phase == "prefill")
    return r


def add_deltas_and_bands(results: list[dict], base: dict) -> None:
    for r in results:
        r["delta_hits_vs_s4a"] = r["ar_hits"] - base["ar_hits"]
        r["delta_misses_vs_s4a"] = r["ar_misses"] - base["ar_misses"]
        r["delta_hit_rate_pp_vs_s4a"] = round(r["ar_hit_rate_pct"] - base["ar_hit_rate_pct"], 2)
        r["miss_reduction_pct_vs_s4a"] = round(100.0 * (base["ar_misses"] - r["ar_misses"]) / base["ar_misses"], 2)
        r["rel_hit_gain_pct_vs_s4a"] = round(100.0 * (r["ar_hits"] - base["ar_hits"]) / max(1, base["ar_hits"]), 2)
        lh = r["per_layer_hits"]
        nf = len(r["per_frame_hits"])
        req_per_layer = r["ar_requests"] // 40
        r["layer_band_hits"] = {
            "L00_L07": sum(lh[0:8]),
            "L08_L15": sum(lh[8:16]),
            "L16_L23": sum(lh[16:24]),
            "L24_L31": sum(lh[24:32]),
            "L32_L39": sum(lh[32:40]),
        }
        r["layer_band_hit_rates_pct"] = {
            k: round(100.0 * v / (8 * req_per_layer), 2) for k, v in r["layer_band_hits"].items()
        }
        # Frame horizon thirds
        fh = r["per_frame_hits"]
        if nf == 29:
            r["frame_window_hit_rates_pct"] = {
                "F00_F09": round(100.0 * sum(fh[0:10]) / (10 * 320), 2),
                "F10_F19": round(100.0 * sum(fh[10:20]) / (10 * 320), 2),
                "F20_F28": round(100.0 * sum(fh[20:29]) / (9 * 320), 2),
            }
        elif nf == 90:
            r["frame_window_hit_rates_pct"] = {
                "F00_F28_first29": round(100.0 * sum(fh[0:29]) / (29 * 320), 2),
                "F00_F29": round(100.0 * sum(fh[0:30]) / (30 * 320), 2),
                "F30_F59": round(100.0 * sum(fh[30:60]) / (30 * 320), 2),
                "F60_F89": round(100.0 * sum(fh[60:90]) / (30 * 320), 2),
            }


def main() -> None:
    hashes_before = verify_protected()

    # Load Workload 1: Reference short/29f trace (complete Prefill + AR)
    trace_events, hello_batches, _ = load_trace_batches()
    hello_replay_val = validate_baseline_exact(hello_batches, trace_events)
    hello_meta = {
        "trace_path": str(TRACE_HELLO.relative_to(REPO_ROOT)),
        "trace_sha256": sha256_file(TRACE_HELLO),
        "prompt": "Hello world!",
        "prompt_chars": 12,
        "n_prompt_rows": 24,
        "frames_captured": 29,
        "prefill_lookups": 2731,
        "ar_lookups": 9280,
        "total_lookups": 12011,
        "baseline_replay_validation": hello_replay_val,
    }

    # Load Workload 2: Long-prompt (62 rows) + Long90 (90 frames) AR trace
    long90_meta, long90_batches = load_long90_batches()
    ref_l90_stats = json.loads(REF_LONG90_STATS.read_text())
    ref_l90_sim = json.loads(REF_LONG90_SIM.read_text())
    long90_meta["live_ref_step4b_160_long90"] = {
        "prefill_misses": ref_l90_stats["prefill_cache_stats"]["prefill_cache_misses"],
        "ar_hits": ref_l90_stats["decode_telemetry"]["decode_cache_hits"],
        "ar_misses": ref_l90_stats["decode_telemetry"]["decode_cache_misses"],
        "ar_hit_rate_pct": round(100.0 * ref_l90_stats["decode_telemetry"]["decode_cache_hit_rate"], 3),
        "admissions": ref_l90_stats["decode_telemetry"]["decode_cache_admissions"],
        "evictions": ref_l90_stats["decode_telemetry"]["decode_cache_evictions"],
        "rejections": ref_l90_stats["decode_telemetry"]["decode_admission_rejections"],
    }
    long90_meta["prior_sim_phase1_cap160"] = ref_l90_sim["cache_simulations"]["160"]["global_adaptive_lfu"]

    policies = [
        ("S4_A_baseline_lfu", lambda: AdaptiveLFUCache(cap=CAP)),
        ("F3_per_layer_adaptive_lfu_0_2_4_6_8", lambda: PerLayerPartitionedCache(Q_BAND_02468, lambda q: AdaptiveLFUCache(cap=q))),
        ("Comb17_hybrid_lfu_fcap4_below8_lru_at_8", lambda: PerLayerPartitionedCache(
            Q_BAND_02468,
            lambda q: (LRUCache(cap=q) if q >= 8 else AdaptiveLFUCache(cap=q, freq_cap=4, clear_all_on_ar=True)),
        )),
    ]

    hello_results = [simulate_extended(name, fac, hello_batches) for name, fac in policies]
    hello_results.append(belady_min_detailed(hello_batches, CAP))
    add_deltas_and_bands(hello_results, hello_results[0])

    long90_results = [simulate_extended(name, fac, long90_batches) for name, fac in policies]
    long90_results.append(belady_min_detailed(long90_batches, CAP))
    add_deltas_and_bands(long90_results, long90_results[0])

    hashes_after = verify_protected()
    assert hashes_before == hashes_after

    output = {
        "protected_hashes": hashes_after,
        "workload_coverage": {
            "reference_hello29": {"status": "AVAILABLE_COMPLETE_PF_AND_AR", **hello_meta},
            "short_prompt_separate": {
                "status": "UNAVAILABLE_DISTINCT_TRACE",
                "note": "No separate short-prompt expert-routing trace exists beyond reference_hello29 ('Hello world!', 24 prompt rows, 29 frames). inference_tests/drama3_short_nocache.frames.pt holds output codec tokens only.",
            },
            "long_prompt_and_long90": {"status": "AVAILABLE_AR_ONLY_SHARED_ARTIFACT", **long90_meta},
            "multi_prompt_sequential": {
                "status": "UNAVAILABLE",
                "note": "No captured sequential multi-prompt trace exists in repository; trace_pass2_warm.json repeats 'Hello world!' on warm OS page cache with a fresh VRAM cache.",
            },
        },
        "workloads": {
            "reference_hello29": hello_results,
            "long90_62prompt": long90_results,
        },
    }
    (PHASE3_DIR / "exp22_3_results.json").write_text(json.dumps(output, indent=2) + "\n")

    for wname, res_list in output["workloads"].items():
        print(f"\n=== WORKLOAD: {wname} ===")
        for r in res_list:
            print(
                f"  {r['name']:42s} hits={r['ar_hits']:5d}/{r['ar_requests']} ({r['ar_hit_rate_pct']:5.2f}%, {r['delta_hit_rate_pp_vs_s4a']:+5.2f}pp) "
                f"miss_red={r['miss_reduction_pct_vs_s4a']:+5.2f}% rep={r['repeated_misses']:5d} evict={r['ar_evictions']:5d} rej={r['ar_rejections']:5d} "
                f"bands={r['layer_band_hit_rates_pct']} win={r['frame_window_hit_rates_pct']}"
            )


if __name__ == "__main__":
    main()
