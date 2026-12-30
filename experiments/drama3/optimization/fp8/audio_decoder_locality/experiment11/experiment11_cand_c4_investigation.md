# Experiment 11 — Candidate C4 Investigation: KV Cache Allocation Reduction

**Scope & Isolation:** Strictly read-only investigation executed inside `experiments/optimization/audio_decoder_locality/experiment11/` via [exp11_c4_kvcache_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_c4_kvcache_investigate.py) under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Zero optimizations implemented; exact reference `repeat_interleave(8)` + `F.scaled_dot_product_attention` preserved (`C3 A3` NOT reused; `C1`/`C2` NOT combined). All baseline snapshots, `src/inference.py`, `src/dac_codec.py`, and accepted Experiment 4B/6/9 files remain untouched.

---

## 1. KV Cache Update Trace, Copy Volume & Layout Audit (`13` Layers)

Inside `_run_tower_layer()` ([direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L701-L710)), all `13` AudioDecoder layers (`4` shared + `9` MTP, `n_kv = 2`, `head_dim = 256`, `bfloat16`) execute:

```python
q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
if layer_idx in state.tower_kv:
    pk, pv = state.tower_kv[layer_idx]
    k_b = torch.cat([pk, k_b], dim=2)
    v_b = torch.cat([pv, v_b], dim=2)
state.tower_kv[layer_idx] = (k_b, v_b)
```

### 1.1 Prefill vs Decode Behavior & Allocation Volume ([exp11_c4_investigation.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_c4_investigation.json))

- **Bytes per token (K + V, `bfloat16`):** `2 × 2 × 256 × 2 B = 2,048 B` (`2 KiB`) per layer = **`26 KiB` (`26,624 B`) across all 13 layers**.
- **Prefill (`prefill_tower`, `S = 23`):** `state.tower_kv` is empty (`layer_idx not in state.tower_kv`), so **`torch.cat` does NOT execute in prefill**. Only `.transpose(0, 1).unsqueeze(0)` view ops run (`0 B` extra allocation, non-contiguous `[1, 2, 23, 256]`, `stride = [512, 256, 512, 1]`).
- **Decode (`decode_frame`, `S = 1`, `KV = 24..52` on `"Hello world!"`):** Every decode frame runs **`26` `torch.cat` allocations** (`13` K + `13` V), allocating & copying the entire prefix:
  - Step `KV = 24`: **`624.0 KiB`** allocated/copied per frame.
  - Step `KV = 52`: **`1,352.0 KiB` (`1.32 MiB`)** allocated/copied per frame.
  - Step `KV = 113` (frame `90`): **`2,938.0 KiB` (`2.87 MiB`)** allocated/copied per frame.
  - **Cumulative `torch.cat` volume:** **`27.98 MiB`** across `29` decode frames (vs `0.74 MiB` total new KV bytes = `26 KiB/frame`); **`156.53 MiB`** across `90` decode frames (vs `2.29 MiB` new KV bytes).

### 1.2 Alternative Preallocated Buffer Designs & Layout Verification

Three preallocated KV cache designs (no dynamic reallocation) were verified against `K0_ref`:
- **`K1_prealloc_bhkd_512`:** Preallocated `[1, 2, 512, 256]` per layer (`13.0 MiB` static RAM); write `kb[0, :, pos, :].copy_(k[0])` (`S=1`) or `kb[:, :, :S, :].copy_(k.transpose(0,1).unsqueeze(0))` (`S>1`), slice `kb[:, :, :cur_len, :]`.
- **`K2_prealloc_seqfirst_512`:** Preallocated `[512, 2, 256]` per layer (`13.0 MiB` static RAM); contiguous write `kb[pos:pos+S].copy_(k)`, view `kb[:cur_len].transpose(0, 1).unsqueeze(0)`.
- **`K3_prealloc_bhkd_128`:** Tighter stride `[1, 2, 128, 256]` (`3.25 MiB` static RAM).

| Design | `k_b` Shape (`KV=24`) | `k_b` Stride (`KV=24`) | `k_b` Contiguous | `k_rep` Post-Repeat Layout (`196,608 B`) | Single-Call `k_b` & `k_rep` Max Abs Diff |
| --- | --- | --- | --- | --- | ---: |
| `K0_ref` | `[1, 2, 24, 256]` | `[12288, 6144, 256, 1]` | `True` (Prefill: `False`) | `[1, 16, 24, 256]` (`[98304, 6144, 256, 1]`, contig) | `0.0` |
| `K1_prealloc_bhkd_512` | `[1, 2, 24, 256]` | `[262144, 131072, 256, 1]` | `False` | Identical `[98304, 6144, 256, 1]`, contig | **`0.0` / `0.0`** |
| `K2_prealloc_seqfirst_512` | `[1, 2, 24, 256]` | `[512, 256, 512, 1]` | `False` | Identical `[98304, 6144, 256, 1]`, contig | **`0.0` / `0.0`** |
| `K3_prealloc_bhkd_128` | `[1, 2, 24, 256]` | `[65536, 32768, 256, 1]` | `False` | Identical `[98304, 6144, 256, 1]`, contig | **`0.0` / `0.0`** |

**Critical Layout Observation:** Any fixed-capacity `[1, 2, cap, 256]` slice `[:, :, :cur_len, :]` has `stride[1] = cap * 256 != cur_len * 256` (`is_contiguous() == False`). Downstream `repeat_interleave(8, dim=1)` still produces the byte-for-byte identical contiguous `[1, 16, cur_len, 256]` tensor, preserving identical SDPA inputs and execution order.

---

## 2. Isolated Latency & Allocation Measurements (Prefill vs Decode)

### 2.1 KV Update Only (`13` Layers, Without Downstream `repeat_interleave` / SDPA)

| Phase | `K0_ref` Mean / Med (ms), Alloc | `K1_bhkd_512` Mean / Med (ms), Alloc | `K2_seqfirst_512` Mean / Med (ms), Alloc | `K3_bhkd_128` Mean / Med (ms), Alloc |
| --- | --- | --- | --- | --- |
| **Prefill (`S=23`)** | **`0.066` / `0.060` ms**, `0.0 KiB` (`104` ops) | `0.418` / `0.392` ms, `0.0 KiB` (`546` ops) | `0.192` / `0.181` ms, `0.0 KiB` (`234` ops) | `0.418` / `0.394` ms, `0.0 KiB` (`546` ops) |
| **Decode (`KV=24`)** | **`0.139` / `0.130` ms**, `624.0 KiB` (`156` ops) | `0.354` / `0.345` ms, `0.0 KiB` (`494` ops) | `0.173` / `0.169` ms, `0.0 KiB` (`234` ops) | `0.551` / `0.548` ms, `0.0 KiB` (`494` ops) |
| **Decode (`KV=48`)** | `0.265` / `0.218` ms, `1,248.0 KiB` | `0.367` / `0.347` ms, `0.0 KiB` | **`0.183` / `0.170` ms**, `0.0 KiB` | `0.367` / `0.345` ms, `0.0 KiB` |
| **Decode (`KV=90`)** | `0.313` / `0.269` ms, `2,340.0 KiB` | `0.352` / `0.345` ms, `0.0 KiB` | **`0.176` / `0.169` ms**, `0.0 KiB` | `0.354` / `0.344` ms, `0.0 KiB` |

*(Prefill `S=23` has zero `torch.cat` in `K0_ref`, so copying into preallocated buffers adds `2×–6×` KV-update overhead in prefill. In decode, `K1/K3` Python slice indexing `[0, :, prev_kv, :]` adds `~338` extra `slice/select` dispatches causing `2.5×` slowdown at `KV=24`, whereas contiguous `K2` writes `0.17–0.18 ms` flat across all context lengths.)*

### 2.2 Combined KV Update + Unchanged `repeat_interleave(8)` + SDPA (`13` Layers)

| Phase | `K0_ref` Mean / Med (ms), Alloc | `K1_bhkd_512` Mean / Med (ms), Alloc | `K2_seqfirst_512` Mean / Med (ms), Alloc | `K3_bhkd_128` Mean / Med (ms), Alloc |
| --- | --- | --- | --- | --- |
| **Prefill (`S=23`)** | **`1.564` / `1.499` ms**, `8,445 KiB` | `1.951` / `1.907` ms, `8,537 KiB` | **`3.260` / `2.880` ms** (`2.1×` slower!), `8,516 KiB` | `2.878` / `2.520` ms, `8,495 KiB` |
| **Decode (`KV=24`)** | `1.088` / `0.977` ms, `5,779 KiB` | `1.414` / `1.283` ms, `5,154 KiB` | **`0.986` / `0.972` ms**, `5,154 KiB` | `1.908` / `1.882` ms, `5,153 KiB` |
| **Decode (`KV=48`)** | `1.787` / `1.607` ms, `11,401 KiB` | `1.541` / `1.521` ms, `10,153 KiB` | `1.582` / `1.482` ms, `10,151 KiB` | `2.137` / `1.925` ms, `10,152 KiB` |
| **Decode (`KV=90`)** | `2.789` / `2.667` ms, `21,241 KiB` | `2.406` / `2.284` ms, `18,901 KiB` | `2.760` / `2.700` ms, `18,903 KiB` | `2.387` / `2.266` ms, `18,897 KiB` |

*(Notice: because `K2_seqfirst_512` feeds a head-interleaved non-contiguous `k_b` `[512, 256, 512, 1]` into `repeat_interleave(8, dim=1)`, prefill `repeat_interleave` slows down `2×` (`1.56 → 3.26 ms`) and `KV=90` loses the `0.40 ms` `K1` gain.)*

---

## 3. Full 27-Step Parity & Trajectory Comparison (`104` Frames, `KV = 24..50`)

| Configuration | 27-Step Parity (`297`) | Max Abs Diff (`shared`/`mtp`/`logits`) | Full Frame Mean / Med (ms) | `kv_update` Mean / Med (ms/f) | `repeat+sdpa` Mean / Med (ms/f) | Temp Alloc (`torch.profiler`, MiB/f) | ATen Calls / Frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `K0_ref` | **`297 / 297`** | `0.0` / `0.0` / `0.0` | `87.11` / `98.60` | `0.401` / `0.390` | `2.279` / `2.195` | `15.78` | `8,999` |
| `K1_prealloc_bhkd_512` | **`297 / 297`** | `0.0` / `0.0` / `0.0` | `87.21` / `99.17` | `0.674` / `0.695` (`+0.273 ms` slower) | `2.329` / `2.249` | `14.85` (`-0.93 MiB`) | `9,333` |
| **`K2_prealloc_seqfirst_512`** | **`297 / 297`** | `0.0` / `0.0` / `0.0` | `86.44` / `98.13` | **`0.389` / `0.383`** (`-0.012 ms`) | `2.306` / `2.276` | `14.85` (`-0.93 MiB`) | `9,074` |
| `K3_prealloc_bhkd_128` | **`297 / 297`** | `0.0` / `0.0` / `0.0` | `94.65` / `101.79` | `0.736` / `0.737` | `2.583` / `2.560` | `14.85` | `9,332` |

---

## 4. Explicit Decision: **REJECT C4** (Standalone / Without C3)

1. **Negligible Execution Impact:** Baseline `K0_ref` KV `torch.cat` takes only **`0.401 ms/frame`** (`0.46%` of standalone AudioDecoder latency, `~0.05%` of `~750 ms` E2E decode latency) across `29`-frame generation (`KV=24..52`). Replacing it with `K2_prealloc_seqfirst_512` saves only **`0.012 ms/frame`** (`0.389 ms` vs `0.401 ms`) while **degrading prefill (`S=23`) by `+1.70 ms` (`1.564 → 3.260 ms`)** and adding `13.0 MiB` static KV buffer allocation plus `MAX_LEN` bounds logic. Meanwhile `K1`/`K3` (`bhkd`) make short-context KV updates **slower (`0.67–0.74 ms/f`)** due to slice/select indexing overhead.
2. **Allocation Reduction Dwarfed by Unchanged `repeat_interleave(8)`:** Eliminating `26` `torch.cat` allocations per frame removes only **`0.93 MiB/frame` (`-5.9%` of `15.78 MiB/frame`)**, because `repeat_interleave(8)` (kept unchanged per scope) still dominates KV-path allocations (`~5–10+ MiB/frame`).
3. **Verdict:** **REJECT C4.** Under the Candidate A/C acceptance criteria, C4 does not deliver meaningful standalone latency reduction and is unjustified without `C3` and without much longer sequences (`KV >> 100`).
