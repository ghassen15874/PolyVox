# Experiment 11 — Candidate C2 Investigation: CPU AudioDecoder RoPE Reuse

**Scope & Isolation:** Strictly read-only investigation executed inside `experiments/optimization/audio_decoder_locality/experiment11/` via [exp11_c2_rope_investigate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_c2_rope_investigate.py) under the accepted Candidate A runtime (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`, default `libgomp`). Zero optimizations implemented; `src/inference.py`, `src/dac_codec.py`, baseline snapshots, and accepted Experiment 4B/6/9 files untouched.

---

## 1. Exact RoPE Architecture & Call Sites (`models/drama-3`)

From `audio_decoder_config` and live inspection in [exp11_c2_investigation.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/exp11_c2_investigation.json):

- **Parameters:** `n_head = 16`, `n_kv = 2`, `head_dim = 256`, `rotary_percent = 0.25`, **`rotary_dim = 64`**, **`pass_through_dim = 192`** (dims `64..255` are unrotated pass-through!), `rope_base = 10,000,000.0`.
- **Precomputed frequencies:** `self.tower_inv_freq` on `cpu` (`shape [32]`, `torch.float32`, `128 B`).
- **Two operations executed `13` times per call (`4` shared enrichment layers + `9` MTP codebook layers):**
  1. `cos, sin = self._tower_rope(positions)` in [direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L364-L366): computes `angles = positions.unsqueeze(-1).float() * self.tower_inv_freq.unsqueeze(0)` and returns `(angles.cos().unsqueeze(1), angles.sin().unsqueeze(1))`.
  2. `q, k = apply_partial_rope_interleaved(q, k, cos, sin)` in [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L90-L105): extracts `q[..., :64]` / `k[..., :64]`, slices even/odd `[0::2]` and `[1::2]`, casts to `float32`, applies interleaved complex rotation `(cos, sin)`, stacks + flattens + casts back to `bfloat16`, and runs `torch.cat([q_out, q[..., 64:]], dim=-1)` and `torch.cat([k_out, k[..., 64:]], dim=-1)`.

### 1.1 Prefill vs Decode Call-Site Metadata

| Phase | Calls | `positions` | `cos` / `sin` Shape, Stride, Dtype, Device, Size | `q` Shape, Stride, Dtype, Device | `k` Shape, Stride, Dtype, Device |
| --- | ---: | --- | --- | --- | --- |
| **`prefill_tower`** (`S=23`) | `13` | `[23]` `int64` `cpu` | `[23, 1, 32]`, `[32, 32, 1]`, `float32`, `cpu`, `2,944 B` each | `[23, 16, 256]`, `[4096, 256, 1]`, `bf16`, `cpu` | `[23, 2, 256]`, `[512, 256, 1]`, `bf16`, `cpu` |
| **`decode_frame`** (`S=1`) | `13` | `[1]` `int64` `cpu` | `[1, 1, 32]`, `[32, 32, 1]`, `float32`, `cpu`, `128 B` each | `[1, 16, 256]`, `[4096, 256, 1]`, `bf16`, `cpu` | `[1, 2, 256]`, `[512, 256, 1]`, `bf16`, `cpu` |

*(Note: Both `q` and `k` entering RoPE are always freshly allocated contiguous `bfloat16` outputs of `q_norm` and `k_norm` in both prefill and decode.)*

---

## 2. Invariance Analysis (What Can and Cannot Be Reused)

- **Strictly Invariant Across All `13` Layers Within One Call:**
  - `positions`, `self.tower_inv_freq`, and therefore **`(cos, sin)` are 100% invariant across all `13` layers** during both `prefill_tower` (`13` redundant trig computations on `[23, 32]`) and `decode_frame` (`13` redundant trig computations on `[1, 32]`, `max_diff = 0.0`).
- **Dependent on Layer (Cannot Be Shared Across Layers):**
  - `q` and `k` depend on per-layer `wqkv.weight`, `q_norm.weight`, and `k_norm.weight`, so `apply_partial_rope_interleaved(q, k, cos, sin)` outputs are unique per layer and **cannot** be reused across layers.

---

## 3. Measured RoPE Cost Contribution Inside Full AudioDecoder (`104` Frames)

Measured inside full `StandaloneAudioDecoderRef` execution (`4` trajectories = `104` frames after warmup, Candidate A runtime):

| Component | Mean (ms/frame) | Median (ms/frame) | p95 (ms/frame) | Share of RoPE | Share of AudioDecoder Frame (`117.25 ms` mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `_tower_rope(positions)` (`cos, sin` trig × `13`) | **`0.581`** | `0.580` | `0.811` | `18.78%` | **`0.50%`** |
| `apply_partial_rope_interleaved` (`q, k` rotation × `13`) | **`2.512`** | `2.443` | `3.420` | `81.22%` | **`2.14%`** |
| **Total RoPE (`13` layers combined)** | **`3.093`** | **`2.999`** | `4.280` | `100.00%` | **`2.64%`** |

**Crucial Finding:** Reusing `(cos, sin)` eliminates only **`12 / 13`** of `_tower_rope` = **`~0.536 ms/frame` upper bound** (`0.46–0.67%` of AudioDecoder latency, `<0.08%` of `~750 ms` E2E frame latency). `81.22%` of RoPE time sits in per-layer `apply_partial_rope_interleaved` (`2.512 ms/frame`).

---

## 4. Candidate Reuse & Apply Strategies Comparison

Evaluated in isolated 13-layer hot-L2 microbenchmarks (`250` runs + `20`-run `torch.profiler`) and full 27-step standalone AudioDecoder parity checks:

- **`ref`**: Recomputes `_tower_rope` + `apply_partial_rope_interleaved` × `13`.
- **`S1` (`frame_cos_sin_reuse`)**: Compute `(cos, sin) = _tower_rope(positions)` **once** per `prefill_tower` / `decode_frame` and pass `(cos, sin)` to all `13` layers (`0` extra static RAM).
- **`S2` (`table_cos_sin_reuse`)**: Precompute `(cos_table, sin_table)` for `0..4095` (`1,024.0 KiB` = `1.0 MiB` FP32 static RAM) and slice `[pos:pos+1]` once per frame.
- **`S3` (`table_plus_unbind_apply`)**: `S2` + `view(..., 32, 2).unbind(-1)` in apply.
- **`S4` (`table_plus_copyback_apply`)**: `S2` + `q.clone()` / slice write `[..., :64] = qr` (avoids `torch.cat` on `[..., :64]` + `[..., 64:]`).

| Strategy | Isolated 13× Mean / Med (ms) | Isolated Delta vs Ref | ATen Calls / Frame | Temp Alloc (KiB/f) | Extra Static RAM | Single-Call `cos/sin/q` Diff | 27-Step Token Parity | Max Abs Diff (`shared`/`mtp`/`logits`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `ref` | `1.215` / `1.200` | — | `1,599` | `443.7` | `0 KiB` | Ref (`0.0`) | `297/297` | Ref (`0.0`) |
| **`S1` (per-frame `cos/sin` reuse)** | **`1.036` / `1.025`** | **`-0.178 ms` (`-14.7%`)** | `1,371` (`-228`) | `439.1` (`-4.5 KiB`) | **`0 KiB`** | **`0.0`** | **`297/297`** | **`0.0` / `0.0` / `0.0`** |
| `S2` (`4096` table `cos/sin` reuse) | `1.140` / `1.050` | `-0.075 ms` (`-6.1%`) | `1,356` (`-243`) | `438.8` (`-4.9 KiB`) | `1,024 KiB` (`1.0 MiB`) | `0.0` | `297/297` | `0.0` / `0.0` / `0.0` |
| `S3` (`S2` + `view/unbind`) | `1.048` / `1.016` | `-0.167 ms` (`-13.8%`) | `1,278` (`-321`) | `438.8` | `1,024 KiB` | `0.0` | `297/297` | `0.0` / `0.0` / `0.0` |
| `S4` (`S2` + `clone/slice` write) | `0.976` / `0.969` | `-0.239 ms` (`-19.7%`) | `1,174` (`-425`) | `438.8` | `1,024 KiB` | `0.0` | `297/297` | `0.0` / `0.0` / `0.0` |

### 4.1 Correctness & Cache Risks
1. **Dynamic per-frame `(cos, sin)` reuse (`S1`) has ZERO correctness risk:** It preserves exact `positions`-indexed `float32` trig values (`0.0` max abs diff across `cos`, `sin`, `q`, `k`, `shared_hs`, `mtp_hs`, `mtp_logits`, and `297/297` tokens), handles arbitrary sequence lengths and positions in prefill and decode without table-bound checks, and adds `0 B` memory footprint.
2. **Precomputed `4096`-position table (`S2`) carries minor L2 & bounds risk:** A `1.0 MiB` (`1,024 KiB`) table approaches the `1.25 MiB` per-core L2 cache (`p95 = 1.53 ms` vs `S1` `1.10 ms` in isolated tests), requires fallback logic if `pos >= max_pos`, and yields negligible benefit over `S1` (`S1` avoids all trig recomputation cleanly at `-4.5 KiB` allocs and `0 B` extra RAM).
3. **In-place rotation risk in `apply` (`S4`):** Writing rotated dims `[:64]` directly into `q` without `clone()` would mutate caller tensors if `q` is ever passed as a shared view; cloning first recovers only `~0.06–0.24 ms/frame` isolated.

---

## 5. Verdict & Expected Upper-Bound Impact

- **Safe Opportunity Identified:** Computing `(cos, sin) = self._tower_rope(positions)` **once** per `prefill_tower` and **once** per `decode_frame` (`S1`) is **100% bit-exact (`0.0` diff everywhere)** and removes `12` redundant `_tower_rope` invocations per frame (`-228` ATen ops/frame). Even combined with slice-write apply cleanup (`S4`), total expected latency savings have an **upper bound of `~0.54–1.0 ms/frame`** (`<1%` of `~80–117 ms` CPU AudioDecoder, `<0.15%` of `~750 ms` E2E frame time) and **`~4.5–4.9 KiB/frame`** allocation savings.
- **Practical Expectation Ahead of Next Decision:** Just as C1's `-1.23 ms/frame` RMSNorm saving proved statistically indistinguishable in noisy `~750 ms` E2E (`±16–30 ms` run variance), pure C2 RoPE reuse has an even smaller ceiling (`~0.54 ms/frame`). We await your approval before either implementing/validating **C2 (`S1`)** or moving directly to **C3 (`repeat_interleave` elimination)** / **C4 (KV cache reallocation reduction)**.
