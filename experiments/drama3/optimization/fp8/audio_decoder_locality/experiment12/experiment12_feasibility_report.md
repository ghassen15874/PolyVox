# Experiment 12 — GPU-Resident AudioDecoder Feasibility Study

**Scope & Read-Only Integrity:** Strictly read-only architectural feasibility study inside `experiments/optimization/audio_decoder_locality/experiment12/`. Backing diagnostic telemetry generated from safetensors header metadata, existing Experiment 4B/5/6/8/9/11 measurements, and idle CUDA device queries via [exp12_inspect_inventory.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment12/exp12_inspect_inventory.py) into [exp12_feasibility_data.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment12/exp12_feasibility_data.json). Zero edits to `src/inference.py`, `src/dac_codec.py`, accepted Exp 4B/6/9 engines, checkpoints, or prior experiment reports; zero generation benchmarks launched.

---

## 1. Executive Conclusion & Prototype Decision

**Verdict: INFEASIBLE** on the current **NVIDIA GeForce RTX 3050 Laptop GPU (`3,897.5 MiB` physical total; `3,788.8 MiB` / `3.70 GiB` safety ceiling)** without compromising the accepted Exp 4B + Exp 6 Candidate C + Exp 9 production path or violating strict BF16 token parity:

1. **Full GPU Residency (Arch A) is Physically Impossible (`-1,895 to -2,055 MiB` Deficit):** Accepted autoregressive decoding reserves **`3,512.0 MiB`** (`3,475.2–3,477.1 MiB` allocated) for the `40` dense backbone layers (`2,729.87 MiB`), `codebook_embeddings_gpu` (`160.00 MiB`), `160`-expert LFU cache (`480.12 MiB`), state/buffers (`~89 MiB`), and CUDA allocator headroom, leaving only **`276.8 MiB`** below the `3,788.8 MiB` guard (`~300 MiB` free below total physical `3,897.5 MiB` after display/Xorg overhead). Storing the remaining CPU AudioDecoder tensors (`2,172.27 MiB`; `1,964.00 MiB` dense linears) requires **`5,684.3 MiB`**, exceeding the GPU's capacity by `~1.8–2.1 GiB`.
2. **Expert Cache Displacement (Arch C) Causes Net Slowdown (`+28 to +55 ms/f` Worse):** Disabling all `160` expert slots (`cap=160 -> 0`) frees **`480.12 MiB`** (`758.8 MiB` total headroom below guard), which STILL falls **`-1,413.5 MiB`** short of holding AudioDecoder, buys at most `~5` transformer layers (`~32.8 ms` CPU savings), and incurs a measured **`+60.8 to +85.2 ms/frame`** Backbone decode regression (`0.7792 -> 0.8400 s/f` on 90f; `0.7286 -> 0.8138 s/f` on 29f E2E) from losing `18.8%–19.1%` expert cache hits (`+180–184 MiB/f` H2D).
3. **Phase-Aware Reuse (Arch D) Cannot Share AR Decode Memory:** Backbone (`2,995–3,477 MiB`) and AudioDecoder execute inside every autoregressive decode frame (`frame t backbone -> frame t AudioDecoder -> frame t+1 backbone`), so weights must coexist simultaneously across frames. Modded-DAC (`1,480.0 MiB` peak reserved) already runs *after* `engine.close()` frees all AR VRAM.
4. **Per-Frame PCIe Streaming (Arch E) Is `7×–13×` Slower Than CPU (`707–808 ms/f` Transfer Floor):** Streaming `1,964.00 MiB/frame` of linear weights over PCIe Gen3 x4 at measured **`2.914 GB/s`** (isolated `3 MiB` H2D) or **`2.55 GB/s`** (live `copy_stream` DMA) imposes a pure H2D transfer lower bound of **`706.8 ms` (`2.914 GB/s`) to `807.6 ms` (`2.55 GB/s`) per frame**, dwarfing existing CPU AudioDecoder latency (`61.8 ms` uncontested floor; `93.1–108.7 ms/f` E2E).
5. **Partial Persistent GPU Residency (Arch B) Fits `<= 1` Layer (`< 1%` E2E Impact) & Breaks Bit-Exactness:** The `276.8 MiB` guard margin fits at most **`1` AudioDecoder layer + `1` head (`156.02 MiB` = `7.94%` of linear weights, leaving `120.8 MiB` margin)** (`2` layers = `280.04 MiB > 276.8 MiB` guard). Offloading `156 MiB` saves at most `~5–7 ms/frame` (`< 1%` of `732–816 ms` E2E) while breaking exact CPU BF16 parity (Step 4D already proved CUDA cuBLAS vs CPU BF16 diverges by `mean_abs = 0.0035–0.0036` per layer, flipping early sampled tokens).

**Prototype Decision: NOT JUSTIFIED.** Do **not** build a GPU-resident or partial GPU AudioDecoder prototype on this 4 GB GPU. Maintain the accepted CPU BF16 AudioDecoder under Experiment 11 Candidate A (`num_threads=4`, `num_interop_threads=1`, `affinity={0,1,2,3}`) paired with the accepted Exp 4B + Exp 6 Candidate C GPU Backbone and Exp 9 DAC loader.

---

## 2. Actual GPU VRAM Budget & Lifecycle Timeline

### 2.1 Physical Hardware Budget (Measured Live)
From [exp12_feasibility_data.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment12/exp12_feasibility_data.json) and `nvidia-smi` / `torch.cuda`:

| GPU / Engine Parameter | Measured Value | Notes |
| --- | ---: | --- |
| Physical Device Total (`total_memory`) | **`3,897.50 MiB`** (`4,086,824,960 B`) | NVIDIA GeForce RTX 3050 Laptop GPU |
| Idle Display / Non-PyTorch Used VRAM | `79.75 MiB` | Free before PyTorch CUDA init: `3,817.75 MiB` (`3,815.75 MiB` after init) |
| Safety Ceiling (`HARD_VRAM_RESERVED_LIMIT_MIB`) | **`3,788.80 MiB`** (`3.70 GiB`) | Leaves `~108.7 MiB` buffer to prevent host shared-RAM spill & OOM |
| Dense Backbone (`40` layers + final norm) | **`2,729.87 MiB`** | Loaded during `prefill_backbone`; stays resident through AR decode |
| `audio_decoder.codebook_embeddings.weight` (`GPU`) | **`160.00 MiB`** | `[40960, 2048]` BF16; preloaded on GPU in `__init__` for `_embed_backbone` |
| `lm_head_cand` (Semantic/EOS candidate rows) | **`16.00 MiB`** | `4,097` rows × `2,048` `hidden_size` BF16 (`16,781,312 B` = `16.0039 MiB`) |
| `OnlineVramExpertCache` (`cap = 160` LFU) | **`480.12 MiB`** | `[160, 3_146_496] uint8`; preallocated contiguous pool in `__init__` |
| `Drama3State` Recurrent + Conv1D + KV (`S=52..114`) | `61.88 + 1.02..2.23 MiB` | `30` DeltaNet layers (`61.88 MiB` FP32/BF16) + `10` full-attn KV (`~1–2 MiB`) |
| `gpu_slots[0..1]` + `exp_slots_buf` | `6.00 + 0.03 MiB` | `2 × 3.0007 MiB` ping-pong expert staging + `[8, 2048]` reduction buffer |
| Measured PCIe Gen3 x4 H2D Bandwidth | **`2.914 GB/s`** *(iso)* / **`2.55–2.63 GB/s`** *(live)* | Exp 5 Pass 3 (`1.080 ms` per `3.00 MiB`) / Exp 6 `C_audit` (`1.198 ms`) |

### 2.2 Reconstructed Phase-by-Phase Memory Lifecycle

Sources: [experiment11_baseline.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment11/experiment11_baseline.json), [exp6_audit_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_audit_results.json), [exp8_measurements.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder/exp8_measurements.json), [experiment9_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/dac_loading/experiment9_report.md):

| Lifecycle Stage | GPU Alloc (`MiB`) | GPU Reserved (`MiB`) | CPU Proc RSS (`MiB`) | Active Components on GPU | Usable Headroom Below `3,788.8 MiB` Guard |
| --- | ---: | ---: | ---: | --- | ---: |
| 1. `init_start` (idle Python + CUDA ctx) | `0.0` | `0.0` | `435.1` | Display/CUDA context only (`~81.8 MiB` non-PyTorch) | `3,788.8` |
| 2. `post_init` (`CandidateCEngine.__init__`) | **`662.19`** | **`682.0`** | `1,041.6` | `160` expert pool (`480.1 MiB`) + `codebook_emb` (`160 MiB`) + `lm_head_cand` (`16 MiB`) + `gpu_slots` (`6 MiB`) | `3,106.8` *(pre-backbone only)* |
| 3. `prefill_backbone` (peak) | **`3,477.1`** | **`3,512.0`** | `1,746.1` | + `40` dense layers (`2,729.9 MiB`) + `Drama3State` (`~63 MiB`) + `torch_chunk_gated_delta_rule` scratch (`~12 MiB`) | **`276.8`** |
| 4. `prefill_tower` (`AudioDecoder` prefill, CPU) | `~3,463.1` | `3,512.0` | **`3,794.9`** (`+2,042` Anon) | Same Backbone + Cache frozen idle on GPU; `2,332.3 MiB` `ram_dense` faults into CPU RAM (`-2,351 MiB` page cache) | **`276.8`** |
| 5. `autoregressive_decode` (`f00..f89`) | **`3,465.0` steady / `3,477.1` max** | **`3,512.0`–`3,516.0`** | `4,039–4,068` | Backbone + `160`-expert cache (`779.99 MiB/f` H2D misses) + `lm_head_cand` (`~2.4 ms`) + `AudioDecoder` on CPU (`93–108 ms/f`) | **`272.8`–`276.8`** |
| 6. `engine.close()` + `gc` (`pre-DAC`) | **`~0.0`** | **`~0.0`** | Releases AR state | All `3,512 MiB` Backbone & LFU cache explicitly freed before DAC load | `3,788.8` |
| 7. `load_drama3_codec_exp9` + `vocode` | **`1,280.2` load / `1,431.7` peak** | **`1,480.0` peak** | `1,140.6` *(isolated)* | Exp 9 DAC quantizer + decoder only (`encoder` pruned `-333.1 MiB` H2D, `0.995 s` load + `0.122 s` vocode E2E) | `2,308.8` *(never coexists with AR)* |

*(Note: During Exp 11 `E2E` runs, external host GPU usage of `958–1,935 MiB` intermittently pushed `torch_chunk_gated_delta_rule` in `prefill_backbone` to `CUDA OutOfMemoryError` because total capacity is only `3,897.5 MiB`—demonstrating that even the `276.8 MiB` guard margin is vital in real multi-process operation.)*

---

## 3. Complete AudioDecoder Tensor Placement Inventory (`192` Tensors = `2,332.27 MiB`)

Verified directly against `models/drama-3/model.safetensors.index.json` headers and `experiment11_baseline.json` ([exp12_feasibility_data.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/audio_decoder_locality/experiment12/exp12_feasibility_data.json)):

### 3.1 Architecture Totals
- **All `192` AudioDecoder tensors (`bfloat16`):** **`2,445,558,784 B` = `2,332.2666 MiB`**
- **`87` Dense Linear Weights:** **`2,059,403,264 B` = `1,964.0000 MiB` (`84.21%`)** — 100% scanned densely every decode frame (`M=1` GEMV).
- **`105` Non-Linear Tensors:** **`386,155,520 B` = `368.2666 MiB` (`15.79%`)**:
  - `14` Embedding tables (`368.0000 MiB`): `1` global `audio_decoder.codebook_embeddings.weight` (`160.0000 MiB`, **already GPU-resident in `CandidateCEngine`**) + `13` per-layer tables (`208.0000 MiB`, sparse 1-row `4 KiB` lookup per layer per frame).
  - `91` RMSNorm weights (`0.2666 MiB`): `65 × [2048]` + `26 × [256]`, densely read (`267 KiB/frame`).
- **Excluding already-GPU-duplicated `codebook_embeddings.weight` (`160.00 MiB`):** Unique CPU AudioDecoder residency = **`2,172.2666 MiB`**.

### 3.2 Exact Per-Tensor Template Within Each Layer (`14` Tensors = `156.0205 MiB/Layer`)

All `13` transformer layers (`audio_decoder_mtp_shared.layers.0..3` and `audio_decoder_mtp.layers.0..8`) share the identical parameter structure (plus `heads.0..8` on MTP layers):

| Suffix / Parameter | Shape | Dtype | Size (`MiB`) | Category | Per-Frame Access Pattern | Persist Across Frames? | Layer Dependency |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `semantic_embedding.weight` *(shared)* / `codebook_embedding.weight` *(MTP)* | `[4096, 2048]` | `BF16` | `16.0000` | Sparse Emb | `1` row (`4 KiB`) indexed via `code_ids` | Yes | Depends on `cb0` *(shared)* or `codes[r]` *(MTP `r`)* |
| `enorm.weight` | `[2048]` | `BF16` | `0.0039` | RMSNorm | Dense (`4 KiB`) | Yes | Normalizes `emb` |
| `hnorm.weight` | `[2048]` | `BF16` | `0.0039` | RMSNorm | Dense (`4 KiB`) | Yes | Normalizes `hidden_states` from prior layer |
| `eh_proj.weight` | `[2048, 4096]` | `BF16` | `16.0000` | Dense Linear | **100% dense scan** | Yes | Consumes `[enorm(emb); hnorm(h)]` |
| `transformer_layer.attention_norm.weight` | `[2048]` | `BF16` | `0.0039` | RMSNorm | Dense (`4 KiB`) | Yes | Normalizes `mixed` |
| `transformer_layer.attention.wqkv.weight` | `[9216, 2048]` | `BF16` | `36.0000` | Dense Linear | **100% dense scan** | Yes | Emits `q, gate, k, v` |
| `transformer_layer.attention.q_norm.weight` | `[256]` | `BF16` | `0.0005` | RMSNorm | Dense (`512 B`) | Yes | Normalizes `q` |
| `transformer_layer.attention.k_norm.weight` | `[256]` | `BF16` | `0.0005` | RMSNorm | Dense (`512 B`) | Yes | Normalizes `k` |
| `transformer_layer.attention.wo.weight` | `[2048, 4096]` | `BF16` | `16.0000` | Dense Linear | **100% dense scan** | Yes | Consumes `attended * sigmoid(gate)` + KV cache |
| `transformer_layer.ffn_norm.weight` | `[2048]` | `BF16` | `0.0039` | RMSNorm | Dense (`4 KiB`) | Yes | Normalizes `res1` |
| `transformer_layer.feed_forward.w1.weight` | `[6144, 2048]` | `BF16` | `24.0000` | Dense Linear | **100% dense scan** | Yes | SwiGLU gate projection |
| `transformer_layer.feed_forward.w3.weight` | `[6144, 2048]` | `BF16` | `24.0000` | Dense Linear | **100% dense scan** | Yes | SwiGLU up projection |
| `transformer_layer.feed_forward.w2.weight` | `[2048, 6144]` | `BF16` | `24.0000` | Dense Linear | **100% dense scan** | Yes | SwiGLU down projection |
| `final_layernorm.weight` | `[2048]` | `BF16` | `0.0039` | RMSNorm | Dense (`4 KiB`) | Yes | Emits `h` to next layer / head |
| *(MTP `r` only)* `audio_decoder_mtp.heads.{r}.weight` | `[4096, 2048]` | `BF16` | `16.0000` | Dense Linear | **100% dense scan** | Yes | Consumes `h_mtp_{r}` -> samples `cb_{r+1}` |

### 3.3 Sequential Chain Summary Across All `23` Logical Groups

| Group / Layer ID | Tensors | Total (`MiB`) | Linear (`MiB`) | Emb (`MiB`) | Norm (`KiB`) | Strict Upstream Dependency |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `audio_decoder.codebook_embeddings` *(global)* | `1` | `160.0000` | `0.00` | `160.00` | `0.00` | Prior frame `input_frame` (`GPU` copy exists) |
| `audio_decoder_mtp_shared.layers.0..3` (`4` layers) | `56` (`14×4`) | `624.0820` | `560.00` | `64.00` | `84.00` | Serial `shared.0 -> shared.1 -> shared.2 -> shared.3` |
| `audio_decoder_mtp.layers.0..8` (`9` layers) | `126` (`14×9`) | `1,404.1846` | `1,260.00` | `144.00` | `189.00` | Each `mtp.r` depends on `mtp.(r-1)` + `sample(heads.(r-1))` |
| `audio_decoder_mtp.heads.0..8` (`9` heads) | `9` (`1×9`) | `144.0000` | `144.00` | `0.00` | `0.00` | Interleaved `mtp.r -> head.r -> sample -> mtp.(r+1)` |
| **Total AudioDecoder (`ram_dense`)** | **`192`** | **`2,332.2666`** | **`1,964.00`** | **`368.00`** | **`273.00`** | **Length-13 serial chain + 9 serial samples** |

---

## 4. Quantitative Residency Architectures Evaluation (`A`–`E`) & Performance Model

*Data attribution:* **M** = directly measured in this system/repo; **L** = exact mathematical lower bound from measured bytes and measured PCIe `2.914 GB/s` / `2.55 GB/s` bandwidth; **E** = analytical model estimate.

| Architecture | Extra VRAM Required (`MiB`) | Total Peak VRAM (`MiB`) | Fits `3,788.8 MiB` Guard? | AD H2D / Frame (`MiB`) | AD Transfer Lower Bound (`ms/f`) [**L**] | Est. AD Latency (`ms/f`) | Backbone Cache / NVMe Impact [**M/E**] | Parity Impact | Est. E2E Frame (`ms`) & Verdict |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| **Baseline (CPU BF16 + Cand A)** | `0.0` | `3,512.0` [**M**] | **Yes** (`+276.8`) | `0.0` [**M**] | `0.0` [**L**] | `61.8` floor / `93.1–108.7` E2E [**M**] | `18.8%–19.1%` hit rate, `250–346 MiB/f` NVMe [**M**] | **Exact** (`319/319`) [**M**] | **`732–816 ms/f` (`RETAINED`)** |
| **A. Full GPU Residency** | `+2,172.3` *(excl. 160 MiB dup)* / `+2,332.3` | **`5,684.3`–`5,844.3`** | **NO** (**`-1,895` to `-2,055` deficit**) | `0.0` | `0.0` *(if resident)* | *Hypothetical GPU: ~13–17 ms* [**L**] *(UNATTAINABLE)* | Cannot coexist with Backbone + Cache | CUDA ULP shift vs CPU [**M** in 4D] | **Infeasible (OOM by ~2 GiB)** |
| **B1. Partial Persistent (`MTP8+Head8`)** | `+140.0` *(linear+norm)* to `+156.0` | **`3,652`–`3,668`** | **Yes** (`+120.8` margin) | `~0.01` (`h`+`emb`) | `< 0.1` [**L**] | `~87–102 ms` [**E**] (`-5` to `-7 ms` max) | Neutral (`cap=160` intact), tighter prefill margin | **Diverges** (Step 4D `0.0036` ULP shift) | **`~726–810 ms` (`<1%`, REJECT)** |
| **B3. Partial Persistent (`9× Heads`)** | `+144.0` | **`3,656.0`** | **Yes** (`+132.8` margin) | `~0.07` (`18` syncs!) | `~0.1` + `18` syncs | `~90–106 ms` [**E**] (`-1` to `-3 ms` net) | Neutral (`18` sync barriers on CPU/GPU) | **Diverges** (head BF16 ULP shift) | **`~730–815 ms` (`<0.4%`, REJECT)** |
| **C. Displace Expert Cache (`cap=160→0`)** | `+480.1` freed (`758.8` budget, `-1,413.5` short of full AD) | **`3,730`** *(for `5` layers `700 MiB`)* | Partial only (`<=5/13` layers) | `~0.01` | `< 0.1` | `~60–75 ms` [**E**] (`-28` to `-33 ms` saved) | **`19.1% → 0.0%` hits**, **`+180–184 MiB/f` H2D**, **`+60.8` to `+85.2 ms/f` Backbone penalty** [**M** in 4B] | **Diverges** (CPU/CUDA hybrid) | **`+28 to +55 ms/f` SLOWER (REJECT)** |
| **D. Phase-Aware VRAM Reuse** | `0` net *(+`12.1 MiB` prefill delta)* | `5,684+` *(AR live)* | **NO** | N/A | N/A | N/A | Already applied between AR & DAC (`engine.close()`); AR Backbone & AD alternate every frame | N/A | **Infeasible (no decode window)** |
| **E. Per-Frame PCIe Streaming (`1,964 MiB/f`)** | `~72` *(2×36 MiB staging)* | **`~3,584`** *(+`1,964 MiB` pinned CPU RAM)* | Tight (`+205` guard margin) | **`1,964.0`** [**M**] | **`706.8` (`2.914 GB/s`) to `807.6` (`2.55 GB/s`)** [**L**] | **`>= 720–820 ms/f`** [**L+E**] | Heavy pinned RAM pressure (`-2 GiB` page cache -> higher cold NVMe!) | **Diverges** | **`+620 to +720 ms/f` SLOWER (REJECT)** |

### 4.1 Key Quantitative Transfer & Trade-Off Derivations
1. **PCIe Streaming Transfer Lower Bound (Arch E):**
   - `1,964.00 MiB = 2,059,403,264 B` (`2.0594 GB` decimal) of BF16 linear weights streamed per frame.
   - Using **measured isolated 3 MiB H2D (`2.9135 GB/s`, Exp 5 Pass 3):** `2.059403 GB / 2.913517 GB/s = 706.84 ms/frame` minimum H2D transfer time—ignoring weight staging (`~36–72 MiB` pinned copies), `87` launch barriers, non-linear layers, and GPU kernel time.
   - Using **measured live `copy_stream` DMA (`2.55 GB/s`, Exp 5 Pass 2; `2.63 GB/s`, Exp 6 `C_audit`):** `2.059403 GB / 2.55 GB/s = 807.61 ms/frame` (`~784 ms/f` at `2.63 GB/s`). Adding `~2.0 GiB` of pinned host RAM would simultaneously evict OS page cache and trigger **Step 4D / Exp 5-style cold NVMe & swap stalls** on `candidate_cache` misses.
2. **Expert Cache Displacement vs Backbone Latency (Arch C) & Dense Displacement Check (Exp 4 Step 4D):**
   - Measured `Step 4B` vs `Ctrl none` (`cap=0`): freeing `480.12 MiB` cuts decode cache hit rate from **`19.13%` → `0.00%`** (`90f`) / **`18.77%` → `0.00%`** (`29f E2E`), forcing `+183.6 MiB/f` (`90f`) / `+180.2 MiB/f` (`29f`) extra PCIe H2D + cold NVMe stalls and degrading frame latency by **`+60.8 ms/f`** (`0.7792 -> 0.8400 s/f`) on `long90` and **`+85.2 ms/f`** (`0.7286 -> 0.8138 s/f`) on `hello` E2E. Even allocating the freed `480.1 MiB + 276.8 MiB` (`5` AudioDecoder layers = `700 MiB`) saves at most `~32.8 ms/f` CPU work while adding `+60.8 to +85.2 ms/f` Backbone latency = **net `+28 to +52 ms/f` regression**.
   - Furthermore, **Experiment 4 Step 4D** empirically disproved displacing dense Backbone layers (`~68.2 MiB/layer`) to CPU to create VRAM (`Step 4D-K8`: `0.8506 s/f`, `+71.4 ms`; `Step 4D-K16`: `0.7808 s/f`, `+1.6 ms`, plus `+1,086 MiB` RSS and `-1,302 MiB` OS page cache): moving `1,964 MiB` of AudioDecoder to GPU by displacing `~28–30` dense Backbone layers (`~1,964 MiB`) to CPU would simply swap `~68–100 ms` of Backbone dense CPU compute + `~60` sync boundaries for AudioDecoder GPU compute, yielding zero net VRAM gain and heavy page-cache/sync regression.

---

## 5. Bottlenecks, Risks & Rejection Rationale

1. **Strict Hardware Capacity Ceiling:** `3,897.5 MiB` total VRAM (`~3,815.8 MiB` post-init free; `3,788.8 MiB` guard) cannot simultaneously host the dense 40-layer Backbone (`2,729.87 MiB`), global embeddings/state (`~243 MiB`), `160`-expert cache (`480.12 MiB`), AND the `2,172.27 MiB` BF16 AudioDecoder.
2. **Host Shared-GPU Contention & Prefill Workspace Risk:** Operating even closer than `276.8 MiB` to `3,897.5 MiB` (e.g., `Arch B` pushing reserved VRAM to `3,668–3,788 MiB`) narrows prefill `torch_chunk_gated_delta_rule` buffer safety and risks OS shared-memory spilling (`+10×` latency) or immediate CUDA OOM when desktop/Xorg processes allocate VRAM.
3. **BF16 Numerical Divergence Under Hybrid CPU/GPU Splits:** Per Experiment 4 Step 4D (`experiment4_step4d_report.md` Section 4), splitting `BF16` GEMVs between CPU (`F.linear`) and CUDA cuBLAS alters rounding order (`mean_abs = 0.0035–0.0036`, `max_abs = 0.0625`), breaking strict `297/297` and `319/319` CPU reference token parity.
4. **Explicit Summary of Rejected Architectures:**
   - **Arch A (`Full GPU Residency`):** Rejected — `5,684–5,844 MiB` required exceeds hardware limit by `-1.85` to `-2.01 GiB`.
   - **Arch B (`Partial Persistent GPU`):** Rejected — `276.8 MiB` headroom limits placement to at most `1` transformer layer + `1` head (`156.02 MiB`, `7.94%` of linears), delivering `< 1%` (`~5–7 ms`) E2E ceiling while risking prefill OOM and breaking strict CPU bit-exact parity.
   - **Arch C (`Expert Cache Displacement`):** Rejected — freeing `480.1 MiB` still fails full residency (`-1,413.5 MiB`), forces a measured `+60.8 to +85.2 ms/f` Backbone regression that outweighs partial AudioDecoder offloading (`~33 ms/f`), and yields net `+28 to +55 ms/f` slowdown.
   - **Arch D (`Phase-Aware Reuse`):** Rejected — Backbone and AudioDecoder execute inside every autoregressive decode step (`no inter-frame eviction possible`), while AR-vs-DAC phase reuse (`engine.close()` freeing `3,512 MiB` before `1,480 MiB` Exp 9 DAC) is already maximally exploited.
   - **Arch E (`PCIe Streaming Hybrid`):** Rejected — `1,964 MiB/f` H2D over PCIe Gen3 x4 (`2.55–2.914 GB/s`) imposes a `707–808 ms/f` transfer floor (`7×–13×` slower than CPU AudioDecoder) and pressures page cache with `+2 GiB` pinned RAM.

---

## 6. Recommended Path & Prototype Verdict

- **Recommendation:** Retain the accepted baseline stack (**GPU-resident 40-layer Backbone + 160-expert Adaptive LFU VRAM cache** via Exp 4B/Exp 6 Candidate C, **CPU BF16 AudioDecoder** under Exp 11 Candidate A's pinned 4-core runtime, and **Exp 9 meta-init/encoder-pruned Modded-DAC**).
- **Separate Controlled Prototype Justified?** **NO (`NOT JUSTIFIED`).** Neither full, partial, cache-displacing, phase-reusing, nor PCIe-streamed BF16 GPU residency can yield a meaningful E2E latency reduction on `3,897.5 MiB` VRAM without changing precision (`INT8`/weight-size reduction on CPU, as noted previously in Experiment 8) or moving to a larger-VRAM GPU (`>= 8 GiB` to hold both `3.5 GiB` Backbone+Cache and `2.17 GiB` AudioDecoder simultaneously).

*Stopped cleanly after completing the strictly read-only Experiment 12 feasibility report. Awaiting your approval before any further action.*
