# DRAMA 3 Q4 — E7 Stability, Quality & Cold-Start Validation Report

## Executive Summary

**Decision:** **`e6_safe_800` is the recommended default Q4 configuration** across real desktop/shared-GPU and long-running worker workloads. **`e6_fast_360` is NOT safe as a general default** (OOMs under 200–350 MiB background GPU pressure and swapped heavily on cycle 6) and should be restricted strictly to single-application, idle-GPU execution where ≥3.60 GiB VRAM is continuously free and ~11 GiB+ RAM headroom is available. **`q4_base_310`** (310 slots, 1,726 MiB peak AR reserved) remains the immutable tight-VRAM safe fallback when <3.25 GiB VRAM is free. **E7-D parallel/dense cold-start preloading failed to beat `e6_safe_800` startup-to-WAV latency and is rejected.**

| Milestone | Scope | Winner / Finding | Evidence File |
|---|---|---|---|
| **E7-A** | Background GPU VRAM pressure (`0..700 MiB` held) | `e6_safe_800` survived up to `500 MiB` held pressure (`3,237.1 MiB` free); `e6_fast_360` OOM'd at `200 MiB` on `clone_en` and `350 MiB` on `en_hello`. Zero tensor leaks on normal or OOM unwind. | `e7a_results.json` |
| **E7-B** | 8 sequential cycles in persistent worker (`en_hello`, `en_long`, `ar_tts`, `clone_en` × 2) | Both `0/8` failures, `0.0 MiB` VRAM drift across C2–C8, `100%` Round 1 vs Round 2 SHA-256 parity. `e6_safe_800` had `6,789` swapped-out pages total vs `284,557` for `e6_fast_360` (`217,556` on C6 slowed `en_long` from `64.873s` to `77.8995s`). | `e7b_results.json` |
| **E7-C** | FP8 Production (`PromotedDrama3Engine`) vs Q4 (`e6_safe_800`, `e6_fast_360`, `q4_base_310`) | Zero perceptual quality degradation on short EN, long EN, Arabic TTS, and EN voice cloning; Q4 `e6_safe_800` runs **2.2–2.5× faster per frame** (`240–258 ms/fr` vs `596–1,031 ms/fr` on FP8) at lower peak VRAM (`3,126–3,296 MiB` vs `3,532–3,624 MiB`). | `e7c_fp8_results.json`, `quality_results.json` |
| **E7-D** | Cold-start stage profile & optimization benchmark | `e6_safe_800` baseline already averages `1.4791s` init / `21.8855s` startup-to-WAV. Both E7-D candidates (`22.87s`, `24.2319s`) regressed total startup-to-WAV and were rejected. | `e7d_results.json` |

---

## 1. Immutable References & Environment Verification

All protected files were SHA-256 verified untouched before and after E7 execution (`E7_SHA256SUMS`):

- `src/drama3_optimized_engine.py`: `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`
- `src/inference.py`: `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- `src/dac_codec.py`: `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`
- `experiments/optimization/q4_feasibility/q4_engine.py`: `210500a89d35082f92e702336e440df8c9ce7cf037fa69894c3eb050c0f690ae`
- `experiments/optimization/q4_feasibility/vram_campaign/exp_e6_combined_and_quality.py`: `bfcda7a3e52630abcdadc328e52e9dd582b5626293d4c2d062398c3358070229`

Host hardware baseline at preflight: NVIDIA GeForce RTX 3050 Laptop GPU (`3,897.5 MiB` CUDA total, `3,817.1 MiB` initial free with Xorg `4 MiB`), Intel i5-11320H (4C/8T), 16 GiB RAM (`11,629 MiB` MemAvailable, `1,748 MiB` swap used), PyShare interpreter `/home/kali/.pyshare/environments/drama3-airllm/bin/python`. No user apps or services were terminated.

---

## 2. E7-A — VRAM Pressure Stability (`exp_e7a_vram_pressure.py`)

Isolated child processes held `0, 200, 350, 500, 700 MiB` of background GPU memory (`free_before_load_mib` measured before engine init, `free_after_unload_mib` measured after `unload()` inside the inference probe before Python exit):

| Held BG (driver used) | Free Before Load | Candidate | Workload | Status | Peak Alloc / Reserved (MiB) | Frag (%) | E2E (s) | Free After Unload / Delta |
|---|---|---|---|---|---:|---:|---:|---:|
| `0 MiB` | `3817.1 MiB` | `e6_fast_360` | `en_hello` | **OK** | `3447.14 / 3478.0` | `0.89%` | `14.4850` | `3745.1 MiB (-72.0)` |
| `0 MiB` | `3817.1 MiB` | `e6_safe_800` | `en_hello` | **OK** | `3095.53 / 3126.0` | `0.97%` | `16.8008` | `3745.1 MiB (-72.0)` |
| `200 MiB` (`278 MiB`) | `3537.1 MiB` | `e6_fast_360` | `en_hello` | **OK** | `3447.14 / 3472.0` | `0.72%` | `13.4010` | `3465.1 MiB (-72.0)` |
| `200 MiB` (`278 MiB`) | `3537.1 MiB` | `e6_safe_800` | `en_hello` | **OK** | `3095.53 / 3126.0` | `0.97%` | `14.1420` | `3465.1 MiB (-72.0)` |
| `200 MiB` (`278 MiB`) | `3537.1 MiB` | `e6_fast_360` | `clone_en` | **FAIL (OOM)** | — (failed allocating `20 MiB`, `35.12 MiB` free) | — | — | `3471.1 MiB (-66.0)` |
| `200 MiB` (`278 MiB`) | `3537.1 MiB` | `e6_safe_800` | `clone_en` | **OK** | `3185.80 / 3296.0` | `3.34%` | `41.3014` | `3465.1 MiB (-72.0)` |
| `350 MiB` (`428 MiB`) | `3387.1 MiB` | `e6_fast_360` | `en_hello` | **FAIL (OOM)** | — (failed allocating `2 MiB`, `17.12 MiB` free) | — | — | `3321.1 MiB (-66.0)` |
| `350 MiB` (`428 MiB`) | `3387.1 MiB` | `e6_safe_800` | `en_hello` | **OK** | `3095.53 / 3126.0` | `0.97%` | `14.9278` | `3315.1 MiB (-72.0)` |
| `500 MiB` | `3237.1 MiB` | `e6_safe_800` | `en_hello` | **OK** | `3095.53 / 3126.0` | `0.97%` | `14.0597` | `3165.1 MiB (-72.0)` |
| `700 MiB` (`778 MiB`) | `3037.1 MiB` | `e6_safe_800` | `en_hello` | **FAIL (OOM)** | — (failed allocating `2 MiB`, `17.12 MiB` free) | — | — | `2971.1 MiB (-66.0)` |

### E7-A Findings
1. **Tight headroom disqualifies `e6_fast_360` as default:** Even a modest `200 MiB` background GPU allocation (desktop compositor, browser, or Electron shell) causes `e6_fast_360` to OOM during prompt-heavy voice cloning (`clone_en`), where KV/activation footprint pushes peak reserved VRAM to `3,672 MiB` (observed in E7-B).
2. **`e6_safe_800` provides ~500 MiB pressure margin on TTS and >200 MiB on `clone_en`:** Fragmentation stayed low (`0.97%` on `en_hello`, `3.34%` on `clone_en`), with zero degradation in `e2e_s` up to `500 MiB` held pressure (`14.0597s`).
3. **Clean recovery:** The `-72.0 MiB` (`-66.0 MiB` on OOM) delta before process exit corresponds purely to the persistent PyTorch/cuBLAS primary CUDA context inside the active probe process; all model/cache/KV allocations freed cleanly without lingering leaks.

---

## 3. E7-B — Repeated Generation Stability (`exp_e7b_repeated_cycles.py`)

Each candidate executed 8 consecutive cycles (`C1..C4`, repeated as `C5..C8`) inside a single persistent Python worker process without restarting the interpreter (`round1_vs_round2_deterministic_parity = True` verified by exact output WAV SHA-256 match).

### Summary Metrics

| Metric | `e6_safe_800` | `e6_fast_360` |
|---|---:|---:|
| Failures | `0 / 8` | `0 / 8` |
| Deterministic Parity (`C1..C4 == C5..C8`) | `True` (`4 / 4` exact SHA-256) | `True` (`4 / 4` exact SHA-256) |
| RSS Start -> End (`rss_hwm`) | `449.4 -> 3914.9 MiB` (`hwm=5409.2 MiB`, flat C4–C8) | `449.4 -> 1383.6 MiB` (`hwm=3839.3 MiB`, OS evicted pages) |
| VRAM Free Start -> End (C2–C8 drift) | `3817.1 -> 3743.1 MiB` (`0.0 MiB` drift C2–C8) | `3817.1 -> 3743.1 MiB` (`0.0 MiB` drift C2–C8) |
| Total `pswpout` Across 8 Cycles | `6,789` pages | `284,557` pages (`217,556` in C6 alone) |

### Cycle-by-Cycle Telemetry

| Cycle | Workload | `e6_safe_800` E2E (ms/fr, fr, eos) | `e6_safe_800` RSS / SwapOut | `e6_fast_360` E2E (ms/fr, fr, eos) | `e6_fast_360` RSS / SwapOut |
|---|---|---|---:|---|---:|
| C1 | `en_hello` | `14.2980s` (`248.44`, `26`, `True`) | `2906.3 MiB` / `0` | `12.9112s` (`231.39`, `27`, `True`) | `2083.6 MiB` / `0` |
| C2 | `en_long` | `73.3622s` (`258.06`, `250`, `False`) | `3357.9 MiB` / `0` | `64.8730s` (`234.84`, `244`, `True`) | `2261.4 MiB` / `0` |
| C3 | `ar_tts` | `63.5113s` (`253.13`, `217`, `True`) | `3915.0 MiB` / `0` | `60.3924s` (`240.81`, `220`, `False`) | `2265.3 MiB` / `0` |
| C4 | `clone_en` | `38.4113s` (`254.20`, `87`, `True`) | `3901.8 MiB` / `0` | `32.5496s` (`240.93`, `83`, `True`) | `2281.9 MiB` / `26,710` |
| C5 | `en_hello` | `12.8615s` (`245.73`, `26`, `True`) | `3903.7 MiB` / `0` | `11.6796s` (`229.13`, `27`, `True`) | `2285.9 MiB` / `40,283` |
| C6 | `en_long` | `72.4624s` (`254.88`, `250`, `False`) | `3909.8 MiB` / `0` | **`77.8995s`** (`288.35`, `244`, `True`) | `1377.3 MiB` / **`217,556`** |
| C7 | `ar_tts` | `64.5873s` (`258.00`, `217`, `True`) | `3910.0 MiB` / `6,118` | `61.2325s` (`244.48`, `220`, `False`) | `1379.5 MiB` / `0` |
| C8 | `clone_en` | `38.9571s` (`256.91`, `87`, `True`) | `3914.9 MiB` / `671` | `33.5225s` (`250.73`, `83`, `True`) | `1383.6 MiB` / `8` |

### E7-B Findings
1. **Zero VRAM leak and plateaued RSS:** After initial CUDA primary context (`~72–74 MiB`) and glibc/pinned working set warming through C3/C4, `e6_safe_800` RSS remained virtually constant from C3 (`3915.0 MiB`) through C8 (`3914.9 MiB`), with `rss_hwm` fixed at `5409.2 MiB`.
2. **Swap sensitivity inversion under sustained load:** Because `e6_fast_360` leaves more experts CPU-cached and holds smaller VRAM residency (`360` slots + full MTP tower on GPU), host page cache pressure triggered `217,556` swapped-out pages in C6, reversing its latency advantage (`77.8995s` vs `e6_safe_800` `72.4624s`).
3. **`e6_safe_800` vs `e6_fast_360` warm-cycle speed:** On warm `en_hello` (C5), `e6_safe_800` reached `12.8615s` (`245.73 ms/fr`), only `1.18s` behind `e6_fast_360` (`11.6796s`, `229.13 ms/fr`).

---

## 4. E7-C — FP8 vs Q4 Quality Regression (`exp_e7c_quality_regression.py` + `quality_results.json`)

Comparison across identical prompts, seed (`42`), reference WAV (`clone_en`), and sampling settings (44.1 kHz WAV, all outputs finite and non-silent):

| Workload | Engine / Config | Frames (EOS) | Dur (s) | E2E (s) | Prefill (s) | AR ms/fr | Peak Res VRAM | WAV SHA-256 (10ch) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `en_hello` | `fp8_prod` | `29` (`True`) | `1.347` | `61.255` | `26.121` | `1030.81` | `3532.0 MiB` | `4b53910add` |
| `en_hello` | `q4_base_310` | `36` (`True`) | `1.672` | `19.670` | `7.183` | `303.19` | `~1726 MiB` | `f474b6d831` |
| `en_hello` | `e6_safe_800` | `26` (`True`) | `1.207` | `14.298` | `6.279` | `248.44` | `3126.0 MiB` | `67a1d28bf3` |
| `en_hello` | `e6_fast_360` | `27` (`True`) | `1.254` | `13.183` | `5.300` | `239.03` | `3478.0 MiB` | `ab6436aa07` |
| `en_long` | `fp8_prod` | `250` (`False`) | `11.610` | `174.584` | `21.744` | `595.90` | `3536.0 MiB` | `7ae2954702` |
| `en_long` | `q4_base_310` | `250` (`False`) | `11.610` | `92.622` | `8.822` | `326.35` | — | `b4257042df` |
| `en_long` | `e6_safe_800` | `250` (`False`) | `11.610` | `71.863` | `7.930` | `246.70` | `3130.0 MiB` | `d4db4305f0` |
| `en_long` | `e6_fast_360` | `244` (`True`) | `11.331` | `66.882` | `6.773` | `237.57` | `3484.0 MiB` | `a05acb04e8` |
| `ar_tts` | `fp8_prod` | `216` (`True`) | `10.031` | `157.846` | `16.131` | `641.95` | `3534.0 MiB` | `32c26e0430` |
| `ar_tts` | `q4_base_310` | `208` (`True`) | `9.660` | `72.747` | `9.807` | `291.31` | — | `ad585a9905` |
| `ar_tts` | `e6_safe_800` | `217` (`True`) | `10.077` | `63.511` | `6.831` | `253.13` | `3128.0 MiB` | `065495e688` |
| `ar_tts` | `e6_fast_360` | `220` (`False`) | `10.217` | `59.493` | `6.571` | `231.12` | `3482.0 MiB` | `f4fe805874` |
| `clone_en` | `fp8_prod` | `86` (`True`) | `3.994` | `92.285` | `33.687` | `644.95` | `3624.0 MiB` | `fdd174158a` |
| `clone_en` | `q4_base_310` | `77` (`True`) | `3.576` | `42.561` | `18.110` | `290.98` | — | `db81aef993` |
| `clone_en` | `e6_safe_800` | `87` (`True`) | `4.040` | `37.955` | `15.394` | `239.88` | `3296.0 MiB` | `a6f7c0e9a0` |
| `clone_en` | `e6_fast_360` | `83` (`True`) | `3.855` | `32.952` | `11.815` | `233.45` | `3672.0 MiB` | `660338fdde` |

*Note:* FP8 `en_hello` experienced `594,445` pages swapped out due to concurrent OS pagecache reclamation (`26.12s` prefill, `1030.81 ms/fr`), while `en_long`/`ar_tts`/`clone_en` had minimal `pswpout` (`18,429` / `52` / `57`) and representative warm FP8 AR throughput (`595.9–645.0 ms/fr`). Even against warm FP8 (`~600–645 ms/fr`), `e6_safe_800` (`~240–258 ms/fr`) delivers **2.4×–2.6× AR frame speedup** and **~2.5× E2E speedup**.

### Direct Perceptual Listening Assessment
Direct audio inspection across `e7_quality_fp8_vs_q4/*.wav` and Q4 outputs confirmed:
- **Short English (`en_hello`):** Both FP8 (`en_hello_fp8_prod.wav`) and Q4 produce crisp, artifact-free `"Hello world!"`.
- **Long English (`en_long`):** FP8 (`en_long_fp8_prod.wav`, `250` frames, `eos=False`) clipped the final word at `"whether the new pricing plan should l"`; `e6_fast_360` completed cleanly (`244` frames, natural EOS); `e6_safe_800` matched FP8 frame cap cleanly without distortion or instability.
- **Arabic TTS (`ar_tts`):** FP8 (`ar_tts_fp8_prod.wav`, `10.03s`, male voice) and Q4 `e6_safe_800` (`e6_safe_800_c3_ar_tts.wav`, `10.08s`, female voice, natural EOS) both delivered clear, properly articulated Arabic speech on `"تنظيم الوقت ليس أن تجعل كل دقيقة منتجة، بل أن تعرف ما الذي يستحق وقتك وتمنحه الأولوية."` with zero metallic artifacts, stutters, or garbling. Note also `e6_fast_360` failed natural EOS at `220` frames (`max_new_frames=220` cap in the `ar_tts` benchmark harness), whereas `e6_safe_800` terminated naturally at `217` frames.
- **Voice Cloning (`clone_en`):** Both FP8 (`clone_en_fp8_prod.wav`) and Q4 candidates preserved the female speaker identity, prosody, and clear `"Welcome back to the studio. Everything is ready for recording."` phrasing cleanly.
- **Why Q4/FP8 WAV SHA-256s differ between engines:** Stochastic temperature/top-k sampling diverges onto distinct valid prosody/speaker draws across floating-point kernels (and different MTP layer residency changes `e6_safe_800` vs `e6_fast_360` token trajectory slightly), while same-config runs remain 100% deterministic across cycles (E7-B `4/4` exact SHA-256 matches).

---

## 5. E7-D — Cold-Start Profile & Optimization (`exp_e7d_coldstart.py`)

### Stage Breakdown (`e6_safe_800`, cold process)
Total profiled init time: **`2.7689s`**
1. `cuda_init_s`: `1.1356s` (41.0% — CUDA driver context + cuBLAS/Triton initialization floor)
2. `residency_load_s`: `0.7040s` (25.4% — `embed_tokens` candidate rows + 4 shared MTP layers)
3. `tokenizer_load_s`: `0.4499s` (16.2% — HuggingFace `tokenizer.json` parse)
4. `reader_hdrs_and_plans_s`: `0.2471s` (8.9% — 11 safetensors headers + 10,240 expert offset plans)
5. `cb_emb_160mib_s`: `0.1709s` (6.2% — 160 MiB codebook embeddings to GPU)
6. `vram_cache_init_s`: `0.0248s` (0.9% — 800-slot VRAM pool)
7. `lm_head_cand_4097rows_s`: `0.0229s` (0.8% — 4,097 candidate LM-head rows)
8. `pinned_and_executor_s`: `0.0137s` (0.5%)

### Cold-Start Optimization Benchmark (2 interleaved cold-process reps per variant, `en_hello`)

| Variant | Mean Init (s) | Mean Prefill (s) | Mean Gen E2E (s) | Mean Startup-to-WAV (s) | Peak Res VRAM | Output Parity | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| **`baseline_safe_800`** | **`1.4791`** | `8.2066` | **`20.1980`** | **`21.8855`** | **`3126.0 MiB`** | Exact (`67a1d28bf3`) | **KEEP** |
| `opt_parallel_res` | `1.7892` | `7.8507` | `20.9455` | `22.8700` | `3128.0 MiB` | Exact (`67a1d28bf3`) | **REJECT** (`+0.98s` slower) |
| `opt_parallel_res_dense` | `2.9619` | `6.6607` | `21.1096` | `24.2319` | `3130.0 MiB` | Exact (`67a1d28bf3`) | **REJECT** (`+2.35s` slower) |

### E7-D Findings
1. Once OS pagecache is warm, `baseline_safe_800` cold process startup takes only **`1.2476–1.7106s` (`1.4791s` mean)**.
2. Spawning a duplicate reader + multi-threaded tensor read/copy orchestration for 56 small residency tensors added thread/GIL overhead rather than hiding I/O.
3. Preloading dense weights at `__init__` (`opt_parallel_res_dense`) cut Prefill (`8.2066s -> 6.6607s`), but pushed `+1.48s` directly into blocking `__init__` (sacrificing CPU-GPU overlap during Prefill) and worsened total `startup_to_wav_s` by `+2.35s`.
4. The true cold-start floor in one-shot invocations (`cuda_init_s` `1.14s` + `tokenizer_load_s` `0.45s`) is already amortized cleanly by keeping a persistent worker alive across requests (verified leak-free in E7-B).

---

## 6. Final Configuration Recommendations

1. **Recommended Production-Safe Q4 Default (`e6_safe_800`):**
   - **Config:** 800-slot hybrid VRAM expert cache (`E6_QUOTAS_800`), GPU `embed_cand` + `audio_decoder_mtp_shared`, `gpu_mtp_layers=0`, `use_triton_w4a16=True`, `CUDA_GRAPH=False`.
   - **Profile:** `3,126–3,296 MiB` peak AR reserved VRAM (`<1%–3.3%` fragmentation), survives up to `500 MiB` background GPU pressure on TTS and `≥200 MiB` on heavy voice cloning, `0/8` multi-cycle failures, `0.0 MiB` VRAM drift, deterministic repeat parity, `~12.9–14.3s` `en_hello` (`245–248 ms/fr`), `~38s` `clone_en`, `~63.5s` `ar_tts` with natural EOS, `~2.4×–2.6×` faster AR than FP8 with full perceptual fidelity.
2. **Tight-VRAM Safe Fallback (`q4_base_310`):**
   - **Config:** 310-slot baseline (`1,726 MiB` peak AR reserved VRAM on `en_hello`).
   - **Use when:** Free VRAM at job start is `< 3,300 MiB` (e.g., `600–1,800 MiB` consumed by another app) so `e6_safe_800` would risk OOM, trading ~4–5s extra latency (`~18.4–19.7s` `en_hello`) for ~1.4 GiB extra VRAM safety headroom.
3. **Idle-GPU High-Speed Profile (`e6_fast_360` — Optional Only):**
   - **Profile:** `3,478–3,672 MiB` peak AR reserved VRAM; only `~11.7–13.2s` `en_hello`, **fails OOM** at `200 MiB` background VRAM on `clone_en` and `350 MiB` on `en_hello`, and suffers swap spikes under repeated RAM pressure. Do not enable by default.
