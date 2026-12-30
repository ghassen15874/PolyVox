# MOSS-TTS v1.5 — End-to-End Optimization Walkthrough Report

**Date:** 2026-12-11  
**Workspace:** `experiments/moss_tokenizer_gpu/phase8_e2e_opt/`

---

## 1. Root Fixes & Bottlenecks Resolved

1. **Prompt Language Fix (`language="English"` vs `"en"`):** Earlier failed runs passed `language="en"`, whereas `build_generation_prompt()` expects `"English"` (`np.array_equal(p_English, hello_world_test/prompt_input_ids.npy) == True`). Fixing `language="English"` restored exact prompt parity and matched the first 3 audio tokens (`[468, 750, 926]`) before natural CUDA-vs-CPU rounding at `temp=1.7` (`49` steps, `16` frames, `1.28 s`).
2. **Tokenizer `AutoModel` RAM Blowup (`31.40 s` -> `1.335 s` load+setup, `0.265 s` decode):** `FastGPUTokenizerDecoder` instantiates on `meta`, deletes the unused `3.38 GiB` `encoder`, and streams `quantizer` (`fp32`) + `decoder` (`fp16`) directly from `.safetensors` to CUDA (correlation `0.999997` on reference `audio_codes.npy`).
3. **Zero-Copy `MmapEmbeddingLookup` (`3.51 s` -> `0.403 s`, `-2.55 GiB` RAM):** Reads only the 33 rows needed per step from `mmap_mode="r"`.
4. **Exact Algebraic Sparse Text LM Head (`6.66 s` -> `1.417 s`):** Skips `text_head` during `32` flush steps, evaluates only `[151656, 151662]` during audio generation (`16` steps), and evaluates chunked `fp16` `mmap` only on the `1` `full_vocab` step.
5. **AR GPU Layer & Thread Tuning (`ngl=24, n_threads=6, n_ctx=1024, F16 KV, flash_attn=True`):** Offloads `24/36` layers to CUDA (`3269 MiB` peak VRAM, `< 3.5 GiB` limit), cutting backbone latency to `50.49 ms/tok` standalone (`112 ms` w/ embed lookup).

---

## 2. Before vs. After End-to-End Comparison (`Hello world.`)

| Metric | Original CPU Pipeline (`hello_world_test` + Tok v1) | Optimized E2E Pipeline (`run_moss_e2e_optimized.py`) | Improvement |
|---|---:|---:|---:|
| AR Load + Heads/Embed Load | `2.71 s + 1.42 s` (`~4.13 s`) | `1.373 s + 0.403 s` (`1.776 s`) | **2.3× faster** |
| AR Prefill | `1.163 s` | `0.626 s` | **1.9× faster** |
| AR Generation | `17.117 s` (`47` steps, `364 ms/step`) | **`8.272 s`** (`49` steps, `169 ms/step`) | **2.15× per-step** |
| Tokenizer Load + Setup | `3.758 s` | **`1.335 s`** | **2.8× faster** |
| Tokenizer Decode | `44.078 s` (`14` frames) | **`0.265 s`** (`16` frames) | **166× faster** |
| **Total Cold-Start E2E** | **`~68.8 s`** | **`12.806 s`** | **5.37× faster** |
| Peak Process RSS | `9572–10707 MiB` | **`5501.7 MiB`** | **-4.1 to -5.2 GiB** |
| Peak VRAM | `2436 MiB` (AR) / `0` (CPU Tok) | `3269 MiB` (AR) / `1929 MiB` (Tok) | Safe `< 3.5 GiB`, `8 MiB` idle |
| Swap Delta | `0–45.8 MiB` | **`0.0 MiB`** | **Zero swap growth** |
| Stop Reason / Audio | `official_im_end_token`, `1.12 s` | `official_im_end_token`, `1.28 s` (`24 kHz` mono) | **PASS** |

- **Output WAV:** `experiments/moss_tokenizer_gpu/phase8_e2e_opt/optimized_hello_world.wav` (`RMS=0.07512`, `peak=0.44458`, `SHA-256: c8c81605afa37b2fce70d339ce0a8b9396e0d2da0b166b5c4f1f4c4862c9a328`)
- **Comparison vs DRAMA3 Production (`30.5–35.4 s`):** **`12.806 s`** cold-start E2E is **2.4×–2.8× faster** than DRAMA3.
- **Note:** Human listening is required to confirm speech quality on the updated `optimized_hello_world.wav`.
