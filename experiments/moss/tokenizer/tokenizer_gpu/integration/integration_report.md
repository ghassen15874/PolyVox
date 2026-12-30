# MOSS-TTS v1.5 — GPU-Resident FP16 Tokenizer Integration Report

**Date:** 2026-12-11  
**Workspace:** `experiments/moss_tokenizer_gpu/integration/`

---

## 1. Phase Status Summary

| Phase | Result | Summary |
|---|---|---|
| Phase A (`test_existing_tokens.py`) | **PASS** | Decoded `audio_codes.npy` (`(14, 32)`) in `0.0439 s` steady-state (`2.346 s` cold-start total), `Pearson = 0.999997` vs CPU reference. |
| Phase B (`test_gpu_memory_lifecycle.py`) | **PASS** | Sequential `AR_MODEL_ACTIVE` (`2331 MiB`) -> release (`81 MiB`) -> `TOKENIZER_LOADING` (`1955 MiB`) -> `unload()` (`8.12 MiB` torch allocated). |
| Phase C (`run_one_end_to_end.py`) | **PASS** | Generated `120` AR steps (`87` frames, `6.96 s` audio), sequential handoff without OOM, `tok_decode_s = 0.5405 s`. |
| Perceptual / Human Listening | **INCONCLUSIVE** | Requires human listening to compare `recovered_hello_world_gpu_fp16.wav` and `e2e_hello_world_gpu_fp16.wav` against `recovered_hello_world_v1.wav`. |

---

## 2. Measured Performance Comparison (`Hello world.` 1.12 s / 14-frame reference)

| Metric | Existing CPU Pipeline | New GPU FP16 Tokenizer Pipeline |
|---|---:|---:|
| AR generation (47 steps) | 20.99 s | 20.99 s (unchanged) |
| Tokenizer cold load | 3.76 s | 0.81 s |
| Tokenizer setup (GPU transfer) | — | 0.99 s |
| Tokenizer decode (14 frames) | 33.933–44.078 s* | **0.0439 s** (steady) / 0.4856 s (warmup) |
| Total end-to-end (estimated w/ AR 20.99s) | ~68.8 s | **~23.3 s** |
| Peak Tokenizer VRAM | 0 MiB | 1726.2 MiB alloc (`1846.0 MiB` reserved) |
| Peak RSS | 4222.1–10707.3 MiB | 2735.2 MiB |
| Output duration | 1.12 s (`24000 Hz` mono) | 1.12 s (`24000 Hz` mono) |

*CPU reference discrepancy: `44.078 s` in `recovery_report.md` included `AutoModel` cold-start without deleting `encoder` (`10.7 GiB` RSS in `run_tok_smoke.py` / `float32`), whereas `33.933 s` in `t1_profile_cpu.py` used `4` threads with forward hooks on `decoder` only.

---

## 3. Output Artifacts & Reproducibility

- `recovered_hello_world_gpu_fp16.wav` (`SHA-256: cf3f4d2cf668c9b694aaab5c3994810538f217864ffaa3ccb62594002feed8b7`)
- `e2e_hello_world_gpu_fp16.wav` (`SHA-256: 51d5c826cfb9495b67f9e415223324fc69df05ed6afa55471271e1f789372fdd`)
- `sha256_manifest.txt` verified all protected DRAMA3 files and original CPU reference files unchanged.
