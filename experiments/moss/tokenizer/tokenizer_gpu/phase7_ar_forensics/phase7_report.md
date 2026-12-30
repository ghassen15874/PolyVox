# Phase 7 — AR Generation Forensics Report

**Date:** 2026-12-11  
**Workspace:** `experiments/moss_tokenizer_gpu/phase7_ar_forensics/`

---

## 1. Root Cause Summary

- **CONFIRMED Root Cause:** `run_one_end_to_end.py` used `sample_logits(logits, temp, rng)` **without `top_k` or `top_p` filtering** (`text_temperature=1.5` over all `155,648` tokens; `audio_temperature=1.7` over all `1,024` tokens). In `run_hello_world.py` (lines 515–517), the official defaults are `text_top_k=50, text_top_p=1.0` and `audio_top_k=25, audio_top_p=0.8`. Sampling from the unfiltered high-temperature tail produced high-entropy noise tokens (`5.569 bits` median vs `3.807 bits` in known-good) and prevented `151645` EOS (`stop_reason: max_steps` at `120` steps instead of `47`).
- **NOT THE CAUSE — Delay-pattern reconstruction:** `audio_codes[t, q] = token_matrix[t + q, 1 + q]` matches `run_hello_world.py` (`[87, 32]` `int64` in `[0, 1023]`, `0` repeated frames).
- **NOT THE CAUSE — Tokenizer decoder contract:** `GPUTokenizerAdapter` received valid `[87, 32]` `int64` codes and decoded `24000 Hz` mono audio.

---

## 2. Smallest Controlled Fix

Add `top_k` and `top_p` filtering to `sample_logits()` in `run_one_end_to_end.py` matching `run_hello_world.py` (`text_top_k=50, text_top_p=1.0`, `audio_top_k=25, audio_top_p=0.8`), and re-run one E2E generation after approval.
