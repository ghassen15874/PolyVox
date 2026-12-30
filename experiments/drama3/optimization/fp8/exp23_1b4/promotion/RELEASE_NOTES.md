# Drama 3 Production Release Notes — Experiment 23.1B-4 Promotion

**Date:** 2026-12-09  
**Promoted Production Engine:** [src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py) (`PromotedDrama3Engine`)  
**New Production SHA-256:** `50c9570ecd0a3cf6d28344353923fc47c09661fd5fd66f3709fbf010ee117642`

---

## What Changed in Production

Promoted the validated Experiment 23.1B-4 combination (`Exp23CombinedEngine`) directly into `PromotedDrama3Engine` while preserving the exact module path, constructor interface, and protected baselines:

1. **Retained Base (`Comb17` + `S4_A` + `OOO_W4`):**
   - `cache_cap = 160` (`480.12 MiB` pool), band quotas `[0, 2, 4, 6, 8]`, `freq_cap = 4`, frame-20 decay, Prefill→AR reset for `q < 8`, persistent LRU at `L32..L39`, `io_workers = 4`, `pinned_pool_size = 24` (`72.02 MiB`), `n_miss_slots = 8`.
2. **Integrated Exp 23.1B-2 — Coalesced Expert I/O (`_verify_and_build_coalesced_locs`, `_install_coalesced_reader`):**
   - Verified contiguous `[down, gate, up]` tensor layout (`0` gap bytes) across all `10,240 / 10,240` experts (`3,145,728 B` weights + `768 B` scales).
   - Replaced `6` `os.preadv` syscalls per expert with `2` scatter-gather `os.preadv` syscalls (`0` extra NVMe bytes, `0` extra RAM/VRAM).
3. **Integrated Exp 23.1B-3 — Bounded Reusable Pinned Dense H2D Staging (`_get_dense_gpu`, `close`):**
   - Added a `2 × 8 MiB` (`16.00 MiB`) bounded pinned ping-pong pool and dedicated `_dense_copy_stream`.
   - Dense backbone weights `>= 64 KiB` (`380 / 611` tensors = `2,729.38 MiB` / `99.98%`) read directly via `os.preadv()` into pinned staging and DMA non-blocking to GPU (`0` dynamic `pin_memory()`, `0` extra CPU `memcpy`, `0` extra VRAM).

## Pre-Promotion Validation Evidence ([experiment23_1b4_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/experiment23_1b4_report.md))

- **Paired Controlled Benchmark (`6` balanced `AB / BA` pairs vs. Comb17):** **`6 / 6` wins (`100%`)**, median paired E2E gain **`+1.4112 s` (`+4.26%`, `33.1051 s -> 31.7147 s`)**, mean **`+1.4958 s`**, 95% CI **`[+1.3388, +1.7493] s`**, Prefill **`+1.0848 s`**, AR **`+0.3140 s`** (`ar_io_wait` `+0.5318 s`), `pswpout = 0` & `VmSwap = 0.0 MiB` on `12 / 12` measured runs, identical VRAM (`3,493.24` alloc / `3,532.00 MiB` reserved, `256.8 MiB` headroom).
- **Correctness & Fault Safety:** `40 / 40` expert layers byte-exact, `12 / 12` dense GPU tensors bit-exact, `5 / 5` fault-injection cleanups (`0` B VRAM leak, `24 / 24` MoE slots restored), repeated `319 / 319` tokens, `29` frames, natural EOS `248046`, WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.

## Protected Files (Byte-Identical)

- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py): `e792743e5e9757221644d6b9cda0f021d233c027c74f2b518b4acd050c10374a`
- [src/dac_codec.py](file:///home/kali/Desktop/Drama3-AirLLM/src/dac_codec.py): `da2c1f2d33e5332ee9d5661530cd77f09342215dd3d8d0c6f0ddfed7f09957c4`

## Verified Immutable Rollback Backup & Restore Command

- **Comb17 Immutable Rollback Backup (`chmod 444`):**
  [drama3_optimized_engine.comb17_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py)
  `SHA256: 047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`
- **Prior `S4_A` Backup (Still Preserved):**
  [drama3_optimized_engine.s4a_backup.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase9_isolated/promotion/drama3_optimized_engine.s4a_backup.py)
  `SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`

Immediate rollback command to restore Comb17:

```bash
cp -f /home/kali/Desktop/Drama3-AirLLM/experiments/exp23_1b4/promotion/drama3_optimized_engine.comb17_backup.py \
      /home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py
chmod 664 /home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py
sha256sum /home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py
# Expected: 047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157
```
