# MOSS-TTS v1.5 — Performance Optimization Research Report

**Date:** 2026-12-11  
**Workspace:** `experiments/moss_performance_optimization/`  
**Hardware:** RTX 3050 Laptop (4 GB / `3897 MiB` VRAM), Intel i5-11320H (4C/8T), 16 GB RAM, NVMe  
**Constraints Preserved:** Fixed `Q4_K_M` backbone, fixed `SamplingConfig`, fixed Tokenizer v1 FP16 GPU decoder, protected DRAMA3 & reference SHA-256s verified unchanged (`sha256_baseline.txt` OK).

---

## 1. Benchmark Comparison Summary

| Configuration | Runs | E2E Median (s) | E2E Range (s) | AR Gen Median (s) | Step Median (ms) | Text Head Median (s) | Peak AR VRAM (MiB) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`ngl=24, threads=6, chunked_np`)** | 4 | **13.846** (warm 13.012) | 12.870–14.824 | 8.476 | 144.31 | 1.624 | 3269 | Reference |
| Track A (`ngl=26, threads=6`) | 2 | 12.824 | 12.367–13.281 | 8.448 | 141.45 | 1.761 | 3495 | Safe `< 3.5 GiB` |
| Track A (`ngl=27, threads=6`, 46 steps) | 2 | 11.762 | 11.711–11.813 | 7.405 | 136.06 | 1.409 | 3603 | Near VRAM cap |
| Track A (`ngl=28, threads=6`) | 2 | 12.991 | 11.671–14.311 | 8.642 | 145.69 | 1.374 | 3725 | **REJECTED** (stalls: p90=262ms) |
| **Track D1 (`torch_fp16` CPU text head)** | 2 | **11.731** | 11.582–11.880 | **7.332** | 145.74 | **0.457** | 3269 | **BEST INDIVIDUAL** |
| Track D2 (`torch_fp32_chunked` GPU text head) | 2 | 11.585 | 11.571–11.599 | 7.343 | 144.06 | 0.540 | 3307 | Good (`+38 MiB` VRAM) |
| **Track C2 (`threads=4, affinity=0,1,2,3`)** | 2 | **11.852** | 11.792–11.913 | 7.533 | **129.05** | 1.370 | 3269 | **KEEP** (no SMT contention) |
| Track C1 (`madvise(MADV_WILLNEED)`) | 2 | 12.503 | 12.459–12.548 | 8.120 | 142.98 | 1.377 | 3269 | Keep (`0` majflt) |
| Track B (`tok_pinned_stream`, 16 MiB pool) | 2 | 12.630 | 12.559–12.701 | 8.142 | 144.11 | 1.370 | 3269 | **REJECTED** (`tok_setup` +0.12s slower) |
| **Combined `combo24` (`ngl=24, phys4, torch_fp16, madvise`)** | 3 | **10.864** | 10.860–11.252 | **6.577** | **129.43** | **0.404** | **3269** | **SAFE BEST** (exact WAV parity) |
| **Combined `combo26` (`ngl=26, phys4, torch_fp16, madvise`)** | 3 | **10.731** | **10.671–10.770** | **6.434** | **124.04** | **0.370** | **3495** | **FASTEST OVERALL** |

---

## 2. Key Findings & Rejected Experiments

1. **Best Individual Optimization (`Track D1 — torch_fp16` CPU Text Head):** Replacing NumPy `text_head_mmap.astype(np.float32) @ hidden` with PyTorch `torch.mv` on the single `full_vocab` step cut `text_proj_s` from `1.624 s` to `0.457 s` (`3.55×` faster) with `0` extra VRAM.
2. **Physical-Core Affinity (`Track C2 — threads=4, affinity=0,1,2,3`):** Binding to the 4 physical cores eliminated SMT cache thrashing on the remaining CPU layers, reducing per-token AR step median from `144.31 ms` to `129.05 ms` (`-10.6%`) and AR generation from `8.476 s` to `7.533 s`.
3. **Layer Placement Limit (`Track A`):** `ngl=26` (`3495 MiB` VRAM) fits safely under `3.5 GiB` (`3584 MiB`), whereas `ngl=28` (`3725 MiB`) is **rejected** due to VRAM pressure stalls (`14.311 s`, `p90 = 262.04 ms`).
4. **Pinned Tokenizer Copy Stream (`Track B`):** **Rejected** — `tok_load_setup_s` increased from `1.29–1.35 s` to `1.42–1.43 s` (`copy_stream_ms = 1044 ms`) because staging tensors into pinned host memory (`buf.copy_`) adds an extra CPU memcpy on top of one-shot loading.
5. **Best Combined Configurations (`combo26` / `combo24`):**
   - `combo26` achieves **`10.731 s` median E2E** (`6.434 s` AR, `124.04 ms` step median, `0.0 MiB` swap delta, `0` major faults, `8 MiB` VRAM idle).
   - `combo24` achieves **`10.864 s` median E2E** while keeping `628 MiB` VRAM headroom (`3269 MiB`) and producing bit-for-bit identical audio to the baseline (`SHA-256: c8c81605afa37b2fce70d339ce0a8b9396e0d2da0b166b5c4f1f4c4862c9a328`).

---

## 3. Audio Correctness & Reproduction

- Saved outputs: `combo24_r1.wav` (`24000 Hz`, mono, `1.28 s`, `RMS=0.07512`, `peak=0.44458`) and `combo26_r1.wav` (`24000 Hz`, mono, `1.28 s`, `RMS=0.07224`, `peak=0.43945`, `SHA-256: a2f6509c65dc736bdc8ab454b57414041627670e0b5d25a799acbc551f5b454b`). Human listening is required to confirm perceptual quality.

Reproduce best combined candidate (`combo26`):
```bash
/home/kali/.pyshare/environments/drama3-airllm/bin/python \
  experiments/moss_performance_optimization/bench_e2e_runner.py \
  --ngl 26 --threads 4 --affinity 0,1,2,3 --text-head-mode torch_fp16 --madvise --tag combo26 --save-wav
```
