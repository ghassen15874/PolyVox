# Hardware & Environment Report

Collected on 2026-12-05 on the target Kali Linux system.

## Summary

| Component | Measured Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU Compute Capability | `8.6` (Ampere) |
| Total VRAM | `4096 MiB` (`3891 MiB` free at idle; ~4 MiB used by `/usr/lib/xorg/Xorg`) |
| PCIe Link (max) | Gen 3 x16 |
| NVIDIA Driver | `550.163.01` |
| CUDA Version (Driver / `nvcc`) | `12.4` / `V12.4.131` |
| CPU | 11th Gen Intel Core i5-11320H @ 3.20GHz (4 cores, 8 threads, AVX2 + AVX-512) |
| System RAM | `15 GiB` total (`9.8 GiB` used, `2.2 GiB` free, `4.7 GiB` buff/cache, **`5.6 GiB` available** at inspection) |
| Swap | `15.8 GiB` NVMe swap partition (`/dev/nvme0n1p3`, `1.5 GiB` used, `14 GiB` free) |
| Storage Device | `INTEL SSDPEKNW512GZL` (476.9 GiB NVMe SSD, `rotational=0`) |
| Root Filesystem (`/`) | `452 GiB` total, `337 GiB` used, **`93 GiB` available** (`79%` used) |
| System Python | `Python 3.14.10` (`/usr/bin/python3`) and `Python 3.13` (`/usr/bin/python3.13`) |
| Isolated Project Venv | `/home/kali/Desktop/Drama3-AirLLM/.venv` (Python `3.13.15`) |

## Measured NVMe SSD Throughput

Measured using `dd` with `O_DIRECT` (`oflag=direct` / `iflag=direct`, 512 MiB test file in project logs, bypassing page cache):

- **Direct Sequential Write (`oflag=direct, conv=fdatasync`)**: `536,870,912 bytes` in `0.529928 s` = **`1.0 GB/s`**
- **Direct Sequential Read (`iflag=direct`)**: `536,870,912 bytes` in `0.365168 s` = **`1.5 GB/s`**

## Hardware Implications for 36B Inference

1. **VRAM Constraint (4 GiB / ~3.8 GiB usable)**:
   - Drama 3's total weights are `36.876 GiB` (safetensors) + `1.74 GiB` (`codec.pth`) = `38.65 GiB`.
   - It is physically impossible to keep the model resident in 4 GiB VRAM.
   - However, per-layer non-expert weights are only `59–71 MiB`, and each routed MoE expert is `3.0 MiB` in FP8 (`6.0 MiB` in BF16). Thus, **layer-wise + expert-wise streaming** fits easily inside 4 GiB VRAM (<1 GiB peak weights in VRAM at any step).
2. **Compute Capability `8.6` (Ampere) vs FP8 (`F8_E4M3`)**:
   - Drama 3's 30.0 GiB of MoE experts are stored in `F8_E4M3` with `F32` `[128, 128]` block scales (`bsgemm-moe`).
   - Ampere (`sm_86`) **does not have native FP8 Tensor Cores** (which require Ada `sm_89` or Hopper `sm_90`).
   - Ampere (`sm_86`) **does** natively support `torch.bfloat16` Tensor Cores. Therefore, FP8 experts must be dequantized on-the-fly (`w_fp8.to(bf16) * scale_inv`) to `bfloat16` before matrix multiplication.
3. **System RAM Constraint (`15 GiB` total, `5.6 GiB` available)**:
   - The system cannot hold the `36.876 GiB` checkpoint in RAM, nor even a large CPU-offload cache.
   - Weights must remain **disk-backed** (memory-mapped / `safe_open` tensor-level reads from NVMe) and never materialized all at once in anonymous RAM.
4. **Disk Space Constraint (`93 GiB` free)**:
   - Full `fishaudio/drama-3` checkpoint size is **`38.65 GiB`** (`41,502,571,262` bytes).
   - There is enough space for **one** copy of the checkpoint (`38.65 GiB`) plus virtual environment (~5 GiB), leaving ~49 GiB free.
   - Duplicating the checkpoint via AirLLM's default layer-splitting (`delete_original=False`, ~37 GiB + ~37 GiB = ~74 GiB) would leave almost zero headroom. Streaming directly from the original 15 HF safetensors shards via `safe_open` avoids duplicating 37 GiB on disk.
5. **NVMe Throughput Bottleneck Analysis (SSD Read Speed = 1.5 GB/s)**:
   - Total active weights read per generated frame if streaming uncached from SSD:
     - Non-expert backbone weights across 40 layers: `1.884 + 0.508 + 0.274 = 2.666 GiB`.
     - 8 active experts per token across 40 layers: `40 * 8 * 3 MiB = 960 MiB` (`0.94 GiB`).
     - Audio decoder tower (13 layers): `~2.12 GiB` (or 0 GiB/frame if kept in VRAM or RAM cache).
     - Total minimum SSD read per frame (without RAM weight caching): `~3.6 GiB` (backbone only) to `~5.7 GiB` (backbone + tower).
     - At `1.5 GB/s` SSD read bandwidth, streaming `3.6–5.7 GiB` per frame implies **`~2.5–4.0 seconds per frame`** at best (or slower with 4K/random seek overhead across 960 expert tensors per token), and an audio utterance at ~21.5 Hz frame rate (50–100 frames for 2.3–4.6 s of audio) will take **minutes** per utterance.
     - Note: Linux OS page cache (~4.7 GiB currently freeable/cache) and an explicit LRU RAM cache (~1–2 GiB) can absorb hot weights (attention/router/shared experts/tower) if free RAM permits, reducing per-frame SSD reads.
