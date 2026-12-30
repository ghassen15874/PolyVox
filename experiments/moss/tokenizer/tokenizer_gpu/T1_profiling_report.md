# Phase T1 — MOSS-Audio-Tokenizer v1 CPU Profiling Report

**Date:** 2026-12-11  
**Input:** `experiments/moss_m_exp3g/hello_world_test/audio_tokens/audio_codes.npy` (`(14, 32)` -> `(32, 1, 14)`)  
**Script:** `experiments/moss_tokenizer_gpu/t1_profile_cpu.py` (`torch==2.15.0+cu132`, CPU, `4` threads)

---

## 1. Summary Timing & Memory

- **Model Load Time:** `2.428 s`
- **Total Decode Time:** `33.933 s`
- **Output Shape:** `[1, 1, 26880]` (`24000 Hz` mono, `1.12 s`)
- **Peak RSS:** `4222.1 MiB`

---

## 2. Parameter & Memory Breakdown

| Module | Parameters | Size (MiB, `float32`) |
|---|---:|---:|
| `encoder` (unused in decode) | 886,609,920 | 3382.15 |
| `quantizer` | 1,346,560 | 5.14 |
| `decoder` | 886,609,920 | 3382.15 |

---

## 3. Per-Layer Decoder Timing Breakdown

| Submodule | Time (s) | Share of Decode |
|---|---:|---:|
| `decoder.0` (32-layer Transformer, `d_model=1280`) | **22.3910** | **66.0%** |
| `decoder.4` (12-layer Transformer, `d_model=768`) | **4.6145** | **13.6%** |
| `decoder.6` (12-layer Transformer, `d_model=768`) | **4.4880** | **13.2%** |
| `decoder.2` (12-layer Transformer, `d_model=768`) | **2.3682** | **7.0%** |
| `decoder.1`, `decoder.3`, `decoder.5`, `decoder.7` (`PatchedPretransform`) | 0.0009 | < 0.01% |

---

## 4. GPU Optimization Blocker

Phases T2-A/B/C (GPU Resident, GPU Layer Streaming, Hybrid CPU/GPU) could not be executed because:
- `experiments/moss_m_exp2/.venv` has `torch==2.15.0+cu132` on Python 3.14, and `torch.cuda.is_available()` is `False` because the host NVIDIA driver is CUDA 12.4 (`12040`).
- PyTorch `cu124` wheels (`torch==2.6.0+cu124`) are only published up to Python 3.13 (`pip index versions torch --index-url https://download.pytorch.org/whl/cu124` returned no `cp314` wheel).
- `/home/kali/.pyshare/environments/drama3-airllm/` has `torch==2.6.0+cu124` for `cpython-313`, but `/usr/bin/python3.13` is no longer installed on the system.

To unblock Phases T2–T5, either restore a Python 3.13 runtime for `drama3-airllm` or upgrade the host NVIDIA driver to support CUDA 13.2.
