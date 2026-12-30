# Phase T2 — Execution Strategies

Implemented in `experiments/moss_tokenizer_gpu/t2_benchmark.py` using `/home/kali/.pyshare/environments/drama3-airllm/bin/python` (`Python 3.13.18`, `torch==2.6.0+cu124`, `RTX 3050 Laptop 4GB`).

1. **T2-A (`T2-A_fp16` / `T2-A_bf16`, GPU Resident):** Drops `encoder` to save RAM, keeps `quantizer` (`5.14 MiB`) in `float32` on GPU, and places the entire `decoder` (`886.6M` params, `~1.69 GiB` in 16-bit) on GPU in `float16` or `bfloat16` with a `forward_pre_hook` on `decoder[0]` to cast the latent input.
2. **T2-B (`T2-B_stream_f32`, GPU Layer Streaming):** Keeps `decoder` weights on CPU in `float32` and streams each `decoder.i` submodule to CUDA for its forward pass, then back to CPU.
3. **T2-C (`T2-C_hybrid_f32`, Hybrid CPU/GPU):** Places `decoder[0]` (the 32-layer `d_model=1280` Transformer, `66%` of CPU decode time) on GPU in `float32` while keeping `quantizer` and `decoder[1..7]` on CPU in `float32`.
