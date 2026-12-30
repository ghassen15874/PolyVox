# Phase T5 — Integration Proposal

- **Recommended Path:** Isolated `T2-A_fp16` decoder adapter (`quantizer` in `float32` on GPU, `decoder` in `float16` on GPU with `decoder[0]` input cast hook, `encoder` deleted).
- **Sequential GPU Ownership:** Must run in a separate sequential phase/process **after** the AR backbone (`2344 MiB` peak VRAM) is freed (`8 MiB` idle), since `T2-A_fp16` uses `1726.2 MiB` peak VRAM (`1846.0 MiB` reserved).
- **Fallback:** Retain CPU `float32` decode if CUDA is unavailable.
- **Expected E2E Impact:** Cuts tokenizer decode from `47.84 s` (`3.76 s` load + `44.08 s` decode) to `~2.2 s` (`0.89 s` load + `1.28 s` GPU transfer + `0.056 s` decode), reducing total `Hello world.` E2E from `~68.8 s` to **`~23.2 s`** (faster than DRAMA3's `30.5–35.4 s`).
