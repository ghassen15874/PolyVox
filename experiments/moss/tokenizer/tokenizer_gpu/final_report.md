# MOSS-TTS v1.5 Audio Tokenizer GPU Optimization — Final Report

1. **Dominant CPU bottleneck:** `decoder.0` (32-layer `d_model=1280` Transformer) took `22.391 s` (`66.0%`), followed by `decoder.4` (`4.615 s`), `decoder.6` (`4.488 s`), and `decoder.2` (`2.368 s`).
2. **Modules benefiting from GPU:** All Transformer blocks (`decoder.0, 2, 4, 6`) and `quantizer` (`5.14 MiB`).
3. **Modules remaining on CPU:** None needed in `T2-A_fp16` (`encoder` is dropped).
4. **GPU streaming vs GPU resident:** GPU Resident `fp16` (`0.0563 s`) outperformed GPU Layer Streaming `f32` (`2.8747 s`) by **51×**.
5. **Hybrid vs both:** Hybrid `f32` (`0.3241 s`) beat streaming (`2.8747 s`) but was 5.8× slower than GPU Resident `fp16` (`0.0563 s`).
6. **Fastest correct configuration:** **`T2-A_fp16`** (`0.0563 s` decode, `0.999997` correlation).
7. **Measured speedup:** **782.9×** faster decode (`44.078 s` -> `0.0563 s`).
8. **RAM & VRAM costs:** `1726.2 MiB` peak VRAM (`1846.0 MiB` reserved, `8 MiB` after exit), `2742.0 MiB` peak RSS.
9. **Intelligibility:** Numerical fidelity is `0.999997` Pearson correlation vs CPU reference; human listening is required to confirm intelligible "Hello World" speech.
10. **Integration readiness:** Ready for isolated sequential-phase integration ([T5_integration_proposal.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/moss_tokenizer_gpu/T5_integration_proposal.md)).
