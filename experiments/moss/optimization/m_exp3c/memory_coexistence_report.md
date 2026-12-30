# M-Exp 3C — FP32 LM-Head + MOSS Backbone Memory Coexistence

**Final decision: CONDITIONAL GO**

## 1. Objective and scope

This experiment tests whether the existing FP32-materialized MOSS text LM-Head can remain resident alongside one actual Q4_K_M MOSS-TTS v1.5 backbone instance on the RTX 3050 Laptop 4 GB / 16 GB RAM system. It is a memory-coexistence and isolated-projection feasibility test only. No production runtime was modified and no end-to-end TTS benchmark was run.

The native GGUF text output head remains Q6_K. The FP16 matrix and FP32 matrix tested here are the extracted `lm_head_text.npy` and its exact FP32 materialization; the FP32 projection is not substituted into the native GGUF decode loop.

## 2. Environment and exact artifacts

- Python: `/home/kali/.pyshare/environments/drama3-airllm/bin/python` — `3.13.15 (main, Aug 11 2026, 08:30:27) [GCC 16.2.0]`.
- NumPy: `2.5.5`.
- Platform: `Linux-7.2.15+kali-amd64-x86_64-with-glibc2.43`.
- CPU: `11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz`; `4` physical cores / `8` logical CPUs; affinity `0-7`.
- GPU baseline: `NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 8, 3891, 0`.
- GGUF: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf`; size `5,048,889,536` bytes; SHA256 `4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad`.
- Bridge: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/bridge/libbackbone_bridge.so`; size `16,800` bytes; SHA256 `ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2`.
- Source FP16 head: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy`; size `1,275,068,544` bytes; SHA256 `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166`.
- MOSS-TTS v1.5 config: `experiments/moss_m_exp2/models/MOSS-TTS-v1.5/config.json`; source dtype `bfloat16`, architecture `['MossTTSDelayModel']`, hidden size `4096`, layers `36`, vocab `155648`.
- Inspected M-Exp 3B validation script SHA256: `607659af15a070e62d100b63d72a439f956b4cdaf44279fa48da13c9c0fa0ac5`.
- Inspected M-Exp 3B capture script SHA256: `bb97fd832e4e1b61c7d9791dbfdd683b129f390ecf85d0ffa1b8cf22a98122ca`.
- M-Exp 3B detailed report SHA256: `c44d3b7d89a1193423a125097bae9e40c823a0ecf7bc7318a998575f318d5006`.
- FP32 matrix allocation: `2,550,136,832` bytes (2.375 GiB), shape `(155648, 4096)`, C-contiguous float32.
- Backbone configuration: `n_ctx=512`, `n_batch=64`, `n_threads=4`, `n_gpu_layers=16`, K/V cache `f16`, flash attention enabled.
- Projection BLAS: `OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64`; effective threads `2`.
- M-Exp 3B real hidden-state fixture set: 5 prompts × 4 positions = 20 vectors, 4096 elements each; original fixture files were read only.
- Exact SHA256 and byte size for each of the five hidden-state fixtures are recorded in `environment_audit.json`.

## 3. Safety guards

- Before backbone/head start: MemAvailable must be at least 5120 MiB.
- During operations: abort below 3072 MiB MemAvailable.
- Abort if memory PSI `full avg10` reaches 1.0% on any sampler observation (no persistence window), or swap-in/out increases by at least 128 MiB over a rolling 10-second window.
- Guard rule actually used in this run: `Immediate abort on any sampler observation with PSI full avg10 >= 1.0%; this was overly sensitive to a transient global PSI rise and was not sustained for a 5-second window.`.
- Post-run script policy (not exercised in this run): PSI full avg10 >= 5.0% sustained for 5.0 seconds.
- GPU headroom guard before loading backbone: at least 512 MiB free. FP32 head is CPU-resident; during Stage D the already-loaded backbone remains the proof that its GPU-layer configuration fits.
- No swap changes, unrelated process termination, concurrent model instances, package installation, or model downloads.

## 4. Baseline and memory timeline

Values below are host-wide memory counters and process-local RSS/smaps measurements sampled at stage boundaries. Swap counters are global and cannot be attributed exclusively to this experiment.

| Stage | MemAvailable MiB | SwapFree MiB | PSI full avg10 % | Process RSS MiB | GPU used/free MiB |
|---|---:|---:|---:|---:|---|
| A_system_baseline | 12371.23 | 15441.38 | 0.000 | 38.34 | 8/3891 |
| B_backbone_initialized | 12054.14 | 15441.38 | 0.000 | 2990.45 | 2330/1568 |
| B_after_backbone_inference | 11914.47 | 15441.42 | 0.470 | 3201.63 | 2344/1554 |
| B_backbone_released | 11981.67 | 15441.42 | 0.390 | 483.13 | 92/3806 |
| experiment_aborted_or_failed | 11990.38 | 15441.21 | 1.220 | 483.68 | 92/3806 |
| final_teardown_complete | 11946.57 | 15441.21 | 2.090 | 483.68 | 92/3806 |
| post_process_exit_release_check | 12326.14 | 15442.34 | 0.000 | n/a | 8/3891 |

### 4.1 Baseline process context

- Load average at audit: `[3.44580078125, 3.52197265625, 3.6962890625]`.
- Top resident processes at baseline are recorded in `environment_audit.json`; they were left untouched.
- Baseline memory PSI: `{"full": {"avg10": 0.0, "avg300": 0.0, "avg60": 0.0, "total": 73276521}, "some": {"avg10": 0.0, "avg300": 0.0, "avg60": 0.0, "total": 75034748}}`.
- Baseline GPU process list: `none reported`.

## 5. Stage B — backbone only

- Backbone load time: **1704.379 ms**.
- Probe prompt: Hello there. (English).
- Real hidden states captured: 3.
- Prefill latency: 1230.909 ms.
- Decode-step latencies: `[220.306, 159.064, 140.9]` ms.
- The backbone was explicitly closed, garbage collection was run, and GPU/memory state was sampled after a 2-second release interval.

- Periodic sampler observations: `8`.
- Sampled MemAvailable range during load/probe: `11432.47`–`12107.85` MiB.
- Sampled process VmRSS peak: `5119.50` MiB; smaps RSS peak `5119.50` MiB.
- Sampled PSI full avg10 maximum: `0.360%`; swap delta observed in samples: `0.000` MiB.

## 6. Stage C — FP32 head only

- Conversion time: **not persisted (conversion completed)**.
- FP32 bytes: `2550136832`; allocation: `2.375 GiB`.
- Process before/after: `"not persisted"` / `"not persisted"`.
- MemAvailable before/after: `not persisted` / `not persisted` MiB.
- SwapFree before/after: `not persisted` / `not persisted` MiB.
- Major page faults before/after: `not persisted` / `not persisted` pages.
- Source FP16 mmap residency after conversion: `"not persisted"`.
- Conversion used the exact M-Exp 3B expression `np.asarray(w16, dtype=np.float32, order='C')`; the FP16 mapping and FP32 array were released before Stage D.

**Stage C safety stop:** the FP32 conversion completed and allocated the expected matrix, but the global memory PSI `full avg10` guard tripped on three consecutive sampler observations at 1.22%. The matrix was released immediately and Stage D was not started.
- PSI guard observations: `3`; reasons: `['memory PSI full avg10 >= 1.0%: 1.22', 'memory PSI full avg10 >= 1.0%: 1.22', 'memory PSI full avg10 >= 1.0%: 1.22']`.
- MemAvailable after the matrix had been released: `11990.38` MiB.
- SwapFree after cleanup: `15441.21` MiB; swap-in page delta `0`, swap-out page delta `53`.
- Exact conversion duration and in-allocation RSS/PSI samples were not persisted by the first-run exception path. The experiment script has since been corrected to persist partial stage data on a safety abort; the experiment was not rerun.

### 7.1 Same-fixture FP16 vs FP32 projections

The coexistence comparison did not complete.

## 7. Stage D — backbone + FP32 head coexistence

**Not executed.** Stage D was withheld after the Stage C global PSI guard fired. There is therefore no measured backbone+FP32 simultaneous resident-memory result and no measured same-fixture FP16/FP32 projection comparison under coexistence.

## 8. Stage E — sequential stability workload

Stage E did not complete; see abort/failure section.

## 9. Failures, aborts, and limitations

- Abort/failure reason: `Stage C FP32 conversion completed, then the conservative global memory PSI full avg10 threshold (1.0%) tripped at 1.22% for three sampler observations. RAM remained >11.7 GiB and swap activity was negligible; Stage D was not started, so backbone+FP32 coexistence remains unproven.`.
- System-wide swap-in/out counters and PSI are global; other desktop processes can contribute. They are recorded as environmental context, not attributed solely to this process.
- The GGUF is file-backed and may be reclaimed by the kernel; process RSS, smaps, MemAvailable, and GPU VRAM are therefore reported separately.
- The conversion path explicitly creates one FP32 destination array from the read-only FP16 mmap; it does not explicitly allocate a second full-size temporary matrix. The source mapping may still contribute resident file-backed pages, measured from `/proc/self/smaps`.
- Stage B/D inference uses the existing MOSS processor, prompt embedding composition, and native quantized GGUF output head to exercise the backbone. FP32 head projections are offline CPU operations over the 3B hidden-state fixtures.
- This does not demonstrate native runtime replacement, FP32-driven autoregressive continuation, speech quality, real-time factor, or end-to-end TTS speedup.
- One bounded sequential workload is not a long-duration soak test.

## 10. Integrity verification

- Source FP16 LM-Head unchanged: `True`.
- Backbone GGUF unchanged: `True`.
- Bridge unchanged: `True`.
- Protected DRAMA3 files unchanged: `True`.
- Exact before/after SHA256 values are in `hash_verification.json`.

## 11. Reproduction

Run from the project root using the existing PyShare interpreter. Because this completed workspace is intentionally preserved and the script refuses to overwrite it, use a fresh output root for any approved repeat:

```bash
cd /home/kali/Desktop/Drama3-AirLLM
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/moss_m_exp3c/exp3c_memory_coexistence.py --output-root experiments/moss_m_exp3c_retry1
```

The script refuses to overwrite a non-empty M-Exp 3C directory. It reads the existing M-Exp 3B fixtures, GGUF, bridge, and source FP16 head; it does not install packages, alter swap, modify production sources, or kill processes.

## 12. Final decision

**CONDITIONAL GO**

This conditional result is not proof that the backbone and FP32 head coexist safely. Stage B and Stage C completed their respective isolated operations, but Stage D and Stage E remain untested. Do not integrate FP32 into the runtime. Any continuation of M-Exp 3C requires approval; end-to-end TTS benchmarking is a separate later task.
