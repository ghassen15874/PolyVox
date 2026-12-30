# M-Exp 3C Phase 2 — Safe Memory Coexistence Validation

**Final decision: NO-GO**

## 1. Scope and execution boundary

- Resumed at Stage C; Stage B was not rerun. The prior Phase 1 Stage B backbone-only result is used only as historical reference.
- Stage D was not entered because the Stage C stability guard stopped the experiment; no backbone+FP32 coexistence claim is made.
- Stage E was not run because Stage D was withheld; no Phase 2 projection parity or performance claim is made.
- No runtime integration, production source changes, GGUF/bridge changes, TTS generation, or E2E benchmark.

## 2. Environment and preflight audit

- Python: `/home/kali/.pyshare/environments/drama3-airllm/bin/python`; version `3.13.15 (main, Aug 11 2026, 08:30:27) [GCC 16.2.0]`; NumPy `2.5.5`.
- CPU: `{'CPU(s)': '8', 'Model name': '11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz', 'Thread(s) per core': '2', 'Core(s) per socket': '4', 'Socket(s)': '1', 'NUMA node(s)': '1'}`; affinity `0-7`; baseline 5s utilization `23.36%`.
- OpenBLAS effective threads: `2`; CPU threads for backbone: 4.
- GPU: `NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 8, 3891, 0`.
- Backbone: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/MOSS_TTS_v15_backbone_q4km.gguf`; SHA256 `4a80b1274ef2091046922c2f418de0adc9a032cff81dce2dcbd1534d8d1aabad`; n_gpu_layers=16, n_ctx=512, n_batch=64, n_threads=4, K/V=f16, flash_attn=enabled.
- Bridge: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/bridge/libbackbone_bridge.so`; SHA256 `ef5daae495b109a4000b40784665b15bc7a0a65c379f6244ee01799a173407b2`.
- Model config: `experiments/moss_m_exp2/models/MOSS-TTS-v1.5/config.json`; SHA256 `214fc997d98f51ab57925a5939afc6280e76044198b664221622e70d098ed06e`; model type `moss_tts_delay`, architecture `['MossTTSDelayModel']`, hidden size `4096`, layers `36`, vocab `155648`.
- M-Exp 3B validation/capture script SHA256: `607659af15a070e62d100b63d72a439f956b4cdaf44279fa48da13c9c0fa0ac5` / `bb97fd832e4e1b61c7d9791dbfdd683b129f390ecf85d0ffa1b8cf22a98122ca`; Phase 1 modified script SHA256 `a98596cc44e1222947aaa026531b099b019eefab20b18cca919873d08716a86f`.
- FP16 head: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy`; SHA256 `8aa716de6349980b0a550933afe5539ad24c1e17767760757aec0f7e702b4166`; FP32 allocation target 2,550,136,832 bytes (2.375 GiB).
- Fixtures: `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3b/fixtures`; 5 prompts, 20 states; all fixture hashes and metadata are in `environment_audit.json`.
- Current CPU/memory/GPU baseline captured at `2026-12-10 12:56:11 -0500`. Top processes recorded in audit; none was terminated.

## 3. Safety guards and sampler validation

- Start requires MemAvailable >= 5120 MiB; hard abort below 3072 MiB.
- PSI guard: full avg10 >= 5.0% continuously for >= 5.0 seconds, sampled every 0.5s; one sample cannot trigger it.
- Every sample records all PSI some/full avg10, avg60, avg300, and cumulative total; swap-in and swap-out deltas are separate, with rolling 10-second totals.
- Sampler exceptions and thread-stop failures are fail-closed and recorded. MemAvailable and guards are checked before/during conversion, hold, and projections.
- Swap guard: combined swap-in/out >= 128 MiB over rolling 10 seconds. No swap configuration was changed.
- Previous Phase 1 1.22% PSI reading is historical global evidence only; it was not treated as a process-attributable event.

## 4. Memory timeline

| Sample | MemAvailable MiB | SwapFree MiB | PSI some/full avg10 % | Process RSS MiB | GPU used/free MiB |
|---|---:|---:|---:|---:|---:|
| A_baseline_start | 11025.03 | 15452.6 | 0.0/0.0 | 39.4 | 8/3891 |
| A_baseline_end | 11034.52 | 15452.65 | 0.0/0.0 | 39.89 | 8/3891 |
| final_teardown_complete | 10944.42 | 15412.99 | 5.66/5.58 | 43.45 | 8/3891 |
| post_process_exit_host_check | 11014.15 | 15413.36 | 0.0/0.0 | n/a | 8/3891 |

- Minimum MemAvailable across boundary snapshots and periodic samples: **8430.10 MiB**.
- Peak PSI some/full avg10: **10.31% / 10.16%**; avg60 **2.05% / 2.02%**; avg300 **0.43% / 0.42%**.
- Baseline window: 12 snapshots over approximately 5 seconds; baseline MemAvailable `11034.52` MiB; post-exit MemAvailable `11014.15` MiB and PSI full avg10 `0.0%`.
- Peak rolling 10-second system swap-in/out: `0.3203` / `37.1523` MiB (guard limit combined 128 MiB).
- Full raw periodic samples, process RSS/smaps, CPU counters/frequency, PSI windows and separate swap deltas are in `results/sampler_timeline.json`.

## 5. Stage C — FP32 head only

- Allocation completed: `True`; shape `[155648, 4096]`, dtype `float32`, C-contiguous `True`.
- Conversion time: `3809.324 ms`; source FP16 mmap RSS after conversion: `not captured: stability guard aborted before Stage C completion record`.
- MemAvailable before/last-live-sample: `11055.09` / `8430.1` MiB.
- Process RSS before/peak-live-sample: `42.86` / `3691.12` MiB; peak smaps PSS `3680.81` MiB, anonymous `2454.57` MiB, private-clean `1225.62` MiB.
- Stability hold completed: `False`; total sampler window from allocation start through abort `9.471 s` (includes conversion; target hold 10.0 s); PSI full avg10 >=5% across `11` consecutive samples spanning `5.464 s` (max sample gap `0.591 s).
- Sampler samples `16`; guard triggered `True`; source mmap residency `not captured: stability guard aborted before Stage C completion record`.
- Recovery after release MemAvailable: `10944.42` MiB; process RSS `43.45` MiB; FP32 array was released before Stage D.

## 6. Stage D — Backbone + FP32 simultaneous residency

**Not completed.** No simultaneous-residency claim is made.

## 7. Stage E — Real hidden-state projection validation

**Not completed.** Stage E is not claimed as passed.

## 8. M-Exp 3B comparison

| Metric | M-Exp 3B | M-Exp 3C Phase 2 |
|---|---:|---:|
| FP32 head allocation | 2.375 GiB | 2.375 GiB |
| Backbone peak RSS | 5119.5 MiB (Phase 1 Stage B reference) | unavailable MiB |
| Combined peak RSS | Not measured | unavailable MiB |
| Minimum MemAvailable | Not comparable/not reported as Phase-2 baseline | 8430.1 MiB |
| Peak PSI some | Not available in 3B report | 10.31% |
| Peak PSI full | Not available in 3B report | 10.16% |
| Swap-in delta | Not attributable / not reported | 0.9297 MiB |
| Swap-out delta | Not attributable / not reported | 37.1523 MiB |
| Projection median latency | FP16 1723.576 ms; FP32 116.009 ms | FP16 unavailable ms; FP32 unavailable ms |
| Top-1 parity | 20/20 | unavailable/20 |
| Top-5 overlap | 20/20 exact sets | unavailable/20 exact sets |

## 9. Failures, limitations, and attribution

- Stop/exception reason: `Stage C FP32 allocation completed, but its 10-second stability hold was aborted after global PSI full avg10 remained >=5% for 5.464 seconds. MemAvailable remained above 8.4 GiB and rolling swap stayed below 128 MiB/10s; the global PSI event cannot be attributed exclusively to the experiment. Per the requested hard safety policy, do not proceed to Stage D.`.
- PSI and vmstat swap counters are system-wide; they are not attributed exclusively to the experiment process. Process RSS/smaps are separately recorded.
- File-backed GGUF and FP16 mmap pages can be reclaimed by Linux; RSS, PSS, MemAvailable, swap, and GPU VRAM are reported separately.
- Projection timing is isolated LM-head timing with the backbone resident; it is not end-to-end TTS latency or speedup.
- The Stage D probe confirms actual backbone operation but does not imply that the isolated head has been integrated into the native runtime.

## 10. Integrity verification

- Source LM-head unchanged: `True`.
- GGUF unchanged: `True`.
- Bridge unchanged: `True`.
- All four protected DRAMA3 hashes unchanged: `True`.
- Full before/after hashes are stored in `hash_verification_before.json` and `hash_verification_after.json`.

## 11. Reproduction

```bash
cd /home/kali/Desktop/Drama3-AirLLM
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/moss_m_exp3c_phase2/exp3c_phase2_memory_coexistence.py
```

## 12. Decision

**NO-GO.** Stage C FP32 allocation completed, but its 10-second stability hold was aborted after global PSI full avg10 remained >=5% for 5.464 seconds. MemAvailable remained above 8.4 GiB and rolling swap stayed below 128 MiB/10s; the global PSI event cannot be attributed exclusively to the experiment. Per the requested hard safety policy, do not proceed to Stage D.
No runtime integration, GGUF changes, production modifications, or E2E TTS benchmarking were performed.
