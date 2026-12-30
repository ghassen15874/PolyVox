# M-Exp3G G2-A — Read-only forensic review

**Decision:** the PSI safety abort was valid, but the evidence points to repeated FP16-reference projection memory churn as the most likely workload-correlated trigger. Do not repeat all 20 FP16/FP32 projections. The scientifically stronger next step is a separately guarded, real MOSS-TTS v1.5 autoregressive audio-generation experiment that uses the validated FP32 text head and does not execute the FP16 reference projection.

**Scope:** strictly read-only forensic review. No model load, CUDA initialization, FP32 allocation, benchmark, stress test, retry, threshold change, or G2-B/G2-C execution occurred. Only the three requested new report artifacts were created; source evidence was not edited.

## 1. Evidence reviewed

- G2 run summary: report_g2.md, metrics.json, g2a_execution.log, generation_config.json, and generation.log.
- G2-A durable run: abort.json, run_manifest.json, preflight.json, sampler.jsonl, recovery_timeline.jsonl, projection_timing.jsonl, five committed state records, and the interrupted state-5 STARTED marker.
- Copied G2 harness: g2a_numerical_results/exp3g_durable_validation_g2.py, especially psi, process_metrics, GuardSampler, run_real, and the projection loop.
- Prior evidence: M-Exp3B results/real_hidden_validation_report.md; M-Exp3E report_exp3e.md; M-Exp3F report_exp3f.md and forensic_timeline.json.
- Official MOSS-TTS v1.5: models/MOSS-TTS-v1.5/config.json, modeling_moss_tts.py, processing_moss_tts.py, and MOSS Audio Tokenizer v2 config.json.

The run ID is 2a5a178a-9ea4-4478-a7b4-0e24b3ac22c0.

## 2. Exact PSI crossing and phase

The first recorded G2-A sample with memory PSI full avg10 at or above 5% was:

- **Local time:** 2026-12-10 14:57:35.649044 -05:00
- **UTC:** 2026-12-10 19:57:35.648987 +00:00
- **Sampler elapsed:** 52.001 seconds
- **PSI full avg10:** 5.02%
- **MemAvailable:** 8465.039 MiB
- **Process RSS / PSS:** 6631.387 / 6620.913 MiB
- **Process Anonymous:** 3962.797 MiB
- **Rolling 10-second swap-in / swap-out:** 0.3594 / 88.5000 MiB

This occurred during **global state 3: short_en, hidden-state position 3**, not during backbone loading, FP32 conversion, or the residency hold. That state began at 14:57:34.831321 and completed at 14:57:37.875970. Its recorded FP16-reference projection lasted 2934.613 ms and its FP32-candidate projection lasted 102.141 ms. The first PSI crossing was 0.818 seconds after the state began, therefore inside the FP16-reference projection interval.

The earlier phases completed without crossing the 5% threshold:

| Phase | Recorded result |
|---|---|
| Preflight | 14:56:42.535781; MemAvailable 11037.383 MiB; PSI full avg10 0.00% |
| Q4_K_M backbone load | Successful; 4.964 s; ngl=16 |
| Independent FP32 head conversion | Successful; 2550136832 bytes (2432 MiB), C-contiguous; 3814.404 ms |
| Both allocations resident | Snapshot at 14:56:54.604032; MemAvailable 9814.043 MiB; process RSS/PSS 5495.129/5484.757 MiB; GPU use 2330 MiB |
| Simultaneous residency hold | Completed for 30.0146 s |
| Numerical projection | First 5 states committed; first PSI crossing occurred during state 3's FP16 reference projection |

The guard wrote the abort at **14:57:41.209294 -05:00** (UTC 19:57:41.209282). At that point PSI full avg10 was 6.45%, sustained for 5.500 seconds. The latest sampler row at 14:57:41.147463 showed MemAvailable 8206.563 MiB, RSS/PSS 6966.133/6955.660 MiB, Anonymous 4367.332 MiB, and rolling swap-in/out 11.098/15.555 MiB.

The abort's in-flight state was **global state 5, long_en position 1**. Its STARTED marker records 14:57:40.241262; it was not committed. State 4 (long_en position 0) had completed at 14:57:40.218251. The abort timestamp is about 0.968 seconds after state 5 began. The sampler thread persisted the abort record; the main projection path only checks the sampler after both matrix products, so the guard does not imply that a BLAS call was synchronously interrupted at the exact trigger instant.

There were 12 consecutive above-threshold samples from elapsed 52.001 through 57.500 seconds, spanning approximately 5.5 seconds. The abort condition was met exactly as configured: full avg10 >=5.0% continuously for at least 5 seconds.

## 3. Memory, faults, reclaim, and swap

### 3.1 The repeating memory pattern

At elapsed 40.5 seconds, immediately before the first numerical state began, the process was stable at approximately RSS 5495.2 MiB, PSS 5484.8 MiB, and Anonymous 2628.8 MiB. During each FP16-reference matrix product, Anonymous and RSS/PSS rose sharply; after that product completed, they fell again. The pattern repeated across successive states.

| Local time | State/phase | PSI full avg10 | MemAvailable MiB | RSS MiB | PSS MiB | Anonymous MiB |
|---|---|---:|---:|---:|---:|---:|
| 14:57:24.148 | Before state 0 | 0.22% | 9564.1 | 5495.2 | 5484.8 | 2628.8 |
| 14:57:27.648 | State 0 FP16 projection window | 2.22% | 7451.2 | 7690.7 | 7680.3 | 4887.9 |
| 14:57:28.649 | After state 0 projection window | 2.22% | 9449.5 | 5757.8 | 5747.3 | 2942.7 |
| 14:57:31.148 | State 1 FP16 projection window | 2.72% | 7514.1 | 7680.9 | 7670.4 | 4964.8 |
| 14:57:31.656 | After state 1 projection window | 4.22% | 9812.4 | 5349.0 | — | 2632.8 |
| 14:57:34.147 | State 2 FP16 projection window | 4.36% | 7545.3 | 7593.5 | 7583.0 | 4948.0 |
| 14:57:34.656 | After state 2 projection window | 4.36% | 9813.8 | 5279.5 | — | 2632.8 |
| 14:57:37.649 | State 3 FP16 projection window | 6.10% | 7457.0 | 7666.9 | 7656.5 | 5064.8 |
| 14:57:38.148 | After state 3 projection window | 6.10% | 9431.7 | 5695.5 | 5685.0 | 3086.8 |
| 14:57:40.150 | After state 4 projection window | 6.45% | 9935.4 | 5222.9 | — | 2632.8 |

The Anonymous increase from the pre-projection baseline (2628.8 MiB) to the state-3 peak (5064.8 MiB) was about **2436 MiB**. The FP32 text matrix payload is **2432 MiB**. The size match, repeated sawtooth timing, and its alignment with the FP16 reference product strongly support a large transient allocation/copy associated with source @ h.

The copied harness confirms the relevant operation order: it first computes source @ h where source is the read-only FP16 memory-mapped head and h is FP32, then computes fp32 @ h. The observed extra anonymous memory is consistent with a temporary promotion/copy of approximately one full head-sized matrix for the FP16 reference operation. The logs do not expose NumPy/OpenBLAS allocator internals, so the precise allocation mechanism is **strongly supported, not directly proven**. The FP32 candidate projection is much shorter and is not where the repeated multi-GiB sawtooth begins.

### 3.2 Faults and reclaim

From elapsed 40.5 seconds to the final sampler sample at 57.5 seconds:

- Process minor faults increased by **1,328,322**; process major faults increased by **33**.
- System page faults increased by **1,510,376**; system major faults increased by **733**.
- System direct reclaim scans increased by **343,846**, and kswapd scans by **431,860**.
- Direct reclaim steals increased by **159,843**, and kswapd steals by **244,092**.
- Compaction stalls increased by **4,252**.

These are concurrent indicators of substantial paging/reclaim/compaction work. The system vmstat counters are global; the process fault counters are specific to the G2 process. The process's own minor-fault increase and the per-state Anonymous growth make the G2 workload a credible contributor, while global PSI/vmstat still cannot prove it was the only contributor.

### 3.3 Why PSI tripped with 8.2 GiB available and swap below its guard

PSI measures the fraction of time tasks are stalled on resource pressure; it is not a measurement of how many GiB remain free. MemAvailable is an estimate of reclaimable/available memory at a snapshot. It can remain several GiB above the hard floor while allocations, page faults, reclaim, compaction, or refault activity cause tasks to wait. The observed minimum MemAvailable was 7451.180 MiB, and it was 8206.563 MiB at the abort, both well above the 3072 MiB abort floor.

Swap was not zero, but it did not reach the configured guard:

- Maximum rolling 10-second swap-in plus swap-out: **108.363 MiB**, below 128 MiB.
- Rolling swap at the abort sample: **26.652 MiB** (11.098 MiB in, 15.555 MiB out).
- From preflight to the abort sample, system counters imply approximately 11.36 MiB swap-in and 107.28 MiB swap-out.

Thus neither the MemAvailable floor nor the swap guard fired. PSI alone fired because it records stall time, and its 10-second average retained the effects of the repeated projection/reclaim episodes even as MemAvailable rebounded after each temporary allocation.

## 4. Is the PSI guard system-wide?

Yes. The G2 harness's psi() function reads **/proc/pressure/memory** and the guard tests its full.avg10 field. That is the host/system-wide memory PSI interface. The harness does not read a cgroup-specific memory.pressure file and does not attribute the PSI value to the G2 process.

Consequences:

1. Unrelated processes can contribute to the PSI value and can cause or help trigger the global guard.
2. The harness captures G2's own RSS/PSS, faults, CPU time, and I/O, but it does not capture a concurrent process inventory or per-process memory-pressure attribution.
3. System vmstat and swap counters are also global.
4. The evidence supports a strong temporal association between G2's repeated FP16 projection memory spikes and the pressure event, but it cannot exclude additional unrelated contributors.

This is not a false-positive guard: the host reported sustained global memory stalls at the configured threshold. It is a deliberately conservative system-safety guard, not a diagnosis of OOM or a proof that the G2 process alone caused every stall.

## 5. Comparison with M-Exp3E and M-Exp3F

| Measurement | M-Exp3E / M-Exp3F reconstruction | G2-A |
|---|---:|---:|
| First PSI full avg10 >=5% | 41.0 s | 52.001 s |
| Peak PSI full avg10 | 7.53% | 6.45% |
| Above-threshold span while workload resident | 6.5 s (14 samples through 47.5 s; post-teardown 48.0 s sample retained 7.53%) | 5.5 s (12 samples through 57.5 s) |
| Minimum MemAvailable | 7149.3 MiB | 7451.2 MiB |
| Maximum rolling 10-second swap-in + out | 7.46 MiB | 108.36 MiB |
| Per-state numerical commits | None in initial E harness | Five durable COMPLETED records |
| Per-process faults / RSS/PSS time series | Not captured in E; reconstructed only from process memory snapshots in F | Captured in G2-A sampler |

M-Exp3E established 30-second backbone + FP32-head residency but aborted during projection. M-Exp3F correctly found that E's PSI trigger was valid, memory did not approach the hard floor, swap activity was small, and recovery was prompt; it recommended a retry after durable per-state observability was implemented.

G2-A implemented that durable ledger and improved observability. It confirms the same broad pattern but now pinpoints repeated per-state memory spikes associated with the FP16 reference product. G2-A's higher swap activity than E remains below the configured guard; it does not change the safety-abort validity. Both experiments recovered after teardown; G2-A completed its 60-second recovery window.

## 6. Do all 20 G2-A projections need to be repeated?

**No, not for the next objective of proving real FP32-driven autoregressive speech generation.**

M-Exp3B already compared the original FP16 head against a value-preserving C-contiguous FP32 materialization on **20 real hidden states from five real prompts**:

- Full 155648-element output vectors exactly equal: 20/20.
- Top-1, ordered Top-5, and ordered Top-10 agreement: 20/20.
- Maximum, mean, RMS, and relative L2 error: zero.
- Cosine similarity: 1.0.
- The hidden-state capture itself was independently repeated bit-for-bit.

G2-A then repeated five of those real states while the Q4_K_M backbone and FP32 head were simultaneously resident. All five committed states had exact full-vector parity, zero error, and matching Top-1/Top-5/Top-10. Their source-head hash matches the M-Exp3B source head. The five committed states are short_en positions 0–3 and long_en position 0.

The uncompleted 15 would increase coverage of parity under simultaneous residency, but would not answer the next, more important question: whether the official MOSS-TTS v1.5 autoregressive delay-state path can generate and decode speech with the FP32 text head. Repeating all 20 would also repeat the FP16 reference operation that most plausibly creates the additional approximately 2.4 GiB temporary allocation. The production-like generation path needs the FP32 text projection, not an FP16 reference projection on every token.

This recommendation does not claim that M-Exp3B alone proves full autoregressive FP32 equivalence. It proves the isolated head's numerical parity on 20 real captured states. The next experiment must test the actual autoregressive loop, where every text-token decision is driven by FP32 logits and the generated 33-channel rows feed the next backbone step.

## 7. Shortest valid route to real audio generation

The local MOSS-TTS v1.5 config identifies MossTTSDelayModel, n_vq=32, and therefore 33 channels (one text channel plus 32 audio-codebook channels). The official model code has one text head and 32 audio heads; its generate method implements the text/audio masks, sampling, delayed-length counters, audio-end handling, and 33-channel autoregressive row construction. The official processor provides build_user_message, chat/prompt packing, delay/de-delay parsing, and audio-code decoding.

The shortest valid hybrid route is therefore:

1. Keep the official MOSS-TTS v1.5 processor, prompt builder, delay-state logic, and sampling implementation.
2. Use the already validated Q4_K_M backbone and existing bridge at ngl=16; do not instantiate the full BF16 Hugging Face Qwen3-8B backbone.
3. Feed the official prompt's real text/audio embeddings through the bridge. For each autoregressive step, retrieve the real final normalized hidden state from the bridge.
4. Route every text projection through the independent FP32 text head. Route all 32 audio projections through the actual extracted audio heads. Do not load or execute the FP16 text reference matrix in the generation process.
5. Preserve the official delay-state sampling and masks; feed each generated 33-channel row back through the actual embedding sum and bridge decode.
6. Decode the resulting audio-code sequence with the actual MOSS Audio Tokenizer v2. Validate the returned waveform and WAV independently.

The existing M-Exp2 run_ar_smoke.py is useful evidence that the bridge supports prefill, incremental embedding decode, and hidden-state retrieval, but its simplified greedy loop is not a substitute for the official 33-channel delay-state generation algorithm.

## 8. Audio sample-rate metadata check

There is a real config discrepancy to handle explicitly before writing a WAV:

- MOSS-TTS v1.5 config.json declares sampling_rate: 24000.
- MOSS Audio Tokenizer v2 config.json declares sample_rate and sampling_rate as **48000**, with two channels.
- The official processor's decode_audio_codes calls the codec decoder and returns waveform tensors, but it does not attach a sample-rate field to those tensors. The processor's 24000-Hz setting is used in its reference-audio input/encoding path.

For a no-reference Arabic synthesis test, verify the codec decoder's actual output convention and write the WAV header using the decoder's true sample rate (expected to be 48 kHz for the v2 codec). Do not infer the WAV rate from the returned tensor alone or silently relabel 24-kHz samples as 48 kHz.

## 9. Final forensic recommendation

The PSI abort was valid as a host-wide safety event. The available-memory and swap guards did not fire; there was no evidence of memory exhaustion or a persistent post-run pressure condition. The most likely workload-correlated trigger is the repeated FP16-reference MatVec, which appears to allocate or fault in a temporary buffer close to the full 2432-MiB head size.

**Recommendation: stop insisting on all 20 G2-A projections. Proceed, only after a separately approved run plan, to a fresh, separately guarded real MOSS-TTS v1.5 autoregressive generation experiment based on M-Exp3B's 20/20 exact numerical evidence and G2-A's five additional co-resident exact matches.** Keep every existing safety threshold unchanged. Do not execute that next experiment as part of this read-only review.

No WAV was generated or assessed in G2-A. No G2-B/G2-C generation, no retry, no M-Exp4, and no production integration occurred.
