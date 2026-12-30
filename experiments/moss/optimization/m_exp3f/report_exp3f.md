# M-Exp3F — Memory Pressure Forensics & Harness Observability

**Recommendation: `RETRY_JUSTIFIED` after the observability changes below.**  
**Scope: read-only forensic analysis. No model load, CUDA workload, or FP32 matrix allocation was performed.**

## 1. Executive summary

The M-Exp3E PSI guard was valid. The first recorded `memory full avg10` sample at or above 5% was at child elapsed **41.0 s**. It remained above the threshold through **47.5 s** (14 consecutive 0.5-second samples, a 6.5-second observed span). The sampler recorded the configured 5-second sustained condition and the child raised `MemoryError`. Teardown released FP32 before the backbone.

The event is **plausibly associated with MOSS process memory activity**. From 35.0 to 47.5 seconds, child RSS/PSS rose by **2967.8 MiB**, anonymous memory rose by **2092.8 MiB**, and system `MemAvailable` fell by **2093.3 MiB**. Global direct reclaim, kswapd reclaim, page faults, and compaction counters advanced concurrently. This is strong temporal association, but system-wide PSI and vmstat cannot establish exclusive causation or rule out concurrent workloads.

No memory exhaustion was observed: minimum `MemAvailable` was **7149.3 MiB**, above the 3072 MiB abort floor. Swap activity was small: maximum rolling 10-second swap-in plus swap-out was **7.46 MiB**, far below 128 MiB. Numerical parity remains incomplete because individual state results were not durably persisted.

## 2. Reconstructed event timeline

| Child elapsed | Observation |
|---:|---|
| 0 s | Child starts; system PSI is 0%. |
| ~1.5 s | Backbone load completes; GPU reports 2330 MiB used. |
| ~4.5 s | FP32 allocation completes (2,550,136,832 bytes); allocation snapshot `MemAvailable` is ~9664 MiB. |
| ~34.6 s | 30.027-second simultaneous-residency hold completes. |
| 35.0 s | Critical window starts: PSI full avg10 0.45%; child RSS/PSS ~5939.6/5924.5 MiB. |
| 37–38 s | RSS/PSS rise to ~9022/9007 MiB; `MemAvailable` falls to ~7222 MiB; PSI full avg10 is 2.54%. |
| 38.5 s | RSS/PSS abruptly fall to ~6913/6898 MiB and `MemAvailable` rebounds. The harness records no event explaining this fluctuation. |
| **41.0 s** | **First recorded PSI full avg10 >=5%:** 5.34%; `MemAvailable` 7423.8 MiB; RSS/PSS 8667.2/8652.2 MiB. |
| 41.5 s | PSI remains 5.34%; critical-window `MemAvailable` minimum is 7149.6 MiB. |
| 42.0 s | RSS/PSS fall to ~6865/6850 MiB; PSI remains 5.34%. |
| 43–47.5 s | PSI remains >=5%, reaching 7.53%; RSS/PSS repeatedly rise toward ~8.9 GiB. |
| ~46 s onward | Sampler records PSI >=5% sustained for at least 5 seconds; later reasons record 5.5–7.0 seconds. |
| 48.0 s | Teardown sample: RSS/PSS fall to ~1517/1502 MiB and `MemAvailable` rises to ~12046 MiB. |
| 48.55 s | Child exits with return code 2 after the guard abort. |

`forensic_timeline.json` preserves every half-second sample from elapsed 35–48 seconds and the first 15 seconds of recovery.

## 3. PSI and memory-pressure analysis

- First threshold crossing: **41.0 s**, `some avg10 = full avg10 = 5.34%`.
- Last above-threshold sample while both allocations were still resident: **47.5 s**; the 48.0 s sample was captured after teardown and still showed 7.53% because avg10 retains recent stalls. There were 14 consecutive above-threshold samples while both allocations were resident, spanning 6.5 seconds; the 48.0 s post-teardown sample was the 15th.
- Guard: 5.0% for 5.0 seconds. Recorded reasons include 5.000, 5.500, 6.000, 6.500 and 7.000 seconds. **Trigger validity: CONFIRMED.**
- `some` and `full` values are identical in the captured samples. Both are system-wide pressure indicators, not process-specific attribution.
- From 35.0 to 47.5 s, process RSS/PSS increased **2967.8 MiB** (PSS delta 2967.8 MiB), anonymous memory increased **2092.8 MiB**, and `MemAvailable` decreased **2093.3 MiB**. RSS/PSS show sharp drops at 38.5, 42.0 and 45.0 seconds without matching harness allocation/free events.
- System-wide vmstat deltas over 35.0–47.5 s: `pgscan_direct` +227,908; `pgsteal_direct` +130,882; `pgscan_kswapd` +711,926; `pgsteal_kswapd` +548,694; `pgmajfault` +699; `pgfault` +1,168,725; `compact_stall` +2,272. These confirm concurrent reclaim/fault/compaction activity at system scope.
- Swap deltas over the same interval: 59 pages in (~0.230 MiB), 1857 pages out (~7.254 MiB). The rolling 10-second peak was only 7.46 MiB, so significant swap pressure was not observed.
- CPU utilization, per-process CPU time/faults, `/proc/self/io`, block I/O, and cgroup-scoped PSI/events were not captured.

## 4. Recovery — first 15 seconds

At release, `MemAvailable` was **12293.1 MiB**, already **+338.4 MiB** above the pre-child baseline (**11954.7 MiB**). During the first 15 seconds it ranged from **12206.2 to 12306.4 MiB** and was **12211.2 MiB** at the last sample (14.5 seconds). This indicates prompt recovery with no persistent low-memory condition.

PSI full avg10 fell from 7.53% to below 5% by **5.0 s**, reaching 1.96% at the 14.5-second sample. Avg60 fell from 2.10% to 1.72%; avg300 moved from 0.49% to 0.48%. This is consistent with rolling-window carryover: avg10 decays first, while longer windows retain earlier stalls. The high first recovery sample is not proof that pressure remained at its peak after process termination.

Over the first 15 seconds, system swap-in rose by **21 pages (~0.082 MiB)** and swap-out did not increase. This residual activity is small and system-wide.

## 5. Evidence classification

| Question | Classification | Finding |
|---|---|---|
| Was the 5% PSI trigger valid? | **CONFIRMED** | First crossing 41.0 s; 6.5-second observed continuous span; guard logged >=5 seconds. |
| Was memory exhaustion observed? | **CONFIRMED: no** | Minimum `MemAvailable` 7149.3 MiB; no OOM evidence; abort floor 3072 MiB. |
| Was significant swap activity observed? | **CONFIRMED: no** | 7.46 MiB maximum rolling 10-second swap-in+out vs 128 MiB guard. |
| Was reclaim/page-fault/compaction activity present? | **CONFIRMED** | Global direct/kswapd scan+steal, page-fault, and compaction counters advanced. |
| Did MOSS contribute to pressure? | **SUPPORTED** | Child RSS/PSS/anonymous memory grew as MemAvailable fell and global reclaim/compaction advanced. |
| Can global pressure be attributed solely to MOSS? | **UNKNOWN** | No per-process PSI/cgroup attribution or concurrent process telemetry. |
| Did memory recover promptly? | **CONFIRMED** | MemAvailable was above baseline at release; PSI avg10 fell below 5% in ~5 seconds. |
| Is numerical parity established? | **CONFIRMED: no** | No per-state durable result records; aggregate parity unavailable. |
| Is another numerical attempt justified? | **SUPPORTED** | No exhaustion or significant swap; recovery prompt; improve observability while retaining guards. |

## 6. Root-cause hypotheses and confidence

1. **MOSS process memory growth contributed to reclaim and PSI stalls — medium/high confidence.** Process RSS/PSS and anonymous memory rise substantially during the same interval as falling MemAvailable, direct reclaim, and compaction. This does not prove exclusive causation.
2. **Concurrent unrelated system activity contributed — low/medium confidence, unresolved.** Global PSI/vmstat cannot distinguish other processes, and the run did not capture process inventory, CPU, or I/O. There is no direct evidence identifying a separate culprit.
3. **PSI rolling-window carryover explains elevated initial recovery values — high confidence.** Avg10 falls below 5% within about five seconds after release while MemAvailable is already recovered; avg60/avg300 decay more slowly.
4. **Memory exhaustion or swap thrashing caused the abort — very low confidence; measurements contradict it.** MemAvailable stayed above 7 GiB and swap activity was far below the guard.

## 7. Harness observability defects

- Projection rows live in the in-memory `fixture_rows` list and are only written to `child_results.json` after all 20 states finish. A guard exception discards all partial state metrics.
- `child_results.json` uses direct `Path.write_text`, without temp-file rename or fsync; interruption can leave truncated JSON.
- Parent recovery rows are held in memory and written only after the full 60-second period, so parent interruption loses partial recovery data.
- Guard reasons are persisted only at child teardown, not atomically at trigger time.
- Sampler JSONL rows are flushed but not fsynced; sudden system failure can lose recent rows.
- Process sampling omits `/proc/self/stat` minor/major faults, `getrusage` CPU/fault counters, `/proc/self/io`, and cgroup memory PSI/events. Global vmstat is not process attribution.
- No durable per-state STARTED/COMPLETED ledger or reconstructible last-successful index exists. `sampler.check()` runs before a projection state; a trigger during a matrix multiply is only acted on at the next check, so the in-flight result can be lost.

## 8. Atomic persistence design

Keep the FP16 reference, FP32 conversion, matrix orientation, 20 fixture states, numerical methodology, and every current safety threshold unchanged. Use a fresh run directory in the next approved experiment.

### Per-state JSON schema

Write one immutable file per state, for example `states/000_short_en_00.json`:

```json
{
  "schema_version": 1,
  "run_id": "<uuid>",
  "fixture_id": "short_en",
  "hidden_state_index": 0,
  "global_state_index": 0,
  "input": {"shape": [4096], "dtype": "float32", "array_sha256": "<sha256>", "head_fp16_file_sha256": "<sha256>"},
  "timestamps": {"started_utc": "<ISO-8601>", "completed_utc": "<ISO-8601>", "duration_ms": 0.0},
  "status": "COMPLETED",
  "numerics": {"exact_vector_match": true, "max_abs_error": 0.0, "mean_abs_error": 0.0, "rms_error": 0.0, "top1_match": true, "top5_full_overlap": true, "top10_full_overlap": true, "fp16_top5": [], "fp32_top5": []}
}
```

A state file is the commit record: create it only after both projections, finite checks, metrics, and serialization succeed. Write to a unique same-directory temporary file, flush, `fsync` the file, `os.replace(temp, final)`, then `fsync` the parent directory. Temp files and STARTED markers never count as completed results. Include fixture payload and source-head hashes either in every record or in a referenced immutable run manifest.

### Run manifest and abort record

Atomically update `run_manifest.json` after every committed state. Include schema/run ID, code hash, interpreter/NumPy/BLAS/thread configuration, fixture IDs/hashes, head hash, expected state order, unchanged guard configuration, run status, completed files, and `last_successful_global_state_index`. Treat the manifest as an index; derive authoritative completion by validating committed state files in expected order.

On a guard trigger, immediately atomically write `abort.json` with exact exception/reason, guard name/threshold, observed PSI/MemAvailable/swap, wall and monotonic timestamps, last successful global index, current fixture/index, and latest sampler sample. Preserve a STARTED marker for the interrupted state. Never mark it complete.

### Execution state machine

`PREFLIGHT -> BACKBONE_LOADED -> FP32_ALLOCATED -> RESIDENCY_HOLD -> PROJECTION_READY -> STATE_STARTED -> STATE_COMMITTED -> ... -> ALL_STATES_COMMITTED -> TEARDOWN -> RECOVERY -> COMPLETE`.

Any active state can transition to `ABORTING`: persist `abort.json`, mark the run `ABORTED`, release FP32 first, then free the backbone. If a crash occurs after a state-file rename but before manifest update, rebuild the manifest from valid state files. Compute the last-successful index from the contiguous committed sequence, never before the state commit.

## 9. Recommendation

**`RETRY_JUSTIFIED`**, conditional on implementing and reviewing atomic per-state persistence and immediate abort-event recording first. Evidence shows prompt recovery, no memory exhaustion, and no significant swap. The PSI trigger was valid and temporally associated with substantial child memory growth. A retry may safely abort again; the objective is to retain completed numerical evidence if that happens. Keep PSI 5%/5 s, MemAvailable floor 3072 MiB, rolling swap guard 128 MiB, and ordered teardown unchanged.

## 10. Exact conditions before M-Exp3G

- Review the revised harness for atomic state commits, durable abort metadata, reconstructible last-successful index, and incremental recovery logging.
- Keep all existing PSI, memory, and swap thresholds unchanged.
- Verify source-head and all 20 fixture hashes before execution; hash protected model, bridge, and production assets before and after.
- Require initial MemAvailable >=5120 MiB and PSI full avg10 <5%.
- Record process RSS/PSS, `/proc/self/stat` faults, `getrusage`, `/proc/self/io`, global vmstat deltas, and cgroup memory PSI/events where already available without system reconfiguration.
- Use a fresh output directory and approved PyShare interpreter; never overwrite prior evidence.
- On any guard trigger, persist the abort immediately, release FP32 before backbone, and preserve every committed state.
- Review M-Exp3G results and integrity before considering later work.

No M-Exp3G run was started. No M-Exp3E artifact, fixture, model, bridge, or production file was modified.
