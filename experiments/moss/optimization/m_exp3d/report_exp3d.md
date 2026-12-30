# M-Exp3D — PSI Attribution & Memory Pressure Diagnosis

**Final decision: NO_SIGNIFICANT_PRESSURE**

## Scope and safety

- Desktop baseline was observed without FP32 allocation; normal applications/services remained running.
- Phase B allocated only an independent C-contiguous FP32 text LM-head. No MOSS backbone was loaded.
- No production files, earlier experiment results, weights, GGUF, bridge, swap settings, or unrelated processes were modified.
- Interpreter: /home/kali/.pyshare/environments/drama3-airllm/bin/python; Python 3.13.15; NumPy 2.5.5.
- Source matrix: /home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/extracted/lm_heads/lm_head_text.npy; shape [155648, 4096]; dtype float16; FP32 allocation 2,550,136,832 bytes (2.375 GiB).
- Guards: PSI full avg10 >=5% continuously for 5s; MemAvailable abort below 3072 MiB; start >=5120 MiB; rolling swap-in+out 10s >=128 MiB; max hold 30s.

## Phase outcomes

- Baseline monitor was left active for the requested 120s; 242 timestamped samples span 119.932s (sample-endpoint span), including the pre-allocation boundary snapshot.
- FP32 allocation: attempted=True, completed=True, triggered=False; conversion=2159.681ms; hold=30.031s.
- Safety trigger time: None; reasons: [].
- Python RSS/PSS while allocated: 2533488 kB / 2464.204 MiB; after release: 43116 kB / 32.2 MiB.
- Recovery: 120.004s across 241 samples; returned to baseline ranges=True.

## Quantitative comparison

| Phase | MemAvailable median / P90 / min / max (MiB) | PSI some avg10 median / P90 (%) | PSI full avg10 median / P90 (%) |
|---|---:|---:|---:|
| baseline | 12431.6797 / 12488.6668 / 12303.7969 / 12547.5312 | 0.0 / 0.0 | 0.0 / 0.0 |
| fp32_allocation | 9996.4062 / 10049.4984 / 9948.4219 / 12467.0312 | 0.21 / 0.88 | 0.21 / 0.88 |
| recovery | 12383.375 / 12421.1445 / 12302.9727 / 12493.168 | 0.0 / 0.01 | 0.0 / 0.01 |

### PSI full avg10 time above thresholds (estimated from sampled intervals)

| Phase | >1% | >3% | >5% |
|---|---:|---:|---:|
| baseline | 0.0s | 0.0s | 0.0s |
| fp32_allocation | 2.0s | 0.0s | 0.0s |
| recovery | 0.0s | 0.0s | 0.0s |

### System-wide swap, faults, and reclaim counters

- Baseline: swap-in 0.0312 MiB; swap-out 0.0 MiB; pgfault 376055; pgmajfault 45.
- Allocation sample window: swap-in 0.0078 MiB; swap-out 0.0 MiB; pgfault 126956; pgmajfault 14; direct page scans 369; direct page steals 367.
- Recovery: swap-in 1.2695 MiB; swap-out 0.0 MiB; pgfault 434334; pgmajfault 304.
- These are system-wide counters and are not attributed to the experiment process without process-specific evidence.

### Process-level evidence

- results.json records PID/name RSS/PSS comparisons between baseline and a live-allocation top-process sample, plus recovery. JSONL samples include Python RSS/PSS and major/minor faults.
- Browser and desktop workload varies over time; global PSI/swap shifts are temporal associations, not exclusive process attribution.

## Interpretation

- Baseline pressure detected: False.
- Material FP32-associated increase by the stated descriptive threshold: False.
- Recovery to baseline ranges: True.
- MemAvailable fell by about 2.4 GiB during FP32 residency, as expected from the allocation size, but remained near 9.95 GiB at its minimum. PSI full avg10 peaked at 1.08% and exceeded 1% for an estimated 2 seconds; it never reached 3% or 5%.
- Allocation-window global swap-in was small and swap-out was zero. Reclaim/compaction counters increased; these are system-wide and should not be attributed solely to this process.
- Classification rule: Baseline pressure: median full PSI avg10 >=1%, or max >=5%, or estimated >1% duration >=10s. Material increase: allocation median exceeds baseline by >=1 percentage point, or allocation max exceeds baseline max by >=3 points. Descriptive classification, not proof of exclusive causation..

## Integrity

- All source and protected-file hashes unchanged: True.
- SHA256 before/after details are in hash_verification_before.json and hash_verification_after.json.

## Artifacts

- exp3d_memory_diagnostics.py
- phase_a_baseline.jsonl
- phase_b_fp32_allocation.jsonl
- phase_c_recovery.jsonl
- environment_audit.json
- allocation_release_events.json
- hash_verification_before.json
- hash_verification_after.json
- results.json

**Boundary:** no Backbone + FP32 coexistence, production integration, or E2E benchmark was attempted.
