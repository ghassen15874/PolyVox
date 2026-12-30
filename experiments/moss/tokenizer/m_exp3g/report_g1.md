# M-Exp3G — Gate G1 Harness Engineering & Offline Validation

**G1 status: PASS — harness and offline fault-injection suite completed.**  
**Gate boundary: STOPPED before G2. No real model/CUDA execution or FP32 head allocation was performed.**

## 1. Scope and isolation

- New isolated workspace: `experiments/moss_m_exp3g/`; no earlier experiment directory was modified.
- Harness: `exp3g_durable_validation.py`.
- G1 invoked only `--offline-tests`; tests used synthetic JSON records and did not import NumPy or PyTorch.
- Real M-Exp3B fixture payloads were not loaded or projected; fixture files were read only for integrity hashing.
- Real execution is separately gated by `--execute-real`; it was not invoked and requires separate explicit approval.

## 2. Durable persistence

- Immutable per-state JSON commits use unique same-directory temporary files, flush, file fsync, atomic `os.replace`, and parent-directory fsync.
- Completed state records require the full schema, `COMPLETED` status, and a valid canonical record SHA256.
- Separate atomic STARTED markers survive interrupted projections and never count as completed states.
- The run manifest is atomically updated after each commit. Recovery validates state files and reconstructs only the contiguous prefix; gaps and duplicate commits fail closed.
- `abort.json` is atomically persisted with exact exception/reason, guard threshold and observations, wall/monotonic timestamps, last success, in-flight state, and latest sampler row.
- Sampler and recovery JSONL append operations fsync each observation.
- G2 report generation covers per-state timing, aggregate/median speedup, parity, maximum errors, memory/PSI, swap, recovery, integrity, and the required decision classes.

## 3. Preserved methodology and guards

- Q4_K_M backbone, `ngl=16`, original FP16 head, value-preserving C-contiguous FP32 conversion, matrix orientation, five M-Exp3B fixtures and 20 states are unchanged.
- Projection expression, exact-vector parity, top-1/top-5/top-10 definitions, and numerical metrics are retained from M-Exp3E.
- Guards unchanged: initial MemAvailable >=5120 MiB; abort floor 3072 MiB; PSI full avg10 >=5% sustained 5 s; rolling 10 s swap-in+out >=128 MiB; initial PSI full avg10 <5%.
- Simultaneous residency hold remains 30 s; recovery remains 60 s; teardown releases FP32 before the backbone.

## 4. Offline fault-injection results

| Test | Result | Verified behavior |
|---|---|---|
| A_normal_completion | PASS | Multiple state commits and manifest validation |
| B_interrupted_temp_write | PASS | Partial temp file excluded; STARTED marker retained |
| C_rename_before_manifest | PASS | Committed state discovered and manifest reconstructed |
| D_guard_trigger | PASS | Abort persisted; in-flight state incomplete; previous states readable; sampler row durable |
| E_restart_recovery | PASS | Contiguous prefix recovered; duplicate rejected; later orphan reported, not skipped |
| F_integrity | PASS | Tampered record rejected; temporary and STARTED excluded |

All six tests passed: **True**.
NumPy imported: `False`; PyTorch imported: `False`.
Model loaded: `False`; CUDA initialized: `False`; FP32 head allocated: `False`; real fixtures read: `False`.

## 5. Example artifacts

- Completed synthetic state: `offline_tests/run_3f5e17fba6/examples/synthetic_state_completed.json`.
- Example run manifest: `offline_tests/run_3f5e17fba6/examples/example_run_manifest.json`.
- Example abort record: `offline_tests/run_3f5e17fba6/examples/example_abort.json`.
- Test results: `offline_tests/run_3f5e17fba6/offline_test_results.json`.
- Latest test pointer: `offline_tests/latest_run.json`.

## 6. Integrity verification

- M-Exp3E evidence: 14 files unchanged: `True`.
- M-Exp3F evidence: 3 files unchanged: `True`.
- M-Exp3B fixtures/reports/results: 102 files unchanged: `True`.
- Protected assets: 7; all expected hashes match and remain unchanged: `True`.
- Combined integrity result: **True**.
- Harness SHA256: `c617cea9cef4e75edc776e3a0b3308f52ae414999a905d94e534015cb08fec3d`.
- Detailed manifests: `integrity_before.json`, `integrity_after.json`.

## 7. G1 conclusion

G1 is complete: durable persistence is implemented, all six synthetic fault-injection cases pass, and all protected evidence/assets remain unchanged.
**STOP: G2 has not started.** No backbone load, CUDA workload, FP32 LM-head allocation, or real hidden-state numerical validation occurred. Wait for explicit approval before invoking `--execute-real`.
No automatic retry, M-Exp4, or production integration is authorized or performed.
