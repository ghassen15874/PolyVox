# M-Exp3E — Real Backbone + FP32 LM Head Coexistence

**Decision: ABORTED — coexistence residency passed; numerical validation incomplete.**

## Experimental contract

- One child process loaded the existing Q4_K_M backbone through the existing bridge at `ngl=16` and allocated an independent C-contiguous FP32 text head while the backbone remained resident.
- The simultaneous-residency hold target was 30 seconds. Projection used the five saved M-Exp3B fixtures (20 real hidden states) while both allocations remained resident.
- The parent monitored system recovery for 60 seconds after child exit.
- Guards: start MemAvailable >=5 GiB; abort below 3 GiB; PSI full avg10 >=5% sustained for 5 seconds; rolling 10-second swap-in plus swap-out >=128 MiB.

## Results

- Backbone loaded successfully in **1.543 s**; dimensions were 4096 hidden / 155648 vocabulary; `ngl=16`. GPU use after load was **2330 MiB / 4096 MiB**.
- Independent FP32 allocation succeeded: **2,550,136,832 bytes (2432 MiB)**, C-contiguous, conversion **2578.314 ms**. Process RSS after allocation was **5401.512 MiB**.
- Simultaneous residency hold completed: **30.027 s / 30 s**.
- Projection stage began, then the PSI safety guard interrupted it. Per-state intermediate results were not persisted by the initial harness, so the number of completed projections cannot be established. **No 20-state parity result is available.**
- During the child run, minimum MemAvailable was **7149.3203 MiB**, above the 3072 MiB abort floor. Peak PSI full avg10 was **7.53%**. PSI was >=5% in **15 samples**, spanning child elapsed **41.0–48.0 s**. Rolling 10-second swap-in plus swap-out peaked at **7.4609 MiB**, below its 128 MiB guard.
- The trigger was system-wide PSI; these counters cannot identify which process caused the pressure. The guard was honored and both allocations were released.
- Ordered teardown: FP32 head released, then backbone freed in **0.141 s**.
- Recovery monitoring: **121 samples / 60.0 s**. MemAvailable median was **12217.043 MiB** (minimum 12183.5156 MiB); it returned to the pre-child baseline range. Recovery PSI full avg10 median/max was **0.39% / 7.53%**.
- Protected assets and all fixture files/content remained unchanged: **True**.

## Preflight correction

The first preflight attempt compared SHA256 of each complete `.npy` container with hashes in the M-Exp3B manifest, which describe the tensor payload. That check stopped before model load. The harness was corrected to compare the loaded array's contiguous payload bytes with the manifest; all five fixtures then matched. `preflight_fixture_hashes.json` preserves the first, non-executing check.

## Interpretation

M-Exp3E demonstrates that the Q4_K_M backbone at `ngl=16` and the full 2.375 GiB FP32 head can coexist in one process for the required 30-second hold under the observed conditions. The experiment does **not** establish numerical parity because the projection phase was interrupted. It also does not establish full TTS correctness, Arabic/Tunisian speech quality, or production readiness.

No retry was started after the safety trigger. No M-Exp4 or production integration was started.

## Artifacts

- `exp3e_backbone_fp32_coexistence.py` and `README.md` — harness and execution contract.
- `child_environment.json`, `child_sampler.jsonl`, `child_results.json`, `child_process.json` — child evidence.
- `recovery_timeline.jsonl` — post-child monitoring.
- `hash_verification_before.json`, `hash_verification_after.json` — protected asset hashes.
- `fixture_hash_verification_before.json`, `fixture_hash_verification_after.json` — fixture file and payload integrity.
- `preflight_fixture_hashes.json` — initial file-container versus payload-hash mismatch; no model was loaded during that attempt.
- `results.json` — machine-readable decision and gate outcomes.
