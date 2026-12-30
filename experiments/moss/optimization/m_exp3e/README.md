# M-Exp3E — Real Backbone + FP32 LM Head Coexistence

This experiment checks whether the existing Q4_K_M MOSS backbone and a separate, C-contiguous FP32 text LM head can remain resident together in one process. It then checks FP16/FP32 projection parity on the 20 real hidden states captured in M-Exp3B.

## Execution

Run only with the approved PyShare interpreter:

```bash
/home/kali/.pyshare/environments/drama3-airllm/bin/python experiments/moss_m_exp3e/exp3e_backbone_fp32_coexistence.py
```

The script refuses to overwrite a non-empty experiment directory and verifies SHA256 hashes for the model, bridge, source head, protected production files, and all five hidden-state fixtures before loading the model. The child process owns both the backbone and FP32 matrix. The parent monitors recovery after child exit.

## Safety contract

- Start only with at least 5120 MiB `MemAvailable` and memory PSI `full avg10` below 5%.
- Require projected `MemAvailable` after the 2432 MiB FP32 matrix to remain at or above 3072 MiB.
- Abort below 3072 MiB `MemAvailable`.
- Abort if memory PSI `full avg10` remains at or above 5% for at least 5 seconds.
- Abort if system-wide swap-in plus swap-out reaches 128 MiB in a rolling 10-second window.
- Sample every 0.5 seconds. Monitoring failures are fail-closed.
- Hold simultaneous residency for 30 seconds before projection. Recover and monitor for at least 60 seconds after child exit.

System-wide PSI and swap counters are environmental signals and are not attributed exclusively to the experiment process.

## Scope boundary

All outputs are written under this directory. Existing weights, GGUF, bridge, fixtures, previous experiment results, DRAMA3 production files, swap settings, and unrelated applications/services are read-only. M-Exp3E does not perform full TTS, evaluate speech quality, integrate MOSS into production, or authorize M-Exp4.
