# MOSS-TTS v1.5 Experiments (`experiments/moss/`)

Engineering & integration artifacts for OpenMOSS `MOSS-TTS-v1.5` Delay 8B (`Q4_K_M` backbone + GPU FP16 Tokenizer v1):

- `baseline/m_exp2/` — Initial model acquisition manifests (`download_manifest.json`), `extraction_meta.json`, smoke scripts, and `tok_v2_roundtrip.wav` (duplicate BF16/F16/v2 checkpoints removed after canonical promotion to `models/moss/`).
- `optimization/` — `m_exp3a`..`m_exp3f` PyShare repair, CPU/GPU memory coexistence forensics, `m_exp3a_pyshare`, and `performance_optimization/` (`combo24` `~10.86 s` E2E vs `combo26`).
- `tokenizer/` — `m_exp3g/` (tokenizer v1 vs v2 forensics, `hello_world_test`, `recovery_report.md`, `recovered_hello_world_v1.wav`) and `tokenizer_gpu/` (GPU FP16 tokenizer acceleration + Phase 7 AR forensics).
- `reports/` — Historical feasibility, hybrid runtime, acquisition, and studio integration reports (`MOSS_*.md`).
