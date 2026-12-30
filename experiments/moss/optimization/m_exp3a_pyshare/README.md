# M-Exp 3A starter package

This package contains:
- `repair_python313.sh`: cautious Python 3.13 runtime recovery for the existing PyShare environment.
- `exp3a_cpu.py`: baseline, CPU thread sweep, precision comparisons, and exact blocked-argmax experiments.
- `report_exp3a.py`: Markdown report generator from JSON outputs.

## Important

I cannot execute installation commands on your Kali machine from this chat. Run the repair script locally and inspect its log.

The repair script first checks whether Kali's configured repositories offer Python 3.13. It does not create a virtual environment and does not install Python packages into PyShare. If no package candidate exists, it exits rather than silently changing your system.

If the script installs Python 3.13, it repoints only:
- `PyShare/bin/python3.13` -> actual Python 3.13 executable
- `PyShare/bin/python` -> `python3.13`

It deliberately does not alter `lib/python3.13` or package directories. Review the symlink state before running it because the previous attempt created `lib/python3.14 -> python3.13`.

## Run recovery

```bash
cd /home/kali/Desktop/Drama3-AirLLM
bash /path/to/repair_python313.sh
```

If `apt-cache policy python3.13` reports no candidate, do not repoint PyShare to Python 3.14. A source-built Python 3.13 runtime can be installed side-by-side, but it must be built with a compatible ABI and linked to the required standard library. Decide that route only after reviewing the recovery log.

## Run experiments

Use the PyShare interpreter explicitly:

```bash
PY=/home/kali/.pyshare/environments/drama3-airllm/bin/python
W=/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp2/weights_v15/lm_heads/lm_head_text.npy
OUT=/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3a/results
mkdir -p "$OUT"

"$PY" exp3a_cpu.py --mode baseline --weights "$W" > "$OUT/baseline.json"
"$PY" exp3a_cpu.py --mode threads --weights "$W" > "$OUT/threads.json"
"$PY" exp3a_cpu.py --mode precision --weights "$W" > "$OUT/precision.json"
"$PY" exp3a_cpu.py --mode blocked --weights "$W" > "$OUT/blocked.json"

"$PY" report_exp3a.py --results-dir "$OUT" --output "$OUT/exp3a_report.md"
```

Run from the directory where these scripts are stored, or use their absolute paths.

## Important methodological notes

1. `--mode threads` starts a fresh child process for each of 1, 2, 4, and 8 BLAS/OpenMP threads. This is necessary because thread environment variables must be set before importing NumPy.
2. Precision experiments compare the existing FP16-mmap/FP32-input path, FP16-input path, and (only if the conservative RSS estimate allows) an FP32 materialized copy.
3. The blocked projection computes the exact global argmax over the full vocabulary. It does not truncate vocabulary rows.
4. This starter script does not benchmark GPU offload. GPU experiments should only begin after PyShare CUDA verification.
5. The script uses a deterministic synthetic hidden vector because the original AR smoke harness's exact hidden state may not be exposed as a reusable fixture. Therefore these results are matrix-kernel diagnostics, not a replacement for the real AR validation.
6. The script enforces the process RSS ceiling but does not guarantee a hard system-wide RAM ceiling. Monitor system memory and swap externally.
