# Experiment 20 — NVMe Expert I/O Bottleneck Investigation

**Verdict:** **`BOTTLENECK IDENTIFIED — candidate for controlled optimization experiment`**  
**Scope:** Strictly Read-Only Diagnostic Investigation of `PromotedDrama3Engine` (`S4_A`, `SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`). Zero production changes.

## Key Findings Summary

1. **Physical Hardware Constraint Discovered (`PCIe Gen3 x2`, `max_hw_sectors_kb = 128`, QLC NVMe):**
   - `/sys/class/nvme/nvme0` is an **`INTEL SSDPEKNW512GZL`** (`512 GB`, FW `C01C`) running at **`8.0 GT/s PCIe` × `width 2` (`PCIe Gen3 x2`, even though `max_link_width = 4`)**, capping hardware link bandwidth near `~1.6–1.7 GB/s` and delivering **`0.92–1.06 GB/s`** across `avg_phys_req = 98–103 KiB` (`avg_qd = 3.5–4.2`) with zero thermal throttling (`23.9 -> 34.9 °C` vs `76.9 °C` max).
2. **Where Worker Time Actually Goes (`99.5%` / `98.5%` in `1 MiB` `preadv` syscalls):**
   - Python executor overhead inside workers is trivial (`125 ms` Prefill / `324 ms` AR).
   - `256 B` scale reads (`30,837` calls) hit OS page cache **`98%` of the time (`58.8 ms` Prefill + `184.0 ms` AR total)**.
   - Virtually all worker time (`22.72 s` Prefill, `21.63 s` AR) sits inside **`1 MiB` expert weight `os.preadv()` syscalls** (`p50 = 3.27 ms` Prefill, `p50 = 0.366 ms` AR due to partial page-cache hits).
3. **Why AR Suffers `4.21 s` Exposed NVMe Waits While Prefill Hides Most of Its `5.86 s` Makespan:**
   - **Prefill (`io_workers=4`):** `94.5%` all-4-workers busy (`effective_concurrency = 3.91`), `8.47 GB` physical NVMe reads (`~74%` cold). `S4_A` lookahead (`14.6` avg outstanding) overlaps **`5.14 s` (`87.8%`)** of `5.86 s` NVMe makespan behind `torch.where`/H2D/GPU, leaving `0.72 s` exposed (which explained why removing `torch.where` in Exp 19 immediately exposed `3.71 s` NVMe wait).
   - **AR (`29` frames):** Out of `7,538` misses (`23.72 GB` logical), **`4,195` (`55.7%`!) are repeated reads of experts evicted from the `160`-slot VRAM cache (`3,343` unique AR experts; `1,097` shared with Prefill)**, while `kswapd` evicts **`3.85–4.42 million` clean pages (`14.7–16.9 GiB`) per run**! Consequently **`~29.1%` (`6,574 / 22,614`) of AR `1 MiB` weight reads spill back onto NVMe**, exposing **`4.21 s` (`52.9%` of `7.96 s` makespan)** on the critical path (`active_4 = 41.2%`, `effective_concurrency = 2.78`).

## Deliverables

- [experiment20_report.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/experiment20_report.md) — Complete diagnostic report answering all Phase 1–9 questions.
- [exp20_source_audit.md](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/exp20_source_audit.md) — Phase 1 source-code & checkpoint layout audit.
- [exp20_io_profile.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/exp20_io_profile.py) — Isolated clean & `audit_io` profiling harness.
- [experiment20_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/experiment20_results.json) — Machine-readable clean & instrumented I/O telemetry.
- [runs/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/runs/) — Clean/audit JSONs, WAVs, and raw NVMe sysfs telemetry snapshot.
- [SHA256SUMS](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp20/SHA256SUMS) — Checksums for all Experiment 20 deliverables.
