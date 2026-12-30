# Experiment 23.1B-1 — Asynchronous Prefill I/O Overlap Report

**Date:** 2026-12-09  
**Verdict:** **`NO MEANINGFUL E2E OR PREFILL IMPROVEMENT — CANDIDATE NOT RECOMMENDED FOR INTEGRATION`**  
**Artifact Directory:** [experiments/exp23/phase1b1/](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/)  
**Candidate Source:** [exp23_1b1_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/exp23_1b1_candidate.py) (`Exp23AsyncPrefillEngine`)  
**Machine-Readable Results:** [experiment23_1b1_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/experiment23_1b1_results.json)  
**Production State:** Unchanged (`Comb17` at `047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`, `cache_cap = 160`, `S4_A` backup intact at `48cd0b...`).

---

## Executive Summary

Experiment 23.1B-1 investigated whether overlapping synchronous Prefill `read_tensor_cpu()` reads (`~4.881 s` across `pf_bb`, `pf_tower`, and `frame0` in Exp 23.1A) with independent Prefill computation yields a reproducible end-to-end latency reduction without modifying expert I/O coalescing, scale preloading, cache capacity, or worker counts.

- **Phase 1 Dependency Audit** established that `pf_bb` dense reads (`2,729.86 MiB`, `611` calls) sit inside a phase where the `4` I/O workers (`self.executor`) and PCIe Gen3 x2 NVMe link are already **`95.9%` saturated (`3.935 / 4.0` workers)** streaming `8,593 MiB` of MoE experts, whereas **`prefill_tower()`** executes **`182` synchronous `QD=1` `read_tensor_cpu()` calls (`2,028.27 MiB`, `1.8344 s` in cold DAG probe)** sequentially ahead of **`1.0526 s` of independent CPU layer compute** while all `4` `executor` workers and GPU sit `100%` idle.
- **Phase 2–3 Validation:** `Exp23AsyncPrefillEngine(PromotedDrama3Engine)` overlaps `prefill_tower` layer `idx + 1`'s `14` independent weight reads (`<= 156 MiB`, `168` total lookahead submits across layers `1..12`) onto `self.executor` while CPU computes layer `idx`. It passed **`100%` output parity** (`319/319` tokens, `29` frames, natural EOS `248046`, WAV SHA-256 `4b5391...1d092`), **`0` leaked threads** across repeats (`threads_before=1, threads_after=1`), and both **layer-3 compute exception** and **layer-2 worker `IOError` propagation + future cleanup tests**.
- **Phase 4 Controlled Paired Benchmark (`4` warmups + `6` balanced `AB/BA` pairs, `pswpout = 0`, `VmSwap = 0.0 MiB` on all `12/12` measured runs):**
  - **Direct target (`prefill_s`):** `Comb17` median **`12.8061 s`** vs. `AsyncPrefill` median **`12.7997 s`** → paired gain **`+0.0276 s` median (`+0.0146 s` mean, 95% CI `[-0.0833, +0.1069] s`)** — **statistically indistinguishable from zero**.
  - **Full `E2E` (`e2e_s`):** `Comb17` median **`32.5271 s`** (`mean 32.5521 s`, `std 0.3833 s`) vs. `AsyncPrefill` median **`31.9983 s`** (`mean 32.2874 s`, `std 0.6775 s`) → paired gain `+0.2288 s` median (`+0.2646 s` mean, `4 / 6` wins, `std = 0.7895 s`, **95% CI `[-0.2992, +0.8285] s` mean / `[-0.5633, +1.1283] s` median**, straddling zero). Note that `P5`/`P6` E2E differences (`+0.98 s`, `+1.28 s`) came from random `AR` stage variance (`+0.82 s`, `+0.88 s`), where `AsyncPrefill` has zero code differences.

---

## Phase 1 — Read-Only Dependency DAG & Timing Breakdown ([phase1_dag_probe.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/phase1_dag_probe.json))

Every `read_tensor_cpu()` call inside Prefill + Step 0 decode is categorized below:

| Call Site / Stage | Tensors | Total Size | Sync Read (`s`) | Compute (`s`) | Consumer / Buffer | Parallelizable Safely? |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`pf_bb` Attention & Norms (`L0..L39`)** | `370` | `2,449.55 MiB` | `2.1811` | GPU Attn (`pf_bb` total `12.1954 s`) | `_get_dense_gpu` → VRAM (`vram_dense`) | **Unsafe/Low net gain:** `executor` + Gen3 x2 link already `95.9%` busy with `8.59 GiB` MoE lookahead (`pump_lookahead`); concurrent dense reads delay MoE chunks. |
| **`pf_bb` Post-Attn MLP (`post_norm, gate, shared_expert`)** | `240` | `280.31 MiB` | `0.3468` | Runs sequentially *after* Attention inside Layer `lid` | `_get_dense_gpu` → VRAM (`vram_dense`) | Bounded max `<= 0.35 s` (`8.7 ms`/layer) while competing with Layer `lid-1`/`lid` MoE I/O. |
| **`pf_bb` Final `norm.weight`** | `1` | `0.004 MiB` | `0.0001` | `forward_backbone` tail | VRAM | Negligible. |
| **`prefill_tower` (`shared 0..3` + `mtp 0..8`)** | **`182`** (`13 × 14`) | **`2,028.27 MiB`** (`156.02 MiB`/layer) | **`1.8344`** | **`1.0526`** *(total `2.8870 s`)* | `_get_dense_cpu` → host `ram_dense` (reused in AR!) | **YES — Strictly independent weights per layer!** Zero dependency on prior layer output `h`, zero GPU/MoE activity (`executor` `100%` idle), sequential offsets in shards `14` & `15`. |
| **`frame0` Decode (`mtp.heads.0..8`)** | `9` | `144.00 MiB` | `0.1160` | `0.2206` *(total `0.3366 s`)* | `_get_dense_cpu` → host `ram_dense` | Max bound `<= 0.12 s`. |

### Explicit Prefill Tower Dependency DAG (`Exp23AsyncPrefillEngine`)

```text
  prompt_rows ─▶ forward_backbone() [GPU + MoE on executor] ─▶ h_all [pf_bb finished; executor idle]
                                                                  │
                                                                  ▼
                 [Layer 0: sync materialize 14 weights in ram_dense] ──▶ Compute _run_tower_layer(0, h)
                                                                  │              │ (concurrent on main thread, cores {0..3})
                                                                  └─(executor)──▶ Read Layer 1 (14 weights -> local torch.empty -> drain to ram_dense)
                                                                                 │
                                                                                 ▼
                 ... Repeat idx = 1..11: drain(idx) ─▶ submit(idx+1, executor) ─▶ Compute _run_tower_layer(idx, h) ...
                                                                                 │
                                                                                 ▼
                                                                  drain(12) ─▶ Compute _run_tower_layer(12, h)
```

---

## Phase 2–3 — Candidate Design & Validation

Implemented strictly inside isolated subclass `Exp23AsyncPrefillEngine(PromotedDrama3Engine)` ([exp23_1b1_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/exp23_1b1_candidate.py)):
- Bounded lookahead depth of **exact `1` layer** (`<= 14` pending `Future`s, `~156 MiB`) using existing `self.executor` (`ThreadPoolExecutor.submit(self.executor, self.reader.read_tensor_cpu, tname)`).
- Layer `0` materializes cleanly before Layer `1` submits to prevent intra-step I/O self-contention; workers write into fresh local `torch.empty` tensors and only the main thread inserts into `self.ram_dense` in canonical `_run_tower_layer` order.
- Guaranteed `try ... finally:` cancellation/drain prevents leaked workers or pending futures on any error.

### Phase 3 Validation Results ([phase3_parity_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/phase3_parity_results.json), [phase3_fault_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/phase3_fault_results.json))

- **Repeated Run Parity & Cleanup (`2` runs):** Both returned `319/319` tokens, `29` frames, `natural_eos = true`, exact WAV SHA-256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`, `168` async submissions (`12 × 14`), `resident_after_close = 0`, identical post-close GPU alloc (`8.189 MiB`), `threads_before = 1 / threads_after = 1`, `ram_dense_count = 0` (`0.0 MiB`) after `close()`.
- **Fault Injection:**
  - `case_a` (`RuntimeError` injected at `_run_tower_layer(3)` while Layer `4` `14` futures pending): exception propagated cleanly, all `56` submitted futures drained/cancelled (`resident_count() = 0`).
  - `case_b` (`IOError` injected in background worker `read_tensor_cpu` for `shared.layers.2`): worker exception propagated cleanly upon `fut.result()` drain, `resident_count() = 0`.

---

## Phase 4 — Controlled Paired Benchmark (`Comb17` vs. `AsyncPrefill`, `audit_events=False`)

*(Four warmups — `warmup_01_Comb17 = 34.9460 s`, `warmup_02_AsyncPrefill = 34.6678 s`, `warmup_03_Comb17 = 34.8924 s (pswpout=8604)`, `warmup_04_AsyncPrefill = 33.6182 s` — executed first and excluded from paired stats; all `12/12` measured runs passed `pswpout = 0`, `VmSwap = 0.0 MiB`, `319/319` tokens, `29` frames, exact WAV SHA-256, `256.8 MiB` VRAM headroom.)*

| Pair (Order) | `Comb17` `e2e_s` | `AsyncPrefill` `e2e_s` | `ΔE2E` (`A - B`) | `Comb17` `pf_s` | `AsyncPrefill` `pf_s` | **`ΔPrefill` (`A - B`)** | `AsyncPrefill` `tower_s` (`wait_s`) | `ΔAR` | `Comb17` / `AsyncPrefill` `NVMe MB/s` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1 (`AB`)** | `32.9621` | `33.2349` | `-0.2728 s` | `12.8582` | `12.8952` | `-0.0370 s` | `2.5731` (`1.2200`) | `-0.1442` | `918.3` / `904.7` |
| **P2 (`BA`)** | `32.1981` | `33.0518` | `-0.8537 s` | `12.7911` | `12.8545` | `-0.0634 s` | `2.6439` (`1.2131`) | `-0.7230` | `942.7` / `906.6` |
| **P3 (`BA`)** | `32.3314` | `31.9660` | `+0.3654 s` | `12.9157` | `12.7449` | `+0.1708 s` | `2.5583` (`1.2167`) | `+0.2248` | `948.3` / `909.1` |
| **P4 (`AB`)** | `32.1229` | `32.0306` | `+0.0923 s` | `12.7516` | `12.9269` | `-0.1753 s` | `2.6802` (`1.2207`) | `+0.1833` | `937.3` / `914.4` |
| **P5 (`AB`)** | `32.7227` | `31.7455` | `+0.9772 s` | `12.8040` | `12.7117` | `+0.0923 s` | `2.6034` (`1.2098`) | `+0.8217` | `945.2` / `915.1` |
| **P6 (`BA`)** | `32.9753` | `31.6959` | `+1.2794 s` | `12.8082` | `12.7082` | `+0.1000 s` | `2.6374` (`1.2060`) | `+0.8773` | `934.5` / `915.4` |
| **Median** | **`32.5271`** | **`31.9983`** | `+0.2288 s` *(95% CI `[-0.563, +1.128]`)* | **`12.8061`** | **`12.7997`** | **`+0.0276 s`** *(95% CI `[-0.119, +0.135]`)* | `2.6204` (`1.2149`) | `+0.2041` | `940.0` / `911.8` |

---

## Why the Apparent `4.881 s` Sync Read Time Did Not Convert into E2E Savings

1. **`prefill_tower` is NOT actually gaining speed (`+0.0276 s` median):** Even though `prefill_tower_async_wait_s` fell from `~1.83 s` sync read time to **`1.2149 s`** (proving `~0.6 s` of read time ran concurrently), **`prefill_tower_s` stayed at `2.6204 s` median** (virtually identical to uninstrumented `S4_A`/`Comb17`'s `2.5809 s` under clean warm page cache in Exp 16!):
   - **NVMe Sequential-Stream Fragmentation:** Each AudioDecoder layer's `14` tensors (`156.02 MiB`) occupy sequential contiguous offsets inside `model-00014` (`382 → 546 MB`) and `model-00015`. Submitting `14` `os.preadv` calls across `4` parallel threads turned a clean `1`-stream sequential prefetch (`~940 MB/s` over `io_ticks`) into `4`-thread interleaved reads (`904.7–915.4 MB/s` on **every single `AsyncPrefill` run**, `-30 MB/s`!), forfeiting sequential readahead efficiency.
   - **CPU Thread Contention on `{0, 1, 2, 3}`:** While `torch_num_threads = 4` runs CPU matmuls inside `_run_tower_layer(i)` across cores `{0..3}`, `4` Python `ThreadPoolExecutor` workers run `torch.empty` allocations, memoryview setup, and `os.preadv` wakeups on the exact same `4` physical cores (`cpu_util` stayed `~26–29%`, time outside `fut.result()` rose from `~1.05 s` to `1.4055 s`, consuming `~0.35 s` extra wall time).
2. **Why the remaining `pf_bb` (`2,730 MiB` = `2.18 s` attn + `0.35 s` mlp_dense) couldn't simply be hidden behind `pf_bb` MoE either:** As Phase 1 proved, `pf_bb` MoE already saturates `self.executor` at `95.9%` (`3.935 / 4.0` workers, `8.59 GiB` read) on the **`PCIe Gen3 x2`** storage link — the link itself has zero spare NVMe bandwidth during `pf_bb` to overlap `2.73 GiB` of extra dense reads!
3. **Why E2E CI Straddles Zero:** E2E differences across `P1..P6` (`std = 0.7895 s`, `95% CI [-0.299, +0.829] s`) reflect normal run-to-run `AR` page-cache variance (where `AsyncPrefill` executes identical code to `Comb17`), NOT any real `Prefill` acceleration (`95% CI [-0.083, +0.107] s`).

---

## Final Decision & Next Step

- **Decision:** **Do NOT integrate `Exp23AsyncPrefillEngine` into Production.** Keep Production `Comb17` (`047b1be1964c36c59e64aac40e8fc3d2bfc17cce86558e3a123c6692a86b6157`) unchanged and preserve [exp23_1b1_candidate.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp23/phase1b1/exp23_1b1_candidate.py) as an audited negative/neutral finding.
- **Implication for Next Experiment:** Because `PCIe Gen3 x2` NVMe throughput (`~940 MB/s`) is the hard floor on sequential prefill reads and parallelizing `14` per-layer dense reads fragments single-shard sequential streaming, the next experiments should avoid increasing worker concurrency on contiguous shards and instead target **actual byte/syscall/host-cache pressure reductions** (e.g., VRAM `cache_cap` tuning within `256.8 MiB` guard headroom to eliminate AR NVMe reads, pinned staging for pageable H2D dense transfers, and C++/CUDA execution improvements).
