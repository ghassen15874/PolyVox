# Experiment 6 — Sync-Free Layer Pipelining Report

## 1. Architecture and Implementation Changes

Experiment 6 was implemented cleanly in isolation inside `experiments/optimization/data_movement/experiment6/` ([exp6_sync_free_engines.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_sync_free_engines.py), [run_exp6_benchmark.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/run_exp6_benchmark.py)) atop the unmodified Experiment 4B winning configuration (`VramCachedAsyncDrama3Engine`, `adaptive_lfu cap=160`, all 40 dense backbone layers in VRAM, CPU AudioDecoder, `os.preadv` with `io_workers=2`, `prefetch_k=0`, `fadvise=none`).

Original baseline `SHA256SUMS` and `vram_expert_cache_engine.py` (`44e1e894ac5975338c685115f278633012445b2d5a4fa8d7d83555e2d7a059c4`) verified unchanged before and after all runs.

### Candidates Tested (`A` / `B` / `C`) and Analysis of `D`

- **Candidate A (`CandidateAEngine`):** Exact unmodified Experiment 4B reference engine (`super()._run_backbone_layer`) with lockless per-worker thread-local timing capture.
- **Candidate B (`CandidateBEngine`):** Per-pinned-slot CUDA event synchronization **only**:
  - Preserves the exact `24`-slot pinned pool (`pinned_pool_size=24`, zero added host memory) and `2` GPU ping-pong buffers (`gpu_slots[0..1]`).
  - Associates `[torch.cuda.Event(enable_timing=False), pending_bool]` with each pinned slot (`_pin_state[id(slot)]`).
  - Records the slot's event on `copy_stream` immediately after `gpu_slots[s].buf.copy_(pin.buf, non_blocking=True)`.
  - Removes the blocking end-of-layer / end-of-chunk `self.slot_copy_done[(m - 1) % 2].synchronize()`, returning pinned slots directly to the back of the FIFO `free_pinned` deque.
  - Waits on `_acquire_pinned_slot_syncfree()` (`popleft()`) **only** if `pending` is `True` and `not ev.query()`, synchronizing *only* that reused slot before passing it to an `os.preadv` worker.
- **Candidate C (`CandidateCEngine`):** Candidate B **plus** CPU-side `pos_int` tracking:
  - Passes Python `pos_int` into `forward_backbone_profiled(..., pos_int=pos)` so the `30` `linear_attention` layers evaluate `pos_gt0 = self._cur_decode_pos > 0` in Python without calling `int(positions[0].item()) > 0` (`30×` GPU→CPU syncs eliminated per frame).
  - Preserves exact GPU `positions` tensor inside `_backbone_rope(positions)` so RoPE / attention / DeltaNet math stays 100% bit-identical. Also constructs CPU `pos` directly in `decode_frame_profiled` without `position.cpu()`.
- **Candidate D (`top_idx[0].tolist()` removal — Stopped / Documented):**
  - Exact MoE routing **cannot** eliminate the GPU→CPU transfer of the 8 selected `eid`s (`top_idx[0].tolist()`), because `OnlineVramExpertCache.lookup()` (`dict`/`Counter` in Python) and `DirectSafetensorsReader.read_expert_into_slot()` (`os.preadv(fd, [mv], off)` syscalls on host Linux file offsets) execute on CPU and strictly require knowing which `8` experts (`0..255`) were selected before issuing disk/cache lookups. Replacing routing with an approximation or moving dense routers to CPU would violate Requirements 3 & 4 (and Step 4D already showed CPU dense displacement hurts wall latency). Branch D was therefore cleanly stopped and original `top_idx[0].tolist()` preserved.

---

## 2. Correctness and Parity Results

Every benchmark run across all suites (`long90`, `hello`, and `audit`) achieved **exact 100% codebook parity** and zero errors:

| Suite & Run | Frames | Codebook Parity | Audio WAV Validation | Pinned Slot Safety (`ready / acquires`) | Peak AR VRAM Reserved |
| --- | ---: | --- | --- | --- | ---: |
| `A1_long90`, `A2_long90` | `90` | **`990 / 990`** (`90/90` col0) | N/A (`--skip-vocoder`) | N/A (`slot_copy_done.sync`) | `3,514–3,516 MiB` |
| `B1_long90` | `90` | **`990 / 990`** (`90/90` col0) | N/A | **`23,292 / 23,292`** (`0` sync waits, `0.00 ms`) | `3,516 MiB` |
| `C1_long90` | `90` | **`990 / 990`** (`90/90` col0) | N/A | **`23,292 / 23,292`** (`0` sync waits, `0.00 ms`) | `3,514 MiB` |
| `A1_hello`, `A2_hello` | `29` (EOS `248046`) | **`319 / 319`** (`29/29` col0) | `1.347 s`, SHA256-exact vs `step4b_160_hello.wav`, `0` NaN/Inf | N/A | `3,512 MiB` |
| `B1_hello`, `B2_hello` | `29` (EOS `248046`) | **`319 / 319`** (`29/29` col0) | `1.347 s`, **SHA256-exact** vs `step4b_160_hello.wav`, `0` NaN/Inf | **`7,538 / 7,538`** (`0` sync waits, `0.00 ms`) | `3,512 MiB` |
| `C1_hello`, `C2_hello` | `29` (EOS `248046`) | **`319 / 319`** (`29/29` col0) | `1.347 s`, **SHA256-exact** vs `step4b_160_hello.wav`, `0` NaN/Inf | **`7,538 / 7,538`** (`0` sync waits, `0.00 ms`) | `3,512 MiB` |
| Prefill (`B` & `C`) | — | Exact | N/A | **`4,545 / 4,545`** (`long90`) & **`2,731 / 2,731`** (`hello`), `0` waits | `3,512–3,516 MiB` |

All six `"Hello world!"` `.wav` files matched [step4b_160_hello.wav](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/step4b_160_hello.wav) with identical SHA256 digest `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.

---

## 3. Fixed 90-Frame Trace Results (`A1 -> B1 -> C1 -> A2`)

Source: [exp6_long90_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_long90_results.json).

| Metric | `A1_long90` | `B1_long90` | `C1_long90` | `A2_long90` (Repeat Control) | `C1` vs `A1` / `A2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean Frame Latency (`ms/f`) | `818.15` | `804.17` | **`759.39`** | `801.41` | **`-58.8 ms` (`-7.2%`) / `-42.0 ms` (`-5.2%`)** |
| Steady-State Latency (`ms/f`) | `816.41` | `803.03` | **`758.63`** | `801.68` | **`-57.8 ms` (`-7.1%`) / `-43.1 ms` (`-5.4%`)** |
| p50 / p95 Frame Latency (`ms`) | `831.4` / `934.2` | `790.4` / `957.1` | **`764.3`** / **`872.3`** | `804.2` / `942.6` | **`-39.9 ms` p50 vs `A2`** |
| Total Time (`s`, prefill + decode) | `98.58` | `96.55` | **`92.41`** | `95.95` | **`-6.17 s` / `-3.54 s`** |
| Decode Wall (`s`) | `73.76` | `72.49` | **`68.44`** | `72.23` | **`-5.32 s` / `-3.79 s`** |
| NVMe Read (`MiB/f`) | `374.2` | `364.4` | `351.4` | `361.4` | `-22.8` / `-10.0 MiB/f` |
| NVMe Busy (`ms/f`) | `497.1` | `486.4` | `460.8` | `473.0` | `-36.3` / `-12.2 ms/f` |
| H2D / Cache Hit Rate | `776.6 MiB/f` / `19.13%` | `776.6 MiB/f` / `19.13%` | `776.6 MiB/f` / `19.13%` | `776.6 MiB/f` / `19.13%` | Identical |
| `expert_io_wait_ms` (`ms/f`) | `422.8` | `407.2` | **`388.8`** | `403.2` | `-34.0` / `-14.4 ms/f` |
| Worker Queue Wait mean / p95 (`ms`) | `4.37` / `16.00` | `4.26` / `15.84` | **`4.09`** / **`15.41`** | `4.18` / `15.47` | Slight improvement |
| `positions[0].item()` Sync (`ms/f`) | ~`7.6` *(Exp5 ref)* | **`59.99`** | **`0.00`** | ~`7.6` | Eliminated |
| `top_idx[0].tolist()` Sync (`ms/f`) | ~`1.7` *(Exp5 ref)* | **`13.34`** | **`54.89`** | ~`1.7` | Absorbed tail sync |
| Pinned Slot Wait (`ms/f`) | N/A | **`0.00`** | **`0.00`** | N/A | `23,292/23,292` immediate |
| CPU Busy / I/O-wait (`%`) | `23.3%` / `11.1%` | `24.6%` / `10.7%` | `23.8%` / `10.8%` | `23.3%` / `10.7%` | No extra CPU contention |

---

## 4. End-to-End `"Hello world!"` + Modded-DAC & Audit Suite

### 4.1 Counterbalanced E2E Suite (`A1 -> B1 -> C1 -> C2 -> B2 -> A2`)

Source: [exp6_hello_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_hello_results.json).

| Run | Prefill (`s`) | Decode Mean (`ms/f`) | Steady (`ms/f`) | AudioDecoder (`ms/f`) | DAC (`s`) | Total (`s`) | NVMe (`MiB/f`) | `Cached` End (`MiB`) | `pos_sync` / `top_sync` (`ms/f`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1_hello` | `17.06` | `728.74` | `725.68` | `99.0` | `4.61` | `43.24` | `290.1` | `9,484` | — |
| `B1_hello` | `15.49` | `783.39` | `779.68` | `103.9` | `3.99` | `42.71` | **`354.8`** | **`8,548`** | `60.19` / `14.55` |
| `C1_hello` | `15.55` | `765.84` | `759.53` | `103.0` | `4.38` | `42.61` | **`351.1`** | **`8,609`** | `0.00` / `53.99` |
| `C2_hello` | `15.58` | `767.62` | `764.36` | `104.6` | `3.68` | `41.98` | **`352.7`** | **`8,707`** | `0.00` / `53.31` |
| `B2_hello` | `15.65` | `732.74` | `725.03` | `108.8` | `3.95` | `41.31` | `283.2` | `8,800` | `72.18` / `18.06` |
| `A2_hello` | `15.81` | `716.93` | `714.56` | `99.4` | `3.98` | `41.10` | `274.7` | `8,860` | — |

- **Critical Page-Cache Regime Observation:** Because `A1_hello` ran DAC in the same process, glibc retained ~`700–970 MiB` host pages (`RSS = 4,033 -> 4,986–5,010 MiB`), dropping OS `Cached` during `B1, C1, C2` (`8,548–8,707 MiB`, pushing Decode NVMe to **`351.1–354.8 MiB/f`** with `pswpout = 12,277–14,748` during `C1/C2`) before re-warming back to `274.7–283.2 MiB/f` in `B2, A2`!
  - Within the matched high-NVMe regime (`351–355 MiB/f`): **`C1/C2` (`765.8 / 767.6 ms`) outperformed `B1` (`783.4 ms`) by `-16.7 ms/f` (`-2.1%`)**.
  - Within the warm low-NVMe regime (`275–290 MiB/f`): `B2` (`732.7 ms`, `283.2 MiB/f`) was slightly slower than `A1/A2` (`728.7 / 716.9 ms`).

### 4.2 Controlled Warm-Cache CUDA Event & `nvidia-smi` Audit (`--suite audit`)

Source: [exp6_audit_results.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/experiment6/exp6_audit_results.json). Once OS page cache stabilized across `"Hello world!"` (`nvme = 249.8–256.6 MiB/f` across all three runs):

| Run | Decode Mean (`ms/f`) | Steady (`ms/f`) | NVMe (`MiB/f`) | `expert_io_wait` (`ms/f`) | `nvidia-smi` GPU Util | `copy_dma` mean (`ms`) | `pos_sync` / `top_sync` (`ms/f`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_audit` | `704.68` | `700.56` | `253.1` | `291.2` | `51.9%` | — | — |
| `B_audit` | `708.88` (`+4.2 ms`) | `708.71` | `249.8` | `289.7` | `51.4%` | `1.192` | `80.96` / `20.81` |
| **`C_audit`** | **`684.77`** (**`-19.9 ms`, `-2.8%` vs A**) | **`680.07`** (**`-20.5 ms`**) | `256.6` | **`286.9`** | **`53.3%`** | `1.198` | **`0.00`** / `78.13` |

Even while reading slightly *more* from NVMe (`256.6` vs `253.1 MiB/f`), **`C_audit` cut Decode mean latency by `-19.9 ms/f` (`-2.8%`) vs `A_audit` and `-24.1 ms/f` (`-3.4%`) vs `B_audit`**, while lifting mean GPU utilization from `51.9%` → `53.3%`.

---

## 5. CUDA Event & Pinned-Slot Lifecycle Analysis: Was Wait Removed or Moved?

Our per-slot event and sync telemetry proves **exact conservation/redistribution of synchronization wait across stages**:

1. **Candidate B (Per-Slot Events Alone): Wait was MOVED, NOT Removed.**
   - Removing `slot_copy_done[(m-1)%2].synchronize()` (`76.02 ms/f` in Exp 5) succeeded in making pinned-slot reuse completely zero-wait (`23,292/23,292` and `7,538/7,538` slots already complete on reuse, `pinned_slot_wait_ms = 0.00 ms`).
   - However, **as soon as CPU entered Layer `L+1`'s `linear_attention`, `int(positions[0].item()) > 0` drained `default_stream`!** Thus `positions_sync_ms` absorbed the exact displaced tail wait (jumping from `7.64 ms/f` → **`59.99–80.96 ms/f`**), yielding `~0 ms` net frame improvement (`B_audit = 708.88 ms` vs `A_audit = 704.68 ms`; `B1_long90 = 804.17 ms` vs `A2_long90 = 801.41 ms`).
2. **Candidate C (`B` + CPU `pos_int`): Partially Overlapped, Partially Moved to `top_idx[0].tolist()`.**
   - Eliminating `positions[0].item()` (`0.00 ms/f`) pushed the first host sync of Layer `L+1` past `in_proj` + `conv1d`/`DeltaNet` + `out_proj` + `post_norm` + `router` + `shared_expert` up to **`top_idx[0].tolist()`**, which rose from `13.3–20.8 ms/f` → **`53.3–78.1 ms/f`**.
   - Consequently, **Layer `L+1`'s GPU attention, router, and shared expert now overlap behind Layer `L`'s final expert H2D+compute tail**, yielding a net measured speedup of **`-19.9 ms/frame` (`-2.8%` on `"Hello world!"` matched audit)** to **`-42.0 / -58.8 ms/frame` (`-5.2%` / `-7.2%` on `90`-frame trace)** with zero extra CPU or I/O worker contention (`worker_queue_wait` decreased slightly `4.37 -> 4.09 ms`; `cpu_busy` remained `23.3%–26.5%`).

---

## 6. Regressions and Limitations

1. **No Correctness or Memory Regressions:** `990/990` and `319/319` parity held across every run; `pinned_slot_size=24` (`72 MiB`) held `100%` of reused slots cleanly without waiting (`0` CUDA race conditions, `0` NaN/Inf, peak AR VRAM reserved `3,512–3,516 MiB`).
2. **Single-Process Page-Cache Sensitivity in `hello`:** Running 6 DAC runs sequentially inside one process retained ~`0.7–0.9 GiB` in glibc/Python host memory after `A1_hello` (`Cached` dropped from `9,484` → `8,548 MiB`), temporarily shifting `B1, C1, C2` into a `~352 MiB/f` NVMe regime before re-warming. The separate warm `--suite audit` (`250–257 MiB/f` matched NVMe) confirmed `C`'s genuine `-20 ms/f` advantage over both `A` and `B`.
3. **Remaining Hard Synchronization Floor:** `top_idx[0].tolist()` (`53–78 ms/f` in `C`) cannot be removed under exact host-side caching + `os.preadv`, meaning per-layer cross-layer overlap hits a natural limit at the MoE router barrier.

---

## 7. Final Decision

| Candidate | Decision | Rationale |
| --- | --- | --- |
| **Candidate B** (Per-slot CUDA events only) | **Reject standalone / Subsumed by C** | Pinned-slot lifecycle works cleanly (`0.00 ms` wait, `100%` ready), but `positions[0].item()` immediately absorbs the removed sync (`60–81 ms/f`), giving `~0 ms` net wall-time gain (`B_audit = +4.2 ms` vs `A_audit`; `B1_long90` tied `A2_long90`). |
| **Candidate C** (Per-slot events + CPU `pos_int`) | **Accept** | Preserves **`990/990` and `319/319` exact parity** + bit-exact WAVs, zero extra VRAM/RAM, zero pinned-slot waits, higher GPU utilization (`53.3%`), and delivers a real **`-42.0 to -58.8 ms/f` (`-5.2%` to `-7.2%`)** speedup on the 90-frame trace (`759.39 ms/f`) and **`-19.9 ms/f` (`-2.8%`)** under matched warm-cache E2E audit (`684.77 ms/f`). |
| **Candidate D** (`top_idx[0].tolist()` removal) | **Reject / Stopped** | Cannot preserve exact MoE routing because host-side `vram_cache` lookup and `os.preadv` syscalls strictly require the `8` selected expert IDs on CPU. |

**Experiment 6 Complete.** Original `src/inference.py` and `vram_expert_cache_engine.py` remain untouched. Stopped cleanly without starting Experiment 7.
