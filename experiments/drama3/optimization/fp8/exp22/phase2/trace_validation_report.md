# Experiment 22.2 — Phase 1: Full Trace Capture Validation Report

**Capture Script:** [capture_full_trace.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/capture_full_trace.py)  
**Captured Trace:** [full_ar_trace.jsonl](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/full_ar_trace.jsonl) (`7,549,599 B`, `22,282` JSONL events)  
**Summary & Validation:** [trace_capture_summary.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/trace_capture_summary.json), [raw_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/raw_metrics.json)

---

## 1. Trace Completeness & Request Coverage

| Event Stream Segment | Expected Production Count | Captured Trace Count | Verification |
| :--- | :---: | :---: | :--- |
| Total trace events | `22,282` | **`22,282`** | `100%` |
| Prefill `lookup` requests (`frame_idx=-1`) | `2,731` | **`2,731`** (`0` hits, `2,731` misses) | `100%` |
| Phase transition (`prefill -> ar`) | `1` (`step_counter=2,731`) | **`1`** | Exact |
| AR `lookup` requests (`frame_idx=0..28`, `lid=0..39`) | `9,280` | **`9,280`** (`1,742` hits, `7,538` misses) | **`100%` (`1,742` hit + `7,538` miss `eid`s captured)** |
| AR `maybe_admit` calls | `7,538` | **`7,538`** (`1,578` admitted / `1,578` evictions / `5,960` rejected) | `100%` |
| Prefill `maybe_admit` calls | `2,731` | **`2,731`** (`2,731` admitted / `2,571` evictions) | `100%` |
| Frame `decay` events (`frame_idx=20`) | `1` | **`1`** (`maybe_decay_frame(20)`) | `100%` |

Every single one of the `1,742` AR cache hit `eid`s missing from historical logs (`trace_pass1_initial.json`) is now directly recorded alongside all `7,538` AR miss `eid`s, `10,269` admission/eviction transitions, victim keys, victim frequencies, `last_used` timestamps, and slot IDs.

---

## 2. Zero-Perturbation & Parity Proof

1. **Production Code Unmodified:** Verified `S4_A` SHA256 `48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402` before and after capture.
2. **Exact Generation Parity:** `319/319` tokens (`29` frames, `"Hello world!"`, `seed=42`), natural EOS `248046` (`True`), exact WAV SHA256 `4b53910add190c31e01e314fa0e385ef15522f90c896a941c9c6f592ca11d092`.
3. **Bit-Exact Cache State Equivalence (`audit_promoted.json`):**
   - `pf_cache_exact == True` (`step_counter=2,731`, `lfu_map[160]`, `last_used[2,731]`, `freq[2,731]`).
   - `ar_cache_exact == True` (`step_counter=12,011`, `hits=1,742`, `misses=7,538`, `admissions=1,578`, `evictions=1,578`, `admission_rejections=5,960`, `lfu_map[160]`, `last_used[3,172]`, `freq[2,668]`).

---

## 3. Instrumentation Overhead
From per-hook nanosecond timing inside [raw_metrics.json](file:///home/kali/Desktop/Drama3-AirLLM/experiments/exp22/phase2/raw_metrics.json) (`trace_overhead`):
- **`lookup` wrapper (`12,011` calls):** `18.613 ms` total (`1.550 µs` mean per call).
- **`maybe_admit` wrapper (`10,269` calls):** `182.754 ms` total (`17.797 µs` mean per call; includes read-only victim inspection prior to `orig_admit`).
- **Total in-generation Python capture hook overhead:** **`201.367 ms` (`0.201 s`)** across the entire run (`init=1.3455 s`, `prefill=13.7351 s`, `ar=17.1452 s`, `e2e=33.0443 s`; `full_ar_trace.jsonl` serialized strictly after `generate()` finished).
