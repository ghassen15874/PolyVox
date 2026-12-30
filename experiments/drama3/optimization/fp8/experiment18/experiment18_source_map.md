# Experiment 18 — FP8 Dequantization & H2D Source Map

**Audited Engine (Untouched):** `PromotedDrama3Engine` ([src/drama3_optimized_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py), `SHA256: 48cd0b1356d599908c98c8fe4c01187d6127aa13866f87214e8d05406ff5d402`)  
**Inherited Classes & Helpers:**
- [src/inference.py](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py) (`dequantize_fp8_blockwise`)
- [experiments/optimization/async_io/direct_pread_async_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py) (`ExpertPinnedSlot`, `ExpertGpuSlot`, `DirectSafetensorsReader`, `DirectAsyncDrama3Engine`)
- [experiments/optimization/data_movement/vram_expert_cache_engine.py](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py) (`ContiguousVramExpertView`, `OnlineVramExpertCache`, `VramCachedAsyncDrama3Engine`)

---

## 1. Relevant Files, Functions, and Exact Line Ranges

| Component | Exact Location | Purpose |
| :--- | :--- | :--- |
| **FP8 Blockwise Dequant** | [inference.py#L61-L69](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L61-L69) | `dequantize_fp8_blockwise(w_fp8, scale_inv, block_size=128, out_dtype=torch.bfloat16)` |
| **Packed Byte Constants** | [direct_pread_async_engine.py#L65-L67](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L65-L67) | `EXPERT_W_BYTES = 1,048,576`, `EXPERT_S_BYTES = 256`, `EXPERT_TOTAL_BYTES = 3,146,496` |
| **Pinned CPU Staging Slot** | [direct_pread_async_engine.py#L78-L91](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L78-L91) | `ExpertPinnedSlot`: contiguous `uint8` `pin_memory=True` `[3,146,496]` + `6` `memoryview` slices |
| **GPU Miss Staging Slot** | [direct_pread_async_engine.py#L94-L106](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L94-L106) | `ExpertGpuSlot`: contiguous `uint8` CUDA buffer + typed `.gw/.uw/.dw` (`float8_e4m3fn`) and `.gs/.us/.ds` (`float32`) views |
| **Direct NVMe Reader** | [direct_pread_async_engine.py#L139-L185](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L139-L185) | `DirectSafetensorsReader.read_expert_into_slot()`: `6` `os.preadv()` calls directly into pinned `memoryview`s |
| **Copy Stream & Pool Init** | [direct_pread_async_engine.py#L257-L266](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/async_io/direct_pread_async_engine.py#L257-L266), [drama3_optimized_engine.py#L98-L112](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L98-L112) | Allocates `24` `ExpertPinnedSlot` (`72.02 MiB`), `8` `ExpertGpuSlot` (`24.01 MiB`), `copy_stream`, `slot_copy_done[8]`, `slot_compute_done[8]`, `_pin_state[24]` |
| **VRAM Resident Cache** | [vram_expert_cache_engine.py#L71-L204](file:///home/kali/Desktop/Drama3-AirLLM/experiments/optimization/data_movement/vram_expert_cache_engine.py#L71-L204) | `OnlineVramExpertCache` (`cap=160` -> `480.12 MiB` pool, `ContiguousVramExpertView`, `lookup`, `maybe_admit` non-blocking D2D `copy_`) |
| **Pinned Acquire & DMA Track** | [drama3_optimized_engine.py#L143-L179](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L143-L179) | `_try_acquire_ready_pinned_nonblocking`, `_acquire_pinned_slot_syncfree`, `_mark_pinned_slot_pending_copy` |
| **AR Decode MoE Path** | [drama3_optimized_engine.py#L316-L411](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L316-L411) | `top_idx[0].tolist()`, LFU lookup, `io_workers=4` submit, cached dequant/SwiGLU (`L345-350`), `FIRST_COMPLETED` H2D -> `wait_event` -> dequant/SwiGLU (`L373-397`), `maybe_admit` (`L403-407`) |
| **Prefill S4_A MoE Path** | [drama3_optimized_engine.py#L412-L578](file:///home/kali/Desktop/Drama3-AirLLM/src/drama3_optimized_engine.py#L412-L578) | `24`-slot sliding lookahead chunks (`<=8`), cached dequant (`L513-522`), miss `FIRST_COMPLETED` H2D -> `wait_event` (`L557`) -> **`torch.where()` sync (`L558`)** -> dequant/SwiGLU (`L559-565`), `index_add_` + `maybe_admit` (`L570-576`) |
| **Reference Non-Optimized Path** | [inference.py#L568-L587](file:///home/kali/Desktop/Drama3-AirLLM/src/inference.py#L568-L587) | Untouched `Drama3Engine` baseline streaming path |

---

## 2. Call Sequence: Safetensors NVMe -> Pinned RAM -> GPU VRAM -> Dequantized BF16 Matmul

1. **NVMe -> Pinned Host RAM (`io_workers=4` ThreadPool):**
   - `self.executor.submit(self.reader.read_expert_into_slot, ep, slot)` (`L338` AR / `L458` Prefill).
   - Worker runs `6` `os.preadv(fd, [mv], off)` syscalls writing `gate_proj.weight` (`1 MiB`), `up_proj.weight` (`1 MiB`), `down_proj.weight` (`1 MiB`), and `*_scale_inv` (`3 × 256 B`) contiguously into `ExpertPinnedSlot.buf` (`3,146,496 B` pinned `uint8`). No dequantization occurs on CPU.
2. **Pinned Host RAM -> GPU Staging Slot (`copy_stream`):**
   - Upon `wait(pending, return_when=FIRST_COMPLETED)` wakeup (`L361` AR / `L532` Prefill):
   - `self.copy_stream.wait_event(self.slot_compute_done[idx])` (`L375` / `L542`) guards `gpu_slots[idx]` against premature overwrite.
   - `gslot.buf.copy_(pin_slot.buf, non_blocking=True)` (`L379, L383` / `L546, L550`) launches a single contiguous `3,146,496 B` async H2D DMA on `copy_stream`.
   - `self.slot_copy_done[idx].record(self.copy_stream)` (`L384` / `L551`) marks DMA completion on `copy_stream`.
   - `self._mark_pinned_slot_pending_copy(pin_slot)` (`L385` / `L552`) records `pin_state[id][0]` on `copy_stream`.
3. **Stream Handoff & Dequantization (`default_stream`):**
   - `default_stream.wait_event(self.slot_copy_done[idx])` (`L391` AR / `L557` Prefill) makes `default_stream` wait (non-blocking for CPU) until `gslot.buf` DMA completes.
   - *(Prefill only, `L558`)* `k_pos_t, tok_idx = torch.where(expert_mask[eid])` executes on `default_stream` and forces an **implicit D2H synchronization back to CPU**, serializing CPU + `copy_stream` + `default_stream` across experts within `woken_p`.
   - `dequantize_fp8_blockwise(gslot.gw, gslot.gs)` (and `.uw/.us`, `.dw/.ds`; or `view.*` for cache hits) runs `3` kernels per matrix (`9` kernels/expert) producing `wg [512, 2048]`, `wu [512, 2048]`, `wd [2048, 512]` in `torch.bfloat16` (`2.0 MiB` intermediate + `2.0 MiB` output per matrix = `12.0 MiB` allocator churn/expert).
4. **SwiGLU Compute, Residual Staging, & LFU Cache Admission (`default_stream`):**
   - `F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)` launches `2` CUTLASS BF16 GEMMs (`gate/up`) + `silu` + `mul` + `1` CUTLASS GEMM (`down`) + `exp_slots_buf[k_pos].copy_()` (AR) or `chunk_outs` (Prefill). `wg, wu, wd` immediately go out of scope and return to PyTorch CUDA caching allocator.
   - After `while pending`: `self.vram_cache.maybe_admit((lid, eid), self.gpu_slots[idx].buf)` copies the raw **`3,146,496 B` FP8+F32** `gslot.buf` D2D on `default_stream` if admitted (`1,578 / 7,538` AR misses admitted; `~20.9%`), records `self.slot_compute_done[idx].record(default_stream)`, and appends `pin_s` back to `self.free_pinned`.

---

## 3. Synchronization & Dependency Graph

```mermaid
flowchart LR
    NVMe["NVMe os.preadv<br/>(io_workers=4 -> 24x 3.0MiB pinned)"] -->|"FIRST_COMPLETED wake"| CopyWait["copy_stream.wait_event<br/>(slot_compute_done[idx])"]
    CopyWait -->|"3.00 MiB async H2D DMA"| H2D["copy_stream: gslot.buf.copy_(pin_slot.buf)"]
    H2D -->|"slot_copy_done[idx].record"| PinMark["_pin_state[pin].record(copy_stream)"]
    H2D -->|"default_stream.wait_event(slot_copy_done[idx])"| PrefillSync{"Prefill ONLY L558:<br/>torch.where() CPU sync"}
    PrefillSync -->|"Blocks CPU until H2D+compute!"| Dequant["default_stream: 3x dequantize_fp8_blockwise<br/>(9 kernels, 12.0 MiB BF16 churn)"]
    Cache["VRAM LFU Cache Hit<br/>(160x 3.0MiB, 18.77% AR)"] -->|"No H2D"| Dequant
    Dequant -->|"wg, wu, wd [BF16]"| SwiGLU["default_stream: 3x CUTLASS F.linear + SiLU"]
    SwiGLU -->|"after all misses"| Admit["maybe_admit D2D +<br/>slot_compute_done[idx].record"]
    Admit -->|"Releases slot_compute_done[idx]"| CopyWait
```
