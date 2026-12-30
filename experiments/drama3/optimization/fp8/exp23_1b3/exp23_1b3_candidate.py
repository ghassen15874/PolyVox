"""Experiment 23.1B-3 — Isolated Reusable Pinned Dense H2D Staging Candidate.

Subclasses Production `PromotedDrama3Engine` (`Comb17`, `cache_cap=160`) without modifying
Production, S4_A backup, `src/inference.py`, `src/dac_codec.py`, Exp 23.1B-2 coalescing,
`io_workers=4`, `pinned_pool_size=24`, cache policy, CPU affinity, or DAC/AudioDecoder.

Replaces pageable `read_tensor_cpu()` + `t_cpu.to(device)` inside `_get_dense_gpu` for dense
tensors >= 64 KiB (380/611 tensors = 2,729.38 / 2,729.87 MiB = 99.98% of backbone dense bytes,
up to 32 MiB tensors streamed in 8 MiB chunks) with direct `os.preadv()` into a bounded
reusable 2 x 8 MiB (16.00 MiB total) pinned ping-pong staging buffer and non-blocking async
H2D DMA over a dedicated copy stream. Zero dynamic `pin_memory()`, zero extra CPU memcpy.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from src.drama3_optimized_engine import PromotedDrama3Engine

DENSE_STAGE_CHUNK_BYTES: int = 8 * 1024 * 1024  # 8 MiB chunk size
DENSE_STAGE_NUM_BUFS: int = 2                   # 2 x 8 MiB = 16.00 MiB bounded pinned RAM
DENSE_STAGE_MIN_BYTES: int = 64 * 1024          # >= 64 KiB (380/611 tensors = 99.98% of dense bytes)


class Exp23PinnedDenseStagingEngine(PromotedDrama3Engine):
    """Isolated candidate using a bounded 16 MiB reusable pinned ping-pong pool for dense H2D."""

    def __init__(self, model_dir: Path, **kwargs) -> None:
        self._dense_stage_chunk_bytes: int = DENSE_STAGE_CHUNK_BYTES
        self._dense_stage_num_bufs: int = DENSE_STAGE_NUM_BUFS
        self._dense_stage_min_bytes: int = DENSE_STAGE_MIN_BYTES
        self._dense_stage_released: bool = True
        self._dense_copy_stream: torch.cuda.Stream | None = None
        self._dense_stage_bufs: list[torch.Tensor] = []
        self._dense_stage_mvs: list[memoryview] = []
        self._dense_stage_events: list[torch.cuda.Event] = []
        self._dense_stage_cursor: int = 0

        self.staged_dense_calls: int = 0
        self.staged_dense_bytes: int = 0
        self.staged_dense_chunks: int = 0
        self.total_dense_stage_pinned_bytes: int = 0

        super().__init__(model_dir=model_dir, **kwargs)

        self._dense_copy_stream = torch.cuda.Stream(device=self.device)
        self._dense_stage_bufs = [
            torch.empty(self._dense_stage_chunk_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(self._dense_stage_num_bufs)
        ]
        self._dense_stage_mvs = [memoryview(b.numpy()) for b in self._dense_stage_bufs]
        self._dense_stage_events = [torch.cuda.Event(enable_timing=False) for _ in range(self._dense_stage_num_bufs)]
        self._dense_stage_cursor = 0
        self._dense_stage_released = False
        self.total_dense_stage_pinned_bytes = self._dense_stage_num_bufs * self._dense_stage_chunk_bytes
        self.total_pinned_bytes += self.total_dense_stage_pinned_bytes

    def _get_dense_gpu(self, name: str) -> torch.Tensor:
        if name in self.vram_dense:
            return self.vram_dense[name]
        if self._dense_stage_released:
            raise RuntimeError("Exp23PinnedDenseStagingEngine._get_dense_gpu() called after release!")
        if name in self.ram_dense:
            return super()._get_dense_gpu(name)

        fd, off, nb, dt, shape = self.reader.tensor_locs[name]
        if nb < self._dense_stage_min_bytes or (self.vram_dense_used_bytes + nb > self.vram_dense_limit):
            return super()._get_dense_gpu(name)

        assert self._dense_copy_stream is not None
        default_stream = torch.cuda.current_stream(self.device)
        out_gpu = torch.empty(nb, dtype=torch.uint8, device=self.device)
        out_gpu.record_stream(self._dense_copy_stream)

        try:
            # Ensure prior default_stream lifetime of recycled allocator block finishes before copy_stream writes
            self._dense_copy_stream.wait_stream(default_stream)
            pos = 0
            last_bi = 0
            while pos < nb:
                chunk = min(self._dense_stage_chunk_bytes, nb - pos)
                bi = self._dense_stage_cursor % self._dense_stage_num_bufs
                self._dense_stage_cursor += 1
                self._dense_stage_events[bi].synchronize()
                got = os.preadv(fd, [self._dense_stage_mvs[bi][:chunk]], off + pos)
                if got != chunk:
                    raise IOError(f"Short staged preadv for {name}@{pos}: {got} != {chunk}")
                with torch.cuda.stream(self._dense_copy_stream):
                    out_gpu[pos : pos + chunk].copy_(self._dense_stage_bufs[bi][:chunk], non_blocking=True)
                    self._dense_stage_events[bi].record(self._dense_copy_stream)
                last_bi = bi
                pos += chunk
                self.staged_dense_chunks += 1

            default_stream.wait_event(self._dense_stage_events[last_bi])
        except BaseException:
            if self._dense_copy_stream is not None and torch.cuda.is_available():
                self._dense_copy_stream.synchronize()
            del out_gpu
            raise

        t_gpu = out_gpu.view(dt).reshape(shape)
        self.vram_dense[name] = t_gpu
        self.vram_dense_used_bytes += nb
        self.bytes_h2d += nb
        self.h2d_calls += 1
        self.staged_dense_calls += 1
        self.staged_dense_bytes += nb
        return t_gpu

    def close(self) -> None:
        if not self._dense_stage_released:
            if self._dense_copy_stream is not None and torch.cuda.is_available():
                self._dense_copy_stream.synchronize()
            self._dense_stage_events.clear()
            self._dense_stage_mvs.clear()
            self._dense_stage_bufs.clear()
            self._dense_copy_stream = None
            self._dense_stage_released = True
        super().close()
