"""Experiment 23.1B-1 — Isolated Asynchronous Prefill Tower I/O Overlap Candidate.

Subclasses Production `PromotedDrama3Engine` (`Comb17`, `cache_cap=160`) without modifying
any production file (`src/drama3_optimized_engine.py`, `src/inference.py`, `src/dac_codec.py`),
nor changing worker count (`io_workers=4`), pinned pool (`24`), cache policy, affinity,
or dense/expert tensor semantics.

Changes ONLY Prefill `prefill_tower()` tensor read scheduling:
while CPU executes layer `i` of `prefill_tower()`, bounded `1`-layer lookahead submits
layer `i+1`'s `14` independent `read_tensor_cpu()` calls onto existing `self.executor`.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch

from src.drama3_optimized_engine import PromotedDrama3Engine
from src.inference import Drama3State


class Exp23AsyncPrefillEngine(PromotedDrama3Engine):
    """Isolated candidate overlapping `prefill_tower` layer `i+1` dense reads with layer `i` CPU compute."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prefill_tower_s: float = 0.0
        self.prefill_tower_async_submitted: int = 0
        self.prefill_tower_async_wait_s: float = 0.0

    def reset_promoted_stats(self, clear_prefill: bool = True) -> None:
        super().reset_promoted_stats(clear_prefill=clear_prefill)
        if clear_prefill:
            self.prefill_tower_s = 0.0
            self.prefill_tower_async_submitted = 0
            self.prefill_tower_async_wait_s = 0.0

    @staticmethod
    def _tower_layer_tensor_names(prefix: str, emb_key: str) -> tuple[str, ...]:
        """Exact canonical read order of the 14 tensors consumed by `_run_tower_layer`."""
        return (
            f"{prefix}.{emb_key}",
            f"{prefix}.enorm.weight",
            f"{prefix}.hnorm.weight",
            f"{prefix}.eh_proj.weight",
            f"{prefix}.transformer_layer.attention_norm.weight",
            f"{prefix}.transformer_layer.attention.wqkv.weight",
            f"{prefix}.transformer_layer.attention.q_norm.weight",
            f"{prefix}.transformer_layer.attention.k_norm.weight",
            f"{prefix}.transformer_layer.attention.wo.weight",
            f"{prefix}.transformer_layer.ffn_norm.weight",
            f"{prefix}.transformer_layer.feed_forward.w1.weight",
            f"{prefix}.transformer_layer.feed_forward.w2.weight",
            f"{prefix}.transformer_layer.feed_forward.w3.weight",
            f"{prefix}.final_layernorm.weight",
        )

    @torch.no_grad()
    def prefill_tower(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_frames: torch.Tensor,
        next_frames: torch.Tensor,
        state: Drama3State,
    ) -> None:
        t_pt0 = time.perf_counter()
        if hidden_states.shape[0] == 0:
            self.prefill_tower_s = time.perf_counter() - t_pt0
            return

        h = hidden_states.cpu()
        pos = positions.cpu()
        nf = next_frames.cpu()
        sh_in = self._shared_input(input_frames)
        label_is_sem = self._is_semantic(nf[:, 0])
        n_shared = int(self.ad["shared_enrichment_layers"])
        n_mtp = self.num_codebooks - 1

        schedule: list[tuple[int, str, str, torch.Tensor]] = []
        for i in range(n_shared):
            schedule.append((i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight", nf[:, 1]))
        for r in range(n_mtp):
            schedule.append((n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight", nf[:, 1 + r]))

        # Strictly bounded 1-layer lookahead: at most 14 futures (~156 MiB) pending for layer idx+1.
        pending_next: list[tuple[str, Future]] = []

        def _submit_layer_reads(pfx: str, emb_key: str) -> None:
            if self.executor is None or self.reader is None:
                return
            for tname in self._tower_layer_tensor_names(pfx, emb_key):
                if tname not in self.ram_dense:
                    fut = ThreadPoolExecutor.submit(self.executor, self.reader.read_tensor_cpu, tname)
                    pending_next.append((tname, fut))
                    self.prefill_tower_async_submitted += 1

        def _drain_layer_reads(submitted: list[tuple[str, Future]]) -> None:
            t_w0 = time.perf_counter()
            for tname, fut in submitted:
                t_cpu = fut.result()
                if tname not in self.ram_dense:
                    self.ram_dense[tname] = t_cpu
                    self.ram_dense_used_bytes += t_cpu.numel() * t_cpu.element_size()
            self.prefill_tower_async_wait_s += time.perf_counter() - t_w0

        try:
            for idx, (layer_idx, prefix, emb_key, code_ids) in enumerate(schedule):
                if idx == 0:
                    # Materialize layer 0 before queuing layer 1 so layer 0 doesn't contend with layer 1 I/O
                    for tname in self._tower_layer_tensor_names(prefix, emb_key):
                        self._get_dense_cpu(tname)
                elif pending_next:
                    cur_pending = pending_next
                    pending_next = []
                    _drain_layer_reads(cur_pending)

                if idx + 1 < len(schedule):
                    _, next_prefix, next_emb_key, _ = schedule[idx + 1]
                    _submit_layer_reads(next_prefix, next_emb_key)

                h = self._run_tower_layer(
                    layer_idx,
                    prefix,
                    emb_key,
                    h,
                    code_ids,
                    label_is_sem,
                    sh_in if layer_idx == 0 else None,
                    pos,
                    state,
                )
        finally:
            for _, fut in pending_next:
                if not fut.cancel():
                    try:
                        fut.result()
                    except BaseException:
                        pass
            pending_next.clear()
            self.prefill_tower_s = time.perf_counter() - t_pt0
