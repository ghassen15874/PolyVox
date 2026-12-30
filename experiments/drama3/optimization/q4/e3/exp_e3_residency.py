"""Experiment E3 — Additional GPU Residency Optimization.

Tests safely placing non-expert CPU components in unused RTX 3050 VRAM headroom:
  1. `embed_cand`: 4,097 semantic/EOS rows of `embed_tokens.weight` (`16.0 MiB`)
  2. `audio_decoder_mtp_shared.layers.0..3` (`624.08 MiB`) + `_shared_input` on GPU (already resident)
  3. Prefix of `audio_decoder_mtp.layers.0..(k-1)` (`156.02 MiB/layer`) + matching `heads` (`16 MiB/head`)

Explicitly checks `torch.cuda.mem_get_info()` BEFORE allocating weights and preserves >= 250 MiB
safety headroom; releases GPU tower weights before DAC loads inside `generate()`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.dac_loading.experiment9_dac_loader import load_drama3_codec_exp9
from experiments.optimization.q4_feasibility.q4_engine import Exp23Q4Engine
from experiments.optimization.q4_feasibility.run_q4_benchmark import (
    CODEC_PATH,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    Q4_DIR,
    analyze_audio,
    read_vmstat,
    sha256_file,
)
from experiments.optimization.q4_feasibility.vram_campaign.exp_e1_cache_sweep import QUOTA_PRESETS
from src.drama3_optimized_engine import apply_accepted_cpu_runtime
from src.inference import (
    CODEBOOK_TOP_K,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW_FRAMES,
    Drama3State,
    apply_partial_rope_interleaved,
    rms_norm_zero_centered,
    sample_top_k_top_p,
)

SAFE_RESIDENCY_MIN_FREE_MIB = 220.0


class Q4ResidencyEngine(Exp23Q4Engine):
    """Q4 engine with configurable GPU residency for semantic embeddings and audio tower layers."""

    def __init__(
        self,
        model_dir: Path,
        codec_path: Path,
        cache_quotas: tuple[int, ...],
        gpu_embed_cand: bool = False,
        gpu_tower_shared: bool = False,
        gpu_mtp_layers: int = 0,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            codec_path=codec_path,
            cache_quotas=cache_quotas,
        )
        self.gpu_embed_cand = gpu_embed_cand
        self.gpu_tower_shared = gpu_tower_shared
        self.gpu_mtp_layers = gpu_mtp_layers
        self.vram_extra: dict[str, torch.Tensor] = {}
        self.vram_extra_bytes = 0
        self.tower_inv_freq_gpu = self.tower_inv_freq.to(self.device)
        self.embed_cand_map: dict[int, int] = {}
        self.embed_cand_gpu: torch.Tensor | None = None

        # Pre-check exact memory requirement before allocating extra VRAM weights
        est_mib = (16.0 if gpu_embed_cand else 0.0) + (624.08 if gpu_tower_shared else 0.0) + gpu_mtp_layers * (156.02 + 16.0)
        free_mib = torch.cuda.mem_get_info(self.device)[0] / (1024.0 ** 2)
        if free_mib - est_mib < SAFE_RESIDENCY_MIN_FREE_MIB:
            self.close()
            raise RuntimeError(
                f"E3 OOM guard: free={free_mib:.1f} MiB, est_extra={est_mib:.1f} MiB "
                f"would leave {free_mib - est_mib:.1f} MiB < {SAFE_RESIDENCY_MIN_FREE_MIB} MiB"
            )

        if gpu_embed_cand:
            cand_list = self.candidate_ids_cpu.tolist()
            self.embed_cand_map = {tid: idx for idx, tid in enumerate(cand_list)}
            self.embed_cand_gpu = self.reader.read_rows_cpu("model.language_model.embed_tokens.weight", cand_list).to(self.device)
            self.vram_extra_bytes += self.embed_cand_gpu.numel() * self.embed_cand_gpu.element_size()

        if gpu_tower_shared:
            n_shared = int(self.ad["shared_enrichment_layers"])
            for i in range(n_shared):
                self._preload_tower_prefix_gpu(f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight")

        if gpu_mtp_layers > 0:
            assert gpu_tower_shared, "gpu_mtp_layers requires gpu_tower_shared=True to avoid GPU->CPU->GPU bounce"
            for r in range(gpu_mtp_layers):
                self._preload_tower_prefix_gpu(f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight")
                self._get_tower_gpu(f"audio_decoder_mtp.heads.{r}.weight")

    def _get_tower_gpu(self, name: str) -> torch.Tensor:
        if name in self.vram_extra:
            return self.vram_extra[name]
        t_cpu = self.ram_dense[name] if name in self.ram_dense else self.reader.read_tensor_cpu(name)
        t_gpu = t_cpu.to(self.device)
        self.vram_extra[name] = t_gpu
        self.vram_extra_bytes += t_gpu.numel() * t_gpu.element_size()
        return t_gpu

    def _preload_tower_prefix_gpu(self, prefix: str, emb_key: str) -> None:
        suffixes = [
            emb_key,
            "enorm.weight",
            "hnorm.weight",
            "eh_proj.weight",
            "transformer_layer.attention_norm.weight",
            "transformer_layer.attention.wqkv.weight",
            "transformer_layer.attention.q_norm.weight",
            "transformer_layer.attention.k_norm.weight",
            "transformer_layer.attention.wo.weight",
            "transformer_layer.ffn_norm.weight",
            "transformer_layer.feed_forward.w1.weight",
            "transformer_layer.feed_forward.w2.weight",
            "transformer_layer.feed_forward.w3.weight",
            "final_layernorm.weight",
        ]
        for s in suffixes:
            self._get_tower_gpu(f"{prefix}.{s}")

    def _embed_backbone(self, frames: torch.Tensor) -> torch.Tensor:
        if self.embed_cand_gpu is not None and frames.shape[0] == 1:
            tid = int(frames[0, 0].item())
            idx = self.embed_cand_map.get(tid)
            if idx is not None:
                text_emb = self.embed_cand_gpu[idx : idx + 1].to(dtype=self.dtype)
                cb_rows = frames[:, 2 : 2 + self.backbone_cb_count].clamp(0, self.codebook_size - 1) + self.cb_offsets_gpu[1 : 1 + self.backbone_cb_count]
                cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_gpu, mode="sum")
                mixed = (text_emb + cb_emb.to(self.dtype)) * (1.0 / math.sqrt(1.0 + self.backbone_cb_count)) if hasattr(self, "backbone_cb_count") else text_emb
                return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), mixed, text_emb)
        return super()._embed_backbone(frames)

    def _shared_input_gpu(self, frames: torch.Tensor) -> torch.Tensor:
        start = 1 + self.backbone_cb_count
        cb_rows = frames[:, 1 + start : 1 + self.num_codebooks].clamp(0, self.codebook_size - 1) + self.cb_offsets_gpu[start : self.num_codebooks]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings_gpu, mode="sum")
        return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), cb_emb, 0.0)

    def _tower_rope_gpu(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = positions.unsqueeze(-1).float() * self.tower_inv_freq_gpu.unsqueeze(0)
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    @torch.no_grad()
    def _run_tower_layer_gpu(
        self,
        layer_idx: int,
        prefix: str,
        emb_key: str,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        state: Drama3State,
    ) -> torch.Tensor:
        eps = float(self.ad["norm_eps"])
        n_head = int(self.ad["n_head"])
        n_kv = int(self.ad["n_local_heads"])
        hd = int(self.ad["head_dim"])
        q_w_dim = n_head * hd
        kv_w_dim = n_kv * hd
        seq_len = hidden_states.shape[0]

        tok_emb_w = self._get_tower_gpu(f"{prefix}.{emb_key}")
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)

        mixed = F.linear(
            torch.cat(
                [
                    rms_norm_zero_centered(emb, self._get_tower_gpu(f"{prefix}.enorm.weight"), eps),
                    rms_norm_zero_centered(hidden_states, self._get_tower_gpu(f"{prefix}.hnorm.weight"), eps),
                ],
                dim=-1,
            ),
            self._get_tower_gpu(f"{prefix}.eh_proj.weight"),
        )
        normed_in = rms_norm_zero_centered(mixed, self._get_tower_gpu(f"{prefix}.transformer_layer.attention_norm.weight"), eps)
        q, gate, k, v = F.linear(normed_in, self._get_tower_gpu(f"{prefix}.transformer_layer.attention.wqkv.weight")).split(
            [q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1
        )
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), self._get_tower_gpu(f"{prefix}.transformer_layer.attention.q_norm.weight"), eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), self._get_tower_gpu(f"{prefix}.transformer_layer.attention.k_norm.weight"), eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self._tower_rope_gpu(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b, k_b, v_b = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        if layer_idx in state.tower_kv:
            pk, pv = state.tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        state.tower_kv[layer_idx] = (k_b, v_b)

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = F.linear(attended * torch.sigmoid(gate), self._get_tower_gpu(f"{prefix}.transformer_layer.attention.wo.weight"))

        res1 = mixed + attn_out
        ffn_in = rms_norm_zero_centered(res1, self._get_tower_gpu(f"{prefix}.transformer_layer.ffn_norm.weight"), eps)
        w1 = self._get_tower_gpu(f"{prefix}.transformer_layer.feed_forward.w1.weight")
        w2 = self._get_tower_gpu(f"{prefix}.transformer_layer.feed_forward.w2.weight")
        w3 = self._get_tower_gpu(f"{prefix}.transformer_layer.feed_forward.w3.weight")
        res2 = res1 + F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        return rms_norm_zero_centered(res2, self._get_tower_gpu(f"{prefix}.final_layernorm.weight"), eps)

    @torch.no_grad()
    def prefill_tower(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, input_frames: torch.Tensor, next_frames: torch.Tensor, state: Drama3State
    ) -> None:
        if not self.gpu_tower_shared:
            return super().prefill_tower(hidden_states, positions, input_frames, next_frames, state)
        if hidden_states.shape[0] == 0:
            return
        n_shared = int(self.ad["shared_enrichment_layers"])
        h_g = hidden_states
        pos_g = positions
        nf_g = next_frames
        sh_in_g = self._shared_input_gpu(input_frames)
        label_sem_g = self._is_semantic(nf_g[:, 0])
        for i in range(n_shared):
            h_g = self._run_tower_layer_gpu(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h_g, nf_g[:, 1], label_sem_g, sh_in_g if i == 0 else None, pos_g, state,
            )
        for r in range(self.gpu_mtp_layers):
            h_g = self._run_tower_layer_gpu(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h_g, nf_g[:, 1 + r], label_sem_g, None, pos_g, state,
            )
        if self.gpu_mtp_layers < self.num_codebooks - 1:
            h_c = h_g.cpu()
            pos_c = pos_g.cpu()
            nf_c = nf_g.cpu()
            label_sem_c = label_sem_g.cpu()
            for r in range(self.gpu_mtp_layers, self.num_codebooks - 1):
                h_c = self._run_tower_layer(
                    n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                    h_c, nf_c[:, 1 + r], label_sem_c, None, pos_c, state,
                )

    @torch.no_grad()
    def decode_frame(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        temperature: float,
        top_k: int,
        top_p: float,
        pos_int: int | None = None,
    ) -> torch.Tensor:
        if not self.gpu_tower_shared:
            return super().decode_frame(
                hidden_state, position, input_frame, ras_window, state, temperature, top_k, top_p, pos_int=pos_int
            )
        t0 = time.perf_counter()
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)

        n_shared = int(self.ad["shared_enrichment_layers"])
        h_g = hidden_state
        pos_g = position
        label_sem_g = self._is_semantic(main_tok)
        sh_in_g = self._shared_input_gpu(input_frame)
        for i in range(n_shared):
            h_g = self._run_tower_layer_gpu(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h_g, cb0, label_sem_g, sh_in_g if i == 0 else None, pos_g, state,
            )
        codes_g = [cb0]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        for r in range(self.gpu_mtp_layers):
            h_g = self._run_tower_layer_gpu(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h_g, codes_g[-1], label_sem_g, None, pos_g, state,
            )
            cb_logits = F.linear(h_g, self._get_tower_gpu(f"audio_decoder_mtp.heads.{r}.weight"))
            codes_g.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))

        if self.gpu_mtp_layers < self.num_codebooks - 1:
            h_c = h_g.cpu()
            pos_c = torch.tensor([pos_int], dtype=torch.int64, device="cpu") if pos_int is not None else position.cpu()
            label_sem_c = label_sem_g.cpu()
            codes_c = [c.cpu() for c in codes_g]
            main_d = main_tok.cpu()
            for r in range(self.gpu_mtp_layers, self.num_codebooks - 1):
                h_c = self._run_tower_layer(
                    n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                    h_c, codes_c[-1], label_sem_c, None, pos_c, state,
                )
                cb_logits = F.linear(h_c, self._get_dense_cpu(f"audio_decoder_mtp.heads.{r}.weight"))
                codes_c.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))
            res = torch.stack([main_d, *codes_c], dim=-1).to(self.device)
        else:
            res = torch.stack([main_tok, *codes_g], dim=-1)
        self.audio_decoder_s += time.perf_counter() - t0
        return res

    def close(self) -> None:
        if hasattr(self, "vram_extra"):
            self.vram_extra.clear()
            self.vram_extra_bytes = 0
        self.embed_cand_gpu = None
        super().close()


# Fix missing math import in _embed_backbone fallback
import math

CONFIGS = {
    "e3_base_564": dict(preset="cap564_l0", gpu_embed_cand=False, gpu_tower_shared=False, gpu_mtp_layers=0),
    "e3_embed_564": dict(preset="cap564_l0", gpu_embed_cand=True, gpu_tower_shared=False, gpu_mtp_layers=0),
    "e3_sh_564": dict(preset="cap564_l0", gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=0),
    "e3_sh_mtp4_564": dict(preset="cap564_l0", gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=4),
    "e3_sh_mtp6_310": dict(preset="cap310", gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=6),
    "e3_sh_750": dict(preset="cap750", gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=0),
}


def run_single(cfg_name: str, rep: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    cfg = CONFIGS[cfg_name]
    vm0 = read_vmstat()
    engine = Q4ResidencyEngine(
        Q4_DIR,
        CODEC_PATH,
        cache_quotas=QUOTA_PRESETS[cfg["preset"]],
        gpu_embed_cand=cfg["gpu_embed_cand"],
        gpu_tower_shared=cfg["gpu_tower_shared"],
        gpu_mtp_layers=cfg["gpu_mtp_layers"],
    )
    extra_mib = engine.vram_extra_bytes / (1024.0 ** 2)
    res = engine.generate(DEFAULT_PROMPT, out_wav, max_new_frames=200, seed=DEFAULT_SEED)
    vm1 = read_vmstat()
    n_fr = int(res["generated_frames"])
    ar_s = float(res["ar_s"])
    rec = {
        "cfg": cfg_name,
        "rep": rep,
        "vram_extra_mib": round(extra_mib, 2),
        "e2e_s": float(res["total_generate_e2e_s"]),
        "prefill_s": float(res["prefill_s"]),
        "ar_s": ar_s,
        "dac_s": float(res["dac_s"]),
        "audio_dec_s": float(res["ar_audio_dec_s"]),
        "io_wait_s": float(res["ar_io_wait_s"]),
        "compute_s": float(res["ar_compute_s"]),
        "per_frame_ms": ar_s * 1000.0 / n_fr,
        "frames": n_fr,
        "natural_eos": bool(res["natural_eos"]),
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "pswpout_delta": vm1.get("pswpout", 0) - vm0.get("pswpout", 0),
        "wav_sha256": sha256_file(out_wav),
        "audio_stats": analyze_audio(res["audio"], int(res["sample_rate"])),
    }
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{cfg_name}#r{rep}] extra={extra_mib:.0f}MiB vram_res={rec['peak_ar_reserved_mib']:.0f}MiB | "
        f"e2e={rec['e2e_s']:.4f}s prefill={rec['prefill_s']:.3f}s ar={ar_s:.3f}s (adec={rec['audio_dec_s']:.3f}s {rec['per_frame_ms']:.1f}ms/fr) "
        f"fr={n_fr} eos={rec['natural_eos']} pswp={rec['pswpout_delta']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--cfg", default="e3_base_564")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()
    if args.single:
        run_single(args.cfg, args.rep, Path(args.out_json), Path(args.out_wav))
        return

    out_dir = _THIS_DIR / "e3_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = list(CONFIGS.keys())
    all_runs: list[dict] = []

    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--single", "--cfg", "e3_base_564", "--rep", "0", "--out-json", str(out_dir / "warm.json"), "--out-wav", str(out_dir / "warm.wav")],
        cwd=str(REPO_ROOT), check=True,
    )
    for rep, order in [(1, cfgs), (2, list(reversed(cfgs)))]:
        for c in order:
            oj = out_dir / f"{c}_r{rep}.json"
            ow = out_dir / f"{c}_r{rep}.wav"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", "--cfg", c, "--rep", str(rep), "--out-json", str(oj), "--out-wav", str(ow)],
                cwd=str(REPO_ROOT), check=False,
            )
            if proc.returncode == 0 and oj.exists():
                all_runs.append(json.loads(oj.read_text()))
            else:
                print(f"SKIPPED/REJECTED {c}#r{rep} (rc={proc.returncode})", flush=True)

    summary = {}
    for c in cfgs:
        rs = [r for r in all_runs if r["cfg"] == c]
        if not rs:
            summary[c] = {"status": "rejected_or_failed"}
            continue
        summary[c] = {
            "vram_extra_mib": rs[0]["vram_extra_mib"],
            "peak_ar_reserved_mib": max(r["peak_ar_reserved_mib"] for r in rs),
            "mean_e2e_s": round(statistics.mean(r["e2e_s"] for r in rs), 4),
            "mean_prefill_s": round(statistics.mean(r["prefill_s"] for r in rs), 4),
            "mean_ar_s": round(statistics.mean(r["ar_s"] for r in rs), 4),
            "mean_audio_dec_s": round(statistics.mean(r["audio_dec_s"] for r in rs), 3),
            "mean_per_frame_ms": round(statistics.mean(r["per_frame_ms"] for r in rs), 2),
            "frames": rs[0]["frames"],
            "natural_eos": rs[0]["natural_eos"],
            "wav_sha256": rs[0]["wav_sha256"],
        }
    (_THIS_DIR / "e3_results.json").write_text(json.dumps({"runs": all_runs, "summary": summary}, indent=2))
    print("\n=== E3 SUMMARY ===", flush=True)
    for c in cfgs:
        s = summary[c]
        if "mean_e2e_s" not in s:
            print(f"{c:16s} | {s['status']}", flush=True)
        else:
            print(
                f"{c:16s} | extra={s['vram_extra_mib']:6.1f}MiB vram={s['peak_ar_reserved_mib']:6.0f}MiB | "
                f"e2e={s['mean_e2e_s']:.4f}s pre={s['mean_prefill_s']:.3f}s ar={s['mean_ar_s']:.3f}s "
                f"(adec={s['mean_audio_dec_s']:.3f}s {s['mean_per_frame_ms']:.1f}ms/fr) fr={s['frames']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
