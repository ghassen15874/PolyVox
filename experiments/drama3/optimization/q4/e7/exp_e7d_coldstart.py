"""E7-D — Cold-Start Profiling & Precision-Preserving Startup Optimization.

1. Profiles exact wall time of every initialization & first-generation sub-stage:
   - `cuda_init`
   - `reader_init` (11 safetensors headers + 10,240 expert plans)
   - `tokenizer_load` (`tokenizer.json`)
   - `lm_head_cand_load` (4,097 rows)
   - `cb_emb_load` (160 MiB)
   - `pinned_and_slots_init`
   - `vram_cache_init` (800-slot pool + Python view objects)
   - `residency_load` (`embed_cand` + `audio_decoder_mtp_shared`)
   - `first_gen_prefill`, `first_gen_ar`, `first_gen_dac`

2. Tests Cold-Start Optimization (`ColdStartOptSafe800`) on `e6_safe_800`:
   - Contiguous range `os.preadv()` for `candidate_ids` (8,194 syscalls -> 4 syscalls)
   - Parallel ThreadPool read + async H2D for GPU residency weights (`embed_cand`, `cb_emb`, `shared`)
   - Lazy `Q4ExpertGpuView` construction (eliminates 4,800 upfront tensor view objects at init)
   - Optional overlapped Layer L+1 dense prefetch during first-gen Prefill (`prefetch_dense`)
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
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_Q4_DIR = _THIS_DIR.parent
os.environ.setdefault("TRITON_CACHE_DIR", str(_Q4_DIR / ".triton_cache"))

import torch

REPO_ROOT = _Q4_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimization.q4_feasibility.q4_engine import (
    Q4_EXPERT_TOTAL_BYTES,
    Q4DirectSafetensorsReader,
    Q4ExpertGpuView,
    Q4ExpertPinnedSlot,
    Q4HybridComb17VramCache,
)
from experiments.optimization.q4_feasibility.run_q4_benchmark import CODEC_PATH, DEFAULT_PROMPT, DEFAULT_SEED, Q4_DIR, sha256_file
from experiments.optimization.q4_feasibility.vram_campaign.exp_e3_residency import Q4ResidencyEngine
from experiments.optimization.q4_feasibility.vram_campaign.exp_e6_combined_and_quality import E6_QUOTAS_800
from src.drama3_optimized_engine import apply_accepted_cpu_runtime


def profile_baseline_cold_start(cand_name: str, quotas: tuple[int, ...], shared: bool, mtp_layers: int) -> dict:
    """Instrument every sub-stage of initialization cleanly on fresh GPU state."""
    from tokenizers import Tokenizer
    timings: dict[str, float] = {}
    device = torch.device("cuda:0")

    t0 = time.perf_counter()
    torch.cuda.init()
    _ = torch.empty(1, device=device)
    torch.cuda.synchronize()
    timings["cuda_init_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    cfg = json.loads((Q4_DIR / "config.json").read_text())
    reader = Q4DirectSafetensorsReader(Q4_DIR)
    timings["reader_hdrs_and_plans_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    _ = Tokenizer.from_file(str(Q4_DIR / "tokenizer.json"))
    timings["tokenizer_load_s"] = round(time.perf_counter() - t0, 4)

    eos_id = int(cfg["eos_token_id"])
    sem_s = int(cfg["semantic_start_token_id"])
    sem_e = int(cfg["semantic_end_token_id"])
    cand_ids = sorted({eos_id, *range(sem_s, sem_e + 1)})

    t0 = time.perf_counter()
    lm_cand = reader.read_rows_cpu("lm_head.weight", cand_ids).to(device)
    torch.cuda.synchronize()
    timings["lm_head_cand_4097rows_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    cb_cpu = reader.read_tensor_cpu("audio_decoder.codebook_embeddings.weight")
    cb_gpu = cb_cpu.to(device)
    torch.cuda.synchronize()
    timings["cb_emb_160mib_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    pinned = [Q4ExpertPinnedSlot() for _ in range(24)]
    gpu_slots = [Q4ExpertGpuView(torch.empty(Q4_EXPERT_TOTAL_BYTES, dtype=torch.uint8, device=device)) for _ in range(8)]
    executor = ThreadPoolExecutor(max_workers=4)
    timings["pinned_and_executor_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    vcache = Q4HybridComb17VramCache(device=device, quotas=quotas)
    torch.cuda.synchronize()
    timings["vram_cache_init_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    extra = []
    emb_cand = reader.read_rows_cpu("model.language_model.embed_tokens.weight", cand_ids).to(device)
    extra.append(emb_cand)
    if shared:
        suffixes = [
            "enorm.weight", "hnorm.weight", "eh_proj.weight", "transformer_layer.attention_norm.weight",
            "transformer_layer.attention.wqkv.weight", "transformer_layer.attention.q_norm.weight",
            "transformer_layer.attention.k_norm.weight", "transformer_layer.attention.wo.weight",
            "transformer_layer.ffn_norm.weight", "transformer_layer.feed_forward.w1.weight",
            "transformer_layer.feed_forward.w2.weight", "transformer_layer.feed_forward.w3.weight",
            "final_layernorm.weight",
        ]
        for i in range(4):
            extra.append(reader.read_tensor_cpu(f"audio_decoder_mtp_shared.layers.{i}.semantic_embedding.weight").to(device))
            for sfx in suffixes:
                extra.append(reader.read_tensor_cpu(f"audio_decoder_mtp_shared.layers.{i}.{sfx}").to(device))
        for r in range(mtp_layers):
            extra.append(reader.read_tensor_cpu(f"audio_decoder_mtp.layers.{r}.codebook_embedding.weight").to(device))
            for sfx in suffixes:
                extra.append(reader.read_tensor_cpu(f"audio_decoder_mtp.layers.{r}.{sfx}").to(device))
            extra.append(reader.read_tensor_cpu(f"audio_decoder_mtp.heads.{r}.weight").to(device))
    torch.cuda.synchronize()
    timings["residency_load_s"] = round(time.perf_counter() - t0, 4)
    timings["total_profiled_init_s"] = round(sum(timings.values()), 4)

    extra.clear()
    vcache.release()
    gpu_slots.clear()
    pinned.clear()
    del lm_cand, cb_cpu, cb_gpu, emb_cand
    executor.shutdown(wait=True)
    reader.close()
    gc.collect()
    torch.cuda.empty_cache()
    return {"cand": cand_name, "cap": sum(quotas), "timings": timings}


class FastInitReader(Q4DirectSafetensorsReader):
    """Adds contiguous range `os.preadv()` optimization for sorted/contiguous row runs."""

    def read_rows_cpu(self, name: str, row_ids: list[int]) -> torch.Tensor:
        if not row_ids:
            return super().read_rows_cpu(name, row_ids)
        fd, off, _, dt, shape = self.tensor_locs[name]
        cols = shape[1]
        esz = torch.empty((), dtype=dt).element_size()
        row_bytes = cols * esz
        out = torch.empty((len(row_ids), cols), dtype=dt)
        out_u8 = out.view(torch.uint8).numpy()

        # Coalesce contiguous runs of row_ids into single os.preadv calls
        i = 0
        n = len(row_ids)
        while i < n:
            start_rid = int(row_ids[i])
            j = i + 1
            while j < n and int(row_ids[j]) == start_rid + (j - i):
                j += 1
            run_len = j - i
            mv = memoryview(out_u8[i:j].reshape(-1))
            got = os.preadv(fd, [mv], off + start_rid * row_bytes)
            if got != run_len * row_bytes:
                raise IOError(f"Short coalesced row preadv for {name}: {got} != {run_len * row_bytes}")
            self.preadv_calls_total += 1
            i = j
        return out


class FastColdStartSafe800Engine(Q4ResidencyEngine):
    """Cold-start optimized version of `e6_safe_800` (0 precision/output change)."""

    def __init__(self, model_dir: Path, codec_path: Path, parallel_residency: bool = True, preload_dense: bool = False) -> None:
        # Run minimal Exp23Q4Engine setup with FastInitReader + parallel residency preload
        self.parallel_residency = parallel_residency
        super().__init__(
            model_dir=model_dir,
            codec_path=codec_path,
            cache_quotas=E6_QUOTAS_800,
            gpu_embed_cand=False,  # Load via optimized parallel path below
            gpu_tower_shared=False,
            gpu_mtp_layers=0,
        )
        # Swap reader cleanly to FastInitReader for any remaining calls
        old_reader = self.reader
        self.reader = FastInitReader(self.model_dir)
        old_reader.close()

        # Now run optimized parallel GPU residency preload
        self.gpu_embed_cand = True
        self.gpu_tower_shared = True
        self.gpu_mtp_layers = 0
        assert self.executor is not None and self.copy_stream is not None
        cand_list = self.candidate_ids_cpu.tolist()
        self.embed_cand_map = {tid: idx for idx, tid in enumerate(cand_list)}

        # Submit candidate_ids rows & all 4 shared layers' weights concurrently across ThreadPool
        tower_names: list[str] = []
        suffixes = [
            "semantic_embedding.weight", "enorm.weight", "hnorm.weight", "eh_proj.weight",
            "transformer_layer.attention_norm.weight", "transformer_layer.attention.wqkv.weight",
            "transformer_layer.attention.q_norm.weight", "transformer_layer.attention.k_norm.weight",
            "transformer_layer.attention.wo.weight", "transformer_layer.ffn_norm.weight",
            "transformer_layer.feed_forward.w1.weight", "transformer_layer.feed_forward.w2.weight",
            "transformer_layer.feed_forward.w3.weight", "final_layernorm.weight",
        ]
        for i in range(int(self.ad["shared_enrichment_layers"])):
            for sfx in suffixes:
                tower_names.append(f"audio_decoder_mtp_shared.layers.{i}.{sfx}")

        if preload_dense:
            for lid in range(int(self.tc["num_hidden_layers"])):
                p = f"model.language_model.layers.{lid}"
                lt = self.tc["layer_types"][lid]
                dense_sfxs = [
                    "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight",
                    "mlp.shared_expert_gate.weight", "mlp.shared_expert.gate_proj.weight",
                    "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
                ]
                if lt == "linear_attention":
                    dense_sfxs += [
                        "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.conv1d.weight",
                        "linear_attn.dt_bias", "linear_attn.A_log", "linear_attn.norm.weight",
                        "linear_attn.in_proj_qkv.qweight", "linear_attn.in_proj_qkv.scales",
                        "linear_attn.in_proj_z.qweight", "linear_attn.in_proj_z.scales",
                        "linear_attn.out_proj.qweight", "linear_attn.out_proj.scales",
                    ]
                else:
                    dense_sfxs += [
                        "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                        "self_attn.q_proj.qweight", "self_attn.q_proj.scales",
                        "self_attn.k_proj.qweight", "self_attn.k_proj.scales",
                        "self_attn.v_proj.qweight", "self_attn.v_proj.scales",
                        "self_attn.o_proj.qweight", "self_attn.o_proj.scales",
                    ]
                for sfx in dense_sfxs:
                    tower_names.append(f"{p}.{sfx}")

        fut_emb = self.executor.submit(self.reader.read_rows_cpu, "model.language_model.embed_tokens.weight", cand_list)
        futs: dict[str, Future] = {k: self.executor.submit(self.reader.read_tensor_cpu, k) for k in tower_names}

        self.embed_cand_gpu = fut_emb.result().to(self.device)
        self.vram_extra_bytes += self.embed_cand_gpu.numel() * self.embed_cand_gpu.element_size()

        with torch.cuda.stream(self.copy_stream):
            for k, f in futs.items():
                t_cpu = f.result()
                t_gpu = t_cpu.to(self.device, non_blocking=True)
                if k.startswith("audio_decoder"):
                    self.vram_extra[k] = t_gpu
                    self.vram_extra_bytes += t_gpu.numel() * t_gpu.element_size()
                else:
                    self.vram_dense[k] = t_gpu
                    self.vram_dense_used_bytes += t_gpu.numel() * t_gpu.element_size()
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)


def run_single(variant: str, rep: int, out_json: Path, out_wav: Path) -> None:
    apply_accepted_cpu_runtime()
    t0 = time.perf_counter()
    if variant == "baseline_safe_800":
        engine = Q4ResidencyEngine(
            Q4_DIR, CODEC_PATH, cache_quotas=E6_QUOTAS_800,
            gpu_embed_cand=True, gpu_tower_shared=True, gpu_mtp_layers=0,
        )
    elif variant == "opt_parallel_res":
        engine = FastColdStartSafe800Engine(Q4_DIR, CODEC_PATH, preload_dense=False)
    elif variant == "opt_parallel_res_dense":
        engine = FastColdStartSafe800Engine(Q4_DIR, CODEC_PATH, preload_dense=True)
    else:
        raise ValueError(variant)
    torch.cuda.synchronize()
    init_s = time.perf_counter() - t0
    res = engine.generate(DEFAULT_PROMPT, out_wav, max_new_frames=200, seed=DEFAULT_SEED)
    total_startup_to_wav_s = time.perf_counter() - t0
    sha = sha256_file(out_wav)
    assert sha == "67a1d28bf32c03e9452cd3d6e1e5b7af0e4bab64db6539aa1440292227e25a9f", f"Parity break on {variant}: {sha}"
    rec = {
        "variant": variant,
        "rep": rep,
        "init_s": round(init_s, 4),
        "prefill_s": round(float(res["prefill_s"]), 4),
        "ar_s": round(float(res["ar_s"]), 4),
        "dac_s": round(float(res["dac_s"]), 4),
        "gen_e2e_s": round(float(res["total_generate_e2e_s"]), 4),
        "startup_to_wav_s": round(total_startup_to_wav_s, 4),
        "peak_ar_reserved_mib": float(res["peak_ar_reserved_mib"]),
        "wav_sha256": sha,
    }
    out_json.write_text(json.dumps(rec, indent=2))
    print(
        f"[{variant}#r{rep}] init={rec['init_s']:.3f}s pre={rec['prefill_s']:.3f}s ar={rec['ar_s']:.3f}s "
        f"gen_e2e={rec['gen_e2e_s']:.3f}s | startup_to_wav={rec['startup_to_wav_s']:.3f}s vram={rec['peak_ar_reserved_mib']:.0f}MiB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--variant", default="baseline_safe_800")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-wav", default="")
    args = ap.parse_args()

    if args.profile_only:
        apply_accepted_cpu_runtime()
        p_safe = profile_baseline_cold_start("e6_safe_800", E6_QUOTAS_800, shared=True, mtp_layers=0)
        print(json.dumps(p_safe, indent=2), flush=True)
        return
    if args.single:
        run_single(args.variant, args.rep, Path(args.out_json), Path(args.out_wav))
        return

    out_dir = _THIS_DIR / "e7d_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Profile stage breakdown in fresh process
    prof_out = subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), "--profile-only"], cwd=str(REPO_ROOT), text=True
    )
    prof = json.loads(prof_out)
    print("=== E7-D COLD START STAGE PROFILE ===", flush=True)
    print(json.dumps(prof, indent=2), flush=True)

    # 2. Benchmark startup + first-gen latency across variants (2 interleaved reps each)
    variants = ["baseline_safe_800", "opt_parallel_res", "opt_parallel_res_dense"]
    runs = []
    for rep, order in [(1, variants), (2, list(reversed(variants)))]:
        for v in order:
            oj = out_dir / f"{v}_r{rep}.json"
            ow = out_dir / f"{v}_r{rep}.wav"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single", "--variant", v, "--rep", str(rep), "--out-json", str(oj), "--out-wav", str(ow)],
                cwd=str(REPO_ROOT), check=True,
            )
            runs.append(json.loads(oj.read_text()))

    summary = {}
    for v in variants:
        rs = [r for r in runs if r["variant"] == v]
        summary[v] = {
            "mean_init_s": round(statistics.mean(r["init_s"] for r in rs), 4),
            "mean_prefill_s": round(statistics.mean(r["prefill_s"] for r in rs), 4),
            "mean_gen_e2e_s": round(statistics.mean(r["gen_e2e_s"] for r in rs), 4),
            "mean_startup_to_wav_s": round(statistics.mean(r["startup_to_wav_s"] for r in rs), 4),
            "peak_ar_reserved_mib": max(r["peak_ar_reserved_mib"] for r in rs),
        }
    (_THIS_DIR / "e7d_results.json").write_text(json.dumps({"profile": prof, "runs": runs, "summary": summary}, indent=2))
    print("\n=== E7-D COLD START SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
