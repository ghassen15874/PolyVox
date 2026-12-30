import hashlib, json, sys, time
from pathlib import Path
import psutil, torch

REPO_ROOT = Path("/home/kali/Desktop/Drama3-AirLLM")
sys.path.insert(0, str(REPO_ROOT))
from src.drama3_optimized_engine import PromotedDrama3Engine, apply_accepted_cpu_runtime

MODEL_DIR = REPO_ROOT / "models" / "drama-3"
OUT_DIR = Path(__file__).resolve().parent / "runs"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def meminfo():
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("MemAvailable", "Cached", "SwapTotal", "SwapFree"):
            d[k] = round(int(rest.strip().split()[0]) / 1024.0, 2)
    d["SwapUsed"] = round(max(0.0, d["SwapTotal"] - d["SwapFree"]), 2)
    return d

class BaselineSubTimedEngine(PromotedDrama3Engine):
    def __init__(self, model_dir: Path):
        super().__init__(model_dir, audit_events=False)
        self.pf_bb_s = 0.0
        self.pf_tower_s = 0.0
        self.pf_where_s = 0.0
        self.pf_where_calls = 0

    @torch.no_grad()
    def forward_backbone(self, frames, positions, state, pos_int=None):
        if frames.shape[0] > 1:
            orig_where = torch.where
            def _timed_where(*args, **kwargs):
                t0 = time.perf_counter()
                r = orig_where(*args, **kwargs)
                self.pf_where_s += time.perf_counter() - t0
                self.pf_where_calls += 1
                return r
            torch.where = _timed_where
            try:
                t0 = time.perf_counter()
                out = super().forward_backbone(frames, positions, state, pos_int=pos_int)
                torch.cuda.synchronize(self.device)
                self.pf_bb_s = time.perf_counter() - t0
            finally:
                torch.where = orig_where
            return out
        return super().forward_backbone(frames, positions, state, pos_int=pos_int)

    @torch.no_grad()
    def prefill_tower(self, hidden_states, positions, input_frames, next_frames, state):
        t0 = time.perf_counter()
        out = super().prefill_tower(hidden_states, positions, input_frames, next_frames, state)
        self.pf_tower_s = time.perf_counter() - t0
        return out

mode = sys.argv[1]
apply_accepted_cpu_runtime()
m0 = meminfo()
if mode == "clean":
    eng = PromotedDrama3Engine(MODEL_DIR)
    wav = OUT_DIR / "step2_s4a_clean.wav"
    res = eng.generate("Hello world!", out_wav=wav, seed=42)
    out = {
        "mode": "s4a_clean_baseline",
        "prefill_total_s": round(res["prefill_s"], 4),
        "ar_s": round(res["ar_s"], 4),
        "e2e_s": round(res["total_generate_e2e_s"], 4),
        "frames": res["generated_frames"],
        "tokens": int(res["frames"].numel()),
        "eos": res["natural_eos"],
        "wav_sha256": sha256_file(wav),
        "peak_ar_alloc_mib": round(res["peak_ar_alloc_mib"], 2),
        "peak_ar_reserved_mib": round(res["peak_ar_reserved_mib"], 2),
        "rss_mib": round(psutil.Process().memory_info().rss / (1024**2), 2),
        "mem_before": m0,
        "mem_after": meminfo(),
    }
else:
    eng = BaselineSubTimedEngine(MODEL_DIR)
    wav = OUT_DIR / "step2_s4a_subtimed.wav"
    res = eng.generate("Hello world!", out_wav=wav, seed=42)
    out = {
        "mode": "s4a_subtimed_baseline",
        "prefill_bb_s": round(eng.pf_bb_s, 4),
        "prefill_tower_s": round(eng.pf_tower_s, 4),
        "prefill_where_s": round(eng.pf_where_s, 4),
        "prefill_where_calls": eng.pf_where_calls,
        "prefill_total_s": round(res["prefill_s"], 4),
        "ar_s": round(res["ar_s"], 4),
        "e2e_s": round(res["total_generate_e2e_s"], 4),
        "frames": res["generated_frames"],
        "tokens": int(res["frames"].numel()),
        "eos": res["natural_eos"],
        "wav_sha256": sha256_file(wav),
        "peak_ar_alloc_mib": round(res["peak_ar_alloc_mib"], 2),
        "peak_ar_reserved_mib": round(res["peak_ar_reserved_mib"], 2),
        "mem_before": m0,
        "mem_after": meminfo(),
    }
(OUT_DIR / f"{mode}_baseline.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
