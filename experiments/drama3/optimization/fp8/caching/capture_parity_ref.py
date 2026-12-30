"""Capture deterministic greedy baseline hidden states & tokens from untouched src/inference.py."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.inference import Drama3Engine, Drama3State, RAS_WINDOW_FRAMES


def main() -> None:
    model_dir = Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3")
    out_path = Path("/home/kali/Desktop/Drama3-AirLLM/experiments/optimization/caching/parity_ref_greedy15.pt")
    prompt = "Hello world!"
    max_frames = 15

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    engine = Drama3Engine(model_dir, ram_cache_mb=0)
    prompt_rows = engine.build_prompt_rows(prompt).to(engine.device)
    n_prompt = prompt_rows.shape[0]
    state = Drama3State(engine.config, engine.device)

    pos_all = torch.arange(n_prompt, dtype=torch.int64, device=engine.device)
    t0 = time.perf_counter()
    h_all = engine.forward_backbone(prompt_rows, pos_all, state)
    engine.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
    ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=engine.device)
    # Force greedy deterministic decode (temperature=0.0, top_k=1) with RAS disabled by using identical greedy fallback
    cur_frame = engine.decode_frame(h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, 0.0, 1, 1.0)
    prefill_s = time.perf_counter() - t0

    h_list = [h_all[-1:].detach().cpu()]
    frame_list = [cur_frame[0].detach().cpu()]
    del h_all

    pos = n_prompt
    for fidx in range(max_frames - 1):
        if int(cur_frame[0, 0].item()) == engine.eos_token_id:
            break
        ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
        p_t = torch.tensor([pos], dtype=torch.int64, device=engine.device)
        h_t = engine.forward_backbone(cur_frame, p_t, state)
        cur_frame = engine.decode_frame(h_t, p_t, cur_frame, ras_window, state, 0.0, 1, 1.0)
        h_list.append(h_t.detach().cpu())
        frame_list.append(cur_frame[0].detach().cpu())
        pos += 1

    engine.streamer.close()
    del engine, state
    gc.collect()
    torch.cuda.empty_cache()

    frames_t = torch.stack(frame_list, dim=0)
    h_t = torch.cat(h_list, dim=0)
    torch.save({"prompt": prompt, "n_prompt": n_prompt, "prefill_s": prefill_s, "hidden_states": h_t, "frames": frames_t}, out_path)
    print(f"Saved parity reference: shape={frames_t.shape} prefill={prefill_s:.2f}s -> {out_path}", flush=True)
    print("First 5 frames col0:", frames_t[:5, 0].tolist())


if __name__ == "__main__":
    main()
