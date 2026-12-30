# Official vs Local (`run_one_end_to_end.py`) Inference Comparison

| Component | Official (`run_hello_world.py` / MOSS-TTS v1.5) | Local (`run_one_end_to_end.py`) | Difference | Risk |
|---|---|---|---|---|
| Prompt input | `prompt_input_ids.npy` (`(L, 33)`) | `prompt_input_ids.npy` (`(L, 33)`) | None | Low |
| Backbone | `MOSS_TTS_v15_backbone_q4km.gguf` (`ngl=16`) | `MOSS_TTS_v15_backbone_q4km.gguf` (`ngl=16`) | None | Low |
| Text sampling | `temp=1.5, top_p=1.0, top_k=50` | `temp=1.5` (no `top_k`, no `top_p`) | Missing `top_k=50` | **HIGH (CONFIRMED)** |
| Audio sampling | `temp=1.7, top_p=0.8, top_k=25` | `temp=1.7` (no `top_k`, no `top_p`) | Missing `top_k=25, top_p=0.8` | **HIGH (CONFIRMED)** |
| De-delaying | `token_matrix[t + q, 1 + q]` | `token_matrix[t + q, 1 + q]` | None | Low |
| EOS handling | `151645` (`official_im_end_token`) | `151645` | Never reached (`max_steps=120`) due to un-filtered sampling | **HIGH (CONFIRMED)** |
