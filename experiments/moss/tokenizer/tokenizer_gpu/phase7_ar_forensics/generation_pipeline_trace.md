# Generation Pipeline Trace (`run_one_end_to_end.py`)

1. `prompt_input_ids.npy` -> `embed_tokens` + `sum(emb_ext_00..31)` -> `bridge_decode_embd_batch` (prefill).
2. AR loop (`120` steps): `text_head @ cur_hidden` + `audio_heads[q] @ cur_hidden` -> `sample_logits(logits, temp, rng)` **without `top_k` / `top_p`**.
3. Because `temp=1.7` (audio) and `temp=1.5` (text) are applied over the full `1024` / `155648` vocabularies without `top_k`/`top_p` truncation, tail noise dominates every step, preventing `151645` EOS and producing random high-entropy audio codes (`5.57 bits` median vs `3.81 bits` in known-good).
4. De-delaying (`token_matrix[t + q, 1 + q]`) -> `(87, 32)` `int64` -> `GPUTokenizerAdapter.decode()` -> `24000 Hz` mono WAV.
