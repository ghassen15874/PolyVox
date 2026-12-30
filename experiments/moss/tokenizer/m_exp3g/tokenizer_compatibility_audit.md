# MOSS-TTS v1.5 — Tokenizer Compatibility Audit

**Date:** 2026-12-11  
**Workspace:** `/home/kali/Desktop/Drama3-AirLLM/`  
**Compatibility Verdict:** **INCOMPATIBLE (Outcome B — Existing `MOSS-Audio-Tokenizer-v2` cannot decode `MOSS-TTS-v1.5` Delay 8B tokens; required `OpenMOSS-Team/MOSS-Audio-Tokenizer` v1 is not present locally.)**

---

## 1. Exact Model Architecture (`MOSS-TTS-v1.5`)

Inspected from `experiments/moss_m_exp2/models/MOSS-TTS-v1.5/config.json`, `configuration_moss_tts.py`, and `processing_moss_tts.py`:

- **Architecture:** `MossTTSDelayModel` (`model_type: "moss_tts_delay"`, NOT `MossTTSLocal`)
- **Backbone:** `Qwen3ForCausalLM` (`36` layers, `hidden_size=4096`, `num_attention_heads=32`, `num_key_value_heads=8`, `vocab_size=155648`)
- **Audio Codebooks:** `n_vq = 32`, `audio_vocab_size = 1024`, `audio_pad_code = 1024` (`33` total channels in delay matrix: 1 text channel + 32 audio channels)
- **Special Token IDs:**
  - `bos_token_id`: `151643`
  - `eos_token_id`: `151645`
  - `pad_token_id`: `151643`
  - `audio_start_token_id`: `151652`
  - `audio_end_token_id`: `151653`
  - `audio_user_slot_token_id`: `151654`
  - `audio_assistant_gen_slot_token_id`: `151656`
  - `audio_assistant_delay_slot_token_id`: `151662`
- **Expected Sample Rate:** `24000 Hz` (`config.json` line 87: `"sampling_rate": 24000`)
- **Official Required Audio Tokenizer:** `OpenMOSS-Team/MOSS-Audio-Tokenizer` (v1, `24000 Hz` mono, 32 codebooks), hardcoded as the default in `processing_moss_tts.py` line 218:
  `audio_tokenizer_name_or_path = "OpenMOSS-Team/MOSS-Audio-Tokenizer"`

---

## 2. Tokenizer Compatibility Comparison

| Property | `MOSS-TTS-v1.5` Expected Tokenizer | Locally Loaded `MOSS-Audio-Tokenizer-v2` | Match? |
|---|---|---|---|
| Hugging Face Repo | `OpenMOSS-Team/MOSS-Audio-Tokenizer` (v1) | `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2` | **NO** |
| Sample Rate | `24000 Hz` | `48000 Hz` | **NO** |
| Channels | `1` (mono) | `2` (stereo, `number_channels=2`) | **NO** |
| Codebooks (`n_vq`) | `32` | `32` | Yes (count only) |
| Codebook Vocab | `1024` | `1024` | Yes (size only) |

---

## 3. Audit of Saved Generation Outputs

### 3.1 `experiments/moss_m_exp3g/hello_world_test/audio_tokens/`
- `token_rows.npy`: shape `(47, 33)`, dtype `int64`, range `[0, 151662]`. Column 0 contains text/slot tokens (`151656`); columns `1..32` contain the 32 delayed audio channels with `1024` (`audio_pad_code`) padding.
- `audio_codes.npy`: shape `(14, 32)`, dtype `int64`, range `[0, 1022]` (valid `< 1024`). Diagonal delay-offset removal (`token_rows[t + q, 1 + q]`) and special-token removal were performed **correctly**.

### 3.2 `experiments/moss_m_exp3g/generation_run_004/audio_tokens/`
- `token_rows.npy`: shape `(1000, 33)`, dtype `int64`, range `[0, 151656]`.
- `audio_codes.npy`: shape `(969, 32)`, dtype `int64`, range `[0, 1020]`. Delay-offset removal was also performed **correctly**.

---

## 4. Root Cause

The `hello_world_test/hello_world.wav` file (`48000 Hz` stereo) was decoded using `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2` instead of `OpenMOSS-Team/MOSS-Audio-Tokenizer` (v1, `24000 Hz` mono). Because v1 and v2 have completely different discrete codebook/quantizer spaces, feeding `MOSS-TTS-v1.5` Delay 8B tokens into Tokenizer v2 produces non-linguistic audio.

---

## 5. Recovery Status & Next Step

- **Can existing tokens be recovered?** **Yes** — `hello_world_test/audio_tokens/audio_codes.npy` (`(14, 32)`) and `generation_run_004/audio_tokens/audio_codes.npy` (`(969, 32)`) are valid, properly de-delayed `MOSS-TTS-v1.5` codes.
- **Why offline recovery was not executed:** `OpenMOSS-Team/MOSS-Audio-Tokenizer` (v1) is **not** present anywhere on local disk, and downloading is prohibited in this audit.
- **Exact Next Step Required:** Download `OpenMOSS-Team/MOSS-Audio-Tokenizer` (v1, `24000 Hz` mono) and run a single offline decode on `hello_world_test/audio_tokens/audio_codes.npy` (transposed to `[32, 1, 14]`).

---

## 6. Evidence Integrity (SHA-256)

All inspected files remained unmodified:
- `hello_world_test/hello_world.wav`: `79622a6b6a3a3fea272e2dfec3253210b6c475f1fbbe0bbb67fc46248f06e89e`
- `hello_world_test/audio_tokens/audio_codes.npy`: `94ee7b44b37434fef364b12438b6b0eeb00f82937fcc04a074257f4e959b0aeb`
- `hello_world_test/audio_tokens/token_rows.npy`: `49b9953d80465b150d63c36ebc76e18410a7dd5b6f5e0065b101e5b4f671ed5b`
- `generation_run_004/audio_tokens/audio_codes.npy`: `2d49435ea4797f3ff1effd8af018c1660f5c9290c292cd4df1445759080005c1`
- `generation_run_004/audio_tokens/token_rows.npy`: `5e70e2fb3287cfb877fb67f52bd682903ba8c7a666541681afb2f07d74535219`
