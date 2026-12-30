# MOSS-TTS v1.5 — Single Offline Tokenizer Recovery Report

**Date:** 2026-12-11  
**Workspace:** `/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/tokenizer_recovery/`

---

## 1. Tokenizer Verification (`OpenMOSS-Team/MOSS-Audio-Tokenizer` v1)

Downloaded into `experiments/moss_m_exp3g/tokenizer_recovery/MOSS-Audio-Tokenizer/`.

Verified from `config.json`:
- `architectures`: `['MossAudioTokenizerModel']`
- `sample_rate` / `sampling_rate`: `24000` Hz
- `number_channels`: `None` (mono output)
- `quantizer_type`: `rlfq`
- `num_quantizers`: `32`
- `codebook_size`: `1024`

Matches `MOSS-TTS-v1.5` (`sampling_rate=24000`, `n_vq=32`, `audio_vocab_size=1024`).

---

## 2. Offline Decode Execution

- **Input:** `experiments/moss_m_exp3g/hello_world_test/audio_tokens/audio_codes.npy`
  - Shape: `(14, 32)`, `int64`
  - Original SHA-256 preserved: `94ee7b44b37434fef364b12438b6b0eeb00f82937fcc04a074257f4e959b0aeb`
- **API Used:** `AutoModel.from_pretrained(..., trust_remote_code=True, torch_dtype="auto")` -> `model.decode(codes_tensor, return_dict=True)`
- **Input Tensor Shape:** `codes_tensor = torch.from_numpy(codes_np.T.copy()).unsqueeze(1).long()` -> `(32, 1, 14)` (`(num_quantizers, batch_size, sequence_length)`)
- **Output WAV:** `experiments/moss_m_exp3g/tokenizer_recovery/recovered_hello_world_v1.wav`
  - Sample rate: `24000` Hz
  - Channels: `1` (mono)
  - Samples: `26880` (`1.12` s)
  - RMS: `0.05852`, Peak: `0.53815` (all samples finite, non-silent)
  - Load time: `3.758` s, Decode time: `44.078` s (CPU, 4 threads)
  - WAV SHA-256: `e4c8566c38d39e45ccb0221780b6b491b883eab85b480067601f600190a8de49`

---

## 3. Success Criteria Assessment

1. **WAV successfully decoded:** **PASS** (`recovered_hello_world_v1.wav` written, `24000 Hz` mono, `1.12 s`).
2. **Audio is audible and technically valid:** **PASS** (finite samples, `RMS = 0.05852`, `peak = 0.53815`).
3. **Audio intelligibly says "Hello World":** **UNVERIFIED** — numerical WAV validation alone cannot confirm intelligible speech; human listening or a local STT check is required to confirm whether the `1.12 s` clip intelligibly says "Hello World".
