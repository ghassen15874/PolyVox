# Recommended next execution — real FP32-driven MOSS-TTS v1.5 audio

**Recommendation:** skip the remaining 15 G2-A FP16/FP32 reference projections and move to a fresh, separately guarded real autoregressive audio-generation experiment. This is a recommendation only. No G2-B/G2-C work is authorized or executed by this read-only review.

## 1. Why this is the shortest scientifically valid path

M-Exp3B already validated the exact FP16 source matrix against its value-preserving C-contiguous FP32 materialization on 20 real hidden states from five real prompts. All 20 full output vectors were bit-identical; Top-1, Top-5, and Top-10 rankings matched 20/20; all numerical errors were zero; cosine similarity was 1.0. The fixtures were independently recaptured bit-for-bit.

G2-A added the missing co-residency evidence for five of those real states while the actual Q4_K_M backbone and the full FP32 head were simultaneously resident. All five committed states again had exact parity and zero error. The original source-head hash matches M-Exp3B.

The remaining 15 G2-A projections would add only wider coverage of isolated parity while co-resident. They are not required to test actual autoregressive generation. More importantly, G2-A's repeated RSS/PSS/Anonymous spikes align with the FP16 reference product, which likely creates a temporary allocation close to another full 2432-MiB matrix. The real FP32 generation path does not need to compute that FP16 reference product at each token. Repeating all 20 therefore repeats the suspected pressure source without directly answering whether the actual MOSS delay-state generator can produce speech.

This does not overclaim full autoregressive equivalence from M-Exp3B. The next run must directly exercise the complete generation loop with the FP32 text head driving every text-token decision.

## 2. Proposed isolated run

- Use a new, empty run directory, for example experiments/moss_m_exp3g/g2_audio_run_001/. Do not reuse or overwrite G2-A, G1, M-Exp3B, or any earlier evidence.
- Use only the approved PyShare interpreter: /home/kali/.pyshare/environments/drama3-airllm/bin/python.
- Keep the existing Q4_K_M MOSS v1.5 backbone and bridge at ngl=16.
- Verify source/model/bridge/embedding/audio-head/tokenizer hashes before execution and after teardown.
- Materialize the text LM head once as an independent C-contiguous FP32 matrix using the already validated value-preserving conversion. Do not retain or multiply the FP16 source matrix during generation; its hash may be checked in preflight, then it need not be resident.
- Load the real 32 audio heads and the real text/audio embedding tables in their verified extracted formats. Do not substitute synthetic tokens, random embeddings, or unrelated models.
- Record exact versions, BLAS/thread settings, memory snapshots, process RSS/PSS/Anonymous, per-process faults/CPU/I/O, global vmstat, PSI, rolling swap, and GPU memory. Capture cgroup PSI/events only if already available read-only; do not reconfigure the system.

## 3. Keep the official MOSS-TTS v1.5 generation semantics

The local model config identifies MossTTSDelayModel, Qwen3-8B dimensions, n_vq=32, and an audio vocabulary of 1024. The official model has 33 projection heads: one text head and 32 audio-codebook heads. Its official generate implementation contains the text/audio masks, sampling logic, audio repetition handling, delayed-length counters, audio start/end handling, and 33-channel autoregressive row construction.

Use the official model/processor implementation as the behavioral reference:

1. Use the official MOSS-TTS v1.5 tokenizer and MossTTSDelayProcessor.build_user_message for the Arabic text and language field.
2. Use the official chat template and processor packing to produce the actual prompt input_ids with 33 channels and the matching attention mask.
3. Build each input embedding from the actual text embedding plus all 32 audio-codebook embeddings, preserving the official channel order and sum.
4. Use the existing bridge for actual Q4_K_M backbone prefill and incremental decode. Keep its KV/context state alive across steps; do not fake a Hugging Face cache or replay synthetic hidden states.
5. Retrieve the actual final normalized hidden state from the bridge at each autoregressive step.
6. Route every text projection through the independent FP32 text head. Route all 32 audio projections through their actual extracted audio heads. The official text and audio masks and sampler must remain in force.
7. Feed the resulting actual 33-channel token row back through the real embedding sum and bridge decode until the official end condition or the explicit test cap is reached.
8. Pass the actual generated output through the official processor's delay/de-delay and audio-code parsing, then decode with the actual MOSS Audio Tokenizer v2.

The existing M-Exp2 run_ar_smoke.py demonstrates that the bridge can prefill embeddings, incrementally decode embeddings, and return real hidden states. Its simplified greedy loop is not the official 33-channel delay-state algorithm and must not be presented as the final TTS generation path.

## 4. First bounded test

Use only the already planned Arabic sentence for the first attempt:

> مرحباً، هذه أول تجربة حقيقية لتوليد الصوت باستخدام نموذج موس تي تي إس. نختبر الآن جودة النطق واستقرار التوليد.

Run one utterance only. Preserve the official sampling implementation and its configured sampling parameters; set a fixed random seed and record it. Use an explicit generation ceiling such as 256 new autoregressive steps for this first bounded run. Record whether the official end token was reached. If the cap is reached first, classify the result as truncated; do not present it as a completed natural utterance. Do not automatically launch a repeat, English prompt, or second Arabic prompt.

## 5. Safety contract — unchanged

Retain the existing guards exactly:

- Initial MemAvailable at least 5120 MiB.
- Initial PSI memory full avg10 below 5%.
- Abort if MemAvailable falls below 3072 MiB.
- Abort if PSI memory full avg10 is at least 5% continuously for 5 seconds.
- Abort if rolling 10-second swap-in plus swap-out reaches 128 MiB.
- Keep the 0.5-second sampling cadence and durable immediate abort record.
- On any abort, preserve completed records, release FP32 head first, then release the backbone, and monitor recovery for at least 60 seconds.
- No automatic retry after any safety abort. Do not lower thresholds, relax PSI, or change system memory guards.

Because the G2-A PSI source is system-wide /proc/pressure/memory, the next run should continue treating it as a host safety guard. Record process-specific telemetry alongside it, but do not reinterpret global PSI as process-attributed pressure.

## 6. WAV and audio validation

Do not collapse token generation, decoder success, and speech quality into one pass/fail flag. Record separate outcomes:

1. **Autoregressive generation:** number of generated steps, whether official EOS was reached, and whether each generated row has exactly 33 channels with valid text/audio token ranges.
2. **Audio-code decode:** whether the actual Tokenizer v2 decoder accepted the de-delayed 32-codebook sequence and returned a finite, non-empty waveform.
3. **WAV integrity:** write the actual waveform, reopen the WAV, and verify channel count, sample rate, frame count, duration, finite samples, peak, RMS, clipping, and non-silence.
4. **Speech quality:** only after a valid playable WAV exists, assess Arabic intelligibility, pronunciation, naturalness, and stability separately. Do not infer quality from token IDs or a successful file write.

There is a sample-rate metadata discrepancy to resolve explicitly:

- MOSS-TTS v1.5 config.json says sampling_rate: 24000.
- MOSS Audio Tokenizer v2 config.json says sample_rate and sampling_rate are 48000, and declares two channels.
- The official processor's decode_audio_codes returns waveform tensors but does not attach a sample-rate field. The 24000-Hz setting is used by the processor's reference-audio input/encoding path.

For this no-reference synthesis test, confirm the actual Tokenizer v2 decoder output rate and write the WAV header accordingly (48 kHz is expected from the v2 codec configuration). Do not silently relabel a waveform at a different rate.

## 7. Stop conditions and scope

- If the first Arabic attempt produces a valid WAV, stop and review its metrics and audio before any further generation.
- Only after that review should a separately approved bounded repeat, English test, or second Arabic test be considered.
- If any safety guard triggers, persist the abort, perform ordered teardown and recovery, then stop. No automatic retry.
- No M-Exp4, production integration, or changes to DRAMA3 are part of this recommendation.

## Final recommendation

**Do not insist on completing all 20 G2-A projections. Proceed to a separately guarded real MOSS-TTS v1.5 autoregressive audio-generation experiment based on M-Exp3B's 20/20 exact numerical validation and G2-A's five additional co-resident exact matches.** The next run should use FP32 for every text projection and omit the FP16 reference multiplication entirely. This recommendation does not itself start or authorize that run.
