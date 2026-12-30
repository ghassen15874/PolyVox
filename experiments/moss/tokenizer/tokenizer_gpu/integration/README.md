# MOSS-TTS v1.5 GPU-Resident FP16 Tokenizer Integration

Run with `/home/kali/.pyshare/environments/drama3-airllm/bin/python`:

```bash
python experiments/moss_tokenizer_gpu/integration/test_existing_tokens.py
python experiments/moss_tokenizer_gpu/integration/test_gpu_memory_lifecycle.py
python experiments/moss_tokenizer_gpu/integration/run_one_end_to_end.py
sha256sum -c experiments/moss_tokenizer_gpu/integration/sha256_manifest.txt
```
