# MOSS-TTS v1.5 — Tunisian Arabic generation diagnostics

- Text: `عسلامة، شنوة أحوالك؟ نحبك تحكيلي بالتونسي على نهار عادي في صفاقس وكيفاش الواحد ينظم وقتو.`
- Generation completed naturally: **False**
- Stop reason: `not reached`
- Completed generation rows: **0**
- Generated audio token IDs: **0**
- Complete audio frames (if decoded): **0**
- WAV produced: **False**
- WAV path: `not produced`
- Duration: **n/a seconds**
- Sample rate: **n/a Hz**
- Non-silent audio: **False**
- Exact failure: Traceback (most recent call last):
  File "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/generation_run_005/run_generation.py", line 605, in main
    SAMPLER.check()
    ~~~~~~~~~~~~~^^
  File "/home/kali/Desktop/Drama3-AirLLM/experiments/moss_m_exp3g/generation_run_005/run_generation.py", line 278, in check
    raise RuntimeError('; '.join(self.errors + self.reasons) or 'guard triggered')
RuntimeError: memory_psi_full_avg10: PSI full avg10 9.97% sustained 5.000s

- If incomplete, last completed row index: **-1**

One guarded generation attempt. The fixed seed makes the official sampling path reproducible; all sampling parameters are recorded in generation_config.json.
