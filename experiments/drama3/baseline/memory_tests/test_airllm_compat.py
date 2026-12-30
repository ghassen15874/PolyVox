"""Empirical compatibility test of stock AirLLM against Fish Audio Drama 3."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM/repos/airllm/air_llm")

from transformers import AutoConfig
import airllm
from airllm.auto_model import ARCH_OVERRIDES, AutoModel


def test_airllm_compat() -> dict:
    meta_dir = Path("/home/kali/Desktop/Drama3-AirLLM/research/hf_metadata")
    cfg_raw = json.loads((meta_dir / "config.json").read_text())
    results = {
        "drama3_architectures": cfg_raw.get("architectures"),
        "drama3_model_type": cfg_raw.get("model_type"),
        "drama3_quantization_config": cfg_raw.get("quantization_config"),
        "airllm_arch_overrides_keys": sorted(ARCH_OVERRIDES.keys()),
        "in_arch_overrides": "FishOmniModel" in ARCH_OVERRIDES,
        "autoconfig_error": None,
        "automodel_error": None,
        "qwen3_5_available_in_transformers": False,
        "quantizer_error": None,
    }

    try:
        AutoConfig.from_pretrained(str(meta_dir), trust_remote_code=False)
    except Exception as exc:
        results["autoconfig_error"] = f"{type(exc).__name__}: {exc}"

    try:
        AutoModel.from_pretrained(str(meta_dir))
    except Exception as exc:
        results["automodel_error"] = f"{type(exc).__name__}: {exc}"

    try:
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
        results["qwen3_5_available_in_transformers"] = True
        results["qwen3_5_class"] = Qwen3_5MoeForCausalLM.__name__
    except Exception as exc:
        results["qwen3_5_import_error"] = f"{type(exc).__name__}: {exc}"

    try:
        from transformers.quantizers import AutoHfQuantizer
        AutoHfQuantizer.from_config(cfg_raw["quantization_config"], pre_quantized=True)
    except Exception as exc:
        results["quantizer_error"] = f"{type(exc).__name__}: {exc}"

    out_path = Path("/home/kali/Desktop/Drama3-AirLLM/logs/airllm_compat_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    test_airllm_compat()
