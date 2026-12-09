"""Build-time check that the patched SGLang serves Qwen4-35B-A3B as Qwen3.8-Flash-Next: a config in the release's schema
(``qwen4_moe``, ``Qwen4MoeForConditionalGeneration``) parses without remote code into Flash-Next's config, keeps the
release's sizes and resolves to Flash-Next's model class, which upstream 0.5.22 refuses at the parse; a Flash-Next config
parses as before. It imports sglang, which only this image has, so the image build is its only gate.

    python3 verify_qwen4_release.py
"""

import json
import pathlib
import tempfile

from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.utils.hf_transformers.config import get_config

# The text fields of Qwen/Qwen4-35B-A3B's config.json that set its shape, cut to four layers; transformers' Flash-Next
# config refuses one without its QSA indexer's.
_RELEASE_TEXT = {
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "mamba_ssm_dtype": "float32",
    "moe_intermediate_size": 512,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128,
    "vocab_size": 248320,
}
_RELEASE_VISION = {"depth": 27, "hidden_size": 1152, "num_heads": 16, "out_hidden_size": 2048, "patch_size": 16}
# What the release's text config must still read once it parses as Flash-Next's.
_HELD = ("hidden_size", "num_experts", "num_experts_per_tok", "hc_lowrank", "ple_layer_ids", "split_ngram_parts")


def _parse(scratch: pathlib.Path, model_type: str, architecture: str, text_type: str, vision_type: str):
    path = scratch / model_type
    path.mkdir()
    config = {
        "architectures": [architecture],
        "model_type": model_type,
        "text_config": {**_RELEASE_TEXT, "model_type": text_type},
        "vision_config": {**_RELEASE_VISION, "model_type": vision_type},
    }
    (path / "config.json").write_text(json.dumps(config))
    return get_config(str(path), trust_remote_code=False)


def check_release_parses_as_flash_next(scratch: pathlib.Path) -> None:
    config = _parse(scratch, "qwen4_moe", "Qwen4MoeForConditionalGeneration", "qwen4_moe_text", "qwen4_moe_vision")
    assert type(config) is Qwen4ExpConfig, type(config)
    assert type(config.text_config) is Qwen4ExpTextConfig, type(config.text_config)
    assert type(config.vision_config) is Qwen4ExpVisionConfig, type(config.vision_config)
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"], config.architectures
    # The chat route keeps the release's special markers off this field (patch_sglang.py, "Qwen4 release flag").
    assert getattr(config, "source_model_type", None) == "qwen4_moe", vars(config).keys()
    held = {key: getattr(config.text_config, key) for key in _HELD}
    assert held == {key: _RELEASE_TEXT[key] for key in _HELD}, held
    model_cls, _ = ModelRegistry.resolve_model_cls(config.architectures)
    assert model_cls is Qwen4ExpForConditionalGeneration, model_cls
    print("Qwen4 release: OK (parses as Qwen4ExpConfig, served by Qwen4ExpForConditionalGeneration)")


def check_flash_next_unchanged(scratch: pathlib.Path) -> None:
    config = _parse(scratch, "qwen4_exp", "Qwen4ExpForConditionalGeneration", "qwen4_exp_text", "qwen4_exp")
    assert type(config) is Qwen4ExpConfig and not hasattr(config, "source_model_type"), vars(config).keys()
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"], config.architectures
    print("Qwen3.8-Flash-Next: parses as before")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        for check in (check_release_parses_as_flash_next, check_flash_next_unchanged):
            check(pathlib.Path(directory))
