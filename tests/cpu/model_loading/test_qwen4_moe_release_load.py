#!/usr/bin/env python
"""Qwen4's released config and tiny release (``tests/common/qwen4_moe_release.json``) through Halo's loads: the config
reads as transformers 5.26.0 reads it, the policy load places every text tensor of the release as stored and attaches
the n-gram table from its shards, takes its tokenizer from ``tokenizer-compat``, and the loads Qwen4 cannot train
through refuse before a weight is read."""

import json
import shutil
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

from halo.model_loading.parallel import loader
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from tests.common.qwen4_exp import ngram_table
from tests.common.qwen4_moe import (
    COMPAT_WORDS,
    TEXT_TOWER_PREFIX,
    build_tiny_qwen4_release,
    load_tiny_release_policy,
)
from tests.common.qwen4_moe_release import TEXT_SIZES, key_pattern, load_record, release_tensors, tensors_digest

# Where the pinned transformers reads the released config.json apart from the 5.26.0 record: nowhere.
EXPECTED_CONFIG_GAPS: set[str] = set()
# Fields every transformers config carries, which say nothing of the release; a JSON round trip turns label ids to str.
_GENERIC_FIELDS = {"_name_or_path", "architectures", "dtype", "id2label", "label2id"}


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


def _gaps(loaded: dict, parsed: dict, prefix: str = "") -> set[str]:
    gaps = set()
    for key, value in parsed.items():
        if key in _GENERIC_FIELDS:
            continue
        if isinstance(value, dict) and key.endswith("_config"):
            gaps |= _gaps(loaded.get(key) or {}, value, f"{prefix}{key}.")
        elif loaded.get(key, "absent") != value:
            gaps.add(f"{prefix}{key}")
    return gaps


def test_the_released_config_reads_as_transformers_5_26_reads_it(tmp_path):
    released = load_record()["release"]
    (tmp_path / "config.json").write_text(json.dumps(released["config"]))
    config = AutoConfig.from_pretrained(tmp_path)

    assert type(config.text_config) is Qwen4MoeTextConfig
    assert _gaps(config.to_dict(), released["parsed_config"]) == EXPECTED_CONFIG_GAPS


def test_the_tiny_release_is_the_one_stock_ran_on(release):
    """The draws regenerate the bytes the record's outputs came from, in the real release's key layout."""
    record = load_record()
    tensors = release_tensors(record)
    assert tensors_digest(tensors) == record["digest"]
    layout = sorted({f"{key_pattern(key)} {record['tensors'][key]['dtype']}" for key in tensors})
    assert layout == record["release"]["key_patterns"]


def _text_tower(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The release's text tensors under the text-only class's names, the n-gram table's shards aside."""
    return {
        ("model." + key.removeprefix(TEXT_TOWER_PREFIX)) if key.startswith(TEXT_TOWER_PREFIX) else key: tensor
        for key, tensor in tensors.items()
        if not key.startswith(("model.visual.", "mtp.")) and ".ngram_embedding.shard_" not in key
    }


def test_the_policy_load_places_every_released_text_tensor_as_stored(release):
    """In bf16, the release's dtype, so every tensor compares bit for bit."""
    model, _ = load_tiny_release_policy(release, torch.bfloat16)
    tensors = release_tensors()
    expected = _text_tower(tensors)
    state = model.state_dict()

    assert type(model) is Qwen4MoeForCausalLM
    assert state.keys() == expected.keys()
    assert not [key for key, tensor in expected.items() if not torch.equal(state[key], tensor)]
    shard_0 = next(key for key in tensors if ".ngram_embedding.shard_0." in key)
    shards = [shard_0.replace("shard_0", f"shard_{index}") for index in range(TEXT_SIZES["split_ngram_parts"])]
    assert torch.equal(torch.cat(ngram_table(model).parts), torch.cat([tensors[key] for key in shards]))


def test_the_tokenizer_subfolder_reads_the_compat_tokenizer(release):
    _, tokenizer = load_tiny_release_policy(release, torch.float32)
    ids = tokenizer(" ".join(COMPAT_WORDS))["input_ids"]
    assert ids == list(range(2, 2 + len(COMPAT_WORDS))), "the root tokenizer loaded"


def test_the_frozen_loader_refuses_the_release(release):
    """A DPO reference or a distillation teacher loads the checkpoint's multimodal class."""
    with pytest.raises(ValueError, match="text_only_model: true"):
        load_frozen_auxiliary_model(str(release), dtype=torch.float32, trust_remote_code=False, download_tag=None)


@pytest.mark.parametrize("dequantize", [False, True], ids=["as_released", "dequantize_true"])
def test_the_quantized_release_is_refused_before_any_weight_is_read(release, tmp_path, monkeypatch, dequantize):
    """The fp8 load guard's remedy, "dequantize": true in config.json, reaches the same refusal."""
    quantized = tmp_path / "fp8"
    shutil.copytree(release, quantized)
    config = json.loads((quantized / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "activation_scheme": "dynamic",
        **({"dequantize": True} if dequantize else {}),
    }
    (quantized / "config.json").write_text(json.dumps(config))

    def no_weights(*args, **kwargs):
        raise AssertionError("a weight was read before the refusal")

    monkeypatch.setattr(loader, "_dispatch_model_loading", no_weights)
    with pytest.raises(ValueError, match="Train from the BF16 release"):
        load_tiny_release_policy(quantized, torch.bfloat16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
