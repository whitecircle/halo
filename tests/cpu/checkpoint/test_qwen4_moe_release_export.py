#!/usr/bin/env python
"""Exports of Qwen4's tiny release (``tests/common/qwen4_moe_release.json``) in the released schema: the saver
ladder's save writes the text tower byte for byte with the n-gram table in table-only files, reattach restores the
release whole, and attention and expert adapters fold into the released schema in memory, streamed and on save."""

import json
import shutil
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig

from halo.checkpoint.format import SAFETENSORS_INDEX_FILE
from halo.checkpoint.parallel.adapters import save_expert_lora_adapters
from halo.checkpoint.parallel.ep import save_ep_gathered_checkpoint
from halo.checkpoint.parallel.save import save_checkpoint
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.checkpoint.tools.vision_reattach import reattach_vision_tower
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.adapters import randomize_adapters
from tests.common.checkpoint_io import safetensors_state_dict, save_context
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.qwen4_moe import (
    build_tiny_qwen4_release,
    load_tiny_release_policy,
    load_tiny_release_text,
    release_row,
    text_export_problems,
)
from tests.common.qwen4_moe_release import TEXT_SIZES, release_tensors

# Each projection of a decoder layer the adapter reaches: attention, and the GatedDeltaNet input of the linear layers.
LORA_TARGETS = ("q_proj", "v_proj", "in_proj_qkv")
# A fold reassociates ``x W + x A B`` as ``x (W + A B)``, in fp32.
FOLD_BAND = 1e-4
# One bf16 step of a folded weight.
BF16_STEP = 2**-7


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return build_tiny_qwen4_release(tmp_path_factory.mktemp("qwen4_release"))


def _logits(model) -> torch.Tensor:
    with torch.no_grad():
        return model.eval()(**release_row("single"), use_cache=False).logits


@pytest.fixture(scope="module")
def exported(release, tmp_path_factory) -> tuple[Path, torch.Tensor]:
    """The saver ladder's save of the bf16 policy, and the policy's logits."""
    model, tokenizer = load_tiny_release_policy(release, torch.bfloat16)
    out = tmp_path_factory.mktemp("export") / "text"
    assert save_checkpoint(save_context(model, tokenizer=tokenizer), str(out))
    return out, _logits(model)


def test_the_gathered_save_writes_the_text_tower_byte_for_byte(exported):
    out, expected = exported
    assert text_export_problems(out) == []
    weight_map = json.loads((out / SAFETENSORS_INDEX_FILE).read_text())["weight_map"]
    table = {key for key in weight_map if ".ngram_embedding.shard_" in key}
    table_files = {weight_map[key] for key in table}
    assert len(table) == TEXT_SIZES["split_ngram_parts"]
    assert {key for key, name in weight_map.items() if name in table_files} == table, "a table file holds more"
    assert torch.equal(_logits(load_tiny_release_text(out, torch.bfloat16)), expected)


def test_reattach_restores_the_release_byte_for_byte(release, exported, tmp_path):
    composite = tmp_path / "composite"
    reattach_vision_tower(str(exported[0]), str(release), str(composite), trust_remote_code=False)
    written, released = safetensors_state_dict(composite), release_tensors()

    assert written.keys() == released.keys()
    assert not [
        key
        for key, tensor in released.items()
        if written[key].dtype != tensor.dtype or not torch.equal(written[key], tensor)
    ]
    # Written as the pinned classes serialize it, which reads back to the release's every value.
    config, release_config = (AutoConfig.from_pretrained(path).to_dict() for path in (composite, release))
    assert config.pop("_name_or_path") != release_config.pop("_name_or_path")
    assert config == release_config


def _on_base(adapter: Path, base: Path, directory: Path) -> Path:
    """A copy of ``adapter`` naming ``base`` as its base model."""
    shutil.copytree(adapter, directory)
    config = json.loads((directory / "adapter_config.json").read_text())
    (directory / "adapter_config.json").write_text(json.dumps({**config, "base_model_name_or_path": str(base)}))
    return directory


def test_an_attention_adapter_folds_into_the_released_schema(release, exported, tmp_path):
    """In memory over the release, and streamed over the text export, which keeps the export's bf16: a streamed fold
    over the multimodal base is refused for every composite family, as the adapter keys name the text-only class."""
    model, tokenizer = load_tiny_release_policy(release, torch.float32)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=list(LORA_TARGETS)))
    randomize_adapters(peft_model, std=0.05, lora_b_only=True)
    expected = _logits(peft_model)
    adapter = tmp_path / "adapter"
    assert save_checkpoint(save_context(peft_model, tokenizer=tokenizer), str(adapter))
    in_memory, streamed = tmp_path / "in_memory", tmp_path / "streamed"

    merge_peft_adapter(str(adapter), str(in_memory), dtype=torch.float32, verbose=False)
    merge_peft_adapter(
        str(_on_base(adapter, exported[0], tmp_path / "on_export")),
        str(streamed),
        dtype=torch.float32,
        streaming=True,
        verbose=False,
    )

    for merged in (in_memory, streamed):
        assert json.loads((merged / "config.json").read_text())["model_type"] == "qwen4_moe_text"
    torch.testing.assert_close(
        _logits(load_tiny_release_text(in_memory, torch.float32)), expected, rtol=FOLD_BAND, atol=FOLD_BAND
    )
    folded, stream_folded = safetensors_state_dict(in_memory), safetensors_state_dict(streamed)
    assert folded.keys() == stream_folded.keys()
    for key, tensor in folded.items():
        torch.testing.assert_close(stream_folded[key], tensor.to(stream_folded[key].dtype), rtol=BF16_STEP, atol=0)


def test_a_native_expert_adapter_folds_into_the_released_banks(release, tmp_path):
    """Merged on save and streamed alike, each bank moves by its adapters' product and nothing else moves."""
    spec = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
    model = apply_ep_layers(
        load_tiny_release_text(release, torch.bfloat16), single_process_ep_config(expert_lora=spec)
    )
    randomize_adapters(model, std=0.3, lora_b_only=True)
    plain = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=spec)
    merging = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=spec, merge_expert_lora_on_save=True)
    base, adapter, on_save, streamed = (tmp_path / name for name in ("base", "adapter", "on_save", "streamed"))
    save_ep_gathered_checkpoint(save_context(model, plain, has_ep_layers=True), str(base))
    model.config._name_or_path = str(base)
    save_expert_lora_adapters(save_context(model, plain, has_ep_layers=True, has_expert_lora=True), str(adapter))
    save_ep_gathered_checkpoint(save_context(model, merging, has_ep_layers=True, has_expert_lora=True), str(on_save))
    merge_peft_adapter(str(adapter), str(streamed), verbose=False)

    assert text_export_problems(base) == []
    unfolded, folded = safetensors_state_dict(base), safetensors_state_dict(on_save)
    assert folded.keys() == safetensors_state_dict(streamed).keys() == unfolded.keys()
    assert not [
        key for key, tensor in folded.items() if not torch.equal(safetensors_state_dict(streamed)[key], tensor)
    ]
    moved = {key for key, tensor in folded.items() if not torch.equal(tensor, unfolded[key])}
    banks = {f"{path}.experts.{name}" for path, _ in named_ep_layers(model) for name in ("gate_up_proj", "down_proj")}
    assert moved == banks
    for path, layer in named_ep_layers(model):
        for name in ("gate_up_proj", "down_proj"):
            lora_a, lora_b = getattr(layer, f"{name}_lora_A"), getattr(layer, f"{name}_lora_B")
            delta = (lora_a.float() @ lora_b.float()).transpose(1, 2) * layer.expert_lora_scaling
            key = f"{path}.experts.{name}"
            torch.testing.assert_close(
                folded[key].float(), (unfolded[key].float() + delta).bfloat16().float(), rtol=BF16_STEP, atol=1e-6
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
