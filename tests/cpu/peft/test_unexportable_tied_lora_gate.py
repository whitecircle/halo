#!/usr/bin/env python
"""Beside native expert LoRA, the tied embedding gate refuses a LoRA on either half and requires a merged save
for a full copy of either half, one copy both halves share (PEFT's ``ensure_weight_tying``) included. An adapter off the
pair, an untied base and a run with no expert LoRA also pass."""

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE, model_has_expert_lora
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.models.peft_adapters import adapted_tied_embeddings, copy_sharing_tied_embeddings
from halo.trainers.parallelism.adapter_rules import reject_unexportable_tied_embedding_lora
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, tiny_family_model

SPEC = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
FAMILIES = ("lfm2_moe", "gemma4_text")
LORA_ON_A_HALF = {"head": {"target_modules": ["q_proj", "lm_head"]}, "embedding": {"target_modules": ["embed_tokens"]}}
FULL_HEAD_COPY = {"target_modules": ["q_proj"], "modules_to_save": ["lm_head"]}
FULL_EMBEDDING_COPY = {"target_modules": ["q_proj"], "modules_to_save": ["embed_tokens"]}
ATTENTION_ONLY = {"target_modules": ["q_proj"]}
# PEFT moves a listed head onto the embedding and gives the head that one copy.
SHARED_COPY = {
    half: {"target_modules": ["q_proj"], "modules_to_save": [half], "ensure_weight_tying": True}
    for half in ("embed_tokens", "lm_head")
}


def _adapted(family: str, *, tied: bool, adapter: dict) -> torch.nn.Module:
    """``family``'s tiny model with native expert LoRA under one-rank EP and ``adapter`` wrapped over it."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"tie_word_embeddings": tied})
    shared = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert shared is tied, f"premise: the pair is {'tied' if tied else 'untied'}"
    model = apply_ep_layers(model, single_process_ep_config(expert_lora=SPEC))
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", **adapter))
    assert model_has_expert_lora(peft_model), "premise: the run trains native expert LoRA"
    return peft_model


@pytest.mark.parametrize("half", sorted(LORA_ON_A_HALF))
@pytest.mark.parametrize("family", FAMILIES)
def test_a_lora_on_a_tied_half_beside_expert_lora_is_refused(family, half):
    model = _adapted(family, tied=True, adapter=LORA_ON_A_HALF[half])

    with pytest.raises(ValueError, match="no tool can export") as refusal:
        reject_unexportable_tied_embedding_lora(model, merge_expert_lora_on_save=False)
    assert "lora_modules_to_save with merge_expert_lora_on_save: true" in str(refusal.value), refusal.value


@pytest.mark.parametrize("adapter", [FULL_HEAD_COPY, FULL_EMBEDDING_COPY], ids=["head", "embedding"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_tied_copy_beside_expert_lora_requires_a_merged_save(family, adapter):
    model = _adapted(family, tied=True, adapter=adapter)
    (module_name,) = adapter["modules_to_save"]

    with pytest.raises(ValueError, match="merge_expert_lora_on_save: true") as refusal:
        reject_unexportable_tied_embedding_lora(model, merge_expert_lora_on_save=False)
    assert f"remove {module_name} from lora_modules_to_save" in str(refusal.value)


@pytest.mark.parametrize("half", sorted(SHARED_COPY))
@pytest.mark.parametrize("family", FAMILIES)
def test_one_copy_both_halves_share_beside_expert_lora_requires_a_merged_save(family, half):
    model = _adapted(family, tied=True, adapter=SHARED_COPY[half])
    assert not adapted_tied_embeddings(model), "premise: both halves compute with one weight"
    assert sorted(copy_sharing_tied_embeddings(model).values()) == ["input embedding", "output head"]

    with pytest.raises(ValueError, match="ensure_weight_tying") as refusal:
        reject_unexportable_tied_embedding_lora(model, merge_expert_lora_on_save=False)
    message = str(refusal.value)
    assert "Set merge_expert_lora_on_save: true" in message, message
    assert "leave both halves out of the LoraConfig's modules_to_save" in message, message


@pytest.mark.parametrize(
    ("tied", "adapter", "merge_expert_lora_on_save"),
    [
        (False, LORA_ON_A_HALF["head"], False),
        (False, LORA_ON_A_HALF["embedding"], False),
        (False, FULL_HEAD_COPY, False),
        (True, FULL_HEAD_COPY, True),
        (True, FULL_EMBEDDING_COPY, True),
        (True, SHARED_COPY["embed_tokens"], True),
        (True, ATTENTION_ONLY, False),
    ],
    ids=[
        "untied-head-lora",
        "untied-embedding-lora",
        "untied-full-head-copy",
        "tied-full-head-copy",
        "tied-full-embedding-copy",
        "tied-shared-copy",
        "tied-attention-only",
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_an_exportable_expert_lora_run_passes(family, tied, adapter, merge_expert_lora_on_save):
    model = _adapted(family, tied=tied, adapter=adapter)
    reject_unexportable_tied_embedding_lora(model, merge_expert_lora_on_save=merge_expert_lora_on_save)


@pytest.mark.parametrize(
    "adapter",
    [{"target_modules": ["lm_head"]}, FULL_HEAD_COPY, SHARED_COPY["embed_tokens"]],
    ids=["lora", "copy", "shared_copy"],
)
def test_a_tied_head_adapter_without_expert_lora_is_left_to_the_other_gates(adapter):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILY, overrides={"tie_word_embeddings": True})
    head = model.get_output_embeddings()
    assert head is not None and model.get_input_embeddings().weight is head.weight, "premise: the head is tied"
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, **adapter))

    reject_unexportable_tied_embedding_lora(peft_model, merge_expert_lora_on_save=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
