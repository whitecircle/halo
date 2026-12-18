#!/usr/bin/env python
"""Qwen4's spellings belong to Flash-Next's family spec and its sparse block to Flash-Next's EP layer, so the EP layer,
the family patches, the MTP refusal and pipeline parallelism reach transformers' Qwen4 classes as they reach
Flash-Next's."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_moe_modeling
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, Qwen4MoeForConditionalGeneration

from halo.distributed.pipeline_parallel.families import QWEN4_EXP_PP, resolve_pp_spec
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel import loader
from halo.models.external_tables import named_external_tables
from halo.models.families.qwen4_exp.forwards import verify_qwen4_exp_patched
from halo.models.families.qwen4_exp.ngram_table import HostNGramTable
from halo.models.families.qwen4_exp.releases import FLASH_NEXT_CLASS_SETS, QWEN4_MOE_CLASSES
from halo.models.moe.family_specs import QWEN4_EXP, find_moe_family_spec, find_moe_family_spec_for_config
from halo.models.mtp.spec import require_mtp_head_spec
from tests.common.parallelism import make_parallelism_config
from tests.common.qwen4_moe import qwen4_moe_tiny_config
from tests.common.rosters import ep_layer_class_by_model_type


def test_the_family_spec_names_every_class_set():
    assert {t for classes in FLASH_NEXT_CLASS_SETS for t in classes.model_types} == set(QWEN4_EXP.model_types)


@pytest.mark.parametrize("model_type", QWEN4_MOE_CLASSES.model_types)
def test_every_qwen4_spelling_resolves_to_flash_nexts_family(model_type):
    assert find_moe_family_spec(model_type) is QWEN4_EXP
    assert ep_layer_class_by_model_type()[model_type] is ep_layer_class_by_model_type()["qwen4_exp"]


def test_the_ep_layer_claims_both_sparse_blocks():
    blocks = (qwen4_exp_modeling.Qwen4ExpTextSparseMoeBlock, qwen4_moe_modeling.Qwen4MoeTextSparseMoeBlock)
    assert set(ep_layer_class_by_model_type()["qwen4_exp"].HF_MODULE_NAMES) == {block.__name__ for block in blocks}


def test_pipeline_parallelism_takes_both_backbones_on_flash_nexts_spec():
    """Every class set's backbone resolves to Flash-Next's PP spec, whose stream forward is class-agnostic."""
    assert set(QWEN4_EXP_PP.hf_module_names) == {classes.model.__name__ for classes in FLASH_NEXT_CLASS_SETS}
    config = qwen4_moe_tiny_config()
    apply_family_patches(config, "sdpa")
    backbone = AutoModelForCausalLM.from_config(config.text_config)
    reject_unsupported_pp_structure(backbone)
    assert resolve_pp_spec(backbone.model) is QWEN4_EXP_PP


def test_the_composite_and_its_text_tower_resolve_to_the_family():
    config = qwen4_moe_tiny_config()
    assert find_moe_family_spec_for_config(config) is QWEN4_EXP
    assert find_moe_family_spec_for_config(config.text_config) is QWEN4_EXP


@pytest.mark.parametrize("auto_class", [AutoModelForCausalLM, AutoModelForImageTextToText], ids=["text", "composite"])
def test_the_family_patches_shape_a_qwen4_build(auto_class):
    config = qwen4_moe_tiny_config()
    apply_family_patches(config, "sdpa")
    model = auto_class.from_config(config)
    verify_qwen4_exp_patched(model)
    assert sum(isinstance(module, HostNGramTable) for module in model.modules()) == 1


def test_a_qwen4_build_without_the_patches_is_refused():
    with pytest.raises(RuntimeError, match="apply_family_patches"):
        verify_qwen4_exp_patched(AutoModelForCausalLM.from_config(qwen4_moe_tiny_config()))


@pytest.mark.parametrize("text_only", [False, True], ids=["composite", "text"])
def test_mtp_refuses_qwen4_with_flash_nexts_reason(text_only):
    config = qwen4_moe_tiny_config()
    with pytest.raises(ValueError, match="hyper-connection streams"):
        require_mtp_head_spec(config.text_config if text_only else config)


@pytest.fixture(scope="module")
def composite_checkpoint(tmp_path_factory) -> str:
    """The release's layout: a composite with its vision tower and the n-gram table in shards."""
    directory = tmp_path_factory.mktemp("qwen4_moe")
    torch.manual_seed(0)
    Qwen4MoeForConditionalGeneration(qwen4_moe_tiny_config()).save_pretrained(directory)
    return str(directory)


def _policy_load(directory: str, monkeypatch, *, text_only_model: bool):
    """The policy load as a training script runs it, on CPU; the checkpoint ships no tokenizer."""
    monkeypatch.setattr(loader, "get_local_rank", lambda: "cpu")
    monkeypatch.setattr(loader, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: MagicMock()))
    model, _ = loader.load_distributed_model(
        directory,
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        dtype=torch.float32,
        trust_remote_code=False,
        text_only_model=text_only_model,
    )
    return model


def test_the_policy_load_builds_the_text_tower_from_the_composite(composite_checkpoint, monkeypatch):
    model = _policy_load(composite_checkpoint, monkeypatch, text_only_model=True)
    assert type(model).__name__ == "Qwen4MoeForCausalLM" and model.config.model_type == "qwen4_moe_text"
    [(_, table)] = named_external_tables(model)
    assert table.is_attached and table.files.directory == composite_checkpoint


def test_the_policy_load_takes_the_composite_with_its_table(composite_checkpoint, monkeypatch):
    model = _policy_load(composite_checkpoint, monkeypatch, text_only_model=False)
    assert type(model) is Qwen4MoeForConditionalGeneration and model.config.model_type == "qwen4_moe"
    [(_, table)] = named_external_tables(model)
    assert table.is_attached and table.files.directory == composite_checkpoint


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
