#!/usr/bin/env python
"""Qwen4 on transformers' own ``qwen4_moe`` classes, a renamed copy of the Qwen3.8-Flash-Next ones: each family patch
installs on that class set as on Flash-Next's, the functions both share are one body, the Auto classes resolve as
Flash-Next's do, and only the text tower trains."""

import inspect
import json

import pytest
import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_moe_modeling
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig,
    Qwen4MoeTextModel,
    Qwen4MoeVisionModel,
)
from transformers.conversion_mapping import get_checkpoint_conversion_mapping

from halo.model_loading.liger import dispatch
from halo.model_loading.model_preparation import (
    apply_family_patches,
    apply_run_model_policies,
    resolve_auto_model_class,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer_subfolder_kwargs
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.families.qwen4_exp import releases
from halo.models.families.qwen4_exp.forwards import document_forwards_installed, verify_qwen4_exp_patched
from halo.models.families.qwen4_exp.gated_residual import gated_residual_layouts
from halo.models.families.qwen4_exp.ngram_table import HostNGramTable
from halo.models.families.qwen4_exp.releases import (
    QWEN4_EXP_CLASSES,
    QWEN4_MOE_CLASSES,
    find_flash_next_classes,
    reject_qwen4_composite_training,
)
from halo.models.families.qwen4_exp.sparse_attention import qsa_layouts
from tests.common.models import QWEN3_0_6B, TINY_QWEN4_EXP_CONFIG, TINY_QWEN4_EXP_VISION_CONFIG
from tests.common.qwen4_moe import qwen4_moe_tiny_config
from tests.common.tokenizers import load_cached_tokenizer

# The module-level functions the toolkit's forwards call from Flash-Next's module on either class set.
_SHARED_FUNCTIONS = ("apply_rotary_pos_emb", "apply_mask_to_padding_states", "select_topk_indices")


def _flash_next_config():
    return qwen4_exp_modeling.Qwen4ExpConfig(
        text_config=dict(TINY_QWEN4_EXP_CONFIG), vision_config=dict(TINY_QWEN4_EXP_VISION_CONFIG)
    )


def test_each_class_set_is_its_modules_own():
    assert QWEN4_MOE_CLASSES.model_types == ("qwen4_moe", "qwen4_moe_text")
    assert QWEN4_EXP_CLASSES.model_types == ("qwen4_exp", "qwen4_exp_text")
    assert QWEN4_MOE_CLASSES.model is Qwen4MoeTextModel and QWEN4_MOE_CLASSES.vision is Qwen4MoeVisionModel
    for field in ("model", "layer", "attention", "indexer", "ple", "ngram_embedding", "gated_residual"):
        moe, exp = getattr(QWEN4_MOE_CLASSES, field), getattr(QWEN4_EXP_CLASSES, field)
        assert moe.__module__ == qwen4_moe_modeling.__name__ and exp.__module__ == qwen4_exp_modeling.__name__
        assert not issubclass(moe, exp), f"premise: transformers generates {moe.__name__} as a copy, not a subclass"


@pytest.mark.parametrize("name", _SHARED_FUNCTIONS)
def test_the_functions_the_forwards_share_are_one_body(name):
    """The toolkit calls Flash-Next's copy for either class set; a release that changes Qwen4's alone fails here."""
    exp, moe = getattr(qwen4_exp_modeling, name), getattr(qwen4_moe_modeling, name)
    assert inspect.getsource(exp) == inspect.getsource(moe)


def test_a_config_finds_its_own_class_set():
    config = qwen4_moe_tiny_config()
    assert find_flash_next_classes(config) is QWEN4_MOE_CLASSES
    assert find_flash_next_classes(config.text_config) is QWEN4_MOE_CLASSES
    assert find_flash_next_classes(_flash_next_config()) is QWEN4_EXP_CLASSES
    assert find_flash_next_classes(AutoConfig.for_model("qwen3_next")) is None


def test_the_released_spellings_build_transformers_classes(tmp_path):
    released = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {**TINY_QWEN4_EXP_CONFIG, "model_type": "qwen4_moe_text"},
        "vision_config": {**TINY_QWEN4_EXP_VISION_CONFIG, "model_type": "qwen4_moe_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(released))
    config = AutoConfig.from_pretrained(tmp_path)
    assert type(config) is Qwen4MoeConfig and type(config.text_config) is Qwen4MoeTextConfig
    assert config.text_config.layer_types == ["linear_attention"] * 3 + ["indexed_attention"]


def test_the_composite_resolves_as_flash_nexts_does():
    config = qwen4_moe_tiny_config()
    assert resolve_auto_model_class(config) is AutoModelForImageTextToText
    assert resolve_auto_model_class(config, text_only=True) is AutoModelForCausalLM
    assert resolve_auto_model_class(config.text_config, text_only=True) is AutoModelForCausalLM
    text = AutoModelForCausalLM.from_config(config)
    assert type(text) is Qwen4MoeForCausalLM and type(text.config) is Qwen4MoeTextConfig
    composite = AutoModelForImageTextToText.from_config(config)
    assert type(composite) is Qwen4MoeForConditionalGeneration
    assert type(composite.model.language_model) is Qwen4MoeTextModel


def test_the_text_tower_reads_flash_nexts_conversion_entries():
    spelled = [
        [(entry.source_patterns, entry.target_patterns) for entry in get_checkpoint_conversion_mapping(model_type)]
        for model_type in ("qwen4_exp_text", "qwen4_moe_text")
    ]
    assert spelled[0] == spelled[1] and spelled[0]


def test_the_text_tower_takes_flash_nexts_liger_roles_on_its_own_classes():
    moe, exp = (dispatch._resolve_applier(t, None)[1].spec for t in ("qwen4_moe_text", "qwen4_exp_text"))
    assert moe.modeling_module == qwen4_moe_modeling.__name__ and moe.causal_lm == ("Qwen4MoeForCausalLM",)
    renamed = ("model_types", "modeling_module", "causal_lm")
    assert {f: v for f, v in vars(moe).items() if f not in renamed} == {
        f: v for f, v in vars(exp).items() if f not in renamed
    }


@pytest.mark.parametrize("auto_class", [AutoModelForCausalLM, AutoModelForImageTextToText], ids=["text", "composite"])
def test_the_patches_install_on_qwen4s_class_set_and_shape_its_build(auto_class):
    config = qwen4_moe_tiny_config()
    apply_family_patches(config, "sdpa")
    assert document_forwards_installed(QWEN4_MOE_CLASSES.model)
    model = auto_class.from_config(config)
    verify_qwen4_exp_patched(model)
    assert sum(isinstance(module, HostNGramTable) for module in model.modules()) == 1
    # The kernel warmups scan both class sets, so a Qwen4 build compiles its kernels at load.
    assert qsa_layouts(model) and gated_residual_layouts(model)


def test_flash_nexts_patches_leave_qwen4s_classes_stock_and_the_verifier_names_them(monkeypatch):
    """Negative control: Qwen4's model forward as transformers ships it, Flash-Next's set patched."""
    monkeypatch.setattr(QWEN4_MOE_CLASSES.model, "forward", inspect.unwrap(QWEN4_MOE_CLASSES.model.forward))
    apply_family_patches(_flash_next_config(), "sdpa")
    assert document_forwards_installed(QWEN4_EXP_CLASSES.model)
    assert not document_forwards_installed(QWEN4_MOE_CLASSES.model)
    config = qwen4_moe_tiny_config()
    with pytest.raises(RuntimeError, match="forwards are transformers' own"):
        verify_qwen4_exp_patched(AutoModelForCausalLM.from_config(config.text_config))


def test_the_composite_is_refused_for_training_and_the_text_tower_is_not(monkeypatch):
    """The policy load refuses the composite; the run policies every load takes, a frozen copy's included, do not."""
    config = qwen4_moe_tiny_config()
    apply_family_patches(config, "sdpa")
    composite = AutoModelForImageTextToText.from_config(config)
    with pytest.raises(ValueError, match="text_only_model: true"):
        reject_qwen4_composite_training(composite)
    apply_run_model_policies(
        composite, composite.config, sinks_policy=SinksPolicy.NEUTRALIZED, attn_implementation="sdpa"
    )
    reject_qwen4_composite_training(AutoModelForCausalLM.from_config(config))
    reject_qwen4_composite_training(qwen4_exp_modeling.Qwen4ExpForConditionalGeneration(_flash_next_config()))
    monkeypatch.setattr(releases, "COMPOSITE_TRAINING_REFUSAL", None)
    reject_qwen4_composite_training(composite)


@pytest.mark.parametrize("flash_next", [False, True], ids=["qwen4", "flash_next"])
def test_a_quantized_family_config_is_refused_before_any_patch(flash_next):
    """The host table attach takes stored codes without their scales on either class set."""
    config = _flash_next_config() if flash_next else qwen4_moe_tiny_config()
    object.__setattr__(config, "quantization_config", {"quant_method": "fp8", "weight_block_size": [128, 128]})
    with pytest.raises(ValueError, match="Train from the BF16 release"):
        apply_family_patches(config, "sdpa")
    releases.reject_quantized_flash_next(qwen4_moe_tiny_config())


def test_a_tokenizer_subfolder_loads_what_the_subfolder_holds(tmp_path):
    """A local checkpoint stands in for the Hub snapshot; the offline Hub form is the real-checkpoint row's."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.save_pretrained(tmp_path / "tokenizer-compat")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    assert resolve_tokenizer_subfolder_kwargs(None) == {}
    from_subfolder = AutoTokenizer.from_pretrained(tmp_path, **resolve_tokenizer_subfolder_kwargs("tokenizer-compat"))
    text = "Qwen4 <think> reads\n\n this"
    assert from_subfolder(text)["input_ids"] == tokenizer(text)["input_ids"]
    assert from_subfolder.chat_template == tokenizer.chat_template


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
