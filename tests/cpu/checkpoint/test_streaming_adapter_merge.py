#!/usr/bin/env python
"""The streaming adapter merge reproduces the in-memory merge and the weight push tensor for tensor: one fold, rounded
by position, for linear and DoRA adapters (dense and composite bases, and ones whose hub layout respells the module tree), the gather's
merge-on-save fold for native expert LoRA on every expert layout, and the run's trained router balancing biases in
their native slots. A refusal leaves no output."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
from pathlib import Path

import pytest
import torch
from accelerate import cpu_offload
from accelerate.utils import align_module_device
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    MuseSparkForConditionalGeneration,
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from halo.checkpoint.adapters import EXPERT_LORA_PEFT_TYPE, is_expert_lora_key
from halo.checkpoint.format import (
    ADAPTER_SAFETENSORS_FILE,
    MERGED_ADAPTER_CONFIG_DIR,
    ROUTER_BALANCING_BIASES_FILE,
    TRAINING_PROVENANCE_FILE,
)
from halo.checkpoint.parallel.adapters import save_expert_lora_adapters, save_peft_adapters
from halo.checkpoint.parallel.ep import save_ep_gathered_checkpoint
from halo.checkpoint.sidecars import PROVENANCE_GPT_OSS_SINKS
from halo.checkpoint.tools import adapter_merge, adapter_stream_merge
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.checkpoint.tools.adapter_stream_merge import _FUSED_GATE_UP_KINDS, _required_attrs
from halo.distributed.context_parallel.model_rules import SUPPORTED_ATTN_IMPLEMENTATIONS
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError
from halo.model_loading.parallel import ep as ep_lazy_loader
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.lazy_plan import lazy_load_blocker
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy, is_sink_key, neutralized_sink_value
from halo.models.introspection.unwrapping import PEFT_BASE_MODEL_PREFIX
from halo.models.moe.balancing import is_balancing_state_key
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.adapters import randomize_adapters
from tests.common.checkpoint_io import safetensors_state_dict, save_context
from tests.common.cp_model import one_rank_cp
from tests.common.inkling2 import TINY_INKLING2_TEXT, write_tiny_inkling2_release
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG, TINY_QWEN3_CONFIG, TINY_QWEN35_CONFIG
from tests.common.muse_spark_release import EXPERTS_KEY, TINY_MUSE_SPARK_PACKED_LAYERS, write_tiny_muse_spark_release
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    tiny_family_model,
    word_level_tokenizer,
)
from tests.common.weight_sync import pushed_values

# One family per expert layout: interleaved fused with biases, per-expert separate, fused, per-expert renamed.
_EXPERT_FAMILIES = ("gpt_oss", "qwen3_moe", "qwen3_5_moe_text", "laguna", "cohere2_moe")
_PROJECTIONS = {"all": None, "down only": frozenset({"down"}), "gate only": frozenset({"gate"})}
# The tiny families whose hub layout respells an expert layer's module path.
_HUB_RESPELLED_EXPERT_FAMILIES = (
    "deepseek_v4",
    "inkling_mm_model",
    "mistral3",
    "nemotron_h",
    "nemotron_h_omni",
    "step3p7",
)


def _assert_same_checkpoint(streamed: Path, reference: Path, *, changed: set[str] | None = None) -> None:
    got, want = safetensors_state_dict(streamed), safetensors_state_dict(reference)
    assert set(got) == set(want), f"key sets differ: {sorted(set(got) ^ set(want))[:6]}"
    for key, tensor in want.items():
        assert got[key].dtype == tensor.dtype, f"{key}: {got[key].dtype} vs {tensor.dtype}"
        assert torch.equal(got[key], tensor), f"{key} differs from the in-memory merge"
    if changed is not None:
        base = safetensors_state_dict(streamed.parent / "base")
        moved = {key for key in got if not torch.equal(got[key], base[key])}
        assert changed <= moved, f"premise: the adapter moves {sorted(changed - moved)[:4]}"


def _randomize_lora_b(model, std: float = 0.3) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name or "lora_magnitude" in name:
                param.normal_(std=std) if param.dim() > 1 else param.add_(torch.randn_like(param) * std)


def _dense_base(base_dir: Path, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    # Biased projections, so a LoRA bias has a base bias to fold into.
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "num_hidden_layers": 3, "vocab_size": 96, "attention_bias": True})
    Qwen3ForCausalLM(config).to(dtype).save_pretrained(base_dir)


def _save_peft_adapter(model_cls, base_dir: Path, adapter_dir: Path, dtype: torch.dtype, **lora) -> set[str]:
    """A randomized adapter over ``base_dir``; returns the weight keys it targets."""
    model = model_cls.from_pretrained(base_dir, dtype=dtype)
    config = LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", **{"target_modules": ["q_proj", "v_proj"], **lora})
    peft_model = get_peft_model(model, config)
    _randomize_lora_b(peft_model)
    peft_model.save_pretrained(adapter_dir)
    word_level_tokenizer(("hello", "world")).save_pretrained(adapter_dir)
    return {
        name.removeprefix("base_model.model.").replace(".base_layer", "")
        for name, _ in peft_model.named_parameters()
        if "base_layer.weight" in name
    }


def _merge_both(adapter_dir: Path, tmp_path: Path, dtype: torch.dtype) -> tuple[Path, Path]:
    streamed, reference = tmp_path / "streamed", tmp_path / "reference"
    merge_peft_adapter(str(adapter_dir), str(streamed), dtype=dtype, streaming=True, verbose=False)
    merge_peft_adapter(str(adapter_dir), str(reference), dtype=dtype, verbose=False)
    return streamed, reference


@pytest.mark.parametrize(
    ("dtype", "lora"),
    [
        pytest.param(torch.float32, {}, id="plain-fp32"),
        pytest.param(torch.bfloat16, {}, id="plain-bf16"),
        pytest.param(torch.bfloat16, {"use_dora": True}, id="dora-bf16"),
        pytest.param(
            torch.float32,
            {"use_rslora": True, "alpha_pattern": {"v_proj": 32}, "rank_pattern": {"q_proj": 2}},
            id="rslora-patterns-fp32",
        ),
        pytest.param(torch.float32, {"lora_bias": True}, id="lora-bias-fp32"),
    ],
)
def test_a_dense_linear_merge_equals_the_in_memory_merge(tmp_path, dtype, lora):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, dtype)
    targets = _save_peft_adapter(Qwen3ForCausalLM, base, adapter, dtype, **lora)
    streamed, reference = _merge_both(adapter, tmp_path, dtype)

    _assert_same_checkpoint(streamed, reference, changed={f"{key}" for key in targets})
    assert (streamed / MERGED_ADAPTER_CONFIG_DIR / "adapter_config.json").is_file()


@pytest.mark.parametrize("lora", [{}, {"use_dora": True}, {"lora_bias": True}], ids=["lora", "dora", "lora_bias"])
def test_a_push_serves_the_weights_both_merges_write(tmp_path, lora):
    """The push names each weight off the live module tree and the streaming merge off the adapter file, and the run
    holds its adapters in bf16 where the merges load them in fp32."""
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.bfloat16)
    config = LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], **lora)
    model = Qwen3ForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    peft_model = get_peft_model(model, config, autocast_adapter_dtype=False)
    _randomize_lora_b(peft_model, std=1e-3)
    peft_model.save_pretrained(adapter)
    word_level_tokenizer(("hello", "world")).save_pretrained(adapter)

    pushed = pushed_values(peft_model)

    stored = safetensors_state_dict(base)
    assert any(not torch.equal(pushed[key], stored[key]) for key in stored), "premise: the push moves weights"
    for merged in _merge_both(adapter, tmp_path, torch.bfloat16):
        exported = safetensors_state_dict(merged)
        assert not [key for key in stored if not torch.equal(pushed[key], exported[key])], merged.name


def test_no_merge_writes_a_checkpoint_without_a_trained_bias(tmp_path):
    """A LoRA bias on a base layer that holds none has no tensor to fold into."""
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "vocab_size": 96, "attention_bias": False})
    Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.bfloat16, lora_bias=True)
    for streaming, refusal in ((True, ValueError), (False, RuntimeError)):
        out = tmp_path / f"streaming-{streaming}"
        with pytest.raises(refusal, match="bias"):
            merge_peft_adapter(str(adapter), str(out), dtype=torch.bfloat16, streaming=streaming, verbose=False)
        assert not out.exists()


class _Bank(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = torch.nn.Parameter(torch.randn(4, 16, 32))
        self.down_proj = torch.nn.Parameter(torch.randn(4, 32, 16))


@pytest.mark.parametrize(
    ("build", "config"),
    [
        (lambda: torch.nn.MultiheadAttention(16, 2), {"target_modules": ["0"]}),
        (_Bank, {"target_modules": [], "target_parameters": ["0.up_proj", "0.down_proj"]}),
    ],
    ids=["multihead_attention", "two_wrapped_parameters"],
)
def test_the_in_memory_merge_folds_nested_tuner_layers_once(build, config):
    """PEFT's MultiheadAttention holds a LoRA layer whose delta its own merge adds; nested parameter wrappers each hold
    one of their own."""
    torch.manual_seed(0)
    model = get_peft_model(torch.nn.Sequential(build()), LoraConfig(r=4, lora_alpha=8, **config))
    randomize_adapters(model, std=0.1)
    expected = copy.deepcopy(model).merge_and_unload().state_dict()

    adapter_merge._merge_lora_layers(model)
    merged = model.merge_and_unload().state_dict()

    assert merged.keys() == expected.keys()
    wrong = [name for name, value in merged.items() if not torch.allclose(value, expected[name], rtol=0, atol=1e-6)]
    assert not wrong, f"{wrong} differ from PEFT's merge"


@pytest.mark.parametrize(
    ("build", "config"),
    [
        (lambda: torch.nn.Linear(16, 32), {"target_modules": ["0"]}),
        (_Bank, {"target_modules": [], "target_parameters": ["0.up_proj", "0.down_proj"]}),
    ],
    ids=["linear", "two_wrapped_parameters"],
)
def test_the_in_memory_merge_reaches_an_offloaded_base(build, config):
    """Under ``--device_map auto`` the weights live in accelerate's offload map, beside a ``meta`` placeholder."""
    torch.manual_seed(0)
    model = get_peft_model(torch.nn.Sequential(build()), LoraConfig(r=4, lora_alpha=8, **config))
    randomize_adapters(model, std=0.1)
    offloaded = cpu_offload(copy.deepcopy(model), execution_device=torch.device("cpu"))
    assert all(param.is_meta for param in offloaded.parameters()), "premise: the base is offloaded"

    for peft_model in (model, offloaded):
        adapter_merge._merge_lora_layers(peft_model)
    expected = model.merge_and_unload()[0].state_dict()
    held = offloaded.merge_and_unload()[0]._hf_hook.weights_map

    wrong = [name for name, value in expected.items() if not torch.equal(held[name], value)]
    assert expected and not wrong, f"{wrong} were not merged where the offload hook holds them"


def test_a_dora_merge_onto_an_offloaded_base_equals_the_one_in_memory(tmp_path, monkeypatch):
    """PEFT's load upcasts the magnitude, offloaded or not, and with it the norm the merge scales each row by."""
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.bfloat16)
    config = LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], use_dora=True)
    model = Qwen3ForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    peft_model = get_peft_model(model, config, autocast_adapter_dtype=False)
    _randomize_lora_b(peft_model, std=1e-3)
    peft_model.save_pretrained(adapter)
    load = PeftModel.from_pretrained

    def merged(offload: bool) -> torch.nn.Module:
        def load_adapter(model, model_id, **kwargs):
            loaded = load(model, model_id, **kwargs)
            return cpu_offload(loaded, execution_device=torch.device("cpu")) if offload else loaded

        monkeypatch.setattr(PeftModel, "from_pretrained", load_adapter)
        peft_model = adapter_merge.apply_adapter(
            str(adapter),
            Qwen3ForCausalLM.from_pretrained(base, dtype=torch.bfloat16),
            adapter_processor=None,
            base_processor=None,
            log=lambda message: None,
        )
        adapter_merge._merge_lora_layers(peft_model)
        return peft_model.merge_and_unload()

    expected, offloaded = merged(offload=False), merged(offload=True)

    stored = safetensors_state_dict(base)
    folded = [name for name, _ in expected.named_parameters() if name.endswith(("q_proj.weight", "v_proj.weight"))]
    assert folded and not any(torch.equal(expected.get_parameter(name), stored[name]) for name in folded)
    for name in folded:
        module = offloaded.get_submodule(name.removesuffix(".weight"))
        assert module.weight.is_meta, f"premise: {name} is offloaded"
        with align_module_device(module):
            assert torch.equal(module.weight, expected.get_parameter(name)), name


def test_a_merge_leaves_the_untargeted_tensors_as_the_base_stored_them(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.bfloat16)
    targets = _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.bfloat16)
    streamed = tmp_path / "streamed"
    merge_peft_adapter(str(adapter), str(streamed), streaming=True, verbose=False)

    original, merged = safetensors_state_dict(base), safetensors_state_dict(streamed)
    assert targets and not any(torch.equal(merged[key], original[key]) for key in targets)
    assert all(torch.equal(merged[key], original[key]) for key in original if key not in targets)


def _composite_base(base_dir: Path) -> Qwen3_5Config:
    torch.manual_seed(0)
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2}
    config = Qwen3_5Config(
        text_config={**TINY_QWEN35_CONFIG, "tie_word_embeddings": False},
        vision_config={**vision, "out_hidden_size": TINY_QWEN35_CONFIG["hidden_size"]},
    )
    Qwen3_5ForConditionalGeneration(config).save_pretrained(base_dir)
    word_level_tokenizer(("hello", "world")).save_pretrained(base_dir)
    return config


def test_a_composite_base_merge_equals_the_in_memory_merge(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _composite_base(base)
    targets = _save_peft_adapter(
        Qwen3_5ForConditionalGeneration, base, adapter, torch.float32, target_modules=["q_proj", "o_proj"]
    )
    assert any(".language_model." in key for key in targets), "premise: the adapter addresses the wrapper's tree"
    streamed, reference = _merge_both(adapter, tmp_path, torch.float32)

    _assert_same_checkpoint(streamed, reference, changed=targets)


def test_a_text_only_model_adapter_over_a_multimodal_base_is_refused(tmp_path):
    """A text_only_model run trains the composite's text class, whose module paths the multimodal base stores under
    its language model: no stored key is the adapter's own."""
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    text_only = Qwen3_5ForCausalLM(_composite_base(base).text_config)
    text_only.name_or_path = str(base)  # as the text_only_model load leaves it, where get_peft_model reads the path
    peft_model = get_peft_model(
        text_only, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    )
    _randomize_lora_b(peft_model)
    peft_model.save_pretrained(adapter)
    targets = sorted(
        name.removeprefix(PEFT_BASE_MODEL_PREFIX).replace(".base_layer", "")
        for name, _ in peft_model.named_parameters()
        if "base_layer.weight" in name
    )
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=f"rewrites {len(targets)} tensor\\(s\\) the base") as refusal:
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert repr(targets[0]) in str(refusal.value), str(refusal.value)
    assert not out.exists(), "a refused merge left an output directory behind"


@pytest.mark.parametrize(
    ("family", "target_modules"),
    [
        # The hub spells the KDA forget gate's projections without their ``forget_gate`` level, q_proj as the tree does.
        ("glm5_next", ["q_proj", "f_a_proj", "f_b_proj"]),
        # The hub's root is ``backbone``, the tree's ``model``.
        ("nemotron_h", ["q_proj", "in_proj"]),
        # The hub's ``attn.wq_a`` is the tree's ``self_attn.q_a_proj``.
        ("deepseek_v4", ["q_a_proj", "o_b_proj"]),
    ],
)
def test_a_module_the_base_stores_under_another_name_folds_into_that_key(tmp_path, family, target_modules):
    torch.manual_seed(0)
    tiny = TINY_MOE_FAMILIES[family]
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    tiny_family_model(tiny).save_pretrained(base)
    targets = _save_peft_adapter(tiny.load_class, base, adapter, torch.float32, target_modules=target_modules)
    streamed, reference = _merge_both(adapter, tmp_path, torch.float32)

    stored = safetensors_state_dict(base)
    moved = {key for key, tensor in safetensors_state_dict(reference).items() if not torch.equal(tensor, stored[key])}
    assert len(moved) == len(targets), f"premise: the in-memory merge moves every target, got {sorted(moved)}"
    assert moved - targets, "premise: the base stores a target under a key the adapter's module path does not spell"
    _assert_same_checkpoint(streamed, reference, changed=moved)


def _refuse_meta_shells(monkeypatch) -> None:
    """A base class the meta device cannot build from its config, as Ling-3.0's remote code reading the
    ``rope_scaling: null`` its hub config ships."""

    def refuse(*args, **kwargs):
        raise MetaShellBuildError("Could not build a config-only meta-device shell for the probe class.")

    monkeypatch.setattr(adapter_stream_merge, "instantiate_on_meta", refuse)


def test_a_base_the_meta_device_cannot_build_folds_under_the_keys_spelling_each_module_path(tmp_path, monkeypatch):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    targets = _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    _refuse_meta_shells(monkeypatch)
    streamed, reference = _merge_both(adapter, tmp_path, torch.float32)

    _assert_same_checkpoint(streamed, reference, changed=targets)


def test_a_base_the_meta_device_cannot_build_is_refused_where_it_respells_a_module_path(tmp_path, monkeypatch):
    torch.manual_seed(0)
    tiny = TINY_MOE_FAMILIES["glm5_next"]
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    tiny_family_model(tiny).save_pretrained(base)
    _save_peft_adapter(tiny.load_class, base, adapter, torch.float32, target_modules=["f_a_proj"])
    _refuse_meta_shells(monkeypatch)
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="module names off this shell"):
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


def _expert_run(
    tmp_path: Path, family: str, projections, *, neutralize_sinks: bool = False
) -> tuple[Path, Path, Path]:
    """``(base, adapter, merged-on-save reference)`` of a tiny EP family with native expert LoRA. ``neutralize_sinks``
    applies the policy a ``reset_sinks`` run trains under after the base is saved, so the base keeps live sinks."""
    torch.manual_seed(0)
    rank = EXPERT_LORA_RANK_MULTIPLE
    spec = ExpertLoraSpec(r=rank, alpha=2 * rank, **({} if projections is None else {"projections": projections}))
    model = tiny_family_model({**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[family]).to(torch.bfloat16)
    model = apply_ep_layers(model, single_process_ep_config(expert_lora=spec))
    _randomize_lora_b(model)
    plain = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=spec)
    merging = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=spec, merge_expert_lora_on_save=True)
    base, adapter, reference = (tmp_path / name for name in ("base", "adapter", "reference"))
    save_ep_gathered_checkpoint(save_context(model, plain, has_ep_layers=True), str(base))
    model.config._name_or_path = str(base)
    if neutralize_sinks:
        apply_sinks_policy(model, model.config, policy=SinksPolicy.NEUTRALIZED)
    save_expert_lora_adapters(save_context(model, plain, has_ep_layers=True, has_expert_lora=True), str(adapter))
    save_ep_gathered_checkpoint(save_context(model, merging, has_ep_layers=True, has_expert_lora=True), str(reference))
    return base, adapter, reference


@pytest.mark.parametrize("projections", sorted(_PROJECTIONS))
@pytest.mark.parametrize("family", _EXPERT_FAMILIES)
def test_a_native_expert_lora_merge_equals_the_merge_on_save(tmp_path, family, projections):
    base, adapter, reference = _expert_run(tmp_path, family, _PROJECTIONS[projections])
    streamed = tmp_path / "streamed"
    # Automatic: the in-memory merge refuses this adapter.
    merge_peft_adapter(str(adapter), str(streamed), verbose=False)

    moved = {
        key
        for key, tensor in safetensors_state_dict(reference).items()
        if not torch.equal(tensor, safetensors_state_dict(base)[key])
    }
    assert moved and all(".experts." in key for key in moved), f"premise: only expert tensors move, got {moved}"
    _assert_same_checkpoint(streamed, reference, changed=moved)


@pytest.mark.parametrize("cp_size", [1, 2], ids=["no-cp", "cp"])
def test_a_mixed_run_adapter_folds_both_halves(tmp_path, cp_size):
    """The adapter the run's own saver writes: it walks from the PeftModel, so the expert keys carry its prefix, and
    under CP the wrapper's level too."""
    torch.manual_seed(0)
    spec = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
    model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"]).to(torch.bfloat16)
    model = apply_ep_layers(model, single_process_ep_config(expert_lora=spec))
    plain = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=spec)
    shape = {"world_size": cp_size, "gpus_per_node": cp_size, "cp_size": cp_size, "expert_lora": spec}
    run = make_parallelism_config(**shape)
    merging = make_parallelism_config(**shape, merge_expert_lora_on_save=True)
    base, adapter, reference, streamed = (tmp_path / name for name in ("base", "adapter", "reference", "streamed"))
    save_ep_gathered_checkpoint(save_context(model, plain, has_ep_layers=True), str(base))
    model.name_or_path = str(base)  # as from_pretrained leaves it, where get_peft_model reads the base's path
    if run.is_cp_mode:
        model.config._attn_implementation = SUPPORTED_ATTN_IMPLEMENTATIONS[0]
        model = one_rank_cp(model)
    peft_model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    )
    _randomize_lora_b(peft_model)
    # A training checkpoint keeps the adapters' live dtype, so both references fold the tensors the file holds.
    mixed_run = {"has_ep_layers": True, "has_expert_lora": True, "training_checkpoint": True}
    save_peft_adapters(save_context(peft_model, run, **mixed_run), str(adapter))
    save_ep_gathered_checkpoint(save_context(peft_model, merging, **mixed_run), str(reference))
    saved = load_file(str(adapter / ADAPTER_SAFETENSORS_FILE))
    expert_keys = [key for key in saved if is_expert_lora_key(key)]
    prefix = f"{PEFT_BASE_MODEL_PREFIX}model.model." if run.is_cp_mode else PEFT_BASE_MODEL_PREFIX
    assert expert_keys and all(key.startswith(prefix) for key in expert_keys), sorted(saved)[:4]

    merge_peft_adapter(str(adapter), str(streamed), verbose=False)

    got, stored = safetensors_state_dict(streamed), safetensors_state_dict(base)
    merged_on_save = safetensors_state_dict(reference)
    assert set(got) == set(stored)
    moved = {key for key in got if not torch.equal(got[key], stored[key])}
    attention = {key for key in got if key.endswith(("q_proj.weight", "v_proj.weight"))}
    experts = {key for key in got if ".experts." in key}
    assert attention and experts and moved == attention | experts, sorted(moved ^ (attention | experts))[:6]
    for key in moved:
        assert torch.equal(got[key], merged_on_save[key]), f"{key} differs from the merge-on-save"


@pytest.mark.parametrize("family", _HUB_RESPELLED_EXPERT_FAMILIES)
def test_an_expert_adapter_the_stream_cannot_fold_is_sent_to_the_merge_on_save(tmp_path, family):
    """The family's hub layout respells the expert layer's path, and the in-memory merge would drop expert deltas."""
    _, adapter, _ = _expert_run(tmp_path, family, None)
    expert_keys = [key for key in load_file(str(adapter / ADAPTER_SAFETENSORS_FILE)) if is_expert_lora_key(key)]
    assert expert_keys, "premise: the adapter holds expert LoRA"
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="does not store") as refusal:
        merge_peft_adapter(str(adapter), str(out), verbose=False)
    assert "merge_expert_lora_on_save" in str(refusal.value), refusal.value
    assert "merges in memory" not in str(refusal.value), refusal.value
    assert not out.exists(), "a refused merge left an output directory behind"


@pytest.mark.parametrize(
    ("target", "refusal_match"),
    [("lm_head", "ties to another tensor"), ("embed_tokens", "does not fold")],
    ids=["head", "embedding"],
)
def test_an_expert_adapter_with_a_lora_on_a_tied_half_is_sent_to_a_full_copy_under_the_merge_on_save(
    tmp_path, target, refusal_match
):
    """The in-memory merge would drop the expert deltas, and merge_expert_lora_on_save refuses a LoRA on a tied half,
    so the remedy is a run that trains the half as a full copy."""
    torch.manual_seed(0)
    spec = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
    model = tiny_family_model(TINY_MOE_FAMILIES["lfm2_moe"]).to(torch.bfloat16)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight, "premise: the family ties"
    model = apply_ep_layers(model, single_process_ep_config(expert_lora=spec))
    run = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=spec)
    base, adapter, out = (tmp_path / name for name in ("base", "adapter", "out"))
    save_ep_gathered_checkpoint(save_context(model, run, has_ep_layers=True), str(base))
    model.name_or_path = str(base)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=[target], task_type="CAUSAL_LM"))
    _randomize_lora_b(peft_model)
    mixed_run = {"has_ep_layers": True, "has_expert_lora": True, "training_checkpoint": True}
    save_peft_adapters(save_context(peft_model, run, **mixed_run), str(adapter))

    with pytest.raises(ValueError, match=refusal_match) as refusal:
        merge_peft_adapter(str(adapter), str(out), verbose=False)
    message = str(refusal.value)
    assert "lora_modules_to_save" in message and "merge_expert_lora_on_save: true" in message, message
    assert "without --streaming" not in message, message
    assert not out.exists(), "a refused merge left an output directory behind"


def _write_balancing_sidecar(
    model, adapter_dir: Path, prefix: str = PEFT_BASE_MODEL_PREFIX
) -> dict[str, torch.Tensor]:
    """A bias_update run's ``router_balancing_biases.pt``: an fp32 bias per MoE block, keyed by the module path the
    run's saver walks (``prefix`` its PEFT wrapper's), at values bf16 does not hold."""
    generator = torch.Generator().manual_seed(1)
    biases = {
        f"{prefix}{name}": 0.125 + 1e-3 * torch.rand(module.experts.num_experts, generator=generator)
        for name, module in model.named_modules()
        if isinstance(getattr(module, "experts", None), torch.nn.Module)
    }
    torch.save(biases, adapter_dir / ROUTER_BALANCING_BIASES_FILE)
    return biases


def _adapter_with_balancing_sidecar(tmp_path: Path, family: str, dtype: torch.dtype, **overrides):
    """``(adapter, sidecar)``: attention LoRA over a tiny ``family`` base whose run trained balancing biases."""
    torch.manual_seed(0)
    tiny = TINY_MOE_FAMILIES[family]
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    model = tiny_family_model(tiny, overrides=overrides).to(dtype)
    model.save_pretrained(base)
    _save_peft_adapter(tiny.load_class, base, adapter, dtype)
    return adapter, _write_balancing_sidecar(model, adapter)


@pytest.mark.parametrize(
    ("family", "dtype"),
    # Laguna's hub respells the live slot gate.e_score_correction_bias as experts.e_score_correction_bias.
    [("gpt_oss", torch.bfloat16), ("glm5_next", torch.float32), ("laguna", torch.float32)],
)
def test_the_trained_balancing_biases_land_in_their_native_slots_as_the_in_memory_merge_writes_them(
    tmp_path, family, dtype
):
    adapter, sidecar = _adapter_with_balancing_sidecar(tmp_path, family, dtype)
    streamed, reference = _merge_both(adapter, tmp_path, dtype)

    slots = {key for key in safetensors_state_dict(tmp_path / "base") if is_balancing_state_key(key)}
    assert len(slots) == len(sidecar), f"premise: one stored slot per router, got {sorted(slots)}"
    _assert_same_checkpoint(streamed, reference, changed=slots)


def test_an_expert_adapters_trained_balancing_biases_land_in_the_native_slot_at_fp32(tmp_path):
    """A bias_update run training expert LoRA alone, whose adapter carries no tensor of the slot's module."""
    _, adapter, reference = _expert_run(tmp_path, "gpt_oss", None)
    sidecar = _write_balancing_sidecar(tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"]), adapter, prefix="")
    streamed = tmp_path / "streamed"
    merge_peft_adapter(str(adapter), str(streamed), verbose=False)

    got, want = safetensors_state_dict(streamed), safetensors_state_dict(reference)
    trained = {f"{module}.router.bias": bias for module, bias in sidecar.items()}
    assert set(got) == set(want) and set(trained) <= set(want), sorted(set(trained) - set(want))[:4]
    for key, tensor in want.items():
        expected = trained.get(key, tensor)
        assert got[key].dtype == expected.dtype, f"{key}: {got[key].dtype} vs {expected.dtype}"
        assert torch.equal(got[key], expected), f"{key} differs"


def test_a_router_with_no_slot_drops_its_transient_bias_as_the_in_memory_merge_does(tmp_path, caplog):
    adapter, sidecar = _adapter_with_balancing_sidecar(tmp_path, "qwen3_moe", torch.float32)
    with caplog.at_level(logging.WARNING, logger=adapter_stream_merge.__name__):
        streamed, reference = _merge_both(adapter, tmp_path, torch.float32)

    _assert_same_checkpoint(streamed, reference)
    assert f"{len(sidecar)} router(s) trained a transient balancing bias" in caplog.text, caplog.text


@pytest.mark.parametrize(
    ("family", "overrides", "tamper", "match"),
    [
        # The in-memory merge builds the slot and sets the flag; the stream writes the base's config as stored.
        ("lfm2_moe", {"use_expert_bias": False}, None, "use_expert_bias: true"),
        ("gpt_oss", {}, "rename_module", "different model tree"),
        ("gpt_oss", {}, "reshape", "another expert count"),
    ],
    ids=["config-gated-slot", "absent-module", "reshaped"],
)
def test_a_balancing_sidecar_the_stream_cannot_fold_is_refused_before_anything_is_written(
    tmp_path, family, overrides, tamper, match
):
    adapter, sidecar = _adapter_with_balancing_sidecar(tmp_path, family, torch.float32, **overrides)
    if tamper == "rename_module":
        sidecar = {name.replace("layers.0.", "layers.99."): bias for name, bias in sidecar.items()}
    elif tamper == "reshape":
        sidecar = {name: torch.cat([bias, bias]) for name, bias in sidecar.items()}
    torch.save(sidecar, adapter / ROUTER_BALANCING_BIASES_FILE)
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=match):
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


_PROBE_AUTO_MAP = {"AutoConfig": "configuration_probe.ProbeConfig"}


@pytest.mark.parametrize(
    ("edit", "remote_code"),
    [
        ({"model_type": "halo_unregistered_probe", "auto_map": _PROBE_AUTO_MAP}, True),
        ({"model_type": "halo_unregistered_probe"}, False),
        # Untrusted, a registered type reads the config through transformers' own class, whose strict dataclass
        # refuses a field the remote class types otherwise (Ling-3.0's integer kda_lower_bound).
        ({"auto_map": _PROBE_AUTO_MAP, "rms_norm_eps": 1}, True),
    ],
    ids=["auto-map", "unknown-type", "auto-map-strict-native-class"],
)
def test_a_remote_code_base_is_refused_with_the_flag_that_trusts_it(tmp_path, edit, remote_code):
    """The dense merge builds the base's class, so a config only the base's own code reads needs that code trusted; a
    config transformers cannot read for another reason gets no such remedy."""
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    config = json.loads((base / "config.json").read_text())
    (base / "config.json").write_text(json.dumps({**config, **edit}))
    out = tmp_path / "out"

    with pytest.raises(ValueError) as refusal:
        merge_peft_adapter(str(adapter), str(out), streaming=True, trust_remote_code=False, verbose=False)
    assert ("--trust_remote_code" in str(refusal.value)) is remote_code, refusal.value
    assert not out.exists(), "a refused merge left an output directory behind"


@pytest.mark.parametrize(
    ("tamper", "match"),
    [
        ("rename_module", "does not store"),
        ("embedding_lora", "does not fold"),
        ("grown_vocabulary", "resized"),
    ],
)
def test_a_merge_it_cannot_make_is_refused_before_anything_is_written(tmp_path, tamper, match):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    tensors = load_file(str(adapter / ADAPTER_SAFETENSORS_FILE))
    if tamper == "rename_module":
        tensors = {key.replace("layers.0.", "layers.9."): tensor for key, tensor in tensors.items()}
    elif tamper == "embedding_lora":
        tensors["base_model.model.model.embed_tokens.lora_embedding_A"] = torch.zeros(4, 96)
    else:
        tensors["base_model.model.lm_head.weight"] = torch.zeros(100, TINY_QWEN3_CONFIG["hidden_size"])
    save_file(tensors, str(adapter / ADAPTER_SAFETENSORS_FILE))
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=match):
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


def _declare_quantization(base) -> None:
    config = json.loads((base / "config.json").read_text())
    (base / "config.json").write_text(json.dumps({**config, "quantization_config": {"quant_method": "modelopt"}}))


def test_an_adapter_over_a_tensor_the_base_stores_packed_is_refused_by_name(tmp_path):
    """The fold adds a delta to the stored values, which on a packed tensor are no weight."""
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    weights = base / "model.safetensors"
    tensors = load_file(str(weights))
    rewritten = sorted(key for key in tensors if key.endswith("q_proj.weight"))
    tensors[rewritten[0]] = tensors[rewritten[0]].to(torch.uint8)
    save_file(tensors, str(weights), metadata={"format": "pt"})
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=rf"stores packed.*{re.escape(rewritten[0])} \(U8\).*no merged export"):
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


def test_an_adapter_that_rewrites_no_packed_tensor_merges_over_a_quantized_base(tmp_path):
    """gpt-oss's MXFP4 release packs its experts only: an attention adapter over it rewrites float tensors."""
    base, adapter, plain = tmp_path / "base", tmp_path / "adapter", tmp_path / "plain"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    merge_peft_adapter(str(adapter), str(plain), streaming=True, verbose=False)
    _declare_quantization(base)
    weights = base / "model.safetensors"
    tensors = load_file(str(weights))
    packed = next(key for key in sorted(tensors) if key.endswith("mlp.down_proj.weight"))
    tensors[packed] = tensors[packed].to(torch.uint8)
    save_file(tensors, str(weights), metadata={"format": "pt"})
    out = tmp_path / "out"

    merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)

    got, expected = safetensors_state_dict(out), safetensors_state_dict(plain)
    assert got[packed].dtype == torch.uint8
    assert all(torch.equal(got[key], expected[key]) for key in got if key != packed)


def test_expert_adapters_over_the_packed_inkling2_release_are_refused_by_name(tmp_path):
    """Without ``--streaming`` too: a directory holding native expert LoRA always takes the streaming merge."""
    release, adapter, out = tmp_path / "release", tmp_path / "adapter", tmp_path / "out"
    write_tiny_inkling2_release(str(release), str(tmp_path / "reference"))
    adapter.mkdir()
    experts, hidden, width = (
        TINY_INKLING2_TEXT[field] for field in ("n_routed_experts", "hidden_size", "moe_intermediate_size")
    )
    rank = 8
    layer = "model.language_model.layers.0.mlp.experts"
    save_file(
        {
            f"{layer}.gate_up_proj.lora_A": torch.randn(experts, hidden, rank),
            f"{layer}.gate_up_proj.lora_B": torch.randn(experts, rank, 2 * width),
        },
        str(adapter / ADAPTER_SAFETENSORS_FILE),
    )
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": EXPERT_LORA_PEFT_TYPE, "base_model_name_or_path": str(release), "r": rank, "lora_alpha": 16}
        )
    )

    with pytest.raises(ValueError, match="stores packed.*frozen_quantized_experts"):
        merge_peft_adapter(str(adapter), str(out), verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


# The text tower's attention: the vision tower names q/k/v_proj too, which the release does not exclude by path.
_MUSE_SPARK_ATTENTION = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj|o_proj)"


def _muse_spark_attention_adapter(reference: Path, adapter: Path) -> None:
    """A randomized attention adapter over the bf16 twin of the packed release; its config names the twin."""
    model = MuseSparkForConditionalGeneration.from_pretrained(reference, dtype=torch.bfloat16)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_MUSE_SPARK_ATTENTION))
    _randomize_lora_b(peft_model)
    peft_model.save_pretrained(adapter)


def _rebase_adapter(adapter: Path, base: Path, target: Path) -> Path:
    """A copy of ``adapter`` whose config names ``base``."""
    target.mkdir()
    for name in os.listdir(adapter):
        (target / name).write_bytes((adapter / name).read_bytes())
    config = json.loads((target / "adapter_config.json").read_text())
    (target / "adapter_config.json").write_text(json.dumps({**config, "base_model_name_or_path": str(base)}))
    return target


def test_an_attention_adapter_merges_into_the_packed_muse_spark_release(tmp_path, monkeypatch):
    """The release stores attention in bf16, so its deltas fold as into the bf16 twin's, bit for bit, while the packed
    experts, their sidecars and the release's quantization configs pass through, and the output loads as a release."""
    release, reference = tmp_path / "release", tmp_path / "reference"
    write_tiny_muse_spark_release(str(release), str(reference))
    _muse_spark_attention_adapter(reference, tmp_path / "adapter")
    over_release = _rebase_adapter(tmp_path / "adapter", release, tmp_path / "adapter_release")
    over_twin = _rebase_adapter(tmp_path / "adapter", reference, tmp_path / "adapter_twin")
    merged, twin_merged = tmp_path / "merged", tmp_path / "twin_merged"
    merge_peft_adapter(str(over_release), str(merged), streaming=True, verbose=False)
    merge_peft_adapter(str(over_twin), str(twin_merged), streaming=True, verbose=False)

    got, base, twin = (safetensors_state_dict(path) for path in (merged, release, twin_merged))
    assert set(got) == set(base)
    packed = {key for key in base if ".experts." in key and not key.endswith("post_expert_norm.weight")}
    for key in sorted(packed):
        assert got[key].dtype == base[key].dtype and torch.equal(
            got[key].view(torch.uint8), base[key].view(torch.uint8)
        )
    assert any(got[key].dtype == torch.uint8 for key in packed), "premise: the release packs experts"
    moved = {key for key in got if not torch.equal(got[key], base[key])}
    assert moved and all(re.search(r"self_attn\.(q_proj|v_proj|o_proj)\.weight$", key) for key in moved), moved
    for key in set(got) - packed:
        assert torch.equal(got[key], twin[key]), f"{key} differs from the merge into the bf16 twin"

    config = json.loads((merged / "config.json").read_text())
    assert config["quantization_config"]["quant_method"] == "modelopt"
    assert (merged / "hf_quant_config.json").read_text() == (release / "hf_quant_config.json").read_text()
    assert lazy_load_blocker(str(merged), frozen_quantized_experts=True) is None
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)
    reloaded = load_ep_model_lazy(
        str(merged),
        single_process_ep_config(),
        AutoConfig.from_pretrained(merged),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        model_class=MuseSparkForConditionalGeneration,
        frozen_quantized_experts=True,
    ).state_dict()
    reference_experts = safetensors_state_dict(reference)
    for layer in TINY_MUSE_SPARK_PACKED_LAYERS:
        key = EXPERTS_KEY.format(layer=layer, proj="gate_up_proj")
        bank = FrozenExpertBank(
            "nvfp4", reloaded[key], reloaded[f"{key}_weight_scale"], reloaded[f"{key}_weight_scale_2"]
        )
        assert torch.equal(bank.dequantize_linear(), reference_experts[key]), key
    assert all(torch.equal(reloaded[key], got[key]) for key in moved)


def test_an_expert_adapter_over_the_packed_muse_spark_release_is_refused_naming_the_packed_tensors(tmp_path):
    release, adapter, out = tmp_path / "release", tmp_path / "adapter", tmp_path / "out"
    write_tiny_muse_spark_release(str(release), str(tmp_path / "reference"))
    adapter.mkdir()
    experts, latent, width = (
        TINY_MUSE_SPARK_TEXT_CONFIG[field]
        for field in ("num_local_experts", "moe_hidden_size", "moe_intermediate_size")
    )
    rank = 8
    layer = f"model.language_model.layers.{min(TINY_MUSE_SPARK_PACKED_LAYERS)}.mlp.experts"
    save_file(
        {
            f"{layer}.gate_up_proj.lora_A": torch.randn(experts, latent, rank),
            f"{layer}.gate_up_proj.lora_B": torch.randn(experts, rank, 2 * width),
        },
        str(adapter / ADAPTER_SAFETENSORS_FILE),
    )
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": EXPERT_LORA_PEFT_TYPE, "base_model_name_or_path": str(release), "r": rank, "lora_alpha": 16}
        )
    )

    with pytest.raises(ValueError, match=rf"stores packed.*{re.escape(layer)}\.gate_up_proj \(U8\)"):
        merge_peft_adapter(str(adapter), str(out), verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


@pytest.mark.parametrize("family", _EXPERT_FAMILIES)
def test_an_expert_adapter_over_an_expert_tensor_the_base_stores_packed_is_refused_by_name(tmp_path, family):
    """An expert delta folds under the layer's own key, so a base that packs that key in place has no weight there."""
    base, adapter, reference = _expert_run(tmp_path, family, None)
    stored = safetensors_state_dict(base)
    rewritten = sorted(
        key for key, tensor in safetensors_state_dict(reference).items() if not torch.equal(tensor, stored[key])
    )
    assert rewritten and ".experts." in rewritten[0], f"premise: the adapter rewrites expert tensors, got {rewritten}"
    shard = next(path for path in sorted(base.glob("*.safetensors")) if rewritten[0] in load_file(str(path)))
    tensors = load_file(str(shard))
    tensors[rewritten[0]] = tensors[rewritten[0]].to(torch.uint8)
    save_file(tensors, str(shard), metadata={"format": "pt"})
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=rf"stores packed.*{re.escape(rewritten[0])} \(U8\).*no merged export"):
        merge_peft_adapter(str(adapter), str(out), verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


def test_an_adapter_directory_without_a_weight_file_is_refused_by_name(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    (adapter / ADAPTER_SAFETENSORS_FILE).unlink()
    out = tmp_path / "out"

    with pytest.raises(FileNotFoundError, match=ADAPTER_SAFETENSORS_FILE):
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert not out.exists()


def _adapter_recording_sinks(tmp_path: Path, policy: SinksPolicy) -> tuple[Path, Path]:
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    (adapter / TRAINING_PROVENANCE_FILE).write_text(json.dumps({PROVENANCE_GPT_OSS_SINKS: str(policy)}))
    return adapter, tmp_path / "out"


def test_neutralized_sinks_recorded_for_a_base_without_sinks_refuse_the_merge_before_any_output(tmp_path):
    adapter, out = _adapter_recording_sinks(tmp_path, SinksPolicy.NEUTRALIZED)

    with pytest.raises(ValueError, match="stores no sink tensor"):
        merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


def test_an_expert_only_save_records_the_sink_policy_the_run_trained_under(tmp_path):
    _base, adapter, _reference = _expert_run(tmp_path, "gpt_oss", None, neutralize_sinks=True)

    recorded = json.loads((adapter / TRAINING_PROVENANCE_FILE).read_text())
    assert recorded == {PROVENANCE_GPT_OSS_SINKS: SinksPolicy.NEUTRALIZED}


def test_an_expert_only_save_without_a_sink_policy_writes_no_provenance(tmp_path):
    _base, adapter, _reference = _expert_run(tmp_path, "qwen3_moe", None)

    assert not (adapter / TRAINING_PROVENANCE_FILE).exists()


def test_a_merge_writes_the_neutralized_sinks_the_run_trained_under(tmp_path):
    """The base stores live sinks and the merge-on-save of the same run stores neutralized ones, so the streamed merge
    must write each sink at its dtype minimum to give the trained model."""
    base, adapter, reference = _expert_run(tmp_path, "gpt_oss", None, neutralize_sinks=True)
    streamed = tmp_path / "streamed"
    merge_peft_adapter(str(adapter), str(streamed), verbose=False)

    stored, merged = safetensors_state_dict(base), safetensors_state_dict(streamed)
    sinks = [key for key in merged if is_sink_key(key)]
    assert sinks, "premise: the tiny GPT-OSS checkpoint stores sink tensors"
    for key in sinks:
        floor = neutralized_sink_value(merged[key].dtype)
        assert not (stored[key] == floor).all(), f"premise: the base stores {key} live"
        assert (merged[key] == floor).all(), f"{key} was merged live"
    _assert_same_checkpoint(streamed, reference)


def test_neutralized_sinks_over_a_sink_the_base_stores_packed_are_refused_by_name(tmp_path):
    """The sink is written at its stored dtype's minimum, which a packed dtype does not hold as a weight."""
    base, adapter, _reference = _expert_run(tmp_path, "gpt_oss", None, neutralize_sinks=True)
    stored = {path: load_file(str(path)) for path in sorted(base.glob("*.safetensors"))}
    shard, sink = next((path, key) for path, tensors in stored.items() for key in sorted(tensors) if is_sink_key(key))
    tensors = stored[shard]
    tensors[sink] = tensors[sink].to(torch.uint8)
    save_file(tensors, str(shard), metadata={"format": "pt"})
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=rf"stores packed.*{re.escape(sink)} \(U8\)"):
        merge_peft_adapter(str(adapter), str(out), verbose=False)
    assert not out.exists(), "a refused merge left an output directory behind"


def test_live_sinks_in_the_provenance_do_not_refuse_the_merge(tmp_path):
    adapter, out = _adapter_recording_sinks(tmp_path, SinksPolicy.LIVE)

    merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)
    assert out.is_dir()


@pytest.mark.parametrize("option", [{"task": "classification"}, {"device_map": "cpu"}, {"fp32_norms": True}])
def test_options_only_a_loaded_model_honours_are_refused(tmp_path, option):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)

    with pytest.raises(ValueError, match="streaming merge loads no model"):
        merge_peft_adapter(str(adapter), str(tmp_path / "out"), streaming=True, verbose=False, **option)
    assert not (tmp_path / "out").exists()


def test_the_merged_checkpoint_carries_the_adapter_config_and_the_base_config(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    _dense_base(base, torch.float32)
    _save_peft_adapter(Qwen3ForCausalLM, base, adapter, torch.float32)
    out = tmp_path / "out"
    merge_peft_adapter(str(adapter), str(out), streaming=True, verbose=False)

    assert json.loads((out / "config.json").read_text())["model_type"] == "qwen3"
    assert (out / MERGED_ADAPTER_CONFIG_DIR / "adapter_config.json").is_file()
    assert not (out / "adapter_config.json").exists(), "an adapter config in the root reads the merge as an adapter"
    assert os.path.isfile(out / "tokenizer.json"), "the adapter's tokenizer did not ship"


def test_every_expert_layout_kind_has_a_streaming_attribute_set():
    """A new ``ExpertLayoutKind`` must be classified in the streaming merge, not fall into the fused-gate-up branch."""
    separate = {ExpertLayoutKind.SEPARATE_GLU, ExpertLayoutKind.SEPARATE_MLP}
    assert separate | _FUSED_GATE_UP_KINDS == set(ExpertLayoutKind)
    for kind in ExpertLayoutKind:
        assert _required_attrs(kind, {"down_proj"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
