#!/usr/bin/env python
"""Every MoE family chooses experts alike on every load path: a selection bias stored in fp32 survives each load and save
of a bf16 run, the stock block routes a bf16 weight as the same values in fp32, and trained or frozen, plain or under a
QLoRA forward's bf16 autocast, it routes as the EP layer does. A family joins through the tiny-model rosters."""

import contextlib
import inspect
import shutil
import types
from collections.abc import Container
from dataclasses import dataclass, replace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import BitsAndBytesConfig

from halo.checkpoint.config_export import restore_model_type
from halo.checkpoint.parallel.resume_weights import load_resume_weights
from halo.checkpoint.reading import iter_checkpoint_tensors
from halo.checkpoint.tools.offline_export import load_task_model, save_full_checkpoint
from halo.checkpoint.writing import normalize_gathered_state_dict
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.parallelize import ep_claimed_blocks
from halo.model_loading.model_preparation import apply_family_patches, resolve_build_config
from halo.model_loading.parallel import loader
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.models.moe.family_specs import BAILING, MoEFamilySpec, find_moe_family_spec
from tests.common.checkpoint_io import load_context
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import (
    TINY_BAILING_LING3_MLA_FAMILY,
    TINY_BAILING_RING_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_SHARD_SIZE,
    TinyFamily,
    fill_release_scale_bias,
    tiny_family_model,
    word_level_tokenizer,
)

BAILING_FAMILIES = {"bailing_ring": TINY_BAILING_RING_FAMILY, "bailing_ling3": TINY_BAILING_LING3_MLA_FAMILY}
FAMILIES = {**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES, **BAILING_FAMILIES}
SPECS = {name: BAILING if name in BAILING_FAMILIES else find_moe_family_spec(name) for name in FAMILIES}
BIASED = sorted(name for name, spec in SPECS.items() if spec.balancing_slot is not None)

# The families allowed to differ, by their spec's first model type. A test fails once one stops, so its entry goes.
BF16_BIAS = {
    "gpt_oss": "the releases store router.bias, a term of the logits, in bf16",
    "laguna": "the releases store it in bf16, and it is a parameter, which the run dtype casts",
}
ROUNDED_WEIGHTS = {
    "cohere2_moe": "the stock router takes the sigmoid of its bf16 logits in bf16",
    "laguna": "the stock router returns its fp32 weights in the hidden states' dtype",
}
OTHER_EXPERTS = {"inkling_text": "the EP layer multiplies in the weight's dtype, the stock router in fp32"}

# The releases and the engines multiply these routers in the weight's own dtype.
BF16_LOGITS = {
    "cohere2_moe",
    "gemma4",
    "gpt_oss",
    "laguna",
    "lfm2_moe",
    "mistral4",
    "qwen3_5_moe",
    "qwen3_moe",
    "qwen3_next",
    "qwen4_exp",
    "zaya",
}

TOKENS = 8192
# A few bf16 roundings.
ROUNDING = 2**-6


class _Routed(Exception):
    """Raised once a block's router chose, to skip the experts on the CPU."""


@dataclass(frozen=True)
class Release:
    """A tiny checkpoint as a release stores it, bf16 but for the selection bias: ``bias`` by live name, ``stored`` by
    checkpoint key, both empty for a family without one."""

    family: TinyFamily
    spec: MoEFamilySpec
    path: str
    bias: dict[str, torch.Tensor]
    stored: dict[str, torch.Tensor]

    def differs(self, allowed: Container[str]) -> bool:
        return self.spec.model_types[0] in allowed


@pytest.fixture(scope="module")
def release(request, tmp_path_factory) -> Release:
    family, spec = FAMILIES[request.param], SPECS[request.param]
    path = str(tmp_path_factory.mktemp(request.param))
    torch.manual_seed(0)
    model = tiny_family_model(family).to(torch.bfloat16)
    bias = fill_release_scale_bias(model, spec.balancing_slot.attrs[0]) if spec.balancing_slot else {}
    model.save_pretrained(path, max_shard_size=TINY_SHARD_SIZE)
    restore_model_type(model.config, path)
    word_level_tokenizer().save_pretrained(path)
    stored = {key: tensor for key, tensor in iter_checkpoint_tensors(path) if tensor.dtype == torch.float32}
    assert len(stored) == len(bias), "premise: the bias is all the checkpoint stores in fp32"
    return Release(family, spec, path, bias, stored)


@pytest.fixture(autouse=True)
def cpu_placement(monkeypatch):
    """The run's loader streams a checkpoint onto the rank's own GPU."""
    monkeypatch.setattr(loader, "get_local_rank", lambda: "cpu")


def _run_model(release: Release, **kwargs) -> nn.Module:
    model, _ = loader.load_distributed_model(
        release.path,
        make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        torch.bfloat16,
        trust_remote_code=release.family.trust_remote_code,
        attn_implementation="eager",
        **kwargs,
    )
    return model


def _trainer_path_model(release: Release) -> nn.Module:
    args = types.SimpleNamespace(
        model_init_kwargs={
            "dtype": "bfloat16",
            "trust_remote_code": release.family.trust_remote_code,
            "attn_implementation": "eager",
        },
        gradient_checkpointing=False,
    )
    return resolve_trainer_model(release.path, args, parallelism_config=None, model_class=release.family.load_class)


def _frozen_model(release: Release) -> nn.Module:
    return load_frozen_auxiliary_model(
        release.path,
        dtype=torch.bfloat16,
        trust_remote_code=release.family.trust_remote_code,
        attn_implementation="eager",
        download_tag=None,
    )


def _quantized_model(release: Release) -> nn.Module:
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = _run_model(release, quantization_config=quantization)
    assert any(type(parameter).__name__ == "Params4bit" for parameter in model.parameters())
    return model


def _lazy_ep_model(release: Release) -> nn.Module:
    common = {"trust_remote_code": release.family.trust_remote_code}
    config = resolve_build_config(release.path, revision=None, **common)
    return load_ep_model_lazy(
        release.path,
        make_parallelism_config(world_size=1, gpus_per_node=1).ep_config(),
        config,
        dtype=torch.bfloat16,
        model_class=release.family.load_class,
        attn_implementation=apply_family_patches(config, "eager"),
        **common,
    )


def _offline_tool_model(release: Release) -> nn.Module:
    return load_task_model(
        release.path,
        "causal_lm",
        excuse_task_head=False,
        dtype=torch.bfloat16,
        trust_remote_code=release.family.trust_remote_code,
    )


LOADS = {
    "run": _run_model,
    "trainer_path": _trainer_path_model,
    "frozen": _frozen_model,
    "quantized": _quantized_model,
    "lazy_ep": _lazy_ep_model,
    "offline_tool": _offline_tool_model,
}


def _live_bias(release: Release, model: nn.Module) -> dict[str, torch.Tensor]:
    slots = release.spec.balancing_slot.attrs
    return {name: tensor for name, tensor in model.state_dict().items() if name.endswith(slots)}


def _same_bias(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> bool:
    assert actual.keys() >= expected.keys()
    return all(
        actual[name].dtype == torch.float32 and torch.equal(actual[name], values) for name, values in expected.items()
    )


@pytest.mark.parametrize("load", LOADS)
@pytest.mark.parametrize("release", BIASED, indirect=True)
def test_every_load_keeps_the_stored_bias(release, load):
    live = _live_bias(release, LOADS[load](release))
    assert _same_bias(live, release.bias) != release.differs(BF16_BIAS)


@pytest.mark.parametrize("release", BIASED, indirect=True)
def test_every_save_and_a_resume_keep_the_stored_bias(release, tmp_path):
    model = _run_model(release)
    gathered = normalize_gathered_state_dict(model, dict(model.state_dict()))
    save_full_checkpoint(model, str(tmp_path))
    saved = dict(iter_checkpoint_tensors(str(tmp_path)))
    for tensors in (gathered, saved):
        assert _same_bias(tensors, release.stored) != release.differs(BF16_BIAS)
    for bias in _live_bias(release, model).values():
        bias.zero_()
    # The best-model form reads the files even where the model was built from them.
    assert load_resume_weights(load_context(model), str(tmp_path), for_best_model=True)
    assert _same_bias(_live_bias(release, model), release.bias) != release.differs(BF16_BIAS)


@pytest.mark.parametrize("load", ["run", "lazy_ep"])
@pytest.mark.parametrize("release", BIASED, indirect=True)
def test_a_bias_stored_in_bf16_loads_in_fp32(release, load, tmp_path):
    """As a save without the pin wrote it, at the values it rounded."""
    path = tmp_path / "rounded"
    shutil.copytree(release.path, path)
    for shard in path.glob("*.safetensors"):
        tensors = {key: t.to(torch.bfloat16) if key in release.stored else t for key, t in load_file(shard).items()}
        save_file(tensors, shard, metadata={"format": "pt"})
    live = _live_bias(release, LOADS[load](replace(release, path=str(path))))
    rounded = {name: values.to(torch.bfloat16).float() for name, values in release.bias.items()}
    assert _same_bias(live, rounded) != release.differs(BF16_BIAS)


def test_a_full_step_save_writes_the_hub_s_bias_key_in_fp32(tmp_path):
    """The key vLLM reads, which transformers renames on load."""
    model = tiny_family_model(FAMILIES["step3p7"]).to(torch.bfloat16)
    apply_family_patches(model.config, None)
    bias = fill_release_scale_bias(model, "e_score_correction_bias")
    save_full_checkpoint(model, str(tmp_path))
    saved = {key: t.dtype for key, t in iter_checkpoint_tensors(str(tmp_path)) if key.endswith("moe.router_bias")}
    assert len(saved) == len(bias) and set(saved.values()) == {torch.float32}


def _by_expert(experts: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A router's top-k comes unsorted."""
    order = experts.argsort(-1)
    return experts.gather(-1, order).flatten(0, -2), weights.gather(-1, order).flatten(0, -2)


def _output_choice(output: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    """The experts are the one integer tensor a router returns, and their weights the first float one of its shape."""
    tensors = [value for value in output if isinstance(value, torch.Tensor)]
    experts = next(tensor for tensor in tensors if not tensor.is_floating_point())
    return _by_expert(experts, next(t for t in tensors if t.is_floating_point() and t.shape == experts.shape))


def _sibling_router(model: nn.Module, path: str, layer_cls: type[EPMoELayerBase]) -> nn.Module | None:
    """The router of a family that keeps it beside the block, which the EP layer leaves in place."""
    attr = layer_cls._SIBLING_ROUTER_ATTR
    return None if attr is None else getattr(model.get_submodule(path.rpartition(".")[0]), attr)


def _route(module: nn.Module, model: nn.Module) -> None:
    """``module``'s forward up to its router's choice, on the same bf16 hidden states in every call."""
    shape = (1, TOKENS, model.config.get_text_config().hidden_size)
    hidden = torch.randn(shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    # DeepSeek-V4's hash layers route on the token ids.
    takes_ids = {"input_ids", "kwargs"} & inspect.signature(module.forward).parameters.keys()
    with contextlib.suppress(_Routed):
        module(hidden, **({"input_ids": torch.arange(TOKENS)[None] % 32} if takes_ids else {}))


def _recording(router: nn.Module, choices: list):
    def record(_router, _args, output):
        choices.append(_output_choice(output))
        raise _Routed

    return router.register_forward_hook(record)


def _ep_choices(model: nn.Module, monkeypatch) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """What each EP layer hands DeepEP's dispatch."""
    choices = []

    def record(_layer, _flat, experts, weights, _input_dtype):
        choices.append(_by_expert(experts, weights))
        raise _Routed

    monkeypatch.setattr(EPMoELayerBase, "_dispatch_compute_combine", record)
    for path, layer in named_ep_layers(model):
        sibling = _sibling_router(model, path, type(layer))
        if sibling is None:
            _route(layer, model)
        else:
            with _recording(sibling, choices):
                _route(sibling, model)
    return choices


def _stock_choices(
    model: nn.Module, *, weight_dtype: torch.dtype, autocast: bool = False, input_dtype: torch.dtype = torch.bfloat16
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """What each stock block's router returns for the hidden states at ``input_dtype``, under the factor the block
    multiplies the routed sum by where the EP layer folds it into the weights."""
    choices = []
    for path, block in ep_claimed_blocks(model):
        layer_cls = MOE_LAYER_MAP[type(block).__name__]
        sibling = _sibling_router(model, path, layer_cls)
        router = getattr(block, layer_cls._ROUTER_ATTR) if sibling is None else sibling
        for parameter in router.parameters():
            parameter.data = parameter.data.to(weight_dtype)
        # At the router, as a block may run its bf16 shared experts first.
        casting = router.register_forward_pre_hook(lambda _router, args: (args[0].to(input_dtype), *args[1:]))
        with casting, _recording(router, choices), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            _route(block if sibling is None else sibling, model)
        experts, weights = choices.pop()
        choices.append((experts, weights.float() * getattr(block, "routed_scaling_factor", 1.0)))
    return choices


@pytest.mark.parametrize("release", sorted(FAMILIES), indirect=True)
@torch.no_grad()
def test_a_bf16_weight_routes_as_the_same_values_in_fp32(release):
    """What the EP comparison below misses: a family whose two paths round alike."""
    model = _run_model(release)
    bf16 = _stock_choices(model, weight_dtype=torch.bfloat16)
    fp32 = _stock_choices(model, weight_dtype=torch.float32, input_dtype=torch.float32)
    same_experts = [torch.equal(actual[0], expected[0]) for actual, expected in zip(bf16, fp32, strict=True)]
    assert all(same_experts) != release.differs(BF16_LOGITS)


@pytest.mark.parametrize("load", ["run", "frozen"])
@pytest.mark.parametrize("release", sorted(FAMILIES), indirect=True)
@torch.no_grad()
def test_the_stock_block_routes_as_the_ep_layer_does(release, load, monkeypatch):
    expected = _ep_choices(_lazy_ep_model(release), monkeypatch)
    stock = LOADS[load](release)
    # As cast to the run dtype, then as a QLoRA load leaves the router and its forward runs it.
    for weight_dtype, autocast in ((torch.bfloat16, False), (torch.float32, True)):
        actual = _stock_choices(stock, weight_dtype=weight_dtype, autocast=autocast)
        same_experts, same_weights = [], []
        for (experts, weights), (expected_experts, expected_weights) in zip(actual, expected, strict=True):
            same_experts.append(torch.equal(experts, expected_experts))
            same_weights.append(torch.equal(weights, expected_weights.float()))
            if release.differs(ROUNDED_WEIGHTS):
                assert torch.allclose(weights, expected_weights, rtol=ROUNDING, atol=0)
        assert all(same_experts) != release.differs(OTHER_EXPERTS)
        assert all(same_weights) != release.differs(OTHER_EXPERTS | ROUNDED_WEIGHTS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
