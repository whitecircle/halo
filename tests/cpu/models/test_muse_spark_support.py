#!/usr/bin/env python
"""Muse Spark's family contract against the real ``MuseSparkMoE``: an fp32 router scaled by ``output_multiplier``
before its sigmoid, experts on a latent the wire carries, a norm on every expert's output before its routing weight,
the release's selection bias, residual gates mixing in fp32 as the release does, every axis and route the family
refuses, and the labels its recipes' template trains."""

from __future__ import annotations

import copy
import re
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn
from torch.nn.attention import flex_attention as flex_attention_module
from torch.overrides import TorchFunctionMode
from transformers import MuseSparkForConditionalGeneration
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkMoE,
    MuseSparkResidualGate,
    MuseSparkTopkRouter,
)
from trl.trainer.utils import selective_log_softmax

from halo.data.chat_render import tokenize_training_conversation
from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels, resolve_span_bounds
from halo.data.conversation import reject_unsupported_media_parts
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.families.muse_spark import EPMuseSparkMoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers, ep_claimed_blocks
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.distributed.tensor_parallel.parallelize_attention import reject_unshardable_tp_model
from halo.entrypoints import data_setup
from halo.entrypoints.data_setup import resolve_preference_vlm_run, resolve_vlm_run
from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.model_preparation import resolve_auto_model_class
from halo.model_loading.parallel.frozen_experts import reject_frozen_experts_family
from halo.model_loading.parallel.load_rules import reject_unsupported_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, register_flex_sliding_attention
from halo.models.families.muse_spark import UPSTREAM_RESIDUAL_GATE_FORWARD, apply_muse_spark_patches
from halo.models.head_transform import HeadTransform, verify_head_transform
from halo.models.introspection.module_tree import media_module_names
from halo.models.moe.balancing import accepts_native_balancing_bias, resolve_balancing_mode, severs_aux_loss
from halo.models.moe.expert_lora_spec import ExpertLoraSpec, expert_lora_delta
from halo.models.moe.family_specs import (
    MOE_FAMILY_SPECS,
    MUSE_SPARK,
    MUSE_SPARK_ATTENTION_TARGETS,
    find_moe_family_spec,
    find_moe_family_spec_for_config,
)
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config, reject_unsyncable_model
from halo.trainers.parallelism.adapter_rules import reject_peft_lora_in_ep_layers
from tests.common.ep_reference import random_token_batch
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.flex_sliding import flex_sliding_on_cpu, no_device_check
from tests.common.models import (
    MUSE_SPARK_OPEN,
    MUSE_SPARK_OPEN_NVFP4,
    MUSE_SPARK_OPEN_NVFP4_REVISION,
    PINNED_REVISIONS,
    TINY_MUSE_SPARK_TEXT_CONFIG,
)
from tests.common.numerics import fro_rel_err
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.repo import REPO_ROOT
from tests.common.rosters import ep_layer_class_by_model_type
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    build_tiny_family_checkpoint,
    fill_release_scale_bias,
    tiny_family_model,
)
from tests.common.tokenizers import TemplateTokenizer, load_cached_tokenizer, resolve_cached_eos_token_ids
from tests.common.tolerances import TOL
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm
from tests.cpu.models.test_flex_sliding_masked_layers import _loss_and_grads, _packed, _uncompiled_kernel

E = TINY_MUSE_SPARK_TEXT_CONFIG["num_local_experts"]
H = TINY_MUSE_SPARK_TEXT_CONFIG["hidden_size"]
LATENT = TINY_MUSE_SPARK_TEXT_CONFIG["moe_hidden_size"]
M = TINY_MUSE_SPARK_TEXT_CONFIG["moe_intermediate_size"]
LAYERS = TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"]
TOKENS = (2, 32)
# ~6x the measured worst case, as the roster's own comparison; a real disagreement clears it by orders of magnitude.
_RELATIVE_BAND = 2e-6
# How far the EP layer's bf16 error against fp64 may exceed the stock bf16 block's: measured within 1.05x of it.
_BF16_ERROR_FACTOR = 1.5
# The batch every tiny GPU row routes: rows of 64 tokens.
_GPU_ROW_TOKENS = 64
# The share of the GPU rows' gradient-direction budget (1 - TOL.ep_grad_cosine_min) the stock model's own bf16 rounding
# may take, so an EP layer rounding as much again still clears the bar.
_STOCK_NOISE_SHARE = 0.5
_FAMILY = TINY_MOE_FAMILIES["muse_spark"]
_EXAMPLES = REPO_ROOT / "examples"
_SFT_RECIPE = _EXAMPLES / "sft" / "muse_spark" / "muse-spark-open-ep8-lora.yaml"
_OFFLINE_GRPO_RECIPE = _EXAMPLES / "grpo" / "offline" / "muse_spark" / "offline-grpo-muse-spark-open-ep8.yaml"
_NVFP4_SFT_RECIPE = _EXAMPLES / "sft" / "muse_spark" / "muse-spark-open-nvfp4-ep4-lora.yaml"
# The size each recipe ran at: EP8 is the one size whose bf16 experts fit, and the NVFP4 release ran at EP4.
_RECIPE_EP_SIZES = {_SFT_RECIPE: 8, _OFFLINE_GRPO_RECIPE: 8, _NVFP4_SFT_RECIPE: 4}
_EACH_RECIPE = pytest.mark.parametrize("recipe", list(_RECIPE_EP_SIZES), ids=["sft", "offline_grpo", "nvfp4_sft"])
_TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "muse-spark" / "muse-spark-fixed-date.jinja"
_MARKER = "<|start|>assistant"
_ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")
# The block's tensors past the expert banks: the router, the latent projections and the two norms.
_REPLICATED = (
    "gate.weight",
    "pre_expert_proj.weight",
    "pre_expert_norm.weight",
    "post_expert_proj.weight",
    "experts.post_expert_norm.weight",
)


def _block(dtype: torch.dtype = torch.float32) -> MuseSparkMoE:
    """Live weights, the norms off their zero init, and the bias at the release's scale. The router stays fp32 whatever
    the dtype, as transformers pins it."""
    torch.manual_seed(0)
    block = MuseSparkMoE(MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)).to(dtype)
    block.gate.float()
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    fill_release_scale_bias(block)
    return block


def _wrapped_block(dtype: torch.dtype = torch.float32) -> tuple[MuseSparkMoE, EPMuseSparkMoELayer]:
    """``(untouched reference block, EP layer around an identical copy)``."""
    block = _block(dtype)
    return copy.deepcopy(block), EPMuseSparkMoELayer(block, single_process_ep_config(E)).cpu()


def _tokens(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(*TOKENS, H, dtype=dtype, generator=torch.Generator().manual_seed(11))


def _same_output(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    assert expected.abs().max().item() > 1e-2, "reference output is ~zero; nothing was compared"
    return (actual - expected).abs().max().item() <= _RELATIVE_BAND * expected.abs().max().item()


def _selected(indices: torch.Tensor) -> torch.Tensor:
    return indices.sort(dim=-1).values


def _recipe(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class _ComputeDtypes(TorchFunctionMode):
    """The dtype of every tensor a forward computes, by op; the casts ``float`` and ``to`` are left out."""

    def __init__(self):
        super().__init__()
        self.dtypes: list[tuple[str, torch.dtype]] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", str(func))
        if isinstance(out, torch.Tensor) and name not in ("float", "to"):
            self.dtypes.append((name, out.dtype))
        return out


def test_registrations():
    assert MOE_LAYER_MAP["MuseSparkMoE"] is EPMuseSparkMoELayer
    registry = ep_layer_class_by_model_type()
    assert registry["muse_spark"] is registry["muse_spark_text"] is EPMuseSparkMoELayer
    assert find_moe_family_spec("muse_spark") is find_moe_family_spec("muse_spark_text") is MUSE_SPARK


def test_the_tiny_model_keeps_the_releases_layer_rule_and_widths():
    """Full attention runs on exactly the NoPE layers, every fourth counted from the last; the latent differs from both
    widths around it, so a layer reading the wrong one cannot build or match."""
    text = tiny_family_model(_FAMILY).config.text_config
    full = [index for index, kind in enumerate(text.layer_types) if kind == "full_attention"]
    nope = [index for index, theta in enumerate(text.layer_rope_theta) if not theta]
    assert full == nope == [index for index in range(LAYERS) if (LAYERS - 1 - index) % 4 == 0] == [1, 5]
    assert set(text.mlp_layer_types) == {"sparse"}
    assert len({text.hidden_size, text.moe_hidden_size, text.moe_intermediate_size}) == 3


def test_a_tiny_row_starts_from_the_releases_bias():
    """Random init zeroes it, and a row at zero sees neither its selection nor its precision."""
    biases = [
        value
        for name, value in tiny_family_model(_FAMILY).state_dict().items()
        if name.endswith("e_score_correction_bias")
    ]
    assert len(biases) == LAYERS
    assert all(bias.dtype == torch.float32 and bias.min() > 40.0 for bias in biases)
    assert all(not torch.equal(bias, bias.bfloat16().float()) for bias in biases)


@pytest.mark.parametrize(("seed", "dtype"), [(42, torch.bfloat16), (0, torch.float32)], ids=["bf16", "fp32"])
def test_a_gpu_rows_batch_reaches_every_ep_rank_in_every_layer(seed, dtype):
    """The GPU rows hold each rank's experts to the reference gradient and require one there. A random router at the
    release's multiplier scores so close that the bias alone picks a few experts, and some ranks receive no token."""
    torch.manual_seed(seed)
    model = tiny_family_model(_FAMILY).to(dtype)
    fill_release_scale_bias(model)
    picks = []
    for router in (module for module in model.modules() if isinstance(module, MuseSparkTopkRouter)):
        router.register_forward_hook(lambda _router, _args, out: picks.append(out[2].flatten()))
    for rows in (1, 2):
        ids, _ = random_token_batch(TINY_MUSE_SPARK_TEXT_CONFIG["vocab_size"], rows, _GPU_ROW_TOKENS, "cpu", seed=seed)
        with torch.no_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    assert len(picks) == 2 * LAYERS
    for ep_size in (2, 4):
        empty = [
            (index % LAYERS, rank)
            for index, layer_picks in enumerate(picks)
            for rank, received in enumerate(torch.bincount(layer_picks, minlength=E).view(ep_size, -1).sum(-1))
            if received == 0
        ]
        assert not empty, f"ep{ep_size}: (layer, rank) pairs receiving no token: {empty}"


@pytest.mark.parametrize("seed", [42, 0, 7])
def test_the_tiny_models_bf16_gradients_point_where_its_fp32_ones_do(seed):
    """The GPU rows hold the EP model's bf16 gradients to the stock bf16 model's, so the stock model's own bf16 rounding
    bounds what a correct layer reaches. Seed 42 and the batch are the family-vs-reference row's."""
    apply_muse_spark_patches()
    torch.manual_seed(seed)
    bf16 = tiny_family_model(_FAMILY).to(torch.bfloat16)
    fill_release_scale_bias(bf16)
    fp32 = copy.deepcopy(bf16).float()
    fill_release_scale_bias(fp32)
    ids, labels = random_token_batch(TINY_MUSE_SPARK_TEXT_CONFIG["vocab_size"], 2, _GPU_ROW_TOKENS, "cpu", seed=seed)
    grads = []
    for model in (bf16, fp32):
        model(input_ids=ids, labels=labels).loss.backward()
        grads.append(
            {
                name: param.grad.double()
                for name, param in model.named_parameters()
                if name.startswith("model.language_model.layers.") and ".mlp." in name
            }
        )

    cosines = {
        name: F.cosine_similarity(grads[0][name].flatten(), want.flatten(), dim=0).item()
        for name, want in grads[1].items()
    }
    assert len(cosines) == LAYERS * (len(_REPLICATED) + 2)
    worst = min(cosines, key=cosines.get)
    assert cosines[worst] > 1 - _STOCK_NOISE_SHARE * (1 - TOL.ep_grad_cosine_min), f"{worst}: {cosines[worst]:.4f}"


def test_the_residual_gate_mixes_in_fp32_from_its_run_dtype_storage():
    """transformers keeps the gate fp32; the loaders cast it to the run dtype, which holds the release's bf16-stored
    values exactly, and its forward must compute what the fp32 gate computes, bit for bit."""
    apply_muse_spark_patches()
    torch.manual_seed(0)
    stock = MuseSparkResidualGate(MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)).float()
    with torch.no_grad():
        stock.gate.copy_(torch.randn(H).bfloat16().float())
    loaded = copy.deepcopy(stock)
    cast_parameters_to_run_dtype(loaded, torch.bfloat16)
    residual, hidden = (8 * torch.randn(*TOKENS, H)).bfloat16(), torch.randn(*TOKENS, H).bfloat16()

    with _ComputeDtypes() as stock_dtypes:
        expected = UPSTREAM_RESIDUAL_GATE_FORWARD(stock, residual, hidden)
    with _ComputeDtypes() as loaded_dtypes:
        mixed = loaded(residual, hidden)
    assert loaded.gate.dtype == torch.bfloat16
    assert {dtype for _, dtype in stock_dtypes.dtypes} == {torch.float32}
    assert loaded_dtypes.dtypes == stock_dtypes.dtypes
    assert mixed.dtype == torch.bfloat16 and torch.equal(mixed, expected)
    assert not torch.equal(UPSTREAM_RESIDUAL_GATE_FORWARD(loaded, residual, hidden), expected)


def test_the_loaded_model_scores_as_the_stock_model_with_its_fp32_gates(tmp_path, monkeypatch):
    """The trainer's loader stores the gates in bf16, as the checkpoint does, where ``from_pretrained`` keeps them fp32;
    the logits must still be the stock model's, and they are not when the gates mix in bf16."""
    build_tiny_family_checkpoint(_FAMILY, str(tmp_path))
    args = SimpleNamespace(
        model_init_kwargs={"dtype": torch.bfloat16, "attn_implementation": "eager"}, gradient_checkpointing=False
    )
    loaded = resolve_trainer_model(str(tmp_path), args, parallelism_config=None, model_class=_FAMILY.load_class)
    stock = _FAMILY.load_class.from_pretrained(str(tmp_path), dtype=torch.bfloat16, attn_implementation="eager")
    ids, _ = random_token_batch(TINY_MUSE_SPARK_TEXT_CONFIG["vocab_size"], 2, _GPU_ROW_TOKENS, "cpu")

    def gate_dtypes(model) -> set[torch.dtype]:
        return {param.dtype for name, param in model.named_parameters() if "residual_gate" in name}

    assert gate_dtypes(loaded) == {torch.bfloat16} and gate_dtypes(stock) == {torch.float32}
    with torch.no_grad():
        logits = loaded(input_ids=ids).logits
        with monkeypatch.context() as upstream:
            upstream.setattr(MuseSparkResidualGate, "forward", UPSTREAM_RESIDUAL_GATE_FORWARD)
            expected = stock(input_ids=ids).logits
            mixed_in_bf16 = loaded(input_ids=ids).logits
    assert torch.equal(logits, expected)
    assert not torch.equal(mixed_in_bf16, expected)


def test_every_moe_layer_is_wrapped_and_every_parameter_adopted():
    model = tiny_family_model(_FAMILY)
    assert find_moe_family_spec_for_config(model.config) is MUSE_SPARK
    assert len(ep_claimed_blocks(model)) == LAYERS
    parameters = sum(parameter.numel() for parameter in model.parameters())

    apply_ep_layers(model, single_process_ep_config())

    layers = named_ep_layers(model)
    assert len(layers) == LAYERS and all(type(layer) is EPMuseSparkMoELayer for _, layer in layers)
    assert sum(parameter.numel() for parameter in model.parameters()) == parameters


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_every_parameter_gradient_matches_the_block(dtype):
    """The roster's comparison stops at the input gradient; the router, the latent projections and both norms sit past
    it."""
    reference, layer = _wrapped_block(dtype)
    tokens = _tokens(dtype)
    expected, actual = reference(tokens), layer(tokens)
    assert _same_output(actual, expected)
    expected.pow(2).sum().backward()
    actual.pow(2).sum().backward()

    pairs = {
        "gate_up_proj": (layer.gate_up_proj.grad.transpose(1, 2), reference.experts.gate_up_proj.grad),
        "down_proj": (layer.down_proj.grad.transpose(1, 2), reference.experts.down_proj.grad),
    }
    own, stock = dict(layer.named_parameters()), dict(reference.named_parameters())
    pairs |= {name: (own[name].grad, stock[name].grad) for name in _REPLICATED}
    for name, (got, want) in pairs.items():
        assert want.abs().max().item() > 0, f"{name}: the reference gradient is zero"
        assert (got - want).abs().max().item() <= _RELATIVE_BAND * want.abs().max().item(), name


def test_an_expert_output_is_normalized_before_its_weight():
    """The loop path's per-expert FFN against the stock arithmetic: contiguous [gate | up] halves, then the shared norm."""
    reference, layer = _wrapped_block()
    latent = torch.randn(5, LATENT, generator=torch.Generator().manual_seed(2))
    experts = reference.experts
    for expert in range(E):
        gate, up = F.linear(latent, experts.gate_up_proj[expert]).chunk(2, dim=-1)
        want = experts.post_expert_norm(F.linear(F.silu(gate) * up, experts.down_proj[expert]))
        torch.testing.assert_close(layer._expert_forward(expert, latent), want, rtol=1e-6, atol=1e-6)


def test_expert_adapters_pass_through_the_norm_as_their_merged_weights_would():
    """A grouped adapter's delta lands inside the FFN the norm closes, so the layer equals the block with each delta
    merged into its weight."""
    block = _block()
    spec = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
    layer = EPMuseSparkMoELayer(copy.deepcopy(block), single_process_ep_config(E, expert_lora=spec)).cpu()
    assert layer._expert_lora_attrs == {"gate_up_proj", "down_proj"}
    with torch.no_grad():
        for name in ("gate_up_proj", "down_proj"):
            nn.init.normal_(getattr(layer, f"{name}_lora_B"), std=0.2)
            delta = expert_lora_delta(
                getattr(layer, f"{name}_lora_A"), getattr(layer, f"{name}_lora_B"), layer.expert_lora_scaling
            )
            getattr(block.experts, name).add_(delta.transpose(1, 2))
    tokens = _tokens()
    with torch.no_grad():
        assert _same_output(layer(tokens), block(tokens))


def test_the_router_selects_and_weighs_as_the_stock_router_in_a_bf16_block():
    """A bf16 block whose router transformers keeps fp32: the layer reads the same scaled fp32 logits, so selection and
    weights are the router's own, bit for bit."""
    reference, layer = _wrapped_block(torch.bfloat16)
    assert layer.gate.weight.dtype == layer.gate.e_score_correction_bias.dtype == torch.float32
    flat = _tokens(torch.bfloat16).reshape(-1, H)
    _, router_weights, router_indices = reference.gate(flat)
    indices, weights = layer._route_hidden_states(flat)
    assert torch.equal(indices, router_indices)
    assert torch.equal(weights, router_weights)


def test_a_router_rounded_to_bf16_routes_from_other_values():
    """What every loader does to the router without ``fp32_router``, which the recipes set."""
    reference, layer = _wrapped_block(torch.bfloat16)
    flat = _tokens(torch.bfloat16).reshape(-1, H)
    _, router_weights, _ = reference.gate(flat)
    layer.gate.weight.data = layer.gate.weight.data.bfloat16().float()
    _, weights = layer._route_hidden_states(flat)
    assert not torch.equal(weights, router_weights)


def test_the_bias_selects_as_the_router_and_a_bf16_cast_would_not():
    """At 42 bf16 steps by 0.25, more than the bias's whole spread, so a lost fp32 pin re-routes tokens."""
    reference, layer = _wrapped_block()
    flat = _tokens().reshape(-1, H)
    _, _, router_indices = reference.gate(flat)
    indices, _ = layer._route_hidden_states(flat)
    assert torch.equal(_selected(indices), _selected(router_indices))

    layer.gate.e_score_correction_bias.copy_(layer.gate.e_score_correction_bias.to(torch.bfloat16))
    cast, _ = layer._route_hidden_states(flat)
    assert (_selected(cast) != _selected(router_indices)).any(dim=-1).float().mean() > 0.1


def test_the_renormalization_floor_is_the_routers_own():
    """Logits of -46 put each score near 1e-20 and the top-k sum below the router's 1e-15 floor, where the floor sets
    the weights; at a score of zero every floor would agree."""
    reference, layer = _wrapped_block()
    with torch.no_grad():
        for router in (layer.gate, reference.gate):
            router.weight.fill_(-46.0 / (H * router.output_multiplier))
    flat = torch.ones(4, H)
    _, router_weights, _ = reference.gate(flat)
    _, weights = layer._route_hidden_states(flat)
    assert router_weights.min().item() > 0, "premise: the scores did not underflow"
    assert router_weights.sum(-1).max().item() < 1e-3, "premise: the floor dominates the renormalization"
    assert torch.equal(weights, router_weights)


def test_the_router_module_never_runs(monkeypatch):
    """It would select a second time per layer, and it is what makes ``SEVERS_AUX_LOSS`` a true statement."""
    _, layer = _wrapped_block()

    def refuse(*_args, **_kwargs):
        raise AssertionError("the layer called the router's own forward")

    monkeypatch.setattr(layer.gate, "forward", refuse)
    layer(_tokens())


def test_the_wire_carries_the_latent_its_buffer_is_sized_for():
    """``hidden_dim`` sizes DeepEP's arena and the expert warm-ups, so the dispatch hands it exactly that width."""
    _, layer = _wrapped_block()
    assert layer.hidden_dim == layer.dispatcher.hidden_dim == LATENT != H
    dispatched = []
    dispatch = layer.dispatcher.dispatch

    def spy(x, *args, **kwargs):
        dispatched.append(x.shape[-1])
        return dispatch(x, *args, **kwargs)

    layer.dispatcher.dispatch = spy
    layer(_tokens())
    assert dispatched == [LATENT]


def test_the_grouped_path_matches_the_block(monkeypatch):
    """The stand-in refuses mixed operands as the kernel does; the norm runs on the grouped path too."""
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    reference, layer = _wrapped_block()
    layer._use_grouped_mm = True
    calls = []
    compute = layer._grouped_expert_ffn

    def spy(*args, **kwargs):
        calls.append(args[0].shape[-1])
        return compute(*args, **kwargs)

    layer._grouped_expert_ffn = spy
    tokens = _tokens()
    actual, expected = layer(tokens), reference(tokens)
    assert calls and set(calls) == {LATENT}
    assert _same_output(actual, expected)


def _fp64_block() -> MuseSparkMoE:
    """Weights at fan-in scale, as a trained block's, so bf16 rounding sets the error and not a saturated activation;
    the norms off their zero init and the bias at the release's scale. Eager experts: transformers' grouped GEMM takes
    no fp64."""
    torch.manual_seed(0)
    block = MuseSparkMoE(MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)).double()
    block.experts.config = copy.deepcopy(block.experts.config)
    block.experts.config._experts_implementation = "eager"
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in block.named_parameters():
            std = 0.3 if name.endswith("norm.weight") else parameter.shape[-1] ** -0.5
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=torch.float64) * std)
    fill_release_scale_bias(block)
    return block


def _bf16_with_fp32_router(reference: MuseSparkMoE) -> MuseSparkMoE:
    """What ``from_pretrained`` in bf16 leaves: the router weight and its bias in fp32, at the checkpoint's values."""
    block = copy.deepcopy(reference).to(torch.bfloat16)
    block.gate.weight.data = reference.gate.weight.data.float()
    block.gate.e_score_correction_bias.data = reference.gate.e_score_correction_bias.data.float()
    return block


def _errors_against(reference_grads: dict, module: nn.Module, tokens: torch.Tensor) -> dict[str, float]:
    """Relative error of the output, the input gradient and every parameter gradient against the fp64 block's."""
    x = tokens.clone().requires_grad_()
    output = module(x)
    (output.float() * torch.linspace(-1, 1, output.numel()).view_as(output)).sum().backward()
    grads = {"output": output.detach(), "input": x.grad}
    for name, parameter in module.named_parameters():
        if name in ("gate_up_proj", "down_proj"):
            grads[f"experts.{name}"] = parameter.grad.transpose(1, 2)
        else:
            grads[name] = parameter.grad
    assert grads.keys() == reference_grads.keys()
    return {name: fro_rel_err(grads[name], reference) for name, reference in reference_grads.items()}


def test_the_bf16_layer_errs_no_more_than_the_stock_bf16_block(monkeypatch):
    """Against the block at fp64, on the output, the input gradient and every parameter gradient, on both expert paths:
    an extra rounding or a lost fp32 step on the layer's side shows as error the stock block does not make."""
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    reference = _fp64_block()
    tokens = torch.randn(4, 64, H, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    x = tokens.clone().requires_grad_()
    output = reference(x)
    (output * torch.linspace(-1, 1, output.numel(), dtype=torch.float64).view_as(output)).sum().backward()
    reference_grads = {"output": output.detach(), "input": x.grad}
    reference_grads |= {name: parameter.grad for name, parameter in reference.named_parameters()}

    stock = _bf16_with_fp32_router(reference)
    stock_errors = _errors_against(reference_grads, stock, tokens.bfloat16())
    assert max(stock_errors.values()) < 0.1, f"premise: the stock block in bf16 tracks fp64 ({stock_errors})"
    for grouped in (False, True):
        layer = EPMuseSparkMoELayer(
            _bf16_with_fp32_router(reference), single_process_ep_config(E, fp32_router=True)
        ).cpu()
        layer._use_grouped_mm = grouped
        errors = _errors_against(reference_grads, layer, tokens.bfloat16())
        worse = {
            name: (error, stock_errors[name])
            for name, error in errors.items()
            if error > _BF16_ERROR_FACTOR * stock_errors[name]
        }
        assert not worse, f"grouped={grouped}: (layer, stock) relative errors past the band: {worse}"


class _RankZeroOfTwo(DeepEPBackend):
    """EP rank 0 of two under the real dispatch and combine autograd functions. ``receives``: every token comes here,
    its picks on the peer's experts padded with -1, and each op is the identity; otherwise the peer's experts take
    every token, so the expert compute runs on an empty receive. The backward ops log into the hooks' list."""

    def __init__(self, dispatcher, log: list, *, receives: bool, experts_per_rank: int):
        super().__init__(dispatcher)
        self._log, self._receives, self._local = log, receives, experts_per_rank

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        pass

    def dispatch_forward(self, x, topk_idx, topk_weights):
        self._sent = (x.shape[0], topk_weights.shape[1])
        if not self._receives:
            return x[:0].clone(), topk_idx[:0].clone(), topk_weights[:0].clone(), "handle", (0,) * self._local
        local = torch.where(topk_idx < self._local, topk_idx, -1)
        counts = tuple(torch.bincount(local[local >= 0], minlength=self._local).tolist())
        return x.clone(), local, topk_weights.clone(), "handle", counts

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        self._log.append("dispatch_backward")
        if self._receives:
            return grad_recv_x.clone(), None if grad_recv_topk_weights is None else grad_recv_topk_weights.clone()
        rows, top_k = self._sent
        return grad_recv_x.new_zeros(rows, grad_recv_x.shape[-1]), grad_recv_x.new_zeros(rows, top_k)

    def combine_forward(self, x, topk_weights, handle):
        return x.clone() if self._receives else x.new_zeros(self._sent[0], x.shape[-1])

    def combine_backward(self, grad_combined_x, handle):
        self._log.append("combine_backward")
        return grad_combined_x.clone() if self._receives else grad_combined_x[:0].clone()


@pytest.fixture
def deepep_autograd(monkeypatch):
    """DeepEP's index dtype without the native extension, and no dispatcher claim outliving the test."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)


def _rank_zero_of_two(*, receives: bool, grouped: bool) -> tuple[EPMuseSparkMoELayer, list[str]]:
    """The layer at ep2 rank 0, every parameter trainable, and the list its backward ops and DP-average hooks log to."""
    layer = stubbed_rank_ep_layer(EPMuseSparkMoELayer, _block(), world_size=2, ep_size=2, rank=0, grouped=grouped)
    log: list[str] = []
    dispatcher = DeepEPDispatcher(single_process_ep_config(), E, LATENT)
    dispatcher._noop = False
    dispatcher.backend = _RankZeroOfTwo(dispatcher, log, receives=receives, experts_per_rank=layer.experts_per_rank)
    layer.dispatcher = dispatcher
    names = {id(parameter): name for name, parameter in layer.named_parameters()}
    for _, parameter in layer._dp_averaged_named_params():
        name = names[id(parameter)]
        parameter.register_post_accumulate_grad_hook(lambda _parameter, name=name: log.append(f"hook:{name}"))
    return layer.train(), log


@pytest.mark.parametrize("grouped", [False, True], ids=["loop", "grouped"])
def test_a_trainable_norm_reduces_in_the_same_place_on_a_rank_that_received_no_token(deepep_autograd, grouped):
    """Each DP-average hook runs a blocking all-reduce over the data-parallel group from inside the backward, so every
    rank must fire them in one order against DeepEP's combine and dispatch backward: a rank firing the norm's before
    its combine waits on peers held in that combine. The norm runs where the experts are, so an empty receive takes its
    gradient only through the layer's zero term."""
    full, full_log = _rank_zero_of_two(receives=True, grouped=grouped)
    empty, empty_log = _rank_zero_of_two(receives=False, grouped=grouped)
    for layer in (full, empty):
        layer(_tokens()).sum().backward()

    assert "hook:gate.weight" in full_log and len(full_log) == len(set(full_log)), full_log
    assert empty_log == full_log
    ordered = ["combine_backward", "hook:experts.post_expert_norm.weight", "dispatch_backward"]
    assert [event for event in empty_log if event in ordered] == ordered
    received = full.experts.post_expert_norm.weight.grad
    assert received is not None and bool(received.abs().max() > 0)
    grad = empty.experts.post_expert_norm.weight.grad
    assert grad is not None and torch.equal(grad, torch.zeros_like(grad))


def test_a_frozen_norm_adds_no_term(deepep_autograd):
    """Under LoRA the norm is frozen, and the output must carry no graph node for it."""
    layer, log = _rank_zero_of_two(receives=False, grouped=False)
    tokens = _tokens()
    trained = layer(tokens)
    layer.experts.post_expert_norm.weight.requires_grad_(False)
    frozen = layer(tokens)
    assert torch.equal(trained, frozen)
    log.clear()
    frozen.sum().backward()
    assert layer.experts.post_expert_norm.weight.grad is None
    assert "hook:experts.post_expert_norm.weight" not in log and "combine_backward" in log


def test_every_trainable_parameter_has_a_gradient_sync():
    """The latent projections and both norms sit outside the expert roots and the router, and FSDP2 ignores the whole
    layer, so an unlisted one drifts across data-parallel replicas."""
    layer = stubbed_rank_ep_layer(EPMuseSparkMoELayer, _block(), world_size=2, ep_size=2, rank=0, grouped=False)
    names = {name for name, _ in layer.replicated_named_params()}
    assert names == set(_REPLICATED) - {"gate.weight"}
    trainable = {id(parameter) for parameter in layer.parameters() if parameter.requires_grad}
    assert layer.ep_config.uses_backward_grad_hooks, "premise: the hooks, not the sweep, own this shape"
    assert layer.synced_trainable_param_ids() == trainable


def test_the_whole_layer_exports_the_release_keys_and_reloads_into_the_block():
    """The norm keeps its hub path inside the experts container, so the gathered save needs no rename."""
    reference, layer = _wrapped_block()
    gathered = layer.gather_layer_state_dict("mlp")
    assert set(gathered) == {f"mlp.{key}" for key in reference.state_dict()}
    assert "mlp.experts.post_expert_norm.weight" in gathered
    assert gathered["mlp.experts.gate_up_proj"].shape == (E, 2 * M, LATENT)
    assert gathered["mlp.experts.down_proj"].shape == (E, LATENT, M)

    reloaded = MuseSparkMoE(MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG))
    reloaded.load_state_dict({key.removeprefix("mlp."): tensor for key, tensor in gathered.items()}, strict=True)
    tokens = _tokens()
    with torch.no_grad():
        assert _same_output(reloaded(tokens), reference(tokens))


def test_the_chunked_path_scores_the_ep_model_as_its_forward():
    """Offline GRPO's chunked log-probs enter the backbone past the composite's forward, whose head scales the logits
    by ``output_multiplier`` before the softcap."""
    torch.manual_seed(0)
    model = tiny_family_model(_FAMILY).float().eval()
    apply_ep_layers(model, single_process_ep_config())
    ids = torch.randint(
        0, TINY_MUSE_SPARK_TEXT_CONFIG["vocab_size"], (2, 16), generator=torch.Generator().manual_seed(1)
    )
    mask, keep = torch.ones_like(ids), 6
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    forward = selective_log_softmax(logits[:, :-1][:, -keep:].float(), ids[:, -keep:])

    scorer = LogprobScoringMixin()
    scorer.temperature = 1.0
    logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, 2, False)
    torch.testing.assert_close(logps, forward, atol=1e-5, rtol=1e-5)
    logps.sum().backward()
    banks = [bank for _, layer in named_ep_layers(model) for bank in (layer.gate_up_proj, layer.down_proj)]
    assert banks and all(bank.grad is not None and bool((bank.grad != 0).any()) for bank in banks)


def test_the_head_transform_is_the_forwards():
    config = tiny_family_model(_FAMILY).config
    verified = verify_head_transform(MuseSparkForConditionalGeneration, config)
    text = config.text_config
    assert verified == HeadTransform(logit_scale=text.output_multiplier, softcap=text.final_logit_softcapping)


def test_balancing_resolves_to_the_exported_bias():
    """The modeling computes no aux loss, and the release's slot exports what the callback trains."""
    model = tiny_family_model(_FAMILY)
    assert resolve_balancing_mode("auto", model, is_moe=True) == "none"
    apply_ep_layers(model, single_process_ep_config())
    assert accepts_native_balancing_bias(model)
    assert severs_aux_loss(model)
    assert resolve_balancing_mode("auto", model, is_moe=True) == "bias_update"


def test_expert_tp_is_refused_before_the_process_groups():
    config = tiny_family_model(_FAMILY).config
    pc = make_parallelism_config(world_size=8, gpus_per_node=8, ep_size=4, expert_tp_size=2)
    with pytest.raises(ValueError, match=r"expert_tensor_parallel_size=2 cannot train 'muse_spark'.*post_expert_norm"):
        reject_unsupported_model(pc, config, sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=True)
    reject_unsupported_model(
        make_parallelism_config(world_size=8, gpus_per_node=8, ep_size=8),
        config,
        sinks_policy=SinksPolicy.NEUTRALIZED,
        wraps_experts=True,
    )


def test_expert_tp_partials_sum_to_the_whole_only_without_the_norm():
    """The refusal's premise: the shards' partial outputs sum to the expert's own output once the norm is taken out,
    and not with it."""
    _, whole = _wrapped_block()
    ranks = [
        stubbed_rank_ep_layer(EPMuseSparkMoELayer, _block(), world_size=2, ep_size=1, rank=rank, grouped=False)
        for rank in range(2)
    ]
    latent = torch.randn(5, LATENT, generator=torch.Generator().manual_seed(2))
    summed = sum(layer._expert_forward(0, latent) for layer in ranks)
    assert not torch.allclose(summed, whole._expert_forward(0, latent), atol=1e-3)
    for layer in (*ranks, whole):
        layer.experts.post_expert_norm = nn.Identity()
    summed = sum(layer._expert_forward(0, latent) for layer in ranks)
    assert torch.allclose(summed, whole._expert_forward(0, latent), atol=1e-5)


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_weight_sync_is_refused_off_the_config_and_on_the_built_model(backend):
    """Both spellings, with the route that does train it."""
    model = tiny_family_model(_FAMILY)
    with pytest.raises(ValueError, match=r"cannot serve model_type \['muse_spark', 'muse_spark_text'\]") as refusal:
        reject_unsyncable_config(model.config, backend)
    assert "train it with offline GRPO" in str(refusal.value)
    apply_ep_layers(model, single_process_ep_config())
    with pytest.raises(ValueError, match="registers no Muse Spark"):
        reject_unsyncable_model(model, backend)


def test_text_only_is_refused_by_name_and_frozen_quantized_experts_passes_the_family_gate():
    config = tiny_family_model(_FAMILY).config
    with pytest.raises(ValueError, match="text_only_model=True cannot load model_type='muse_spark'"):
        resolve_auto_model_class(config, text_only=True)
    reject_frozen_experts_family(config)
    reject_frozen_experts_family(config.text_config)


def test_the_flex_sliding_model_matches_the_sdpa_model_at_fp64():
    """A CUDA ``sdpa`` request resolves to FlexAttention on every layer, sliding and NoPE full alike; at fp64 the two
    models agree to round-off, where fp32 sits just past the roster's band."""
    register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = tiny_family_model(_FAMILY).double()
    candidate = copy.deepcopy(reference)
    for model in (reference, candidate):
        # transformers' grouped GEMM takes no fp64.
        model.config.get_text_config()._experts_implementation = "eager"
    text = candidate.config.get_text_config()
    text._attn_implementation = SDPA_FLEX_SLIDING
    lengths = [150, 30, 90]
    assert max(lengths) > text.sliding_window, "premise: the window masks keys"
    inputs = _packed(lengths, text.vocab_size)
    calls = []
    with (
        patch.object(flex_attention_module, "_validate_device", no_device_check),
        patch.object(sdpa_flex_sliding, "_compiled_flex", _uncompiled_kernel(calls)),
        patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: flex_sliding_on_cpu}),
    ):
        loss, grads = _loss_and_grads(candidate, inputs)
    ref_loss, ref_grads = _loss_and_grads(reference, inputs)
    assert len(calls) == LAYERS
    torch.testing.assert_close(loss, ref_loss, rtol=1e-12, atol=1e-12)
    assert grads.keys() == ref_grads.keys()
    for name, grad in ref_grads.items():
        assert fro_rel_err(grads[name], grad) < 1e-10, name


def test_context_tensor_and_pipeline_parallelism_are_refused():
    model = tiny_family_model(_FAMILY)
    with pytest.raises(CPConfigError, match="'muse_spark' does not appear to use a supported attention module"):
        reject_unsupported_ulysses_model(model, cp_size=2)
    with pytest.raises(ValueError, match="shards ZERO attention layers"):
        reject_unshardable_tp_model(model, tp_size=2)
    with pytest.raises(ValueError, match="MuseSparkTextModel is not registered for pipeline parallelism"):
        reject_unsupported_pp_structure(model)


def test_the_composite_names_its_three_towers_and_a_text_row_trains_none_of_them():
    """A text-only batch leaves the vision tower, its projector and the audio tower without a gradient; the seams that
    walk towers (freeze_vision_tower, the image-row refusal) read this list."""
    torch.manual_seed(0)
    model = tiny_family_model(_FAMILY)
    towers = media_module_names(model)
    assert towers == ["model.vision_tower", "model.vision_adapter", "model.vision_projection", "model.audio_tower"]
    ids = torch.randint(
        0, TINY_MUSE_SPARK_TEXT_CONFIG["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(1)
    )
    model(input_ids=ids, labels=ids).loss.backward()
    in_towers = {name for name, _ in model.named_parameters() if name.startswith(tuple(f"{t}." for t in towers))}
    without = {name for name, parameter in model.named_parameters() if parameter.grad is None}
    assert in_towers and without == in_towers


def test_an_audio_part_is_refused_by_name():
    conversation = [
        {"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}, {"type": "text", "text": "?"}]}
    ]
    with pytest.raises(ValueError, match=r"carries \['audio'\] content parts"):
        reject_unsupported_media_parts(conversation, "This row")


def _model_config() -> SimpleNamespace:
    return SimpleNamespace(model_name_or_path="local", model_revision=None, trust_remote_code=False)


def _image_args() -> SimpleNamespace:
    return SimpleNamespace(images_field="images", conversation_field=None)


def test_image_rows_are_refused_before_the_load(monkeypatch):
    """No row has run Spark's processor through the VLM collator, so an image row would train through an untested
    path; the probe the scripts already took and the one this seam takes itself both refuse it."""
    config = tiny_family_model(_FAMILY).config
    with pytest.raises(
        ValueError, match=r"Image data cannot train 'local' \(model_type='muse_spark'\).*MuseSparkProcessor"
    ):
        resolve_vlm_run(_image_args(), _model_config(), None, text_only_model=False, checkpoint_probe=(config, True))
    monkeypatch.setattr(data_setup, "probe_checkpoint", lambda *_args, **_kwargs: (config, True))
    with pytest.raises(ValueError, match="Train it on text rows"):
        resolve_preference_vlm_run(_image_args(), _model_config(), None, text_only_model=False, method="SMPO")


def test_text_rows_on_the_composite_stay_a_text_run():
    config = tiny_family_model(_FAMILY).config
    text = SimpleNamespace(images_field=None, conversation_field=None)
    assert not resolve_vlm_run(text, _model_config(), None, text_only_model=False, checkpoint_probe=(config, True))


def test_another_composite_keeps_its_image_rows():
    config = tiny_family_model(TINY_MOE_VLM_FAMILIES["qwen3_5_moe"]).config
    assert resolve_vlm_run(
        _image_args(), _model_config(), None, text_only_model=False, checkpoint_probe=(config, True)
    )


def test_the_roster_refuses_image_rows_on_muse_spark_alone():
    assert [spec for spec in MOE_FAMILY_SPECS if spec.image_rows_refusal] == [MUSE_SPARK]


def _lora_targets(model: nn.Module) -> set[str]:
    return {name for name, module in model.named_modules() if isinstance(module, BaseTunerLayer)}


@_EACH_RECIPE
def test_the_recipes_target_the_text_attention_alone(recipe):
    """The vision tower names its own ``q/k/v_proj``, and the latent projections sit inside the EP layer."""
    targets = _recipe(recipe)["lora_target_modules"]
    assert targets == MUSE_SPARK_ATTENTION_TARGETS, "the refusals name the declared pattern as the family's target"
    model = tiny_family_model(_FAMILY)
    apply_ep_layers(model, single_process_ep_config())
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=targets))
    reject_peft_lora_in_ep_layers(peft_model)
    expected = {
        f"base_model.model.model.language_model.layers.{layer}.self_attn.{projection}"
        for layer in range(LAYERS)
        for projection in _ATTENTION_PROJECTIONS
    }
    assert _lora_targets(peft_model) == expected


def test_bare_attention_names_reach_the_vision_tower():
    """The premise the recipes' pattern exists for."""
    peft_model = get_peft_model(tiny_family_model(_FAMILY), LoraConfig(r=4, target_modules=["q_proj"]))
    assert any(".vision_tower." in name for name in _lora_targets(peft_model))


def test_an_adapter_on_a_latent_projection_is_refused_by_name():
    model = tiny_family_model(_FAMILY)
    apply_ep_layers(model, single_process_ep_config())
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["pre_expert_proj"]))
    with pytest.raises(ValueError, match=re.escape("mlp.pre_expert_proj.lora_A")):
        reject_peft_lora_in_ep_layers(peft_model)


@_EACH_RECIPE
def test_the_recipes_keep_the_router_at_its_checkpoint_values(recipe):
    fields = _recipe(recipe)
    assert fields["fp32_router"] is True
    assert fields["expert_parallel_size"] == _RECIPE_EP_SIZES[recipe]
    assert fields["use_peft"] is True


def test_the_nvfp4_recipe_trains_the_pinned_release_over_frozen_banks():
    fields = _recipe(_NVFP4_SFT_RECIPE)
    assert (fields["model_name_or_path"], fields["model_revision"]) == (
        MUSE_SPARK_OPEN_NVFP4,
        MUSE_SPARK_OPEN_NVFP4_REVISION,
    )
    assert fields["frozen_quantized_experts"] is True


# --- Chat template and labels ------------------------------------------------------------------------------------------


@_EACH_RECIPE
def test_the_recipes_render_with_the_fixed_date_template(recipe):
    fields = _recipe(recipe)
    assert REPO_ROOT / fields["chat_template"] == _TEMPLATE_PATH and fields["force_chat_template"] is True


def test_the_sft_marker_is_the_generation_prompt():
    """What follows a conversation once the template adds the generation prompt: no recipient, which the model writes."""
    renderer = TemplateTokenizer(_TEMPLATE_PATH.read_text())
    conversation = [{"role": "user", "content": "Hi"}]
    prompt = renderer.apply_chat_template(conversation, add_generation_prompt=True)
    assert (
        prompt.removeprefix(renderer.apply_chat_template(conversation))
        == _recipe(_SFT_RECIPE)["assistant_message_template"]
    )


@pytest.fixture(scope="module")
def release_tokenizer():
    """The release's tokenizer under Halo's template; skips where the cache lacks it."""
    revision = PINNED_REVISIONS[MUSE_SPARK_OPEN]
    tokenizer = load_cached_tokenizer(MUSE_SPARK_OPEN, revision=revision)
    tokenizer.chat_template = _TEMPLATE_PATH.read_text()
    return tokenizer, resolve_cached_eos_token_ids(MUSE_SPARK_OPEN, tokenizer, revision=revision)


def _trained_text(tokenizer, eos, conversation, tools=None) -> str:
    """The tokens the padded collator's labels train, its span bounds read off the template as the collator reads them."""
    encoded, _ = tokenize_training_conversation(
        tokenizer, conversation, {"tools": tools} if tools else {}, eos, conversation_field="messages"
    )
    ids = torch.tensor([encoded["input_ids"]])
    labels = build_training_labels(
        ids,
        tokenizer,
        _MARKER,
        True,
        eos_token_ids=eos,
        span_policy=PADDED_SPAN_POLICY,
        span_bounds=resolve_span_bounds(tokenizer, _MARKER, eos),
    )
    return tokenizer.decode(ids[labels != -100])


def test_labels_run_from_the_marker_through_the_turns_own_terminator(release_tokenizer):
    """A turn trains the marker and what the model writes after it: its recipient, the message and ``<|eot|>``."""
    tokenizer, eos = release_tokenizer
    assert tokenizer.convert_tokens_to_ids("<|eot|>") in eos and tokenizer.convert_tokens_to_ids("<|eom|>") not in eos
    conversation = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    prompt = tokenizer.apply_chat_template(conversation[:1], tokenize=False, add_generation_prompt=True)
    assert tokenizer.apply_chat_template(conversation, tokenize=False).startswith(prompt)
    assert _trained_text(tokenizer, eos, conversation) == "<|start|>assistant to=user<|message|>Hello!<|eot|>"


def test_the_reasoning_the_commentary_and_every_call_train(release_tokenizer):
    """``<|eom|>`` closes the reasoning, a commentary and each call but a turn's last, the next segment opening at the
    marker, so a turn trains whole, as the model writes it."""
    tokenizer, eos = release_tokenizer
    assert resolve_span_bounds(tokenizer, _MARKER, eos).segment_closer == tokenizer.convert_tokens_to_ids("<|eom|>")
    reasoning = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
    ]
    assert _trained_text(tokenizer, eos, reasoning) == (
        "<|start|>assistant to=self<|message|>Greet back.<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>"
    )
    call = {"type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}}
    parameters = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}
    tools = [{"type": "function", "function": {"name": "add", "description": "Add.", "parameters": parameters}}]
    two_calls = [
        {"role": "user", "content": "Add twice."},
        {"role": "assistant", "content": "Adding.", "tool_calls": [{"id": "c0", **call}, {"id": "c1", **call}]},
        {"role": "tool", "tool_call_id": "c0", "content": "3"},
        {"role": "tool", "tool_call_id": "c1", "content": "3"},
        {"role": "assistant", "content": "3 and 3."},
    ]
    trained = _trained_text(tokenizer, eos, two_calls, tools=tools)
    assert trained.startswith("<|start|>assistant to=commentary<|message|>Adding.<|eom|>"), trained
    assert trained.count('<atem:invoke name="add">') == 2 and trained.count("<|eom|>") == 2, trained
    assert trained.endswith("<|start|>assistant to=user<|message|>3 and 3.<|eot|>")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
