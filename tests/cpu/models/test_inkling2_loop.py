#!/usr/bin/env python
"""Inkling-2-Mini (``inkling2_loop``): Inkling 2's family with a span of layers looped. Its classes are transformers'
copies of Inkling 2's, so the family's patches are checked to reach them; a looped layer runs once per pass, so the
expert calls, the expert-load counts, the FLOPs and the attention layout are checked to count every pass; and the
axes Inkling 2 refuses are refused for it by name."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from transformers.core_model_loading import Inkling2LoopMergeMessageQueries

from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.model_flops import _linear_flops_per_token, estimate_rank_flops
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP, frozen_bank_families
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.distributed.tensor_parallel.parallelize_attention import reject_unshardable_tp_model
from halo.model_loading.lazy_safetensors.conversion import MergeMessageQueries
from halo.models.attention.layout import attention_layout, attention_layout_from_config
from halo.models.families.inkling2 import (
    UPSTREAM_LOOP_GET_RELATIVE_DISTANCE,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _deferred_message_read_forward,
    _looped_layer_call,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from halo.models.introspection.loops import layer_passes, parameter_calls
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP, find_moe_family_spec
from halo.models.mtp.spec import require_mtp_head_spec
from halo.models.router_precision import biased_topk_router_forward
from tests.common.ep_reference import ep_layers
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
TOP_K = TINY_INKLING2_LOOP_TEXT["num_experts_per_tok"]
EXPECTED_PASSES = tuple(PASSES if START <= index < END else 1 for index in range(DEPTH))
BATCH, SEQ = 1, 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _tiny(passes: int = PASSES, *, composite: bool = False):
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family, overrides={"loop_num_passes": passes})
    excite_messages(model)
    return model.train()


def _input_ids() -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))


def test_the_family_claims_minis_spellings_and_block():
    assert find_moe_family_spec("inkling2_loop") is INKLING2_LOOP
    assert find_moe_family_spec("inkling2_loop_text") is INKLING2_LOOP
    assert MOE_LAYER_MAP["Inkling2LoopSparseMoeBlock"] is EPInkling2LoopMoELayer
    assert INKLING2_LOOP in frozen_bank_families()
    assert INKLING2_LOOP.frozen_expert_slots == INKLING2.frozen_expert_slots
    # No engine run serves Mini's adapters, and a replayed selection would need one per pass.
    assert INKLING2_LOOP.adapter_sync_backends == ()
    assert not INKLING2_LOOP.supports_routing_replay


def test_the_patches_reach_minis_copies():
    assert loop_modeling.Inkling2LoopTopKRouter.forward is biased_topk_router_forward
    assert loop_modeling.Inkling2LoopBlockAttentionResidual.forward is _block_attention_residual_forward
    assert loop_modeling.Inkling2LoopMessageAttentionResidual.forward is _deferred_message_read_forward
    assert loop_modeling.get_relative_distance is not UPSTREAM_LOOP_GET_RELATIVE_DISTANCE
    looped = (loop_modeling.Inkling2LoopSlidingLoopDecoderLayer, loop_modeling.Inkling2LoopFullLoopDecoderLayer)
    assert all(layer.__call__ is _looped_layer_call for layer in looped)
    forwards = [layer.forward for layer in looped]
    apply_inkling2_patches()
    assert [layer.forward for layer in looped] == forwards, "a second run wrapped a looped layer again"


def test_the_message_residual_matches_upstreams_attention():
    """The matmul form against upstream's eager attention over the same block states, every looped layer's queries.
    Both run in fp32 whatever the input, so they agree to fp32 rounding."""
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).double()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=generator, dtype=torch.float64))
    hidden = config.hidden_size
    block_states = torch.randn(2, 5, 3, hidden, generator=generator, dtype=torch.float64)
    partial = torch.randn(2, 5, hidden, generator=generator, dtype=torch.float64)
    for loop_layer in range(END - START):
        upstream = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(module, block_states, partial, loop_layer)
        patched = _message_attention_residual_forward(module, block_states, partial, loop_layer)
        assert patched.shape == (2, 5, 4, hidden)
        torch.testing.assert_close(patched, upstream, rtol=1e-6, atol=1e-6)


def _count_block_calls(model) -> dict[int, int]:
    calls = dict.fromkeys(range(DEPTH), 0)
    for index, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(lambda *_, index=index: calls.__setitem__(index, calls[index] + 1))
    return calls


@pytest.mark.parametrize("passes", [PASSES, 1])
def test_a_forward_calls_each_looped_block_once_per_pass(passes):
    model = _tiny(passes)
    calls = _count_block_calls(model)
    with torch.no_grad():
        model(input_ids=_input_ids())
    assert tuple(calls.values()) == tuple(passes if START <= i < END else 1 for i in range(DEPTH))


@pytest.mark.parametrize("reentrant", [True, False])
def test_a_checkpointed_backward_recomputes_each_pass_once(reentrant):
    """Each call is its own checkpoint frame, so the backward replays the three calls of a looped layer, once each."""
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    calls = _count_block_calls(model)
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)
    gates = [
        param.grad for name, param in model.named_parameters() if "_message_gate." in name or "message_input." in name
    ]
    assert gates and all(grad is not None and grad.abs().sum() > 0 for grad in gates), "a later pass took no gradient"


def _training_step(model, *, reentrant: bool | None) -> tuple[int, torch.Tensor, dict[str, torch.Tensor]]:
    """The bytes a training forward keeps for its backward (each distinct non-parameter storage autograd saves or a
    layer checkpoint holds as a positional input for its recompute), the loss and the gradients. ``reentrant`` None
    runs without checkpoints."""
    static = {tensor.untyped_storage().data_ptr() for tensor in (*model.parameters(), *model.buffers())}
    kept: dict[int, int] = {}

    def keep(tensor):
        if isinstance(tensor, torch.Tensor) and tensor.numel():
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in static:
                kept[storage.data_ptr()] = storage.nbytes()
        return tensor

    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        for layer in model.model.layers:

            def holding_inputs(function, *args, _checkpoint=layer._gradient_checkpointing_func, **kwargs):
                for arg in args:
                    keep(arg)
                return _checkpoint(function, *args, **kwargs)

            layer._gradient_checkpointing_func = holding_inputs
    with torch.autograd.graph.saved_tensors_hooks(keep, lambda tensor: tensor):
        loss = model(input_ids=_input_ids(), labels=_input_ids()).loss
    loss.backward()
    grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
    return sum(kept.values()), loss.detach(), grads


@pytest.mark.parametrize("passes", [2, PASSES])
@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non-reentrant"])
def test_a_looped_layer_reads_its_messages_inside_its_checkpoint(monkeypatch, reentrant, passes):
    """Run in the backbone's forward, outside every checkpoint, the message read keeps its fp32 block stack, its norm
    and its four fp32 messages (those as the layer checkpoint's input) for the backward, once per looped layer of every
    later pass. Inside the layer's checkpoint it keeps only its inputs, the previous pass's states and a view of the
    query parameter, and the loss and every gradient stay bit for bit those of the read outside."""
    kept, loss, grads = _training_step(_tiny(passes), reentrant=reentrant)
    _, reference_loss, reference_grads = _training_step(_tiny(passes), reentrant=None)
    # Built first, as building the tiny model applies the family's patches.
    model = _tiny(passes)
    with monkeypatch.context() as outside:
        outside.setattr(
            loop_modeling.Inkling2LoopMessageAttentionResidual, "forward", _message_attention_residual_forward
        )
        kept_outside, loss_outside, grads_outside = _training_step(model, reentrant=reentrant)

    hidden = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    reads = (passes - 1) * (END - START)
    # A read stacks the previous pass's one finished block and its partial one (fp32), normalizes the stack, and
    # returns four fp32 messages. Read inside, each later pass's layers keep that partial one as an input.
    read_bytes = BATCH * SEQ * hidden * 4 * (2 + 2 + 4)
    partial_bytes = BATCH * SEQ * hidden * 4
    assert kept_outside - kept >= reads * read_bytes - (passes - 1) * partial_bytes, (kept_outside, kept)

    assert torch.equal(loss, loss_outside)
    assert grads.keys() == grads_outside.keys() == reference_grads.keys()
    assert grads["model.message_input.query"].abs().sum() > 0, "premise: the later passes read messages"
    assert not [name for name, grad in grads.items() if not torch.equal(grad, grads_outside[name])]
    assert torch.equal(loss, reference_loss)
    for name, grad in grads.items():
        # A reentrant checkpoint sums a parameter's gradient over separate backward calls, in another order.
        torch.testing.assert_close(grad, reference_grads[name], rtol=1e-5, atol=1e-7, msg=name)


def test_layer_passes_and_parameter_calls():
    model = _tiny(composite=True)
    assert layer_passes(model.config) == EXPECTED_PASSES
    calls = parameter_calls(model)
    named = {name: calls.get(id(param), 1) for name, param in model.named_parameters()}
    text = "model.language_model"
    assert named[f"{text}.layers.{START}.self_attn.q_proj.linear.weight"] == PASSES
    assert named[f"{text}.layers.{START}.mlp.experts.gate_up_proj"] == PASSES
    # The message gates and the message read run in the passes after the first.
    assert named[f"{text}.layers.{START}.q_message_gate.down_proj.weight"] == PASSES - 1
    assert named[f"{text}.message_input.query"] == PASSES - 1
    assert named[f"{text}.layers.0.self_attn.q_proj.linear.weight"] == 1
    assert all(count == 1 for name, count in named.items() if "vision_tower" in name)


def test_the_attention_layout_counts_every_pass():
    model = _tiny()
    looped = attention_layout(model)
    assert len(looped.layers) == sum(EXPECTED_PASSES)
    assert len(attention_layout_from_config(model.config).layers) == sum(EXPECTED_PASSES)
    once = attention_layout(_tiny(1))
    assert len(once.layers) == DEPTH
    assert looped.flops_per_token(SEQ) > once.flops_per_token(SEQ)


def _calls_by_name(name: str) -> int:
    """A parameter's calls per forward, read off its name and the tiny config alone: a looped layer's run once per
    pass, its message gates and the backbone's message read once per later pass."""
    if "message_input." in name:
        return PASSES - 1
    match = re.search(r"\.layers\.(\d+)\.", name)
    if match is None or not START <= int(match.group(1)) < END:
        return 1
    return PASSES - 1 if "_message_gate." in name else PASSES


# The attention projections everywhere and the message gates' projections in the looped layers.
_LORA_TARGETS = r".*(self_attn\.(q_proj|o_proj)\.linear|_message_gate\.(forget_gate_proj|message_gate_proj))"


def _is_expert_by_name(name: str) -> bool:
    """A routed expert's weight, read off its name alone: the sparsity factor scales these."""
    return ".mlp.experts." in name and "shared" not in name


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_the_flops_count_a_parameter_once_per_call(lora):
    """The 6N term over the trainable parameters and the 4N term over the frozen ones, each as many times as it runs:
    the looped layers' three times, their message gates twice, a looped adapter as often as its base."""
    model = _tiny()
    if lora:
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_LORA_TARGETS))
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    named = dict(model.named_parameters())
    expected = sum(
        param.numel() * _calls_by_name(name) * (6.0 if param.requires_grad else 4.0) for name, param in named.items()
    )
    if lora:
        looped_adapters = [name for name in named if "lora_" in name and _calls_by_name(name) > 1]
        assert any("_message_gate." in name for name in looped_adapters), "premise: an adapter runs twice"
        assert any("self_attn." in name for name in looped_adapters), "premise: an adapter runs three times"
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)
    # The parameter counts stay counts: each parameter once.
    assert flops.local_params == sum(param.numel() for param in named.values())


def test_the_active_flops_thin_every_call_of_an_expert_weight():
    """Each call of a routed expert's weight runs only ``top_k`` of the experts, the looped layers' later passes as
    much as their first."""
    model = _tiny()
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    duty = TOP_K / TINY_INKLING2_LOOP_TEXT["n_routed_experts"]
    named = dict(model.named_parameters())
    assert any(_is_expert_by_name(name) and _calls_by_name(name) > 1 for name in named), "premise: a looped expert"
    expected = sum(
        6.0 * param.numel() * _calls_by_name(name) * (duty if _is_expert_by_name(name) else 1.0)
        for name, param in named.items()
    )
    assert flops.active_model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


# Stands in for the weights of one EP layer's frozen quantized banks (Mini at EP >= 2), which no parameter holds.
_BANK_WEIGHTS = 1_000_003


def test_a_frozen_bank_counts_once_per_call(monkeypatch):
    """A frozen bank's weights are buffers, so no parameter count carries their repeats: the 4N term takes each
    layer's bank once per call of that layer."""
    model = _tiny()
    apply_ep_layers(model, single_process_ep_config())
    monkeypatch.setattr(EPInkling2LoopMoELayer, "frozen_bank_weight_count", lambda self: _BANK_WEIGHTS)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    layers = [name for name, module in model.named_modules() if isinstance(module, EPInkling2LoopMoELayer)]
    assert any(_calls_by_name(f"{name}.") > 1 for name in layers), "premise: a looped layer holds a bank"
    expected = sum(6.0 * param.numel() * _calls_by_name(name) for name, param in model.named_parameters())
    expected += sum(4.0 * _BANK_WEIGHTS * _calls_by_name(f"{name}.") for name in layers)
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


def test_a_model_without_parameters_counts_each_call_of_a_layer():
    """The 12·d²·L stand-in a meta model takes counts L as the layer calls, a looped layer once per pass."""
    shell = torch.nn.Module()
    shell.config = _tiny().config
    hidden = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    assert _linear_flops_per_token(shell, 0.0, 0.0) == 6.0 * 12 * hidden * hidden * sum(EXPECTED_PASSES)


def test_an_adapter_on_each_message_gate_projection_takes_a_gradient():
    """The message gate's three projections run through each module's own call, which a PEFT adapter wraps: an adapter
    on any of them trains, where a forward reading the projection's weight directly would skip it. A target list naming
    ``down_proj`` matches the gate's own ``down_proj`` too."""
    projections = {"down_proj", "forget_gate_proj", "message_gate_proj"}
    targets = rf".*_message_gate\.({'|'.join(sorted(projections))})"
    model = get_peft_model(_tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    adapters = {name: param.grad for name, param in model.named_parameters() if "lora_B" in name}
    adapted = {name.split("_message_gate.")[1].split(".")[0] for name in adapters}
    assert adapted == projections, f"premise: adapters on every gate projection, got {sorted(adapted)}"
    untrained = sorted(name for name, grad in adapters.items() if grad is None or not grad.abs().sum() > 0)
    assert not untrained, untrained


def _message_query_adapter_grads(reentrant: bool | None) -> dict[str, torch.Tensor | None]:
    """A LoRA on the parameter ``message_input.query`` alone, which changes the loss: a training step's forward runs
    with it, as a forward without gradient does. Returns the adapter's gradients. ``reentrant`` None runs without
    checkpoints."""
    model = get_peft_model(
        _tiny(),
        LoraConfig(
            r=2, lora_alpha=4, target_modules=[], target_parameters=["message_input.query"], init_lora_weights=False
        ),
    )
    if reentrant is not None:
        model.get_base_model().gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": reentrant}
        )
    with torch.no_grad():
        adapted = model(input_ids=_input_ids(), labels=_input_ids()).loss
        with model.disable_adapter():
            base = model(input_ids=_input_ids(), labels=_input_ids()).loss
    assert not torch.equal(adapted, base), "premise: the adapter changes the loss"
    loss = model(input_ids=_input_ids(), labels=_input_ids()).loss
    assert torch.equal(loss.detach(), adapted), "the forward with gradient ran without the adapter"
    loss.backward()
    return {name: param.grad for name, param in model.named_parameters() if param.requires_grad}


@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non-reentrant"])
def test_an_adapter_on_the_message_query_trains(reentrant):
    """PEFT's adapter on the parameter ``message_input.query`` applies only for the length of the module's call, which
    takes the looped layer's query slice: a training forward runs with the adapter, and the adapter takes a gradient,
    under checkpoints the one it takes without them."""
    grads = _message_query_adapter_grads(None)
    assert grads and all(grad is not None and grad.abs().sum() > 0 for grad in grads.values()), grads
    checkpointed_grads = _message_query_adapter_grads(reentrant)
    assert checkpointed_grads.keys() == grads.keys()
    for name, grad in checkpointed_grads.items():
        assert grad is not None, name
        # A reentrant checkpoint sums a parameter's gradient over separate backward calls, in another order.
        torch.testing.assert_close(grad, grads[name], rtol=1e-5, atol=1e-7, msg=name)


def test_the_balancer_records_each_layers_passes():
    """``BalancingBiasCallback`` reads the passes off the EP layers it balances, so its counts record names them as
    the metrics callback's does."""
    model = apply_ep_layers(_tiny(), single_process_ep_config())
    for layer in ep_layers(model):
        assert layer.enable_bias_balancing()
    callback = BalancingBiasCallback()
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    assert callback._layer_passes == list(EXPECTED_PASSES)


@pytest.mark.parametrize("reentrant", [None, True])
def test_the_counts_record_names_each_layers_passes(reentrant):
    """A looped layer's row holds tokens x top_k x its passes, and the record says how many passes; a checkpoint
    recompute adds nothing."""
    model = _tiny()
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert record["passes_per_layer"] == list(EXPECTED_PASSES)
    assert [sum(layer) for layer in record["counts"]] == [BATCH * SEQ * TOP_K * count for count in EXPECTED_PASSES]


def test_a_model_that_loops_nothing_records_no_passes():
    model = _tiny(1)
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert "passes_per_layer" not in record


def test_pp_refuses_mini_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2LoopTextModel is refused for pipeline parallelism"):
        reject_unsupported_pp_structure(model)


def test_cp_refuses_minis_convolutions_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(CPConfigError, match="Inkling2Loop(Dynamic)?ShortConvolution"):
        reject_unsupported_ulysses_model(model, 2)


def test_tp_refuses_minis_attention():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2Loop(Sliding|Full)Attention"):
        reject_unshardable_tp_model(model, 2)


@pytest.mark.parametrize("composite", [False, True])
def test_mtp_refuses_mini_by_name(composite):
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    with torch.device("meta"):
        model = tiny_family_model(family)
    with pytest.raises(ValueError, match="mtp_loss_weight cannot train 'inkling2_loop.*three-layer draft head"):
        require_mtp_head_spec(model.config)


def test_the_message_query_fan_in_matches_transformers():
    generator = torch.Generator().manual_seed(3)
    loop_layers, hidden = END - START, TINY_INKLING2_LOOP_TEXT["hidden_size"]
    queries = torch.randn(2 * loop_layers, hidden, generator=generator)
    key_value = torch.randn(2 * loop_layers, hidden, generator=generator)
    sources = ["middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"]
    expected = Inkling2LoopMergeMessageQueries().convert(
        {sources[0]: queries, sources[1]: key_value}, sources, ["message_input.query"]
    )["message_input.query"]
    merged = MergeMessageQueries(siblings=(sources[1],)).combine(queries, [key_value])
    assert merged.shape == (loop_layers, 4, hidden)
    assert torch.equal(merged, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
