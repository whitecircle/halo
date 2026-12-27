#!/usr/bin/env python
"""An adapter resume onto an FSDP2-sharded PEFT model writes the saved values into the live sharded adapters, on two
gloo ranks. PEFT gathers every DTensor it selects into a CPU copy, so a restore copying into what PEFT's selection
returns would land in temporaries and resume the adapters from initialization; the selection runs over meta stand-ins,
and a key PEFT answers with a tensor it derived from one is refused. On the EP path with ``reshard_after_forward=False``
(covering attention LoRA, ``modules_to_save`` and ``ep_size=1`` FSDP2-sharded expert LoRA), ``restore_adapters``
reshards FSDP2 before writing so a post-evaluation reload writes into the sharded DTensors instead of transient
unsharded buffers."""

import re

import pytest
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from halo.checkpoint.adapters import write_adapter_file, write_mixed_adapter_config
from halo.checkpoint.parallel import adapters as adapters_mod
from halo.checkpoint.parallel.adapters import live_adapter_tensors, restore_adapters
from halo.checkpoint.parallel.context import CheckpointLoadContext
from halo.checkpoint.parallel.resume_weights import load_resume_weights
from halo.distributed.expert_parallel.moe_layer.expert_lora import (
    EXPERT_LORA_RANK_MULTIPLE,
    expert_lora_checkpoint_shapes,
    expert_lora_layers,
)
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG, TINY_QWEN3_MOE_CONFIG
from tests.common.parallelism import make_parallelism_config, single_process_ep_config

WORLD = 2
EXPERT_LORA_SPEC = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)


def _saved_value(index: int, shape) -> torch.Tensor:
    return torch.full(tuple(shape), 0.5 + 0.01 * index)


def _sharded_lora_model(modules_to_save: list[str] | None) -> torch.nn.Module:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    peft_config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], modules_to_save=modules_to_save)
    model = get_peft_model(model, peft_config)
    mesh = init_device_mesh("cpu", (WORLD,))
    for layer in model.base_model.model.model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _restore_worker(rank: int, adapter_dir: str, modules_to_save: list[str] | None) -> None:
    model = _sharded_lora_model(modules_to_save)
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    assert params and all(isinstance(param, DTensor) for param in params.values()), "premise: sharded adapters"

    live = live_adapter_tensors(model)
    assert {id(tensor) for tensor in live.values()} == {id(param) for param in params.values()}, (
        "the restore's copy targets are not the live trained params"
    )

    keys = sorted(live)
    if rank == 0:
        model.peft_config["default"].save_pretrained(adapter_dir)
        write_adapter_file({key: _saved_value(i, live[key].shape) for i, key in enumerate(keys)}, adapter_dir)
    dist.barrier()
    assert restore_adapters(adapter_dir, model, is_cp_mode=False) is not None

    key_of = {id(tensor): key for key, tensor in live.items()}
    stale = [
        name
        for name, param in params.items()
        if not torch.equal(param.full_tensor(), _saved_value(keys.index(key_of[id(param)]), param.shape))
    ]
    assert not stale, f"{len(stale)} sharded adapters kept their pre-resume values, e.g. {stale[:2]}"


@pytest.mark.parametrize("modules_to_save", [None, ["lm_head"]], ids=["lora", "lora_and_modules_to_save"])
def test_resume_writes_the_live_sharded_adapters(tmp_path, modules_to_save):
    run_gloo_ranks(_restore_worker, WORLD, str(tmp_path), modules_to_save)


def _sharded_ep1_lora_model(modules_to_save: list[str] | None) -> torch.nn.Module:
    torch.manual_seed(0)
    config = Qwen3MoeConfig(**(TINY_QWEN3_MOE_CONFIG | {"num_hidden_layers": 2}))
    model = Qwen3MoeForCausalLM(config)
    model = apply_ep_layers(model, single_process_ep_config(expert_lora=EXPERT_LORA_SPEC))
    peft_config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], modules_to_save=modules_to_save)
    model = get_peft_model(model, peft_config)
    mesh = init_device_mesh("cpu", (WORLD,))
    for layer in model.base_model.model.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    return model


def _live_expert_lora_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    shapes = expert_lora_checkpoint_shapes(model)
    params = [param for _, layer in expert_lora_layers(model) for _, param in layer.expert_lora_named_params()]
    assert len(shapes) == len(params) and shapes, "premise: ep_size=1 expert LoRA layers exist"
    result: dict[str, torch.Tensor] = {}
    for (key, shape), param in zip(shapes.items(), params, strict=True):
        assert tuple(param.shape) == shape, f"shape mismatch for {key}: {tuple(param.shape)} != {shape}"
        result[key] = param
    return result


def _ep_post_eval_restore_worker(rank: int, adapter_dir: str, modules_to_save: list[str] | None) -> None:
    model = _sharded_ep1_lora_model(modules_to_save)
    attn_before = live_adapter_tensors(model)
    expert_before = _live_expert_lora_tensors(model)
    all_before = {**attn_before, **expert_before}
    assert attn_before and expert_before, "premise: both attention and ep_size=1 expert LoRA adapters exist"
    assert all(isinstance(tensor, DTensor) for tensor in all_before.values()), "premise: all adapters start sharded"

    keys = sorted(all_before)
    expected = {key: _saved_value(i, all_before[key].shape) for i, key in enumerate(keys)}
    if rank == 0:
        write_mixed_adapter_config(model.peft_config["default"], EXPERT_LORA_SPEC, adapter_dir)
        write_adapter_file(expected, adapter_dir)
    dist.barrier()

    # Final evaluation runs forward-only under no_grad with reshard_after_forward=False, leaving FSDP2 unsharded.
    with torch.no_grad():
        model(input_ids=torch.tensor([[1, 2, 3, 4]]))
    trainable_after_eval = [param for param in model.parameters() if param.requires_grad]
    assert trainable_after_eval and all(not isinstance(param, DTensor) for param in trainable_after_eval), (
        "premise: forward-only eval left every adapter parameter unsharded"
    )

    pc = make_parallelism_config(
        world_size=WORLD, gpus_per_node=WORLD, rank=rank, ep_size=1, expert_lora=EXPERT_LORA_SPEC
    )
    ctx = CheckpointLoadContext(
        model=model,
        optimizer=None,
        lr_scheduler=None,
        parallelism_config=pc,
        has_ep_layers=True,
        fsdp_wrapped=True,
        tp_rank=0,
        super_load_optimizer_and_scheduler=lambda *a, **k: None,
    )
    assert load_resume_weights(ctx, adapter_dir, model, for_best_model=True) is True

    # CheckpointingMixin.save_model() reshards before reading live parameters.
    reshard_fsdp2_modules(model)
    after = {**live_adapter_tensors(model), **_live_expert_lora_tensors(model)}
    assert set(after) == set(expected)
    assert all(isinstance(tensor, DTensor) for tensor in after.values()), "reshard must restore sharded DTensors"
    stale = [key for key in keys if not torch.equal(after[key].full_tensor(), expected[key])]
    assert not stale, f"{len(stale)}/{len(keys)} adapters reverted after reshard, e.g. {stale[:3]}"


@pytest.mark.parametrize("modules_to_save", [None, ["lm_head"]], ids=["lora", "lora_and_modules_to_save"])
def test_ep_best_model_restore_after_eval_writes_sharded_adapters(tmp_path, modules_to_save):
    run_gloo_ranks(_ep_post_eval_restore_worker, WORLD, str(tmp_path), modules_to_save)


def test_a_key_peft_answers_with_a_tensor_derived_from_a_stand_in_is_refused(monkeypatch):
    """A restore's copy into a meta tensor writes nothing and raises nothing."""
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    select = adapters_mod.get_peft_model_state_dict
    derived = sorted(select(model))[1]

    def selection_deriving_one_key(*args, **kwargs):
        selected = select(*args, **kwargs)
        return {**selected, derived: selected[derived].clone()}

    monkeypatch.setattr(adapters_mod, "get_peft_model_state_dict", selection_deriving_one_key)
    with pytest.raises(RuntimeError, match=rf"built from the meta stand-ins(?s:.*){re.escape(derived)}"):
        live_adapter_tensors(model)


def test_a_key_peft_answers_with_a_tensor_it_read_itself_is_kept(monkeypatch):
    """PEFT reads a buffer the selection lacks off the module, which is the live tensor already."""
    base = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    select = adapters_mod.get_peft_model_state_dict
    read_by_peft = torch.ones(3)
    monkeypatch.setattr(
        adapters_mod,
        "get_peft_model_state_dict",
        lambda *args, **kwargs: {**select(*args, **kwargs), "kept": read_by_peft},
    )

    assert live_adapter_tensors(model)["kept"] is read_by_peft


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
