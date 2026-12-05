#!/usr/bin/env python
"""PEFT's ``ensure_weight_tying`` gives a tied pair one ``modules_to_save`` copy, which FSDP2 holds as one DTensor under
both halves' names. On two gloo ranks the gathered adapter save writes PEFT's own key set, PEFT's load takes it, the
resume restores it onto the sharded copy with the halves still one tensor, and the in-memory merge exports it tied."""

import json
import os

import pytest
import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.parallel.adapters import live_adapter_tensors, restore_adapters, save_peft_adapters
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from tests.common.checkpoint_io import safetensors_state_dict, save_context
from tests.common.gloo import run_gloo_ranks
from tests.common.grown_vocab import build_word_level_checkpoint
from tests.common.parallelism import make_parallelism_config

WORLD = 2
POLICY = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
EMBED_KEY = "base_model.model.model.embed_tokens.weight"
HEAD_KEY = "base_model.model.lm_head.weight"
IDS = [[5, 9, 2, 7, 11, 3]]


def _halves_share_one_copy(model: PeftModel) -> bool:
    head, embedding = model.get_output_embeddings(), model.get_input_embeddings()
    return head.modules_to_save["default"].weight is embedding.modules_to_save["default"].weight


def _trained(base_dir: str, half: str, *, seed: int) -> PeftModel:
    """Every tensor the adapter saves drawn from ``seed``, alike on every rank."""
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    peft_config = LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj"], modules_to_save=[half], ensure_weight_tying=True
    )
    peft_model = get_peft_model(model, peft_config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for tensor in live_adapter_tensors(peft_model).values():
            tensor.copy_(torch.randn(tensor.shape, generator=generator))
    assert _halves_share_one_copy(peft_model), "premise: ensure_weight_tying gives both halves one copy"
    return peft_model


def _sharded(peft_model: PeftModel) -> PeftModel:
    apply_fsdp2_per_layer(peft_model, init_device_mesh("cpu", (WORLD,)), POLICY, False, IdentityParamSet())
    shared = peft_model.get_input_embeddings().modules_to_save["default"].weight
    assert isinstance(shared, DTensor), "premise: FSDP2 shards the copy"
    assert _halves_share_one_copy(peft_model), "the FSDP2 wrap split the copy both halves share"
    return peft_model


def _save_and_restore(rank: int, base_dir: str, root: str, half: str) -> None:
    trained = _trained(base_dir, half, seed=1)
    expected = {key: tensor.detach().clone() for key, tensor in live_adapter_tensors(trained).items()}
    if rank == 0:
        trained.save_pretrained(os.path.join(root, "peft_own"))
        with torch.no_grad():
            torch.save(trained(input_ids=torch.tensor(IDS)).logits, os.path.join(root, "trained_logits.pt"))
    _sharded(trained)
    pc = make_parallelism_config(world_size=WORLD, gpus_per_node=WORLD, rank=rank)
    # A training checkpoint keeps the live fp32, which the resume and PEFT's own save of this model hold.
    context = save_context(trained, pc, toolkit_fsdp2=True, is_save_rank=rank == 0, training_checkpoint=True)
    save_peft_adapters(context, os.path.join(root, "gathered"))

    fresh = _sharded(_trained(base_dir, half, seed=2))
    assert restore_adapters(os.path.join(root, "gathered"), fresh, is_cp_mode=False) is not None
    restored = {key: tensor.full_tensor() for key, tensor in live_adapter_tensors(fresh).items()}
    assert sorted(restored) == sorted(expected)
    stale = sorted(key for key, tensor in restored.items() if not torch.equal(tensor, expected[key]))
    assert not stale, f"the resume left {stale} off the saved adapter"
    assert _halves_share_one_copy(fresh), "the resume split the copy both halves share"
    dist.barrier()


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory) -> str:
    directory = str(tmp_path_factory.mktemp("tied_base"))
    build_word_level_checkpoint(directory, tied=True)
    return directory


@pytest.mark.parametrize("half", ["embed_tokens", "lm_head"])
def test_one_copy_both_halves_share_saves_resumes_and_merges_tied_under_fsdp2(base_dir, tmp_path, half):
    run_gloo_ranks(_save_and_restore, WORLD, base_dir, str(tmp_path), half)
    gathered_dir = str(tmp_path / "gathered")
    gathered = load_file(os.path.join(gathered_dir, ADAPTER_SAFETENSORS_FILE))
    own = load_file(os.path.join(tmp_path, "peft_own", ADAPTER_SAFETENSORS_FILE))
    assert {EMBED_KEY, HEAD_KEY} <= set(gathered), sorted(gathered)
    assert sorted(gathered) == sorted(own), "the gathered save's keys differ from PEFT's own save"
    differing = sorted(key for key in own if not torch.equal(gathered[key], own[key]))
    assert not differing, f"the gathered save's values differ from PEFT's own save: {differing}"

    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    loaded = PeftModel.from_pretrained(base, gathered_dir)
    assert _halves_share_one_copy(loaded), "PEFT's load split the copy both halves share"
    assert torch.equal(loaded.get_input_embeddings().modules_to_save["default"].weight, gathered[EMBED_KEY])

    AutoTokenizer.from_pretrained(base_dir).save_pretrained(gathered_dir)
    merged_dir = str(tmp_path / "merged")
    merge_peft_adapter(gathered_dir, merged_dir, dtype=torch.float32, verbose=False)
    with open(os.path.join(merged_dir, "config.json")) as handle:
        assert json.load(handle)["tie_word_embeddings"], "the merge untied a pair training computed as one weight"
    assert {key for key in safetensors_state_dict(merged_dir) if "embed" in key or "lm_head" in key} == {
        "model.embed_tokens.weight"
    }
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32)
    with torch.no_grad():
        served = merged(input_ids=torch.tensor(IDS)).logits
    torch.testing.assert_close(served, torch.load(tmp_path / "trained_logits.pt"), rtol=1e-5, atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
