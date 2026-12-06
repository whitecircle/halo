#!/usr/bin/env python
"""A training run refuses, before its first step, an output volume that cannot hold its rotation peak of checkpoints:
rotation deletes the oldest only after the new save, so ``save_total_limit`` + 1 coexist."""

import copy
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

import halo.checkpoint.parallel.disk_budget as disk_budget
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, RESUME_ADAPTER_DIR
from halo.checkpoint.parallel.adapters import save_expert_lora_adapters, save_peft_adapters, save_resume_adapter
from halo.checkpoint.parallel.disk_budget import (
    estimate_checkpoint_bytes,
    estimate_model_bytes,
    verify_checkpoint_disk_space,
)
from halo.distributed.expert_parallel import config as ep_config_module
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE, expert_lora_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError
from halo.model_loading.parallel.peft_setup import apply_expert_lora_trainability
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.checkpoint_io import save_context
from tests.common.ep_stubs import no_ep_dispatcher
from tests.common.parallelism import make_parallelism_config, single_process_ep_config, stubbed_rank_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model, word_level_tokenizer

ITEMSIZE = 4  # fp32: the CPU runs here are not bf16
WORDS = ("solve", "the", "problem")


def _model() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(config)


def _numel(model) -> int:
    return sum(p.numel() for p in model.parameters())


def test_the_model_is_sized_from_its_config_not_its_live_shards():
    model = _model()
    assert estimate_model_bytes(model, torch.float32) == ITEMSIZE * _numel(model)
    assert estimate_model_bytes(model, torch.bfloat16) == 2 * _numel(model)


def test_a_full_checkpoint_is_the_weights_plus_two_moments_per_trainable_parameter():
    model = _model()
    ctx = save_context(model)
    full = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=False)
    weights_only = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=False, writes_optimizer_shards=False)
    assert weights_only == ITEMSIZE * _numel(model)
    assert full == 3 * weights_only


def test_frozen_parameters_carry_no_optimizer_state():
    model = _model()
    for param in model.model.layers[0].parameters():
        param.requires_grad = False
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    ctx = save_context(model)
    full = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=False)
    assert full == ITEMSIZE * (_numel(model) + 2 * (_numel(model) - frozen))


def test_an_adapter_save_counts_the_adapters_alone():
    model = get_peft_model(_model(), LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    adapters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ctx = save_context(model)
    assert estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=False, writes_optimizer_shards=False) == (
        ITEMSIZE * adapters
    )
    assert estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=False) == (
        3 * ITEMSIZE * adapters
    )


def test_optimizer_shards_divide_over_the_nodes_of_a_node_local_filesystem(monkeypatch):
    model = _model()
    ctx = save_context(model)
    monkeypatch.setattr(disk_budget, "is_output_shared_filesystem", lambda: False)
    monkeypatch.setattr(disk_budget, "get_num_nodes", lambda: 4)
    weights = ITEMSIZE * _numel(model)
    sharded = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=True)
    whole = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=False)
    assert (sharded, whole) == (weights + 2 * weights // 4, 3 * weights)
    monkeypatch.setattr(disk_budget, "is_output_shared_filesystem", lambda: True)
    assert estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=True) == whole


_EXPERT_LORA = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)


def _adapter_run(model, peft_targets=()):
    """``model`` as an adapter run trains it: the base frozen, the expert adapters and any PEFT ones on
    ``peft_targets`` trainable."""
    for param in model.parameters():
        param.requires_grad_(False)
    if peft_targets:
        model = get_peft_model(model, LoraConfig(r=EXPERT_LORA_RANK_MULTIPLE, target_modules=list(peft_targets)))
    apply_expert_lora_trainability(model)
    return model


def _expert_lora_ranks(base, peft_targets=()):
    """``base`` with native expert adapters on one process, holding every expert, then as each rank of an EP group
    over stubbed process groups, holding its experts' slice: ``(whole, ep_size, [rank models])``."""
    whole = _adapter_run(
        apply_ep_layers(copy.deepcopy(base), single_process_ep_config(expert_lora=_EXPERT_LORA)), peft_targets
    )
    num_experts = expert_lora_layers(whole)[0][1].ep_config.num_experts
    ep_size = 4 if num_experts % 4 == 0 else 2
    ranks = []
    for rank in range(ep_size):
        config = stubbed_rank_ep_config(ep_size, ep_size, rank, num_experts, expert_lora=_EXPERT_LORA)
        with no_ep_dispatcher(), patch.object(ep_config_module, "supports_grouped_mm", return_value=False):
            ranks.append(_adapter_run(apply_ep_layers(copy.deepcopy(base), config), peft_targets))
    return whole, ep_size, ranks


def _ep_run(ep_size: int, **fields):
    return make_parallelism_config(
        world_size=ep_size, gpus_per_node=ep_size, ep_size=ep_size, expert_lora=_EXPERT_LORA, **fields
    )


def _written_bytes(adapter_dir: Path) -> int:
    """The saved adapter file's elements at fp32, the estimates' dtype here."""
    return ITEMSIZE * sum(t.numel() for t in load_file(str(adapter_dir / ADAPTER_SAFETENSORS_FILE)).values())


@pytest.mark.parametrize("family", sorted(TINY_MOE_FAMILIES))
def test_an_expert_lora_save_is_billed_on_every_ep_rank_for_the_file_its_gather_writes(family, tmp_path, monkeypatch):
    """Each rank holds its experts' adapters, while the save gathers every rank's into one file and a shared
    filesystem keeps one copy of each expert's moments."""
    monkeypatch.setattr(disk_budget, "is_output_shared_filesystem", lambda: True)
    torch.manual_seed(0)
    whole, ep_size, ranks = _expert_lora_ranks(tiny_family_model(TINY_MOE_FAMILIES[family]))
    save_expert_lora_adapters(save_context(whole, _ep_run(1), has_ep_layers=True, has_expert_lora=True), str(tmp_path))
    written = _written_bytes(tmp_path)

    for rank, model in enumerate(ranks):
        ctx = save_context(model, _ep_run(ep_size), has_ep_layers=True, has_expert_lora=True)
        weights = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=False, writes_optimizer_shards=True)
        full = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=True)
        assert (weights, full) == (written, 3 * written), f"rank {rank} of ep{ep_size}"


def test_a_mixed_adapter_save_is_billed_for_the_attention_adapters_beside_every_ranks_experts(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_budget, "is_output_shared_filesystem", lambda: True)
    torch.manual_seed(0)
    whole, ep_size, ranks = _expert_lora_ranks(tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"]), ("q_proj",))
    save_peft_adapters(save_context(whole, _ep_run(1), has_ep_layers=True, has_expert_lora=True), str(tmp_path))
    written = _written_bytes(tmp_path)

    for rank, model in enumerate(ranks):
        ctx = save_context(model, _ep_run(ep_size), has_ep_layers=True, has_expert_lora=True)
        full = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=True, writes_optimizer_shards=True)
        assert full == 3 * written, f"rank {rank} of ep{ep_size}"


@pytest.mark.parametrize("family", ["qwen3_moe", "glm4_moe_lite", "gpt_oss"])
def test_a_merge_on_save_checkpoint_is_billed_for_the_adapters_it_resumes_from(family, tmp_path):
    """Its merged weights serve, and the unmerged adapters beside them are what a resume reads."""
    torch.manual_seed(0)
    whole, ep_size, ranks = _expert_lora_ranks(tiny_family_model(TINY_MOE_FAMILIES[family]))
    merged = {"merge_expert_lora_on_save": True}
    save_resume_adapter(
        save_context(whole, _ep_run(1, **merged), has_ep_layers=True, has_expert_lora=True), str(tmp_path)
    )
    written = _written_bytes(tmp_path / RESUME_ADAPTER_DIR)

    for rank, model in enumerate(ranks):
        ctx = save_context(model, _ep_run(ep_size, **merged), has_ep_layers=True, has_expert_lora=True)
        weights = estimate_checkpoint_bytes(ctx, torch.float32, save_optimizer=False, writes_optimizer_shards=True)
        assert weights == estimate_model_bytes(model, torch.float32) + written, f"rank {rank} of ep{ep_size}"


def _verify(model, tmp_path, monkeypatch, *, free, limit, is_save_rank=True, optimizer=True):
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: free)
    verify_checkpoint_disk_space(
        save_context(model, is_save_rank=is_save_rank),
        str(tmp_path),
        torch.float32,
        save_total_limit=limit,
        save_optimizer=optimizer,
        writes_optimizer_shards=False,
    )


def _one_checkpoint(model) -> int:
    return 3 * ITEMSIZE * _numel(model)


def test_the_rotation_peak_is_the_limit_plus_one(tmp_path, monkeypatch):
    model = _model()
    per = _one_checkpoint(model)
    _verify(model, tmp_path, monkeypatch, free=3 * per + 10**6, limit=2)
    with pytest.raises(ValueError, match=r"3 more checkpoint\(s\).*ENOSPC"):
        _verify(model, tmp_path, monkeypatch, free=3 * per - 1, limit=2)


def _populate(tmp_path, steps):
    for step in steps:
        (tmp_path / f"checkpoint-{step}").mkdir()


def test_a_resume_is_billed_only_for_the_checkpoints_rotation_has_not_yet_made(tmp_path, monkeypatch):
    model = _model()
    per = _one_checkpoint(model)
    _populate(tmp_path, (10, 20, 30))
    _verify(model, tmp_path, monkeypatch, free=per + 10**6, limit=3)
    with pytest.raises(ValueError, match=r"1 more checkpoint\(s\)"):
        _verify(model, tmp_path, monkeypatch, free=per - 1, limit=3)


def test_a_partly_filled_output_dir_is_billed_for_the_rest_of_the_peak(tmp_path, monkeypatch):
    model = _model()
    per = _one_checkpoint(model)
    _populate(tmp_path, (10,))
    _verify(model, tmp_path, monkeypatch, free=2 * per + 10**6, limit=2)
    with pytest.raises(ValueError, match=r"2 more checkpoint\(s\)"):
        _verify(model, tmp_path, monkeypatch, free=2 * per - 1, limit=2)


def test_without_a_limit_only_the_next_save_is_checked(tmp_path, monkeypatch):
    model = _model()
    per = _one_checkpoint(model)
    _verify(model, tmp_path, monkeypatch, free=per + 10**6, limit=None)
    with pytest.raises(ValueError, match=r"1 more checkpoint\(s\)"):
        _verify(model, tmp_path, monkeypatch, free=per - 1, limit=None)


def test_a_thin_margin_warns_and_runs(tmp_path, monkeypatch, caplog):
    model = _model()
    per = _one_checkpoint(model)
    with caplog.at_level(logging.WARNING):
        _verify(model, tmp_path, monkeypatch, free=int(2 * per * 1.05), limit=1)
    assert any("margin" in record.getMessage() for record in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _verify(model, tmp_path, monkeypatch, free=2 * per * 2, limit=1)
    assert not caplog.records


def test_save_only_model_drops_the_optimizer_from_the_bill(tmp_path, monkeypatch):
    model = _model()
    free = 2 * ITEMSIZE * _numel(model) + 16
    _verify(model, tmp_path, monkeypatch, free=free, limit=1, optimizer=False)
    with pytest.raises(ValueError):
        _verify(model, tmp_path, monkeypatch, free=free, limit=1)


def test_a_rank_that_is_no_filesystems_writer_checks_nothing(tmp_path, monkeypatch):
    _verify(_model(), tmp_path, monkeypatch, free=0, limit=5, is_save_rank=False)


def test_a_model_the_shell_cannot_build_warns_instead_of_failing_the_run(tmp_path, monkeypatch, caplog):
    def unbuildable(*_args, **_kwargs):
        raise MetaShellBuildError("no shell")

    monkeypatch.setattr(disk_budget, "estimate_checkpoint_bytes", unbuildable)
    with caplog.at_level(logging.WARNING):
        _verify(_model(), tmp_path, monkeypatch, free=0, limit=5)
    assert any("Could not size" in record.getMessage() for record in caplog.records)


def test_a_bug_in_the_estimate_fails_the_run_instead_of_hiding_behind_a_warning(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(disk_budget, "estimate_checkpoint_bytes", broken)
    with pytest.raises(RuntimeError, match="bug"):
        _verify(_model(), tmp_path, monkeypatch, free=0, limit=5)


def _trainer(tmp_path, **config):
    tokenizer = word_level_tokenizer(WORDS)
    ids = tokenizer("solve the problem")["input_ids"]
    args = SFTConfig(
        output_dir=str(tmp_path / "out"),
        use_cpu=True,
        bf16=False,
        max_length=len(ids),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        eval_strategy="no",
        report_to="none",
        **config,
    )
    return DistributedSFTTrainer(
        model=_model(),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [ids] * 2, "labels": [ids] * 2}),
        processing_class=tokenizer,
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
        moe_balancing="none",
    )


def test_the_trainer_refuses_a_volume_too_small_for_its_saves_at_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 1000)
    with pytest.raises(ValueError, match="ENOSPC"):
        _trainer(tmp_path, save_strategy="steps", save_steps=1, save_total_limit=2)


def test_a_run_that_never_saves_is_not_judged_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 1000)
    _trainer(tmp_path, save_strategy="no")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
