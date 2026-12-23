#!/usr/bin/env python
"""A training run refuses, before its first step, an output volume that cannot hold its rotation peak of checkpoints:
rotation deletes the oldest only after the new save, so ``save_total_limit`` + 1 coexist."""

import contextlib
import copy
import datetime
import functools
import logging
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

import halo.checkpoint.parallel.disk_budget as disk_budget
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, RESUME_ADAPTER_DIR
from halo.checkpoint.parallel.adapters import save_expert_lora_adapters, save_peft_adapters, save_resume_adapter
from halo.checkpoint.parallel.disk_budget import (
    estimate_model_bytes,
    estimate_weight_bytes,
    optimizer_bytes_across_ranks,
    verify_checkpoint_disk_space,
)
from halo.checkpoint.parallel.optimizer import OptimizerShardStore
from halo.checkpoint.parallel.save import save_checkpoint
from halo.distributed import fsdp
from halo.distributed.expert_parallel import config as ep_config_module
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE, expert_lora_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.mesh import build_dp_mesh
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError
from halo.model_loading.parallel.peft_setup import apply_expert_lora_trainability
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.checkpoint_io import save_context, shard_store_context
from tests.common.ep_stubs import no_ep_dispatcher
from tests.common.gloo import gloo_rank_results
from tests.common.parallelism import make_parallelism_config, single_process_ep_config, stubbed_rank_ep_config
from tests.common.replica_start import ModeLadder
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model, word_level_tokenizer

ITEMSIZE = 4  # fp32: the CPU runs here are not bf16
WORDS = ("solve", "the", "problem")


def _model(**overrides) -> Qwen3ForCausalLM:
    tiny = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
    }
    return Qwen3ForCausalLM(Qwen3Config(**{**tiny, **overrides}))


def _numel(model) -> int:
    return sum(p.numel() for p in model.parameters())


def test_the_model_is_sized_from_its_config_not_its_live_shards():
    model = _model()
    assert estimate_model_bytes(model, torch.float32) == ITEMSIZE * _numel(model)
    assert estimate_model_bytes(model, torch.bfloat16) == 2 * _numel(model)


def test_a_full_checkpoint_is_the_weights_plus_two_moments_per_trainable_parameter():
    model = _model()
    ctx = save_context(model)
    weights = estimate_weight_bytes(ctx, torch.float32)
    assert weights == ITEMSIZE * _numel(model)
    assert optimizer_bytes_across_ranks(ctx, writes_optimizer_shards=False) == 2 * weights


def test_frozen_parameters_carry_no_optimizer_state():
    model = _model()
    for param in model.model.layers[0].parameters():
        param.requires_grad = False
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    ctx = save_context(model)
    assert optimizer_bytes_across_ranks(ctx, writes_optimizer_shards=False) == 2 * ITEMSIZE * (_numel(model) - frozen)


def test_moments_are_billed_at_the_dtype_the_optimizer_keeps_them_in():
    """fp32 masters in a bf16 run hold fp32 moments."""
    model = _model().to(torch.bfloat16)
    model.model.layers[0].float()
    optimizer = AdamWBF16(model.named_parameters(), lr=1e-3, use_triton=False)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    moments = sum(state[key].nbytes for state in optimizer.state.values() for key in ("exp_avg", "exp_avg_sq"))
    assert moments > 2 * 2 * _numel(model), "premise: some moments are wider than bf16"
    assert optimizer_bytes_across_ranks(save_context(model), writes_optimizer_shards=False) == moments


def test_an_adapter_save_counts_the_adapters_alone():
    model = get_peft_model(_model(), LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    adapters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ctx = save_context(model)
    assert estimate_weight_bytes(ctx, torch.float32) == ITEMSIZE * adapters
    assert optimizer_bytes_across_ranks(ctx, writes_optimizer_shards=False) == 2 * ITEMSIZE * adapters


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
def test_an_expert_lora_save_is_billed_on_every_ep_rank_for_the_file_its_gather_writes(family, tmp_path):
    """Each rank holds its experts' adapters, while the save gathers every rank's into one file; their moments go to
    the ranks' own shards."""
    torch.manual_seed(0)
    whole, ep_size, ranks = _expert_lora_ranks(tiny_family_model(TINY_MOE_FAMILIES[family]))
    save_expert_lora_adapters(save_context(whole, _ep_run(1), has_ep_layers=True, has_expert_lora=True), str(tmp_path))
    written = _written_bytes(tmp_path)

    # Ling's config builds the adapters at bf16.
    contexts = [
        save_context(model.float(), _ep_run(ep_size), has_ep_layers=True, has_expert_lora=True) for model in ranks
    ]
    assert [estimate_weight_bytes(ctx, torch.float32) for ctx in contexts] == [written] * ep_size
    # One process holds each rank's model in turn, so each call returns that rank's own part of the sum.
    assert sum(optimizer_bytes_across_ranks(ctx, writes_optimizer_shards=True) for ctx in contexts) == 2 * written


def test_a_mixed_adapter_save_is_billed_for_the_attention_adapters_beside_every_ranks_experts(tmp_path):
    torch.manual_seed(0)
    whole, ep_size, ranks = _expert_lora_ranks(tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"]), ("q_proj",))
    save_peft_adapters(save_context(whole, _ep_run(1), has_ep_layers=True, has_expert_lora=True), str(tmp_path))
    written = _written_bytes(tmp_path)

    for rank, model in enumerate(ranks):
        ctx = save_context(model, _ep_run(ep_size), has_ep_layers=True, has_expert_lora=True)
        assert estimate_weight_bytes(ctx, torch.float32) == written, f"rank {rank} of ep{ep_size}"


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
        weights = estimate_weight_bytes(ctx, torch.float32)
        assert weights == estimate_model_bytes(model, torch.float32) + written, f"rank {rank} of ep{ep_size}"


def _verify(model, tmp_path, monkeypatch, *, free, limit, is_save_rank=True, optimizer=True, adamw=True, **bill):
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: free)
    verify_checkpoint_disk_space(
        save_context(model, is_save_rank=is_save_rank),
        str(tmp_path),
        torch.float32,
        save_total_limit=limit,
        save_optimizer=optimizer,
        writes_optimizer_shards=False,
        optimizer_is_adamw=adamw,
        **bill,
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


def test_another_optimizers_run_is_refused_on_its_weights_alone_and_warned_on_the_moments(
    tmp_path, monkeypatch, caplog
):
    """The bill counts AdamW's two moments, which Muon, FlashAdamW or SGD do not keep."""
    model = _model()
    weights = ITEMSIZE * _numel(model)
    with caplog.at_level(logging.WARNING):
        _verify(model, tmp_path, monkeypatch, free=2 * weights, limit=1, adamw=False)
    warnings = [r.getMessage() for r in caplog.records if r.name == disk_budget.__name__]
    assert ["two moments per trainable parameter that AdamW keeps" in warning for warning in warnings] == [True]
    with pytest.raises(ValueError, match="save_only_model"):
        _verify(model, tmp_path, monkeypatch, free=2 * weights, limit=1)
    for adamw in (True, False):
        with pytest.raises(ValueError, match="weights alone"):
            _verify(model, tmp_path, monkeypatch, free=2 * weights - 1, limit=1, adamw=adamw)


@pytest.mark.parametrize(
    ("limit", "saves_per_full_state", "copies", "full_states"),
    [(3, 2, 4, 2), (3, 3, 4, 2), (2, 3, 3, 1), (5, 1, 6, 6), (None, 4, 1, 1)],
    ids=["two-in-four", "both-ends-of-an-interval", "one-in-three", "every-save", "no-limit"],
)
def test_a_weights_only_run_is_billed_the_optimizer_state_of_its_full_states(
    tmp_path, monkeypatch, limit, saves_per_full_state, copies, full_states
):
    """Any ``copies`` consecutive saves hold a full state every ``saves_per_full_state``, rounded up."""
    model = _model()
    weights = ITEMSIZE * _numel(model)
    needed = copies * weights + full_states * 2 * weights
    billed = {"limit": limit, "optimizer": False, "saves_per_full_state": saves_per_full_state}
    _verify(model, tmp_path, monkeypatch, free=2 * needed, **billed)
    with pytest.raises(ValueError, match=rf"{copies} more checkpoint\(s\).*{full_states} of them full states"):
        _verify(model, tmp_path, monkeypatch, free=needed - 1, **billed)
    _verify(model, tmp_path, monkeypatch, free=needed - 1, limit=limit, optimizer=False)


def test_a_rank_that_is_no_filesystems_writer_checks_nothing(tmp_path, monkeypatch):
    _verify(_model(), tmp_path, monkeypatch, free=0, limit=5, is_save_rank=False)


def test_a_model_the_shell_cannot_build_warns_instead_of_failing_the_run(tmp_path, monkeypatch, caplog):
    def unbuildable(*_args, **_kwargs):
        raise MetaShellBuildError("no shell")

    monkeypatch.setattr(disk_budget, "estimate_model_bytes", unbuildable)
    with caplog.at_level(logging.WARNING):
        _verify(_model(), tmp_path, monkeypatch, free=0, limit=5)
    assert any("Could not size" in record.getMessage() for record in caplog.records)


def test_a_bug_in_the_estimate_fails_the_run_instead_of_hiding_behind_a_warning(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(disk_budget, "estimate_model_bytes", broken)
    with pytest.raises(RuntimeError, match="bug"):
        _verify(_model(), tmp_path, monkeypatch, free=0, limit=5)


WORLD = 4
RANKS_PER_NODE = 2
# The mode ladder's wraps over two nodes of one NVLink domain each: one shard set over the world, one per node (a
# replica each), and one EP group per node, whose experts are replicas and whose other parameters shard inside the group.
LAYOUTS = {
    "fsdp2": {},
    "hsdp": {"use_hsdp": True},
    "ep2": {"ep_size": 2},
}
# The check may miss what a save writes by this share: the file headers and the config it does not count.
ESTIMATE_SLACK = 0.03
PG_TIMEOUT = datetime.timedelta(seconds=120)
# For the workers with no real work ahead of a collective, so a check that strands a rank fails within a minute.
SHORT_PG_TIMEOUT = datetime.timedelta(seconds=20)


def _join_node(rank: int) -> int:
    """torchrun's env of ``rank`` on two nodes; returns its node."""
    os.environ.update(LOCAL_RANK=str(rank % RANKS_PER_NODE), LOCAL_WORLD_SIZE=str(RANKS_PER_NODE))
    return rank // RANKS_PER_NODE


def _wrapped_run(rank: int, layout: str):
    """``(model, config)`` as the trainer's mode ladder wraps it."""
    torch.manual_seed(0)
    config = make_parallelism_config(world_size=WORLD, gpus_per_node=RANKS_PER_NODE, rank=rank, **LAYOUTS[layout])
    if config.has_ep_group:
        model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"], overrides={"vocab_size": 8192})
        ep_config = config.ep_config()
        assert ep_config.is_deferred_dp and ep_config.needs_expert_grad_sync, "premise: two EP groups over two domains"
        apply_ep_layers(model, ep_config)
    else:
        model, ep_config = _model(vocab_size=4096, hidden_size=128, intermediate_size=512), None
        assert config.is_hsdp == (layout == "hsdp")
    ModeLadder(model, config, ep_config)._wrap_for_parallel_mode()
    return model, config


def _admits(ctx, output_dir: str, free: int) -> bool:
    with patch.object(disk_budget, "free_disk_bytes", return_value=free):
        try:
            verify_checkpoint_disk_space(
                ctx,
                output_dir,
                torch.float32,
                save_total_limit=None,
                save_optimizer=True,
                writes_optimizer_shards=True,
                optimizer_is_adamw=True,
            )
        except (RuntimeError, ValueError) as refusal:
            assert "ENOSPC" in str(refusal)
            return False
    return True


def _save_and_check(rank: int, output_dir: Path, layout: str, *, volume: int, volumes: int) -> dict:
    """One checkpoint through the run's savers, then the check with every volume just large enough for its files, and
    with each volume in turn just too small beside empty ones: the ranks share one verdict, so a second small volume
    would hide a bill that is too low for the first."""
    model, config = _wrapped_run(rank, layout)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = save_context(model, config, has_ep_layers=config.has_ep_group, toolkit_fsdp2=True, training_checkpoint=True)
    assert save_checkpoint(ctx, str(output_dir))
    OptimizerShardStore(shard_store_context(model, optimizer, config)).save(str(output_dir))
    written = sum(path.stat().st_size for path in output_dir.iterdir())
    return {
        "written": written,
        "admits_too_small": [
            _admits(ctx, str(output_dir), int(written * (1 - ESTIMATE_SLACK)) if volume == small else 100 * written)
            for small in range(volumes)
        ],
        "admits_large_enough": _admits(ctx, str(output_dir), int(written * (1 + ESTIMATE_SLACK))),
    }


def _layouts_worker(rank: int, root: str) -> dict[str, dict]:
    node = _join_node(rank)
    outcomes = {}
    with (
        patch.object(fsdp, "build_dp_mesh", functools.partial(build_dp_mesh, device_type="cpu")),
        patch("halo.distributed.parallelism_config.validate_nvlink_domain_against_fabric"),
    ):
        for shared in (True, False):
            os.environ["DIST_OUTPUT_SHARED_FILESYSTEM"] = str(int(shared))
            volume, volumes = (0, 1) if shared else (node, WORLD // RANKS_PER_NODE)
            for layout in LAYOUTS:
                run = f"{layout} on {'shared' if shared else 'per-node'} storage"
                output_dir = Path(root) / run / f"volume{volume}"
                outcomes[run] = _save_and_check(rank, output_dir, layout, volume=volume, volumes=volumes)
    return outcomes


def test_the_check_bills_what_the_ranks_of_a_layout_write_to_each_volume(tmp_path, subtests):
    """HSDP replicas each write their own copy of the moments, and EP groups their own copy of the non-expert ones."""
    by_rank = gloo_rank_results(_layouts_worker, WORLD, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert len(by_rank[0]) == 2 * len(LAYOUTS)
    for run in by_rank[0]:
        with subtests.test(run):
            outcomes = [outcome[run] for outcome in by_rank]
            assert not any(any(outcome["admits_too_small"]) for outcome in outcomes), outcomes
            assert all(outcome["admits_large_enough"] for outcome in outcomes), outcomes


def _whole_state_worker(rank: int) -> list[int]:
    """Every rank holds the whole model, and each filesystem's save rank alone writes the optimizer state."""
    _join_node(rank)
    model = _model()
    bills = []
    for shared in (True, False):
        os.environ["DIST_OUTPUT_SHARED_FILESYSTEM"] = str(int(shared))
        bills.append(optimizer_bytes_across_ranks(save_context(model), writes_optimizer_shards=False))
    return bills


def test_a_run_without_optimizer_shards_is_billed_one_state_per_filesystem():
    bills = gloo_rank_results(_whole_state_worker, WORLD, pg_timeout=SHORT_PG_TIMEOUT)
    assert bills == [[2 * ITEMSIZE * _numel(_model())] * 2] * WORLD


def _failing_node_worker(rank: int, root: str, failing_step: str) -> str:
    """Node 0's save rank cannot size the model and node 1's fails at ``failing_step``."""
    _join_node(rank)
    steps = {"estimate_model_bytes": {"return_value": 1}, "free_disk_bytes": {"return_value": 1}}
    steps[failing_step] = {"side_effect": OSError("stale mount")}
    if rank == 0:
        steps["estimate_model_bytes"] = {"side_effect": MetaShellBuildError("no shell")}
    with (
        patch.object(disk_budget, "estimate_model_bytes", **steps["estimate_model_bytes"]),
        patch.object(disk_budget, "free_disk_bytes", **steps["free_disk_bytes"]),
    ):
        try:
            verify_checkpoint_disk_space(
                save_context(_model()),
                root,
                torch.float32,
                save_total_limit=None,
                save_optimizer=True,
                writes_optimizer_shards=True,
                optimizer_is_adamw=True,
            )
            raised = None
        except (OSError, RuntimeError) as error:
            raised = str(error)
    dist.barrier()
    return str(raised)


@pytest.mark.parametrize("failing_step", ["estimate_model_bytes", "free_disk_bytes"])
def test_one_save_ranks_failure_raises_on_every_rank(failing_step, tmp_path):
    """Raised on that rank alone, it would leave the peers in one of the check's collectives."""
    raised = gloo_rank_results(
        _failing_node_worker,
        WORLD,
        str(tmp_path),
        failing_step,
        pg_timeout=SHORT_PG_TIMEOUT,
        env={"DIST_OUTPUT_SHARED_FILESYSTEM": "0"},
    )
    assert all("stale mount" in message for message in raised), raised


def _trainer(tmp_path, trainer_kwargs=None, **config):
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
        **(trainer_kwargs or {}),
    )


def test_the_trainer_refuses_a_volume_too_small_for_its_saves_at_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 1000)
    with pytest.raises(ValueError, match="ENOSPC"):
        _trainer(tmp_path, save_strategy="steps", save_steps=1, save_total_limit=2)


_SGD = (torch.optim.SGD, {"lr": 0.1})


@pytest.mark.parametrize(
    ("optim", "trainer_kwargs"),
    [
        ("adamw_torch_fused", {}),
        ("adamw_torch", {}),
        ("sgd", {}),
        ("muon", {}),
        ("sgd", {"bf16_optimizer": True}),
        ("adamw_torch", {"optimizer_cls_and_kwargs": _SGD}),
        ("adamw_torch", {"optimizer_cls_and_kwargs": _SGD, "bf16_optimizer": True}),
        ("adamw_torch", {"optimizers": (torch.optim.SGD([torch.zeros(1)]), None), "bf16_optimizer": True}),
    ],
)
def test_the_trainer_refuses_on_the_moments_only_where_it_builds_an_adamw(
    optim, trainer_kwargs, tmp_path, monkeypatch
):
    run = {"optim": optim, "trainer_kwargs": trainer_kwargs, "save_strategy": "steps", "save_steps": 1}
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 10**12)
    trainer = _trainer(tmp_path, **run)
    trainer.model.to(torch.bfloat16)  # Muon takes no fp32 weights
    builds_adamw = isinstance(trainer.create_optimizer(), AdamWBF16 | torch.optim.AdamW)

    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 2 * ITEMSIZE * _numel(_model()))
    with pytest.raises(ValueError, match="ENOSPC") if builds_adamw else contextlib.nullcontext():
        _trainer(tmp_path, **run)


def test_a_run_that_never_saves_is_not_judged_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 1000)
    _trainer(tmp_path, save_strategy="no")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
