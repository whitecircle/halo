#!/usr/bin/env python
"""An optimizer passed to a trainer whose setup replaces the model's parameters is refused at construction, and the
alternative its error names trains every parameter."""

import datetime
import json
from functools import partial
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from torch import nn
from trl import SFTConfig

from halo.distributed import fsdp, mesh
from halo.trainers.construction.trainer_rules import optimizer_params_in_model, reject_optimizer_over_replaced_params
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model
from tests.common.tp_lora_native import native_model, write_tiny_checkpoint

WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=240)


def _dense_model():
    torch.manual_seed(0)
    return tiny_family_model(
        TINY_DENSE_FAMILY, overrides={"num_hidden_layers": 2, "vocab_size": len(OFFLINE_VOCAB), "pad_token_id": 0}
    )


def _trainer(root: str, rank: int, model, *, bf16: bool = False, tp_size: int = 1, **kwargs) -> DistributedSFTTrainer:
    rows = [[3 + (i + j) % (len(OFFLINE_VOCAB) - 3) for j in range(16)] for i in range(8)]
    args = SFTConfig(
        output_dir=root,
        use_cpu=True,
        bf16=bf16,
        max_length=16,
        per_device_train_batch_size=2,
        max_steps=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        return DistributedSFTTrainer(
            model=model,
            args=args,
            train_dataset=Dataset.from_dict({"input_ids": rows}),
            processing_class=make_offline_tokenizer(),
            parallelism_config=make_parallelism_config(
                world_size=WORLD, gpus_per_node=WORLD, rank=rank, tp_size=tp_size
            ),
            **kwargs,
        )


def _refusal(root: str, rank: int, model, **kwargs) -> str:
    """The error of a run handed an optimizer over ``model``'s trainable parameters; empty if construction succeeds."""
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], foreach=False, fused=False)
    try:
        _trainer(root, rank, model, optimizers=(optimizer, None), **kwargs)
    except ValueError as exc:
        return str(exc)
    return ""


def _local(model) -> list[torch.Tensor]:
    return [param.to_local().detach().clone() for param in model.parameters()]


def _worker(rank: int, root: str) -> None:
    tp_lora = native_model(f"{root}/tiny", WORLD, dtype=torch.bfloat16)
    result = {
        "fsdp2": _refusal(root, rank, _dense_model()),
        "tp_lora": _refusal(root, rank, tp_lora, bf16=True, tp_size=WORLD),
    }
    trainer = _trainer(
        root,
        rank,
        _dense_model(),
        optimizer_cls_and_kwargs=(torch.optim.Adagrad, {"lr": 1e-2}),
        bf16_optimizer=False,
    )
    before = _local(trainer.model)
    trainer.train()
    after = _local(trainer.model)
    result["optimizer"] = type(getattr(trainer.optimizer, "optimizer", trainer.optimizer)).__name__
    result["unmoved"] = sum(b.numel() > 0 and torch.equal(b, a) for b, a in zip(before, after, strict=True))
    with open(f"{root}/result.{rank}.json", "w") as handle:
        json.dump(result, handle)


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> list[dict]:
    root = str(tmp_path_factory.mktemp("passed_optimizer"))
    write_tiny_checkpoint(f"{root}/tiny")
    run_gloo_ranks(_worker, WORLD, root, pg_timeout=PG_TIMEOUT)
    loaded = []
    for rank in range(WORLD):
        with open(f"{root}/result.{rank}.json") as handle:
            loaded.append(json.load(handle))
    return loaded


@pytest.mark.parametrize("replaced_by", ["fsdp2", "tp_lora"])
def test_an_optimizer_over_replaced_parameters_is_refused_on_every_rank(results, replaced_by):
    """The FSDP2 wrap replaces them all; without a wrap, the bf16 cast replaces the DTensor factors of a TP LoRA."""
    for result in results:
        assert "bf16_optimizer=False" in result[replaced_by]


def test_optimizer_cls_and_kwargs_trains_every_parameter_of_the_wrapped_model(results):
    for result in results:
        assert result["optimizer"] == "Adagrad"
        assert result["unmoved"] == 0


def test_only_a_replaced_model_parameter_refuses_the_optimizer():
    """EP keeps its expert tensors through the wrap, so an optimizer can hold both live and replaced parameters; a
    parameter the model never held, such as a learned loss scale, is the caller's own."""
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    optimizer = torch.optim.SGD([*model.parameters(), nn.Parameter(torch.ones(1))], lr=0.1)
    held = optimizer_params_in_model(optimizer, model)
    reject_optimizer_over_replaced_params(held, model)

    model[1].weight = nn.Parameter(model[1].weight.detach().clone())
    with pytest.raises(ValueError, match="replaced 1 of the 4 model parameters"):
        reject_optimizer_over_replaced_params(held, model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
