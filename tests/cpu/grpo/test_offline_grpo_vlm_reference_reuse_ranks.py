#!/usr/bin/env python
"""Offline GRPO's adapters-off reference takes the policy's image features under the trainer's own two-rank FSDP2 wrap,
one rank holding an image batch and the other a text batch: the step ends on both ranks, the image rank encodes its
images once per step where it encoded them twice, and the step's loss and every reduced adapter gradient stay those
of the run that encodes them again."""

import datetime
import json
import math
import os
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from peft import LoraConfig
from transformers import Trainer

from halo.distributed import fsdp, mesh
from halo.models.introspection.module_tree import hidden_state_backbone, media_module_names
from halo.trainers.grpo.offline import trainer as offline_trainer
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import offline_grpo_config
from tests.common.offline_grpo_vlm import VLM_PROCESSOR, image_group, noise_image, qwen3_vl_policy, vlm_rows
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_processors import tiny_processor

WORLD = 2
IMAGE_RANK = 0
# A rank stuck in a reduce its peer never enters raises past this instead of waiting out gloo's default.
PG_TIMEOUT = datetime.timedelta(seconds=120)
# Random adapter weights, so the reference scored with them off differs from the policy and the KL term has a gradient.
_LORA = LoraConfig(
    r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", init_lora_weights=False
)
_CASES = {
    "full-zero2": {"chunked": False, "reshard": False, "checkpointing": False, "bf16": False},
    "chunked-zero2": {"chunked": True, "reshard": False, "checkpointing": False, "bf16": False},
    "chunked-zero3-checkpointing": {"chunked": True, "reshard": True, "checkpointing": True, "bf16": False},
    # FSDP2's bf16 policy casts pixel_values to a new tensor at every forward, so the two passes never share one.
    "full-zero2-bf16": {"chunked": False, "reshard": False, "checkpointing": False, "bf16": True},
    "chunked-zero2-bf16": {"chunked": True, "reshard": False, "checkpointing": False, "bf16": True},
}


@pytest.fixture(autouse=True)
def _datasets_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _trainer(rank: int, output_dir: str, case: dict, processor, *, reuse: bool) -> OfflineGRPOTrainer:
    """Seeded alike on every rank and for both runs. Without ``reuse`` the trainer gets no hooks, as on a model whose
    image features the reference cannot take."""
    args = offline_grpo_config(
        output_dir,
        steps=1,
        save_steps=1,
        seed=0,
        kl_beta=0.1,
        sequence_length=64,
        evaluate=False,
        save=False,
        use_chunked_grpo_logprobs=case["chunked"],
        gradient_checkpointing=case["checkpointing"],
        use_cpu=True,
        bf16=case["bf16"],
        dataset_num_proc=1,
    )
    parallelism = make_parallelism_config(
        world_size=WORLD, gpus_per_node=WORLD, rank=rank, fsdp_reshard_after_forward=case["reshard"]
    )
    without_reuse = patch.object(offline_trainer, "build_reference_image_features", return_value=None)
    with (
        patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")),
        nullcontext() if reuse else without_reuse,
    ):
        return OfflineGRPOTrainer(
            model=qwen3_vl_policy(processor),
            args=args,
            train_dataset=Dataset.from_list([image_group(noise_image(0)), image_group(None)]),
            processing_class=processor,
            peft_config=_LORA,
            parallelism_config=parallelism,
            moe_balancing="none",
            resume_checkpoint=None,
            is_vlm=True,
        )


def _full(grad: torch.Tensor | None) -> torch.Tensor | None:
    """COLLECTIVE for a sharded gradient."""
    if grad is None:
        return None
    return grad.full_tensor() if hasattr(grad, "full_tensor") else grad


def _step(trainer: OfflineGRPOTrainer, batch: dict) -> tuple[float, dict[str, torch.Tensor | None]]:
    """COLLECTIVE. One training step as the loop runs it, and every adapter's gradient after the reduce."""
    trainer.model.zero_grad(set_to_none=True)
    # HF's own draw: the trainer's override also snapshots the running loss, which only the train loop creates.
    batches, share = Trainer.get_batch_samples(trainer, iter([batch]), 1, trainer.args.device)
    # Set by the train loop for each window, here a window of one micro-batch.
    trainer.current_gradient_accumulation_steps = 1
    loss = trainer.training_step(trainer.model, batches[0], share)
    grads = {name: _full(param.grad) for name, param in trainer.model.named_parameters() if param.requires_grad}
    return float(loss), grads


def _counted_encodes(trainer: OfflineGRPOTrainer) -> list[int]:
    encodes = []
    tower = trainer.model.get_submodule(media_module_names(trainer.model)[0])
    tower.register_forward_hook(lambda *_: encodes.append(1))
    return encodes


def _blind_reference_pixels(_module, args, kwargs):
    """Zeroes the pixels of every forward run without gradients, which is the reference's."""
    if torch.is_grad_enabled() or kwargs.get("pixel_values") is None:
        return None
    return args, {**kwargs, "pixel_values": torch.zeros_like(kwargs["pixel_values"])}


def _largest_difference(first: dict, second: dict) -> float:
    """``inf`` where a gradient is missing or not finite, so neither can pass as a match."""
    worst = 0.0
    for name, grad in first.items():
        other = second.get(name)
        if grad is None or other is None:
            return math.inf
        difference = float((grad - other).abs().max())
        worst = max(worst, difference if math.isfinite(difference) else math.inf)
    return worst


def _reduced(values: list[float], op: dist.ReduceOp) -> list[float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    dist.all_reduce(tensor, op=op)
    return tensor.tolist()


def _worker(rank: int, out: str, case: dict) -> None:
    processor = tiny_processor(VLM_PROCESSOR)
    group = image_group(noise_image(0)) if rank == IMAGE_RANK else image_group(None)
    rows = vlm_rows(processor, [group])
    steps, encodes = {}, {}
    for reuse in (True, False):
        trainer = _trainer(rank, os.path.join(out, f"run-{reuse}"), case, processor, reuse=reuse)
        counted = _counted_encodes(trainer)
        batch = trainer.data_collator([rows[0], rows[1]])
        steps[reuse] = _step(trainer, batch)
        encodes[reuse] = len(counted)
    # The control: the reference given other pixels must move the step, or the match below proves nothing.
    hidden_state_backbone(trainer.model).register_forward_pre_hook(_blind_reference_pixels, with_kwargs=True)
    _, blind_grads = _step(trainer, batch)

    (loss_on, grads_on), (loss_off, grads_off) = steps[True], steps[False]
    loss_error = abs(loss_on - loss_off)
    error = max(loss_error if math.isfinite(loss_error) else math.inf, _largest_difference(grads_on, grads_off))
    smallest_grad = min(
        (float(grad.abs().max()) if grad is not None else 0.0 for grad in grads_on.values()), default=0.0
    )
    moved = _largest_difference(blind_grads, grads_off)
    (worst,) = _reduced([error], dist.ReduceOp.MAX)
    # A missing or non-finite gradient counts as no movement, so it cannot pass as the control.
    least_grad, least_moved, least_compared = _reduced(
        [smallest_grad, moved if math.isfinite(moved) else 0.0, float(len(grads_on))], dist.ReduceOp.MIN
    )
    with open(os.path.join(out, f"rank{rank}.json"), "w") as handle:
        json.dump(
            {
                "encodes": [encodes[True], encodes[False]],
                "worst": worst,
                "least_grad": least_grad,
                "least_moved": least_moved,
                "least_compared": least_compared,
            },
            handle,
        )


@pytest.mark.parametrize("case", list(_CASES))
def test_an_image_rank_and_a_text_rank_reuse_the_policys_image_features(tmp_path, case):
    """A reuse that loses a hook under the wrap encodes twice; one that hands the reference other features, or skips a
    reduce on one rank, moves a gradient or hangs past the harness's timeout."""
    run_gloo_ranks(_worker, WORLD, str(tmp_path), _CASES[case], pg_timeout=PG_TIMEOUT)
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(WORLD)]
    for rank, result in enumerate(results):
        assert result["encodes"] == ([1, 2] if rank == IMAGE_RANK else [0, 0]), (rank, result)
    result = results[0]
    assert result["least_compared"] > 0, "no adapter took a gradient to compare"
    assert result["least_grad"] > 0, "an adapter's reduced gradient is zero on some rank"
    assert result["least_moved"] > 0, "the reference's pixels never reached the step's gradient"
    assert result["worst"] == 0.0, result


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
