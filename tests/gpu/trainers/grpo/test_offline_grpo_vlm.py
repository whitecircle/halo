#!/usr/bin/env python
"""Offline GRPO on image groups through the production loader: before the first step the chunked log-probs match the
full-logits ones on a collated image batch, and zeroing its pixels moves them, so the images reach both paths; then the
run trains and evaluates. ``dense`` and ``lora`` run Qwen3-VL-2B under FSDP2, the second with its reference scored live
with the adapters off; ``ep2`` runs a tiny Qwen3.5-MoE composite at EP2 over the released processor.
``--group-contiguous`` keeps each group's rows together: at ``--batch 2`` every micro-batch repeats its image, and the
vision tower takes only the distinct copy.

    torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_offline_grpo_vlm.py --mode dense --chunked
    torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_offline_grpo_vlm.py --mode ep2 --batch 1
    torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_offline_grpo_vlm.py --mode dense --group-contiguous
"""

import argparse
import math

import torch
import torch.distributed as dist
from datasets import Dataset
from peft import LoraConfig

from halo.data.collators.offline_grpo import VISION_INPUTS_KEY
from halo.data.vlm_render import IMAGE_LIST_SIZES_KEY, UNIQUE_IMAGES_KEY
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.runtime.collectives import barrier
from tests.common.datasets import digit_image
from tests.common.distributed import shared_output_dir, shared_scratch_dir
from tests.common.harness import gpu_test_main
from tests.common.models import QWEN3_6_MOE_35B, QWEN3_VL_2B
from tests.common.offline_grpo import offline_grpo_config, offline_grpo_trainer
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint
from tests.common.tokenizers import load_cached_processor
from tests.common.training_checks import step_losses, training_run_checks

STEPS = 4
GROUPS = 16
PROMPT_LENGTH = 256
COMPLETION_LENGTH = 32
# The full path's bf16 logits round log-probs by up to a quarter nat at |logp| 8-32; a dropped image moves every
# completion token by whole nats.
PARITY_MEAN_TOL = 5e-2
PARITY_MAX_TOL = 0.5
# Zeroed pixels must move the mean completion log-prob by more than the parity bound, or the check is blind to them.
PIXELS_MOVE_MIN = PARITY_MEAN_TOL
MODES = {"dense": QWEN3_VL_2B, "lora": QWEN3_VL_2B, "ep2": QWEN3_6_MOE_35B}

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=sorted(MODES), required=True)
parser.add_argument("--chunked", action="store_true", help="use_chunked_grpo_logprobs for the training steps")
parser.add_argument(
    "--batch", type=int, choices=(1, 2), default=2, help="rows per micro-batch: 1 takes the dense path"
)
parser.add_argument("--group-contiguous", action="store_true", help="group_contiguous_batches: true")
ARGS = parser.parse_args()


def _groups() -> Dataset:
    """Four answers to one digit image per group, the right one rewarded."""
    rows = []
    for index in range(GROUPS):
        digit = index % 10
        answers = [digit, (digit + 1) % 10, (digit + 3) % 10, (digit + 7) % 10]
        rows.append(
            {
                "prompt": [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What digit is shown?"}]}
                ],
                "completions": [
                    [{"role": "assistant", "content": [{"type": "text", "text": f"The digit is {answer}."}]}]
                    for answer in answers
                ],
                "rewards": [1.0, 0.0, 0.0, 0.0],
                "images": [digit_image(digit)],
            }
        )
    return Dataset.from_list(rows)


def _source(ctx, processor) -> str:
    if ARGS.mode != "ep2":
        return MODES[ARGS.mode]
    path = shared_scratch_dir("offline_grpo_vlm_ep2")
    if ctx.rank == 0:

        def point_at_image_token(model):
            model.config.image_token_id = processor.image_token_id

        build_tiny_family_checkpoint(
            TINY_MOE_VLM_FAMILIES["qwen3_5_moe"], path, processor.tokenizer, edit=point_at_image_token
        )
    barrier()
    return path


def _first_batch(trainer) -> dict:
    """Every group holds an image, so the first batch does too."""
    batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
    assert "pixel_values" in batch[VISION_INPUTS_KEY], "the collated batch carries no pixels"
    return batch


def _completion_logps(trainer, batch, *, chunked: bool, zero_pixels: bool = False) -> torch.Tensor:
    input_ids, attention_mask, keep, vision_inputs = trainer._joined_rows(batch)
    if zero_pixels:
        vision_inputs = vision_inputs | {"pixel_values": torch.zeros_like(vision_inputs["pixel_values"])}
        # A batch that repeats an image is scored from its distinct copy.
        if UNIQUE_IMAGES_KEY in vision_inputs:
            distinct = vision_inputs[UNIQUE_IMAGES_KEY]
            zeroed = distinct | {"pixel_values": torch.zeros_like(distinct["pixel_values"])}
            vision_inputs = vision_inputs | {UNIQUE_IMAGES_KEY: zeroed}
    was_chunked = trainer._use_chunked_grpo_logprobs
    try:
        trainer._use_chunked_grpo_logprobs = chunked
        with torch.no_grad():
            logps = trainer._get_per_token_logps(trainer.model, input_ids, attention_mask, keep, vision_inputs)
    finally:
        trainer._use_chunked_grpo_logprobs = was_chunked
    return logps.float()[batch["completion_attention_mask"].bool()]


def _encoded_images(trainer, model, batch) -> int:
    """Images Qwen's vision tower takes over one more scoring pass of ``batch``."""
    counts = []
    handle = hidden_state_backbone(model).visual.register_forward_pre_hook(
        lambda _module, _args, kwargs: counts.append(kwargs["grid_thw"].size(0)), with_kwargs=True
    )
    try:
        _completion_logps(trainer, batch, chunked=ARGS.chunked)
    finally:
        handle.remove()
    return sum(counts)


def _reduce_across_ranks(op: dist.ReduceOp, *values: float) -> list[float]:
    tensor = torch.tensor(values, device=torch.cuda.current_device())
    dist.all_reduce(tensor, op=op)
    return tensor.tolist()


@gpu_test_main(exact_world_size=2, prefix="offline_grpo_vlm")
def run(ctx):
    torch.cuda.set_device(ctx.device)
    processor = load_cached_processor(MODES[ARGS.mode])
    parallelism = ParallelismConfig(ep_size=2) if ARGS.mode == "ep2" else ParallelismConfig()
    model, _ = load_distributed_model(
        model_name_or_path=_source(ctx, processor),
        parallelism_config=parallelism,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="flash_attention_2",
    )
    args = offline_grpo_config(
        shared_output_dir(ctx),
        steps=STEPS,
        save_steps=STEPS,
        seed=0,
        kl_beta=0.1,
        learning_rate=5e-6,
        save=False,
        per_device_train_batch_size=ARGS.batch,
        per_device_eval_batch_size=ARGS.batch,
        use_chunked_grpo_logprobs=ARGS.chunked,
        max_prompt_length=PROMPT_LENGTH,
        max_completion_length=COMPLETION_LENGTH,
        group_contiguous_batches=ARGS.group_contiguous,
    )
    peft = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    trainer = offline_grpo_trainer(
        ctx,
        model,
        parallelism,
        args,
        _groups(),
        _groups(),
        tokenizer=processor,
        peft_config=peft if ARGS.mode == "lora" else None,
        is_vlm=True,
    )

    batch = _first_batch(trainer)
    full = _completion_logps(trainer, batch, chunked=False)
    chunked = _completion_logps(trainer, batch, chunked=True)
    blind = _completion_logps(trainer, batch, chunked=ARGS.chunked, zero_pixels=True)
    trained_path = chunked if ARGS.chunked else full
    mean_diff, max_diff = _reduce_across_ranks(
        dist.ReduceOp.MAX, (chunked - full).abs().mean().item(), (chunked - full).abs().max().item()
    )
    # The rank the pixels moved least, so one rank whose scorer ignores its images fails the run.
    (pixels_moved,) = _reduce_across_ranks(dist.ReduceOp.MIN, (trained_path - blind).abs().mean().item())
    log(f"  chunked vs full: mean {mean_diff:.3e}, max {max_diff:.3e}; zeroed pixels move {pixels_moved:.3e}")
    checks = {
        "chunked_matches_full_logits": mean_diff < PARITY_MEAN_TOL and max_diff < PARITY_MAX_TOL,
        "pixels_reach_the_scorer": pixels_moved > PIXELS_MOVE_MIN,
    }
    if ARGS.group_contiguous and ARGS.batch == 2:
        unique = batch[VISION_INPUTS_KEY].get(UNIQUE_IMAGES_KEY)
        distinct = 0 if unique is None else int(unique[IMAGE_LIST_SIZES_KEY].sum())
        images = batch[VISION_INPUTS_KEY]["image_grid_thw"].size(0)
        encoded = _encoded_images(trainer, model, batch)
        log(f"  the vision tower took {encoded} of {images} images, {distinct} distinct")
        (engaged,) = _reduce_across_ranks(dist.ReduceOp.MIN, float(0 < distinct < images and encoded == distinct))
        checks["every_rank_encodes_only_its_distinct_images"] = engaged == 1.0

    result = trainer.train()
    checks |= training_run_checks(result, trainer, STEPS)
    checks["every_step_logged_a_finite_loss"] = len(step_losses(trainer)) == STEPS and all(
        math.isfinite(loss) for loss in step_losses(trainer)
    )
    checks["evaluation_is_finite"] = math.isfinite(trainer.evaluate()["eval_loss"])
    log(f"  checks: {checks}")
    return {"checks": checks}


if __name__ == "__main__":
    run()
