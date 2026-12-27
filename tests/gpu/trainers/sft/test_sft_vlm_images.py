#!/usr/bin/env python
"""SFT on image batches through the raw VLM path, on the attention a run with it unset resolves to: the pixels reach the
forward, the vision tower trains or stays frozen as asked, and the steps complete.

``--data mixed`` holds an image on some rows and text on the rest, so ranks of one step differ in whether they reach the
tower; ``--freeze-tower`` takes the tower out of their gradient reduce, ``--freeze-embedding`` leaves a text row's input
carrying a gradient only through checkpointing's hook, ``--zero3`` reshards every group after its forward, and
``--tower-adapters`` trains adapters on the tower's checkpointed blocks alone, behind its frozen patch embedding, under
reentrant checkpointing whatever the family's default. ``--data unequal`` accumulates rows of very different lengths,
and the first step's gradient norm must be the token mean's.

    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_vlm_images.py --family qwen3_5 --data all
    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_vlm_images.py --family gemma4 --data mixed --freeze-tower
    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_vlm_images.py --family qwen3_5 --data mixed --zero3
    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_vlm_images.py --family qwen4_moe --data mixed --ep-size 1
    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_vlm_images.py --family qwen4_moe --data unequal
"""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as HFImage
from peft import LoraConfig
from PIL import Image
from transformers import AutoModelForImageTextToText
from transformers.modeling_layers import GradientCheckpointingLayer
from trl import SFTConfig

from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import apply_vision_options, prepare_raw_vlm_split
from halo.entrypoints.model_setup import install_resolved_tokenizer, load_policy_model
from halo.env import env_str
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.module_tree import embedding_module, media_module_names
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.distributed import shared_output_dir
from tests.common.first_step import train_recording_first_step
from tests.common.harness import gpu_test_main, skip_unless_local_checkpoint
from tests.common.models import GEMMA4_26B_A4B_PATCHED, MUSE_GLIMMER_30B, QWEN3_5_2B, QWEN3_6_MOE_35B, QWEN3_VL_2B
from tests.common.nemotron_h import write_tiny_hub_checkpoint
from tests.common.qwen4_exp import load_host_table_model
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint
from tests.common.tiny_processors import tiny_processor
from tests.common.tolerances import TOL
from tests.common.training_checks import training_run_checks

# Each family's checkpoint and the expert parallelism it trains at unless --ep-size says otherwise. Nemotron-H's, Muse
# Glimmer's and the Qwen3.8-Flash-Next class set's tiny ones are written here.
FAMILIES = {
    "qwen3_vl": (QWEN3_VL_2B, 1),
    "qwen3_5": (QWEN3_5_2B, 1),
    "qwen3_5_moe": (QWEN3_6_MOE_35B, 2),
    "gemma4": (env_str("HALO_TEST_GEMMA4_MODEL", GEMMA4_26B_A4B_PATCHED), 2),
    "nemotron_h_omni": (None, 2),
    "muse_glimmer": (None, 1),
    "muse_glimmer_30b": (MUSE_GLIMMER_30B, 1),
    "qwen4_exp": (None, 2),
    "qwen4_moe": (None, 2),
}
# The tiny composites written here, by family.
WRITTEN_FAMILIES = {**TINY_DENSE_FAMILIES, **TINY_MOE_VLM_FAMILIES}
STEPS = 12
IMAGE_SIDE = 64
MAX_LENGTH = 1024
SEED = 0
# --data unequal: a long reply on every second row, and the forwards per step.
SHORT_REPLY, LONG_REPLY = "noise", "noise " * 400
ACCUMULATION = 2

parser = argparse.ArgumentParser()
parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
parser.add_argument("--data", choices=["all", "mixed", "unequal"], required=True)
parser.add_argument("--freeze-tower", action="store_true")
parser.add_argument("--freeze-embedding", action="store_true")
parser.add_argument("--zero3", action="store_true")
parser.add_argument("--tower-adapters", action="store_true")
parser.add_argument("--ep-size", type=int, help="Overrides the family's expert parallelism.")
ARGS = parser.parse_args()


def _rows(count: int) -> Dataset:
    """Half the rows of ``mixed`` carry no image and half of ``unequal`` a long reply, in the order a seeded sampler
    shuffles."""
    rows = []
    for index in range(count):
        has_image = ARGS.data != "mixed" or index % 2 == 0
        reply = "A square of coloured noise."
        if ARGS.data == "unequal":
            reply = LONG_REPLY if index % 2 else SHORT_REPLY
        pixels = (np.random.RandomState(index).rand(IMAGE_SIDE, IMAGE_SIDE, 3) * 255).astype("uint8")
        rows.append(
            {
                "prompt": [
                    {"role": "user", "content": f"Describe picture {index}."},
                    {"role": "assistant", "content": reply},
                ],
                "images": [Image.fromarray(pixels)] if has_image else [],
            }
        )
    return Dataset.from_list(rows).cast_column("images", Sequence(HFImage()))


def _written_checkpoint(ctx) -> str:
    directory = Path(shared_output_dir(ctx)) / "checkpoint"
    if ctx.rank == 0:
        processor = tiny_processor(ARGS.family)
        if ARGS.family == "nemotron_h_omni":
            write_tiny_hub_checkpoint(directory, weights_dtype=torch.bfloat16, processor=processor)
        else:
            build_tiny_family_checkpoint(
                WRITTEN_FAMILIES[ARGS.family],
                str(directory),
                processor.tokenizer,
                edit=lambda model: setattr(model.config, "image_token_id", processor.image_token_id),
            )
            processor.save_pretrained(directory)
    dist.barrier()
    return str(directory)


def _tower_block_linears(model) -> list[str]:
    return [
        f"{tower}.{block_name}.{name}"
        for tower in media_module_names(model)
        for block_name, block in model.get_submodule(tower).named_modules()
        if isinstance(block, GradientCheckpointingLayer)
        for name, module in block.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]


def _adapter_weights(model) -> dict[str, torch.Tensor]:
    """``lora_B``, as ``lora_A`` takes no gradient until ``lora_B`` leaves its zero init. Every rank gathers every one."""
    return {name: _materialized(param).clone() for name, param in model.named_parameters() if ".lora_B." in name}


def _gradient_norms(model, rows: list[dict]) -> tuple[float, float]:
    """The norms of the token-mean gradient over ``rows`` and of the mean of each row's own mean gradient."""
    parameters = [param for param in model.parameters() if param.requires_grad]
    token_mean = [torch.zeros_like(param) for param in parameters]
    mean_of_means = [torch.zeros_like(param) for param in parameters]
    targets = [int((row["labels"][:, 1:] != LABEL_IGNORE_INDEX).sum()) for row in rows]
    for row, count in zip(rows, targets, strict=True):
        loss = model(**row, use_cache=False).loss
        for index, grad in enumerate(torch.autograd.grad(loss, parameters, allow_unused=True)):
            if grad is not None:
                token_mean[index] += grad * (count / sum(targets))
                mean_of_means[index] += grad / len(rows)
    return tuple(
        math.sqrt(sum(float(g.float().square().sum()) for g in grads)) for grads in (token_mean, mean_of_means)
    )


def _gradient_scale(ctx, model_name: str, batches: list[dict], grad_norm: float) -> tuple[dict, dict]:
    """COLLECTIVE. The run's first ``grad_norm`` against a plain model's over the rows every rank trained."""
    gathered = [None] * ctx.world_size
    dist.all_gather_object(gathered, batches)
    reference = load_host_table_model(
        model_name, dtype=torch.bfloat16, model_class=AutoModelForImageTextToText, device=ctx.device
    ).train()
    rows = [
        {key: value.to(ctx.device) for key, value in batch.items() if torch.is_tensor(value)}
        for rank_batches in gathered
        for batch in rank_batches
    ]
    token_mean, mean_of_means = _gradient_norms(reference, rows)
    ratio, miscounted = grad_norm / token_mean, mean_of_means / token_mean
    low, high = TOL.ep_grad_norm_ratio_band
    log(f"  gradient norm over the token mean's: run {ratio:.4f}, each forward averaged alone {miscounted:.4f}")
    checks = {
        "gradient_has_the_token_means_scale": low < ratio < high,
        "rows_tell_the_two_scales_apart": not low < miscounted < high,
    }
    return checks, {"grad_norm_ratio": ratio, "mean_of_means_norm_ratio": miscounted}


@gpu_test_main(exact_world_size=2, prefix="sft_vlm_images")
def run(ctx):
    torch.cuda.set_device(ctx.device)
    model_name, family_ep_size = FAMILIES[ARGS.family]
    ep_size = ARGS.ep_size or family_ep_size
    model_name = model_name or _written_checkpoint(ctx)
    config = SFTConfig(
        output_dir=ctx.output_dir,
        max_steps=STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=ACCUMULATION if ARGS.data == "unequal" else 1,
        learning_rate=2e-5,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True} if ARGS.tower_adapters else None,
        use_liger_kernel=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        logging_nan_inf_filter=False,
        max_length=MAX_LENGTH,
        dataloader_drop_last=True,
        dataloader_num_workers=0,
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=SEED,
    )
    parallelism_config = ParallelismConfig(
        **({"ep_size": ep_size} if ep_size > 1 else {}), fsdp_reshard_after_forward=ARGS.zero3
    )
    model_config = ModelArguments(model_name_or_path=model_name)
    args = SFTScriptArguments(
        dataset=[model_name],
        images_field="images",
        train_on_completions_only=False,
        freeze_vision_tower=ARGS.freeze_tower,
    )
    context = SimpleNamespace(
        parallelism_config=parallelism_config, model_source=model_name, policy_from_checkpoint=False
    )
    policy = load_policy_model(context, config, model_config, args, vlm_run=True)
    model = policy.model
    resolved = effective_attn_implementation(model.config)
    log(f"{ARGS.family}: the unset attention resolved to {resolved}")
    processor = install_resolved_tokenizer(policy.processing_class, policy.tokenizer)
    if ARGS.freeze_embedding:
        embedding_module(model, "input").requires_grad_(False)
    apply_vision_options(args, model, model_config, processor, is_vlm=True, dataset=None)

    split = _rows(STEPS * ctx.world_size * 2)
    train_dataset, _, collator = prepare_raw_vlm_split(
        DatasetDict({"train": split, "test": split}),
        args,
        config,
        processor,
        policy.tokenizer,
        model.config,
        model.generation_config,
        desc=f"sft_vlm_images {ARGS.family} {ARGS.data}",
    )
    towers = tuple(f"{tower}." for tower in media_module_names(model))
    tower_start = {name: param.detach().clone() for name, param in model.named_parameters() if name.startswith(towers)}
    targets = _tower_block_linears(model)
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=processor,
        parallelism_config=parallelism_config,
        peft_config=LoraConfig(r=2, target_modules=targets, task_type="CAUSAL_LM") if ARGS.tower_adapters else None,
    )
    ctx.on_teardown(trainer.cleanup_ep)
    adapters_start = _adapter_weights(trainer.model)

    pixels_reached: list[bool] = []
    trainer.model.register_forward_pre_hook(
        lambda _module, _args, kwargs: pixels_reached.append(kwargs.get("pixel_values") is not None),
        with_kwargs=True,
    )
    if ARGS.data == "unequal":
        result, first_step = train_recording_first_step(trainer, gradients=False)
        checks, metrics = _gradient_scale(
            ctx, model_name, first_step.batches, trainer.state.log_history[0]["grad_norm"]
        )
        checks |= training_run_checks(result, trainer, STEPS)
        return {"checks": checks, "metrics": metrics | {"final_loss": result.training_loss}}
    result = trainer.train()

    checks = training_run_checks(result, trainer, STEPS)
    gathered = [None] * ctx.world_size
    dist.all_gather_object(gathered, pixels_reached)
    per_rank = torch.tensor(gathered)
    checks["pixels_reach_the_forward"] = bool(per_rank.any())
    if ARGS.data == "all":
        checks["every_row_carries_pixels"] = bool(per_rank.all())
    else:
        checks["a_step_mixes_image_and_text_ranks"] = bool((per_rank.any(dim=0) & ~per_rank.all(dim=0)).any())
    if ARGS.tower_adapters:
        adapters_end = _adapter_weights(trainer.model)
        checks["every_tower_adapter_trains"] = bool(adapters_start) and all(
            not torch.equal(adapters_end[name], start) for name, start in adapters_start.items()
        )
        return {"checks": checks, "metrics": {"final_loss": result.training_loss}}
    # Not a generator: ``full_tensor`` is collective, so every rank must gather every parameter.
    moved = [
        not torch.equal(_materialized(param), tower_start[name.replace("_checkpoint_wrapped_module.", "")])
        for name, param in model.named_parameters()
        if name.startswith(towers)
    ]
    tower_moved = any(moved)
    checks["tower_trains_only_when_not_frozen"] = tower_moved != ARGS.freeze_tower
    return {"checks": checks, "metrics": {"final_loss": result.training_loss}}


def _materialized(param: torch.Tensor) -> torch.Tensor:
    return param.full_tensor() if hasattr(param, "full_tensor") else param


if __name__ == "__main__":
    if ARGS.family == "gemma4":
        skip_unless_local_checkpoint(FAMILIES[ARGS.family][0], "HALO_TEST_GEMMA4_MODEL")
    run()
