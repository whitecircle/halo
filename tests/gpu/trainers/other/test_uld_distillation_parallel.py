#!/usr/bin/env python
"""``distill_loss: uld`` or ``uld_hybrid`` (``--loss``) with a tiny MoE student under EP2 or TP2 against the same
student unsplit: one training step's loss and every student gradient, each expert bank gathered whole.

The teacher is a tiny dense model of another tokenizer, and the rows take the aligned chat-row map and
``TeacherTokensCollator``, as the script builds them. Every rank steps on the one batch, so the parallel step's loss and
gradients are the unsplit model's up to bf16 noise. ``--chunked`` runs the parallel step through
``use_chunked_distillation_loss`` while the reference projects full logits. ``--mode single`` is the same comparison on
one GPU with nothing split. ``uld_hybrid`` holds its vocabulary map on the student's device and indexes the vocabulary
dimension with it on both paths.
"""

import argparse
from typing import get_args

import torch
from datasets import Dataset
from transformers import AutoTokenizer

from halo.configs.distillation import AlignedGroupDistillLoss, TeacherDistillationConfig
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding
from halo.data.collators.teacher_tokens import TeacherTokensCollator
from halo.data.pipeline.text_rows import build_chat_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.uld import resolve_aligned_groups
from tests.common.distributed import pin_deterministic_ep_dispatch, world_spread
from tests.common.ep_reference import (
    FIXED_CONVERSATIONS,
    full_grad,
    per_layer_grad_floors,
    score_ep_grad_pairs,
    zero_filled_expert_banks,
)
from tests.common.harness import gpu_test_main
from tests.common.models import GLM4_FLASH, QWEN3_0_6B
from tests.common.parallel_shape import parallel_shape_checks
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, shared_tiny_family_checkpoint
from tests.common.tolerances import TOL

SEED = 42
MAX_LENGTH = 512
# Far above any norm here: the clip runs the EP sweep and the TP sync and scales by exactly 1.
NO_CLIP = 1e9
# The loss is the distillation term alone, so every gradient compared comes from the aligned-group comparison.
ALPHA = 1.0
MODES = {"single": (1, {}), "ep2": (2, {"ep_size": 2}), "tp2": (2, {"tp_size": 2})}

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=sorted(MODES), required=True)
parser.add_argument("--loss", choices=get_args(AlignedGroupDistillLoss), required=True)
parser.add_argument("--chunked", action="store_true", help="use_chunked_distillation_loss on the parallel step")
ARGS = parser.parse_args()
WORLD_SIZE, LAYOUT = MODES[ARGS.mode]


def _aligned_batch(tokenizer, teacher_tokenizer) -> tuple[Dataset, dict[str, torch.Tensor]]:
    """The rows as the script maps them, and one batch of all of them, of ragged lengths."""
    process_row = build_chat_row_processor(
        tokenizer,
        MAX_LENGTH,
        "messages",
        eos_token_ids=resolve_eos_token_ids(tokenizer),
        teacher_tokenizer=teacher_tokenizer,
    )
    rows = [
        process_row({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]})
        for user, assistant in FIXED_CONVERSATIONS[1:3]
    ]
    collator = TeacherTokensCollator(DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False))
    return Dataset.from_list(rows), collator(rows)


def _student_grads(model) -> dict[str, torch.Tensor | None]:
    """COLLECTIVE (the DTensor and expert-bank gathers): every trainable gradient whole, keyed by parameter name, and
    each EP layer's expert banks in the stock container's layout, keyed ``{layer}.experts.{bank}``."""
    expert_ids = {id(param) for _, layer in named_ep_layers(model) for _, param in layer.expert_named_params()}
    grads = {
        name: None if param.grad is None else full_grad(param)
        for name, param in model.named_parameters()
        if param.requires_grad and id(param) not in expert_ids
    }
    for path, layer in named_ep_layers(model):
        grads |= {f"{path}.experts.{key}": bank.float() for key, bank in zero_filled_expert_banks(layer).items()}
    return grads


@gpu_test_main(
    exact_world_size=WORLD_SIZE,
    prefix=f"{ARGS.loss}_distill_parallel_{ARGS.mode}{'_chunked' if ARGS.chunked else ''}",
)
def run(ctx):
    torch.cuda.set_device(ctx.device)
    pc = ParallelismConfig(**LAYOUT)
    if pc.ep_size > 1:
        pin_deterministic_ep_dispatch()
    log(f"{ARGS.loss} {ARGS.mode}{' chunked' if ARGS.chunked else ''}: {pc.mode_string}")
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    teacher_tokenizer = AutoTokenizer.from_pretrained(GLM4_FLASH)
    student_checkpoint = shared_tiny_family_checkpoint(
        ctx, TINY_MOE_FAMILIES["qwen3_moe"], "uld_parallel_student", tokenizer, SEED
    )
    teacher_checkpoint = shared_tiny_family_checkpoint(
        ctx, TINY_DENSE_FAMILY, "uld_parallel_teacher", teacher_tokenizer, SEED + 1
    )
    load = {"trust_remote_code": False, "attn_implementation": "eager"}
    student, _ = load_distributed_model(student_checkpoint, pc, torch.bfloat16, use_liger_kernel=False, **load)
    teacher = load_frozen_auxiliary_model(teacher_checkpoint, dtype=torch.bfloat16, download_tag=None, **load)
    dataset, batch = _aligned_batch(tokenizer, teacher_tokenizer)

    trainer = DistributedTeacherDistillationTrainer(
        student_model=student,
        teacher_model=teacher,
        teacher_tokenizer=teacher_tokenizer,
        args=TeacherDistillationConfig(
            output_dir=ctx.output_dir,
            max_steps=1,
            per_device_train_batch_size=len(dataset),
            max_grad_norm=NO_CLIP,
            bf16=True,
            gradient_checkpointing=False,
            use_liger_kernel=False,
            save_strategy="no",
            report_to="none",
            logging_nan_inf_filter=False,
            max_length=MAX_LENGTH,
            dataset_num_proc=1,
            dataloader_num_workers=0,
            distill_loss=ARGS.loss,
            distill_alpha=ALPHA,
            use_chunked_distillation_loss=ARGS.chunked,
        ),
        train_dataset=dataset,
        data_collator=TeacherTokensCollator(DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)),
        processing_class=tokenizer,
        parallelism_config=pc,
    )
    ctx.on_teardown(trainer.cleanup_ep)
    policy = trainer.model
    checks = parallel_shape_checks(policy, pc)
    groups = resolve_aligned_groups(
        batch["student_group_ids"],
        batch["teacher_group_ids"],
        batch["input_ids"],
        batch["teacher_input_ids"],
        batch["labels"][..., 1:] != LABEL_IGNORE_INDEX,
    )
    # A group of one token on each side compares plain distributions, which leaves the chain-rule merge untested.
    checks["batch_merges_tokens_on_both_sides"] = (
        groups.student.token_ids.numel() > 0 and groups.teacher.token_ids.numel() > 0
    )

    trainer.current_gradient_accumulation_steps = 1
    trainer.accelerator.gradient_state._set_sync_gradients(True)
    loss = float(trainer.training_step(policy, dict(batch)))
    trainer.accelerator.clip_grad_norm_(policy.parameters(), NO_CLIP)
    grads = _student_grads(policy)

    reference, _ = load_distributed_model(
        student_checkpoint, ParallelismConfig(), torch.bfloat16, use_liger_kernel=False, **load
    )
    reference.train()
    trainer.args.use_chunked_distillation_loss = False
    reference_loss = trainer.compute_loss(reference, {key: value.to(ctx.device) for key, value in batch.items()})
    reference_loss.backward()
    reference_grads = {name: grad for name, grad in _student_grads(reference).items() if grad is not None}

    pairs = {name: (grads.get(name), grad) for name, grad in reference_grads.items() if grad.any()}
    checks["every_reference_gradient_has_a_parallel_one"] = reference_grads.keys() <= grads.keys()
    checks["expert_banks_compared"] = any(".experts." in name for name in pairs)
    metrics = {}
    floors = per_layer_grad_floors(pairs, TOL.grad_negligible_layer_fraction)
    score_ep_grad_pairs(pairs, checks, metrics, cos_min=TOL.ep_grad_cosine_min, negligible_floors=floors)
    loss_error = abs(loss - float(reference_loss))
    checks["loss_matches_unsplit_reference"] = loss_error < TOL.parallel_vs_baseline_loss_abs
    # Every rank stepped on the same batch, so a spread is a desync.
    checks["losses_agree_across_ranks"] = TOL.identical_batch_ranks_agree(world_spread(loss, ctx.device))
    log(
        f"  loss {loss:.6f} vs unsplit {float(reference_loss):.6f} (|Δ| {loss_error:.2e}); {len(pairs)} grads "
        f"compared over {groups.count} groups"
    )
    return {
        "checks": checks,
        "metrics": {"loss": loss, "reference_loss": float(reference_loss), "grads_compared": float(len(pairs))},
    }


if __name__ == "__main__":
    run()
