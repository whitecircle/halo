#!/usr/bin/env python
"""Distributed off-policy distillation (text or VLM): the student is fit to a frozen teacher's token distribution."""

import logging
import os
from functools import partial

from halo.callbacks.teacher_targets_checkpoint import TeacherTargetsCheckpointCallback
from halo.configs.distillation import (
    TeacherDistillationConfig,
    TeacherDistillScriptArguments,
    is_aligned_group_loss,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.collator_rules import evaluation_batch_size, rows_reach_varlen_kernel
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.data.collators.teacher_tokens import TeacherTokensCollator
from halo.data.token_alignment import reject_tokenizer_without_byte_offsets
from halo.data.turn_markers import resolve_eos_token_ids
from halo.entrypoints.data_setup import (
    apply_vision_options,
    load_script_datasets,
    log_script_dataset_examples,
    prepare_chat_text_split,
    prepare_raw_vlm_split,
    resolve_vlm_run,
)
from halo.entrypoints.distillation_teacher import (
    build_text_distill_collator,
    load_distill_teacher,
    load_teacher_metadata,
    reject_neutralized_teacher_sinks,
    resolve_teacher_image_class,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    reject_fa4_varlen_request,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.runtime.collectives import barrier
from halo.runtime.consensus import rank0_verdict
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distillation.divergences import reject_topk_covering_vocab, resolve_shared_vocab_width
from halo.trainers.distillation.teacher_distillation import (
    DistributedTeacherDistillationTrainer,
    reject_token_loss_across_tokenizers,
)
from halo.trainers.distillation.teacher_targets import (
    load_teacher_targets,
    reject_unservable_by_teacher_targets,
    resolve_teacher_targets_vocab_width,
    teacher_target_label_settings,
    verify_resumed_teacher_targets,
    verify_teacher_target_label_settings,
    verify_teacher_targets_temperature,
)
from halo.trainers.distillation.uld import build_group_comparison, resolve_aligned_vocab_widths

logger = logging.getLogger(__name__)


def _reject_unaligned_run(args, *, is_vlm: bool) -> None:
    """Refuse what an aligned-group run cannot read the byte offsets of: an image run, whose rows the processor renders,
    and the gigatoken backend, which returns no offsets."""
    if is_vlm:
        raise ValueError(
            "distill_loss: uld and uld_hybrid align text tokenizations by bytes, and this run takes the VLM path, whose "
            "rows the processor renders with image tokens. Distill a text run, or use a teacher of the student's "
            "tokenizer with a token-level distill_loss."
        )
    if args.tokenizer_backend != "hf":
        raise ValueError(
            f"distill_loss: uld and uld_hybrid read each token's byte offsets, which tokenizer_backend="
            f"{args.tokenizer_backend!r} does not return. Set tokenizer_backend: hf."
        )


def _teacher_is_student_checkpoint(args, model_config) -> bool:
    """The same path once both resolve against the working directory, so ``ckpt`` and its absolute spelling match. Two
    hub ids resolve alike only when spelled alike."""
    return bool(args.teacher_model) and os.path.abspath(args.teacher_model) == os.path.abspath(
        model_config.model_name_or_path
    )


def _load_cached_teacher_targets(
    args, training_config, *, is_vlm: bool, dataset_presharded: bool, resume_checkpoint: str | None
):
    """COLLECTIVE: pin one cache manifest for all ranks before loading the student, refusing a cache whose label setup
    or generation differs from this run's (the eos set waits for the tokenizer)."""
    if is_vlm:
        raise ValueError(
            "teacher_targets serves text rows, and this run takes the VLM path. Distill an image run from a live "
            "teacher_model."
        )
    if dataset_presharded:
        raise ValueError(
            "teacher_targets attaches to the whole split by row order, and this dataset loads a disjoint shard per "
            "rank. Prepare the dataset with --num_shards 1 for both the producer and the training run."
        )
    reject_unservable_by_teacher_targets(training_config)
    teacher_targets = rank0_verdict(
        partial(load_teacher_targets, args.teacher_targets), f"Loading teacher targets from {args.teacher_targets}"
    )
    verify_teacher_targets_temperature(teacher_targets, training_config.distill_temperature)
    verify_teacher_target_label_settings(
        teacher_targets,
        {
            "train_on_completions_only": bool(args.train_on_completions_only),
            "assistant_message_template": args.assistant_message_template,
        },
    )
    verify_resumed_teacher_targets(resume_checkpoint, teacher_targets)
    return teacher_targets


def main():
    args, training_config, model_config, dist_args = parse_script_args(
        TeacherDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        training_config,
        model_config,
        dist_args,
        script_prefix="distill",
        trainer_cls=DistributedTeacherDistillationTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(args, parallelism_config, conversation_field=args.conversation_field)
    is_vlm = resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model)
    aligned_groups = is_aligned_group_loss(training_config.distill_loss)
    if aligned_groups:
        _reject_unaligned_run(args, is_vlm=is_vlm)
    teacher_targets = (
        _load_cached_teacher_targets(
            args,
            training_config,
            is_vlm=is_vlm,
            dataset_presharded=dataset_presharded,
            resume_checkpoint=context.resume_checkpoint,
        )
        if args.teacher_targets
        else None
    )

    teacher_tokenizer = teacher_config = None
    if teacher_targets is None:
        teacher_tokenizer, teacher_config = load_teacher_metadata(args=args, model_config=model_config)
        if aligned_groups:
            reject_tokenizer_without_byte_offsets(teacher_tokenizer, "teacher")
        reject_neutralized_teacher_sinks(teacher_config, reset_sinks=args.reset_sinks)
    # One request for both loads, so the forwards compared token by token take the same backend where both accept it.
    attn_default = default_padded_attn_implementation(
        model_config,
        sinks_reset=args.reset_sinks,
        companion_configs=() if teacher_config is None else (teacher_config,),
    )
    # More than one padded row per batch reaches the varlen call, in both models' forwards.
    varlen_rows = rows_reach_varlen_kernel(
        packing=False,
        padding_free=False,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(training_config),
    )
    dtype = resolve_training_dtype(training_config)
    reject_fa4_varlen_request(
        model_config,
        attn_default,
        varlen_rows=varlen_rows,
        dtype=dtype,
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
    )
    if teacher_config is not None:
        # The teacher resolves the same request against its own config, under the sinks policy its load takes.
        reject_fa4_varlen_request(
            model_config,
            attn_default,
            varlen_rows=varlen_rows,
            dtype=dtype,
            sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks),
            checkpoint_config=teacher_config,
        )
    policy = load_policy_model(context, training_config, model_config, args, vlm_run=is_vlm, attn_default=attn_default)
    student_model = policy.model
    if is_vlm:
        mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = apply_max_length(training_config, args, student_model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)

    peft_config = configure_adapter_training(args, student_model, model_config, "CAUSAL_LM")
    apply_vision_options(args, student_model, model_config, processing_class, is_vlm=is_vlm, dataset=ds)

    # Before any teacher weight loads (the trainer checks again).
    teacher_model = None
    if teacher_targets is not None:
        resolve_teacher_targets_vocab_width(teacher_targets, student_model.config, tokenizer)
        verify_teacher_target_label_settings(
            teacher_targets,
            teacher_target_label_settings(
                args, resolve_eos_token_ids(tokenizer, student_model.config, student_model.generation_config)
            ),
        )
    elif aligned_groups:
        resolve_aligned_vocab_widths(student_model.config, teacher_config, tokenizer, teacher_tokenizer)
        build_group_comparison(training_config, tokenizer, teacher_tokenizer, "cpu")
    else:
        reject_token_loss_across_tokenizers(training_config.distill_loss, tokenizer, teacher_tokenizer)
        vocab_width = resolve_shared_vocab_width(student_model.config, teacher_config, tokenizer, teacher_tokenizer)
        reject_topk_covering_vocab(training_config.distill_topk, vocab_width, student_model)
    if teacher_targets is None:
        teacher_model = load_distill_teacher(
            args=args,
            model_config=model_config,
            training_config=training_config,
            requested_attn=attn_default,
            is_vlm=resolve_teacher_image_class(
                args, model_config, image_run=is_vlm, multimodal_student=policy.is_vlm, dataset=ds
            ),
            local_rank=context.local_rank,
        )

    log_model_info(student_model, tokenizer)
    if teacher_model is not None and is_global_main_process():
        teacher_params = sum(p.numel() for p in teacher_model.parameters()) / 1e9
        logger.info(f"Teacher model: {args.teacher_model} ({teacher_params:.2f}B params)")

    if is_vlm:
        train_dataset, eval_dataset, data_collator = prepare_raw_vlm_split(
            ds,
            args,
            training_config,
            processing_class,
            tokenizer,
            student_model.config,
            student_model.generation_config,
            desc="Processing VLM distillation dataset",
        )
    else:
        train_dataset, eval_dataset = prepare_chat_text_split(
            ds,
            tokenizer,
            args,
            training_config,
            student_model.config,
            student_model.generation_config,
            desc="Processing distillation dataset",
            teacher_tokenizer=teacher_tokenizer if aligned_groups else None,
        )
        data_collator = build_text_distill_collator(
            args, tokenizer, student_model.config, student_model.generation_config
        )
        if aligned_groups:
            data_collator = TeacherTokensCollator(data_collator)
        if teacher_targets is not None:
            data_collator = TeacherTargetsCollator(data_collator)

    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, training_config)

    callbacks = configure_balancing_and_build_callbacks(
        args,
        training_config,
        student_model,
        context,
        teacher_is_student_checkpoint=_teacher_is_student_checkpoint(args, model_config),
    )
    if teacher_targets is not None:
        callbacks.append(TeacherTargetsCheckpointCallback(teacher_targets.pin))

    barrier()

    trainer = DistributedTeacherDistillationTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        teacher_tokenizer=teacher_tokenizer,
        teacher_targets=teacher_targets,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processing_class,
        callbacks=callbacks,
        peft_config=peft_config,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(
        trainer, context, method_name="Distillation", extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"]
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
