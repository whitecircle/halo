#!/usr/bin/env python
"""Distributed offline GRPO: group-relative policy optimization over pre-computed completions and rewards.

An image run (a multimodal checkpoint whose prompts carry images) passes raw rows through: the trainer renders and
tokenizes them with the processor. It supports neither CP nor PP."""

from functools import partial

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.config_validation import reject_unsupported_args
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template, warn_if_reply_misses_generation_prompt
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import alias_images_column, render_column_checks_across_ranks
from halo.data.vlm_detection import reject_audio_columns, reject_image_columns, reject_preprocessed_pixel_columns
from halo.entrypoints.data_setup import (
    apply_vision_options,
    load_script_datasets,
    log_script_dataset_examples,
    resolve_preference_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_export_processor,
    load_model_and_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.runtime.collectives import barrier
from halo.trainers.grpo.offline.offline_rules import (
    forwards_rows_alone,
    reject_image_batches_cut_per_row,
    reject_offline_vlm_parallelism,
    reject_unsupported_reference_input,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
    is_vlm: bool,
):
    """The frozen KL reference the trainer cannot derive from ``policy``, or ``None``. Full fine-tuning sweeps raw
    run-start scores once; only native expert LoRA needs a live, unadapted base, loaded from the configured model, not
    a trained resume checkpoint."""
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=is_vlm,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def _reject_image_batches_cut_per_row(
    args, offline_grpo_config, model_config, dist_args, parallelism_config, requested_attn
) -> None:
    """COLLECTIVE. The trainer's refusal of an image batch its chunked path would cut per row, read off the checkpoint
    config and the backend the load will resolve, so it raises before any weight is read."""
    checkpoint_config, _ = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    if checkpoint_config is None or not (
        offline_grpo_config.use_chunked_grpo_logprobs
        or forwards_rows_alone(offline_grpo_config, parallelism_config, checkpoint_config)
    ):
        return
    planned_attn = resolve_policy_attn_implementation(
        checkpoint_config,
        requested_attn,
        resolve_training_dtype(offline_grpo_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
        sinks_drawn=dist_args.init_from_scratch,
    )
    reject_image_batches_cut_per_row(offline_grpo_config, checkpoint_config, planned_attn)


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.conversation_field,
    )
    ds = alias_images_column(ds, args.images_field, str(args.dataset))
    # Decided before the model load, which needs the processor for an image run, so its refusals below raise before
    # any weight is read.
    is_vlm = resolve_preference_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, method="Offline GRPO"
    )
    if is_vlm:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_preprocessed_pixel_columns(ds, "Offline GRPO")
        reject_offline_vlm_parallelism(parallelism_config)
        # The trainer's image row map templates the prompt with no template column, and the generation prompts are
        # rendered as text.
        reject_unsupported_args(
            "Offline GRPO on image data",
            generate_eval_examples=args.generate_eval_examples,
            **template_column_kwargs(args),
        )
    else:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_image_columns(ds, "Offline GRPO")
            reject_audio_columns(ds, "Offline GRPO")
    # The trainer refuses the same splits at construction; checked here, before the model load.
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    # Padded batches: the CP collator right-pads full rows, the non-CP layout left-pads prompts.
    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    if is_vlm:
        _reject_image_batches_cut_per_row(
            args, offline_grpo_config, model_config, dist_args, parallelism_config, requested_attn
        )
        policy = load_policy_model(
            context, offline_grpo_config, model_config, args, vlm_run=is_vlm, attn_default=requested_attn
        )
        model, tokenizer = policy.model, policy.tokenizer
    else:
        model, tokenizer = load_model_and_tokenizer(
            context, offline_grpo_config, model_config, args, attn_default=requested_attn
        )

    # Both budgets are truncation caps here, and either may be null ("no cap"), so the tokenizer is
    # pinned only when they jointly bound the sequence.
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    # A chat_template override reaches the processor that renders an image run's prompts.
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer) if is_vlm else tokenizer

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm, dataset=ds)

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
        is_vlm=is_vlm,
    )

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}

    warn_if_reply_misses_generation_prompt(processing_class)
    # An image run's rows reach the trainer untemplated: its map renders them through the processor.
    ds_processed = (
        ds
        if is_vlm
        else coordinated_map(
            ds,
            partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
            desc="Applying chat templates",
            **map_kwargs,
        )
    )

    # Only when the callback will consume it: the prep tokenizes the whole test split.
    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
        multimodal_rows=is_vlm,
    )

    barrier()

    # An image run's processing_class is the processor already, which the export saves.
    export_processor = None if is_vlm else load_export_processor(model_config, args, tokenizer)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=is_vlm,
    )
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name="Offline GRPO",
        extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
