#!/usr/bin/env python
"""SDPG self-distillation (text or VLM): one model is student (prompt only) and privileged teacher (prompt + a
gold-answer hint), whose full-vocabulary distribution supervises the shared response tokens
(``L = L_sft + beta(k)·L_OPD + alpha·L_ref``).

The offline SDPG approximation; the faithful on-policy one runs via ``grpo/online.py --use_sdpg``, off-policy
teacher→student distillation via ``teacher_distill.py``. Takes raw SFT conversations plus a privileged answer field; a
pre-tokenized dataset is not usable here."""

import logging
from functools import partial

from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel
from trl import SFTConfig

from halo.config_validation import reject_non_default_args
from halo.configs.distillation import SelfDistillScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import warn_if_reply_misses_generation_prompt
from halo.data.collators.self_distill import (
    SelfDistillTextCollator,
    SelfDistillVLMDataCollator,
    audit_self_distill_row,
    confidence_normalizer,
    encode_self_distill_row,
    format_field_names,
    privileged_hint,
    teacher_history,
)
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.text_rows import text_render_kwargs
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
from halo.data.render_columns import reject_missing_render_column, render_column_checks_across_ranks
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_detection import reject_audio_unsupported_checkpoint_across_ranks
from halo.entrypoints.data_setup import (
    apply_vision_options,
    disable_trl_dataset_prep,
    load_script_datasets,
    log_script_dataset_examples,
    reject_trl_dataset_prep_args,
    resolve_vlm_run,
)
from halo.entrypoints.model_setup import (
    RowAttentionPlan,
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    plan_row_attention,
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
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows, resolve_tokenizer_subfolder_kwargs
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.runtime.collectives import barrier
from halo.runtime.filesystem import hub_metadata_main_first
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distillation.divergences import verify_same_token_ids
from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer

logger = logging.getLogger(__name__)


def _require_privileged_columns(ds, args) -> None:
    """Raise when a column the collators read is absent: the confidence column and, while OPD carries weight, each
    column filling a hint slot. A missing hint column would distil toward the unhinted model. Rows with a blank named
    slot get no hint, logged once here."""
    if args.confidence_field:
        reject_missing_render_column(ds, str(args.dataset), "confidence_field", args.confidence_field)
    if args.sdpg_beta_base == 0.0:
        return
    fields = SelfDistillScriptArguments.HINT_SLOT_FIELDS
    named = format_field_names(args.sdpg_hint_template)
    columns = {slot: getattr(args, field) for slot, field in fields.items() if slot in named and getattr(args, field)}
    for slot, column in columns.items():
        reject_missing_render_column(ds, str(args.dataset), fields[slot], column)
    train = ds["train"]
    values = [train[column] for column in columns.values()]
    hintless = sum(
        privileged_hint(args.sdpg_hint_template, **dict(zip(columns, row, strict=True))) is None
        for row in zip(*values, strict=True)
    )
    if hintless and is_global_main_process():
        logger.warning(
            f"{hintless} of {len(train)} train rows leave a slot of sdpg_hint_template blank ({sorted(columns.values())}), "
            f"so their privileged teacher runs on the plain prompt (no hint) and OPD distils them toward the "
            f"unhinted model. Check the dataset's hint columns."
        )


def _confidence_normalizer(train_dataset, eval_dataset, args) -> float | None:
    """``None`` without a confidence column. Every rank reads the whole split (a presharded load is refused with
    confidence weighting), so every rank computes the same divisor."""
    if args.confidence_field is None:
        return None
    return confidence_normalizer(train_dataset, eval_dataset, args.confidence_field, args.confidence_power)


def _encode_text_rows(collator, dataset, split: str, num_proc, keep: tuple[str, ...]):
    """Rendered, tokenized and labelled per branch so collation only pads. The length and alignment contract raises
    here, world-uniform: at collate time only the rank drawing the bad row would, and peers hang until the watchdog."""
    return coordinated_map(
        dataset,
        encode_self_distill_row,
        desc=f"Tokenizing self-distill {split} rows",
        num_proc=num_proc,
        remove_columns=[column for column in dataset.column_names if column not in keep],
        fn_kwargs={"collator": collator},
        cache_key_extras=collator.cache_signature(),
    )


def _audit_rows(collator, train_dataset, eval_dataset, num_proc) -> None:
    """Run every row through the VLM collator's alignment contract now, where a raise is world-uniform. Every input
    column is removed from the output: a map writes each column it leaves in place to its cache file, so the audit
    would store a full copy of the split, image bytes included, per node on a non-shared filesystem."""
    for split, dataset in (("train", train_dataset), ("eval", eval_dataset)):
        if dataset is not None:
            coordinated_map(
                dataset,
                audit_self_distill_row,
                desc=f"Auditing self-distill {split} rows",
                num_proc=num_proc,
                remove_columns=dataset.column_names,
                fn_kwargs={"collator": collator},
                cache_key_extras=collator.cache_signature(),
            )


def _build_text_dataset_and_collator(
    ds, args, tokenizer, max_length, model_config, generation_config, num_proc, hint_template
):
    """Text path: the splits encoded once at prep, the confidence column kept for the collator's weights."""
    warn_if_reply_misses_generation_prompt(tokenizer)
    train_dataset = ds["train"]
    eval_dataset = ds.get("test")
    collator = SelfDistillTextCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        hint_template=hint_template,
        answer_field=args.sdpg_answer_field,
        solution_field=args.privileged_solution_field,
        confidence_field=args.confidence_field,
        confidence_power=args.confidence_power,
        confidence_normalizer=_confidence_normalizer(train_dataset, eval_dataset, args),
        response_prompt_template=args.assistant_message_template if args.train_on_completions_only else None,
        train_on_completions_only=args.train_on_completions_only,
        model_config=model_config,
        generation_config=generation_config,
        **text_render_kwargs(args),
    )
    keep = (args.confidence_field,) if args.confidence_field else ()
    return (
        _encode_text_rows(collator, train_dataset, "train", num_proc, keep),
        None if eval_dataset is None else _encode_text_rows(collator, eval_dataset, "eval", num_proc, keep),
        collator,
    )


def _build_vlm_dataset_and_collator(
    ds,
    args,
    processor,
    tokenizer,
    max_length,
    num_proc,
    model_config,
    generation_config,
    hint_template,
    *,
    dataset_presharded: bool,
):
    """The over-length filter measures the hinted teacher branch, the longer: a row whose hint pushes it over would
    otherwise raise in one rank's collator and hang its peers."""
    privileged = tuple(f for f in (args.sdpg_answer_field, args.privileged_solution_field, args.confidence_field) if f)
    hint_kwargs = {"answer_field": args.sdpg_answer_field, "solution_field": args.privileged_solution_field}
    measured_history = (
        None if hint_template is None else partial(teacher_history, hint_template=hint_template, **hint_kwargs)
    )
    ds = prepare_vlm_dataset(
        ds,
        args,
        processor,
        tokenizer,
        max_length,
        num_proc,
        eos_token_ids=resolve_eos_token_ids(tokenizer, model_config, generation_config),
        keep=privileged,
        desc="Processing VLM self-distillation dataset",
        measured_history=measured_history,
        dataset_presharded=dataset_presharded,
    )
    collator = SelfDistillVLMDataCollator(
        processor,
        tokenizer,
        max_length,
        response_prompt_template=args.assistant_message_template if args.train_on_completions_only else None,
        train_on_completions_only=args.train_on_completions_only,
        hint_template=hint_template,
        confidence_field=args.confidence_field,
        confidence_power=args.confidence_power,
        confidence_normalizer=_confidence_normalizer(ds["train"], ds.get("test"), args),
        model_config=model_config,
        generation_config=generation_config,
        **hint_kwargs,
    )
    _audit_rows(collator, ds["train"], ds.get("test"), num_proc)
    return ds["train"], ds.get("test"), collator


def _reference_path(args, model_config) -> str:
    """``reference_model_name_or_path``, else the policy's init weights."""
    return args.reference_model_name_or_path or model_config.model_name_or_path


def _find_separate_reference(args, model_config) -> str | None:
    """The anchor's repo where it is weighted and is not the policy's own, else ``None``."""
    ref_path = _reference_path(args, model_config)
    if args.reference_kl_coef <= 0 or ref_path == model_config.model_name_or_path:
        return None
    return ref_path


def _require_reference_token_ids(args, model_config) -> None:
    """A weighted anchor from another repo must tokenize as the policy's does, and only such an anchor reads
    ``reference_tokenizer_subfolder``. Reads only the tokenizer files, so main runs it before the dataset prep and
    policy load."""
    ref_path = _find_separate_reference(args, model_config)
    if ref_path is None:
        # reference_kl_coef <= 0 with a reference named is refused before this, so the anchor is the student's own.
        if args.reference_tokenizer_subfolder:
            raise ValueError(
                f"reference_tokenizer_subfolder={args.reference_tokenizer_subfolder!r} is set, but "
                f"reference_model_name_or_path names the student's own checkpoint, which takes the student's tokenizer "
                f"(tokenizer_subfolder). Drop reference_tokenizer_subfolder."
            )
        return

    def fetch(local_files_only: bool):
        options = {"trust_remote_code": model_config.trust_remote_code, "local_files_only": local_files_only}
        return (
            AutoTokenizer.from_pretrained(
                model_config.model_name_or_path,
                revision=model_config.model_revision,
                **options,
                **resolve_tokenizer_subfolder_kwargs(model_config.tokenizer_subfolder),
            ),
            AutoTokenizer.from_pretrained(
                ref_path, **options, **resolve_tokenizer_subfolder_kwargs(args.reference_tokenizer_subfolder)
            ),
        )

    verify_same_token_ids(*hub_metadata_main_first("reference_tokenizers", fetch))


def _fetch_reference_config(ref_path: str, model_config) -> PretrainedConfig:
    """COLLECTIVE. The separate reference's config at its main, where its load reads it."""

    def fetch(local_files_only: bool):
        return AutoConfig.from_pretrained(
            ref_path, trust_remote_code=model_config.trust_remote_code, local_files_only=local_files_only
        )

    return hub_metadata_main_first("reference_config", fetch)


def _reject_fa4_reference_request(args, model_config, sft_config, plan: RowAttentionPlan) -> None:
    """COLLECTIVE where a separate reference is weighted. It resolves the policy's request against its own config and
    scores the same padded rows, so a pinned FA4 its load keeps on attention FA4's varlen kernels refuse (Gemma 2 27B
    beside a head_dim-256 Gemma 2 policy, whose own load moves the pin to FA2) is refused before any weight loads."""
    ref_path = _find_separate_reference(args, model_config)
    if ref_path is None:
        return
    reject_fa4_varlen_request(
        model_config,
        plan.attn_default,
        varlen_rows=plan.varlen_rows,
        dtype=resolve_training_dtype(sft_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks),
        checkpoint_config=_fetch_reference_config(ref_path, model_config),
    )


def _load_sdpg_reference(
    *, args, model_config, sft_config, tokenizer, is_vlm: bool, attn_default: str | None, dataset=None
) -> PreTrainedModel | None:
    """``None`` when the anchor is off. Through the shared frozen-reference loader: ``L_ref`` is a divergence against
    the policy, so a reference on another attention backend, carrying live sinks the policy reset, or missing added
    tokens moves the anchor rather than the model."""
    if args.reference_kl_coef <= 0:
        return None
    ref_path = _reference_path(args, model_config)
    if dataset is not None and ref_path != model_config.model_name_or_path:
        reference_config, _ = probe_checkpoint(
            ref_path, revision=None, trust_remote_code=model_config.trust_remote_code
        )
        reject_audio_unsupported_checkpoint_across_ranks(dataset, ref_path, reference_config)
    reference_model = load_frozen_reference_model(
        args,
        model_config,
        sft_config,
        tokenizer,
        ref_path,
        is_vlm=is_vlm,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )
    if is_global_main_process():
        logger.info(f"Loaded frozen reference model from '{ref_path}' (alpha={args.reference_kl_coef})")
    return reference_model


def main():
    args, sft_config, model_config, distributed_args = parse_script_args(
        SelfDistillScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )

    # Both only feed the reference term, which is not built at all below this coefficient.
    if args.reference_kl_coef <= 0:
        reject_non_default_args(
            "Self-distillation with the reference anchor off (reference_kl_coef <= 0)",
            args,
            "reference_model_name_or_path",
            "reference_kl_loss",
        )
    # Both only shape the confidence weights, which no row carries without a confidence column.
    if args.confidence_field is None:
        reject_non_default_args(
            "Self-distillation without a confidence_field", args, "confidence_power", "confidence_weight_opd"
        )
    # All of them shape the OPD term, which is not computed at this coefficient; the reference anchor shares the
    # temperature.
    if args.sdpg_beta_base == 0:
        still_read = {"sdpg_beta_base", "sdpg_temperature"} if args.reference_kl_coef > 0 else {"sdpg_beta_base"}
        reject_non_default_args(
            "Self-distillation with the OPD term off (sdpg_beta_base: 0)",
            args,
            *args.sdpg_field_names(exclude=frozenset(still_read)),
            "sdpg_answer_field",
            "privileged_solution_field",
            "confidence_weight_opd",
            "opd_exclude_eos",
        )
    # The trainer builds its own token-mean cross-entropy, so TRL's loss_type reaches no loss: only the
    # two spellings of that same nll may stand.
    if sft_config.loss_type not in ("nll", "chunked_nll"):
        raise ValueError(
            f"loss_type={sft_config.loss_type!r} is not implemented for self-distillation: the trainer "
            f"computes its own cross-entropy (nll), so the requested loss would be silently ignored. "
            f"Remove loss_type from the YAML."
        )

    if sft_config.packing or sft_config.padding_free:
        raise ValueError(
            "packing / padding_free are not supported for self-distillation: the SelfDistill "
            "collators pad one row per conversation in each branch, which OPD pairs row by row, so "
            "both are forced off below. Remove them from the YAML."
        )
    # eval_packing has nothing to narrow with packing refused above.
    reject_trl_dataset_prep_args("Self-distillation", sft_config, "eval_packing")

    # The teacher branch, the confidence column and the VLM raw columns are no forward kwargs, so HF would strip them.
    sft_config.remove_unused_columns = False

    context = init_training_script(
        args,
        sft_config,
        model_config,
        distributed_args,
        script_prefix="self-distill",
        trainer_cls=DistributedSelfDistillationTrainer,
    )
    parallelism_config = context.parallelism_config
    _require_reference_token_ids(args, model_config)

    ds, dataset_presharded = load_script_datasets(args, parallelism_config, conversation_field=args.conversation_field)
    if dataset_presharded and args.confidence_field:
        raise ValueError(
            "confidence_field divides every weight by the train split's mean confidence, and a presharded "
            "dataset gives each data-parallel rank a different shard, so each would divide by its own. "
            "Load the raw dataset unsharded, or drop confidence_field."
        )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        _require_privileged_columns(ds, args)
    # The data path follows the run: a multimodal student distilled on text-only rows is a text run. Decided before the
    # model load, which needs the checkpoint's processor for an image run.
    is_vlm = resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model)

    # One padded row per conversation in each branch: more than one per batch reaches the varlen kernel.
    plan = plan_row_attention(
        model_config,
        sft_config,
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
    )
    attn_default = plan.attn_default
    _reject_fa4_reference_request(args, model_config, sft_config, plan)
    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=is_vlm, attn_default=attn_default)
    model = policy.model
    if is_vlm:
        mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm, dataset=ds)
    log_model_info(model, tokenizer)

    # No teacher branch is built while the OPD term is off.
    hint_template = args.sdpg_hint_template if args.sdpg_beta_base > 0 else None
    num_proc = resolve_map_num_proc(sft_config.dataset_num_proc)
    if is_vlm:
        train_dataset, eval_dataset, collator = _build_vlm_dataset_and_collator(
            ds,
            args,
            processing_class,
            tokenizer,
            sft_config.max_length,
            num_proc,
            model.config,
            model.generation_config,
            hint_template,
            dataset_presharded=dataset_presharded,
        )
    else:
        train_dataset, eval_dataset, collator = _build_text_dataset_and_collator(
            ds, args, tokenizer, sft_config.max_length, model.config, model.generation_config, num_proc, hint_template
        )

    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, sft_config)

    reference_model = _load_sdpg_reference(
        args=args,
        model_config=model_config,
        sft_config=sft_config,
        tokenizer=tokenizer,
        is_vlm=policy.is_vlm,
        attn_default=attn_default,
        dataset=ds,
    )

    disable_trl_dataset_prep(sft_config)

    callbacks = configure_balancing_and_build_callbacks(args, sft_config, model, context)

    barrier()

    trainer = DistributedSelfDistillationTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        **args.build_sdpg_kwargs(),
        reference_model=reference_model,
        reference_kl_coef=args.reference_kl_coef,
        reference_kl_loss=args.reference_kl_loss,
        confidence_weight_opd=args.confidence_weight_opd,
        opd_exclude_eos=args.opd_exclude_eos,
        use_chunked_distillation_loss=args.use_chunked_distillation_loss,
    )
    run_trainer(
        trainer,
        context,
        method_name="Self-distillation",
        extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
