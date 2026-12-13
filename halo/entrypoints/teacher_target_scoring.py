"""The producer of cached teacher targets (Random Sampling KD, Anshumann et al., *Sparse Logit Sampling*,
arXiv:2503.16870): a teacher-distillation YAML's own text rows, scored once by its teacher and written beside a
manifest holding each split's identity. Data-parallel over ranks with an unsharded teacher, one row per forward."""

import gc
import logging
import os

import numpy as np
import torch

from halo.configs.distillation import (
    TeacherDistillationConfig,
    TeacherDistillScriptArguments,
    TeacherTargetScoringArguments,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.data_setup import load_script_datasets, prepare_chat_text_split, resolve_vlm_run
from halo.entrypoints.distillation_teacher import (
    build_text_distill_collator,
    load_distill_teacher,
    load_teacher_metadata,
    reject_neutralized_teacher_sinks,
    uses_teacher_image_class,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
)
from halo.entrypoints.script import init_training_script, parse_script_args
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import DeferredRankFailure, run_on_rank0_raising_everywhere
from halo.runtime.ranks import get_global_rank, get_global_world_size, is_global_main_process
from halo.trainers.distillation.divergences import (
    logits_forward_inputs,
    resolve_shared_vocab_width,
    softened_log_probs,
)
from halo.trainers.distillation.teacher_distillation import (
    DistributedTeacherDistillationTrainer,
    reject_token_loss_across_tokenizers,
)
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGET_TOKEN_COLUMNS,
    TEACHER_TARGETS_FORMAT,
    TEACHER_TARGETS_MANIFEST,
    TEACHER_TARGETS_VERSION,
    TeacherTargetShardWriter,
    draw_teacher_targets,
    reject_unservable_by_teacher_targets,
    row_draw_seed,
    teacher_target_settings,
    token_ids_digest,
    write_teacher_targets_manifest,
)
from halo.trainers.reference_logps import token_digest

logger = logging.getLogger(__name__)


def _score_rows(teacher, rows, collator, writer, *, vocab_width, temperature, num_samples, seed, device) -> dict:
    """Draw and write each row's targets; returns this rank's sums for the split's log."""
    unique_counts = torch.zeros(num_samples + 1, dtype=torch.int64)
    totals = {"entropy": 0.0, "top1": 0.0, "max_target_id": -1}
    for row in rows:
        batch = collator([row])
        supervised = (batch["labels"][0, 1:] != LABEL_IGNORE_INDEX).nonzero().squeeze(-1).to(device)
        inputs = logits_forward_inputs({key: value.to(device) for key, value in batch.items()})
        logprobs = softened_log_probs(teacher(**inputs).logits[0, :-1, :vocab_width][supervised], temperature)
        probs = logprobs.exp()
        generator = torch.Generator(device=device).manual_seed(row_draw_seed(seed, row["input_ids"]))
        ids, counts, lengths = draw_teacher_targets(probs, num_samples, generator)
        writer.add_row(ids, counts, lengths, supervised)
        totals["entropy"] += float(-(probs * logprobs).sum())
        totals["top1"] += float(probs.max(-1).values.sum()) if probs.numel() else 0.0
        totals["max_target_id"] = max(totals["max_target_id"], int(ids.max()) if ids.numel() else -1)
        unique_counts += torch.bincount(lengths.cpu(), minlength=num_samples + 1)
    return {**totals, "unique_counts": unique_counts.tolist()}


def _merge_split_stats(parts: list[dict]) -> dict:
    unique_counts = np.sum([part["unique_counts"] for part in parts], axis=0)
    positions = int(unique_counts.sum())
    cumulative = np.cumsum(unique_counts)

    def percentile(q: float) -> int:
        return int(np.searchsorted(cumulative, q * positions)) if positions else 0

    return {
        "supervised_positions": positions,
        "unique_per_position_mean": float(unique_counts @ np.arange(unique_counts.size)) / max(positions, 1),
        "unique_per_position_p50": percentile(0.5),
        "unique_per_position_p90": percentile(0.9),
        "unique_per_position_p99": percentile(0.99),
        "unique_per_position_max": int(np.flatnonzero(unique_counts).max()) if positions else 0,
        "positions_single_token_fraction": float(unique_counts[1]) / max(positions, 1),
        "teacher_entropy_mean": sum(part["entropy"] for part in parts) / max(positions, 1),
        "teacher_top1_prob_mean": sum(part["top1"] for part in parts) / max(positions, 1),
        "max_target_id": max(part["max_target_id"] for part in parts),
    }


def run_teacher_target_scoring() -> None:
    """COLLECTIVE: parse the training YAML plus :class:`TeacherTargetScoringArguments`, score every split, and write
    the cache into ``output_dir``, its manifest last."""
    args, training_config, model_config, dist_args, scoring = parse_script_args(
        TeacherDistillScriptArguments,
        TeacherDistillationConfig,
        ModelArguments,
        ParallelismArguments,
        TeacherTargetScoringArguments,
    )
    if args.teacher_targets:
        raise ValueError("The producer scores with teacher_model; unset teacher_targets in its YAML.")
    reject_unservable_by_teacher_targets(training_config)
    training_config.resume_from_checkpoint = None
    context = init_training_script(
        args,
        training_config,
        model_config,
        dist_args,
        script_prefix="teacher-targets",
        trainer_cls=DistributedTeacherDistillationTrainer,
    )
    ds, dataset_presharded = load_script_datasets(
        args, context.parallelism_config, conversation_field=args.conversation_field
    )
    if dataset_presharded:
        raise ValueError("The producer scores whole splits by row order; load the dataset whole on every rank.")
    if resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model):
        raise ValueError("Cached teacher targets serve text rows, and this run takes the VLM path.")

    teacher_tokenizer, teacher_config = load_teacher_metadata(args=args, model_config=model_config)
    reject_neutralized_teacher_sinks(teacher_config, reset_sinks=args.reset_sinks)
    attn_default = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, companion_configs=(teacher_config,)
    )
    # The student loads as the training script loads it, so its tokenizer setup and row cap are the run's.
    policy = load_policy_model(context, training_config, model_config, args, vlm_run=False, attn_default=attn_default)
    student = policy.model
    tokenizer = apply_max_length(training_config, args, student, policy.tokenizer)
    install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, False)
    reject_token_loss_across_tokenizers(training_config.distill_loss, tokenizer, teacher_tokenizer)
    vocab_width = resolve_shared_vocab_width(student.config, teacher_config, tokenizer, teacher_tokenizer)
    train, test = prepare_chat_text_split(
        ds,
        tokenizer,
        args,
        training_config,
        student.config,
        student.generation_config,
        desc="Processing distillation dataset",
    )
    collator = build_text_distill_collator(args, tokenizer, student.config, student.generation_config)
    multimodal_student = policy.is_vlm
    del policy, student
    gc.collect()
    torch.cuda.empty_cache()

    teacher = load_distill_teacher(
        args=args,
        model_config=model_config,
        training_config=training_config,
        requested_attn=attn_default,
        is_vlm=uses_teacher_image_class(
            args, model_config, image_run=False, multimodal_student=multimodal_student, dataset=ds
        ),
        local_rank=context.local_rank,
    )
    device = torch.device("cuda", context.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    teacher.to(device).eval().requires_grad_(False)

    rank, world = get_global_rank(), get_global_world_size()
    directory = training_config.output_dir
    settings = teacher_target_settings(training_config)
    # A manifest left by an earlier run would vouch for shards this run is about to replace.
    run_on_rank0_raising_everywhere(
        lambda: os.remove(manifest)
        if os.path.exists(manifest := os.path.join(directory, TEACHER_TARGETS_MANIFEST))
        else None,
        lambda exc: f"Removing the stale {TEACHER_TARGETS_MANIFEST} from {directory} failed: {exc}",
    )
    splits = {}
    for name, rows in (("train", train), ("test", test)):
        if rows is None:
            continue
        shards = [os.path.join(name, f"shard-{shard:05d}-of-{world:05d}.arrow") for shard in range(world)]
        start, stop = len(rows) * rank // world, len(rows) * (rank + 1) // world
        guard = DeferredRankFailure(f"Scoring the '{name}' teacher targets", exc_type=RuntimeError)

        def score(name=name, rows=rows, shards=shards, start=start, stop=stop) -> dict:
            os.makedirs(os.path.join(directory, name), exist_ok=True)
            with TeacherTargetShardWriter(os.path.join(directory, shards[rank])) as writer, torch.no_grad():
                return _score_rows(
                    teacher,
                    rows.select(range(start, stop)),
                    collator,
                    writer,
                    vocab_width=vocab_width,
                    temperature=training_config.distill_temperature,
                    num_samples=scoring.teacher_target_samples,
                    seed=scoring.teacher_target_seed,
                    device=device,
                )

        local = guard.run(score)
        guard.store_reject(f"teacher_targets_{name}")
        stats = combine_across_ranks(local, _merge_split_stats, what=f"Gathering the '{name}' target statistics")
        splits[name] = {
            "num_rows": len(rows),
            "token_digests": {column: token_digest(rows, column) for column in TEACHER_TARGET_TOKEN_COLUMNS},
            "settings": settings,
            "shards": shards,
            "stats": stats,
        }
        if is_global_main_process():
            logger.info(f"Teacher targets, '{name}' split: {stats}")

    def publish() -> None:
        missing = [
            shard
            for entry in splits.values()
            for shard in entry["shards"]
            if not os.path.isfile(os.path.join(directory, shard))
        ]
        if missing:
            raise RuntimeError(
                f"Rank 0 cannot see {missing} under {directory}: every rank writes its own shard there, so output_dir "
                f"must be on a filesystem all ranks share."
            )
        write_teacher_targets_manifest(
            directory,
            {
                "format": TEACHER_TARGETS_FORMAT,
                "version": TEACHER_TARGETS_VERSION,
                "mode": "sampled",
                "num_samples": scoring.teacher_target_samples,
                "seed": scoring.teacher_target_seed,
                "temperature": float(training_config.distill_temperature),
                "teacher": {
                    "model": args.teacher_model,
                    "revision": args.teacher_model_revision,
                    "vocab_size": teacher_config.get_text_config().vocab_size,
                    "token_ids_sha256": token_ids_digest(teacher_tokenizer),
                },
                "vocab_width": vocab_width,
                "max_target_id": max(entry["stats"]["max_target_id"] for entry in splits.values()),
                "splits": splits,
            },
        )
        logger.info(f"Wrote teacher targets to {directory}; train with teacher_targets: {directory}")

    run_on_rank0_raising_everywhere(
        publish, lambda exc: f"Publishing the teacher targets in {directory} failed: {exc}"
    )
