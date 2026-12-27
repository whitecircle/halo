"""The producer of cached teacher targets (Random Sampling KD, Anshumann et al., *Sparse Logit Sampling*,
arXiv:2503.16870): a teacher-distillation YAML's own text or image rows, scored once by its teacher and written beside a
manifest holding each split's identity. Data-parallel over ranks with an unsharded teacher, one row per forward."""

import gc
import logging
import os
import uuid
from collections.abc import Iterable, Mapping

import numpy as np
import torch
from datasets import Dataset

from halo.configs.distillation import (
    TeacherDistillationConfig,
    TeacherDistillScriptArguments,
    TeacherTargetScoringArguments,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_detection import reject_audio_columns_across_ranks
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.entrypoints.data_setup import (
    load_script_datasets,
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
)
from halo.entrypoints.script import init_training_script
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows
from halo.runtime.collectives import broadcast_from_rank0, combine_across_ranks
from halo.runtime.consensus import DeferredRankFailure, run_on_rank0_raising_everywhere
from halo.runtime.filesystem import is_output_shared_filesystem
from halo.runtime.ranks import get_global_rank, get_global_world_size, get_num_nodes, is_global_main_process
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
    TEACHER_TARGETS_FORMAT,
    TEACHER_TARGETS_VERSION,
    TeacherTargetShardWriter,
    draw_teacher_targets,
    reject_unservable_by_teacher_targets,
    resolve_row_digests,
    row_draw_seed,
    teacher_target_label_settings,
    teacher_target_settings,
    token_ids_digest,
    write_teacher_targets_manifest,
)

logger = logging.getLogger(__name__)


def _score_rows(teacher, rows, collator, writer, *, vocab_width, temperature, num_samples, seed, device) -> dict:
    """Draw and write each row's targets; returns this rank's sums for the split's log."""
    unique_counts = torch.zeros(num_samples + 1, dtype=torch.int64)
    totals = {"rows": 0, "entropy": 0.0, "top1": 0.0, "draw_variance": 0.0, "max_target_id": -1}
    for row, row_digest in zip(rows, resolve_row_digests(collator).row_digests(rows), strict=True):
        batch = collator([row])
        supervised = (batch["labels"][0, 1:] != LABEL_IGNORE_INDEX).nonzero().squeeze(-1).to(device)
        inputs = logits_forward_inputs({key: value.to(device) for key, value in batch.items()})
        logits = teacher(**inputs).logits[0, :-1, :vocab_width]
        generator = torch.Generator(device=device).manual_seed(row_draw_seed(seed, row_digest))
        parts = []
        for positions in supervised.split(logit_chunk_rows(logits.size(-1))):
            logprobs = softened_log_probs(logits[positions], temperature)
            probs = logprobs.exp()
            parts.append(draw_teacher_targets(probs, num_samples, generator))
            totals["entropy"] += float(-(probs * logprobs).sum())
            totals["top1"] += float(probs.max(-1).values.sum()) if probs.numel() else 0.0
            totals["draw_variance"] += float((1 - probs.square().sum(-1)).sum())
        ids, counts, lengths = (torch.cat(part) for part in zip(*parts, strict=True))
        writer.add_row(ids, counts, lengths, supervised)
        totals["rows"] += 1
        totals["max_target_id"] = max(totals["max_target_id"], int(ids.max()) if ids.numel() else -1)
        unique_counts += torch.bincount(lengths.cpu(), minlength=num_samples + 1)
    return {**totals, "unique_counts": unique_counts.tolist()}


def _generation_shards(splits: Iterable[str], world: int) -> dict[str, list[str]]:
    """COLLECTIVE: agree on a new set of shard paths for this scoring run, relative to the manifest."""
    generation = broadcast_from_rank0(uuid.uuid4().hex if is_global_main_process() else None)
    return {
        split: [f"generation-{generation}/{split}/shard-{rank:05d}-of-{world:05d}.arrow" for rank in range(world)]
        for split in splits
    }


def _score_shard(teacher, rows, collator, *, path: str, rank: int, world: int, **draw) -> dict:
    """Write this rank's contiguous slice to ``path`` and return its scoring statistics."""
    start, stop = len(rows) * rank // world, len(rows) * (rank + 1) // world
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with TeacherTargetShardWriter(path) as writer, torch.no_grad():
        return _score_rows(teacher, rows.select(range(start, stop)), collator, writer, **draw)


def _reject_per_node_output(directory: str) -> None:
    """Refuse node-local output across nodes before any model loads: rank 0 writes the manifest over every shard."""
    if get_num_nodes() > 1 and not is_output_shared_filesystem():
        raise ValueError(
            f"The producer runs on {get_num_nodes()} nodes with node-local output (DIST_OUTPUT_SHARED_FILESYSTEM=0 "
            f"or DIST_SHARED_FILESYSTEM=0), and global rank 0 publishes the manifest only once it sees every rank's "
            f"shard under output_dir={directory!r}. Put output_dir on a filesystem every node mounts and set "
            f"DIST_OUTPUT_SHARED_FILESYSTEM=1, or score on one node."
        )


def _merge_split_stats(parts: list[dict]) -> dict:
    unique_counts = np.sum([part["unique_counts"] for part in parts], axis=0)
    positions = int(unique_counts.sum())
    cumulative = np.cumsum(unique_counts)

    def percentile(q: float) -> int:
        return int(np.searchsorted(cumulative, q * positions)) if positions else 0

    return {
        "supervised_positions": positions,
        "supervised_positions_per_row": positions / max(sum(part["rows"] for part in parts), 1),
        "unique_per_position_mean": float(unique_counts @ np.arange(unique_counts.size)) / max(positions, 1),
        "unique_per_position_p50": percentile(0.5),
        "unique_per_position_p90": percentile(0.9),
        "unique_per_position_p99": percentile(0.99),
        "unique_per_position_max": int(np.flatnonzero(unique_counts).max()) if positions else 0,
        "positions_single_token_fraction": float(unique_counts[1]) / max(positions, 1),
        "teacher_entropy_mean": sum(part["entropy"] for part in parts) / max(positions, 1),
        "teacher_top1_prob_mean": sum(part["top1"] for part in parts) / max(positions, 1),
        # Summed over the vocabulary, the variance of a position's targets is this over N.
        "teacher_draw_variance_mean": sum(part["draw_variance"] for part in parts) / max(positions, 1),
        "max_target_id": max(part["max_target_id"] for part in parts),
    }


def _merge_split_parts(parts: list[dict]) -> dict:
    """A split's identity and merged statistics; raises where the ranks hold different rows, since each scored its
    slice of its own copy and the manifest names one."""
    identities = [part["identity"] for part in parts]
    differ = [rank for rank, identity in enumerate(identities) if identity != identities[0]]
    if differ:
        raise ValueError(
            f"Ranks {differ} hold other rows than rank 0 for this split ({identities[0]} on rank 0), so their shards "
            f"would hold targets for rows the manifest does not name. Give every rank the same dataset copy, tokenizer "
            f"and processor files, or score on one node."
        )
    return {**identities[0], "stats": _merge_split_stats([part["stats"] for part in parts])}


def write_teacher_targets(
    teacher,
    rows_by_split: Mapping[str, Dataset],
    collator,
    directory: str,
    *,
    teacher_name: str,
    teacher_revision: str | None,
    teacher_vocab_size: int,
    teacher_tokenizer,
    vocab_width: int | None,
    settings: dict,
    label_settings: dict,
    temperature: float,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> None:
    """COLLECTIVE: score this rank's contiguous slice of each split of ``rows_by_split`` with ``teacher`` (placed,
    frozen) into its own shard under ``directory``, then publish the manifest over every shard from rank 0, last.
    ``directory`` must be one path every rank sees."""
    rank, world = get_global_rank(), get_global_world_size()
    shards = _generation_shards(rows_by_split, world)
    splits = {}
    for name, rows in rows_by_split.items():
        # Before the draws, so rows that change while they are scored (an image file, a template's date) leave a cache
        # that training refuses, and a rank that cannot read its images stops the others before they score.
        guard = DeferredRankFailure(f"Identifying the '{name}' rows for teacher targets", exc_type=RuntimeError)
        identity = guard.run(
            lambda rows=rows: {
                "num_rows": len(rows),
                "token_digests": resolve_row_digests(collator).split_digests(rows),
            }
        )
        guard.store_reject(f"teacher_targets_identity_{name}")
        guard = DeferredRankFailure(f"Scoring the '{name}' teacher targets", exc_type=RuntimeError)
        local = guard.run(
            lambda name=name, rows=rows, identity=identity: {
                "identity": identity,
                "stats": _score_shard(
                    teacher,
                    rows,
                    collator,
                    path=os.path.join(directory, shards[name][rank]),
                    rank=rank,
                    world=world,
                    vocab_width=vocab_width,
                    temperature=temperature,
                    num_samples=num_samples,
                    seed=seed,
                    device=device,
                ),
            }
        )
        guard.store_reject(f"teacher_targets_{name}")
        split = combine_across_ranks(local, _merge_split_parts, what=f"Gathering the '{name}' target statistics")
        splits[name] = {**split, "settings": settings, "shards": shards[name]}
        if is_global_main_process():
            logger.info(f"Teacher targets, '{name}' split: {split['stats']}")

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
                "num_samples": num_samples,
                "seed": seed,
                "temperature": float(temperature),
                "teacher": {
                    "model": teacher_name,
                    "revision": teacher_revision,
                    "vocab_size": teacher_vocab_size,
                    "token_ids_sha256": token_ids_digest(teacher_tokenizer),
                },
                "vocab_width": vocab_width,
                "label_settings": label_settings,
                "max_target_id": max(entry["stats"]["max_target_id"] for entry in splits.values()),
                "splits": splits,
            },
        )
        generation = next(iter(shards.values()))[0].split("/", 1)[0]
        logger.info(
            f"Wrote teacher targets to {directory}, shards under {generation}/; train with teacher_targets: {directory}"
        )

    run_on_rank0_raising_everywhere(
        publish, lambda exc: f"Publishing the teacher targets in {directory} failed: {exc}"
    )


def run_teacher_target_scoring(
    args: TeacherDistillScriptArguments,
    training_config: TeacherDistillationConfig,
    model_config: ModelArguments,
    dist_args: ParallelismArguments,
    scoring: TeacherTargetScoringArguments,
) -> None:
    """COLLECTIVE: score every split of the training YAML's rows and write the cache into ``output_dir``, its manifest
    last."""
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
    _reject_per_node_output(training_config.output_dir)
    ds, dataset_presharded = load_script_datasets(
        args, context.parallelism_config, conversation_field=args.conversation_field
    )
    if dataset_presharded:
        raise ValueError(
            f"dataset={args.dataset!r} is a pre-processed dataset written with --num_shards above 1, which gives each "
            f"data-parallel rank its own slice, and the producer scores whole splits in row order. Point dataset at "
            f"one written with --num_shards 1 (prepare_dataset.py), for the producer and the training run alike."
        )
    is_vlm = resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model)
    reject_audio_columns_across_ranks(ds, "Teacher-target scoring")

    teacher_tokenizer, teacher_config = load_teacher_metadata(args=args, model_config=model_config)
    reject_neutralized_teacher_sinks(teacher_config, reset_sinks=args.reset_sinks)
    attn_default = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, companion_configs=(teacher_config,)
    )
    # The student loads as the training script loads it, so its tokenizer setup and row cap are the run's.
    policy = load_policy_model(context, training_config, model_config, args, vlm_run=is_vlm, attn_default=attn_default)
    student = policy.model
    if is_vlm:
        mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = apply_max_length(training_config, args, student, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)
    reject_token_loss_across_tokenizers(training_config.distill_loss, tokenizer, teacher_tokenizer)
    vocab_width = resolve_shared_vocab_width(student.config, teacher_config, tokenizer, teacher_tokenizer)
    # Each desc enters the row map's cache key, so the training script's own reuses the mapped rows.
    if is_vlm:
        apply_image_pixel_bounds(processing_class, args.min_pixels, args.max_pixels)
        train, test, collator = prepare_raw_vlm_split(
            ds,
            args,
            training_config,
            processing_class,
            tokenizer,
            student.config,
            student.generation_config,
            desc="Processing VLM distillation dataset",
        )
    else:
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
    label_settings = teacher_target_label_settings(
        args, resolve_eos_token_ids(tokenizer, student.config, student.generation_config)
    )
    multimodal_student = policy.is_vlm
    del policy, student
    gc.collect()
    torch.cuda.empty_cache()

    teacher = load_distill_teacher(
        args=args,
        model_config=model_config,
        training_config=training_config,
        requested_attn=attn_default,
        is_vlm=resolve_teacher_image_class(
            args, model_config, image_run=is_vlm, multimodal_student=multimodal_student, dataset=ds
        ),
        local_rank=context.local_rank,
    )
    device = torch.device("cuda", context.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    teacher.to(device).eval().requires_grad_(False)

    write_teacher_targets(
        teacher,
        {name: rows for name, rows in (("train", train), ("test", test)) if rows is not None},
        collator,
        training_config.output_dir,
        teacher_name=args.teacher_model,
        teacher_revision=args.teacher_model_revision,
        teacher_vocab_size=teacher_config.get_text_config().vocab_size,
        teacher_tokenizer=teacher_tokenizer,
        vocab_width=vocab_width,
        settings=teacher_target_settings(training_config),
        label_settings=label_settings,
        temperature=training_config.distill_temperature,
        num_samples=scoring.teacher_target_samples,
        seed=scoring.teacher_target_seed,
        device=device,
    )
