"""A cache of sampled teacher targets written inside a GPU test the way the producer writes one: each rank scores its
contiguous slice of the rows into its own shard and rank 0 publishes the manifest over them. Also the reference side of
a cached step: a batch's targets as dense probabilities and the forward KL against them."""

import os

import torch
import torch.nn.functional as F
from datasets import Dataset

from halo.entrypoints.teacher_target_scoring import _generation_shards, _merge_split_stats, _score_shard
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import run_on_rank0_raising_everywhere
from halo.runtime.ranks import get_global_rank, get_global_world_size
from halo.trainers.distillation.teacher_targets import (
    TEACHER_TARGET_TOKEN_COLUMNS,
    TEACHER_TARGETS_FORMAT,
    TEACHER_TARGETS_VERSION,
    TeacherTargets,
    load_teacher_targets,
    teacher_target_settings,
    token_ids_digest,
    write_teacher_targets_manifest,
)
from halo.trainers.reference_logps import token_digest


def write_teacher_target_cache(
    directory: str,
    teacher,
    tokenizer,
    rows: Dataset,
    collator,
    args,
    *,
    teacher_name: str,
    num_samples: int,
    seed: int,
) -> TeacherTargets:
    """COLLECTIVE: score ``rows`` with ``teacher`` (placed, frozen, the student's checkpoint, so over its whole logit
    row) into ``directory`` as the ``train`` split a run under ``args`` attaches, and return the cache read back on
    every rank. ``directory`` must be one path every rank sees."""
    rank, world = get_global_rank(), get_global_world_size()
    shards = _generation_shards(["train"], world)["train"]
    local = _score_shard(
        teacher,
        rows,
        collator,
        path=os.path.join(directory, shards[rank]),
        rank=rank,
        world=world,
        vocab_width=None,
        temperature=args.distill_temperature,
        num_samples=num_samples,
        seed=seed,
        device=next(teacher.parameters()).device,
    )
    # Gathered once every rank has closed its shard, so rank 0 publishes over complete files.
    stats = combine_across_ranks(local, _merge_split_stats, what="Gathering the test's teacher target statistics")
    manifest = {
        "format": TEACHER_TARGETS_FORMAT,
        "version": TEACHER_TARGETS_VERSION,
        "mode": "sampled",
        "num_samples": num_samples,
        "seed": seed,
        "temperature": float(args.distill_temperature),
        "teacher": {
            "model": teacher_name,
            "revision": None,
            "vocab_size": teacher.config.get_text_config().vocab_size,
            "token_ids_sha256": token_ids_digest(tokenizer),
        },
        "vocab_width": None,
        "max_target_id": stats["max_target_id"],
        "splits": {
            "train": {
                "num_rows": len(rows),
                "token_digests": {column: token_digest(rows, column) for column in TEACHER_TARGET_TOKEN_COLUMNS},
                "settings": teacher_target_settings(args),
                "shards": shards,
                "stats": stats,
            }
        },
    }
    run_on_rank0_raising_everywhere(
        lambda: write_teacher_targets_manifest(directory, manifest),
        lambda exc: f"Publishing the test's teacher targets in {directory} failed: {exc}",
    )
    return load_teacher_targets(directory)


def dense_teacher_targets(target_ids: torch.Tensor, target_counts: torch.Tensor, num_samples: int, vocab: int):
    """``[B, S, vocab]`` fp32 ``count / N`` of a collated batch's ``[B, S, K]`` targets, zero where nothing was drawn."""
    probs = torch.zeros(*target_ids.shape[:-1], vocab, device=target_ids.device)
    return probs.scatter_add_(-1, target_ids.long(), target_counts.float() / num_samples)


def sampled_kl_per_token(student_logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    """``T**2 * sum_v t_v (log t_v - log p_v)`` per position, ``p`` the student's softmax at ``T`` over its whole row."""
    student_logprobs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    return (torch.xlogy(targets, targets) - targets * student_logprobs).sum(-1) * temperature**2
