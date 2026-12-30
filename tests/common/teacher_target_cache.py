"""A cache of sampled teacher targets written inside a GPU test through the producer's own scoring and publish. Also the
reference side of a cached step: a batch's targets as dense probabilities and the forward KL against them."""

import types

import torch
import torch.nn.functional as F
from datasets import Dataset

from halo.data.turn_markers import resolve_eos_token_ids
from halo.entrypoints.teacher_target_scoring import write_teacher_targets
from halo.trainers.distillation.teacher_targets import (
    TeacherTargets,
    load_teacher_targets,
    teacher_target_label_settings,
    teacher_target_settings,
)

# The tests label their own rows, so the record names the whole-row setup.
_WHOLE_ROW_LABELS = types.SimpleNamespace(train_on_completions_only=False, assistant_message_template=None)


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
    write_teacher_targets(
        teacher,
        {"train": rows},
        collator,
        directory,
        teacher_name=teacher_name,
        teacher_revision=None,
        teacher_vocab_size=teacher.config.get_text_config().vocab_size,
        teacher_tokenizer=tokenizer,
        vocab_width=None,
        settings=teacher_target_settings(args),
        label_settings=teacher_target_label_settings(
            _WHOLE_ROW_LABELS, resolve_eos_token_ids(tokenizer, teacher.config, None)
        ),
        temperature=args.distill_temperature,
        num_samples=num_samples,
        seed=seed,
        device=next(teacher.parameters()).device,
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
