"""The drift probe of an SFT run: how far the first token of the replies to a fixed set of prompts has moved from the
starting model's, logged at every evaluation. It reads the prompts' next-token distribution and generates nothing."""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import PreTrainedTokenizer, TrainerCallback
from transformers.trainer_callback import ExportableState

from halo.checkpoint.reading import find_saved_callback_args
from halo.data.chat_render import render_conversation, tokenize_rendered
from halo.data.conversation import resolve_json_value
from halo.data.sources.loading import load_datasets, share_s3_control_files
from halo.models.introspection.unwrapping import base_transformers_model, unwrap_framework_wrappers
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import rank0_verdict
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

FIRST_TOKEN_KL = "eval_drift/first_token_kl"
FIRST_TOKEN_FLIP = "eval_drift/first_token_flip"
TASK_OPEN_RATE = "eval_drift/task_open_rate"

_EVAL_PREFIX = "eval_"
_SAMPLE_SEED = 42
_PROBE_BATCH_SIZE = 8
# With one bin for the rest, this matched the full-vocabulary KL to two decimals on a 30B MoE.
_REFERENCE_TOP_TOKENS = 64
_TASK_ROWS = 4000
_TASK_COVERAGE = 0.9
_LISTED_TOKENS = 5
# The probe renders plain chat, so a dataset without the run's tools or effort column still serves.
_PROBE_RENDER_KNOBS = ("conversation_field", "system_prompt", "model_supports_system_role", "interleaved_thinking")


def _encode_array(array: np.ndarray) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


@dataclass(frozen=True)
class FirstTokenReference:
    """The starting model's first-reply-token distribution, one row per prompt: its ``top_ids`` in falling order, and
    ``bin_logprobs`` holding their log-probs plus a last bin with the log-mass of every other token."""

    top_ids: torch.Tensor
    bin_logprobs: torch.Tensor

    def to_state(self) -> dict[str, str]:
        """Both arrays as base64, exact and about 140 KB at 200 prompts, where JSON numbers would take 26,000 lines of
        ``trainer_state.json``."""
        return {
            "top_ids": _encode_array(self.top_ids.numpy().astype("<i4")),
            "bin_logprobs": _encode_array(self.bin_logprobs.numpy().astype("<f4")),
        }

    @classmethod
    def from_state(cls, state: dict[str, str], num_prompts: int) -> FirstTokenReference:
        top_ids = np.frombuffer(base64.b64decode(state["top_ids"]), dtype="<i4").reshape(num_prompts, -1)
        bins = np.frombuffer(base64.b64decode(state["bin_logprobs"]), dtype="<f4").reshape(num_prompts, -1)
        return cls(torch.from_numpy(top_ids.astype(np.int64)), torch.from_numpy(bins.astype(np.float32)))


def _bin_logprobs(logprobs: torch.Tensor, top_ids: torch.Tensor) -> torch.Tensor:
    rest = logprobs.scatter(-1, top_ids, float("-inf")).logsumexp(dim=-1, keepdim=True)
    return torch.cat([logprobs.gather(-1, top_ids), rest], dim=-1)


@contextmanager
def _evaluating(model: torch.nn.Module) -> Iterator[None]:
    """Eval mode without gradients, and the mode found put back: an evaluation's own log reads it."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


class DriftProbeCallback(TrainerCallback, ExportableState):
    """Logs the ``eval_drift/*`` metrics with the first split's log of every evaluation. The reference is taken at train
    begin, before the first update, unless ``saved`` brings the one of the checkpoint a resume continues.

    Every rank runs every prompt in the same batches: the forward is a collective under FSDP2 and expert or tensor
    parallelism, so the ranks must run equally many. ``task_tokens`` are the tokens the task's replies open with;
    ``None`` leaves the task-open rate out."""

    def __init__(
        self,
        prompts: list[list[int]],
        task_tokens: list[int] | None,
        tokenizer: PreTrainedTokenizer,
        saved: dict[str, Any] | None = None,
    ):
        self.prompts = prompts
        self.task_tokens = task_tokens
        self.tokenizer = tokenizer
        self.reference = None if saved is None else FirstTokenReference.from_state(saved["reference"], len(prompts))
        self._measured_step: int | None = None
        by_length = sorted(range(len(prompts)), key=lambda row: len(prompts[row]))
        self._batches = [
            by_length[start : start + _PROBE_BATCH_SIZE] for start in range(0, len(by_length), _PROBE_BATCH_SIZE)
        ]

    def state(self) -> dict:
        reference = None if self.reference is None else self.reference.to_state()
        return {
            "args": {
                "prompts_digest": _prompts_digest(self.prompts),
                "task_tokens": self.task_tokens,
                "reference": reference,
            },
            "attributes": {},
        }

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        """COLLECTIVE unless a resume brought the reference."""
        if self.reference is not None:
            return
        started = time.perf_counter()
        model = unwrap_framework_wrappers(model)
        top_ids: list[torch.Tensor | None] = [None] * len(self.prompts)
        bins: list[torch.Tensor | None] = [None] * len(self.prompts)
        with _evaluating(model):
            for rows, logprobs in self._first_token_logprobs(model):
                batch_ids = logprobs.topk(_REFERENCE_TOP_TOKENS, dim=-1).indices
                batch_bins = _bin_logprobs(logprobs, batch_ids)
                for row, row_ids, row_bins in zip(rows, batch_ids.cpu(), batch_bins.cpu(), strict=True):
                    top_ids[row], bins[row] = row_ids, row_bins
        self.reference = FirstTokenReference(torch.stack(top_ids), torch.stack(bins))
        if is_global_main_process():
            opened = self._describe_task_tokens(self.reference.top_ids[:, 0].tolist())
            logger.info(
                f"Drift probe: took the starting model's first reply token on {len(self.prompts)} prompts in "
                f"{time.perf_counter() - started:.1f}s. {opened}"
            )

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        """COLLECTIVE at the first log of an evaluation. ``Trainer.evaluate`` logs before it calls ``on_evaluate``, so
        only here can the metrics join the evaluation's own record."""
        if self.reference is None or state.global_step == self._measured_step:
            return
        if not any(key.startswith(_EVAL_PREFIX) for key in logs or ()):
            return
        self._measured_step = state.global_step
        started = time.perf_counter()
        metrics, first_tokens = self._measure(unwrap_framework_wrappers(model))
        logs.update(metrics)
        # `Trainer.log` appended a copy of `logs` to the history right before this call.
        state.log_history[-1].update(metrics)
        if is_global_main_process():
            readings = ", ".join(f"{name.rpartition('/')[2]} {value:.4f}" for name, value in metrics.items())
            listed = ", ".join(
                f"{self.tokenizer.decode([token])!r} {count / len(first_tokens):.1%}"
                for token, count in Counter(first_tokens).most_common(_LISTED_TOKENS)
            )
            logger.info(
                f"Drift probe at step {state.global_step}: {readings}. Most common first tokens: {listed} "
                f"({time.perf_counter() - started:.1f}s)"
            )

    def _measure(self, model: torch.nn.Module) -> tuple[dict[str, float], list[int]]:
        """The metrics over the probe, and each prompt's most likely first token."""
        kl = flipped = 0.0
        first_tokens: list[int] = []
        with _evaluating(model):
            for rows, logprobs in self._first_token_logprobs(model):
                top_ids = self.reference.top_ids[rows].to(logprobs.device)
                start_bins = self.reference.bin_logprobs[rows].to(logprobs.device)
                bins = _bin_logprobs(logprobs, top_ids)
                kl += (start_bins.exp() * (start_bins - bins)).sum().item()
                best = logprobs.max(dim=-1)
                # A tie with the starting model's token is no flip, whichever of the two `max` returns.
                flipped += (bins[:, 0] < best.values).sum().item()
                first_tokens += best.indices.tolist()
        metrics = {FIRST_TOKEN_KL: kl / len(self.prompts), FIRST_TOKEN_FLIP: flipped / len(self.prompts)}
        if self.task_tokens is not None:
            metrics[TASK_OPEN_RATE] = self._task_open_rate(first_tokens)
        return metrics, first_tokens

    def _task_open_rate(self, first_tokens: list[int]) -> float:
        return sum(token in self.task_tokens for token in first_tokens) / len(first_tokens)

    def _describe_task_tokens(self, first_tokens: list[int]) -> str:
        if self.task_tokens is None:
            return f"{TASK_OPEN_RATE} is left out."
        listed = ", ".join(repr(self.tokenizer.decode([token])) for token in self.task_tokens[:_LISTED_TOKENS])
        more = f" and {len(self.task_tokens) - _LISTED_TOKENS} more" if len(self.task_tokens) > _LISTED_TOKENS else ""
        return (
            f"{_TASK_COVERAGE:.0%} of the task's replies open with {listed}{more}, as "
            f"{self._task_open_rate(first_tokens):.1%} of the starting model's do."
        )

    def _first_token_logprobs(self, model: torch.nn.Module) -> Iterator[tuple[list[int], torch.Tensor]]:
        """COLLECTIVE where the forward is: ``(rows, logprobs)`` per batch, ``logprobs`` the ``[rows, vocab]``
        distribution after each prompt's last token."""
        takes_keep = "logits_to_keep" in inspect.signature(base_transformers_model(model).forward).parameters
        for rows in self._batches:
            lengths = [len(self.prompts[row]) for row in rows]
            width = max(lengths)
            # Right-padded as an unpacked training batch is; the pads follow the read position, which no causal model
            # sees.
            input_ids = torch.zeros(len(rows), width, dtype=torch.long)
            attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
            for index, row in enumerate(rows):
                input_ids[index, : lengths[index]] = torch.tensor(self.prompts[row])
                attention_mask[index, : lengths[index]] = 1
            keep = width - min(lengths) + 1
            logits = model(
                input_ids=input_ids.to(model.device),
                attention_mask=attention_mask.to(model.device),
                use_cache=False,
                **({"logits_to_keep": keep} if takes_keep else {}),
            ).logits
            last = torch.tensor(lengths, device=logits.device) - 1 - (width - logits.size(1))
            yield rows, logits[torch.arange(len(rows), device=logits.device), last].float().log_softmax(dim=-1)


def _prompts_digest(prompts: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps(prompts).encode()).hexdigest()


def _probe_messages(row: dict[str, Any], conversation_field: str) -> list[dict[str, Any]]:
    """The row's conversation up to the reply it ends on, whole where it ends on another turn."""
    messages = resolve_json_value(row[conversation_field])
    if not messages:  # the loader keeps a JSON-encoded "[]"
        return []
    return messages[:-1] if messages[-1]["role"] == "assistant" else messages


def _render_probe_prompts(
    dataset: Dataset, tokenizer: PreTrainedTokenizer, num_rows: int, max_length: int, render: dict[str, Any]
) -> list[list[int]]:
    """Up to ``num_rows`` tokenized prompts in a fixed seeded order, passing over a row with no prompt or one longer
    than ``max_length``."""
    order = list(range(len(dataset)))
    random.Random(_SAMPLE_SEED).shuffle(order)
    prompts: list[list[int]] = []
    for index in order:
        if len(prompts) == num_rows:
            break
        row = dataset[index]
        messages = _probe_messages(row, render["conversation_field"])
        if not messages:
            continue
        text = render_conversation(tokenizer, messages, row, add_generation_prompt=True, **render)
        input_ids = tokenize_rendered(tokenizer, text, for_generation=True)["input_ids"]
        if len(input_ids) <= max_length:
            prompts.append(list(input_ids))
    return prompts


def _reply_opening_ids(tokenizer: PreTrainedTokenizer, render: dict[str, Any]) -> list[int] | None:
    """The tokens a prompt ends on right before the reply: the template's generation prompt, or the prompt's last token
    under a template that writes none. ``None`` where the prompt does not end on them as tokens, or where the template
    ends an assistant turn on them too, so that what follows them can be a user turn."""
    question = [{"role": "user", "content": "q"}]
    prompt = render_conversation(tokenizer, question, {}, add_generation_prompt=True, **render)
    unprompted = render_conversation(tokenizer, question, {}, **render)
    if not prompt.startswith(unprompted):
        return None
    prompt_ids = list(tokenize_rendered(tokenizer, prompt, for_generation=True)["input_ids"])
    opening = tokenizer(prompt[len(unprompted) :], add_special_tokens=False)["input_ids"] or prompt_ids[-1:]
    if prompt_ids[-len(opening) :] != opening:
        return None
    exchange = [*question, {"role": "assistant", "content": "r"}, *question]
    rendered = render_conversation(tokenizer, exchange, {}, **render)
    exchange_ids = tokenize_rendered(tokenizer, rendered, for_generation=True)["input_ids"]
    return opening if len(_first_reply_tokens(exchange_ids, opening)) <= 1 else None


def _first_reply_tokens(input_ids: list[int], opening: list[int]) -> list[int]:
    """The token after every occurrence of ``opening``: one per reply of a flat, packed or multi-turn row."""
    ids = np.asarray(input_ids)
    if len(ids) <= len(opening):
        return []
    windows = np.lib.stride_tricks.sliding_window_view(ids[:-1], len(opening))
    starts = np.flatnonzero((windows == np.asarray(opening)).all(axis=1))
    return ids[starts + len(opening)].tolist()


def find_task_tokens(train_dataset: Dataset, opening: list[int] | None) -> list[int] | None:
    """The smallest set of tokens that 90% of the replies in a seeded sample of the tokenized training rows open with;
    ``None`` where no reply follows ``opening``."""
    if opening is None:
        return None
    sample = random.Random(_SAMPLE_SEED).sample(range(len(train_dataset)), min(_TASK_ROWS, len(train_dataset)))
    counts = Counter(
        token for index in sample for token in _first_reply_tokens(train_dataset[index]["input_ids"], opening)
    )
    covered, tokens = 0, []
    for token, count in counts.most_common():
        tokens.append(token)
        covered += count
        if covered >= _TASK_COVERAGE * counts.total():
            break
    return tokens or None


def reject_unsupported_drift_probe(args, training_config, parallelism_args) -> None:
    """Refuse a probe that would never run, whose reference a resume would lose, or whose forward this mode cannot run
    from a callback."""
    if args.drift_probe_dataset is None:
        return
    if training_config.eval_strategy == "no":
        raise ValueError(
            "drift_probe_dataset is measured at every evaluation, and eval_strategy is 'no', so nothing would read "
            "it. Set eval_strategy, or remove drift_probe_dataset."
        )
    if training_config.restore_callback_states_from_checkpoint:
        raise ValueError(
            "drift_probe_dataset restores its own reference on a resume, and restore_callback_states_from_checkpoint "
            "would rebuild the callback from the saved reference alone, without its prompts. Remove "
            "restore_callback_states_from_checkpoint."
        )
    if parallelism_args.pipeline_parallel_size > 1:
        raise ValueError(
            "drift_probe_dataset does not support pipeline parallelism: a stage holds only part of the model, and its "
            "evaluation runs through the pipeline schedule, which a callback's own forward does not. Remove "
            "drift_probe_dataset, or drop pipeline_parallel_size."
        )
    if parallelism_args.context_parallel_size > 1:
        raise ValueError(
            "drift_probe_dataset does not support Context Parallelism: each rank holds the logits of its own chunk of "
            "the sequence, so most ranks never see a prompt's last position. Remove drift_probe_dataset, or drop "
            "context_parallel_size."
        )


def build_drift_probe_callback(
    args, training_config, train_dataset: Dataset, tokenizer: PreTrainedTokenizer, *, resume_checkpoint: str | None
) -> DriftProbeCallback | None:
    """COLLECTIVE: the probe over ``args.drift_probe_dataset``, ``None`` without one. A resume continues with the
    reference ``resume_checkpoint`` carries, and raises where it carries none or one of other prompts."""
    path = args.drift_probe_dataset
    if path is None:
        return None
    render = {knob: getattr(args, knob) for knob in _PROBE_RENDER_KNOBS}
    share_s3_control_files(path)
    dataset = load_datasets(path, None, None, conversation_field=args.conversation_field)["train"]
    prompts = _render_probe_prompts(dataset, tokenizer, args.drift_probe_rows, training_config.max_length, render)
    if not prompts:
        raise ValueError(
            f"drift_probe_dataset {path!r} leaves no prompt: every row is a lone reply or longer than "
            f"max_length={training_config.max_length} tokens."
        )
    if len(prompts) < args.drift_probe_rows and is_global_main_process():
        logger.warning(
            f"drift_probe_dataset {path!r} yields {len(prompts)} prompts of the {args.drift_probe_rows} that "
            f"drift_probe_rows asks for."
        )
    if resume_checkpoint is not None:
        saved = rank0_verdict(
            partial(find_saved_callback_args, resume_checkpoint, DriftProbeCallback.__name__),
            f"Reading the drift reference of {resume_checkpoint}",
        )
        if saved is None or saved["reference"] is None:
            raise ValueError(
                f"Checkpoint {resume_checkpoint} carries no drift reference, so drift would be measured from the "
                f"resumed weights and not from the starting model. Resume without drift_probe_dataset, or start a new "
                f"run with it."
            )
        if saved["prompts_digest"] != _prompts_digest(prompts):
            raise ValueError(
                f"Checkpoint {resume_checkpoint} carries the drift reference of other prompts. Resume with the "
                f"drift_probe_dataset, drift_probe_rows, max_length and chat template it was saved with, or without "
                f"drift_probe_dataset."
            )
        return DriftProbeCallback(prompts, saved["task_tokens"], tokenizer, saved)
    # Rank 0's, since each rank of a presharded corpus samples its own rows.
    task_tokens = broadcast_from_rank0(find_task_tokens(train_dataset, _reply_opening_ids(tokenizer, render)))
    if task_tokens is None and is_global_main_process():
        logger.warning(
            f"{TASK_OPEN_RATE} is left out: the token a reply opens with cannot be read from the training rows, "
            f"because none holds the chat template's generation prompt or the template ends every turn alike."
        )
    return DriftProbeCallback(prompts, task_tokens, tokenizer)
