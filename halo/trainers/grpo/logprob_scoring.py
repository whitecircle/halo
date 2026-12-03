"""GRPO's trainer-side log-prob scoring: the chunked hidden-state sweep, the full-logits memory guard, the KL reference
policy and the protected-token entropy mask."""

import inspect
import logging
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from trl import GRPOTrainer
from trl.extras.profiling import profiling_decorator

from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS
from halo.distributed.context_parallel.sequence_chunks import cp_shift_against_full_labels
from halo.distributed.context_parallel.ulysses_model import find_ulysses_model
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.tensor_parallel.hf_plan import plan_shards_param
from halo.distributed.tensor_parallel.local_linears import runs_local_forward
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.selection import effective_attn_implementation
from halo.models.forward_capture import capturing_forward_outputs
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.module_tree import embedding_module, find_module_path, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import iter_balancing_routers
from halo.models.moe.family_specs import attention_reads_row_positions
from halo.models.segment_markers import segment_markers_for
from halo.runtime.collectives import barrier
from halo.runtime.consensus import rank_consensus
from halo.runtime.ranks import is_global_main_process
from halo.trainers.full_logits_memory import LogitsWidth, verify_full_logits_fit
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.head_projection import HeadProjector, OutputEmbedding, resolve_output_embedding
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin

logger = logging.getLogger(__name__)

# Bytes per logit the full-logits loss forward holds at its peak: an fp32 plane, or the bf16 logits
# plus the bf16 log-softmax TRL's selective_log_softmax saves for backward.
FULL_LOGITS_BYTES_PER_LOGIT = 4


class RowSpan(IntEnum):
    """The columns of a :func:`row_spans_on_device` table. :attr:`MALFORMED` closes the columns a stashed table keeps."""

    LO = 0
    HI = 1
    COMPLETION = 2
    MALFORMED = 3


STASHED_COLUMNS = slice(RowSpan.MALFORMED)


@dataclass(frozen=True, eq=False)
class CompletionTerm:
    """A per-token term a host's loss reads off the policy's completion rows in its own loss forward, so the policy
    runs forward and backward once. The full-logits scorer appends each forward's ``[rows, C, V]`` completion logits,
    pre-temperature and carrying the graph, to ``logits``. The chunked scorer calls ``score(head, rows, positions)``
    with the policy's head inputs (``HeadProjector.head_inputs``, the ones its log-probs read) at the positions ``mask``
    (``[B, C]``) keeps, ``positions`` indexing the flattened ``[B, C]`` window, and appends the ``[B, C]`` result, zero
    off the mask, to ``per_token``."""

    mask: torch.Tensor
    score: Callable[[HeadProjector, list[torch.Tensor], torch.Tensor], torch.Tensor]
    logits: list[torch.Tensor] = field(default_factory=list)
    per_token: list[torch.Tensor] = field(default_factory=list)


def row_spans_on_device(attention_mask: torch.Tensor, completion_width: int = 0) -> torch.Tensor:
    """``[rows, 4]`` int64 on the mask's device, no host sync, with the columns of :class:`RowSpan`: each row's
    real-token span (a 1-token span is widened by a neighbour so the next-token shift leaves a position), its count in
    the mask's last ``completion_width`` columns, and whether it is malformed (no real token, or a hole in them)."""
    real = attention_mask.detach().bool()
    width = real.size(1)
    columns = torch.arange(width, device=real.device)
    lo = torch.where(real, columns, width).amin(dim=1)
    hi = torch.where(real, columns + 1, 0).amax(dim=1)
    malformed = real.sum(dim=1) != hi - lo
    completion = real[:, -completion_width:].sum(dim=1) if completion_width > 0 else torch.zeros_like(lo)
    thin = hi - lo < 2
    widen_left = thin & (lo > 0)
    return torch.stack(
        [
            torch.where(widen_left, lo - 1, lo),
            torch.where(thin & ~widen_left, hi + 1, hi),
            completion,
            malformed.long(),
        ],
        dim=1,
    )


def validate_row_spans(spans: torch.Tensor) -> None:
    """Raise on the first malformed row of a host-side :func:`row_spans_on_device` table. A hole in the mask shifts
    every log-prob after it, as the dense path tail-aligns."""
    malformed = spans[:, RowSpan.MALFORMED].nonzero()
    if malformed.numel():
        raise ValueError(
            f"Row {int(malformed[0])} has an empty or non-contiguous attention mask; the per-row dense log-prob path "
            f"requires one contiguous real-token span per row."
        )


def host_row_spans(table: torch.Tensor) -> tuple[list[tuple[int, int]], list[int]]:
    """A host-side table's ``[lo, hi)`` span and completion count per row."""
    return (
        [(lo, hi) for lo, hi in table[:, RowSpan.LO : RowSpan.COMPLETION].tolist()],
        table[:, RowSpan.COMPLETION].tolist(),
    )


def dense_row_spans(
    attention_mask: torch.Tensor, completion_width: int = 0
) -> tuple[list[tuple[int, int]], list[int]]:
    """Real-token span ``[lo, hi)`` per row and each row's count in the mask's last ``completion_width`` columns."""
    # One D2H for the whole mask: a per-row read serializes CPU and GPU on every row, which defeats
    # CPU launch-ahead on a path that runs repeatedly per gradient microbatch.
    table = row_spans_on_device(attention_mask, completion_width).cpu()
    validate_row_spans(table)
    return host_row_spans(table)


def _completion_window(parts: Sequence[torch.Tensor], width: int) -> torch.Tensor:
    return torch.stack([F.pad(part, (0, 0) * (part.dim() - 1) + (0, width - part.size(0))) for part in parts])


def _vision_inputs_for_rows(
    vision_inputs: dict[str, torch.Tensor], rows: slice, batch_rows: int, columns: slice | None = None
) -> dict[str, torch.Tensor]:
    """``vision_inputs`` for ``rows`` of the batch: the per-token tensors cut like the ids, the rest whole. The rest are
    row-major (``pixel_values`` holds every image's patches back to back), so a batch of several rows takes them only
    whole."""
    columns = slice(None) if columns is None else columns
    cut = rows.indices(batch_rows) != (0, batch_rows, 1) or columns != slice(None)
    row_major = sorted(key for key in vision_inputs if key not in SEQUENCE_ALIGNED_VISION_KEYS)
    if cut and row_major and batch_rows > 1:
        raise RuntimeError(
            f"A {batch_rows}-row batch holding {row_major} reached a scoring forward over part of its rows, and "
            "row-major image tensors cannot be cut per row. Score such a batch whole, one forward for all its rows."
        )
    return {
        key: value[rows, columns] if key in SEQUENCE_ALIGNED_VISION_KEYS else value
        for key, value in vision_inputs.items()
    }


def uses_dense_rows(config, attn_implementation: str | None, batch_size: int) -> bool:
    """Whether the chunked path forwards each row alone. Mandatory under FA4 (exact RoPE positions and rank-uniform
    collective counts) and where attention reads row indices (:func:`attention_reads_row_positions`); at
    ``batch_size == 1`` a padded row otherwise costs its rank's widest prompt+completion in every layer."""
    return attn_implementation == "flash_attention_4" or batch_size == 1 or attention_reads_row_positions(config)


def rows_forward_densely(model, batch_size: int) -> bool:
    """:func:`uses_dense_rows` on the attention backend the model's config holds."""
    config = getattr(model, "config", None)
    return uses_dense_rows(config, effective_attn_implementation(config), batch_size)


def _completion_term_rows(
    term: CompletionTerm,
    head: HeadProjector,
    inputs: Sequence[torch.Tensor],
    rows: slice,
    widths: list[int] | None,
) -> torch.Tensor:
    """``[rows, C]``: ``term.score`` at the positions its mask keeps in ``rows``, zero elsewhere. Each of the head's
    ``inputs`` is ``[rows, C, H]``, or with ``widths`` each row's first ``widths[i]`` completion positions
    concatenated."""
    mask = term.mask[rows]
    width = mask.size(1)
    kept = mask.flatten().nonzero().squeeze(1)
    out = torch.zeros(mask.numel(), dtype=torch.float32, device=mask.device)
    if not kept.numel():
        return out.view(mask.shape)
    if widths is None:
        student = [x.flatten(0, 1).index_select(0, kept) for x in inputs]
    else:
        row, column = kept // width, kept % width
        lengths = torch.tensor(widths, device=kept.device)
        if bool((column >= lengths[row]).any()):
            raise RuntimeError(
                "The completion term's mask keeps a position past its row's scored completion tokens: the mask and "
                "the attention mask the rows were trimmed by disagree. Build the term's mask from the same "
                "completion_mask the loss forward reads."
            )
        index = (lengths.cumsum(0) - lengths)[row] + column
        student = [x.index_select(0, index) for x in inputs]
    values = term.score(head, student, kept + rows.start * width)
    return out.to(values.dtype).index_put((kept,), values).view(mask.shape)


class LogprobScoringMixin(HiddenStateForwardMixin):
    """Hosts provide ``temperature``, ``accelerator``, ``args``, ``model``, ``ref_model`` and
    ``_use_chunked_grpo_logprobs``."""

    # Set by a trainer whose train-mode rows reach the backbone as flattened micro-batches (a packed varlen call per
    # call of the scorer) instead of one call per row.
    _packs_microbatches = False
    _full_logits_bytes_per_logit = FULL_LOGITS_BYTES_PER_LOGIT
    # Armed by :meth:`_scoring_with_completion_term` around one loss forward.
    _armed_completion_term: CompletionTerm | None = None
    # Armed for one loss forward: the ``[rows, 3]`` host table of ``lo, hi, completion`` its masks were built with.
    _armed_row_spans: torch.Tensor | None = None
    # Rows whose armed span disagreed with the mask the forward read, summed on the device.
    _row_span_mismatches: torch.Tensor | None = None
    # Set by :meth:`_scoring_with_row_spans`: the host spans of the one mask the next scoring call reads.
    _given_row_spans: tuple[list[tuple[int, int]], list[int]] | None = None
    # Set by :meth:`_scoring_with_candidates`: the ``[rows, completion_width, K]`` candidate ids the next scoring call
    # also scores, so its log-probs come back ``[rows, completion_width, 1 + K]`` with the sampled token first.
    _armed_candidate_ids: torch.Tensor | None = None

    @contextmanager
    def _scoring_with_completion_term(self, term: CompletionTerm) -> Iterator[None]:
        """The block's scoring forwards also hand ``term`` the policy's completion rows. Arm it around the loss forward
        alone: TRL scores the old and reference policies through the same scorer."""
        self._armed_completion_term = term
        try:
            yield
        finally:
            self._armed_completion_term = None

    @property
    def _trains_rows_densely(self) -> bool:
        """Whether the train-mode scoring forwards, the loss pass and its no-grad recompute, take the dense per-row
        path."""
        return self._use_chunked_grpo_logprobs and rows_forward_densely(
            self.accelerator.unwrap_model(self.model), self.args.per_device_train_batch_size
        )

    def _scoring_batch_size(self) -> int:
        """Batch-size bound for scoring forwards in the trainer's current mode. Follows ``self.model.training`` so a
        frozen reference or eval-mode teacher takes the same path as the student."""
        return self.args.per_device_train_batch_size if self.model.training else self.args.per_device_eval_batch_size

    def _reject_unreproducible_chunked_head(self) -> None:
        """Refuse a family, or a PEFT layer on the output embedding, the chunked sweep cannot reproduce before the first
        rollout. Pure local computation, so every rank reaches the same verdict."""
        if self._use_chunked_grpo_logprobs:
            self._resolve_output_embedding(self.accelerator.unwrap_model(self.model))

    def _verify_full_logits_fit(self, width: LogitsWidth | None) -> None:
        """COLLECTIVE when it runs. Refuse a full-logits loss forward that cannot fit, on every rank when one cannot;
        warn on a large share. A ``width`` of ``None`` means nothing bounds it."""
        if self._use_chunked_grpo_logprobs or width is None or not torch.cuda.is_available():
            return
        head = self.accelerator.unwrap_model(self.model).get_output_embeddings()
        if head is None:
            raise ValueError(
                "GRPO scores completions through the model's output embedding, and this model reports none "
                "(get_output_embeddings() is None)."
            )
        verify_full_logits_fit(
            self.args,
            width,
            head.weight.shape[0],
            self.accelerator.device,
            bytes_per_logit=self._full_logits_bytes_per_logit,
            loss="GRPO loss",
            remedy="Set use_chunked_grpo_logprobs: true to compute the log-probs in vocab chunks instead",
        )

    def _warm_scoring_pass(self, input_ids: torch.Tensor, logits_to_keep: int, *, compute_entropy: bool) -> None:
        """COLLECTIVE. One train-mode forward and backward of ``input_ids`` through the trainer's own scorer, so the
        kernels it launches compile and load here, on every rank, and not between a MoE dispatch and its combine in
        the first step. The gradients it leaves are dropped, and the expert loads it counted are reset so no bias
        update sees its tokens."""
        model = self.model
        mask = torch.ones_like(input_ids)
        was_training = model.training
        model.train()
        try:
            logps, _, _ = self._get_per_token_logps_and_entropies(
                model, input_ids, mask, logits_to_keep, compute_entropy=compute_entropy
            )
            logps.sum().backward()
            self._finish_fsdp2_backward(model)
        finally:
            model.zero_grad(set_to_none=True)
            model.train(was_training)
            for router in iter_balancing_routers(model):
                router.expert_load_counter = None
        barrier()

    @contextmanager
    def _reference_policy(self) -> Iterator[nn.Module]:
        """The frozen ``ref_model`` when the trainer holds one, else the PEFT policy with its adapters disabled."""
        if self.ref_model is not None:
            yield self.ref_model
            return
        with self.accelerator.unwrap_model(self.model).disable_adapter():
            yield self.model

    @contextmanager
    def _scoring_with_row_spans(self, spans: tuple[list[tuple[int, int]], list[int]]) -> Iterator[None]:
        """The block's scoring forwards take ``spans`` (:func:`dense_row_spans` of the very mask they are handed) in
        place of reading it again, for a caller that already holds them."""
        self._given_row_spans = spans
        try:
            yield
        finally:
            self._given_row_spans = None

    @contextmanager
    def _scoring_with_candidates(self, candidate_ids: torch.Tensor) -> Iterator[None]:
        """The block's chunked scoring forward also scores ``candidate_ids`` (ids below 0 are unused slots)."""
        self._armed_candidate_ids = candidate_ids
        try:
            yield
        finally:
            self._armed_candidate_ids = None

    def _scored_targets(self, completion_ids: torch.Tensor, rows: slice) -> torch.Tensor:
        """``completion_ids`` ``[b, T]``, or ``[b, T, 1 + K]`` with the armed candidates of ``rows`` after them."""
        candidates = self._armed_candidate_ids
        if candidates is None:
            return completion_ids
        candidates = candidates[rows]
        if candidates.shape[:2] != completion_ids.shape:
            raise ValueError(
                f"The candidate ids are {tuple(candidates.shape)} for completions {tuple(completion_ids.shape)}: "
                "the rollout's candidates do not line up with its completion tokens."
            )
        return torch.cat([completion_ids.unsqueeze(-1), candidates.to(completion_ids.dtype)], dim=-1)

    def _chunked_completion_logps(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        *,
        vision_inputs: dict[str, torch.Tensor] | None = None,
    ):
        """Redirects through the wrapper so its pre-forward hooks fire (FSDP2 unshards root params, ``lm_head``
        included) before the sweep runs on the unwrapped module. The call goes as keyword arguments, so the hooks that
        read the batch (the refusal of a batch holding no image) see it. An armed completion term's values come back as
        an output of that forward, so FSDP2 gathers the head again before the backward recomputes them."""
        unwrapped = self.accelerator.unwrap_model(model)
        logps, entropies, term_values = self._chunked_forward_redirection(
            model,
            unwrapped,
            self._chunked_logps_impl,
            unwrapped_model=unwrapped,
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
            batch_size=batch_size,
            compute_entropy=compute_entropy,
            **(vision_inputs or {}),
        )
        if term_values is not None:
            self._armed_completion_term.per_token.append(term_values)
        return logps, entropies

    def _cp_chunked_logps(self, model, input_ids, attention_mask, labels):
        """Score CP-owned next-token targets without vocabulary-wide logits. ``labels`` describes the full right-padded
        row on every peer; log-probs at ignored positions have no training meaning."""
        unwrapped = self.accelerator.unwrap_model(model)
        wrapper = find_ulysses_model(unwrapped)
        if wrapper is None:
            raise TypeError("CP GRPO scoring requires a UlyssesModel")
        return self._chunked_forward_redirection(
            model, unwrapped, self._cp_chunked_logps_impl, wrapper, input_ids, attention_mask, labels
        )

    def _chunked_logps_impl(
        self, unwrapped_model, input_ids, attention_mask, logits_to_keep, batch_size, compute_entropy, **vision_inputs
    ):
        """``(logps, entropies, term_values)``, the last the armed completion term's ``[rows, C]`` values, else
        ``None``. ``vision_inputs`` are a composite's processor tensors for the whole batch."""
        batch_size = batch_size or input_ids.size(0)
        head = self._head_projector(unwrapped_model)
        if self._packs_microbatches and self.model.training:
            if vision_inputs:
                raise RuntimeError("Packed micro-batches carry no vision inputs; an image batch reached one.")
            logps, entropies = self._packed_logps(
                unwrapped_model, input_ids, attention_mask, logits_to_keep, compute_entropy, head
            )
            return logps, entropies, None
        dense = rows_forward_densely(unwrapped_model, batch_size)
        spans, completions = self._row_spans_for(attention_mask, logits_to_keep) if dense else ([], [])
        term = self._armed_completion_term
        all_logps, all_entropies, term_values = [], [], []
        for start in range(0, input_ids.size(0), batch_size):
            ids = input_ids[start : start + batch_size]
            mask = attention_mask[start : start + batch_size]
            rows = slice(start, start + batch_size)
            completion_ids = ids[:, -logits_to_keep:]
            targets = self._scored_targets(completion_ids, rows)
            chunk_vision = _vision_inputs_for_rows(vision_inputs, rows, input_ids.size(0))
            if not dense:
                hidden = self._backbone_hidden_state(
                    unwrapped_model, ids, mask, logits_to_keep, **chunk_vision
                )  # (b, ltk, H)
                inputs = head.head_inputs(hidden)
                logps, entropies = head.logprobs(inputs, targets, self.temperature, compute_entropy)
                all_logps.append(logps)
                all_entropies.append(entropies)
                if term is not None:
                    term_values.append(_completion_term_rows(term, head, inputs, rows, None))
                continue
            # Dense rows: one sweep over every row's real completion tokens, the window's zero tail masked
            # downstream, so the head pays the rows' lengths, not the padded width, and runs once.
            hidden, widths = self._dense_last_hidden_state(
                unwrapped_model, ids, mask, logits_to_keep, spans=(spans[rows], completions[rows]), **chunk_vision
            )
            row_targets = torch.cat([row_ids[:width] for row_ids, width in zip(targets, widths, strict=True)])
            inputs = head.head_inputs(hidden)
            logps, entropies = head.logprobs(inputs, row_targets, self.temperature, compute_entropy)
            all_logps.append(_completion_window(logps.split(widths), logits_to_keep))
            all_entropies.append(
                _completion_window(entropies.split(widths), logits_to_keep) if compute_entropy else None
            )
            if term is not None:
                term_values.append(_completion_term_rows(term, head, inputs, rows, widths))

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies, torch.cat(term_values) if term is not None else None

    def _packed_logps(self, unwrapped_model, input_ids, attention_mask, logits_to_keep, compute_entropy, head):
        """All rows handed in as one flattened varlen backbone call (their ``batch_size`` chunking ignored: the caller
        picked the micro-batch). Each row's positions restart at 0, so it scores as it does alone."""
        if self._armed_completion_term is not None:
            raise RuntimeError("Packed micro-batches score no completion term for a loss that needs one.")
        spans, n_comps = self._row_spans_for(attention_mask, logits_to_keep)
        widths = [max(n_comp, 1) for n_comp in n_comps]
        rows = build_packed_rows(input_ids, spans, widths, segment_markers_for(unwrapped_model.config))
        hidden = self._packed_hidden_state(unwrapped_model, rows)
        completion_ids = self._scored_targets(input_ids[:, -logits_to_keep:], slice(None))
        targets = torch.cat([row_ids[:width] for row_ids, width in zip(completion_ids, widths, strict=True)])
        logps, entropies = head.logprobs(head.head_inputs(hidden), targets, self.temperature, compute_entropy)
        return (
            _completion_window(logps.split(widths), logits_to_keep),
            _completion_window(entropies.split(widths), logits_to_keep) if compute_entropy else None,
        )

    def _packed_hidden_state(self, unwrapped_model, rows):
        """Hidden states at the rows' scored positions, from one backbone call under one EP capacity scope."""
        bump_forward_generation()
        backbone = hidden_state_backbone(unwrapped_model)
        hidden = backbone(
            input_ids=rows.input_ids,
            attention_mask=None,
            position_ids=rows.position_ids,
            use_cache=False,
            **rows.kwargs,
        ).last_hidden_state
        return hidden[0, rows.hidden_index]

    def _row_spans_for(self, attention_mask, logits_to_keep) -> tuple[list[tuple[int, int]], list[int]]:
        """:func:`dense_row_spans` of the whole batch, the spans a caller gave (:meth:`_scoring_with_row_spans`), or the
        armed table of a loss forward, whose agreement with the mask read here is tallied on the device and refused at
        the window's end (``RowSpanStashMixin``)."""
        given = self._given_row_spans
        if given is not None:
            if len(given[0]) != attention_mask.size(0):
                raise RuntimeError(
                    f"Row spans for {len(given[0])} rows were given to a scoring call over {attention_mask.size(0)} rows: "
                    f"they describe another mask."
                )
            return given
        armed = self._armed_row_spans
        if armed is None:
            return dense_row_spans(attention_mask, logits_to_keep)
        rows, width = attention_mask.shape
        if armed.device.type != "cpu":
            raise RuntimeError(
                f"The armed row spans sit on {armed.device}, not the host: a stage moved the batch to the device, "
                f"which would make the spans' read a sync. Keep ROW_SPANS_KEY on the CPU."
            )
        if armed.shape != (rows, RowSpan.MALFORMED) or (rows and int(armed[:, RowSpan.HI].max()) > width):
            raise RuntimeError(
                f"The armed row spans {tuple(armed.shape)} do not fit the {rows}-row, {width}-column batch the loss "
                f"forward scores: a stage reshaped the batch after its spans were built."
            )
        fresh = row_spans_on_device(attention_mask, logits_to_keep)[:, STASHED_COLUMNS]
        # Pinned: a non-blocking copy from pageable memory is staged by the host.
        expected = (armed.pin_memory() if fresh.is_cuda else armed).to(fresh.device, non_blocking=True)
        mismatched = (fresh != expected).any(dim=1).sum()
        self._row_span_mismatches = (
            mismatched if self._row_span_mismatches is None else self._row_span_mismatches + mismatched
        )
        return host_row_spans(armed)

    def _dense_last_hidden_state(
        self, unwrapped_model, input_ids, attention_mask, logits_to_keep, spans=None, **vision_inputs
    ):
        """Each row's width is at least 1 so it stays autograd-connected (a pruned row drops its FSDP/EP backward
        collectives). Trimming with ``attention_mask=None`` keeps FA4 on its dense kernel and restores positions
        ``[0, len)``, so a row scores as it does alone. ``spans`` are the rows' :meth:`_row_spans_for` when the caller
        holds them. ``vision_inputs`` reach a one-row batch alone, its per-token tensors trimmed like its ids."""
        spans, n_comps = spans if spans is not None else dense_row_spans(attention_mask, logits_to_keep)
        widths = [max(n_comp, 1) for n_comp in n_comps]
        batch_rows = input_ids.size(0)
        rows = [
            self._backbone_hidden_state(
                unwrapped_model,
                input_ids[i : i + 1, lo:hi],
                None,
                width,
                **_vision_inputs_for_rows(vision_inputs, slice(i, i + 1), batch_rows, slice(lo, hi)),
            )[0, -width:]
            for i, ((lo, hi), width) in enumerate(zip(spans, widths, strict=True))
        ]
        return torch.cat(rows), widths

    def _dense_completion_hidden_state(self, unwrapped_model, input_ids, attention_mask, logits_to_keep):
        """``[B, logits_to_keep, H]``: each row trimmed and forwarded alone, then right-padded into the completion
        window."""
        hidden, widths = self._dense_last_hidden_state(unwrapped_model, input_ids, attention_mask, logits_to_keep)
        return _completion_window(hidden.split(widths), logits_to_keep)

    def _cp_chunked_logps_impl(self, unwrapped_model, input_ids, attention_mask, labels):
        if labels.shape != input_ids.shape:
            raise ValueError("CP GRPO scoring needs labels aligned with the full input row")

        head = self._head_projector(unwrapped_model)
        hidden = unwrapped_model.forward_hidden_states(input_ids=input_ids, attention_mask=attention_mask)
        shifted_hidden, shifted_labels = cp_shift_against_full_labels(
            hidden, labels, unwrapped_model.cp_config.cp_rank, unwrapped_model.cp_config.cp_size
        )
        logps, _ = head.logprobs(head.head_inputs(shifted_hidden), shifted_labels, self.temperature)
        return logps, shifted_labels

    def _head_projector(self, unwrapped_model) -> HeadProjector:
        """COLLECTIVE where the head's tensors are DTensors (one gather each). Called inside the redirected forward."""
        return self._resolve_output_embedding(unwrapped_model).projector()

    def _resolve_output_embedding(self, unwrapped_model) -> OutputEmbedding:
        """Resolved once per model, as the resolution walks its module tree. Raises on a PEFT layer on the head that
        ``HeadProjector`` does not reproduce (a LoRA variant such as DoRA). Held weakly, so a reference model the run
        drops takes its head with it."""
        base = base_transformers_model(unwrapped_model)
        embeddings = getattr(self, "_output_embeddings", None)
        if embeddings is None:
            embeddings = self._output_embeddings = weakref.WeakKeyDictionary()
        if base not in embeddings:
            embeddings[base] = resolve_output_embedding(base, self._head_transform(base))
        return embeddings[base]


def _tp_gathered_output_head(model) -> torch.nn.Module | None:
    """The output embedding when a TP plan shards it and transformers' DTensor forward computes it. Read off the plan:
    the MoE path applies TP to attention alone, and FSDP2 makes the head's weight a DTensor in every mode."""
    head = embedding_module(model, "output")
    plan = getattr(model, "_tp_plan", None)
    if head is None or not plan or runs_local_forward(head):
        return None
    name = find_module_path(model, head)
    return head if name is not None and plan_shards_param(f"{name}.weight", plan) else None


class ChunkedGRPOLogprobsMixin(LogprobScoringMixin):
    """TRL's full-logits scorer serves the gate off and multimodal inputs. Mixed in ahead of ``GRPOTrainer`` and behind
    ``ProtectedTokenEntropyMixin``, whose override reaches it through ``super()``."""

    # Whether this trainer's scored batches can carry images. A trainer that builds its batches text-only sets False
    # and its composite scoring forwards skip the cross-rank image consensus (one all-reduce and host read each).
    _SCORED_BATCHES_CARRY_IMAGES: ClassVar[bool] = True

    # Derived from TRL's full-logits scorer's signature, so a release adding a modality input does not slip past this
    # gate into the text-only chunked path.
    _MODALITY_KEYS = frozenset(inspect.signature(GRPOTrainer._full_logits_logps).parameters) - {
        "self",
        "model",
        "input_ids",
        "attention_mask",
        "logits_to_keep",
        "batch_size",
        "compute_entropy",
        "compute_aux_loss",
    }

    @profiling_decorator
    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        compute_aux_loss=False,
        **kwargs,
    ):
        """``aux_loss`` is always ``None``: the trainer mixin hands TRL's GRPO a zero coefficient, the term being inert
        under a policy-gradient loss."""
        if compute_aux_loss:
            raise RuntimeError(
                "TRL asked the GRPO log-prob forward for the router aux loss, but the toolkit hands GRPO a zero "
                "router_aux_loss_coef and its scorers return none."
            )
        # TRL's loss forward passes batch_size=None; rows are independent, so bounding it is exact. The
        # bound follows the TRAINER's mode: a frozen reference model is always in eval, and a different bound there can
        # route the KL's two sides through different paths.
        if batch_size is None:
            batch_size = self._scoring_batch_size()
        chunked = self._use_chunked_grpo_logprobs
        is_multimodal = any(kwargs.get(k) is not None for k in self._MODALITY_KEYS)
        # Mixed full (image) / chunked (text) paths across ranks diverge FSDP2's collectives and deadlock
        # backward, so any multimodal batch routes all ranks to the full forward; text-only models skip this.
        if chunked and self._model_accepts_multimodal:
            if self._SCORED_BATCHES_CARRY_IMAGES:
                is_multimodal = rank_consensus(is_multimodal).any_ok
            elif is_multimodal:
                # A bug trap: this rank alone raises, so a peer waits until the collective timeout.
                raise RuntimeError(
                    f"{type(self).__name__} scores a batch with modality inputs, but its batches are built text-only "
                    f"and its scoring skips the cross-rank image check. Set _SCORED_BATCHES_CARRY_IMAGES where "
                    f"batches carry images."
                )
        if not chunked or is_multimodal:
            # TRL's own dispatch would send a use_liger_kernel run to its chunked head, which skips the
            # family's head transform and the EP capacity scope.
            with self._writable_logits(model), self._capturing_forward_logits(model, logits_to_keep):
                return self._full_logits_logps(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=batch_size,
                    compute_entropy=compute_entropy,
                    **kwargs,
                )
        logps, entropies = self._chunked_completion_logps(
            model, input_ids, attention_mask, logits_to_keep, batch_size, compute_entropy
        )
        return logps, entropies, None

    @property
    def _model_accepts_multimodal(self) -> bool:
        cached = getattr(self, "_model_accepts_multimodal_cache", None)
        if cached is None:
            config = getattr(self.accelerator.unwrap_model(self.model), "config", None)
            cached = config is not None and config_declares_multimodality(config)
            self._model_accepts_multimodal_cache = cached
        return cached

    @contextmanager
    def _capturing_forward_logits(self, model, logits_to_keep: int) -> Iterator[None]:
        """While a completion term is armed, hand it the completion logits of every forward of ``model`` in the
        block."""
        term = self._armed_completion_term
        if term is None:
            yield
            return
        with capturing_forward_outputs(model, lambda output: output.logits[:, :-1][:, -logits_to_keep:]) as logits:
            yield
        term.logits.extend(logits)

    @contextmanager
    def _writable_logits(self, model):
        """HF's ``colwise_gather_output`` plan ends in ``DTensor.to_local()``, whose output autograd forbids writing in
        place, and TRL's full-logits path divides the logits in place under TP; clone it."""
        head = _tp_gathered_output_head(self.accelerator.unwrap_model(model))
        if head is None:
            yield
            return
        handle = head.register_forward_hook(lambda _module, _inputs, output: output.clone())
        try:
            yield
        finally:
            handle.remove()


class ProtectedTokenEntropyMixin:
    """Union special and added token positions into ``top_entropy_quantile``'s mask, which alone never reinforces the
    lowest-entropy tokens (role markers, tool delimiters, BOS/EOS). Mixed in ahead of ``ChunkedGRPOLogprobsMixin``,
    whose chunked path never calls ``super()``. Inert at ``top_entropy_quantile == 1.0``."""

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        # Stash completion ids for get_high_entropy_mask, called on the same micro-batch by _compute_loss.
        self._entropy_completion_ids = input_ids[:, input_ids.size(1) - logits_to_keep :]
        return super()._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
        )

    def get_high_entropy_mask(self, entropies: torch.Tensor, mask: torch.Tensor, threshold: float) -> torch.Tensor:
        high_entropy = super().get_high_entropy_mask(entropies, mask, threshold)

        protected_ids = self._protected_token_ids()
        if protected_ids is None:
            return high_entropy
        completion_ids = getattr(self, "_entropy_completion_ids", None)
        if completion_ids is None or completion_ids.shape != high_entropy.shape:
            raise RuntimeError(
                f"top_entropy_quantile protection lost its completion ids: the entropy mask is "
                f"{tuple(high_entropy.shape)} but the ids stashed by the last log-prob forward are "
                f"{None if completion_ids is None else tuple(completion_ids.shape)}, so the two come from "
                f"different micro-batches and the structural tokens would silently leave the trained set."
            )

        if protected_ids.device != completion_ids.device:
            protected_ids = protected_ids.to(completion_ids.device)
            self._protected_ids_cache = protected_ids
        is_protected = torch.isin(completion_ids, protected_ids)
        return (high_entropy | is_protected) & mask.bool()

    def _protected_token_ids(self) -> torch.Tensor | None:
        cached = getattr(self, "_protected_ids_cache", None)
        if cached is not None:
            # An empty cache means resolved with nothing to protect, which keeps the warning below to once per run.
            return cached if cached.numel() else None

        tokenizer = resolve_tokenizer(self.processing_class)
        ids: set[int] = set(tokenizer.all_special_ids or ())
        # Added tokens carry template scaffolding `all_special_ids` misses (ChatML/harmony, tool delimiters).
        added = getattr(tokenizer, "get_added_vocab", None)
        if callable(added):
            ids.update(added().values())
        self._protected_ids_cache = torch.tensor(sorted(ids), dtype=torch.long)
        if not ids:
            if is_global_main_process():
                logger.warning("No special/added tokens found on the tokenizer; entropy mask left unprotected.")
            return None

        if is_global_main_process():
            logger.info(f"Entropy mask protects {len(ids)} special/added tokens (always policy-trained).")
        return self._protected_ids_cache
