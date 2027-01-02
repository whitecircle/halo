"""Cached teacher targets, Random Sampling KD (Anshumann et al., *Sparse Logit Sampling*, arXiv:2503.16870): the cache
a producer writes once and a teacher-less distillation run reads. Each supervised position keeps N draws from the
teacher's softened distribution as sorted unique ids and their uint8 counts; ``count / N`` is unbiased for the
teacher's probabilities, so a loss linear in them (forward KL, soft cross-entropy) keeps full KD's expected
gradient. Each split carries the frozen-reference identity of the rows it was drawn for (``reference_logps``)."""

import hashlib
import json
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial

import numpy as np
import pyarrow as pa
import torch
from datasets import Dataset, concatenate_datasets

from halo.callbacks.teacher_targets_checkpoint import find_saved_teacher_targets
from halo.checkpoint.atomic import staged_file
from halo.configs.distillation import MAX_TEACHER_TARGET_SAMPLES, TEACHER_TARGET_DISTILL_LOSSES
from halo.data.collators.teacher_targets import TEACHER_TARGET_CACHE_COLUMNS, TeacherTargetsCollator
from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.coordinated_map import coordinated_dataset_operation
from halo.data.vlm_row_digest import VLMRowDigests
from halo.model_loading.dtype import resolve_training_dtype
from halo.runtime.consensus import DeferredRankFailure, reject_across_ranks
from halo.trainers.distillation.divergences import resolve_vocab_width_of_rows
from halo.trainers.reference_logps import (
    LOGPROB_PRECISION_KEY,
    REFERENCE_SCAN_ROWS,
    identity_content_mismatch,
    identity_rows_mismatch,
    token_digest,
)

logger = logging.getLogger(__name__)

TEACHER_TARGETS_MANIFEST = "teacher_targets.json"
TEACHER_TARGETS_FORMAT = "teacher_targets"
TEACHER_TARGETS_VERSION = 2
# The token columns a text split's identity digests: the rows prepare_chat_text_split builds.
TEACHER_TARGET_TOKEN_COLUMNS = ("input_ids",)
_TARGET_IDS, _TARGET_COUNTS, _TARGET_POSITIONS = TEACHER_TARGET_CACHE_COLUMNS
# A record batch's list offsets are int32, so a batch holds fewer entries than 2**31.
_MAX_BATCH_ENTRIES = 2**30
_SHARD_SCHEMA = pa.schema(
    [
        (_TARGET_IDS, pa.list_(pa.list_(pa.int32()))),
        (_TARGET_COUNTS, pa.list_(pa.list_(pa.uint8()))),
        (_TARGET_POSITIONS, pa.list_(pa.int32())),
    ]
)
_RESCORE = "Score them again with scripts/before_training/score_teacher_targets.py under this run's YAML"


def token_ids_digest(tokenizer) -> str:
    """SHA-256 of every (token, id) pair, so two tokenizers share it exactly when they map every token to the same id
    (:func:`~halo.trainers.distillation.divergences.has_same_token_ids`)."""
    return hashlib.sha256(json.dumps(sorted(tokenizer.get_vocab().items())).encode()).hexdigest()


def token_row_digest(input_ids: Sequence[int]) -> bytes:
    """SHA-256 of a text row's int64 token ids."""
    return hashlib.sha256(np.asarray(input_ids, dtype=np.int64).tobytes()).digest()


class TokenRowDigests:
    """The identity of text rows, tokenized ahead of collation: the counterpart of
    :class:`~halo.data.vlm_row_digest.VLMRowDigests`."""

    CHANGED_SETTINGS = None
    BATCH_ROWS = REFERENCE_SCAN_ROWS

    def row_digests(self, rows: Dataset) -> Iterator[bytes]:
        return map(token_row_digest, rows["input_ids"])

    def split_digests(self, rows: Dataset) -> dict[str, str]:
        return {column: token_digest(rows, column) for column in TEACHER_TARGET_TOKEN_COLUMNS}


def resolve_row_digests(collator) -> TokenRowDigests | VLMRowDigests:
    """How the rows ``collator`` reads are identified: a :class:`VLMDataCollator` renders and tokenizes its rows itself,
    so theirs hold no token ids to digest."""
    if isinstance(collator, TeacherTargetsCollator):
        collator = collator.inner
    if isinstance(collator, VLMDataCollator):
        return VLMRowDigests(
            collator.processor,
            collator.tokenizer,
            collator.eos_token_ids,
            omit_message_keys=collator.omit_message_keys,
        )
    return TokenRowDigests()


def row_draw_seed(seed: int, row_digest: bytes) -> int:
    """A row's generator seed, from ``seed`` and the row's digest, so its draws do not depend on the rank that scores
    it or its place in the split."""
    return int.from_bytes(hashlib.sha256(seed.to_bytes(8, "little") + row_digest).digest()[:8], "little") >> 1


def draw_teacher_targets(
    teacher_probs: torch.Tensor, num_samples: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(ids, counts, lengths)`` of ``[P, V]`` softened teacher probabilities: ``num_samples`` draws with
    replacement per position, as each position's sorted unique ids (int32) and draw counts (uint8), flattened in
    position order, and the unique count of each position (int64)."""
    if not 1 <= num_samples <= MAX_TEACHER_TARGET_SAMPLES:
        raise ValueError(
            f"num_samples must be in [1, {MAX_TEACHER_TARGET_SAMPLES}] for uint8 counts, got {num_samples}"
        )
    if teacher_probs.size(0) == 0:
        empty = teacher_probs.new_empty(0, dtype=torch.int32)
        return empty, empty.to(torch.uint8), empty.to(torch.int64)
    draws = torch.multinomial(teacher_probs, num_samples, replacement=True, generator=generator).sort(dim=-1).values
    first = torch.ones_like(draws, dtype=torch.bool)
    first[:, 1:] = draws[:, 1:] != draws[:, :-1]
    ids = draws[first]
    counts = torch.bincount(first.flatten().cumsum(0) - 1, minlength=ids.numel())
    return ids.to(torch.int32), counts.to(torch.uint8), first.sum(-1)


class TeacherTargetShardWriter:
    """One rank's Arrow stream file of a split's rows, in row order. A context manager over :func:`staged_file`: the
    file is published on a clean exit only, so a shard file present is a complete one and a failed write leaves none."""

    def __init__(self, path: str):
        self.path = path
        self._rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._entries = 0

    def __enter__(self) -> "TeacherTargetShardWriter":
        with ExitStack() as stack:
            staged = stack.enter_context(staged_file(os.path.dirname(self.path), os.path.basename(self.path)))
            sink = stack.enter_context(pa.OSFile(str(staged), "wb"))
            self._writer = stack.enter_context(pa.ipc.new_stream(sink, _SHARD_SCHEMA))
            self._stack = stack.pop_all()
        return self

    def add_row(self, ids: torch.Tensor, counts: torch.Tensor, lengths: torch.Tensor, positions: torch.Tensor) -> None:
        """One row's :func:`draw_teacher_targets` output and the supervised positions, indices into the row's shifted
        labels, it was drawn at."""
        if lengths.numel() != positions.numel():
            raise ValueError(
                f"A row holds targets for {lengths.numel()} positions and {positions.numel()} supervised positions: "
                f"each supervised position needs its own targets, or every later row's positions would shift."
            )
        self._rows.append(
            (ids.cpu().numpy(), counts.cpu().numpy(), lengths.cpu().numpy(), positions.cpu().numpy().astype(np.int32))
        )
        self._entries += ids.numel()
        if len(self._rows) >= REFERENCE_SCAN_ROWS or self._entries >= _MAX_BATCH_ENTRIES:
            self._flush()

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is not None:
            return self._stack.__exit__(exc_type, exc, traceback)
        with self._stack:
            self._flush()
        return False

    def _flush(self) -> None:
        if not self._rows:
            return
        ids, counts, lengths, positions = (np.concatenate(part) for part in zip(*self._rows, strict=True))
        inner = pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
        outer = pa.array(np.concatenate([[0], np.cumsum([row[2].size for row in self._rows])]).astype(np.int32))
        columns = [
            pa.ListArray.from_arrays(outer, pa.ListArray.from_arrays(inner, pa.array(values, type=value_type)))
            for values, value_type in ((ids, pa.int32()), (counts, pa.uint8()))
        ]
        columns.append(pa.ListArray.from_arrays(outer, pa.array(positions, type=pa.int32())))
        self._writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=_SHARD_SCHEMA))
        self._rows.clear()
        self._entries = 0


def teacher_target_settings(args) -> dict:
    """The settings a split's identity holds, each read off the training config so producer and trainer agree:
    the temperature the draws were softened at, the row cap and the teacher's compute dtype."""
    return {
        "distill_temperature": float(args.distill_temperature),
        "max_length": args.max_length,
        LOGPROB_PRECISION_KEY: str(resolve_training_dtype(args)),
    }


def teacher_target_label_settings(args, eos_token_ids) -> dict:
    """The settings the collator builds labels from, which neither the token digest nor :func:`teacher_target_settings`
    sees: what it supervises, the assistant marker and the eos set that ends a turn."""
    return {
        "train_on_completions_only": bool(args.train_on_completions_only),
        "assistant_message_template": args.assistant_message_template,
        "eos_token_ids": sorted(eos_token_ids),
    }


def write_teacher_targets_manifest(directory: str, manifest: Mapping) -> None:
    """Written last and published through :func:`staged_file`, so a directory holding it holds every shard it names."""
    with staged_file(directory, TEACHER_TARGETS_MANIFEST) as staged, open(staged, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)


@dataclass(frozen=True)
class TeacherTargets:
    """A cache directory's manifest; its splits' rows stay on disk until :meth:`split_rows` memory-maps them."""

    directory: str
    manifest: Mapping

    @property
    def num_samples(self) -> int:
        return self.manifest["num_samples"]

    @property
    def temperature(self) -> float:
        return self.manifest["temperature"]

    @property
    def pin(self) -> dict:
        """What a checkpoint records of the cache it trained on: a digest of the whole manifest, which names the
        generation's shards, N and the teacher, plus those for the message of a resume that finds another."""
        return {
            "directory": self.directory,
            "manifest_sha256": hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest(),
            "num_samples": self.num_samples,
            "teacher": self.manifest["teacher"]["model"],
        }

    def split_rows(self, name: str) -> Dataset:
        """The ``name`` split's target rows, memory-mapped, in row order."""
        shards = [
            Dataset.from_file(os.path.join(self.directory, shard)) for shard in self.manifest["splits"][name]["shards"]
        ]
        rows = (
            concatenate_datasets(shards)
            if shards
            else Dataset.from_dict({c: [] for c in TEACHER_TARGET_CACHE_COLUMNS})
        )
        if rows.column_names != list(TEACHER_TARGET_CACHE_COLUMNS):
            raise ValueError(
                f"{self.directory}'s '{name}' shards hold {rows.column_names}, not {list(TEACHER_TARGET_CACHE_COLUMNS)}"
            )
        return rows


def load_teacher_targets(directory: str) -> TeacherTargets:
    """Read ``directory``'s manifest; raises where it is missing or of another format."""
    path = os.path.join(directory, TEACHER_TARGETS_MANIFEST)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"teacher_targets={directory!r} holds no {TEACHER_TARGETS_MANIFEST}: the producer writes it last, so the "
            f"directory is not a cache or its scoring did not finish. {_RESCORE}."
        )
    with open(path) as handle:
        manifest = json.load(handle)
    found = (manifest.get("format"), manifest.get("version"))
    if found != (TEACHER_TARGETS_FORMAT, TEACHER_TARGETS_VERSION):
        raise ValueError(
            f"{path} is format {found}, and this Halo reads {(TEACHER_TARGETS_FORMAT, TEACHER_TARGETS_VERSION)}. "
            f"{_RESCORE}."
        )
    return TeacherTargets(directory, manifest)


def reject_unservable_by_teacher_targets(args) -> None:
    """Refuse a distillation config a cache of sampled targets cannot serve, before any model loads: a loss not linear
    in the teacher's probabilities, a gate or top-k that reads the teacher's full row, and the chunked path."""
    if args.distill_loss not in TEACHER_TARGET_DISTILL_LOSSES:
        raise ValueError(
            f"distill_loss={args.distill_loss!r} cannot train from teacher_targets: only losses linear in the "
            f"teacher's probabilities ({sorted(TEACHER_TARGET_DISTILL_LOSSES)}) keep full KD's expected gradient "
            f"under sampled targets, while the others weigh tokens by the live student or read the teacher's whole "
            f"row. Set one of those, or distill from a live teacher_model."
        )
    refused = [
        name
        for name, unset in (
            ("distill_topk", args.distill_topk is None),
            ("apply_hard_labels", not args.apply_hard_labels),
            ("use_chunked_distillation_loss", not args.use_chunked_distillation_loss),
        )
        if not unset
    ]
    if refused:
        raise ValueError(
            f"{refused} cannot train from teacher_targets: distill_topk and apply_hard_labels read the teacher's full "
            f"distribution, which the cache keeps only N draws of, and the chunked loss does not carry the sparse "
            f"targets. Unset them, or distill from a live teacher_model."
        )


def verify_teacher_targets_temperature(targets: TeacherTargets, temperature: float) -> None:
    """Raise unless ``temperature`` is the one the draws were softened at: counts cannot be re-tempered."""
    if float(temperature) != targets.temperature:
        raise ValueError(
            f"distill_temperature={temperature} differs from the {targets.temperature} {targets.directory}'s draws "
            f"were taken at, and sampled counts cannot be re-tempered. Set distill_temperature: "
            f"{targets.temperature}, or score the targets again at this temperature."
        )


def verify_teacher_target_label_settings(targets: TeacherTargets, settings: Mapping) -> None:
    """Raise where a setting in ``settings`` (:func:`teacher_target_label_settings`, or a part of it) differs from the
    producer's: the run's labels would supervise other positions than the targets were drawn at."""
    recorded = targets.manifest["label_settings"]
    differ = {key: (recorded.get(key), value) for key, value in settings.items() if recorded.get(key) != value}
    if differ:
        found = ", ".join(f"{key}: {old!r} at the producer, {new!r} here" for key, (old, new) in differ.items())
        raise ValueError(
            f"teacher_targets={targets.directory!r} was drawn at the positions another label setup supervises "
            f"({found}), so its targets would sit on other positions than this run trains. Set them as the "
            f"producer had them. {_RESCORE}."
        )


def _resumed_teacher_source_refusal(resume_checkpoint: str, targets: TeacherTargets | None) -> str | None:
    saved = find_saved_teacher_targets(resume_checkpoint)
    if targets is None:
        if saved is None:
            return None
        return (
            f"Checkpoint {resume_checkpoint} trained on the teacher targets {saved}, and this run distills from a live "
            f"teacher_model. Its checkpoints would keep naming that cache, so a cached resume from one of them would "
            f"pass its check. Resume it with teacher_targets set to that cache, or start a new run."
        )
    if saved is None:
        return (
            f"Checkpoint {resume_checkpoint} records no teacher targets, so it was trained from a live teacher or "
            f"before the pin existed, and the cache it would continue on is unknown. Resume it with the "
            f"teacher_model it trained with, or start a new run from teacher_targets."
        )
    if saved["manifest_sha256"] != targets.pin["manifest_sha256"]:
        return (
            f"Checkpoint {resume_checkpoint} trained on the teacher targets {saved}, and teacher_targets now holds "
            f"{targets.pin}: the cache was scored again since, and resuming would move the run onto other draws. "
            f"Point teacher_targets at the cache the checkpoint trained on, or start a new run."
        )
    return None


def verify_resumed_teacher_targets(resume_checkpoint: str | None, targets: TeacherTargets | None) -> None:
    """COLLECTIVE: raise on every rank where ``resume_checkpoint`` trained from another teacher source than this run:
    another cache than ``targets``, a live teacher where ``targets`` is set, or a cache where it is None (a live
    teacher). A cache scored again into its directory keeps the rows and moves the run onto other draws."""
    if resume_checkpoint is None:
        return
    what = "Checking the resumed run's teacher targets"
    read = DeferredRankFailure(what, exc_type=ValueError)
    refusal = read.run(lambda: _resumed_teacher_source_refusal(resume_checkpoint, targets))
    reject_across_ranks(read.reason or refusal, what, exc_type=ValueError)


def resolve_teacher_targets_vocab_width(targets: TeacherTargets, config, tokenizer) -> int | None:
    """Return the compared width, or None for all logits. Reject token or width mismatches and out-of-range IDs."""
    teacher = targets.manifest["teacher"]
    if token_ids_digest(tokenizer) != teacher["token_ids_sha256"]:
        raise ValueError(
            f"The student's tokenizer maps tokens to other ids than the teacher {targets.directory} was drawn from "
            f"({teacher['model']}), so its targets would name other tokens. Use a student of the teacher's tokenizer, "
            f"with no tokens added to one side only."
        )
    student_rows = config.get_text_config().vocab_size
    width = resolve_vocab_width_of_rows(student_rows, teacher["vocab_size"], tokenizer)
    compared = student_rows if width is None else width
    saved_width = targets.manifest["vocab_width"]
    sampled = teacher["vocab_size"] if saved_width is None else saved_width
    if sampled != compared:
        raise ValueError(
            f"{targets.directory} was sampled over {sampled} logits, but this student compares {compared}. "
            f"Score the targets again for this student."
        )
    if targets.manifest["max_target_id"] >= compared:
        raise ValueError(
            f"{targets.directory} holds a drawn token id {targets.manifest['max_target_id']}, outside the student's "
            f"{compared} compared logit rows. Score the targets again for this student."
        )
    return width


def _flattened_cache_file_name(dataset: Dataset, token_digests: Mapping[str, str], batch_rows: int) -> str:
    """Names the flattened copy by the rows' content, a column that ``token_digests`` holds through its digest: a plain
    filter keeps its source's cache stamp, two selections of one file share its path, and ``_fingerprint`` differs
    across ranks."""
    column_digests = {name: value for name, value in token_digests.items() if name in dataset.column_names}
    digest = hashlib.sha256(json.dumps(column_digests, sort_keys=True).encode())
    digest.update(dataset.features.arrow_schema.serialize())
    for column in [name for name in dataset.column_names if name not in column_digests]:
        for table in dataset.select_columns([column]).with_format("arrow").iter(batch_size=batch_rows):
            for batch in table.combine_chunks().to_batches():
                digest.update(batch.serialize())
    return f"flattened-{digest.hexdigest()}.arrow"


def attach_teacher_targets(
    dataset: Dataset,
    split: str,
    targets: TeacherTargets,
    settings: Mapping,
    row_digests: TokenRowDigests | VLMRowDigests,
) -> Dataset:
    """COLLECTIVE: ``dataset`` with ``split``'s target columns beside its own, once its identity (row count,
    ``row_digests``, ``settings``) matches the one the producer recorded; raises on every rank otherwise."""
    guard = DeferredRankFailure(f"Identifying the '{split}' rows for teacher_targets", exc_type=ValueError)
    identity = guard.run(
        lambda: {
            "num_rows": len(dataset),
            "token_digests": row_digests.split_digests(dataset),
            "settings": dict(settings),
        }
    )
    guard.store_reject(f"teacher_target_identity_{split}")
    entry = targets.manifest["splits"].get(split)
    mismatch = (
        f"it holds no '{split}' split (it holds {sorted(targets.manifest['splits'])})"
        if entry is None
        else identity_rows_mismatch(entry, identity)
        or identity_content_mismatch(entry, identity, row_digests.CHANGED_SETTINGS)
    )
    reject_across_ranks(
        None
        if mismatch is None
        else (
            f"teacher_targets={targets.directory!r} does not belong to this run's '{split}' rows: {mismatch}. Each "
            f"target is its own row's, so attaching them to other rows would train on another row's teacher. "
            f"{_RESCORE}."
        ),
        f"Attaching the '{split}' teacher targets",
        exc_type=ValueError,
    )
    guard = DeferredRankFailure(f"Reading the '{split}' teacher targets", exc_type=ValueError)

    def read() -> Dataset:
        rows = targets.split_rows(split)
        if len(rows) != len(dataset):
            raise ValueError(
                f"{targets.directory}'s '{split}' shards hold {len(rows)} rows and its manifest {len(dataset)}"
            )
        return rows

    rows = guard.run(read)
    guard.reject()
    # Concatenating an indexed input flattens every input on every rank, the targets too, so the rows are flattened
    # alone first, into one file the load rank writes.
    if dataset._indices is not None:
        operation_name = f"Flattening the '{split}' rows for teacher_targets"
        guard = DeferredRankFailure(operation_name)
        batch_rows = row_digests.BATCH_ROWS
        cache_file_name = guard.run(lambda: _flattened_cache_file_name(dataset, identity["token_digests"], batch_rows))
        guard.store_reject(f"teacher_target_flattening_{split}")
        # flatten_indices runs this map but takes no load_from_cache_file.
        dataset = coordinated_dataset_operation(
            partial(dataset.map, batched=True, batch_size=batch_rows, desc=operation_name),
            dataset,
            operation_name,
            num_proc=None,
            cache_file_name=cache_file_name,
        )
    return concatenate_datasets([dataset, rows], axis=1)
