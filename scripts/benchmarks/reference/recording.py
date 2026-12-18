"""The reference-benchmark measurement: a stock Halo training script run unchanged, with one callback and a recording
``training_step`` wrapper added from outside. Rank 0 writes the JSON named by ``REF_OUT``.

Usage, from the tree being measured:
``torchrun ... scripts/benchmarks/reference/recording.py <script> <config.yaml> [args]``.
"""

import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.utils.hooks import RemovableHandle
from transformers import TrainerCallback

# The measured tree is the working directory, so a base tree measured with the head's copy of this file imports the
# base's Halo.
sys.path.insert(0, str(Path.cwd()))

import halo.entrypoints.script as script_runner  # noqa: E402
from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN  # noqa: E402
from halo.data.completion_spans import completion_labels  # noqa: E402
from halo.runtime.ranks import get_global_rank, get_global_world_size, is_global_main_process  # noqa: E402
from halo.trainers.distributed_trainer import DistributedTrainerMixin  # noqa: E402

# Throughput counts the steps from this one (1-based) to the last, so warm-up and the first compiles stay out.
MEASURED_FROM_STEP = 6
DIGEST_HEX_CHARS = 16
# Token-id key suffixes of every method's collated batch, each with the suffix of its attention mask.
TOKEN_MASK_SUFFIXES = {"input_ids": "attention_mask", "prompt_ids": "prompt_mask", "completion_ids": "completion_mask"}
LABELS_SUFFIX = "labels"
# TRL's DPO and KTO batches mark the trained tokens of ``input_ids`` with this mask, beside the attention mask; a KTO
# batch under a KL loss marks those of ``KL_input_ids`` with ``KL_completion_mask``.
TRAINED_MASK_KEY = "completion_mask"
# The per-row target of KTO and embedding batches: in KTO the row's desirability, which its canonical rows hold too.
ROW_TARGET_KEY = "label"
# Integer keys a loss reads beside the token ids: the trained-token masks, the per-row target and offline GRPO's group
# size, which weighs each row's term.
TRAINED_INTEGER_KEYS = frozenset({TRAINED_MASK_KEY, f"KL_{TRAINED_MASK_KEY}", ROW_TARGET_KEY, "group_size"})
# Columns a trainer's own run-start sweep fills and its class declares in no ``REFERENCE_COLUMNS``: offline GRPO's
# reference log-probs, which no dataset supplies.
SWEPT_REFERENCE_COLUMNS = frozenset({REF_PER_TOKEN_LOGPS_COLUMN})
LISTED_LABEL_MISMATCHES = 10

# ``(key, ids, mask)`` per token-id tensor of a batch, in key order; ``mask`` None where the batch holds none.
TokenTensors = list[tuple[str, torch.Tensor, torch.Tensor | None]]


def find_mask_key(key: str) -> str | None:
    """The attention-mask key of token-id key ``key``, or None when ``key`` holds no token ids."""
    for ids_suffix, mask_suffix in TOKEN_MASK_SUFFIXES.items():
        if key.endswith(ids_suffix):
            return key[: -len(ids_suffix)] + mask_suffix
    return None


def named_token_tensors(batch: Mapping) -> TokenTensors:
    """``(key, ids, mask)`` for every integer token-id tensor of ``batch`` in key order, ``mask`` None when the batch
    holds no mask of the same shape. Raises when there is none, since nothing could be counted or matched."""
    found = []
    for key in sorted(batch):
        ids, mask_key = batch[key], find_mask_key(key)
        if mask_key is None or not isinstance(ids, torch.Tensor) or ids.is_floating_point():
            continue
        mask = batch.get(mask_key)
        found.append((key, ids, mask if isinstance(mask, torch.Tensor) and mask.shape == ids.shape else None))
    if not found:
        raise ValueError(
            f"the micro-batch holds no token ids (keys {sorted(batch)}); recording.py reads keys ending in "
            f"{sorted(TOKEN_MASK_SUFFIXES)}, so a collator with other key names needs TOKEN_MASK_SUFFIXES extended"
        )
    return found


def count_batch(batch: Mapping) -> tuple[int, int]:
    """``(tokens, samples)`` of one micro-batch: the attended ids over every token key (all ids where a key has no
    mask), and its rows, the largest leading size among its token tensors."""
    token_tensors = named_token_tensors(batch)
    tokens = sum(ids.numel() if mask is None else int((mask != 0).sum()) for _, ids, mask in token_tensors)
    samples = max(ids.shape[0] if ids.dim() > 1 else 1 for _, ids, _ in token_tensors)
    return tokens, samples


def digest(named: Iterable[tuple[str, torch.Tensor]]) -> str:
    """The first :data:`DIGEST_HEX_CHARS` hex characters of a sha256 over each tensor's key, shape and values, in the
    given order. Integer and bool tensors hash as int64 values, so an index dtype change is not a data change;
    floating ones hash their raw bytes and dtype."""
    sha = hashlib.sha256()
    for key, tensor in named:
        values = tensor.detach().to("cpu").contiguous()
        if values.is_floating_point():
            sha.update(f"{key}|{values.dtype}|{tuple(values.shape)}".encode())
        else:
            values = values.to(torch.int64)
            sha.update(f"{key}|{tuple(values.shape)}".encode())
        sha.update(values.reshape(-1).view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()[:DIGEST_HEX_CHARS]


def _is_trained_content(key: str, value: torch.Tensor) -> bool:
    return (
        find_mask_key(key) is not None
        or key.endswith(LABELS_SUFFIX)
        or key in TRAINED_INTEGER_KEYS
        or value.is_floating_point()
    )


def _content_mask(key: str, value: torch.Tensor, named: TokenTensors) -> torch.Tensor | None:
    """The attention mask integer content ``key`` is read at: a token key's own, a labels key's that of the ids it
    labels, a trained mask's that of the ``input_ids`` sharing its prefix, any other key's that of the first token key
    of its shape; None when its shape differs from that mask's."""
    own = {ids_key: mask for ids_key, _, mask in named}
    if key in own:
        mask = own[key]
    elif key.endswith(LABELS_SUFFIX):
        mask = own.get(key.removesuffix(LABELS_SUFFIX) + "input_ids")
    elif key.endswith(TRAINED_MASK_KEY) and (ids_key := key.removesuffix(TRAINED_MASK_KEY) + "input_ids") in own:
        mask = own[ids_key]
    else:
        mask = next((mask for _, ids, mask in named if ids.shape == value.shape and mask is not None), None)
    return mask if mask is not None and mask.shape == value.shape else None


def named_content_tensors(batch: Mapping, model_outputs: Collection[str] = ()) -> list[tuple[str, torch.Tensor]]:
    """What ``batch`` trains, in key order: each token-id, labels and other trained integer tensor at its attended
    positions with its attended count per row, and each floating tensor (advantages, margins, row weights, images).
    A key ``model_outputs`` names counts by its name alone, so a run whose batches carry reference values another
    run computes inside the step differs. Padding is left out, so a change in how rows are padded is not a data
    change."""
    named = named_token_tensors(batch)
    content = []
    for key in sorted(batch):
        value = batch[key]
        if isinstance(value, torch.Tensor) and key in model_outputs:
            content.append((f"{key}#present", torch.zeros(0, dtype=torch.int64)))
            continue
        if not isinstance(value, torch.Tensor) or not _is_trained_content(key, value):
            continue
        mask = None if value.is_floating_point() else _content_mask(key, value, named)
        if mask is None:
            content.append((key, value))
            continue
        attended = mask != 0
        content += [(key, value[attended]), (f"{key}#rows", attended.reshape(attended.shape[0], -1).sum(dim=1))]
    return content


def batch_digest(batch: Mapping, model_outputs: Collection[str] = ()) -> str:
    """The digest of what ``batch`` trains (:func:`named_content_tensors`). ``model_outputs`` names the values this
    run's own reference model computed, whose low bits a faster kernel moves and which the loss checks cover."""
    return digest(named_content_tensors(batch, model_outputs))


def layout_digest(batch: Mapping, model_outputs: Collection[str] = ()) -> str:
    """The digest of the tensors of ``batch`` that :func:`batch_digest` leaves out: masks, position and
    document-boundary ids and whatever else a collator derives for a kernel. A kernel change may move it."""
    return digest(
        (key, value)
        for key, value in sorted(batch.items(), key=lambda item: item[0])
        if isinstance(value, torch.Tensor) and key not in model_outputs and not _is_trained_content(key, value)
    )


def _attended(ids: torch.Tensor, mask: torch.Tensor | None, row: int) -> torch.Tensor:
    return ids[row] if mask is None else ids[row][mask[row] != 0]


def row_digests(batch: Mapping, keys: Sequence[str]) -> list[str]:
    """One digest per batch row over the token keys ``keys``, padding dropped, as :func:`canonical_row_digest` hashes
    a canonical row."""
    tensors = {key: (ids, mask) for key, ids, mask in named_token_tensors(batch)}
    if missing := sorted(set(keys) - tensors.keys()):
        raise ValueError(
            f"the canonical rows hold {missing}, which the micro-batch lacks; rebuild them with compare.py data"
        )
    if any(tensors[key][0].dim() != 2 for key in keys):
        raise ValueError(f"matching canonical rows needs [rows, length] token tensors, got {list(keys)} otherwise")
    rows = tensors[keys[0]][0].shape[0]
    return [digest((key, _attended(*tensors[key], row)) for key in keys) for row in range(rows)]


def label_digests(batch: Mapping, rows: int) -> list[str | None]:
    """Per row of ``input_ids``, the digest of its ``labels`` at the attended positions, read off its
    ``completion_mask`` where the batch carries no labels, and of its :data:`ROW_TARGET_KEY` where the batch holds
    one, or of its one class index where ``labels`` holds one per row; ``rows`` Nones for a batch with none of them
    beside its ids."""
    ids, labels, mask = batch.get("input_ids"), batch.get("labels"), batch.get("attention_mask")
    shaped = isinstance(ids, torch.Tensor) and ids.dim() == 2 and ids.shape[0] == rows
    if shaped and isinstance(labels, torch.Tensor) and labels.dim() == 1 and labels.shape[0] == rows:
        return [digest([("labels", labels[row].to(torch.int64))]) for row in range(rows)]
    trained = batch.get(TRAINED_MASK_KEY)
    if shaped and labels is None and isinstance(trained, torch.Tensor) and trained.shape == ids.shape:
        labels = completion_labels(ids, trained)
    if not (shaped and isinstance(labels, torch.Tensor) and labels.shape == ids.shape):
        return [None] * rows
    mask = mask if isinstance(mask, torch.Tensor) and mask.shape == ids.shape else None
    target = batch.get(ROW_TARGET_KEY)
    return [
        digest(
            [("labels", _attended(labels, mask, row)), *([] if target is None else [(ROW_TARGET_KEY, target[row])])]
        )
        for row in range(ids.shape[0])
    ]


def read_canonical_keys(path: Path) -> tuple[str, ...]:
    """The token-id keys of the first row of canonical file ``path``; raises when it is empty or holds none."""
    with path.open() as handle:
        first = handle.readline()
    if not first.strip():
        raise ValueError(
            f"{path} is empty: rebuild it with `python scripts/benchmarks/reference/compare.py data <row>`"
        )
    keys = tuple(sorted(key for key in json.loads(first) if find_mask_key(key) is not None))
    if not keys:
        raise ValueError(f"{path} rows hold no key ending in {sorted(TOKEN_MASK_SUFFIXES)}, so no batch can match one")
    return keys


def canonical_row_digest(row: Mapping, keys: Sequence[str]) -> str:
    return digest((key, torch.tensor(row[key], dtype=torch.int64)) for key in keys)


def load_canonical_index(path: Path, keys: Sequence[str]) -> dict[str, tuple[int, str | None]]:
    """Canonical rows by the digest of their token ids: ``(row number, digest of its labels and its
    :data:`ROW_TARGET_KEY`, or None when it holds neither)``. Streams the file and keeps no token lists."""
    index = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            targets = [
                (key, torch.tensor(row[key], dtype=torch.int64)) for key in ("labels", ROW_TARGET_KEY) if key in row
            ]
            index[canonical_row_digest(row, keys)] = (row["row"], digest(targets) if targets else None)
    return index


def resolve_canonical_checks(records: Sequence[Mapping], index: Mapping[str, tuple[int, str | None]]) -> dict:
    """``order_verification`` and ``data_verification`` from every rank's row and label digests: the canonical row of
    every trained row (-1 for a miss), and whether each found row's labels equal its canonical labels. A canonical
    row with no labels (SMPO's: prompt and completion ids apart, labels built in the step) is checked by its ids
    alone."""
    rows_by_rank, mismatches, missing, checked = {}, [], 0, 0
    for record in records:
        rows = []
        for micro_batch, (row_keys, labels) in enumerate(
            zip(record["row_digests"], record["label_digests"], strict=True)
        ):
            for position, (row_key, label_key) in enumerate(zip(row_keys, labels, strict=True)):
                row, expected = index.get(row_key, (-1, None))
                rows.append(row)
                missing += row == -1
                if row == -1:
                    continue
                checked += 1
                if expected is not None and label_key != expected:
                    mismatches.append(
                        {"rank": record["rank"], "micro_batch": micro_batch, "position": position, "row": row}
                    )
        rows_by_rank[str(record["rank"])] = rows
    exact = checked > 0 and not missing and not mismatches
    return {
        "order_verification": {
            "canonical_rows_by_rank": rows_by_rank,
            "expected": "every micro-batch row is a canonical row (-1 marks a miss), in the base's order",
        },
        "data_verification": {
            "rows_checked": checked,
            "rows_missing": missing,
            "label_mismatches": len(mismatches),
            "first_label_mismatches": mismatches[:LISTED_LABEL_MISMATCHES],
            "result": "exact match" if exact else "MISMATCH",
        },
    }


def distinct_batch_records(records: Sequence[Mapping]) -> list[Mapping]:
    """One record per data-parallel rank: its TP, CP, expert-TP and pipeline partners trained the same micro-batches,
    which count once. Raises when partners' batch digests differ, the data-parallel ranks miss one or they hold
    different numbers of ranks."""
    if missing := [record["rank"] for record in records if record["data_parallel_rank"] is None]:
        raise ValueError(f"ranks {missing} ran no training_step, so the run trained nothing to measure")
    sizes = {record["data_parallel_size"] for record in records}
    groups = defaultdict(list)
    for record in records:
        groups[record["data_parallel_rank"]].append(record)
    if len(sizes) != 1 or sorted(groups) != list(range(sizes.pop())):
        raise ValueError(f"data-parallel ranks {sorted(groups)} do not cover data_parallel_size {sorted(sizes)}")
    if len(counts := {len(partners) for partners in groups.values()}) != 1:
        raise ValueError(
            f"the data-parallel ranks hold {sorted(counts)} ranks each: every one holds world size / data-parallel "
            "size, so the measured tree reports its parallelism wrong"
        )
    for dp_rank, partners in groups.items():
        if any(partner["batch_digests"] != partners[0]["batch_digests"] for partner in partners):
            ranks = [partner["rank"] for partner in partners]
            raise ValueError(f"ranks {ranks} share data-parallel rank {dp_rank} but trained different micro-batches")
    return [groups[dp_rank][0] for dp_rank in sorted(groups)]


def sum_per_step(records: Sequence[Mapping], key: str) -> list[int]:
    """Per optimizer step, ``key``'s per-step counts summed over ``records``."""
    return [sum(counts) for counts in zip(*(record[key] for record in records), strict=True)]


def steady_window(
    step_times: Sequence[float], step_counts: Sequence[int], world_size: int, measured_from_step: int
) -> tuple[float, int, float | None, float | None]:
    """``(wall seconds, count, cluster rate, rate per GPU)`` over steps ``measured_from_step`` to the last. The rates
    are None for a run too short to reach that step; a measured window that trained nothing raises."""
    if len(step_times) != len(step_counts):
        raise ValueError(f"{len(step_times)} step times against {len(step_counts)} step counts")
    measured = slice(measured_from_step - 1, len(step_times))
    wall, count = sum(step_times[measured]), sum(step_counts[measured])
    if len(step_times) < measured_from_step:
        return wall, count, None, None
    if count == 0:
        raise ValueError(f"steps {measured_from_step} to {len(step_times)} trained no token: every mask was empty")
    return wall, count, count / wall, count / wall / world_size


def process_start_time(stat_text: str, boot_clock_s: float, ticks_per_s: int, now: float) -> float:
    """Wall-clock time a process started: ``now`` less its age, its ``/proc/<pid>/stat`` start (clock ticks after
    boot) against CLOCK_BOOTTIME, which a container's virtualized ``/proc/uptime`` does not shift."""
    start_ticks = int(stat_text.rsplit(")", 1)[1].split()[19])
    return now - (boot_clock_s - start_ticks / ticks_per_s)


def summarize(
    records: Sequence[Mapping],
    step_times: Sequence[float],
    losses: Sequence[float],
    grad_norms: Sequence[float | None],
    measured_from_step: int = MEASURED_FROM_STEP,
) -> dict:
    """The measurement keys of ``REF_OUT`` from every rank's record and rank 0's step times and logs: throughput over
    distinct micro-batches per GPU, peaks and time to first step as the maximum over ranks."""
    world_size = len(records)
    distinct = distinct_batch_records(records)
    tokens, samples = sum_per_step(distinct, "step_tokens"), sum_per_step(distinct, "step_samples")
    wall, steady_tokens, cluster_tokens, tokens_per_gpu = steady_window(
        step_times, tokens, world_size, measured_from_step
    )
    _, steady_samples, cluster_samples, samples_per_gpu = steady_window(
        step_times, samples, world_size, measured_from_step
    )
    ages = [None if r["first_step_end"] is None else r["first_step_end"] - r["process_start"] for r in records]
    windows = [None if r["window_start"] is None else r["window_start"] - r["process_start"] for r in records]
    return {
        "num_steps": len(step_times),
        "measured_from_step": measured_from_step,
        "step_times_s": list(step_times),
        "losses": list(losses),
        "grad_norms": list(grad_norms),
        "tokens_per_step_list": tokens,
        "samples_per_step_list": samples,
        "steady_wall_s": wall,
        "steady_tokens": steady_tokens,
        "steady_samples": steady_samples,
        "cluster_tokens_per_second": cluster_tokens,
        "tokens_per_second_per_gpu": tokens_per_gpu,
        "cluster_samples_per_second": cluster_samples,
        "samples_per_second_per_gpu": samples_per_gpu,
        "peak_mem_allocated_gib": max(record["peak_allocated_gib"] for record in records),
        "peak_mem_reserved_gib": max(record["peak_reserved_gib"] for record in records),
        "time_to_first_step_s": None if None in ages else max(ages),
        "time_to_window_s": None if None in windows else max(windows),
        "world_size": world_size,
        "data_parallel_size": len(distinct),
        "batch_digests": {str(record["rank"]): record["batch_digests"] for record in records},
        "layout_digests": {str(record["rank"]): record["layout_digests"] for record in records},
        "stepped_parameters": {str(record["rank"]): record["stepped_parameters"] for record in records},
        "parameter_steps": {str(record["rank"]): record["parameter_steps"] for record in records},
    }


def _host_copy(tensor: torch.Tensor) -> torch.Tensor:
    """A host copy that does not wait on the device: read only after the step's CUDA sync."""
    return tensor.detach().to("cpu", non_blocking=True) if tensor.is_cuda else tensor.detach().clone()


@dataclass
class BatchRecorder:
    """One rank's record of what it trained: per training step its tokens, samples, the parameters an optimizer step
    ran over while they held a gradient and the most optimizer steps one of them took, per micro-batch the batch digest
    and, given canonical keys, each row's token and label digests. A micro-batch is copied to the host as it arrives and
    read at the step's end, after the CUDA sync, so the hashing stays out of the timed step."""

    canonical_keys: tuple[str, ...] | None = None
    model_outputs: frozenset[str] = frozenset()
    data_parallel_rank: int | None = None
    data_parallel_size: int | None = None
    step_tokens: list[int] = field(default_factory=list)
    step_samples: list[int] = field(default_factory=list)
    batch_digests: list[str] = field(default_factory=list)
    layout_digests: list[str] = field(default_factory=list)
    row_digests: list[list[str]] = field(default_factory=list)
    label_digests: list[list[str | None]] = field(default_factory=list)
    stepped_parameters: list[int] = field(default_factory=list)
    parameter_steps: list[int] = field(default_factory=list)
    pending: list[dict[str, torch.Tensor]] = field(default_factory=list)
    pending_parameter_steps: dict[int, int] = field(default_factory=dict)

    def record(self, trainer, inputs) -> None:
        """Queue one micro-batch of ``trainer``. Raises for a batch with no token ids, such as online GRPO's prompt
        rows. The trainer's ``REFERENCE_COLUMNS`` and :data:`SWEPT_REFERENCE_COLUMNS` are the batch keys its own
        reference model filled."""
        if not isinstance(inputs, Mapping):
            raise TypeError(
                f"training_step received {type(inputs).__name__}, not a collated batch: online and environmental GRPO "
                "generate inside the step, so their rows are measured by hand, not through recording.py"
            )
        named_token_tensors(inputs)
        if self.data_parallel_rank is None:
            self.data_parallel_rank = trainer.parallelism_config.get_data_parallel_rank()
            self.data_parallel_size = trainer.parallelism_config.data_parallel_size
            self.model_outputs = frozenset(getattr(trainer, "REFERENCE_COLUMNS", ())) | SWEPT_REFERENCE_COLUMNS
        self.pending.append(
            {key: _host_copy(value) for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        )

    def count_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Count a step of ``optimizer`` for each of its parameters that holds a gradient as the step starts."""
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self.pending_parameter_steps[id(parameter)] = (
                        self.pending_parameter_steps.get(id(parameter), 0) + 1
                    )

    def close_step(self) -> None:
        """Count and digest the micro-batches of the training step that just ended, and record the parameters its
        optimizer steps ran over; call after a CUDA sync."""
        tokens = samples = 0
        for batch in self.pending:
            batch_tokens, batch_samples = count_batch(batch)
            tokens, samples = tokens + batch_tokens, samples + batch_samples
            self.batch_digests.append(batch_digest(batch, self.model_outputs))
            self.layout_digests.append(layout_digest(batch, self.model_outputs))
            if self.canonical_keys:
                rows = row_digests(batch, self.canonical_keys)
                self.row_digests.append(rows)
                self.label_digests.append(label_digests(batch, len(rows)))
        self.step_tokens.append(tokens)
        self.step_samples.append(samples)
        self.stepped_parameters.append(len(self.pending_parameter_steps))
        self.parameter_steps.append(max(self.pending_parameter_steps.values(), default=0))
        self.pending.clear()
        self.pending_parameter_steps.clear()


def install_optimizer_step_hook(recorder: BatchRecorder) -> RemovableHandle:
    """Count every optimizer step into ``recorder`` (:meth:`BatchRecorder.count_optimizer_step`): torch runs a global
    pre-step hook before the step of every ``torch.optim.Optimizer``, however the tree splits its parameters between
    optimizers. A step before training counts into the first."""
    return register_optimizer_step_pre_hook(lambda optimizer, args, kwargs: recorder.count_optimizer_step(optimizer))


def build_recording_training_step(original: Callable, recorder: BatchRecorder) -> Callable:
    """``original`` (``DistributedTrainerMixin.training_step``) with every micro-batch queued in ``recorder`` first."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        recorder.record(self, inputs)
        return original(self, model, inputs, num_items_in_batch)

    return training_step


def find_tree_commit(tree: Path) -> str | None:
    """``tree``'s checked-out commit, or None for an exported tree, which has no ``.git``: git is never asked there,
    since it would walk up and answer for an enclosing checkout."""
    if not (tree / ".git").exists():
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def require_logged_signals(signals: Mapping[str, list[float]]) -> dict[str, list[float]]:
    """``signals``, each the values the trainer logged under that name at every logging step; a name never logged
    raises, since its check would compare nothing."""
    if missing := sorted(name for name, values in signals.items() if not values):
        raise RuntimeError(
            f"the trainer never logged {missing}, which the row lists under signals: name scalars its trainer logs at "
            "every step"
        )
    return dict(signals)


class RecordingCallback(TrainerCallback):
    """Per optimizer step: wall time between CUDA-synchronized step ends, loss, grad norm and peak memory; the
    recorder's counts and digests are closed after the step's end mark. Also the wall-clock ends of step 1 and of the
    step before the measured window."""

    def __init__(
        self, recorder: BatchRecorder, script: str, config: str, process_start: float, signals: Sequence[str] = ()
    ):
        self.recorder = recorder
        self.script = script
        self.config = config
        self.process_start = process_start
        self.step_times: list[float] = []
        self.losses: list[float] = []
        self.grad_norms: list[float | None] = []
        self.signals: dict[str, list[float]] = {name: [] for name in signals}
        self.peaks = [0.0, 0.0]
        self.first_step_end: float | None = None
        self.window_start: float | None = None
        self._previous_end: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self._previous_end = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self.first_step_end is None:
            self.first_step_end = time.time()
        self.step_times.append(now - self._previous_end)
        # Read every step: enable_efficiency_metrics resets the peak at each step begin.
        self.peaks[0] = max(self.peaks[0], torch.cuda.max_memory_allocated() / 2**30)
        self.peaks[1] = max(self.peaks[1], torch.cuda.max_memory_reserved() / 2**30)
        self.recorder.close_step()
        self._previous_end = time.perf_counter()
        if len(self.step_times) == MEASURED_FROM_STEP - 1:
            self.window_start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.losses.append(float(logs["loss"]))
            grad_norm = logs.get("grad_norm")
            self.grad_norms.append(float(grad_norm) if grad_norm is not None else None)
        for name, values in self.signals.items():
            if logs and name in logs:
                values.append(float(logs[name]))

    def on_train_end(self, args, state, control, **kwargs):
        """COLLECTIVE. Gather every rank's record, then rank 0 writes ``REF_OUT``."""
        recorder = self.recorder
        record = {
            "rank": get_global_rank(),
            "data_parallel_rank": recorder.data_parallel_rank,
            "data_parallel_size": recorder.data_parallel_size,
            "step_tokens": recorder.step_tokens,
            "step_samples": recorder.step_samples,
            "batch_digests": recorder.batch_digests,
            "layout_digests": recorder.layout_digests,
            "row_digests": recorder.row_digests,
            "label_digests": recorder.label_digests,
            "peak_allocated_gib": self.peaks[0],
            "peak_reserved_gib": self.peaks[1],
            "first_step_end": self.first_step_end,
            "window_start": self.window_start,
            "process_start": self.process_start,
            "stepped_parameters": recorder.stepped_parameters,
            "parameter_steps": recorder.parameter_steps,
            "gpu_name": torch.cuda.get_device_name(),
        }
        records = [record]
        if dist.is_initialized():
            records = [None] * get_global_world_size()
            dist.all_gather_object(records, record)
        if is_global_main_process():
            self._write(records)

    def _write(self, records: list[dict]) -> None:
        if len(gpu_names := {record["gpu_name"] for record in records}) != 1:
            raise ValueError(f"the ranks ran on different GPUs {sorted(gpu_names)}; measure on one GPU type")
        out = summarize(records, self.step_times, self.losses, self.grad_norms)
        out["signals"] = require_logged_signals(self.signals)
        if self.recorder.canonical_keys:
            canonical = Path(os.environ["REF_CANON"])
            out |= resolve_canonical_checks(records, load_canonical_index(canonical, self.recorder.canonical_keys))
        out |= {
            "halo_commit": find_tree_commit(Path.cwd()),
            "versions": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "ngc_pytorch": os.environ.get("NVIDIA_PYTORCH_VERSION"),
            },
            "gpu_name": gpu_names.pop(),
            "script": self.script,
            "config_sha256": hashlib.sha256(Path(self.config).read_bytes()).hexdigest(),
        }
        Path(os.environ["REF_OUT"]).write_text(json.dumps(out, indent=1))
        summary = {key: out[key] for key in ("tokens_per_second_per_gpu", "peak_mem_allocated_gib", "num_steps")}
        print(f"[recording] RESULT {json.dumps(summary)}", flush=True)


def main() -> None:
    """Patch the callback builder and the mixin's ``training_step``, then run the training script as ``__main__``."""
    process_start = process_start_time(
        Path("/proc/self/stat").read_text(),
        time.clock_gettime(time.CLOCK_BOOTTIME),
        os.sysconf("SC_CLK_TCK"),
        time.time(),
    )
    if len(sys.argv) < 3:
        raise SystemExit("usage: recording.py <training script, relative to the tree> <config.yaml> [halo args]")
    if "REF_OUT" not in os.environ:
        raise SystemExit("recording.py writes its result to $REF_OUT; set it to a JSON path")
    script, config = sys.argv[1], sys.argv[2]
    canonical = os.environ.get("REF_CANON")
    signals = [name for name in os.environ.get("REF_SIGNALS", "").split(",") if name]
    recorder = BatchRecorder(canonical_keys=read_canonical_keys(Path(canonical)) if canonical else None)
    # A stale result must never be read as this launch's.
    Path(os.environ["REF_OUT"]).unlink(missing_ok=True)

    original_build_callbacks = script_runner.configure_balancing_and_build_callbacks

    def build_callbacks(*args, **kwargs):
        return [
            *original_build_callbacks(*args, **kwargs),
            RecordingCallback(recorder, script, config, process_start, signals),
        ]

    script_runner.configure_balancing_and_build_callbacks = build_callbacks
    install_optimizer_step_hook(recorder)
    DistributedTrainerMixin.training_step = build_recording_training_step(
        DistributedTrainerMixin.training_step, recorder
    )
    sys.argv = [str(Path.cwd() / script), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
