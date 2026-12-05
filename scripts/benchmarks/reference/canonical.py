"""The rules every canonical-data writer shares: the row counts and the rank-to-row rule, the bake's preprocessing
config, a row's source and tokenizer, rows picked in source order, ``canonical.jsonl`` written, hashed and checked
against its record, the per-rank dataset under ``halo/``, and one length published with its record."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import fields
from functools import partial
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import snapshot_download

from halo.data.completion_spans import completion_labels
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import shard_dataset
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.shard_index import SHARD_INDEX_FILE, write_stamped_sidecar
from halo.model_loading.tokenizer_setup import load_chat_template
from scripts.benchmarks.reference.rows import CANONICAL_FILE, REPO_ROOT, resolve_largest_batch

HALO_DIR = "halo"
BUILD_FILE = "build.json"
# The column every SFT row's source (UltraChat) keeps its conversation in; a config's conversation_field overrides it.
DEFAULT_CONVERSATION_FIELD = "messages"
# Tokenizer, config and template files of a model snapshot: the bake needs no weights.
TOKENIZER_FILES = ["*.json", "*.jinja", "*.model", "*.tiktoken", "*.txt", "*.py"]
# Source rows tokenized per pass; the rows do not depend on it.
SOURCE_CHUNK_ROWS = 4096
# A row with fewer trained labels than this is left out: with none its loss is NaN, and a handful make it noise.
MIN_TRAINED_LABELS = 32
IGNORED_LABEL = -100
# The column select_rows adds while a trainer's preparation runs, to find each prepared record's source row.
SOURCE_INDEX = "reference_source_index"
# Config keys that make a row render differently through the chat template; no builder renders them.
TEMPLATE_COLUMN_FIELDS = ("tools_field", "reasoning_effort_field")
# Run-config keys that shape the artifact rather than the render; data.py sets them itself.
LAYOUT_FIELDS = frozenset(
    {"model_name_or_path", "max_length", "mode", "pack_sequences", "packing_strategy", "num_shards", "num_proc"}
)


def resolve_data_parallel_size(run_config: Mapping, nproc: int) -> int:
    """``nproc`` over the pipeline stages and the ranks that share one micro-batch (TP, CP, ETP partners)."""
    shared_keys = ("tensor_parallel_size", "context_parallel_size", "expert_tensor_parallel_size")
    shared = max(run_config.get(key) or 1 for key in shared_keys)
    stages = run_config.get("pipeline_parallel_size") or 1
    if nproc % (stages * shared):
        raise ValueError(f"nproc {nproc} is not a multiple of {stages} pipeline stages x {shared} ranks per batch")
    return nproc // (stages * shared)


def required_rows(row: Mapping, run_config: Mapping, seq: int, data_parallel_size: int) -> int:
    """Rows every data-parallel rank needs for ``steps`` optimizer steps at the largest batch."""
    accumulation = run_config.get("gradient_accumulation_steps") or 1
    return row["steps"] * accumulation * resolve_largest_batch(row, seq) * data_parallel_size


def canonical_row(micro_batch: int, slot: int, data_parallel_rank: int, batch: int, data_parallel_size: int) -> int:
    """The canonical row a data-parallel rank trains in slot ``slot`` of its 0-based ``micro_batch``, under
    sequential sampling of the shards :func:`save_by_rank` writes."""
    return (micro_batch * batch + slot) * data_parallel_size + data_parallel_rank


def build_preprocessing_config(run_config: Mapping, model_path: str, max_length: int) -> PreprocessingConfig:
    """The bake of the run's render: every :class:`PreprocessingConfig` field the run config states, a chat template
    path read relative to the tree, chat mode, unpacked and unsharded."""
    knobs = {f.name for f in fields(PreprocessingConfig)} - LAYOUT_FIELDS
    stated = {name: run_config[name] for name in knobs if name in run_config}
    stated.setdefault("conversation_field", DEFAULT_CONVERSATION_FIELD)
    if template := stated.get("chat_template"):
        path = REPO_ROOT / template
        stated["chat_template"] = load_chat_template(str(path) if path.is_file() else template)
    return PreprocessingConfig(model_name_or_path=model_path, max_length=max_length, mode="chat", **stated)


def split_collated(batch: Mapping[str, torch.Tensor]) -> list[dict[str, list[int]]]:
    """Each row of a collated batch as the trainer receives it, padding dropped: every ``*input_ids`` tensor at its
    ``*attention_mask``, and where a ``completion_mask`` marks the trained tokens, the ``labels`` it trains, in key
    order."""
    token_keys = sorted(key for key in batch if key.endswith("input_ids"))
    if not token_keys:
        raise ValueError(f"the collated batch holds no token ids (keys {sorted(batch)})")
    rows = []
    for index in range(batch[token_keys[0]].shape[0]):
        row = {}
        for key in token_keys:
            attended = batch[key[: -len("input_ids")] + "attention_mask"][index].bool()
            row[key] = batch[key][index][attended].tolist()
            if key == "input_ids" and "completion_mask" in batch:
                row["labels"] = completion_labels(batch[key][index], batch["completion_mask"][index])[
                    attended
                ].tolist()
        rows.append(row)
    return rows


def select_rows(
    source: Dataset,
    columns: Sequence[str],
    encode: Callable[[Mapping], list[dict] | None],
    count: int,
    prepare: Callable[[Dataset], Dataset] | None = None,
) -> list[dict]:
    """The first ``count`` rows of ``source``, in source order, that ``encode`` keeps: ``{row, source, sequences}``
    with the row's ``columns`` and its canonical sequences. ``prepare``, where given, is the trainer's own dataset
    preparation: it maps each chunk first, may drop rows, and ``encode`` reads its records. Raises when the source
    runs out first."""
    rows = []
    for start in range(0, len(source), SOURCE_CHUNK_ROWS):
        chunk = source.select(range(start, min(start + SOURCE_CHUNK_ROWS, len(source)))).select_columns(list(columns))
        records = chunk if prepare is None else prepare(chunk.add_column(SOURCE_INDEX, list(range(len(chunk)))))
        for record in records:
            sequences = encode(record)
            if sequences is None:
                continue
            raw = record if prepare is None else chunk[record[SOURCE_INDEX]]
            rows.append({"row": len(rows), "source": raw, "sequences": sequences})
            if len(rows) == count:
                return rows
    raise ValueError(
        f"the source runs out after {len(rows)} usable rows and the row needs {count}: lower the steps or the "
        "largest batch, or point the row at a larger source"
    )


def canonical_records(rows: Sequence[Mapping]) -> Iterator[dict]:
    """One ``{row, <keys>...}`` record per canonical sequence: a pair row gives one per collated batch row."""
    for row in rows:
        for sequence in row["sequences"]:
            yield {"row": row["row"], **sequence}


def encode_record(row: Mapping) -> bytes:
    """One canonical line: ``{row, <keys>...}`` in the row's key order, arrays as lists."""
    record = {"row": row["row"], **{key: np.asarray(value).tolist() for key, value in row.items() if key != "row"}}
    return (json.dumps(record, separators=(",", ":")) + "\n").encode()


def write_canonical(path: Path, rows: Iterable[Mapping], encode: Callable[[Mapping], bytes] = encode_record) -> str:
    """Write ``rows`` one ``encode``-d line at a time; returns the file's sha256."""
    digest = hashlib.sha256()
    with path.open("wb") as handle:
        for row in rows:
            line = encode(row)
            digest.update(line)
            handle.write(line)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def recorded_sha256(canonical: Path) -> str | None:
    """The sha256 written beside ``canonical``, None when there is none."""
    record = canonical.with_suffix(".jsonl.sha256")
    return record.read_text().split()[0] if record.is_file() else None


def verify_canonical(canonical: Path) -> str | None:
    """The sha256 of an existing ``canonical``, checked against the one recorded beside it; None when no file exists.
    A file without its record, or one whose bytes differ from it, raises."""
    if not canonical.exists():
        return None
    recorded = recorded_sha256(canonical)
    actual = file_sha256(canonical)
    if recorded is None or recorded != actual:
        raise ValueError(
            f"{canonical} has sha256 {actual}, its record says {recorded}: the file was changed or its build was cut "
            f"short. Remove {canonical.parent} and build again."
        )
    return actual


def order_by_rank(rows: Sequence, data_parallel_size: int) -> dict[str, list]:
    """``rows`` in shard order (rank ``r`` holds rows ``r``, ``r + W``, ...: :func:`canonical_row`), and the test
    split, which a sharded dataset must carry and no row evaluates: the first row of each shard."""
    if len(rows) % data_parallel_size:
        raise ValueError(f"{len(rows)} rows do not split evenly over {data_parallel_size} data-parallel ranks")
    interleaved = [row for rank in range(data_parallel_size) for row in rows[rank::data_parallel_size]]
    return {"train": interleaved, "test": list(rows[:data_parallel_size])}


def save_by_rank(datasets: Mapping[str, Dataset], data_parallel_size: int, out: Path) -> None:
    """One shard per data-parallel rank and split, read in order by sequential sampling; unsharded at one rank."""
    out.mkdir(parents=True)
    if data_parallel_size > 1:
        for split, dataset in datasets.items():
            index = shard_dataset(dataset, data_parallel_size, str(out), split)
            write_stamped_sidecar(str(out / split / SHARD_INDEX_FILE), index)
    else:
        DatasetDict(datasets).save_to_disk(str(out))


def write_raw_dataset(rows: Sequence[Mapping], data_parallel_size: int, features, out: Path) -> None:
    """The source rows of ``rows`` as the method's script loads them, untokenized, sharded as :func:`order_by_rank`
    orders them; no metadata stamp, so the script renders and tokenizes them itself."""
    datasets = {
        split: Dataset.from_list([row["source"] for row in split_rows], features=features)
        for split, split_rows in order_by_rank(rows, data_parallel_size).items()
    }
    save_by_rank(datasets, data_parallel_size, out)


def build_provenance(row: Mapping, seq: int, data_parallel_size: int, rows: int) -> dict:
    """What ``build.json`` records of one length beside its sha256."""
    return {
        "row": row["id"],
        "model": dict(row["model"]),
        "dataset": dict(row["dataset"]),
        "seq": seq,
        "rows": rows,
        "data_parallel_size": data_parallel_size,
    }


def publish_length(
    directory: Path,
    records: Iterable[Mapping],
    write_dataset: Callable[[Path], None] | None,
    build: Mapping,
    encode: Callable[[Mapping], bytes] = encode_record,
) -> str:
    """Write one length's ``canonical.jsonl`` (``records``, one ``encode``-d line each), its dataset under ``halo/``
    (``write_dataset`` fills the directory it is given; None for a row whose launch reads ``canonical.jsonl`` itself)
    and ``build.json``, and the sha256 record last, which marks the build complete. An existing file is verified
    against its record first, and a rebuild that gives other bytes raises: the inputs changed. Returns the sha256."""
    canonical = directory / CANONICAL_FILE
    existing = verify_canonical(canonical)
    directory.mkdir(parents=True, exist_ok=True)
    staged = canonical.with_name(canonical.name + ".partial")
    digest = write_canonical(staged, records, encode)
    if existing is not None:
        staged.unlink()
        if existing != digest:
            raise ValueError(
                f"{canonical} holds sha256 {existing}, and this build gives {digest}: the row's source, model, "
                f"revision or config changed since it was built. Remove {directory} to build it from the current "
                "inputs."
            )
    else:
        staged.replace(canonical)
    if write_dataset is not None:
        published = directory / HALO_DIR
        staged_dataset = published.with_name(published.name + ".partial")
        shutil.rmtree(staged_dataset, ignore_errors=True)
        write_dataset(staged_dataset)
        shutil.rmtree(published, ignore_errors=True)
        staged_dataset.rename(published)
    (directory / BUILD_FILE).write_text(json.dumps({**build, "sha256": digest}, indent=1) + "\n")
    canonical.with_suffix(".jsonl.sha256").write_text(f"{digest}  {CANONICAL_FILE}\n")
    return digest


def publish_selected_rows(
    row: Mapping, seq: int, directory: Path, data_parallel_size: int, rows: Sequence[Mapping], features
) -> str:
    """:func:`publish_length` of rows :func:`select_rows` picked: their canonical sequences, and the raw source rows
    for the script to render and tokenize itself. Returns the sha256."""
    return publish_length(
        directory,
        canonical_records(rows),
        partial(write_raw_dataset, rows, data_parallel_size, features),
        build_provenance(row, seq, data_parallel_size, len(rows)),
    )


def reject_template_columns(row: Mapping, run_config: Mapping) -> None:
    """Refuse a config that renders template columns (tools, a reasoning effort): the builders render rows without
    them, so the launch would train other tokens than the canonical file holds."""
    if stated := {name: run_config[name] for name in TEMPLATE_COLUMN_FIELDS if run_config.get(name)}:
        raise NotImplementedError(
            f"{row['id']}: data.py renders rows without template columns; its config sets {stated}"
        )


def load_source(dataset: Mapping) -> Dataset:
    """The row's pinned source split, or only its pinned ``file`` where the row names one, read as split train. A file
    holds fewer rows than the split sizes the repository records, so their check is off; the canonical sha256 covers
    what was read."""
    if file := dataset.get("file"):
        if dataset.get("split") != "train":
            raise ValueError(
                f"{dataset['id']} names the file {file}, which data.py reads as split train, and split "
                f"{dataset.get('split')!r}: set split to train or drop the file"
            )
        return load_dataset(
            dataset["id"], data_files=file, split="train", revision=dataset["revision"], verification_mode="no_checks"
        )
    return load_dataset(dataset["id"], dataset.get("config"), split=dataset["split"], revision=dataset["revision"])


def resolve_tokenizer_snapshot(row: Mapping) -> str:
    """The local snapshot of the row's model at its pinned revision, tokenizer, config and template files only."""
    model = row["model"]
    return snapshot_download(model["id"], revision=model["revision"], allow_patterns=TOKENIZER_FILES)


def load_row_tokenizer(row: Mapping, run_config: Mapping, seq: int, renders_template: bool = True):
    """The row's tokenizer with the run's overrides (chat template, pad token) at ``max_length`` ``seq``, and its
    snapshot path. For a row that ``renders_template``, a chat template that reads the clock is refused: its ids would
    change with the date of the build, and a launch on another day would train other tokens than the canonical file
    holds."""
    model_path = resolve_tokenizer_snapshot(row)
    tokenizer = load_tokenizer(build_preprocessing_config(run_config, model_path, seq))
    if renders_template and "strftime_now" in (tokenizer.chat_template or ""):
        raise ValueError(
            f"{row['id']}: the chat template of {row['model']['id']} renders today's date, so the canonical ids would "
            "change from one day to the next. Set chat_template in the row config to a template that renders no date."
        )
    return tokenizer, model_path
