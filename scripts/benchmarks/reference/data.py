"""The canonical data of one reference row, built once for both sides of an A/B, per sequence length: the rows every
data-parallel rank trains, pre-sharded by rank, and ``canonical.jsonl``, what the method's collator makes of them, with
its sha256. This module owns the SFT token rows and dispatches every other method to the module that owns its
shape; ``canonical.py`` holds the rules they share. Run
``python scripts/benchmarks/reference/compare.py data <row>``."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from datasets import Dataset, DatasetDict

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/benchmarks/reference/data.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.data.pipeline.coordinated_map import scratch_dataset_maps  # noqa: E402
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig  # noqa: E402
from halo.data.preprocessed.preparation import preprocess_dataset  # noqa: E402
from halo.data.preprocessed.shard_index import write_stamped_sidecar  # noqa: E402
from halo.data.sources.paths import METADATA_FILE  # noqa: E402
from scripts.benchmarks.reference import labelled_data, preference_data, rollouts  # noqa: E402
from scripts.benchmarks.reference.canonical import (  # noqa: E402
    IGNORED_LABEL,
    MIN_TRAINED_LABELS,
    SOURCE_CHUNK_ROWS,
    build_preprocessing_config,
    build_provenance,
    load_row_tokenizer,
    load_source,
    order_by_rank,
    publish_length,
    required_rows,
    resolve_data_parallel_size,
    save_by_rank,
)
from scripts.benchmarks.reference.rows import ROOT_HELP, data_dir, load_rows, resolve_root  # noqa: E402

# Methods whose script loads the SFT preprocessed rows (input_ids and labels) through the same dataset loader.
TOKEN_ROW_METHODS = ("sft",)
# Every other method, to the module that writes its data with ``write_<method>_length``.
WRITER_MODULES = {
    "dpo": preference_data,
    "smpo": preference_data,
    "kto": preference_data,
    "reward": preference_data,
    "classification": labelled_data,
    "embedding": labelled_data,
    "self-distill": labelled_data,
    "grpo-offline": rollouts,
}
METHODS = TOKEN_ROW_METHODS + tuple(WRITER_MODULES)
# A length's writer: ``(row, run_config, seq, directory, data_parallel_size, count) -> sha256``. It publishes
# ``canonical.jsonl``, the per-rank dataset under ``halo/`` where the launch reads one, and the sha256 record
# (:func:`publish_length`).
LengthWriter = Callable[[Mapping, Mapping, int, Path, int, int], str]


class TokenizedConversations:
    """The source's conversations, in source order, as ``(input_ids, labels)`` arrays from Halo's own bake, tokenized
    a chunk at a time as iteration reaches them and kept for the next pass. A conversation over the config's
    ``max_length`` or one the bake rejects is skipped, the same way on every build."""

    def __init__(self, source: Dataset, tokenizer, config: PreprocessingConfig, scratch: Path):
        if config.conversation_field not in source.column_names:
            raise ValueError(
                f"the source has no column {config.conversation_field!r} ({source.column_names}): set "
                "conversation_field in the row config"
            )
        self.source, self.tokenizer, self.config, self.scratch = source, tokenizer, config, scratch
        self.conversations: list[tuple[np.ndarray, np.ndarray]] = []
        self.metadata: PreprocessedDatasetMetadata | None = None
        self.features = None
        self._next_source_row = 0

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        index = 0
        while True:
            while index >= len(self.conversations):
                if not self._tokenize_next_chunk():
                    return
            yield self.conversations[index]
            index += 1

    def _tokenize_next_chunk(self) -> bool:
        start = self._next_source_row
        if start >= len(self.source):
            return False
        chunk = self.source.select(range(start, min(start + SOURCE_CHUNK_ROWS, len(self.source))))
        self._next_source_row += len(chunk)
        shutil.rmtree(self.scratch, ignore_errors=True)
        self.scratch.parent.mkdir(parents=True, exist_ok=True)
        with scratch_dataset_maps(str(self.scratch)):
            baked = preprocess_dataset(DatasetDict({"train": chunk}), self.tokenizer, self.config)
            train = baked["train"]
            self.metadata = self.metadata or baked["metadata"]
            self.features = self.features or train.features
            ids, labels = train["input_ids"], train["labels"]
        self.conversations += [
            (np.asarray(row_ids, np.int32), np.asarray(row_labels, np.int32))
            for row_ids, row_labels in zip(ids, labels, strict=True)
        ]
        return True


def join_conversations(conversations, seq: int, count: int, min_trained: int = MIN_TRAINED_LABELS) -> list[dict]:
    """``count`` rows of exactly ``seq`` tokens, as arrays: whole conversations joined in order into one causal
    sequence, the last one cut at ``seq`` and its overflow dropped. A joined row with fewer than ``min_trained``
    trained labels is left out and the next conversations take its index. Raises when the conversations run out
    first."""
    rows, ids, labels, held = [], [], [], 0
    for conversation_ids, conversation_labels in conversations:
        ids.append(conversation_ids)
        labels.append(conversation_labels)
        held += len(conversation_ids)
        if held < seq:
            continue
        row_ids, row_labels = np.concatenate(ids)[:seq], np.concatenate(labels)[:seq]
        ids, labels, held = [], [], 0
        if np.count_nonzero(row_labels != IGNORED_LABEL) < min_trained:
            continue
        rows.append({"row": len(rows), "input_ids": row_ids, "labels": row_labels})
        if len(rows) == count:
            return rows
    raise ValueError(
        f"the source runs out after {len(rows)} rows of {seq} tokens and the row needs {count}: lower the steps or "
        "the largest batch, or point the row at a larger source"
    )


def write_halo_dataset(
    rows: Sequence[Mapping], data_parallel_size: int, features, metadata: PreprocessedDatasetMetadata, out: Path
) -> None:
    """Halo's preprocessed layout of ``rows``, sharded as :func:`order_by_rank` orders them."""
    columns = list(features)
    ones = np.ones(len(rows[0]["input_ids"]), np.int8)
    datasets = {
        split: Dataset.from_dict(
            {name: [row[name] if name != "attention_mask" else ones for row in split_rows] for name in columns},
            features=features,
        )
        for split, split_rows in order_by_rank(rows, data_parallel_size).items()
    }
    save_by_rank(datasets, data_parallel_size, out)
    write_stamped_sidecar(str(out / METADATA_FILE), metadata)


def write_token_length(
    row: Mapping, directory: Path, rows: Sequence[Mapping], data_parallel_size: int, features, metadata
) -> str:
    """:func:`publish_length` of SFT rows of exactly ``seq`` tokens, as Halo's preprocessed dataset. Returns the
    sha256."""
    seq = len(rows[0]["input_ids"])
    config = {**metadata.config, "max_length": seq, "num_shards": data_parallel_size}
    stamp = replace(
        metadata,
        max_length=seq,
        num_shards=data_parallel_size,
        total_train_examples=len(rows),
        total_test_examples=data_parallel_size,
        config=config,
    )
    return publish_length(
        directory,
        rows,
        partial(write_halo_dataset, rows, data_parallel_size, features, stamp),
        build_provenance(row, seq, data_parallel_size, len(rows)),
    )


def _require_pinned(row: Mapping) -> None:
    unpinned = [field for field in ("model", "dataset") if not row[field].get("revision")]
    if unpinned:
        raise ValueError(
            f"{row['id']} does not pin the revision of its {' and '.join(unpinned)} in rows.yaml, so its data would "
            "change with the Hub: pin a commit sha before building"
        )


def _run_config(row: Mapping) -> dict:
    """The row's config with its ``${REF_...}`` placeholders left as text: only the render keys are read."""
    return yaml.safe_load((REPO_ROOT / row["config"]).read_text())


def resolve_writer(method: str) -> LengthWriter:
    """``write_<method>_length`` of the module :data:`WRITER_MODULES` names for ``method``."""
    return getattr(WRITER_MODULES[method], f"write_{method.replace('-', '_')}_length")


def _build_token_rows(row, run_config, root, lengths, data_parallel_size) -> dict:
    max_length = max(point["seq"] for point in row["points"])
    tokenizer, model_path = load_row_tokenizer(row, run_config, max_length)
    config = build_preprocessing_config(run_config, model_path, max_length)
    conversations = TokenizedConversations(
        load_source(row["dataset"]), tokenizer, config, root / "data" / row["id"] / ".scratch"
    )
    digests = {}
    for seq in lengths:
        rows = join_conversations(conversations, seq, required_rows(row, run_config, seq, data_parallel_size))
        metadata = replace(
            conversations.metadata,
            model_name=row["model"]["id"],
            config={**asdict(config), "model_name_or_path": row["model"]["id"]},
        )
        directory = data_dir(root, row["id"], seq)
        digests[seq] = write_token_length(row, directory, rows, data_parallel_size, conversations.features, metadata)
    shutil.rmtree(conversations.scratch, ignore_errors=True)
    return digests


def build_row(row: Mapping, root: Path, lengths: Sequence[int] | None = None) -> dict[int, str]:
    """Build ``row``'s canonical data under ``root`` at ``lengths`` (default: every length of the row); returns the
    sha256 per length."""
    method = row["method"]
    if method not in METHODS:
        raise NotImplementedError(
            f"{row['id']} is a {method} row; data.py builds the canonical rows of {', '.join(METHODS)} rows only"
        )
    _require_pinned(row)
    run_config = _run_config(row)
    data_parallel_size = resolve_data_parallel_size(run_config, row["nproc"])
    row_lengths = sorted({point["seq"] for point in row["points"]})
    lengths = sorted(lengths or row_lengths)
    if unknown := sorted(set(lengths) - set(row_lengths)):
        raise ValueError(f"{row['id']} has no points at {unknown}; its lengths are {row_lengths}")
    if method in TOKEN_ROW_METHODS:
        digests = _build_token_rows(row, run_config, root, lengths, data_parallel_size)
    else:
        writer = resolve_writer(method)
        digests = {
            seq: writer(
                row,
                run_config,
                seq,
                data_dir(root, row["id"], seq),
                data_parallel_size,
                required_rows(row, run_config, seq, data_parallel_size),
            )
            for seq in lengths
        }
    for seq, digest in digests.items():
        print(f"[data] {row['id']} seq {seq}: {data_parallel_size} data-parallel ranks, sha256 {digest}")
    return digests


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a reference row's canonical data under the scratch root.")
    parser.add_argument("row")
    parser.add_argument("--root", help=ROOT_HELP)
    parser.add_argument("--seq", type=int, action="append", help="one of the row's lengths (default: all of them)")
    args = parser.parse_args(argv)
    root, source = resolve_root(args.root)
    if not root.is_dir():
        raise SystemExit(
            f"the scratch root {root} (from {source}) is not an existing directory: create it on a large volume, or "
            "pass --root"
        )
    rows = load_rows()
    if args.row not in rows:
        raise SystemExit(f"no row {args.row}: `python scripts/benchmarks/reference/compare.py list` names them")
    build_row(rows[args.row], root, args.seq)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
