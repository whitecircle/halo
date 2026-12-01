"""The fixed rollout set of the offline GRPO reference rows: scored completions of a pinned public dataset, grouped by
prompt into the rows ``scripts/training/grpo/offline.py`` trains on. The set holds text, not tokens: each run renders
and tokenizes it with its own model's chat template, so one set serves every model. ``data.py`` dispatches here, and
the set's bytes are ``canonical.jsonl``."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from huggingface_hub import hf_hub_download

from scripts.benchmarks.reference import canonical

# UltraFeedback: per instruction, four completions, each from another model and rated on four aspects. The reward is
# the mean of a completion's aspect ratings (helpfulness, honesty, instruction following, truthfulness).
REWARD_FIELD = "fine-grained_score"
GROUP_SIZE = 4


def build_group(record: Mapping) -> dict | None:
    """One source record as an offline GRPO row: the instruction as the user prompt, every response as an assistant
    completion and its rating as its reward, in source order. None for a record other than :data:`GROUP_SIZE`
    completions, with an empty response, a rating that is not a finite number, or two equal ratings: a tie gives
    its rows the same advantage, under the recipes' quantile_norm often exactly 0, which trains nothing."""
    completions = record["completions"]
    if len(completions) != GROUP_SIZE:
        return None
    responses = [completion.get("response") or "" for completion in completions]
    rewards = [completion.get(REWARD_FIELD) for completion in completions]
    if not all(response.strip() for response in responses):
        return None
    numeric = (int, float)
    if not all(isinstance(r, numeric) and not isinstance(r, bool) and math.isfinite(r) for r in rewards):
        return None
    if len(set(rewards)) != GROUP_SIZE:
        return None
    return {
        "prompt": [{"role": "user", "content": record["instruction"]}],
        "completions": [[{"role": "assistant", "content": response}] for response in responses],
        "rewards": [float(reward) for reward in rewards],
    }


def select_groups(records: Iterable[Mapping], count: int) -> list[dict]:
    """The first ``count`` rows :func:`build_group` makes of ``records``, in source order; raises when the source
    holds fewer."""
    groups = []
    for record in records:
        if (group := build_group(record)) is not None:
            groups.append(group)
            if len(groups) == count:
                return groups
    raise ValueError(f"the source holds {len(groups)} usable groups and the set needs {count}")


def encode_group(group: Mapping) -> bytes:
    """One JSON line, the same bytes on every build."""
    return (json.dumps(group, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def rollout_sha256(groups: Iterable[Mapping]) -> str:
    """The sha256 of the set ``groups`` make, one :func:`encode_group` line each."""
    digest = hashlib.sha256()
    for group in groups:
        digest.update(encode_group(group))
    return digest.hexdigest()


def read_source(dataset: Mapping) -> Iterator[dict]:
    """The records of the row's pinned source ``file``, in file order, downloaded once into the Hugging Face cache."""
    path = hf_hub_download(dataset["id"], dataset["file"], repo_type="dataset", revision=dataset["revision"])
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_grpo_offline_length(
    row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """The row's rollout set (``dataset``: ``id``, ``revision``, ``file``, ``groups`` and the ``sha256`` it pins) as
    ``canonical.jsonl``, which the launch reads as its dataset: the same text at every length, since each run renders
    and tokenizes it itself, and no per-rank split, since the trainer's group sampler spreads whole groups over the
    ranks. Raises when the set holds fewer than the ``count`` completions the row trains, or when it differs from the
    pinned sha256. Returns the sha256."""
    dataset = row["dataset"]
    if count > dataset["groups"] * GROUP_SIZE:
        raise ValueError(
            f"{row['id']} trains {count} completions and its set holds {dataset['groups']} groups of {GROUP_SIZE}: "
            "raise groups and pin the new sha256, or lower the steps or the largest batch"
        )
    groups = select_groups(read_source(dataset), dataset["groups"])
    if (built := rollout_sha256(groups)) != dataset["sha256"]:
        raise ValueError(
            f"this build gives sha256 {built} and {row['id']} pins {dataset['sha256']}: the source or rollouts.py "
            "differs from the reference"
        )
    return canonical.publish_length(
        directory,
        groups,
        None,
        canonical.build_provenance(row, seq, data_parallel_size, len(groups) * GROUP_SIZE),
        encode=encode_group,
    )
