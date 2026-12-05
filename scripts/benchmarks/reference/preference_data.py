"""The canonical data of the DPO, SMPO, KTO and reward reference rows: the first source rows, in file order, that the
method's trainer trains whole, written raw for the script to render and tokenize itself, and ``canonical.jsonl``, the
sequences the method's collator builds of them. ``data.py`` dispatches here per length."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from datasets import Dataset
from trl.trainer.dpo_trainer import DataCollatorForPreference
from trl.trainer.kto_trainer import DataCollatorForUnpairedPreference, KTOTrainer
from trl.trainer.reward_trainer import DataCollatorForPreference as DataCollatorForRewardPairs
from trl.trainer.reward_trainer import RewardTrainer

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.configs.preference import SMPOConfig  # noqa: E402
from halo.data.collators.smpo import DataCollatorForSMPO  # noqa: E402
from halo.data.pipeline.coordinated_map import scratch_dataset_maps  # noqa: E402
from halo.data.pipeline.preferences import (  # noqa: E402
    drop_empty_reply_pairs,
    render_preference_row,
    tokenize_preference_row,
)
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402
from halo.model_loading.model_preparation import find_generation_config, resolve_build_config  # noqa: E402
from scripts.benchmarks.reference import canonical  # noqa: E402

PAIR_COLUMNS = ("prompt", "chosen", "rejected")
UNPAIRED_COLUMNS = ("prompt", "completion", "label")


def encode_pair(row: Mapping, tokenizer, eos_token_ids: frozenset[int]) -> dict[str, list[int]]:
    """The prompt and completion ids the DPO and SMPO trainers make of a raw pair: rendered by
    :func:`render_preference_row`, tokenized jointly by :func:`tokenize_preference_row`, nothing cut."""
    rendered = render_preference_row(dict(row), tokenizer)
    return tokenize_preference_row(
        rendered,
        tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
        eos_token_ids=eos_token_ids,
    )


def _dpo_sequences(ids: Mapping[str, list[int]], pad_token_id: int) -> list[dict]:
    """TRL's DPO collator on one pair: prompt + chosen, then prompt + rejected, ``labels`` the completion."""
    renamed = {f"{side}_ids": ids[f"{side}_input_ids"] for side in PAIR_COLUMNS}
    return canonical.split_collated(DataCollatorForPreference(pad_token_id=pad_token_id)([renamed]))


def _smpo_sequences(ids: Mapping[str, list[int]], pad_token_id: int) -> list[dict]:
    """SMPO's collator on one pair: one row of prompt, chosen and rejected ids."""
    return canonical.split_collated(DataCollatorForSMPO(pad_token_id=pad_token_id)([dict(ids)]))


def resolve_pair_budget(method: str, run_config: Mapping, seq: int) -> tuple[int, int, int]:
    """``(sequence, prompt, completion)`` token limits under which the method's trainer cuts nothing: DPO's collator
    cuts prompt + completion at ``max_length``; SMPO cuts prompt and completion apart, by its config's split."""
    if method == "dpo":
        return seq, seq, seq
    budget = SimpleNamespace(
        max_length=seq,
        max_prompt_length=run_config.get("max_prompt_length"),
        max_completion_length=run_config.get("max_completion_length"),
    )
    return SMPOConfig.resolve_length_budget(budget)


def build_pair_sequences(
    ids: Mapping[str, list[int]],
    method: str,
    budget: tuple[int, int, int],
    pad_token_id: int,
    min_trained: int = canonical.MIN_TRAINED_LABELS,
) -> list[dict] | None:
    """The canonical sequences of one tokenized pair under ``method``'s collator, or None for a pair the row leaves
    out: one the trainer would cut (``budget``), with a completion of fewer than ``min_trained`` tokens, or whose two
    completions are the same."""
    sequence, prompt, completion = budget
    prompt_ids, chosen, rejected = (ids[f"{side}_input_ids"] for side in PAIR_COLUMNS)
    if chosen == rejected or min(len(chosen), len(rejected)) < min_trained:
        return None
    if len(prompt_ids) > prompt or max(len(chosen), len(rejected)) > completion:
        return None
    if len(prompt_ids) + max(len(chosen), len(rejected)) > sequence:
        return None
    collate = _dpo_sequences if method == "dpo" else _smpo_sequences
    return collate(ids, pad_token_id)


def prepare_unpaired_rows(dataset: Dataset, tokenizer, seq: int) -> Dataset:
    """TRL's own KTO preparation of ``dataset`` at ``max_length`` ``seq``: the template render, the prompt and
    completion ids split where they diverge, and the drop of a prompt that fills ``max_length``. Without the KL
    completions, which pair each row with its batch neighbour and so depend on the batch."""
    # TRL nests the tokenization inside this method; without the KL completions it reads these two trainer attributes.
    trainer = SimpleNamespace(_tokenizer=tokenizer, calculate_KL=False)
    args = SimpleNamespace(dataset_num_proc=None, max_length=seq)
    return KTOTrainer._prepare_dataset(trainer, dataset, tokenizer, args, "canonical")


def build_unpaired_sequences(
    record: Mapping, seq: int, pad_token_id: int, min_trained: int = canonical.MIN_TRAINED_LABELS
) -> list[dict] | None:
    """The canonical sequence of one prepared KTO row, TRL's collator's ``input_ids`` and the completion as
    ``labels``, with its desirability ``label``; None for a completion of fewer than ``min_trained`` tokens, or a
    prompt or completion over half of ``seq``: within half, the KL sequence (a prompt with its batch neighbour's
    completion) is not cut in any batch either."""
    prompt, completion = record["prompt_ids"], record["completion_ids"]
    if len(completion) < min_trained or max(len(prompt), len(completion)) > seq // 2:
        return None
    example = {"prompt_ids": prompt, "completion_ids": completion, "label": record["label"]}
    (sequence,) = canonical.split_collated(DataCollatorForUnpairedPreference(pad_token_id=pad_token_id)([example]))
    return [{**sequence, "label": record["label"]}]


def prepare_reward_pairs(dataset: Dataset, tokenizer, seq: int) -> Dataset:
    """TRL's own reward-model preparation of ``dataset`` at ``max_length`` ``seq``: each side rendered whole, prompt
    first where there is one, and the drop of a pair with a side over ``max_length``."""
    args = SimpleNamespace(dataset_num_proc=None, max_length=seq)
    # TRL nests the tokenization inside this method, which reads no attribute of the trainer.
    return RewardTrainer._prepare_dataset(SimpleNamespace(), dataset, tokenizer, args, "canonical")


def build_reward_sequences(record: Mapping, pad_token_id: int) -> list[dict] | None:
    """TRL's reward collator on one prepared pair: the chosen sequence, then the rejected one; None for a pair whose
    two sides are the same."""
    if record["chosen_ids"] == record["rejected_ids"]:
        return None
    example = {"chosen_ids": record["chosen_ids"], "rejected_ids": record["rejected_ids"]}
    return canonical.split_collated(DataCollatorForRewardPairs(pad_token_id=pad_token_id)([example]))


def _load_tokenizer(row: Mapping, run_config: Mapping, seq: int):
    """The row's tokenizer (:func:`canonical.load_row_tokenizer`), and its snapshot path."""
    canonical.reject_template_columns(row, run_config)
    return canonical.load_row_tokenizer(row, run_config, seq)


def _pad_token_id(tokenizer) -> int:
    """The id the collators pad with; padding never reaches the canonical sequences."""
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def _publish(
    row: Mapping,
    seq: int,
    directory: Path,
    data_parallel_size: int,
    count: int,
    columns: tuple[str, ...],
    encode: Callable[[Mapping], list[dict] | None],
    prepare: Callable[[Dataset], Dataset] | None = None,
) -> str:
    """Select ``count`` rows of the row's source and publish them; returns the sha256. The source keeps ``columns``,
    and a pair's replies that the script drops as empty (:func:`drop_empty_reply_pairs`) are left out first."""
    source = canonical.load_source(row["dataset"])
    required = {"chosen", "rejected"} if "chosen" in columns else set(columns)
    if missing := sorted(required - set(source.column_names)):
        raise ValueError(f"{row['id']}: the source has no {missing} column ({source.column_names})")
    present = [column for column in columns if column in source.column_names]
    with scratch_dataset_maps(str(directory.parent / ".scratch")):
        if "chosen" in present:
            source = drop_empty_reply_pairs(source, "train", num_proc=1)
        rows = canonical.select_rows(source, present, encode, count, prepare)
    features = source.select_columns(present).features
    return canonical.publish_selected_rows(row, seq, directory, data_parallel_size, rows, features)


def _write_pair_length(
    method: str, row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """``count`` DPO or SMPO pairs, raw for the script and as the method's collator builds them; returns the
    sha256."""
    tokenizer, model_path = _load_tokenizer(row, run_config, seq)
    eos_token_ids = resolve_eos_token_ids(
        tokenizer,
        resolve_build_config(model_path, revision=None, trust_remote_code=bool(run_config.get("trust_remote_code"))),
        find_generation_config(model_path),
    )
    budget, pad_token_id = resolve_pair_budget(method, run_config, seq), _pad_token_id(tokenizer)

    def encode(record: Mapping) -> list[dict] | None:
        return build_pair_sequences(encode_pair(record, tokenizer, eos_token_ids), method, budget, pad_token_id)

    return _publish(row, seq, directory, data_parallel_size, count, PAIR_COLUMNS, encode)


write_dpo_length = partial(_write_pair_length, "dpo")
write_smpo_length = partial(_write_pair_length, "smpo")


def write_kto_length(
    row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """``count`` unpaired KTO rows, raw for the script and as TRL's KTO collator builds them; returns the sha256."""
    tokenizer, _ = _load_tokenizer(row, run_config, seq)
    pad_token_id = _pad_token_id(tokenizer)
    return _publish(
        row,
        seq,
        directory,
        data_parallel_size,
        count,
        UNPAIRED_COLUMNS,
        partial(build_unpaired_sequences, seq=seq, pad_token_id=pad_token_id),
        partial(prepare_unpaired_rows, tokenizer=tokenizer, seq=seq),
    )


def write_reward_length(
    row: Mapping, run_config: Mapping, seq: int, directory: Path, data_parallel_size: int, count: int
) -> str:
    """``count`` reward pairs, raw for the script and as TRL's reward collator builds them; returns the sha256."""
    tokenizer, _ = _load_tokenizer(row, run_config, seq)
    pad_token_id = _pad_token_id(tokenizer)
    return _publish(
        row,
        seq,
        directory,
        data_parallel_size,
        count,
        PAIR_COLUMNS,
        partial(build_reward_sequences, pad_token_id=pad_token_id),
        partial(prepare_reward_pairs, tokenizer=tokenizer, seq=seq),
    )
