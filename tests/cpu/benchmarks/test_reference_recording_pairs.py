"""recording.py on the real collated batches of the pair methods: TRL's DPO batch (chosen and rejected rows of
input_ids, a completion_mask marking the trained tokens), TRL's KTO batch (one completion per row, a desirability
label) and SMPO's (prompt, chosen and rejected ids apart, no labels). Each trained row matches its canonical row, the
trained tokens and the label are judged content, and the token count is the attended ids."""

import json

import pytest
from trl.trainer.dpo_trainer import DataCollatorForPreference
from trl.trainer.kto_trainer import DataCollatorForUnpairedPreference

from halo.data.collators.smpo import DataCollatorForSMPO
from halo.data.completion_spans import completion_labels
from scripts.benchmarks.reference import preference_data, recording

PAIRS = [
    {"prompt_input_ids": [5, 6, 7], "chosen_input_ids": [8, 9, 3], "rejected_input_ids": [10, 3]},
    {"prompt_input_ids": [11, 12], "chosen_input_ids": [13, 14, 15, 3], "rejected_input_ids": [16, 17, 3]},
]


def _dpo_batch(pairs):
    sides = ("prompt", "chosen", "rejected")
    return DataCollatorForPreference(pad_token_id=0)(
        [{f"{s}_ids": pair[f"{s}_input_ids"] for s in sides} for pair in pairs]
    )


def _kto_examples(pairs, desirable) -> list[dict]:
    """TRL's prepared KTO rows of ``pairs``: each prompt with its chosen completion and that row's desirability."""
    return [
        {"prompt_ids": p["prompt_input_ids"], "completion_ids": p["chosen_input_ids"], "label": label}
        for p, label in zip(pairs, desirable, strict=True)
    ]


def _kto_batch(pairs, desirable):
    return DataCollatorForUnpairedPreference(pad_token_id=0)(_kto_examples(pairs, desirable))


def _kto_kl_batch(pairs, pad_to_multiple_of=None):
    """TRL's KTO batch under a KL loss: each row's KL completion is its batch neighbour's, as TRL's KTO preparation
    rotates them."""
    examples = _kto_examples(pairs, [True] * len(pairs))
    completions = [example["completion_ids"] for example in examples]
    for example, other in zip(examples, completions[-1:] + completions[:-1], strict=True):
        example["KL_completion_ids"] = other
    return DataCollatorForUnpairedPreference(pad_token_id=0, pad_to_multiple_of=pad_to_multiple_of)(examples)


def _cleared(batch, key: str, row: int, position: int):
    """``batch`` with mask ``key`` cleared at the set position ``row, position``."""
    mask = batch[key].clone()
    assert mask[row, position] == 1
    mask[row, position] = 0
    return batch | {key: mask}


def _token_rows(batch) -> list[dict]:
    """Each row of a TRL batch as a canonical row holds it: its attended ids and the labels its completion_mask
    marks, as canonical.py splits the same collator's output."""
    labels = completion_labels(batch["input_ids"], batch["completion_mask"])
    attended = batch["attention_mask"].bool()
    return [
        {"input_ids": batch["input_ids"][row][attended[row]].tolist(), "labels": labels[row][attended[row]].tolist()}
        for row in range(batch["input_ids"].shape[0])
    ]


def _canonical(tmp_path, rows: list[dict]):
    path = tmp_path / "canonical.jsonl"
    path.write_text("".join(json.dumps({"row": index} | row) + "\n" for index, row in enumerate(rows)))
    keys = recording.read_canonical_keys(path)
    return keys, recording.load_canonical_index(path, keys)


def _kto_canonical(tmp_path, pairs, desirable):
    """The canonical rows data.py writes of ``pairs`` as KTO rows, each with its desirability."""
    examples = _kto_examples(pairs, desirable)
    sequences = [preference_data.build_unpaired_sequences(example, 64, 0, min_trained=1) for example in examples]
    return _canonical(tmp_path, [row for built in sequences for row in built])


def _checks(batch, keys, index):
    rows = recording.row_digests(batch, keys)
    record = {"rank": 0, "row_digests": [rows], "label_digests": [recording.label_digests(batch, len(rows))]}
    return recording.resolve_canonical_checks([record], index)


def test_a_dpo_batch_matches_its_canonical_rows_and_judges_the_completion_mask(tmp_path):
    batch = _dpo_batch(PAIRS)
    keys, index = _canonical(tmp_path, _token_rows(batch))
    assert keys == ("input_ids",)
    checks = _checks(_dpo_batch(PAIRS), keys, index)
    assert checks["order_verification"]["canonical_rows_by_rank"] == {"0": [0, 1, 2, 3]}
    assert checks["data_verification"]["result"] == "exact match"
    assert checks["data_verification"]["rows_checked"] == 4
    shifted = batch | {"completion_mask": batch["completion_mask"].roll(1, dims=1) * batch["attention_mask"]}
    assert _checks(shifted, keys, index)["data_verification"]["label_mismatches"] > 0
    assert recording.batch_digest(shifted) != recording.batch_digest(batch), "which tokens train is content"
    assert recording.layout_digest(shifted) == recording.layout_digest(batch)
    tokens, samples = recording.count_batch(batch)
    assert tokens == sum(
        2 * len(p["prompt_input_ids"]) + len(p["chosen_input_ids"]) + len(p["rejected_input_ids"]) for p in PAIRS
    )
    assert samples == 2 * len(PAIRS), "a DPO batch row is one side of a pair"


def test_a_kto_batch_judges_its_trained_tokens_and_its_desirability(tmp_path):
    batch = _kto_batch(PAIRS, (True, False))
    keys, index = _kto_canonical(tmp_path, PAIRS, (True, False))
    assert _checks(batch, keys, index)["data_verification"]["result"] == "exact match"
    flipped = _kto_batch(PAIRS, (True, True))
    assert recording.batch_digest(flipped) != recording.batch_digest(batch), "the label is trained content"
    assert recording.layout_digest(flipped) == recording.layout_digest(batch)
    mismatches = _checks(flipped, keys, index)["data_verification"]["first_label_mismatches"]
    assert mismatches == [{"rank": 0, "micro_batch": 0, "position": 1, "row": 1}], "the canonical row holds it too"
    unlabelled = {key: value for key, value in batch.items() if key != "label"}
    assert _checks(unlabelled, keys, index)["data_verification"]["label_mismatches"] == len(PAIRS)
    assert recording.count_batch(batch) == (
        sum(len(p["prompt_input_ids"]) + len(p["chosen_input_ids"]) for p in PAIRS),
        len(PAIRS),
    )


def test_a_kto_kl_batch_judges_each_completion_mask_at_its_own_attention_mask():
    batch = _kto_kl_batch(PAIRS)
    cut = _cleared(batch, "KL_completion_mask", 0, int(batch["KL_completion_mask"][0].nonzero()[-1]))
    assert recording.batch_digest(cut) != recording.batch_digest(batch), "the KL term sums other tokens"
    assert recording.layout_digest(cut) == recording.layout_digest(batch)
    padded = _kto_kl_batch(PAIRS, pad_to_multiple_of=16)
    assert recording.batch_digest(padded) == recording.batch_digest(batch), "more padding is not other data"
    # Main rows of 7, 3 and 7 tokens and KL rows of 4, 7 and 6 pad to one width.
    same = _kto_kl_batch(
        [
            {"prompt_input_ids": [5, 6], "chosen_input_ids": [7, 8, 9, 10, 3]},
            {"prompt_input_ids": [11, 12], "chosen_input_ids": [3]},
            {"prompt_input_ids": [13, 14, 15, 16, 17], "chosen_input_ids": [18, 3]},
        ]
    )
    assert same["input_ids"].shape == same["KL_input_ids"].shape
    assert same["attention_mask"][0, 4] and not same["KL_attention_mask"][0, 4]
    assert recording.batch_digest(_cleared(same, "completion_mask", 0, 4)) != recording.batch_digest(same)
    assert same["KL_attention_mask"][1, 6] and not same["attention_mask"][1, 6]
    assert recording.batch_digest(_cleared(same, "KL_completion_mask", 1, 6)) != recording.batch_digest(same)


def test_an_smpo_batch_matches_its_canonical_rows_without_labels(tmp_path):
    keys, index = _canonical(tmp_path, PAIRS)
    assert keys == ("chosen_input_ids", "prompt_input_ids", "rejected_input_ids")
    batch = DataCollatorForSMPO(pad_token_id=0)([dict(pair) for pair in PAIRS])
    checks = _checks(batch, keys, index)
    assert checks["order_verification"]["canonical_rows_by_rank"] == {"0": [0, 1]}
    assert checks["data_verification"]["result"] == "exact match"
    swapped = dict(batch, chosen_input_ids=batch["chosen_input_ids"].flip(0))
    assert _checks(swapped, keys, index)["data_verification"]["result"] == "MISMATCH"
    tokens, samples = recording.count_batch(batch)
    assert tokens == sum(len(ids) for pair in PAIRS for ids in pair.values()), "the prompt counts once"
    assert samples == len(PAIRS)


def test_smpo_sides_padded_to_one_width_are_each_read_at_their_own_mask():
    pairs = [{"prompt_input_ids": [5], "chosen_input_ids": [8, 9, 3], "rejected_input_ids": [10, 3, 3]}]
    pairs.append({"prompt_input_ids": [6, 7], "chosen_input_ids": [11, 3], "rejected_input_ids": [12, 13, 3]})
    batch = DataCollatorForSMPO(pad_token_id=0)(pairs)
    assert batch["chosen_input_ids"].shape == batch["rejected_input_ids"].shape
    changed = batch["chosen_input_ids"].clone()
    changed[1, 2] = 99  # attended in rejected row 1, padding in chosen row 1
    assert not batch["chosen_attention_mask"][1, 2] and batch["rejected_attention_mask"][1, 2]
    assert recording.batch_digest(batch | {"chosen_input_ids": changed}) == recording.batch_digest(batch)
    changed = batch["chosen_input_ids"].clone()
    changed[0, 2] = 99
    assert recording.batch_digest(batch | {"chosen_input_ids": changed}) != recording.batch_digest(batch)


def test_a_batch_whose_rows_are_not_canonical_fails_the_data_check(tmp_path):
    keys, index = _canonical(tmp_path, _token_rows(_dpo_batch(PAIRS[:1])))
    checks = _checks(_dpo_batch(PAIRS), keys, index)
    assert checks["data_verification"]["result"] == "MISMATCH"
    # TRL stacks the chosen rows, then the rejected ones; the canonical file holds the first pair's two.
    assert checks["order_verification"]["canonical_rows_by_rank"] == {"0": [0, -1, 1, -1]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
