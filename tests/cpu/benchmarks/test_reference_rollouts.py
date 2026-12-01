"""The offline GRPO reference rollout set: source records mapped into offline GRPO groups, the same bytes and sha256 on
every build, the refusals (a short source, a set too small for the row, a sha256 other than the pinned one), and a set
that Halo's own loader, render, tokenization and collator turn into the batches the reference rows train."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.sources.loading import load_dataset_from_source
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.benchmarks.reference import recording, rollouts
from scripts.benchmarks.reference.canonical import BUILD_FILE, HALO_DIR, recorded_sha256
from scripts.benchmarks.reference.rows import CANONICAL_FILE, data_dir
from tests.cpu.benchmarks.test_reference_data import TEMPLATE

REPO_ROOT = Path(__file__).resolve().parents[3]
SPECIALS = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>"]
VOCAB = {
    word: index
    for index, word in enumerate(
        SPECIALS + ["user", "assistant", *(f"u{i}" for i in range(10)), *(f"a{i}" for i in range(10))]
    )
}
RESPONSES = ("a1 a2", "a3", "a4 a5 a6", "a7 a8")


def _record(responses=RESPONSES, rewards=(1.0, 2.0, 3.0, 4.0), instruction="u1 u2") -> dict:
    """A source record shaped like UltraFeedback's, with an overall score that must not be read."""
    completions = [
        {"response": response, rollouts.REWARD_FIELD: reward, "overall_score": 9.0, "model": f"m{index}"}
        for index, (response, reward) in enumerate(zip(responses, rewards, strict=True))
    ]
    return {"instruction": instruction, "completions": completions}


@pytest.fixture(scope="module")
def tokenizer():
    backend = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def test_a_record_becomes_one_group_in_source_order():
    group = rollouts.build_group(_record(rewards=(4.5, 1.0, 3.25, 2.0)))
    assert group == {
        "prompt": [{"role": "user", "content": "u1 u2"}],
        "completions": [[{"role": "assistant", "content": response}] for response in RESPONSES],
        "rewards": [4.5, 1.0, 3.25, 2.0],
    }


@pytest.mark.parametrize(
    "record",
    [
        _record(responses=RESPONSES[:3], rewards=(1.0, 2.0, 3.0)),
        _record(responses=(*RESPONSES, "a9"), rewards=(1.0, 2.0, 3.0, 4.0, 5.0)),
        _record(responses=("a1", "", "a3", "a4")),
        _record(responses=("a1", " \n", "a3", "a4")),
        _record(rewards=(1.0, None, 3.0, 4.0)),
        _record(rewards=(1.0, float("nan"), 3.0, 4.0)),
        _record(rewards=(1.0, float("inf"), 3.0, 4.0)),
        _record(rewards=(1.0, "N/A", 3.0, 4.0)),
        _record(rewards=(2.5, 2.5, 2.5, 2.5)),
        _record(rewards=(1.0, 2.0, 2.0, 3.0)),
        _record(rewards=(True, 2.0, 3.0, 4.0)),
    ],
    ids=["three", "five", "empty", "blank", "none", "nan", "inf", "text", "tied", "partly-tied", "bool"],
)
def test_a_record_without_a_group_signal_is_left_out(record):
    assert rollouts.build_group(record) is None


def test_a_group_line_has_one_encoding():
    group = rollouts.build_group(_record(responses=("a1", "é", "a3", "a4"), rewards=(1, 2, 3, 4)))
    expected = (
        '{"prompt":[{"role":"user","content":"u1 u2"}],"completions":[[{"role":"assistant","content":"a1"}],'
        '[{"role":"assistant","content":"é"}],[{"role":"assistant","content":"a3"}],'
        '[{"role":"assistant","content":"a4"}]],"rewards":[1.0,2.0,3.0,4.0]}\n'
    )
    assert rollouts.encode_group(group) == expected.encode()


def test_select_groups_keeps_source_order_and_refuses_a_short_source():
    records = [_record(instruction="u1"), _record(rewards=(1.0, 1.0, 1.0, 1.0)), _record(instruction="u2")]
    records.append(_record(instruction="u3"))
    groups = rollouts.select_groups(records, 2)
    assert [group["prompt"][0]["content"] for group in groups] == ["u1", "u2"]
    with pytest.raises(ValueError, match="holds 3 usable groups and the set needs 4"):
        rollouts.select_groups(records, 4)


def _row(groups: list[dict]) -> dict:
    """An offline GRPO row whose dataset pins the sha256 of ``groups``."""
    dataset = {"id": "org/feedback", "revision": "abc", "file": "set.jsonl", "groups": len(groups)}
    return {
        "id": "tiny",
        "model": {"id": "org/model", "revision": "m"},
        "dataset": {**dataset, "sha256": rollouts.rollout_sha256(groups)},
    }


def _write(tmp_path: Path, monkeypatch, records: list[dict], groups: int, count: int = 4, sha256: str | None = None):
    """The set of the first ``groups`` groups of ``records`` through the writer; returns its directory and sha256."""
    monkeypatch.setattr(rollouts, "read_source", lambda dataset: iter(records))
    row = _row(rollouts.select_groups(records, groups))
    if sha256 is not None:
        row["dataset"]["sha256"] = sha256
    directory = data_dir(tmp_path, row["id"], 6144)
    return directory, rollouts.write_grpo_offline_length(row, {}, 6144, directory, 8, count)


def test_a_build_gives_the_same_bytes_and_records_their_sha256(tmp_path, monkeypatch):
    records = [_record(instruction="u1"), _record(rewards=(1.0, 1.0, 2.0, 3.0)), _record(instruction="u2 u3")]
    first, digest = _write(tmp_path / "a", monkeypatch, records, 2)
    second, again = _write(tmp_path / "b", monkeypatch, records, 2)
    canonical = first / CANONICAL_FILE
    assert again == digest == hashlib.sha256(canonical.read_bytes()).hexdigest() == recorded_sha256(canonical)
    assert canonical.read_bytes() == (second / CANONICAL_FILE).read_bytes()
    groups = rollouts.select_groups(records, 2)
    assert [json.loads(line) for line in canonical.read_text().splitlines()] == groups
    assert json.loads((first / BUILD_FILE).read_text())["rows"] == 2 * rollouts.GROUP_SIZE
    assert not (first / HALO_DIR).exists(), "the launch reads canonical.jsonl itself"
    # A second build onto a complete set keeps it.
    assert _write(tmp_path / "a", monkeypatch, records, 2)[1] == digest
    assert not list(first.parent.glob("**/*.partial"))


def test_a_set_too_small_or_other_than_the_pinned_one_is_refused(tmp_path, monkeypatch):
    records = [_record(instruction="u1"), _record(instruction="u2")]
    with pytest.raises(ValueError, match="trains 9 completions and its set holds 2 groups of 4"):
        _write(tmp_path, monkeypatch, records, 2, count=9)
    with pytest.raises(ValueError, match="pins " + "0" * 64):
        _write(tmp_path, monkeypatch, records, 2, sha256="0" * 64)
    assert not (tmp_path / "data").exists(), "a refused build writes nothing"
    directory, _ = _write(tmp_path, monkeypatch, records, 2)
    with pytest.raises(ValueError, match="changed since it was built"):
        _write(tmp_path, monkeypatch, [_record(instruction="u3"), _record(instruction="u2")], 2)
    (directory / "canonical.jsonl.sha256").unlink()
    with pytest.raises(ValueError, match="build was cut short"):
        _write(tmp_path, monkeypatch, records, 2)


def _collated_group(directory: Path, tokenizer) -> dict:
    """The first group of the set in ``directory`` as the trainer collates it: Halo's loader on ``canonical.jsonl``,
    which the launch reads as its dataset, the offline GRPO script's render, Halo's tokenization with the recipes'
    advantage method, and the collator, all four rows in one batch."""
    render = runpy.run_path(str(REPO_ROOT / "scripts/training/grpo/offline.py"))["render_offline_grpo_row"]
    train = load_dataset_from_source(str(directory / CANONICAL_FILE))["train"].select(range(1))
    rendered = [render(dict(row), tokenizer, None, None) for row in train]
    columns = tokenize_offline_grpo_rows(
        {key: [row[key] for row in rendered] for key in ("prompt", "completions", "rewards")},
        list(range(len(rendered))),
        processing_class=tokenizer,
        max_prompt_length=512,
        max_completion_length=6144,
        advantage_method="quantile_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=frozenset({tokenizer.eos_token_id}),
    )
    rows = [{key: values[index] for key, values in columns.items()} for index in range(rollouts.GROUP_SIZE)]
    return OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)(rows)


def test_halo_trains_the_set_with_advantages_from_its_rewards(tmp_path, monkeypatch, tokenizer):
    rewards = (1.0, 4.0, 2.0, 3.0)
    directory, _ = _write(tmp_path, monkeypatch, [_record(rewards=rewards), _record(instruction="u3")], 2)
    batch = _collated_group(directory, tokenizer)

    advantages = batch["advantage"].tolist()
    assert sorted(range(4), key=advantages.__getitem__) == sorted(range(4), key=rewards.__getitem__)
    assert batch["group_size"].tolist() == [rollouts.GROUP_SIZE] * 4
    # Each row is the rendered prompt (<|im_start|> user u1 u2 <|im_end|>) and one rendered response
    # (<|im_start|> assistant ... <|im_end|>): the tokens and samples recording.py judges the rate by.
    completion_tokens = [len(response.split()) + 3 for response in RESPONSES]
    assert batch["prompt_attention_mask"].sum(dim=1).tolist() == [5] * 4
    assert batch["completion_attention_mask"].sum(dim=1).tolist() == completion_tokens
    assert recording.count_batch(batch) == (4 * 5 + sum(completion_tokens), 4)


def test_the_batch_digest_follows_the_rewards(tmp_path, monkeypatch, tokenizer):
    digests = []
    for rewards in ((1.0, 4.0, 2.0, 3.0), (4.0, 1.0, 2.0, 3.0)):
        directory, _ = _write(tmp_path / f"{rewards[0]}", monkeypatch, [_record(rewards=rewards)], 1)
        digests.append(recording.batch_digest(_collated_group(directory, tokenizer)))
    assert digests[0] != digests[1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
