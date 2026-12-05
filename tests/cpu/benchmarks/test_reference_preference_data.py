"""The canonical data of the DPO, SMPO, KTO and reward rows: each pair or row as its method's collator builds it, the
rows a trainer would cut or barely train left out, the raw rows each data-parallel rank reads in canonical order, and a
byte-identical sha256 on every build."""

import hashlib
import json

import pytest
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer, GraniteConfig

import scripts.benchmarks.reference.canonical as canonical_module
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.sources.sharded_dataset import ShardedDatasetLoader
from halo.data.turn_markers import resolve_eos_token_ids
from scripts.benchmarks.reference import data, preference_data
from scripts.benchmarks.reference.canonical import (
    HALO_DIR,
    build_preprocessing_config,
    canonical_row,
    publish_selected_rows,
    recorded_sha256,
    select_rows,
)
from scripts.benchmarks.reference.rows import CANONICAL_FILE, data_dir
from tests.cpu.benchmarks.test_reference_data import (
    ASSISTANT_WORDS,
    IGNORE,
    RUN_CONFIG,
    SEQ,
    TINY_ROW,
    USER_WORDS,
    VOCAB,
    save_tiny_model,
)

# Replies long enough for the kit's floor of trained labels.
LONG = 40
LONG_SEQ = 4 * LONG


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return save_tiny_model(tmp_path_factory.mktemp("tiny-model"))


@pytest.fixture(scope="module")
def unk_eos_model_dir(tmp_path_factory):
    """The tiny model with ``<unk>`` as the tokenizer's eos, while its config still ends a turn at ``<|im_end|>``."""
    return save_tiny_model(tmp_path_factory.mktemp("unk-eos"), eos_token="<unk>")


def _reply(i: int, length: int) -> str:
    return " ".join(ASSISTANT_WORDS[(i + j) % 20] for j in range(length))


def _pairs(count: int, length: int | None = None) -> Dataset:
    """Tulu-shaped pairs: a string prompt, and chosen and rejected that repeat it as a user turn."""
    rows = []
    for i in range(count):
        prompt = " ".join(USER_WORDS[(i + j) % 20] for j in range(2 + i % 3))
        reply = [_reply(i + side, length or 3 + i % 4) for side in (0, 1)]
        chosen, rejected = (
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}] for text in reply
        )
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return Dataset.from_list(rows)


def _pair_encoder(model_dir, method: str, seq: int, min_trained: int = 1, run_config=None):
    config = build_preprocessing_config(RUN_CONFIG, str(model_dir), max_length=seq)
    tokenizer = load_tokenizer(config)
    eos = resolve_eos_token_ids(tokenizer, GraniteConfig.from_pretrained(model_dir), None)
    budget = preference_data.resolve_pair_budget(method, run_config or {"max_prompt_length": seq // 2}, seq)

    def encode(record):
        ids = preference_data.encode_pair(record, tokenizer, eos)
        return preference_data.build_pair_sequences(ids, method, budget, tokenizer.pad_token_id, min_trained)

    return encode, tokenizer


def _build(monkeypatch, model_dir, tmp_path, method: str, source: Dataset, count: int, width: int = 2, seq=LONG_SEQ):
    """One length of ``method`` through its writer, with the snapshot and the source read from ``model_dir`` and
    ``source``; returns the canonical lines and the directory."""
    monkeypatch.setattr(canonical_module, "resolve_tokenizer_snapshot", lambda row: str(model_dir))
    monkeypatch.setattr(canonical_module, "load_source", lambda dataset: source)
    monkeypatch.setattr(data, "load_source", lambda dataset: source)
    directory = data_dir(tmp_path, "tiny", seq)
    writer = data.resolve_writer(method)
    digest = writer(TINY_ROW, RUN_CONFIG, seq, directory, width, count)
    canonical = directory / CANONICAL_FILE
    assert hashlib.sha256(canonical.read_bytes()).hexdigest() == recorded_sha256(canonical) == digest
    return [json.loads(line) for line in canonical.read_text().splitlines()], directory


def _rank_rows(directory, width: int, rank: int) -> Dataset:
    halo = directory / HALO_DIR
    if width == 1:
        return load_from_disk(str(halo))["train"]
    return ShardedDatasetLoader(str(halo), rank, width).load()["train"]


def test_a_dpo_pair_is_two_sequences_trained_on_the_completion(model_dir):
    encode, tokenizer = _pair_encoder(model_dir, "dpo", SEQ)
    source = _pairs(4)
    sequences = encode(source[0])
    assert len(sequences) == 2, "TRL's DPO collator makes prompt + chosen, then prompt + rejected"
    replies = [source[0][side][-1]["content"].split() for side in ("chosen", "rejected")]
    for sequence, reply in zip(sequences, replies, strict=True):
        assert sorted(sequence) == ["input_ids", "labels"]
        trained = [label for label in sequence["labels"] if label != IGNORE]
        words = tokenizer.convert_ids_to_tokens(trained)
        assert " ".join(reply) in " ".join(words), "the reply is trained"
        assert not set(words) & set(USER_WORDS), "no prompt token is trained"
        prompt_length = sequence["labels"].index(trained[0])
        assert all(label == IGNORE for label in sequence["labels"][:prompt_length])
        assert VOCAB[source[0]["prompt"].split()[0]] in sequence["input_ids"][:prompt_length]
    assert sequences[0]["input_ids"][:prompt_length] == sequences[1]["input_ids"][:prompt_length]


def test_an_smpo_pair_is_one_row_of_prompt_chosen_and_rejected_ids(model_dir):
    encode, _ = _pair_encoder(model_dir, "smpo", SEQ)
    sequences = encode(_pairs(1)[0])
    assert len(sequences) == 1
    assert sorted(sequences[0]) == ["chosen_input_ids", "prompt_input_ids", "rejected_input_ids"]
    assert sequences[0]["chosen_input_ids"] != sequences[0]["rejected_input_ids"]


def test_a_pair_the_trainer_would_cut_or_barely_train_is_left_out(model_dir):
    record = _pairs(1)[0]
    encode, _ = _pair_encoder(model_dir, "dpo", SEQ)
    longest = max(len(sequence["input_ids"]) for sequence in encode(record))
    assert _pair_encoder(model_dir, "dpo", longest)[0](record) is not None
    assert _pair_encoder(model_dir, "dpo", longest - 1)[0](record) is None, "a pair over seq would be cut"
    completion = min(sum(label != IGNORE for label in sequence["labels"]) for sequence in encode(record))
    assert _pair_encoder(model_dir, "dpo", SEQ, min_trained=completion)[0](record) is not None
    assert _pair_encoder(model_dir, "dpo", SEQ, min_trained=completion + 1)[0](record) is None
    same = {**record, "rejected": record["chosen"]}
    assert encode(same) is None, "a pair with two equal completions trains nothing"
    smpo, _ = _pair_encoder(model_dir, "smpo", 2 * SEQ)
    prompt = len(smpo(record)[0]["prompt_input_ids"])
    assert preference_data.resolve_pair_budget("smpo", {"max_prompt_length": prompt}, 2 * SEQ)[1] == prompt
    tight = preference_data.resolve_pair_budget("smpo", {"max_prompt_length": prompt - 1}, 2 * SEQ)
    ids = preference_data.encode_pair(record, _pair_encoder(model_dir, "smpo", SEQ)[1], frozenset())
    assert preference_data.build_pair_sequences(ids, "smpo", tight, 1, min_trained=1) is None, "SMPO cuts the prompt"


def test_an_smpo_reply_over_an_explicit_completion_limit_is_left_out(model_dir):
    record = _pairs(1)[0]
    smpo, _ = _pair_encoder(model_dir, "smpo", 2 * SEQ)
    longest = max(len(smpo(record)[0][f"{side}_input_ids"]) for side in ("chosen", "rejected"))
    fits = {"max_prompt_length": SEQ // 2, "max_completion_length": longest}
    assert _pair_encoder(model_dir, "smpo", 2 * SEQ, run_config=fits)[0](record) is not None
    cut = {"max_prompt_length": SEQ // 2, "max_completion_length": longest - 1}
    assert longest < 2 * SEQ - SEQ // 2, "the reply fits max_length - max_prompt_length"
    assert _pair_encoder(model_dir, "smpo", 2 * SEQ, run_config=cut)[0](record) is None


def _pair_rows(model_dir, method: str, count: int):
    encode, _ = _pair_encoder(model_dir, method, SEQ)
    source = _pairs(count + 8)
    columns = list(preference_data.PAIR_COLUMNS)
    return select_rows(source, columns, encode, count), source.select_columns(columns).features


@pytest.mark.parametrize("method", ["dpo", "smpo"])
def test_the_pair_sha256_is_the_same_on_every_build_and_a_changed_file_is_refused(model_dir, tmp_path, method):
    digests = []
    for build in range(2):
        rows, features = _pair_rows(model_dir, method, 8)
        directory = tmp_path / f"out{build}"
        digests.append(publish_selected_rows(TINY_ROW, SEQ, directory, 2, rows, features))
        canonical = directory / CANONICAL_FILE
        assert hashlib.sha256(canonical.read_bytes()).hexdigest() == recorded_sha256(canonical) == digests[-1]
    assert digests[0] == digests[1]
    lines = [json.loads(line) for line in (tmp_path / "out0" / CANONICAL_FILE).read_text().splitlines()]
    assert [line["row"] for line in lines] == [row for row in range(8) for _ in range(2 if method == "dpo" else 1)]
    rows, features = _pair_rows(model_dir, method, 8)
    swapped = [{**row, "sequences": rows[(row["row"] + 1) % 8]["sequences"]} for row in rows]
    with pytest.raises(ValueError, match="changed since it was built"):
        publish_selected_rows(TINY_ROW, SEQ, tmp_path / "out0", 2, swapped, features)
    canonical = tmp_path / "out0" / CANONICAL_FILE
    canonical.write_bytes(canonical.read_bytes().replace(b'"row":1,', b'"row":7,', 1))
    with pytest.raises(ValueError, match="was changed or its build was cut short"):
        publish_selected_rows(TINY_ROW, SEQ, tmp_path / "out0", 2, rows, features)


@pytest.mark.parametrize("width", [1, 2, 4])
def test_each_rank_reads_its_known_raw_pairs(model_dir, tmp_path, width):
    rows, features = _pair_rows(model_dir, "dpo", 4 * width)
    publish_selected_rows(TINY_ROW, SEQ, tmp_path / "out", width, rows, features)
    assert not (tmp_path / "out" / HALO_DIR / "metadata.json").exists(), "a stamp would skip the script's render"
    for rank in range(width):
        shard = _rank_rows(tmp_path / "out", width, rank)
        assert len(shard) == 4
        for batch in (1, 2):
            for micro_batch in range(4 // batch):
                for slot in range(batch):
                    expected = rows[canonical_row(micro_batch, slot, rank, batch, width)]["source"]
                    assert shard[micro_batch * batch + slot] == expected


def test_a_source_too_small_for_the_pairs_is_refused(model_dir):
    encode, _ = _pair_encoder(model_dir, "dpo", SEQ)
    with pytest.raises(ValueError, match="runs out after 5 usable rows"):
        select_rows(_pairs(5), list(preference_data.PAIR_COLUMNS), encode, 6)


def test_a_pair_the_script_drops_as_empty_is_left_out(model_dir, tmp_path, monkeypatch):
    # A reward pair has no floor of trained tokens, so only the script's own empty-reply filter leaves this one out.
    source = _pairs(6, LONG).remove_columns("prompt").to_list()
    source[1]["rejected"][-1]["content"] = " "
    lines, directory = _build(monkeypatch, model_dir, tmp_path, "reward", Dataset.from_list(source), 4)
    taken = [source[index]["chosen"] for index in (0, 2, 3, 4)]
    assert [_rank_rows(directory, 2, rank)["chosen"] for rank in range(2)] == [taken[0::2], taken[1::2]]
    assert [line["row"] for line in lines] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_the_pair_eos_ids_follow_the_model_config(unk_eos_model_dir, tmp_path, monkeypatch):
    lines, _ = _build(monkeypatch, unk_eos_model_dir, tmp_path, "dpo", _pairs(2, LONG), 2, width=1)
    for line in lines:
        trained = [label for label in line["labels"] if label != IGNORE]
        assert VOCAB["<unk>"] not in trained, "the turn ends at the config's eos, so no tokenizer eos is appended"
        assert VOCAB["<|im_end|>"] in trained


def _unpaired(count: int, length: int = LONG) -> Dataset:
    """kto-mix-shaped rows: a user turn, an assistant completion, a desirability label."""
    rows = []
    for i in range(count):
        prompt = [{"role": "user", "content": " ".join(USER_WORDS[(i + j) % 20] for j in range(2 + i % 3))}]
        completion = [{"role": "assistant", "content": _reply(i, length)}]
        rows.append({"prompt": prompt, "completion": completion, "label": i % 3 != 0})
    return Dataset.from_list(rows)


def test_a_kto_row_is_trl_s_collated_sequence_with_its_label(model_dir, tmp_path, monkeypatch):
    lines, directory = _build(monkeypatch, model_dir, tmp_path, "kto", _unpaired(8), 4)
    assert [sorted(line) for line in lines] == [["input_ids", "label", "labels", "row"]] * 4
    assert [line["label"] for line in lines] == [False, True, True, False]
    for line in lines:
        trained = [label for label in line["labels"] if label != IGNORE]
        start = line["labels"].index(trained[0])
        assert line["labels"][start:] == line["input_ids"][start:], "the completion is trained whole"
        assert not set(trained) & {VOCAB[word] for word in USER_WORDS}, "no prompt token is trained"
    assert [_rank_rows(directory, 2, 0)["label"], _rank_rows(directory, 2, 1)["label"]] == [
        [False, True],
        [True, False],
    ]


def test_a_kto_row_whose_kl_pairing_could_be_cut_is_left_out(model_dir, tmp_path, monkeypatch):
    rows = _unpaired(6).to_list()
    rows[1]["completion"][0]["content"] = _reply(1, LONG_SEQ // 2 + 1)
    rows[2]["completion"][0]["content"] = _reply(2, 4)
    lines, directory = _build(monkeypatch, model_dir, tmp_path, "kto", Dataset.from_list(rows), 2, width=1)
    assert _rank_rows(directory, 1, 0)["completion"] == [rows[0]["completion"], rows[3]["completion"]]
    prompts = [line["labels"].index(next(t for t in line["labels"] if t != IGNORE)) for line in lines]
    completions = [len(line["input_ids"]) - prompt for line, prompt in zip(lines, prompts, strict=True)]
    assert max(prompts) + max(completions) <= LONG_SEQ, "any prompt with any completion fits max_length"


def test_a_reward_pair_is_its_chosen_then_its_rejected_sequence(model_dir, tmp_path, monkeypatch):
    pairs = _pairs(6, LONG).to_list()
    pairs[1]["chosen"][-1]["content"] = _reply(1, LONG_SEQ)
    pairs[2]["rejected"] = pairs[2]["chosen"]
    source = Dataset.from_list([{**pair, "source": "tiny"} for pair in pairs]).remove_columns("prompt")
    lines, directory = _build(monkeypatch, model_dir, tmp_path, "reward", source, 2, width=1)
    assert [sorted(line) for line in lines] == [["input_ids", "row"]] * 4
    assert _rank_rows(directory, 1, 0).column_names == ["chosen", "rejected"]
    taken = [pairs[index] for index in (0, 3)]
    assert _rank_rows(directory, 1, 0)["chosen"] == [pair["chosen"] for pair in taken]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    for line, (pair, side) in zip(
        lines, [(pair, side) for pair in taken for side in ("chosen", "rejected")], strict=False
    ):
        assert (
            line["input_ids"]
            == tokenizer.apply_chat_template(pair[side], tokenize=True, return_dict=True)["input_ids"]
        )


def test_the_kto_and_reward_sha256_is_the_same_on_every_build(model_dir, tmp_path, monkeypatch):
    for method, source in (("kto", _unpaired(8)), ("reward", _pairs(8, LONG).remove_columns("prompt"))):
        first, _ = _build(monkeypatch, model_dir, tmp_path / f"{method}-a", method, source, 4)
        second, _ = _build(monkeypatch, model_dir, tmp_path / f"{method}-b", method, source, 4)
        assert first == second


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
