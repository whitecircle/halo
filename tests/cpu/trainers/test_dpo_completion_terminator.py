"""DPO trains a templated completion's tokens and nothing after them: a turn the template closes with
``<terminator>\\n`` (Qwen3.5's ``<|im_end|>\\n``) or with a role marker other than ``eos_token`` (Gemma 4's
``<turn|>\\n``) gets no second terminator, a template that writes its own BOS (LFM2) starts the prompt with one, and
gpt-oss, whose turns end on ``eos_token``, tokenizes as TRL's own path does."""

import pytest
from datasets import Dataset, IterableDataset
from transformers import GenerationConfig
from trl import DPOConfig, DPOTrainer

from halo.data.pipeline.preferences import render_preference_row
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.preference.dpo import DistributedDPOTrainer
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B_OPENAI, LFM2_24B_A2B, QWEN3_5_9B
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.common.tokenizers import load_cached_config, load_cached_tokenizer

ROWS = [
    {
        "prompt": [{"role": "user", "content": question}],
        "chosen": [{"role": "assistant", "content": answer}],
        "rejected": [{"role": "assistant", "content": wrong}],
    }
    for question, answer, wrong in (
        ("What is 2+2?", "4.", "5."),
        ("What is 2+2, written as a digit and not as a word?", "The answer is 4.", "It is 22, by concatenation."),
    )
]
COLUMNS = ["prompt_ids", "chosen_ids", "rejected_ids"]


def _rendered_rows(tokenizer) -> Dataset:
    """The rows the DPO script hands the trainer."""
    return Dataset.from_list([render_preference_row(dict(row), tokenizer) for row in ROWS])


def _policy_configs(model) -> tuple:
    """A loaded policy's config and generation config; Qwen3.5-9B ships no ``generation_config.json``, and these rows
    end on no tool-call stop only a shipped one lists."""
    config = load_cached_config(model)
    return config, GenerationConfig.from_model_config(config)


def _dpo_config(tmp_path, max_length=None) -> DPOConfig:
    return DPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to=[],
        dataset_num_proc=1,
        max_length=max_length,
        truncation_mode="keep_start",
    )


def _bare_trainer(model, tokenizer) -> DistributedDPOTrainer:
    trainer = object.__new__(DistributedDPOTrainer)
    trainer._tokenizer = tokenizer
    trainer._is_vlm = False
    # What the constructor captures off the policy before TRL prepares the splits.
    trainer._turn_end_configs = _policy_configs(model)
    return trainer


def _prepare(model, tokenizer, rows, tmp_path, max_length=None) -> Dataset:
    return _bare_trainer(model, tokenizer)._prepare_dataset(
        rows, tokenizer, _dpo_config(tmp_path, max_length), "train"
    )


def _assert_completions_end_on_one_terminator(tokenizer, terminators, rows, prepared) -> None:
    for rendered, tokenized in zip(rows, prepared, strict=True):
        for side in ("chosen", "rejected"):
            ids = tokenized[f"{side}_ids"]
            assert tokenizer.decode(ids) == rendered[side], f"{side} trains tokens the template never rendered"
            assert sum(token_id in terminators for token_id in ids) == 1, f"{side}: {tokenizer.decode(ids)!r}"


@pytest.mark.parametrize("model", [QWEN3_5_9B, GEMMA4_26B_A4B, LFM2_24B_A2B], ids=["qwen3.5", "gemma4", "lfm2"])
def test_a_completion_ends_on_the_templates_own_terminator(model, tmp_path):
    tokenizer = load_cached_tokenizer(model)
    rows = _rendered_rows(tokenizer)

    prepared = _prepare(model, tokenizer, rows, tmp_path)

    _assert_completions_end_on_one_terminator(
        tokenizer, resolve_eos_token_ids(tokenizer, *_policy_configs(model)), rows, prepared
    )


def test_a_template_that_writes_its_bos_starts_the_prompt_with_one(tmp_path):
    tokenizer = load_cached_tokenizer(LFM2_24B_A2B)
    rows = _rendered_rows(tokenizer)
    assert all(row["prompt"].startswith(tokenizer.bos_token) for row in rows), "LFM2's template no longer writes BOS"

    prepared = _prepare(LFM2_24B_A2B, tokenizer, rows, tmp_path)

    for prompt_ids in prepared["prompt_ids"]:
        assert prompt_ids[0] == tokenizer.bos_token_id
        assert prompt_ids.count(tokenizer.bos_token_id) == 1, tokenizer.decode(prompt_ids[:4])


def test_a_split_prepared_once_is_returned_as_it_is(tmp_path):
    """TRL's ``evaluate(eval_dataset=...)`` prepares the split it is handed, which may already be prepared."""
    tokenizer = load_cached_tokenizer(QWEN3_5_9B)
    trainer = _bare_trainer(QWEN3_5_9B, tokenizer)
    config = _dpo_config(tmp_path)
    prepared = trainer._prepare_dataset(_rendered_rows(tokenizer), tokenizer, config, "eval")

    again = trainer._prepare_dataset(prepared, tokenizer, config, "eval")

    assert again.column_names == prepared.column_names
    assert again.to_list() == prepared.to_list()


@pytest.mark.parametrize("fills_a_prompt", [False, True], ids=["unbounded", "keep_start-drop"])
def test_an_iterable_split_tokenizes_as_a_map_style_one(fills_a_prompt, tmp_path):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    rows = _rendered_rows(tokenizer)
    max_length = len(_prepare(GEMMA4_26B_A4B, tokenizer, rows, tmp_path)[1]["prompt_ids"]) if fills_a_prompt else None
    trainer = _bare_trainer(GEMMA4_26B_A4B, tokenizer)

    streamed = trainer._prepare_dataset(
        rows.to_iterable_dataset(), tokenizer, _dpo_config(tmp_path, max_length), "train"
    )

    assert isinstance(streamed, IterableDataset)
    streamed_rows = list(streamed)
    expected = _prepare(GEMMA4_26B_A4B, tokenizer, rows, tmp_path, max_length)
    assert [{column: row[column] for column in COLUMNS} for row in streamed_rows] == expected.select_columns(
        COLUMNS
    ).to_list()
    terminators = resolve_eos_token_ids(tokenizer, *_policy_configs(GEMMA4_26B_A4B))
    _assert_completions_end_on_one_terminator(tokenizer, terminators, rows.select(range(len(expected))), streamed_rows)


def test_the_constructor_reads_the_terminators_off_the_policy(tmp_path):
    """Gemma 4's tokenizer names ``<eos>`` and its config ``<turn|>``, which TRL's constructor tokenizes ahead of."""
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    terminators = resolve_eos_token_ids(tokenizer, *_policy_configs(GEMMA4_26B_A4B))
    rows = _rendered_rows(tokenizer)
    policy, reference = (
        tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"eos_token_id": sorted(terminators)})
        for _ in range(2)
    )

    trainer = DistributedDPOTrainer(
        model=policy,
        ref_model=reference,
        args=_dpo_config(tmp_path),
        train_dataset=rows,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
    )

    _assert_completions_end_on_one_terminator(tokenizer, terminators, rows, trainer.train_dataset)


def _trl_prepare(tokenizer, rows, tmp_path, max_length=None) -> Dataset:
    trl_stub = object.__new__(DPOTrainer)
    trl_stub._tokenizer = tokenizer
    return DPOTrainer._prepare_dataset(trl_stub, rows, tokenizer, _dpo_config(tmp_path, max_length), "train")


def test_gpt_oss_tokenizes_as_trls_own_path(tmp_path):
    tokenizer = load_cached_tokenizer(GPT_OSS_20B_OPENAI)
    rows = _rendered_rows(tokenizer)

    prepared = _prepare(GPT_OSS_20B_OPENAI, tokenizer, rows, tmp_path)

    assert (
        prepared.select_columns(COLUMNS).to_list()
        == _trl_prepare(tokenizer, rows, tmp_path).select_columns(COLUMNS).to_list()
    )


def test_a_prompt_that_fills_max_length_drops_its_row_as_trl_does(tmp_path):
    """Under ``keep_start`` the collator would cut every completion token of such a row."""
    tokenizer = load_cached_tokenizer(GPT_OSS_20B_OPENAI)
    rows = _rendered_rows(tokenizer)
    max_length = len(_prepare(GPT_OSS_20B_OPENAI, tokenizer, rows, tmp_path)[1]["prompt_ids"])

    prepared = _prepare(GPT_OSS_20B_OPENAI, tokenizer, rows, tmp_path, max_length)

    assert prepared["prompt"] == [rows[0]["prompt"]]
    assert (
        prepared.select_columns(COLUMNS).to_list()
        == _trl_prepare(tokenizer, rows, tmp_path, max_length).select_columns(COLUMNS).to_list()
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
