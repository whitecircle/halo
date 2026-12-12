"""The weight-edit trainer: seeded nudges on every LoRA B matrix, kept only when the completions' log-probability rises.

A nudge the score does not favor has to be undone bit for bit, and the stock loop never runs.
"""

import itertools
import math

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config

from halo.trainers.loop.checkpointing import CheckpointingMixin
from halo.trainers.weight_edit import trainer as weight_edit
from halo.trainers.weight_edit.trainer import WeightEditTrainer
from tests.common.tiny_models import word_level_tokenizer

_STEPS = 4
_CONVERSATIONS = [
    {"prompt": "how are you", "completion": "fine thanks"},
    {"prompt": "what is two plus two", "completion": "it is four"},
]
_WORDS = sorted({word for row in _CONVERSATIONS for text in row.values() for word in text.split()})


@pytest.fixture
def trainer(monkeypatch):
    def stock_train(*args, **kwargs):
        raise AssertionError("the stock training loop ran")

    monkeypatch.setattr(CheckpointingMixin, "train", stock_train)
    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        vocab_size=128,
    )
    model = get_peft_model(
        AutoModelForCausalLM.from_config(config),
        LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0.0),
    )
    trainer = WeightEditTrainer(
        model=model, processing_class=word_level_tokenizer(_WORDS), conversations=_CONVERSATIONS, steps=_STEPS
    )
    # Nonzero B, so an undo that subtracts the nudge rounds away from the start.
    with torch.no_grad():
        for param in trainer.lora_b.values():
            param.normal_()
    return trainer


def _snapshot(trainer):
    return {name: param.detach().clone() for name, param in trainer.lora_b.items()}


def _unchanged(trainer, start):
    return all(torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


def test_the_trainer_refuses_the_gradient_loop():
    assert WeightEditTrainer.SKIPS_GRADIENT_UPDATE is True


def test_a_score_that_never_rises_undoes_every_nudge_bit_for_bit(trainer, monkeypatch):
    start = _snapshot(trainer)
    monkeypatch.setattr(trainer, "resolve_reward", lambda: 0.0)

    result = trainer.train()

    assert len(trainer.lora_b) == 4
    assert _unchanged(trainer, start)
    assert result["kept"] == 0 and result["steps"] == _STEPS
    assert result["start_score"] == result["final_score"] == 0.0
    assert [entry["step"] for entry in result["history"]] == list(range(1, _STEPS + 1))
    assert all(
        set(entry) == {"step", "seed", "before", "after", "kept", "seconds"} and entry["kept"] is False
        for entry in result["history"]
    )


def test_an_undo_by_subtraction_would_not_restore_the_start(trainer):
    perturbation = trainer.build_perturbation(1)

    assert any(
        not torch.equal((param + perturbation[name]) - perturbation[name], param)
        for name, param in trainer.lora_b.items()
    )


def test_every_step_scores_a_landed_nudge(trainer, monkeypatch):
    start = _snapshot(trainer)
    moved = []

    def record():
        moved.append(not _unchanged(trainer, start))
        return 0.0

    monkeypatch.setattr(trainer, "resolve_reward", record)
    trainer.train()

    assert moved == [False] + [True] * _STEPS


def test_a_step_replays_its_noise(trainer):
    first, again, second = trainer.build_perturbation(1), trainer.build_perturbation(1), trainer.build_perturbation(2)

    assert first.keys() == trainer.lora_b.keys()
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert all(not torch.equal(first[name], second[name]) for name in first)
    assert all(noise.abs().max() > 0 and noise.std() < 10 * trainer.sigma for noise in first.values())


def test_the_score_is_the_completions_mean_log_probability(trainer):
    trainer.model.eval()
    tokenizer = trainer.processing_class
    total, count = 0.0, 0
    for row in _CONVERSATIONS:
        prompt = tokenizer(row["prompt"])["input_ids"]
        completion = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
        labels = torch.tensor([[-100] * len(prompt) + completion])
        with torch.no_grad():
            loss = trainer.model(input_ids=torch.tensor([prompt + completion]), labels=labels).loss.item()
        total -= loss * len(completion)
        count += len(completion)

    assert trainer.resolve_reward() == pytest.approx(total / count, rel=1e-5)


def test_the_score_reads_the_current_weights(trainer):
    trainer.model.eval()
    before = trainer.resolve_reward()

    assert trainer.resolve_reward() == before
    trainer.apply_edit({name: torch.ones_like(param) for name, param in trainer.lora_b.items()})
    assert trainer.resolve_reward() != before


def test_a_real_run_only_climbs_and_ends_on_its_final_weights_score(trainer):
    trainer.sigma = 0.5

    result = trainer.train()

    kept_scores = [entry["after"] for entry in result["history"] if entry["kept"]]
    assert result["kept"] > 0
    assert kept_scores == sorted(set(kept_scores)) and kept_scores[0] > result["start_score"]
    assert result["final_score"] == kept_scores[-1] == trainer.resolve_reward()


def test_a_rising_score_keeps_every_nudge(trainer, monkeypatch):
    start = _snapshot(trainer)
    scores = itertools.count()
    monkeypatch.setattr(trainer, "resolve_reward", lambda: float(next(scores)))

    result = trainer.train()

    assert result["kept"] == _STEPS
    assert result["final_score"] == _STEPS and result["start_score"] == 0
    assert all(not torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


def test_an_undo_restores_the_last_kept_nudge_not_the_start(trainer, monkeypatch):
    start = _snapshot(trainer)
    scored = []
    scores = iter([0.0, 1.0, 0.5])

    def record():
        scored.append(_snapshot(trainer))
        return next(scores)

    monkeypatch.setattr(trainer, "resolve_reward", record)
    trainer.steps = 2
    result = trainer.train()

    after_keep, during_undone = scored[1], scored[2]
    assert [entry["kept"] for entry in result["history"]] == [True, False]
    assert result["final_score"] == 1.0
    assert not _unchanged(trainer, start)
    assert not _unchanged(trainer, during_undone)
    assert _unchanged(trainer, after_keep)


@pytest.mark.parametrize(
    "call",
    [lambda t: t.train("checkpoint-10"), lambda t: t.train(None, "extra"), lambda t: t.train(trial=None)],
    ids=["resume", "positional", "keyword"],
)
def test_train_refuses_an_argument_it_would_ignore(trainer, call):
    with pytest.raises(NotImplementedError, match="takes no arguments"):
        call(trainer)


def test_a_non_finite_score_raises(trainer, monkeypatch):
    monkeypatch.setattr(trainer, "resolve_reward", lambda: math.nan)

    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train()


def test_a_multi_rank_run_raises(trainer, monkeypatch):
    monkeypatch.setattr(weight_edit, "is_multi_rank_run", lambda: True)

    with pytest.raises(RuntimeError, match="one process"):
        trainer.train()


def test_the_constructor_refuses_unknown_arguments(trainer):
    with pytest.raises(NotImplementedError, match="keywords"):
        WeightEditTrainer(trainer.model, conversations=[])
    with pytest.raises(NotImplementedError, match="keywords"):
        WeightEditTrainer(model=trainer.model, conversations=[], args=None)


@pytest.mark.parametrize("seed", [-1, 2**32], ids=["negative", "past-32-bits"])
def test_the_constructor_refuses_a_seed_torch_cannot_take(trainer, seed):
    with pytest.raises(ValueError, match="seed"):
        WeightEditTrainer(
            model=trainer.model, processing_class=trainer.processing_class, conversations=_CONVERSATIONS, seed=seed
        )


@pytest.mark.parametrize(
    ("drop", "conversations", "match"),
    [
        ("processing_class", _CONVERSATIONS, "processing_class="),
        (None, [], "non-empty"),
        (None, [{"prompt": "how", "completion": ""}], "at least one token"),
    ],
    ids=["no-tokenizer", "no-conversations", "empty-completion"],
)
def test_the_constructor_refuses_what_it_cannot_score(trainer, drop, conversations, match):
    kwargs = {"model": trainer.model, "processing_class": trainer.processing_class, "conversations": conversations}
    kwargs.pop(drop, None)

    with pytest.raises(ValueError, match=match):
        WeightEditTrainer(**kwargs)
