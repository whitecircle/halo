"""The weight-edit trainer: seeded nudges on every LoRA B matrix, kept only when the score rises.

A nudge the score does not favor has to be undone bit for bit, and the stock loop never runs.
Scripted scores use a stand-in module; a real log-probability stays on the tiny Qwen3 model.
"""

import hashlib
import itertools
import json
import math
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, Qwen3Config

from halo.trainers.loop.checkpointing import CheckpointingMixin
from halo.trainers.weight_edit import trainer as weight_edit
from halo.trainers.weight_edit.trainer import ADAPTER_FILENAME, STATE_FILENAME, WeightEditTrainer, hash_rows
from tests.common.tiny_models import word_level_tokenizer

_STEPS = 4
_CONVERSATIONS = [
    {"prompt": "how are you", "completion": "fine thanks"},
    {"prompt": "what is two plus two", "completion": "it is four"},
]
_WORDS = sorted({word for row in _CONVERSATIONS for text in row.values() for word in text.split()})


class _LoraBStandIn(torch.nn.Module):
    """Four LoRA B matrices on CPU, named like ``lora_B.default.weight``."""

    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.lora_B = torch.nn.ModuleDict(
            {
                name: torch.nn.ParameterDict({"weight": torch.nn.Parameter(torch.empty(8, 32, dtype=dtype))})
                for name in ("default", "q", "v", "o")
            }
        )

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        save_file({name: param.detach().cpu() for name, param in self.named_parameters()}, path / ADAPTER_FILENAME)


def _block_stock_train(monkeypatch):
    def stock_train(*args, **kwargs):
        raise AssertionError("the stock training loop ran")

    monkeypatch.setattr(CheckpointingMixin, "train", stock_train)


def _snapshot(trainer):
    return {name: param.detach().clone() for name, param in trainer.lora_b.items()}


def _unchanged(trainer, start):
    return all(torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


class _ScriptedWeightEdit(WeightEditTrainer):
    """Returns the next scripted score and records the B matrices it scored."""

    def __init__(self, scores, **kwargs):
        super().__init__(**kwargs)
        self._scores = iter(scores)
        self.weights_at_score = []

    def resolve_reward(self):
        self.weights_at_score.append(_snapshot(self))
        return next(self._scores)


def _scripted(stand_in, scores, **overrides):
    kwargs = {"model": stand_in.model, "steps": stand_in.steps, "sigma": stand_in.sigma, "seed": stand_in.seed}
    kwargs.update(overrides)
    return _ScriptedWeightEdit(scores, **kwargs)


@pytest.fixture
def trainer(monkeypatch):
    _block_stock_train(monkeypatch)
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
    # PEFT zeros LoRA B; the climbing run nudges a nonzero draw.
    with torch.no_grad():
        for param in trainer.lora_b.values():
            param.normal_()
    return trainer


@pytest.fixture
def stand_in(monkeypatch):
    _block_stock_train(monkeypatch)
    torch.manual_seed(0)
    module = _LoraBStandIn()
    # Nonzero B, so an undo that subtracts the nudge rounds away from the start.
    with torch.no_grad():
        for param in module.parameters():
            param.normal_()
    return WeightEditTrainer(model=module, steps=_STEPS)


def test_the_trainer_refuses_the_gradient_loop():
    assert WeightEditTrainer.SKIPS_GRADIENT_UPDATE is True


def test_a_score_that_never_rises_undoes_every_nudge_bit_for_bit(stand_in):
    trainer = _scripted(stand_in, itertools.repeat(0.0))
    start = _snapshot(trainer)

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


def test_an_undo_by_subtraction_would_not_restore_the_start(stand_in):
    perturbation = stand_in.build_perturbation(1)

    assert any(
        not torch.equal((param + perturbation[name]) - perturbation[name], param)
        for name, param in stand_in.lora_b.items()
    )


def test_every_step_scores_a_landed_nudge(stand_in):
    trainer = _scripted(stand_in, itertools.repeat(0.0))
    start = _snapshot(trainer)
    trainer.train()
    moved = [not all(torch.equal(shot[name], start[name]) for name in start) for shot in trainer.weights_at_score]

    assert moved == [False] + [True] * _STEPS


def test_a_step_replays_its_noise(stand_in):
    first, again, second = (
        stand_in.build_perturbation(1),
        stand_in.build_perturbation(1),
        stand_in.build_perturbation(2),
    )

    assert first.keys() == stand_in.lora_b.keys()
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert all(not torch.equal(first[name], second[name]) for name in first)
    assert all(noise.abs().max() > 0 and noise.std() < 10 * stand_in.sigma for noise in first.values())


def test_resolve_reward_raises_when_no_conversation_was_tokenized(stand_in):
    with pytest.raises(RuntimeError, match="tokenized"):
        stand_in.resolve_reward()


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


def test_a_rising_score_keeps_every_nudge(stand_in):
    trainer = _scripted(stand_in, itertools.count())
    start = _snapshot(trainer)

    result = trainer.train()

    assert result["kept"] == _STEPS
    assert result["final_score"] == _STEPS and result["start_score"] == 0
    assert all(not torch.equal(param, start[name]) for name, param in trainer.lora_b.items())


def test_an_undo_restores_the_last_kept_nudge_not_the_start(stand_in):
    trainer = _scripted(stand_in, (0.0, 1.0, 0.5), steps=2)
    start = _snapshot(trainer)
    result = trainer.train()

    after_keep, during_undone = trainer.weights_at_score[1], trainer.weights_at_score[2]
    assert [entry["kept"] for entry in result["history"]] == [True, False]
    assert result["final_score"] == 1.0
    assert not _unchanged(trainer, start)
    assert not _unchanged(trainer, during_undone)
    assert _unchanged(trainer, after_keep)


def test_bf16_noise_that_rounds_to_nothing_is_not_kept(monkeypatch):
    _block_stock_train(monkeypatch)
    module = _LoraBStandIn(torch.bfloat16)
    # The bf16 gap here is far wider than the default sigma, so every nudge rounds away.
    with torch.no_grad():
        for param in module.parameters():
            param.fill_(2.0**120)
    trainer = _ScriptedWeightEdit((0.0, 0.0), model=module, steps=1)
    start = _snapshot(trainer)
    perturbation = trainer.build_perturbation(1)

    assert all(param.dtype == torch.bfloat16 for param in trainer.lora_b.values())
    assert all(noise.abs().max() > 0 for noise in perturbation.values())
    assert all(torch.equal(param + perturbation[name], param) for name, param in trainer.lora_b.items())

    result = trainer.train()

    assert [entry["kept"] for entry in result["history"]] == [False]
    assert _unchanged(trainer, start)


@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.train(resume_from_checkpoint=True),
        lambda t: t.train(None, "extra"),
        lambda t: t.train(trial=None),
    ],
    ids=["resume-true", "positional", "keyword"],
)
def test_train_refuses_an_argument_it_would_ignore(stand_in, call):
    with pytest.raises(NotImplementedError, match="takes no arguments"):
        call(stand_in)


def test_a_non_finite_score_raises(stand_in):
    trainer = _scripted(stand_in, (math.nan,))

    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train()


def test_a_multi_rank_run_raises(stand_in, monkeypatch):
    monkeypatch.setattr(weight_edit, "is_multi_rank_run", lambda: True)

    with pytest.raises(RuntimeError, match="one process"):
        stand_in.train()


def test_the_constructor_refuses_unknown_arguments(stand_in):
    with pytest.raises(NotImplementedError, match="keywords"):
        WeightEditTrainer(stand_in.model, conversations=[])
    with pytest.raises(NotImplementedError, match="keywords"):
        WeightEditTrainer(model=stand_in.model, conversations=[], args=None)


@pytest.mark.parametrize("seed", [-1, 2**32], ids=["negative", "past-32-bits"])
def test_the_constructor_refuses_a_seed_torch_cannot_take(stand_in, seed):
    with pytest.raises(ValueError, match="seed"):
        WeightEditTrainer(model=stand_in.model, seed=seed)


@pytest.mark.parametrize(
    ("drop", "conversations", "match"),
    [
        ("processing_class", _CONVERSATIONS, "processing_class="),
        (None, [], "non-empty"),
        (None, [{"prompt": "how", "completion": ""}], "at least one token"),
    ],
    ids=["no-tokenizer", "no-conversations", "empty-completion"],
)
def test_the_constructor_refuses_what_it_cannot_score(stand_in, drop, conversations, match):
    kwargs = {
        "model": stand_in.model,
        "processing_class": word_level_tokenizer(_WORDS),
        "conversations": conversations,
    }
    kwargs.pop(drop, None)

    with pytest.raises(ValueError, match=match):
        WeightEditTrainer(**kwargs)


def test_the_batched_score_is_the_token_weighted_mean(trainer):
    """Two conversations of different lengths. A mean of per-row means, or a pad token in the mean, disagrees."""
    lengths = [row.numel() - prompt_length for row, prompt_length in trainer.scored_rows]
    assert len(lengths) >= 2 and min(lengths) != max(lengths)
    saved = list(trainer.scored_rows)
    means = []
    for row in saved:
        trainer.scored_rows = [row]
        means.append(trainer.resolve_reward())
    trainer.scored_rows = saved
    weighted = sum(mean * length for mean, length in zip(means, lengths, strict=True)) / sum(lengths)
    assert weighted != pytest.approx(sum(means) / len(means))

    masks = []
    inner = trainer.model.forward

    def forward(*args, **kwargs):
        masks.append(kwargs.get("attention_mask"))
        return inner(*args, **kwargs)

    trainer.model.forward = forward
    try:
        batched = trainer.resolve_reward()
    finally:
        trainer.model.forward = inner

    assert len(masks) == 1 and masks[0] is not None and int((masks[0] == 0).sum()) > 0
    assert batched == pytest.approx(weighted)


def test_a_falling_held_out_score_does_not_undo_a_rising_nudge(stand_in, monkeypatch):
    trainer = _scripted(stand_in, itertools.count())
    trainer.held_out_rows = [object()]
    values = []

    def falling():
        values.append(-float(len(values) + 1))
        return values[-1]

    monkeypatch.setattr(trainer, "_held_out_score", falling)
    result = trainer.train()

    assert result["kept"] == _STEPS
    assert result["held_out"] == values[-1]
    assert [entry["held_out"] for entry in result["history"]] == values[1:]
    assert all(entry["after"] > entry["before"] > entry["held_out"] for entry in result["history"])


def test_held_out_rows_are_scored_on_the_model_device(trainer):
    held = WeightEditTrainer(
        model=trainer.model,
        processing_class=trainer.processing_class,
        conversations=_CONVERSATIONS,
        held_out=[{"prompt": "name a city", "completion": "paris"}],
        dataset="rows.jsonl",
        steps=1,
        output_dir=None,
    )
    row, _prompt_length = held.held_out_rows[0]
    assert row.device == next(held.model.parameters()).device
    assert held.resolve_reward() == trainer.resolve_reward()
    before = held._held_out_score()
    held.apply_edit({name: torch.ones_like(param) for name, param in held.lora_b.items()})
    assert held._held_out_score() != before


def test_the_state_file_records_the_device_image_and_dataset(trainer, tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_IMAGE", "hopper-1.3.0")
    trainer.dataset = "rows.jsonl"
    trainer.output_dir = str(tmp_path)
    trainer.steps = 1
    trainer.train()
    state = json.loads((tmp_path / STATE_FILENAME).read_text())

    assert state["device"] == str(next(trainer.model.parameters()).device)
    assert state["image"] == "hopper-1.3.0"
    assert state["dataset"] == "rows.jsonl"
    assert state["held_out"] is None
    assert state["model_revision"] is None
    assert state["gpu_name"] == "cpu"
    assert state["rows_hash"] == hash_rows(trainer.conversations, trainer.held_out)


def test_the_state_file_records_a_revision_and_the_row_hash(trainer, tmp_path):
    trainer.model_revision = "c1899de289a04d12100db370d81485cdf75e47ca"
    trainer.output_dir = str(tmp_path)
    trainer.steps = 1
    trainer.train()
    state = json.loads((tmp_path / STATE_FILENAME).read_text())
    payload = json.dumps(
        {"train": trainer.conversations, "held_out": trainer.held_out},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    assert state["model_revision"] == trainer.model_revision
    assert state["rows_hash"] == hashlib.sha256(payload.encode()).hexdigest()
    assert state["gpu_name"] == (
        torch.cuda.get_device_name(next(trainer.model.parameters()).device)
        if next(trainer.model.parameters()).is_cuda
        else "cpu"
    )


def test_resume_refuses_a_different_row_hash(trainer, tmp_path):
    trainer.output_dir = str(tmp_path)
    trainer.steps = 1
    trainer.train()
    trainer.conversations = [{"prompt": "other", "completion": "row"}]

    with pytest.raises(ValueError, match="rows_hash"):
        trainer.train(resume_from_checkpoint=str(tmp_path))


def test_a_saved_adapter_reloads_the_same_b_matrices(trainer, tmp_path):
    trainer.output_dir = str(tmp_path)
    trainer.sigma = 0.5
    trainer.steps = 2

    result = trainer.train()

    state_path = tmp_path / STATE_FILENAME
    adapter_path = tmp_path / ADAPTER_FILENAME
    assert adapter_path.is_file() and state_path.is_file()
    state = json.loads(state_path.read_text())
    assert state["next_step"] == 3
    assert state["seed"] == trainer.seed and state["sigma"] == trainer.sigma
    assert state["score"] == result["final_score"]
    assert state["history"] == json.loads(json.dumps(result["history"]))
    base = AutoModelForCausalLM.from_config(trainer.model.config)
    loaded = PeftModel.from_pretrained(base, tmp_path)
    loaded_b = {name: param for name, param in loaded.named_parameters() if "lora_B" in name}
    assert loaded_b.keys() == trainer.lora_b.keys()
    assert all(torch.equal(param, loaded_b[name]) for name, param in trainer.lora_b.items())


def test_resume_refuses_a_state_file_without_the_adapter(trainer, tmp_path):
    trainer.output_dir = str(tmp_path)
    trainer.steps = 1
    trainer.train()
    (tmp_path / ADAPTER_FILENAME).unlink()

    with pytest.raises(FileNotFoundError, match=ADAPTER_FILENAME):
        trainer.train(resume_from_checkpoint=str(tmp_path))


def test_resume_refuses_a_directory_without_the_state_file(stand_in, tmp_path):
    with pytest.raises(FileNotFoundError, match=STATE_FILENAME):
        stand_in.train(resume_from_checkpoint=str(tmp_path))


def _copy_weights(source, destination):
    with torch.no_grad():
        for name, param in destination.named_parameters():
            param.copy_(source[name])


def test_resume_continues_the_seed_stream_and_matches_one_run(monkeypatch, tmp_path, caplog):
    _block_stock_train(monkeypatch)
    torch.manual_seed(0)
    origin = _LoraBStandIn()
    with torch.no_grad():
        for param in origin.parameters():
            param.normal_()
    initial = {name: param.detach().clone() for name, param in origin.named_parameters()}
    scores = [0.0, 1.0, 0.0, 2.0, 3.0]

    def module():
        made = _LoraBStandIn()
        _copy_weights(initial, made)
        return made

    first = _ScriptedWeightEdit(scores[:3], model=module(), steps=2, output_dir=str(tmp_path))
    first.train()
    state = json.loads((tmp_path / STATE_FILENAME).read_text())
    assert state["next_step"] == 3 and state["score"] == 1.0
    assert [entry["kept"] for entry in state["history"]] == [True, False]

    resumed_module = module()
    _copy_weights(load_file(tmp_path / ADAPTER_FILENAME), resumed_module)

    class _Drawn(_ScriptedWeightEdit):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.drawn = []

        def build_perturbation(self, step):
            noise = super().build_perturbation(step)
            self.drawn.append((step, {name: tensor.clone() for name, tensor in noise.items()}))
            return noise

    resumed = _Drawn(scores[3:], model=resumed_module, steps=4, output_dir=str(tmp_path))
    resumed.build_perturbation(3)
    (_step, reference) = resumed.drawn[0]
    resumed.drawn.clear()
    with caplog.at_level("INFO"):
        resumed_result = resumed.train(resume_from_checkpoint=str(tmp_path))
    assert resumed_result["kept"] == 2 and resumed_result["steps"] == 2
    assert "kept 2/2" in caplog.text
    combined = json.loads((tmp_path / STATE_FILENAME).read_text())
    assert [entry["kept"] for entry in combined["history"]] == [True, False, True, True]
    step, noise = resumed.drawn[0]
    assert step == 3
    assert all(torch.equal(noise[name], reference[name]) for name in reference)

    uninterrupted = _ScriptedWeightEdit(scores, model=module(), steps=4)
    uninterrupted.train()
    assert all(torch.equal(resumed.lora_b[name], uninterrupted.lora_b[name]) for name in resumed.lora_b)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
