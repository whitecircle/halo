#!/usr/bin/env python
"""The SFT drift probe: its metrics against full unpadded forwards, the reference's life from train begin through a
resume, and what it reads off the probe and training rows."""

import json
import logging
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import TrainerCallback
from trl import SFTConfig

from halo.callbacks import drift_probe
from halo.callbacks.drift_probe import (
    FIRST_TOKEN_FLIP,
    FIRST_TOKEN_KL,
    TASK_OPEN_RATE,
    DriftProbeCallback,
    build_drift_probe_callback,
    find_task_tokens,
    reject_unsupported_drift_probe,
)
from halo.configs.sft import SFTScriptArguments
from halo.distributed import fsdp, mesh
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.gloo import gloo_rank_results
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import (
    TINY_DENSE_FAMILY,
    TINY_UNWRAPPED_MOE_FAMILY,
    tiny_family_model,
    word_level_tokenizer,
)

WORDS = ("user", "assistant", "end", *(f"w{index}" for index in range(120)))
CHAT_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} end {% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)
NUM_PROMPTS = 11
RENDER = {
    "conversation_field": "messages",
    "system_prompt": None,
    "model_supports_system_role": True,
    "interleaved_thinking": False,
}


def _tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def _chat(*contents: str) -> list[dict]:
    return [{"role": ("user", "assistant")[turn % 2], "content": content} for turn, content in enumerate(contents)]


def _probe_file(directory: Path) -> str:
    """Prompts of one to eleven words, so every batch pads."""
    rows = [
        {"messages": _chat(" ".join(f"w{(7 * row + word) % 120}" for word in range(row + 1)), "w1 w2")}
        for row in range(NUM_PROMPTS)
    ]
    path = directory / "probe.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _train_rows(tokenizer, reply: str = "w100 w101") -> Dataset:
    ids = tokenizer(f"user w3 w4 end assistant {reply} end")["input_ids"]
    return Dataset.from_dict({"input_ids": [ids] * 16, "labels": [ids] * 16})


def _script_args(path: str | None, **overrides) -> SimpleNamespace:
    return SimpleNamespace(**(RENDER | {"drift_probe_dataset": path, "drift_probe_rows": NUM_PROMPTS} | overrides))


def _model(tokenizer, family=TINY_DENSE_FAMILY):
    torch.manual_seed(0)
    return tiny_family_model(family, tokenizer, overrides={"num_hidden_layers": 2})


class _LogRecorder(TrainerCallback):
    """Every evaluation log as the callbacks after the probe see it."""

    def __init__(self):
        self.evaluations: list[dict] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if any(key.startswith("eval_") for key in logs):
            self.evaluations.append({"step": state.global_step, **logs})

    def series(self, name: str) -> dict[int, float]:
        return {entry["step"]: entry[name] for entry in self.evaluations if name in entry}


def _trainer(
    directory,
    probe_file: str | None,
    *,
    model=None,
    resume=None,
    eval_dataset=None,
    reply: str = "w100 w101",
    rank: int = 0,
    world_size: int = 1,
    **config,
):
    tokenizer = _tokenizer()
    train_dataset = _train_rows(tokenizer, reply)
    args = SFTConfig(
        output_dir=str(directory),
        **{
            "use_cpu": True,
            "bf16": False,
            "fp16": False,
            "max_length": 64,
            "max_steps": 4,
            "per_device_train_batch_size": 2,
            "learning_rate": 1e-2,
            "lr_scheduler_type": "constant",
            "gradient_checkpointing": False,
            "use_liger_kernel": False,
            "remove_unused_columns": False,
            "dataloader_num_workers": 0,
            "eval_strategy": "steps",
            "eval_steps": 1,
            "eval_on_start": True,
            "save_strategy": "no",
            "report_to": "none",
        }
        | config,
    )
    probe = build_drift_probe_callback(
        _script_args(probe_file), args, train_dataset, tokenizer, resume_checkpoint=resume
    )
    recorder = _LogRecorder()
    trainer = DistributedSFTTrainer(
        model=_model(tokenizer) if model is None else model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=train_dataset.select(range(4)) if eval_dataset is None else eval_dataset,
        processing_class=tokenizer,
        parallelism_config=make_parallelism_config(world_size=world_size, gpus_per_node=world_size, rank=rank),
        moe_balancing="none",
        callbacks=[callback for callback in (probe, recorder) if callback is not None],
    )
    return trainer, probe, recorder


def _full_first_logprobs(model, prompt: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return model.eval()(input_ids=torch.tensor([prompt])).logits[0, -1].float().log_softmax(-1)


@pytest.mark.parametrize("family", [TINY_DENSE_FAMILY, TINY_UNWRAPPED_MOE_FAMILY], ids=["dense", "moe"])
def test_the_metrics_match_full_unpadded_forwards(tmp_path, family):
    """KL from the starting model to the current one, at the position after each prompt, on 64 tokens and the rest."""
    tokenizer = _tokenizer()
    start, moved = _model(tokenizer, family), _model(tokenizer, family)
    with torch.no_grad():
        # A random init is near uniform, where the KL reads the same in both directions.
        for model in (start, moved):
            model.get_output_embeddings().weight.mul_(20)
        for param in moved.parameters():
            param.add_(0.3 * param.std() * torch.randn_like(param))
    args = SimpleNamespace(max_length=64)
    probe = build_drift_probe_callback(
        _script_args(_probe_file(tmp_path)), args, _train_rows(tokenizer), tokenizer, resume_checkpoint=None
    )
    state = SimpleNamespace(global_step=0, log_history=[{}])
    probe.on_train_begin(None, state, None, model=start)
    # The task token the moved model opens the first prompt with, so the rate has something to count.
    first = [int(_full_first_logprobs(moved, prompt).argmax()) for prompt in probe.prompts]
    probe.task_tokens = [first[0]]
    logs = {"eval_loss": 1.0}
    probe.on_log(None, state, None, logs=logs, model=moved)

    kl, reverse_kl, flips = [], [], []
    for prompt in probe.prompts:
        p, q = _full_first_logprobs(start, prompt), _full_first_logprobs(moved, prompt)
        top = p.topk(64).indices
        rest = torch.ones_like(p, dtype=torch.bool).index_fill(0, top, False)
        p_bins = torch.cat([p[top].exp(), p[rest].exp().sum()[None]])
        q_bins = torch.cat([q[top].exp(), q[rest].exp().sum()[None]])
        kl.append((p_bins * (p_bins / q_bins).log()).sum().item())
        reverse_kl.append((q_bins * (q_bins / p_bins).log()).sum().item())
        flips.append(int(p.argmax() != q.argmax()))
    assert sum(kl) / len(kl) > 0.01 and sum(flips) > 0, "premise: the weights moved the distribution"
    assert logs[FIRST_TOKEN_KL] == pytest.approx(sum(kl) / len(kl), rel=1e-3)
    assert logs[FIRST_TOKEN_FLIP] == pytest.approx(sum(flips) / len(flips))
    assert logs[TASK_OPEN_RATE] == pytest.approx(first.count(first[0]) / len(first))


@pytest.mark.parametrize("adapters", [False, True], ids=["full", "lora"])
def test_the_drift_starts_at_zero_and_grows_with_the_updates(tmp_path, adapters):
    model = _model(_tokenizer())
    if adapters:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=64, target_modules="all-linear"))
    trainer, _, recorder = _trainer(tmp_path, _probe_file(tmp_path), model=model)
    trainer.train()
    kl, flip = recorder.series(FIRST_TOKEN_KL), recorder.series(FIRST_TOKEN_FLIP)
    assert sorted(kl) == [0, 1, 2, 3, 4]
    assert kl[0] == pytest.approx(0, abs=1e-6) and flip[0] == 0
    assert kl[1] > 1e-4 and kl[4] > kl[1]


def test_the_task_open_rate_rises_as_the_task_takes_over_the_replies(tmp_path):
    """Every training reply opens with w100."""
    trainer, probe, recorder = _trainer(tmp_path, _probe_file(tmp_path))
    trainer.train()
    assert probe.task_tokens == [trainer.processing_class.convert_tokens_to_ids("w100")]
    assert recorder.series(TASK_OPEN_RATE)[4] > recorder.series(TASK_OPEN_RATE)[0]


def test_a_step_at_learning_rate_zero_reads_no_drift(tmp_path):
    trainer, _, recorder = _trainer(tmp_path, _probe_file(tmp_path), learning_rate=0.0, max_steps=2)
    trainer.train()
    assert recorder.series(FIRST_TOKEN_KL) == pytest.approx({0: 0, 1: 0, 2: 0}, abs=1e-6)
    assert recorder.series(FIRST_TOKEN_FLIP) == {0: 0, 1: 0, 2: 0}


def test_the_probe_leaves_the_training_untouched(tmp_path):
    probed, _, recorder = _trainer(tmp_path / "probed", _probe_file(tmp_path))
    plain, _, _ = _trainer(tmp_path / "plain", None)
    probed.train()
    plain.train()
    assert recorder.series(FIRST_TOKEN_KL), "premise: the probe ran"
    for (name, with_probe), without in zip(probed.model.named_parameters(), plain.model.parameters(), strict=True):
        assert torch.equal(with_probe, without), f"the probe changed {name}"


def test_a_resume_measures_from_the_starting_model(tmp_path):
    probe_file = _probe_file(tmp_path)
    whole, _, uninterrupted = _trainer(tmp_path / "run", probe_file, save_strategy="steps", save_steps=2)
    whole.train()
    checkpoint = str(tmp_path / "run" / "checkpoint-2")

    # Other starting weights: only the checkpoint's reference can reproduce the readings.
    torch.manual_seed(1)
    other = tiny_family_model(TINY_DENSE_FAMILY, _tokenizer(), overrides={"num_hidden_layers": 2})
    resumed, probe, continued = _trainer(tmp_path / "resumed", probe_file, model=other, resume=checkpoint)
    resumed.train(resume_from_checkpoint=checkpoint)
    for name in (FIRST_TOKEN_KL, FIRST_TOKEN_FLIP, TASK_OPEN_RATE):
        expected = {step: value for step, value in uninterrupted.series(name).items() if step >= 2}
        assert continued.series(name) == pytest.approx(expected, rel=1e-4), name
    assert continued.series(FIRST_TOKEN_KL)[2] > 1e-4, "premise: the resumed weights are not the starting ones"


def test_a_resume_refuses_a_checkpoint_without_its_reference(tmp_path):
    probe_file = _probe_file(tmp_path)
    for name, probed in (("probed", probe_file), ("plain", None)):
        trainer, _, _ = _trainer(tmp_path / name, probed, save_strategy="steps", save_steps=2, max_steps=2)
        trainer.train()
    tokenizer = _tokenizer()
    config = SimpleNamespace(max_length=64)

    def resume(run: str, **overrides):
        return build_drift_probe_callback(
            _script_args(probe_file, **overrides),
            config,
            _train_rows(tokenizer),
            tokenizer,
            resume_checkpoint=str(tmp_path / run / "checkpoint-2"),
        )

    assert resume("probed").reference is not None
    with pytest.raises(ValueError, match="carries no drift reference"):
        resume("plain")
    with pytest.raises(ValueError, match="reference of other prompts"):
        resume("probed", drift_probe_rows=5)


def test_several_eval_splits_are_probed_once_per_evaluation(tmp_path):
    rows = _train_rows(_tokenizer())
    splits = {"a": rows.select(range(2)), "b": rows.select(range(2, 4))}
    trainer, _, recorder = _trainer(tmp_path, _probe_file(tmp_path), eval_dataset=splits, max_steps=2)
    trainer.train()
    assert [entry["step"] for entry in recorder.evaluations] == [0, 0, 1, 1, 2, 2], "premise: one log per split"
    assert [FIRST_TOKEN_KL in entry for entry in recorder.evaluations] == [True, False] * 3


def test_the_saved_history_holds_the_metrics(tmp_path):
    trainer, _, recorder = _trainer(tmp_path, _probe_file(tmp_path), save_strategy="steps", save_steps=2, max_steps=2)
    trainer.train()
    history = json.loads((tmp_path / "checkpoint-2" / "trainer_state.json").read_text())["log_history"]
    for name in (FIRST_TOKEN_KL, FIRST_TOKEN_FLIP, TASK_OPEN_RATE):
        assert {entry["step"]: entry[name] for entry in history if name in entry} == recorder.series(name)
    assert all("eval_loss" in entry for entry in history if FIRST_TOKEN_KL in entry)


def _two_rank_readings(rank: int, directory: str, probe_file: str) -> list[dict]:
    """An FSDP2 run on CPU, where the forward is a collective."""
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        # Each rank samples its own task rows, as on a presharded corpus.
        trainer, probe, recorder = _trainer(
            directory, probe_file, reply=("w100 w101", "w102 w103")[rank], rank=rank, world_size=2
        )
    trainer.train()
    names = (FIRST_TOKEN_KL, FIRST_TOKEN_FLIP, TASK_OPEN_RATE)
    return [{name: entry[name] for name in names} for entry in recorder.evaluations] + [{"task": probe.task_tokens}]


def test_two_ranks_log_the_same_drift(tmp_path):
    first, second = gloo_rank_results(_two_rank_readings, 2, str(tmp_path), _probe_file(tmp_path))
    assert len(first) == 6 and first[4][FIRST_TOKEN_KL] > 1e-4
    assert first == second


def _refused_resume(rank: int, probe_file: str, checkpoint: str) -> str:
    tokenizer = _tokenizer()
    with pytest.raises(RuntimeError) as refusal:
        build_drift_probe_callback(
            _script_args(probe_file),
            SimpleNamespace(max_length=64),
            _train_rows(tokenizer),
            tokenizer,
            resume_checkpoint=checkpoint,
        )
    return str(refusal.value)


def test_an_unreadable_reference_is_refused_on_every_rank(tmp_path):
    (tmp_path / "trainer_state.json").write_text('{"stateful_callbacks": {"DriftProbeCallback": {}}}')
    refusals = gloo_rank_results(_refused_resume, 2, _probe_file(tmp_path), str(tmp_path))
    assert all("Reading the drift reference" in refusal for refusal in refusals)


def test_an_empty_json_encoded_conversation_is_passed_over(tmp_path):
    path = tmp_path / "probe.jsonl"
    rows = [json.dumps(_chat("w1", "w50")), "[]"]
    path.write_text("".join(json.dumps({"messages": row}) + "\n" for row in rows))
    tokenizer = _tokenizer()
    probe = build_drift_probe_callback(
        _script_args(str(path)),
        SimpleNamespace(max_length=20),
        _train_rows(tokenizer),
        tokenizer,
        resume_checkpoint=None,
    )
    assert [tokenizer.decode(prompt) for prompt in probe.prompts] == ["user w1 end assistant"]


def test_the_probe_reads_only_the_prompts(tmp_path):
    """The closing reply is dropped, a row that ends on the user turn is kept whole, and rows with no prompt or over
    max_length are passed over."""
    rows = [
        _chat("w1", "w50"),
        _chat("w2", "w3", "w4", "w51"),
        _chat("w5"),
        [{"role": "assistant", "content": "w52"}],
        _chat(" ".join(["w6"] * 40), "w53"),
    ]
    path = tmp_path / "probe.jsonl"
    path.write_text("".join(json.dumps({"messages": row}) + "\n" for row in rows))
    tokenizer = _tokenizer()
    probe = build_drift_probe_callback(
        _script_args(str(path)),
        SimpleNamespace(max_length=20),
        _train_rows(tokenizer),
        tokenizer,
        resume_checkpoint=None,
    )
    assert sorted(tokenizer.decode(prompt) for prompt in probe.prompts) == [
        "user w1 end assistant",
        "user w2 end assistant w3 end user w4 end assistant",
        "user w5 end assistant",
    ]


def test_the_task_tokens_are_the_smallest_set_covering_ninety_percent():
    tokenizer = _tokenizer()
    opening = tokenizer("assistant")["input_ids"]
    openers = ["w10"] * 7 + ["w11"] * 2 + ["w12"]
    flat = Dataset.from_dict(
        {"input_ids": [tokenizer(f"user w1 end assistant {word} w2 end")["input_ids"] for word in openers]}
    )
    expected = tokenizer("w10 w11")["input_ids"]
    assert find_task_tokens(flat, opening) == expected
    # The same replies packed into two rows, the second cut right after a generation prompt.
    joined = [sum(flat["input_ids"][:5], []), sum(flat["input_ids"][5:], []) + opening]
    assert find_task_tokens(Dataset.from_dict({"input_ids": joined}), opening) == expected


@pytest.mark.parametrize(
    ("template", "opening"),
    [
        (CHAT_TEMPLATE, "assistant"),
        # Mistral-style: the user turn closes on a token of its own.
        (
            "{% for m in messages %}{{ m['content'] }} {{ 'user' if m['role'] == 'user' else 'end' }} {% endfor %}",
            "user",
        ),
        # Every turn closes alike, so a user turn can follow the token too.
        ("{% for m in messages %}{{ m['content'] }} end {% endfor %}", None),
    ],
    ids=["generation_prompt", "user_turn_close", "shared_turn_close"],
)
def test_a_reply_opens_after_what_the_prompt_ends_on(template, opening):
    tokenizer = _tokenizer()
    tokenizer.chat_template = template
    expected = None if opening is None else tokenizer(opening)["input_ids"]
    assert drift_probe._reply_opening_ids(tokenizer, RENDER) == expected


def test_the_task_open_rate_is_left_out_when_no_reply_follows_the_prompt(tmp_path, caplog):
    tokenizer = _tokenizer()
    rows = Dataset.from_dict({"input_ids": [tokenizer("user w1 end w100 end")["input_ids"]] * 4})
    with caplog.at_level(logging.WARNING, logger=drift_probe.__name__):
        probe = build_drift_probe_callback(
            _script_args(_probe_file(tmp_path)),
            SimpleNamespace(max_length=64),
            rows,
            tokenizer,
            resume_checkpoint=None,
        )
    assert f"{TASK_OPEN_RATE} is left out" in caplog.text
    state, model, logs = SimpleNamespace(global_step=0, log_history=[{}]), _model(tokenizer), {"eval_loss": 1.0}
    probe.on_train_begin(None, state, None, model=model)
    probe.on_log(None, state, None, logs=logs, model=model)
    assert FIRST_TOKEN_KL in logs and TASK_OPEN_RATE not in logs


def test_the_saved_reference_is_exact():
    tokenizer = _tokenizer()
    probe = DriftProbeCallback([[2, 5, 3], [2, 6, 7, 3]], [9], tokenizer)
    probe.on_train_begin(None, SimpleNamespace(global_step=0, log_history=[{}]), None, model=_model(tokenizer))
    saved = json.loads(json.dumps(probe.state()))["args"]
    restored = DriftProbeCallback(probe.prompts, saved["task_tokens"], tokenizer, saved)
    assert torch.equal(restored.reference.top_ids, probe.reference.top_ids)
    assert torch.equal(restored.reference.bin_logprobs, probe.reference.bin_logprobs)


@pytest.mark.parametrize(
    ("training", "parallelism", "reason"),
    [
        ({"eval_strategy": "no"}, {}, "eval_strategy is 'no'"),
        ({"restore_callback_states_from_checkpoint": True}, {}, "restore_callback_states_from_checkpoint"),
        ({}, {"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({}, {"context_parallel_size": 2}, "Context Parallelism"),
    ],
)
def test_a_run_the_probe_cannot_serve_is_refused(training, parallelism, reason):
    config = SimpleNamespace(
        **({"eval_strategy": "steps", "restore_callback_states_from_checkpoint": False} | training)
    )
    layout = SimpleNamespace(**({"pipeline_parallel_size": 1, "context_parallel_size": 1} | parallelism))
    with pytest.raises(ValueError, match=reason):
        reject_unsupported_drift_probe(_script_args("probe"), config, layout)
    reject_unsupported_drift_probe(_script_args(None), config, layout)


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"drift_probe_rows": 50}, "drift_probe_rows"),
        ({"drift_probe_dataset": "org/chat", "drift_probe_rows": 0}, "drift_probe_rows"),
        ({"drift_probe_dataset": " "}, "drift_probe_dataset"),
        (
            {
                "drift_probe_dataset": "org/chat",
                "token_sources": [{"name": "a", "path": "/tokens"}],
                "train_on_completions_only": False,
            },
            "drift_probe_dataset",
        ),
    ],
)
def test_the_config_refuses_a_probe_it_cannot_honor(fields, reason):
    with pytest.raises(ValueError, match=reason):
        SFTScriptArguments(**fields)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
