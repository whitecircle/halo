"""TRL parity golden: what Halo's TRL-based trainers do where TRL does the work. Config defaults, prepared rows, batches,
losses with gradient probes, logs, row order and scored GRPO rounds, each recorded from a real trainer
(:mod:`tests.common.trl_trainers`), so a trainer that replaces TRL is held to the same file."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import get_type_hints

import torch
from datasets import Dataset
from transformers import TrainingArguments
from trl import ModelConfig

from halo.data.pipeline.coordinated_map import coordinated_pack
from tests.common.goldens import regen_main
from tests.common.trl_trainers import (
    ARMS,
    PAIRS,
    Arm,
    Run,
    image_pairs,
    message_pairs,
    moe_model,
    partial_reward,
    recording,
    train_recorded,
    unpaired,
    vision_arm,
)

GOLDEN_PATH = Path(__file__).with_suffix(".json")

# How far a float may move relative to the golden. Between torch's AVX-512, AVX2 and scalar kernels a float64 row keeps
# every digit written. Transformers' causal-LM loss, TRL's metrics and its alpha divergence compute in float32, which
# moves by about 1e-6, and the router aux loss runs on a float32 MoE, which moves by about 4e-5.
DOUBLE, SINGLE, MOE = 1e-8, 1e-5, 1e-3
SIGNIFICANT_DIGITS = 10

CONFIGS = {method: arm.config for method, arm in ARMS.items()} | {"model": ModelConfig}
# Logged off the clock, or off Halo's own FLOPs estimate: the golden holds the key and no value.
_UNPINNED_LOG_KEYS = ("runtime", "per_second", "preparation_time", "step_time", "total_flos")


def _run(method: str, **fields) -> Run:
    return Run(ARMS[method], fields)


def _dpo(loss_type: str | list[str] = "sigmoid", **fields) -> Run:
    """At four pairs, where the sorts of the aot losses reorder them."""
    return _run("dpo", per_device_train_batch_size=4, loss_type=loss_type, **fields)


def _kto(loss_type: str = "kto", **fields) -> Run:
    """At eight rows, both replies of every pair."""
    return _run("kto", per_device_train_batch_size=8, loss_type=loss_type, **fields)


def _grpo(loss_type: str = "dapo", **fields) -> Run:
    """Over two micro-batches of one round each: at one, a loss that drops its normalizer reads the same."""
    fields = {"gradient_accumulation_steps": 2, "steps_per_generation": 1, "loss_type": loss_type, **fields}
    return Run(ARMS["grpo"], fields, scored_rounds=True)


def _on_moe(run: Run) -> Run:
    # Float32, as the aux loss rejects float64 router logits.
    return replace(run, arm=replace(run.arm, policy=moe_model), dtype=torch.float32)


_JOINED = [
    {"chosen": pair["prompt"] + pair["chosen"], "rejected": pair["prompt"] + pair["rejected"]}
    for pair in message_pairs()
]
_TEXT = [{"prompt": prompt, "chosen": f" {chosen}", "rejected": f" {rejected}"} for prompt, chosen, rejected in PAIRS]
# The columns TRL hands the chat template from each row, the tools as JSON text.
_TEMPLATE_COLUMNS = {"tools": '[{"name": "sum"}]', "chat_template_kwargs": {"effort": "seven"}}
_TEMPLATED = [pair | _TEMPLATE_COLUMNS for pair in message_pairs()]
# DPO's text pairs are left out, as Halo tokenizes them itself. Each method's length limit is met exactly by one row
# that stays or goes on it: a DPO or KTO prompt that fills it is dropped, and a reward pair stays with either side on it.
# KTO's batch of three tells its rotation's direction.
ROWS = {
    "dpo: messages": _run("dpo", max_length=10),
    "dpo: joined": Run(ARMS["dpo"], rows=_JOINED),
    "dpo: template columns": Run(ARMS["dpo"], rows=_TEMPLATED),
    "kto: messages": _run("kto", max_length=10, per_device_train_batch_size=3),
    "kto: unpaired": Run(ARMS["kto"], rows=unpaired(message_pairs())),
    "kto: text": Run(ARMS["kto"], rows=_TEXT),
    "kto: template columns": Run(ARMS["kto"], rows=_TEMPLATED),
    "reward: messages": _run("reward", max_length=11),
    "reward: joined": Run(ARMS["reward"], rows=_JOINED),
    "reward: text": Run(ARMS["reward"], rows=_TEXT),
    "reward: template columns": Run(ARMS["reward"], rows=_TEMPLATED),
}
PACKING_STRATEGIES = ("bfd", "bfd_split", "wrapped")

BATCHES = {
    "sft: default": _run("sft"),
    "dpo: default": _run("dpo"),
    "dpo: keep_start": _run("dpo", max_length=10),
    "dpo: keep_end": _run("dpo", max_length=10, truncation_mode="keep_end"),
    "dpo: pad_to_multiple_of": _run("dpo", pad_to_multiple_of=8),
    "dpo: images": Run(vision_arm("dpo", image_pairs)),
    "kto: default": _run("kto"),
    "kto: keep_start": _run("kto", max_length=10, per_device_train_batch_size=4),
    "kto: pad_to_multiple_of": _run("kto", pad_to_multiple_of=8),
    "kto: images": Run(vision_arm("kto", lambda: unpaired(image_pairs()))),
    "reward: default": _run("reward"),
    "reward: pad_to_multiple_of": _run("reward", pad_to_multiple_of=8),
}

LOSSES = {
    "sft: nll": _run("sft"),
    "sft: dft": _run("sft", loss_type="dft"),
    "sft: accumulated": _run("sft", gradient_accumulation_steps=2),
    "sft: router_aux": _on_moe(_run("sft")),
    "dpo: sigmoid": _dpo(),
    # At this beta one pair is past the hinge.
    "dpo: hinge": _dpo("hinge", beta=5.0),
    "dpo: ipo": _dpo("ipo"),
    "dpo: exo_pair": _dpo("exo_pair", label_smoothing=1e-3),
    "dpo: nca_pair": _dpo("nca_pair"),
    "dpo: robust": _dpo("robust", label_smoothing=0.1),
    "dpo: bco_pair": _dpo("bco_pair"),
    "dpo: sppo_hard": _dpo("sppo_hard"),
    "dpo: aot": _dpo("aot", label_smoothing=0.1),
    "dpo: aot_unpaired": _dpo("aot_unpaired", label_smoothing=0.1),
    "dpo: apo_zero": _dpo("apo_zero"),
    "dpo: apo_down": _dpo("apo_down"),
    "dpo: discopop": _dpo("discopop"),
    "dpo: sft": _dpo("sft"),
    "dpo: sigmoid_norm": _dpo("sigmoid_norm"),
    "dpo: loss_weights": _dpo(["sigmoid", "sft"], loss_weights=[1.0, 0.5]),
    "dpo: forward_kl": _dpo(f_divergence_type="forward_kl"),
    "dpo: js_divergence": _dpo(f_divergence_type="js_divergence"),
    # TRL looks its clamp up by dtype and holds none for float64.
    "dpo: alpha_divergence": replace(_dpo(f_divergence_type="alpha_divergence"), dtype=torch.float32),
    "dpo: ld_alpha": _dpo(ld_alpha=0.5),
    "dpo: use_weighting": _dpo(use_weighting=True),
    # The reference pass before training shapes ld_alpha itself; the beta sets the row apart from the one above.
    "dpo: precompute_ref_log_probs": _dpo(precompute_ref_log_probs=True, ld_alpha=0.5, beta=0.2),
    "dpo: accumulated": _run("dpo", gradient_accumulation_steps=2),
    "dpo: router_aux": _on_moe(_dpo()),
    "kto: kto": _kto(),
    "kto: apo_zero_unpaired": _kto("apo_zero_unpaired"),
    "kto: weights": _kto(desirable_weight=1.5, undesirable_weight=0.5),
    "kto: precompute_ref_log_probs": _kto(precompute_ref_log_probs=True, beta=0.2),
    "kto: accumulated": _run("kto", gradient_accumulation_steps=2, per_device_train_batch_size=4),
    "kto: router_aux": _on_moe(_kto()),
    "reward: bradley_terry": _run("reward"),
    "reward: margin": Run(
        ARMS["reward"],
        rows=[pair | {"margin": margin} for pair, margin in zip(message_pairs(), (0.5, 1.0, 0.25, 2.0), strict=True)],
    ),
    "reward: center_rewards_coefficient": _run("reward", center_rewards_coefficient=0.01),
    "reward: accumulated": _run("reward", gradient_accumulation_steps=2),
    "grpo: grpo": _grpo("grpo"),
    "grpo: bnpo": _grpo("bnpo"),
    "grpo: dr_grpo": _grpo("dr_grpo"),
    "grpo: dapo": _grpo(),
    "grpo: luspo": _grpo("luspo", importance_sampling_level="sequence"),
    # Its bound is on the ratio itself: the default, epsilon's 0.2, is below every ratio here and would replace them all.
    "grpo: cispo": _grpo("cispo", epsilon_high=1.2),
    "grpo: sapo": _grpo("sapo"),
    # Its weights read a per-token ratio, which the default sequence-level correction is refused for.
    "grpo: vespo": _grpo("vespo", vllm_importance_sampling_mode="token_truncate"),
    "grpo: importance_sampling_level": _grpo("grpo", importance_sampling_level="sequence"),
    "grpo: beta": _grpo(beta=0.1),
    "grpo: use_bias_correction_kl": _grpo(beta=0.1, use_bias_correction_kl=False),
    "grpo: top_entropy_quantile": _grpo(top_entropy_quantile=0.5),
    "grpo: entropy_coef": _grpo(entropy_coef=0.01),
    "grpo: delta": _grpo(delta=1.2),
    "grpo: epsilon_high": _grpo(epsilon_high=0.5),
    "grpo: off_policy_mask_threshold": _grpo(off_policy_mask_threshold=0.25),
}

# The last row trains on a round the trainer generates, which logs the rewards and completions too.
LOGS = {
    name: LOSSES[name]
    for name in (
        "sft: nll",
        "sft: router_aux",
        "dpo: sigmoid",
        "dpo: router_aux",
        "kto: kto",
        "kto: router_aux",
        "reward: bradley_terry",
        "grpo: beta",
        "grpo: cispo",
        "grpo: vespo",
        "grpo: entropy_coef",
    )
} | {"grpo: generated round": _run("grpo")}

_EPOCHS = {"max_steps": -1, "num_train_epochs": 2}
_EIGHT_PAIRS = message_pairs(
    [(PAIRS[0][0], "three", word) for word in "one two four five six seven eight nine".split()]
)
# Eight rows over two epochs, and for GRPO two rounds of two micro-batches, each trained on twice.
STREAMS = {
    "sft": Run(
        ARMS["sft"], _EPOCHS, [{"input_ids": [2, 4 + i, 5, 1], "labels": [-100, -100, 5, 1]} for i in range(8)]
    ),
    "dpo": Run(ARMS["dpo"], _EPOCHS, _EIGHT_PAIRS),
    "kto": Run(ARMS["kto"], _EPOCHS, unpaired(_EIGHT_PAIRS)),
    "reward": Run(ARMS["reward"], _EPOCHS, _EIGHT_PAIRS),
    "grpo": _run(
        "grpo",
        max_steps=8,
        num_iterations=2,
        steps_per_generation=2,
        per_device_train_batch_size=2,
        shuffle_dataset=True,
    ),
}


def _round(arm: Arm = ARMS["grpo"], **fields) -> Run:
    """Two prompts of four completions each: two rewards scaled by their own spread always give the same pair."""
    return Run(arm, {"per_device_train_batch_size": 8, "num_generations": 4, **fields})


_CLIPPED_RATIO = {"vllm_importance_sampling_clip_min": 0.5, "vllm_importance_sampling_clip_max": 1.2}
ROUNDS = {
    "default": _round(),
    "scale_rewards batch": _round(scale_rewards="batch"),
    "scale_rewards none": _round(scale_rewards="none"),
    "normalize_then_sum": _round(multi_objective_aggregation="normalize_then_sum"),
    "reward_weights": _round(reward_weights=[1.0, 0.25]),
    "unscorable reply": _round(
        replace(ARMS["grpo"], trainer=partial(ARMS["grpo"].trainer, reward_funcs=[partial_reward]))
    ),
    "mask_truncated_completions": _round(mask_truncated_completions=True),
    "pad_to_multiple_of": _round(pad_to_multiple_of=8),
    "chat_template_kwargs": _round(chat_template_kwargs={"effort": "seven"}),
    "beta": _round(beta=0.1),
} | {
    mode: _round(vllm_importance_sampling_mode=mode, **_CLIPPED_RATIO)
    for mode in ("sequence_mask", "sequence_truncate", "token_mask", "token_truncate")
}


def config_fields() -> dict[str, list]:
    """``<method>: <field>`` -> its annotation, which casts a CLI override, and its resolved default, for each field
    ``TrainingArguments`` lacks or resolves otherwise."""

    def resolved(config_class: type) -> dict[str, list]:
        config = config_class(**({} if config_class is ModelConfig else {"output_dir": "out", "use_cpu": True}))
        hints = get_type_hints(config_class)
        return {
            field.name: [inspect.formatannotation(hints[field.name]), getattr(config, field.name)]
            for field in dataclasses.fields(config)
        }

    inherited = resolved(TrainingArguments)
    return {
        f"{method}: {name}": record
        for method, config_class in CONFIGS.items()
        for name, record in resolved(config_class).items()
        if inherited.get(name) != record
    }


def _record_rows(run: Run, scratch: Path) -> dict:
    prepared = run.build(scratch).train_dataset
    kept = [name for name in prepared.column_names if name.endswith("_ids") or name == "label"]
    return {"columns": prepared.column_names, "rows": [{name: row[name] for name in kept} for row in prepared]}


def _record_packed(strategy: str, scratch: Path) -> list[dict]:
    """Documents of 3 to 9 tokens in rows of 8, so one is too long for a row and others share one."""
    documents = Dataset.from_list([{"input_ids": list(range(4, 4 + n))} for n in (3, 5, 2, 9, 4, 6)])
    return list(coordinated_pack(documents, 8, strategy, num_proc=1))


def _record_batch(run: Run, scratch: Path) -> dict:
    """Pixels by shape alone: their values are the image processor's."""
    batch = next(iter(run.build(scratch).get_train_dataloader()))
    return {
        name: [str(value.dtype), list(value.shape) if name == "pixel_values" else value]
        for name, value in batch.items()
    }


def record_loss(run: Run, scratch: Path) -> dict:
    trained = train_recorded(run.build(scratch))
    return {"loss": trained.losses, **trained.gradients}


def _pinned(log: dict) -> dict:
    return {key: None if key.endswith(_UNPINNED_LOG_KEYS) else value for key, value in log.items()}


def _record_log(run: Run, scratch: Path) -> list[dict]:
    trainer = run.build(scratch)
    trainer.train()
    return [_pinned(log) for log in trainer.state.log_history]


def _record_evaluation(run: Run, scratch: Path) -> dict:
    return _pinned(run.build(scratch).evaluate())


def _record_stream(run: Run, scratch: Path) -> list[list[list[int]]]:
    """The sequences of each micro-batch, padding dropped, in the order the loss reads them."""

    def sequences(batch: dict) -> list[list[int]]:
        if "prompt_ids" in batch:
            ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
            mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        else:
            ids, mask = batch["input_ids"], batch["attention_mask"]
        return [row[kept.bool()].tolist() for row, kept in zip(ids, mask, strict=True)]

    return [sequences(batch) for batch in train_recorded(run.build(scratch)).batches]


def _record_round(run: Run, scratch: Path) -> dict:
    trainer = run.build(scratch)
    rounds = []
    generate = trainer._generate_and_score_completions

    def recording_generate(inputs):
        rounds.append(dict(generate(inputs)))
        return rounds[-1]

    trainer._generate_and_score_completions = recording_generate
    trainer.train()
    return {name: value for name, value in sorted(rounds[0].items()) if isinstance(value, torch.Tensor)}


@dataclass(frozen=True)
class Case:
    """One row of the golden: what records it under :func:`recording`, and how far its floats may drift."""

    record: Callable[[Path], object]
    rtol: float = DOUBLE


def _loss_rtol(run: Run) -> float:
    if run.arm.policy is moe_model:
        return MOE
    return SINGLE if run.dtype == torch.float32 or run.arm is ARMS["sft"] else DOUBLE


def _cases(record: Callable, runs: dict[str, Run], rtol: float = DOUBLE) -> dict[str, Case]:
    return {name: Case(partial(record, run), max(rtol, _loss_rtol(run))) for name, run in runs.items()}


SECTIONS: dict[str, dict[str, Case]] = {
    "rows": _cases(_record_rows, ROWS),
    "packed": {strategy: Case(partial(_record_packed, strategy)) for strategy in PACKING_STRATEGIES},
    "batches": _cases(_record_batch, BATCHES),
    "losses": _cases(record_loss, LOSSES),
    "logs": _cases(_record_log, LOGS, SINGLE),
    "eval_logs": _cases(_record_evaluation, {method: Run(arm) for method, arm in ARMS.items()}, SINGLE),
    "streams": _cases(_record_stream, STREAMS),
    "rounds": _cases(_record_round, ROUNDS, SINGLE),
}


def as_json(value):
    """``value`` as its line in the file reads back: tensors as lists, floats at ``SIGNIFICANT_DIGITS``, NaN as null."""
    if isinstance(value, torch.Tensor):
        return as_json(value.tolist())
    if isinstance(value, dict):
        return {key: as_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [as_json(item) for item in value]
    if isinstance(value, float):
        return None if math.isnan(value) else float(f"{value:.{SIGNIFICANT_DIGITS}g}")
    return value


def deviations(golden, recorded, rtol: float, path: str = "") -> list[str]:
    """Where ``recorded`` leaves ``golden``: floats by more than ``rtol``, everything else by any difference."""
    if isinstance(golden, dict) and isinstance(recorded, dict):
        lines = [f"{path}/{key}: not in the golden" for key in recorded if key not in golden]
        lines += [f"{path}/{key}: only in the golden" for key in golden if key not in recorded]
        shared = [key for key in golden if key in recorded]
        return lines + [
            line for key in shared for line in deviations(golden[key], recorded[key], rtol, f"{path}/{key}")
        ]
    if isinstance(golden, list) and isinstance(recorded, list) and len(golden) == len(recorded):
        pairs = enumerate(zip(golden, recorded, strict=True))
        return [line for i, (was, now) in pairs for line in deviations(was, now, rtol, f"{path}/{i}")]
    if type(golden) is type(recorded):
        if golden == recorded:
            return []
        if isinstance(golden, float) and math.isclose(golden, recorded, rel_tol=rtol, abs_tol=rtol * 1e-4):
            return []
    return [f"{path}: golden {golden!r}, recorded {recorded!r}"]


def render() -> str:
    with recording() as scratch:
        sections = {"configs": config_fields()} | {
            section: {name: case.record(scratch) for name, case in cases.items()}
            for section, cases in SECTIONS.items()
        }
    blocks = []
    for section, rows in sections.items():
        lines = [f"  {json.dumps(name)}: {json.dumps(as_json(row), allow_nan=False)}" for name, row in rows.items()]
        blocks.append(f' "{section}": {{\n' + ",\n".join(lines) + "\n }")
    return "{\n" + ",\n".join(blocks) + "\n}\n"


def matches(committed: str, rendered: str) -> bool:
    """Whether two renders hold the same rows, each to its own tolerance."""
    golden, recorded = json.loads(committed), json.loads(rendered)
    if golden.keys() != recorded.keys() or golden["configs"] != recorded["configs"]:
        return False
    return all(
        golden[section].keys() == cases.keys()
        and not any(deviations(golden[section][name], recorded[section][name], cases[name].rtol) for name in cases)
        for section, cases in SECTIONS.items()
    )


if __name__ == "__main__":
    regen_main(GOLDEN_PATH, render, matches)
