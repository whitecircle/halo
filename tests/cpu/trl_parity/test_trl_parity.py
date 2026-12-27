#!/usr/bin/env python
"""What Halo's TRL-based trainers do still matches the TRL parity golden, the environmental trainer scores a round as the
online one does, and every shipped recipe resolves to the recorded config defaults."""

import json
import re
from dataclasses import replace
from functools import partial
from itertools import combinations
from pathlib import Path

import pytest

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.environment_base import EnvironmentBase
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from tests.common.goldens.trl_parity import (
    CONFIGS,
    GOLDEN_PATH,
    LOSSES,
    SECTIONS,
    SINGLE,
    as_json,
    config_fields,
    deviations,
    record_loss,
)
from tests.common.trl_trainers import ARMS, prompt_rows, recording
from tests.cpu.config.test_examples_parse import (
    _EXAMPLES,
    # An autouse fixture, imported so the configs validate as on a training host.
    _bf16_capable,  # noqa: F401
    example_id,
    parser_for,
    script_for,
)

_GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
_TRAINER_ROWS = [(section, name) for section, cases in SECTIONS.items() if section != "packed" for name in cases]


@pytest.fixture
def scratch():
    with recording() as directory:
        yield directory


def _assert_recorded(section: str, name: str, scratch: Path) -> None:
    case = SECTIONS[section][name]
    moved = deviations(_GOLDEN[section][name], as_json(case.record(scratch)), case.rtol)
    assert not moved, "\n".join(moved)


def test_the_golden_holds_a_row_per_case():
    assert {section: rows.keys() for section, rows in _GOLDEN.items() if section != "configs"} == {
        section: cases.keys() for section, cases in SECTIONS.items()
    }


def _loss_types(run) -> list[str]:
    loss_type = (run.arm.fields | run.fields).get("loss_type", [])
    return [loss_type] if isinstance(loss_type, str) else loss_type


def test_every_loss_type_a_config_offers_has_a_row(subtests):
    for method, config_class in CONFIGS.items():
        field = config_class.__dataclass_fields__.get("loss_type")
        if field is None:
            continue
        # TRL lists them as the field's choices or quotes them in its help, where level='x' is another field's value.
        offered = set(field.metadata.get("choices") or re.findall(r"(?<!=)'(\w+)'", field.metadata["help"]))
        recorded = {
            kind for name, run in LOSSES.items() if name.startswith(f"{method}: ") for kind in _loss_types(run)
        }
        with subtests.test(method):
            # Halo trains TRL's chunked_nll as nll.
            assert recorded == offered - {"chunked_nll"}


def test_the_config_classes_resolve_to_the_golden():
    moved = deviations(_GOLDEN["configs"], as_json(config_fields()), 0.0)
    assert not moved, "\n".join(moved)


@pytest.mark.parametrize(
    ("section", "name"), _TRAINER_ROWS, ids=[f"{section}-{name}" for section, name in _TRAINER_ROWS]
)
def test_the_trainer_reproduces_its_row(section, name, scratch):
    _assert_recorded(section, name, scratch)


def test_the_packer_reproduces_its_rows(scratch, subtests):
    for strategy in SECTIONS["packed"]:
        with subtests.test(strategy):
            _assert_recorded("packed", strategy, scratch)


@pytest.mark.parametrize("section", ["losses", "rounds"])
def test_no_two_rows_of_a_method_agree(section):
    """An option that leaves its row where another option's row is would pass with the option ignored."""
    rows = {name: (name.split(": ")[0], row) for name, row in _GOLDEN[section].items()}
    agreeing = [
        (first, second)
        for first, second in combinations(rows, 2)
        if (section == "rounds" or rows[first][0] == rows[second][0])
        and not deviations(rows[first][1], rows[second][1], SINGLE)
    ]
    assert not agreeing


class _UnusedEnvironment(EnvironmentBase):
    """The trainer reads an environment's class and settings; the rounds it scores here are given."""

    def _reset_single(self, prompt, context=None):
        raise NotImplementedError

    def _step_single(self, trajectory, action, context=None):
        raise NotImplementedError

    def _grade_episode(self, trajectory, context=None):
        raise NotImplementedError


_ENVIRONMENTAL = replace(
    ARMS["grpo"],
    trainer=partial(
        DistributedAsyncEnvironmentalGRPOTrainer,
        environment_cls=_UnusedEnvironment,
        async_config=AsyncRolloutConfig(rollout_temperature=1.0),
    ),
    fields=ARMS["grpo"].fields | {"use_vllm": False, "remove_unused_columns": False},
    rows=lambda: [row | {"answer": ""} for row in prompt_rows()],
)
# The options it refuses, by what the error names.
_ENVIRONMENTAL_REFUSES = {"grpo: vespo": "loss_type='vespo'", "grpo: off_policy_mask_threshold": "isr_opsm_delta"}


@pytest.mark.parametrize("name", [name for name in LOSSES if name.startswith("grpo: ")])
def test_the_environmental_trainer_scores_a_round_as_the_online_one(name, scratch, monkeypatch):
    for rollout_step in ("_init_async_components", "_cleanup_async_components", "_sync_weights_to_engine_fenced"):
        monkeypatch.setattr(DistributedAsyncEnvironmentalGRPOTrainer, rollout_step, lambda self, *args, **kwargs: None)
    run = replace(LOSSES[name], arm=_ENVIRONMENTAL)
    if name in _ENVIRONMENTAL_REFUSES:
        with pytest.raises(ValueError, match=_ENVIRONMENTAL_REFUSES[name]):
            run.build(scratch)
        return
    moved = deviations(_GOLDEN["losses"][name], as_json(record_loss(run, scratch)), SECTIONS["losses"][name].rtol)
    assert not moved, "\n".join(moved)


def _derived(method: str, config) -> dict:
    """What a config fills in from its other fields, where a recipe sets those and leaves this one."""
    if method == "model":
        return {}
    derived = {"activation_checkpointing": config.gradient_checkpointing}
    if method == "sft":
        derived["loss_type"] = "nll" if config.use_liger_kernel else "chunked_nll"
    if method == "grpo":
        derived["steps_per_generation"] = config.gradient_accumulation_steps
        derived["generation_batch_size"] = config.per_device_train_batch_size * config.steps_per_generation
    return derived


def test_every_recipe_resolves_to_the_recorded_defaults(subtests):
    """Off the defaults only where the recipe says so: what a recipe trains with is its YAML and the golden."""
    checked = set()
    for recipe in _EXAMPLES:
        parser = parser_for(script_for(recipe))
        given = parser.load_values([str(recipe)])
        for config in parser.parse_dict(given):
            method = next((name for name, config_class in CONFIGS.items() if isinstance(config, config_class)), None)
            if method is None:
                continue
            checked.add(method)
            defaults = {
                key.removeprefix(f"{method}: "): default
                for key, (_, default) in _GOLDEN["configs"].items()
                if key.startswith(f"{method}: ")
            }
            expected = defaults | _derived(method, config) | {name: given[name] for name in defaults if name in given}
            if method == "dpo" and isinstance(expected["loss_type"], str):
                expected["loss_type"] = [expected["loss_type"]]
            with subtests.test(f"{example_id(recipe)}: {method}"):
                assert {name: getattr(config, name) for name in expected} == expected
    assert checked == set(CONFIGS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
