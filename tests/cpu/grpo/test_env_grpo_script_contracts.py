#!/usr/bin/env python
"""grpo/environmental.py script contracts: honest prompt conditioning + context accounting.

- ``system_prompt`` must be REJECTED at startup: the environment builds the rollout conversation
  (its own system prompt + tool schema) from only the dataset's user prompt, so a YAML
  ``system_prompt`` is a silent no-op for conditioning (it only distorts the prompt-length filter).
- ``measure_env_prompt_overhead`` measures the environment's real preamble (system prompt + tool
  schema) so the startup context-window check validates the prompt the model actually sees, and raises
  when the template cannot render it rather than assuming a margin.
- ``process_dataset`` carries the ``answer`` column where the dataset has one and continues where it
  does not: whether an answer is required is the environment's ``requires_answer`` declaration, which
  the trainer gates on. An ``answer_field`` renamed away from the default still has to name a real
  column — a rename resolving to nothing is a typo, and the run would train with no ground truth.

    python tests/cpu/grpo/test_env_grpo_script_contracts.py
"""

import ast
import datetime
import json
import re
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import yaml
from datasets import Dataset, DatasetDict

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments
from halo.environments.registry import build_environment
from halo.environments.rollout_config import VALID_REASONING_EFFORTS
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from tests.common.gloo import run_gloo_ranks
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.tokenizers import TemplateTokenizer


@pytest.fixture(scope="module")
def env_grpo_module():
    return load_script_module("scripts/training/grpo/environmental.py", "halo_test_environmental_grpo")


def test_system_prompt_rejected_at_startup(env_grpo_module, tmp_path):
    """The environment owns the system turn; absorbed, ``system_prompt`` would only skew the prompt-length filter."""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: dummy/model\noutput_dir: {tmp_path / 'out'}\n"
        "bf16: false\nuse_cpu: true\nenvironment_type: code_contests\nsystem_prompt: 'be helpful'\n"
    )
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
        pytest.raises(ValueError, match="system_prompt"),
    ):
        env_grpo_module.main()


def test_unknown_environment_type_fails_before_any_load(env_grpo_module, tmp_path):
    """The probe env that hits the registry's refusal is built ahead of the distributed init and the model load."""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: dummy/model\noutput_dir: {tmp_path / 'out'}\n"
        "bf16: false\nuse_cpu: true\nenvironment_type: no_such_env\n"
    )
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
        mock.patch.object(env_grpo_module, "init_training_script", side_effect=AssertionError("reached the load")),
        pytest.raises(ValueError, match=r"Unknown environment type: 'no_such_env'.*code_contests"),
    ):
        env_grpo_module.main()


def test_a_thinking_off_run_refuses_an_environment_that_reads_reasoning_before_any_load(env_grpo_module, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: dummy/model\noutput_dir: {tmp_path / 'out'}\n"
        "bf16: false\nuse_cpu: true\nenvironment_type: native_math\nrollout_thinking: false\n"
        "environment_kwargs:\n  carry_reasoning: true\n"
    )
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
        mock.patch.object(env_grpo_module, "init_training_script", side_effect=AssertionError("reached the load")),
        pytest.raises(ValueError, match="carry_reasoning: true with rollout_thinking: false"),
    ):
        env_grpo_module.main()


def test_a_history_rewriting_environment_without_sampled_tokens_is_refused_before_any_load(env_grpo_module, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: dummy/model\noutput_dir: {tmp_path / 'out'}\n"
        "bf16: false\nuse_cpu: true\nenvironment_type: code_contests\ntrain_on_sampled_tokens: false\n"
    )
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config)]),
        mock.patch.object(CodeContestsEnvironment, "rewrites_history_in_view", True),
        mock.patch.object(env_grpo_module, "init_training_script", side_effect=AssertionError("reached the load")),
        pytest.raises(ValueError, match="rewrites earlier turns.*train_on_sampled_tokens: true"),
    ):
        env_grpo_module.main()


# Each of verify_rollout_template's refusals, driven through the script with a template from the repo.
_TEMPLATES = REPO_ROOT / "jinja-templates"
# No repo template raises at an environment level, so the level refusal runs the Qwen3.6 file behind a guard on high.
_REFUSING_HIGH = (
    "{% if reasoning_effort == 'high' %}{{ raise_exception('high is not a level') }}{% endif %}"
    + (_TEMPLATES / "qwen3/qwen3.6-reasoning-effort.jinja").read_text()
)


def _template_check(env_grpo_module, template: str, *, thinking: bool = True, preserve=None, **env_kwargs):
    run = AsyncRolloutConfig(
        rollout_thinking=thinking,
        rollout_chat_template_kwargs={} if preserve is None else {"preserve_thinking": preserve},
    )
    environment = build_environment("code_contests", {"notes": True, "reasoning_effort": "random", **env_kwargs})
    env_grpo_module.verify_rollout_template(run, environment, TemplateTokenizer((_TEMPLATES / template).read_text()))


def test_a_notes_run_on_its_recipes_template_passes_every_check(env_grpo_module):
    _template_check(env_grpo_module, "qwen3/qwen3.6-reasoning-effort.jinja", preserve=False)
    _template_check(env_grpo_module, "qwen3/qwen3.6-reasoning-effort.jinja", thinking=False)
    _template_check(env_grpo_module, "gpt-oss/gpt-oss-harmony.jinja", notes=False, carry_reasoning=False)


@pytest.mark.parametrize(
    ("template", "settings", "refusal"),
    [
        ("qwen3/qwen3-native.jinja", {}, "same generation prompt at two of them"),
        ("step3p7/step3.7-reasoning-effort.jinja", {"thinking": False}, "same generation prompt either way"),
        ("gpt-oss/gpt-oss-harmony.jinja", {"carry_reasoning": True}, "drops the reasoning of a tool-calling turn"),
        ("qwen3/qwen3.6-reasoning-effort.jinja", {"preserve": True}, "changes nothing"),
    ],
    ids=["levels-alike", "no-switch", "carry-dropped", "preserve-ignored"],
)
def test_the_script_refuses_what_the_template_cannot_render(env_grpo_module, template, settings, refusal):
    with pytest.raises(ValueError, match=refusal):
        _template_check(env_grpo_module, template, **settings)


def test_the_script_refuses_a_level_the_template_raises_at(env_grpo_module):
    run = AsyncRolloutConfig(rollout_chat_template_kwargs={"preserve_thinking": False})
    environment = build_environment("code_contests", {"notes": True, "reasoning_effort": "high"})
    with pytest.raises(ValueError, match="refuses reasoning_effort='high'"):
        env_grpo_module.verify_rollout_template(run, environment, TemplateTokenizer(_REFUSING_HIGH))


# main's preflights that contact the rollout servers.
_SERVER_PREFLIGHTS = (
    "verify_context_window",
    "verify_turn_deadline",
    "verify_server_flags",
    "verify_group_servers",
    "verify_served_template",
)


def test_the_script_checks_the_template_before_it_probes_the_servers():
    tree = ast.parse((REPO_ROOT / "scripts/training/grpo/environmental.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    first_line = {}
    for node in ast.walk(main):
        if isinstance(node, ast.Call):
            first_line.setdefault(ast.unparse(node.func), node.lineno)
    assert set(_SERVER_PREFLIGHTS) <= set(first_line), "a server preflight was renamed: update the list"
    assert first_line["verify_rollout_template"] < min(first_line[name] for name in _SERVER_PREFLIGHTS)


def test_the_rows_own_levels_join_the_template_check(env_grpo_module):
    """A row's reasoning_effort cell overrides the environment's level for its episodes, so the template has to take
    and state it too."""
    run = AsyncRolloutConfig()
    environment = build_environment("code_contests", {"notes": True, "reasoning_effort": "medium"})
    stating = TemplateTokenizer(_REFUSING_HIGH)
    env_grpo_module.verify_rollout_template(run, environment, stating, ("low",))
    with pytest.raises(
        ValueError, match="refuses reasoning_effort='high', a level the dataset's reasoning_effort cells"
    ):
        env_grpo_module.verify_rollout_template(run, environment, stating, ("high",))
    blind = TemplateTokenizer((_TEMPLATES / "qwen3/qwen3-native.jinja").read_text())
    env_grpo_module.verify_rollout_template(run, environment, blind)
    with pytest.raises(ValueError, match="the environment and the rows set .* same generation prompt at two of them"):
        env_grpo_module.verify_rollout_template(run, environment, blind, ("low",))


def test_the_dataset_s_row_levels_are_read_from_its_named_cell_and_checked(env_grpo_module):
    ds = DatasetDict(
        train=Dataset.from_dict({"prompt": ["a", "b", "c"], "reasoning_effort": ["low", None, "high"]}),
        test=Dataset.from_dict({"prompt": ["d"], "reasoning_effort": ["low"]}),
    )
    named = types.SimpleNamespace(context_fields=["reasoning_effort"])
    assert env_grpo_module.gather_dataset_reasoning_efforts(named, ds) == ("high", "low")
    assert env_grpo_module.gather_dataset_reasoning_efforts(types.SimpleNamespace(context_fields=None), ds) == ()
    drawn = DatasetDict(train=Dataset.from_dict({"prompt": ["a"], "reasoning_effort": ["random"]}))
    with pytest.raises(ValueError, match="reasoning_effort cell reads 'random'"):
        env_grpo_module.gather_dataset_reasoning_efforts(named, drawn)


def _row_levels_on_rank(rank: int, root: str) -> None:
    """A presharded load: rank 0's rows set ``low`` and rank 1's ``high``, then ``random``, which raises."""
    module = load_script_module("scripts/training/grpo/environmental.py", "halo_test_environmental_grpo")
    named = types.SimpleNamespace(context_fields=["reasoning_effort"])
    shard = DatasetDict(train=Dataset.from_dict({"prompt": ["a"], "reasoning_effort": [("low", "high")[rank]]}))
    levels = module.gather_dataset_reasoning_efforts(named, shard)
    drawn = DatasetDict(train=Dataset.from_dict({"prompt": ["a"], "reasoning_effort": [("low", "random")[rank]]}))
    with pytest.raises(ValueError, match="reasoning_effort cell reads 'random'"):
        module.gather_dataset_reasoning_efforts(named, drawn)
    (Path(root) / f"rank_{rank}.json").write_text(json.dumps(levels))


def test_every_rank_judges_the_row_levels_of_every_rank(tmp_path):
    """Each rank's own levels would give the ranks different template verdicts before the server checks, leaving the
    one that passes waiting in the trainer's first collective for the one that raised."""
    run_gloo_ranks(_row_levels_on_rank, 2, str(tmp_path), pg_timeout=datetime.timedelta(seconds=60))
    assert [json.loads((tmp_path / f"rank_{rank}.json").read_text()) for rank in range(2)] == [["high", "low"]] * 2


class _Tokenizer:
    """Render length is the char count of what the template was given, template variables included."""

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False, **template_kwargs
    ):
        variables = "".join(f"{key}={value}" for key, value in sorted(template_kwargs.items()))
        return "".join(m["content"] for m in messages) + str(tools or "") + variables

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


def _env(system_prompt="SYSTEM PROMPT", tools=None, tools_arrive_on_reset=False):
    return types.SimpleNamespace(
        system_prompt=system_prompt, get_tools_schema=lambda: tools, TOOLS_ARRIVE_ON_RESET=tools_arrive_on_reset
    )


def test_overhead_counts_system_prompt_and_tool_schema(env_grpo_module):
    tok = _Tokenizer()
    bare = env_grpo_module.measure_env_prompt_overhead(_env(), tok, {})
    assert bare >= len("SYSTEM PROMPT")
    with_tools = env_grpo_module.measure_env_prompt_overhead(_env(tools=[{"name": "python_repl"}]), tok, {})
    assert with_tools > bare


def test_overhead_renders_under_the_rollout_template_kwargs(env_grpo_module):
    """The preamble depends on these kwargs (gpt-oss renders the effort line, Qwen3.x its thinking scaffold)."""
    tok = _Tokenizer()
    bare = env_grpo_module.measure_env_prompt_overhead(_env(), tok, {})
    steered = env_grpo_module.measure_env_prompt_overhead(
        _env(), tok, {"preserve_thinking": True, "reasoning_effort": "high"}
    )
    assert steered == bare + len("preserve_thinking=True") + len("reasoning_effort=high")


def test_the_probe_states_the_level_an_episode_binds_and_no_token_count(env_grpo_module):
    """The probe renders the template variables the rollout requests carry: the run's own and the level an
    episode binds, which a ``random`` setting draws as an episode does. A level's episode budget and price
    reach the reward alone, never the template."""
    profiles = {level: {"reasoning_budget": 60000, "reasoning_price": 0.004} for level in VALID_REASONING_EFFORTS}
    run = AsyncRolloutConfig(
        rollout_max_tokens=30000,
        rollout_max_answer_tokens=8192,
        rollout_chat_template_kwargs={"preserve_thinking": True},
    )
    fixed = build_environment("native_math", {"reasoning_effort": "high", "reasoning_effort_profiles": profiles})
    assert env_grpo_module.probe_template_kwargs(run, fixed) == {"preserve_thinking": True, "reasoning_effort": "high"}
    drawn = build_environment("native_math", {"reasoning_effort": "random", "reasoning_effort_profiles": profiles})
    kwargs = env_grpo_module.probe_template_kwargs(run, drawn)
    assert set(kwargs) == {"preserve_thinking", "reasoning_effort"}
    assert kwargs["reasoning_effort"] in VALID_REASONING_EFFORTS
    assert env_grpo_module.probe_template_kwargs(AsyncRolloutConfig(), build_environment("native_math", {})) == {}


def test_overhead_without_env_system_prompt_still_measures(env_grpo_module):
    assert env_grpo_module.measure_env_prompt_overhead(_env(system_prompt=None), _Tokenizer(), {}) == 0


def test_prompt_overhead_counts_the_discovered_schema(env_grpo_module):
    tools = [{"name": "dynamic_tool"}]
    dynamic = _env(tools=[], tools_arrive_on_reset=True)
    dynamic.discover_tools_schema = mock.AsyncMock(return_value=tools)
    static = _env(tools=tools)
    static.discover_tools_schema = mock.AsyncMock(side_effect=AssertionError("static tools must not connect"))
    measure = env_grpo_module.measure_env_prompt_overhead
    tokenizer = _Tokenizer()

    assert measure(dynamic, tokenizer, {}) == measure(static, tokenizer, {}) > measure(_env(), tokenizer, {})
    dynamic.discover_tools_schema.assert_awaited_once_with()
    static.discover_tools_schema.assert_not_called()


def test_overhead_raises_when_the_template_cannot_render_the_preamble(env_grpo_module):
    """The rollouts render the same preamble, so the run fails at startup and never checks an assumed margin."""
    broken = types.SimpleNamespace(
        apply_chat_template=mock.Mock(side_effect=TypeError("no tools support")),
    )
    with pytest.raises(TypeError, match="no tools support"):
        env_grpo_module.measure_env_prompt_overhead(_env(), broken, {})


def _docstring_launches(docstring: str) -> list[tuple[int, str]]:
    blocks = re.findall(r"--nproc_per_node=(\d+)(.*?)(examples/\S+\.yaml)", docstring, flags=re.S)
    return [(int(nproc), path) for nproc, _, path in blocks]


def test_docstring_launch_examples_are_runnable(env_grpo_module):
    """``ParallelismConfig`` rejects a launch whose world size cannot host the config's ``expert_parallel_size``."""
    launches = _docstring_launches(env_grpo_module.__doc__)
    assert launches, "premise: the docstring shows at least one launch command"
    for nproc, relative in launches:
        config = REPO_ROOT / relative
        assert config.is_file(), f"the docstring cites {relative}, which does not exist"
        ep_size = int(yaml.safe_load(config.read_text()).get("expert_parallel_size", 1))
        assert ep_size <= nproc and nproc % ep_size == 0, (
            f"{relative} declares expert_parallel_size={ep_size}, which --nproc_per_node={nproc} cannot host"
        )


@pytest.fixture
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh map cache per test: a hit would return a previous test's processed columns."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _ChatTokenizer:
    bos_token_id = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=True, **kwargs):
        return {"input_ids": [1] * len(text.split()), "attention_mask": [1] * len(text.split())}

    def decode(self, ids, **kwargs):
        return ""


def _script_args(**overrides) -> EnvironmentalGRPOScriptArguments:
    return EnvironmentalGRPOScriptArguments(dataset="dummy/dataset", **overrides)


def _raw(**columns) -> DatasetDict:
    rows = {"prompt": ["solve it"], **columns}
    return DatasetDict({"train": Dataset.from_dict(rows), "test": Dataset.from_dict(rows)})


def test_the_default_answer_field_does_not_demand_the_column(env_grpo_module, _isolated_datasets_cache):
    """Demanding it would leave every environment that grades without an answer (native, swe, mcp) unlaunchable."""
    processed = env_grpo_module.process_dataset(_script_args(), _ChatTokenizer(), _raw())

    assert processed["train"].column_names == ["prompt"]
    assert processed["train"][0]["prompt"] == [{"role": "user", "content": "solve it"}]


def test_a_renamed_answer_field_must_still_name_a_real_column(env_grpo_module):
    """Resolving to no column is a typo, and the run would train with no ground truth."""
    with pytest.raises(ValueError, match="answer_field='solution'"):
        env_grpo_module.reject_missing_carried_columns(_script_args(answer_field="solution"), _raw(), sharded=False)


def test_a_renamed_answer_field_is_carried_into_the_answer_column(env_grpo_module, _isolated_datasets_cache):
    """Environments read their context from the pinned ``answer`` name."""
    processed = env_grpo_module.process_dataset(
        _script_args(answer_field="solution"), _ChatTokenizer(), _raw(solution=["42"])
    )

    assert sorted(processed["train"].column_names) == ["answer", "prompt"]
    assert processed["train"][0]["answer"] == "42"


def test_the_context_check_takes_the_episode_budget_where_it_binds_first(env_grpo_module):
    """The servers' context is checked against ``max_turns`` turns of the turn cap, or a smaller episode budget."""
    cfg = AsyncRolloutConfig(rollout_max_tokens=30000, rollout_max_episode_tokens=131072)
    assert env_grpo_module.worst_case_generation(cfg, 16) == 131072
    assert env_grpo_module.worst_case_generation(cfg, 4) == 120000
    assert env_grpo_module.worst_case_generation(AsyncRolloutConfig(rollout_max_tokens=30000), 16) == 480000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
