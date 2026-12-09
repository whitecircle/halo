#!/usr/bin/env python
"""``--training_config`` makes an eval sample under the generation contract the policy was trained with:
chat-template variables, stop tokens, a thinking budget and the backend. The meta line records the whole
contract."""

import argparse
import json
from types import SimpleNamespace

import pytest
from huggingface_hub import constants as hub_constants
from transformers import CONFIG_MAPPING

from halo.entrypoints import eval_contract
from halo.entrypoints.code_contests_eval import CODING_ENV_TYPES, resolve_env_config
from halo.entrypoints.eval_contract import (
    TrainingContract,
    load_training_contract,
    rollout_config_from_args,
    write_eval_outputs,
)
from halo.env import nccl_timeout
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.tasks.coding.code_contests import DEFAULT_REASONING_EFFORT
from halo.inference.openai_client import REQUEST_TIMEOUT_SECONDS
from tests.common.code_contests import StubSandbox
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

_CALL_TOKEN_ID = 200012
_THINK_END_ID = 151668
# A shipped recipe whose episode_timeout needs the raised NCCL watchdog its launch line exports.
_CODEFORCES_RECIPE = (
    REPO_ROOT
    / "examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-full-ep1-stage1-codeforces.yaml"
)

_TRAINING_YAML = """\
model_name_or_path: dummy/model
output_dir: /tmp/contract-eval
learning_rate: 1.0e-6
environment_type: code_contests
max_turns: 7
environment_kwargs:
  language: cpp
  timeout_per_test: 3
rollout_backend: vllm
rollout_temperature: 1.0
rollout_top_p: 1.0
rollout_max_tokens: 4096
rollout_max_episode_tokens: 16384
rollout_max_thinking_tokens: 2048
rollout_chat_template_kwargs:
  preserve_thinking: true
rollout_stop_tokens: ["<|call|>"]
request_timeout: 300
"""


class _Tokenizer:
    unk_token_id = None
    added_tokens_decoder = {_CALL_TOKEN_ID: "<|call|>", _THINK_END_ID: "</think>"}

    def convert_tokens_to_ids(self, name):
        return _CALL_TOKEN_ID if name == "<|call|>" else None

    def encode(self, text, add_special_tokens=True):
        return [_THINK_END_ID] if text == "</think>" else [1, 2]


@pytest.fixture(autouse=True)
def dense_model_config(monkeypatch):
    """The model config the contract reads to check a vLLM thinking budget is enforceable."""
    monkeypatch.setattr(eval_contract.AutoConfig, "from_pretrained", lambda *a, **k: CONFIG_MAPPING["qwen3"]())


@pytest.fixture
def contract(tmp_path, monkeypatch):
    path = tmp_path / "train.yaml"
    path.write_text(_TRAINING_YAML)
    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    return TrainingContract.load(str(path))


def _env(contract: TrainingContract):
    """The environment the eval builds from ``contract``, a coding env's sandbox stubbed."""
    config = contract.env_config.to_env_config()
    if contract.env_config.environment_type in CODING_ENV_TYPES:
        config["sandbox"] = StubSandbox()
    return build_environment(contract.env_config.environment_type, config)


def _args(**overrides):
    flags = {"model": "served-name", "temperature": None, "top_p": None, "max_tokens": None, "request_timeout": None}
    return argparse.Namespace(**{**flags, **overrides})


def test_the_yaml_rollout_contract_reaches_the_eval(contract):
    rollout = rollout_config_from_args(_args(), contract, _env(contract), default_temperature=0.2)
    assert rollout.chat_template_kwargs == {"preserve_thinking": True}
    assert rollout.stop_token_ids == [_CALL_TOKEN_ID]
    assert rollout.max_thinking_tokens == 2048
    assert rollout.max_episode_tokens == 16384, "the episode output budget is part of the trained contract"
    assert rollout.backend == "vllm"
    assert (rollout.temperature, rollout.top_p, rollout.max_tokens, rollout.request_timeout) == (1.0, 1.0, 4096, 300.0)
    assert rollout.model_name == "served-name", "the served name comes from --model, never the YAML"
    assert rollout.reasoning_end_token_id == _THINK_END_ID, "the eval counts reasoning up to the close training does"
    assert rollout.capture_token_ids, "the sampled ids the reasoning count reads"
    assert not rollout.capture_routed_experts, "the eval transport captures no routing"


def test_an_explicit_sampling_flag_overrides_the_yaml_alone(contract):
    rollout = rollout_config_from_args(
        _args(temperature=0.3, max_tokens=512), contract, _env(contract), default_temperature=0.2
    )
    assert (rollout.temperature, rollout.max_tokens) == (0.3, 512)
    assert (rollout.top_p, rollout.request_timeout) == (1.0, 300.0)
    assert rollout.stop_token_ids == [_CALL_TOKEN_ID]


def test_without_the_flag_the_script_defaults_stand():
    assert load_training_contract(None) is None
    rollout = rollout_config_from_args(_args(), None, None, default_temperature=0.2)
    assert (rollout.temperature, rollout.top_p, rollout.max_tokens, rollout.request_timeout) == (
        0.2,
        RolloutConfig.top_p,
        RolloutConfig.max_tokens,
        REQUEST_TIMEOUT_SECONDS,
    )
    assert rollout.stop_token_ids is None and rollout.chat_template_kwargs == {}


def test_the_yaml_environment_config_reaches_the_eval(contract):
    assert contract.env_config.environment_type == "code_contests"
    assert contract.env_config.to_env_config() == {
        "reward_terms": [{"source": "environment"}],
        "max_turns": 7,
        "language": "cpp",
        "timeout_per_test": 3,
    }


def test_a_mixed_case_environment_type_reaches_the_coding_eval_as_the_registry_name(tmp_path, monkeypatch):
    """The registry resolves the type case-insensitively, so the coding eval must accept the ``Code_Contests`` run
    it trained."""
    path = tmp_path / "train.yaml"
    path.write_text(_TRAINING_YAML.replace("environment_type: code_contests", "environment_type: Code_Contests"))
    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    environment_type = TrainingContract.load(str(path)).env_config.environment_type
    assert environment_type == "code_contests" and environment_type in CODING_ENV_TYPES


@pytest.fixture
def default_watchdog_recipe(monkeypatch):
    """The codeforces recipe's contract under the default watchdog, which its episode_timeout exceeds."""
    monkeypatch.delenv("DIST_NCCL_TIMEOUT_MINUTES", raising=False)
    contract = TrainingContract.load(str(_CODEFORCES_RECIPE))
    assert contract.async_config.episode_timeout > nccl_timeout().total_seconds()
    return contract


def test_a_shipped_recipe_evaluates_without_the_training_watchdog(default_watchdog_recipe):
    """The eval joins no process group, so the recipe's contract builds on the default watchdog."""
    rollout = default_watchdog_recipe.rollout_config(_env(default_watchdog_recipe))
    assert rollout.episode_timeout == default_watchdog_recipe.async_config.episode_timeout
    trained_budget = default_watchdog_recipe.async_config.rollout_max_episode_tokens
    assert trained_budget is not None and rollout.max_episode_tokens == trained_budget


def test_training_still_refuses_the_recipe_on_the_default_watchdog(default_watchdog_recipe):
    with pytest.raises(ValueError, match="NCCL collective watchdog"):
        default_watchdog_recipe.async_config.get_rollout_config()


def test_an_unresolvable_stop_token_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "train.yaml"
    path.write_text(_TRAINING_YAML.replace('["<|call|>"]', '["<|call|>", "<|nope|>"]'))
    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    contract = TrainingContract.load(str(path))
    with pytest.raises(ValueError, match="<\\|nope\\|>"):
        contract.rollout_config(_env(contract))


def test_a_thinking_budget_vllm_cannot_enforce_is_refused(tmp_path, monkeypatch):
    """vLLM encodes Mistral 4's [THINK] markers as plain text, so the budget the YAML sets never counts."""
    path = tmp_path / "train.yaml"
    path.write_text(_TRAINING_YAML)
    mistral_small_4 = CONFIG_MAPPING["mistral3"](text_config=CONFIG_MAPPING["mistral4"]())
    monkeypatch.setattr(eval_contract.AutoConfig, "from_pretrained", lambda *a, **k: mistral_small_4)
    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    contract = TrainingContract.load(str(path))
    with pytest.raises(ValueError, match="cannot enforce a thinking budget"):
        contract.rollout_config(_env(contract))


_RUN_CAP_YAML = """\
model_name_or_path: dummy/model
output_dir: /tmp/contract-eval
learning_rate: 1.0e-6
environment_type: native_math
environment_kwargs:
  reasoning_effort: low
rollout_backend: vllm
rollout_max_tokens: 4096
rollout_max_answer_tokens: 1024
"""


def test_an_answer_room_cap_vllm_cannot_enforce_is_refused_without_a_run_wide_one(tmp_path, monkeypatch):
    """The turn less its answer room reaches vLLM as the turn's reasoning cap, so a Mistral 4 run capped by its answer
    room alone is refused too."""
    mistral_small_4 = CONFIG_MAPPING["mistral3"](text_config=CONFIG_MAPPING["mistral4"]())
    monkeypatch.setattr(eval_contract.AutoConfig, "from_pretrained", lambda *a, **k: mistral_small_4)
    capped = tmp_path / "capped.yaml"
    capped.write_text(_RUN_CAP_YAML)
    contract = TrainingContract.load(str(capped))
    assert contract.async_config.rollout_max_thinking_tokens is None
    with pytest.raises(ValueError, match="cannot enforce a thinking budget"):
        contract.rollout_config(_env(contract))
    uncapped = tmp_path / "uncapped.yaml"
    uncapped.write_text(_RUN_CAP_YAML.replace("rollout_max_answer_tokens: 1024\n", ""))
    contract = TrainingContract.load(str(uncapped))
    assert contract.rollout_config(_env(contract)).max_thinking_tokens is None


def test_the_reasoning_close_is_read_off_the_tokenizer_the_run_trained_with(tmp_path):
    """Qwen4's root holds a remote-code tokenizer and its transformers one sits in tokenizer-compat, which the run
    names; read at the root, a close the trained tokenizer writes would resolve to nothing."""
    checkpoint = tmp_path / "release"
    word_level_tokenizer(("Probe",)).save_pretrained(checkpoint)
    trained = word_level_tokenizer(("Probe",))
    trained.add_tokens(["</think>"], special_tokens=True)
    trained.save_pretrained(checkpoint / "tokenizer-compat")
    path = tmp_path / "train.yaml"
    path.write_text(_RUN_CAP_YAML.replace("dummy/model", str(checkpoint)) + "tokenizer_subfolder: tokenizer-compat\n")
    contract = TrainingContract.load(str(path))
    rollout = contract.rollout_config(_env(contract))
    assert rollout.reasoning_end_token_id == trained.convert_tokens_to_ids("</think>")
    assert rollout.capture_token_ids


_HUB_REPO = "halo-test/compat-subfolder"
# The commit a run trained at, and the one the repo's default branch names by the time the eval runs.
_TRAINED, _MOVED = "a" * 40, "b" * 40


def test_the_reasoning_close_is_read_at_the_revision_the_run_trained_at(tmp_path, monkeypatch):
    """The subfolder tokenizer is read at model_revision, as training reads it: at the moved default branch the close
    sits at another id."""
    storage = tmp_path / "hub" / f"models--{_HUB_REPO.replace('/', '--')}"
    (storage / "refs").mkdir(parents=True)
    (storage / "refs" / "main").write_text(_MOVED)
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    close_ids = {}
    for commit, words in ((_TRAINED, ("Probe",)), (_MOVED, ("Probe", "moved"))):
        tokenizer = word_level_tokenizer(words)
        tokenizer.add_tokens(["</think>"], special_tokens=True)
        tokenizer.save_pretrained(storage / "snapshots" / commit / "tokenizer-compat")
        close_ids[commit] = tokenizer.convert_tokens_to_ids("</think>")
    assert close_ids[_TRAINED] != close_ids[_MOVED]
    yaml = _RUN_CAP_YAML.replace("dummy/model", _HUB_REPO) + "tokenizer_subfolder: tokenizer-compat\n"
    for pin, commit in ((f"model_revision: {_TRAINED}\n", _TRAINED), ("", _MOVED)):
        path = tmp_path / "train.yaml"
        path.write_text(yaml + pin)
        contract = TrainingContract.load(str(path))
        assert contract.rollout_config(_env(contract)).reasoning_end_token_id == close_ids[commit], commit


def test_a_thinking_off_contract_closes_the_block_and_refuses_an_env_that_reads_reasoning(tmp_path):
    """The eval builds its env from flags over the contract, so a flag can bring back a setting training refused."""
    path = tmp_path / "train.yaml"
    path.write_text(_RUN_CAP_YAML.replace("rollout_max_answer_tokens: 1024\n", "rollout_thinking: false\n"))
    contract = TrainingContract.load(str(path))
    rollout = contract.rollout_config(_env(contract))
    assert rollout.chat_template_kwargs == {"enable_thinking": False}
    assert rollout.capture_token_ids, "a cut call is decoded from the sampled ids, as training does"
    carrying = build_environment("native_math", {**contract.env_config.to_env_config(), "carry_reasoning": True})
    with pytest.raises(ValueError, match="carry_reasoning: true with rollout_thinking: false"):
        contract.rollout_config(carrying)


def test_the_contract_loads_the_tokenizer_for_stop_tokens_or_a_vllm_thinking_budget(tmp_path, monkeypatch):
    """The tokenizer resolves the stop tokens and, under a vLLM budget, the reasoning close; a contract with neither
    never loads one."""
    budgeted = tmp_path / "budgeted.yaml"
    budgeted.write_text(_TRAINING_YAML.replace('rollout_stop_tokens: ["<|call|>"]\n', ""))
    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    contract = TrainingContract.load(str(budgeted))
    rollout = contract.rollout_config(_env(contract))
    assert rollout.stop_token_ids is None and rollout.reasoning_end_token_id == _THINK_END_ID

    def never(*a, **k):
        raise AssertionError("the contract loaded a tokenizer with nothing to resolve")

    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", never)
    plain = tmp_path / "plain.yaml"
    plain.write_text(_RUN_CAP_YAML.replace("rollout_max_answer_tokens: 1024\n", ""))
    unbudgeted = TrainingContract.load(str(plain))
    rollout = unbudgeted.rollout_config(_env(unbudgeted))
    assert rollout.reasoning_end_token_id is None and not rollout.capture_token_ids


@pytest.mark.parametrize(
    ("effort_line", "level"),
    [("  reasoning_effort: null\n", None), ("", DEFAULT_REASONING_EFFORT)],
    ids=["null", "absent"],
)
def test_the_coding_eval_takes_the_level_the_training_env_was_built_with(tmp_path, monkeypatch, effort_line, level):
    """``reasoning_effort: null`` trains at no level and a missing key at the class default; the eval resolves each
    to what training built."""
    path = tmp_path / "train.yaml"
    path.write_text(_TRAINING_YAML.replace("  timeout_per_test: 3\n", f"  timeout_per_test: 3\n{effort_line}"))
    monkeypatch.setattr(eval_contract.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    contract = TrainingContract.load(str(path))
    trained_env = contract.env_config.to_env_config()
    training = build_environment(contract.env_config.environment_type, {**trained_env, "sandbox": StubSandbox()})
    flags = SimpleNamespace(eval_protocol=None, language=None, reasoning_effort=None, max_turns=None)
    assert resolve_env_config(flags, trained_env, {})["reasoning_effort"] == training.reasoning_effort == level


def test_the_meta_line_records_the_whole_generation_contract(contract, tmp_path):
    rollout = rollout_config_from_args(_args(), contract, _env(contract), default_temperature=0.2)
    traj_path = tmp_path / "trajectories.jsonl"
    args = _args(
        output_path=None, dataset="d", config=None, training_config=contract.path, save_reasoning=True, seed=7
    )
    env = SimpleNamespace(max_turns=7, system_prompt="sp", get_tools_schema=lambda: None)

    write_eval_outputs(
        args,
        [],
        env=env,
        traj_path=str(traj_path),
        env_type="code_contests",
        split="train",
        rollout=rollout,
        num_samples=1,
    )

    meta = json.loads(traj_path.read_text().splitlines()[0])
    assert meta["split"] == "train"
    assert meta["max_turns"] == 7, "the meta line records the cap the env resolved"
    assert meta["save_reasoning"] is True, "a reader tells reasoning not saved from none sampled"
    assert meta["seed"] == 7, "the run seed every request's seed derives from"
    assert meta["training_config"] == contract.path
    assert meta["rollout"]["chat_template_kwargs"] == {"preserve_thinking": True}
    assert meta["rollout"]["stop_token_ids"] == [_CALL_TOKEN_ID]
    assert meta["rollout"]["max_thinking_tokens"] == 2048
    assert meta["rollout"]["max_episode_tokens"] == 16384
    assert meta["rollout"]["temperature"] == 1.0 and meta["rollout"]["max_tokens"] == 4096


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
