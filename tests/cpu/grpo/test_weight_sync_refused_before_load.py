#!/usr/bin/env python
"""A checkpoint no engine can take an update for is refused off its config alone, before the online and environmental
scripts read a dataset, load the model or wait on a server, and the refusal says what to run instead."""

import contextlib
import re
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from halo.models.families.qwen4_exp.releases import QWEN4_MOE_CLASSES
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, NEMOTRON_H, QWEN4_EXP
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config, reject_unsyncable_model
from halo.weight_sync.registry import resolve_weight_sync_client, rollout_backends
from scripts.docs.markdown import github_slug, heading_text
from tests.common.doc_links import require_doc_links
from tests.common.qwen4_moe import qwen4_moe_tiny_config
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

_ONLINE = ("scripts/training/grpo/online.py", "max_completion_length: 64\n")
_ENVIRONMENTAL = ("scripts/training/grpo/environmental.py", "environment_type: react_math\n")
_ROUTES = {"nemotron_h": TINY_MOE_FAMILIES["nemotron_h"], "nemotron_h_omni": TINY_MOE_VLM_FAMILIES["nemotron_h_omni"]}
_REFUSED = sorted(spec.model_types[0] for spec in MOE_FAMILY_SPECS if spec.weight_sync_refusal is not None)


def _config(model_type: str) -> types.SimpleNamespace:
    """A config stub with routed experts, as each MoE family's config has, so the dense-tower check passes it."""
    return types.SimpleNamespace(model_type=model_type, num_experts=8)


def _run_with_everything_past_the_gate_failing(tmp_path, script: tuple[str, str], config) -> None:
    path, script_body = script
    module = load_script_module(path, "halo_test_sync_refusal_" + path.rpartition("/")[2].removesuffix(".py"))
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        f"model_name_or_path: stub/checkpoint\ndataset:\n- dummy/dataset\noutput_dir: {tmp_path / 'out'}\n"
        f"bf16: false\nuse_cpu: true\n{script_body}"
    )
    runtime = types.SimpleNamespace(parallelism_config=types.SimpleNamespace(), model_source="stub/checkpoint")
    past_the_gate = AssertionError("the run went past the gate")
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(module, "init_training_script", return_value=runtime))
        stack.enter_context(mock.patch.object(module, "probe_checkpoint", return_value=(config, False)))
        stack.enter_context(mock.patch.object(module, "load_script_datasets", side_effect=past_the_gate))
        stack.enter_context(mock.patch.object(module, "load_model_and_tokenizer", side_effect=past_the_gate))
        stack.enter_context(mock.patch("halo.entrypoints.script.install_log_tee"))
        stack.enter_context(mock.patch.object(sys, "argv", ["prog", str(yaml_path)]))
        module.main()


@pytest.mark.parametrize("script", [_ONLINE, _ENVIRONMENTAL], ids=["online", "environmental"])
@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_the_scripts_refuse_the_family_before_any_data_or_load(tmp_path, script, route):
    config = tiny_family_model(_ROUTES[route]).config
    with pytest.raises(ValueError, match="does not support weight sync"):
        _run_with_everything_past_the_gate_failing(tmp_path, script, config)


@pytest.mark.parametrize("script", [_ONLINE, _ENVIRONMENTAL], ids=["online", "environmental"])
@pytest.mark.parametrize("config", [None, _config("gpt_oss"), _config("qwen3")], ids=["unread", "servable", "dense"])
def test_a_config_the_gate_has_no_verdict_on_reaches_the_datasets(tmp_path, script, config):
    with pytest.raises(AssertionError, match="went past the gate"):
        _run_with_everything_past_the_gate_failing(tmp_path, script, config)


@pytest.mark.parametrize("backend", rollout_backends())
def test_an_engine_fact_is_settled_off_the_config_too(backend):
    client_cls = resolve_weight_sync_client(backend)
    for model_type in client_cls.UNSERVABLE_MODEL_TYPES:
        with pytest.raises(ValueError, match=f"cannot serve model_type .*{model_type}"):
            reject_unsyncable_config(_config(model_type), backend)


@pytest.mark.parametrize("model_type", sorted(set(QWEN4_EXP.model_types) - set(QWEN4_MOE_CLASSES.model_types)))
@pytest.mark.parametrize("backend", rollout_backends())
def test_flash_next_passes_the_construction_gate_on_both_engines(model_type, backend):
    """SGLang's padded copy of the hyper-connection mix-up weight is refused by the server preflight, not here."""
    reject_unsyncable_config(_config(model_type), backend)


@pytest.mark.parametrize("script", [_ONLINE, _ENVIRONMENTAL], ids=["online", "environmental"])
@pytest.mark.parametrize("text_only", [False, True], ids=["composite", "text"])
def test_the_scripts_refuse_qwen4_before_any_data_or_load(tmp_path, script, text_only):
    """Qwen4 shares Flash-Next's spec and classes, whose sync both engines take; no engine registers qwen4_moe."""
    config = qwen4_moe_tiny_config()
    with pytest.raises(ValueError, match="registers no qwen4_moe model class"):
        _run_with_everything_past_the_gate_failing(tmp_path, script, config.text_config if text_only else config)


@pytest.mark.parametrize("backend", rollout_backends())
@pytest.mark.parametrize("model_type", _REFUSED)
def test_every_refused_family_is_told_what_to_run_instead(model_type, backend):
    with pytest.raises(ValueError, match="does not support weight sync") as refusal:
        reject_unsyncable_config(_config(model_type), backend)
    assert "Train it offline" in str(refusal.value)
    assert (REPO_ROOT / "agent-docs/training-methods/grpo/offline.md").is_file()


@pytest.mark.parametrize("backend", rollout_backends())
@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_the_construction_gate_says_the_same_on_a_built_model(route, backend):
    with pytest.raises(ValueError, match="Train it offline") as refusal:
        reject_unsyncable_model(tiny_family_model(_ROUTES[route]), backend)
    assert NEMOTRON_H.weight_sync_refusal in str(refusal.value)


def test_nemotrons_refusal_links_a_section_that_names_the_way_forward():
    [(path, anchor)] = require_doc_links(NEMOTRON_H.weight_sync_refusal)
    assert anchor, "the refusal links a page, not the section that names the way forward"
    page = Path(REPO_ROOT, path).read_text(encoding="utf-8")
    sections = re.split(r"^## ", page, flags=re.MULTILINE)
    section = next(body for body in sections if github_slug(heading_text(body.partition("\n")[0])) == anchor)
    assert "offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml" in section
    assert (REPO_ROOT / "examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml").is_file()
    for lifted_by in ("test_weight_push_exact.py", "_SYNC_EXACTNESS_SWEEP_FAMILIES", "docker/vllm/parity/fixtures"):
        assert lifted_by in section


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
