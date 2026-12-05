#!/usr/bin/env python
"""The SFT script refuses adapters over a random init before it builds its parallelism config: the saved adapter
would name the pretrained checkpoint as its base, so a merge tool or an engine would apply it to those weights. A script
that refuses ``init_from_scratch`` itself answers with that refusal instead."""

import contextlib
import sys
from unittest import mock

import pytest

from halo.entrypoints import script
from tests.common.repo import load_script_module

_REFUSED = (
    r"use_peft: true is refused under init_from_scratch: the saved adapter records model_name_or_path as its base"
    r".*use_peft: false.*drop init_from_scratch.*build_keyed_model"
)
_FROM_SCRATCH = "init_from_scratch: true\n"
_ATTENTION_ADAPTERS = "use_peft: true\nlora_target_modules: [q_proj, v_proj]\n"


class _PastTheRefusal(Exception):
    """Raised by the steps after the refusal (the expert peel and the parallelism config): the run got through it."""


def _reached(*args, **kwargs):
    raise _PastTheRefusal


def _run_main(tmp_path, module, config_body: str, **script_stubs) -> None:
    """``module.main()`` from a minimal YAML, through the real ``init_training_script`` with ``script_stubs`` set on
    its module."""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model_name_or_path: stub/qwen3-4b\ndataset:\n- dummy/dataset\noutput_dir: {tmp_path / 'out'}\n"
        f"bf16: false\nuse_cpu: true\n{config_body}"
    )
    with contextlib.ExitStack() as stack:
        for name, stub in script_stubs.items():
            stack.enter_context(mock.patch.object(script, name, stub))
        stack.enter_context(mock.patch.object(script, "install_log_tee"))
        stack.enter_context(mock.patch.object(sys, "argv", ["prog", str(config)]))
        module.main()


def _run_sft(tmp_path, config_body: str) -> None:
    module = load_script_module("scripts/training/sft.py", "halo_test_init_from_scratch_adapters_sft")
    # probe_checkpoint reads the stub checkpoint's config, which no hub holds.
    with mock.patch.object(module, "probe_checkpoint", return_value=(None, False)):
        _run_main(
            tmp_path, module, config_body, split_expert_lora_targets=_reached, parallelism_config_from_args=_reached
        )


@pytest.mark.parametrize(
    "adapters",
    [
        _ATTENTION_ADAPTERS,
        "use_peft: true\nlora_target_modules: [gate_up_proj, down_proj]\n",
        "use_peft: true\nlora_target_modules: [q_proj, v_proj, gate_up_proj, down_proj]\n",
        "use_peft: true\n",
    ],
    ids=["attention", "expert-only", "mixed", "architecture-default-targets"],
)
def test_adapters_over_a_random_init_are_refused_before_the_parallelism_config(tmp_path, adapters):
    with pytest.raises(ValueError, match=_REFUSED):
        _run_sft(tmp_path, _FROM_SCRATCH + adapters)


@pytest.mark.parametrize(
    "config_body",
    [_FROM_SCRATCH, _ATTENTION_ADAPTERS],
    ids=["full-fine-tune-from-scratch", "adapters-over-the-pretrained-checkpoint"],
)
def test_either_half_alone_reaches_the_parallelism_config(tmp_path, config_body):
    with pytest.raises(_PastTheRefusal):
        _run_sft(tmp_path, config_body)


def test_a_script_without_init_from_scratch_refuses_the_flag_not_the_adapters(tmp_path):
    # The adapter refusal's use_peft: false remedy would leave this run refused for init_from_scratch.
    module = load_script_module("scripts/training/preference/dpo.py", "halo_test_init_from_scratch_adapters_dpo")
    with pytest.raises(ValueError, match="init_from_scratch is only supported by the SFT script"):
        _run_main(
            tmp_path,
            module,
            _FROM_SCRATCH + _ATTENTION_ADAPTERS,
            split_expert_lora_targets=mock.Mock(return_value=None),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
