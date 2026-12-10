#!/usr/bin/env python
"""Revision pinning on the EP / EP+TP / EP+CP load paths: an unpinned fallback silently trains hub ``main`` weights
against the pinned config."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.model_loading.parallel.cp import load_ep_cp_model
from halo.model_loading.parallel.ep import load_ep_model
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.tp import load_ep_tp_model

_EP_LOADING = "halo.model_loading.parallel.ep"
_CP_LOADING = "halo.model_loading.parallel.cp"
_TP_LOADING = "halo.model_loading.parallel.tp"

_REVISION = "970cfc9f5e7e5a4f5f6f0645955928a9b6a98415"
_SOURCE = ModelSource("org/repo", _REVISION, "/fake/pinned/snapshot")


def _make_ep_config() -> EPConfig:
    """Valid in single-process mode."""
    return EPConfig(ep_size=2, stage_world_size=2, nvlink_domain_size=2, experts_fsdp_managed=False)


def _ep_pc(**overrides) -> SimpleNamespace:
    fields = {
        "ep_config": _make_ep_config,
        "ep_lazy_loading": True,
        "fp32_non_ep_params": False,
        "frozen_quantized_experts": False,
    }
    return SimpleNamespace(**{**fields, "max_concurrent_loading": 1, **overrides})


# Every load here is patched out, so only its threading matters.
_MODEL_CONFIG = SimpleNamespace()
_KWARGS = {"config": _MODEL_CONFIG, "revision": _REVISION}


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        pytest.param({"model_type": "cohere2_moe"}, "lazy_family_unverified", id="family_unverified"),
        pytest.param(
            {"model_type": "qwen3_moe", "quantization_config": {"quant_method": "fp8"}},
            "quantized_checkpoint",
            id="quantized",
        ),
    ],
)
def test_the_lazy_fallback_logs_why_the_checkpoint_took_from_pretrained(config, reason, tmp_path):
    """One label for every reason sends a Cohere2 or quantized run hunting an expert layout it does not have."""
    (tmp_path / "config.json").write_text(json.dumps(config))
    source = ModelSource("org/repo", _REVISION, str(tmp_path))
    with (
        patch(f"{_EP_LOADING}.agree_lazy_load", lambda *a, **k: False),
        patch(f"{_EP_LOADING}.has_whole_model_weight_file", lambda *a, **k: True),
        patch(f"{_EP_LOADING}._load_ep_model_huggingface", lambda *a, **k: nn.Linear(2, 2)),
        patch(f"{_EP_LOADING}.logger") as log,
    ):
        model = load_ep_model(source, _ep_pc(), None, _KWARGS, preserve_checkpoint_precision=False)
    assert isinstance(model, nn.Linear), f"{reason} must still reach from_pretrained"
    assert any(f"reason={reason}" in call.args[0] for call in log.info.call_args_list)
    assert log.warning.call_count == 0


def test_lazy_fallback_level_separates_a_family_property_from_an_environment_failure():
    """``lazy_incompatible_expert_layout`` is declared and supported (INFO); missing safetensors lost a wanted lazy
    path (warn)."""

    def _run(*, has_safetensors: bool):
        with (
            patch(f"{_EP_LOADING}.agree_lazy_load", lambda *a, **k: False),
            patch(f"{_EP_LOADING}.has_whole_model_weight_file", lambda *a, **k: has_safetensors),
            patch(f"{_EP_LOADING}._load_ep_model_huggingface", lambda *a, **k: nn.Linear(2, 2)),
            patch(f"{_EP_LOADING}.logger") as log,
        ):
            load_ep_model(_SOURCE, _ep_pc(), None, _KWARGS, preserve_checkpoint_precision=False)
        return log

    unmappable = _run(has_safetensors=True)
    assert unmappable.warning.call_count == 0
    assert any("lazy_incompatible_expert_layout" in call.args[0] for call in unmappable.info.call_args_list)

    no_safetensors = _run(has_safetensors=False)
    assert no_safetensors.warning.call_count == 1
    assert "no_safetensors" in no_safetensors.warning.call_args.args[0]


@pytest.mark.parametrize(
    ("has_safetensors", "reason"),
    [(False, "no_safetensors"), (True, "lazy_incompatible_expert_layout")],
)
def test_frozen_experts_off_the_lazy_loader_are_refused_with_the_cause(has_safetensors, reason):
    """Frozen banks load only lazily, and a checkpoint with no safetensors is not an expert layout problem."""
    with (
        patch(f"{_EP_LOADING}.agree_lazy_load", lambda *a, **k: False),
        patch(f"{_EP_LOADING}.has_whole_model_weight_file", lambda *a, **k: has_safetensors),
        pytest.raises(ValueError, match=rf"frozen_quantized_experts needs the lazy safetensors loader.*\({reason}\)"),
    ):
        load_ep_model(
            _SOURCE, _ep_pc(frozen_quantized_experts=True), None, _KWARGS, preserve_checkpoint_precision=False
        )


def test_load_ep_model_threads_revision():
    seen = {}

    def fake_hf_load(source, pc, ep_config, model_class, from_pretrained_kwargs, **kwargs):
        seen["hf"] = (source.name, from_pretrained_kwargs.get("revision"))
        return nn.Linear(2, 2)

    with (
        patch(f"{_EP_LOADING}.agree_lazy_load", return_value=False),
        patch(f"{_EP_LOADING}._load_ep_model_huggingface", fake_hf_load),
    ):
        load_ep_model(_SOURCE, _ep_pc(), None, _KWARGS, preserve_checkpoint_precision=False)

    assert seen["hf"] == ("org/repo", _REVISION)


def test_load_ep_model_lazy_path_reads_pinned_snapshot():
    seen = {}

    def fake_lazy(local_dir, ep_config, config, **kwargs):
        seen["lazy_dir"] = local_dir
        return nn.Linear(2, 2)

    with (
        # The rank-0 verdict, since this test's subject is the revision pin.
        patch(f"{_EP_LOADING}.agree_lazy_load", return_value=True),
        patch(f"{_EP_LOADING}.load_ep_model_lazy", fake_lazy),
    ):
        load_ep_model(_SOURCE, _ep_pc(), None, _KWARGS, preserve_checkpoint_precision=False)

    assert seen["lazy_dir"] == "/fake/pinned/snapshot"


def test_load_ep_cp_model_threads_revision():
    seen = {}

    def fake_load_ep_model(source, pc, model_class, from_pretrained_kwargs, **kwargs):
        seen["load"] = (source, from_pretrained_kwargs.get("revision"))
        return nn.Linear(2, 2)

    pc = _ep_pc(ep_config=lambda: SimpleNamespace(ep_size=2), cp_config=lambda: SimpleNamespace(cp_size=2))
    with (
        patch(f"{_CP_LOADING}.load_ep_model", fake_load_ep_model),
        patch(f"{_CP_LOADING}.UlyssesModel", side_effect=lambda model, cp_config: model),
    ):
        load_ep_cp_model(
            _SOURCE,
            pc,
            None,
            _KWARGS,
            preserve_checkpoint_precision=False,
        )

    assert seen["load"] == (_SOURCE, _REVISION)


def test_load_ep_tp_model_threads_revision():
    seen = {}

    def fake_load_ep_model(source, pc, model_class, from_pretrained_kwargs, **kwargs):
        seen["load"] = (source, from_pretrained_kwargs.get("revision"))
        model = nn.Linear(2, 2)
        model._device_mesh = None
        return model

    pc = _ep_pc(ep_size=2, tp_size=2, data_parallel_size=1)
    with (
        patch(f"{_TP_LOADING}.load_ep_model", fake_load_ep_model),
        patch(f"{_TP_LOADING}._apply_attention_only_tp"),
        patch(f"{_TP_LOADING}.install_moe_input_agreement"),
    ):
        load_ep_tp_model(_SOURCE, pc, None, _KWARGS, preserve_checkpoint_precision=False)

    assert seen["load"] == (_SOURCE, _REVISION)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
