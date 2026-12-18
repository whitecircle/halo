#!/usr/bin/env python
"""The policy load reads its tokenizer from ``tokenizer_subfolder`` when it is set, and makes today's call, keyword for
keyword, when it is not."""

from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig, PretrainedConfig

from halo.configs.script_arguments import ModelArguments
from halo.entrypoints import model_setup
from halo.model_loading.parallel import loader
from halo.model_loading.parallel.model_source import ModelSource
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.parallelism import make_parallelism_config

SOURCE = "org/model"
SUBFOLDER = "tokenizer-compat"


class _Recorded(Exception):
    """Stops a load at the recorded call."""


def _recorder(calls: list):
    def from_pretrained(*args, **kwargs):
        calls.append((args, kwargs))
        raise _Recorded

    return SimpleNamespace(from_pretrained=from_pretrained)


def _subfolder_keywords(kwargs: dict) -> dict:
    """The keywords beyond today's call, the empty config compared by type."""
    return {key: type(value) if key == "config" else value for key, value in kwargs.items()}


@pytest.mark.parametrize("subfolder", [None, SUBFOLDER], ids=["unset", "set"])
def test_the_policy_load_passes_the_subfolder_only_when_set(monkeypatch, subfolder):
    calls = []
    monkeypatch.setattr(loader, "configure_float32_matmul_precision", lambda: None)
    monkeypatch.setattr(loader, "resolve_model_source", lambda name, revision, **k: ModelSource(name, "abc", name))
    monkeypatch.setattr(
        loader, "resolve_build_config", lambda *a, **k: AutoConfig.for_model("qwen3", **TINY_QWEN3_CONFIG)
    )
    monkeypatch.setattr(loader, "resolve_attn_implementation", lambda *a, **k: "sdpa")
    monkeypatch.setattr(loader, "AutoTokenizer", _recorder(calls))
    with pytest.raises(_Recorded):
        loader.load_distributed_model(
            SOURCE,
            parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1, use_grouped_gemm=False),
            dtype=torch.float32,
            trust_remote_code=False,
            tokenizer_subfolder=subfolder,
        )
    [(args, kwargs)] = calls
    today = {"trust_remote_code": False, "revision": "abc"}
    assert args == (SOURCE,)
    if subfolder is None:
        assert kwargs == today
    else:
        assert _subfolder_keywords(kwargs) == {**today, "subfolder": SUBFOLDER, "config": PretrainedConfig}


@pytest.mark.parametrize("subfolder", [None, SUBFOLDER], ids=["unset", "set"])
def test_the_multimodal_path_reads_only_its_fallback_tokenizer_from_the_subfolder(monkeypatch, subfolder):
    """The processor keeps today's call: a subfolder holds no processor file, so AutoProcessor would build no processor
    from it. Only the tokenizer a processor without one falls back to takes the subfolder."""
    processor_calls, tokenizer_calls = [], []
    monkeypatch.setattr(model_setup, "hub_metadata_main_first", lambda tag, fetch: fetch(local_files_only=False))
    monkeypatch.setattr(model_setup, "AutoProcessor", _recorder(processor_calls))
    monkeypatch.setattr(model_setup, "AutoTokenizer", _recorder(tokenizer_calls))
    model_config = ModelArguments(model_name_or_path=SOURCE, model_revision="abc", tokenizer_subfolder=subfolder)
    with pytest.raises(_Recorded):
        model_setup.load_vlm_processor(model_config, required=True)
    monkeypatch.setattr(model_setup, "load_vlm_processor", lambda *a, **k: None)
    with pytest.raises(_Recorded):
        model_setup._load_vlm_model_and_processor(None, None, model_config, None, vlm_run=False, attn_default=None)
    today = {"trust_remote_code": False, "revision": "abc", "local_files_only": False}
    [(processor_args, processor_kwargs)], [(tokenizer_args, tokenizer_kwargs)] = processor_calls, tokenizer_calls
    assert processor_args == tokenizer_args == (SOURCE,)
    assert processor_kwargs == today
    if subfolder is None:
        assert tokenizer_kwargs == today
    else:
        assert _subfolder_keywords(tokenizer_kwargs) == {**today, "subfolder": SUBFOLDER, "config": PretrainedConfig}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
