"""No toolkit load is kernelized: transformers' default ``use_kernels`` swaps layer forwards for kernel-hub builds
fetched at the load, and its kernelize step refuses a meta device."""

import logging
import types

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

import scripts.training.embedding as embedding_script
from halo.configs.embedding import EmbeddingConfig
from halo.configs.script_arguments import ModelArguments
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.lazy_safetensors import meta_shell
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from tests.common.models import TINY_QWEN3_CONFIG


@pytest.fixture(autouse=True)
def transformers_default_kernel_switch(monkeypatch):
    """Each test runs on transformers' default switch: the training image bakes ``USE_HUB_KERNELS=NO``, which keeps
    every load unkernelized whatever the toolkit passes."""
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("tiny_qwen3")
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(Qwen3Config(**TINY_QWEN3_CONFIG)).save_pretrained(directory)
    return str(directory)


def test_the_coverage_gated_load_is_not_kernelized(checkpoint):
    assert not from_pretrained_verified(AutoModelForCausalLM, checkpoint, dtype=torch.float32).use_kernels


def test_the_meta_shell_is_the_unkernelized_meta_load(checkpoint, caplog):
    """Not the config-only fallback, which loses the load's weight tying and custom init."""
    config = Qwen3Config.from_pretrained(checkpoint)
    with caplog.at_level(logging.WARNING, logger=meta_shell.logger.name):
        shell = instantiate_on_meta(checkpoint, AutoModelForCausalLM, config, torch.float32, trust_remote_code=False)
    warnings = [record.getMessage() for record in caplog.records if record.name == meta_shell.logger.name]
    assert not warnings, warnings
    assert not shell.use_kernels
    assert all(param.is_meta for param in shell.parameters())


def test_the_embedding_scripts_own_load_is_not_kernelized(checkpoint, tmp_path):
    """sentence-transformers calls ``from_pretrained`` itself, outside the coverage-gated load."""
    runtime = types.SimpleNamespace(
        parallelism_config=types.SimpleNamespace(
            has_ep_group=False,
            is_tp_mode=False,
            needs_ep_layers=False,
            max_concurrent_loading=None,
            fp32_non_ep_params=False,
        ),
        model_source=checkpoint,
    )
    st_model = embedding_script.build_sentence_transformer(
        runtime,
        EmbeddingConfig(output_dir=str(tmp_path), bf16=False, use_cpu=True),
        ModelArguments(model_name_or_path=checkpoint),
        types.SimpleNamespace(reset_sinks=True, train_sinks=False),
    )
    assert not st_model[0].auto_model.use_kernels


def test_a_stock_load_is_kernelized_and_its_meta_load_refused(checkpoint):
    """Anti-vacuity: transformers' own default."""
    assert AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).use_kernels
    with pytest.raises(ValueError, match="Unsupported device type 'meta'"):
        AutoModelForCausalLM.from_pretrained(checkpoint, device_map="meta")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
