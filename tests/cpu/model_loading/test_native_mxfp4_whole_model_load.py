#!/usr/bin/env python
"""A native MXFP4 gpt-oss checkpoint (the ``openai/gpt-oss-*`` layout) loads whole through ``from_pretrained_verified``
dequantized to bf16 on a GPU host, as on a CPU one. On a CUDA device transformers' MXFP4 quantizer keeps the experts
quantized whenever ``kernels`` imports, so the rows below fake a Blackwell host on CPU: CUDA available, compute
capability 10.0, a CUDA accelerator."""

import shutil

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM, Mxfp4Config
from transformers.quantizers.auto import AutoHfQuantizer
from transformers.utils.import_utils import is_kernels_available

from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.native_mxfp4 import write_native_mxfp4

_HOST_CAPABILITY = (10, 0)


@pytest.fixture(scope="module")
def bf16_checkpoint(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("tiny_gpt_oss_bf16")
    torch.manual_seed(0)
    GptOssForCausalLM(GptOssConfig(**TINY_GPTOSS_CONFIG)).to(torch.bfloat16).save_pretrained(directory)
    return str(directory)


@pytest.fixture(scope="module")
def mxfp4_checkpoint(tmp_path_factory, bf16_checkpoint) -> str:
    directory = tmp_path_factory.mktemp("tiny_gpt_oss_mxfp4")
    shutil.copytree(bf16_checkpoint, directory, dirs_exist_ok=True)
    write_native_mxfp4(directory)
    return str(directory)


@pytest.fixture(scope="module")
def dequantized_state(mxfp4_checkpoint) -> dict[str, torch.Tensor]:
    """transformers' own dequantize, asked for, on this CPU host."""
    model = GptOssForCausalLM.from_pretrained(
        mxfp4_checkpoint, dtype=torch.bfloat16, use_kernels=False, quantization_config=Mxfp4Config(dequantize=True)
    )
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


@pytest.fixture
def cuda_host(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: _HOST_CAPABILITY)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args, **kwargs: torch.device("cuda"))


def test_the_stock_quantizer_keeps_mxfp4_on_a_cuda_host_exactly_where_kernels_imports(mxfp4_checkpoint, cuda_host):
    """The premise the faked host must reach: the quantizer dequantizes by itself only without ``kernels``, which the
    images ship since the transformers 5.26.0 pin."""
    config = GptOssConfig.from_pretrained(mxfp4_checkpoint)
    quantizer = AutoHfQuantizer.from_config(config.quantization_config, pre_quantized=True)
    quantizer.validate_environment(device_map=None)
    assert quantizer.quantization_config.dequantize is not is_kernels_available()


@pytest.mark.parametrize("config_passed", [False, True], ids=["config_from_checkpoint", "config_passed"])
def test_a_whole_model_load_dequantizes_on_a_cuda_host(mxfp4_checkpoint, dequantized_state, cuda_host, config_passed):
    kwargs = {"config": GptOssConfig.from_pretrained(mxfp4_checkpoint)} if config_passed else {}
    model = from_pretrained_verified(GptOssForCausalLM, mxfp4_checkpoint, dtype=torch.bfloat16, **kwargs)
    assert getattr(model, "hf_quantizer", None) is None
    assert getattr(model.config, "quantization_config", None) is None
    state = model.state_dict()
    assert state.keys() == dequantized_state.keys()
    differ = [name for name, tensor in dequantized_state.items() if not torch.equal(state[name], tensor)]
    assert not differ, differ


def test_the_guard_judges_the_load_under_the_dequantize_the_mxfp4_default_passes(mxfp4_checkpoint, cuda_host):
    """The quantization guard runs after the MXFP4 default, on the loading attributes transformers receives: it admits
    gpt-oss's MXFP4 on a whole-model load only under a dequantize, which on this host the default alone asks for. Run
    before it, the guard would refuse every plain load; a caller's own MXFP4 config without one, under which
    transformers keeps the experts as MXFP4 modules, is refused before any weight is read."""

    def no_weights(*args, **kwargs):
        raise AssertionError("from_pretrained ran before the refusal")

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(GptOssForCausalLM, "from_pretrained", no_weights)
        with pytest.raises(
            ValueError, match=r"passes transformers no MXFP4 dequantize.*Mxfp4Config\(dequantize=True\)"
        ):
            from_pretrained_verified(
                GptOssForCausalLM, mxfp4_checkpoint, dtype=torch.bfloat16, quantization_config=Mxfp4Config()
            )
    model = from_pretrained_verified(GptOssForCausalLM, mxfp4_checkpoint, dtype=torch.bfloat16)
    assert getattr(model, "hf_quantizer", None) is None


def test_a_bf16_checkpoint_loads_unquantized_on_a_cuda_host(bf16_checkpoint, cuda_host):
    """Only a checkpoint declaring MXFP4 gets the dequantize: one passed for a bf16 checkpoint quantizes it on load."""
    model = from_pretrained_verified(GptOssForCausalLM, bf16_checkpoint, dtype=torch.bfloat16)
    assert getattr(model, "hf_quantizer", None) is None
    assert getattr(model.config, "quantization_config", None) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
