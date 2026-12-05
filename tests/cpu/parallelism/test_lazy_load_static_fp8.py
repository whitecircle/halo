#!/usr/bin/env python
"""A static-FP8 Mistral Small 4 release (``mistralai/Mistral-Small-4-119B-2603``) loads lazily, decoded to bf16 while
reading:
- the decode is the bf16 converter's (``convert_mistral4_bf16.py``) math, on a matrix's scalar and a bank's per-expert
  scales,
- the lazy load equals the lazy load of the converter's output bit for bit at ep1, on either half of the experts at
  ep2, and with fp32 experts, and consumes every ``_scale_inv`` and activation-scale key,
- no FP8 quantizer is built, and the loaded config and its save no longer claim FP8,
- a block grid, another family, a missing or misshapen scale and per-expert expert keys are refused at the gate, and
  an fp8 expert tensor is refused at the EP patcher.
Tiny random composites on CPU, EP patching stubbed where the load is under test."""

import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, Mistral3ForConditionalGeneration
from transformers.quantizers import quantizer_finegrained_fp8

import halo.model_loading.parallel.ep as ep_lazy_loader
import halo.model_loading.parallel.lazy_plan as lazy_plan
from halo.checkpoint.tools.fp8_dequant import run_dequant_conversion, static_fp8_rules
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.lowp.static_fp8 import dequantize_static_fp8
from halo.model_loading.lazy_safetensors.conversion import StaticFp8Decode
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, lazy_load_blocker
from tests.common.models import TINY_MISTRAL4_CONFIG
from tests.common.static_fp8 import STATIC_FP8_QUANTIZATION_CONFIG, quantize_static_fp8, write_static_fp8
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES

RUN_DTYPE = torch.bfloat16
EXPERTS = TINY_MISTRAL4_CONFIG["n_routed_experts"]


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


# ---------------------------------------------------------------------------------------------------------- decode


def test_decode_is_the_converters_math_on_a_matrix_and_a_bank():
    torch.manual_seed(0)
    for weight in (torch.randn(48, 32), torch.randn(6, 40, 32)):
        values, scale = quantize_static_fp8(weight)
        expected = (values.float() * (scale.float().view(-1, 1, 1) if weight.dim() == 3 else scale.float())).to(
            torch.bfloat16
        )
        decoded = StaticFp8Decode(("w_scale_inv",)).combine(values, [scale])
        assert _same_bits(decoded, expected)
        assert _same_bits(decoded, dequantize_static_fp8(values, scale, "w"))


def test_decode_scales_in_fp32_and_rounds_once():
    """The release's scales are bf16, and an fp8 value times one is exact in bf16 too. An fp32 scale is not, so a
    decode that rounded the scale or the product to bf16 first would differ here."""
    g = torch.Generator().manual_seed(1)
    for shape, scale_shape in (((48, 32), ()), ((6, 40, 32), (6, 1, 1))):
        values = torch.randn(shape, generator=g).to(torch.float8_e4m3fn)
        scale = torch.rand(scale_shape, generator=g) * 0.01 + 1e-3
        reference = (values.float() * scale).to(torch.bfloat16)
        bf16_first = values.to(torch.bfloat16) * scale.to(torch.bfloat16)
        assert not torch.equal(reference, bf16_first), "the fixture must tell the two orders apart"
        assert _same_bits(StaticFp8Decode(("w_scale_inv",)).combine(values, [scale]), reference)


def test_decode_refuses_a_tensor_that_is_not_fp8():
    with pytest.raises(ValueError, match="expected float8_e4m3fn values"):
        StaticFp8Decode(("w_scale_inv",)).combine(torch.ones(4, 4, dtype=torch.bfloat16), [torch.ones(())])


# ------------------------------------------------------------------------------------------------------ checkpoints


def _bf16_save(path) -> str:
    torch.manual_seed(0)
    TINY_MOE_VLM_FAMILIES["mistral3"].build({}).to(RUN_DTYPE).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> str:
    path = _bf16_save(tmp_path_factory.mktemp("mistral4_static_fp8"))
    assert write_static_fp8(path)
    return path


@pytest.fixture(scope="module")
def converted(release, tmp_path_factory) -> str:
    """The converter's bf16 output from the same release."""
    out = tmp_path_factory.mktemp("converted") / "bf16"
    run_dequant_conversion(release, str(out), tool="convert_mistral4_bf16", rules=static_fp8_rules)
    return str(out)


@pytest.fixture(autouse=True)
def _stub_ep_patching(monkeypatch):
    """EP patching needs DeepEP and process groups; the load itself does not."""
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)


def _ep_config(ep_size: int, *, rank: int = 0, fp32_experts: bool = False) -> EPConfig:
    config = EPConfig(
        ep_size=ep_size,
        stage_world_size=ep_size,
        nvlink_domain_size=ep_size,
        experts_fsdp_managed=ep_size == 1,
        fp32_experts=fp32_experts,
    )
    config.dispatch_ep_rank = rank
    return config


def _lazy(path: str, ep_size: int = 1, *, rank: int = 0, fp32_experts: bool = False, config=None):
    return load_ep_model_lazy(
        path,
        _ep_config(ep_size, rank=rank, fp32_experts=fp32_experts),
        config if config is not None else AutoConfig.from_pretrained(path),
        dtype=RUN_DTYPE,
        trust_remote_code=False,
        model_class=Mistral3ForConditionalGeneration,
    )


def _mismatches(lazy_sd: dict, reference_sd: dict) -> list[str]:
    assert set(lazy_sd) == set(reference_sd)
    return [key for key in lazy_sd if not _same_bits(lazy_sd[key], reference_sd[key])]


def test_the_release_passes_the_lazy_gate(release, converted):
    assert lazy_load_blocker(release) is None
    assert lazy_load_blocker(converted) is None


@pytest.mark.parametrize(("ep_size", "rank"), [(1, 0), (2, 0), (2, 1)], ids=["ep1", "ep2_rank0", "ep2_rank1"])
def test_lazy_load_equals_the_lazy_load_of_the_converters_output(release, converted, ep_size, rank):
    """Every tensor, bit for bit, the expert banks on the rank's half of the experts with the matching half of each
    per-expert scale vector."""
    lazy_sd = _lazy(release, ep_size, rank=rank).state_dict()
    reference = _lazy(converted, ep_size, rank=rank).state_dict()
    assert not _mismatches(lazy_sd, reference)
    banks = [key for key in lazy_sd if key.endswith(("experts.gate_up_proj", "experts.down_proj"))]
    assert banks and all(lazy_sd[key].shape[0] == EXPERTS // ep_size for key in banks)
    assert {lazy_sd[key].dtype for key in banks} == {RUN_DTYPE}
    assert not any(t.is_meta for t in lazy_sd.values())


def test_fp32_experts_hold_the_decoded_values(release, converted):
    """At ep2, as FSDP-managed ep1 experts ignore fp32_experts. The decode rounds to bf16 as the converter does, so the
    fp32 masters equal the converted checkpoint's."""
    lazy_sd = _lazy(release, 2, fp32_experts=True).state_dict()
    reference = _lazy(converted, 2, fp32_experts=True).state_dict()
    banks = [key for key in lazy_sd if key.endswith(("experts.gate_up_proj", "experts.down_proj"))]
    assert banks and {lazy_sd[key].dtype for key in banks} == {torch.float32}
    assert not _mismatches(lazy_sd, reference)


def test_the_load_consumes_every_scale_and_activation_scale_key(release, caplog):
    with caplog.at_level("WARNING", logger=lazy_plan.logger.name):
        _lazy(release)
    unexpected = [r.getMessage() for r in caplog.records if "align to no model tensor" in r.getMessage()]
    assert not unexpected, unexpected


def test_no_fp8_quantizer_is_built(release, monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("the lazy load built an FP8 quantizer")

    monkeypatch.setattr(quantizer_finegrained_fp8.FineGrainedFP8HfQuantizer, "__init__", refuse)
    assert getattr(_lazy(release), "hf_quantizer", None) is None


def test_loaded_config_and_its_save_no_longer_claim_fp8(release, converted, tmp_path):
    run_config = AutoConfig.from_pretrained(release)
    assert run_config.quantization_config is not None
    model = _lazy(release, config=run_config)
    assert getattr(run_config, "quantization_config", None) is None
    assert getattr(model.config, "quantization_config", None) is None
    model.save_pretrained(tmp_path / "saved")
    assert "quantization_config" not in json.loads((tmp_path / "saved" / "config.json").read_text())
    reloaded = Mistral3ForConditionalGeneration.from_pretrained(tmp_path / "saved", dtype=RUN_DTYPE)
    assert getattr(reloaded, "hf_quantizer", None) is None
    assert not _mismatches(reloaded.state_dict(), _lazy(converted).state_dict())


# ------------------------------------------------------------------------------------------------------- refusals


def _variant(release: str, tmp_path, name: str, *, config: dict | None = None, edit=None) -> str:
    path = tmp_path / name
    shutil.copytree(release, path)
    if config is not None:
        merged = {**json.loads((path / "config.json").read_text()), **config}
        (path / "config.json").write_text(json.dumps(merged))
    if edit is not None:
        for weights_file in sorted(path.glob("*.safetensors")):
            state = load_file(weights_file)
            edit(state)
            save_file(state, weights_file, metadata={"format": "pt"})
    return str(path)


def _drop_one_scale(state: dict) -> None:
    key = next(k for k in sorted(state) if k.endswith("experts.down_proj_scale_inv"))
    del state[key]


def _misshape_one_scale(state: dict) -> None:
    key = next(k for k in sorted(state) if k.endswith("experts.down_proj_scale_inv"))
    state[key] = state[key].reshape(-1)[:2].clone()


@pytest.mark.parametrize(
    ("name", "config", "edit"),
    [
        (
            "block_grid",
            {"quantization_config": {**STATIC_FP8_QUANTIZATION_CONFIG, "weight_block_size": [128, 128]}},
            None,
        ),
        ("other_format", {"quantization_config": {**STATIC_FP8_QUANTIZATION_CONFIG, "fmt": "e5m2"}}, None),
        ("missing_scale", None, _drop_one_scale),
        ("misshapen_scale", None, _misshape_one_scale),
    ],
)
def test_a_release_the_decode_does_not_fit_is_refused_at_the_gate(release, tmp_path, name, config, edit):
    assert lazy_load_blocker(_variant(release, tmp_path, name, config=config, edit=edit)) == LAZY_QUANTIZED


def test_another_family_with_static_fp8_is_refused_at_the_gate(release, tmp_path):
    """The release's weights and quantization under a family whose spec does not opt in."""
    assert (
        lazy_load_blocker(_variant(release, tmp_path, "qwen3_moe", config={"model_type": "qwen3_moe"}))
        == LAZY_QUANTIZED
    )


def test_per_expert_expert_keys_are_refused_at_the_gate(release, tmp_path):
    """The expert fuser reads per-expert keys raw, with no fan-in, so such a release is refused before it."""

    def split_banks(state: dict) -> None:
        """Every expert its own fp8 matrix with a fitting scalar scale, so only the layout is at fault."""
        for key in [k for k in state if k.endswith("experts.down_proj")]:
            bank, scale = state.pop(key), state.pop(f"{key}_scale_inv").reshape(-1)
            del state[f"{key}_activation_scale"]
            for expert in range(bank.shape[0]):
                name = f"{key.removesuffix('down_proj')}{expert}.down_proj.weight"
                state[name], state[f"{name}_scale_inv"] = bank[expert].clone(), scale[expert].clone()

    path = _variant(release, tmp_path, "per_expert", edit=split_banks)
    index = tmp_path / "per_expert" / "model.safetensors.index.json"
    if index.exists():
        index.unlink()
    assert lazy_load_blocker(path) == LAZY_QUANTIZED


def test_the_ep_patcher_refuses_an_fp8_expert_tensor():
    """What a release the gate refuses reaches: ``from_pretrained`` leaves its weights fp8, which
    ``is_floating_point()`` alone would pass to the EP layer as bf16."""
    torch.manual_seed(0)
    model = TINY_MOE_VLM_FAMILIES["mistral3"].build({}).to(RUN_DTYPE)
    (name, bank) = next((n, p) for n, p in model.named_parameters() if n.endswith("experts.gate_up_proj"))
    bank.data = bank.data.to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="non-float or fp8 expert tensor"):
        apply_ep_layers(model, _ep_config(2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
