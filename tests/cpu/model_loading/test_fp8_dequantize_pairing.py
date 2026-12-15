"""Under "dequantize": true transformers decodes an fp8 tensor only as a ``…weight`` beside a scale it pairs with it, and
casts any other by value with no error. The load refuses, before transformers opens a shard and on every rank, an fp8
tensor with no such scale and an fp8 expert bank, and loads every layout whose tensors it pairs as transformers does."""

from __future__ import annotations

import datetime
import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, FineGrainedFP8Config, Qwen3MoeConfig, Qwen3MoeForCausalLM

from halo.checkpoint.tools.block_fp8_export import export_block_fp8_checkpoint
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX, quantize_block_fp8
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.whole_model import load_whole_model
from halo.model_loading.quantization_routes import reject_undecodable_quantization
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_MOE_CONFIG
from tests.common.quantized_checkpoints import (
    FINEGRAINED_FP8_CONFIG,
    finegrained_fp8,
    requantize_checkpoint,
    write_tiny_qwen3,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_DEQUANTIZE = {**FINEGRAINED_FP8_CONFIG, "dequantize": True}
# Block fp8 keeps a weight within a few percent; a code cast by value lands thousands of times off.
_DECODED_RELERR = 0.1
_UNPAIRED = "model.layers.0.mlp.down_proj.weight"
_WORLD_SIZE = 2
# A refusal must reach the peer through the node load's join well inside this, not as a collective timeout.
_PG_TIMEOUT = datetime.timedelta(seconds=60)


class _ReadsNoWeight:
    """A model class whose load fails the test: a refusal must come before transformers opens a shard."""

    @classmethod
    def from_pretrained(cls, *_args, **_kwargs):
        raise AssertionError("the load reached from_pretrained past the guard")


def _guarded(path: str, model_class=AutoModelForCausalLM):
    """The whole-model loaders' body, the guard included, on CPU."""
    config = AutoConfig.from_pretrained(path)
    return from_pretrained_verified(model_class, path, config=config, dtype=torch.bfloat16, device_map="cpu")


def _rewrite(path: str, rewrite) -> None:
    """``path``'s single shard with each ``(key, tensor)`` replaced by what ``rewrite`` returns for it."""
    weights = os.path.join(path, "model.safetensors")
    rewritten = {}
    for key, tensor in load_file(weights).items():
        rewritten.update(rewrite(key, tensor))
    save_file(rewritten, weights, metadata={"format": "pt"})


def _set_quantization_config(path: str, settings: dict) -> None:
    config_file = os.path.join(path, "config.json")
    with open(config_file) as handle:
        config = json.load(handle)
    config["quantization_config"] = settings
    with open(config_file, "w") as handle:
        json.dump(config, handle, indent=2)


def _dense(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    """A tiny Qwen3 in transformers' fine-grained FP8 (``weight_scale_inv``), and its bf16 weights."""
    source = str(tmp_path / "bf16")
    reference = write_tiny_qwen3(source)
    return requantize_checkpoint(source, str(tmp_path / "fp8"), _DEQUANTIZE, finegrained_fp8), reference


def _respelled(spelling: str, dtype: torch.dtype | None):
    """Each ``<stem>.weight_scale_inv`` stored as ``<stem>.<spelling>``, as DeepSeek-V4 (``scale``, ue8m0) and Mistral
    Large 4 (``qscale_weight``) ship their scales."""

    def build(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
        path, reference = _dense(tmp_path)

        def respell(key: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
            if not key.endswith(".weight" + SCALE_SUFFIX):
                return {key: tensor}
            stem = key.removesuffix(".weight" + SCALE_SUFFIX)
            return {f"{stem}.{spelling}": tensor if dtype is None else tensor.to(dtype)}

        _rewrite(path, respell)
        return path, reference

    return build


def _scales_in_their_own_shard(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    """Every scale in a second shard, apart from its weight, under an index."""
    path, reference = _dense(tmp_path)
    weights = os.path.join(path, "model.safetensors")
    tensors = load_file(weights)
    os.remove(weights)
    shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    scales = {key: tensor for key, tensor in tensors.items() if key.endswith(SCALE_SUFFIX)}
    rest = {key: tensor for key, tensor in tensors.items() if key not in scales}
    for shard, part in zip(shards, (rest, scales), strict=True):
        save_file(part, os.path.join(path, shard), metadata={"format": "pt"})
    weight_map = {**dict.fromkeys(rest, shards[0]), **dict.fromkeys(scales, shards[1])}
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as handle:
        json.dump({"metadata": {}, "weight_map": weight_map}, handle)
    return path, reference


def _static_per_matrix(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    """One scalar ``weight_scale_inv`` per matrix and no block grid, as Mistral's static FP8 stores a dense model."""
    source = str(tmp_path / "bf16")
    reference = write_tiny_qwen3(source)

    def per_matrix(key: str, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        scale = weight.float().abs().amax() / E4M3_MAX
        return {key: (weight.float() / scale).to(torch.float8_e4m3fn), key + SCALE_SUFFIX: scale.reshape(())}

    settings = {"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": None, "dequantize": True}
    return requantize_checkpoint(source, str(tmp_path / "fp8"), settings, per_matrix), reference


def _per_expert_moe(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    """A tiny Qwen3-MoE whose experts ship one fp8 matrix each, as Qwen's and GLM's FP8 MoE releases do."""
    source = str(tmp_path / "bf16")
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**TINY_QWEN3_MOE_CONFIG)).to(torch.bfloat16)
    model.save_pretrained(source)
    reference = {key: value.detach().clone() for key, value in model.state_dict().items()}
    return requantize_checkpoint(source, str(tmp_path / "fp8"), _DEQUANTIZE, finegrained_fp8), reference


def _block_fp8_export(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    """Halo's own block-FP8 serving export of a tiny Qwen3.5-MoE, its experts split per expert, read back under
    "dequantize": true."""
    source, export = str(tmp_path / "bf16"), str(tmp_path / "fp8")
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_5_moe_text"]).to(torch.bfloat16)
    model.save_pretrained(source)
    reference = {key: value.detach().clone() for key, value in model.state_dict().items()}
    export_block_fp8_checkpoint(source, export)
    with open(os.path.join(export, "config.json")) as handle:
        settings = json.load(handle)["quantization_config"]
    _set_quantization_config(export, {**settings, "dequantize": True})
    return export, reference


_PAIRED_LAYOUTS = {
    "weight_scale_inv": _dense,
    "scale_ue8m0": _respelled("scale", torch.float8_e8m0fnu),
    "qscale_weight": _respelled("qscale_weight", None),
    "scales_in_another_shard": _scales_in_their_own_shard,
    "static_per_matrix": _static_per_matrix,
    "per_expert_moe": _per_expert_moe,
    "block_fp8_export": _block_fp8_export,
}


def _relerr(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("layout", list(_PAIRED_LAYOUTS))
def test_a_layout_transformers_pairs_loads_as_transformers_loads_it(layout, tmp_path):
    """The guard admits it unchanged: the guarded load equals transformers' own bit for bit, and each fp8 weight is
    decoded rather than cast, so the pairing the guard reads is the one transformers runs."""
    path, reference = _PAIRED_LAYOUTS[layout](tmp_path)
    loaded = _guarded(path).state_dict()
    unguarded = AutoModelForCausalLM.from_pretrained(
        path, config=AutoConfig.from_pretrained(path), dtype=torch.bfloat16, device_map="cpu", use_kernels=False
    ).state_dict()
    assert loaded.keys() == unguarded.keys()
    differ = [key for key in loaded if not torch.equal(loaded[key], unguarded[key])]
    assert not differ, f"the guarded load differs from transformers' own on {differ[:5]}"
    matrices = [key for key in reference if reference[key].dim() >= 2]
    assert matrices, "the layout holds no matrix to check"
    worst = max(matrices, key=lambda key: _relerr(loaded[key], reference[key]))
    assert _relerr(loaded[worst], reference[worst]) < _DECODED_RELERR, (
        f"{worst}: relative error {_relerr(loaded[worst], reference[worst]):.3g} against the bf16 weights, as of a "
        f"code cast by value"
    )


def _without_scale(key: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    return {} if key == _UNPAIRED + SCALE_SUFFIX else {key: tensor}


def _spelled_weight_scale(key: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    """ModelOpt's ``weight_scale``, a spelling transformers' fp8 quantizer does not rename to its own."""
    if key != _UNPAIRED + SCALE_SUFFIX:
        return {key: tensor}
    return {key.removesuffix(SCALE_SUFFIX) + "_scale": tensor}


@pytest.mark.parametrize("layout", [_dense, _static_per_matrix], ids=["block", "static_per_matrix"])
@pytest.mark.parametrize("rewrite", [_without_scale, _spelled_weight_scale], ids=["no_scale", "weight_scale"])
def test_an_fp8_weight_without_a_scale_transformers_pairs_is_refused_before_any_read(layout, rewrite, tmp_path):
    """transformers would cast that weight's codes by value into its bf16 parameter and report nothing, under a block
    grid or one scale per matrix."""
    path, _ = layout(tmp_path)
    _rewrite(path, rewrite)
    where = rf"none of {_UNPAIRED}_scale_inv, .*down_proj\.scale, .*down_proj\.qscale_weight is stored"
    with pytest.raises(ValueError, match=rf"{_UNPAIRED}: an fp8 tensor with no scale .*\({where}\).*BF16 sibling"):
        _guarded(path, _ReadsNoWeight)


def test_the_callers_dequantize_request_checks_the_scales_too(tmp_path):
    """The DeepSeek-V4 converter passes FineGrainedFP8Config(dequantize=True) over a config.json that asks for none."""
    path, _ = _dense(tmp_path)
    _rewrite(path, _without_scale)
    _set_quantization_config(path, FINEGRAINED_FP8_CONFIG)
    with pytest.raises(ValueError, match=rf"{_UNPAIRED}: an fp8 tensor with no scale"):
        from_pretrained_verified(
            _ReadsNoWeight,
            path,
            config=AutoConfig.from_pretrained(path),
            quantization_config=FineGrainedFP8Config(dequantize=True),
            dtype=torch.bfloat16,
            device_map="cpu",
        )


def test_an_fp8_tensor_not_named_weight_is_refused_beside_a_scale_inv(tmp_path):
    """transformers' dequantize attaches to ``…weight`` names alone, so ``<name>_scale_inv`` beside another name is
    never read."""
    path, _ = _dense(tmp_path)
    quantized, scale = quantize_block_fp8(torch.randn(128, 128))
    weights = os.path.join(path, "model.safetensors")
    save_file(
        {**load_file(weights), "model.table": quantized, "model.table" + SCALE_SUFFIX: scale},
        weights,
        metadata={"format": "pt"},
    )
    with pytest.raises(ValueError, match=r"model\.table: an fp8 tensor with no scale .*decodes only a name ending in"):
        reject_undecodable_quantization(path)


def _step3p7_banks(tmp_path) -> str:
    """Step-3.7-Flash-FP8's layout: ``moe.{gate,up,down}_proj.weight`` banks ``[E, N, K]``, each beside its
    ``weight_scale_inv``, which the family's conversion pairs for gate and up and renames apart for down."""
    path = str(tmp_path / "step3p7")
    torch.manual_seed(0)
    tiny_family_model(TINY_MOE_FAMILIES["step3p7"]).to(torch.bfloat16).save_pretrained(path)
    banks = []

    def quantize_banks(key: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        if tensor.dim() != 3 or ".moe." not in key:
            return {key: tensor}
        banks.append(key)
        quantized, scale = quantize_block_fp8(tensor)
        return {key: quantized, key + SCALE_SUFFIX: scale}

    _rewrite(path, quantize_banks)
    assert any(key.endswith(".moe.down_proj.weight") for key in banks), banks
    _set_quantization_config(path, _DEQUANTIZE)
    return path


def _fused_bank(tmp_path) -> str:
    """A fused bank stored under its parameter's name, beside its ``_scale_inv``: no conversion pairs the two."""
    path, _ = _dense(tmp_path)
    quantized, scale = quantize_block_fp8(torch.randn(4, 256, 128))
    bank = "model.layers.0.mlp.experts.gate_up_proj"
    weights = os.path.join(path, "model.safetensors")
    save_file({**load_file(weights), bank: quantized, bank + SCALE_SUFFIX: scale}, weights, metadata={"format": "pt"})
    return path


@pytest.mark.parametrize("build", [_step3p7_banks, _fused_bank], ids=["step3p7", "fused_bank"])
def test_an_fp8_expert_bank_is_refused_before_any_read_even_beside_its_scale(build, tmp_path):
    with pytest.raises(ValueError, match=r"an fp8 expert bank of shape \[.*casts any other by value.*BF16 sibling"):
        _guarded(build(tmp_path), _ReadsNoWeight)


def _whole_load(path: str):
    """The joined whole-model load the single-GPU, FSDP2, CP and eager-EP loaders run."""
    return load_whole_model(
        AutoModelForCausalLM,
        ModelSource(path, None, path),
        SimpleNamespace(max_concurrent_loading=1, fp32_non_ep_params=False),
        load_phase="Model load",
        ep_config=None,
        config=AutoConfig.from_pretrained(path),
        dtype=torch.bfloat16,
    )


def _rank_outcome(rank: int, tmp_dir: str, malformed_ranks: tuple[int, ...]) -> None:
    path = os.path.join(tmp_dir, "malformed" if rank in malformed_ranks else "well_formed")
    try:
        _whole_load(path)
        result = "RETURNED"
    except Exception as exc:  # The outcome under test is the raise itself.
        result = f"{type(exc).__name__}: {exc}"
    with open(os.path.join(tmp_dir, f"rank{rank}.txt"), "w") as handle:
        handle.write(result)


@pytest.mark.parametrize("malformed_ranks", [(0, 1), (1,)], ids=["every_rank", "one_rank"])
def test_a_refusal_raises_on_every_rank_of_the_joined_load(malformed_ranks, tmp_path):
    """Each rank reads its own copy's headers. A rank whose copy lacks a scale raises the refusal; a peer whose copy
    is whole raises through the node load's join instead of waiting in a collective."""
    well_formed, _ = _dense(tmp_path / "well_formed_src")
    os.rename(well_formed, tmp_path / "well_formed")
    malformed, _ = _dense(tmp_path / "malformed_src")
    _rewrite(malformed, _without_scale)
    os.rename(malformed, tmp_path / "malformed")
    run_gloo_ranks(_rank_outcome, _WORLD_SIZE, str(tmp_path), malformed_ranks, pg_timeout=_PG_TIMEOUT)
    refusal = f"ValueError: {_UNPAIRED}: an fp8 tensor with no scale"
    for rank in range(_WORLD_SIZE):
        outcome = (tmp_path / f"rank{rank}.txt").read_text()
        if rank in malformed_ranks:
            assert outcome.startswith(refusal), f"rank {rank}: {outcome[:300]}"
        else:
            assert outcome.startswith("RuntimeError: Model load from"), f"rank {rank}: {outcome[:300]}"
            assert refusal in outcome, f"rank {rank} must carry the peer's refusal: {outcome[:300]}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
