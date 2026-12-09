#!/usr/bin/env python
"""Muse Spark's EP layer over the frozen banks of its NVFP4 release (ModelOpt's layout, one global scale per expert and
gate/up half): the stock block's function on the decoded weights, banks that take no gradient, bf16 layers beside
packed ones, the latent wire width off a packed container, and what frozen banks refuse on this family."""

import copy
import json
import os
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import MuseSparkMoE

from halo.distributed.expert_parallel.families.muse_spark import EPMuseSparkMoELayer
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.model_loading.parallel.load_rules import reject_unsupported_model
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.models.moe.family_specs import MUSE_SPARK
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.inkling2 import tiny_inkling2_config, write_tiny_inkling2_release
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.muse_spark_release import (
    EXPERTS_KEY,
    PROJECTION_GROUPS,
    TINY_MUSE_SPARK_FLOAT_LAYERS,
    TINY_MUSE_SPARK_PACKED_LAYERS,
    UP_HALF_GAIN,
    PackedBank,
    decode_modelopt_nvfp4,
    quantize_modelopt_nvfp4,
    write_tiny_muse_spark_release,
)
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import fill_release_scale_bias, word_level_tokenizer
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

E = TINY_MUSE_SPARK_TEXT_CONFIG["num_local_experts"]
LATENT = TINY_MUSE_SPARK_TEXT_CONFIG["moe_hidden_size"]
M = TINY_MUSE_SPARK_TEXT_CONFIG["moe_intermediate_size"]
H = TINY_MUSE_SPARK_TEXT_CONFIG["hidden_size"]
TOKENS = (2, 32)
SLOTS = MUSE_SPARK.frozen_expert_slots
PATHS = ("loop", "grouped")


class TinyRelease(NamedTuple):
    release: Path
    reference: Path
    single_file: bool


def _block() -> MuseSparkMoE:
    """fp32 weights, the norms off their zero init, the bias at the release's scale, and an up half wider than its
    gate half, so the two global scales of an expert differ."""
    torch.manual_seed(0)
    block = MuseSparkMoE(MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    fill_release_scale_bias(block)
    with torch.no_grad():
        block.experts.gate_up_proj[:, M:] *= UP_HALF_GAIN
    return block


def _packed(block: MuseSparkMoE) -> dict[str, PackedBank]:
    generator = torch.Generator().manual_seed(5)
    return {
        slot.weight: quantize_modelopt_nvfp4(
            getattr(block.experts, slot.weight).data, PROJECTION_GROUPS[slot.weight], generator
        )
        for slot in SLOTS
    }


def _hold_packed(experts: nn.Module, banks: dict[str, PackedBank]) -> None:
    """``experts`` as the frozen loader leaves a packed container: each slot's codes, block scales and global."""
    for slot in SLOTS:
        bank = banks[slot.weight]
        del experts._parameters[slot.weight]
        experts.register_buffer(slot.weight, bank.codes)
        experts.register_buffer(slot.scale, bank.block_scales)
        experts.register_buffer(slot.global_scale, bank.global_scale)


def _reference_and_frozen(banks_edit=None) -> tuple[MuseSparkMoE, MuseSparkMoE]:
    """The stock block on the decoded weights, and its twin whose container holds the packed slots; ``banks_edit``
    alters the twin's banks after the reference decodes the true ones."""
    reference = _block()
    frozen = copy.deepcopy(reference)
    banks = _packed(reference)
    for slot in SLOTS:
        getattr(reference.experts, slot.weight).data = decode_modelopt_nvfp4(banks[slot.weight]).float()
    _hold_packed(frozen.experts, banks if banks_edit is None else banks_edit(banks))
    return reference, frozen


def _layer(block: nn.Module, path: str, **config) -> EPMuseSparkMoELayer:
    layer = EPMuseSparkMoELayer(block, single_process_ep_config(E, **config))
    layer._use_grouped_mm = path == "grouped"
    return layer


def _tokens() -> torch.Tensor:
    return torch.randn((*TOKENS, H), generator=torch.Generator().manual_seed(3))


@pytest.fixture
def reference_grouped_mm(monkeypatch):
    """The stand-in for the kernel, which CPU does not run at fp32."""
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)


@pytest.mark.parametrize("path", PATHS)
def test_the_frozen_layer_is_the_stock_block_on_the_decoded_weights(path, reference_grouped_mm):
    """Output and input gradient, the post-expert norm included, on the grouped GEMM and the per-expert loop."""
    reference, frozen = _reference_and_frozen()
    layer = _layer(frozen, path)
    assert layer.has_frozen_banks
    assert {bank.global_scale.dim() for bank in layer.frozen_expert_banks()} == {1, 2}

    ref_tokens = _tokens().requires_grad_(True)
    layer_tokens = ref_tokens.detach().clone().requires_grad_(True)
    expected, actual = reference(ref_tokens), layer(layer_tokens)
    assert expected.abs().max() > 1e-2
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    cotangent = torch.randn(expected.shape, generator=torch.Generator().manual_seed(4))
    expected.backward(cotangent)
    actual.backward(cotangent)
    assert ref_tokens.grad.abs().max() > 1e-2
    torch.testing.assert_close(layer_tokens.grad, ref_tokens.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("path", PATHS)
def test_the_banks_take_no_gradient_and_stay_bit_identical_after_a_step(path, reference_grouped_mm):
    _reference, frozen = _reference_and_frozen()
    layer = _layer(frozen, path)
    banks = {name: buffer.clone() for name, buffer in layer.named_buffers() if "_frozen_" in name}
    assert len(banks) == 3 * len(SLOTS)
    assert not {slot.weight for slot in SLOTS} & {name for name, _ in layer.named_parameters()}
    trainable = [param for param in layer.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=1.0)
    layer(_tokens()).pow(2).sum().backward()
    assert any(param.grad is not None and param.grad.abs().max() > 0 for param in trainable)
    optimizer.step()
    for name, buffer in layer.named_buffers():
        if name in banks:
            assert buffer.grad is None and not buffer.requires_grad, name
            assert torch.equal(buffer.view(torch.uint8), banks[name].view(torch.uint8)), name


def test_a_float_container_keeps_its_parameters_beside_a_packed_one():
    """The release's bf16 first and last layers: the same layer class takes the parameter path there."""
    reference, frozen = _reference_and_frozen()
    float_layer, packed_layer = _layer(copy.deepcopy(reference), "loop"), _layer(frozen, "loop")
    assert not float_layer.has_frozen_banks and packed_layer.has_frozen_banks
    assert {"gate_up_proj", "down_proj"} <= {name for name, _ in float_layer.expert_named_params()}
    assert float_layer.frozen_bank_weight_count() == 0
    assert packed_layer.frozen_bank_weight_count() == E * (2 * M * LATENT + LATENT * M)
    tokens = _tokens()
    torch.testing.assert_close(float_layer(tokens), reference(tokens), rtol=1e-5, atol=1e-6)


def test_the_wire_runs_at_the_latent_off_a_packed_container():
    """A packed ``gate_up_proj`` is half the latent wide on its last axis; ``down_proj``'s rows are the latent in both
    layouts, which sizes the DeepEP buffer and the dispatched tokens."""
    reference, frozen = _reference_and_frozen()
    assert frozen.experts.gate_up_proj.shape[2] == LATENT // 2
    for block in (reference, frozen):
        assert _layer(block, "loop").hidden_dim == LATENT


def test_the_bank_reads_each_half_its_own_global_scale():
    """The post-expert norm cancels a constant on the up half and on down, so a scale read from the wrong column or
    wrongly scaled shows only in the weights."""
    banks = _packed(_block())
    gate_up, down = banks["gate_up_proj"], banks["down_proj"]
    assert (gate_up.global_scale[:, 1] > 1.5 * gate_up.global_scale[:, 0]).all(), "premise: the halves differ"
    expected = decode_modelopt_nvfp4(gate_up)
    swapped = FrozenExpertBank("nvfp4", gate_up.codes, gate_up.block_scales, gate_up.global_scale.flip(1))
    right = FrozenExpertBank("nvfp4", gate_up.codes, gate_up.block_scales, gate_up.global_scale)
    assert torch.equal(right.dequantize_linear(), expected)
    assert not torch.equal(swapped.dequantize_linear()[:, M:], expected[:, M:])
    assert not torch.equal(swapped.dequantize_linear()[:, :M], expected[:, :M])
    doubled = FrozenExpertBank("nvfp4", down.codes, down.block_scales, down.global_scale * 2)
    assert torch.equal(
        FrozenExpertBank("nvfp4", down.codes, down.block_scales, down.global_scale).dequantize_linear(),
        decode_modelopt_nvfp4(down),
    )
    assert not torch.equal(doubled.dequantize_linear(), decode_modelopt_nvfp4(down))


def _scaled(projection: str, column: int | None):
    def edit(banks: dict[str, PackedBank]) -> dict[str, PackedBank]:
        bank = banks[projection]
        factor = torch.full_like(bank.global_scale, 1.0)
        if column is None:
            factor *= 2.0
        else:
            factor[:, column] = 2.0
        return {**banks, projection: bank._replace(global_scale=bank.global_scale * factor)}

    return edit


def _relative_gap(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm()).item()


def test_only_a_wrong_gate_scale_moves_the_output():
    """Why the bank checks above are weight-level: doubling the up half's or down's global leaves the layer output in
    place, while doubling the gate half's moves it through the SiLU."""
    reference, _ = _reference_and_frozen()
    tokens = _tokens()
    expected = reference(tokens).detach()
    gaps = {}
    for name, edit in (
        ("gate", _scaled("gate_up_proj", 0)),
        ("up", _scaled("gate_up_proj", 1)),
        ("down", _scaled("down_proj", None)),
    ):
        _, frozen = _reference_and_frozen(edit)
        gaps[name] = _relative_gap(_layer(frozen, "loop")(tokens).detach(), expected)
    assert gaps["gate"] > 1e-2, gaps
    assert gaps["up"] < 1e-4 and gaps["down"] < 1e-4, gaps


def test_each_rank_holds_its_expert_slice_of_codes_scales_and_both_halves_globals():
    """At EP2 the rank's experts slice every slot on dim 0, the ``[E, 2]`` global with them."""
    _reference, frozen = _reference_and_frozen()
    for rank in range(2):
        layer = stubbed_rank_ep_layer(
            EPMuseSparkMoELayer, copy.deepcopy(frozen), world_size=2, ep_size=2, rank=rank, grouped=False
        )
        start, end = rank * E // 2, (rank + 1) * E // 2
        assert (layer.expert_start, layer.expert_end) == (start, end)
        for slot in SLOTS:
            bank = layer.build_frozen_bank(slot.weight)
            assert torch.equal(bank.data, getattr(frozen.experts, slot.weight)[start:end])
            assert torch.equal(
                bank.scales.view(torch.uint8), getattr(frozen.experts, slot.scale)[start:end].view(torch.uint8)
            )
            assert torch.equal(bank.global_scale, getattr(frozen.experts, slot.global_scale)[start:end])


def test_every_rank_refuses_the_gather_of_a_packed_layer():
    """The refusal reads the layer's kind alone, which every rank's layer shares, so all ranks raise before a
    collective; a float layer of the same model is not refused."""
    reference, frozen = _reference_and_frozen()
    for rank in range(2):
        packed = stubbed_rank_ep_layer(
            EPMuseSparkMoELayer, copy.deepcopy(frozen), world_size=2, ep_size=2, rank=rank, grouped=False
        )
        with pytest.raises(ValueError, match="frozen quantized expert banks"):
            packed.start_gather_expert_state_dict()
        bf16 = stubbed_rank_ep_layer(
            EPMuseSparkMoELayer, copy.deepcopy(reference), world_size=2, ep_size=2, rank=rank, grouped=False
        )
        assert not bf16.has_frozen_banks


def _frozen_config(**fields):
    return make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2, frozen_quantized_experts=True, **fields)


def _spark_config():
    return MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)


def test_expert_lora_over_the_frozen_banks_is_refused_off_the_config():
    expert_lora = ExpertLoraSpec(r=8, alpha=16, projections=frozenset({"down"}))
    with pytest.raises(ValueError, match=r"refuses expert LoRA targets \(the down projections here\).*no merge folds"):
        reject_unsupported_model(
            _frozen_config(expert_lora=expert_lora),
            _spark_config(),
            sinks_policy=SinksPolicy.NEUTRALIZED,
            wraps_experts=True,
        )
    reject_unsupported_model(
        _frozen_config(), _spark_config(), sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=True
    )
    # Inkling 2 declares no refusal: its expert adapters export to vLLM.
    reject_unsupported_model(
        _frozen_config(expert_lora=expert_lora),
        tiny_inkling2_config(),
        sinks_policy=SinksPolicy.NEUTRALIZED,
        wraps_experts=True,
    )


def _release_config(path: Path):
    return AutoConfig.from_pretrained(path)


def _reject_without_frozen_experts(model_config) -> None:
    config = make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2)
    reject_unsupported_model(config, model_config, sinks_policy=SinksPolicy.NEUTRALIZED, wraps_experts=True)


def test_the_packed_release_without_frozen_experts_is_refused_off_its_config(release):
    """transformers only warns on ``quant_method: modelopt`` and would read packed codes into bf16 experts, failing
    after the whole checkpoint is read; the refusal reads config.json before the process groups form."""
    with pytest.raises(ValueError, match=r"quant_method 'modelopt'.*frozen_quantized_experts: true keeps"):
        _reject_without_frozen_experts(_release_config(release.release))


def test_the_bf16_release_and_inkling_2_minis_dequantizing_load_are_not_refused(release, tmp_path):
    """Mini's modelopt experts load through transformers' own dequantize; a bf16 checkpoint declares no quantization."""
    _reject_without_frozen_experts(_release_config(release.reference))
    write_tiny_inkling2_release(str(tmp_path / "mini"), str(tmp_path / "mini_reference"), loop=True)
    mini = _release_config(tmp_path / "mini")
    assert mini.quantization_config["quant_method"] == "modelopt", "premise: Mini's release declares modelopt"
    _reject_without_frozen_experts(mini)


def test_inkling_2s_packed_release_without_frozen_experts_is_refused_too(tmp_path):
    """No transformers conversion dequantizes Inkling-2-Small's experts either."""
    write_tiny_inkling2_release(str(tmp_path / "small"), str(tmp_path / "small_reference"))
    with pytest.raises(
        ValueError, match=r"'inkling2': its config declares quantization_config quant_method 'modelopt'"
    ):
        _reject_without_frozen_experts(_release_config(tmp_path / "small"))


@pytest.mark.parametrize(
    ("fields", "refused"),
    [
        ({"ep_size": 1}, "expert_parallel_size >= 2"),
        ({"expert_tp_size": 2}, "expert_tensor_parallel_size: 1"),
    ],
    ids=["ep1", "etp"],
)
def test_ep1_and_expert_tp_stay_refused_under_frozen_experts(fields, refused):
    with pytest.raises(ValueError, match=refused):
        make_parallelism_config(
            world_size=2, gpus_per_node=2, **{"ep_size": 2, "frozen_quantized_experts": True, **fields}
        )


@pytest.fixture(scope="module", params=[False, True], ids=["sharded", "single-file"])
def release(request, tmp_path_factory) -> TinyRelease:
    """The default vocab saves the tiny model in shards; a word-level vocab, as the GPU resume row passes, fits it in
    one ``model.safetensors`` with no index."""
    root = tmp_path_factory.mktemp("muse_spark_nvfp4")
    tokenizer = word_level_tokenizer(("hello", "world")) if request.param else None
    write_tiny_muse_spark_release(str(root / "release"), str(root / "reference"), tokenizer=tokenizer)
    return TinyRelease(root / "release", root / "reference", request.param)


def _tensors(directory: Path) -> dict[str, tuple[str, torch.Tensor]]:
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    out = {}
    for key, shard in index["weight_map"].items():
        with safe_open(os.path.join(directory, shard), framework="pt") as handle:
            out[key] = (handle.get_slice(key).get_dtype(), handle.get_tensor(key))
    return out


def test_the_writer_reads_either_save_and_indexes_both_outputs(release):
    for directory in (release.release, release.reference):
        shards = sorted(path.name for path in directory.glob("*.safetensors"))
        assert (shards == ["model.safetensors"]) is release.single_file, shards
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        assert sorted(set(index["weight_map"].values())) == shards
    assert (release.release / "tokenizer.json").exists() is release.single_file


def test_the_tiny_release_holds_the_nvfp4_releases_layout(release):
    """ModelOpt's globals are ``amax / 2688``, rarely a power of two, where Halo's own quantizer rounds every one to
    one: a fixture written by that quantizer would hide an arithmetic only exact at powers of two."""
    stored = _tensors(release.release)
    for layer in TINY_MUSE_SPARK_FLOAT_LAYERS:
        for proj in PROJECTION_GROUPS:
            key = EXPERTS_KEY.format(layer=layer, proj=proj)
            assert stored[key][0] == "BF16" and not any(name.startswith(f"{key}_") for name in stored)
    globals_ = []
    for layer in TINY_MUSE_SPARK_PACKED_LAYERS:
        for proj, groups in PROJECTION_GROUPS.items():
            key = EXPERTS_KEY.format(layer=layer, proj=proj)
            codes = stored[key][1]
            assert stored[key][0] == "U8" and stored[f"{key}_weight_scale"][0] == "F8_E4M3"
            assert stored[f"{key}_weight_scale"][1].shape == (*codes.shape[:2], codes.shape[2] * 2 // 16)
            global_scale = stored[f"{key}_weight_scale_2"][1]
            assert global_scale.shape == ((E, 2) if groups == 2 else (E,))
            assert stored[f"{key}_input_scale"][1].shape == global_scale.shape
            globals_.append(global_scale.flatten())
    mantissa, _ = torch.frexp(torch.cat(globals_))
    assert (mantissa == 0.5).float().mean() < 0.1


def test_the_bank_decodes_the_release_as_the_writers_table_lookup(release):
    """The reference checkpoint was decoded by the writer's own table lookup, never by the bank."""
    stored, reference = _tensors(release.release), _tensors(release.reference)
    for layer in TINY_MUSE_SPARK_PACKED_LAYERS:
        for proj in PROJECTION_GROUPS:
            key = EXPERTS_KEY.format(layer=layer, proj=proj)
            bank = FrozenExpertBank(
                "nvfp4", stored[key][1], stored[f"{key}_weight_scale"][1], stored[f"{key}_weight_scale_2"][1]
            )
            assert torch.equal(bank.dequantize_linear(), reference[key][1]), key


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
