#!/usr/bin/env python
"""``frozen_quantized_experts`` on the lazy EP loader, on CPU with EP patching stubbed. A release-layout checkpoint of
Inkling 2 or Inkling-2-Mini (NVFP4 and MXFP8 experts) or of Muse Spark's NVFP4 release (ModelOpt's sidecars, bf16 first
and last layers) loads with each packed expert container holding this rank's slice of the packed tensors as buffers,
which dequantize to the reference weights, and each float container this rank's slice as parameters; every other
tensor loads as ``from_pretrained`` loads it, Mini's message gates and merged message queries included. The same
checkpoint without the option is refused."""

import logging
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import pytest
import torch
from transformers import AutoConfig, MuseSparkForConditionalGeneration
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

import halo.model_loading.parallel.ep as ep_lazy_loader
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.muse_spark import EPMuseSparkMoELayer
from halo.kernels.lowp.frozen_bank import build_frozen_banks
from halo.model_loading.lazy_safetensors import materialization
from halo.model_loading.parallel import frozen_experts, lazy_plan
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.frozen_experts import apply_frozen_bank_slots
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, lazy_load_blocker
from halo.models.moe.family_specs import INKLING2, MUSE_SPARK
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_MXFP8_LAYERS,
    TINY_INKLING2_LOOP_TEXT,
    TINY_INKLING2_MXFP8_LAYERS,
    TINY_INKLING2_TEXT,
    write_tiny_inkling2_release,
)
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.muse_spark_release import TINY_MUSE_SPARK_FLOAT_LAYERS, write_tiny_muse_spark_release
from tests.common.parallelism import stubbed_rank_ep_config

_EXPERTS_KEY = "model.language_model.layers.{layer}.mlp.experts.{weight}"
# The dtype each packed format stores its codes, block scales and global scale in.
_BUFFER_DTYPES = {
    "nvfp4": (torch.uint8, torch.float8_e4m3fn, torch.float32),
    "mxfp8": (torch.float8_e4m3fn, torch.uint8, None),
}


class Family(NamedTuple):
    model_class: type
    write: Callable[[str, str], None]
    slots: tuple
    num_layers: int
    experts: int
    # Each layer's expert format: "nvfp4", "mxfp8" or "bf16".
    formats: dict[int, str]


def _formats(num_layers: int, layers: frozenset[int], other: str, default: str) -> dict[int, str]:
    return {layer: other if layer in layers else default for layer in range(num_layers)}


_FAMILIES = {
    "inkling2": Family(
        Inkling2ForConditionalGeneration,
        write_tiny_inkling2_release,
        INKLING2.frozen_expert_slots,
        TINY_INKLING2_TEXT["num_hidden_layers"],
        TINY_INKLING2_TEXT["n_routed_experts"],
        _formats(TINY_INKLING2_TEXT["num_hidden_layers"], TINY_INKLING2_MXFP8_LAYERS, "mxfp8", "nvfp4"),
    ),
    "inkling2_loop": Family(
        Inkling2LoopForConditionalGeneration,
        partial(write_tiny_inkling2_release, loop=True),
        INKLING2.frozen_expert_slots,
        TINY_INKLING2_LOOP_TEXT["num_hidden_layers"],
        TINY_INKLING2_LOOP_TEXT["n_routed_experts"],
        _formats(TINY_INKLING2_LOOP_TEXT["num_hidden_layers"], TINY_INKLING2_LOOP_MXFP8_LAYERS, "mxfp8", "nvfp4"),
    ),
    "muse_spark": Family(
        MuseSparkForConditionalGeneration,
        write_tiny_muse_spark_release,
        MUSE_SPARK.frozen_expert_slots,
        TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"],
        TINY_MUSE_SPARK_TEXT_CONFIG["num_local_experts"],
        _formats(TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"], TINY_MUSE_SPARK_FLOAT_LAYERS, "bf16", "nvfp4"),
    ),
}


class Release(NamedTuple):
    path: str
    reference_dir: str
    reference: dict[str, torch.Tensor]
    family: Family


@pytest.fixture(scope="module", params=sorted(_FAMILIES))
def release(request, tmp_path_factory) -> Release:
    """The release directory, and the state dict of the same weights with the experts dequantized to bf16."""
    family = _FAMILIES[request.param]
    root = tmp_path_factory.mktemp(f"{request.param}_frozen")
    release_dir, reference_dir = str(root / "release"), str(root / "reference")
    family.write(release_dir, reference_dir)
    reference = family.model_class.from_pretrained(reference_dir, dtype=torch.bfloat16)
    state = {key: value.detach().clone() for key, value in reference.state_dict().items()}
    return Release(release_dir, reference_dir, state, family)


@pytest.fixture(autouse=True)
def _stub_ep_patching(monkeypatch):
    """EP patching needs DeepEP and process groups; the load itself does not."""
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)


def _ep_config(release: Release, ep_size: int, rank: int) -> EPConfig:
    if rank == 0:
        return EPConfig(
            ep_size=ep_size, stage_world_size=ep_size, nvlink_domain_size=ep_size, experts_fsdp_managed=False
        )
    return stubbed_rank_ep_config(ep_size, ep_size, rank, release.family.experts)


def _lazy(release: Release, ep_size: int, rank: int = 0, *, path: str | None = None):
    return load_ep_model_lazy(
        path or release.path,
        _ep_config(release, ep_size, rank),
        AutoConfig.from_pretrained(release.path),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        model_class=release.family.model_class,
        frozen_quantized_experts=True,
    )


def _expert_containers(model) -> dict[int, torch.nn.Module]:
    return {
        int(name.split(".layers.")[1].split(".")[0]): module
        for name, module in model.named_modules()
        if name.endswith(".mlp.experts")
    }


def test_the_release_passes_the_lazy_gate_only_with_the_option(release):
    assert lazy_load_blocker(release.path) == LAZY_QUANTIZED
    assert lazy_load_blocker(release.path, frozen_quantized_experts=True) is None


@pytest.mark.parametrize(("ep_size", "rank"), [(1, 0), (2, 0), (2, 1)], ids=["ep1", "ep2-rank0", "ep2-rank1"])
def test_each_container_holds_this_ranks_slice(release, ep_size, rank):
    """A packed container holds its slice as buffers in their stored dtypes, which dequantize to the reference; a
    float container holds it as parameters."""
    family = release.family
    containers = _expert_containers(_lazy(release, ep_size, rank))
    assert sorted(containers) == list(range(family.num_layers))
    local = family.experts // ep_size
    rows = slice(rank * local, (rank + 1) * local)
    for layer, experts in containers.items():
        quant_format = family.formats[layer]
        for slot in family.slots:
            expected = release.reference[_EXPERTS_KEY.format(layer=layer, weight=slot.weight)][rows]
            if quant_format == "bf16":
                assert slot.scale not in experts._buffers
                assert torch.equal(getattr(experts, slot.weight).data, expected), f"layer {layer} {slot.weight}"
                continue
            assert slot.weight not in experts._parameters
            names = (slot.weight, slot.scale, slot.global_scale)
            for name, dtype in zip(names, _BUFFER_DTYPES[quant_format], strict=True):
                if dtype is not None:
                    assert experts._buffers[name].dtype == dtype, f"layer {layer} {name}"
                    assert experts._buffers[name].shape[0] == local, f"layer {layer} {name}"
        if quant_format == "bf16":
            continue
        banks = build_frozen_banks(experts, family.slots, 0, local, already_sharded=True)
        for slot in family.slots:
            bank = banks[slot.weight]
            assert bank.quant_format == quant_format
            assert bank.num_experts == local
            expected = release.reference[_EXPERTS_KEY.format(layer=layer, weight=slot.weight)][rows]
            assert torch.equal(bank.dequantize_linear(), expected), f"layer {layer} {slot.weight}"


def test_a_checkpoint_with_no_packed_expert_is_refused(release):
    """The bf16 twin: nothing to keep frozen."""
    with pytest.raises(ValueError, match="every expert tensor is stored as a float.*without frozen_quantized_experts"):
        _lazy(release, 2, path=release.reference_dir)


def test_a_layer_mixing_packed_and_float_projections_is_refused(release, monkeypatch):
    """A bank keeps a container's projections together; a release storing one of them as floats is refused by name."""
    layer = min(layer for layer, quant_format in release.family.formats.items() if quant_format != "bf16")
    float_key = f"layers.{layer}.mlp.experts.{release.family.slots[-1].hub_stem}"
    read_header = frozen_experts._HeaderReader.__call__

    def header(self, key):
        dtype, shape = read_header(self, key)
        return ("BF16", shape) if key.endswith(float_key) else (dtype, shape)

    monkeypatch.setattr(frozen_experts._HeaderReader, "__call__", header)
    with pytest.raises(
        ValueError, match=rf"layers\.{layer}\.mlp\.experts stores .*'BF16'.*all packed.*Export the checkpoint again"
    ):
        _lazy(release, 2)


def _held_bytes(model) -> int:
    """Bytes of every tensor the loaded model keeps in its state dict, a tied tensor once."""
    unique = {id(tensor): tensor for tensor in model.state_dict(keep_vars=True).values()}
    return sum(tensor.numel() * tensor.element_size() for tensor in unique.values())


@pytest.fixture
def planned_bytes(monkeypatch) -> list[int]:
    """The bytes each load's oversized-load check computed, in load order."""
    seen: list[int] = []
    count = materialization.planned_device_bytes

    def spy(*args, **kwargs):
        seen.append(count(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(materialization, "planned_device_bytes", spy)
    return seen


@pytest.mark.parametrize(("ep_size", "rank"), [(1, 0), (2, 1)], ids=["ep1", "ep2-rank1"])
def test_the_planned_bytes_are_the_bytes_the_load_holds(release, monkeypatch, planned_bytes, ep_size, rank):
    """The check compares what the stream will leave on the device, so it must count exactly that."""
    monkeypatch.setattr(materialization, "device_total_bytes", lambda device: 2**62)
    model = _lazy(release, ep_size, rank)
    assert planned_bytes == [_held_bytes(model)]


def test_a_load_larger_than_the_device_is_refused_before_the_stream(release, monkeypatch, planned_bytes):
    """Every planned tensor sits on the device before the wrap shards any, so a share above the device's memory is
    refused at the load's fence with the sizes and the remedy, before a byte is streamed; one that fits loads."""
    monkeypatch.setattr(materialization, "device_total_bytes", lambda device: 2**62)
    _lazy(release, 2)
    (share,) = planned_bytes
    streamed = []
    load = materialization.SafetensorsWeightLoader.load_into_model

    def recording_load(self, *args, **kwargs):
        streamed.append(True)
        return load(self, *args, **kwargs)

    monkeypatch.setattr(materialization.SafetensorsWeightLoader, "load_into_model", recording_load)
    monkeypatch.setattr(materialization, "device_total_bytes", lambda device: share - 1)
    with pytest.raises(
        RuntimeError, match=r"takes .* GiB on its device, whose total memory is .* GiB.*expert_parallel_size"
    ):
        _lazy(release, 2)
    assert not streamed
    monkeypatch.setattr(materialization, "device_total_bytes", lambda device: share)
    _lazy(release, 2)
    assert streamed


def test_a_second_apply_leaves_the_frozen_slots_as_they_are(release):
    model = _lazy(release, ep_size=2)
    held = {name: (buffer.dtype, buffer.shape) for name, buffer in model.named_buffers()}
    parameters = {name: (param.dtype, param.shape) for name, param in model.named_parameters()}

    apply_frozen_bank_slots(model, release.path)

    assert {name: (buffer.dtype, buffer.shape) for name, buffer in model.named_buffers()} == held
    assert {name: (param.dtype, param.shape) for name, param in model.named_parameters()} == parameters


def test_every_other_tensor_loads_as_from_pretrained_loads_it(release, caplog):
    """At the run dtype, which the lazy loader casts parameters to where ``from_pretrained`` keeps transformers' fp32
    pins (Spark's router and residual gates, stored fp32 here). No checkpoint key is left unplanned, the static
    activation scales a weight-only dequant never reads included."""
    with caplog.at_level(logging.WARNING, logger=lazy_plan.__name__):
        loaded = _lazy(release, 2).state_dict()
    assert not [record.getMessage() for record in caplog.records if "align to no model tensor" in record.getMessage()]
    expert_keys = {
        _EXPERTS_KEY.format(layer=layer, weight=slot.weight)
        for layer in range(release.family.num_layers)
        for slot in release.family.slots
    }
    others = set(release.reference) - expert_keys
    assert others and others <= set(loaded)
    assert not [
        key for key in sorted(others) if not torch.equal(loaded[key], release.reference[key].to(loaded[key].dtype))
    ]


def test_sparks_wire_width_is_the_latent_on_every_container(release):
    """Off a packed ``down_proj`` as off a bf16 one; a packed ``gate_up_proj`` is half the latent wide."""
    if release.family.model_class is not MuseSparkForConditionalGeneration:
        pytest.skip("Muse Spark only")
    containers = _expert_containers(_lazy(release, 2))
    for layer, experts in containers.items():
        assert EPMuseSparkMoELayer._detect_hidden_dim(None, experts) == TINY_MUSE_SPARK_TEXT_CONFIG["moe_hidden_size"]
        if release.family.formats[layer] != "bf16":
            assert experts.gate_up_proj.shape[2] == TINY_MUSE_SPARK_TEXT_CONFIG["moe_hidden_size"] // 2


def test_minis_message_queries_load_merged(release):
    """The release stores them as two ``[2 * L, H]`` tensors; the lazy load merges them as transformers does."""
    if release.family.model_class is not Inkling2LoopForConditionalGeneration:
        pytest.skip("Inkling-2-Mini only")
    key = "model.language_model.message_input.query"
    loaded = _lazy(release, 2).state_dict()[key]
    assert loaded.shape == release.reference[key].shape
    assert torch.equal(loaded.to(release.reference[key].dtype), release.reference[key])
    # Not zero, as the message_input init leaves it: the merge read the release's values.
    assert release.reference[key].abs().sum() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
