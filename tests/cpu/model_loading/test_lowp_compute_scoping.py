"""Text-backbone scoping in ``halo/model_loading/parallel/lowp_compute.py``. Block indices come from ``get_decoder()``,
since a deeper vision stack would shift the kept set off the real text end-blocks."""

import logging

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config

from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.spec import LowpSpec
from halo.model_loading.parallel import lowp_compute
from halo.model_loading.parallel.lowp_compute import apply_lowp_compute
from halo.models.moe.family_specs import experts_container_attrs
from tests.common.ep_stubs import StubEPLayerBase
from tests.common.models import TINY_QWEN3_CONFIG

WIDTH = 32  # A multiple of every block size: the conversion refuses any other contraction.
MISALIGNED_WIDTH = 8  # No block size divides it, so only a projection left bf16 can have it.


class _MLPBlock(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.gate_proj = nn.Linear(width, width)
        self.up_proj = nn.Linear(width, width)
        self.down_proj = nn.Linear(width, width)


class _Layer(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.mlp = _MLPBlock(width)


class _Stack(nn.Module):
    def __init__(self, n_layers, width=WIDTH):
        super().__init__()
        self.layers = nn.ModuleList(_Layer(width) for _ in range(n_layers))


class _VLM(nn.Module):
    """Vision tower with more blocks to expose index skew, at a width no block size divides."""

    def __init__(self):
        super().__init__()
        self.model = _Stack(4)
        self.vision_tower = _Stack(8, width=MISALIGNED_WIDTH)

    def get_decoder(self):
        return self.model


def test_keep_last_blocks_counts_text_backbone_only():
    model = _VLM()
    summary = apply_lowp_compute(model, LowpSpec(precision="fp8", keep_last_blocks=1), expert_weight_cacheable=True)
    # From the 4 text blocks (last = 3), not the 8 vision blocks (last = 7).
    assert summary["kept_blocks"] == [3]
    assert not isinstance(model.model.layers[3].mlp.gate_proj, LowPrecisionLinear)
    assert isinstance(model.model.layers[0].mlp.gate_proj, LowPrecisionLinear)
    # The export's tower fence assumes this.
    assert not any(isinstance(m, LowPrecisionLinear) for m in model.vision_tower.modules())
    assert summary["dense_linears"] == 3 * 3


def test_a_kept_block_and_the_vision_tower_are_not_block_checked():
    def vlm() -> _VLM:
        model = _VLM()
        model.model.layers[3] = _Layer(MISALIGNED_WIDTH)
        return model

    model = vlm()
    summary = apply_lowp_compute(model, LowpSpec(precision="fp8", keep_last_blocks=1), expert_weight_cacheable=True)
    assert summary["kept_blocks"] == [3] and summary["dense_linears"] == 3 * 3
    assert not isinstance(model.model.layers[3].mlp.down_proj, LowPrecisionLinear)

    with pytest.raises(ValueError, match=r"model\.layers\.3\.mlp\.\w+_proj .* over 8"):
        apply_lowp_compute(vlm(), LowpSpec(precision="fp8"), expert_weight_cacheable=True)


def test_conversion_keeps_module_hooks_and_attributes():
    """A replacement would drop parallelism's hooks and ``_is_hooked``, training on unsynced partial sums at a
    plausible loss."""
    model = _Stack(2)
    fired = []
    for i, layer in enumerate(model.layers):
        layer.mlp.down_proj.register_forward_hook(lambda m, inp, out, i=i: fired.append(i) or out)
        layer.mlp.down_proj._is_hooked = True

    apply_lowp_compute(model, LowpSpec(precision="fp8"), expert_weight_cacheable=True)

    for i, layer in enumerate(model.layers):
        assert isinstance(layer.mlp.down_proj, LowPrecisionLinear), f"layer {i} down_proj not converted"
        assert len(layer.mlp.down_proj._forward_hooks) == 1, f"layer {i} lost its forward hook"
        assert layer.mlp.down_proj._is_hooked is True, f"layer {i} lost _is_hooked"

    for layer in model.layers:
        layer.mlp.down_proj(torch.randn(2, WIDTH))
    assert fired == [0, 1], f"converted modules did not run their hooks: {fired}"


def test_plain_text_model_unchanged():
    model = _Stack(4)  # No get_decoder resolving elsewhere, so the whole model is the backbone.
    summary = apply_lowp_compute(
        model, LowpSpec(precision="fp8", keep_first_blocks=1, keep_last_blocks=1), expert_weight_cacheable=True
    )
    assert summary["kept_blocks"] == [0, 3]
    assert not isinstance(model.layers[0].mlp.gate_proj, LowPrecisionLinear)
    assert not isinstance(model.layers[3].mlp.gate_proj, LowPrecisionLinear)
    assert isinstance(model.layers[1].mlp.gate_proj, LowPrecisionLinear)


class _FeedForwardBlock(nn.Module):
    """LFM-2's dense block, whose ``w1``/``w2``/``w3`` the dense-MLP conversion does not match."""

    def __init__(self):
        super().__init__()
        self.feed_forward = nn.Module()
        for name in ("w1", "w2", "w3"):
            setattr(self.feed_forward, name, nn.Linear(WIDTH, WIDTH))


class _MoEBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = StubEPLayerBase()


class _Layers(nn.Module):
    def __init__(self, *blocks: nn.Module):
        super().__init__()
        self.layers = nn.ModuleList(blocks)


def test_a_keep_window_over_every_moe_layer_is_named_as_the_cause():
    """The EP layers exist, so naming none as matched sends the user after grouped GEMM instead of the window."""
    model = _Layers(_FeedForwardBlock(), _FeedForwardBlock(), _MoEBlock(), _MoEBlock())
    with pytest.raises(RuntimeError, match=r"keep all 2 EP MoE layer\(s\) in bf16.*Narrow the keep window"):
        apply_lowp_compute(model, LowpSpec(precision="fp8", keep_last_blocks=2), expert_weight_cacheable=True)


def test_a_dense_only_scope_over_ep_layers_names_the_experts_flag_not_the_keep_window():
    """Under lowp_apply_moe_experts false the kept EP layers are not why nothing converted."""
    model = _Layers(_FeedForwardBlock(), _MoEBlock(), _MoEBlock())
    with pytest.raises(RuntimeError, match=r"lowp_apply_moe_experts is false and no dense MLP"):
        apply_lowp_compute(
            model,
            LowpSpec(precision="fp8", apply_moe_experts=False, keep_last_blocks=2),
            expert_weight_cacheable=True,
        )


def test_a_dense_only_scope_without_ep_layers_names_none_as_matched():
    with pytest.raises(RuntimeError, match=r"no EP MoE layer and no dense MLP nn\.Linear matched"):
        apply_lowp_compute(
            _Layers(_FeedForwardBlock()),
            LowpSpec(precision="fp8", apply_moe_experts=False),
            expert_weight_cacheable=True,
        )


def test_a_dense_models_zero_module_refusal_speaks_of_no_routed_experts():
    """A dense model has no experts an EP layer could take, so its refusal names the keep window, never the spec-less
    MoE remedy."""
    model = _Stack(2)
    model.config = Qwen3Config(**TINY_QWEN3_CONFIG)
    with pytest.raises(RuntimeError, match="exclude every one of the 2 blocks") as refused:
        apply_lowp_compute(model, LowpSpec(precision="fp8", keep_first_blocks=2), expert_weight_cacheable=True)
    assert "routed experts" not in str(refused.value)


class _StockMoEBlock(nn.Module):
    """A MoE block no EP layer wraps: a linear router beside its experts at ``container``."""

    def __init__(self, container: str):
        super().__init__()
        self.gate = nn.Linear(WIDTH, 4, bias=False)
        setattr(self, container, nn.ModuleList(_MLPBlock() for _ in range(2)))


class _StockMoELayer(nn.Module):
    def __init__(self, container: str):
        super().__init__()
        self.mlp = _StockMoEBlock(container)


@pytest.mark.parametrize("container", experts_container_attrs())
def test_no_declared_expert_spelling_reads_a_stock_moe_router_as_a_misnamed_mlp(caplog, container):
    """GLM's remote revisions hold their experts at ``routed_experts``: the router beside them is no dense MLP the
    family misnames, at any spelling a family spec declares."""
    model = _Layers(_StockMoELayer(container), _StockMoELayer(container))
    with caplog.at_level(logging.WARNING, logger=lowp_compute.__name__), pytest.raises(RuntimeError, match="zero"):
        apply_lowp_compute(model, LowpSpec(precision="fp8"), expert_weight_cacheable=True)
    assert not [record for record in caplog.records if "Extend MLP_PROJECTIONS" in record.getMessage()]


class _GroupedEPLayer(StubEPLayerBase):
    """An EP layer on the grouped GEMM that takes the format, holding no expert weight to block-check."""

    _use_grouped_mm = True

    def set_lowp_compute(self, lowp, *, weight_cacheable):
        self._lowp = lowp
        return True

    def expert_named_params(self):
        return []

    def expert_lora_named_params(self):
        return []


class _TowerLayer(nn.Module):
    """A vision-tower block whose MLP names its projections ``fc1``/``fc2``."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(MISALIGNED_WIDTH, MISALIGNED_WIDTH)
        self.mlp.fc2 = nn.Linear(MISALIGNED_WIDTH, MISALIGNED_WIDTH)


class _MoEBlockOnGroupedGemm(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _GroupedEPLayer()


class _MoEVLM(nn.Module):
    def __init__(self, *text_blocks: nn.Module):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _Layers(*text_blocks)
        self.model.vision_tower = _Layers(_TowerLayer(), _TowerLayer())

    def get_decoder(self):
        return self.model.language_model


@pytest.mark.parametrize(
    ("text_blocks", "warns"),
    [((_MoEBlockOnGroupedGemm, _MoEBlockOnGroupedGemm), False), ((_MoEBlockOnGroupedGemm, _FeedForwardBlock), True)],
    ids=["all-moe-text", "w1-named-text-mlp"],
)
def test_the_unmatched_mlp_warning_reads_the_text_backbone_only(caplog, text_blocks, warns):
    """The vision tower stays bf16 by design, so its ``fc1``/``fc2`` are no MLP the family misnames."""
    model = _MoEVLM(*(block() for block in text_blocks))
    with caplog.at_level(logging.WARNING, logger=lowp_compute.__name__):
        apply_lowp_compute(model, LowpSpec(precision="fp8"), expert_weight_cacheable=True)
    unmatched = [record.getMessage() for record in caplog.records if "Extend MLP_PROJECTIONS" in record.getMessage()]
    assert bool(unmatched) is warns, unmatched
    assert all("fc1" not in message for message in unmatched), unmatched


def test_unknown_precision_raises_before_converting_anything():
    model = _Stack(2)
    with pytest.raises(ValueError, match="fp16"):
        apply_lowp_compute(model, LowpSpec(precision="fp16"), expert_weight_cacheable=True)
    assert not any(isinstance(m, LowPrecisionLinear) for m in model.modules())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
