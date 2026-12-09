"""halo/checkpoint/tools/lowp_export.py: bf16/fp32 to block-scaled mxfp8/mxfp4/nvfp4 for quantization-aware training.
The dequantized weight must reproduce the fake-quant forward exactly, read by a decoder written from the format
definitions (``tests.common.block_scaled_decoding``), never by Halo's own ``dequantize``."""

import json
import logging
import os
import re
import sys
import tempfile
import types
from dataclasses import replace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, NemotronHConfig, TrainingArguments

from halo.checkpoint.format import (
    HF_QUANT_CONFIG_FILE,
    MERGED_ADAPTER_CONFIG_DIR,
    RESUME_ADAPTER_DIR,
    TRAINING_ARGS_FILE,
)
from halo.checkpoint.reading import checkpoint_shard_files
from halo.checkpoint.tools import lowp_export
from halo.checkpoint.tools.compressed_tensors_layout import COMPRESSED_TENSORS
from halo.kernels.lowp.block_fp8 import quantize_block_fp8
from halo.kernels.lowp.quantization import fake_quant
from halo.kernels.lowp.spec import MLP_PROJECTIONS
from halo.models.moe.expert_layout import HF_FUSED_EXPERT_KEYS
from halo.models.moe.family_specs import find_moe_family_spec_for_config, per_expert_layouts
from tests.common.block_scaled_decoding import decode_block_scaled_export, decode_compressed_tensors_export
from tests.common.checkpoint_io import weight_files
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.repo import load_script_module
from tests.common.tiny_models import (
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_UNWRAPPED_COMPOSITE_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    save_tiny_hub_checkpoint,
)

_FMT_TOL = {"mxfp8": 0.08, "nvfp4": 0.25, "mxfp4": 0.35}


def _write_config(directory, model_type: str = "qwen3", **fields) -> None:
    """A config the export builds its model from; the stored shapes need not match it."""
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump({"model_type": model_type, **fields}, f)


def _make_checkpoint(d: str) -> torch.Tensor:
    torch.manual_seed(0)
    gate = torch.randn(4096, 2048, dtype=torch.bfloat16) * 2048**-0.5
    ckpt = {
        "model.layers.0.mlp.gate_proj.weight": gate.clone(),
        "model.layers.0.mlp.down_proj.weight": torch.randn(2048, 4096, dtype=torch.bfloat16) * 4096**-0.5,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(2048, 2048, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(2048, dtype=torch.bfloat16),
        "model.embed_tokens.weight": torch.randn(1000, 2048, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.bias": torch.randn(4096, dtype=torch.bfloat16),
    }
    save_file(ckpt, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    _write_config(d, num_hidden_layers=1)
    return gate


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  {msg} — OK")


def test_quantize_to_lowp():
    for fmt in ("mxfp8", "nvfp4", "mxfp4"):
        print(f"test_quantize_to_lowp[{fmt}]")
        with tempfile.TemporaryDirectory() as root:
            src, out = os.path.join(root, "src"), os.path.join(root, "out")
            os.makedirs(src)
            gate = _make_checkpoint(src)
            lowp_export.quantize_checkpoint(src, out, fmt, verify=True)
            saved = load_file(os.path.join(out, "model.safetensors"))

            g = "model.layers.0.mlp.gate_proj"
            _check(
                all(f"{g}.{s}" in saved for s in ("weight_packed", "weight_scale", "weight_shape"))
                and f"{g}.weight" not in saved,
                "targeted MLP weight quantized (packed/scale/shape)",
            )
            _check("model.layers.0.mlp.down_proj.weight_packed" in saved, "second MLP weight quantized")
            _check(
                all(
                    k in saved
                    for k in (
                        "model.layers.0.self_attn.q_proj.weight",
                        "model.layers.0.input_layernorm.weight",
                        "model.embed_tokens.weight",
                        f"{g}.bias",
                    )
                ),
                "attention / norm / embed / bias copied unchanged",
            )

            block = 32 if fmt in ("mxfp8", "mxfp4") else 16
            # Without the per-tensor global scale, nvfp4's reconstruction is off by up to E4M3_MAX*E2M1_MAX, so only
            # that format may ship one.
            global_scale = saved.get(f"{g}.weight_global_scale")
            _check(
                (global_scale is not None) == (fmt == "nvfp4"),
                f"{fmt}: weight_global_scale present={global_scale is not None}, expected={fmt == 'nvfp4'}",
            )
            w_deq = decode_block_scaled_export(out)[f"{g}.weight"]
            round_trip = ((w_deq - gate.float()).norm() / gate.float().norm()).item()
            _check(round_trip <= _FMT_TOL[fmt], f"round-trip relerr {round_trip:.4f} within format error")
            _check(torch.equal(w_deq, fake_quant(gate, fmt, axis=-1).float()), "decodes to the QAT forward's weight")

            x = torch.randn(128, 2048, dtype=torch.bfloat16)
            qat = F.linear(x, fake_quant(gate, fmt, axis=-1))
            infer = F.linear(x, w_deq.to(torch.bfloat16))
            consistency = ((infer.float() - qat.float()).norm() / qat.float().norm().clamp_min(1e-9)).item()
            _check(consistency < 1e-6, f"QAT→inference consistency exact (relerr {consistency:.1e})")

            with open(os.path.join(out, "quantization_config.json")) as f:
                mani = json.load(f)
            _check(
                mani["format"] == fmt and mani["block_size"] == block and len(mani["quantized_weights"]) == 2,
                "manifest records scheme + quantized weights",
            )
            _check("compressed-tensors" not in mani["layout"], "manifest does not claim a layout engines would refuse")
            _check(
                mani["compute_dtype"] == "bfloat16" and mani["merged_adapter"] is False, "manifest records provenance"
            )


def test_the_nvfp4_export_reads_back_under_the_compressed_tensors_convention(tmp_path):
    """The in-memory multiplier stored as-is reads back rescaled by its own square."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    gate = _make_checkpoint(str(src))
    lowp_export.quantize_checkpoint(str(src), str(out), "nvfp4")
    saved = load_file(str(out / "model.safetensors"))
    g = "model.layers.0.mlp.gate_proj"

    ratio = saved[f"{g}.weight_global_scale"].item() * gate.float().abs().max().item() / (448.0 * 6.0)
    assert 0.5 < ratio <= 1.0, f"weight_global_scale is not compressed-tensors' amax-normalizer (ratio {ratio})"
    torch.testing.assert_close(
        decode_block_scaled_export(str(out))[f"{g}.weight"], fake_quant(gate, "nvfp4").float(), rtol=0, atol=0
    )


def _write_mlp_checkpoint(directory, gate: torch.Tensor) -> None:
    directory.mkdir()
    down = torch.randn(64, 32, dtype=torch.bfloat16)
    tensors = {"model.layers.0.mlp.gate_proj.weight": gate, "model.layers.0.mlp.down_proj.weight": down}
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    _write_config(directory, num_hidden_layers=1)


def test_an_all_zero_nvfp4_weight_stores_a_finite_global_scale(tmp_path):
    """The reciprocal of the quantizer's floor overflows to +inf, which vLLM's max over a fused layer's partition
    scales would spread."""
    src, out = tmp_path / "src", tmp_path / "out"
    _write_mlp_checkpoint(src, torch.zeros(32, 64, dtype=torch.bfloat16))
    lowp_export.quantize_checkpoint(str(src), str(out), "nvfp4", verify=True)
    saved = load_file(str(out / "model.safetensors"))
    zero, live = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"

    assert torch.equal(saved[f"{zero}.weight_global_scale"], torch.ones(1))
    assert torch.equal(decode_block_scaled_export(str(out))[f"{zero}.weight"], torch.zeros(32, 64))
    assert saved[f"{live}.weight_global_scale"].shape == (1,)
    assert torch.isfinite(saved[f"{live}.weight_global_scale"]).all()


def test_a_nonzero_weight_below_the_global_scale_range_is_refused(tmp_path):
    """1.0 would rescale it, so the export refuses rather than write a corrupt weight."""
    src, out = tmp_path / "src", tmp_path / "out"
    _write_mlp_checkpoint(src, torch.full((32, 64), 1e-37, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="below the range an nvfp4 global scale can store"):
        lowp_export.quantize_checkpoint(str(src), str(out), "nvfp4")


def test_should_quantize_scoping():
    """Attention, norms, embeddings, router and biases stay high precision; a dense projection is classified by the
    live name the model loads it into, a 2-D matrix only."""
    inc, exc = re.compile(lowp_export.DEFAULT_INCLUDE), re.compile(lowp_export.DEFAULT_EXCLUDE)
    w2d = torch.zeros(16, 16)

    def q(name, t=w2d, live=None, **scope):
        return lowp_export._should_quantize(name, t, inc, exc, live_names=(live or name,), **scope)

    assert q("model.layers.0.mlp.gate_proj.weight")
    assert q("model.layers.0.mlp.down_proj.weight")
    assert q("model.layers.0.mlp.experts.0.gate_proj.weight")
    assert q("model.layers.0.mlp.experts.0.w1.weight")
    assert q("model.layers.0.mlp.experts.0.w2.weight")
    assert q("model.layers.0.mlp.routed_experts.3.gate_proj.weight")
    assert not q("model.layers.0.mlp.routed_experts.3.gate_proj.weight", apply_moe_experts=False)
    # LFM-2's dense ``feed_forward.w1`` is a projection the trainer never converts: it trains in bf16 and exports in
    # bf16. DeepSeek-V4's hub ``shared_experts.w1`` loads into a live ``gate_proj``, which trains quantized.
    assert not q("model.layers.0.feed_forward.w1.weight")
    assert not q("model.layers.0.feed_forward.w2.weight")
    assert q("model.layers.0.ffn.shared_experts.w1.weight", live="model.layers.0.mlp.shared_experts.gate_proj.weight")
    assert not q("model.layers.0.ffn.shared_experts.w1.weight", apply_dense_mlp=False)
    # The owner decides, as in training: Muse Spark's attention gate, Inkling 2's output gate and ZAYA's router
    # projection share the MLP names and train in bf16; a shared expert is a dense MLP.
    assert not q("model.language_model.layers.0.self_attn.gate_proj.weight")
    assert not q("model.layers.0.self_attn.o_proj.gate_proj.weight")
    assert not q("model.layers.0.mlp.gate.down_proj.weight")
    assert q("model.layers.0.mlp.shared_experts.gate_proj.weight")
    assert q("model.layers.0.mlp.shared_expert.down_proj.weight")
    # A stored spelling outside the rule (Step-3.7's ``share_expert``) is classified by the live name it loads into.
    assert not q("model.layers.1.share_expert.gate_proj.weight")
    assert q("model.layers.1.share_expert.gate_proj.weight", live="model.layers.1.mlp.shared_experts.gate_proj.weight")
    # Fused MoE experts are 3-D nn.Parameters with no trailing .weight, so they match on shape + suffix.
    w3d = torch.zeros(8, 16, 16)
    assert q("model.layers.0.mlp.experts.gate_up_proj", w3d)
    assert q("model.layers.0.mlp.experts.down_proj", w3d)
    assert not q("model.layers.0.mlp.experts.gate_up_proj")
    # Step-3.7's 3-D banks spell a dense projection's name; with the experts out of scope they train in bf16.
    assert not q("model.layers.1.moe.gate_proj.weight", w3d, apply_moe_experts=False)
    # A 3-D tensor at a dense projection's live name is no matrix the dense conversion retypes.
    assert not q("model.layers.0.mlp.gate_proj.weight", w3d)
    # Only a projection's weight is quantized, whatever else its module holds.
    assert lowp_export._is_dense_projection("model.layers.0.mlp.gate_proj.weight")
    assert not lowp_export._is_dense_projection("model.layers.0.mlp.gate_proj.bias")

    assert not q("model.layers.0.mlp.router.weight"), "router must stay high precision"
    assert not q("model.layers.0.mlp.gate.weight"), "MoE gate must stay high precision"
    assert not q("model.embed_tokens.weight")
    assert not q("model.layers.0.input_layernorm.weight")
    assert not q("lm_head.weight")
    assert not q("model.layers.0.mlp.gate_proj.bias")

    assert not q("model.layers.0.self_attn.q_proj.weight")

    # No contraction axis to block along.
    assert not q("model.layers.0.mlp.gate_proj.weight", torch.zeros(16))
    assert not q("model.layers.0.mlp.gate_up_proj_packed")


def test_non_block_divisible_axis_left_high_precision():
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        odd = torch.randn(64, 100, dtype=torch.bfloat16)
        save_file(
            {
                "model.layers.0.mlp.gate_proj.weight": odd,
                "model.layers.0.mlp.down_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
            },
            os.path.join(src, "model.safetensors"),
            metadata={"format": "pt"},
        )
        _write_config(src, num_hidden_layers=1)

        lowp_export.quantize_checkpoint(src, out, "mxfp8")
        saved = load_file(os.path.join(out, "model.safetensors"))
        assert "model.layers.0.mlp.gate_proj.weight" in saved
        assert "model.layers.0.mlp.gate_proj.weight_packed" not in saved
        assert torch.equal(saved["model.layers.0.mlp.gate_proj.weight"], odd)
        with open(os.path.join(out, "quantization_config.json")) as f:
            mani = json.load(f)
        assert mani["quantized_weights"] == ["model.layers.0.mlp.down_proj.weight"]


@pytest.mark.parametrize(
    ("shapes", "scope"),
    [
        ({"model.layers.0.mlp.gate_proj.weight": (64, 64)}, {"include": "nomatch"}),
        ({"model.layers.0.mlp.gate_proj.weight": (64, 64)}, {"apply_dense_mlp": False}),
        ({"model.layers.0.mlp.gate_proj.weight": (64, 100)}, {}),
    ],
    ids=["include-matches-nothing", "dense-mlp-off", "no-block-divisible-axis"],
)
def test_an_export_that_scales_nothing_is_refused_before_any_write(tmp_path, shapes, scope):
    """The source's weights under a ``block_scaled`` config, which both engines refuse, would pass for an export."""
    src = tmp_path / "src"
    src.mkdir()
    tensors = {name: torch.randn(*shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    save_file(tensors, src / "model.safetensors", metadata={"format": "pt"})
    _write_config(src, num_hidden_layers=1)
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="is block-scaled under this scope"):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", **scope)
    assert not out.exists()


def test_multi_shard_checkpoint_quantized():
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        save_file(
            {"model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16)},
            os.path.join(src, "model-00001-of-00002.safetensors"),
            metadata={"format": "pt"},
        )
        save_file(
            {"model.layers.1.mlp.down_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16)},
            os.path.join(src, "model-00002-of-00002.safetensors"),
            metadata={"format": "pt"},
        )
        _write_config(src, num_hidden_layers=2)

        lowp_export.quantize_checkpoint(src, out, "mxfp8")
        merged = {}
        for fn in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            merged.update(load_file(os.path.join(out, fn)))
        assert "model.layers.0.mlp.gate_proj.weight_packed" in merged
        assert "model.layers.1.mlp.down_proj.weight_packed" in merged
        with open(os.path.join(out, "quantization_config.json")) as f:
            mani = json.load(f)
        assert len(mani["quantized_weights"]) == 2


def test_shard_enumeration_raises_when_empty():
    with tempfile.TemporaryDirectory() as d, pytest.raises(FileNotFoundError, match="safetensors"):
        checkpoint_shard_files(d)


def _quantize_one_expert(model_type: str, shape: tuple[int, int, int]) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        experts = torch.randn(*shape, dtype=torch.bfloat16) * shape[1] ** -0.5
        save_file(
            {"model.layers.0.mlp.experts.gate_up_proj": experts},
            os.path.join(src, "model.safetensors"),
            metadata={"format": "pt"},
        )
        _write_config(src, model_type)
        lowp_export.quantize_checkpoint(src, out, "mxfp8", verify=True)
        saved = load_file(os.path.join(out, "model.safetensors"))
        with open(os.path.join(out, "quantization_config.json")) as f:
            mani = json.load(f)
        return saved, mani


def test_fused_glu_experts_quantized_on_last_axis():
    """Hardcoding axis 1 blocks along N=100 and silently skips these experts, or corrupts them when N is divisible."""
    base = "model.layers.0.mlp.experts.gate_up_proj"
    saved, mani = _quantize_one_expert("qwen3_5_moe", (4, 100, 64))
    assert f"{base}.weight_packed" in saved, "fused-GLU expert must quantize along the last (contraction) axis"
    assert base not in saved
    assert mani["weight_axes"][base] == -1, "manifest must record the last-axis contraction for fused-GLU"
    assert list(saved[f"{base}.weight_scale"].shape) == [4, 100, 2]


def test_gptoss_experts_quantized_on_axis1():
    """The shape is divisible by the block only on axis 1, so it quantizes iff axis 1 is chosen."""
    base = "model.layers.0.mlp.experts.gate_up_proj"
    saved, mani = _quantize_one_expert("gpt_oss", (4, 64, 100))
    assert f"{base}.weight_packed" in saved, "gpt-oss expert must quantize along axis 1 (contraction)"
    assert base not in saved
    assert mani["weight_axes"][base] == 1, "manifest must record axis-1 contraction for gpt-oss"
    assert list(saved[f"{base}.weight_scale"].shape) == [4, 2, 100]


@pytest.mark.parametrize(
    ("model_type", "fields", "expected_axis"),
    [
        ("gpt_oss", {}, 1),
        ("qwen3_5_moe", {}, -1),
        ("glm4_moe_lite", {}, -1),
        ("mistral3", {"text_config": {"model_type": "mistral4"}}, -1),
        ("mistral3", {"text_config": {"model_type": "ministral3"}}, None),
        ("mistral3", {"text_config": {"model_type": "mistral"}}, None),
        ("qwen3", {}, None),
    ],
)
def test_fused_expert_axis_comes_from_the_text_towers_family(model_type, fields, expected_axis):
    """The export reads the family off the config it builds: a wrong axis block-scales the output dim and silently
    corrupts every dequantized expert, and a composite spelling over a dense tower names no family."""
    family = find_moe_family_spec_for_config(AutoConfig.for_model(model_type, **fields))
    assert (family.fused_contraction_axis if family is not None else None) == expected_axis


def test_a_fused_bank_of_a_family_with_no_moe_spec_raises():
    """No spec gives its contraction axis, and no EP layer quantized it in training."""
    with pytest.raises(ValueError, match="under no Halo MoE family spec"):
        _quantize_one_expert("qwen3", (4, 64, 64))


def test_an_expert_bank_under_an_undeclared_fused_name_is_refused_before_any_write(tmp_path):
    """Only ``moe.down_proj`` is a class-declared fused key, so the export would quantize it alone and fail to
    reproduce the QAT forward."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    prefix = "model.language_model.layers.1.moe"
    save_file(
        {
            f"{prefix}.gate_proj": torch.randn(4, 64, 64, dtype=torch.bfloat16),
            f"{prefix}.up_proj": torch.randn(4, 64, 64, dtype=torch.bfloat16),
            f"{prefix}.down_proj": torch.randn(4, 64, 64, dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        },
        os.path.join(src, "model.safetensors"),
        metadata={"format": "pt"},
    )
    _write_config(src, "step3p7")

    with pytest.raises(ValueError, match="its name is not a fused expert key"):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8")
    assert not out.exists(), "a refused conversion must not create its output directory"

    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", apply_moe_experts=False)
    saved = set(load_file(os.path.join(out, "model.safetensors")))
    assert {f"{prefix}.{name}" for name in ("gate_proj", "up_proj", "down_proj")} <= saved, (
        "with experts out of scope every bank is copied through unchanged"
    )
    assert "model.language_model.layers.0.mlp.gate_proj.weight_packed" in saved


def test_a_3d_bank_spelled_like_a_dense_projection_stays_in_bf16_with_the_experts_out_of_scope(tmp_path):
    """Step-3.7's hub ``moe.{gate,up,down}_proj.weight`` banks: training under --no-lowp_apply_moe_experts leaves its
    experts bf16, and the dense branch takes 2-D matrices only."""
    src, out = tmp_path / "src", tmp_path / "out"
    save_tiny_hub_checkpoint(TINY_MOE_FAMILIES["step3p7"], str(src))
    banks = {key for key, tensor in load_file(str(src / "model.safetensors")).items() if tensor.dim() == 3}
    banks = {key for key in banks if ".moe." in key}
    assert banks, "premise: the tiny Step-3.7 hub checkpoint stores 3-D moe.* banks"

    lowp_export.quantize_checkpoint(str(src), str(out), "nvfp4", apply_moe_experts=False, verify=True)
    with open(out / "quantization_config.json") as f:
        quantized = set(json.load(f)["quantized_weights"])
    assert not banks & quantized, f"bf16-trained expert banks exported block-scaled: {sorted(banks & quantized)[:3]}"
    assert any("share_expert" in key for key in quantized), "premise: the dense shared expert is exported"


def test_a_dense_tower_under_a_moe_spelling_exports_with_experts_in_scope(tmp_path):
    """Ministral 3's ``mistral3`` composite wraps a dense ``ministral3`` tower, which holds no expert to scope."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    name = "model.language_model.layers.0.mlp.gate_proj.weight"
    save_file(
        {name: torch.randn(64, 64, dtype=torch.bfloat16)},
        os.path.join(src, "model.safetensors"),
        metadata={"format": "pt"},
    )
    _write_config(src, "mistral3", text_config={"model_type": "ministral3"})

    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8")
    assert "model.language_model.layers.0.mlp.gate_proj.weight_packed" in load_file(
        os.path.join(out, "model.safetensors")
    )


def test_a_moe_checkpoint_whose_experts_match_nothing_is_refused(tmp_path):
    """Inkling's hub spelling matches no roster name, so the export would copy every expert in bf16 and still claim
    QAT parity."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    tensors = {
        "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.w13_weight": torch.randn(4, 128, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.w2_weight": torch.randn(4, 64, 64, dtype=torch.bfloat16),
    }
    save_file(tensors, os.path.join(src, "model.safetensors"), metadata={"format": "pt"})
    _write_config(src, "qwen3_moe", num_hidden_layers=1)

    with pytest.raises(ValueError, match="no expert weight is in the low-precision scope"):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8")
    assert not out.exists()

    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", apply_moe_experts=False)
    written = load_file(os.path.join(out, "model.safetensors"))
    assert "model.layers.0.mlp.gate_proj.weight_packed" in written
    assert torch.equal(
        written["model.layers.0.mlp.experts.w2_weight"], tensors["model.layers.0.mlp.experts.w2_weight"]
    )


def test_vision_tower_projections_are_never_quantized():
    """``apply_lowp_compute`` converts the text backbone only; a quantized tower computes in a format training never
    saw."""
    inc, exc = re.compile(lowp_export.DEFAULT_INCLUDE), re.compile(lowp_export.DEFAULT_EXCLUDE)
    w2d = torch.zeros(16, 16)
    for name in (
        "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight",
        "model.vision_tower.encoder.layers.3.mlp.fc2.weight",
        "visual.blocks.0.mlp.gate_proj.weight",
        "model.visual.blocks.7.mlp.down_proj.weight",
        "multi_modal_projector.linear_1.weight",
        "model.multi_modal_projector.mlp.up_proj.weight",
    ):
        assert not lowp_export._should_quantize(name, w2d, inc, exc, live_names=(name,)), (
            f"{name} was quantized but trains in bf16"
        )


def test_the_quantizable_name_set_is_derived_from_the_two_rosters():
    """A restated pattern matches names no lowp path converts, and a new per-expert layout has to be remembered
    twice."""
    declared = set(MLP_PROJECTIONS) | set(HF_FUSED_EXPERT_KEYS) | {k for keys in per_expert_layouts() for k in keys}
    assert set(lowp_export._QUANTIZABLE_WEIGHT_NAMES) == declared
    assert {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3"} <= declared
    for never_converted in ("fc1", "fc2", "mlp", "feed_forward", "experts"):
        assert never_converted not in lowp_export._QUANTIZABLE_WEIGHT_NAMES


def test_fused_expert_names_name_no_per_expert_projection():
    """A per-expert projection among them invites quantizing the wrong tensor on a guessed axis."""
    assert {"gate_up_proj", "down_proj"} <= set(HF_FUSED_EXPERT_KEYS)
    for never_fused in ("w1", "w2", "w3", "fc1", "fc2"):
        assert never_fused not in HF_FUSED_EXPERT_KEYS


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "nvfp4"])
def test_verify_refuses_a_non_finite_weight(fmt):
    """The relative error is NaN and ``max(x, nan)`` returns ``x``, so the running maximum stays 0.0 and the tool
    prints OK over a poisoned export."""
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.02
        weight[3, 7] = float("nan")
        save_file({"model.layers.0.mlp.down_proj.weight": weight}, os.path.join(src, "model.safetensors"))
        _write_config(src, num_hidden_layers=1)
        with pytest.raises(ValueError, match="non-finite"):
            lowp_export.quantize_checkpoint(src, out, fmt, verify=True)


def _flushing_mxfp4_weight() -> torch.Tensor:
    """Each 32-block pairs one element just above 6 x 2^k, a bf16 value whose block scale becomes 2^(k+1), with 31 at
    0.24 x 2^(k+1), below half the smallest e2m1 step, which round to zero: a round-trip relerr near 0.4."""
    weight = torch.full((64, 128), 0.24 * 2.0**-3, dtype=torch.float32)
    weight[:, ::32] = 6 * 2.0**-4 * (1 + 2.0**-6)
    return weight.to(torch.bfloat16)


def test_verify_fails_past_the_format_tolerance(tmp_path):
    """At the shipped tolerance: a weight whose blocks flush to zero round-trips past mxfp4's own error, and the
    refused export stops before its index and config, so it does not load."""
    src = tmp_path / "src"
    src.mkdir()
    weight = _flushing_mxfp4_weight()
    save_file({"model.layers.0.mlp.down_proj.weight": weight}, os.path.join(src, "model.safetensors"))
    _write_config(src, num_hidden_layers=1)

    with pytest.raises(ValueError, match=r"down_proj\.weight.*past the mxfp4 tolerance 0\.35"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp4", verify=True)
    written = {path.name for path in (tmp_path / "out").iterdir()}
    assert not written & {"config.json", "quantization_config.json"}, f"a refused export must not load: {written}"
    lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out8"), "mxfp8", verify=True)  # mxfp8 holds it


def _write_fused_glu_checkpoint(directory, model_type: str, gate_up: tuple, down: tuple) -> None:
    directory.mkdir()
    banks = {
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(*gate_up, dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.down_proj": torch.randn(*down, dtype=torch.bfloat16),
    }
    save_file(banks, str(directory / "model.safetensors"), metadata={"format": "pt"})
    _write_config(directory, model_type, num_hidden_layers=1)


@pytest.mark.parametrize(("model_type", "axis"), [("gpt_oss", 1), ("qwen3_5_moe_text", -1)])
def test_a_fused_glu_pair_stored_against_the_declared_axis_is_refused(tmp_path, model_type, axis):
    """The other convention's banks at hidden = expert width = 64, a square ``down_proj`` and a ``gate_up_proj`` whose
    block-scaled round trip is as accurate on either axis, so --verify passes; their widths do not chain on the
    declared axis."""
    experts, hidden, width = 4, 64, 64
    own = {"gate_up": (experts, hidden, 2 * width), "down": (experts, width, hidden)}
    if axis == -1:
        own = {"gate_up": (experts, 2 * width, hidden), "down": (experts, hidden, width)}
    swapped = {key: (shape[0], shape[2], shape[1]) for key, shape in own.items()}

    _write_fused_glu_checkpoint(tmp_path / "own", model_type, own["gate_up"], own["down"])
    lowp_export.quantize_checkpoint(str(tmp_path / "own"), str(tmp_path / "own-out"), "mxfp8", verify=True)

    _write_fused_glu_checkpoint(tmp_path / "swapped", model_type, swapped["gate_up"], swapped["down"])
    with pytest.raises(ValueError, match=rf"fused_contraction_axis {axis}.*Correct the family's MoEFamilySpec"):
        lowp_export.quantize_checkpoint(str(tmp_path / "swapped"), str(tmp_path / "out"), "mxfp8", verify=True)
    assert not (tmp_path / "out").exists()


def _plant_previous_run(out_dir: str, *, single: bool, index_shards: tuple[str, ...] = ()) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if single:
        save_file({"stale.weight": torch.zeros(2, 2)}, os.path.join(out_dir, "model.safetensors"))
    for shard in index_shards:
        save_file({"stale.weight": torch.zeros(2, 2)}, os.path.join(out_dir, shard))
    if index_shards:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": {f"stale.{i}": s for i, s in enumerate(index_shards)}}, f)


def _weight_files(out_dir: str) -> set[str]:
    return set(weight_files(out_dir))


def test_single_file_output_sweeps_a_previous_runs_index():
    """Every index-first reader would follow the stale index to shards this run does not have."""
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        _make_checkpoint(src)
        _plant_previous_run(out, single=False, index_shards=("model-00001-of-00002.safetensors",))

        lowp_export.quantize_checkpoint(src, out, "mxfp8")

        assert _weight_files(out) == {"model.safetensors"}, f"stale files survived: {sorted(_weight_files(out))}"
        assert not os.path.exists(os.path.join(out, "model.safetensors.index.json"))
        saved = load_file(os.path.join(out, "model.safetensors"))
        assert "stale.weight" not in saved and "model.layers.0.mlp.gate_proj.weight_packed" in saved
        assert os.path.isfile(os.path.join(out, "quantization_config.json"))
        assert os.path.isfile(os.path.join(out, "config.json"))


def test_sharded_output_keeps_its_own_index_and_drops_the_stale_single_file():
    """``from_pretrained`` prefers a leftover ``model.safetensors`` over the index, serving the previous run's
    weights."""
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        for i, name in enumerate(("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")):
            save_file(
                {f"model.layers.{i}.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16)},
                os.path.join(src, name),
                metadata={"format": "pt"},
            )
        _write_config(src, num_hidden_layers=2)
        _plant_previous_run(out, single=True)

        lowp_export.quantize_checkpoint(src, out, "mxfp8")

        assert _weight_files(out) == {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            written = json.load(f)["weight_map"]
        assert set(written.values()) == _weight_files(out), (
            "the surviving index does not describe the surviving shards"
        )


def test_keep_window_refuses_two_interleaved_block_numberings():
    """A second stack shares the ``layers.N`` index space, so the window holds back whichever block it hits."""
    with tempfile.TemporaryDirectory() as root:
        src, out = os.path.join(root, "src"), os.path.join(root, "out")
        os.makedirs(src)
        save_file(
            {
                "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
                "model.layers.1.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
                "model.mtp.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
            },
            os.path.join(src, "model.safetensors"),
            metadata={"format": "pt"},
        )
        _write_config(src, num_hidden_layers=2)

        with pytest.raises(ValueError, match="span 2"):
            lowp_export.quantize_checkpoint(src, out, "mxfp8", keep_last_blocks=1)

        # The guard must not become a blanket refusal of multi-stack checkpoints.
        lowp_export.quantize_checkpoint(src, out, "mxfp8")
        assert "model.mtp.layers.0.mlp.gate_proj.weight_packed" in load_file(os.path.join(out, "model.safetensors"))


def test_keep_window_refuses_a_stored_block_past_the_trained_depth(tmp_path):
    """A same-root tail (GLM-4.7-Flash's MTP ``layers.47`` beside 47 trained blocks) would move the window off the
    block training kept."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    tensors = {f"model.layers.{i}.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) for i in range(3)}
    save_file(tensors, str(src / "model.safetensors"), metadata={"format": "pt"})
    _write_config(src, num_hidden_layers=2)

    with pytest.raises(ValueError, match=r"count the 2 blocks.*'model\.layers\.2\.mlp\.gate_proj\.weight'"):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", keep_last_blocks=1)
    assert not out.exists()
    exclude = lowp_export.DEFAULT_EXCLUDE + r"|layers\.2\."
    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", keep_last_blocks=1, exclude=exclude)
    with open(out / "quantization_config.json") as f:
        assert json.load(f)["scope"]["kept_blocks"] == [1]


def test_keep_window_counts_a_hybrid_stack_ending_in_a_block_with_no_mlp(tmp_path):
    """Nemotron-H blocks [moe, mamba, moe, attention]: training keeps block 3, the attention block, so block 2's experts
    train quantized."""
    kinds = ["moe", "mamba", "moe", "attention"]
    config = {key: value for key, value in TINY_NEMOTRON_H_CONFIG.items() if key != "time_step_limit"}
    src, out = tmp_path / "src", tmp_path / "out"
    NemotronHConfig(**{**config, "layers_block_type": kinds, "num_hidden_layers": len(kinds)}).save_pretrained(src)
    rnd = lambda *shape: (torch.randn(*shape) * 0.02).to(torch.bfloat16)  # noqa: E731
    tensors = {}
    for layer, kind in enumerate(kinds):
        prefix = f"backbone.layers.{layer}"
        if kind == "mamba":
            tensors[f"{prefix}.mixer.in_proj.weight"] = rnd(256, 64)
        elif kind == "attention":
            tensors[f"{prefix}.mixer.q_proj.weight"] = rnd(64, 64)
        else:
            for expert in range(2):
                tensors[f"{prefix}.mixer.experts.{expert}.up_proj.weight"] = rnd(32, 32)
                tensors[f"{prefix}.mixer.experts.{expert}.down_proj.weight"] = rnd(32, 32)
    save_file(tensors, str(src / "model.safetensors"), metadata={"format": "pt"})

    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", keep_last_blocks=1)
    with open(out / "quantization_config.json") as f:
        manifest = json.load(f)
    assert manifest["scope"]["kept_blocks"] == [3]
    assert "backbone.layers.2.mixer.experts.0.up_proj.weight" in manifest["quantized_weights"]


def test_keep_window_counts_every_block_under_a_narrowed_include(tmp_path):
    """Qwen3-MoE whose last block is dense, exported with --include naming the experts: training keeps block 2."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    tensors = {}
    for layer in (0, 1):
        for expert in range(2):
            for proj, shape in (("gate_proj", (64, 128)), ("up_proj", (64, 128)), ("down_proj", (128, 64))):
                tensors[f"model.layers.{layer}.mlp.experts.{expert}.{proj}.weight"] = torch.randn(*shape).bfloat16()
    for proj, shape in (("gate_proj", (256, 128)), ("up_proj", (256, 128)), ("down_proj", (128, 256))):
        tensors[f"model.layers.2.mlp.{proj}.weight"] = torch.randn(*shape).bfloat16()
    save_file(tensors, str(src / "model.safetensors"), metadata={"format": "pt"})
    _write_config(src, "qwen3_moe", num_hidden_layers=3, mlp_only_layers=[2])

    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", include=r"experts\.\d+\.", keep_last_blocks=1)
    with open(out / "quantization_config.json") as f:
        manifest = json.load(f)
    assert manifest["scope"]["kept_blocks"] == [2]
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in manifest["quantized_weights"]


def test_a_negative_keep_window_is_refused_as_training_refuses_it(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    with pytest.raises(ValueError, match="lowp_keep_first_blocks / lowp_keep_last_blocks must be >= 0"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8", keep_last_blocks=-1)
    assert not (tmp_path / "out").exists()


def test_an_unreadable_config_is_refused_before_any_write(tmp_path):
    """Read as no model_type, it skips the MoE expert gate and fails at the manifest stamp with a half-written
    output directory."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    save_file(
        {
            "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.w13_weight": torch.randn(4, 128, 64, dtype=torch.bfloat16),
        },
        os.path.join(src, "model.safetensors"),
        metadata={"format": "pt"},
    )
    (src / "config.json").write_text('{"model_type": "qwen3_moe"')

    with pytest.raises(json.JSONDecodeError):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8")
    assert not out.exists(), "an unreadable config must be refused before the output directory is created"


@pytest.mark.parametrize(
    ("config", "remedy"),
    [
        (None, "export a complete checkpoint directory"),
        ({"model_type": "not_a_registered_family"}, "Export the config.json the training run saved"),
        ({"model_type": "qwen3", "hidden_size": "wide"}, "Export the config.json the training run saved"),
        (
            {"model_type": "remote_family", "auto_map": {"AutoConfig": "configuration_remote.RemoteConfig"}},
            "Pass --trust_remote_code",
        ),
    ],
    ids=["no-config", "config-that-does-not-build", "field-that-fails-validation", "remote-code-untrusted"],
)
def test_a_checkpoint_whose_model_does_not_build_is_refused_before_any_write(tmp_path, config, remedy):
    """Without the model the export cannot read which module a stored weight trains as."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    save_file({"model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64).bfloat16()}, str(src / "model.safetensors"))
    if config is not None:
        (src / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=rf"export builds.*{remedy}|{remedy}"):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8")
    assert not out.exists()


def _fp8_release(directory) -> torch.Tensor:
    """A fine-grained FP8 projection with its 128x128 ``weight_scale_inv``; returns the weight it encodes."""
    directory.mkdir()
    weight = torch.randn(256, 512) * 0.02
    codes, scale_inv = quantize_block_fp8(weight)
    save_file(
        {
            "model.layers.0.mlp.gate_proj.weight": codes,
            "model.layers.0.mlp.gate_proj.weight_scale_inv": scale_inv,
            "model.layers.0.self_attn.q_proj.weight": torch.randn(512, 512).bfloat16(),
        },
        str(directory / "model.safetensors"),
    )
    return weight


@pytest.mark.parametrize("claim", ["quantization_config", "hf_quant_config", "none"])
def test_a_quantized_source_is_refused_before_any_write(tmp_path, claim):
    """Read as values, the FP8 codes decode thousands of times off with their scales carried through as unknown
    tensors, and --verify would compare against the codes and pass."""
    src, out = tmp_path / "src", tmp_path / "out"
    _fp8_release(src)
    fields = {"num_hidden_layers": 1}
    if claim == "quantization_config":
        fields["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    if claim == "hf_quant_config":
        (src / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "FP8"}}))
    _write_config(src, **fields)
    match = {
        "quantization_config": "config.json declares quantization_config quant_method 'fp8'",
        "hf_quant_config": rf"stored as F8_E4M3 .*{HF_QUANT_CONFIG_FILE} names 'FP8'",
        "none": r"'model.layers.0.mlp.gate_proj.weight' is stored as F8_E4M3 and config\.json declares no",
    }[claim]
    with pytest.raises(ValueError, match=match):
        lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8", verify=True)
    assert not out.exists()


@pytest.mark.parametrize(("fmt", "precision"), [("mxfp8", "fp8"), ("nvfp4", "fp4"), ("mxfp4", "mxfp4")])
def test_the_manifest_names_the_lowp_precision_that_trains_in_the_format(tmp_path, fmt, precision):
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), fmt)
    with open(tmp_path / "out" / "quantization_config.json") as f:
        assert f"(lowp_precision: {precision}, i.e. {fmt})" in json.load(f)["note"]


def test_a_scope_that_applies_to_nothing_is_refused_as_training_refuses_it(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    with pytest.raises(ValueError, match="low precision would apply to nothing"):
        lowp_export.quantize_checkpoint(
            str(src), str(tmp_path / "out"), "mxfp8", apply_dense_mlp=False, apply_moe_experts=False
        )
    assert not (tmp_path / "out").exists()


def test_the_keep_window_depth_is_the_text_decoders_beside_a_deeper_vision_tower(tmp_path):
    """Counted over the whole model, a vision tower's ``layers.N`` would move the window off the text end-blocks."""
    src = tmp_path / "src"
    save_tiny_hub_checkpoint(TINY_MOE_VLM_FAMILIES["mistral3"], str(src))
    config = json.loads((src / "config.json").read_text())
    text_blocks = config["text_config"]["num_hidden_layers"]
    config["vision_config"]["num_hidden_layers"] = text_blocks + 3
    (src / "config.json").write_text(json.dumps(config))
    assert lowp_export._resolve_model_view(str(src), trust_remote_code=False).block_count == text_blocks


def test_a_stored_key_the_load_splits_is_refused(tmp_path, monkeypatch):
    """The forward quantized each live module apart, which one block-scaled tensor cannot reproduce."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _make_checkpoint(str(src))
    resolve = lowp_export._resolve_model_view
    key = "model.layers.0.mlp.gate_proj.weight"

    def split_view(input_dir, *, trust_remote_code):
        view = resolve(input_dir, trust_remote_code=trust_remote_code)
        halves = (key, key.replace("gate_proj", "up_proj"))
        return replace(view, live_names={**view.live_names, key: halves})

    monkeypatch.setattr(lowp_export, "_resolve_model_view", split_view)
    with pytest.raises(ValueError, match="which the QAT forward quantized one by one"):
        lowp_export.quantize_checkpoint(str(src), str(out), "nvfp4")
    assert not out.exists()


def test_an_expert_bank_the_load_splits_exports_whole(tmp_path, monkeypatch):
    """An EP layer quantizes the bank it holds, not the modules a load splits it into, so the split-key refusal is for
    dense keys only."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    key = "model.layers.0.mlp.experts.gate_up_proj"
    save_file({key: torch.randn(4, 100, 64, dtype=torch.bfloat16) * 64**-0.5}, str(src / "model.safetensors"))
    _write_config(src, "qwen3_5_moe")
    resolve = lowp_export._resolve_model_view

    def split_view(input_dir, *, trust_remote_code):
        view = resolve(input_dir, trust_remote_code=trust_remote_code)
        return replace(view, live_names={**view.live_names, key: (key, key.replace("gate_up_proj", "up_proj"))})

    monkeypatch.setattr(lowp_export, "_resolve_model_view", split_view)
    lowp_export.quantize_checkpoint(str(src), str(out), "mxfp8")
    assert f"{key}.weight_packed" in load_file(str(out / "model.safetensors"))


def test_a_modelopt_manifest_beside_float_weights_exports(tmp_path):
    """A bf16 save of a dequantized ModelOpt release copies the manifest across over float weights, as the loads
    judge it (``find_quantization_claim``)."""
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    (src / HF_QUANT_CONFIG_FILE).write_text(json.dumps({"quantization": {"quant_algo": "FP8"}}))
    lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8")
    with open(tmp_path / "out" / "quantization_config.json") as f:
        assert json.load(f)["quantized_weights"]


def test_an_earlier_export_is_refused_as_a_source(tmp_path):
    """Its ``weight_packed`` codes and block scales would ride through, under a manifest rewritten over its own."""
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    lowp_export.quantize_checkpoint(str(src), str(tmp_path / "once"), "mxfp8")
    with pytest.raises(ValueError, match="declares quantization_config quant_method 'block_scaled'"):
        lowp_export.quantize_checkpoint(str(tmp_path / "once"), str(tmp_path / "twice"), "nvfp4")
    assert not (tmp_path / "twice").exists()


def test_a_selected_weight_stored_as_codes_is_refused(tmp_path):
    """No config claim and no float8 dtype: an integer tensor under a projection's name holds codes, not values."""
    src = tmp_path / "src"
    src.mkdir()
    save_file(
        {"model.layers.0.mlp.gate_proj.weight": torch.randint(0, 255, (64, 32), dtype=torch.uint8)},
        str(src / "model.safetensors"),
    )
    _write_config(src, num_hidden_layers=1)
    with pytest.raises(ValueError, match=r"gate_proj\.weight' is in the low-precision scope but stored as U8"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8")


def _fp32_master_checkpoint(directory) -> torch.Tensor:
    """A checkpoint-N under fp32 masters: an fp32 projection whose bf16 copy, the one the QAT forward quantizes,
    rounds across grid steps."""
    directory.mkdir()
    torch.manual_seed(0)
    master = torch.randn(128, 256) * 256**-0.5
    save_file({"model.layers.0.mlp.gate_proj.weight": master}, str(directory / "model.safetensors"))
    _write_config(directory, num_hidden_layers=1)
    return master


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "nvfp4"])
def test_an_fp32_master_exports_the_bf16_copy_the_forward_quantized(tmp_path, fmt):
    master = _fp32_master_checkpoint(tmp_path / "src")
    trained = fake_quant(master.to(torch.bfloat16), fmt, axis=-1).float()
    assert not torch.equal(fake_quant(master, fmt, axis=-1).float(), trained), "premise: the two copies quantize apart"

    lowp_export.quantize_checkpoint(
        str(tmp_path / "src"), str(tmp_path / "out"), fmt, compute_dtype=torch.bfloat16, verify=True
    )
    assert torch.equal(
        decode_block_scaled_export(str(tmp_path / "out"))["model.layers.0.mlp.gate_proj.weight"], trained
    )
    with open(tmp_path / "out" / "quantization_config.json") as f:
        assert json.load(f)["compute_dtype"] == "bfloat16"

    # A run that computed in fp32 (bf16: false) quantized the master itself.
    lowp_export.quantize_checkpoint(
        str(tmp_path / "src"), str(tmp_path / "out32"), fmt, compute_dtype=torch.float32, verify=True
    )
    assert torch.equal(
        decode_block_scaled_export(str(tmp_path / "out32"))["model.layers.0.mlp.gate_proj.weight"],
        fake_quant(master, fmt, axis=-1).float(),
    )
    with open(tmp_path / "out32" / "quantization_config.json") as f:
        assert json.load(f)["compute_dtype"] == "float32"


def test_an_fp32_selection_whose_precision_nothing_records_is_refused_before_any_write(tmp_path):
    """An fp32 master is quantized from its bf16 copy under bf16: true and as it is under bf16: false, so with no flag
    and no record either guess can export weights the forward never used."""
    _fp32_master_checkpoint(tmp_path / "src")
    with pytest.raises(ValueError, match=r"stored in float32.*Pass the run's precision flag: --bf16 or --no-bf16"):
        lowp_export.quantize_checkpoint(str(tmp_path / "src"), str(tmp_path / "out"), "mxfp8", trust_remote_code=True)
    assert not (tmp_path / "out").exists()


def _record_training_args(directory, *, bf16: bool) -> None:
    """What the base Trainer save writes beside the weights: the run's arguments, pickled."""
    args = TrainingArguments(output_dir=str(directory), bf16=bf16, use_cpu=True, report_to=[])
    torch.save(args, directory / TRAINING_ARGS_FILE)


@pytest.mark.parametrize(("bf16", "copy"), [(True, torch.bfloat16), (False, torch.float32)])
def test_with_no_flag_the_precision_training_args_records_sets_the_copy_quantized(tmp_path, bf16, copy):
    master = _fp32_master_checkpoint(tmp_path / "src")
    _record_training_args(tmp_path / "src", bf16=bf16)
    lowp_export.quantize_checkpoint(str(tmp_path / "src"), str(tmp_path / "out"), "mxfp8", trust_remote_code=True)
    assert torch.equal(
        decode_block_scaled_export(str(tmp_path / "out"))["model.layers.0.mlp.gate_proj.weight"],
        fake_quant(master.to(copy), "mxfp8", axis=-1).float(),
    )
    with open(tmp_path / "out" / "quantization_config.json") as f:
        assert json.load(f)["compute_dtype"] == str(copy).removeprefix("torch.")


def test_training_args_is_not_unpickled_without_trust_remote_code(tmp_path):
    """Loading a pickle runs code it names, the trust --trust_remote_code extends to the checkpoint."""
    _fp32_master_checkpoint(tmp_path / "src")
    _record_training_args(tmp_path / "src", bf16=False)
    with pytest.raises(ValueError, match=r"read only under --trust_remote_code"):
        lowp_export.quantize_checkpoint(str(tmp_path / "src"), str(tmp_path / "out"), "mxfp8", trust_remote_code=False)


class _VanishedArgs:
    """An arguments class a later release renamed or moved: its pickle names a module that no longer imports."""

    __module__ = "halo_vanished_arguments_module"

    bf16 = False
    fp16 = False


@pytest.mark.parametrize("stored", [torch.float32, torch.bfloat16])
def test_a_training_args_that_does_not_unpickle_is_refused_with_the_flag_remedy(tmp_path, stored):
    """With no flag the export reads the record, so one whose class is gone stops before any write, naming the file
    and the flags that replace it, for a bf16-stored selection too; a flag skips the record."""
    src = tmp_path / "src"
    master = _fp32_master_checkpoint(src)
    if stored is torch.bfloat16:
        save_file({"model.layers.0.mlp.gate_proj.weight": master.to(stored)}, str(src / "model.safetensors"))
    module = types.ModuleType(_VanishedArgs.__module__)
    module._VanishedArgs = _VanishedArgs
    with mock.patch.dict(sys.modules, {_VanishedArgs.__module__: module}):
        torch.save(_VanishedArgs(), src / TRAINING_ARGS_FILE)
    with pytest.raises(ValueError, match=rf"{TRAINING_ARGS_FILE} records .* does not unpickle .* --bf16 or --no-bf16"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8", trust_remote_code=True)
    assert not (tmp_path / "out").exists()
    lowp_export.quantize_checkpoint(
        str(src), str(tmp_path / "flagged"), "mxfp8", compute_dtype=torch.bfloat16, trust_remote_code=True
    )


def _raise_at_rebuild(error: type[Exception]) -> None:
    raise error("a value the run's arguments class no longer takes")


class _ArgsThatFailToRebuild:
    """A record whose class still imports and whose rebuild raises: an enum member a later release dropped gives
    ``ValueError``, a constructor that changed ``TypeError``."""

    def __init__(self, error: type[Exception]):
        self.error = error

    def __reduce__(self):
        return (_raise_at_rebuild, (self.error,))


@pytest.mark.parametrize("error", [ValueError, TypeError])
def test_a_training_args_whose_rebuild_raises_is_refused_with_the_flag_remedy(tmp_path, error):
    src = tmp_path / "src"
    _fp32_master_checkpoint(src)
    torch.save(_ArgsThatFailToRebuild(error), src / TRAINING_ARGS_FILE)
    with pytest.raises(ValueError, match=rf"{TRAINING_ARGS_FILE} records .* does not unpickle .* --bf16 or --no-bf16"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8", trust_remote_code=True)
    assert not (tmp_path / "out").exists()


def test_verify_measures_the_round_trip_against_the_copy_the_forward_quantized(tmp_path, caplog):
    """The bf16 copy of this fp32 master sits on mxfp8's grid, so the forward's weight round-trips exactly; measured
    against the master, the bf16 rounding the forward never saw would read as an error of about 2^-10."""
    src = tmp_path / "src"
    src.mkdir()
    torch.manual_seed(0)
    grid = torch.tensor([1.0, -1.25, 1.5, -1.75, 0.5, -0.625, 0.75, -0.875])
    on_grid = grid[torch.randint(0, len(grid), (64, 64))]
    master = on_grid * (1 + 2**-10)
    assert torch.equal(master.to(torch.bfloat16).float(), on_grid), "premise: the bf16 copy rounds back onto the grid"
    save_file({"model.layers.0.mlp.gate_proj.weight": master}, str(src / "model.safetensors"))
    _write_config(src, num_hidden_layers=1)
    with caplog.at_level(logging.INFO, logger=lowp_export.__name__):
        lowp_export.quantize_checkpoint(
            str(src), str(tmp_path / "out"), "mxfp8", compute_dtype=torch.bfloat16, verify=True
        )
    assert "max relerr = 0.0000" in caplog.text


@pytest.mark.parametrize(("stored", "compute"), [(torch.bfloat16, torch.float32), (torch.float16, torch.bfloat16)])
def test_a_weight_narrower_than_the_compute_dtype_is_refused(tmp_path, stored, compute):
    """A bf16 save of a run that computed in fp32 (save_model writes bf16) lost bits its forward quantized; an fp16 save
    exported at bf16 would be rounded into a copy no forward used."""
    src = tmp_path / "src"
    src.mkdir()
    save_file({"model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64).to(stored)}, str(src / "model.safetensors"))
    _write_config(src, num_hidden_layers=1)
    with pytest.raises(ValueError, match=r"does not hold the torch\.\w+ copy the QAT forward quantized"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8", compute_dtype=compute)
    assert not (tmp_path / "out").exists()


def test_an_fp16_compute_dtype_is_refused_as_training_refuses_it(tmp_path):
    """Low-precision training refuses dtype=float16, so no forward quantized an fp16 copy."""
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    with pytest.raises(ValueError, match="compute_dtype float16"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8", compute_dtype=torch.float16)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("marker", [MERGED_ADAPTER_CONFIG_DIR, RESUME_ADAPTER_DIR])
def test_a_merged_adapter_source_warns_and_says_so_in_the_manifest(tmp_path, caplog, marker):
    """Training computed Q(W)x + BAx with the adapter in bf16; the merged export serves Q(W + BA). A merge_peft_adapters
    output keeps the adapter's config, a merge-on-save checkpoint-N the unmerged adapter."""
    src = tmp_path / "src"
    src.mkdir()
    _make_checkpoint(str(src))
    (src / marker).mkdir()
    (src / marker / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}))
    with caplog.at_level(logging.WARNING, logger=lowp_export.__name__):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "mxfp8")
    assert "merged a LoRA adapter into its base" in caplog.text
    with open(tmp_path / "out" / "quantization_config.json") as f:
        manifest = json.load(f)
    assert manifest["merged_adapter"] is True
    assert "Q(W + BA)" in manifest["note"] and "serving the adapter beside it" in manifest["note"]


def test_a_gateless_moe_has_no_compressed_tensors_expert_export(tmp_path):
    """vLLM's compressed-tensors MoE method looks Nemotron-H's missing gate up as ``experts.0.None`` and raises; the
    dense projections still export."""
    src = tmp_path / "src"
    save_tiny_hub_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], str(src))
    with pytest.raises(ValueError, match="expert of a gateless MoE"):
        lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "nvfp4", export_format=COMPRESSED_TENSORS)
    assert not (tmp_path / "out").exists()
    lowp_export.quantize_checkpoint(
        str(src), str(tmp_path / "dense"), "nvfp4", export_format=COMPRESSED_TENSORS, apply_moe_experts=False
    )
    assert any("shared_experts" in key for key in decode_compressed_tensors_export(str(tmp_path / "dense")))


@pytest.mark.parametrize(
    ("family", "remedy"),
    [
        ("gpt_oss", "its release's own MXFP4 layout"),
        ("gemma4_text", "no per-expert spelling to un-fuse to"),
        ("mistral4", "no per-expert spelling to un-fuse to"),
        ("zaya", "no per-expert spelling to un-fuse to"),
        ("muse_spark", "no per-expert spelling to un-fuse to"),
    ],
)
def test_a_fused_bank_names_the_way_out_its_family_has(tmp_path, family, remedy):
    """The un-fuse tool refuses a family with no per-expert spelling, so pointing there would be a dead end; a family
    with one keeps the un-fuse remedy (``test_lowp_export_compressed_tensors``)."""
    src = tmp_path / "src"
    save_tiny_hub_checkpoint(TINY_MOE_FAMILIES[family], str(src))
    with pytest.raises(ValueError, match=remedy):
        lowp_export.quantize_checkpoint(
            str(src), str(tmp_path / "out"), "nvfp4", export_format=COMPRESSED_TENSORS, trust_remote_code=True
        )


@pytest.mark.parametrize(
    "family",
    [TINY_UNWRAPPED_MOE_FAMILY, TINY_UNWRAPPED_COMPOSITE_FAMILIES["minimax_m3_vl"]],
    ids=["mixtral", "minimax_m3_vl"],
)
def test_experts_no_family_spec_claims_are_refused_as_training_refuses_them(tmp_path, family):
    """No EP layer wraps them, so training refuses lowp_apply_moe_experts there and they trained in bf16."""
    src, out = tmp_path / "src", tmp_path / "out"
    save_tiny_hub_checkpoint(family, str(src))
    with pytest.raises(ValueError, match="under no Halo MoE family spec"):
        lowp_export.quantize_checkpoint(str(src), str(out), "nvfp4")
    assert not out.exists()


def test_a_moe_with_no_family_spec_exports_its_dense_scope(tmp_path):
    src = tmp_path / "src"
    save_tiny_hub_checkpoint(TINY_UNWRAPPED_COMPOSITE_FAMILIES["minimax_m3_vl"], str(src))
    lowp_export.quantize_checkpoint(str(src), str(tmp_path / "out"), "nvfp4", apply_moe_experts=False)
    with open(tmp_path / "out" / "quantization_config.json") as f:
        quantized = json.load(f)["quantized_weights"]
    assert quantized and not any(".experts." in name for name in quantized)


def test_a_dense_weight_blocks_on_the_axis_the_qat_forward_quantizes(tmp_path):
    """Blocked on another axis the dequantized weight reproduces no QAT forward, so the axis takes no flag."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    gate = _make_checkpoint(str(src))
    tool = load_script_module("scripts/after_training/quantize_to_lowp.py", "quantize_to_lowp_flags")
    argv = ["quantize_to_lowp.py", "--input_dir", str(src), "--output_dir", str(out), "--format", "mxfp8"]
    with mock.patch.object(sys, "argv", [*argv, "--contraction_axis", "0"]), pytest.raises(SystemExit):
        tool.main()
    assert not out.exists()

    with mock.patch.object(sys, "argv", argv):
        tool.main()
    with open(out / "quantization_config.json") as f:
        manifest = json.load(f)
    assert manifest["contraction_axis"] == -1
    assert manifest["weight_axes"]["model.layers.0.mlp.gate_proj.weight"] == -1
    decoded = decode_block_scaled_export(str(out))["model.layers.0.mlp.gate_proj.weight"]
    assert torch.equal(decoded, fake_quant(gate.float(), "mxfp8", axis=-1).float())


@pytest.mark.parametrize(
    ("flags", "compute_dtype", "trust_remote_code"),
    [
        ([], None, True),
        (["--bf16"], torch.bfloat16, True),
        (["--fp16"], torch.float16, True),
        (["--no-bf16"], torch.float32, True),
        (["--bf16", "--no-trust_remote_code"], torch.bfloat16, False),
    ],
)
def test_the_script_passes_the_runs_precision_and_trust_through(tmp_path, flags, compute_dtype, trust_remote_code):
    tool = load_script_module("scripts/after_training/quantize_to_lowp.py", "quantize_to_lowp_precision")
    argv = ["quantize_to_lowp.py", "--input_dir", "in", "--output_dir", "out", "--format", "mxfp8", *flags]
    with mock.patch.object(sys, "argv", argv), mock.patch.object(tool, "quantize_checkpoint") as export:
        tool.main()
    assert export.call_args.kwargs["compute_dtype"] is compute_dtype
    assert export.call_args.kwargs["trust_remote_code"] is trust_remote_code


def test_the_script_refuses_both_half_precision_flags():
    tool = load_script_module("scripts/after_training/quantize_to_lowp.py", "quantize_to_lowp_exclusive")
    argv = ["quantize_to_lowp.py", "--input_dir", "in", "--output_dir", "out", "--format", "mxfp8", "--bf16", "--fp16"]
    with mock.patch.object(sys, "argv", argv), pytest.raises(SystemExit):
        tool.parse_args()


def test_quantize_refuses_to_write_into_its_own_input_dir():
    """The output's stale-file sweep deletes the shards this run did not write."""
    with tempfile.TemporaryDirectory() as src:
        save_file({"model.layers.0.mlp.down_proj.weight": torch.randn(64, 64)}, os.path.join(src, "model.safetensors"))
        with pytest.raises(ValueError, match="not in-place"):
            lowp_export.quantize_checkpoint(src, src, "mxfp8")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
