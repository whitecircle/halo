#!/usr/bin/env python
"""``quantize_to_lowp.py --export_format compressed-tensors``: the layout vLLM's compressed-tensors loader reads, in
place of Halo's ``block_scaled`` manifest, which it refuses.
- Each format writes the tensors its compressed-tensors compressor names: ``weight`` + ``weight_scale`` for mxfp8,
  ``weight_packed`` + ``weight_scale`` for mxfp4, plus ``weight_global_scale`` for nvfp4, and no ``weight_shape``.
- Decoding them by compressed-tensors' rules reproduces the QAT forward's weight bit for bit, and so does decoding an
  nvfp4 ``gate_proj`` + ``up_proj`` pair the way vLLM decodes its merged layer, under one global scale.
- ``config.json`` carries the ``quantization_config`` compressed-tensors itself serializes for the format, with
  targets that match exactly the quantized modules under the engine's matching rule.
- What an engine cannot load quantized is refused before any write. An nvfp4 pair whose shared scale rounds is
  written rounded, with the largest change logged, and refused only past the --verify tolerance.
- ``--dequantized`` writes a plain checkpoint holding each quantized weight as those rules decode it from the export.
- ``--calibration`` gives nvfp4 each module's static ``input_global_scale`` from a calibration pass under the NVFP4
  preset (W4A4), and refuses a pass over another scope or module set before any write.
The training image does not install compressed-tensors: the expected config is the library's own serialization,
recorded in the upstream image ``Dockerfile.vllm`` builds on (``tests.common.compressed_tensors_presets``), and the
decoders mirror its compressors."""

import json
import logging
import os
import re
import sys
from typing import get_args
from unittest import mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from halo.checkpoint.tools import lowp_export
from halo.checkpoint.tools.compressed_tensors_layout import (
    BLOCK_SCALED,
    CALIBRATED_INPUT_FORMATS,
    COMPRESSED_TENSORS,
    DEFAULT_EXPORT_FORMAT,
    ExportFormat,
    compressed_tensors_config,
)
from halo.checkpoint.tools.expert_unfuse import unfuse_checkpoint
from halo.checkpoint.tools.lowp_calibration import (
    CALIBRATION_STATISTICS_FILE,
    DENSE_SITE,
    EXPERTS_SITE,
    CalibrationSite,
    calibrated_input_scales,
    expert_site_position,
    write_calibration,
)
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.kernels.lowp.quantization import E2M1_MAX, E4M3_MAX, fake_quant, quantize_nvfp4
from halo.kernels.lowp.spec import QuantFormat
from halo.models.moe.family_specs import experts_container_attrs
from tests.common.block_scaled_decoding import e8m0_scales, unpack_e2m1
from tests.common.fake_engines import FakeVLLMServer
from tests.common.mtp_heads import write_checkpoint_with_tail
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

_BLOCKS = 3
_EXPERTS = 2
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_RECORD = json.loads((REPO_ROOT / "tests/common/compressed_tensors_presets.json").read_text(encoding="utf-8"))
# The weights one stored scale covers, as each format's preset declares it.
_GROUP_SIZE = {
    fmt: preset["config_groups"]["group_0"]["weights"]["group_size"] for fmt, preset in _RECORD["presets"].items()
}


def _weights(blocks: int = _BLOCKS) -> dict[str, torch.Tensor]:
    """A per-expert MoE with a dense MLP beside the experts, so both seams export, plus what must stay bf16. ``up_proj``
    is three times ``gate_proj``, so each pair's own nvfp4 global scales differ by a power of two or more."""
    torch.manual_seed(0)
    ckpt = {
        "model.embed_tokens.weight": torch.randn(100, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(100, 64, dtype=torch.bfloat16),
    }
    for block in range(blocks):
        prefix = f"model.layers.{block}"
        ckpt[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
        ckpt[f"{prefix}.input_layernorm.weight"] = torch.randn(64, dtype=torch.bfloat16)
        ckpt[f"{prefix}.mlp.gate.weight"] = torch.randn(_EXPERTS, 64, dtype=torch.bfloat16)
        for owner in ("mlp", *(f"mlp.experts.{expert}" for expert in range(_EXPERTS))):
            ckpt[f"{prefix}.{owner}.gate_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.1
            ckpt[f"{prefix}.{owner}.up_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.3
            ckpt[f"{prefix}.{owner}.down_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16) * 0.1
    return ckpt


def _write(directory, ckpt: dict[str, torch.Tensor]) -> str:
    os.makedirs(directory, exist_ok=True)
    save_file(ckpt, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump({"model_type": "qwen3_moe", "num_hidden_layers": _BLOCKS}, f)
    return str(directory)


def _export(tmp_path, fmt: str, ckpt: dict | None = None, **kwargs) -> tuple[dict, dict, dict, dict]:
    """``(source weights, exported tensors, config.json's quantization_config, sidecar manifest)``."""
    ckpt = _weights() if ckpt is None else ckpt
    src, out = _write(tmp_path / "src", ckpt), str(tmp_path / "out")
    quantize_checkpoint(src, out, fmt, export_format=COMPRESSED_TENSORS, **kwargs)
    with open(os.path.join(out, "config.json")) as f:
        config = json.load(f)["quantization_config"]
    with open(os.path.join(out, "quantization_config.json")) as f:
        manifest = json.load(f)
    return ckpt, load_file(os.path.join(out, "model.safetensors")), config, manifest


def _quantized_modules(first_block: int = 0) -> list[str]:
    owners = ("mlp", *(f"mlp.experts.{expert}" for expert in range(_EXPERTS)))
    blocks = range(first_block, _BLOCKS)
    return [f"model.layers.{b}.{owner}.{proj}" for b in blocks for owner in owners for proj in _PROJECTIONS]


def _compressed_tensors_dequant(saved: dict, module: str, fmt: str) -> torch.Tensor:
    """The weight compressed-tensors' ``decompress`` rebuilds: MXFP8's naive ``weight x scale``, the packed
    compressors' unpack, and NVFP4's ``scale / global_scale``."""
    if fmt == "mxfp8":
        values, scale = saved[f"{module}.weight"].float(), e8m0_scales(saved[f"{module}.weight_scale"])
    elif fmt == "mxfp4":
        values, scale = unpack_e2m1(saved[f"{module}.weight_packed"]), e8m0_scales(saved[f"{module}.weight_scale"])
    else:
        values = unpack_e2m1(saved[f"{module}.weight_packed"])
        scale = saved[f"{module}.weight_scale"].float() / saved[f"{module}.weight_global_scale"]
    return (values * scale.repeat_interleave(_GROUP_SIZE[fmt], dim=-1)).to(torch.bfloat16)


def _engine_matches(layer_name: str, targets: list[str]) -> bool:
    """vLLM's ``is_equal_or_regex_match`` for a layer name: ``re.match`` on a ``re:`` target, else equality."""
    return any(
        re.match(target[3:], layer_name) is not None if target.startswith("re:") else target == layer_name
        for target in targets
    )


@pytest.mark.parametrize("fmt", get_args(QuantFormat))
def test_each_format_writes_the_tensors_its_compressor_names(tmp_path, fmt):
    source, saved, _config, _manifest = _export(tmp_path, fmt)
    group = _GROUP_SIZE[fmt]
    for module in _quantized_modules():
        out_features, in_features = source[f"{module}.weight"].shape
        expected = {f"{module}.weight_scale"}
        if fmt == "mxfp8":
            expected.add(f"{module}.weight")
            assert saved[f"{module}.weight"].dtype == torch.float8_e4m3fn
            assert saved[f"{module}.weight"].shape == (out_features, in_features)
        else:
            expected.add(f"{module}.weight_packed")
            assert saved[f"{module}.weight_packed"].dtype == torch.uint8
            assert saved[f"{module}.weight_packed"].shape == (out_features, in_features // 2)
        if fmt == "nvfp4":
            expected.add(f"{module}.weight_global_scale")
            assert saved[f"{module}.weight_global_scale"].shape == (1,)
        assert {key for key in saved if key.startswith(f"{module}.")} == expected
        scale = saved[f"{module}.weight_scale"]
        assert scale.shape == (out_features, in_features // group)
        assert scale.dtype == (torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8)
    untouched = set(source) - {f"{module}.weight" for module in _quantized_modules()}
    assert untouched and all(torch.equal(saved[key], source[key]) for key in untouched)
    assert not any(key.endswith(".weight_shape") for key in saved)


@pytest.mark.parametrize("fmt", get_args(QuantFormat))
def test_decoding_by_compressed_tensors_rules_reproduces_the_qat_forward(tmp_path, fmt):
    source, saved, _config, _manifest = _export(tmp_path, fmt)
    for module in _quantized_modules():
        torch.testing.assert_close(
            _compressed_tensors_dequant(saved, module, fmt),
            fake_quant(source[f"{module}.weight"], fmt),
            rtol=0,
            atol=0,
            msg=f"{fmt}: {module} decodes to another weight than the QAT forward used",
        )


@pytest.mark.parametrize("fmt", get_args(QuantFormat))
def test_config_json_carries_what_compressed_tensors_serializes_for_the_format(tmp_path, fmt):
    _source, _saved, config, manifest = _export(tmp_path, fmt)
    targets = config["config_groups"]["group_0"]["targets"]
    assert targets and all(target.startswith("re:") for target in targets)
    preset = _RECORD["presets"][fmt]
    group = {**preset["config_groups"]["group_0"], "targets": targets}
    assert config == {**preset, "config_groups": {"group_0": group}}
    # Halo's own description stays in the sidecar, for its tools and a re-export.
    assert manifest["format"] == fmt and manifest["scope"]["apply_moe_experts"] is True
    assert sorted(manifest["quantized_weights"]) == sorted(f"{module}.weight" for module in _quantized_modules())
    assert "compressed-tensors" in manifest["layout"]


def test_nvfp4_gate_and_up_decode_under_the_merged_layers_one_global_scale(tmp_path):
    """vLLM loads ``gate_proj`` and ``up_proj`` into one layer and decodes it under one nvfp4 global scale: a dense
    ``gate_up_proj`` the largest stored divisor, a MoE expert's ``w13`` the gate's. Each pair is written with one."""
    source, saved, _config, _manifest = _export(tmp_path, "nvfp4")
    owners = {module.rsplit(".", 1)[0] for module in _quantized_modules()}
    for owner in sorted(owners):
        gate, up = f"{owner}.gate_proj", f"{owner}.up_proj"
        own = {quantize_nvfp4(source[f"{m}.weight"].float()).global_scale.item() for m in (gate, up)}
        assert len(own) == 2, f"{owner}: the fixture should give gate and up different global scales"
        divisors = [saved[f"{m}.weight_global_scale"] for m in (gate, up)]
        assert torch.equal(*divisors), f"{owner}: gate and up written with different global scales {divisors}"
        engine_divisor = divisors[0] if ".experts." in owner else torch.maximum(*divisors)
        for module in (gate, up):
            merged = {**saved, f"{module}.weight_global_scale": engine_divisor}
            torch.testing.assert_close(
                _compressed_tensors_dequant(merged, module, "nvfp4"),
                fake_quant(source[f"{module}.weight"], "nvfp4"),
                rtol=0,
                atol=0,
                msg=f"{module} decodes under its merged layer's global scale to another weight than QAT used",
            )


def test_an_fp32_master_pair_exports_what_its_bf16_copies_export(tmp_path):
    """The forward quantizes the bf16 copies, so a merged pair's shared nvfp4 global scale comes from their amaxes. The
    gate's fp32 amax sits just past a power of two of the global scale and its bf16 copy on it, so a scale read off the
    master would be twice the copy's."""
    gate, up = "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight"
    boundary = E4M3_MAX * E2M1_MAX * 2.0**-12
    masters = {name: tensor.float() for name, tensor in _weights(blocks=1).items()}
    masters[up] = masters[up] * 0.1
    masters[gate][0, 0] = boundary * (1 + 2.0**-12)
    copies = {name: tensor.to(torch.bfloat16) for name, tensor in masters.items()}
    assert copies[gate].float().abs().amax().item() == boundary, "premise: the gate's bf16 copy rounds onto the bound"
    assert masters[gate].abs().amax().item() > boundary, "premise: the gate's master sits past it"

    quantize_checkpoint(
        _write(tmp_path / "fp32", masters),
        str(tmp_path / "out32"),
        "nvfp4",
        export_format=COMPRESSED_TENSORS,
        compute_dtype=torch.bfloat16,
    )
    quantize_checkpoint(
        _write(tmp_path / "bf16", copies), str(tmp_path / "out16"), "nvfp4", export_format=COMPRESSED_TENSORS
    )
    from32, from16 = (load_file(str(tmp_path / out / "model.safetensors")) for out in ("out32", "out16"))
    quantized = [key for key in from16 if key.endswith(("weight_packed", "weight_scale", "weight_global_scale"))]
    assert quantized
    assert [key for key in quantized if not torch.equal(from32[key], from16[key])] == []


def _pair_whose_shared_scale_rounds() -> dict[str, torch.Tensor]:
    """``up_proj`` 2^-16 of ``gate_proj``: under the gate's global scale its block scales fall below e4m3's normals."""
    ckpt = _weights(blocks=1)
    gate = ckpt["model.layers.0.mlp.gate_proj.weight"]
    ckpt["model.layers.0.mlp.up_proj.weight"] = (gate.float() * 2**-16).to(torch.bfloat16)
    return ckpt


def test_a_pair_whose_shared_scale_rounds_is_written_rounded_and_the_largest_change_logged(tmp_path, caplog):
    """The stepped-down block scales round to e4m3 subnormals. The export writes them rounded and logs the largest
    change, which stays within half a subnormal scale step times the e2m1 max of the shared global scale, and the gate,
    whose scale is the shared one, decodes exactly to the QAT forward's weight."""
    with caplog.at_level(logging.INFO, logger=lowp_export.__name__):
        source, saved, _config, _manifest = _export(tmp_path, "nvfp4", ckpt=_pair_whose_shared_scale_rounds())
    assert re.search(
        r"of them round some e4m3 block scales, the largest served-weight change .*mlp\.up_proj", caplog.text
    )
    gate, up = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"
    torch.testing.assert_close(
        _compressed_tensors_dequant(saved, gate, "nvfp4"),
        fake_quant(source[f"{gate}.weight"], "nvfp4"),
        rtol=0,
        atol=0,
    )
    shared_global = 1.0 / saved[f"{up}.weight_global_scale"].item()
    change = (
        _compressed_tensors_dequant(saved, up, "nvfp4").float() - fake_quant(source[f"{up}.weight"], "nvfp4").float()
    )
    assert 0 < change.abs().max().item() <= E2M1_MAX * 2.0**-10 * shared_global


def test_a_shared_scale_change_past_the_verify_tolerance_is_refused_before_any_write(tmp_path, monkeypatch):
    """The tolerance is the --verify one; a zero tolerance makes any rounding refuse, before the output exists."""
    monkeypatch.setitem(lowp_export._VERIFY_RELERR_TOL, "nvfp4", 0.0)
    src, out = _write(tmp_path / "src", _pair_whose_shared_scale_rounds()), tmp_path / "out"
    with pytest.raises(ValueError, match=r"mlp\.up_proj\.weight.*past the nvfp4 --verify tolerance 0\.0"):
        quantize_checkpoint(src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS)
    assert not out.exists()
    quantize_checkpoint(src, str(out), "nvfp4", export_format=BLOCK_SCALED)  # Halo's own layout keeps each scale


def test_the_header_only_refusals_come_before_the_shared_scale_pass_reads_data(tmp_path):
    """A fused bank is refused from headers, so the pass that reads the merged partitions' data never runs."""
    ckpt = _weights(blocks=1)
    ckpt["model.layers.0.mlp.experts.gate_up_proj"] = torch.randn(_EXPERTS, 64, 256, dtype=torch.bfloat16)
    src, out = _write(tmp_path / "src", ckpt), tmp_path / "out"
    with (
        mock.patch.object(lowp_export, "_merged_global_scales", side_effect=AssertionError("read before refusing")),
        pytest.raises(ValueError, match="fused 3-D expert bank"),
    ):
        quantize_checkpoint(src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS)


@pytest.mark.parametrize("fmt", get_args(QuantFormat))
def test_the_config_equals_compressed_tensors_own_serialization_of_its_preset(fmt):
    """The format's preset as compressed-tensors in the vLLM image serializes it, compression format included, equals
    what the export writes for the same targets."""
    assert compressed_tensors_config(fmt, _RECORD["targets"]) == _RECORD["presets"][fmt]


def test_the_record_is_taken_in_the_vllm_release_the_image_builds():
    """Each vLLM release brings its own compressed-tensors, so a vLLM bump re-takes the record in the new release's
    upstream image."""
    assert _RECORD["vllm"] == FakeVLLMServer.VERSION, (
        f"the compressed-tensors presets were recorded in vLLM {_RECORD['vllm']}, but Dockerfile.vllm builds vLLM "
        f"{FakeVLLMServer.VERSION}, whose compressed-tensors may serialize them otherwise: take the record again in "
        "the upstream image it builds on, from the repo root: "
        'docker run --rm --user "$(id -u):$(id -g)" --entrypoint python3 -v "$PWD":/workspace -w /workspace '
        f"vllm/vllm-openai:v{FakeVLLMServer.VERSION} -m tests.common.compressed_tensors_presets --regen"
    )
    assert set(_RECORD["presets"]) == set(get_args(QuantFormat))
    assert set(_RECORD["calibrated_presets"]) == {"nvfp4"}


def test_targets_match_exactly_the_quantized_modules(tmp_path):
    """Under the engine's rule, against the checkpoint's names and the names an engine gives the same layers."""
    source, _saved, config, _manifest = _export(tmp_path, "mxfp4", keep_first_blocks=1)
    (group,) = config["config_groups"].values()
    targets = group["targets"]
    quantized = set(_quantized_modules(first_block=1))
    weight_modules = {key[: -len(".weight")] for key, tensor in source.items() if tensor.dim() >= 2}
    assert {module for module in weight_modules if _engine_matches(module, targets)} == quantized
    # vLLM roots a composite's text backbone elsewhere, and asks for a MoE layer by its first expert's projections.
    assert _engine_matches("language_model.model.layers.2.mlp.experts.0.gate_proj", targets)
    assert _engine_matches("language_model.model.layers.1.mlp.down_proj", targets)
    assert not _engine_matches("language_model.model.layers.0.mlp.experts.0.gate_proj", targets)  # kept block
    assert not _engine_matches("model.layers.1.self_attn.q_proj", targets)
    assert not _engine_matches("model.xlayers.1.mlp.gate_proj", targets)
    assert not _engine_matches("model.layers.1.mlp.gate_proj_extra", targets)
    assert not _engine_matches("model.layers.11.mlp.gate_proj", targets)


def test_a_fused_expert_bank_is_refused_before_any_write(tmp_path):
    ckpt = _weights(blocks=1)
    ckpt["model.layers.0.mlp.experts.gate_up_proj"] = torch.randn(_EXPERTS, 64, 256, dtype=torch.bfloat16)
    src, out = _write(tmp_path / "src", ckpt), tmp_path / "out"
    with pytest.raises(ValueError, match=r"fused 3-D expert bank.*unfuse_moe_experts\.py"):
        quantize_checkpoint(src, str(out), "mxfp4", export_format=COMPRESSED_TENSORS)
    assert not out.exists()
    quantize_checkpoint(src, str(out), "mxfp4", export_format=BLOCK_SCALED)  # Halo's own layout still takes it


def test_a_scoped_weight_that_cannot_be_blocked_is_refused_before_any_write(tmp_path):
    """Left in high precision beside quantized siblings, it would give one fused layer two schemes."""
    ckpt = _weights(blocks=1)
    ckpt["model.layers.0.mlp.up_proj.weight"] = torch.randn(128, 72, dtype=torch.bfloat16)
    src, out = _write(tmp_path / "src", ckpt), tmp_path / "out"
    with pytest.raises(ValueError, match=r"up_proj\.weight.*not divisible by the mxfp8 block size 32"):
        quantize_checkpoint(src, str(out), "mxfp8", export_format=COMPRESSED_TENSORS)
    assert not out.exists()


@pytest.mark.parametrize(
    ("scope", "left_out"),
    [
        # Gate only: the dense up and every expert's up and down stay in high precision.
        (
            {"include": r"gate_proj\.weight$"},
            [
                "model.layers.0.mlp.experts.0.down_proj",
                "model.layers.0.mlp.experts.0.up_proj",
                "model.layers.0.mlp.experts.1.down_proj",
                "model.layers.0.mlp.experts.1.up_proj",
                "model.layers.0.mlp.up_proj",
            ],
        ),
        # One expert's down_proj excluded: its gate and up are quantized under the scheme vLLM gives all three.
        (
            {"exclude": lowp_export.DEFAULT_EXCLUDE + r"|experts\.1\.down_proj"},
            ["model.layers.0.mlp.experts.1.down_proj"],
        ),
    ],
)
def test_a_partly_selected_fused_layer_is_refused_before_any_write(tmp_path, scope, left_out):
    """vLLM takes one scheme per fused layer: a dense MLP's gate with its up, and an expert's three projections."""
    src, out = _write(tmp_path / "src", _weights(blocks=1)), tmp_path / "out"
    match = rf"leaves {len(left_out)} of its modules in high precision \(first few: {re.escape(str(left_out[:4]))}\)"
    with pytest.raises(ValueError, match=match):
        quantize_checkpoint(src, str(out), "mxfp8", export_format=COMPRESSED_TENSORS, **scope)
    assert not out.exists()
    quantize_checkpoint(src, str(out), "mxfp8", export_format=BLOCK_SCALED, **scope)  # Halo's own layout takes it


def test_a_dense_down_proj_left_out_on_its_own_still_exports(tmp_path):
    """A dense ``down_proj`` is a layer of its own, so leaving it in high precision splits nothing."""
    src, out = _write(tmp_path / "src", _weights(blocks=1)), tmp_path / "out"
    exclude = lowp_export.DEFAULT_EXCLUDE + r"|mlp\.down_proj"
    quantize_checkpoint(src, str(out), "mxfp8", export_format=COMPRESSED_TENSORS, exclude=exclude)
    saved = load_file(str(out / "model.safetensors"))
    assert saved["model.layers.0.mlp.down_proj.weight"].dtype == torch.bfloat16
    assert "model.layers.0.mlp.gate_proj.weight_scale" in saved


def test_targets_that_reach_an_unquantized_module_are_refused_before_any_write(tmp_path):
    """A vision tower spelling its MLP like the text backbone's stays bf16, and the targets must not name it."""
    ckpt = _weights(blocks=1)
    ckpt["model.vision_tower.encoder.layers.0.mlp.gate_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16)
    src, out = _write(tmp_path / "src", ckpt), tmp_path / "out"
    with pytest.raises(ValueError, match=r"also match 1 module.*vision_tower\.encoder\.layers\.0\.mlp\.gate_proj"):
        quantize_checkpoint(src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS)
    assert not out.exists()


def test_an_unknown_export_format_is_refused(tmp_path):
    assert {BLOCK_SCALED, COMPRESSED_TENSORS} == set(get_args(ExportFormat))
    src = _write(tmp_path / "src", _weights(blocks=1))
    with pytest.raises(ValueError, match="unknown export_format 'gguf'"):
        quantize_checkpoint(src, str(tmp_path / "out"), "mxfp8", export_format="gguf")


def test_the_default_layout_stays_halos_own(tmp_path):
    src, out = _write(tmp_path / "src", _weights(blocks=1)), tmp_path / "out"
    quantize_checkpoint(src, str(out), "mxfp8")
    saved = load_file(str(out / "model.safetensors"))
    module = "model.layers.0.mlp.gate_proj"
    assert {f"{module}.weight_packed", f"{module}.weight_scale", f"{module}.weight_shape"} <= set(saved)
    with open(out / "config.json") as f:
        assert json.load(f)["quantization_config"]["quant_method"] == BLOCK_SCALED


def test_the_script_passes_export_format_through(tmp_path):
    script = load_script_module("scripts/after_training/quantize_to_lowp.py")
    src, out = _write(tmp_path / "src", _weights(blocks=1)), tmp_path / "out"
    argv = ["quantize_to_lowp.py", "--input_dir", src, "--output_dir", str(out), "--format", "mxfp4"]
    with mock.patch.object(sys, "argv", [*argv, "--export_format", "compressed-tensors"]):
        script.main()
    with open(out / "config.json") as f:
        assert json.load(f)["quantization_config"]["quant_method"] == "compressed-tensors"
    with mock.patch.object(sys, "argv", argv):
        assert script.parse_args().export_format == DEFAULT_EXPORT_FORMAT


def _dequantized(tmp_path, fmt: str, **kwargs) -> dict[str, torch.Tensor]:
    """The ``dequantized`` twin of the export ``_export`` wrote from ``tmp_path / "src"``."""
    twin = str(tmp_path / "twin")
    quantize_checkpoint(str(tmp_path / "src"), twin, fmt, dequantized=True, **kwargs)
    with open(tmp_path / "src" / "config.json") as f:
        source_config = json.load(f)
    with open(os.path.join(twin, "config.json")) as f:
        assert json.load(f) == source_config, "the twin is a plain checkpoint: no quantization stamp"
    assert not os.path.exists(os.path.join(twin, "quantization_config.json"))
    return load_file(os.path.join(twin, "model.safetensors"))


@pytest.mark.parametrize("fmt", get_args(QuantFormat))
def test_the_dequantized_checkpoint_holds_the_weights_the_export_serves(tmp_path, fmt):
    """Each weight the export block-scales is stored as compressed-tensors decodes it from that export, under its own
    name and dtype, and every other tensor as the source holds it: a bf16 forward over the twin is the export served
    with bf16 activations."""
    source, saved, _config, _manifest = _export(tmp_path, fmt)
    served = _dequantized(tmp_path, fmt, export_format=COMPRESSED_TENSORS)
    assert set(served) == set(source)
    quantized = {f"{module}.weight" for module in _quantized_modules()}
    for name, tensor in source.items():
        assert served[name].dtype == tensor.dtype and served[name].shape == tensor.shape, name
        if name not in quantized:
            assert torch.equal(served[name], tensor), f"{name} is not quantized and must be copied"
            continue
        decoded = _compressed_tensors_dequant(saved, name.removesuffix(".weight"), fmt)
        assert torch.equal(served[name], decoded), f"{name} is not the weight the export decodes to"
        assert not torch.equal(served[name], tensor), f"{name} was written unquantized"


def test_the_dequantized_checkpoint_follows_a_shared_scale_that_rounds(tmp_path):
    """Where the merged layer's shared nvfp4 scale rounds a partition's block scales, the engine serves the rounded
    weight, not the QAT forward's, and so does the twin."""
    source, saved, _config, _manifest = _export(tmp_path, "nvfp4", ckpt=_pair_whose_shared_scale_rounds())
    served = _dequantized(tmp_path, "nvfp4", export_format=COMPRESSED_TENSORS)
    up = "model.layers.0.mlp.up_proj"
    assert torch.equal(served[f"{up}.weight"], _compressed_tensors_dequant(saved, up, "nvfp4"))
    assert not torch.equal(served[f"{up}.weight"], fake_quant(source[f"{up}.weight"], "nvfp4"))


@pytest.mark.parametrize("fmt", get_args(QuantFormat))
def test_the_dequantized_block_scaled_checkpoint_holds_the_qat_forwards_weights(tmp_path, fmt):
    """Halo's own layout quantizes every weight under its own scales, as the simulated forward does."""
    source = _weights()
    _write(tmp_path / "src", source)
    served = _dequantized(tmp_path, fmt)
    for module in _quantized_modules():
        name = f"{module}.weight"
        assert torch.equal(served[name], fake_quant(source[name], fmt)), name


def test_a_dequantized_export_over_an_earlier_export_drops_its_manifest(tmp_path):
    """The earlier export's manifest would describe block-scaled tensors the twin no longer stores."""
    _write(tmp_path / "src", _weights())
    quantize_checkpoint(str(tmp_path / "src"), str(tmp_path / "twin"), "nvfp4")
    assert os.path.exists(tmp_path / "twin" / "quantization_config.json")
    _dequantized(tmp_path, "nvfp4")


def test_a_dtype_that_cannot_hold_the_dequantized_weight_is_refused():
    """Half precision runs out of exponent under 2^-14, where a block-scaled value keeps its bits."""
    name = "model.layers.0.mlp.gate_proj.weight"
    tiny = (_weights(blocks=1)[name].float() * 1e-6).to(torch.float16)
    with pytest.raises(ValueError, match="cannot hold its dequantized values exactly"):
        lowp_export._dequantized_weight(name, tiny, quantize_nvfp4(tiny.float(), axis=-1))


def test_an_fp16_source_is_refused_before_the_twin_is_written(tmp_path):
    """Every export refuses a weight stored narrower than the compute dtype the QAT forward quantized from."""
    _write(tmp_path / "src", {name: tensor.to(torch.float16) for name, tensor in _weights(blocks=1).items()})
    with pytest.raises(ValueError, match="does not hold the torch.bfloat16 copy"):
        quantize_checkpoint(str(tmp_path / "src"), str(tmp_path / "twin"), "nvfp4", dequantized=True)
    assert not os.path.exists(tmp_path / "twin")


def test_the_script_passes_dequantized_through(tmp_path):
    script = load_script_module("scripts/after_training/quantize_to_lowp.py")
    source = _weights(blocks=1)
    src, out = _write(tmp_path / "src", source), tmp_path / "out"
    argv = ["quantize_to_lowp.py", "--input_dir", src, "--output_dir", str(out), "--format", "nvfp4"]
    with mock.patch.object(sys, "argv", [*argv, "--dequantized"]):
        script.main()
    gate = "model.layers.0.mlp.gate_proj.weight"
    assert torch.equal(load_file(out / "model.safetensors")[gate], fake_quant(source[gate], "nvfp4"))
    with mock.patch.object(sys, "argv", argv):
        assert script.parse_args().dequantized is False


# --- ``--calibration``: nvfp4's static input scales from a calibrate_lowp.py directory (W4A4) ---

_DENSE_BLOCK = 0


def _calibrated_weights() -> dict[str, torch.Tensor]:
    """Qwen3-MoE with ``mlp_only_layers``: a dense MLP in block 0 and per-expert MLPs in the others, as an EP run
    holds them, each kind under its own observer."""
    ckpt = _weights()
    for block in range(_BLOCKS):
        prefix = f"model.layers.{block}.mlp"
        if block == _DENSE_BLOCK:
            for key in [key for key in ckpt if key.startswith(f"{prefix}.experts.") or key == f"{prefix}.gate.weight"]:
                del ckpt[key]
        else:
            for proj in _PROJECTIONS:
                del ckpt[f"{prefix}.{proj}.weight"]
    return ckpt


def _calibrated_modules() -> list[str]:
    dense = [f"model.layers.{_DENSE_BLOCK}.mlp.{proj}" for proj in _PROJECTIONS]
    experts = [
        f"model.layers.{block}.mlp.experts.{expert}.{proj}"
        for block in range(_BLOCKS)
        if block != _DENSE_BLOCK
        for expert in range(_EXPERTS)
        for proj in _PROJECTIONS
    ]
    return dense + experts


def _calibration_sites(*, fused_glu: bool = True, experts: int = _EXPERTS) -> list[CalibrationSite]:
    """The sites a pass over ``_calibrated_weights`` writes: the dense projections by name, each EP layer's grouped
    projections with one abs-max per expert. Every abs-max is distinct, two octaves apart, so a scale read from the
    wrong site or expert is another power of two."""
    sites, octave = [], 0
    for proj in _PROJECTIONS:
        octave += 2
        sites.append(
            CalibrationSite(
                f"model.layers.{_DENSE_BLOCK}.mlp.{proj}", DENSE_SITE, torch.tensor([2.0**octave]), torch.tensor([7])
            )
        )
    attrs = ("gate_up_proj", "down_proj") if fused_glu else _PROJECTIONS
    for block in range(_BLOCKS):
        if block == _DENSE_BLOCK:
            continue
        for attr in attrs:
            amax = []
            for _expert in range(experts):
                octave += 2
                amax.append(2.0**octave)
            tokens = torch.full((experts,), 5)
            sites.append(CalibrationSite(f"model.layers.{block}.mlp.{attr}", EXPERTS_SITE, torch.tensor(amax), tokens))
    return sites


def _calibration(tmp_path, sites: list[CalibrationSite] | None = None, **manifest) -> str:
    """A calibration directory as calibrate_lowp.py writes it after an fp4 pass under the default scope."""
    directory = str(tmp_path / "calibration")
    record = {
        "lowp_precision": "fp4",
        "format": "nvfp4",
        "scope": {"apply_dense_mlp": True, "apply_moe_experts": True, "keep_first_blocks": 0, "keep_last_blocks": 0},
        "model": "src",
        "rows": {"split": "train", "count": 8, "seed": 0, "tokens": 70, "max_length": 64, "fingerprint": "ab" * 32},
        "layout": {"mode": "standard", "world_size": 1, "per_device_eval_batch_size": 1},
        "eval_loss": 1.25,
        **manifest,
    }
    write_calibration(directory, record, _calibration_sites() if sites is None else sites)
    return directory


def _expected_input_scale(statistics: dict, module: str, *, fused_glu: bool = True) -> torch.Tensor:
    """The value the pass derived for ``module``'s input: its own dense site, or its EP layer's site at its expert."""
    if ".experts." not in module:
        return statistics[f"{module}.input_global_scale"].reshape(1)
    layer, rest = module.split(".experts.")
    expert, proj = rest.split(".")
    attr = "gate_up_proj" if fused_glu and proj in ("gate_proj", "up_proj") else proj
    return statistics[f"{layer}.{attr}.input_global_scale"][int(expert)].reshape(1)


@pytest.mark.parametrize("fused_glu", [True, False], ids=["fused_glu", "separate_glu"])
def test_a_calibrated_export_writes_each_quantized_modules_input_scale(tmp_path, fused_glu):
    """Every quantized module gets ``<module>.input_global_scale``, shape ``[1]``, the pass's value for its input: a
    dense projection its own site's, an expert's projection its EP layer's at its expert index, gate and up one value
    when the layer observed them as one. Nothing else changes."""
    calibration = _calibration(tmp_path, _calibration_sites(fused_glu=fused_glu))
    statistics = load_file(os.path.join(calibration, CALIBRATION_STATISTICS_FILE))
    source, saved, _config, _manifest = _export(
        tmp_path, "nvfp4", ckpt=_calibrated_weights(), calibration_dir=calibration
    )
    _source, weight_only, _config, _manifest = _export(tmp_path / "a16", "nvfp4", ckpt=_calibrated_weights())
    modules = _calibrated_modules()
    for module in modules:
        written = saved[f"{module}.input_global_scale"]
        assert written.dtype == torch.float32 and written.shape == (1,), module
        assert torch.equal(written, _expected_input_scale(statistics, module, fused_glu=fused_glu)), module
    assert len({saved[f"{module}.input_global_scale"].item() for module in modules}) == len(
        {_expected_input_scale(statistics, module, fused_glu=fused_glu).item() for module in modules}
    )
    added = set(saved) - set(weight_only)
    assert added == {f"{module}.input_global_scale" for module in modules}
    assert all(torch.equal(saved[key], weight_only[key]) for key in weight_only), "the weights must not change"


@pytest.mark.parametrize(
    ("layer", "reads"),
    [
        # Nemotron-H: gateless, its EP layer keeps the per-expert names.
        ("backbone.layers.1.mixer", {"up_proj": "up_proj", "down_proj": "down_proj"}),
        # DeepSeek-V4 and LFM-2 write (gate, up, down) per expert as (w1, w3, w2), and their EP layers hold the GLU
        # names, apart or fused.
        ("model.layers.1.mlp", {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}),
        ("model.layers.1.mlp", {"w1": "gate_up_proj", "w3": "gate_up_proj", "w2": "down_proj"}),
    ],
    ids=["gateless", "w_glu", "w_glu_fused"],
)
def test_each_per_expert_spelling_reads_the_site_its_ep_layer_observed(tmp_path, layer, reads):
    """The pass names an EP layer's sites by the layer's own weights (``expert_projection_attrs``), and an export reads
    them by the checkpoint's per-expert names: each spelling a family writes reaches its own site at its expert."""
    experts = 3
    sites = [
        CalibrationSite(
            f"{layer}.{attr}",
            EXPERTS_SITE,
            torch.tensor([2.0 ** (2 * (n * experts + e) + 2) for e in range(experts)]),
            torch.full((experts,), 5),
        )
        for n, attr in enumerate(dict.fromkeys(reads.values()))
    ]
    calibration = _calibration(tmp_path, sites)
    statistics = load_file(os.path.join(calibration, CALIBRATION_STATISTICS_FILE))
    modules = [f"{layer}.experts.{e}.{proj}" for e in range(experts) for proj in reads]
    scope = {"apply_dense_mlp": True, "apply_moe_experts": True, "keep_first_blocks": 0, "keep_last_blocks": 0}
    scales, _provenance = calibrated_input_scales(calibration, modules, fmt="nvfp4", scope=scope)
    assert set(scales) == set(modules)
    for module in modules:
        expert, proj = module.rsplit(".experts.", 1)[1].split(".")
        expected = statistics[f"{layer}.{reads[proj]}.input_global_scale"][int(expert)].reshape(1)
        assert torch.equal(scales[module], expected), module


def test_a_calibrated_export_declares_the_nvfp4_w4a4_preset_and_records_its_pass(tmp_path):
    """``config.json`` carries what compressed-tensors serializes for its NVFP4 preset, activations quantized under a
    static global scale, and the sidecar names the pass the scales came from."""
    calibration = _calibration(tmp_path)
    _source, _saved, config, manifest = _export(
        tmp_path, "nvfp4", ckpt=_calibrated_weights(), calibration_dir=calibration
    )
    preset = _RECORD["calibrated_presets"]["nvfp4"]
    targets = config["config_groups"]["group_0"]["targets"]
    assert config == {
        **preset,
        "config_groups": {"group_0": {**preset["config_groups"]["group_0"], "targets": targets}},
    }
    assert manifest["input_scales"] == {
        "dir": calibration,
        "model": "src",
        "rows": 8,
        "seed": 0,
        "tokens": 70,
        "fingerprint": "ab" * 32,
        "eval_loss": 1.25,
    }
    _source, _saved, _config, weight_only = _export(tmp_path / "a16", "nvfp4", ckpt=_calibrated_weights())
    assert weight_only["input_scales"] is None


def test_the_w4a4_config_equals_compressed_tensors_own_serialization_of_nvfp4():
    assert (
        compressed_tensors_config("nvfp4", _RECORD["targets"], static_input_scales=True)
        == _RECORD["calibrated_presets"]["nvfp4"]
    )
    assert set(_RECORD["calibrated_presets"]) == set(CALIBRATED_INPUT_FORMATS) == {"nvfp4"}


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
def test_a_format_scaled_at_run_time_declares_no_static_input_scale(fmt):
    with pytest.raises(ValueError, match=f"{fmt} takes no static input scale"):
        compressed_tensors_config(fmt, _RECORD["targets"], static_input_scales=True)


@pytest.mark.parametrize("excluded", [False, True], ids=["all", "layer-0-experts-excluded"])
def test_each_module_reads_the_site_of_the_name_it_loads_into(tmp_path, excluded):
    """DeepSeek-V4 stores ``ffn.shared_experts.w1`` and ``ffn.experts.<i>.w1`` and loads them as
    ``mlp.shared_experts.gate_proj`` and into the EP layer at ``mlp``, the names the pass gives its sites. Each stored
    module takes the scale of the site it loads into, written under its stored name. With layer 0's routed experts kept
    in bf16 by ``--exclude``, their sites count as read through the names they load into, which differ from the stored
    ones here, and they get no scale."""
    src = tmp_path / "dsv4"
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES["deepseek_v4"], str(src), overrides={"num_hidden_layers": 2})
    experts = json.loads((src / "config.json").read_text())["n_routed_experts"]
    sites, octave, want = [], 0, {}
    shared = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
    for block in range(2):
        for stored, live in shared.items():
            octave += 1
            sites.append(
                CalibrationSite(
                    f"model.layers.{block}.mlp.shared_experts.{live}",
                    DENSE_SITE,
                    torch.tensor([2.0**octave]),
                    torch.tensor([5]),
                )
            )
            want[f"model.layers.{block}.ffn.shared_experts.{stored}"] = sites[-1]
        for attr, stored_projections in (("gate_up_proj", ("w1", "w3")), ("down_proj", ("w2",))):
            amax = torch.tensor([2.0 ** (octave + 1 + expert) for expert in range(experts)])
            octave += experts
            sites.append(
                CalibrationSite(f"model.layers.{block}.mlp.{attr}", EXPERTS_SITE, amax, torch.full((experts,), 5))
            )
            for expert in range(experts):
                for stored in stored_projections:
                    want[f"model.layers.{block}.ffn.experts.{expert}.{stored}"] = (sites[-1], expert)
    calibration = _calibration(tmp_path, sites)
    statistics = load_file(os.path.join(calibration, CALIBRATION_STATISTICS_FILE))
    out = tmp_path / "out"
    exclude = lowp_export.DEFAULT_EXCLUDE
    if excluded:
        exclude += r"|layers\.0\.ffn\.experts\."
        want = {module: site for module, site in want.items() if not module.startswith("model.layers.0.ffn.experts.")}
    quantize_checkpoint(
        str(src), str(out), "nvfp4", export_format=COMPRESSED_TENSORS, calibration_dir=calibration, exclude=exclude
    )
    saved = {key: value for shard in out.glob("*.safetensors") for key, value in load_file(shard).items()}
    written = {key.removesuffix(".input_global_scale") for key in saved if key.endswith(".input_global_scale")}
    assert written == set(want)
    for module, site in want.items():
        site, index = site if isinstance(site, tuple) else (site, 0)
        expected = statistics[f"{site.name}.input_global_scale"][index].reshape(1)
        assert torch.equal(saved[f"{module}.input_global_scale"], expected), module


def _refused(tmp_path, match: str, *, fmt: str = "nvfp4", sites=None, manifest=None, **kwargs) -> None:
    """``--calibration`` refused with ``match`` before the output directory exists."""
    calibration = _calibration(tmp_path, sites, **(manifest or {}))
    src, out = _write(tmp_path / "src", _calibrated_weights()), tmp_path / "out"
    kwargs = {"export_format": COMPRESSED_TENSORS, **kwargs}
    with pytest.raises(ValueError, match=match):
        quantize_checkpoint(src, str(out), fmt, calibration_dir=calibration, **kwargs)
    assert not out.exists()


@pytest.mark.parametrize(
    ("fmt", "kwargs", "match"),
    [
        ("mxfp4", {}, "mxfp4 scales each activation block at run time"),
        ("mxfp8", {}, "mxfp8 scales each activation block at run time"),
        ("nvfp4", {"export_format": BLOCK_SCALED}, "No engine reads them from Halo's own block_scaled layout"),
        ("nvfp4", {"dequantized": True}, "--dequantized writes the served weights"),
    ],
)
def test_calibration_where_no_engine_reads_an_input_scale_is_refused(tmp_path, fmt, kwargs, match):
    _refused(tmp_path, match, fmt=fmt, **kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [("apply_dense_mlp", False), ("apply_moe_experts", False), ("keep_first_blocks", 1), ("keep_last_blocks", 1)],
)
def test_a_pass_over_another_scope_is_refused(tmp_path, field, value):
    scope = {"apply_dense_mlp": True, "apply_moe_experts": True, "keep_first_blocks": 0, "keep_last_blocks": 0}
    _refused(
        tmp_path,
        rf"measured under the lowp_\* scope .*'{field}': {value}",
        manifest={"scope": {**scope, field: value}},
    )


@pytest.mark.parametrize("container", experts_container_attrs())
def test_every_expert_container_spelling_reads_its_layers_site(container):
    """GLM4-MoE-Lite and GLM-5 Next spell the container ``routed_experts``. The layer comes from the bank the module
    loads into where its stored path differs."""
    sites = {"m.layers.1.mlp.gate_up_proj": {}, "m.layers.1.mlp.down_proj": {}}
    loaded = f"m.layers.1.mlp.{container}.gate_up_proj"
    up = expert_site_position(f"m.layers.1.mlp.{container}.3.up_proj", sites, loaded)
    assert up == ("m.layers.1.mlp.gate_up_proj", 3, 1)
    loaded = f"m.layers.1.mlp.{container}.down_proj"
    down = expert_site_position(f"m.layers.1.ffn.{container}.2.down_proj", sites, loaded)
    assert down == ("m.layers.1.mlp.down_proj", 2, 2)


def test_a_module_the_flags_keep_in_high_precision_exports_without_a_scale(tmp_path):
    """The scope covers ``model.layers.0.mlp.down_proj`` and the pass observed it; ``--exclude`` keeps it in bf16. Its
    site counts as read, so the export writes, and the module carries neither a scale nor quantized data."""
    calibration = _calibration(tmp_path)
    src, out = _write(tmp_path / "src", _calibrated_weights()), tmp_path / "out"
    exclude = lowp_export.DEFAULT_EXCLUDE + r"|layers\.0\.mlp\.down_proj"
    quantize_checkpoint(
        src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS, calibration_dir=calibration, exclude=exclude
    )
    saved = load_file(str(out / "model.safetensors"))
    assert saved["model.layers.0.mlp.down_proj.weight"].dtype == torch.bfloat16
    assert "model.layers.0.mlp.down_proj.input_global_scale" not in saved
    assert all(
        f"{module}.input_global_scale" in saved
        for module in _calibrated_modules()
        if "layers.0.mlp.down" not in module
    )


def test_a_pass_of_another_format_is_refused(tmp_path):
    _refused(tmp_path, "holds input statistics of a 'mxfp4' pass", manifest={"format": "mxfp4"})


def test_a_scoring_only_pass_is_refused(tmp_path):
    calibration = str(tmp_path / "calibration")
    write_calibration(calibration, {"lowp_precision": "bf16", "format": None}, None)
    src, out = _write(tmp_path / "src", _calibrated_weights()), tmp_path / "out"
    with pytest.raises(ValueError, match="records a scoring-only pass"):
        quantize_checkpoint(src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS, calibration_dir=calibration)
    assert not out.exists()


def test_a_quantized_module_the_pass_did_not_observe_is_refused(tmp_path):
    sites = [site for site in _calibration_sites() if site.name != "model.layers.2.mlp.down_proj"]
    _refused(tmp_path, r"have no input statistics .*model\.layers\.2\.mlp\.experts\.0\.down_proj", sites=sites)


def test_a_site_no_quantized_module_reads_is_refused(tmp_path):
    extra = CalibrationSite("model.layers.0.self_attn.q_proj", DENSE_SITE, torch.tensor([1.0]), torch.tensor([3]))
    _refused(tmp_path, r"no module of this export reads .*self_attn\.q_proj", sites=[*_calibration_sites(), extra])


def test_a_site_of_the_other_kind_covers_nothing(tmp_path):
    """A dense module never reads an expert site of its name, nor an expert projection a dense one."""
    sites = [
        CalibrationSite(site.name, EXPERTS_SITE, site.amax.repeat(_EXPERTS), site.tokens.repeat(_EXPERTS))
        if site.kind == DENSE_SITE
        else site
        for site in _calibration_sites()
    ]
    _refused(tmp_path, r"have no input statistics .*model\.layers\.0\.mlp\.gate_proj", sites=sites)


def test_an_expert_site_counting_other_experts_is_refused(tmp_path):
    _refused(
        tmp_path,
        r"counts 3 experts at 'model\.layers\.1\.mlp\.down_proj', and the checkpoint holds 2",
        sites=_calibration_sites(experts=3),
    )


def test_an_expert_beyond_the_sites_count_is_refused(tmp_path):
    _refused(tmp_path, r"have no input statistics .*experts\.1\.", sites=_calibration_sites(experts=1))


def test_a_left_out_expert_beyond_the_sites_count_is_refused(tmp_path):
    """A module ``--exclude`` keeps in bf16 gets no scale, but its expert index still counts: two experts left out
    against a pass that counted one are another model, not a scale to skip."""
    calibration = _calibration(tmp_path, _calibration_sites(experts=1))
    modules = [module for module in _calibrated_modules() if ".experts.1." not in module]
    left_out = [module for module in _calibrated_modules() if ".experts.1." in module]
    scope = {"apply_dense_mlp": True, "apply_moe_experts": True, "keep_first_blocks": 0, "keep_last_blocks": 0}
    with pytest.raises(ValueError, match=r"counts 1 experts at .*, and the checkpoint holds 2"):
        calibrated_input_scales(calibration, modules, fmt="nvfp4", scope=scope, left_out=left_out)


def _checkpoint_with_head(tmp_path, family: str, overrides: dict | None) -> str:
    """Family ``family``'s tiny trunk beside its stored MTP head, one Linear per expert, as engines read them."""
    write_checkpoint_with_tail(family, tmp_path / "stored", per_expert=True, overrides=overrides)
    unfuse_checkpoint(str(tmp_path / "stored"), str(tmp_path / "src"))
    return str(tmp_path / "src")


@pytest.mark.parametrize(
    ("family", "overrides", "head", "remedy"),
    [
        (
            "qwen3_5",
            None,
            r"mtp\.layers\.0\.",
            r"--exclude cannot leave a head under mtp\.\* out.*Export without --calibration",
        ),
        # Stored as decoder layer num_hidden_layers, found only as a key past the trunk its config declares (no load
        # ignore names it), as GLM-4.7-Flash declares num_nextn_predict_layers: 1.
        (
            "glm4_moe_lite",
            {"num_nextn_predict_layers": 1},
            r"model\.layers\.2\.",
            r"decoder layer\(s\) \[2\] past the trunk.*pass --exclude '.*'\. Or export without --calibration",
        ),
    ],
    ids=["under-mtp", "decoder-layer"],
)
def test_a_stored_mtp_head_is_refused_by_name_before_the_calibration_is_read(
    tmp_path, family, overrides, head, remedy
):
    """No pass observes a stored MTP head: an fp4 run builds none, and a forward without one never runs it. The way out
    the refusal names depends on where the head is stored. The weight-only export of the same checkpoint quantizes the
    head with the trunk."""
    src = _checkpoint_with_head(tmp_path, family, overrides)
    with pytest.raises(ValueError, match=rf"stored MTP head .*'{head}.*{remedy}"):
        quantize_checkpoint(
            src,
            str(tmp_path / "out"),
            "nvfp4",
            export_format=COMPRESSED_TENSORS,
            calibration_dir=str(tmp_path / "never-read"),
        )
    assert not (tmp_path / "out").exists()
    quantize_checkpoint(src, str(tmp_path / "weight-only"), "nvfp4", export_format=COMPRESSED_TENSORS)
    saved = {key for shard in (tmp_path / "weight-only").glob("*.safetensors") for key in load_file(shard)}
    assert any(re.match(head, key) and key.endswith(".weight_packed") for key in saved)


def _trunk_sites(modules: list[str], live_names) -> tuple[list[CalibrationSite], dict[str, tuple[str, int]]]:
    """The sites a pass observes for the stored ``modules``, every abs-max another power of two, and the site and expert
    index each module reads: a dense module its live name's, an expert's projection its layer's at its index."""
    amax: dict[tuple[str, str], dict[int, float]] = {}
    reads = {}
    for module in modules:
        layer, _, rest = module.partition(".experts.")
        if rest:
            expert, proj = rest.split(".")
            site, kind, index = (
                f"{layer}.{'down_proj' if proj == 'down_proj' else 'gate_up_proj'}",
                EXPERTS_SITE,
                int(expert),
            )
        else:
            site, kind, index = live_names[f"{module}.weight"][0].removesuffix(".weight"), DENSE_SITE, 0
        amax.setdefault((site, kind), {}).setdefault(index, 2.0 ** sum(map(len, amax.values())))
        reads[module] = (site, index)
    sites = [
        CalibrationSite(site, kind, torch.tensor([found[i] for i in range(len(found))]), torch.full((len(found),), 5))
        for (site, kind), found in amax.items()
    ]
    return sites, reads


@pytest.mark.parametrize(
    ("family", "overrides", "head", "window"),
    [
        ("glm4_moe_lite", {"num_nextn_predict_layers": 1}, r"model\.layers\.2\.", {}),
        # The targets name the trunk's block 1 alone, so they do not reach the head at mtp.layers.0.
        ("qwen3_5", None, r"mtp\.", {"keep_first_blocks": 1}),
    ],
    ids=["decoder-layer", "under-mtp-with-a-window"],
)
def test_a_stored_mtp_head_left_out_exports_beside_a_calibrated_trunk(tmp_path, family, overrides, head, window):
    """``--exclude`` widened by the head's layers keeps the head in bf16 as stored, outside the targets, and every trunk
    module takes its site's scale. For a head stored as decoder layers the value is the one the refusal prints, which
    keeps the export's own ``--exclude``."""
    src = _checkpoint_with_head(tmp_path, family, overrides)
    exclude = rf"{lowp_export.DEFAULT_EXCLUDE}|{head}"
    if not window:
        given = rf"{lowp_export.DEFAULT_EXCLUDE}|\bq_proj\b"
        with pytest.raises(ValueError, match="stored MTP head") as refusal:
            quantize_checkpoint(
                src,
                str(tmp_path / "out"),
                "nvfp4",
                export_format=COMPRESSED_TENSORS,
                calibration_dir=str(tmp_path / "never-read"),
                exclude=given,
            )
        exclude = re.search(r"pass --exclude '(.*)'\. Or", str(refusal.value))[1]
        assert exclude == rf"{given}|layers\.2\."
    stored = {
        key: value for shard in (tmp_path / "src").glob("*.safetensors") for key, value in load_file(shard).items()
    }
    view = lowp_export._resolve_model_view(src, trust_remote_code=False)
    projections = {key.removesuffix(".weight") for key in stored if re.search(r"\.(gate|up|down)_proj\.weight$", key)}
    heads = {module for module in projections if re.match(head, module)}
    kept = {module for module in projections - heads if window and ".layers.0." in module}
    trunk = sorted(projections - heads - kept)
    assert heads and trunk, "premise: a stored head beside the trunk's MLPs"
    sites, reads = _trunk_sites(trunk, view.live_names)
    scope = {"apply_dense_mlp": True, "apply_moe_experts": True, "keep_first_blocks": 0, "keep_last_blocks": 0}
    calibration = _calibration(tmp_path, sites, scope={**scope, **window})
    statistics = load_file(os.path.join(calibration, CALIBRATION_STATISTICS_FILE))
    out = tmp_path / "out"
    quantize_checkpoint(
        src,
        str(out),
        "nvfp4",
        export_format=COMPRESSED_TENSORS,
        calibration_dir=calibration,
        exclude=exclude,
        **window,
    )
    saved = {key: value for shard in out.glob("*.safetensors") for key, value in load_file(shard).items()}
    suffix = ".input_global_scale"
    assert {key.removesuffix(suffix) for key in saved if key.endswith(suffix)} == set(trunk)
    for module, (site, index) in reads.items():
        assert torch.equal(saved[f"{module}{suffix}"], statistics[f"{site}{suffix}"][index].reshape(1)), module
    assert all(torch.equal(saved[f"{module}.weight"], stored[f"{module}.weight"]) for module in heads | kept)
    (group,) = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"].values()
    assert not any(_engine_matches(module, group["targets"]) for module in heads | kept)


def test_the_script_passes_calibration_through(tmp_path):
    script = load_script_module("scripts/after_training/quantize_to_lowp.py")
    calibration = _calibration(tmp_path)
    src, out = _write(tmp_path / "src", _calibrated_weights()), tmp_path / "out"
    argv = ["quantize_to_lowp.py", "--input_dir", src, "--output_dir", str(out), "--format", "nvfp4"]
    ct = ["--export_format", "compressed-tensors"]
    with mock.patch.object(sys, "argv", [*argv, *ct, "--calibration", calibration]):
        script.main()
    assert "model.layers.0.mlp.gate_proj.input_global_scale" in load_file(out / "model.safetensors")
    with mock.patch.object(sys, "argv", argv):
        assert script.parse_args().calibration is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
