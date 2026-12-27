"""``quantize_to_lowp.py --rounding gptq``: the export writes each module from the codes a GPTQ pass rounded, read
back through the pass's own writer (``round_and_write`` over groups built from the checkpoint's weights). A pass whose
Hessians are diagonal rounds to nearest, so its export must be the round-to-nearest export bit for bit; a correlated
one must be written as rounded, a starved expert to nearest. Every refusal comes before anything is written, a weight
the codes were not rounded from included."""

import json
import logging
import os
import re
import shutil
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from halo.checkpoint.lowp_record import write_lowp_record
from halo.checkpoint.tools import lowp_export
from halo.checkpoint.tools.compressed_tensors_layout import BLOCK_SCALED, COMPRESSED_TENSORS
from halo.checkpoint.tools.lowp_calibration import (
    CALIBRATION_MANIFEST_FILE,
    DENSE_SITE,
    EXPERTS_SITE,
    write_calibration,
)
from halo.checkpoint.tools.lowp_export import DEFAULT_EXCLUDE, quantize_checkpoint
from halo.checkpoint.tools.lowp_gptq import GPTQ_DIRECTORY, read_gptq_weights
from halo.entrypoints.lowp_gptq import GptqSettings, _Group, _Output, _Roster, round_and_write
from halo.kernels.lowp.gptq import GPTQ_FORMATS, HessianAccumulator
from halo.kernels.lowp.quantization import dequantize
from halo.kernels.lowp.spec import LowpSpec
from tests.common.mtp_heads import write_checkpoint_with_tail
from tests.common.repo import load_script_module
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

_BLOCKS, _EXPERTS, _HIDDEN, _WIDTH = 3, 2, 64, 128
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_SCOPE = {"apply_dense_mlp": True, "apply_moe_experts": True, "keep_first_blocks": 0, "keep_last_blocks": 0}
_GENERATION = "a" * 32


def _weights() -> dict[str, torch.Tensor]:
    """Qwen3-MoE with ``mlp_only_layers``: a dense MLP in block 0, two per-expert MLPs in the others, up three times
    gate so a pair's own nvfp4 global scales differ."""
    torch.manual_seed(0)
    ckpt = {"model.embed_tokens.weight": torch.randn(100, _HIDDEN, dtype=torch.bfloat16)}
    for block in range(_BLOCKS):
        prefix = f"model.layers.{block}"
        ckpt[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(_HIDDEN, _HIDDEN, dtype=torch.bfloat16)
        owners = ["mlp"] if block == 0 else [f"mlp.experts.{expert}" for expert in range(_EXPERTS)]
        if block:
            ckpt[f"{prefix}.mlp.gate.weight"] = torch.randn(_EXPERTS, _HIDDEN, dtype=torch.bfloat16)
        for owner in owners:
            ckpt[f"{prefix}.{owner}.gate_proj.weight"] = torch.randn(_WIDTH, _HIDDEN, dtype=torch.bfloat16) * 0.1
            ckpt[f"{prefix}.{owner}.up_proj.weight"] = torch.randn(_WIDTH, _HIDDEN, dtype=torch.bfloat16) * 0.3
            ckpt[f"{prefix}.{owner}.down_proj.weight"] = torch.randn(_HIDDEN, _WIDTH, dtype=torch.bfloat16) * 0.1
    return ckpt


def _modules() -> list[str]:
    dense = [f"model.layers.0.mlp.{proj}" for proj in _PROJECTIONS]
    experts = [
        f"model.layers.{block}.mlp.experts.{expert}.{proj}"
        for block in range(1, _BLOCKS)
        for expert in range(_EXPERTS)
        for proj in _PROJECTIONS
    ]
    return dense + experts


def _write(directory, ckpt: dict[str, torch.Tensor]) -> str:
    os.makedirs(directory, exist_ok=True)
    save_file(ckpt, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump({"model_type": "qwen3_moe", "num_hidden_layers": _BLOCKS}, f)
    return str(directory)


def _hessian(experts: int, columns: int, correlated: bool) -> torch.Tensor:
    if not correlated:
        return torch.diag_embed(torch.rand(experts, columns) + 0.5)
    torch.manual_seed(columns)
    inputs = torch.randn(experts, 4 * columns, columns) @ (
        torch.randn(columns, columns) / columns**0.5 + torch.eye(columns)
    )
    return inputs.transpose(1, 2) @ inputs


def _group(kind, outputs, partitions, weight, *, correlated, tokens) -> _Group:
    accumulator = HessianAccumulator(weight.shape[0], weight.shape[2])
    accumulator.hessians = _hessian(weight.shape[0], weight.shape[2], correlated)
    accumulator.tokens = torch.tensor(tokens, dtype=torch.int64)
    layer = None if kind == DENSE_SITE else SimpleNamespace()
    return _Group(
        kind, outputs, partitions, lambda: weight, accumulator, range(weight.shape[0]), weight.shape[0], layer
    )


def _roster(ckpt, *, fused_glu: bool, correlated: bool, starved: int | None) -> _Roster:
    """The groups a pass over ``ckpt`` rounds: block 0's dense GLU and down, each expert block's GLU (fused or its
    halves apart) and down. Expert ``starved`` of block 1 received too few tokens."""
    dense = "model.layers.0.mlp"
    glu = torch.cat([ckpt[f"{dense}.gate_proj.weight"], ckpt[f"{dense}.up_proj.weight"]])[None]
    groups = [
        _group(
            DENSE_SITE,
            (_Output(f"{dense}.gate_proj", slice(0, _WIDTH)), _Output(f"{dense}.up_proj", slice(_WIDTH, 2 * _WIDTH))),
            (_WIDTH, _WIDTH),
            glu,
            correlated=correlated,
            tokens=[500],
        ),
        _group(
            DENSE_SITE,
            (_Output(f"{dense}.down_proj", slice(0, _HIDDEN)),),
            (_HIDDEN,),
            ckpt[f"{dense}.down_proj.weight"][None],
            correlated=correlated,
            tokens=[500],
        ),
    ]
    for block in range(1, _BLOCKS):
        layer = f"model.layers.{block}.mlp"
        tokens = [3 if block == 1 and expert == starved else 500 for expert in range(_EXPERTS)]

        def stack(proj: str, layer=layer) -> torch.Tensor:
            return torch.stack([ckpt[f"{layer}.experts.{e}.{proj}.weight"] for e in range(_EXPERTS)])

        glu = torch.cat([stack("gate_proj"), stack("up_proj")], dim=1)
        outputs = (
            (_Output(f"{layer}.gate_up_proj", slice(0, 2 * _WIDTH)),)
            if fused_glu
            else (
                _Output(f"{layer}.gate_proj", slice(0, _WIDTH)),
                _Output(f"{layer}.up_proj", slice(_WIDTH, 2 * _WIDTH)),
            )
        )
        groups.append(_group(EXPERTS_SITE, outputs, (_WIDTH, _WIDTH), glu, correlated=correlated, tokens=tokens))
        groups.append(
            _group(
                EXPERTS_SITE,
                (_Output(f"{layer}.down_proj", slice(0, _HIDDEN)),),
                (_HIDDEN,),
                stack("down_proj"),
                correlated=correlated,
                tokens=tokens,
            )
        )
    return _Roster(groups=groups)


def _gptq(
    tmp_path,
    ckpt,
    fmt: str,
    *,
    fused_glu=True,
    correlated=True,
    starved: int | None = None,
    scope=None,
    without: str | None = None,
    **record,
) -> str:
    """A calibration directory as calibrate_lowp.py writes it after a GPTQ pass over ``ckpt``, the site ``without``
    names left out."""
    directory = str(tmp_path / "gptq")
    roster = _roster(ckpt, fused_glu=fused_glu, correlated=correlated, starved=starved)
    roster.groups = [group for group in roster.groups if all(out.site != without for out in group.outputs)]
    gptq = round_and_write(roster, GptqSettings(fmt), torch.bfloat16, directory, _GENERATION) | record
    manifest = {
        "lowp_precision": "bf16",
        "format": None,
        "scope": scope or _SCOPE,
        "model": "src",
        "rows": {"split": "train", "count": 8, "seed": 0, "tokens": 70, "max_length": 64, "fingerprint": "ab" * 32},
        "layout": {"mode": "standard", "world_size": 1, "per_device_eval_batch_size": 1},
        "eval_loss": 1.25,
        "gptq": gptq,
    }
    write_calibration(directory, manifest, None, generation=_GENERATION)
    return directory


def _exported(out) -> dict[str, torch.Tensor]:
    return load_file(os.path.join(out, "model.safetensors"))


def _export(tmp_path, name: str, fmt: str, ckpt=None, **kwargs) -> dict[str, torch.Tensor]:
    src = _write(tmp_path / "src", _weights() if ckpt is None else ckpt)
    out = str(tmp_path / name)
    quantize_checkpoint(src, out, fmt, **kwargs)
    return _exported(out)


def _manifest(out) -> dict:
    with open(os.path.join(out, "quantization_config.json")) as f:
        return json.load(f)


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
@pytest.mark.parametrize("fused_glu", [True, False], ids=["fused_glu", "separate_glu"])
def test_a_diagonal_hessian_pass_exports_what_round_to_nearest_exports(tmp_path, fmt, fused_glu):
    """nvfp4's gate and up under their merged layer's shared global scale included, as the pass rounds the pair under
    the scale the export's pre-pass gives it."""
    gptq = _gptq(tmp_path, _weights(), fmt, fused_glu=fused_glu, correlated=False)
    nearest = _export(tmp_path, "rtn", fmt, export_format=COMPRESSED_TENSORS)
    rounded = _export(tmp_path, "gptq_out", fmt, export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq)
    assert set(rounded) == set(nearest)
    assert all(torch.equal(rounded[key].view(torch.uint8), nearest[key].view(torch.uint8)) for key in nearest), [
        key for key in nearest if not torch.equal(rounded[key].view(torch.uint8), nearest[key].view(torch.uint8))
    ][:4]


def test_a_diagonal_mxfp4_pass_exports_what_round_to_nearest_exports_in_halos_own_layout(tmp_path):
    gptq = _gptq(tmp_path, _weights(), "mxfp4", correlated=False)
    nearest = _export(tmp_path, "rtn", "mxfp4")
    rounded = _export(tmp_path, "gptq_out", "mxfp4", rounding="gptq", gptq_dir=gptq)
    assert set(rounded) == set(nearest) and all(torch.equal(rounded[key], nearest[key]) for key in nearest)


@pytest.mark.parametrize("fmt", GPTQ_FORMATS)
def test_a_correlated_pass_is_written_as_rounded_and_recorded(tmp_path, fmt):
    ckpt = _weights()
    gptq = _gptq(tmp_path, ckpt, fmt)
    nearest = _export(tmp_path, "rtn", fmt, export_format=COMPRESSED_TENSORS)
    out = tmp_path / "gptq_out"
    rounded = _export(tmp_path, "gptq_out", fmt, export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq)
    weights = read_gptq_weights(gptq, _modules(), fmt=fmt, scope=_SCOPE, compute_dtype=torch.bfloat16)
    changed = 0
    for module in _modules():
        weights.verify(module, ckpt[f"{module}.weight"])
        stored = weights.tensor(module)
        assert torch.equal(rounded[f"{module}.weight_packed"], stored.data), module
        assert torch.equal(rounded[f"{module}.weight_scale"].view(torch.uint8), stored.scales.view(torch.uint8))
        changed += not torch.equal(rounded[f"{module}.weight_packed"], nearest[f"{module}.weight_packed"])
    assert changed == len(_modules()), "a correlated Hessian moves codes in every module"
    manifest = _manifest(out)
    assert manifest["rounding"]["method"] == "gptq" and manifest["rounding"]["dir"] == gptq
    assert manifest["rounding"]["rounded_modules"] == len(_modules())
    assert manifest["rounding"]["round_to_nearest_modules"] == 0
    assert manifest["note"].startswith(f"Rounded to {fmt} by GPTQ")
    assert _manifest(tmp_path / "rtn")["rounding"] == {"method": "rtn"}


def test_a_gptq_export_of_a_qat_run_names_the_activation_operand_it_trained_with(tmp_path):
    """The codes are GPTQ's and the activation operand is the run's own, so the manifest and its note say both. Flags
    off the run's recorded scope are refused as in a round-to-nearest export."""
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    src = _write(tmp_path / "src", _weights())
    write_lowp_record(
        SimpleNamespace(lowp=LowpSpec(precision="fp4", activation_precision="bf16"), moe_backend="deepep"), src
    )
    options = {"export_format": COMPRESSED_TENSORS, "rounding": "gptq", "gptq_dir": gptq}
    with pytest.raises(ValueError, match=r"Pass --lowp_apply_dense_mlp\."):
        quantize_checkpoint(src, str(tmp_path / "out"), "nvfp4", apply_dense_mlp=False, **options)
    assert not (tmp_path / "out").exists()
    quantize_checkpoint(src, str(tmp_path / "out"), "nvfp4", **options)
    manifest = _manifest(tmp_path / "out")
    assert manifest["rounding"]["method"] == "gptq" and manifest["scope"]["activation_precision"] == "bf16"
    assert manifest["note"].startswith("Rounded to nvfp4 by GPTQ")
    assert "lowp_activation_precision 'bf16'" in manifest["note"]


def test_a_starved_expert_is_rounded_to_nearest(tmp_path, caplog):
    gptq = _gptq(tmp_path, _weights(), "nvfp4", starved=1)
    record = json.loads((tmp_path / "gptq" / CALIBRATION_MANIFEST_FILE).read_text())["gptq"]
    assert record["sites"]["model.layers.1.mlp.gate_up_proj"]["starved"] == 1
    assert record["starved_expert_layers"] == 1 and record["expert_layers"] == (_BLOCKS - 1) * _EXPERTS
    nearest = _export(tmp_path, "rtn", "nvfp4", export_format=COMPRESSED_TENSORS)
    with caplog.at_level(logging.INFO, logger=lowp_export.__name__):
        rounded = _export(
            tmp_path, "gptq_out", "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq
        )
    assert "3 rounded to nearest (3 of experts the calibration pass saw too few tokens for, 0 of a" in caplog.text
    for module in _modules():
        same = torch.equal(rounded[f"{module}.weight_packed"], nearest[f"{module}.weight_packed"])
        assert same == module.startswith("model.layers.1.mlp.experts.1."), module
    provenance = _manifest(tmp_path / "gptq_out")["rounding"]
    assert provenance["round_to_nearest_modules"] == 3 and provenance["rounded_modules"] == len(_modules()) - 3


def test_a_module_the_flags_keep_in_high_precision_is_left_as_it_was(tmp_path):
    """The pass rounded ``model.layers.0.mlp.down_proj`` and ``--exclude`` keeps it in bf16: its site counts as read,
    and every other module is written from its codes."""
    ckpt = _weights()
    gptq = _gptq(tmp_path, ckpt, "nvfp4")
    exclude = DEFAULT_EXCLUDE + r"|layers\.0\.mlp\.down_proj"
    out = _export(
        tmp_path, "out", "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq, exclude=exclude
    )
    assert torch.equal(out["model.layers.0.mlp.down_proj.weight"], ckpt["model.layers.0.mlp.down_proj.weight"])
    rounding = _manifest(tmp_path / "out")["rounding"]
    assert rounding["rounded_modules"] == len(_modules()) - 1 and rounding["round_to_nearest_modules"] == 0


def _gptq_directory(tmp_path, groups: list, fmt: str, model: str) -> str:
    """A calibration directory a GPTQ pass over ``groups`` writes, one rank."""
    directory = str(tmp_path / "gptq")
    gptq = round_and_write(_Roster(groups=groups), GptqSettings(fmt), torch.bfloat16, directory, _GENERATION)
    manifest = {
        "lowp_precision": "bf16",
        "format": None,
        "scope": _SCOPE,
        "model": model,
        "rows": {"split": "train", "count": 8, "seed": 0, "tokens": 70, "max_length": 64, "fingerprint": "ab" * 32},
        "layout": {"mode": "standard", "world_size": 1, "per_device_eval_batch_size": 1},
        "eval_loss": 1.25,
        "gptq": gptq,
    }
    write_calibration(directory, manifest, None, generation=_GENERATION)
    return directory


def test_a_stored_mtp_head_keeps_round_to_nearest(tmp_path, caplog):
    """A GPTQ pass builds no MTP head, so a Qwen3.5 release's stored head has no codes. The export rounds it to nearest and
    counts it, and every trunk module still comes from the codes: a diagonal pass exports the round-to-nearest export
    bit for bit."""
    src = tmp_path / "src"
    write_checkpoint_with_tail("qwen3_5", src, per_expert=False)
    ckpt = load_file(str(src / "model.safetensors"))
    view = lowp_export._resolve_model_view(str(src), trust_remote_code=False)
    projections = [key for key in ckpt if re.search(r"\.mlp\.(gate|up|down)_proj\.weight$", key)]
    head = [key for key in projections if key in view.mtp_tail]
    trunk = sorted({key.rpartition(".")[0].rpartition(".")[0] for key in projections if key not in view.mtp_tail})
    assert head and trunk, "premise: a stored head beside the trunk's MLPs"
    groups = []
    for mlp in trunk:
        live = view.live_names[f"{mlp}.gate_proj.weight"][0].removesuffix(".gate_proj.weight")
        gate, up, down = (ckpt[f"{mlp}.{proj}.weight"] for proj in ("gate_proj", "up_proj", "down_proj"))
        width = gate.shape[0]
        outputs = (_Output(f"{live}.gate_proj", slice(0, width)), _Output(f"{live}.up_proj", slice(width, 2 * width)))
        groups.append(
            _group(DENSE_SITE, outputs, (width, width), torch.cat([gate, up])[None], correlated=False, tokens=[500])
        )
        down_out = (_Output(f"{live}.down_proj", slice(0, down.shape[0])),)
        groups.append(_group(DENSE_SITE, down_out, (down.shape[0],), down[None], correlated=False, tokens=[500]))
    directory = _gptq_directory(tmp_path, groups, "nvfp4", "qwen3_5")
    nearest, rounded = tmp_path / "rtn", tmp_path / "gptq_out"
    quantize_checkpoint(str(src), str(nearest), "nvfp4", export_format=COMPRESSED_TENSORS)
    with caplog.at_level(logging.INFO, logger=lowp_export.__name__):
        quantize_checkpoint(
            str(src), str(rounded), "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=directory
        )
    assert f"{len(head)} rounded to nearest (0 of experts" in caplog.text
    assert f"{len(head)} of a stored MTP head" in caplog.text
    want, got = ({k: v for f in d.glob("*.safetensors") for k, v in load_file(f).items()} for d in (nearest, rounded))
    assert set(got) == set(want)
    assert all(torch.equal(got[key].view(torch.uint8), want[key].view(torch.uint8)) for key in want)
    assert "so is a stored MTP head (rounding.mtp_head_modules)" in _manifest(rounded)["note"]
    provenance = _manifest(rounded)["rounding"]
    assert provenance["mtp_head_modules"] == len(head) == provenance["round_to_nearest_modules"]
    assert provenance["rounded_modules"] == 3 * len(trunk)


def test_a_starved_expert_the_flags_keep_in_high_precision_is_not_rounded_to_nearest(tmp_path):
    """Block 1's expert 1 received too few tokens, and ``--exclude`` keeps it in bf16: it is written as it was, so the
    record counts no module rounded to nearest."""
    ckpt = _weights()
    gptq = _gptq(tmp_path, ckpt, "mxfp4", starved=1)
    exclude = DEFAULT_EXCLUDE + r"|layers\.1\.mlp\.experts\.1\."
    out = _export(
        tmp_path, "out", "mxfp4", export_format=BLOCK_SCALED, rounding="gptq", gptq_dir=gptq, exclude=exclude
    )
    left_out = [module for module in _modules() if module.startswith("model.layers.1.mlp.experts.1.")]
    assert all(torch.equal(out[f"{module}.weight"], ckpt[f"{module}.weight"]) for module in left_out)
    rounding = _manifest(tmp_path / "out")["rounding"]
    assert rounding["round_to_nearest_modules"] == 0 and rounding["rounded_modules"] == len(_modules()) - 3


def test_a_module_the_flags_keep_in_high_precision_needs_no_site(tmp_path):
    """A pass over a model without block 0's dense ``down_proj`` wrote no site for it, and ``--exclude`` keeps it in
    bf16: the export writes every other module from its codes."""
    ckpt = _weights()
    gptq = _gptq(tmp_path, ckpt, "nvfp4", without="model.layers.0.mlp.down_proj")
    exclude = DEFAULT_EXCLUDE + r"|layers\.0\.mlp\.down_proj"
    out = _export(
        tmp_path, "out", "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq, exclude=exclude
    )
    assert torch.equal(out["model.layers.0.mlp.down_proj.weight"], ckpt["model.layers.0.mlp.down_proj.weight"])
    assert _manifest(tmp_path / "out")["rounding"]["rounded_modules"] == len(_modules()) - 1


def test_the_dequantized_twin_holds_the_rounded_weights(tmp_path):
    ckpt = _weights()
    gptq = _gptq(tmp_path, ckpt, "nvfp4")
    twin = _export(
        tmp_path, "twin", "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq, dequantized=True
    )
    weights = read_gptq_weights(gptq, _modules(), fmt="nvfp4", scope=_SCOPE, compute_dtype=torch.bfloat16)
    for module in _modules():
        assert torch.equal(twin[f"{module}.weight"], dequantize(weights.tensor(module))), module


@pytest.mark.parametrize("excluded", [False, True], ids=["all", "layer-0-experts-excluded"])
def test_each_module_reads_the_codes_of_the_name_it_loads_into(tmp_path, excluded):
    """DeepSeek-V4 stores ``ffn.shared_experts.w1`` and ``ffn.experts.<i>.w1`` and loads them as
    ``mlp.shared_experts.gate_proj`` and into the EP layer at ``mlp``, the names the pass gives its sites. A diagonal
    pass over those names must export the round-to-nearest export bit for bit. With layer 0's routed experts kept in
    bf16 by ``--exclude``, their sites count as read through the names they load into, which differ from the stored
    ones here."""
    src = tmp_path / "dsv4"
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES["deepseek_v4"], str(src), overrides={"num_hidden_layers": 2})
    ckpt = {key: value for shard in src.glob("*.safetensors") for key, value in load_file(shard).items()}
    experts = json.loads((src / "config.json").read_text())["n_routed_experts"]
    groups = []
    for block in range(2):
        stored, live = f"model.layers.{block}.ffn", f"model.layers.{block}.mlp"
        gate, up, down = (ckpt[f"{stored}.shared_experts.{w}.weight"] for w in ("w1", "w3", "w2"))
        width = gate.shape[0]
        groups.append(
            _group(
                DENSE_SITE,
                (
                    _Output(f"{live}.shared_experts.gate_proj", slice(0, width)),
                    _Output(f"{live}.shared_experts.up_proj", slice(width, 2 * width)),
                ),
                (width, width),
                torch.cat([gate, up])[None],
                correlated=False,
                tokens=[500],
            )
        )
        groups.append(
            _group(
                DENSE_SITE,
                (_Output(f"{live}.shared_experts.down_proj", slice(0, down.shape[0])),),
                (down.shape[0],),
                down[None],
                correlated=False,
                tokens=[500],
            )
        )

        def bank(w: str, stored=stored) -> torch.Tensor:
            return torch.stack([ckpt[f"{stored}.experts.{e}.{w}.weight"] for e in range(experts)])

        glu = torch.cat([bank("w1"), bank("w3")], dim=1)
        half = glu.shape[1] // 2
        groups.append(
            _group(
                EXPERTS_SITE,
                (_Output(f"{live}.gate_up_proj", slice(0, 2 * half)),),
                (half, half),
                glu,
                correlated=False,
                tokens=[500] * experts,
            )
        )
        groups.append(
            _group(
                EXPERTS_SITE,
                (_Output(f"{live}.down_proj", slice(0, bank("w2").shape[1])),),
                (bank("w2").shape[1],),
                bank("w2"),
                correlated=False,
                tokens=[500] * experts,
            )
        )
    directory = str(tmp_path / "gptq")
    gptq = round_and_write(_Roster(groups=groups), GptqSettings("nvfp4"), torch.bfloat16, directory, _GENERATION)
    manifest = {
        "lowp_precision": "bf16",
        "format": None,
        "scope": _SCOPE,
        "model": "dsv4",
        "rows": {"split": "train", "count": 8, "seed": 0, "tokens": 70, "max_length": 64, "fingerprint": "ab" * 32},
        "layout": {"mode": "standard", "world_size": 1, "per_device_eval_batch_size": 1},
        "eval_loss": 1.25,
        "gptq": gptq,
    }
    write_calibration(directory, manifest, None, generation=_GENERATION)
    nearest, rounded = tmp_path / "rtn", tmp_path / "gptq_out"
    exclude = DEFAULT_EXCLUDE + (r"|layers\.0\.ffn\.experts\." if excluded else "")
    quantize_checkpoint(str(src), str(nearest), "nvfp4", export_format=COMPRESSED_TENSORS, exclude=exclude)
    quantize_checkpoint(
        str(src),
        str(rounded),
        "nvfp4",
        export_format=COMPRESSED_TENSORS,
        rounding="gptq",
        gptq_dir=directory,
        exclude=exclude,
    )
    want, got = ({k: v for f in d.glob("*.safetensors") for k, v in load_file(f).items()} for d in (nearest, rounded))
    assert set(got) == set(want)
    assert all(torch.equal(got[key].view(torch.uint8), want[key].view(torch.uint8)) for key in want)
    assert _manifest(rounded)["rounding"]["rounded_modules"] == 2 * 3 * (experts + 1) - (
        3 * experts if excluded else 0
    )


def _refused(tmp_path, match: str, *, fmt="nvfp4", gptq=None, ckpt=None, **kwargs) -> None:
    """Refused with ``match`` before the output directory exists."""
    gptq = _gptq(tmp_path, _weights(), fmt) if gptq is None else gptq
    src, out = _write(tmp_path / "src", _weights() if ckpt is None else ckpt), tmp_path / "out"
    kwargs = {"export_format": COMPRESSED_TENSORS, "rounding": "gptq", "gptq_dir": gptq, **kwargs}
    with pytest.raises(ValueError, match=match):
        quantize_checkpoint(src, str(out), fmt, **kwargs)
    assert not out.exists()


def _edit_manifest(directory: str, edit) -> str:
    path = os.path.join(directory, CALIBRATION_MANIFEST_FILE)
    with open(path) as f:
        manifest = json.load(f)
    edit(manifest)
    with open(path, "w") as f:
        json.dump(manifest, f)
    return directory


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"gptq_dir": None}, "--rounding gptq reads the codes"),
        ({"rounding": "rtn"}, "--gptq_calibration names GPTQ codes"),
        ({"rounding": "nearest"}, "unknown rounding 'nearest'"),
    ],
)
def test_a_rounding_without_its_codes_is_refused(tmp_path, kwargs, match):
    _refused(tmp_path, match, **kwargs)


def test_nvfp4_in_halos_own_layout_is_refused(tmp_path):
    """The pass rounds gate and up under their shared global scale, which only the compressed-tensors export writes."""
    _refused(tmp_path, "Halo's own block_scaled layout gives each its own", export_format=BLOCK_SCALED)


@pytest.mark.parametrize(
    ("fmt", "export_format", "projections", "left_out", "refused"),
    [
        ("nvfp4", BLOCK_SCALED, ("gate_proj", "up_proj", "down_proj"), (), True),
        ("nvfp4", BLOCK_SCALED, ("up_proj", "down_proj"), (), False),
        # The pass rounded the gate beside its up, which --exclude keeps in bf16: the gate's codes still sit under the
        # pair's scale.
        ("nvfp4", BLOCK_SCALED, ("gate_proj", "down_proj"), ("up_proj",), True),
        ("nvfp4", BLOCK_SCALED, ("gate_proj", "down_proj"), (), False),
        # Neither half is written, so no codes sit under the pair's scale.
        ("nvfp4", BLOCK_SCALED, ("down_proj",), ("gate_proj", "up_proj"), False),
        ("nvfp4", COMPRESSED_TENSORS, ("gate_proj", "up_proj", "down_proj"), (), False),
        ("mxfp4", BLOCK_SCALED, ("gate_proj", "up_proj", "down_proj"), (), False),
    ],
    ids=[
        "gated-own-layout",
        "gateless-own-layout",
        "up-left-out",
        "gate-alone",
        "pair-left-out",
        "compressed-tensors",
        "mxfp4",
    ],
)
def test_only_a_gate_and_up_pair_keeps_nvfp4_gptq_out_of_halos_own_layout(
    fmt, export_format, projections, left_out, refused
):
    """A gateless family (Nemotron-H's experts and shared experts hold up and down only) shares no global scale, so
    its codes export in Halo's own layout as the round-to-nearest export does."""

    def modules(projs):
        return [f"m.layers.{block}.mlp.experts.{e}.{proj}" for block in range(2) for e in range(2) for proj in projs]

    if refused:
        with pytest.raises(ValueError, match="rounds an nvfp4 gate and up"):
            lowp_export._reject_unshared_pair_scales(fmt, export_format, modules(projections), modules(left_out))
    else:
        lowp_export._reject_unshared_pair_scales(fmt, export_format, modules(projections), modules(left_out))


def test_a_pair_half_left_out_of_halos_own_layout_is_refused(tmp_path):
    """The gate's codes sit under the scale it shares with the up ``--exclude`` keeps in bf16."""
    exclude = DEFAULT_EXCLUDE + r"|\bup_proj\b"
    _refused(tmp_path, "rounds an nvfp4 gate and up", export_format=BLOCK_SCALED, exclude=exclude)


def test_a_pair_left_out_whole_exports_the_downs_codes_in_halos_own_layout(tmp_path):
    ckpt = _weights()
    gptq = _gptq(tmp_path, ckpt, "nvfp4")
    out = _export(
        tmp_path, "out", "nvfp4", export_format=BLOCK_SCALED, rounding="gptq", gptq_dir=gptq, include=r"\bdown_proj\b"
    )
    weights = read_gptq_weights(gptq, _modules(), fmt="nvfp4", scope=_SCOPE, compute_dtype=torch.bfloat16)
    for module in _modules():
        if module.endswith(".down_proj"):
            assert torch.equal(out[f"{module}.weight_packed"], weights.tensor(module).data), module
        else:
            assert torch.equal(out[f"{module}.weight"], ckpt[f"{module}.weight"]), module


def test_the_shared_scale_pre_pass_rounds_nothing_gptq_covers(tmp_path, monkeypatch):
    """Under compressed-tensors the pre-pass plans each pair's shared nvfp4 scale. For a partition the pass rounded it
    rounds no codes of its own, so with every module covered nothing in the export rounds to nearest."""
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    calls = []
    quantize = lowp_export._quantize
    monkeypatch.setattr(lowp_export, "_quantize", lambda *args: calls.append(args) or quantize(*args))
    _export(tmp_path, "out", "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq)
    assert calls == []


def test_a_format_gptq_does_not_round_is_refused(tmp_path):
    _refused(tmp_path, "--rounding gptq rounds mxfp4, nvfp4; mxfp8 rounds to nearest", fmt="mxfp8", gptq=str(tmp_path))


def test_codes_of_another_format_are_refused(tmp_path):
    _refused(
        tmp_path, "holds GPTQ codes for mxfp4, and this export writes nvfp4", gptq=_gptq(tmp_path, _weights(), "mxfp4")
    )


def test_codes_under_another_scope_are_refused(tmp_path):
    scope = {**_SCOPE, "keep_first_blocks": 1}
    _refused(
        tmp_path, r"rounded the modules of the lowp_\* scope", gptq=_gptq(tmp_path, _weights(), "nvfp4", scope=scope)
    )


def test_codes_of_another_compute_dtype_are_refused(tmp_path):
    gptq = _gptq(tmp_path, _weights(), "nvfp4", compute_dtype="float32")
    _refused(
        tmp_path, "rounded the float32 copy of each weight, and this export quantizes the bfloat16 one", gptq=gptq
    )


def test_a_pass_without_gptq_is_refused(tmp_path):
    directory = str(tmp_path / "scoring")
    write_calibration(directory, {"lowp_precision": "bf16", "format": None}, None)
    _refused(tmp_path, "records a pass without GPTQ", gptq=directory)


def test_codes_for_a_site_the_manifest_does_not_name_are_refused(tmp_path):
    gptq = _edit_manifest(
        _gptq(tmp_path, _weights(), "nvfp4"), lambda m: m["gptq"]["sites"].pop("model.layers.2.mlp.down_proj")
    )
    _refused(tmp_path, r"codes for 'model\.layers\.2\.mlp\.down_proj', a site its manifest does not name", gptq=gptq)


def test_a_module_no_site_of_its_kind_covers_is_refused(tmp_path):
    """An expert spelling in block 0 maps to block 0's dense site, which no expert reads."""
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    with pytest.raises(ValueError, match=r"have no GPTQ codes .*model\.layers\.0\.mlp\.experts\.0\.gate_proj"):
        read_gptq_weights(
            gptq,
            [*_modules(), "model.layers.0.mlp.experts.0.gate_proj"],
            fmt="nvfp4",
            scope=_SCOPE,
            compute_dtype=torch.bfloat16,
        )


def test_a_site_no_module_reads_is_refused(tmp_path):
    """A checkpoint without block 2's MLPs leaves the sites the pass rounded there unread. (Modules ``--exclude``
    keeps in high precision still read theirs.)"""
    other = {key: value for key, value in _weights().items() if not key.startswith("model.layers.2.mlp.")}
    _refused(tmp_path, r"no module of this export reads .*model\.layers\.2\.mlp", ckpt=other)


def test_a_site_counting_other_experts_is_refused(tmp_path):
    gptq = _edit_manifest(
        _gptq(tmp_path, _weights(), "nvfp4"),
        lambda m: m["gptq"]["sites"]["model.layers.1.mlp.down_proj"].update(groups=3),
    )
    _refused(
        tmp_path, r"counts 3 experts at 'model\.layers\.1\.mlp\.down_proj', and the checkpoint holds 2", gptq=gptq
    )


def test_a_left_out_expert_beyond_the_sites_count_is_refused(tmp_path):
    """A module ``--exclude`` keeps in bf16 takes no codes, but its expert index still counts: block 1's second expert
    left out against a pass that counted one expert there is another model, not codes to skip."""
    gptq = _edit_manifest(
        _gptq(tmp_path, _weights(), "nvfp4"),
        lambda m: [
            m["gptq"]["sites"][f"model.layers.1.mlp.{attr}"].update(groups=1) for attr in ("gate_up_proj", "down_proj")
        ],
    )
    left_out = [module for module in _modules() if module.startswith("model.layers.1.mlp.experts.1.")]
    modules = [module for module in _modules() if module not in left_out]
    with pytest.raises(
        ValueError, match=r"counts 1 experts at 'model\.layers\.1\.mlp\.[a-z_]+', and the checkpoint holds 2"
    ):
        read_gptq_weights(gptq, modules, fmt="nvfp4", scope=_SCOPE, compute_dtype=torch.bfloat16, left_out=left_out)


def test_a_starved_count_the_rank_files_do_not_match_is_refused(tmp_path):
    gptq = _edit_manifest(
        _gptq(tmp_path, _weights(), "nvfp4"),
        lambda m: m["gptq"]["sites"]["model.layers.1.mlp.down_proj"].update(starved=1),
    )
    _refused(tmp_path, "records 1 starved experts .* its rank files leave 0 out", gptq=gptq)


def test_rank_files_of_another_pass_are_refused(tmp_path):
    gptq = _edit_manifest(_gptq(tmp_path, _weights(), "nvfp4"), lambda m: m.update(generation="b" * 32))
    _refused(tmp_path, "was written by another calibration pass", gptq=gptq)


def test_a_missing_rank_file_is_refused(tmp_path):
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    for name in os.listdir(os.path.join(gptq, GPTQ_DIRECTORY)):
        os.remove(os.path.join(gptq, GPTQ_DIRECTORY, name))
    _refused(tmp_path, "is missing lowp_gptq/rank-00000-of-00001.safetensors", gptq=gptq)


def test_an_expert_in_two_rank_files_is_refused(tmp_path):
    """Two ranks that both wrote one expert's codes (an expert on several ranks) leave the export no single rounding."""
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    relative = "lowp_gptq/rank-00000-of-00001.safetensors"
    copy = "lowp_gptq/copy-of-rank-00000.safetensors"
    shutil.copyfile(os.path.join(gptq, relative), os.path.join(gptq, copy))
    _edit_manifest(gptq, lambda m: m["gptq"]["files"].append(copy))
    _refused(tmp_path, r"holds 'model\.layers\.0\.mlp\.[a-z_]+' expert 0 in two rank files", gptq=gptq)


@pytest.mark.parametrize(
    "change",
    [lambda w: w * 1.5, lambda w: -w, lambda w: w.flip(-1)],
    ids=["scaled", "negated", "reordered"],
)
def test_codes_rounded_from_other_weights_are_refused_before_any_write(tmp_path, change):
    """The pass calibrated one checkpoint and the export reads another. A negated or reordered weight keeps its |w|
    sum, so the codes carry each partition's sha256."""
    other = _weights()
    other["model.layers.1.mlp.experts.1.up_proj.weight"] = change(other["model.layers.1.mlp.experts.1.up_proj.weight"])
    match = r"'model\.layers\.1\.mlp\.experts\.1\.up_proj': the GPTQ codes .*\(its sha256 differs\)"
    _refused(tmp_path, match, ckpt=other)


def test_a_refused_export_leaves_an_earlier_export_in_its_directory_as_it_was(tmp_path):
    """The check reads every covered weight before the first shard is written, so an export into a directory an earlier
    one wrote changes none of its files when refused."""
    src, out = _write(tmp_path / "src", _weights()), tmp_path / "out"
    quantize_checkpoint(src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    other = _weights()
    other["model.layers.2.mlp.experts.1.down_proj.weight"] = -other["model.layers.2.mlp.experts.1.down_proj.weight"]
    src = _write(tmp_path / "src", other)
    with pytest.raises(ValueError, match="its sha256 differs"):
        quantize_checkpoint(src, str(out), "nvfp4", export_format=COMPRESSED_TENSORS, rounding="gptq", gptq_dir=gptq)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_a_fused_expert_bank_is_refused_in_halos_own_layout(tmp_path):
    ckpt = {key: value for key, value in _weights().items() if ".experts." not in key}
    ckpt["model.layers.1.mlp.experts.gate_up_proj"] = torch.randn(_EXPERTS, 2 * _WIDTH, _HIDDEN, dtype=torch.bfloat16)
    ckpt["model.layers.1.mlp.experts.down_proj"] = torch.randn(_EXPERTS, _HIDDEN, _WIDTH, dtype=torch.bfloat16)
    _refused(
        tmp_path,
        "is a fused 3-D expert bank, and --rounding gptq writes one expert's rows",
        ckpt=ckpt,
        fmt="mxfp4",
        export_format=BLOCK_SCALED,
    )


def test_the_script_passes_the_rounding_through(tmp_path):
    script = load_script_module("scripts/after_training/quantize_to_lowp.py")
    gptq = _gptq(tmp_path, _weights(), "nvfp4")
    src, out = _write(tmp_path / "src", _weights()), tmp_path / "out"
    argv = ["quantize_to_lowp.py", "--input_dir", src, "--output_dir", str(out), "--format", "nvfp4"]
    ct = ["--export_format", "compressed-tensors"]
    with mock.patch.object(sys, "argv", [*argv, *ct, "--rounding", "gptq", "--gptq_calibration", gptq]):
        script.main()
    assert _manifest(out)["rounding"]["method"] == "gptq"
    with mock.patch.object(sys, "argv", argv):
        parsed = script.parse_args()
    assert parsed.rounding == "rtn" and parsed.gptq_calibration is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
