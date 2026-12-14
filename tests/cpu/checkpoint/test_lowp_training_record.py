"""``lowp_training.json``: every save of a low-precision run records every ``lowp_*`` setting and the expert backend.
A resume under other values is refused by the training script before the model loads and by the trainer before any weight loads, a bf16 run
writes nothing, the export's manifest names the activation operand the weights were trained against, and an export off
the recorded scope is refused."""

import json
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch.nn as nn

from halo.checkpoint.format import LOWP_TRAINING_FILE
from halo.checkpoint.lowp_record import (
    lowp_record,
    read_lowp_record,
    recorded_lowp,
    reject_lowp_resume_mismatch,
    write_lowp_record,
)
from halo.checkpoint.tools.lowp_export import quantize_checkpoint
from halo.entrypoints import run_setup
from halo.kernels.lowp.spec import LowpSpec
from halo.trainers.loop.checkpointing import CheckpointingMixin
from tests.cpu.checkpoint.test_lowp_export_compressed_tensors import _weights, _write

W4A16 = LowpSpec(precision="fp4", activation_precision="bf16")


class _LoadedWeights(Exception):
    """Raised where a resume would start reading weights."""


def _pc(lowp: LowpSpec, moe_backend: str = "deepep") -> SimpleNamespace:
    """The two ParallelismConfig fields the record reads."""
    return SimpleNamespace(lowp=lowp, moe_backend=moe_backend, is_pp_mode=False)


class _Host(CheckpointingMixin):
    """A trainer's save and resume hooks over no model weights."""

    def __init__(self, lowp: LowpSpec, moe_backend: str = "deepep"):
        self.parallelism_config = _pc(lowp, moe_backend)
        self.model = nn.Linear(4, 4)

    def _top_level_model(self):
        return self.model

    def _checkpoint_context(self):
        return SimpleNamespace(tokenizer=None)

    def _write_model_payload(self, ctx, output_dir, _internal_call):
        """The weights are not what this test reads."""

    def _weights_load_context(self):
        raise _LoadedWeights


def test_a_low_precision_save_records_its_numerics(tmp_path):
    _Host(W4A16).save_model(str(tmp_path))
    with open(tmp_path / LOWP_TRAINING_FILE) as handle:
        assert json.load(handle) == {
            "lowp_precision": "fp4",
            "lowp_backend": "simulated",
            "lowp_backward_precision": "bf16",
            "lowp_activation_precision": "bf16",
            "lowp_apply_dense_mlp": True,
            "lowp_apply_moe_experts": True,
            "lowp_keep_first_blocks": 0,
            "lowp_keep_last_blocks": 0,
            "moe_backend": "deepep",
        }


def test_the_record_holds_every_lowp_setting():
    """A field added to LowpSpec later is recorded without a second list to keep in step."""
    recorded = {f"lowp_{field.name}" for field in fields(LowpSpec)} | {"moe_backend"}
    assert set(lowp_record(LowpSpec(), "deepep")) == recorded


def test_a_bf16_save_records_nothing(tmp_path):
    _Host(LowpSpec()).save_model(str(tmp_path))
    assert not (tmp_path / LOWP_TRAINING_FILE).exists()


def test_a_bf16_save_removes_the_record_of_an_earlier_save(tmp_path):
    """Its weights replaced the ones the record describes, and a bf16 resume of them must not be refused."""
    write_lowp_record(_pc(W4A16), str(tmp_path))
    _Host(LowpSpec()).save_model(str(tmp_path))
    assert not (tmp_path / LOWP_TRAINING_FILE).exists()
    with pytest.raises(_LoadedWeights):
        _Host(LowpSpec())._load_from_checkpoint(str(tmp_path))


@pytest.mark.parametrize(
    "resumed",
    [
        LowpSpec(precision="fp4"),
        LowpSpec(precision="mxfp4", activation_precision="bf16"),
        LowpSpec(),
    ],
    ids=["activation_mode", "weight_format", "bf16"],
)
def test_a_resume_under_other_numerics_is_refused_before_any_weight_loads(tmp_path, resumed):
    write_lowp_record(_pc(W4A16), str(tmp_path))
    with pytest.raises(ValueError, match=r"trained with lowp_.*and this run sets lowp_"):
        _Host(resumed)._load_from_checkpoint(str(tmp_path))


def test_a_resume_on_the_other_backend_is_refused(tmp_path):
    """Under match the simulated experts quantize their activations to mxfp4, the native ones cast them to fp8."""
    write_lowp_record(_pc(LowpSpec(precision="mxfp4")), str(tmp_path))
    native = LowpSpec(precision="mxfp4", backend="native", apply_dense_mlp=False)
    with pytest.raises(ValueError, match=r"lowp_backend: 'simulated'.*lowp_backend: 'native'"):
        _Host(native)._load_from_checkpoint(str(tmp_path))


EXPERTS_ONLY = LowpSpec(precision="mxfp4", apply_dense_mlp=False)


@pytest.mark.parametrize(
    "resumed",
    [
        LowpSpec(precision="mxfp4"),
        LowpSpec(precision="mxfp4", apply_moe_experts=False),
        LowpSpec(precision="mxfp4", apply_dense_mlp=False, keep_first_blocks=2),
        LowpSpec(precision="mxfp4", apply_dense_mlp=False, keep_last_blocks=2),
    ],
    ids=["dense_too", "dense_only", "keep_first", "keep_last"],
)
def test_a_resume_that_quantizes_other_layers_is_refused(tmp_path, resumed):
    """The same formats over other layers: a run that quantized only the experts, resumed with the dense MLPs as well,
    with them alone, or with bf16 blocks at either end."""
    write_lowp_record(_pc(EXPERTS_ONLY), str(tmp_path))
    with pytest.raises(ValueError, match=r"trained with lowp_(apply|keep)_"):
        _Host(resumed)._load_from_checkpoint(str(tmp_path))


def test_a_resume_under_the_same_numerics_loads(tmp_path):
    write_lowp_record(_pc(W4A16), str(tmp_path))
    with pytest.raises(_LoadedWeights):
        _Host(W4A16)._load_from_checkpoint(str(tmp_path))


def test_a_checkpoint_without_a_record_resumes_as_it_is(tmp_path):
    """A bf16 run's checkpoint, or one saved before the record existed."""
    with pytest.raises(_LoadedWeights):
        _Host(W4A16)._load_from_checkpoint(str(tmp_path))


def test_a_best_model_load_reads_no_record(tmp_path):
    write_lowp_record(_pc(W4A16), str(tmp_path))
    with pytest.raises(_LoadedWeights):
        _Host(LowpSpec())._load_from_checkpoint(str(tmp_path), for_best_model=True)


def test_a_record_missing_a_field_is_refused(tmp_path):
    (tmp_path / LOWP_TRAINING_FILE).write_text(json.dumps({"lowp_precision": "fp4"}))
    with pytest.raises(ValueError, match=r"does not record lowp_precision, lowp_backend, .* at their types"):
        read_lowp_record(str(tmp_path / LOWP_TRAINING_FILE))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("lowp_keep_first_blocks", "2"),
        ("lowp_apply_dense_mlp", 1),
        ("lowp_keep_last_blocks", False),
        ("moe_backend", 1),
    ],
    ids=["int_as_str", "bool_as_int", "int_as_bool", "backend_as_int"],
)
def test_a_record_holding_a_field_at_another_type_is_refused(tmp_path, key, value):
    (tmp_path / LOWP_TRAINING_FILE).write_text(json.dumps({**lowp_record(W4A16, "deepep"), key: value}))
    with pytest.raises(ValueError, match=r"at their types"):
        read_lowp_record(str(tmp_path / LOWP_TRAINING_FILE))


class _ResolvedTheWeights(Exception):
    """Raised where the training script resolves the model's source, before it loads."""


def _prepare_resume(monkeypatch, checkpoint: str, lowp: LowpSpec, moe_backend: str = "deepep") -> None:
    monkeypatch.setattr(run_setup, "resume_checkpoint_from_config", lambda *args, **kwargs: checkpoint)

    def resolved(*args, **kwargs):
        raise _ResolvedTheWeights

    monkeypatch.setattr(run_setup, "resolve_resume_weights_source", resolved)
    run_setup.prepare_distributed_resume(
        SimpleNamespace(), SimpleNamespace(), _pc(lowp, moe_backend), overwrite_output_dir=False
    )


def test_the_training_script_refuses_other_numerics_before_the_model_loads(tmp_path, monkeypatch):
    """An EP, CP or TP resume builds its model from the checkpoint, before the trainer's own check."""
    write_lowp_record(_pc(EXPERTS_ONLY), str(tmp_path))
    with pytest.raises(ValueError, match=r"trained with lowp_apply_dense_mlp: False"):
        _prepare_resume(monkeypatch, str(tmp_path), LowpSpec(precision="mxfp4"))


@pytest.mark.parametrize("recorded", [EXPERTS_ONLY, None], ids=["same_numerics", "unrecorded"])
def test_the_training_script_goes_on_to_the_model_under_the_same_numerics(tmp_path, monkeypatch, recorded):
    if recorded is not None:
        write_lowp_record(_pc(recorded), str(tmp_path))
    with pytest.raises(_ResolvedTheWeights):
        _prepare_resume(monkeypatch, str(tmp_path), EXPERTS_ONLY)


def test_the_record_round_trips(tmp_path):
    assert recorded_lowp(str(tmp_path)) is None
    write_lowp_record(_pc(W4A16), str(tmp_path))
    assert recorded_lowp(str(tmp_path)) == lowp_record(W4A16, "deepep")
    reject_lowp_resume_mismatch(recorded_lowp(str(tmp_path)), _pc(W4A16), str(tmp_path))


NATIVE_FP8 = LowpSpec(precision="fp8", backend="native", backward_precision="fp8", apply_dense_mlp=False)


def test_a_native_resume_on_the_other_expert_backend_is_refused(tmp_path, monkeypatch):
    """DeepGEMM casts activations per 1x128 and weights per 128x128, MoK's MXFP8 kernels both per 1x32: the same lowp_*
    values train another function, so the training script and the trainer both stop the move."""
    write_lowp_record(_pc(NATIVE_FP8, "deepep"), str(tmp_path))
    moved = r"moe_backend: 'deepep', and this run sets moe_backend: 'mok'"
    with pytest.raises(ValueError, match=moved):
        _prepare_resume(monkeypatch, str(tmp_path), NATIVE_FP8, "mok")
    with pytest.raises(ValueError, match=moved):
        _Host(NATIVE_FP8, "mok")._load_from_checkpoint(str(tmp_path))
    with pytest.raises(_LoadedWeights):
        _Host(NATIVE_FP8, "deepep")._load_from_checkpoint(str(tmp_path))


def test_a_simulated_resume_on_the_other_expert_backend_loads(tmp_path):
    """Off the native kernels the expert backend changes no numerics: a dense-only simulated run moves freely."""
    dense_only = LowpSpec(precision="mxfp4", apply_moe_experts=False)
    write_lowp_record(_pc(dense_only, "deepep"), str(tmp_path))
    with pytest.raises(_LoadedWeights):
        _Host(dense_only, "mok")._load_from_checkpoint(str(tmp_path))


@pytest.mark.parametrize("recorded", [W4A16, None], ids=["recorded", "unrecorded"])
def test_the_export_manifest_names_the_activation_operand(tmp_path, recorded):
    source = _write(tmp_path / "src", _weights())
    if recorded is not None:
        write_lowp_record(_pc(recorded), source)
    quantize_checkpoint(source, str(tmp_path / "out"), "nvfp4", export_format="block_scaled")
    with open(tmp_path / "out" / "quantization_config.json") as handle:
        manifest = json.load(handle)
    if recorded is None:
        assert manifest["scope"]["activation_precision"] is None
        assert "records no lowp_activation_precision" in manifest["note"]
    else:
        assert manifest["scope"]["activation_precision"] == "bf16"
        assert "lowp_activation_precision 'bf16'" in manifest["note"]


EXPERTS_ONLY = LowpSpec(precision="mxfp4", apply_dense_mlp=False)


@pytest.mark.parametrize(
    ("recorded", "flags", "match"),
    [
        (EXPERTS_ONLY, {}, r"lowp_apply_dense_mlp=True, .* Pass --no-lowp_apply_dense_mlp\."),
        (LowpSpec(precision="mxfp4", apply_moe_experts=False), {}, r"Pass --no-lowp_apply_moe_experts\."),
        (LowpSpec(precision="mxfp4"), {"apply_dense_mlp": False}, r"Pass --lowp_apply_dense_mlp\."),
        (
            LowpSpec(precision="mxfp4", keep_first_blocks=1, keep_last_blocks=1),
            {"keep_first_blocks": 0},
            r"lowp_keep_first_blocks=0, lowp_keep_last_blocks=0, .* Pass --lowp_keep_first_blocks 1 "
            r"--lowp_keep_last_blocks 1\.",
        ),
    ],
    ids=["dense-added", "experts-added", "dense-dropped", "keep-window"],
)
def test_an_export_off_the_recorded_scope_is_refused_before_any_write(tmp_path, recorded, flags, match):
    """At its default flags an export of an experts-only run quantized the dense MLPs too, under a manifest naming the
    default scope beside a record that says otherwise."""
    source = _write(tmp_path / "src", _weights())
    write_lowp_record(_pc(recorded), source)
    with pytest.raises(ValueError, match=match):
        quantize_checkpoint(source, str(tmp_path / "out"), "mxfp4", export_format="block_scaled", **flags)
    assert not (tmp_path / "out").exists()


def test_an_export_at_the_recorded_scope_names_it_and_the_backend(tmp_path):
    source = _write(tmp_path / "src", _weights())
    write_lowp_record(_pc(EXPERTS_ONLY), source)
    quantize_checkpoint(source, str(tmp_path / "out"), "mxfp4", export_format="block_scaled", apply_dense_mlp=False)
    with open(tmp_path / "out" / "quantization_config.json") as handle:
        manifest = json.load(handle)
    assert manifest["scope"]["apply_dense_mlp"] is False
    assert manifest["scope"]["backend"] == "simulated" and manifest["scope"]["activation_precision"] == "match"
    assert manifest["scope"]["moe_backend"] == "deepep"
    assert not any(".mlp.gate_proj" in name for name in manifest["quantized_weights"]), "dense MLPs stay bf16"
    assert any(".experts." in name for name in manifest["quantized_weights"])


def test_a_source_without_a_record_exports_at_the_flags_given(tmp_path):
    source = _write(tmp_path / "src", _weights())
    quantize_checkpoint(source, str(tmp_path / "out"), "mxfp4", export_format="block_scaled", apply_dense_mlp=False)
    with open(tmp_path / "out" / "quantization_config.json") as handle:
        scope = json.load(handle)["scope"]
    assert scope["backend"] is None and scope["moe_backend"] is None


@pytest.mark.parametrize("moe_backend", ["deepep", "mok"])
def test_a_native_export_names_whose_kernel_cast_the_activations(tmp_path, moe_backend):
    """Under native ``match`` the activations took the kernel's own cast, DeepGEMM's fp8 1x128 or MoK's MXFP8 1x32, and
    ``backend: native`` alone does not say which."""
    source = _write(tmp_path / "src", _weights())
    write_lowp_record(_pc(LowpSpec(precision="mxfp8", backend="native", apply_dense_mlp=False), moe_backend), source)
    quantize_checkpoint(source, str(tmp_path / "out"), "mxfp8", export_format="block_scaled", apply_dense_mlp=False)
    with open(tmp_path / "out" / "quantization_config.json") as handle:
        scope = json.load(handle)["scope"]
    assert (scope["backend"], scope["moe_backend"]) == ("native", moe_backend)


def test_a_malformed_record_stops_the_export_before_any_write(tmp_path):
    source = _write(tmp_path / "src", _weights())
    (tmp_path / "src" / LOWP_TRAINING_FILE).write_text(json.dumps({"lowp_precision": "fp4"}))
    with pytest.raises(ValueError, match=r"does not record"):
        quantize_checkpoint(source, str(tmp_path / "out"), "nvfp4", export_format="block_scaled")
    assert not (tmp_path / "out").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
