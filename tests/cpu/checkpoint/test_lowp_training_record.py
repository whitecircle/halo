"""``lowp_training.json``: every save of a low-precision run records ``lowp_precision`` and
``lowp_activation_precision``. A resume under other values is refused before any weight loads, a bf16 run writes
nothing, and the export's manifest names the activation operand the weights were trained against."""

import json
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
from halo.kernels.lowp.spec import LowpSpec
from halo.trainers.loop.checkpointing import CheckpointingMixin
from tests.cpu.checkpoint.test_lowp_export_compressed_tensors import _weights, _write

W4A16 = LowpSpec(precision="fp4", activation_precision="bf16")


class _LoadedWeights(Exception):
    """Raised where a resume would start reading weights."""


class _Host(CheckpointingMixin):
    """A trainer's save and resume hooks over no model weights."""

    def __init__(self, lowp: LowpSpec):
        self.parallelism_config = SimpleNamespace(lowp=lowp, is_pp_mode=False)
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
            "lowp_activation_precision": "bf16",
            "lowp_backend": "simulated",
        }


def test_a_bf16_save_records_nothing(tmp_path):
    _Host(LowpSpec()).save_model(str(tmp_path))
    assert not (tmp_path / LOWP_TRAINING_FILE).exists()


def test_a_bf16_save_removes_the_record_of_an_earlier_save(tmp_path):
    """Its weights replaced the ones the record describes, and a bf16 resume of them must not be refused."""
    write_lowp_record(W4A16, str(tmp_path))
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
    write_lowp_record(W4A16, str(tmp_path))
    with pytest.raises(ValueError, match=r"trained with lowp_.*and this run sets lowp_"):
        _Host(resumed)._load_from_checkpoint(str(tmp_path))


def test_a_resume_on_the_other_backend_is_refused(tmp_path):
    """Under match the simulated experts quantize their activations to mxfp4, the native ones cast them to fp8."""
    write_lowp_record(LowpSpec(precision="mxfp4"), str(tmp_path))
    native = LowpSpec(precision="mxfp4", backend="native", apply_dense_mlp=False)
    with pytest.raises(ValueError, match=r"lowp_backend: 'simulated'.*lowp_backend: 'native'"):
        _Host(native)._load_from_checkpoint(str(tmp_path))


def test_a_resume_under_the_same_numerics_loads(tmp_path):
    write_lowp_record(W4A16, str(tmp_path))
    with pytest.raises(_LoadedWeights):
        _Host(W4A16)._load_from_checkpoint(str(tmp_path))


def test_a_checkpoint_without_a_record_resumes_as_it_is(tmp_path):
    """A bf16 run's checkpoint, or one saved before the record existed."""
    with pytest.raises(_LoadedWeights):
        _Host(W4A16)._load_from_checkpoint(str(tmp_path))


def test_a_best_model_load_reads_no_record(tmp_path):
    write_lowp_record(W4A16, str(tmp_path))
    with pytest.raises(_LoadedWeights):
        _Host(LowpSpec())._load_from_checkpoint(str(tmp_path), for_best_model=True)


def test_a_record_missing_a_field_is_refused(tmp_path):
    (tmp_path / LOWP_TRAINING_FILE).write_text(json.dumps({"lowp_precision": "fp4"}))
    with pytest.raises(ValueError, match=r"does not record lowp_precision, lowp_activation_precision, lowp_backend"):
        read_lowp_record(str(tmp_path / LOWP_TRAINING_FILE))


def test_the_record_round_trips(tmp_path):
    assert recorded_lowp(str(tmp_path)) is None
    write_lowp_record(W4A16, str(tmp_path))
    assert recorded_lowp(str(tmp_path)) == lowp_record(W4A16)
    reject_lowp_resume_mismatch(recorded_lowp(str(tmp_path)), W4A16, str(tmp_path))


@pytest.mark.parametrize("recorded", [W4A16, None], ids=["recorded", "unrecorded"])
def test_the_export_manifest_names_the_activation_operand(tmp_path, recorded):
    source = _write(tmp_path / "src", _weights())
    if recorded is not None:
        write_lowp_record(recorded, source)
    quantize_checkpoint(source, str(tmp_path / "out"), "nvfp4", export_format="block_scaled")
    with open(tmp_path / "out" / "quantization_config.json") as handle:
        manifest = json.load(handle)
    if recorded is None:
        assert manifest["scope"]["activation_precision"] is None
        assert "records no lowp_activation_precision" in manifest["note"]
    else:
        assert manifest["scope"]["activation_precision"] == "bf16"
        assert "lowp_activation_precision 'bf16'" in manifest["note"]


def test_a_malformed_record_stops_the_export_before_any_write(tmp_path):
    source = _write(tmp_path / "src", _weights())
    (tmp_path / "src" / LOWP_TRAINING_FILE).write_text(json.dumps({"lowp_precision": "fp4"}))
    with pytest.raises(ValueError, match=r"does not record"):
        quantize_checkpoint(source, str(tmp_path / "out"), "nvfp4", export_format="block_scaled")
    assert not (tmp_path / "out").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
