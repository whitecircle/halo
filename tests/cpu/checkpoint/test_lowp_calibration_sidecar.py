"""halo/checkpoint/tools/lowp_calibration.py: the calibration directory round-trips, a refused site leaves no file, and
a reader refuses a directory it would misread."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from halo.checkpoint.tools.lowp_calibration import (
    CALIBRATION_MANIFEST_FILE,
    CALIBRATION_STATISTICS_FILE,
    CALIBRATION_VERSION,
    DENSE_SITE,
    EXPERTS_SITE,
    INPUT_AMAX_SUFFIX,
    INPUT_GLOBAL_SCALE_SUFFIX,
    INPUT_TOKENS_SUFFIX,
    CalibrationSite,
    read_calibration,
    read_calibration_manifest,
    write_calibration,
)
from halo.kernels.lowp.quantization import nvfp4_global_scale

MANIFEST = {"lowp_precision": "fp4", "format": "nvfp4", "eval_loss": 1.5, "rows": {"count": 4, "fingerprint": "ab"}}


def _sites() -> list[CalibrationSite]:
    return [
        CalibrationSite("model.layers.0.mlp.gate_proj", DENSE_SITE, torch.tensor([7.5]), torch.tensor([120])),
        CalibrationSite(
            "model.layers.1.mlp.down_proj",
            EXPERTS_SITE,
            torch.tensor([2.0, 0.0, 90.0, 11.0]),
            torch.tensor([30, 0, 50, 40]),
        ),
    ]


def test_a_pass_round_trips_with_its_scales(tmp_path):
    write_calibration(str(tmp_path), MANIFEST, _sites())
    manifest, tensors = read_calibration(str(tmp_path))
    assert manifest == {
        "version": CALIBRATION_VERSION,
        **MANIFEST,
        "sites": {
            "model.layers.0.mlp.gate_proj": {"kind": DENSE_SITE, "groups": 1, "unreached": 0},
            "model.layers.1.mlp.down_proj": {"kind": EXPERTS_SITE, "groups": 4, "unreached": 1},
        },
    }
    assert len(tensors) == 6
    expert = "model.layers.1.mlp.down_proj"
    assert tensors[f"{expert}{INPUT_AMAX_SUFFIX}"].tolist() == [2.0, 0.0, 90.0, 11.0]
    assert tensors[f"{expert}{INPUT_TOKENS_SUFFIX}"].tolist() == [30, 0, 50, 40]
    assert tensors[f"{expert}{INPUT_TOKENS_SUFFIX}"].dtype == torch.int64
    # Each expert's own scale, the unreached one the layer's largest abs-max.
    want = nvfp4_global_scale(torch.tensor([2.0, 90.0, 90.0, 11.0])).reciprocal()
    assert torch.equal(tensors[f"{expert}{INPUT_GLOBAL_SCALE_SUFFIX}"], want)
    dense = tensors[f"model.layers.0.mlp.gate_proj{INPUT_GLOBAL_SCALE_SUFFIX}"]
    assert torch.equal(dense, nvfp4_global_scale(torch.tensor([7.5])).reciprocal())


def test_a_scoring_only_pass_writes_the_manifest_alone(tmp_path):
    write_calibration(str(tmp_path), {**MANIFEST, "lowp_precision": "bf16", "format": None}, None)
    assert not (tmp_path / CALIBRATION_STATISTICS_FILE).exists()
    manifest = read_calibration_manifest(str(tmp_path))
    assert "sites" not in manifest and manifest["eval_loss"] == 1.5
    with pytest.raises(ValueError, match="scoring-only pass"):
        read_calibration(str(tmp_path))


def test_a_refused_site_leaves_no_file(tmp_path):
    """The scales are derived before either file is written, so no export can read half a pass."""
    sites = [*_sites(), CalibrationSite("model.layers.2.mlp.up_proj", EXPERTS_SITE, torch.zeros(4), torch.zeros(4))]
    target = tmp_path / "calibration"
    with pytest.raises(ValueError, match="No calibration row reached 'model.layers.2.mlp.up_proj'"):
        write_calibration(str(target), MANIFEST, sites)
    assert not target.exists()


def test_a_directory_without_a_manifest_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match=CALIBRATION_MANIFEST_FILE):
        read_calibration_manifest(str(tmp_path))


def test_another_version_is_refused(tmp_path):
    write_calibration(str(tmp_path), MANIFEST, _sites())
    path = tmp_path / CALIBRATION_MANIFEST_FILE
    path.write_text(json.dumps({**json.loads(path.read_text()), "version": CALIBRATION_VERSION + 1}))
    with pytest.raises(ValueError, match="calibration version"):
        read_calibration(str(tmp_path))


@pytest.mark.parametrize("change", ("drop", "add"))
def test_statistics_that_do_not_match_the_manifest_are_refused(tmp_path, change):
    write_calibration(str(tmp_path), MANIFEST, _sites())
    path = tmp_path / CALIBRATION_STATISTICS_FILE
    tensors = load_file(path)
    if change == "drop":
        del tensors[f"model.layers.0.mlp.gate_proj{INPUT_GLOBAL_SCALE_SUFFIX}"]
    else:
        tensors[f"model.layers.9.mlp.gate_proj{INPUT_AMAX_SUFFIX}"] = torch.ones(1)
    save_file(tensors, path)
    with pytest.raises(ValueError, match="does not hold the sites its manifest names"):
        read_calibration(str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
