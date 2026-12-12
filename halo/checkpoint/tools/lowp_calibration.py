"""The calibration directory ``scripts/after_training/calibrate_lowp.py`` writes: per-module input statistics with the
nvfp4 input scales derived from them, and the manifest naming the rows, scope and loss they came from."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from halo.checkpoint.atomic import save_safetensors_file, staged_file
from halo.checkpoint.format import SAFETENSORS_METADATA
from halo.kernels.lowp.calibration import measured_groups, stored_input_global_scale

CALIBRATION_MANIFEST_FILE = "lowp_calibration.json"
CALIBRATION_STATISTICS_FILE = "lowp_calibration.safetensors"
# Bumped when a key or a manifest field changes meaning, so a reader refuses a file it would misread.
CALIBRATION_VERSION = 1
INPUT_AMAX_SUFFIX = ".input_amax"
INPUT_TOKENS_SUFFIX = ".input_tokens"
INPUT_GLOBAL_SCALE_SUFFIX = ".input_global_scale"
# The statistics file's metadata key naming the pass that wrote it, matched against the manifest's ``generation``.
_GENERATION_METADATA_KEY = "lowp_calibration_generation"
DENSE_SITE = "dense"
EXPERTS_SITE = "experts"


@dataclass(frozen=True)
class CalibrationSite:
    """One quantized GEMM's input over the whole pass. A dense linear is one group, named by its module. An EP layer's
    projection is one group per expert of the layer, in global expert order, named ``<layer>.<weight_attr>``."""

    name: str
    kind: str
    amax: torch.Tensor
    tokens: torch.Tensor

    def describe(self) -> dict:
        """``unreached`` counts the groups that take the site's largest scale: no row, or only zero inputs."""
        unreached = int((~measured_groups(self.amax, self.tokens)).sum())
        return {"kind": self.kind, "groups": self.amax.numel(), "unreached": unreached}


def calibration_tensors(sites: list[CalibrationSite]) -> dict[str, torch.Tensor]:
    """What the statistics file holds per site: the abs-max and token count each group received, and the
    ``input_global_scale`` :func:`stored_input_global_scale` derives from them."""
    tensors: dict[str, torch.Tensor] = {}
    for site in sites:
        tensors[f"{site.name}{INPUT_AMAX_SUFFIX}"] = site.amax.float().cpu().contiguous()
        tensors[f"{site.name}{INPUT_TOKENS_SUFFIX}"] = site.tokens.to(torch.int64).cpu().contiguous()
        tensors[f"{site.name}{INPUT_GLOBAL_SCALE_SUFFIX}"] = stored_input_global_scale(
            site.name, site.amax, site.tokens
        )
    return tensors


def write_calibration(
    output_dir: str,
    manifest: dict,
    sites: list[CalibrationSite] | None,
    tensors: dict[str, torch.Tensor] | None = None,
) -> None:
    """``manifest`` and, for a pass that observed, the statistics of ``sites`` (``tensors`` if derived already); a
    scoring-only pass writes the manifest alone, with no ``sites`` entry. Every scale is derived before either file
    exists, so a refused site leaves no directory an export could read. Each file is published whole, and both carry
    one ``generation``, so a reader refuses statistics beside the manifest of another pass."""
    generation = uuid.uuid4().hex
    record = {"version": CALIBRATION_VERSION, "generation": generation, **manifest}
    if sites is not None:
        if tensors is None:
            tensors = calibration_tensors(sites)
        record["sites"] = {site.name: site.describe() for site in sites}
    os.makedirs(output_dir, exist_ok=True)
    if tensors is not None:
        with staged_file(output_dir, CALIBRATION_STATISTICS_FILE) as staged:
            save_safetensors_file(
                tensors, staged, metadata={**SAFETENSORS_METADATA, _GENERATION_METADATA_KEY: generation}
            )
    with staged_file(output_dir, CALIBRATION_MANIFEST_FILE) as staged, open(staged, "w") as f:
        json.dump(record, f, indent=2)


def read_calibration_manifest(calibration_dir: str) -> dict:
    path = os.path.join(calibration_dir, CALIBRATION_MANIFEST_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{calibration_dir} holds no {CALIBRATION_MANIFEST_FILE}: it is not a directory "
            f"scripts/after_training/calibrate_lowp.py wrote."
        )
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("version") != CALIBRATION_VERSION:
        raise ValueError(
            f"{path} is calibration version {manifest.get('version')!r}; this Halo reads version "
            f"{CALIBRATION_VERSION}. Rerun calibrate_lowp.py."
        )
    return manifest


def read_calibration(calibration_dir: str) -> tuple[dict, dict[str, torch.Tensor]]:
    """``(manifest, tensors)`` of a pass that observed, the tensors checked against the manifest's sites: a file
    holding a site the manifest does not name, or missing one of a named site's three tensors, raises."""
    manifest = read_calibration_manifest(calibration_dir)
    path = os.path.join(calibration_dir, CALIBRATION_STATISTICS_FILE)
    if "sites" not in manifest or not os.path.isfile(path):
        raise ValueError(
            f"{calibration_dir} records a scoring-only pass (lowp_precision {manifest.get('lowp_precision')!r}): it "
            f"holds a loss and no input statistics. Calibrate under lowp_precision: fp4."
        )
    with safe_open(path, framework="pt") as f:
        generation = (f.metadata() or {}).get(_GENERATION_METADATA_KEY)
    if generation != manifest["generation"]:
        raise ValueError(
            f"{path} was written by another calibration pass than {CALIBRATION_MANIFEST_FILE} beside it (generation "
            f"{generation!r} against {manifest['generation']!r}): a pass stopped between its two files. Rerun "
            f"calibrate_lowp.py into this directory."
        )
    tensors = load_file(path)
    suffixes = (INPUT_AMAX_SUFFIX, INPUT_TOKENS_SUFFIX, INPUT_GLOBAL_SCALE_SUFFIX)
    expected = {f"{name}{suffix}" for name in manifest["sites"] for suffix in suffixes}
    if set(tensors) != expected:
        missing, extra = sorted(expected - set(tensors)), sorted(set(tensors) - expected)
        raise ValueError(
            f"{path} does not hold the sites its manifest names: missing {missing[:4]}, unnamed {extra[:4]}. The "
            f"two files were not written together."
        )
    return manifest, tensors
