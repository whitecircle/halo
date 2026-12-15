"""The calibration directory ``scripts/after_training/calibrate_lowp.py`` writes: per-module input statistics with the
nvfp4 input scales derived from them, and the manifest naming the rows, scope and loss they came from. An export
reads the scales back per checkpoint module (:func:`calibrated_input_scales`)."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from halo.checkpoint.atomic import save_safetensors_file, staged_file
from halo.checkpoint.format import SAFETENSORS_METADATA
from halo.kernels.lowp.calibration import measured_groups, stored_input_global_scale
from halo.models.moe.family_specs import experts_container_attrs, per_expert_layouts

CALIBRATION_MANIFEST_FILE = "lowp_calibration.json"
CALIBRATION_STATISTICS_FILE = "lowp_calibration.safetensors"
# Bumped when a key or a manifest field changes meaning, so a reader refuses a file it would misread.
CALIBRATION_VERSION = 1
INPUT_AMAX_SUFFIX = ".input_amax"
INPUT_TOKENS_SUFFIX = ".input_tokens"
# The statistics file's metadata key naming the pass that wrote it, matched against the manifest's ``generation``.
GENERATION_METADATA_KEY = "lowp_calibration_generation"
DENSE_SITE = "dense"
EXPERTS_SITE = "experts"
# The key compressed-tensors' W4A4 nvfp4 schemes load a module's static input scale from, beside its weight, and the
# statistics file's suffix for the same value per site.
INPUT_GLOBAL_SCALE_KEY = "input_global_scale"
INPUT_GLOBAL_SCALE_SUFFIX = f".{INPUT_GLOBAL_SCALE_KEY}"
# What an EP layer names its grouped projections, by position in a per-expert layout (gate, up, down): the pass names
# its sites by the layer's own weights, and every layout an export can read holds these names (Nemotron-H's gateless
# up_proj and down_proj at positions 1 and 2). A layer storing its GLU fused observes gate and up as one, since both
# read the same input. GPT-OSS's grouped *_gmm sites never meet an export, which refuses its fused banks.
_EP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_EP_FUSED_GLU = "gate_up_proj"
# The scope fields a pass records, which an export restates.
SCOPE_FIELDS = ("apply_dense_mlp", "apply_moe_experts", "keep_first_blocks", "keep_last_blocks")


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
    generation: str | None = None,
) -> None:
    """``manifest`` and, for a pass that observed, the statistics of ``sites`` (``tensors`` if derived already); a
    scoring-only pass writes the manifest alone, with no ``sites`` entry. Every scale is derived before either file
    exists, so a refused site leaves no directory an export could read. Each file is published whole, and both carry
    one ``generation``, so a reader refuses statistics beside the manifest of another pass; a pass whose ranks wrote
    GPTQ codes first passes the ``generation`` those carry."""
    generation = generation or uuid.uuid4().hex
    record = {"version": CALIBRATION_VERSION, "generation": generation, **manifest}
    if sites is not None:
        if tensors is None:
            tensors = calibration_tensors(sites)
        record["sites"] = {site.name: site.describe() for site in sites}
    os.makedirs(output_dir, exist_ok=True)
    if tensors is not None:
        with staged_file(output_dir, CALIBRATION_STATISTICS_FILE) as staged:
            save_safetensors_file(
                tensors, staged, metadata={**SAFETENSORS_METADATA, GENERATION_METADATA_KEY: generation}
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
        generation = (f.metadata() or {}).get(GENERATION_METADATA_KEY)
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


def expert_site_position(module: str, sites: dict, loaded: str) -> tuple[str | None, int, int]:
    """``(site, expert index, position)`` of an expert's projection ``<layer>.<experts>.<i>.<proj>``: the grouped
    projection at the same position of the per-expert layout (gate, up, down), which a fused ``gate_up_proj`` site holds
    for gate and up both, of the EP layer that holds the bank ``loaded`` names (the module's loaded name,
    ``<layer>.<experts>.<bank>``). ``(None, 0, 0)`` for any other module."""
    containers = "|".join(re.escape(attr) for attr in experts_container_attrs())
    match = re.fullmatch(rf"(?P<layer>.+)\.(?:{containers})\.(?P<index>\d+)\.(?P<proj>[^.]+)", module)
    if match is None:
        return None, 0, 0
    layout = next((keys for keys in per_expert_layouts() if match["proj"] in keys), None)
    if layout is None:
        return None, 0, 0
    bank = re.match(rf"(?P<layer>.+)\.(?:{containers})(?:\.|$)", loaded)
    layer = match["layer"] if bank is None else bank["layer"]
    position = layout.index(match["proj"])
    fused = f"{layer}.{_EP_FUSED_GLU}"
    site = fused if position < 2 and fused in sites else f"{layer}.{_EP_PROJECTIONS[position]}"
    return site, int(match["index"]), position


def _expert_site(module: str, sites: dict, loaded: str) -> tuple[str | None, int]:
    """``(site, expert index)`` an expert's projection reads its input scale from (:func:`expert_site_position`)."""
    site, index, _position = expert_site_position(module, sites, loaded)
    return site, index


@dataclass(frozen=True)
class SiteRead:
    """Where a module reads what a pass wrote for it: the ``site``, the expert ``index`` there (0 for a dense site), its
    ``position`` in the per-expert layout (gate, up, down), and whether ``--include`` or ``--exclude`` left it out."""

    site: str
    index: int
    position: int
    left_out: bool


def read_sites(
    sites: Mapping[str, dict],
    modules: Sequence[str],
    *,
    left_out: Sequence[str],
    loaded_names: Mapping[str, str],
    calibration_dir: str,
    holds: str,
    verb: str,
) -> dict[str, SiteRead]:
    """``{module: its SiteRead}`` for each of ``modules`` and ``left_out`` whose site the pass ``calibration_dir``
    wrote, ``sites`` its manifest's sites, looked up under ``loaded_names`` (the name each module loads into, its own
    where absent). A dense module reads the site of that name, an expert's projection the site of the EP layer its bank
    loads into, at its expert index. A left-out module counts as reading its site; one no site of its kind covers is
    skipped, and a left-out expert past its site's count still counts, so it reaches the miscount. Refused, naming what
    the pass ``holds`` and how it ``verb`` them: a module of ``modules`` no site of its kind covers or past its site's
    count, a site no module reads, and an expert site counting other experts than the checkpoint holds."""
    reads: dict[str, SiteRead] = {}
    uncovered: list[str] = []
    read_by_site: dict[str, set[int]] = {}
    skipped = set(left_out)
    for module in [*modules, *left_out]:
        loaded = loaded_names.get(module, module)
        site, index, position = expert_site_position(module, sites, loaded)
        kind = EXPERTS_SITE if site is not None else DENSE_SITE
        site = loaded if site is None else site
        if sites.get(site, {}).get("kind") != kind:
            if module not in skipped:
                uncovered.append(module)
            continue
        read_by_site.setdefault(site, set()).add(index)
        if index >= sites[site]["groups"]:
            if module not in skipped:
                uncovered.append(module)
            continue
        reads[module] = SiteRead(site, index, position, module in skipped)
    if uncovered:
        raise ValueError(
            f"{len(uncovered)} module(s) this export quantizes have no {holds} in {calibration_dir} (first few: "
            f"{uncovered[:4]}). The pass {verb} other modules: calibrate the checkpoint this export reads, under its "
            f"scope."
        )
    unread = sorted(set(sites) - set(read_by_site))
    if unread:
        raise ValueError(
            f"{calibration_dir} holds {holds} for {len(unread)} site(s) no module of this export reads (first few: "
            f"{unread[:4]}): the pass {verb} another model or another scope than this export quantizes."
        )
    miscounted = sorted(
        site
        for site, read in read_by_site.items()
        if sites[site]["kind"] == EXPERTS_SITE and read != set(range(sites[site]["groups"]))
    )
    if miscounted:
        site = miscounted[0]
        raise ValueError(
            f"{calibration_dir} counts {sites[site]['groups']} experts at {site!r}, and the checkpoint holds "
            f"{len(read_by_site[site])} there: the {holds} come from another model."
        )
    return reads


def calibrated_input_scales(
    calibration_dir: str,
    modules: list[str],
    *,
    fmt: str,
    scope: dict,
    loaded_names: Mapping[str, str] | None = None,
    left_out: Sequence[str] = (),
) -> tuple[dict[str, torch.Tensor], dict]:
    """``({module: its input_global_scale, shape [1]}, provenance)`` for each of ``modules``, the checkpoint modules an
    export quantizes, from the pass ``calibration_dir`` records, which names its sites by the loaded model:
    ``loaded_names[module]`` is the name a module loads into, its own where absent (DeepSeek-V4 stores
    ``ffn.shared_experts.w1`` and loads ``mlp.shared_experts.gate_proj``). A dense module reads the site of that name.
    An expert's projection reads the site of the EP layer its bank loads into, at its expert index, gate and up the
    same value when the layer observed them as one. ``left_out`` are modules the scope covers that ``--include`` or
    ``--exclude`` keep in high precision: the sites they would read count as read, and they get no scale. Refused before
    anything is written: a pass that observed another format or another ``lowp_*`` scope, a module no site of its kind
    covers, a site no module reads, and an expert site counting other experts than the checkpoint holds
    (:func:`read_sites`)."""
    manifest, tensors = read_calibration(calibration_dir)
    if manifest.get("format") != fmt:
        raise ValueError(
            f"{calibration_dir} holds input statistics of a {manifest.get('format')!r} pass, and this export writes "
            f"{fmt}. Calibrate under the lowp_precision whose format the export writes."
        )
    recorded = {name: manifest["scope"].get(name) for name in SCOPE_FIELDS}
    restated = {name: scope[name] for name in SCOPE_FIELDS}
    if recorded != restated:
        raise ValueError(
            f"{calibration_dir} was measured under the lowp_* scope {recorded}, and this export quantizes under "
            f"{restated}: the modules each one quantizes differ. Pass the scope the calibration pass ran with."
        )
    reads = read_sites(
        manifest["sites"],
        modules,
        left_out=left_out,
        loaded_names=loaded_names or {},
        calibration_dir=calibration_dir,
        holds="input statistics",
        verb="observed",
    )
    scales = {
        module: tensors[f"{read.site}{INPUT_GLOBAL_SCALE_SUFFIX}"][read.index].reshape(1).float().clone()
        for module, read in reads.items()
        if not read.left_out
    }
    rows = manifest["rows"]
    provenance = {
        "dir": calibration_dir,
        "model": manifest["model"],
        "rows": rows["count"],
        "seed": rows["seed"],
        "tokens": rows["tokens"],
        "fingerprint": rows["fingerprint"],
        "eval_loss": manifest["eval_loss"],
    }
    return scales, provenance
