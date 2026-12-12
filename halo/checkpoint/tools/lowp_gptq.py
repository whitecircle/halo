"""The GPTQ codes a calibration pass writes per rank under ``lowp_gptq/`` and an export reads back
(``quantize_to_lowp.py --rounding gptq``): per site its packed codes, block scales, nvfp4 global scale, expert indices
and ``|w|`` sums. The layout is in agent-docs/optimization/low-precision-moe-kernels.md (GPTQ rounding)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
from safetensors import safe_open

from halo.checkpoint.atomic import save_safetensors_file, staged_file
from halo.checkpoint.format import SAFETENSORS_METADATA
from halo.checkpoint.tools.lowp_calibration import (
    DENSE_SITE,
    EXPERTS_SITE,
    GENERATION_METADATA_KEY,
    SCOPE_FIELDS,
    expert_site_position,
    read_calibration_manifest,
)
from halo.kernels.lowp.gptq import GPTQ_FORMATS
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor

GPTQ_DIRECTORY = "lowp_gptq"
PACKED_SUFFIX = ".weight_packed"
SCALE_SUFFIX = ".weight_scale"
GLOBAL_SCALE_SUFFIX = ".weight_global_scale"
EXPERTS_SUFFIX = ".experts"
ABS_SUM_SUFFIX = ".weight_abs_sum"
# Relative gap between the pass's and the export's |w| sums that still names the same weight: both sum the same values
# in fp64, in another order.
_ABS_SUM_RTOL = 1e-9


def gptq_rank_file(rank: int, world_size: int) -> str:
    """The file rank ``rank`` of ``world_size`` writes, relative to the calibration directory."""
    return f"{GPTQ_DIRECTORY}/rank-{rank:05d}-of-{world_size:05d}.safetensors"


def weight_abs_sum(weight: torch.Tensor) -> torch.Tensor:
    """``sum |w|`` in fp64 over all but the leading axis: the fingerprint a site stores per expert and partition."""
    return weight.double().abs().flatten(1).sum(1)


def write_gptq_rank_file(output_dir: str, rank: int, world_size: int, tensors: dict, generation: str) -> str:
    """Publish this rank's codes whole, tagged with the pass's ``generation``; returns its relative path."""
    relative = gptq_rank_file(rank, world_size)
    directory = os.path.join(output_dir, os.path.dirname(relative))
    os.makedirs(directory, exist_ok=True)
    with staged_file(directory, os.path.basename(relative)) as staged:
        save_safetensors_file(
            {key: value.cpu().contiguous() for key, value in tensors.items()},
            str(staged),
            metadata={**SAFETENSORS_METADATA, GENERATION_METADATA_KEY: generation},
        )
    return relative


@dataclass(frozen=True)
class _Entry:
    """Where a module's codes live: the file, the site, the expert's position in that file's site tensors, its rows
    and the partition they make up."""

    file: str
    site: str
    position: int
    rows: slice
    partition: int


@dataclass
class GptqWeights:
    """The codes a GPTQ pass holds for the modules an export quantizes: :meth:`tensor` reads one module's
    :class:`BlockScaledTensor` on demand, ``starved`` names the modules that keep round-to-nearest."""

    fmt: str
    entries: dict[str, _Entry]
    starved: frozenset[str]
    provenance: dict
    _handles: dict = field(default_factory=dict, repr=False)

    def _read(self, entry: _Entry, suffix: str) -> torch.Tensor:
        if entry.file not in self._handles:
            self._handles[entry.file] = safe_open(entry.file, framework="pt")
        return self._handles[entry.file].get_slice(f"{entry.site}{suffix}")[entry.position : entry.position + 1][0]

    def tensor(self, module: str, weight: torch.Tensor) -> BlockScaledTensor:
        """``module``'s rounding, after checking it was computed from ``weight``, the compute-dtype copy the export
        would quantize."""
        entry = self.entries[module]
        recorded = self._read(entry, ABS_SUM_SUFFIX)[entry.partition]
        actual = weight.double().abs().sum().cpu()
        if not torch.isclose(actual, recorded, rtol=_ABS_SUM_RTOL, atol=0.0):
            raise ValueError(
                f"{module!r}: the GPTQ codes in {self.provenance['dir']} were rounded from other weights (sum |w| "
                f"{recorded.item():.9e} against this checkpoint's {actual.item():.9e}). Calibrate the checkpoint this "
                f"export reads."
            )
        global_scale = None
        if self.fmt == "nvfp4":
            global_scale = self._read(entry, GLOBAL_SCALE_SUFFIX).reshape(()).float().clone()
        return BlockScaledTensor(
            self._read(entry, PACKED_SUFFIX)[entry.rows].contiguous(),
            self._read(entry, SCALE_SUFFIX)[entry.rows].contiguous(),
            FORMAT_BLOCK_SIZE[self.fmt],
            axis=1,
            packed=True,
            pow2_scale=self.fmt == "mxfp4",
            global_scale=global_scale,
        )


def _read_gptq_manifest(calibration_dir: str) -> dict:
    manifest = read_calibration_manifest(calibration_dir)
    if "gptq" not in manifest:
        raise ValueError(
            f"{calibration_dir} records a pass without GPTQ (lowp_precision {manifest.get('lowp_precision')!r}): it holds "
            f"no codes. Calibrate under lowp_precision: bf16 with calibration_gptq_format."
        )
    return manifest


def _site_index(calibration_dir: str, manifest: dict) -> dict[tuple[str, int], tuple[str, int]]:
    """``{(site, expert): (file, position)}`` over every rank file, each checked against the manifest's generation and
    sites."""
    sites = manifest["gptq"]["sites"]
    index: dict[tuple[str, int], tuple[str, int]] = {}
    for relative in manifest["gptq"]["files"]:
        path = os.path.join(calibration_dir, relative)
        if not os.path.isfile(path):
            raise ValueError(
                f"{calibration_dir} is missing {relative}, which its manifest lists: a rank's codes were not written or "
                f"were moved. Rerun calibrate_lowp.py into this directory."
            )
        with safe_open(path, framework="pt") as f:
            generation = (f.metadata() or {}).get(GENERATION_METADATA_KEY)
            if generation != manifest["generation"]:
                raise ValueError(
                    f"{path} was written by another calibration pass than the manifest beside it (generation "
                    f"{generation!r} against {manifest['generation']!r}). Rerun calibrate_lowp.py into this directory."
                )
            for key in f.keys():  # noqa: SIM118 - safe_open is no mapping
                if not key.endswith(EXPERTS_SUFFIX):
                    continue
                site = key.removesuffix(EXPERTS_SUFFIX)
                if site not in sites:
                    raise ValueError(f"{path} holds codes for {site!r}, a site its manifest does not name.")
                for position, expert in enumerate(f.get_tensor(key).tolist()):
                    if (site, expert) in index:
                        raise ValueError(f"{calibration_dir} holds {site!r} expert {expert} in two rank files.")
                    index[(site, expert)] = (path, position)
    return index


def read_gptq_weights(
    calibration_dir: str, modules: list[str], *, fmt: str, scope: dict, compute_dtype: torch.dtype
) -> GptqWeights:
    """The GPTQ codes for each of ``modules``, the checkpoint modules an export quantizes, from the pass
    ``calibration_dir`` records. Refused before anything is written: a pass that rounded another format, under another
    ``lowp_*`` scope or from another compute dtype, a module no site covers, a site no module reads, a site counting
    other experts than the checkpoint holds, and starved experts other than the manifest counts."""
    if fmt not in GPTQ_FORMATS:
        raise ValueError(f"--rounding gptq rounds {', '.join(GPTQ_FORMATS)}, not {fmt}.")
    manifest = _read_gptq_manifest(calibration_dir)
    record = manifest["gptq"]
    if record["format"] != fmt:
        raise ValueError(
            f"{calibration_dir} holds GPTQ codes for {record['format']}, and this export writes {fmt}. Rerun the pass "
            f"with calibration_gptq_format: {fmt}."
        )
    recorded = {name: manifest["scope"].get(name) for name in SCOPE_FIELDS}
    restated = {name: scope[name] for name in SCOPE_FIELDS}
    if recorded != restated:
        raise ValueError(
            f"{calibration_dir} rounded the modules of the lowp_* scope {recorded}, and this export quantizes under "
            f"{restated}. Pass the scope the calibration pass ran with."
        )
    compute = str(compute_dtype).removeprefix("torch.")
    if record["compute_dtype"] != compute:
        raise ValueError(
            f"{calibration_dir} rounded the {record['compute_dtype']} copy of each weight, and this export quantizes "
            f"the {compute} one. Calibrate with the run's own precision flags."
        )
    sites = record["sites"]
    index = _site_index(calibration_dir, manifest)
    entries: dict[str, _Entry] = {}
    starved: set[str] = set()
    uncovered: list[str] = []
    read: dict[str, set[int]] = {}
    starved_experts: dict[str, set[int]] = {}
    for module in modules:
        site, expert, position = expert_site_position(module, sites)
        kind = EXPERTS_SITE if site is not None else DENSE_SITE
        site = module if site is None else site
        entry = sites.get(site)
        if entry is None or entry["kind"] != kind or expert >= entry["groups"]:
            uncovered.append(module)
            continue
        partitions = entry["partitions"]
        partition = 0 if len(partitions) == 1 else position
        start = sum(partitions[:partition])
        read.setdefault(site, set()).add(expert)
        located = index.get((site, expert))
        if located is None:
            starved.add(module)
            starved_experts.setdefault(site, set()).add(expert)
            continue
        entries[module] = _Entry(located[0], site, located[1], slice(start, start + partitions[partition]), partition)
    if uncovered:
        raise ValueError(
            f"{len(uncovered)} module(s) this export quantizes have no GPTQ codes in {calibration_dir} (first few: "
            f"{uncovered[:4]}). The pass rounded other modules: calibrate the checkpoint this export reads, under its "
            f"scope."
        )
    unread = sorted(set(sites) - set(read))
    if unread:
        raise ValueError(
            f"{calibration_dir} holds GPTQ codes for {len(unread)} site(s) no module of this export reads (first few: "
            f"{unread[:4]}): the pass rounded another model or another scope than this export quantizes."
        )
    for site, experts in read.items():
        if experts != set(range(sites[site]["groups"])):
            raise ValueError(
                f"{calibration_dir} counts {sites[site]['groups']} experts at {site!r}, and the checkpoint holds "
                f"{len(experts)} there: the codes come from another model."
            )
        if len(starved_experts.get(site, ())) != sites[site]["starved"]:
            raise ValueError(
                f"{calibration_dir} records {sites[site]['starved']} starved experts at {site!r}, and its rank files "
                f"leave {len(starved_experts.get(site, ()))} out: a rank's codes are missing."
            )
    rows = manifest["rows"]
    provenance = {
        "method": "gptq",
        "dir": calibration_dir,
        "model": manifest["model"],
        "rows": rows["count"],
        "seed": rows["seed"],
        "tokens": rows["tokens"],
        "fingerprint": rows["fingerprint"],
        "min_tokens": record["min_tokens"],
        "rounded_modules": len(entries),
        "round_to_nearest_modules": len(starved),
    }
    return GptqWeights(fmt, entries, frozenset(starved), provenance)
