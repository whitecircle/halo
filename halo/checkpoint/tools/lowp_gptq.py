"""The GPTQ codes a calibration pass writes per rank under ``lowp_gptq/`` and an export reads back
(``quantize_to_lowp.py --rounding gptq``): per site its packed codes, block scales, nvfp4 global scale, expert indices
and weight digests. The layout is in agent-docs/optimization/low-precision-moe-kernels.md (GPTQ rounding)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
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
DIGEST_SUFFIX = ".weight_sha256"


def gptq_rank_file(rank: int, world_size: int) -> str:
    """The file rank ``rank`` of ``world_size`` writes, relative to the calibration directory."""
    return f"{GPTQ_DIRECTORY}/rank-{rank:05d}-of-{world_size:05d}.safetensors"


def weight_digest(weight: torch.Tensor) -> torch.Tensor:
    """The sha256 of a 2-D weight's shape, dtype and bytes, ``[32]`` ``uint8``: the fingerprint a site stores per expert
    and partition, taken from the compute-dtype copy GPTQ rounded, which the export recomputes from the copy it would
    quantize. Any changed value, sign or order changes it; the same bytes on any device give the same digest."""
    weight = weight.detach().contiguous().cpu()
    digest = hashlib.sha256(f"{tuple(weight.shape)} {weight.dtype}".encode())
    digest.update(weight.view(torch.uint8).numpy().tobytes())
    return torch.frombuffer(bytearray(digest.digest()), dtype=torch.uint8)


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

    def verify(self, module: str, weight: torch.Tensor) -> None:
        """Raise unless ``module``'s codes were rounded from ``weight``, the compute-dtype copy the export would
        quantize, by the digest the pass stored."""
        entry = self.entries[module]
        if not torch.equal(self._read(entry, DIGEST_SUFFIX)[entry.partition], weight_digest(weight)):
            raise ValueError(
                f"{module!r}: the GPTQ codes in {self.provenance['dir']} were rounded from other weights than this "
                f"checkpoint holds (its sha256 differs). Calibrate the checkpoint this export reads."
            )

    def global_scale(self, module: str) -> torch.Tensor | None:
        """nvfp4's global scale multiplier ``module`` was rounded under, 0-d; None for mxfp4."""
        if self.fmt != "nvfp4":
            return None
        return self._read(self.entries[module], GLOBAL_SCALE_SUFFIX).reshape(()).float().clone()

    def tensor(self, module: str) -> BlockScaledTensor:
        """``module``'s rounding; :meth:`verify` it against the checkpoint's weight first."""
        entry = self.entries[module]
        global_scale = self.global_scale(module)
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
    calibration_dir: str,
    modules: list[str],
    *,
    fmt: str,
    scope: dict,
    compute_dtype: torch.dtype,
    loaded_names: Mapping[str, str] | None = None,
    left_out: list[str] = (),
) -> GptqWeights:
    """The GPTQ codes for each of ``modules``, the checkpoint modules an export quantizes, from the pass
    ``calibration_dir`` records, looked up as :func:`calibrated_input_scales` looks them up: under ``loaded_names``, the
    name each loads into, and with ``left_out``, the modules ``--include`` or ``--exclude`` keep in high precision,
    counted as reading their sites. Refused before anything is written: a pass that rounded another format, under another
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
    loaded_names = loaded_names or {}
    skipped = set(left_out)
    for module in [*modules, *left_out]:
        loaded = loaded_names.get(module, module)
        site, expert, position = expert_site_position(module, sites, loaded)
        kind = EXPERTS_SITE if site is not None else DENSE_SITE
        site = loaded if site is None else site
        entry = sites.get(site)
        if entry is None or entry["kind"] != kind:
            if module not in skipped:
                uncovered.append(module)
            continue
        # Read before the count check, so a left-out expert past the site's count still reaches the miscount below.
        read.setdefault(site, set()).add(expert)
        if expert >= entry["groups"]:
            if module not in skipped:
                uncovered.append(module)
            continue
        partitions = entry["partitions"]
        partition = 0 if len(partitions) == 1 else position
        start = sum(partitions[:partition])
        located = index.get((site, expert))
        if located is None:
            starved_experts.setdefault(site, set()).add(expert)
            if module not in skipped:
                starved.add(module)
            continue
        if module in skipped:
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
