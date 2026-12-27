"""The GPTQ half of the calibration pass: under ``lowp_precision: bf16``, the Hessian of each input the ``lowp_*`` scope
would quantize, taken from the bf16 forward over the calibration rows, then GPTQ on the rank that holds the weight and
the codes written per rank (:mod:`halo.checkpoint.tools.lowp_gptq`)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from halo.checkpoint.tools.lowp_calibration import DENSE_SITE, EXPERTS_SITE
from halo.checkpoint.tools.lowp_gptq import (
    DIGEST_SUFFIX,
    EXPERTS_SUFFIX,
    GLOBAL_SCALE_SUFFIX,
    PACKED_SUFFIX,
    SCALE_SUFFIX,
    weight_digest,
    write_gptq_rank_file,
)
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.lowp.calibration import expert_projection_attrs
from halo.kernels.lowp.gptq import (
    GPTQ_DAMPING,
    GPTQ_FORMATS,
    GPTQ_LAZY_COLUMNS,
    GptqFormat,
    HessianAccumulator,
    gptq_round,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE
from halo.kernels.lowp.spec import MLP_PROJECTIONS, LowpSpec, is_dense_mlp_projection, kept_block_indices
from halo.models.introspection.module_tree import decoder_layer_index, text_backbone_prefix
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.models.moe.family_specs import per_expert_hub_model_types, shared_expert_attrs
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import rank_max
from halo.runtime.dtensor import to_local
from halo.runtime.filesystem import is_output_shared_filesystem
from halo.runtime.ranks import get_global_rank, get_global_world_size, get_num_nodes, is_multi_rank_run

logger = logging.getLogger(__name__)

# Experts rounded in one batch: a [B, rows, columns] weight and three [B, columns, columns] fp32 matrices at a time.
_EXPERT_BATCH = 16
_GIB = 1 << 30
# The grouped projections a GPTQ site can be: a GLU's halves apart or fused, and the down projection. Gate and up read
# the same input, so the GLU takes one Hessian.
_GLU_HALVES = ("gate_proj", "up_proj")
_FUSED_GLU = "gate_up_proj"
_DOWN = "down_proj"


@dataclass(frozen=True)
class GptqSettings:
    """``calibration_gptq_*``: the format the codes are rounded to, the calibration tokens an expert needs before
    GPTQ rounds it, and the Hessian memory a rank may hold."""

    fmt: GptqFormat
    min_tokens: int = 128
    budget_gib: float = 24.0

    def validate(self) -> None:
        if self.fmt not in GPTQ_FORMATS:
            raise ValueError(f"calibration_gptq_format must be one of {', '.join(GPTQ_FORMATS)}, got {self.fmt!r}.")
        if self.min_tokens < 1:
            raise ValueError(f"calibration_gptq_min_tokens must be at least 1, got {self.min_tokens}.")
        if not self.budget_gib > 0:
            raise ValueError(f"calibration_gptq_budget_gib must be positive, got {self.budget_gib}.")


def reject_unsupported_gptq(settings: GptqSettings | None, args, dist_args) -> None:
    """Refuse, before any load, a GPTQ pass that cannot round what it claims: under a quantized forward (the Hessians
    are the bf16 model's), under ``moe_backend: mok``, whose kernels compute the experts without the grouped
    projections the observer reads, with ``mtp_loss_weight`` set, which builds the MTP head whose stored weights an
    export keeps to nearest, and across nodes that write to filesystems of their own, where rank 0's directory would
    miss the other nodes' codes."""
    if settings is None:
        return
    if dist_args.lowp_precision != "bf16":
        raise ValueError(
            f"calibration_gptq_format takes the Hessians of the bf16 forward, and lowp_precision="
            f"{dist_args.lowp_precision!r} quantizes it. Run the GPTQ pass under lowp_precision: bf16 with the run's "
            f"lowp_* scope; nvfp4's static input scales come from a separate pass under lowp_precision: fp4."
        )
    if dist_args.moe_backend == "mok":
        raise ValueError(
            "calibration_gptq_format reads each expert's input where the grouped GEMM runs, and moe_backend 'mok' "
            "computes the experts in MoK's own kernels, which no observer sees: every expert would be rounded to "
            "nearest. Run the GPTQ pass under moe_backend: deepep, which computes the same bf16 function."
        )
    if args.mtp_loss_weight > 0:
        raise ValueError(
            f"calibration_gptq_format rounds the trunk, and mtp_loss_weight={args.mtp_loss_weight} builds the MTP head "
            f"beside it. The pass would round a head that joins the trunk's layers (GLM-4 MoE Lite's), and the export, "
            f"which keeps a stored head to nearest, would refuse those codes. Remove mtp_loss_weight and the other "
            f"mtp_* keys: the trunk's inputs do not depend on the head."
        )
    if get_num_nodes() > 1 and not is_output_shared_filesystem():
        raise ValueError(
            f"calibration_gptq_format writes each rank's codes into output_dir, and these {get_num_nodes()} nodes write "
            f"to filesystems of their own (DIST_OUTPUT_SHARED_FILESYSTEM=0), so rank 0's directory would miss the other "
            f"nodes' codes and the export would refuse it. Point output_dir at a filesystem every node shares, or run "
            f"the pass on one node."
        )


@dataclass(frozen=True)
class _Output:
    """One stored site a group's rows make up: its name and its rows of the group's weight."""

    site: str
    rows: slice


@dataclass
class _Group:
    """Weights GPTQ rounds under one Hessian: a dense MLP's gate with up, or its down; an EP layer's GLU or down over
    its local experts. ``weights`` returns ``[experts, rows, columns]`` (collective for a sharded dense weight),
    ``partitions`` the rows of each tensor the export writes, sharing nvfp4's global scale."""

    kind: str
    outputs: tuple[_Output, ...]
    partitions: tuple[int, ...]
    weights: Callable[[], torch.Tensor]
    hessian: HessianAccumulator
    experts: range
    total_experts: int
    layer: EPMoELayerBase | None = None

    @property
    def rows(self) -> int:
        return sum(self.partitions)


@dataclass
class _Roster:
    groups: list[_Group] = field(default_factory=list)
    layers: dict[str, EPMoELayerBase] = field(default_factory=dict)
    linears: dict[str, nn.Linear] = field(default_factory=dict)


def _full(weight: torch.Tensor) -> torch.Tensor:
    """The whole weight: an FSDP2-sharded dense weight gathered (COLLECTIVE), an EP expert bank as this rank holds it."""
    return weight.full_tensor() if isinstance(weight, DTensor) else weight


def _dense_groups(name: str, module: nn.Module) -> list[_Group]:
    linears = {
        proj: getattr(module, proj) for proj in MLP_PROJECTIONS if isinstance(getattr(module, proj, None), nn.Linear)
    }
    groups = []
    halves = [proj for proj in _GLU_HALVES if proj in linears]
    if halves:
        widths = tuple(linears[proj].out_features for proj in halves)
        starts = [sum(widths[:i]) for i in range(len(widths))]
        groups.append(
            _Group(
                DENSE_SITE,
                tuple(
                    _Output(f"{name}.{proj}", slice(s, s + w))
                    for proj, s, w in zip(halves, starts, widths, strict=True)
                ),
                widths,
                lambda halves=halves: torch.cat([_full(linears[proj].weight) for proj in halves])[None],
                HessianAccumulator(1, linears[halves[0]].in_features),
                range(1),
                1,
            )
        )
    if _DOWN in linears:
        down = linears[_DOWN]
        groups.append(
            _Group(
                DENSE_SITE,
                (_Output(f"{name}.{_DOWN}", slice(0, down.out_features)),),
                (down.out_features,),
                lambda: _full(down.weight)[None],
                HessianAccumulator(1, down.in_features),
                range(1),
                1,
            )
        )
    return groups


def _expert_groups(name: str, layer: EPMoELayerBase, attrs: list[str]) -> list[_Group]:
    """An EP layer's groups over its local experts. Its banks are ``[E, K, N]`` (matmul convention), so a site's
    weight is the bank transposed, rows N over contraction K."""
    unknown = sorted(set(attrs) - {*_GLU_HALVES, _FUSED_GLU, _DOWN})
    if unknown:
        raise ValueError(
            f"{name!r} computes its experts through {unknown}, which no export spells per expert, so GPTQ has no site to "
            f"write them to. Round this family's experts to nearest (no calibration_gptq_format)."
        )
    experts = range(layer.expert_start, layer.expert_end)

    def bank(attr: str) -> torch.Tensor:
        return to_local(getattr(layer, attr)).transpose(1, 2)

    def group(outputs, partitions, weights, columns) -> _Group:
        return _Group(
            EXPERTS_SITE,
            outputs,
            partitions,
            weights,
            HessianAccumulator(layer.experts_per_rank, columns),
            experts,
            layer.num_experts,
            layer,
        )

    groups = []
    if _FUSED_GLU in attrs:
        rows, columns = getattr(layer, _FUSED_GLU).shape[2], getattr(layer, _FUSED_GLU).shape[1]
        groups.append(
            group(
                (_Output(f"{name}.{_FUSED_GLU}", slice(0, rows)),),
                (rows // 2, rows // 2),
                lambda: bank(_FUSED_GLU),
                columns,
            )
        )
    halves = [attr for attr in _GLU_HALVES if attr in attrs]
    if halves:
        widths = tuple(getattr(layer, attr).shape[2] for attr in halves)
        starts = [sum(widths[:i]) for i in range(len(widths))]
        groups.append(
            group(
                tuple(
                    _Output(f"{name}.{attr}", slice(s, s + w))
                    for attr, s, w in zip(halves, starts, widths, strict=True)
                ),
                widths,
                lambda halves=halves: torch.cat([bank(attr) for attr in halves], dim=1),
                getattr(layer, halves[0]).shape[1],
            )
        )
    if _DOWN in attrs:
        down = getattr(layer, _DOWN)
        groups.append(
            group(
                (_Output(f"{name}.{_DOWN}", slice(0, down.shape[2])),),
                (down.shape[2],),
                lambda: bank(_DOWN),
                down.shape[1],
            )
        )
    return groups


def gptq_roster(model: nn.Module, lowp: LowpSpec) -> _Roster:
    """The weights ``lowp``'s scope quantizes in ``model``, grouped by input: what ``apply_lowp_compute`` would convert
    (EP layers under ``apply_moe_experts``, dense MLP and shared-expert ``nn.Linear`` projections under
    ``apply_dense_mlp``, both in the text backbone outside the kept blocks), read here without converting, as the bf16
    forward must run unquantized. The export checks every module it quantizes against what this writes."""
    base = base_transformers_model(model)
    prefix = text_backbone_prefix(base)
    blocks = {idx for name, _ in base.named_modules() if (idx := decoder_layer_index(name, prefix)) is not None}
    kept = kept_block_indices(max(blocks) + 1 if blocks else 0, lowp.keep_first_blocks, lowp.keep_last_blocks)
    shared = shared_expert_attrs()
    roster = _Roster()
    for name, module in base.named_modules():
        if (prefix is not None and not name.startswith(f"{prefix}.")) or decoder_layer_index(name, prefix) in kept:
            continue
        if isinstance(module, EPMoELayerBase):
            if lowp.apply_moe_experts:
                roster.layers[name] = module
                roster.groups.extend(_expert_groups(name, module, expert_projection_attrs(module)))
                _reject_fused_only_family(name, module)
            continue
        if not lowp.apply_dense_mlp:
            continue
        projections = [
            proj
            for proj in MLP_PROJECTIONS
            if isinstance(getattr(module, proj, None), nn.Linear) and is_dense_mlp_projection(f"{name}.{proj}", shared)
        ]
        if projections:
            for proj in projections:
                roster.linears[f"{name}.{proj}"] = getattr(module, proj)
            roster.groups.extend(_dense_groups(name, module))
    return roster


def _reject_fused_only_family(name: str, layer: EPMoELayerBase) -> None:
    """Refuse an EP layer whose family's checkpoints store their experts only as fused banks: both export layouts
    read GPTQ codes one expert's rows at a time, and ``unfuse_moe_experts.py`` has no per-expert spelling to split
    this family into, so no export could take the codes. Before the forward."""
    layout = layer.FAMILY.expert_layout
    if layout.kind is ExpertLayoutKind.SEPARATE_MLP or layout.per_expert_keys is not None:
        return
    raise ValueError(
        f"{name!r} is a {'/'.join(layer.FAMILY.model_types)} layer, whose checkpoints store their experts only as fused "
        f"banks. --rounding gptq exports one expert's rows at a time, and unfuse_moe_experts.py converts only "
        f"{', '.join(per_expert_hub_model_types())}, so no export could read these codes. Round this family's experts "
        f"to nearest (no calibration_gptq_format)."
    )


def _reject_unroundable(roster: _Roster, settings: GptqSettings) -> None:
    """Every rank holds the same roster, so these raise on each of them by itself."""
    if not roster.groups:
        raise ValueError(
            "calibration_gptq_format found no weight in the lowp_* scope to round: no EP MoE layer under "
            "lowp_apply_moe_experts and no dense MLP nn.Linear under lowp_apply_dense_mlp outside the kept blocks."
        )
    world = get_global_world_size()
    for name, layer in roster.layers.items():
        if layer.ep_size != world:
            raise ValueError(
                f"{name!r} runs at expert_parallel_size {layer.ep_size} on {world} ranks, so each expert sits on "
                f"{world // layer.ep_size} of them, and each would see part of its tokens. GPTQ rounds an expert on "
                f"the one rank that receives all of them: set expert_parallel_size to the world size."
            )
    block = FORMAT_BLOCK_SIZE[settings.fmt]
    for group in roster.groups:
        if group.hessian.columns % block:
            raise ValueError(
                f"{group.outputs[0].site!r}'s contraction axis ({group.hessian.columns}) is not a multiple of the "
                f"{settings.fmt} block size {block}, so the export leaves it in high precision."
            )


def _reject_over_budget(roster: _Roster, settings: GptqSettings) -> None:
    """COLLECTIVE: refuse, on every rank, Hessians past the budget on the busiest rank. The experts' divide over the
    ranks that hold them; every rank holds every dense projection's, so those cost the same at any rank count."""
    dense = sum(group.hessian.nbytes() for group in roster.groups if group.layer is None)
    local = sum(group.hessian.nbytes() for group in roster.groups)
    (most,) = rank_max([local])
    if most > settings.budget_gib * _GIB:
        raise ValueError(
            f"GPTQ's Hessians take {most / _GIB:.1f} GiB on the busiest rank, past calibration_gptq_budget_gib="
            f"{settings.budget_gib:g}: every rounded input keeps a columns x columns fp32 matrix per local expert for "
            f"the whole pass. {dense / _GIB:.1f} GiB of it are the dense projections', which every rank holds at any "
            f"rank count (Qwen3-8B's take 22.5 GiB); more ranks divide only the experts'. Narrow the lowp_* scope, "
            f"spread the experts over more ranks, or raise the budget if the GPU holds the model beside it. "
            f"Qwen3-30B-A3B takes about 13.7 GiB a rank at expert_parallel_size 8."
        )


@contextmanager
def observed_hessians(model: nn.Module, lowp: LowpSpec, settings: GptqSettings) -> Iterator[_Roster]:
    """COLLECTIVE: attach a Hessian observer to the input of every weight :func:`gptq_roster` names, a dense GLU's at
    its gate and an EP layer's through ``set_expert_input_observer``, and detach them on exit. Refused before any
    memory is taken: a scope with nothing to round, an expert held by several ranks, and Hessians past the budget."""
    roster = gptq_roster(model, lowp)
    _reject_unroundable(roster, settings)
    _reject_over_budget(roster, settings)
    handles, layers = [], []
    try:
        for group in roster.groups:
            first = group.outputs[0].site
            if group.layer is None:
                linear = roster.linears[first]
                handles.append(
                    linear.register_forward_pre_hook(lambda _module, inputs, h=group.hessian: h.observe(inputs[0]))
                )
        for name, layer in roster.layers.items():
            readers = {}
            for group in roster.groups:
                if group.layer is layer:
                    attr = group.outputs[0].site.removeprefix(f"{name}.")
                    readers[attr] = group.hessian
            # Up reads gate's input, so gate's Hessian stands for both.
            layer.set_expert_input_observer(
                lambda attr, x, offs, readers=readers: readers[attr].observe(x, offs) if attr in readers else None
            )
            layers.append(layer)
        yield roster
    finally:
        for handle in handles:
            handle.remove()
        for layer in layers:
            layer.set_expert_input_observer(None)


def _round_group(
    group: _Group, settings: GptqSettings, compute_dtype: torch.dtype, owner: bool, out: dict, stats: dict
):
    """Round ``group`` where this rank owns it and add its sites to ``out``; a dense group reduces its Hessian and
    gathers its weight first (COLLECTIVE)."""
    accumulator = group.hessian
    if group.layer is None:
        device = collective_device()
        hessian = accumulator.hessians
        if hessian is None:
            hessian = torch.zeros(1, accumulator.columns, accumulator.columns, device=device)
        tokens = accumulator.tokens.to(device)
        if is_multi_rank_run():
            dist.all_reduce(hessian, op=dist.ReduceOp.SUM)
            dist.all_reduce(tokens, op=dist.ReduceOp.SUM)
        accumulator.hessians, accumulator.tokens = hessian, tokens.cpu()
    weights = group.weights()
    if not owner:
        accumulator.hessians = None
        return
    rounded = [i for i, count in enumerate(accumulator.tokens.tolist()) if count >= settings.min_tokens]
    starved = len(group.experts) - len(rounded)
    pieces: dict[str, list[torch.Tensor]] = {}
    starts = _starts(group.partitions)
    for start in range(0, len(rounded), _EXPERT_BATCH):
        batch = rounded[start : start + _EXPERT_BATCH]
        index = torch.tensor(batch, device=weights.device)
        cast = weights.index_select(0, index).to(compute_dtype)
        weight = cast.float()
        result = gptq_round(
            weight,
            accumulator.hessians.index_select(0, index.to(accumulator.hessians.device)),
            settings.fmt,
            group.partitions,
        )
        stats["clips"] += result.clips
        stats["elements"] += weight.numel()
        digests = torch.stack(
            [
                torch.stack(
                    [weight_digest(cast[entry, s : s + n]) for s, n in zip(starts, group.partitions, strict=True)]
                )
                for entry in range(len(batch))
            ]
        )
        packed = (result.codes[..., 0::2] | (result.codes[..., 1::2] << 4)).to(torch.uint8)
        for output in group.outputs:
            parts = [
                p
                for p, (s, n) in enumerate(zip(_starts(group.partitions), group.partitions, strict=True))
                if output.rows.start <= s < output.rows.stop
            ]
            add = pieces.setdefault
            add(f"{output.site}{PACKED_SUFFIX}", []).append(packed[:, output.rows].cpu())
            add(f"{output.site}{SCALE_SUFFIX}", []).append(result.scales[:, output.rows].cpu())
            if result.global_scale is not None:
                add(f"{output.site}{GLOBAL_SCALE_SUFFIX}", []).append(result.global_scale.cpu())
            add(f"{output.site}{DIGEST_SUFFIX}", []).append(digests[:, parts])
            add(f"{output.site}{EXPERTS_SUFFIX}", []).append(
                torch.tensor([group.experts[i] for i in batch], dtype=torch.int64)
            )
    for key, values in pieces.items():
        out[key] = torch.cat(values)
    for output in group.outputs:
        rows = output.rows.stop - output.rows.start
        partitions = [
            n
            for s, n in zip(_starts(group.partitions), group.partitions, strict=True)
            if output.rows.start <= s < output.rows.stop
        ]
        stats["sites"][output.site] = {
            "kind": group.kind,
            "groups": group.total_experts,
            "rows": rows,
            "columns": accumulator.columns,
            "partitions": partitions,
            "rounded": len(rounded),
            "starved": starved,
        }
    if group.layer is not None:
        # An expert-layer is starved once, whichever of its groups is asked: all of them see its tokens.
        layer = group.outputs[0].site.rpartition(".")[0]
        stats["starved_layers"][layer] = max(stats["starved_layers"].get(layer, 0), starved)
    accumulator.hessians = None


def _starts(partitions: tuple[int, ...]) -> list[int]:
    return [sum(partitions[:i]) for i in range(len(partitions))]


def _verify_observed(roster: _Roster) -> None:
    """COLLECTIVE: verify that some rank's forward reached each group's inputs, a dense projection's or any expert's of
    an EP layer, summing the token counts over the ranks first. A group none reached had its observer never run (a path
    that skips the grouped projections), and GPTQ would round nothing there while the export reports a GPTQ rounding."""
    tokens = torch.tensor([int(group.hessian.tokens.sum()) for group in roster.groups], device=collective_device())
    if is_multi_rank_run():
        dist.all_reduce(tokens, op=dist.ReduceOp.SUM)
    unobserved = [
        group.outputs[0].site for group, count in zip(roster.groups, tokens.tolist(), strict=True) if not count
    ]
    if unobserved:
        raise RuntimeError(
            f"No calibration token reached {len(unobserved)} input(s) GPTQ rounds on any rank (first few: "
            f"{unobserved[:4]}): their forward never reached the projection the observer reads. Check that the experts "
            f"run on the grouped path, and that the rows reach these layers."
        )


def round_and_write(
    roster: _Roster, settings: GptqSettings, compute_dtype: torch.dtype, output_dir: str, generation: str
) -> dict:
    """COLLECTIVE: GPTQ over every group, a dense one on one rank in turn and an EP layer's experts on the rank holding
    them, each rank's codes written to its own file. Returns the manifest's ``gptq`` section, on every rank."""
    rank, world = get_global_rank(), get_global_world_size()
    _verify_observed(roster)
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    out: dict[str, torch.Tensor] = {}
    stats = {
        "sites": {},
        "starved_layers": {},
        "clips": 0,
        "elements": 0,
        "hessian_gib": sum(group.hessian.nbytes() for group in roster.groups) / _GIB,
    }
    dense_turn = 0
    for group in roster.groups:
        if group.layer is None:
            owner = dense_turn % world == rank
            dense_turn += 1
        else:
            owner = True
        _round_group(group, settings, compute_dtype, owner, out, stats)
    relative = write_gptq_rank_file(output_dir, rank, world, out, generation)
    stats["file"] = relative
    stats["seconds"] = time.perf_counter() - started
    stats["peak_gib"] = torch.cuda.max_memory_allocated() / _GIB if torch.cuda.is_available() else 0.0
    gathered = [None] * world
    if is_multi_rank_run():
        dist.all_gather_object(gathered, stats)
    else:
        gathered = [stats]
    sites: dict[str, dict] = {}
    for rank_stats in gathered:
        for site, entry in rank_stats["sites"].items():
            merged = sites.setdefault(site, {**entry, "rounded": 0, "starved": 0})
            merged["rounded"] += entry["rounded"]
            merged["starved"] += entry["starved"]
    return {
        "format": settings.fmt,
        "compute_dtype": str(compute_dtype).removeprefix("torch."),
        "min_tokens": settings.min_tokens,
        "damping": GPTQ_DAMPING,
        "lazy_columns": GPTQ_LAZY_COLUMNS,
        "files": [rank_stats["file"] for rank_stats in gathered],
        "sites": dict(sorted(sites.items())),
        "clips": sum(rank_stats["clips"] for rank_stats in gathered),
        "elements": sum(rank_stats["elements"] for rank_stats in gathered),
        # Expert-layers that kept round-to-nearest, each counted once over its projections.
        "starved_expert_layers": sum(sum(rank_stats["starved_layers"].values()) for rank_stats in gathered),
        "expert_layers": sum(
            entry["groups"] for site, entry in sites.items() if entry["kind"] == EXPERTS_SITE and site.endswith(_DOWN)
        ),
        "hessian_gib": max(rank_stats["hessian_gib"] for rank_stats in gathered),
        "seconds": max(rank_stats["seconds"] for rank_stats in gathered),
        "peak_gib": max(rank_stats["peak_gib"] for rank_stats in gathered),
    }
