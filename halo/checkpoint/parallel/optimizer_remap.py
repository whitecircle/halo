"""Which part of each global tensor a rank's optimizer shard holds, saved in ``optimizer_meta.pt``, and the state a rank
of another layout reads back through it. PP shards are not placed, since a stage names its layers locally."""

from __future__ import annotations

import itertools
import math
import os
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from halo.checkpoint.format import OPTIMIZER_META_FILE, optimizer_shard_filename
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.mesh import MeshDim, mesh_dim_names, model_tp_mesh
from halo.distributed.tensor_parallel.plain_params import hand_sliced_dims
from halo.log import KEY_PREVIEW_COUNT
from halo.models.introspection.unwrapping import plain_adapter_key
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import get_global_world_size

# The fingerprint keys that move shard boundaries and nothing else: every tensor keeps its global name and shape.
REMAPPABLE_FIELDS = frozenset(
    {
        "world_size",
        "cp_size",
        "tp_size",
        "hsdp",
        "nvlink_domain_size",
        "ep_size",
        "expert_tp_size",
        "ep_scope",
        "expert_replica_size",
        "fsdp_shard_ep1_experts",
    }
)
_DP_MESH_DIMS = frozenset({MeshDim.DP, MeshDim.DP_REPLICATE, MeshDim.DP_SHARD})

# The half-open global index ranges a rank's local indices run through along one dim. A packed TP style takes a block
# out of every fused projection, so there can be several.
Runs = tuple[tuple[int, int], ...]
# One :data:`Runs` per dim.
Slice = tuple[Runs, ...]


class PlacedParam(NamedTuple):
    """What a parameter holds of a global tensor. ``tensor`` is its own name, except for an expert weight that another
    layout stores under another one (:meth:`EPGatherMixin.expert_bank_cuts`)."""

    tensor: str
    shape: tuple[int, ...]
    held: Slice


def tracked_fqns(osd) -> set[str]:
    """The param FQNs a shard's ``param_groups`` tracked, the one key space surviving a deduplicated save."""
    shard = osd if isinstance(osd, dict) else {}
    return {
        fqn
        for group in (shard.get("param_groups") or ())
        if isinstance(group, dict)
        for fqn in (group.get("params") or ())
        if isinstance(fqn, str)
    }


def _length(runs: Runs) -> int:
    return sum(stop - start for start, stop in runs)


def _chunk(runs: Runs, parts: int, index: int) -> Runs:
    """The ``index``-th of ``parts`` chunks of ``runs``, cut as ``torch.chunk`` cuts: the last ones short or empty."""
    width = -(-_length(runs) // parts)
    first, last = index * width, (index + 1) * width
    taken, position = [], 0
    for start, stop in runs:
        lo, hi = max(first - position, 0), min(last - position, stop - start)
        if lo < hi:
            taken.append((start + lo, start + hi))
        position += stop - start
    return tuple(taken)


def _dtensor_slice(data: DTensor, held: list[Runs]) -> list[Runs]:
    """``held`` cut by the placements of ``data``."""
    mesh, names = data.device_mesh, mesh_dim_names(data.device_mesh)
    coordinate = mesh.get_coordinate()
    on_dp = [bool(names) and names[mesh_dim] in _DP_MESH_DIMS for mesh_dim in range(mesh.ndim)]
    # FSDP2 chunks the rows a TP shard already holds, though the mesh lists its own dims first.
    for mesh_dim in sorted(range(mesh.ndim), key=on_dp.__getitem__):
        placement = data.placements[mesh_dim]
        if placement.is_replicate():
            continue
        if not isinstance(placement, Shard | _StridedShard):
            raise ValueError(f"a {placement} placement holds no slice of the global tensor")
        # On a DP dim the split factor only records that TP cut the dim first.
        blocks = placement.split_factor if isinstance(placement, _StridedShard) and not on_dp[mesh_dim] else 1
        held[placement.dim] = tuple(
            itertools.chain.from_iterable(
                _chunk(_chunk(held[placement.dim], blocks, block), mesh.size(mesh_dim), coordinate[mesh_dim])
                for block in range(blocks)
            )
        )
    return held


def _hand_cuts(model: nn.Module) -> dict[str, tuple[str, dict[int, tuple[int, int]]]]:
    """``{name: (global tensor, {dim: (index, parts)})}`` of the parameters holding a slice no DTensor records: expert
    banks and what TP slices by hand."""
    cuts = {}
    for path, layer in named_ep_layers(model):
        for attr, _ in layer.expert_named_params():
            bank, bank_cuts = layer.expert_bank_cuts(attr)
            cuts[f"{path}.{attr}"] = (f"{path}.{bank}", bank_cuts)
    tp_mesh = model_tp_mesh(model)
    if tp_mesh is not None:
        for suffix, dim in hand_sliced_dims(model).items():
            for name, _ in model.named_parameters():
                if name.endswith(suffix):
                    cuts[name] = (name, {dim: (tp_mesh.get_local_rank(), tp_mesh.size())})
    return cuts


def trainable_slices(model: nn.Module) -> dict[str, PlacedParam]:
    """``{name: what this rank holds}`` of the trainable parameters. Raises ``ValueError`` on one whose local shape its
    placements do not explain."""
    hand_cuts = _hand_cuts(model)
    slices = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        tensor, cuts = hand_cuts.get(name, (name, {}))
        shape = list(param.shape)
        held: list[Runs] = [((0, size),) for size in shape]
        for dim, (index, parts) in cuts.items():
            size = shape[dim]
            held[dim] = ((index * size, (index + 1) * size),)
            shape[dim] = size * parts
        if isinstance(param.data, DTensor):
            held = _dtensor_slice(param.data, held)
        local_shape = tuple(to_local(param.data).shape)
        if tuple(map(_length, held)) != local_shape:
            raise ValueError(f"{name!r} holds {local_shape} of {tuple(shape)}, which its placements do not explain")
        slices[name] = PlacedParam(tensor, tuple(shape), tuple(held))
    return slices


def _held_by_partner(model: nn.Module) -> set[str]:
    """The expert weights this rank lacks because its first expert-TP partner holds them whole."""
    return {
        f"{path}.{attr}"
        for path, layer in named_ep_layers(model)
        if layer.expert_tp_rank
        for attr in layer.EXPERT_TP_FIRST_RANK_ATTRS
    }


def shard_placement(
    model: nn.Module, osd: Mapping[str, Any], dropped: Collection[str] = frozenset()
) -> dict[str, Any]:
    """What ``osd``, this rank's shard, holds of each global tensor. ``dropped`` names the parameters whose state the
    shard leaves to another rank's. One no gradient has reached holds its slice too, and is listed as ``idle``, also
    where Muon has counted its steps. Raises ``ValueError`` on state that is neither a scalar nor shaped like its
    parameter, which no slice of the parameter describes."""
    slices, params = trainable_slices(model), dict(model.named_parameters())
    tracked = tracked_fqns(osd)
    if unknown := sorted((tracked | set(osd["state"])) - set(slices)):
        raise ValueError(f"state under names that are no trainable parameter: {unknown[:KEY_PREVIEW_COUNT]}")
    with_moments = set()
    for fqn, state in osd["state"].items():
        for key, value in state.items():
            if not torch.is_tensor(value):
                continue
            if to_local(value).shape == to_local(params[fqn].data).shape:
                with_moments.add(fqn)
            elif value.dim():
                raise ValueError(f"{key!r} of {fqn!r} is not shaped like its parameter")
    # One object per distinct slice, so the pickled table stays small on a wide world.
    distinct: dict[Slice, Slice] = {}
    return {
        "shapes": {fqn: slices[fqn].shape for fqn in tracked},
        "held": {
            fqn: distinct.setdefault(slices[fqn].held, slices[fqn].held) for fqn in tracked if fqn not in dropped
        },
        "tensors": {fqn: slices[fqn].tensor for fqn in tracked if slices[fqn].tensor != fqn},
        "idle": tracked - with_moments - set(dropped),
        "held_by_partner": _held_by_partner(model),
    }


def gather_placements(local: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """COLLECTIVE: the world's :func:`shard_placement` as one table; None when any rank has none or tracks parameters
    of its own."""
    placements: list[Mapping[str, Any] | None] = [local] * get_global_world_size()
    if dist.is_initialized():
        dist.all_gather_object(placements, local)
    if any(placement is None for placement in placements):
        return None
    shapes, tensors = {}, {}
    for placement in placements:
        shapes |= placement["shapes"]
        tensors |= placement["tensors"]
    for placement in placements:
        absent = shapes.keys() - placement["shapes"].keys()
        if absent - placement["held_by_partner"] or shapes | placement["shapes"] != shapes:
            return None
    names = sorted(shapes)
    return {
        "shapes": {name: shapes[name] for name in names},
        # Aligned with the shapes; None where a shard leaves the state to another.
        "ranks": [[placement["held"].get(name) for name in names] for placement in placements],
        # Sorted, since a set pickles in another order in every process and the ranks compare the tables they read.
        "idle": [sorted(placement["idle"]) for placement in placements],
        "tensors": tensors,
    }


def _saved_tensor(placements: Mapping[str, Any], name: str) -> str:
    """The global tensor saved parameter ``name`` holds a slice of. CP spells the names below its wrapper one level
    deeper, so both sides of a remap are compared without it."""
    return plain_adapter_key(placements.get("tensors", {}).get(name, name))


def remap_refusal(placements: Mapping[str, Any] | None, changed: Collection[str], model: nn.Module) -> str | None:
    """Why a checkpoint whose fingerprint differs in ``changed`` cannot be read back in full onto ``model``; None when
    it can. Rank-local, from the table alone; raises as :func:`trainable_slices` does."""
    if fixed := sorted(set(changed) - REMAPPABLE_FIELDS):
        return f"{', '.join(fixed)} changed, and only {', '.join(sorted(REMAPPABLE_FIELDS))} can"
    if placements is None:
        return (
            f"{OPTIMIZER_META_FILE} places no shards: an earlier release wrote it, or a PP run, or an optimizer whose "
            "state is not shaped like its parameters"
        )
    live = {plain_adapter_key(placed.tensor): placed.shape for placed in trainable_slices(model).values()}
    shapes = {_saved_tensor(placements, name): shape for name, shape in placements["shapes"].items()}
    compared = (live.keys() | shapes.keys()) - (set(map(plain_adapter_key, _held_by_partner(model))) - live.keys())
    if unmatched := sorted(name for name in compared if shapes.get(name) != live.get(name)):
        return (
            f"{len(unmatched)} parameter(s) are trained by only one of this run and the checkpoint's, or have another "
            f"global shape there, first: {unmatched[:KEY_PREVIEW_COUNT]}"
        )
    return None


def _shared_spans(mine: Runs, theirs: Runs) -> list[tuple[int, int, int]]:
    """``(my local index, their local index, length)`` of every global range both hold."""
    spans, my_position = [], 0
    for my_start, my_stop in mine:
        their_position = 0
        for start, stop in theirs:
            lo, hi = max(my_start, start), min(my_stop, stop)
            if lo < hi:
                spans.append((my_position + lo - my_start, their_position + lo - start, hi - lo))
            their_position += stop - start
        my_position += my_stop - my_start
    return spans


def _copy_shared(target: torch.Tensor, mine: Slice, source: torch.Tensor, theirs: Slice) -> None:
    """Copy what both slices hold from ``source`` into ``target``."""
    for spans in itertools.product(*map(_shared_spans, mine, theirs)):
        part = target[tuple(slice(to, to + length) for to, _, length in spans)]
        part.copy_(source[tuple(slice(at, at + length) for _, at, length in spans)])


def _shared_elements(mine: Slice, theirs: Slice) -> int:
    return math.prod(sum(length for _, _, length in _shared_spans(*runs)) for runs in zip(mine, theirs, strict=True))


def _sources(
    checkpoint: str, saved: Mapping[str, Mapping[str, Sequence[Slice | None]]], live: Mapping[str, PlacedParam]
) -> dict[int, list[tuple[str, str]]]:
    """``{saving rank: (live, saved) parameter pairs to read from its shard}`` covering ``live``. ``saved`` maps each
    global tensor to the saved parameters slicing it, and those to what every saving rank held. Of the replicas holding
    one slice it takes the first on this node's disk; raises where none is, or where the slices leave a gap."""
    # One listing for every shard: a wide world has thousands, on shared storage.
    files = set(os.listdir(checkpoint))
    world = len(next(iter(next(iter(saved.values()), {}).values()), ()))
    on_disk = [optimizer_shard_filename(rank) in files for rank in range(world)]
    by_presence = sorted(range(world), key=lambda rank: not on_disk[rank])
    # A rank's shard records one object per distinct slice, so parameters of one shape are searched for once.
    alike: dict[tuple, list[str]] = defaultdict(list)
    for name, placed in live.items():
        held = saved[plain_adapter_key(placed.tensor)].values()
        alike[placed.held, tuple(tuple(map(id, ranks)) for ranks in held)].append(name)
    reads: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for names in alike.values():
        mine = live[names[0]].held
        # By position among the tensor's saved parameters, since each of ``names`` has its own.
        holders: dict[Slice, tuple[int, int]] = {}
        for position, ranks in enumerate(saved[plain_adapter_key(live[names[0]].tensor)].values()):
            for rank in by_presence:
                if (theirs := ranks[rank]) is not None:
                    holders.setdefault(theirs, (rank, position))
        shared = {theirs: _shared_elements(mine, theirs) for theirs in holders}
        elements = math.prod(map(_length, mine))
        if holders and sum(shared.values()) != elements:
            raise ValueError(
                f"the saved shards cover {sum(shared.values())} of the {elements} elements this rank holds of "
                f"{names[0]!r}"
            )
        # A rank whose own slice is empty still takes the step count, from any holder.
        overlapping = [holders[theirs] for theirs, count in shared.items() if count]
        for rank, position in overlapping or list(holders.values())[:1]:
            reads[rank] += [(name, list(saved[plain_adapter_key(live[name].tensor)])[position]) for name in names]
    if absent := sorted(rank for rank in reads if not on_disk[rank]):
        raise FileNotFoundError(
            f"this rank's slices also sit in {[optimizer_shard_filename(rank) for rank in absent[:KEY_PREVIEW_COUNT]]} "
            f"({len(absent)} shard(s)), absent from {checkpoint} on this node. A non-shared output filesystem leaves "
            f"each shard on the node that wrote it: copy every node's optimizer_shard_*.pt and {OPTIMIZER_META_FILE} "
            "into this directory on every node, or resume from a shared filesystem"
        )
    return dict(sorted(reads.items()))


def read_remapped_state(
    checkpoint: str, placements: Mapping[str, Any], model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """The host state this rank's own shard would hold had ``model``'s layout written ``checkpoint``, under the live
    ``optimizer``'s param groups. Rank-local, over memory-mapped shards, so host memory holds this rank's state and the
    table, which grows with the saving world; raises on a missing or torn shard."""
    params, live = dict(model.named_parameters()), trainable_slices(model)
    saved: dict[str, dict[str, Sequence[Slice | None]]] = defaultdict(dict)
    for name, held in zip(placements["shapes"], zip(*placements["ranks"], strict=True), strict=True):
        saved[_saved_tensor(placements, name)][name] = held
    state: dict[str, dict[str, Any]] = {}
    # Elements of each parameter whose source had moments to save, and how many of them each moment was read for.
    stateful: Counter[str] = Counter()
    filled: Counter[tuple[str, str]] = Counter()
    for rank, pairs in _sources(checkpoint, saved, live).items():
        path = os.path.join(checkpoint, optimizer_shard_filename(rank))
        try:
            shard = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception as error:
            raise RuntimeError(f"Unreadable optimizer shard {path}: {type(error).__name__}: {error}") from error
        for name, saved_name in pairs:
            mine, theirs = live[name].held, saved[plain_adapter_key(live[name].tensor)][saved_name][rank]
            # On one rank alone: experts no token has reached. They have no state, or under Muon a step count.
            idle = "idle" in placements and saved_name in placements["idle"][rank]
            if saved_name not in shard["state"]:
                if idle:
                    continue
                raise ValueError(f"{path} holds no state for {saved_name!r}, though it recorded some")
            shared = _shared_elements(mine, theirs)
            stateful[name] += 0 if idle else shared
            for key, value in shard["state"][saved_name].items():
                restored = state.setdefault(name, {})
                if not torch.is_tensor(value) or not value.dim():
                    value = value.clone() if torch.is_tensor(value) else value
                    # Expert banks count their own steps, and a bank holding both would have taken the busier one's.
                    restored[key] = max(restored[key], value) if key in restored else value
                    continue
                source = to_local(value)
                if tuple(source.shape) != tuple(map(_length, theirs)):
                    raise ValueError(
                        f"{path} holds {tuple(source.shape)} for {key!r} of {saved_name!r}, not what it recorded"
                    )
                if key not in restored:
                    # A DTensor for a DTensor parameter, its placements included, over host memory. Zeros, the moments
                    # of the experts no token has reached.
                    restored[key] = torch.zeros_like(params[name].data, dtype=source.dtype, device="cpu")
                _copy_shared(to_local(restored[key]), mine, source, theirs)
                filled[name, key] += shared

    # Zeros stand for idle experts alone, never for a moment one of the shards lost.
    for (name, key), count in filled.items():
        if count != stateful[name]:
            raise ValueError(
                f"the saved shards hold {key!r} for {count} of the {stateful[name]} elements of {name!r} "
                "saved with moments"
            )
    # The saved groups need not fit: CP on or off can sort the parameters into other weight-decay groups,
    # and a stateless optimizer (SGD without momentum) leads no parameter to a shard.
    name_of = {param: name for name, param in params.items()}
    param_groups = [
        {**group, "params": [name_of[param] for param in group["params"]]} for group in optimizer.param_groups
    ]
    return {"state": state, "param_groups": param_groups}
