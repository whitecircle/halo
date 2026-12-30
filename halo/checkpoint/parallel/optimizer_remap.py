"""Which part of each global tensor a rank's optimizer shard holds, saved in ``optimizer_meta.pt``, and the state a rank
of another layout reads back through it. DTensor and whole-copy state alone: EP, ETP and PP shards are not placed."""

from __future__ import annotations

import itertools
import os
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from halo.checkpoint.format import OPTIMIZER_META_FILE, optimizer_shard_filename
from halo.distributed.mesh import MeshDim, mesh_dim_names, model_tp_mesh
from halo.distributed.tensor_parallel.plain_params import hand_sliced_dims
from halo.log import KEY_PREVIEW_COUNT
from halo.models.introspection.unwrapping import plain_adapter_key
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import get_global_world_size

# The fingerprint keys that move shard boundaries and nothing else: names, global shapes and expert ownership stay.
REMAPPABLE_FIELDS = frozenset(
    {"world_size", "cp_size", "tp_size", "hsdp", "nvlink_domain_size", "expert_replica_size"}
)
_DP_MESH_DIMS = frozenset({MeshDim.DP, MeshDim.DP_REPLICATE, MeshDim.DP_SHARD})

# The half-open global index ranges a rank's local indices run through along one dim. A packed TP style takes a block
# out of every fused projection, so there can be several.
Runs = tuple[tuple[int, int], ...]
# One :data:`Runs` per dim.
Slice = tuple[Runs, ...]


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


def trainable_slices(model: nn.Module) -> dict[str, tuple[tuple[int, ...], Slice]]:
    """``{name: (global shape, this rank's slice)}`` of the trainable parameters. Raises ``ValueError`` on one whose
    local shape its placements do not explain."""
    tp_mesh, sliced_dims = model_tp_mesh(model), hand_sliced_dims(model)
    slices = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        shape = list(param.shape)
        held: list[Runs] = [((0, size),) for size in shape]
        by_hand = next((dim for suffix, dim in sliced_dims.items() if name.endswith(suffix)), None)
        if by_hand is not None and tp_mesh is not None:
            size, tp_rank = shape[by_hand], tp_mesh.get_local_rank()
            held[by_hand] = ((tp_rank * size, (tp_rank + 1) * size),)
            shape[by_hand] = size * tp_mesh.size()
        if isinstance(param.data, DTensor):
            held = _dtensor_slice(param.data, held)
        local_shape = tuple(to_local(param.data).shape)
        if tuple(map(_length, held)) != local_shape:
            raise ValueError(f"{name!r} holds {local_shape} of {tuple(shape)}, which its placements do not explain")
        slices[name] = (tuple(shape), tuple(held))
    return slices


def shard_placement(model: nn.Module, osd: Mapping[str, Any]) -> dict[str, Any]:
    """What ``osd``, this rank's shard, holds of each global tensor. Raises ``ValueError`` on state that is neither a
    scalar nor shaped like its parameter, which no slice of the parameter describes."""
    slices, params = trainable_slices(model), dict(model.named_parameters())
    tracked = tracked_fqns(osd)
    if unknown := sorted((tracked | set(osd["state"])) - set(slices)):
        raise ValueError(f"state under names that are no trainable parameter: {unknown[:KEY_PREVIEW_COUNT]}")
    for fqn, state in osd["state"].items():
        for key, value in state.items():
            if torch.is_tensor(value) and value.dim() and to_local(value).shape != to_local(params[fqn].data).shape:
                raise ValueError(f"{key!r} of {fqn!r} is not shaped like its parameter")
    shapes = {fqn: slices[fqn][0] for fqn in sorted(tracked)}
    # Aligned with the shapes and one object per distinct slice, so the pickled table stays small on a wide world.
    distinct: dict[Slice, Slice] = {}
    held = [distinct.setdefault(slices[fqn][1], slices[fqn][1]) if fqn in osd["state"] else None for fqn in shapes]
    return {"shapes": shapes, "held": held}


def gather_placements(local: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """COLLECTIVE: the world's :func:`shard_placement` as one table; None when any rank has none or tracks parameters
    of its own."""
    placements: list[Mapping[str, Any] | None] = [local] * get_global_world_size()
    if dist.is_initialized():
        dist.all_gather_object(placements, local)
    if any(placement is None or placement["shapes"] != placements[0]["shapes"] for placement in placements):
        return None
    return {
        "shapes": placements[0]["shapes"],
        "ranks": [placement["held"] for placement in placements],
    }


def remap_refusal(placements: Mapping[str, Any] | None, changed: Collection[str], model: nn.Module) -> str | None:
    """Why a checkpoint whose fingerprint differs in ``changed`` cannot be read back in full onto ``model``; None when
    it can. Rank-local, from the table alone; raises as :func:`trainable_slices` does."""
    if fixed := sorted(set(changed) - REMAPPABLE_FIELDS):
        return f"{', '.join(fixed)} changed, and only {', '.join(sorted(REMAPPABLE_FIELDS))} can"
    if placements is None:
        return (
            f"{OPTIMIZER_META_FILE} places no shards: an earlier release wrote it, or an EP, ETP or PP run, or an "
            "optimizer whose state is not shaped like its parameters"
        )
    live = {plain_adapter_key(name): shape for name, (shape, _) in trainable_slices(model).items()}
    # CP spells the names below its wrapper one level deeper, so both sides are compared without it.
    shapes = {plain_adapter_key(name): shape for name, shape in placements["shapes"].items()}
    if unmatched := sorted(name for name in live.keys() | shapes.keys() if shapes.get(name) != live.get(name)):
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


def _copy_shared(target: torch.Tensor, mine: Slice, source: torch.Tensor, theirs: Slice) -> int:
    """Copy what both slices hold from ``source`` into ``target``; returns how many elements that was."""
    copied = 0
    for spans in itertools.product(*map(_shared_spans, mine, theirs)):
        part = target[tuple(slice(to, to + length) for to, _, length in spans)]
        part.copy_(source[tuple(slice(at, at + length) for _, at, length in spans)])
        copied += part.numel()
    return copied


def _shards_to_read(
    checkpoint: str, held: dict[str, tuple[Slice | None, ...]], live: dict[str, Slice]
) -> dict[int, list[str]]:
    """``{saving rank: parameters to read from its shard}`` covering ``live``, from what every saving rank ``held`` of
    each. Of the replicas holding one slice it takes the first on this node's disk; raises where none is."""
    # One listing for every shard: a wide world has thousands, on shared storage.
    files = set(os.listdir(checkpoint))
    on_disk = [optimizer_shard_filename(rank) in files for rank in range(len(next(iter(held.values()), ())))]
    by_presence = sorted(range(len(on_disk)), key=lambda rank: not on_disk[rank])
    # A rank's shard records one object per distinct slice, so parameters of one shape are searched for once.
    alike: dict[tuple, list[str]] = defaultdict(list)
    for name, mine in live.items():
        alike[mine, tuple(map(id, held[name]))].append(name)
    reads: dict[int, list[str]] = defaultdict(list)
    for (mine, _), names in alike.items():
        holders: dict[Slice, int] = {}
        for rank in by_presence:
            if (theirs := held[names[0]][rank]) is not None:
                holders.setdefault(theirs, rank)
        overlapping = [rank for theirs, rank in holders.items() if all(map(_shared_spans, mine, theirs))]
        # A rank whose own slice is empty still takes the step count, from any holder.
        for rank in overlapping or list(holders.values())[:1]:
            reads[rank] += names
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
    params, slices = dict(model.named_parameters()), trainable_slices(model)
    # Keyed without the CP levels, which the run and the checkpoint spell differently when one of them has CP on.
    live_names = {plain_adapter_key(name): name for name in slices}
    saved_names = {plain_adapter_key(name): name for name in placements["shapes"]}
    held = dict(zip(saved_names, zip(*placements["ranks"], strict=True), strict=True))
    live = {name: slices[live_name][1] for name, live_name in live_names.items()}
    state: dict[str, dict[str, Any]] = {}
    covered: Counter[tuple[str, str]] = Counter()
    for rank, names in _shards_to_read(checkpoint, held, live).items():
        path = os.path.join(checkpoint, optimizer_shard_filename(rank))
        try:
            shard = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception as error:
            raise RuntimeError(f"Unreadable optimizer shard {path}: {type(error).__name__}: {error}") from error
        for name in names:
            mine, theirs = live[name], held[name][rank]
            restored = state.setdefault(live_names[name], {})
            for key, value in shard["state"][saved_names[name]].items():
                if not torch.is_tensor(value) or not value.dim():
                    restored.setdefault(key, value.clone() if torch.is_tensor(value) else value)
                    continue
                source = to_local(value)
                if tuple(source.shape) != tuple(map(_length, theirs)):
                    raise ValueError(
                        f"{path} holds {tuple(source.shape)} for {key!r} of {name!r}, not what it recorded"
                    )
                if key not in restored:
                    # A DTensor for a DTensor parameter, its placements included, over host memory.
                    restored[key] = torch.empty_like(params[live_names[name]].data, dtype=source.dtype, device="cpu")
                covered[live_names[name], key] += _copy_shared(to_local(restored[key]), mine, source, theirs)

    for name, restored in state.items():
        for key, value in restored.items():
            if not torch.is_tensor(value) or not value.dim():
                continue
            if covered[name, key] != to_local(value).numel():
                raise ValueError(
                    f"the saved shards cover {covered[name, key]} of the {to_local(value).numel()} elements this rank "
                    f"holds of {key!r} of {name!r}"
                )
    # The saved groups need not fit: CP on or off can sort the parameters into other weight-decay groups,
    # and a stateless optimizer (SGD without momentum) leads no parameter to a shard.
    name_of = {param: name for name, param in params.items()}
    param_groups = [
        {**group, "params": [name_of[param] for param in group["params"]]} for group in optimizer.param_groups
    ]
    return {"state": state, "param_groups": param_groups}
