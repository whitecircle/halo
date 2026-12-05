"""The closed hub-conversion op vocabulary and a checkpoint key plan translated into it for the lazy loaders. Each op
acts on one declared dim, so the expert planner keeps its ranged reads; an entry using any other op raises at
translation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol, runtime_checkable

import torch
from transformers.core_model_loading import (
    Chunk,
    Concatenate,
    Inkling2LoopDequantizeExperts,
    Inkling2LoopMergeMessageQueries,
    Inkling2UnpadVocab,
    Interleave,
    PermuteForRope,
    WeightConverter,
    rename_source_key,
)
from transformers.integrations.mxfp4 import Mxfp4Dequantize, convert_moe_packed_tensors

from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX
from halo.kernels.lowp.static_fp8 import dequantize_static_fp8
from halo.model_loading.checkpoint_keys import CheckpointKeyPlan, ConversionGroup, is_expert_bank_merge


@dataclass(frozen=True)
class Deinterleave:
    """Undo an element-interleaved pair layout along ``dim``; the exact inverse of transformers' ``Interleave``."""

    dim: int

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        shape = list(tensor.shape)
        shape[self.dim : self.dim + 1] = [shape[self.dim] // 2, 2]
        return tensor.reshape(shape).transpose(self.dim, self.dim + 1).reshape(tensor.shape).contiguous()


@dataclass(frozen=True)
class TakeChunk:
    """One equal chunk of the tensor along ``dim``: the per-target half of a fan-out entry."""

    dim: int
    index: int
    count: int

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.chunk(tensor, self.count, dim=self.dim)[self.index].contiguous()


@dataclass(frozen=True)
class TakeRows:
    """The first ``rows`` rows on dim 0, equal to transformers' ``Inkling2UnpadVocab``: the release stores its
    unembedding padded past the real vocabulary, which the live head holds unpadded."""

    rows: int

    @property
    def dim(self) -> int:
        return 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[: self.rows].contiguous()


@dataclass(frozen=True)
class PermuteRope:
    """Complex-RoPE (interleaved-pair) rows to split-halves on dim 0, equal to transformers' ``PermuteForRope``."""

    n_heads: int
    inverse: bool = False

    @property
    def dim(self) -> int:
        return 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        half = tensor.shape[0] // self.n_heads // 2
        head_shape = (2, half) if self.inverse else (half, 2)
        permuted = tensor.reshape(self.n_heads, *head_shape, *tensor.shape[1:]).transpose(1, 2)
        return permuted.reshape(tensor.shape).contiguous()


@runtime_checkable
class FanIn(Protocol):
    """An op that leads a multi-source pipeline: the materializer reads ``siblings`` (further disk keys, in declared
    order) with the first source's read, whole or ranged, and the op combines them. Every other op is a callable on
    one tensor."""

    @property
    def siblings(self) -> tuple[str, ...]: ...

    @property
    def dim(self) -> int:
        """The first dim the op changes, which an expert-sharded read must not split."""
        ...

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor: ...


@dataclass(frozen=True)
class Concat:
    """Fan-in of a multi-source entry, mirroring transformers' ``Concatenate``."""

    dim: int
    siblings: tuple[str, ...]

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat([first, *siblings], dim=self.dim)


@dataclass(frozen=True)
class MergeMessageQueries:
    """Fan-in of Inkling-2-Mini's message queries, mirroring transformers' ``Inkling2LoopMergeMessageQueries``: the
    release's ``[2 * L, H]`` query-and-MLP queries (the first source) and key-and-value queries (``siblings``) into the
    live ``[L, 4, H]``, each looped layer's query, key, value and MLP queries in that order."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        return 0

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        (key_value,) = siblings
        queries, key_value = first.unflatten(0, (-1, 2)), key_value.unflatten(0, (-1, 2))
        return torch.cat([queries[:, :1], key_value, queries[:, 1:]], dim=1).contiguous()


def merges_message_queries(entry) -> bool:
    return isinstance(entry, WeightConverter) and any(
        isinstance(op, Inkling2LoopMergeMessageQueries) and not op.inverse for op in entry.operations
    )


@dataclass(frozen=True)
class DequantizeLoopExperts:
    """Fan-in of an Inkling-2-Mini release expert tensor, mirroring transformers' ``Inkling2LoopDequantizeExperts``:
    the packed ``w13``/``w2`` weight (the first source) with its block scales, and on an NVFP4 layer its per-expert
    ``amax`` and the ``outer_scale_denominator`` (``siblings``), decoded at fp32. ``from_pretrained`` rounds the result
    to the parameter's bf16; an fp32-master reread keeps it whole. Planned only by that reread, which reads each tensor
    whole: the denominator has no expert dim to range over."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        return 0

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(siblings) not in (1, 3):
            raise ValueError(
                f"Inkling-2-Mini expert tensor with siblings {self.siblings}: expected its block scales, and on an "
                "NVFP4 layer also its amax and outer_scale_denominator. Plan it through lazy_key_mapping, which "
                "passes the siblings the checkpoint stores for the layer."
            )
        scale, *nvfp4 = siblings
        num_experts, rows = first.shape[:2]
        block_scale = scale.float()
        if not nvfp4:
            values = first.float().view(*block_scale.shape, 32) * torch.exp2(block_scale - 127)[..., None]
            return values.reshape(num_experts, rows, -1)
        amax, denominator = nvfp4
        e2m1 = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES, device=first.device)
        byte = torch.arange(256, device=first.device)
        byte_to_values = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
        values = byte_to_values[first.to(torch.uint8).long()].view(*block_scale.shape, 16) * block_scale[..., None]
        values = values * (amax.float() / denominator.float())[:, None, None, None]
        return values.reshape(num_experts, rows, -1)


def dequantizes_loop_experts(entry) -> bool:
    """Whether ``entry`` is transformers' Inkling-2-Mini expert dequantize, four release sources into one weight."""
    return isinstance(entry, WeightConverter) and any(
        isinstance(op, Inkling2LoopDequantizeExperts) for op in entry.operations
    )


# The projections a native MXFP4 gpt-oss checkpoint stores as ``<proj>_blocks`` and ``<proj>_scales``.
MXFP4_PROJECTIONS = ("gate_up_proj", "down_proj")


@dataclass(frozen=True)
class Mxfp4Decode:
    """Fan-in of a native MXFP4 expert tensor: leads the ``<proj>_blocks`` pipeline (uint8 ``[E, R, G, 16]``), with
    ``siblings`` its ``<proj>_scales`` key (uint8 e8m0 ``[E, R, G]``), and decodes with transformers'
    ``convert_moe_packed_tensors`` into gpt-oss's bf16 matmul layout ``[E, G * 32, R]``. The ranged read of the expert
    dim stands, and it brings in the packed blocks and scales of every expert the rank owns. The decode takes one
    expert at a time, so the unpacked values of a single expert are live at once."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        """It never touches the expert dim 0."""
        return 1

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        blocks, (scales,) = first, siblings
        if blocks.dtype != torch.uint8 or scales.dtype != torch.uint8 or blocks.shape[:-1] != scales.shape:
            raise ValueError(
                f"MXFP4 expert tensor {self.siblings[0]!r}: expected uint8 blocks [E, R, G, 16] and uint8 scales "
                f"[E, R, G], got {blocks.dtype} {tuple(blocks.shape)} and {scales.dtype} {tuple(scales.shape)}."
            )
        experts, rows, groups, width = blocks.shape
        out = torch.empty(experts, groups * 2 * width, rows, dtype=torch.bfloat16, device=blocks.device)
        for e in range(experts):
            out[e] = convert_moe_packed_tensors(blocks[e : e + 1], scales[e : e + 1])[0]
        return out


def is_mxfp4_dequantize(entry) -> bool:
    """Whether ``entry`` is transformers' MXFP4 dequantize: ``<proj>_blocks`` and ``<proj>_scales`` into ``<proj>``."""
    return isinstance(entry, WeightConverter) and any(isinstance(op, Mxfp4Dequantize) for op in entry.operations)


def mxfp4_dequantize_conversions() -> list[WeightConverter]:
    """The entries ``from_pretrained`` plans a native MXFP4 checkpoint with under ``Mxfp4Config(dequantize=True)``, as
    transformers' quantizer declares them. The op is a marker here: the lazy loaders decode with :class:`Mxfp4Decode`."""
    return [
        WeightConverter(
            source_patterns=[f"{proj}_blocks", f"{proj}_scales"],
            target_patterns=proj,
            operations=[Mxfp4Dequantize(None)],
        )
        for proj in MXFP4_PROJECTIONS
    ]


@dataclass(frozen=True)
class StaticFp8Decode:
    """Fan-in of a static-FP8 release tensor (Mistral 3/4): the float8_e4m3fn weight, the first source, with
    ``siblings`` its ``<key>_scale_inv``, read by the same plan, so an expert-sharded read brings this rank's entries of
    a bank's per-expert scale vector. :func:`dequantize_static_fp8` decodes it, the bf16 converter's math, on the device
    the read landed on."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        """Elementwise, so it changes no dim; reported as 1, never the expert dim 0 a sharded read splits."""
        return 1

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        (scale,) = siblings
        name = self.siblings[0].removesuffix(SCALE_SUFFIX)
        if first.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"Static-FP8 tensor {name!r}: expected float8_e4m3fn values beside {self.siblings[0]!r}, got "
                f"{first.dtype}. The checkpoint is not the static-FP8 release its config declares."
            )
        return dequantize_static_fp8(first, scale, name)


_TensorOp = Deinterleave | TakeChunk | PermuteRope | TakeRows
# A converted disk key's targets: (canonical key, op pipeline) per target.
ConvertTargets = tuple[tuple[str, tuple[FanIn | _TensorOp, ...]], ...]


def _op_kind(op) -> str:
    if isinstance(op, Interleave):
        return "interleave" if not op.inverse else "interleave_inverse"
    if isinstance(op, PermuteForRope):
        return "permute_rope"
    if isinstance(op, Concatenate):
        return "concat"
    if isinstance(op, Inkling2UnpadVocab):
        return "unpad_vocab" if not op.inverse else "unpad_vocab_inverse"
    return "chunk" if isinstance(op, Chunk) else type(op).__name__


def _permute_rope(op: PermuteForRope, config, entry: WeightConverter) -> PermuteRope:
    """The head count transformers' op reads: ``config[.subconfig_key]``'s ``num_attention_heads``, default 1."""
    if config is None or op.permute_layer_names is None:
        raise ValueError(
            f"PermuteForRope for {entry.source_patterns[0]!r} needs the model config for its head "
            f"count and the target names it permutes; got config={config is not None}, "
            f"permute_layer_names={op.permute_layer_names!r}."
        )
    source = getattr(config, op.subconfig_key, config) if op.subconfig_key else config
    return PermuteRope(getattr(source, "num_attention_heads", 1), inverse=op.inverse)


def translate_converter(entry: WeightConverter, config=None) -> tuple[tuple[tuple[_TensorOp, ...], ...], int | None]:
    """A ``WeightConverter`` → its op pipeline per target and a fan-in's concat dim (``None`` for one source).
    Supported: ``[Interleave]``, ``[Chunk]``, ``[Interleave, Chunk]``, ``[Chunk, PermuteForRope]``,
    ``[Inkling2UnpadVocab]``, and ``[Concatenate]`` over several sources; anything else is refused rather than
    materialized incorrectly."""
    ops = tuple(entry.operations)
    targets = tuple(entry.target_patterns)
    multi_source = len(entry.source_patterns) > 1
    kinds = tuple(_op_kind(op) for op in ops)
    concat_dim = None
    if multi_source and (kinds != ("concat",) or len(targets) != 1):
        raise ValueError(
            f"Unsupported multi-source conversion entry {entry.source_patterns} with ops {list(kinds)} → "
            f"{len(targets)} target(s): the lazy loaders express a multi-source entry only as one "
            f"Concatenate into one target."
        )
    if kinds == ("concat",) and multi_source:
        pipelines = ((),)
        concat_dim = ops[0].dim
    elif kinds == ("interleave",) and len(targets) == 1:
        pipelines = ((Deinterleave(ops[0].dim),),)
    elif kinds == ("unpad_vocab",) and len(targets) == 1:
        if config is None:
            raise ValueError(f"Inkling2UnpadVocab for {entry.source_patterns[0]!r} needs the model config's vocab.")
        pipelines = ((TakeRows(config.get_text_config().unpadded_vocab_size),),)
    elif kinds == ("chunk",) and len(targets) > 1:
        pipelines = tuple((TakeChunk(ops[0].dim, i, len(targets)),) for i in range(len(targets)))
    elif kinds == ("interleave", "chunk") and len(targets) > 1:
        pipelines = tuple(
            (Deinterleave(ops[0].dim), TakeChunk(ops[1].dim, i, len(targets))) for i in range(len(targets))
        )
    elif kinds == ("chunk", "permute_rope") and len(targets) > 1:
        permute = _permute_rope(ops[1], config, entry)
        pipelines = tuple(
            (
                TakeChunk(ops[0].dim, i, len(targets)),
                *((permute,) if any(name in t for name in ops[1].permute_layer_names) else ()),
            )
            for i, t in enumerate(targets)
        )
    else:
        raise ValueError(
            f"Unsupported conversion ops {list(kinds)} → {len(targets)} target(s) for "
            f"{entry.source_patterns[0]!r}: the lazy loaders support Interleave/Chunk/PermuteForRope/"
            f"Inkling2UnpadVocab pipelines and a multi-source Concatenate only."
        )
    return pipelines, concat_dim


def _group_targets(group: ConversionGroup, config) -> dict[str, ConvertTargets]:
    """The disk keys of one live converter group → their targets with ops; a fan-in's on its first source."""
    if is_mxfp4_dequantize(group.converter):
        fan_in = Mxfp4Decode
    elif merges_message_queries(group.converter):
        fan_in = MergeMessageQueries
    elif dequantizes_loop_experts(group.converter):
        return _loop_expert_targets(group)
    else:
        pipelines, concat_dim = translate_converter(group.converter, config)
        if concat_dim is None:
            targets = tuple(zip(group.targets, pipelines, strict=True))
            return {key: targets for key, _ in group.parts}
        fan_in = partial(Concat, concat_dim)
    sources = group.converter.source_patterns
    by_source: dict[str, str] = {}
    for key, pattern in group.parts:
        if pattern in by_source:
            raise ValueError(
                f"Checkpoint keys {by_source[pattern]!r} and {key!r} both match source {pattern!r} of the "
                f"multi-source conversion entry producing {group.targets[0]!r}; only one of them can feed it."
            )
        by_source[pattern] = key
    if len(by_source) != len(sources):
        raise ValueError(
            f"Multi-source conversion entry {sources} → {group.targets[0]!r}: the checkpoint carries "
            f"source(s) {sorted(map(sources.index, by_source))} of {list(range(len(sources)))}, so the "
            f"fan-in would materialize a truncated tensor, or for MXFP4 one it cannot decode."
        )
    first, *siblings = (by_source[pattern] for pattern in sources)
    return {first: ((group.targets[0], (fan_in(tuple(siblings)),)),)}


def _loop_expert_targets(group: ConversionGroup) -> dict[str, ConvertTargets]:
    """An Inkling-2-Mini expert entry: :class:`DequantizeLoopExperts` over the sources the layer stores (weight and
    scales, plus amax and denominator on an NVFP4 layer), then the entry's ``Interleave`` as its single-source form. A
    checkpoint holding the weight alone stores it plain (a bf16 save of a trained run, ``convert_to_bf16.py``'s
    output), which transformers' dequantize passes through, so only the ``Interleave`` applies."""
    ops = [op for op in group.converter.operations if not isinstance(op, Inkling2LoopDequantizeExperts)]
    if [_op_kind(op) for op in ops] not in (["interleave"], []):
        raise ValueError(
            f"Inkling-2-Mini expert entry {group.converter.source_patterns} carries {[_op_kind(op) for op in ops]} "
            "after its dequantize; the lazy loaders follow it with one Interleave or nothing. The entry is "
            "transformers' conversion mapping for inkling2_loop: run the image's pinned transformers (5.24.1), or "
            "teach _loop_expert_targets the new op."
        )
    weight, scale, amax, denominator = group.converter.source_patterns
    by_source = {pattern: key for key, pattern in group.parts}
    deinterleave = tuple(Deinterleave(op.dim) for op in ops)
    if set(by_source) == {weight}:
        return {by_source[weight]: ((group.targets[0], deinterleave),)}
    if weight not in by_source or scale not in by_source or (amax in by_source) != (denominator in by_source):
        raise ValueError(
            f"Inkling-2-Mini expert entry producing {group.targets[0]!r}: the checkpoint carries "
            f"{sorted(by_source)}, which is neither a plain weight, an MXFP8 weight and scales nor an NVFP4 weight, "
            "scales, amax and denominator. Load the release as published, re-downloading a shard that lacks a "
            "sibling, or a save with plain expert weights such as scripts/after_training/convert_to_bf16.py writes."
        )
    siblings = tuple(by_source[pattern] for pattern in (scale, amax, denominator) if pattern in by_source)
    pipeline = (DequantizeLoopExperts(siblings), *deinterleave)
    return {by_source[weight]: ((group.targets[0], pipeline),)}


def lazy_key_mapping(plan: CheckpointKeyPlan, config) -> tuple[dict[str, str], dict[str, ConvertTargets]]:
    """Every disk key → the model key it feeds, and every converted key's targets with ops. An expert-bank merge's keys
    keep their per-expert spelling for the ``ExpertFuser``; a partial or doubled fan-in raises."""
    disk_to_model = dict(plan.renamed_by_key)
    converted: dict[str, ConvertTargets] = {}
    for group in plan.groups:
        if is_expert_bank_merge(group.converter):
            unknown = {type(op).__name__ for op in group.converter.operations} - {"MergeModulelist", "Concatenate"}
            if unknown:
                raise ValueError(
                    f"per-expert conversion entry for {group.targets[0]!r}, {group.converter.source_patterns} "
                    f"carries {sorted(unknown)} — the ExpertFuser only reproduces plain "
                    "MergeModulelist/Concatenate merges, so skipping it would silently "
                    "drop a real conversion"
                )
            for key, _ in group.parts:
                disk_to_model[key], _ = rename_source_key(key, plan.renamings, [], plan.base_model_prefix, plan.live)
            continue
        disk_to_model.update((key, group.targets[0]) for key, _ in group.parts)
        if any(target in plan.live for target in group.targets):
            converted.update(_group_targets(group, config))
    return disk_to_model, converted


def static_fp8_fanout(
    disk_keys: list[str], disk_to_model: dict[str, str], fanout: dict[str, ConvertTargets]
) -> dict[str, ConvertTargets]:
    """``fanout`` with a :class:`StaticFp8Decode` leading the pipeline of every disk key stored beside a
    ``<key>_scale_inv``, which it reads as its sibling. A key whose pipeline already leads with a fan-in raises, as one
    pipeline takes one multi-source read."""
    keys = set(disk_keys)
    planned = dict(fanout)
    for key in disk_keys:
        scale = f"{key}{SCALE_SUFFIX}"
        if scale not in keys:
            continue
        targets = fanout.get(key) or ((disk_to_model.get(key, key), ()),)
        if any(ops and isinstance(ops[0], FanIn) for _, ops in targets):
            raise ValueError(
                f"Static-FP8 tensor {key!r} already leads a multi-source conversion; its decode cannot join it. Convert "
                f"the release with scripts/before_training/convert_mistral4_bf16.py and load the bf16 checkpoint."
            )
        decode = StaticFp8Decode((scale,))
        planned[key] = tuple((target, (decode, *ops)) for target, ops in targets)
    return planned
