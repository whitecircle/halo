"""Planning a lazy EP load: the expert-key vocabulary, the lazy gate, the per-key weight plan and the prologue the EP
and PP lazy loaders share."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum, auto

import torch
import torch.nn as nn
from safetensors import SafetensorError

from halo.checkpoint.reading import (
    FP8_HEADER_DTYPE,
    has_whole_model_weight_file,
    iter_checkpoint_shards,
    read_checkpoint_config,
    resolve_checkpoint_weights,
)
from halo.distributed.expert_parallel.config import EPConfig
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX
from halo.kernels.lowp.static_fp8 import STATIC_FP8_ACTIVATION_SCALE_PATTERN, static_fp8_scale_fits
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.dtype import resolve_load_dtype
from halo.model_loading.lazy_safetensors.conversion import FanIn, static_fp8_fanout
from halo.model_loading.lazy_safetensors.conversion_selection import family_key_mapping
from halo.model_loading.lazy_safetensors.materialization import WeightAction, WeightPlan
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError
from halo.model_loading.parallel.frozen_experts import supports_frozen_experts
from halo.model_loading.parallel.model_source import ModelSource, reject_ep_sharded_checkpoint
from halo.model_loading.quantization_routes import is_native_mxfp4, is_native_static_fp8
from halo.models.moe.config_fields import require_expert_count
from halo.models.moe.expert_layout import HF_FUSED_EXPERT_KEYS
from halo.models.moe.family_specs import (
    experts_container_attrs,
    find_moe_family_spec,
    frozen_expert_sidecar_attrs,
    per_expert_fusion_map,
)
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.filesystem import fs_aware_main_first
from halo.runtime.ranks import get_global_rank, is_global_main_process

logger = logging.getLogger(__name__)

# Derived from the family specs: a hand-written alternation omitting a family's container would mis-plan its keys.
_CONTAINER_ALT = "|".join(re.escape(a) for a in experts_container_attrs())
# A fused 3D expert tensor, expert index on dim 0: GptOss ``[E,H,2M]``, Qwen3/GLM4/LFM2 ``[E,2M,H]``.
FUSED_EXPERT_KEY_PATTERN = re.compile(
    rf"\.(?:{_CONTAINER_ALT})\.({'|'.join(re.escape(k) for k in HF_FUSED_EXPERT_KEYS)})$"
)
# A frozen quantized bank's per-expert sidecar (block scales, NVFP4 amax), sharded on the expert axis with its weight.
_FROZEN_SIDECAR_KEY_PATTERN = re.compile(
    rf"\.(?:{_CONTAINER_ALT})\.({'|'.join(re.escape(k) for k in frozen_expert_sidecar_attrs())})$"
)
# One expert's tensor (``…mlp.experts.N.gate_proj.weight``): (1) the container attribute, (2) the expert index.
PER_EXPERT_KEY_PATTERN = re.compile(rf"\.({_CONTAINER_ALT})\.(\d+)\.")
# An expert index nested under an extra module (``…experts.local_experts.N.linear_fc1``), which neither
# pattern above matches, so the layout would read as FUSED and every expert plan would drop.
_NESTED_EXPERT_KEY_PATTERN = re.compile(rf"\.(?:{_CONTAINER_ALT})\.[A-Za-z_]\w*\.\d+\.")
# Why a checkpoint takes ``from_pretrained``, each a declared route rather than a failure.
LAZY_FAMILY_UNVERIFIED = "lazy_family_unverified"
LAZY_QUANTIZED = "quantized_checkpoint"
LAZY_NESTED_EXPERT_KEYS = "lazy_incompatible_expert_layout"


def static_fp8_release_faults(model_path: str) -> list[str]:
    """What keeps a static-FP8 release from the lazy decode, read off its shard headers: an fp8 tensor with no
    ``<name>_scale_inv`` in its shard, a scale of another layout than one per matrix or one per expert, or a bank's
    scale whose dim 0 is not the expert count. A bank's scale is read through the bank's plan, so an expert-sharded read
    slices it on dim 0 too: ``[E]``, ``[E, 1]`` and ``[E, 1, 1]`` slice, while one scalar for the whole bank (0-d or
    ``[1, 1, 1]``) and ``[1, E, 1]`` do not. The converter takes all of them. A shard this host cannot read is a fault
    too, not a raise: every rank scans before :func:`agree_lazy_load`'s broadcast, which a raising rank would skip."""
    faults = []
    try:
        faults.extend(_static_fp8_header_faults(model_path))
    except (OSError, ValueError, SafetensorError) as unread:
        faults.append(f"a shard cannot be read here ({type(unread).__name__}: {unread})")
    return faults


def _static_fp8_header_faults(model_path: str) -> Iterator[str]:
    for shard, reader in iter_checkpoint_shards(model_path):
        names = set(reader.keys())
        for name in sorted(names):
            header = reader.get_slice(name)
            if header.get_dtype() != FP8_HEADER_DTYPE:
                continue
            scale = f"{name}{SCALE_SUFFIX}"
            if scale not in names:
                yield f"{name} has no {scale} in {shard}"
                continue
            shape, scale_shape = tuple(header.get_shape()), tuple(reader.get_slice(scale).get_shape())
            if not static_fp8_scale_fits(shape, scale_shape):
                yield f"{name} {list(shape)} has a scale of shape {list(scale_shape)}"
            elif len(shape) == 3 and (not scale_shape or scale_shape[0] != shape[0]):
                yield (
                    f"{name} {list(shape)} has a scale of shape {list(scale_shape)}, whose dim 0 is not the bank's "
                    f"{shape[0]} experts, so an expert-sharded read cannot take this rank's entries"
                )


class ExpertKeyLayout(Enum):
    FUSED = auto()  # 3D tensors with the expert dim: sliced directly
    PER_EXPERT = auto()  # one key per expert: this rank's read and fused

    @staticmethod
    def detect(weight_map: dict[str, str]) -> ExpertKeyLayout:
        """The layout of the first expert key, FUSED for a checkpoint with none (a no-op)."""
        for key in weight_map:
            if FUSED_EXPERT_KEY_PATTERN.search(key):
                return ExpertKeyLayout.FUSED
            if PER_EXPERT_KEY_PATTERN.search(key):
                return ExpertKeyLayout.PER_EXPERT
        return ExpertKeyLayout.FUSED


def lazy_load_blocker(model_path: str, *, frozen_quantized_experts: bool = False) -> str | None:
    """Why the lazy loaders cannot materialize this checkpoint, ``None`` when they can or neither config nor index
    reads. Checkpoint-native quantization counts, as its scale tensors map to nothing live and the experts would load
    as garbage unseen, except gpt-oss's MXFP4 and Mistral 4's static FP8, which the loaders decode, and a family's
    release layout that ``frozen_quantized_experts`` gives its slots. A static-FP8 release whose headers miss a scale
    or carry one the expert-sharded read cannot slice (:func:`static_fp8_release_faults`), or whose experts are stored
    per expert, counts as quantized, logged from the global main process."""
    try:
        config = read_checkpoint_config(model_path, missing_ok=True) or {}
    except (OSError, ValueError):
        config = {}
    spec = find_moe_family_spec(config.get("model_type"))
    if spec is not None and not spec.supports_lazy_loading:
        return LAZY_FAMILY_UNVERIFIED
    frozen = frozen_quantized_experts and supports_frozen_experts(spec)
    quantization = config.get("quantization_config")
    static_fp8 = is_native_static_fp8(spec, quantization)
    if quantization and not is_native_mxfp4(spec, quantization) and not static_fp8 and not frozen:
        return LAZY_QUANTIZED
    try:
        weight_map = resolve_checkpoint_weights(model_path).require_safetensors("checkpoint").weight_map
    except (FileNotFoundError, KeyError, OSError, ValueError):
        return LAZY_QUANTIZED if static_fp8 else None
    if static_fp8:
        faults = (
            static_fp8_release_faults(model_path)
            if ExpertKeyLayout.detect(weight_map) == ExpertKeyLayout.FUSED
            else ["its experts are stored per expert, which the expert fuser would read undecoded"]
        )
        if faults:
            if is_global_main_process():
                logger.warning(
                    f"{model_path} declares static FP8, but the lazy loaders cannot decode it ({len(faults)} fault(s), "
                    f"first: {faults[0]}). The run refuses its fp8 weights: convert it with "
                    f"scripts/before_training/convert_mistral4_bf16.py and load the bf16 copy."
                )
            return LAZY_QUANTIZED
    return LAZY_NESTED_EXPERT_KEYS if nested_expert_keys(weight_map) else None


def nested_expert_keys(keys: Iterable[str]) -> list[str]:
    """Keys whose expert index sits under an extra module, which the planner would read as whole tensors."""
    return [key for key in keys if _NESTED_EXPERT_KEY_PATTERN.search(key)]


def is_lazy_loadable(model_path: str, *, frozen_quantized_experts: bool = False) -> bool:
    return lazy_load_blocker(model_path, frozen_quantized_experts=frozen_quantized_experts) is None


def agree_lazy_load(source: ModelSource, *, frozen_quantized_experts: bool = False) -> bool:
    """COLLECTIVE: refuse an EP-sharded ``source``, then return whether every rank streams it lazily. Rank 0 decides,
    as the branches enter different collectives and a per-rank probe of a partially populated cache would split
    them."""
    reject_ep_sharded_checkpoint(source)
    return broadcast_from_rank0(
        has_whole_model_weight_file(source.local_dir, safetensors_only=True)
        and is_lazy_loadable(source.local_dir, frozen_quantized_experts=frozen_quantized_experts)
    )


class WeightPlanner:
    """Classify each checkpoint key into a :class:`WeightAction`: a fused expert tensor is this rank's
    ``EXPERT_SHARD`` slice, a per-expert key ``REPLICATE`` when local and ``IGNORE`` otherwise, and
    everything else ``REPLICATE``. ``ep_config=None`` shards no experts: the whole-checkpoint plan.
    """

    def __init__(self, ep_config: EPConfig | None):
        # An unfinalized config would plan every expert key as a full replicate on a job that asked for EP.
        if ep_config is not None and ep_config.expert_start_idx is None:
            raise RuntimeError(
                "WeightPlanner received an EPConfig whose expert assignment is not finalized "
                "(expert_start_idx is None); every expert key would be planned as a full replicate. "
                "Call EPConfig.finalize_expert_assignment(num_experts) before building the plan, or "
                "pass ep_config=None for a load that deliberately shards no experts."
            )
        self.start = ep_config.expert_start_idx if ep_config is not None else None
        self.end = ep_config.expert_end_idx if ep_config is not None else None
        self.num_experts = ep_config.num_experts if ep_config is not None else None

    def build(
        self,
        weight_map: dict[str, str],
        disk_to_model: dict[str, str],
        model_keys: set[str],
        fanout: dict[str, tuple] | None = None,
        ignore_unexpected: Iterable[str] = (),
    ) -> list[WeightPlan]:
        """One plan per key aligning to a model tensor; others warn unless ``ignore_unexpected`` matches."""
        plans: list[WeightPlan] = []
        claimed_by: dict[str, str] = {}
        unexpected: list[str] = []
        fanout = fanout or {}
        ignored = [re.compile(pattern) for pattern in ignore_unexpected]
        # A fan-in's siblings are read by its first source's plan, never on their own.
        consumed = {
            sibling
            for targets in fanout.values()
            for _, ops in targets
            for op in ops
            if isinstance(op, FanIn)
            for sibling in op.siblings
        }

        for disk_key, shard_file in weight_map.items():
            if disk_key in consumed:
                continue
            targets = fanout.get(disk_key) or ((disk_to_model.get(disk_key, disk_key), ()),)
            claimed = False
            for model_key, ops in targets:
                if model_key not in model_keys:
                    continue
                if model_key in claimed_by:
                    raise RuntimeError(
                        f"Checkpoint keys {claimed_by[model_key]!r} and {disk_key!r} both align to "
                        f"model tensor {model_key!r}; only one of them can be the weight it holds. "
                        f"Check the checkpoint-to-model key mapping (hub renames / conversion entries)."
                    )

                # Classified on the canonical key: a converted family's disk spelling (Inkling's
                # ``w13_weight``) never matches the fused-expert pattern.
                action, shard_dim, start, end = self._classify(model_key)
                if action == WeightAction.EXPERT_SHARD and any(op.dim == shard_dim for op in ops):
                    raise ValueError(
                        f"Conversion op on the expert shard axis for {disk_key!r} — the ranged "
                        f"per-expert read cannot commute with it."
                    )
                plans.append(
                    WeightPlan(
                        action,
                        shard_file,
                        disk_key,
                        model_key,
                        shard_dim,
                        start,
                        end,
                        ops,
                        shard_total=self.num_experts or 0,
                    )
                )
                claimed_by[model_key] = disk_key
                claimed = True

            if not (
                claimed
                or self._is_expected_per_expert_key(disk_key)
                or any(pattern.search(disk_key) for pattern in ignored)
            ):
                unexpected.append(disk_key)

        if unexpected:
            logger.warning(
                f"{len(unexpected)} checkpoint key(s) align to no model tensor and will not be loaded "
                f"(from_pretrained reports these as unexpected keys). First few: {sorted(unexpected)[:KEY_PREVIEW_COUNT]}"
            )

        return plans

    def _classify(self, model_key: str) -> tuple[WeightAction, int, int, int]:
        if self.start is None or self.end is None:
            return WeightAction.REPLICATE, 0, 0, 0

        if FUSED_EXPERT_KEY_PATTERN.search(model_key) or _FROZEN_SIDECAR_KEY_PATTERN.search(model_key):
            return WeightAction.EXPERT_SHARD, 0, self.start, self.end

        m = PER_EXPERT_KEY_PATTERN.search(model_key)
        if m:
            expert_idx = int(m.group(2))
            if self.start <= expert_idx < self.end:
                return WeightAction.REPLICATE, 0, 0, 0
            return WeightAction.IGNORE, 0, 0, 0

        return WeightAction.REPLICATE, 0, 0, 0

    def _is_expected_per_expert_key(self, disk_key: str) -> bool:
        """A per-expert key the fuser consumes; an undeclared suffix or an index past the count still reports."""
        m = PER_EXPERT_KEY_PATTERN.search(disk_key)
        if not m:
            return False
        if disk_key[m.end() :] not in per_expert_fusion_map():
            return False
        return self.num_experts is None or int(m.group(2)) < self.num_experts


@dataclass(frozen=True)
class LazyLoadPlan:
    """The meta shell and whole-checkpoint weight plan both lazy loaders start from."""

    model: nn.Module
    plans: list[WeightPlan]
    weight_map: dict[str, str]
    shard_files: list[str]
    missing_shard_files: list[str]
    expert_layout: ExpertKeyLayout
    disk_to_model: dict[str, str]
    model_keys: set[str]
    dtype: torch.dtype | None


def lazy_load_prologue(
    model_path: str,
    config,
    ep_config: EPConfig | None,
    *,
    dtype,
    meta_init_phase: str,
    build_meta_shell: Callable[[bool], nn.Module],
) -> LazyLoadPlan:
    """COLLECTIVE-EQUIVALENT (``meta_init_phase`` is a store rendezvous): what the lazy loaders need before the first
    rank-local read. ``build_meta_shell`` receives whether the index names shard files this filesystem lacks."""
    rank = get_global_rank()
    dtype = resolve_load_dtype(dtype, config)
    if ep_config is not None and ep_config.num_experts is None:
        ep_config.finalize_expert_assignment(require_expert_count(config))
    stored = read_checkpoint_config(model_path, missing_ok=True) or {}
    stored_spec = find_moe_family_spec(stored.get("model_type"))
    native_mxfp4 = is_native_mxfp4(stored_spec, stored.get("quantization_config"))
    native_static_fp8 = is_native_static_fp8(stored_spec, stored.get("quantization_config"))
    if native_mxfp4 or native_static_fp8:
        # The weights load decoded to bf16. Dropped before the shell, so transformers builds no MXFP4 or FP8 quantizer
        # whatever its kernels allow, and the model's config, which every save writes, no longer claims either.
        if getattr(config, "quantization_config", None) is not None:
            del config.quantization_config
        decoded = (
            "MXFP4 checkpoint: decoding its experts" if native_mxfp4 else "static-FP8 checkpoint: decoding its weights"
        )
        logger.info(f"[Rank {rank}] Native {decoded} to bf16 while loading")

    checkpoint = resolve_checkpoint_weights(model_path).require_safetensors("checkpoint")
    weight_map, shard_files = checkpoint.weight_map, list(checkpoint.shard_files)
    expert_layout = ExpertKeyLayout.detect(weight_map)
    missing_shard_files = checkpoint.absent_shard_files()
    logger.info(f"[Rank {rank}] {len(weight_map)} keys, {len(shard_files)} shards, format={expert_layout.name}")

    logger.info(f"[Rank {rank}] Instantiating model on meta device...")
    with fs_aware_main_first(meta_init_phase):
        try:
            model = build_meta_shell(bool(missing_shard_files))
        except MetaShellBuildError as e:
            raise RuntimeError(
                f"{e} There is no safe fallback: instantiating this architecture from the checkpoint would "
                f"materialize every tensor in host RAM. Under EP, load it with ep_lazy_loading=False; a pipeline "
                f"stage has no whole-model load, so the architecture cannot run under PP."
            ) from e

    model_keys = set(model.state_dict().keys())
    disk_to_model, conversion_fanout = family_key_mapping(model, list(weight_map.keys()), native_mxfp4=native_mxfp4)
    ignore_unexpected = list(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ())
    if native_static_fp8:
        # Each fp8 key reads its ``_scale_inv`` with it. The activation scales describe the fp8 forward alone.
        conversion_fanout = static_fp8_fanout(list(weight_map), disk_to_model, conversion_fanout)
        ignore_unexpected.append(STATIC_FP8_ACTIVATION_SCALE_PATTERN)
    plans = WeightPlanner(ep_config).build(
        weight_map,
        disk_to_model,
        model_keys,
        fanout=conversion_fanout,
        ignore_unexpected=ignore_unexpected,
    )
    return LazyLoadPlan(
        model=model,
        plans=plans,
        weight_map=weight_map,
        shard_files=shard_files,
        missing_shard_files=missing_shard_files,
        expert_layout=expert_layout,
        disk_to_model=disk_to_model,
        model_keys=model_keys,
        dtype=dtype,
    )
