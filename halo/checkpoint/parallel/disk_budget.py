"""The disk a training save needs against the free space of its output volume, judged before the first step."""

import copy
import logging
import math
import os

import torch
import torch.distributed as dist
from transformers import PreTrainedModel
from transformers.trainer_utils import sort_checkpoints

from halo.checkpoint.format import OPTIMIZER_META_FILE, OPTIMIZER_STATE_FILES
from halo.checkpoint.parallel.context import CheckpointContext
from halo.checkpoint.parallel.optimizer import expert_replica_writer
from halo.checkpoint.parallel.save import saves_adapters_only
from halo.distributed.expert_parallel.moe_layer.expert_lora import expert_lora_checkpoint_shapes, expert_lora_layers
from halo.hardware import free_disk_bytes
from halo.model_loading.lazy_safetensors.meta_shell import MetaShellBuildError, config_only_parameter_bytes
from halo.models.introspection.unwrapping import base_transformers_model, unwrap_toolkit_wrappers
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.dtensor import to_local
from halo.runtime.filesystem import is_output_shared_filesystem
from halo.runtime.ranks import get_global_rank, get_node_rank, get_num_nodes, is_multi_rank_run

logger = logging.getLogger(__name__)

# Free space under this multiple of the estimate warns; under 1.0 it refuses.
_WARN_MARGIN = 1.1
# Optimizer state per trainable parameter, in parameter-sized elements: the two moments AdamW keeps.
_OPTIMIZER_STATE_ELEMENTS = 2


def estimate_model_bytes(model: torch.nn.Module, dtype: torch.dtype) -> int:
    """Bytes of the whole model at ``dtype``. A transformers model is sized from a config-only meta shell, since the
    live parameters are shards (FSDP2, EP, PP stages) no rank can sum alone; any other model is held whole. Raises
    :class:`MetaShellBuildError` for a model the shell cannot build."""
    base = base_transformers_model(model)
    if isinstance(base, PreTrainedModel):
        return config_only_parameter_bytes(type(base), copy.deepcopy(base.config), dtype, trust_remote_code=False)
    return sum(p.numel() for p in model.parameters()) * torch.empty((), dtype=dtype).element_size()


def _adapter_bytes(model: torch.nn.Module, itemsize: int) -> int:
    """Bytes of the adapters as a save writes them: the native expert adapters at the shape their gather writes, every
    EP rank's experts, since each rank holds its own experts' slice; every other trainable parameter whole (an FSDP2
    DTensor's ``numel`` is the global one)."""
    expert_adapters = {
        id(adapter) for _, layer in expert_lora_layers(model) for _, adapter in layer.expert_lora_named_params()
    }
    gathered = sum(math.prod(shape) for shape in expert_lora_checkpoint_shapes(model).values())
    others = sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in expert_adapters)
    return (gathered + others) * itemsize


def estimate_weight_bytes(ctx: CheckpointContext, dtype: torch.dtype) -> int:
    """Bytes of weights one training checkpoint puts on this rank's output filesystem: the adapters alone where the
    save writes only those; a ``merge_expert_lora_on_save`` checkpoint's merged model plus the unmerged adapters it
    resumes from. An upper bound for the sharded EP and the PP saves to a node-local filesystem, which split the model
    over the nodes; an under-count for fp32 masters in a bf16 run, which are written at fp32."""
    itemsize = torch.empty((), dtype=dtype).element_size()
    if saves_adapters_only(ctx):
        return _adapter_bytes(ctx.model, itemsize)
    weights = estimate_model_bytes(ctx.model, dtype)
    if ctx.merges_expert_lora:
        weights += _adapter_bytes(ctx.model, itemsize)
    return weights


def optimizer_bytes_across_ranks(ctx: CheckpointContext, *, writes_optimizer_shards: bool) -> int:
    """COLLECTIVE. Bytes of AdamW moments one checkpoint puts on this rank's output filesystem: every rank counts the
    moments it writes, its shard's or the save rank's whole state, and each filesystem sums its writers', so a layout
    whose ranks hold copies of a parameter is billed for each copy."""
    shared = is_output_shared_filesystem()
    model = unwrap_toolkit_wrappers(ctx.model)
    writer_rank, replicated = expert_replica_writer(model)
    left_to_writer = replicated if shared and writer_rank != get_global_rank() else frozenset()
    written = 0
    if writes_optimizer_shards or ctx.is_save_rank:
        # The moments take their parameter's dtype, so fp32 masters are billed at fp32 in a bf16 run.
        written = _OPTIMIZER_STATE_ELEMENTS * sum(
            to_local(param).nbytes
            for name, param in model.named_parameters()
            if param.requires_grad and name not in left_to_writer
        )
    filesystem, filesystems = (0, 1) if shared else (get_node_rank(), get_num_nodes())
    totals = torch.zeros(filesystems, dtype=torch.int64, device=collective_device())
    totals[filesystem] = written
    if is_multi_rank_run():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return int(totals[filesystem])


def _full_states_to_add(
    existing: list[str], save_total_limit: int | None, saves_per_full_state: int, *, keeps_best_model: bool
) -> int:
    """Full states the rotation peak holds beyond those already on disk, at least the next save's. The peak holds
    ``save_total_limit`` + 1 checkpoints, a run of consecutive saves with at most one full state in every
    ``saves_per_full_state``, rounded up. A best-model checkpoint takes one of the slots outside that run, and may be a
    full state."""
    if save_total_limit is None:
        return 1
    run = save_total_limit + 1 - keeps_best_model
    peak = -(-run // saves_per_full_state) + keeps_best_model
    on_disk = sum(
        any(os.path.isfile(os.path.join(path, name)) for name in (OPTIMIZER_META_FILE, *OPTIMIZER_STATE_FILES))
        for path in existing
    )
    return max(1, peak - on_disk)


def _verify_free_space(
    output_dir: str,
    weights: int,
    moments: int,
    save_total_limit: int | None,
    *,
    optimizer_is_adamw: bool,
    saves_per_full_state: int | None,
    keeps_best_model: bool,
) -> None:
    existing = sort_checkpoints(output_dir)
    copies = 1 if save_total_limit is None else max(1, save_total_limit + 1 - len(existing))
    full_states = copies
    if saves_per_full_state is not None:
        full_states = _full_states_to_add(
            existing, save_total_limit, saves_per_full_state, keeps_best_model=keeps_best_model
        )
    needed, free = copies * weights + full_states * moments, free_disk_bytes(output_dir)
    sizes, holder = f"~{(weights + moments) / 1e9:.0f} GB", "checkpoint"
    remedy = "set save_only_model: true to drop the optimizer state"
    if saves_per_full_state is not None:
        sizes = f"~{weights / 1e9:.0f} GB, {full_states} of them full states of ~{(weights + moments) / 1e9:.0f} GB,"
        holder, remedy = "full state", "raise full_state_save_steps"
    summary = (
        f"{copies} more checkpoint(s) of {sizes} need ~{needed / 1e9:.0f} GB at "
        f"the rotation peak, and the volume of {output_dir} has ~{free / 1e9:.0f} GB free"
    )
    if free < copies * weights:
        raise ValueError(
            f"{summary}, too little for the weights alone (~{weights / 1e9:.0f} GB each): the save would fail with "
            f"ENOSPC. Lower save_total_limit or write to a larger volume."
        )
    if free < needed and optimizer_is_adamw:
        raise ValueError(
            f"{summary}: the save would fail with ENOSPC. Lower save_total_limit, {remedy}, or write to a "
            f"larger volume."
        )
    if free < needed:
        logger.warning(
            f"{summary}. ~{moments / 1e9:.0f} GB of each {holder} is an estimate of the optimizer state: the two "
            f"moments per trainable parameter that AdamW keeps, which this run's optimizer may not. The weights alone "
            f"fit; if the optimizer keeps that much, the save will fail with ENOSPC."
        )
    elif free < _WARN_MARGIN * needed:
        logger.warning(f"{summary}, under a {_WARN_MARGIN - 1:.0%} margin.")


def verify_checkpoint_disk_space(
    ctx: CheckpointContext,
    output_dir: str,
    dtype: torch.dtype,
    *,
    save_total_limit: int | None,
    save_optimizer: bool,
    writes_optimizer_shards: bool,
    optimizer_is_adamw: bool,
    saves_per_full_state: int | None = None,
    keeps_best_model: bool = False,
) -> None:
    """COLLECTIVE. Refuse, on every rank, a run whose output volume cannot hold its checkpoints; warn when it holds
    them with under 10% to spare. Each filesystem's save rank judges its own volume. Rotation deletes the oldest only
    after the new save completes, so ``save_total_limit`` + 1 checkpoints coexist at the peak; the ``checkpoint-N``
    directories already in ``output_dir`` (a resume) hold their share of that peak, so at least the next save is
    still billed. With no limit nothing is deleted and only the next save is checked. The optimizer state is billed as
    AdamW's, so a run on another optimizer is refused only where its weights alone do not fit, and otherwise warned.
    A weights-only run that saves a full state every ``saves_per_full_state`` saves is billed the optimizer state of
    that share of the peak, rounded up, and credited the optimizer state of the checkpoints already in ``output_dir``;
    a run that tracks a best model (``keeps_best_model``) keeps one more, possibly full, checkpoint at the peak."""
    # Ahead of the save rank's own work, whose failure would keep that rank out of the reduce its peers wait in.
    moments = 0
    if save_optimizer or saves_per_full_state is not None:
        moments = optimizer_bytes_across_ranks(ctx, writes_optimizer_shards=writes_optimizer_shards)
    with barrier_on_exit("Checking the free disk space for checkpoints"):
        if ctx.is_save_rank:
            try:
                weights = estimate_weight_bytes(ctx, dtype)
            except MetaShellBuildError as exc:  # an estimate must not take down a run whose model it cannot size
                logger.warning(f"Could not size a checkpoint to check the free disk space of {output_dir}: {exc!r}")
            else:
                _verify_free_space(
                    output_dir,
                    weights,
                    moments,
                    save_total_limit,
                    optimizer_is_adamw=optimizer_is_adamw,
                    saves_per_full_state=saves_per_full_state,
                    keeps_best_model=keeps_best_model,
                )
