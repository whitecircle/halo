"""Resume sidecars beside the model weights: the LR scheduler and the router balancing biases."""

from __future__ import annotations

import logging
import os
from functools import partial
from typing import Any

import torch

from halo.checkpoint.format import ROUTER_BALANCING_BIASES_FILE, SCHEDULER_STATE_FILE
from halo.checkpoint.parallel.reading import consensus_read
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import barrier_on_exit, gather_rank_reasons, gathered_failure_summary, rank_consensus
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_rank, is_global_main_process

logger = logging.getLogger(__name__)

# The lists a scheduler's state dict holds one entry per param group in.
_PER_GROUP_SCHEDULE_FIELDS = ("base_lrs", "_last_lr", "lr_lambdas", "min_lrs")


def save_lr_scheduler(lr_scheduler, checkpoint_dir: str) -> None:
    """COLLECTIVE. Write ``scheduler.pt`` from the FS-aware save rank(s), for a save the base Trainer writes none in
    (``save_only_model``, per-rank optimizer shards). No-op without a scheduler."""
    if lr_scheduler is None:
        return
    with barrier_on_exit(f"Writing {SCHEDULER_STATE_FILE} to {checkpoint_dir}"):
        if is_fs_save_rank():
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(lr_scheduler.state_dict(), os.path.join(checkpoint_dir, SCHEDULER_STATE_FILE))
            if is_global_main_process():
                logger.info(f"✓ Persisted LR scheduler to {checkpoint_dir}")


def _fit_schedule_to_groups(saved: dict[str, Any], live: dict[str, Any]) -> str | None:
    """Resize ``saved``'s per-group lists in place to ``live``'s param group count, which TP or CP on or off changes.
    Returns why they cannot follow: only one schedule shared by every group has an entry for a group the save lacked."""
    saved_groups, live_groups = len(saved.get("_last_lr") or ()), len(live.get("_last_lr") or ())
    if not saved_groups or not live_groups or saved_groups == live_groups:
        return None
    for owner, state in (("the save's", saved), ("this run's", live)):
        for field in _PER_GROUP_SCHEDULE_FIELDS:
            values = state.get(field) or [None]
            if any(value != values[0] for value in values):
                return (
                    f"it covers {saved_groups} param group(s), this run's optimizer has {live_groups}, and {field} differs "
                    f"between {owner} groups ({values}), so nothing says which group follows which schedule"
                )
    for field in _PER_GROUP_SCHEDULE_FIELDS:
        if saved.get(field):
            saved[field] = saved[field][:1] * live_groups
    return None


def restore_lr_scheduler(lr_scheduler, optimizer, checkpoint: str) -> bool:
    """COLLECTIVE. Restore ``scheduler.pt`` and push its LR into ``optimizer``; True when restored. Runs on every
    resume path, the optimizer state's warm restarts included. A schedule every param group shares follows a changed
    group count; differing ones raise."""
    remedy = f" Or delete {SCHEDULER_STATE_FILE} to explicitly accept an LR-schedule warm restart from step 0."

    def restore(path: str) -> str | None:
        """Applied inside the joined read, so a state dict the scheduler refuses fails the world like a torn file.
        Returns why the schedule does not fit this run's param groups, which is no torn file."""
        if lr_scheduler is None:
            return None  # nothing to restore into; a present file is then not an error
        saved = torch.load(path, map_location="cpu", weights_only=False)
        misfit = _fit_schedule_to_groups(saved, lr_scheduler.state_dict())
        if misfit is None:
            lr_scheduler.load_state_dict(saved)
        return misfit

    # Absent everywhere is a legitimate warm restart; a subset or a torn copy raises.
    misfit, path = consensus_read(
        os.path.join(checkpoint, SCHEDULER_STATE_FILE),
        restore,
        what=SCHEDULER_STATE_FILE,
        checkpoint=checkpoint,
        remedy=remedy,
    )
    if path is None or lr_scheduler is None:
        return False
    # Gathered, since the param groups are a PP stage's own.
    what = f"Restoring the LR schedule of {checkpoint}"
    if failure := gathered_failure_summary(gather_rank_reasons(misfit), what):
        raise RuntimeError(f"{failure}. Resume with the param groups of the save.{remedy}")
    # load_state_dict updates the scheduler alone and HF steps the optimizer first, so the first resumed
    # step would run at the LR _initial_step() left in param_groups (~0 under a warmup).
    last_lr = getattr(lr_scheduler, "_last_lr", None)
    if optimizer is not None and last_lr:
        for group, lr in zip(optimizer.param_groups, last_lr, strict=True):
            group["lr"] = lr
    if is_global_main_process():
        logger.info(f"✓ Restored LR scheduler state from {checkpoint}")
    return True


def save_balancing_biases(model, output_dir: str, *, is_pp_mode: bool) -> None:
    """COLLECTIVE. Write the router balancing biases, replica-identical plain attributes the model checkpoint lacks,
    from the FS-aware save rank(s). Under PP they gather to rank 0 under unsplit names and broadcast back, since an
    all-gather would materialize one dict per rank on every rank."""
    biases = {
        name: getattr(module, BALANCING_BIASES_ATTR).detach().cpu()
        for name, module in model.named_modules()
        if getattr(module, BALANCING_BIASES_ATTR, None) is not None
    }
    if is_pp_mode:
        biases = {model.global_parameter_name(name): bias for name, bias in biases.items()}
        # FS-aware writer, since a rank-0-only write leaves nodes 1..N without the file on a non-shared FS.
        merged = combine_across_ranks(
            biases,
            lambda gathered: {name: bias for stage in gathered for name, bias in stage.items()},
            what="the router balancing biases",
        )
        with barrier_on_exit(f"Writing {ROUTER_BALANCING_BIASES_FILE} to {output_dir}"):
            if merged and is_fs_save_rank():
                torch.save(merged, os.path.join(output_dir, ROUTER_BALANCING_BIASES_FILE))
        return
    with barrier_on_exit(f"Writing {ROUTER_BALANCING_BIASES_FILE} to {output_dir}"):
        if biases and is_fs_save_rank():
            torch.save(biases, os.path.join(output_dir, ROUTER_BALANCING_BIASES_FILE))


def restore_balancing_biases(model, checkpoint: str, *, is_pp_mode: bool) -> None:
    """COLLECTIVE. Copy saved biases back into the live routers. A name the model lacks is skipped; a router the file
    lacks, no match and an absent file warn; another shape raises on every rank, since ``copy_`` would broadcast it."""
    saved, path = consensus_read(
        os.path.join(checkpoint, ROUTER_BALANCING_BIASES_FILE),
        partial(torch.load, map_location="cpu", weights_only=True),
        what=ROUTER_BALANCING_BIASES_FILE,
        checkpoint=checkpoint,
    )
    if path is None:
        if any(getattr(module, BALANCING_BIASES_ATTR, None) is not None for module in model.modules()):
            # Every rank logs: under PP only the stages holding routers can see this.
            logger.warning(
                f"[rank {get_global_rank()}] No {ROUTER_BALANCING_BIASES_FILE} in {checkpoint} but the "
                f"model carries router balancing biases — they stay zero-init and balancing restarts "
                f"from scratch (checkpoint predates the balancing-bias sidecar?).",
            )
        return
    restored = 0
    missing: list[str] = []
    mismatched: list[str] = []
    for name, module in model.named_modules():
        bias = getattr(module, BALANCING_BIASES_ATTR, None)
        if bias is None:
            continue
        # Mirrors the save-side remap: without it stage 0's biases match every stage's locals.
        key = model.global_parameter_name(name) if is_pp_mode else name
        if key not in saved:
            missing.append(key)
            continue
        value = saved[key]
        # copy_ broadcasts, so a different expert count would fill the bias with one saved entry instead of failing.
        if tuple(value.shape) != tuple(bias.shape):
            mismatched.append(f"{key}: saved {tuple(value.shape)} vs live {tuple(bias.shape)}")
            continue
        bias.copy_(value.to(bias.device, bias.dtype))
        restored += 1
    # Consensus'd, since under PP the drift is stage-local and a local raise would block peers in the next collective.
    if not rank_consensus(not mismatched).all_ok:
        raise RuntimeError(
            f"{ROUTER_BALANCING_BIASES_FILE} at {checkpoint} holds router balancing biases whose "
            f"shape does not match the live routers — a different expert count or router layout. "
            f"Mismatches on this rank: {mismatched[:5] or ['(reported by another rank)']}"
        )
    # Under PP a stage may hold no router, so only a world-wide zero means the sidecar matched nothing.
    any_restored = rank_consensus(restored > 0).any_ok
    if saved and not any_restored and not missing:
        # Every rank logs, since under PP only the router-holding stages could see it.
        logger.warning(
            f"[rank {get_global_rank()}] {path} carries {len(saved)} trained router balancing bias(es) but no live "
            "router in the world accepts one, so they are DROPPED. This run's balancing mode resolved to none — "
            "weight-sync RL downgrades both bias modes, since the sync carries no bias that moves. Families whose bias "
            "exports into a native checkpoint slot keep routing as trained (frozen); side-buffer families "
            "re-balance from zero, and this run's own saves emit no sidecar to resume from.",
        )
    if missing:
        # Every rank logs: under PP the miss can be stage-local, invisible to rank 0.
        logger.warning(
            f"[rank {get_global_rank()}] {len(missing)} router(s) absent from {path} keep zero-init "
            f"balancing biases (checkpoint from a different router layout?): "
            f"{missing[:5]}{' ...' if len(missing) > 5 else ''}",
        )
    if restored and is_global_main_process():
        logger.info(f"✓ Restored router balancing biases for {restored} routers from {path}")
