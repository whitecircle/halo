"""The low-precision calibration pass: rows through a trainer's evaluation loop, an observer on the input of every
module the nvfp4 forward quantizes, the statistics reduced across ranks and written with the loss of the pass."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields

import torch
import torch.distributed as dist
from torch import nn

from halo.checkpoint.tools.lowp_calibration import (
    DENSE_SITE,
    EXPERTS_SITE,
    CalibrationSite,
    read_calibration_manifest,
    write_calibration,
)
from halo.config_validation import reject_non_default_args
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.lowp.calibration import InputStatistics
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.spec import LOWP_RECIPES, LowpSpec
from halo.model_loading.parallel.lowp_compute import lowp_computing_modules
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import rank_max, reject_across_ranks
from halo.runtime.ranks import get_global_world_size, is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# The precision whose input scale is static and so calibrated; the MX formats scale each input block at run time.
CALIBRATED_PRECISION = "fp4"
# The split the rows are drawn from: an evaluation split stays held out for whoever scores the export.
CALIBRATION_SPLIT = "train"
_SCOPE_FIELDS = ("apply_dense_mlp", "apply_moe_experts", "keep_first_blocks", "keep_last_blocks")


def reject_unsupported_calibration(args, training_config, model_config, dist_args) -> None:
    """Refuse, before any load, what the pass has not been run under. TP, CP and expert TP hand one token's input to
    several ranks, which the cross-rank sums would count once each. A pipeline stage holds part of the model. Adapters
    and a from-scratch draw are not the weights an export quantizes. Padded positions run through every quantized GEMM
    like tokens, so their count and inputs would follow how rows fall into batches."""
    if not (training_config.padding_free or training_config.per_device_eval_batch_size == 1):
        raise ValueError(
            f"per_device_eval_batch_size={training_config.per_device_eval_batch_size} without padding_free pads each "
            f"batch to its longest row, and the padded positions reach every observed input: the statistics would "
            f"depend on which rows share a batch. Set per_device_eval_batch_size: 1 or padding_free: true."
        )
    if dist_args.lowp_precision not in (CALIBRATED_PRECISION, "bf16"):
        raise ValueError(
            f"lowp_precision={dist_args.lowp_precision!r} needs no calibration: its activations take a scale per "
            f"block at run time. Calibrate under lowp_precision: {CALIBRATED_PRECISION} (nvfp4, whose engine-side "
            f"input scale is static), or score a checkpoint under lowp_precision: bf16."
        )
    if dist_args.lowp_precision == CALIBRATED_PRECISION:
        reject_non_default_args("A low-precision calibration pass (simulated forward only)", dist_args, "lowp_backend")
    reject_non_default_args(
        "A low-precision calibration pass",
        dist_args,
        "tensor_parallel_size",
        "context_parallel_size",
        "expert_tensor_parallel_size",
        "pipeline_parallel_size",
        "init_from_scratch",
    )
    reject_non_default_args("A low-precision calibration pass (merge the adapter first)", model_config, "use_peft")
    reject_non_default_args("A low-precision calibration pass (rows come from dataset)", args, "token_sources")


class _ExpertLayerObserver:
    """One EP layer's ``set_expert_input_observer`` target: statistics per projection, over the rank's local experts."""

    def __init__(self, layer: EPMoELayerBase):
        attrs = ("gate_up_proj", "down_proj") if layer._stores_fused_glu else ("gate_proj", "up_proj", "down_proj")
        self.statistics = {attr: InputStatistics(layer.experts_per_rank) for attr in attrs}

    def __call__(self, weight_attr: str, x: torch.Tensor, offs: torch.Tensor) -> None:
        self.statistics[weight_attr].observe(x, offs)


class ObservedInputs:
    """The observers a pass attached, in the roster's order, which is the same on every rank."""

    def __init__(self) -> None:
        self.dense: dict[str, InputStatistics] = {}
        self.experts: dict[str, tuple[EPMoELayerBase, _ExpertLayerObserver]] = {}

    def _local_sites(self, device: torch.device) -> list[tuple[str, str, torch.Tensor, torch.Tensor]]:
        """``(name, kind, amax, tokens)`` per site as this rank saw it, an EP layer's local experts placed at their
        global indices among zeros."""
        sites = []
        for name, statistics in self.dense.items():
            sites.append((name, DENSE_SITE, *statistics.totals(device)))
        for name, (layer, observer) in self.experts.items():
            for attr, statistics in observer.statistics.items():
                local_amax, local_tokens = statistics.totals(device)
                amax = torch.zeros(layer.num_experts, dtype=local_amax.dtype, device=device)
                tokens = torch.zeros(layer.num_experts, dtype=local_tokens.dtype, device=device)
                amax[layer.expert_start : layer.expert_end] = local_amax
                tokens[layer.expert_start : layer.expert_end] = local_tokens
                sites.append((f"{name}.{attr}", EXPERTS_SITE, amax, tokens))
        return sites

    def reduce(self) -> list[CalibrationSite]:
        """COLLECTIVE: every site over the whole world, the abs-max by MAX and the token count by SUM in one all-reduce
        each. Both are exact, so the result does not depend on which rank held a token."""
        device = collective_device()
        local = self._local_sites(device)
        if not local:
            return []
        amax = torch.cat([site[2] for site in local])
        tokens = torch.cat([site[3] for site in local])
        if is_multi_rank_run():
            dist.all_reduce(amax, op=dist.ReduceOp.MAX)
            dist.all_reduce(tokens, op=dist.ReduceOp.SUM)
        sizes = [site[2].numel() for site in local]
        return [
            CalibrationSite(name, kind, site_amax.cpu(), site_tokens.cpu())
            for (name, kind, _, _), site_amax, site_tokens in zip(
                local, amax.split(sizes), tokens.split(sizes), strict=True
            )
        ]


@contextmanager
def observed_inputs(model: nn.Module) -> Iterator[ObservedInputs]:
    """Attach an observer to the input of every module of ``model`` whose forward applies a low-precision format, the
    roster :func:`lowp_computing_modules` reads off the loaded model, and detach them on exit."""
    base = base_transformers_model(model)
    modules = dict(base.named_modules())
    observed, handles = ObservedInputs(), []
    try:
        for name in lowp_computing_modules(base):
            module = modules[name]
            if isinstance(module, EPMoELayerBase):
                observer = _ExpertLayerObserver(module)
                module.set_expert_input_observer(observer)
                observed.experts[name] = (module, observer)
            elif isinstance(module, LowPrecisionLinear):
                statistics = InputStatistics(1)
                handles.append(
                    module.register_forward_pre_hook(lambda _module, inputs, s=statistics: s.observe(inputs[0]))
                )
                observed.dense[name] = statistics
            else:
                raise TypeError(
                    f"{name!r} ({type(module).__name__}) computes in low precision, but the calibration pass knows no "
                    f"observer for it: only LowPrecisionLinear and the EP MoE layers are observed."
                )
        yield observed
    finally:
        for handle in handles:
            handle.remove()
        for layer, _observer in observed.experts.values():
            layer.set_expert_input_observer(None)


def select_calibration_rows(dataset, rows: int, seed: int):
    """``rows`` rows of ``dataset`` drawn without replacement under ``seed``, the same on every rank."""
    if not hasattr(dataset, "select") or not hasattr(dataset, "__len__"):
        raise TypeError(
            f"The calibration rows are drawn from a sized, indexable {CALIBRATION_SPLIT} split, and this run's is a "
            f"{type(dataset).__name__}. Calibrate on a dataset that is not streamed."
        )
    if rows > len(dataset):
        raise ValueError(
            f"calibration_rows={rows} exceeds the {len(dataset)} rows the {CALIBRATION_SPLIT} split holds after "
            f"tokenization and packing. Lower calibration_rows or calibrate on a larger dataset."
        )
    return dataset.shuffle(seed=seed).select(range(rows))


def rows_fingerprint(dataset) -> tuple[str, int]:
    """``(sha256 over every row's input_ids, total tokens)``: two passes scored the same rows exactly when it agrees."""
    digest, tokens = hashlib.sha256(), 0
    for input_ids in dataset["input_ids"]:
        ids = torch.as_tensor(input_ids, dtype=torch.int64)
        tokens += ids.numel()
        digest.update(ids.numel().to_bytes(8, "little"))
        digest.update(ids.numpy().tobytes())
    return digest.hexdigest(), tokens


def _reject_unequal_eval_batches(trainer, dataset, rows: int) -> None:
    """COLLECTIVE: the evaluation loop gathers the loss across ranks only where every rank holds as many batches;
    elsewhere it logs rank 0's shard, which is no loss of the calibration rows."""
    local_batches = len(trainer.get_eval_dataloader(dataset))
    most, negated_fewest = rank_max([local_batches, -local_batches])
    if most != -negated_fewest:
        raise ValueError(
            f"calibration_rows={rows} does not split into equal batch counts across the data-parallel ranks "
            f"({-negated_fewest} to {most} batches of per_device_eval_batch_size={trainer.args.per_device_eval_batch_size}"
            f"), so the evaluation loop would report rank 0's shard as the loss."
        )


def _baseline_mismatch(baseline_dir: str, baseline: dict, fingerprint: str) -> str | None:
    """Why the pass ``baseline_dir`` records does not compare with one over the rows of ``fingerprint``, if so."""
    if baseline["rows"]["fingerprint"] == fingerprint:
        return None
    return (
        f"{baseline_dir} scored other rows than this pass (rows {baseline['rows']['count']}, seed "
        f"{baseline['rows']['seed']}, fingerprint {baseline['rows']['fingerprint'][:12]} against "
        f"{fingerprint[:12]}), so the two losses do not compare. Rerun the baseline with this pass's dataset, "
        f"max_length, calibration_rows and calibration_seed."
    )


def run_lowp_calibration(
    trainer, *, rows: int, seed: int, output_dir: str, model_source: str, baseline_dir: str | None = None
) -> dict:
    """COLLECTIVE: score ``rows`` rows of ``trainer``'s train split through its evaluation loop, under the forward its
    ``lowp`` declares, and write the calibration directory from rank 0; returns the manifest. Under ``fp4`` every
    quantized module's input is observed as the simulated forward receives it, ahead of its fake-quant, and the
    statistics are written beside the loss. Under ``bf16`` nothing is quantized or observed and the pass only scores,
    the reference a ``baseline_dir`` of a later pass names. The trainer wrapped the model when it was built, so the
    forward is the training one for the layout, with no setup of its own."""
    lowp: LowpSpec = trainer.parallelism_config.lowp
    observes = lowp.enabled
    if observes and lowp.precision != CALIBRATED_PRECISION:
        raise ValueError(
            f"lowp_precision={lowp.precision!r} takes no static input scale; the calibration pass observes under "
            f"lowp_precision: {CALIBRATED_PRECISION} only."
        )
    data_parallel_size = trainer.parallelism_config.data_parallel_size
    if rows % data_parallel_size:
        # The evaluation loader would fill the short ranks with repeated rows, which the observers would count twice.
        raise ValueError(
            f"calibration_rows={rows} does not divide across the {data_parallel_size} data-parallel ranks. Use a "
            f"multiple of {data_parallel_size}."
        )
    dataset = select_calibration_rows(trainer.train_dataset, rows, seed)
    _reject_unequal_eval_batches(trainer, dataset, rows)
    fingerprint, tokens = rows_fingerprint(dataset) if is_global_main_process() else ("", 0)
    baseline = None
    if baseline_dir is not None:
        # Before the forward, so a baseline that cannot be compared does not cost the pass; rank 0 reads it.
        mismatch = None
        if is_global_main_process():
            baseline = read_calibration_manifest(baseline_dir)
            mismatch = _baseline_mismatch(baseline_dir, baseline, fingerprint)
        reject_across_ranks(mismatch, "the calibration baseline", ValueError)

    sites = None
    if observes:
        with observed_inputs(trainer.model) as observed:
            metrics = trainer.evaluate(eval_dataset=dataset)
            sites = observed.reduce()
        if not sites:
            raise RuntimeError(
                "lowp_precision is on, but the loaded model holds no module computing in low precision to observe."
            )
    else:
        metrics = trainer.evaluate(eval_dataset=dataset)
    eval_loss = float(metrics["eval_loss"])

    manifest = {
        "lowp_precision": lowp.precision,
        "format": LOWP_RECIPES[lowp.precision].quant_format if observes else None,
        # The export restates this scope; one that differs quantizes other modules than these statistics cover.
        "scope": {f.name: getattr(lowp, f.name) for f in fields(LowpSpec) if f.name in _SCOPE_FIELDS},
        "model": model_source,
        "rows": {
            "split": CALIBRATION_SPLIT,
            "count": rows,
            "seed": seed,
            "tokens": tokens,
            "max_length": getattr(trainer.args, "max_length", None),
            "fingerprint": fingerprint,
        },
        "layout": {
            "mode": trainer.parallelism_config.mode_string or "standard",
            "world_size": get_global_world_size(),
            "per_device_eval_batch_size": trainer.args.per_device_eval_batch_size,
        },
        "eval_loss": eval_loss,
    }
    if not is_global_main_process():
        return manifest
    if baseline is not None:
        manifest["baseline"] = {
            "dir": baseline_dir,
            "model": baseline["model"],
            "lowp_precision": baseline["lowp_precision"],
            "eval_loss": baseline["eval_loss"],
            "loss_increase": eval_loss - baseline["eval_loss"],
        }
    write_calibration(output_dir, manifest, sites)
    logger.info(
        f"Calibration pass over {rows} rows ({tokens} tokens) under lowp_precision={lowp.precision}: "
        f"eval_loss {eval_loss:.6f}"
        + (f", input statistics of {len(sites)} quantized GEMM inputs" if sites is not None else ", scoring only")
        + f". Written to {output_dir}."
    )
    if sites is not None:
        unreached = sum(int((site.tokens == 0).sum()) for site in sites if site.kind == EXPERTS_SITE)
        if unreached:
            logger.warning(
                f"{unreached} expert inputs received no calibration token and take their layer's largest scale; more "
                f"rows reach more experts."
            )
    if "baseline" in manifest:
        report = manifest["baseline"]
        logger.info(
            f"Against {report['dir']} ({report['model']}, lowp_precision={report['lowp_precision']}, eval_loss "
            f"{report['eval_loss']:.6f}): loss increase {report['loss_increase']:+.6f} on the same rows."
        )
    return manifest
