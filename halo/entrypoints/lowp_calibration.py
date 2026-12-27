"""The low-precision calibration pass: rows through a trainer's evaluation loop, an observer on the input of every
module the nvfp4 forward quantizes, the statistics reduced across ranks and written with the loss of the pass."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields

import torch
import torch.distributed as dist
from torch import nn

from halo.checkpoint.tools.lowp_calibration import (
    DENSE_SITE,
    EXPERTS_SITE,
    SCOPE_FIELDS,
    CalibrationSite,
    calibration_tensors,
    read_calibration_manifest,
    write_calibration,
)
from halo.config_validation import reject_non_default_args
from halo.data.sources.loading import is_presharded_dataset_load_across_ranks
from halo.data.vlm_detection import carried_image_columns
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.entrypoints.lowp_gptq import GptqSettings, observed_hessians, round_and_write
from halo.kernels.lowp.calibration import InputStatistics, expert_projection_attrs
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.spec import LOWP_RECIPES, LowpSpec
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.lowp_compute import lowp_computing_modules
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.collectives import broadcast_from_rank0, collective_device
from halo.runtime.consensus import refusal_text, reject_across_ranks
from halo.runtime.ranks import get_global_world_size, is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# The precision whose input scale is static and so calibrated; the MX formats scale each input block at run time.
CALIBRATED_PRECISION = "fp4"
# The split the rows are drawn from: an evaluation split stays held out for whoever scores the export.
CALIBRATION_SPLIT = "train"
_LABEL_FIELDS = ("train_on_completions_only", "train_on_last_assistant_only")


def _reject_partial_eval_batches(rows: int, data_parallel_size: int, eval_batch: int) -> None:
    """The evaluation loader fills a rank's short last batch with repeated rows, which the observers count twice."""
    whole_step = data_parallel_size * eval_batch
    if rows % whole_step:
        raise ValueError(
            f"calibration_rows={rows} does not fill whole evaluation batches on each of the {data_parallel_size} "
            f"data-parallel ranks at per_device_eval_batch_size={eval_batch}, and the evaluation loader would fill "
            f"the short batch with repeated rows, which the observers count twice. Use a multiple of {whole_step}."
        )


def reject_unsupported_calibration(args, training_config, model_config, dist_args, *, rows: int) -> None:
    """COLLECTIVE: refuse, before any load, what the pass has not been run under, and ``rows`` that leave a short
    evaluation batch. TP, CP and expert TP hand one token's input to several ranks, which the cross-rank sums would
    count once each. A pipeline stage holds part of the model. Adapters and a from-scratch draw are not the weights an
    export quantizes. Padded positions run through every quantized GEMM like tokens, so their count and inputs would
    follow how rows fall into batches. On more than one rank a split batch gives a rank fewer rows than the eval batch
    size the baseline comparison goes by, and a dispatched one cannot hold rows of different lengths. Generated tokens
    would be observed beside the rows. A compiled forward runs the observers as dynamo traces them. A pre-sharded dataset gives each rank other rows than the manifest records."""
    if not training_config.padding_free and training_config.per_device_eval_batch_size != 1:
        raise ValueError(
            f"per_device_eval_batch_size={training_config.per_device_eval_batch_size} without padding_free pads "
            f"each batch to its longest row, and the padded positions reach every observed input: the statistics "
            f"would depend on which rows share a batch. Set per_device_eval_batch_size: 1 or padding_free: true."
        )
    if training_config.pad_to_multiple_of is not None:
        raise ValueError(
            f"pad_to_multiple_of={training_config.pad_to_multiple_of} pads every row to that multiple, and the padded "
            f"positions reach every observed input (routed to experts on a MoE); beside padding_free or packing the "
            f"collator refuses it. Remove pad_to_multiple_of."
        )
    if args.generate_eval_examples:
        raise ValueError(
            "generate_eval_examples generates text inside the evaluation the pass observes, so every prompt and "
            "decoded token would land in the input statistics. Set generate_eval_examples: false."
        )
    loader = training_config.accelerator_config
    # One rank's loader is not sharded, so it reads whole batches whatever these two say.
    multi_rank = get_global_world_size() > 1
    if multi_rank and loader.split_batches:
        raise ValueError(
            "accelerator_config's split_batches divides each evaluation batch over the data-parallel ranks, so a "
            "rank scores fewer rows a batch than per_device_eval_batch_size, the size the row-count rule and the "
            "baseline comparison go by. Remove split_batches from accelerator_config."
        )
    if multi_rank and loader.dispatch_batches:
        raise ValueError(
            "accelerator_config's dispatch_batches has rank 0 read every rank's batch and concatenate them, which "
            "calibration rows of different lengths cannot be, so the pass would fail after the load. Remove "
            "dispatch_batches from accelerator_config."
        )
    if training_config.torch_compile:
        raise ValueError(
            "torch_compile compiles the forward the pass runs once, and one evaluation gains nothing from compiling. "
            "Under lowp_precision: fp4 the observers hooked into it update statistics held outside the compiled graph "
            "and read the experts' group ends on the host, so what they count would depend on how dynamo traces, "
            "splits or skips each hook. Set torch_compile: false."
        )
    if dist_args.lowp_precision not in (CALIBRATED_PRECISION, "bf16"):
        raise ValueError(
            f"lowp_precision={dist_args.lowp_precision!r} needs no calibration: its activations take a scale per "
            f"block at run time. Calibrate under lowp_precision: {CALIBRATED_PRECISION} (nvfp4, whose engine-side "
            f"input scale is static), or score a checkpoint under lowp_precision: bf16."
        )
    if dist_args.lowp_precision == CALIBRATED_PRECISION:
        reject_non_default_args("A low-precision calibration pass (simulated forward only)", dist_args, "lowp_backend")
        # The scales are written for a W4A4 engine, so the observed forward must quantize its inputs as W4A4 does.
        reject_non_default_args(
            "A low-precision calibration pass (the W4A4 forward its input scales serve)",
            dist_args,
            "lowp_activation_precision",
        )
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
    # With TP, CP, expert TP and PP refused, every rank is a data-parallel rank.
    _reject_partial_eval_batches(rows, get_global_world_size(), training_config.per_device_eval_batch_size)
    if is_presharded_dataset_load_across_ranks(args.dataset, get_global_world_size()):
        raise ValueError(
            f"{args.dataset} is saved in shards, one per data-parallel rank, so each rank would draw its calibration "
            f"rows from its own shard and the manifest would record rank 0's only. Calibrate on one rank, or on a "
            f"dataset saved without num_shards."
        )


class _ExpertLayerObserver:
    """One EP layer's ``set_expert_input_observer`` target: statistics per projection, over the rank's local experts."""

    def __init__(self, layer: EPMoELayerBase):
        self.statistics = {attr: InputStatistics(layer.experts_per_rank) for attr in expert_projection_attrs(layer)}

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
        each. Both are exact, so the result does not depend on which rank held a token. A NaN abs-max enters as inf: a
        MAX over NaN keeps or drops it by rank order, and inf reaches the non-finite refusal from any rank."""
        device = collective_device()
        local = self._local_sites(device)
        if not local:
            return []
        amax = torch.cat([site[2] for site in local]).nan_to_num(nan=float("inf"), posinf=float("inf"))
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
    """``rows`` rows of ``dataset`` drawn without replacement under ``seed``, the same on every rank. A split without
    token ids raises, since :func:`rows_fingerprint` reads them, and so does one carrying images, which it does not."""
    if not hasattr(dataset, "select") or not hasattr(dataset, "__len__"):
        raise TypeError(
            f"The calibration rows are drawn from a sized, indexable {CALIBRATION_SPLIT} split, and this run's is a "
            f"{type(dataset).__name__}. Calibrate on a dataset that is not streamed."
        )
    if "input_ids" not in dataset.column_names:
        raise ValueError(
            f"The calibration rows are fingerprinted by their input_ids, and this run's {CALIBRATION_SPLIT} split "
            f"holds none (columns {sorted(dataset.column_names)}): the collator renders and tokenizes raw image rows "
            f"batch by batch. Calibrate on a text dataset, whose rows are tokenized before the pass draws them."
        )
    images = sorted(carried_image_columns(dataset))
    if images:
        raise ValueError(
            f"The calibration rows are fingerprinted by their input_ids alone, and this run's {CALIBRATION_SPLIT} "
            f"split carries images ({images}): a baseline over other images with the same text would compare as the "
            f"same rows. Calibrate on a text dataset."
        )
    if rows > len(dataset):
        raise ValueError(
            f"calibration_rows={rows} exceeds the {len(dataset)} rows the {CALIBRATION_SPLIT} split holds after "
            f"tokenization and packing. Lower calibration_rows or calibrate on a larger dataset."
        )
    # In memory, 8 to 16 bytes per row of the split: every rank draws, and each would write the shuffle's indices file
    # beside the split's Arrow files.
    return dataset.shuffle(seed=seed, keep_in_memory=True).select(range(rows))


def rows_fingerprint(dataset) -> tuple[str, int]:
    """``(sha256 over the row count and every row's input_ids and, where rows carry them, seq_lengths, each under its
    column's name, total tokens)``: two passes scored the same rows exactly when it agrees. The packing collator reads
    ``seq_lengths`` for each document's positions and label mask, so the same tokens split into other documents score
    otherwise, and one packed row must not hash as two plain ones."""
    digest, tokens = hashlib.sha256(), 0
    columns = [name for name in ("input_ids", "seq_lengths") if name in dataset.column_names]
    digest.update(len(dataset).to_bytes(8, "little"))
    for row in dataset.select_columns(columns):
        for name in columns:
            digest.update(name.encode())
            values = torch.as_tensor(row[name], dtype=torch.int64)
            if name == "input_ids":
                tokens += values.numel()
            digest.update(values.numel().to_bytes(8, "little"))
            digest.update(values.numpy().tobytes())
    return digest.hexdigest(), tokens


def scored_labels(script_args) -> dict[str, bool | str | None]:
    """The SFT script arguments that pick which tokens of a row the loss scores, which the token ids alone do not
    show: the two flags, and under ``train_on_completions_only`` the template that marks where a reply starts."""
    labels: dict[str, bool | str | None] = {name: bool(getattr(script_args, name)) for name in _LABEL_FIELDS}
    labels["assistant_message_template"] = (
        script_args.assistant_message_template if script_args.train_on_completions_only else None
    )
    return labels


def _baseline_mismatch(
    baseline_dir: str, baseline: dict, fingerprint: str, labels: dict[str, bool | str | None], eval_batch: int
) -> str | None:
    """Why the pass ``baseline_dir`` records does not compare with one scoring ``labels`` over the rows of
    ``fingerprint`` in batches of ``eval_batch``, if so."""
    if baseline["rows"]["fingerprint"] != fingerprint:
        return (
            f"{baseline_dir} scored other rows than this pass (rows {baseline['rows']['count']}, seed "
            f"{baseline['rows']['seed']}, fingerprint {baseline['rows']['fingerprint'][:12]} against "
            f"{fingerprint[:12]}), so the two losses do not compare. Rerun the baseline with this pass's dataset, "
            f"max_length, calibration_rows and calibration_seed."
        )
    if baseline["rows"]["labels"] != labels:
        return (
            f"{baseline_dir} scored other tokens of the same rows ({baseline['rows']['labels']} against {labels}), so "
            f"the two losses do not compare. Rerun the baseline with this pass's label settings."
        )
    recorded_batch = baseline["layout"]["per_device_eval_batch_size"]
    if recorded_batch != eval_batch:
        return (
            f"{baseline_dir} scored the rows at per_device_eval_batch_size={recorded_batch} and this pass at "
            f"{eval_batch}: eval_loss is the mean of each batch's token mean, so the two losses do not compare. "
            f"Rerun the baseline at per_device_eval_batch_size: {eval_batch}."
        )
    return None


def run_lowp_calibration(
    trainer,
    *,
    rows: int,
    seed: int,
    output_dir: str,
    model_source: str,
    labels: dict[str, bool | str | None],
    baseline_dir: str | None = None,
    gptq: GptqSettings | None = None,
) -> dict:
    """COLLECTIVE: score ``rows`` rows of ``trainer``'s train split through its evaluation loop, under the forward its
    ``lowp`` declares, and write the calibration directory from rank 0; returns the manifest. Under ``fp4`` every
    quantized module's input is observed as the simulated forward receives it, ahead of its fake-quant, and the
    statistics are written beside the loss. Under ``bf16`` nothing is quantized or observed and the pass scores, the
    reference a ``baseline_dir`` of a later pass names, which must agree on the rows, on ``labels``
    (:func:`scored_labels`) and on ``per_device_eval_batch_size``. ``gptq``, under ``bf16`` only
    (:func:`~halo.entrypoints.lowp_gptq.reject_unsupported_gptq` refuses the rest before the load), also takes each
    in-scope weight's Hessian from that forward and writes GPTQ's codes for it, each rank its own
    (:mod:`halo.entrypoints.lowp_gptq`). The trainer wrapped the model when it was built, so the forward is the
    training one for the layout, with no setup of its own."""
    lowp: LowpSpec = trainer.parallelism_config.lowp
    observes = lowp.enabled
    if observes and lowp.precision != CALIBRATED_PRECISION:
        raise ValueError(
            f"lowp_precision={lowp.precision!r} takes no static input scale; the calibration pass observes under "
            f"lowp_precision: {CALIBRATED_PRECISION} only."
        )
    _reject_partial_eval_batches(
        rows, trainer.parallelism_config.data_parallel_size, trainer.args.per_device_eval_batch_size
    )
    dataset = select_calibration_rows(trainer.train_dataset, rows, seed)
    fingerprint, tokens = rows_fingerprint(dataset) if is_global_main_process() else ("", 0)
    baseline = None
    if baseline_dir is not None:
        # Before the forward, so a baseline that cannot be compared does not cost the pass. Rank 0 reads it, as its
        # node alone may hold the directory, and a failed read reaches every rank.
        mismatch = None
        if is_global_main_process():
            try:
                baseline = read_calibration_manifest(baseline_dir)
                mismatch = _baseline_mismatch(
                    baseline_dir, baseline, fingerprint, labels, trainer.args.per_device_eval_batch_size
                )
            except Exception as error:  # every failure must reach the peers
                mismatch = refusal_text(error)
        reject_across_ranks(mismatch, "the calibration baseline", ValueError)

    sites = tensors = None
    if observes:
        with observed_inputs(trainer.model) as observed:
            metrics = trainer.evaluate(eval_dataset=dataset)
            sites = observed.reduce()
        if not sites:
            raise RuntimeError(
                "lowp_precision is on, but the loaded model holds no module computing in low precision to observe."
            )
        # Every rank holds the reduced sites, so every rank derives the scales and a refused site raises on all.
        tensors = calibration_tensors(sites)
    elif gptq is not None:
        # The rank files carry the manifest's generation, so a reader refuses codes another pass left beside it.
        generation = broadcast_from_rank0(uuid.uuid4().hex if is_global_main_process() else None)
        started = time.perf_counter()
        with observed_hessians(trainer.model, lowp, gptq) as roster:
            metrics = trainer.evaluate(eval_dataset=dataset)
        forward_seconds = time.perf_counter() - started
        gptq_record = round_and_write(roster, gptq, resolve_training_dtype(trainer.args), output_dir, generation) | {
            "forward_seconds": forward_seconds
        }
    else:
        metrics = trainer.evaluate(eval_dataset=dataset)
    eval_loss = float(metrics["eval_loss"])

    manifest = {
        "lowp_precision": lowp.precision,
        "format": LOWP_RECIPES[lowp.precision].quant_format if observes else None,
        # The export restates this scope; one that differs quantizes other modules than these statistics cover.
        "scope": {f.name: getattr(lowp, f.name) for f in fields(LowpSpec) if f.name in SCOPE_FIELDS},
        "model": model_source,
        "rows": {
            "split": CALIBRATION_SPLIT,
            "count": rows,
            "seed": seed,
            "tokens": tokens,
            "max_length": getattr(trainer.args, "max_length", None),
            "labels": labels,
            "fingerprint": fingerprint,
        },
        "layout": {
            "mode": trainer.parallelism_config.mode_string or "standard",
            "world_size": get_global_world_size(),
            "per_device_eval_batch_size": trainer.args.per_device_eval_batch_size,
        },
        "eval_loss": eval_loss,
    }
    if gptq is not None:
        manifest["gptq"] = gptq_record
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
    write_calibration(output_dir, manifest, sites, tensors, generation=generation if gptq is not None else None)
    logger.info(
        f"Calibration pass over {rows} rows ({tokens} tokens) under lowp_precision={lowp.precision}: "
        f"eval_loss {eval_loss:.6f}"
        + (f", input statistics of {len(sites)} quantized GEMM inputs" if sites is not None else "")
        + (f", GPTQ codes ({gptq.fmt}) for {len(manifest['gptq']['sites'])} sites" if gptq is not None else "")
        + (", scoring only" if sites is None and gptq is None else "")
        + f". Written to {output_dir}."
    )
    if gptq is not None:
        record = manifest["gptq"]
        logger.info(
            f"GPTQ: {record['clips']} of {record['elements']} rounded elements saturated "
            f"({record['clips'] / max(record['elements'], 1):.4%}); {record['starved_expert_layers']} of "
            f"{record['expert_layers']} expert-layers received fewer than {gptq.min_tokens} tokens and keep "
            f"round-to-nearest; Hessians {record['hessian_gib']:.2f} GiB on the busiest rank, forward "
            f"{record['forward_seconds']:.0f} s, rounding {record['seconds']:.0f} s, peak {record['peak_gib']:.1f} GiB."
        )
    if sites is not None:
        unreached = sum(site.describe()["unreached"] for site in sites if site.kind == EXPERTS_SITE)
        if unreached:
            logger.warning(
                f"{unreached} expert inputs received no calibration token, or only zeros, and take their layer's "
                f"largest scale; more rows reach more experts."
            )
    if "baseline" in manifest:
        report = manifest["baseline"]
        logger.info(
            f"Against {report['dir']} ({report['model']}, lowp_precision={report['lowp_precision']}, eval_loss "
            f"{report['eval_loss']:.6f}): loss increase {report['loss_increase']:+.6f} on the same rows."
        )
    return manifest
