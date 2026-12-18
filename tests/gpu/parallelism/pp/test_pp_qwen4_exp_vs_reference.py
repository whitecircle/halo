#!/usr/bin/env python
"""Qwen3.8-Flash-Next split into two stages, against the unsplit model with the same ep1 wrappers; ``--family
qwen4_moe_text`` runs Qwen4's spelling of the same classes at its own tiny shape.

Split ``[3, 5]`` off the ``L,L,L,F`` period, with a PLE layer on each stage. ``etp2`` runs fp32 since the sum reorder
flips picks in bf16; ``packed`` since over ~20-token documents bf16 rounding alone turns the decays' and PLE norms'
small gradients past the bars. ``gc`` and ``etp2_gc`` recompute each stage layer in backward (non-reentrant).

A PLE layer gates each stream by the signed square root of a key-query logit, whose slope at a logit within bf16
rounding of zero bf16 cannot resolve, so another kernel upstream (the QSA kernel's) moves that gate's gradient by ~1.5x.
The reference's backward therefore takes each gate's slope at the logit the stages' backward read, while its forward
keeps its own logits: a moved forward reshuffles the bf16 rounding that sets the decay gates' gradients of Flash-Next's
tiny model. Each pin must sit within ``TOL.ple_gate_logit_abs`` of the reference's own logit, every stage must capture
one gate forward per microbatch and PLE layer, and the partners of a DP replica must compute alike logits.
"""

import argparse
import copy
import os
from collections import defaultdict
from unittest import mock

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.distributed.pipeline_parallel import stage as stage_module
from halo.kernels.block_sparse_attention import compiled_variants
from halo.models.families.qwen4_exp import gated_residual, sparse_attention
from halo.models.families.qwen4_exp.releases import require_flash_next_classes
from halo.models.segment_markers import segment_marker_kwargs, segment_markers_for
from tests.common import pp_equivalence as ppeq
from tests.common.distributed import shared_output_dir, world_all, world_any, world_max
from tests.common.fla_autotune import pin_fla_autotune_first_fit
from tests.common.harness import gpu_test_main
from tests.common.ple_gates import captured_gate_logits, gate_logits_pinned, gate_pins
from tests.common.qwen4_exp import build_tiny_qwen4_exp_checkpoint, load_host_table_model
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.common.tolerances import TOL

SEED = 1234
PP_SIZE = 2
PER_DEVICE_BATCH = 2  # 2 microbatches of 1 per DP replica.
N_MICROBATCHES = 2
QWEN4_OVERRIDES = {
    "num_hidden_layers": 8,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
    "ple_layer_ids": [2, 6],
    "num_experts_per_tok": 2,  # The expert-sum pin commutes over two adds; the PLE gate's gradient amplifies a third's.
    "vocab_size": ppeq.RAGGED_BATCH_VOCAB_SIZE,
}
# The families on the Flash-Next classes: its own and Qwen4's spelling.
FLASH_NEXT_FAMILIES = ("qwen4_exp_text", "qwen4_moe_text")
SPLITS = {**dict.fromkeys(FLASH_NEXT_FAMILIES, [3, 5]), "qwen3_5_moe_text": [4, 4]}
# Fill the row to its fixed length; positions restart at each.
PACKED_DOCUMENTS = (20, 27, 17)
MODES = {
    "ep2": {"ep_size": 2},
    "etp2": {"expert_tp_size": 2},
    "packed": {"expert_tp_size": 2},
    "gc": {"ep_size": 2},
    "etp2_gc": {"expert_tp_size": 2},
}
CHECKPOINTED_MODES = ("gc", "etp2_gc")

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=sorted(MODES), required=True)
parser.add_argument("--family", choices=sorted(SPLITS), default="qwen4_exp_text")
parser.add_argument(
    "--gated-residual",
    action="store_true",
    help="run the stages and the reference on HALO_GATED_RESIDUAL_KERNELS, warmed at load",
)
parser.add_argument(
    "--qsa-kernel",
    action="store_true",
    help="run the stages on HALO_QSA_KERNEL=on, warmed at load, against the tiled-path reference (bf16 modes)",
)
ARGS = parser.parse_args()
if ARGS.qsa_kernel:
    os.environ["HALO_QSA_KERNEL"] = "on"
if ARGS.gated_residual:
    os.environ["HALO_GATED_RESIDUAL_KERNELS"] = "1"
if ARGS.gated_residual and ARGS.family not in FLASH_NEXT_FAMILIES:
    parser.error("--gated-residual is Flash-Next's")
if ARGS.family not in FLASH_NEXT_FAMILIES and ARGS.mode != "packed":
    parser.error("--family qwen3_5_moe_text runs the packed mode only; its other rows are test_pp_family_vs_reference")
FP32 = ARGS.mode in ("etp2", "etp2_gc", "packed")
if ARGS.qsa_kernel and (FP32 or ARGS.family not in FLASH_NEXT_FAMILIES):
    parser.error("--qsa-kernel is Flash-Next's and runs the bf16 modes (ep2, gc): the kernel takes bf16 or fp16")
DTYPE = torch.float32 if FP32 else torch.bfloat16


def _base_model(ctx):
    """The Flash-Next classes through the host-table load from a checkpoint rank 0 writes; Qwen3.5-MoE from its seed
    with eight layers."""
    if ARGS.family == "qwen3_5_moe_text":
        torch.manual_seed(SEED)
        return tiny_family_model(TINY_MOE_FAMILIES[ARGS.family], overrides={"num_hidden_layers": 8}).to(DTYPE)
    directory = f"{shared_output_dir(ctx)}/qwen4_exp_checkpoint"
    if ctx.rank == 0:
        build_tiny_qwen4_exp_checkpoint(
            directory, seed=SEED, overrides=QWEN4_OVERRIDES, family=TINY_MOE_FAMILIES[ARGS.family]
        )
    dist.barrier()
    return load_host_table_model(directory, dtype=DTYPE, device=ctx.device)


def _packed_batches(rows: torch.Tensor, labels: torch.Tensor, dp_rank: int, model_config):
    """Positions restart per document, its first target ignored as the packing collator does, no mask; the reference
    reads the collator's markers per row."""
    assert sum(PACKED_DOCUMENTS) == rows.shape[1], "the packed documents fill the row"
    positions = torch.cat([torch.arange(n) for n in PACKED_DOCUMENTS]).unsqueeze(0)
    labels = labels.masked_fill(positions == 0, -100)
    batch = ppeq.dp_slice_batch(rows, labels, dp_rank, PER_DEVICE_BATCH)
    del batch["attention_mask"]
    batch["position_ids"] = positions.expand(PER_DEVICE_BATCH, -1)
    markers = {"position_ids": positions, **segment_marker_kwargs(positions, segment_markers_for(model_config))}
    return labels, batch, [markers] * rows.shape[0]


def _reference_gate_pins(ctx, config: ParallelismConfig, stage_pins: list[torch.Tensor], per_row: bool, checks: dict):
    """COLLECTIVE (world all-gather). The stages' PLE gate logits in the unsplit reference's call order: the PLE layers
    in stage order, their rows in DP-replica then microbatch order, one batched call per layer or, with ``per_row``,
    each row's layers in turn. The partners of a DP replica must hold the same logits."""
    gathered = [None] * ctx.world_size
    dist.all_gather_object(
        gathered, (config.pp_rank, config.get_data_parallel_rank(), [pin.cpu() for pin in stage_pins])
    )
    by_replica = defaultdict(list)
    for pp_rank, dp_rank, pins in gathered:
        by_replica[pp_rank, dp_rank].append(pins)
    if any(pins for partners in by_replica.values() for pins in partners):
        checks["dp_replica_partners_gate_alike"] = all(
            len(pins) == len(partners[0]) and all(torch.equal(a, b) for a, b in zip(partners[0], pins, strict=True))
            for partners in by_replica.values()
            for pins in partners[1:]
        )
    # Per stage, per PLE layer of that stage, the rows in order; a stage runs its microbatches in order, each through
    # every PLE layer it holds.
    layers = []
    for pp_rank in sorted({pp_rank for pp_rank, _ in by_replica}):
        replicas = sorted(dp_rank for stage, dp_rank in by_replica if stage == pp_rank)
        per_microbatch = len(by_replica[pp_rank, replicas[0]][0]) // N_MICROBATCHES
        for layer in range(per_microbatch):
            layers.append(
                [
                    by_replica[pp_rank, dp_rank][0][microbatch * per_microbatch + layer]
                    for dp_rank in replicas
                    for microbatch in range(N_MICROBATCHES)
                ]
            )
    if per_row:
        return [layer_rows[row] for row in range(len(layers[0]) if layers else 0) for layer_rows in layers]
    return [torch.cat(layer_rows) for layer_rows in layers]


@gpu_test_main(exact_world_size=4, prefix="pp_qwen4_exp_vs_reference")
def run(ctx):
    checks, metrics = {}, {}
    pp_split = SPLITS[ARGS.family]
    if FP32:
        torch.set_float32_matmul_precision("highest")  # Keeps the fp32 reference an actual fp32 reference.
    config = ParallelismConfig(
        world_size=ctx.world_size,
        gpus_per_node=2,
        nvlink_domain_size=2,
        pp_size=PP_SIZE,
        pp_split=pp_split,
        **MODES[ARGS.mode],
    )
    dp_size, dp_rank = config.data_parallel_size, config.get_data_parallel_rank()

    base = _base_model(ctx)
    rows, labels = ppeq.build_ragged_batch(dp_size * PER_DEVICE_BATCH)
    assert int(rows.max()) < base.config.get_text_config().vocab_size, "the ragged rows fit the tiny vocabulary"
    if ARGS.mode == "packed":
        labels, batch, row_kwargs = _packed_batches(rows, labels, dp_rank, base.config)
    else:
        batch, row_kwargs = ppeq.dp_slice_batch(rows, labels, dp_rank, PER_DEVICE_BATCH), None

    ppeq.pin_unfused_expert_sum(ctx)
    pin_fla_autotune_first_fit(ctx)
    twin = ppeq.apply_single_process_ep1(copy.deepcopy(base), ctx.rank, use_grouped_gemm=not FP32).to(ctx.device)

    trainer = ppeq.build_pp_sft_trainer(
        ctx,
        config,
        apply_ep_layers(copy.deepcopy(base), config.ep_config()),
        rows,
        labels,
        per_device_batch=PER_DEVICE_BATCH,
        n_microbatches=N_MICROBATCHES,
        moe_balancing="none",
        bf16=not FP32,
        gradient_checkpointing=ARGS.mode in CHECKPOINTED_MODES,
    )
    ctx.on_teardown(trainer.cleanup_ep)
    stage = trainer._top_level_model()
    lo, hi = stage.layer_range
    checks["stage_holds_its_split"] = hi - lo == pp_split[config.pp_rank]
    checks["stage_has_ep_layers"] = bool(named_ep_layers(stage))
    if ARGS.family in FLASH_NEXT_FAMILIES:
        checks["stage_holds_a_ple_layer"] = any(layer.ple is not None for layer in stage.model.layers)
    calls = ppeq.count_checkpoint_calls(stage) if ARGS.mode in CHECKPOINTED_MODES else None

    variants_before = compiled_variants()
    with (
        mock.patch.object(gated_residual, "grouped_rms_norm", wraps=gated_residual.grouped_rms_norm) as norm,
        mock.patch.object(
            sparse_attention, "block_sparse_attention", wraps=sparse_attention.block_sparse_attention
        ) as attend,
        captured_gate_logits() as gate_calls,
    ):
        loss = trainer.training_step(trainer.model, dict(batch))
    stage_pins, recompute_drift = gate_pins(gate_calls)
    if ARGS.family in FLASH_NEXT_FAMILIES:
        ple_layers = sum(layer.ple is not None for layer in stage.model.layers)
        checks["stage_gate_forwards_one_per_microbatch_and_ple_layer"] = world_all(
            len(stage_pins) == N_MICROBATCHES * ple_layers
        )
    pins = _reference_gate_pins(ctx, config, stage_pins, row_kwargs is not None, checks)
    if ARGS.qsa_kernel:
        os.environ["HALO_QSA_KERNEL"] = "off"  # The reference is the tiled path.
    with gate_logits_pinned(pins, slope_only=True) as pinned:
        reference = ppeq.run_unsplit_reference(twin, rows, labels, ctx.device, dp_size, row_kwargs=row_kwargs)
    if ARGS.qsa_kernel:
        os.environ["HALO_QSA_KERNEL"] = "on"
    del twin
    if pins:
        metrics["pinned_gate_shift_max"] = pinned.shift
        metrics["gate_recompute_drift_max"] = world_max(recompute_drift)
        checks["pinned_gates_are_reference_near_values"] = pinned.shift <= TOL.ple_gate_logit_abs
    if ARGS.gated_residual:
        checks["gated_residual_kernels_ran"] = world_all(norm.call_count > 0)
    if ARGS.qsa_kernel:
        # Stage 0 holds only linear-attention layers, so the kernel launches on the stages that hold QSA attention.
        attention = require_flash_next_classes(base.config).attention
        holds_attention = any(isinstance(module, attention) for module in stage.modules())
        checks["a_stage_holds_qsa_attention"] = world_any(holds_attention)
        checks["qsa_kernel_ran_on_every_stage_holding_attention"] = world_all(
            (attend.call_count > 0) == holds_attention
        )
        checks["qsa_kernel_compiled_nothing_in_the_step"] = world_all(compiled_variants() == variants_before)
        most_launches = int(world_max(attend.call_count))
        checks["qsa_kernel_launched"] = most_launches > 0
        metrics["qsa_kernel_launches_max_per_rank"] = most_launches
    trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), 1e6)  # Runs the deferred sweep, no scaling.
    c, m = ppeq.check_loss_vs_reference(loss, reference, dp_rank)
    checks.update(c)
    metrics.update(m)
    ppeq.score_stage_grads_vs_reference(ctx, stage, reference, checks, metrics)
    if calls is not None:
        checks["checkpointing_ran"] = world_all(calls[0] > 0)
        metrics["checkpoint_calls"] = calls[0]

    if ARGS.mode == "packed" and ARGS.family in FLASH_NEXT_FAMILIES:
        # Last: the refused forward leaves the stage's FSDP state mid-forward. It raises before the first layer, so
        # stage 0's two ranks join only its root all-gather.
        refused = True
        if config.is_first_pp_stage:
            microbatch = {key: value[:1].to(ctx.device) for key, value in batch.items() if key != "labels"}
            with mock.patch.object(stage_module, "packed_row_segment_kwargs", lambda position_ids, markers: {}):
                try:
                    stage(microbatch["input_ids"], position_ids=microbatch["position_ids"])
                    refused = False
                except ValueError as exc:
                    refused = "without seq_idx" in str(exc)
        checks["a_stage_without_the_rebuilt_markers_is_refused"] = world_all(refused)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
