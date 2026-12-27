#!/usr/bin/env python
"""Low-precision EP expert weights re-quantize after every optimizer step, through the trainer.

``cached_fake_quant`` keys on ``weight._version``, which every optimizer step advances for each weight the cache holds.
AdamWBF16's fused step, whose Triton kernel writes through raw pointers ATen never sees, also advances it itself;
``--optimizer adamw_torch_fused`` trains under torch's fused AdamW, whose step leaves it alone. ``--native`` runs the
same step through the DeepGEMM kernel, whose cast keeps the same per-version cache; the Hopper image has no
``deep_gemm``, so there the load must refuse ``lowp_backend: native``.
"""

import argparse
import math
import os

import torch
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import is_blackwell_gpu
from halo.kernels import expert_gemm
from halo.kernels.lowp import deepgemm, quantization
from halo.kernels.lowp.spec import LOWP_RECIPES, LowpSpec
from halo.model_loading.parallel import lowp_compute
from halo.model_loading.parallel.loader import load_distributed_model
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.datasets import create_sft_dataset
from tests.common.distributed import pin_deterministic_ep_dispatch, world_all
from tests.common.ep_reference import ep_layers
from tests.common.harness import gpu_test_main
from tests.common.memory import finish_phase
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, shared_tiny_family_checkpoint
from tests.common.training_checks import step_losses

# Numerically identical to the compiled path, without a per-rank compile warm-up.
quantization._compile_failed = True

SEED = 42
TOTAL_STEPS = 3
# Two arms quantizing the same weights agree up to bf16 reduction noise. A stale step-0 quantization on this tiny model
# can stay under this bar too, so the cached entry itself is checked against the weight it stands for.
LOSS_RTOL = 1e-3
# The ParallelismConfig knobs of each --optimizer: AdamWBF16 by default under bf16, or with it off torch's fused AdamW,
# the default ``optim``, over the tensor-type groups ``fp32_non_ep_params`` builds.
OPTIMIZER_KNOBS = {
    "adamw_bf16": {},
    "adamw_torch_fused": {"bf16_optimizer": False, "fp32_non_ep_params": True},
}

parser = argparse.ArgumentParser()
parser.add_argument("--precision", choices=tuple(LOWP_RECIPES), required=True)
parser.add_argument("--native", action="store_true", help="Train with lowp_backend: native")
parser.add_argument(
    "--backward", choices=("bf16", "fp8"), default="bf16", help="lowp_backward_precision under --native"
)
parser.add_argument("--ep-size", type=int, choices=(1, 2), default=2, help="1 trains FSDP2-managed experts")
parser.add_argument(
    "--activation", choices=("match", "bf16", "fp8"), default="match", help="lowp_activation_precision of the run"
)
parser.add_argument("--checkpointing", action="store_true", help="Train under gradient checkpointing")
parser.add_argument(
    "--optimizer", choices=tuple(OPTIMIZER_KNOBS), default="adamw_bf16", help="The optimizer that steps"
)
ARGS = parser.parse_args()
if ARGS.optimizer == "adamw_torch_fused" and ARGS.ep_size == 1:
    parser.error("--optimizer adamw_torch_fused needs --ep-size 2: FSDP2-managed experts are never cached")
QUANT_FORMAT = LOWP_RECIPES[ARGS.precision].quant_format
# Expert weights are stored ``[E, K, N]``.
CONTRACTION_AXIS = 1


def _simulated_entry_is_current(weight: torch.Tensor) -> bool | None:
    entry = quantization._weight_dequant_cache.get(weight, (weight._version, QUANT_FORMAT, CONTRACTION_AXIS))
    if entry is None:
        return None
    return torch.equal(entry, quantization._block_round_trip(weight, QUANT_FORMAT, CONTRACTION_AXIS).to(weight.dtype))


def _native_entry_is_current(weight: torch.Tensor) -> bool | None:
    entry = deepgemm._weight_caches[QUANT_FORMAT].get(weight, weight._version)
    if entry is None:
        return None
    fresh = deepgemm._quant_weight(weight, QUANT_FORMAT, cacheable=False)
    # As floats, the one read of fp8 elements the production path itself runs on CUDA.
    return all(torch.equal(served.float(), recast.float()) for served, recast in zip(entry, fresh, strict=True))


class _ExpertVersions(TrainerCallback):
    """Before each write, whatever the step's forwards left in the weight cache must be the quantization of the weight
    as it is now: a write that does not advance the key keeps serving an older one. A rank with no token for an expert
    leaves no entry for it, so ``compared`` keeps the check from passing on nothing."""

    def __init__(self, model, entry_is_current):
        self.weights = [param for layer in ep_layers(model) for _, param in layer.expert_named_params()]
        self.per_step: list[list[int]] = []
        self._entry_is_current = entry_is_current
        self.compared = 0
        self.stale = 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.per_step.append([param._version for param in self.weights])

    @torch.no_grad()
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._entry_is_current is None:
            return
        verdicts = [self._entry_is_current(param) for param in self.weights]
        self.compared += sum(verdict is not None for verdict in verdicts)
        self.stale += sum(verdict is False for verdict in verdicts)


def _count_calls(module, name: str) -> list[int]:
    """Replace ``module.name`` for the process with a wrapper counting its calls."""
    real, calls = getattr(module, name), [0]

    def counted(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    setattr(module, name, counted)
    return calls


def _record_cached_casts() -> list[int]:
    """Replace ``deepgemm._quant_weight`` for the process with a wrapper recording how many casts the weight cache
    holds as each call returns."""
    real, cached = deepgemm._quant_weight, []

    def recorded(*args, **kwargs):
        operand = real(*args, **kwargs)
        cached.append(sum(map(len, deepgemm._weight_caches.values())))
        return operand

    deepgemm._quant_weight = recorded
    return cached


class _CallsBeforeTheLastStep(TrainerCallback):
    """``calls`` as the last step begins: the first forward's kernel warm-up runs the counted backward itself."""

    def __init__(self, calls: list[int]):
        self.calls, self.count = calls, 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.count = self.calls[0]


class _CallsPerForward(TrainerCallback):
    """How many of ``calls`` each forward of the last EP layer made, and how many forwards the trained model ran. Under
    gradient checkpointing the backward runs that layer again."""

    def __init__(self, calls: list[int]):
        self.calls, self.per_forward, self.model_forwards, self._seen = calls, [], 0, 0

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        model.register_forward_hook(lambda *_: setattr(self, "model_forwards", self.model_forwards + 1))
        ep_layers(model)[-1].register_forward_hook(self._record)

    def _record(self, *_):
        self.per_forward.append(self.calls[0] - self._seen)
        self._seen = self.calls[0]


def _train(
    ctx, checkpoint: str, tokenizer, output_dir: str, entry_is_current, lowp: LowpSpec | None = None, callbacks=()
) -> tuple[list[float], _ExpertVersions, bool]:
    """The run's losses, the expert version counters and weight-cache checks it saw, and whether the --optimizer
    stepped it."""
    pc = ParallelismConfig(
        ep_size=ARGS.ep_size,
        lowp=lowp or LowpSpec(precision=ARGS.precision, activation_precision=ARGS.activation),
        **OPTIMIZER_KNOBS[ARGS.optimizer],
    )
    model, _ = load_distributed_model(
        checkpoint, pc, torch.bfloat16, trust_remote_code=False, attn_implementation="eager", use_liger_kernel=False
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=output_dir,
            max_steps=TOTAL_STEPS,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            learning_rate=5e-3,
            lr_scheduler_type="constant",
            max_length=128,
            bf16=True,
            gradient_checkpointing=ARGS.checkpointing,
            use_liger_kernel=False,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            logging_nan_inf_filter=False,
            dataloader_drop_last=True,
            dataloader_num_workers=0,
            seed=SEED,
        ),
        train_dataset=create_sft_dataset(64, tokenizer, seed=SEED),
        processing_class=tokenizer,
        parallelism_config=pc,
    )
    versions = _ExpertVersions(trainer.model, entry_is_current)
    for callback in (versions, *callbacks):
        trainer.add_callback(callback)
    trainer.train()
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    if ARGS.optimizer == "adamw_bf16":
        requested = isinstance(optimizer, AdamWBF16)
    else:
        requested = type(optimizer) is torch.optim.AdamW and all(group["fused"] for group in optimizer.param_groups)
    losses = step_losses(trainer)
    finish_phase(trainer)
    return losses, versions, requested


def _versions_advanced(versions: _ExpertVersions, by: int | None = None) -> bool:
    """Every expert weight's version rises across every step, by exactly ``by`` when given."""
    steps = versions.per_step
    return (
        len(steps) == TOTAL_STEPS
        and bool(versions.weights)
        and all(
            all(
                later > earlier if by is None else later == earlier + by
                for earlier, later in zip(before, after, strict=True)
            )
            for before, after in zip(steps, steps[1:], strict=False)
        )
    )


def _shared_checks(versions: _ExpertVersions, requested_optimizer: bool) -> dict[str, bool]:
    checks = {
        "the_requested_optimizer_stepped_the_run": requested_optimizer,
        "expert_weight_versions_advance_every_step_on_every_rank": world_all(_versions_advanced(versions)),
        # FSDP2 manages the experts at ep_size 1 and pins their version counter, so nothing of theirs is cached.
        "cached_entries_were_compared_wherever_weights_are_cached": world_all(
            (versions.compared > 0) == (ARGS.ep_size > 1)
        ),
        "cached_entries_quantize_the_current_weight": world_all(versions.stale == 0),
    }
    if ARGS.optimizer == "adamw_torch_fused":
        # The first forward's kernel warm-up caches every bank and torch's fused step leaves the counter alone, so the
        # caches' step hook alone advances each bank, once a step even where both DeepGEMM casts hold it.
        checks["each_expert_weight_advances_once_a_step"] = world_all(_versions_advanced(versions, by=1))
    return checks


def _run_simulated(ctx, checkpoint: str, tokenizer) -> dict:
    cached, versions, requested_optimizer = _train(
        ctx, checkpoint, tokenizer, os.path.join(ctx.output_dir, "cached"), _simulated_entry_is_current
    )
    os.environ["HALO_LOWP_WEIGHT_CACHE"] = "0"
    uncached, _, _ = _train(ctx, checkpoint, tokenizer, os.path.join(ctx.output_dir, "uncached"), None)
    del os.environ["HALO_LOWP_WEIGHT_CACHE"]

    checks = _shared_checks(versions, requested_optimizer)
    checks["both_arms_ran_every_step"] = len(cached) == len(uncached) == TOTAL_STEPS
    errors = [abs(a - b) / max(abs(b), 1e-6) for a, b in zip(cached, uncached, strict=False)]
    checks["cached_losses_match_the_uncached_quantization"] = bool(errors) and max(errors) <= LOSS_RTOL
    log(
        f"  {ARGS.precision}: cached {cached}, uncached {uncached}; expert versions {[s[:2] for s in versions.per_step]}"
    )
    return {"checks": checks, "metrics": {"loss_max_rel_err": max(errors, default=float("nan"))}}


def _run_native(ctx, checkpoint: str, tokenizer) -> dict:
    lowp = LowpSpec(
        precision=ARGS.precision,
        backend="native",
        backward_precision=ARGS.backward,
        activation_precision=ARGS.activation,
        apply_dense_mlp=False,
    )
    if ARGS.activation == "bf16":
        # DeepGEMM casts the expert activations to fp8 inside its kernel, so the config refuses weight-only native runs.
        try:
            lowp.validate()
        except ValueError as exc:
            refused = "cannot hold there" in str(exc)
        else:
            refused = False
        log(f"  {ARGS.precision} native with bf16 activations: refused at config={refused}")
        return {"checks": {"native_refuses_bf16_activations": world_all(refused)}, "metrics": {}}
    output_dir = os.path.join(ctx.output_dir, f"native_{ARGS.backward}")
    if not deepgemm.deepgemm_available():
        try:
            _train(ctx, checkpoint, tokenizer, output_dir, None, lowp)
        except RuntimeError as exc:
            refused = "needs the deep_gemm package" in str(exc)
        else:
            refused = False
        log(f"  {ARGS.precision} native without deep_gemm: refused at load={refused}")
        # The Blackwell image ships the wheel, so a refusal there is a broken image, not a pass.
        return {"checks": {"refused_without_deep_gemm": world_all(refused and not is_blackwell_gpu())}, "metrics": {}}

    native_calls = _count_calls(deepgemm, "_deepgemm_forward")
    wgrad_calls = _count_calls(deepgemm, "_fp8_wgrad")
    simulated_calls = _count_calls(expert_gemm, "cached_fake_quant")
    flag_reads = _count_calls(lowp_compute, "verify_finite_mxfp4_weights")
    cached_casts = _record_cached_casts()
    warmed, forwards = _CallsBeforeTheLastStep(wgrad_calls), _CallsPerForward(flag_reads)
    losses, versions, requested_optimizer = _train(
        ctx,
        checkpoint,
        tokenizer,
        output_dir,
        _native_entry_is_current,
        lowp,
        callbacks=(warmed, forwards),
    )

    checks = _shared_checks(versions, requested_optimizer)
    checks["ran_every_step"] = len(losses) == TOTAL_STEPS and all(math.isfinite(loss) for loss in losses)
    checks["one_route_for_the_whole_run"] = world_all(native_calls[0] > 0 and simulated_calls[0] == 0)
    # The MXFP4 weight cast only flags a NaN weight on the device: one read a forward of the last converted layer, which
    # a checkpointed step runs twice, and none under fp8.
    checks["mxfp4_reads_its_non_finite_flag_once_a_forward"] = world_all(
        forwards.model_forwards >= 2 * TOTAL_STEPS
        and len(forwards.per_forward) == forwards.model_forwards * (1 + ARGS.checkpointing)
        and set(forwards.per_forward) == {int(ARGS.precision == "mxfp4")}
        and flag_reads[0] == sum(forwards.per_forward)
    )
    # ``versions`` holds the sharded parameters, which FSDP2 never hands the GEMM, and the cache drops an entry with
    # its weight; so the caches are read as each cast returns, and must be empty at every one.
    checks["fsdp2_managed_experts_cache_no_cast"] = world_all(
        bool(cached_casts) and (max(cached_casts) == 0) == (ARGS.ep_size == 1)
    )
    checks["backward_ran_its_precision"] = world_all((wgrad_calls[0] > warmed.count) == (ARGS.backward == "fp8"))
    log(
        f"  {ARGS.precision} native backward={ARGS.backward}: {losses}; {native_calls[0]} kernel, "
        f"{wgrad_calls[0]} fp8 wgrad, {simulated_calls[0]} simulated, {flag_reads[0]} flag reads over "
        f"{forwards.model_forwards} forwards"
    )
    return {"checks": checks, "metrics": {"native_calls": native_calls[0], "fp8_wgrad_calls": wgrad_calls[0]}}


@gpu_test_main(
    exact_world_size=2,
    prefix=f"lowp_ep_trainer_{ARGS.precision}{f'_native_{ARGS.backward}' if ARGS.native else ''}_ep{ARGS.ep_size}"
    f"{'_checkpointed' if ARGS.checkpointing else ''}{'' if ARGS.optimizer == 'adamw_bf16' else f'_{ARGS.optimizer}'}"
    f"{'' if ARGS.activation == 'match' else f'_act_{ARGS.activation}'}",
)
def run(ctx):
    torch.cuda.set_device(ctx.device)
    pin_deterministic_ep_dispatch()
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    checkpoint = shared_tiny_family_checkpoint(ctx, TINY_MOE_FAMILIES["qwen3_moe"], "lowp_ep_trainer", tokenizer, SEED)
    return (_run_native if ARGS.native else _run_simulated)(ctx, checkpoint, tokenizer)


if __name__ == "__main__":
    run()
