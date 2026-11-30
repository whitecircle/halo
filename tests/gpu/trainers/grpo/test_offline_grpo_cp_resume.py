#!/usr/bin/env python
"""Offline GRPO: train, evaluate, restore the original KL, resume and export, under CP and EP+CP on every MoE family
Ulysses takes, on tiny offline checkpoints."""

import argparse
import math
import os
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from halo.checkpoint.config_export import restore_model_type
from halo.checkpoint.format import REFERENCE_LOGPS_FILE
from halo.checkpoint.parallel.resume_source import resolve_resume_weights_source
from halo.checkpoint.reading import load_full_state_dict
from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.gpt_oss_sinks import (
    SinksPolicy,
    is_sink_key,
    neutralized_sink_value,
    stamped_sinks_policy,
    uses_gpt_oss_sinks,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import combine_across_ranks
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.adapters import unwrap
from tests.common.checkpoint_io import RestorePointSnapshot
from tests.common.distributed import pin_deterministic_ep_dispatch, shared_output_dir
from tests.common.dp_layout import dp_layout_checks, probe_forward
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory, finish_phase
from tests.common.offline_grpo import (
    agree_kl_rows,
    build_offline_grpo_trainer,
    completion_logps,
    doubled_head_kl_verdict,
    doubled_output_head,
    eager_oracle,
    kl_oracle_training_set,
    make_offline_tokenizer,
    offline_grpo_config,
    offline_grpo_dataset,
    pure_kl_batch,
    pure_kl_objective,
    routing_clear_rows,
    sweep_batches,
    token_logps,
)
from tests.common.offline_grpo_reference import restore_reference
from tests.common.optimizer_state import optimizer_state_matches
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, tiny_family_model
from tests.common.tolerances import TOL

SEED = 721
STEPS = 3
CHECKPOINT_STEP = 2
KL_BETA = 0.05
# Fewest training rows with routing headroom the unsharded reference comparison holds: two groups. Over 21 CPU seeds of
# each family's base checkpoint, with eager and sdpa oracles, the fewest of the 144 was 7 (Mistral 4).
REFERENCE_HEADROOM_ROWS = 4
MOE_FAMILIES = tuple(family for family, tiny in TINY_MOE_FAMILIES.items() if tiny.ulysses_cp)


class _ReferenceProbe(OfflineGRPOReferenceMixin):
    """Exercise the production sidecar restore without constructing another Trainer."""


class _OptimizerSnapshot(RestorePointSnapshot):
    """The restore-point snapshot plus the learning rates, the optimizer class and the expert masters."""

    def extra(self):
        optimizer = self.trainer.optimizer
        return {
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "bf16_optimizer": isinstance(getattr(optimizer, "optimizer", optimizer), AdamWBF16),
            "expert_masters": _expert_masters(self.trainer.model),
        }


def _has_second_moments(optimizer_state):
    return any(
        bool(torch.count_nonzero(entry["exp_avg_sq"]))
        for entry in optimizer_state["state"].values()
        if "exp_avg_sq" in entry
    )


def _expert_masters(model):
    """By wrapper ownership rather than checkpoint spelling."""
    expert_ids = {
        id(parameter)
        for layer in model.modules()
        if isinstance(layer, EPMoELayerBase)
        for _, parameter in layer.expert_named_params()
    }
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if id(parameter) in expert_ids
    }


def _save_tiny_model(path, family="qwen3"):
    fast = make_offline_tokenizer()
    torch.manual_seed(SEED)
    model = (
        tiny_family_model(TINY_MOE_FAMILIES[family], fast, overrides={"num_hidden_layers": 2})
        if family in MOE_FAMILIES
        else Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(fast),
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                max_position_embeddings=128,
                tie_word_embeddings=False,
                pad_token_id=fast.pad_token_id,
                eos_token_id=fast.eos_token_id,
            )
        )
    )
    model.to(torch.bfloat16).save_pretrained(path)
    # As a real export does: Bailing's remote config class leaves ``model_type`` unset, so the save drops it.
    restore_model_type(model.config, path)
    fast.save_pretrained(path)


def _build_trainer(ctx, source, output_dir, tokenizer, train, evaluation, *, fields, checkpoint=None, save=False):
    parallelism = ParallelismConfig(**fields)
    cp_size = parallelism.cp_size
    args = offline_grpo_config(
        output_dir,
        steps=STEPS,
        save_steps=CHECKPOINT_STEP,
        seed=SEED,
        kl_beta=KL_BETA,
        sequence_length=16,
        save=save,
        max_grad_norm=1.0,
    )
    trainer = build_offline_grpo_trainer(
        ctx,
        source,
        parallelism,
        args,
        train,
        evaluation,
        checkpoint=checkpoint,
        tokenizer=tokenizer,
        trust_remote_code=TINY.trust_remote_code,
    )
    assert trainer.parallelism_config.is_cp_mode == (cp_size > 1)
    if cp_size > 1:
        assert trainer.cp_config.cp_size == cp_size
    return trainer


def _sink_checks(model, checkpoint=None):
    if not uses_gpt_oss_sinks(model.config):
        return {}
    checks = {"gptoss_sink_policy_neutralized": stamped_sinks_policy(model) is SinksPolicy.NEUTRALIZED}
    if checkpoint is not None:
        state = load_full_state_dict(checkpoint)
        sinks = {name: value for name, value in state.items() if is_sink_key(name)}
        checks["gptoss_exported_sinks_neutralized"] = len(sinks) == model.config.num_hidden_layers and all(
            torch.all(value == neutralized_sink_value(value.dtype)).item() for value in sinks.values()
        )
    return checks


def _reference_rows(dataset):
    return [torch.as_tensor(row, dtype=torch.float32) for row in dataset[REF_PER_TOKEN_LOGPS_COLUMN]]


def _unsharded_reference_error(source, dataset, swept_rows, device):
    model = eager_oracle(source, device, family=TINY)
    errors = []
    with torch.inference_mode():
        for row, swept in zip(dataset, swept_rows, strict=True):
            prompt = row["prompt_input_ids"]
            completion = row["completion_input_ids"]
            tokens = torch.tensor([prompt + completion], dtype=torch.long, device=device)
            logits = model(tokens).logits[:, len(prompt) - 1 : len(prompt) - 1 + len(completion)].float()
            targets = torch.tensor(completion, dtype=torch.long, device=device).view(1, -1, 1)
            unsharded = logits.log_softmax(dim=-1).gather(-1, targets).view(-1).cpu()
            errors.append(float((unsharded - swept).abs().max()))
    del model
    return max(errors, default=math.inf)


def _cp_boundary_rows(trainer, cp_size) -> set[int]:
    """Training rows whose completion starts at or before the CP chunk boundary of their sweep batch and ends past
    it."""
    dataset = trainer.train_dataset
    dp_size, _ = trainer.dp_shard_geometry()
    crossing = set()
    for indices in sweep_batches(len(dataset), trainer.args.per_device_train_batch_size, dp_size):
        batch = [dataset[index] for index in indices]
        chunk_width = trainer.data_collator(batch)["input_ids"].size(1) // cp_size
        crossing.update(
            index
            for index, row in zip(indices, batch, strict=True)
            if len(row["prompt_input_ids"])
            <= chunk_width
            < len(row["prompt_input_ids"]) + len(row["completion_input_ids"])
        )
    return crossing


def _record_training_rows(trainer):
    """The logical rows of each train step, excluding eval sweeps."""
    rows = []
    original = trainer._compute_loss_inner

    def observed(model, inputs, normalizer=None):
        if model.training:
            ids = (
                inputs["input_ids"]
                if trainer.parallelism_config.is_cp_mode
                else torch.cat([inputs["prompt_input_ids"], inputs["completion_input_ids"]], dim=1)
            )
            rows.append(ids.detach().cpu().clone())
        return original(model, inputs, normalizer)

    trainer._compute_loss_inner = observed
    return rows


def _kl_oracle(ctx, trainer, export):
    """``(rows clear the bf16 routing noise, oracle nonzero, trainer loss matches it)``."""
    rows = agree_kl_rows(partial(eager_oracle, export, ctx.device, family=TINY), trainer.train_dataset)
    batch = pure_kl_batch(trainer, rows.rows)
    cp = trainer.parallelism_config.is_cp_mode
    expected = torch.zeros((), device=ctx.device)
    if ctx.rank == 0:
        oracle = eager_oracle(export, ctx.device, family=TINY)
        with doubled_output_head(oracle), torch.no_grad():
            if cp:
                policy = token_logps(oracle, batch["input_ids"], batch["attention_mask"])
                reference = batch[REF_PER_TOKEN_LOGPS_COLUMN][:, 1:]
                valid = batch["labels"][:, 1:] != LABEL_IGNORE_INDEX
            else:
                policy = completion_logps(oracle, batch)
                reference = batch[REF_PER_TOKEN_LOGPS_COLUMN]
                valid = batch["completion_attention_mask"].bool()
            expected = pure_kl_objective(policy, reference, valid, batch["group_size"], KL_BETA)
        del oracle
        cleanup_memory()
    dist.broadcast(expected, src=0)
    return rows.clear, *doubled_head_kl_verdict(
        trainer, batch, lambda _model: expected, f"CP{trainer.parallelism_config.cp_size} nonzero KL oracle"
    )


def _probe(checkpoint, dataset, settings):
    probe = _ReferenceProbe()
    probe.beta = KL_BETA
    probe.args = SimpleNamespace(output_dir=os.path.dirname(checkpoint), resume_from_checkpoint=None)
    probe.ref_model = None
    probe._init_reference_logps(resume_checkpoint=checkpoint)
    return restore_reference(probe, dataset, "training", settings=settings)


def _negative_sidecar_checks(ctx, checkpoint, tokenized_dataset, settings):
    indices = list(range(len(tokenized_dataset)))
    indices[0], indices[2] = indices[2], indices[0]
    reordered = tokenized_dataset.select(indices)
    assert [len(row) for row in reordered["completion_input_ids"]] == [
        len(row) for row in tokenized_dataset["completion_input_ids"]
    ]
    assert reordered["prompt_input_ids"] != tokenized_dataset["prompt_input_ids"]
    try:
        _probe(checkpoint, reordered, settings)
    except ValueError as exc:
        reordered_rejected = "differ from the saved run" in str(exc)
    else:
        reordered_rejected = False

    sidecar = os.path.join(checkpoint, REFERENCE_LOGPS_FILE)
    held = sidecar + ".held"
    if ctx.rank == 0:
        os.replace(sidecar, held)
    dist.barrier()
    try:
        try:
            _probe(checkpoint, tokenized_dataset, settings)
        except RuntimeError as exc:
            missing_rejected = REFERENCE_LOGPS_FILE in str(exc) and "TRAINED" in str(exc)
        else:
            missing_rejected = False
    finally:
        dist.barrier()
        if ctx.rank == 0:
            os.replace(held, sidecar)
        dist.barrier()
    return reordered_rejected, missing_rejected


def _export_comparison(checkpoint, continuous_export, resumed_export):
    checkpoint_weights = load_full_state_dict(checkpoint)
    continuous = load_full_state_dict(continuous_export)
    resumed = load_full_state_dict(resumed_export)
    same_keys = checkpoint_weights.keys() == continuous.keys() == resumed.keys()
    if not same_keys:
        return False, False, False
    # Export rounding of fp32 masters alone must not count as a third optimizer update.
    step_change = torch.linalg.vector_norm(
        torch.cat(
            [
                (continuous[name].float() - checkpoint_weights[name].to(continuous[name].dtype).float()).flatten()
                for name in continuous
            ]
        )
    )
    resume_error = torch.linalg.vector_norm(
        torch.cat([(continuous[name].float() - resumed[name].float()).flatten() for name in continuous])
    )
    model = eager_oracle(resumed_export, family=TINY)
    with torch.no_grad():
        logits = model(torch.tensor([[3, 4, 5]], dtype=torch.long)).logits
    log(f"Step-3 export: checkpoint-to-step delta={step_change:.5g}, resume error={resume_error:.5g}")
    return bool(step_change > 0), bool(resume_error == 0), bool(torch.isfinite(logits).all())


def cp_resume_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cp-size", choices=(1, 2), type=int, default=2)
    parser.add_argument("--family", choices=("qwen3", *MOE_FAMILIES), default="qwen3")
    parser.add_argument("--ep-size", choices=(1, 2), type=int, default=1)
    parser.add_argument("--fp32-masters", action="store_true")
    parser.add_argument("--world", choices=(2, 4), type=int, default=2)
    parser.add_argument("--zero3", action="store_true", help="fsdp_reshard_after_forward=True (FULL_SHARD)")
    parser.add_argument("--unsharded-ep1-experts", action="store_true", help="fsdp_shard_ep1_experts=False")
    parser.add_argument("--gpus-per-node", type=int, default=0, help="simulated NVLink domain width")
    return parser


def _parse_fields(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, dict]:
    """Refuses the shapes the config or the suite cannot run."""
    args = parser.parse_args()
    moe = args.family in MOE_FAMILIES
    if args.fp32_masters and (args.ep_size != 2 or not moe):
        parser.error("--fp32-masters requires a MoE family with --ep-size 2")
    if args.ep_size > 1 and not moe:
        parser.error("--ep-size 2 requires a MoE family")
    if args.zero3 and args.ep_size > 1:
        parser.error("--zero3 (FULL_SHARD) runs only where no expert-distribution group exists (--ep-size 1)")
    if args.unsharded_ep1_experts and (args.ep_size > 1 or args.cp_size > 1 or not moe):
        parser.error("--unsharded-ep1-experts keeps ep1 experts out of FSDP: a MoE family, --ep-size 1, --cp-size 1")
    fields = {
        "cp_size": args.cp_size,
        "ep_size": args.ep_size,
        "ep_fp32_experts": args.fp32_masters,
        "fsdp_reshard_after_forward": args.zero3,
        "fsdp_shard_ep1_experts": not args.unsharded_ep1_experts,
        "gpus_per_node": args.gpus_per_node,
    }
    return args, fields


def run(ctx) -> dict:
    args = ARGS
    cp_size, ep_size, fp32_masters = args.cp_size, args.ep_size, args.fp32_masters
    if ep_size > 1:
        # Exact resume compares the same routed-token order, not atomic receive-slot races.
        pin_deterministic_ep_dispatch()
    log(f"offline GRPO {args.family}: {FIELDS} on {ctx.world_size} ranks")
    shared = shared_output_dir(ctx)
    base = os.path.join(shared, f"tiny_{args.family}")
    output = os.path.join(shared, "train")
    continuous_export = os.path.join(shared, "continuous_export")
    resumed_export = os.path.join(shared, "resumed_export")
    if ctx.rank == 0:
        _save_tiny_model(base, args.family)
    dist.barrier()
    tokenizer = AutoTokenizer.from_pretrained(base)
    train, evaluation = kl_oracle_training_set(8, SEED), offline_grpo_dataset(4, 6)

    trainer = _build_trainer(ctx, base, output, tokenizer, train, evaluation, fields=FIELDS, save=True)
    initial_masters = {}
    if fp32_masters:
        # The construction's reference sweep is a forward, which leaves unsharded parameters registered.
        reshard_fsdp2_modules(unwrap(trainer.model))
        initial_masters = _expert_masters(trainer.model)
    saved_state = _OptimizerSnapshot("save", trainer, capture_optimizer=True)
    trainer.add_callback(saved_state)
    checks = {"run_start_reference_swept": REF_PER_TOKEN_LOGPS_COLUMN in trainer.train_dataset.column_names}
    checks.update({f"fresh_{name}": value for name, value in _sink_checks(trainer.model).items()})
    initial_train_rows = _reference_rows(trainer.train_dataset)
    initial_eval_rows = _reference_rows(trainer.eval_dataset)
    if ctx.rank == 0:
        # The sweep's kernels are not the eager oracle's, so only rows whose routing leads bf16 noise with headroom
        # compare.
        compared = routing_clear_rows(
            partial(eager_oracle, base, ctx.device, family=TINY), trainer.train_dataset
        ).headroom
        oracle_error = _unsharded_reference_error(
            base, trainer.train_dataset.select(compared), [initial_train_rows[index] for index in compared], ctx.device
        )
        checks["reference_rows_clear_routing_noise"] = len(compared) >= REFERENCE_HEADROOM_ROWS
        completion_lengths = {len(trainer.train_dataset[index]["completion_input_ids"]) for index in compared}
        checks["variable_length_reference_rows"] = len(completion_lengths) >= 2
        if cp_size > 1:
            checks["reference_crosses_cp_boundary"] = not _cp_boundary_rows(trainer, cp_size).isdisjoint(compared)
        checks["reference_matches_unsharded"] = oracle_error < TOL.logprob_atol
        log(
            f"initial CP{cp_size} reference vs unsharded max logp error={oracle_error:.5g} over {len(compared)}/"
            f"{len(initial_train_rows)} rows with routing headroom"
        )
    settings = trainer._reference_settings()
    tokenized = trainer.train_dataset.remove_columns(REF_PER_TOKEN_LOGPS_COLUMN)
    uninterrupted_rows = _record_training_rows(trainer)
    result = trainer.train()
    checks["fresh_train_three_steps"] = trainer.state.global_step == STEPS and math.isfinite(result.training_loss)
    checks |= dp_layout_checks(
        trainer.model,
        FIELDS,
        world_size=ctx.world_size,
        ep_config=trainer._ep_config,
        forward=partial(probe_forward, trainer.model, ctx.device),
    )
    checks["fresh_eval_finite"] = any(
        entry.get("step") == STEPS and math.isfinite(entry["eval_loss"])
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    )
    checkpoint = os.path.join(output, f"checkpoint-{CHECKPOINT_STEP}")
    sidecar_path = os.path.join(checkpoint, REFERENCE_LOGPS_FILE)
    dist.barrier()
    checks["checkpoint_and_reference_sidecar"] = os.path.isfile(sidecar_path)
    payload = torch.load(sidecar_path, map_location="cpu", weights_only=True)
    checks["train_and_eval_reference_saved"] = set(payload) == {"training", "evaluation"} and all(
        payload[split]["values"].numel() > 0 for split in ("training", "evaluation")
    )
    checks.update({f"checkpoint_{name}": value for name, value in _sink_checks(trainer.model, checkpoint).items()})
    trainer.save_model(continuous_export)
    dist.barrier()
    checks.update(
        {f"continuous_{name}": value for name, value in _sink_checks(trainer.model, continuous_export).items()}
    )
    checks["kl_rows_clear_routing_noise"], checks["kl_oracle_nonzero"], checks["kl_matches_unsharded_after_update"] = (
        _kl_oracle(ctx, trainer, continuous_export)
    )
    checks["row_reorder_rejected"], checks["missing_reference_rejected"] = _negative_sidecar_checks(
        ctx, checkpoint, tokenized, settings
    )
    finish_phase(trainer)
    saved_state.trainer = None
    del trainer
    dist.barrier()

    source = resolve_resume_weights_source(
        checkpoint, SimpleNamespace(model_name_or_path=base), ParallelismConfig(**FIELDS)
    )
    checks["path_b_uses_trained_checkpoint"] = source == checkpoint
    with patch.object(
        OfflineGRPOTrainer, "_sweep_reference_logps", side_effect=AssertionError("reswept KL reference")
    ):
        resumed = _build_trainer(
            ctx, source, output, tokenizer, train, evaluation, fields=FIELDS, checkpoint=checkpoint
        )
    at_save = saved_state.captured or {}
    if fp32_masters:
        expected_masters = at_save.get("expert_masters", {})
        restored_masters = _expert_masters(resumed.model)
        off_grid = {
            name for name, value in expected_masters.items() if not torch.equal(value, value.bfloat16().float())
        }
        trained = {name for name, value in expected_masters.items() if not torch.equal(value, initial_masters[name])}
        log(f"fp32 expert masters: {len(trained)}/{len(expected_masters)} trained, {len(off_grid)} off the bf16 grid")
        some_rank_off_grid = combine_across_ranks(bool(off_grid), any, what="fp32 expert masters off the bf16 grid")
        # A group-limited router can send three steps of tokens to one rank's experts alone, and a master no step
        # touched stays on the grid it loaded on: every trained one must have left it, and some rank must hold one.
        checks["fp32_expert_masters_off_bf16_grid"] = (
            bool(expected_masters)
            and all(value.dtype == torch.float32 for value in expected_masters.values())
            and trained <= off_grid
            and some_rank_off_grid
        )
        checks["fp32_expert_masters_exact_before_resumed_forward"] = (
            expected_masters.keys() == restored_masters.keys()
            and bool(expected_masters)
            and all(
                restored_masters[name].dtype == torch.float32
                and torch.equal(expected_masters[name], restored_masters[name])
                for name in expected_masters
            )
        )
    start_export = os.path.join(shared, "resumed_start_export")
    resumed.save_model(start_export)
    if ctx.rank == 0:
        saved = load_full_state_dict(checkpoint)
        restored = load_full_state_dict(start_export)
        # Serving exports round masters to the run dtype; their exact live values are checked above.
        checks["checkpoint_weights_loaded_exactly"] = saved.keys() == restored.keys() and all(
            torch.equal(saved[key].to(restored[key].dtype), restored[key]) for key in saved
        )
    checks["train_reference_restored"] = all(
        torch.equal(before, after)
        for before, after in zip(initial_train_rows, _reference_rows(resumed.train_dataset), strict=True)
    )
    checks["eval_reference_restored"] = all(
        torch.equal(before, after)
        for before, after in zip(initial_eval_rows, _reference_rows(resumed.eval_dataset), strict=True)
    )
    restored_state = _OptimizerSnapshot("train_begin", resumed, capture_optimizer=True)
    resumed.add_callback(restored_state)
    resumed_rows = _record_training_rows(resumed)
    resumed_result = resumed.train(resume_from_checkpoint=checkpoint)
    at_resume = restored_state.captured or {}
    optimizer_exact, reason = optimizer_state_matches(
        at_save.get("optimizer") or {"state": {}}, at_resume.get("optimizer") or {"state": {}}
    )
    checks["optimizer_state_restored_exactly"] = optimizer_exact
    if not optimizer_exact:
        log(f"optimizer restore: {reason}")
    checks["production_adamw_bf16_resumed"] = at_resume.get("bf16_optimizer", False)
    checks["optimizer_learning_rates_restored"] = at_save.get("learning_rates") == at_resume.get("learning_rates")
    if ctx.rank == 0:
        log(
            f"optimizer learning rates at checkpoint/resume: {at_save.get('learning_rates')} / {at_resume.get('learning_rates')}"
        )
    checks["resume_uses_same_step_three_rows"] = (
        len(uninterrupted_rows) == STEPS
        and len(resumed_rows) == STEPS - CHECKPOINT_STEP
        and torch.equal(uninterrupted_rows[CHECKPOINT_STEP], resumed_rows[0])
    )
    if ctx.rank == 0:
        log(f"step-3 rows match on resume: {checks['resume_uses_same_step_three_rows']}")
    checks["resume_next_optimizer_step"] = (
        resumed.state.global_step == STEPS
        and math.isfinite(resumed_result.training_loss)
        and _has_second_moments(at_resume.get("optimizer") or {"state": {}})
        and at_resume.get("sched_last_epoch") == CHECKPOINT_STEP
    )
    checks["resumed_eval_finite"] = any(
        entry.get("step") == STEPS and math.isfinite(entry["eval_loss"])
        for entry in resumed.state.log_history
        if "eval_loss" in entry
    )
    resumed.save_model(resumed_export)
    dist.barrier()
    if ctx.rank == 0:
        checks.update(
            {f"resumed_{name}": value for name, value in _sink_checks(resumed.model, resumed_export).items()}
        )
        changed, matched, loadable = _export_comparison(checkpoint, continuous_export, resumed_export)
        checks["step_three_changed_weights"] = changed
        checks["resumed_step_matches_continuous"] = matched
        checks["hf_export_loads_and_scores"] = loadable
    checks = ctx.broadcast_checks(checks)
    metrics = ctx.metrics(resumed)
    finish_phase(resumed)
    restored_state.trainer = None
    return {"checks": checks, "metrics": metrics}


ARGS, FIELDS = _parse_fields(cp_resume_parser())
# Its tiny-roster entry, or the dense Qwen3's.
TINY = TINY_MOE_FAMILIES.get(ARGS.family, TINY_DENSE_FAMILY)
main = gpu_test_main(exact_world_size=ARGS.world, prefix="offline_grpo_cp_resume")(run)

if __name__ == "__main__":
    main()
