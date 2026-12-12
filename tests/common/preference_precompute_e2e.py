"""The DPO / KTO ``precompute_ref_log_probs`` resume body. A Path-B resume builds the policy from the checkpoint first,
so TRL's sweep would score trained weights and zero every log-ratio; checkpoints carry the untrained columns
(``reference_logps.pt``) instead. A control not told the checkpoint must rederive different columns; a missing
sidecar must refuse. The ``mok`` layout sizes MoK's buffers from the trainer's config as the entry scripts do."""

import argparse
import math
import os
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import torch
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer

from halo.checkpoint.format import REFERENCE_LOGPS_FILE
from halo.checkpoint.parallel.resume_source import resolve_resume_weights_source
from halo.configs.parallelism_arguments import ParallelismArguments, parallelism_config_from_args
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.consensus import barrier_on_exit
from tests.common.adapters import load_peft_model
from tests.common.checkpoint_io import loading_problems, model_save_checks, safetensors_state_dict
from tests.common.distributed import shared_scratch_dir
from tests.common.dp_layout import dp_layout_checks, probe_forward
from tests.common.memory import cleanup_memory, finish_phase
from tests.common.models import QWEN3_0_6B
from tests.common.mok_runs import MOK_TINY_OVERRIDES, MoKLaunches
from tests.common.preference_precompute import TRAINERS, column
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, shared_tiny_family_checkpoint
from tests.common.tolerances import TOL

# Each layout's world size and ParallelismConfig fields.
MODES = {
    "dp2": (2, {}),
    "ep2": (2, {"ep_size": 2}),
    "ep1": (2, {"ep_size": 1}),
    "tp2": (2, {"tp_size": 2}),
    "etp2": (2, {"ep_size": 1, "expert_tp_size": 2}),
    "ep2tp2": (2, {"ep_size": 2, "tp_size": 2}),
    "ep2etp2": (4, {"ep_size": 2, "expert_tp_size": 2}),
    "dp2_zero3": (2, {"fsdp_reshard_after_forward": True}),
    "ep1_zero3": (2, {"ep_size": 1, "fsdp_reshard_after_forward": True}),
    "ep1_unsharded": (2, {"ep_size": 1, "fsdp_shard_ep1_experts": False}),
    "hsdp": (4, {"use_hsdp": True, "gpus_per_node": 2}),
    "ep2dp2": (4, {"ep_size": 2}),
    "ep2x2dom": (4, {"ep_size": 2, "gpus_per_node": 2}),
    "tp2dp2": (4, {"tp_size": 2}),
    "mok": (4, {"ep_size": 4, "moe_backend": "mok"}),
}
DENSE = "dense"
# KTO's own loss computes a KL term from mismatched completions; ``apo_zero_unpaired`` has none.
KTO_LOSSES = ("kto", "apo_zero_unpaired")
SEED = 42
N_ROWS = 16
# TRL precomputes each under its dict key.
EVAL_SPLITS = {"alpha": 6, "beta": 4}
BATCH_SIZE = 2
TOTAL_STEPS = 4
SAVE_AT_STEP = 2
MAX_LENGTH = 96
# Large enough that two steps move log-probs well off the reference, so a re-derived reference lands visibly elsewhere.
LEARNING_RATE = 2e-3
# The control's sweep vs the base run's columns. Two trained steps move the smallest split's columns by 0.49 (KTO,
# Qwen3.8-Flash-Next at etp2) to 0.86 nats (the same at ep1); this sits well under that and orders over a sequence
# log-prob's fp32 rounding.
CONTROL_MIN_LOGP_DELTA = 0.1
# FlexAttention graphs compile at load outside deterministic mode, so the trainer refuses ``full_determinism`` on
# ``sdpa_flex_sliding``. Plain SDPA keeps every family on the one attention.
PLAIN_SDPA_ENV = {"HALO_FLEX_SLIDING": "0"}


def world_size(mode: str) -> int:
    return MODES[mode][0]


def config_fields(mode: str) -> dict:
    return MODES[mode][1]


def precompute_resume_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", choices=sorted(TRAINERS), default="dpo")
    parser.add_argument("--family", choices=sorted((DENSE, *TINY_MOE_FAMILIES)), required=True)
    parser.add_argument("--mode", choices=sorted(MODES), default="ep2")
    parser.add_argument("--peft", action="store_true")
    parser.add_argument("--kto-loss", choices=KTO_LOSSES, default="kto")
    return parser


def build_text_rows(kind: str, n: int, start: int = 0) -> dict:
    """Text rows with ragged completions, so rows and a swapped reference score differently; ``start`` keeps each
    split's rows its own."""
    ids = range(start, start + n)
    prompts = [f"Question {i}: what is {i} plus {i}?" for i in ids]
    answers = [" The answer is " + " ".join(str(2 * i + j) for j in range(1 + i % 5)) + "." for i in ids]
    if kind == "dpo":
        rejected = [" Perhaps " + " ".join(str(3 * i + j) for j in range(1 + (i + 3) % 5)) + " ok." for i in ids]
        return {"prompt": prompts, "chosen": answers, "rejected": rejected}
    return {"prompt": prompts, "completion": answers, "label": [i % 2 == 0 for i in ids]}


def _training_args(kind: str, output_dir: str, *, save_at: int | None, kto_loss: str):
    loss = {"loss_type": kto_loss} if kind == "kto" else {}
    return TRAINERS[kind][1](
        output_dir=output_dir,
        max_steps=TOTAL_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy="no",
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant",
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="steps" if save_at else "no",
        save_steps=save_at or 0,
        report_to=[],
        seed=SEED,
        # Phase 2 replays phase 1 exactly: DeepEP dispatch and the per-expert scatter order sums by atomics otherwise.
        full_determinism=True,
        bf16=True,
        gradient_checkpointing=False,
        precompute_ref_log_probs=True,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=True,  # EP leaves inactive experts gradient-free
        max_length=MAX_LENGTH,
        **loss,
    )


def _reference_columns(trainer) -> dict[str, dict[str, torch.Tensor]]:
    splits = {"train": trainer.train_dataset, **trainer.eval_dataset}
    return {
        name: {key: column(dataset, key) for key in trainer._reference_columns()} for name, dataset in splits.items()
    }


def _precomputed(trainer, columns: dict[str, dict[str, torch.Tensor]]) -> bool:
    """Whether each split's columns are what a sweep writes: one finite, negative sequence log-prob per row."""
    splits = {"train": trainer.train_dataset, **trainer.eval_dataset}
    return all(
        bool(columns[name])
        and all(
            len(values) == len(dataset) and bool(torch.isfinite(values).all() and (values < 0).all())
            for values in columns[name].values()
        )
        for name, dataset in splits.items()
    )


def _losses_by_step(trainer) -> dict[int, float]:
    return {entry["step"]: entry["loss"] for entry in trainer.state.log_history if "loss" in entry}


def _split_deltas(actual: dict, reference: dict) -> dict[str, float]:
    """Per split, the largest |difference| over its columns; a split missing from ``actual`` counts as infinitely
    far."""
    return {
        name: max(float((actual[name][key] - values).abs().max()) for key, values in columns.items())
        if name in actual
        else math.inf
        for name, columns in reference.items()
    }


def _columns_equal(actual: dict, reference: dict) -> bool:
    return sorted(actual) == sorted(reference) and all(
        torch.equal(actual[name][key], values)
        for name, columns in reference.items()
        for key, values in columns.items()
    )


@patch.dict(os.environ, PLAIN_SDPA_ENV)
def run_precompute_resume(
    ctx, *, trainer: str, family: str, mode: str, peft: bool, kto_loss: str, chunked_dpo: bool = False
) -> dict:
    """The phases for one trainer, family and layout on plain SDPA; ``peft`` trains attention LoRA over a frozen base,
    whose disabled adapters are the reference."""
    kind = trainer
    if chunked_dpo and (kind != "dpo" or peft or (family, mode) not in ((DENSE, "dp2"), ("qwen3_moe", "ep2"))):
        raise ValueError("The bounded DPO lifecycle rows cover dense DP2 and Qwen3-MoE EP2, without adapters.")
    tiny = TINY_DENSE_FAMILY if family == DENSE else TINY_MOE_FAMILIES[family]
    mok = config_fields(mode).get("moe_backend") == "mok"
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    label = f"{kind}_{family}_{mode}{'_lora' if peft else ''}{'_' + kto_loss if kind == 'kto' else ''}"
    shared = shared_scratch_dir(f"pref_precompute_resume_{label}")
    tiny_dir = shared_tiny_family_checkpoint(
        ctx,
        tiny,
        f"pref_precompute_resume_{label}_tiny_model",
        AutoTokenizer.from_pretrained(QWEN3_0_6B),
        SEED,
        overrides=MOK_TINY_OVERRIDES if mok else None,
    )
    dataset_dirs = {name: os.path.join(shared, f"dataset_{name}") for name in ("train", *EVAL_SPLITS)}
    train_out = os.path.join(shared, "train_out")
    ckpt_dir = os.path.join(train_out, f"checkpoint-{SAVE_AT_STEP}")
    bare_ckpt_dir = os.path.join(shared, "checkpoint_without_sidecar")
    if ctx.rank == 0:
        # A standalone rerun gets the same MASTER_PORT-keyed dir; phase 4 copies into a fixed path.
        shutil.rmtree(shared, ignore_errors=True)
        ctx.on_teardown(lambda: shutil.rmtree(shared, ignore_errors=True))
        # Built once for every rank and phase, so each tokenizes the same rows.
        Dataset.from_dict(build_text_rows(kind, N_ROWS)).save_to_disk(dataset_dirs["train"])
        start = N_ROWS
        for name, n in EVAL_SPLITS.items():
            Dataset.from_dict(build_text_rows(kind, n, start)).save_to_disk(dataset_dirs[name])
            start += n
    ctx.barrier()
    if mok:
        # As the entry scripts build it: the token budget it derives from the trainer's config sizes MoK's buffers,
        # for the reference sweep too.
        pc = parallelism_config_from_args(
            ParallelismArguments(expert_parallel_size=config_fields(mode)["ep_size"], moe_backend="mok"),
            trainer_cls=TRAINERS[kind][0],
            training_config=_training_args(kind, train_out, save_at=SAVE_AT_STEP, kto_loss=kto_loss),
        )
    else:
        pc = ParallelismConfig(**config_fields(mode))
    mok_launches = MoKLaunches().install() if mok else None
    log(f"  {label}: {pc.mode_string or 'dp'}, data_parallel_size={pc.data_parallel_size}")
    first_resumed_step = SAVE_AT_STEP + 1

    def build_trainer(weights_dir: str, output_dir: str, *, save_at=None, **resume_context):
        """The trainer over a policy loaded from ``weights_dir`` the way the entry scripts load it."""
        if peft:
            model, tokenizer, peft_config = load_peft_model(
                "lora",
                pc,
                model_name=weights_dir,
                attn_implementation="sdpa",
                use_liger_kernel=False,
                # Where the checkpoint index cannot name the attention projections.
                lora_target_modules=list(tiny.attention_targets) or None,
            )
        else:
            model, tokenizer = load_distributed_model(
                model_name_or_path=weights_dir,
                parallelism_config=pc,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                use_liger_kernel=False,
                trust_remote_code=tiny.trust_remote_code,
            )
            peft_config = None
        built = TRAINERS[kind][0](
            model=model,
            args=_training_args(kind, output_dir, save_at=save_at, kto_loss=kto_loss),
            train_dataset=load_from_disk(dataset_dirs["train"]),
            eval_dataset={name: load_from_disk(dataset_dirs[name]) for name in EVAL_SPLITS},
            processing_class=tokenizer,
            parallelism_config=pc,
            peft_config=peft_config,
            **({"use_chunked_dpo_logprobs": True} if chunked_dpo else {}),
            **resume_context,
        )
        ctx.on_teardown(built.cleanup_ep)
        return built

    def resume_context(checkpoint: str) -> tuple[str, dict]:
        """Where the entry scripts load the policy from on this resume, and what they tell the trainer."""
        source = resolve_resume_weights_source(checkpoint, SimpleNamespace(model_name_or_path=tiny_dir), pc)
        return source, {"resume_checkpoint": checkpoint, "policy_from_checkpoint": source == checkpoint}

    log(f"\n--- Phase 1 ({label}): continuous {TOTAL_STEPS} steps, checkpoint at {SAVE_AT_STEP} ---")
    built = build_trainer(tiny_dir, train_out, save_at=SAVE_AT_STEP)
    base_columns = _reference_columns(built)
    checks["every_split_was_precomputed"] = set(base_columns) == {"train", *EVAL_SPLITS} and _precomputed(
        built, base_columns
    )
    built.train()
    continuous = _losses_by_step(built)
    if mok:
        # The sweep in the constructor and the steps: every EP layer's no-grad and training forwards ran on MoK.
        checks |= mok_launches.checks(built.model, mxfp8=False, device=ctx.device)
    if chunked_dpo:
        evaluation = built.evaluate()
        checks["bounded_eval_loss_is_finite"] = all(
            math.isfinite(evaluation[f"eval_{name}_loss"]) for name in EVAL_SPLITS
        )
        exported = os.path.join(shared, "export")
        built.save_model(exported)
        ctx.barrier()
        with barrier_on_exit("DPO exported-model artifact and stock HF checks"):
            export_checks = model_save_checks(exported, ctx.rank)
            if ctx.rank == 0:
                stock, info = tiny.load_class.from_pretrained(
                    exported, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
                )
                base = tiny.load_class.from_pretrained(tiny_dir, dtype=torch.bfloat16).state_dict()
                export_checks["bounded_export_loads_with_stock_hf"] = not loading_problems(info)
                weights = safetensors_state_dict(exported)
                trained = safetensors_state_dict(os.path.join(train_out, f"checkpoint-{TOTAL_STEPS}"))
                export_checks["bounded_export_contains_trained_weights"] = bool(weights) and any(
                    not torch.equal(value, base[name].to(value.dtype)) for name, value in weights.items()
                )
                export_checks["bounded_export_matches_final_checkpoint"] = weights.keys() == trained.keys() and all(
                    torch.equal(value, trained[name].to(value.dtype)) for name, value in weights.items()
                )
                with torch.no_grad():
                    export_checks["bounded_export_forward_is_finite"] = bool(
                        stock(input_ids=torch.ones(1, 4, dtype=torch.long), use_cache=False).logits.isfinite().all()
                    )
                del stock, base, weights, trained
        checks |= ctx.broadcast_checks(export_checks)
    checks |= dp_layout_checks(
        built.model,
        config_fields(mode),
        world_size=ctx.world_size,
        ep_config=built._ep_config,
        forward=lambda: probe_forward(built.model, ctx.device),
    )
    finish_phase(built)
    ctx.barrier()
    checks["continuous_ran_all_steps"] = sorted(continuous) == list(range(1, TOTAL_STEPS + 1))
    checks["checkpoint_carries_the_sidecar"] = os.path.isfile(os.path.join(ckpt_dir, REFERENCE_LOGPS_FILE))
    if not (checks["continuous_ran_all_steps"] and checks["checkpoint_carries_the_sidecar"]):
        return {"checks": checks, "metrics": metrics}
    metrics["continuous_first_resumed_step_loss"] = continuous[first_resumed_step]

    source, told = resume_context(ckpt_dir)
    from_checkpoint = told["policy_from_checkpoint"]
    checks["policy_source_matches_the_layout"] = from_checkpoint is not peft
    log(f"\n--- Phase 2 ({label}): resume from checkpoint-{SAVE_AT_STEP}, policy from {source} ---")
    built = build_trainer(source, os.path.join(shared, "resume_out"), **told)
    resumed_columns = _reference_columns(built)
    built.train(resume_from_checkpoint=ckpt_dir)
    resumed = _losses_by_step(built)
    finish_phase(built)
    ctx.barrier()
    checks["resumed_reference_columns_equal_the_base_run"] = _columns_equal(resumed_columns, base_columns)
    resumed_delta = abs(resumed.get(first_resumed_step, math.inf) - continuous[first_resumed_step])
    metrics["resumed_first_step_loss"] = resumed.get(first_resumed_step, math.nan)
    metrics["resumed_first_step_loss_delta"] = resumed_delta
    checks["resumed_first_step_loss_matches_continuous"] = resumed_delta < TOL.replayed_resume_loss_abs

    log(f"\n--- Phase 3 ({label}): the same resume, trainer NOT told (control) ---")
    built = build_trainer(source, os.path.join(shared, "control_out"))
    control_columns = _reference_columns(built)
    built.train(resume_from_checkpoint=ckpt_dir)
    control = _losses_by_step(built)
    finish_phase(built)
    ctx.barrier()
    control_deltas = _split_deltas(control_columns, base_columns)
    # The smallest split's miss: every split is re-swept off the policy.
    metrics["control_reference_max_logp_delta"] = min(control_deltas.values())
    control_delta = abs(control.get(first_resumed_step, math.inf) - continuous[first_resumed_step])
    metrics["control_first_step_loss_delta"] = control_delta
    if from_checkpoint:
        checks["control_reference_misses_the_base_run"] = (
            metrics["control_reference_max_logp_delta"] > CONTROL_MIN_LOGP_DELTA
        )
        checks["control_first_step_loss_is_finite"] = math.isfinite(control_delta)
        # Balanced KTO losses can cancel even when reference columns differ substantially.
        if kind == "dpo":
            checks["control_first_step_loss_misses_continuous"] = math.isfinite(control_delta) and (
                control_delta > TOL.control_min_loss_shift(TOL.replayed_resume_loss_abs)
            )
    else:
        checks["control_sweep_of_the_base_reproduces_the_base_run"] = _columns_equal(control_columns, base_columns)

    log(f"\n--- Phase 4 ({label}): resume from a copy without {REFERENCE_LOGPS_FILE} ---")
    if ctx.rank == 0:
        shutil.copytree(ckpt_dir, bare_ckpt_dir, ignore=shutil.ignore_patterns(REFERENCE_LOGPS_FILE))
    ctx.barrier()
    bare_source, bare_told = resume_context(bare_ckpt_dir)
    try:
        built = build_trainer(bare_source, os.path.join(shared, "refusal_out"), **bare_told)
        refusal = None
    except RuntimeError as exc:
        built, refusal = None, str(exc)
    if from_checkpoint:
        checks["resume_without_the_sidecar_refuses"] = (
            refusal is not None and "TRAINED weights as the reference" in refusal
        )
    else:
        checks["resume_without_the_sidecar_sweeps_the_base"] = built is not None and _columns_equal(
            _reference_columns(built), base_columns
        )
    if built is not None:
        finish_phase(built)
    cleanup_memory()

    log(
        f"continuous step-{first_resumed_step} loss {continuous[first_resumed_step]:.6f}; resumed "
        f"{metrics['resumed_first_step_loss']:.6f} (|delta| {resumed_delta:.2e}); control |delta| "
        f"{control_delta:.2e}; control reference max |delta logp| {metrics['control_reference_max_logp_delta']:.3f}"
    )
    return {"checks": checks, "metrics": metrics}
