#!/usr/bin/env python
"""Teacher distillation of GPT-OSS-20B into itself under every parallel layout of the student, on either loss path
(``--chunked``).

At step 1 teacher and student compute one function, so the KL is zero up to kernel noise, and a mis-combined expert or
mis-sharded projection shows far above it. Both keep pretrained sinks live: neutralized, the model is far off its
trained function, and the same noise reaches half a nat per token. After training, the last batch scores alike on both
loss paths. ``--cached`` trains from a cache of the teacher's sampled targets instead, and pins step 1's loss to the
unsharded checkpoint scoring the same batch against them.
"""

import argparse
import math
import os
import random
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling

import scripts.training.distillation.teacher_distill as teacher_distill
from halo.configs.distillation import TeacherDistillationConfig
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import is_blackwell_gpu
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.attention.gpt_oss_sinks import SinksPolicy, stamped_sinks_policy
from halo.models.attention.selection import effective_attn_implementation
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from tests.common.checkpoint_io import loading_problems
from tests.common.distributed import ensure_model_downloaded, shared_output_dir, world_mean
from tests.common.dp_layout import dp_layout_checks, probe_forward
from tests.common.harness import gpu_test_main
from tests.common.models import GPT_OSS_20B
from tests.common.parallel_shape import parallel_shape_checks
from tests.common.rank_log import log
from tests.common.teacher_target_cache import dense_teacher_targets, sampled_kl_per_token, write_teacher_target_cache
from tests.common.tolerances import TOL
from tests.common.training_checks import step_losses

MODEL_NAME = GPT_OSS_20B
NUM_TRAIN_SAMPLES = 32
MAX_SEQ_LENGTH = 4096
NUM_TRAIN_STEPS = 5
BATCH_SIZE = 1
# Four updates move the student's distribution measurably off the teacher's.
LEARNING_RATE = 1e-4
SEED = 42
# Nats per token. With live sinks the bf16 noise of two layouts is ~0.02 on these rows; the defects guarded (two
# experts' down projections swapped, a rank holding the other's sink slice, a bias summed on both TP ranks) sit at 0.5
# and up.
STEP1_KL_ATOL = 0.1
# Past the live-sink noise, so a student whose updates never landed fails it.
KL_MOVED_MIN = 0.05
# The two paths differ only in the head GEMM's shape and the chunked reduction order: they agree to six digits on
# every mode, so this leaves about two orders of margin.
LOSS_PATHS_REL_TOL = 1e-4
# Draws per supervised position in the cached targets.
NUM_TARGET_SAMPLES = 32
# The parallel student before its first update vs the unsharded checkpoint, each term apart.
CACHED_STEP1_ABS_TOL = TOL.parallel_vs_baseline_loss_abs
# Live and frozen, on both models.
RESET_SINKS = False
# Resolved per GPU at run time (:func:`sink_carrying_attention`).
FLASH = "flash"
MODES = {
    "fsdp": (2, {}, FLASH),
    "fsdp_unsharded": (2, {"fsdp_shard_ep1_experts": False}, FLASH),
    "ep": (2, {"ep_size": 2}, "flex_attention"),
    "tp": (2, {"tp_size": 2, "max_concurrent_loading": 1}, FLASH),
    "ep_tp": (2, {"ep_size": 2, "tp_size": 2}, "flex_attention"),
    "etp": (2, {"expert_tp_size": 2}, "flex_attention"),
    "ep_etp": (4, {"ep_size": 2, "expert_tp_size": 2}, "flex_attention"),
    "ep_dp2": (4, {"ep_size": 2}, "flex_attention"),
    "tp_dp2": (4, {"tp_size": 2, "max_concurrent_loading": 1}, FLASH),
}

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=sorted(MODES), required=True)
parser.add_argument("--gpus-per-node", type=int, default=0, help="simulated NVLink domain width (0: the launch's)")
parser.add_argument("--chunked", action="store_true", help="use_chunked_distillation_loss: no [tokens, vocab] logits")
parser.add_argument("--cached", action="store_true", help="train from cached sampled teacher targets, no teacher")
ARGS = parser.parse_args()
if ARGS.cached and ARGS.chunked:
    parser.error("--cached refuses --chunked: the chunked loss does not carry sparse targets")
WORLD_SIZE, MODE_FIELDS, ATTN_IMPL = MODES[ARGS.mode]
FIELDS = {**MODE_FIELDS, **({"gpus_per_node": ARGS.gpus_per_node} if ARGS.gpus_per_node else {})}


def create_distillation_dataset(num_samples: int, tokenizer, seed: int = SEED) -> Dataset:
    random.seed(seed)

    templates = [
        ("What is {a} + {b}?", lambda a, b: a + b),
        ("Calculate {a} * {b}.", lambda a, b: a * b),
        ("What is {a} - {b}?", lambda a, b: a - b),
    ]
    answers = [
        "The answer is {result}. I calculated this with {a} and {b}.",
        "That equals {result}.",
        "{result} is the answer.",
    ]

    data = []
    for _ in range(num_samples):
        tmpl, op = random.choice(templates)
        a, b = random.randint(1, 100), random.randint(1, 100)
        result = op(a, b)
        messages = [
            {"role": "user", "content": tmpl.format(a=a, b=b)},
            {"role": "assistant", "content": random.choice(answers).format(a=a, b=b, result=result)},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        data.append({"text": text})

    return Dataset.from_list(data)


def sink_carrying_attention(kind: str) -> str:
    """FA4 on Blackwell, eager elsewhere (FA2 and the stock FA3 build drop the sink column)."""
    if kind != FLASH:
        return kind
    return "flash_attention_4" if is_blackwell_gpu() else "eager"


def load_teacher(config: TeacherDistillationConfig, attn_implementation: str, local_rank: int):
    """The script's frozen-teacher load, on the student's request and sinks policy, unsharded."""
    return teacher_distill.load_distill_teacher(
        args=SimpleNamespace(teacher_model=MODEL_NAME, teacher_model_revision=None, reset_sinks=RESET_SINKS),
        model_config=SimpleNamespace(trust_remote_code=True),
        training_config=config,
        requested_attn=attn_implementation,
        is_vlm=False,
        local_rank=local_rank,
    )


def cached_step1_checks(reference, batch: dict, logged: dict, config, device) -> tuple[dict, dict]:
    """COLLECTIVE: ``(checks, metrics)`` of step 1's logged loss and terms against ``reference``, the unsharded
    checkpoint the student starts from, scoring the same batch against the same cached targets; each rank's batch
    weighs one in the world mean the trainer logs."""
    with torch.no_grad():
        logits = (
            reference(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
            .logits[:, :-1]
            .float()
        )
    labels = batch["labels"][:, 1:]
    supervised = labels != LABEL_IGNORE_INDEX
    targets = dense_teacher_targets(
        batch["teacher_target_ids"], batch["teacher_target_counts"], NUM_TARGET_SAMPLES, logits.size(-1)
    )
    temperature, alpha = config.distill_temperature, config.distill_alpha
    sft = float(F.cross_entropy(logits[supervised], labels[supervised]))

    def kl_against(targets) -> float:
        return float(sampled_kl_per_token(logits, targets, temperature)[supervised].mean())

    kl = kl_against(targets)
    expected = {"loss": alpha * kl + (1 - alpha) * sft, "distillation_loss": kl, "sft_loss": sft}
    checks, metrics = {}, {}
    for key, local in expected.items():
        want, got = world_mean(local, device), logged.get(key)
        metrics[f"step1_{key}"], metrics[f"step1_{key}_reference"] = (got if got is not None else math.nan), want
        checks[f"step1_{key}_matches_the_unsharded_checkpoint"] = got is not None and abs(got - want) < (
            CACHED_STEP1_ABS_TOL
        )
    controls = {
        # Each position scored against the targets drawn for the one before it.
        "targets_shifted_one_position": alpha * kl_against(targets.roll(1, dims=1)) + (1 - alpha) * sft,
        # Draw counts taken as probabilities.
        "counts_not_divided_by_n": alpha * kl_against(targets * NUM_TARGET_SAMPLES) + (1 - alpha) * sft,
    }
    for name, value in controls.items():
        gap = abs(logged["loss"] - world_mean(value, device))
        metrics[f"control_{name}_gap"] = gap
        checks[f"control_{name}_breaks_the_pin"] = gap > TOL.control_min_loss_shift(CACHED_STEP1_ABS_TOL)
    return checks, metrics


@gpu_test_main(
    exact_world_size=WORLD_SIZE,
    prefix=f"distill_oss20b_{ARGS.mode}{'_chunked' if ARGS.chunked else ''}{'_cached' if ARGS.cached else ''}",
)
def run(ctx) -> dict:
    pc = ParallelismConfig(**FIELDS)
    attn_implementation = sink_carrying_attention(ATTN_IMPL)
    log(f"Distillation {ARGS.mode}: {FIELDS}, {attn_implementation}, {MODEL_NAME} as teacher and student")
    ensure_model_downloaded(MODEL_NAME, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = create_distillation_dataset(NUM_TRAIN_SAMPLES, tokenizer, seed=SEED).map(
        lambda rows: tokenizer(rows["text"], truncation=True, max_length=MAX_SEQ_LENGTH),
        batched=True,
        remove_columns=["text"],
    )

    student_model, _ = load_distributed_model(
        model_name_or_path=MODEL_NAME,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=attn_implementation,
        use_liger_kernel=True,
        reset_sinks=RESET_SINKS,
    )
    config = TeacherDistillationConfig(
        output_dir=ctx.output_dir,
        max_steps=NUM_TRAIN_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        bf16=True,
        gradient_checkpointing=True,
        use_liger_kernel=False,  # Already applied by load_distributed_model.
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        logging_nan_inf_filter=False,
        max_length=MAX_SEQ_LENGTH,
        dataloader_drop_last=True,
        dataloader_num_workers=0,
        dataset_num_proc=1,
        distill_loss="kl_divergence",
        distill_temperature=1.0,
        distill_alpha=0.5,
        use_chunked_distillation_loss=ARGS.chunked,
    )
    # Under --cached the scorer of the cache, then step 1's unsharded reference.
    teacher_model = load_teacher(config, attn_implementation, ctx.local_rank)
    teacher_function = (stamped_sinks_policy(teacher_model), effective_attn_implementation(teacher_model.config))
    student_function = (stamped_sinks_policy(student_model), effective_attn_implementation(student_model.config))
    log(f"teacher (sinks, attention) {teacher_function}; student {student_function}")
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    cache = None
    if ARGS.cached:
        teacher_model.to(ctx.device).eval().requires_grad_(False)
        cache = write_teacher_target_cache(
            os.path.join(shared_output_dir(ctx), "teacher_targets"),
            teacher_model,
            tokenizer,
            train_dataset,
            collator,
            config,
            teacher_name=MODEL_NAME,
            num_samples=NUM_TARGET_SAMPLES,
            seed=SEED,
        )
    trainer = DistributedTeacherDistillationTrainer(
        student_model=student_model,
        teacher_model=None if ARGS.cached else teacher_model,
        teacher_tokenizer=None if ARGS.cached else tokenizer,
        teacher_targets=cache,
        args=config,
        train_dataset=train_dataset,
        data_collator=TeacherTargetsCollator(collator) if ARGS.cached else collator,
        processing_class=tokenizer,
        parallelism_config=pc,
    )
    ctx.on_teardown(trainer.cleanup_ep)
    checks = parallel_shape_checks(trainer.model, pc)
    if ARGS.cached:
        checks["no_teacher_loaded"] = trainer.teacher_model is None
    else:
        checks["teacher_frozen"] = not any(p.requires_grad for p in trainer.teacher_model.parameters())
    expected_function = (SinksPolicy.LIVE, attn_implementation)
    checks["teacher_runs_the_student_sinks_and_kernel"] = teacher_function == student_function == expected_function

    batches: dict[str, dict] = {}
    real_compute_loss = trainer.compute_loss

    def recording_compute_loss(model, inputs, *args, **kwargs):
        batch = {k: v.detach().clone() for k, v in inputs.items() if torch.is_tensor(v)}
        batches.setdefault("first", batch)
        batches["last"] = batch
        return real_compute_loss(model, inputs, *args, **kwargs)

    trainer.compute_loss = recording_compute_loss
    result = trainer.train()
    trainer.compute_loss = real_compute_loss
    losses = step_losses(trainer)
    kl = [float(e["distillation_loss"]) for e in trainer.state.log_history if "distillation_loss" in e]
    log(f"step losses {losses}; distillation (KL) per step {kl}")
    checks["steps_completed"] = result.global_step == NUM_TRAIN_STEPS and len(losses) == NUM_TRAIN_STEPS
    checks["losses_finite"] = math.isfinite(result.training_loss) and all(map(math.isfinite, losses))
    checks["kl_logged_every_step"] = len(kl) == NUM_TRAIN_STEPS and all(map(math.isfinite, kl))
    metrics = {"step1_kl": kl[0] if kl else math.nan}
    if ARGS.cached:
        step1 = next(e for e in trainer.state.log_history if "loss" in e)
        cached_checks, cached_metrics = cached_step1_checks(teacher_model, batches["first"], step1, config, ctx.device)
        checks |= cached_checks
        metrics |= cached_metrics
        log(f"step 1 against the unsharded checkpoint: {cached_metrics}")
    else:
        checks["step1_kl_is_the_identical_teacher_zero"] = bool(kl) and abs(kl[0]) < STEP1_KL_ATOL
        checks["kl_moved_off_zero_as_the_student_trained"] = len(kl) > 1 and kl[-1] > max(kl[0], 0.0) + KL_MOVED_MIN
        checks["teacher_still_frozen"] = not any(p.requires_grad for p in trainer.teacher_model.parameters())
        path_losses = {}
        with torch.no_grad():
            for chunked in (False, True):
                trainer.args.use_chunked_distillation_loss = chunked
                path_losses[chunked] = float(trainer.compute_loss(trainer.model, dict(batches["last"])))
        trainer.args.use_chunked_distillation_loss = ARGS.chunked
        log(f"last batch: full-logits loss {path_losses[False]:.6f}, chunked loss {path_losses[True]:.6f}")
        checks["chunked_loss_matches_the_full_logits_loss"] = abs(path_losses[True] - path_losses[False]) < (
            LOSS_PATHS_REL_TOL * max(1.0, abs(path_losses[False]))
        )
    checks |= dp_layout_checks(
        trainer.model,
        FIELDS,
        world_size=ctx.world_size,
        ep_config=trainer._ep_config,
        forward=lambda: probe_forward(trainer.model, ctx.device),
    )

    export = os.path.join(shared_output_dir(ctx), "student")
    trainer.save_model(export)
    ctx.barrier()
    if ctx.rank == 0:
        _, info = AutoModelForCausalLM.from_pretrained(
            export, dtype=torch.bfloat16, trust_remote_code=True, output_loading_info=True
        )
        problems = loading_problems(info)
        checks["saved_student_loads_every_weight"] = not problems
        log(f"saved student {export}: {problems or 'complete'}")
    return {"checks": ctx.broadcast_checks(checks), "metrics": metrics}


if __name__ == "__main__":
    run()
