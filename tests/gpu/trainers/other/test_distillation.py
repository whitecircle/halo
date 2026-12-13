#!/usr/bin/env python
"""DistributedTeacherDistillationTrainer end to end, with the logged loss pinned to its exact objective, which the
full logits of both models score on either loss path (``--chunked``).

``alpha * KL(teacher_T || student_T) * T^2 + (1 - alpha) * CE``, each term one mean over the supervised positions. A
dropped ``T^2``, reversed KL, ignored ``alpha``, per-row mean or unused teacher all keep the loss finite. Teacher and
student start from one checkpoint, so step 1's KL is exactly 0 and the pinned step is later. ``--cached`` trains from a
cache of that teacher's sampled targets (Random Sampling KD) with no teacher loaded, the KL taken against ``count / N``.
"""

import argparse
import os
import random

import torch
import torch.nn.functional as F
from datasets import Dataset
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.configs.distillation import TeacherDistillationConfig
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding
from halo.data.collators.teacher_targets import TeacherTargetsCollator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from halo.trainers.distillation.teacher_targets import TeacherTargets
from tests.common.distributed import (
    ensure_model_downloaded,
    shared_output_dir,
    snapshot_full_weights,
    world_all,
    world_mean,
)
from tests.common.dp_layout import dp_layout_checks, hsdp_layout, probe_forward
from tests.common.harness import gpu_test_main
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.teacher_target_cache import dense_teacher_targets, sampled_kl_per_token, write_teacher_target_cache
from tests.common.tolerances import TOL
from tests.common.training_checks import step_losses

MODEL_NAME = QWEN3_0_6B
NUM_TRAIN_SAMPLES = 64
MAX_SEQ_LENGTH = 512
NUM_TRAIN_STEPS = 8
BATCH_SIZE = 2
LEARNING_RATE = 5e-5
# T != 1 so a dropped T^2 shows, and alpha strictly between 0 and 1 so both terms are live.
TEMPERATURE = 2.0
ALPHA = 0.5
SEED = 42
# At step 1 the KL is exactly 0 and every control coincides. One update leaves forward and reverse KL nearly equal, and
# later steps pull the student back toward the teacher, narrowing every control's gap.
PINNED_STEP = 3
# Copy rows: a sentence of COPY_WORDS random words, repeated COPY_REPEATS times, with the last copy supervised.
COPY_WORDS = 6
COPY_REPEATS = 4
DIALOGUE_EXCHANGES = 6
# Rows with token KL means k_a, k_b and supervised counts in ratio r separate the per-row mean from the token mean by
# |k_a - k_b| / 2 * (r - 1) / (r + 1); this floor on r keeps most of it.
MIN_COUNT_RATIO = 10
# Draws per supervised position in the cached targets. A power of two, so ``count / N`` and its sums are exact in fp32.
NUM_TARGET_SAMPLES = 32

LOSS_REL_TOL = TOL.exact_objective_rel
# A control shows the pin would fail, so its threshold is the pin's tolerance.
CONTROL_MIN_GAP = LOSS_REL_TOL
# A zero KL is symmetric and alpha-invariant, which makes the alpha weighting and direction control vacuous.
MIN_KL = 1e-3


def create_distillation_dataset(num_samples: int, tokenizer, seed: int = SEED) -> Dataset:
    """Alternates copy rows (a handful of supervised tokens the context dictates) and math dialogues (every token
    supervised), so a per-row mean weighs the copy's few tokens as much as the whole dialogue. Sampled sequentially,
    each batch holds one."""
    random.seed(seed)
    words = (
        "amber basket candle desert engine forest garden harbor island jacket kettle ladder marble needle "
        "orchid pepper quartz ribbon saddle tunnel velvet walnut yellow zipper"
    ).split()
    question_templates = [
        ("What is {a} + {b}?", lambda a, b: a + b),
        ("Calculate {a} * {b}.", lambda a, b: a * b),
        ("What is {a} - {b}?", lambda a, b: a - b),
        ("How much is {a} plus {b}?", lambda a, b: a + b),
        ("Compute the product of {a} and {b}.", lambda a, b: a * b),
    ]
    answer_templates = [
        "The answer is {result}. I calculated this by performing the operation on {a} and {b}.",
        "That equals {result}. Here is how: {a} combined with {b} gives {result}.",
        "The result is {result}. This is a straightforward arithmetic computation.",
        "{result} is the answer. Working through the math: {a} and {b} yield {result}.",
    ]

    rows = []
    for index in range(num_samples):
        if index % 2 == 0:
            sentence = " " + " ".join(random.sample(words, COPY_WORDS)) + "."
            copy = tokenizer(sentence, add_special_tokens=False)["input_ids"]
            input_ids = copy * COPY_REPEATS
            labels = [LABEL_IGNORE_INDEX] * (len(input_ids) - len(copy)) + copy
        else:
            messages = []
            for _ in range(DIALOGUE_EXCHANGES):
                template_q, op_fn = random.choice(question_templates)
                a, b = random.randint(1, 100), random.randint(1, 100)
                answer = random.choice(answer_templates).format(a=a, b=b, result=op_fn(a, b))
                messages += [
                    {"role": "user", "content": template_q.format(a=a, b=b)},
                    {"role": "assistant", "content": answer},
                ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            input_ids = tokenizer(text, truncation=True, max_length=MAX_SEQ_LENGTH)["input_ids"]
            labels = list(input_ids)
        rows.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels})
    return Dataset.from_list(rows)


def build_model():
    return AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="flash_attention_2"
    )


def build_student(parallelism_config: ParallelismConfig):
    """Under TP the student loads sharded, its tied head one vocab-parallel weight."""
    if not parallelism_config.is_tp_mode:
        return build_model()
    model, _ = load_distributed_model(
        model_name_or_path=MODEL_NAME,
        parallelism_config=parallelism_config,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
        use_liger_kernel=True,
    )
    return model


def shifted_logits(model, input_ids, attention_mask) -> torch.Tensor:
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    return logits[..., :-1, :].float()


def global_token_mean(per_token: torch.Tensor, mask: torch.Tensor, *, per_row: bool = False) -> torch.Tensor:
    """The trainer's reduction for both terms. ``per_row=True`` is a control: it weighs a short row's tokens more."""
    if per_row:
        counts = mask.sum(-1, dtype=torch.float32).clamp(min=1e-9)
        return ((per_token * mask.float()).sum(-1) / counts).mean()
    return (per_token * mask.float()).sum() / mask.sum().clamp(min=1)


def kl_term(
    student_logits,
    teacher_logits,
    mask,
    *,
    temperature: float,
    scale_by_t2: bool = True,
    reverse: bool = False,
    per_row: bool = False,
) -> float:
    """``KL(teacher_T || student_T) * T^2``, token-mean reduced. ``scale_by_t2``, ``reverse`` and ``per_row`` are
    controls."""
    student_logprobs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_logprobs = F.log_softmax(teacher_logits / temperature, dim=-1)
    if reverse:
        student_logprobs, teacher_logprobs = teacher_logprobs, student_logprobs
    per_token = F.kl_div(student_logprobs, teacher_logprobs.exp(), reduction="none").sum(-1)
    if scale_by_t2:
        per_token = per_token * temperature**2
    return float(global_token_mean(per_token, mask, per_row=per_row))


def clm_term(student_logits, hard_labels) -> float:
    valid = (hard_labels != LABEL_IGNORE_INDEX).sum().clamp(min=1)
    total = F.cross_entropy(
        student_logits.reshape(-1, student_logits.size(-1)),
        hard_labels.reshape(-1),
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
    )
    return float(total / valid)


def live_kl_and_controls(student_logits, teacher_logits, supervised, clm) -> tuple[float, dict[str, float]]:
    """The KL term against the live teacher's logits, and the loss each defect would log instead."""
    kl = kl_term(student_logits, teacher_logits, supervised, temperature=TEMPERATURE)
    controls = {
        # Silently rescales the distillation gradient by 1/T^2.
        "temperature_squared_dropped": ALPHA
        * kl_term(student_logits, teacher_logits, supervised, temperature=TEMPERATURE, scale_by_t2=False)
        + (1 - ALPHA) * clm,
        # KL is asymmetric, so this optimizes the wrong direction.
        "kl_direction_reversed": ALPHA
        * kl_term(student_logits, teacher_logits, supervised, temperature=TEMPERATURE, reverse=True)
        + (1 - ALPHA) * clm,
        # The CLM term silently disappears.
        "alpha_ignored": kl,
        # Short rows' tokens outweigh long rows'.
        "kl_reduced_per_row": ALPHA
        * kl_term(student_logits, teacher_logits, supervised, temperature=TEMPERATURE, per_row=True)
        + (1 - ALPHA) * clm,
        # A dropped wiring degrades the term to self-distillation: KL(student || student) == 0.
        "teacher_logits_unused": ALPHA * kl_term(student_logits, student_logits, supervised, temperature=TEMPERATURE)
        + (1 - ALPHA) * clm,
    }
    return kl, controls


def cached_kl_and_controls(student_logits, targets, supervised, clm) -> tuple[float, dict[str, float]]:
    """The KL term against the batch's cached ``count / N`` targets, and the loss each defect would log instead."""
    per_token = sampled_kl_per_token(student_logits, targets, TEMPERATURE)
    kl = float(global_token_mean(per_token, supervised))

    def mixed(distillation) -> float:
        return ALPHA * float(distillation) + (1 - ALPHA) * clm

    entropy = -torch.xlogy(targets, targets).sum(-1) * TEMPERATURE**2
    shifted = sampled_kl_per_token(student_logits, targets.roll(1, dims=1), TEMPERATURE)
    controls = {
        "temperature_squared_dropped": mixed(kl / TEMPERATURE**2),
        "alpha_ignored": kl,
        "kl_reduced_per_row": mixed(global_token_mean(per_token, supervised, per_row=True)),
        # The same gradient, but the logged term carries the targets' entropy.
        "soft_cross_entropy_in_place_of_kl": mixed(global_token_mean(per_token + entropy, supervised)),
        # Each position scored against the targets drawn for the one before it.
        "targets_shifted_one_position": mixed(global_token_mean(shifted, supervised)),
    }
    return kl, controls


def score_cached_targets(ctx, tokenizer, dataset, collator, config) -> TeacherTargets:
    """COLLECTIVE: the cache the producer writes for ``dataset`` under ``config``, scored by the student's checkpoint."""
    teacher = build_model().to(ctx.device).eval().requires_grad_(False)
    return write_teacher_target_cache(
        os.path.join(shared_output_dir(ctx), "teacher_targets"),
        teacher,
        tokenizer,
        dataset,
        collator,
        config,
        teacher_name=MODEL_NAME,
        num_samples=NUM_TARGET_SAMPLES,
        seed=SEED,
    )


parser = argparse.ArgumentParser()
parser.add_argument("--zero3", action="store_true", help="fsdp_reshard_after_forward=True (FULL_SHARD)")
parser.add_argument("--hsdp", action="store_true", help="HSDP over two simulated NVLink domains (4+ ranks)")
parser.add_argument("--world", type=int, default=None, help="the exact rank count (1: one process, no FSDP wrap)")
parser.add_argument("--chunked", action="store_true", help="use_chunked_distillation_loss: no [tokens, vocab] logits")
parser.add_argument("--tp-size", type=int, default=1, help="tensor parallelism of the student")
parser.add_argument("--cached", action="store_true", help="train from cached sampled teacher targets, no teacher")
ARGS = parser.parse_args()
if ARGS.cached and ARGS.chunked:
    parser.error("--cached refuses --chunked: the chunked loss does not carry sparse targets")


@gpu_test_main(min_world_size=4 if ARGS.hsdp else ARGS.tp_size, exact_world_size=ARGS.world, prefix="test_distill")
def run(ctx):
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    layout = {
        **(hsdp_layout(ctx.world_size) if ARGS.hsdp else {}),
        **({"tp_size": ARGS.tp_size} if ARGS.tp_size > 1 else {}),
        "fsdp_reshard_after_forward": ARGS.zero3,
    }
    parallelism_config = ParallelismConfig(**layout)

    ensure_model_downloaded(MODEL_NAME, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = create_distillation_dataset(NUM_TRAIN_SAMPLES, tokenizer)

    config = TeacherDistillationConfig(
        output_dir=ctx.output_dir,
        max_steps=NUM_TRAIN_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=1,
        learning_rate=LEARNING_RATE,
        bf16=True,
        gradient_checkpointing=True,
        # load_distributed_model applies it to a TP student.
        use_liger_kernel=not parallelism_config.is_tp_mode,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        logging_nan_inf_filter=False,
        max_length=MAX_SEQ_LENGTH,
        dataloader_drop_last=True,
        train_sampling_strategy="sequential",
        dataset_num_proc=1,
        dataloader_num_workers=0,
        distill_loss="kl_divergence",
        distill_temperature=TEMPERATURE,
        distill_alpha=ALPHA,
        use_chunked_distillation_loss=ARGS.chunked,
    )

    collator = DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)
    cache = score_cached_targets(ctx, tokenizer, dataset, collator, config) if ARGS.cached else None
    trainer = DistributedTeacherDistillationTrainer(
        student_model=build_student(parallelism_config),
        teacher_model=None if ARGS.cached else build_model(),
        teacher_tokenizer=None if ARGS.cached else tokenizer,
        teacher_targets=cache,
        args=config,
        train_dataset=dataset,
        data_collator=TeacherTargetsCollator(collator) if ARGS.cached else collator,
        processing_class=tokenizer,
        parallelism_config=parallelism_config,
    )
    ctx.on_teardown(trainer.cleanup_ep)

    if ARGS.cached:
        checks["no_teacher_loaded"] = trainer.teacher_model is None
    else:
        checks["teacher_frozen"] = not any(p.requires_grad for p in trainer.teacher_model.parameters())
    if parallelism_config.is_tp_mode:
        head = trainer.model.get_output_embeddings().weight
        checks["tp_head_is_one_vocab_parallel_tied_weight"] = (
            isinstance(head, DTensor)
            and head is trainer.model.get_input_embeddings().weight
            and head.to_local().size(0) < head.size(0)
        )

    captured: dict = {}
    weights: dict = {}
    real_compute_loss = trainer.compute_loss

    def spying_compute_loss(model, inputs, *args, **kwargs):
        # global_step is still N-1 while step N's loss is being computed.
        if trainer.state.global_step == PINNED_STEP - 1 and not captured:
            captured.update({k: v.clone() for k, v in inputs.items() if torch.is_tensor(v)})
            weights.update(snapshot_full_weights(model))
        return real_compute_loss(model, inputs, *args, **kwargs)

    trainer.compute_loss = spying_compute_loss
    trainer.train()

    losses = step_losses(trainer)
    checks["ran_all_steps"] = trainer.state.global_step == NUM_TRAIN_STEPS and len(losses) == NUM_TRAIN_STEPS
    checks["losses_finite"] = bool(torch.isfinite(torch.tensor(losses)).all())
    checks |= dp_layout_checks(
        trainer.model,
        layout,
        world_size=ctx.world_size,
        ep_config=None,
        forward=lambda: probe_forward(trainer.model, ctx.device),
    )
    # Early return: without the capture every line below raises KeyError, and the harness reports `error` over FAIL.
    checks["pinned_step_captured"] = bool(captured) and bool(weights)
    if not checks["pinned_step_captured"]:
        return {"checks": checks, "metrics": metrics}
    if not ARGS.cached:
        checks["teacher_still_frozen_after_training"] = not any(
            p.requires_grad for p in trainer.teacher_model.parameters()
        )

    student = build_model()
    student.load_state_dict(weights)
    student = student.to(ctx.device).eval()

    input_ids, attention_mask = captured["input_ids"], captured["attention_mask"]
    hard_labels = captured["labels"][..., 1:].contiguous()
    supervised = hard_labels != LABEL_IGNORE_INDEX
    student_logits = shifted_logits(student, input_ids, attention_mask)
    clm = clm_term(student_logits, hard_labels)
    if ARGS.cached:
        targets = dense_teacher_targets(
            captured["teacher_target_ids"],
            captured["teacher_target_counts"],
            NUM_TARGET_SAMPLES,
            student_logits.size(-1),
        )
        checks["targets_sum_to_one_on_supervised_positions_only"] = torch.equal(targets.sum(-1), supervised.float())
        kl, controls = cached_kl_and_controls(student_logits, targets, supervised, clm)
    else:
        # Frozen throughout: an input to the objective, outside the math under test.
        teacher_logits = shifted_logits(trainer.teacher_model, input_ids, attention_mask)
        kl, controls = live_kl_and_controls(student_logits, teacher_logits, supervised, clm)

    # Required on every rank: the compared loss is a DP mean, so a rank whose rows are alike dilutes the per-row
    # control.
    counts = supervised.sum(-1)
    checks["every_rank_pairs_a_copy_row_with_a_dialogue"] = world_all(
        int(counts.max()) >= MIN_COUNT_RATIO * int(counts.min()), ctx.device
    )

    expected = world_mean(ALPHA * kl + (1 - ALPHA) * clm, ctx.device)
    logged = losses[PINNED_STEP - 1]
    metrics["pinned_loss"], metrics["pinned_reference"] = logged, expected
    metrics["kl_reference"], metrics["clm_reference"] = kl, clm
    checks["loss_matches_reference"] = abs(logged - expected) < LOSS_REL_TOL * max(1.0, abs(expected))
    # Anti-vacuity: a zero KL term makes the direction and alpha controls meaningless.
    checks["kl_term_nontrivial"] = kl > MIN_KL

    # Pin each component, so a compensating error in one shows. A stored metric logs as its world mean, every rank
    # weighing one.
    entry = [e for e in trainer.state.log_history if "loss" in e][PINNED_STEP - 1]
    for key, local in (("distillation_loss", kl), ("sft_loss", clm)):
        want = world_mean(local, ctx.device)
        got = entry.get(key)
        metrics[f"logged_{key}"], metrics[f"expected_{key}"] = (got if got is not None else float("nan")), want
        checks[f"metric_matches_reference[{key}]"] = got is not None and abs(got - want) < LOSS_REL_TOL * max(
            1.0, abs(want)
        )

    for name, value in controls.items():
        gap = abs(logged - world_mean(value, ctx.device))
        metrics[f"control_{name}_gap"] = gap
        log(f"  control {name}: gap-from-logged={gap:.3e}")
        checks[f"control_{name}_breaks_the_pin"] = gap > CONTROL_MIN_GAP

    log(
        f"  pinned step {PINNED_STEP}: loss={logged:.6f} reference={expected:.6f} kl={kl:.6f} clm={clm:.6f} "
        f"supervised counts={counts.tolist()}"
    )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
