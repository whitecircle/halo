"""Distillation arguments: the SDPG term, the self- and teacher-distillation script arguments and config, and the
teacher-target producer's settings."""

from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Literal, get_args

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, present, reject_non_default_args, require_finite, require_int
from halo.configs.script_arguments import (
    DEFAULT_ANSWER_FIELD,
    CommonScriptArguments,
    DatasetNumProcArguments,
    VisionTrainingArguments,
)
from halo.configs.sft import ConversationRenderArguments
from halo.data.collators.self_distill import format_field_names

PRIVILEGED_HINT_TEMPLATE = "\n[Hint] The correct answer is: {answer}. Do NOT state that you were given the answer.\n"

# Keys of the trainer-side divergence registry (``divergences.DIVERGENCES``), which a test pins these to. The reference
# term takes no jensen_shannon: that loss needs a β, and only the OPD term has one (sdpg_jsd_beta).
ReferenceKLLoss = Literal["reverse_kl", "forward_kl", "unnormalized_kl"]
SelfDistillationLoss = Literal[ReferenceKLLoss, "jensen_shannon"]
# The teacher-distillation divergences whose definition takes no temperature, pinned the same way.
TEMPERATURE_FREE_DISTILL_LOSSES = frozenset({"mse", "cosine_similarity"})
# Top-k keeps the teacher's most likely tokens, so it only fits losses weighted by the teacher's probabilities.
# Reverse KL and JSD also weight by the student's, whose likely tokens may fall into the tail bin; slim weighs each
# token by its gold label, which a bin no longer indexes; MSE and cosine compare raw logits, which can't be binned.
TOPK_DISTILL_LOSSES = frozenset({"kl_divergence", "soft_cross_entropy"})
# The losses a cached teacher target serves (teacher_targets): linear in the teacher's probabilities, so a target of
# sampled draws gives full KD's expected gradient. Pinned to the trainer's SAMPLED_TARGET_DIVERGENCES by a test.
TEACHER_TARGET_DISTILL_LOSSES = frozenset({"kl_divergence", "soft_cross_entropy"})
# Draw counts are stored as uint8, exact up to this many draws per position.
MAX_TEACHER_TARGET_SAMPLES = 255
# The teacher-distillation losses that read distill_jsd_beta.
JSD_BETA_DISTILL_LOSSES = frozenset({"jensen_shannon", "uld_hybrid"})
# The teacher-distillation losses that compare a teacher of another tokenizer on byte-aligned token groups, the keys
# of the trainer-side table (``uld.GROUP_COMPARISONS``) a test pins them to.
AlignedGroupDistillLoss = Literal["uld", "uld_hybrid"]


def is_aligned_group_loss(distill_loss: str) -> bool:
    return distill_loss in get_args(AlignedGroupDistillLoss)


@dataclass
class ChunkedDistillationArguments:
    """The chunked-loss switch shared by the teacher- and self-distillation trainers."""

    use_chunked_distillation_loss: bool = field(
        default=False,
        metadata={
            "help": "Project every compared model's output embedding from its last hidden state a chunk of "
            "supervised positions at a time, so no model's full [tokens, vocab] logits are built. Saves the logits "
            "planes of memory for a few percent of speed; a plain LoRA on lm_head trains through it."
        },
    )


@dataclass
class SDPGArguments(ValidatedConfig):
    """Privileged-teacher OPD term (SDPG, arXiv:2606.04036), shared by offline self-distillation SFT and online RLVR
    GRPO. The hint field is not declared here: self-distillation reads a configurable column, RLVR's
    ``process_for_rlvr`` normalizes it to ``answer``. Validated on construction, as direct builds skip the YAML."""

    # Placeholders the arm's hint formatter fills; SelfDistillScriptArguments adds its reference-solution column.
    HINT_PLACEHOLDERS: ClassVar[frozenset[str]] = frozenset({"answer"})

    sdpg_hint_template: str = field(
        default=PRIVILEGED_HINT_TEMPLATE,
        metadata={
            "help": "Hint the teacher forward sees after its prompt (the last user turn on self-distillation, the "
            "rendered generation prompt online), a str.format template. {answer} fills on both arms, {solution} on "
            "self-distillation only, and any other placeholder is refused at parse time."
        },
    )
    sdpg_loss: SelfDistillationLoss = field(
        default="reverse_kl",
        metadata={
            "help": "OPD loss: 'reverse_kl' (SDPG), 'forward_kl', 'unnormalized_kl' (k3/UKL), or 'jensen_shannon' "
            "(generalized JSD at sdpg_jsd_beta)."
        },
    )
    sdpg_jsd_beta: float = field(
        default=0.5,
        metadata={
            "help": "Generalized-JSD β in [0, 1] for sdpg_loss: jensen_shannon. 0 = forward KL, 1 = reverse KL, "
            "0.5 = symmetric JSD. Refused off its default under any other sdpg_loss."
        },
    )
    sdpg_temperature: float = field(
        default=1.0, metadata={"help": "Softmax temperature for the OPD loss (finite, > 0)."}
    )
    sdpg_beta_base: float = field(
        default=1.0, metadata={"help": "Base distillation coefficient beta_base (finite, >= 0; 0 drops the OPD term)."}
    )
    sdpg_beta_warmup_steps: int = field(
        default=0, metadata={"help": "Steps to ramp beta from 0 to sdpg_beta_base (SDPG warmup; 0 = off)."}
    )
    sdpg_beta_decay_steps: int = field(
        default=0, metadata={"help": "Final steps over which beta decays back to 0 (SDPG decay; 0 = off)."}
    )

    @staticmethod
    def sdpg_field_names(exclude: frozenset[str] = frozenset()) -> tuple[str, ...]:
        """``SDPGArguments``' own fields but ``exclude``, never a subclass's."""
        return tuple(f.name for f in fields(SDPGArguments) if f.name not in exclude)

    @classmethod
    def pop_from(cls, kwargs: dict, *, exclude: frozenset[str] = frozenset()) -> "SDPGArguments":
        """Pop this block's fields but ``exclude`` from trainer ``kwargs``, validated, so a directly built trainer runs
        the YAML run's OPD schedule. A misspelt field stays in ``kwargs``, where the parent's signature rejects it."""
        return cls(**{name: kwargs.pop(name) for name in cls.sdpg_field_names(exclude) if name in kwargs})

    def sdpg_kwargs(self, *, exclude: frozenset[str] = frozenset()) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.sdpg_field_names(exclude)}

    def _validate_fields(self) -> None:
        super()._validate_fields()
        if self.sdpg_loss not in get_args(SelfDistillationLoss):
            raise ValueError(f"sdpg_loss must be one of {get_args(SelfDistillationLoss)}, got {self.sdpg_loss!r}")
        # Divides both distributions' logits: zero NaNs the OPD loss without a raise, a negative one inverts them.
        require_finite(type(self).__name__, gt=0, sdpg_temperature=self.sdpg_temperature)
        require_finite(type(self).__name__, ge=0, le=1, sdpg_jsd_beta=self.sdpg_jsd_beta)
        if self.sdpg_loss != "jensen_shannon":
            reject_non_default_args(f"The OPD term under sdpg_loss={self.sdpg_loss}", self, "sdpg_jsd_beta")
        # A NaN coefficient NaNs every loss; a negative one trains the student away from the teacher.
        require_finite(type(self).__name__, ge=0, sdpg_beta_base=self.sdpg_beta_base)
        # The schedule reads a negative length as off, so one is a typo the run would not report.
        require_int(
            type(self).__name__,
            ge=0,
            why=" (0 = off)",
            sdpg_beta_warmup_steps=self.sdpg_beta_warmup_steps,
            sdpg_beta_decay_steps=self.sdpg_beta_decay_steps,
        )
        self._validate_hint_template()

    def _validate_hint_template(self) -> None:
        """Refuse a placeholder the arm's formatter does not fill: ``str.format`` would raise at the first teacher
        prompt, after the model load (and on the online arm, the rollout server)."""
        if not isinstance(self.sdpg_hint_template, str):
            raise ValueError(
                f"sdpg_hint_template must be a str.format template string, got {self.sdpg_hint_template!r}"
            )
        try:
            names = format_field_names(self.sdpg_hint_template)
        except ValueError as e:
            raise ValueError(f"sdpg_hint_template is not a valid str.format template: {e}") from e
        unknown = sorted(names - self.HINT_PLACEHOLDERS)
        if unknown:
            raise ValueError(
                f"sdpg_hint_template names {[f'{{{name}}}' for name in unknown]}, which "
                f"{type(self).__name__}'s hint does not fill; it fills "
                f"{[f'{{{name}}}' for name in sorted(self.HINT_PLACEHOLDERS)]}."
            )


@dataclass
class SelfDistillScriptArguments(
    VisionTrainingArguments,
    ConversationRenderArguments,
    CommonScriptArguments,
    ChunkedDistillationArguments,
    SDPGArguments,
):
    """Offline privileged-context self-distillation SFT (SDPG-style, text or VLM): one model is student (prompt only)
    and teacher (plus a gold-answer hint), whose full-vocab distribution supervises shared response tokens."""

    PROJECT_NAME: ClassVar[str] = "self-distillation"

    # Applied by the script while building teacher prompts; the rest go to the trainer, which takes the complement.
    DATASET_SIDE_SDPG_FIELDS: ClassVar[frozenset[str]] = frozenset({"sdpg_hint_template"})
    # The field naming the column for each slot privileged_hint renders; this arm fills the reference solution too.
    HINT_SLOT_FIELDS: ClassVar[dict[str, str]] = {
        "answer": "sdpg_answer_field",
        "solution": "privileged_solution_field",
    }
    HINT_PLACEHOLDERS: ClassVar[frozenset[str]] = frozenset(HINT_SLOT_FIELDS)

    sdpg_answer_field: str | None = field(
        default=DEFAULT_ANSWER_FIELD,
        metadata={
            "help": "Dataset column holding the ground-truth answer for the hint, required while sdpg_beta_base > 0."
        },
    )
    privileged_solution_field: str | None = field(
        default="solution",
        metadata={"help": "Optional dataset column holding a reference solution, which fills {solution}."},
    )
    reference_kl_coef: float = field(
        default=0.0,
        metadata={
            "help": "Alpha for KL regularization to a frozen reference model (finite, >= 0). 0 disables "
            "(no reference model is loaded)."
        },
    )
    reference_kl_loss: ReferenceKLLoss = field(
        default="unnormalized_kl",
        metadata={"help": "Reference-policy regularizer: 'unnormalized_kl' (k3/UKL), 'reverse_kl', or 'forward_kl'."},
    )
    reference_model_name_or_path: str | None = field(
        default=None,
        metadata={
            "help": "Frozen reference model. Defaults to the student's init weights "
            "when reference_kl_coef > 0 and this is unset."
        },
    )
    reference_tokenizer_subfolder: str | None = field(
        default=None,
        metadata={
            "help": "Read reference_model_name_or_path's tokenizer, which the token-id check compares with the "
            "student's, from this subfolder (Qwen4: tokenizer-compat). Unset reads its root; the student's "
            "tokenizer_subfolder does not carry over."
        },
    )
    confidence_field: str | None = field(
        default=None,
        metadata={
            "help": "Dataset column holding a per-sample confidence in [0, 1]. When set, the "
            "SFT and OPD losses are weighted by confidence**confidence_power, divided by its mean over "
            "the train split, mirroring the soft-weighted (w_conf) SFT arm."
        },
    )
    confidence_power: float = field(
        default=4.0, metadata={"help": "Exponent p in the per-sample weight conf**p (finite, > 0)."}
    )
    confidence_weight_opd: bool = field(
        default=True,
        metadata={
            "help": "Apply the confidence weight to the OPD loss too (SFT analog of "
            "SDPG positive-advantage gating). If False, only the SFT loss is weighted."
        },
    )
    opd_exclude_eos: bool = field(
        default=True,
        metadata={
            "help": "Exclude the EOS/stop token from the OPD term so SFT's hard P(EOS)->1 is "
            "not diluted by the softer teacher (prevents the no-stop / repeat failure mode)."
        },
    )

    def build_sdpg_kwargs(self) -> dict:
        """Every SDPG field but the dataset-side ones, the complement the trainer pops."""
        return self.sdpg_kwargs(exclude=self.DATASET_SIDE_SDPG_FIELDS)

    def _validate_fields(self) -> None:
        super()._validate_fields()
        # A NaN coefficient NaNs every loss; a negative one pushes the student away from the anchor.
        require_finite(type(self).__name__, ge=0, reference_kl_coef=self.reference_kl_coef)
        # p <= 0 inverts or flattens the weighting, and a zero confidence then divides by zero.
        require_finite(type(self).__name__, gt=0, confidence_power=self.confidence_power)
        if self.reference_tokenizer_subfolder and not self.reference_model_name_or_path:
            raise ValueError(
                "reference_tokenizer_subfolder is set without reference_model_name_or_path: the reference is then the "
                "student's own checkpoint and takes the student's tokenizer (tokenizer_subfolder). Set "
                "reference_model_name_or_path, or drop reference_tokenizer_subfolder."
            )
        unfilled = sorted(
            self.HINT_SLOT_FIELDS[slot]
            for slot in format_field_names(self.sdpg_hint_template)
            if not getattr(self, self.HINT_SLOT_FIELDS[slot])
        )
        if self.sdpg_beta_base > 0 and unfilled:
            raise ValueError(
                f"sdpg_hint_template names a slot whose column is unset ({unfilled}) while sdpg_beta_base > 0: "
                f"no row could render the hint, so every teacher would run on the plain prompt. Set the "
                f"column, or set sdpg_beta_base: 0."
            )
        if self.sdpg_beta_base > 0 and not self.train_on_completions_only:
            raise ValueError(
                "train_on_completions_only: false while sdpg_beta_base > 0: OPD pairs the student's and the "
                "hinted teacher's supervised tokens in order, and with the prompt supervised the hint "
                "shifts every pair after it onto a different token. Supervise the completions only "
                "(train_on_completions_only: true with assistant_message_template), or set sdpg_beta_base: 0."
            )


@dataclass
class TeacherDistillScriptArguments(VisionTrainingArguments, ConversationRenderArguments, CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "llm_distillation"

    teacher_model: str | None = field(
        default=None,
        metadata={"help": "Name or path of the teacher model. Leave unset when training from teacher_targets."},
    )
    teacher_targets: str | None = field(
        default=None,
        metadata={
            "help": "Directory of cached teacher targets written by scripts/before_training/score_teacher_targets.py, "
            "in place of teacher_model: the run loads no teacher and trains on N sampled tokens per supervised "
            "position (Random Sampling KD, arXiv:2503.16870). kl_divergence and soft_cross_entropy only, text "
            "and image rows. See agent-docs/training-methods/distillation/teacher-distillation.md#cached-teacher-targets."
        },
    )
    teacher_model_revision: str | None = field(
        default=None,
        metadata={
            "help": "Hub revision of the teacher; unset = the teacher repo's main. The student's model_revision "
            "does not carry over, since the teacher is usually another repo."
        },
    )
    teacher_tokenizer_subfolder: str | None = field(
        default=None,
        metadata={
            "help": "Load the teacher's tokenizer from this subfolder of teacher_model, at teacher_model_revision "
            "(Qwen4: tokenizer-compat). Unset reads the teacher's root; the student's tokenizer_subfolder does not "
            "carry over. See agent-docs/reference/configuration-reference.md#teacherdistillscriptarguments."
        },
    )
    # Distillation datasets conventionally ship a "messages" column (SFT's default is "prompt").
    conversation_field: str = field(
        default="messages", metadata={"help": "Dataset column holding the conversation, a list of role/content dicts."}
    )

    def _validate_fields(self) -> None:
        """An empty teacher source would reach the loader as a blank id and only fail there."""
        super()._validate_fields()
        if bool(self.teacher_model) == bool(self.teacher_targets):
            raise ValueError(
                "Set exactly one of teacher_model (a live teacher scores every batch) and teacher_targets (a cache "
                f"scripts/before_training/score_teacher_targets.py wrote); got teacher_model={self.teacher_model!r} "
                f"and teacher_targets={self.teacher_targets!r}."
            )
        if self.teacher_targets:
            reject_non_default_args(
                "Distillation from teacher_targets, which loads no teacher,",
                self,
                "teacher_model_revision",
                "teacher_tokenizer_subfolder",
            )


@dataclass
class TeacherTargetScoringArguments(ValidatedConfig):
    """The producer settings of ``scripts/before_training/score_teacher_targets.py``, beside the training YAML it
    reads. Random Sampling KD (Anshumann et al., *Sparse Logit Sampling*, arXiv:2503.16870): N draws with replacement from
    the teacher's softened distribution at each supervised position, stored as unique ids and their counts."""

    teacher_target_samples: int = field(
        default=50,
        metadata={
            "help": f"Draws N per supervised position, 1 to {MAX_TEACHER_TARGET_SAMPLES} (counts are stored as "
            f"uint8). The target t = count / N is unbiased for the teacher's distribution; its noise falls as 1/N "
            f"and grows with the teacher's entropy, which the producer logs with the unique tokens per position."
        },
    )
    teacher_target_seed: int = field(
        default=0,
        metadata={
            "help": "Seed of the draws. Each row's generator is seeded from this and the SHA-256 of the row's token "
            "ids and, on an image run, its images, so a row's draws do not depend on rank count or row order."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, ge=1, le=MAX_TEACHER_TARGET_SAMPLES, teacher_target_samples=self.teacher_target_samples)
        require_int(owner, ge=0, le=2**63 - 1, teacher_target_seed=self.teacher_target_seed)


@dataclass
class TeacherDistillationConfig(
    DatasetNumProcArguments, ChunkedDistillationArguments, ValidatedConfig, TrainingArguments
):
    distill_loss: Literal[
        "kl_divergence",
        "reverse_kl",
        "mse",
        "soft_cross_entropy",
        "cosine_similarity",
        "jensen_shannon",
        "slim",
        AlignedGroupDistillLoss,
    ] = field(
        default="kl_divergence",
        metadata={
            "help": "Distillation loss: kl_divergence (forward KL), reverse_kl, mse, soft_cross_entropy, "
            "cosine_similarity, jensen_shannon (generalized JSD at distill_jsd_beta) or slim, against a teacher of "
            "the student's tokenizer; uld (sorted-probability L1) or uld_hybrid (generalized JSD on the vocabulary "
            "entries both tokenizers spell alike, sorted L1 on the rest), against a teacher of another tokenizer."
        },
    )
    distill_temperature: float = field(
        default=1.0,
        metadata={
            "help": "Softmax temperature for the temperature-based distillation losses "
            "(kl_divergence, reverse_kl, soft_cross_entropy, jensen_shannon, slim, uld, uld_hybrid). Refused off its "
            "default under mse and cosine_similarity, whose definitions take no temperature."
        },
    )
    distill_jsd_beta: float = field(
        default=0.5,
        metadata={
            "help": "Generalized-JSD β in [0, 1] for distill_loss: jensen_shannon, strictly between 0 and 1 for "
            "uld_hybrid. 0 = forward KL, 1 = reverse KL, 0.5 = symmetric JSD. Refused off its default under any other "
            "distill_loss."
        },
    )
    distill_uld_matched_weight: float | None = field(
        default=None,
        metadata={
            "help": "uld_hybrid only: weight in [0, 1] of the matched-entry JSD term, the sorted L1 term taking the "
            "rest. null = adaptive, the matched entries' share of the teacher's vocabulary."
        },
    )
    distill_topk: int | None = field(
        default=None,
        metadata={
            "help": "Score the loss on the teacher's top-k tokens plus one tail bin holding the rest of the "
            "vocabulary: a lower bound on the full-vocab loss that saves no memory. kl_divergence and "
            "soft_cross_entropy only, and below the vocab size; null = the full vocabulary."
        },
    )
    distill_alpha: float = field(
        default=1.0,
        metadata={
            "help": "Weight of the distillation term; the CLM term takes 1 - distill_alpha. 1.0 trains "
            "distillation alone (CLM is then logged, not trained)."
        },
    )
    apply_hard_labels: bool = field(
        default=False,
        metadata={
            "help": "Scale the distillation term per token by the detached gold-token gate "
            "(1 - student_prob[label]) * teacher_prob[label]. Refused under slim, which applies its own "
            "gold-token weight, and under uld and uld_hybrid, whose terms are per token group."
        },
    )
    max_length: int | None = field(
        default=2048,
        metadata={
            "help": "Maximum tokenized sequence length; an over-length conversation is dropped, not truncated. "
            "Unset or non-positive = the student's context window."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, gt=0, distill_temperature=self.distill_temperature)
        if self.distill_loss in TEMPERATURE_FREE_DISTILL_LOSSES:
            reject_non_default_args(
                f"Distillation under distill_loss={self.distill_loss}", self, "distill_temperature"
            )
        require_finite(owner, ge=0, le=1, distill_alpha=self.distill_alpha, distill_jsd_beta=self.distill_jsd_beta)
        if self.distill_loss not in JSD_BETA_DISTILL_LOSSES:
            reject_non_default_args(f"Distillation under distill_loss={self.distill_loss}", self, "distill_jsd_beta")
        if self.distill_loss == "uld_hybrid" and self.distill_jsd_beta in (0.0, 1.0):
            raise ValueError(
                f"distill_loss: uld_hybrid takes distill_jsd_beta strictly between 0 and 1, got {self.distill_jsd_beta}. "
                f"At 0 or 1 its matched term is a KL over the matched entries alone, not renormalized: it is zero at "
                f"the teacher but not lowest there, and goes below zero as the student moves mass onto the matched "
                f"entries (at 0) or off them (at 1). Set a β inside (0, 1), such as the default 0.5."
            )
        require_finite(owner, ge=0, le=1, **present(distill_uld_matched_weight=self.distill_uld_matched_weight))
        if self.distill_loss != "uld_hybrid":
            reject_non_default_args(
                f"Distillation under distill_loss={self.distill_loss}", self, "distill_uld_matched_weight"
            )
        if is_aligned_group_loss(self.distill_loss):
            reject_non_default_args(f"Distillation under distill_loss={self.distill_loss}", self, "apply_hard_labels")
        require_int(owner, ge=1, **present(distill_topk=self.distill_topk))
        if self.distill_loss not in TOPK_DISTILL_LOSSES:
            reject_non_default_args(f"Distillation under distill_loss={self.distill_loss}", self, "distill_topk")
        # A non-positive length is legal: it resolves to the student's context window at launch.
        require_int(owner, **present(max_length=self.max_length))
