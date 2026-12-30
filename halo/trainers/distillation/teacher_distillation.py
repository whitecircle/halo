"""Off-policy teacher→student knowledge distillation: a separate frozen teacher scores fixed dataset completions, token
by token against a teacher of the student's tokenizer, on byte-aligned token groups against one of another tokenizer,
or a cache of its sampled tokens stands in for it (Random Sampling KD, arXiv:2503.16870; ``teacher_targets``).
EP/TP on the student; CP unsupported (would require wrapping both models)."""

import functools
import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from datasets import Dataset, IterableDataset
from transformers import (
    DataCollator,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.trainer_callback import TrainerCallback

from halo.callbacks.teacher_targets_checkpoint import TeacherTargetsCheckpointCallback
from halo.configs.distillation import TeacherDistillationConfig, is_aligned_group_loss
from halo.data.collators.teacher_targets import TEACHER_TARGET_COLUMNS
from halo.data.collators.teacher_tokens import TEACHER_BATCH_COLUMNS
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.frozen_models import place_and_freeze
from halo.model_loading.parallel.lowp_compute import lowp_converted_modules
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.gpt_oss_sinks import (
    NEUTRALIZED_TEACHER_SINKS_COST,
    SINK_CARRYING_ATTN_HINT,
    SinksPolicy,
    stamped_sinks_policy,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distillation.divergences import (
    SAMPLED_TARGET_DIVERGENCES,
    ProjectedTarget,
    hard_labels_coefficient,
    has_same_token_ids,
    logits_forward_inputs,
    place_frozen_scorer,
    pooled_token_mean,
    projected_distillation_terms,
    reject_topk_covering_vocab,
    require_divergence,
    sampled_target_terms,
    shifted_token_cross_entropy,
    token_divergence,
    token_divergence_and_cross_entropy,
    uses_hard_labels,
)
from halo.trainers.distillation.teacher_targets import (
    TeacherTargets,
    attach_teacher_targets,
    reject_unservable_by_teacher_targets,
    resolve_row_digests,
    resolve_teacher_targets_vocab_width,
    teacher_target_settings,
    verify_resumed_teacher_targets,
    verify_teacher_targets_temperature,
)
from halo.trainers.distillation.uld import (
    AlignedGroups,
    aligned_group_terms,
    build_group_comparison,
    resolve_aligned_chunk_rows,
    resolve_aligned_groups,
    resolve_aligned_vocab_widths,
)
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth, warn_if_full_logits_large
from halo.trainers.head_projection import HeadProjector
from halo.trainers.hidden_state_forward import (
    HiddenStateForwardMixin,
    ProjectedModel,
    reject_metrics_reading_logits,
)
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin

logger = logging.getLogger(__name__)

# Logits planes the full-logits path holds at its peak, each in the run's precision: both models' logits, and the
# student's gradient plane in the backward. uld and uld_hybrid also keep each side's gathered group rows and their
# gradient.
_FULL_LOGITS_PLANES = 3
_ALIGNED_FULL_LOGITS_PLANES = 5
# Against cached targets only the student's logits and their gradient.
_CACHED_TARGET_LOGITS_PLANES = 2
# The batch columns no student forward takes.
_NON_FORWARD_COLUMNS = frozenset(TEACHER_BATCH_COLUMNS) | frozenset(TEACHER_TARGET_COLUMNS)


@dataclass(frozen=True)
class _ChunkedLossModules:
    student: ProjectedModel
    teacher: ProjectedModel


def require_distill_loss(args: TeacherDistillationConfig) -> Callable:
    """The ``distill_loss`` divergence at ``distill_jsd_beta`` and ``distill_topk``, refused under
    ``apply_hard_labels`` when it weighs the gold token itself."""
    loss_fn = require_divergence(args.distill_loss, jsd_beta=args.distill_jsd_beta, topk=args.distill_topk)
    if args.apply_hard_labels and uses_hard_labels(loss_fn):
        raise ValueError(
            f"apply_hard_labels cannot combine with distill_loss={args.distill_loss!r}, which applies its "
            f"own gold-token weight in place of the hard-label gate. Set apply_hard_labels: false."
        )
    return loss_fn


def reject_token_loss_across_tokenizers(distill_loss: str, tokenizer, teacher_tokenizer) -> None:
    """Refuse a token-level ``distill_loss`` against a teacher whose vocabulary differs from the student's."""
    if not is_aligned_group_loss(distill_loss) and not has_same_token_ids(tokenizer, teacher_tokenizer):
        raise ValueError(
            f"distill_loss={distill_loss!r} compares the two models' logits token id by token id, and the teacher's "
            f"tokenizer has another vocabulary. Set distill_loss: uld or uld_hybrid, which compare a teacher of another "
            f"tokenizer on byte-aligned token groups, or use a teacher of the student's tokenizer."
        )


def reject_lowp_teacher(teacher_model: nn.Module) -> None:
    """Refuse a teacher holding low-precision modules. ``lowp_precision`` fake-quantizes the student only: the
    teacher's logits are the target, and a quantized target would train the student toward its own rounding."""
    converted = lowp_converted_modules(teacher_model)
    if converted:
        shown = ", ".join(converted[:3]) + (f" and {len(converted) - 3} more" if len(converted) > 3 else "")
        raise ValueError(
            f"The teacher holds {len(converted)} low-precision module(s) ({shown}). lowp_precision applies to the "
            f"student only, so the teacher must compute in its load dtype. Load it through "
            f"load_frozen_auxiliary_model, which applies no lowp_precision."
        )


class DistributedTeacherDistillationTrainer(
    HiddenStateForwardMixin, StoredMetricsMixin, DistributedTrainerMixin, Trainer
):
    """Loss is ``distill_alpha * L_distill + (1 - distill_alpha) * L_clm``, each term one mean over the micro-batch's
    supervised tokens (``L_distill`` over its compared groups under ``uld`` and ``uld_hybrid``). The teacher is not
    parallelized and runs no-grad; given ``teacher_targets`` in its place, none loads and ``L_distill`` is scored
    against each position's cached draws."""

    _tag_names = ["trl", "distillation", "knowledge-distillation"]
    LOSS_IS_OWN_MEAN = True
    _chunked_loss_modules: _ChunkedLossModules | None = None
    _aligned_groups = False
    _teacher_targets: TeacherTargets | None = None
    # Quantization-aware distillation: the student loads through the SFT loader, which applies lowp; the teacher loads
    # frozen through a path that never does, and the constructor refuses one that holds a converted module.
    SUPPORTS_LOWP_PRECISION = True

    PP_REFUSAL = (
        "each microbatch needs a second forward through a distinct frozen teacher network whose "
        "FULL-vocabulary logits every distillation loss consumes (KL, JSD, MSE, cosine, SLIM and "
        "soft CE all read the whole [tokens, vocab] plane), and no single pipeline "
        "stage holds a whole model to run it. Cached sampled targets (teacher_targets) stand in for the "
        "teacher under forward KL and soft CE, but the pipeline schedule does not carry them to the last "
        "stage's loss yet. A live teacher needs a second, frozen, stage-split teacher pipeline whose "
        "last-stage logits feed the student's last-stage loss"
    )

    def __init__(
        self,
        student_model: str | PreTrainedModel | nn.Module,
        teacher_model: PreTrainedModel | nn.Module | None,
        args: TeacherDistillationConfig | None = None,
        data_collator: DataCollator | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        eval_dataset: Dataset | IterableDataset | dict[str, Dataset] | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        compute_metrics: Callable | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config=None,
        parallelism_config: ParallelismConfig = None,
        save_sharded_ep: bool = False,
        dataset_presharded: bool = False,
        *,
        teacher_tokenizer: PreTrainedTokenizerBase | None = None,
        teacher_targets: TeacherTargets | None = None,
        **kwargs,
    ):
        if processing_class is None:
            raise ValueError("processing_class (tokenizer) must be provided")
        if any(isinstance(callback, TeacherTargetsCheckpointCallback) for callback in callbacks or ()):
            raise ValueError(
                "callbacks holds a TeacherTargetsCheckpointCallback, and the trainer adds its own from teacher_targets: "
                "a second one is saved as a list no resume reads, and one beside a live teacher pins a cache it never "
                "trained on. Drop it from callbacks."
            )
        if (teacher_model is None) == (teacher_targets is None):
            raise ValueError(
                "Pass exactly one of teacher_model, a live teacher that scores every batch, and teacher_targets, a "
                "cache of its sampled tokens (load_teacher_targets)."
            )
        if teacher_targets is not None:
            train_dataset, eval_dataset = self._attach_teacher_targets(
                teacher_targets, args, train_dataset, eval_dataset, data_collator
            )
            callbacks = [*(callbacks or []), TeacherTargetsCheckpointCallback(teacher_targets.pin)]
        elif teacher_tokenizer is None:
            raise ValueError("teacher_tokenizer must be given with a teacher_model: the vocabulary checks compare it")
        else:
            self._verify_live_teacher(teacher_model)
        self._teacher_targets = teacher_targets
        if isinstance(student_model, str) and parallelism_config is not None and parallelism_config.lowp.enabled:
            raise ValueError(
                f"student_model is a path ({student_model!r}), and the trainer loads a path without "
                f"lowp_precision={parallelism_config.lowp.precision!r}, so the student would train unquantized. Load it "
                f"with load_distributed_model under this parallelism_config and pass the model."
            )

        # The student rides through the seam: the reentrant-checkpointing and Liger gates read its config.
        student_model = resolve_trainer_model(student_model, args, parallelism_config=parallelism_config)
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            model=student_model,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            dataset_presharded=dataset_presharded,
        )
        student_model = dist_kwargs.pop("model")

        student_model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            student_model, peft_config, args, disable_dropout=False
        )

        self._aligned_groups = is_aligned_group_loss(args.distill_loss)
        if self._aligned_groups or teacher_targets is not None:
            keep_all_dataset_columns(args)
        if teacher_targets is not None:
            self.distillation_loss_fn = SAMPLED_TARGET_DIVERGENCES[args.distill_loss]
        elif not self._aligned_groups:
            self.distillation_loss_fn = require_distill_loss(args)

        self.teacher_model = teacher_model

        super().__init__(
            model=student_model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            **dist_kwargs,
        )

        self.model.add_model_tags(self._tag_names)

        self._configure_distributed_modes()
        tokenizer = resolve_tokenizer(self.processing_class)
        if teacher_targets is not None:
            self._vocab_width = resolve_teacher_targets_vocab_width(teacher_targets, self.model.config, tokenizer)
            device = None
        elif self._aligned_groups:
            device = self._configure_aligned_groups(tokenizer, teacher_tokenizer)
        else:
            reject_token_loss_across_tokenizers(self.args.distill_loss, tokenizer, teacher_tokenizer)
            self._vocab_width, device = place_frozen_scorer(
                self.teacher_model, self.model, tokenizer, teacher_tokenizer
            )
            reject_topk_covering_vocab(self.args.distill_topk, self._vocab_width, self.model)
        if self.args.use_chunked_distillation_loss:
            self._reject_unchunkable_loss()
        self._warn_if_full_logits_large()
        if is_global_main_process():
            if teacher_targets is None:
                logger.info(f"Teacher model moved to {device} and set to eval mode")
            else:
                logger.info(
                    f"Training from cached teacher targets at {teacher_targets.directory} "
                    f"(N={teacher_targets.num_samples} draws per position); no teacher loaded"
                )

    @staticmethod
    def _verify_live_teacher(teacher_model) -> None:
        if isinstance(teacher_model, str):
            raise TypeError(
                "teacher_model must be an already-loaded module: a path handed here would be fetched without the "
                "run's revision pin, dtype, sinks policy and VLM device placement, which load_frozen_auxiliary_model "
                "resolves. Load the teacher with load_frozen_auxiliary_model and pass the module."
            )
        # Read off the load's stamp, not the tensors: a checkpoint trained without sinks holds them at the
        # neutralized value and is a faithful teacher under a live policy.
        if stamped_sinks_policy(teacher_model) is SinksPolicy.NEUTRALIZED:
            raise ValueError(
                f"The GptOss teacher was loaded with its attention sinks neutralized (reset_sinks=True), and "
                f"{NEUTRALIZED_TEACHER_SINKS_COST}, so the student would fit a degenerate target. Load the teacher with "
                f"reset_sinks=False (load_frozen_auxiliary_model), on a sink-carrying attention implementation "
                f"({SINK_CARRYING_ATTN_HINT})."
            )
        reject_lowp_teacher(teacher_model)

    @staticmethod
    def _attach_teacher_targets(teacher_targets: TeacherTargets, args, train_dataset, eval_dataset, data_collator):
        """COLLECTIVE: ``(train, eval)`` with their cached target columns, the ``train`` and ``test`` splits the
        producer scored, once the config is one the cache serves and each split's identity matches."""
        reject_unservable_by_teacher_targets(args)
        verify_teacher_targets_temperature(teacher_targets, args.distill_temperature)
        for name, dataset in (("train", train_dataset), ("evaluation", eval_dataset)):
            if dataset is not None and not isinstance(dataset, Dataset):
                raise ValueError(
                    f"teacher_targets attaches to one map-style {name} Dataset by row order, got "
                    f"{type(dataset).__name__}."
                )
        settings = teacher_target_settings(args)
        row_digests = resolve_row_digests(data_collator)
        if train_dataset is not None:
            train_dataset = attach_teacher_targets(train_dataset, "train", teacher_targets, settings, row_digests)
        if eval_dataset is not None:
            eval_dataset = attach_teacher_targets(eval_dataset, "test", teacher_targets, settings, row_digests)
        return train_dataset, eval_dataset

    def _configure_aligned_groups(self, tokenizer, teacher_tokenizer) -> torch.device:
        """Place the teacher and bind the group comparison, its tensors on the student's device."""
        self._vocab_widths = resolve_aligned_vocab_widths(
            self.model.config, self.teacher_model.config, tokenizer, teacher_tokenizer
        )
        device = place_and_freeze(self.teacher_model, self.model)
        self._group_comparison = build_group_comparison(self.args, tokenizer, teacher_tokenizer, device)
        return device

    def _reject_unchunkable_loss(self) -> None:
        """Raise where ``use_chunked_distillation_loss`` cannot reproduce the full-logits loss, before the first step.
        Reads module types and configs only, so every rank reaches the same verdict."""
        reject_metrics_reading_logits(self.compute_metrics, self.preprocess_logits_for_metrics)
        self._resolve_chunked_loss_modules()

    def _warn_if_full_logits_large(self) -> None:
        """Run after the teacher is placed. Rows are padded to the longest row in the batch, so ``max_length``
        (the context window when unset) is an upper limit the data may never reach. Skipped on the chunked path, with
        no CUDA device or with no ``max_length``."""
        args = self.args
        if args.use_chunked_distillation_loss or not torch.cuda.is_available() or (args.max_length or 0) <= 0:
            return
        # Each model's forward returns all its head rows, more than the compared width when the two differ.
        models = [self.accelerator.unwrap_model(self.model)]
        if self._teacher_targets is None:
            models.append(self.teacher_model)
        vocab = max(model.config.get_text_config().vocab_size for model in models)
        if self._teacher_targets is not None:
            planes = _CACHED_TARGET_LOGITS_PLANES
            # The cache refuses the chunked loss, so the student's own logits are the lever.
            remedy = (
                "Enable gradient checkpointing, train PEFT adapters, or lower max_length or the per-device batch size"
            )
        else:
            planes = _ALIGNED_FULL_LOGITS_PLANES if self._aligned_groups else _FULL_LOGITS_PLANES
            remedy = "Set use_chunked_distillation_loss: true to project the logits a chunk of positions at a time"
        warn_if_full_logits_large(
            args,
            LogitsWidth(args.max_length, "max_length"),
            vocab,
            self.accelerator.device,
            bytes_per_logit=planes * resolve_training_dtype(args).itemsize,
            loss="distillation loss",
            remedy=remedy,
        )

    def _load_from_checkpoint(
        self, resume_from_checkpoint: str, model: nn.Module = None, *, for_best_model: bool = False
    ) -> None:
        """A resume first refuses, on every rank together and before any weight loads, a checkpoint whose recorded
        teacher targets are not this run's: another cache, a cache under a live teacher, or none under a cache."""
        if not for_best_model:
            verify_resumed_teacher_targets(resume_from_checkpoint, self._teacher_targets)
        super()._load_from_checkpoint(resume_from_checkpoint, model, for_best_model=for_best_model)

    def _resolve_chunked_loss_modules(self) -> _ChunkedLossModules:
        """Resolved once, as each lookup unwraps a model through its whole module tree. Raises where the projection
        cannot reproduce a model's output embedding."""
        if self._chunked_loss_modules is None:
            self._chunked_loss_modules = _ChunkedLossModules(
                student=self._resolve_projected_model(self.model),
                teacher=self._resolve_projected_model(self.teacher_model),
            )
        return self._chunked_loss_modules

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        self._warn_once_on_empty_labels(inputs)

        hard_labels = inputs["labels"][..., 1:]
        supervised = hard_labels != LABEL_IGNORE_INDEX
        # Rows padding an eval split's final round repeat its first rows: they leave every mean.
        real_rows = self.eval_split_rows(hard_labels.size(0))
        supervised[real_rows:] = False

        model_inputs = logits_forward_inputs({k: v for k, v in inputs.items() if k not in _NON_FORWARD_COLUMNS})
        metrics = {}
        if self._aligned_groups:
            student_outputs, distillation_loss, sft_loss = self._aligned_group_losses(
                model, inputs, model_inputs, hard_labels, supervised, metrics
            )
        else:
            if self._teacher_targets is not None:
                student_outputs, distillation_loss, token_cross_entropy = self._cached_target_loss_terms(
                    model, inputs, model_inputs, hard_labels
                )
                gate = None
            elif self.args.use_chunked_distillation_loss:
                student_outputs = CausalLMOutputWithPast()
                distillation_loss, token_cross_entropy, gate = self._projected_loss_terms(
                    model, model_inputs, hard_labels, supervised
                )
                # The terms are taken at the supervised positions alone, so each one counts.
                supervised = torch.ones_like(distillation_loss, dtype=torch.bool)
            else:
                student_outputs, distillation_loss, token_cross_entropy, gate = self._full_logits_loss_terms(
                    model, model_inputs, hard_labels
                )

            if self.args.apply_hard_labels:
                distillation_loss = gate * distillation_loss
                metrics["distillation_coef"] = pooled_token_mean(gate, supervised)

            distillation_loss = pooled_token_mean(distillation_loss, supervised)
            sft_loss = pooled_token_mean(token_cross_entropy, supervised)

        loss = self.args.distill_alpha * distillation_loss
        if self.args.distill_alpha != 1.0:
            loss = loss + (1 - self.args.distill_alpha) * sft_loss

        metrics.update(distillation_loss=distillation_loss.detach(), sft_loss=sft_loss.detach())
        self.store_batch_metrics(metrics, "train" if self.model.training else "eval", real_rows)

        if return_outputs:
            return loss, student_outputs
        return loss

    def _full_logits_loss_terms(self, model, model_inputs, hard_labels):
        """``(student outputs, distillation, cross-entropy, gate or None)`` per position, from both models' full
        logits."""
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            student_outputs = model(**model_inputs)
        # Shifted logits stay VIEWS: a [B, S, V] .contiguous() would copy gigabytes per microbatch.
        student_logits = student_outputs.logits[..., :-1, : self._vocab_width]

        with torch.no_grad():
            teacher_logits = self.teacher_model(**model_inputs).logits[..., :-1, : self._vocab_width]

        # The CLM term is METRIC-ONLY at distill_alpha=1.0: a grad-carrying cross-entropy there would be built and
        # backward-ed for a summand of zero. In the loss it shares the divergence's chunked pass, so backward builds
        # one gradient plane of the student logits.
        divergence_args = (self.distillation_loss_fn, student_logits, teacher_logits, self.args.distill_temperature)
        if self.args.distill_alpha != 1.0:
            distillation_loss, token_cross_entropy = token_divergence_and_cross_entropy(*divergence_args, hard_labels)
        else:
            distillation_loss = token_divergence(*divergence_args, hard_labels)
            with torch.no_grad():
                token_cross_entropy = shifted_token_cross_entropy(student_logits, hard_labels)
        gate = (
            hard_labels_coefficient(student_logits, teacher_logits, hard_labels)
            if self.args.apply_hard_labels
            else None
        )
        return student_outputs, distillation_loss, token_cross_entropy, gate

    def _cached_target_loss_terms(self, model, inputs, model_inputs, hard_labels):
        """``(student outputs, distillation, cross-entropy)`` per position against the batch's cached targets, from the
        student's full logits; a target ``t = count / N`` is zero off its supervised positions."""
        missing = [name for name in TEACHER_TARGET_COLUMNS if name not in inputs]
        if missing:
            raise ValueError(
                f"Training from teacher_targets needs the batch's {list(TEACHER_TARGET_COLUMNS)} and it lacks {missing}. "
                f"Collate with TeacherTargetsCollator over the rows the trainer attached the cache to."
            )
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            student_outputs = model(**model_inputs)
        student_logits = student_outputs.logits[..., :-1, : self._vocab_width]
        target_ids = inputs["teacher_target_ids"].to(student_logits.device)
        target_probs = inputs["teacher_target_counts"].to(student_logits.device, torch.float32)
        distillation_loss, token_cross_entropy = sampled_target_terms(
            self.distillation_loss_fn,
            student_logits,
            target_ids,
            target_probs / self._teacher_targets.num_samples,
            self.args.distill_temperature,
            hard_labels,
            trains_cross_entropy=self.args.distill_alpha != 1.0,
        )
        return student_outputs, distillation_loss, token_cross_entropy

    def _projected_loss_terms(self, model, model_inputs, hard_labels, supervised):
        """``(distillation, cross-entropy, gate or None)`` per supervised position, the only ones projected, with no
        ``[tokens, V]`` logits built. A micro-batch with none still runs its backward through the head and the backbone,
        and every collective in them, through the empty selection."""
        modules = self._resolve_chunked_loss_modules()
        # One host read of the mask: integer positions keep every later selection, and its backward, off the host.
        rows, columns = supervised.nonzero().unbind(-1)
        positions = rows * (supervised.size(1) + 1) + columns
        with torch.no_grad():
            teacher_hidden = modules.teacher.backbone(**model_inputs).last_hidden_state
            teacher_head = modules.teacher.head.projector(self._vocab_width)
            teacher_rows = teacher_head.head_inputs_at(teacher_hidden, positions)
        unwrapped = self.accelerator.unwrap_model(model)
        # The teacher's tensors ride in a closure: as forward arguments FSDP2 would cast them to the student's dtype.
        student_terms = functools.partial(
            self._projected_student_terms, teacher_head=teacher_head, teacher_rows=teacher_rows
        )
        # Keyword arguments only: the wrapper's forward pre-hooks read the batch, the no-image refusal included.
        terms = self._redirect_hidden_state_forward(
            model,
            unwrapped,
            student_terms,
            hard_labels=hard_labels[rows, columns],
            positions=positions,
            **model_inputs,
        )
        cross_entropy, distillation, *gate = terms.unbind(-1)
        return distillation, cross_entropy, gate[0] if gate else None

    def _projected_student_terms(
        self,
        *,
        hard_labels: torch.Tensor,
        positions: torch.Tensor,
        teacher_head: HeadProjector,
        teacher_rows: list[torch.Tensor],
        **model_inputs,
    ) -> torch.Tensor:
        """Run inside the redirected forward, where FSDP2 has gathered the student's head; the projector holds those
        tensors for the backward's recompute."""
        modules = self._resolve_chunked_loss_modules()
        autocast = functools.partial(peft_bf16_autocast, self._peft_has_been_casted_to_bf16, self.accelerator.device)
        with autocast():
            hidden = self._backbone_last_hidden_state(modules.student.backbone, **model_inputs)
            student_head = modules.student.head.projector(self._vocab_width)
            student_rows = student_head.head_inputs_at(hidden, positions)

        def student_logits(*rows: torch.Tensor) -> torch.Tensor:
            with autocast():
                return student_head.project(*rows)

        teacher = ProjectedTarget(
            self.distillation_loss_fn, teacher_head.project, teacher_rows, gates=self.args.apply_hard_labels
        )
        return projected_distillation_terms(
            student_logits,
            student_rows,
            [teacher],
            hard_labels,
            self.args.distill_temperature,
            vocab=student_head.width,
            trains_cross_entropy=self.args.distill_alpha != 1.0,
        )

    def _aligned_group_losses(self, model, inputs, model_inputs, hard_labels, supervised, metrics):
        """``(student outputs, distillation, cross-entropy)``: the distillation term one mean over the micro-batch's
        compared groups, the cross-entropy one mean over its supervised tokens. Adds ``aligned_token_frac``, the
        supervised student tokens' share in a compared group, and each term of a comparison of several to ``metrics``."""
        missing = [name for name in TEACHER_BATCH_COLUMNS if name not in inputs]
        if missing:
            raise ValueError(
                f"distill_loss={self.args.distill_loss!r} needs the batch's teacher columns and it lacks {missing}. "
                f"Collate with TeacherTokensCollator over rows mapped with the teacher tokenizer."
            )
        groups = resolve_aligned_groups(
            inputs["student_group_ids"],
            inputs["teacher_group_ids"],
            inputs["input_ids"],
            inputs["teacher_input_ids"],
            supervised,
        )
        teacher_inputs = {
            "input_ids": inputs["teacher_input_ids"],
            "attention_mask": inputs["teacher_attention_mask"],
            "use_cache": False,
        }
        if self.args.use_chunked_distillation_loss:
            student_outputs = CausalLMOutputWithPast()
            group_terms, token_cross_entropy = self._projected_group_terms(
                model, model_inputs, teacher_inputs, hard_labels, supervised, groups
            )
            cross_entropy_mask = torch.ones_like(token_cross_entropy, dtype=torch.bool)
        else:
            student_outputs, group_terms, token_cross_entropy = self._full_logits_group_terms(
                model, model_inputs, teacher_inputs, hard_labels, groups
            )
            cross_entropy_mask = supervised
        compared = torch.ones(groups.count, dtype=torch.bool, device=group_terms.device)
        comparison = self._group_comparison
        if comparison.metric_names:
            for name, column in zip(comparison.metric_names, group_terms.unbind(-1), strict=True):
                metrics[name] = pooled_token_mean(column, compared).detach()
        group_loss = comparison.combine(group_terms)
        metrics["aligned_token_frac"] = groups.aligned_tokens / supervised.sum().clamp(min=1)
        return (
            student_outputs,
            pooled_token_mean(group_loss, compared),
            pooled_token_mean(token_cross_entropy, cross_entropy_mask),
        )

    def _full_logits_group_terms(self, model, model_inputs, teacher_inputs, hard_labels, groups: AlignedGroups):
        """``(student outputs, [groups, C] terms, cross-entropy per position)`` from both models' full logits."""
        student_width, teacher_width = self._vocab_widths
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            student_outputs = model(**model_inputs)
        student_logits = student_outputs.logits[..., :-1, :student_width]
        with torch.no_grad():
            teacher_logits = self.teacher_model(**teacher_inputs).logits[..., :-1, :teacher_width]
            teacher_rows = teacher_logits[groups.teacher.rows, groups.teacher.columns]
        rows_are_logits = nn.Identity()
        group_terms = aligned_group_terms(
            rows_are_logits,
            [student_logits[groups.student.rows, groups.student.columns]],
            rows_are_logits,
            [teacher_rows],
            groups,
            self._group_comparison.terms,
            self.args.distill_temperature,
            chunk_rows=resolve_aligned_chunk_rows(self._vocab_widths, self._group_comparison),
        )
        with torch.set_grad_enabled(self.args.distill_alpha != 1.0 and torch.is_grad_enabled()):
            token_cross_entropy = shifted_token_cross_entropy(student_logits, hard_labels)
        return student_outputs, group_terms, token_cross_entropy

    def _projected_group_terms(self, model, model_inputs, teacher_inputs, hard_labels, supervised, groups):
        """``([groups, C] terms, cross-entropy per supervised position)``, with no ``[tokens, V]`` logits built: the
        student's head projects its supervised positions, then its group rows, in one redirected forward."""
        modules = self._resolve_chunked_loss_modules()
        rows, columns = supervised.nonzero().unbind(-1)
        width = supervised.size(1) + 1
        with torch.no_grad():
            teacher_hidden = modules.teacher.backbone(**teacher_inputs).last_hidden_state
            teacher_head = modules.teacher.head.projector(self._vocab_widths[1])
            teacher_rows = teacher_head.head_inputs_at(
                teacher_hidden, groups.teacher.positions(teacher_hidden.size(1))
            )
        student_terms = functools.partial(
            self._projected_student_group_terms, teacher_head=teacher_head, teacher_rows=teacher_rows, groups=groups
        )
        terms = self._redirect_hidden_state_forward(
            model,
            self.accelerator.unwrap_model(model),
            student_terms,
            hard_labels=hard_labels[rows, columns],
            positions=torch.cat([rows * width + columns, groups.student.positions(width)]),
            **model_inputs,
        )
        cross_entropy, group_terms = terms.split([rows.numel(), terms.numel() - rows.numel()])
        # The column count is spelled out: with no group compared, the flat terms hold no element to infer it from.
        return group_terms.view(groups.count, len(self._group_comparison.weights)), cross_entropy

    def _projected_student_group_terms(
        self,
        *,
        hard_labels: torch.Tensor,
        positions: torch.Tensor,
        teacher_head: HeadProjector,
        teacher_rows: list[torch.Tensor],
        groups: AlignedGroups,
        **model_inputs,
    ) -> torch.Tensor:
        """The supervised positions' cross-entropy, then the flattened group terms, as one tensor: run inside the
        redirected forward, where FSDP2 has gathered the student's head. One head-input selection for both, so each
        LoRA dropout mask is drawn once."""
        modules = self._resolve_chunked_loss_modules()
        autocast = functools.partial(peft_bf16_autocast, self._peft_has_been_casted_to_bf16, self.accelerator.device)
        student_width = self._vocab_widths[0]
        with autocast():
            hidden = self._backbone_last_hidden_state(modules.student.backbone, **model_inputs)
            student_head = modules.student.head.projector(student_width)
            student_rows = student_head.head_inputs_at(hidden, positions)

        def student_logits(*rows: torch.Tensor) -> torch.Tensor:
            with autocast():
                return student_head.project(*rows)

        supervised_rows = hard_labels.numel()
        cross_entropy = projected_distillation_terms(
            student_logits,
            [rows[:supervised_rows] for rows in student_rows],
            [],
            hard_labels,
            self.args.distill_temperature,
            vocab=student_width,
            trains_cross_entropy=self.args.distill_alpha != 1.0,
        )
        group_terms = aligned_group_terms(
            student_logits,
            [rows[supervised_rows:] for rows in student_rows],
            teacher_head.project,
            teacher_rows,
            groups,
            self._group_comparison.terms,
            self.args.distill_temperature,
            chunk_rows=resolve_aligned_chunk_rows(self._vocab_widths, self._group_comparison),
        )
        return torch.cat([cross_entropy.flatten(), group_terms.flatten()])
