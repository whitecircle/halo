"""The teacher of a teacher-distillation run, shared by its training script and the teacher-target producer: the
teacher repo's tokenizer and config, the sinks refusal, the frozen load, and the text path's collator."""

from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase

from halo.data.collators.factory import select_data_collator
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding
from halo.data.vlm_detection import reject_audio_unsupported_checkpoint_across_ranks
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.tokenizer_setup import resolve_tokenizer_subfolder_kwargs
from halo.models.attention.gpt_oss_sinks import (
    NEUTRALIZED_TEACHER_SINKS_COST,
    SINK_CARRYING_ATTN_HINT,
    uses_gpt_oss_sinks,
)
from halo.runtime.filesystem import hub_metadata_main_first


def reject_neutralized_teacher_sinks(teacher_config: PretrainedConfig, *, reset_sinks: bool) -> None:
    """Refuse ``reset_sinks: true`` with a GptOss teacher, before any weight loads. A frozen teacher never trains back
    (:data:`~halo.models.attention.gpt_oss_sinks.NEUTRALIZED_TEACHER_SINKS_COST`), so the student would fit a
    degenerate distribution."""
    if reset_sinks and uses_gpt_oss_sinks(teacher_config):
        raise ValueError(
            f"reset_sinks: true would neutralize the attention sinks of the GptOss teacher too, and "
            f"{NEUTRALIZED_TEACHER_SINKS_COST}. Set reset_sinks: false: both models keep the sinks their checkpoints "
            f"hold, frozen, on a sink-carrying attention implementation ({SINK_CARRYING_ATTN_HINT})."
        )


def load_teacher_metadata(*, args, model_config) -> tuple[PreTrainedTokenizerBase, PretrainedConfig]:
    """The teacher repo's own tokenizer, from ``teacher_tokenizer_subfolder`` where set, and config, at the teacher's
    pin."""

    def fetch(local_files_only: bool):
        kwargs = {
            "revision": args.teacher_model_revision or None,
            "trust_remote_code": model_config.trust_remote_code,
            "local_files_only": local_files_only,
        }
        return (
            AutoTokenizer.from_pretrained(
                args.teacher_model, **kwargs, **resolve_tokenizer_subfolder_kwargs(args.teacher_tokenizer_subfolder)
            ),
            AutoConfig.from_pretrained(args.teacher_model, **kwargs),
        )

    return hub_metadata_main_first("teacher_metadata", fetch)


def resolve_teacher_image_class(
    args, model_config, *, image_run: bool, multimodal_student: bool, dataset=None
) -> bool:
    """COLLECTIVE: the image class refuses a text teacher's config, on a text run over a multimodal student too, while
    an image run has rows a text teacher cannot score."""
    teacher_config, teacher_is_multimodal = probe_checkpoint(
        args.teacher_model,
        revision=args.teacher_model_revision or None,
        trust_remote_code=model_config.trust_remote_code,
    )
    reject_audio_unsupported_checkpoint_across_ranks(dataset, args.teacher_model, teacher_config)
    if image_run and not teacher_is_multimodal:
        raise ValueError(
            f"teacher_model={args.teacher_model!r} is a text model, and this run's rows carry images it cannot score. "
            f"Use a multimodal teacher, or drop the image data."
        )
    return multimodal_student and teacher_is_multimodal


def load_distill_teacher(
    *, args, model_config, training_config, requested_attn: str | None, is_vlm: bool, local_rank: int
) -> PreTrainedModel:
    """At ``teacher_model_revision`` (the student's pin names a commit in another repo), on the student's request,
    which under live sinks falls back to auto-detection: a sink-dropping teacher shifts every logprob."""
    return load_frozen_auxiliary_model(
        args.teacher_model,
        # The student's target, so in the run's precision: an fp32 run against a bf16 teacher fits rounded targets.
        dtype=resolve_training_dtype(training_config),
        # Empty string is an unset pin, not a branch name the hub can resolve.
        revision=args.teacher_model_revision or None,
        trust_remote_code=model_config.trust_remote_code,
        attn_implementation=requested_attn,
        reset_sinks=args.reset_sinks,
        is_vlm=is_vlm,
        # VLM only: the text teacher lands in host memory and the trainer moves it (place_frozen_scorer).
        device_map={"": local_rank} if is_vlm else None,
        download_tag="teacher_model",
    )


def build_text_distill_collator(args, tokenizer, model_config, generation_config):
    """The completions-only collator, else the padded causal-LM one, which restores a turn-ending EOS where pad == eos;
    a plain LM collator masks it, leaving no stop signal to learn."""
    return select_data_collator(
        tokenizer=tokenizer,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=model_config,
        generation_config=generation_config,
    ) or DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)
