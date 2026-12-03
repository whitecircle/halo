#!/usr/bin/env python
"""Distributed sequence-classification training. Text-only: few families have a multimodal classification head
upstream, and halo/models/upstream/seq_cls_heads.py registers Gemma 4 and MoE Qwen3.5/3.6.

Modes: EP, TP, ETP, PP. CP is not supported, as the trainer pools over the complete sequence, which no CP shard holds.
Under PP a multimodal checkpoint trains its text tower and score head; untouched vision tensors ride every checkpoint
under the wrapper layout."""

import logging

import torch.distributed as dist
from datasets import DatasetDict
from transformers import AutoModelForSequenceClassification

from halo.config_validation import reject_non_default_args, reject_unsupported_args
from halo.configs.classification import ClassificationConfig, ClassificationScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template, tokenize_rendered
from halo.data.conversation import (
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
    template_column_kwargs,
)
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.sources.paths import EVAL_SPLIT_NAMES
from halo.data.vlm_detection import reject_audio_columns, reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_max_length,
    default_padded_attn_implementation,
    load_model_and_tokenizer,
    log_model_info,
    reject_multimodal_model_without_seq_cls_head,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.runtime.collectives import barrier
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.reward.classification import ClassificationTrainer
from halo.trainers.reward.classification_loss import reject_mismatched_class_weights

logger = logging.getLogger(__name__)

# A "no label" row, in the stringified form labels_in_split gives every label.
NO_LABEL_SENTINEL = "-1"

# An eval split may hold a class train lacks, and a split the run never reads still counts, so the head does not change
# shape with the eval setting.
LABEL_SPLITS = ("train", *EVAL_SPLIT_NAMES)

_EVAL_ON_LABELED_ROWS_REMEDY = (
    "Evaluate on labeled rows instead: point dataset at the train split alone (e.g. "
    "dataset: <hub id>@train) and cut the eval split from it with test_size, or set "
    "eval_strategy: no."
)


def tokenize_classification_row(
    example: dict,
    *,
    tokenizer,
    max_length: int,
    label_to_id: dict[str, int],
    is_multi_label: bool,
    text_field: str | None = None,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> dict:
    """Reads a pre-built ``prompt`` or a raw ``text_field``. Module-level with every tunable in the signature, so the
    map's state rides in ``fn_kwargs``, which the cache key fingerprints. Rows over ``max_length`` are truncated,
    unlike SFT: a label describes the whole document, and dropping rows would skew the class balance."""
    prompt = resolve_json_value(example.get("prompt"))
    if prompt is None and text_field:
        prompt = [{"role": "user", "content": example[text_field]}]

    # Text renderer: an image part would become placeholder tokens with no pixels behind them.
    reject_image_content(prompt, "classification field 'prompt'")
    text = render_chat_template(
        tokenizer,
        prompt,
        **chat_template_kwargs(
            example, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # tokenize_rendered handles the special tokens: a bare tokenizer() call re-adds the
    # post-processor's BOS on top of the template's (gemma-3 / Zaya / LFM2 all double it).
    tokenized = tokenize_rendered(tokenizer, text, truncation=True, max_length=max_length)

    if "label" in example:
        if is_multi_label:
            ids = [0.0] * len(label_to_id)
            for label in example["label"]:
                # The label set is stringified and carries no "-1" sentinel: in a multi-hot row it is absence.
                if str(label) == NO_LABEL_SENTINEL:
                    continue
                ids[label_to_id[str(label)]] = 1.0
            tokenized["label"] = ids
        else:
            tokenized["label"] = label_to_id[str(example["label"])]

    return tokenized


def require_prompt_or_text_column(train_columns: list[str], text_field: str | None) -> None:
    """Config-time check: the failure would otherwise be a per-row ``KeyError`` in the dataset map, post-load."""
    if "prompt" in train_columns or (text_field and text_field in train_columns):
        return
    text_field_state = f"text_field='{text_field}' names no existing column" if text_field else "text_field is not set"
    raise ValueError(
        f"Classification dataset has no 'prompt' column and {text_field_state} "
        f"(columns: {sorted(train_columns)}). Provide a 'prompt' conversation column or set "
        f"text_field to a raw-text column."
    )


def run_splits(training_config) -> tuple[str, ...]:
    return ("train", "test") if uses_evaluation(training_config) else ("train",)


def _label_column_problem(ds, used_splits) -> str | None:
    """The first split the run reads that holds rows but no ``label`` column, said with its remedy."""
    for split in used_splits:
        if split in ds and len(ds[split]) and "label" not in ds[split].column_names:
            remedy = (
                "Add a 'label' column holding each row's class, or a list of classes per row for a multi-label run."
                if split == "train"
                else _EVAL_ON_LABELED_ROWS_REMEDY
            )
            return (
                f"The '{split}' split of this classification dataset has no 'label' column (columns: "
                f"{sorted(ds[split].column_names)}), and the run reads that split. {remedy}"
            )
    return None


def reject_read_splits_without_labels(ds, used_splits) -> None:
    """COLLECTIVE: a split the run never reads may hold no labels; one it reads is refused by name, on every rank."""
    reject_across_ranks(_label_column_problem(ds, used_splits), "Checking the label column", ValueError)


def labels_in_split(raw_dataset, split="train") -> list[str]:
    """Empty for an empty split, since a rowless rank on a pre-sharded eval split must still join the label gather, and
    for a split with no label column, which only one the run does not read gets this far with."""
    if len(raw_dataset[split]) == 0 or "label" not in raw_dataset[split].column_names:
        return []
    if isinstance(raw_dataset[split]["label"][0], list):
        label_list = [label for sample in raw_dataset[split]["label"] for label in sample]
        label_list = list(set(label_list))
    else:
        label_list = raw_dataset[split].unique("label")
    label_list = [str(label) for label in label_list]
    return label_list


def split_label_sets(ds, dataset_presharded: bool) -> dict[str, set[str]]:
    """Unioned across the world on a pre-sharded load: partial labels would give a rank-divergent ``num_labels`` and
    score head, breaking the all-reduce over it. Every rank needs a train row, which gives the label type."""
    if dataset_presharded:
        reject_across_ranks(
            None if len(ds["train"]) else "its train shard holds no rows; shard so every rank gets one",
            "Loading the pre-sharded dataset",
            ValueError,
        )
    labels = {split: set(labels_in_split(ds, split)) for split in LABEL_SPLITS if split in ds}
    if dataset_presharded and get_global_world_size() > 1:
        gathered = [None] * get_global_world_size()
        dist.all_gather_object(gathered, labels)
        labels = {split: set().union(*(part[split] for part in gathered)) for split in labels}
    return labels


def reject_unlabeled_rows(split_labels: dict[str, set[str]], used_splits, is_multi_label: bool) -> None:
    """Refuse the ``-1`` sentinel in a single-label split the run reads: it would reach the cross-entropy as an
    out-of-range class. Runs on the world-agreed label sets before the model load, so every rank raises together."""
    if is_multi_label:
        return
    for split in used_splits:
        if NO_LABEL_SENTINEL not in split_labels.get(split, ()):
            continue
        if split == "train":
            remedy = (
                f"Filter those rows out, e.g. dataset.filter(lambda row: str(row['label']) != {NO_LABEL_SENTINEL!r})."
            )
        else:
            remedy = _EVAL_ON_LABELED_ROWS_REMEDY
        raise ValueError(
            f"The '{split}' split of this single-label dataset carries the {NO_LABEL_SENTINEL!r} 'no "
            f"label' sentinel (unlabeled rows, as in GLUE-style test splits), and the run reads that "
            f"split. A single-label row has no class to put it in, and the loss would read it as an "
            f"out-of-range class index. {remedy}"
        )


def reject_unread_metric_knobs(config: ClassificationConfig, is_multi_label: bool) -> None:
    """Each is read on one kind of head only, and the dataset decides the kind."""
    if is_multi_label:
        reject_non_default_args("Classification on a multi-label dataset", config, "compute_per_class_metrics")
    else:
        reject_non_default_args("Classification on a single-label dataset", config, "multi_label_threshold")


def build_label_list(split_labels: dict[str, set[str]]) -> list[str]:
    """Every split's labels, sorted, less the ``-1`` no-label sentinel."""
    for split, labels in split_labels.items():
        eval_only = sorted(labels - split_labels["train"] - {NO_LABEL_SENTINEL})
        if eval_only and is_global_main_process():
            logger.warning(f"Labels {eval_only} in {split} set but not in training set, adding them")
    union = set().union(*split_labels.values())
    if NO_LABEL_SENTINEL in union and is_global_main_process():
        logger.warning(f"Label {NO_LABEL_SENTINEL} found in label list, removing it.")
    return sorted(union - {NO_LABEL_SENTINEL})


def main():
    args, classification_config, model_config, dist_args = parse_script_args(
        ClassificationScriptArguments, ClassificationConfig, ModelArguments, ParallelismArguments
    )

    # The score head is pinned to AutoModelForSequenceClassification, so the flag could not take effect.
    reject_unsupported_args("Classification", text_only_model=args.text_only_model)

    context = init_training_script(
        args,
        classification_config,
        model_config,
        dist_args,
        script_prefix="classification",
        trainer_cls=ClassificationTrainer,
    )
    parallelism_config = context.parallelism_config

    # Dataset first: num_labels comes from it.
    ds, dataset_presharded = load_script_datasets(args, parallelism_config)
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Classification")
        reject_audio_columns(ds, "Classification")

    require_prompt_or_text_column(ds["train"].column_names, args.text_field)
    used_splits = run_splits(classification_config)
    reject_read_splits_without_labels(ds, used_splits)
    split_labels = split_label_sets(ds, dataset_presharded)

    is_multi_label = False
    if isinstance(ds["train"][0]["label"], list):
        is_multi_label = True
        if is_global_main_process():
            logger.info("Label type is list, doing multi-label classification")

    reject_unread_metric_knobs(classification_config, is_multi_label)
    reject_unlabeled_rows(split_labels, used_splits, is_multi_label)
    label_list = build_label_list(split_labels)
    num_labels = len(label_list)
    if num_labels <= 1:
        raise ValueError("You need more than one label to do classification.")
    reject_mismatched_class_weights(classification_config.class_weights, num_labels)

    label_to_id = {v: i for i, v in enumerate(label_list)}

    # Before the load: a family with no score head fails inside Auto* resolution on every rank, naming no alternative.
    # After the distributed init, so the hub read is ordered main-rank-first.
    reject_multimodal_model_without_seq_cls_head(model_config)

    # ClassificationTrainer's DataCollatorWithPadding right-pads every batch.
    model, tokenizer = load_model_and_tokenizer(
        context,
        classification_config,
        model_config,
        args,
        model_class=AutoModelForSequenceClassification,
        model_config_overrides={"num_labels": num_labels},
        attn_default=default_padded_attn_implementation(model_config, sinks_reset=args.reset_sinks),
    )

    tokenizer = apply_max_length(classification_config, args, model, tokenizer)

    if is_multi_label:
        model.config.problem_type = "multi_label_classification"
    else:
        model.config.problem_type = "single_label_classification"

    model.config.label2id = label_to_id
    model.config.id2label = {id: label for label, id in label_to_id.items()}

    peft_config = configure_adapter_training(args, model, model_config, "SEQ_CLS")

    log_model_info(model, tokenizer)

    # Only the splits the run reads are tokenized; an unread one may hold rows no class id covers.
    ds = coordinated_map(
        DatasetDict({split: ds[split] for split in used_splits}),
        tokenize_classification_row,
        num_proc=resolve_map_num_proc(classification_config.dataset_num_proc),
        batched=False,
        desc="Preprocessing dataset for classification",
        fn_kwargs={
            "tokenizer": tokenizer,
            "max_length": classification_config.max_length,
            "label_to_id": label_to_id,
            "is_multi_label": is_multi_label,
            "text_field": args.text_field,
            **template_column_kwargs(args),
        },
        # With presharded data the ids change with world size, and a stale cache would keep the old ones.
        cache_key_extras={"label_list": label_list},
    )

    train_dataset = ds["train"]
    eval_dataset = ds.get("test")

    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, classification_config)

    barrier()

    callbacks = configure_balancing_and_build_callbacks(args, classification_config, model, context)

    trainer = ClassificationTrainer(
        model=model,
        processing_class=tokenizer,
        args=classification_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        callbacks=callbacks,
        is_binary=len(label_to_id) == 2 and not is_multi_label,
        is_multi_label=is_multi_label,
        label_names_list=label_list,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(trainer, context, method_name="Classification")


if __name__ == "__main__":
    with_distributed_teardown(main)()
