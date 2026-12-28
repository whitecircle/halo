# Classification

This method trains sequence classification, both single-label (multi-class) and multi-label, on `AutoModelForSequenceClassification`. It uses `ClassificationTrainer` (`halo/trainers/reward/classification.py`) and the script `scripts/training/classification.py`, and it is text-only. For a scalar preference score on the same architecture, see [Reward Modeling](reward-modeling.md).

EP, TP, ETP, EP+TP, EP+ETP, PP, PP+EP and PP+ETP run, as does plain FSDP2 data parallelism, and `compute_metrics` works under PP. CP does not run, because the head pools the whole sequence ([matrix](../reference/trainer-architecture.md#trainer-compatibility)).

## Dataset

Each row has a `prompt` conversation and a `label`, which is a string for single-label or a list for multi-label. Alternatively, `text_field` names a raw text column, wrapped as a single user turn. A dataset with neither is rejected right after loading. See [Dataset Formats](../data/dataset-formats.md#classification) for the row shapes.

Rows are chat-templated and truncated to `max_length`, since the label describes the whole document and a shortened document keeps a valid label. If you pass a dataset to `ClassificationTrainer` directly, without an `input_ids` column, it is tokenized without truncation and rows over `max_length` are dropped, with the fraction logged.

The label set is built from the training split. It is stringified, sorted for deterministic ids, and unioned across ranks on a pre-sharded dataset so that every rank builds an identically shaped head. `num_labels`, `label2id` and `id2label` are derived from it, never set in YAML. The task is multi-label if `label` is a list, otherwise single-label. Labels present only in validation or test are added with a warning.

`ds["test"]` is the eval split. If the source has no `test` split, the run evaluates on `validation`. If it has both, `validation` only contributes labels.

`-1` marks an unlabeled row. In a multi-label row it means absence, and the label set drops it. The run always reads the train split, and the eval split when it evaluates (`eval_strategy` other than `no`, or `eval_on_start`). If a single-label split the run reads contains a `-1`, the run raises before the model load, since the row has no class and the loss would read `-1` as an out-of-range index. A split the run reads that has no `label` column raises the same way, by name.

A split the run does not read adds no labels and is not tokenized. Filter unlabeled rows out of train. For an unlabeled eval split, such as a GLUE-style `test`, set `dataset: <id>@train` and cut the eval split with `test_size`, or set `eval_strategy: no` and leave `eval_on_start` off.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.5-9B
dataset: yaful/MAGE
text_field: text
test_size: 0.1
attn_implementation: sdpa
max_length: 2048
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
learning_rate: 2.0e-05
num_train_epochs: 1
gradient_checkpointing: true
output_dir: checkpoints/clf-qwen3.5-9b-mage
```

`loss_type` picks `cross_entropy`, `focal` or `label_smoothing_ce`, and raises on the other losses' knobs. [ClassificationConfig](../reference/configuration-reference.md#classificationconfig) lists every field's type and default, and which apply to single- or multi-label heads.

`class_weights` and `derive_class_weights` are mutually exclusive, and setting both raises. Every objective, including the default cross-entropy, uses the trainer's own `ClassificationLoss` (`halo/trainers/reward/classification_loss.py`), evaluated in fp32, while the head's built-in loss would run in the logits' bf16. A single-label head needs `num_labels >= 2`, because a single logit is transformers' regression convention, and raises at construction otherwise. HF's own `label_smoothing_factor` is rejected at construction too, since the trainer builds its own loss and never reaches HF's `label_smoother`.

Since batches are right-padded, an unpinned `attn_implementation` gets the default of the padded scripts ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). Under `reset_sinks: false`, it requests nothing and the resolver auto-selects, which in that case accepts only a sink-carrying backend.

## Launch

```bash
# MoE, expert parallel
torchrun --nproc_per_node=8 scripts/training/classification.py \
    examples/classification/gptoss/clf-gptoss-20b-mage-ep.yaml --expert_parallel_size=8

# dense, plain FSDP2 data parallel
halo launch classification examples/classification/qwen3_5/clf-qwen3.5-9b-mage.yaml --nproc 8
```

LoRA takes `lora_task_type: SEQ_CLS` and is rejected under TP, EP+TP and PP ([PEFT](../optimization/peft.md#parallelism-compatibility)).

## Vision-language

Images are not supported. The script loads through the text-only `load_model_and_tokenizer`, builds no processor, and refuses `text_only_model` as well as any image column.

Before loading a multimodal checkpoint, Halo also checks it for a sequence-classification head and refuses it without one. transformers 5.26 ships that head for a few families, and Halo registers three more ([roster](reward-modeling.md#vision-language)).

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/classification.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

The tests are `pytest tests/cpu/trainers tests/cpu/config -m cpu` on CPU and `tests/gpu/trainers/other/test_classification.py` on GPU. Under EP, TP and ETP, `tests/gpu/parallelism/ep/test_ep_pooled_head_trainers.py --trainer classification` covers save, exact resume and export. `tests/gpu/parallelism/pp/test_pp_classification.py` and `test_pp_trainer_checkpoints.py --trainer classification` cover PP.

## What to watch

| Signal | Reading |
|---|---|
| `accuracy` | Single-label; multi-label reports `exact_match_accuracy` instead |
| `f1` | Binary averaging at 2 labels, weighted for multi-class, macro for multi-label |
| `mcc` | Single-label (`compute_mcc`); a model that predicts only the majority class scores 0 |

Failure signatures:

- `metric_for_best_model: auc_roc` raises if `compute_auc_roc` is off, or if an eval slice has no samples of one class and the metric is undefined there. Use `accuracy`, `f1` or `mcc` to rank instead.
- Under `compute_per_class_metrics`, a class with no eval rows logs 0 for its precision, recall and F1, so its metrics can't be used to pick the best checkpoint.
- `max_length` truncates documents and does not drop them, so they are silently shortened. Raise it if the label depends
  on the tail.

## Related pages

- [Reward Modeling](reward-modeling.md) · [SFT](sft.md)
- [Expert Parallelism](../parallelism/expert-parallelism.md) · [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)
- [ClassificationConfig Reference](../reference/configuration-reference.md#classificationconfig) · [Scripts Reference](../reference/scripts-reference.md)
