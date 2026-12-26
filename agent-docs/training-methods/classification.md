# Classification

This method trains sequence classification, both single-label (multi-class) and multi-label, on `AutoModelForSequenceClassification`. It uses `ClassificationTrainer` (`halo/trainers/reward/classification.py`) and the script `scripts/training/classification.py`, and it is text-only. For a scalar preference score on the same architecture, see [Reward Modeling](reward-modeling.md).

EP, TP, ETP, EP+TP, EP+ETP, PP, PP+EP and PP+ETP run, as does plain FSDP2 data parallelism, and `compute_metrics` works under PP. CP does not run, because the head pools the whole sequence ([matrix](../reference/trainer-architecture.md#trainer-compatibility)).

## Dataset

Each row has a `prompt`, which is a conversation, and a `label`, which is a string for single-label or a list for multi-label. Alternatively, you can set `text_field` to the name of a raw text column, which is wrapped as a single user turn. A dataset with neither is rejected right after loading. See [Dataset Formats](../data/dataset-formats.md#classification) for the shapes of the rows.

The label describes the whole document, and a shortened document still has a valid label, so rows are chat-templated and truncated to `max_length`. It is different if you give a dataset to `ClassificationTrainer` directly, without an `input_ids` column. That dataset is tokenized without truncation, rows over `max_length` are dropped, and the fraction dropped is logged.

The label set comes from the training split. It gets stringified, sorted for deterministic ids, and unioned across ranks (on a pre-sharded dataset) so that every rank builds an identically shaped head. You never set `num_labels`, `label2id` or `id2label` in your YAML, because they are derived from the label set.

The task is multi-label if `label` is a list, and single-label otherwise. If there are labels in validation or test that don't appear in training, they are added to the label set with a warning.

`ds["test"]` is the eval split. If the source has no `test` split, the run evaluates on `validation`. If it has both, `validation` only contributes labels.

A `-1` marks an unlabeled row. In a multi-label row it means absence, and the label set drops it. In a single-label row it means the row has no class, and the loss would read the `-1` as an out-of-range index. So if a split the run reads contains such a row, the run raises before the model is loaded. A split the run reads that does not have a `label` column raises the same way, by name.

A run always reads the train split, and also the eval split when it evaluates (`eval_strategy` other than `no`, or `eval_on_start`). It adds no labels from a split it does not read, and it does not tokenize that split.

Filter the unlabeled rows out of train. For an unlabeled eval split, such as a GLUE-style `test`, you can set `dataset: <id>@train` and cut the eval split using `test_size`, or you can set `eval_strategy: no` and leave `eval_on_start` off.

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

`loss_type` picks `cross_entropy`, `focal` or `label_smoothing_ce`, and raises if any of the other losses' knobs are set. [ClassificationConfig](../reference/configuration-reference.md#classificationconfig) lists all of the fields with their types and defaults, and whether they apply to single- or multi-label heads. `class_weights` and `derive_class_weights` are mutually exclusive. If you set both, it raises.

All of the objectives, including the default cross-entropy, use the trainer's own `ClassificationLoss` (`halo/trainers/reward/classification_loss.py`). It is evaluated in fp32, while the head's built-in loss would run in the bf16 of the logits.

A single-label head requires `num_labels >= 2`. A single logit is the transformers convention for regression, so anything less raises at construction. HF's own `label_smoothing_factor` is also rejected at construction, because the trainer builds its own loss and never reaches HF's `label_smoother`.

If you don't pin `attn_implementation`, it gets the default of the padded scripts, because batches are right-padded ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). If you leave it unpinned and set `reset_sinks: false`, the script does not request an attention implementation, and the resolver auto-selects one. In that case it accepts only a sink-carrying backend.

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

- `metric_for_best_model: auc_roc` raises if `compute_auc_roc` is off. It also raises if an eval slice has no samples of one class, because the metric is undefined for that slice. Use `accuracy`, `f1` or `mcc` instead to rank checkpoints.
- `max_length` doesn't drop documents, it truncates them, so they are silently shortened. If the label depends on the end of the document, raise `max_length`.

## Related pages

- [Reward Modeling](reward-modeling.md) · [SFT](sft.md)
- [Expert Parallelism](../parallelism/expert-parallelism.md) · [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)
- [ClassificationConfig Reference](../reference/configuration-reference.md#classificationconfig) · [Scripts Reference](../reference/scripts-reference.md)
