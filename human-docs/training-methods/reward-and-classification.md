# Reward Modeling and Classification

Both methods train a language model with a small scoring head on top, using
`AutoModelForSequenceClassification`. A reward model outputs one unbounded scalar per (prompt, completion)
and is trained on preference pairs. Use it to rank or filter generations. A classifier outputs a label per
document, and is used to tag documents. Both need a sequence-classification head for the model family.
Transformers ships one for most dense text families, but among the supported MoE families only for GPT-OSS,
Qwen3 MoE, Qwen3-Next and Mistral 4. Halo adds heads for Gemma 4, MoE Qwen3.5/3.6 and Muse Glimmer.

## Reward modeling

The Bradley-Terry objective trains the chosen answer to score higher than the rejected one. The
output is a scorer you can use for rejection sampling or as a GRPO reward. If you want to train the
policy itself on the same pairs, use [preference tuning](preference.md).

**Data.** This works with the `prompt` / `chosen` / `rejected` pairs DPO and SMPO read, and with
implicit-prompt pairs that repeat the shared turns inside both sides
(`Skywork/Skywork-Reward-Preference-80K-v0.2`). TRL templates the rows itself, so a `prompt` column whose
completions repeat those turns renders the prompt twice with no error. Check one rendered row before a
long run.

```bash
halo launch reward/reward-model examples/reward/qwen3_5/rm-qwen3.5-9b-skywork-pref80k.yaml -n 8
```

Pairs longer than `max_length` are dropped. For LoRA, set `lora_task_type: SEQ_CLS` so the new
`score` head stays trainable. After training, use `halo run inference/reward-model/score` and
`halo run inference/reward-model/rejection-sample` to generate against a served endpoint and score
the results.

**What to watch.** `accuracy` is the share of pairs ranked correctly (0.5 is chance), and `margin` the
mean score gap. Watch `min_reward` and `max_reward` for a distribution drifting far from zero.

## Classification

Classification trains a single-label or multi-label sequence classifier, for safety filters, topic
routing or detectors, on text only.

**Data.** Each row has a `prompt` conversation or a raw text column named by `text_field`, plus a `label`: one
value (string or integer) for single-label, a list for multi-label. The label set comes from the training
split, so you never write `num_labels` or `label2id`. Rows are truncated to `max_length`, not dropped. A `-1`
label marks an unlabeled row, and a run refuses one in any single-label split it reads.

```bash
halo launch classification examples/classification/qwen3_5/clf-qwen3.5-9b-mage.yaml -n 8
```

For imbalanced data, set `class_weights`, or `derive_class_weights` on single-label data.

**What to watch.** Rank checkpoints on `accuracy` (`exact_match_accuracy` on multi-label), `f1`, or, on
single-label runs, `mcc`, which holds up under class imbalance.

In the reference, [Reward modeling](../../agent-docs/training-methods/reward-modeling.md) ↗ and
[Classification](../../agent-docs/training-methods/classification.md) ↗ cover every knob, the
vision-language reward path and the head roster.
