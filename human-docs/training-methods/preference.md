# Preference Tuning

SMPO, DPO and KTO all train on human or model judgments of which answer is better. SMPO and DPO use
`chosen`/`rejected` pairs, while KTO uses unpaired thumbs-up and thumbs-down labels. All three train the policy
itself. If you want a scorer to reuse later, train a [reward model](reward-and-classification.md) on the same
pairs instead.

## Which one

- **SMPO** doesn't need a reference model, so you only have to fit one model in memory instead of two.
  Its margin loss is exactly zero once a pair is far enough apart, and it comes with a built-in SFT
  anchor to keep generation quality from drifting. Start here unless you have a reason not to.
- **DPO** keeps the policy close to a frozen reference through a KL term. Use it if you want to stay
  close to a specific checkpoint and have the memory for the second model.
- **KTO** takes one completion per row with a boolean label. Use it if you never collected pairs.

## Data

SMPO and DPO read the same three columns, each a message list. `prompt` is the conversation up to the
point where the two answers diverge:

```jsonl
{"prompt": [{"role": "user", "content": "Capital of France?"}], "chosen": [{"role": "assistant", "content": "Paris."}], "rejected": [{"role": "assistant", "content": "It is in Europe."}]}
```

KTO reads one completion and a label, renamed with `completion_field` and `label_field`:

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completion": [{"role": "assistant", "content": "4"}], "label": true}
```

KTO also trains on text `chosen`/`rejected` pairs, splitting each pair into a desirable and an undesirable
row. Image rows must already be unpaired.

Only SMPO splits `max_length` between prompt and completion. DPO and KTO truncate prompt and completion together, so
filter out over-long prompts from the dataset
([Sequence length](../../agent-docs/reference/configuration-reference.md#sequence-length-caps-vs-generation-budgets) ↗).

## Run

```bash
halo launch smpo examples/preference/qwen3_5/smpo-qwen3.5-9b-tulu3-prefmix.yaml -n 8
halo launch dpo  examples/preference/qwen3_5/dpo-qwen3.5-9b-tulu3-prefmix.yaml -n 8
halo launch kto  examples/preference/qwen3_5/kto-qwen3.5-9b-kto-mix-14k.yaml -n 8
```

The three recipes above are for dense models. The MoE recipes are in `examples/preference/gptoss/`, `examples/preference/gemma4/` and `examples/preference/nemotron_h/` and run expert parallelism. SMPO is the only one of the three methods that also supports context parallelism.

All three support pipeline parallelism, but there DPO and KTO need precomputed reference log-probs. KTO is limited further under pipeline parallelism: it only supports `loss_type: apo_zero_unpaired`, text-only, and the `ref_logps` column has to be in the dataset already ([Supported matrix](../supported-matrix.md#training-methods)).

- **SMPO**: `target_margin` is the log-probability gap you want a pair to reach, and `chosen_sft_ratio`
  controls how the anchor is split between the chosen and rejected sides.
- **DPO** keeps a reference model next to the policy. With `use_peft: true`, this is the base model with the
  adapter turned off. Otherwise it is a second full model that is not sharded, one copy on every rank. If you
  are using expert or tensor parallelism, set `precompute_ref_log_probs: true` to score the reference once,
  before step 1. KTO has the same rules.
- **KTO**: the `kto` loss requires `per_device_train_batch_size` to be at least 2, since it derives the KL
  term for each row from the other rows in the batch. If your labels are imbalanced, set `desirable_weight`
  and `undesirable_weight` to the inverse of the label ratio.

## What to watch

- `rewards/accuracies` (DPO and SMPO) is the share of pairs scored in the right order. Chance is
  0.5, and the share should go up early. `rewards/margins` is the difference between the two scores,
  and it should go up as the pairs separate.
- If `logps/chosen` and `logps/rejected` fall together, the model is making both answers less likely,
  which hurts generation. Try a lower learning rate or more anchoring, e.g. a higher `chosen_sft_ratio`
  on SMPO or `loss_type: [sigmoid, sft]` on DPO.
- A NaN loss on SMPO usually means the log-prob clips (`min_log_prob`, `lower_clip_percentile`) were
  turned off.

For every knob and loss type, and for how to resume a precompute run, see the reference pages for
[SMPO](../../agent-docs/training-methods/preference/smpo.md) ↗,
[DPO](../../agent-docs/training-methods/preference/dpo.md) ↗ and
[KTO](../../agent-docs/training-methods/preference/kto.md) ↗.
