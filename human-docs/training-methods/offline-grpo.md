# Offline GRPO

Offline GRPO trains on completions generated and scored elsewhere. You need several completions per prompt,
each with a reward, and nothing is generated during the run. It is the cheapest form of GRPO to operate, as
it needs no inference server and no Ray, and you can re-run the dataset. Use it when scoring is expensive,
already done, or must stay reproducible. To generate as the model learns, use
[Online GRPO (RLVR)](online-grpo.md) or [Async GRPO with Environments](async-grpo-environments.md).

## Data

The dataset has three columns, and **a group is one row**, so put every completion of a prompt in the same row. Two
rows with the same prompt are two groups, and they are normalized separately. A singleton group normalizes to
advantage 0 and trains nothing.

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

`completions` has one message list per completion (usually 4–16), and `rewards` has one float per
completion, in the same order. On a multimodal checkpoint the prompt can also have images, which every
completion of the group shares.

If you don't have a dataset already, you can use
`halo run inference/reward-model/rejection-sample --output_format offline_grpo` to generate candidates against a
served model, score them with a reward model, and write them in this shape. For rows that have completions but no
rewards, you can use
`halo run score-offline-grpo <yaml> --input rows.jsonl --output scored.jsonl --answer_field answer` to score them
with the `rewards` list from the YAML ([GRPO Rewards](rewards.md)). `--answer_field` names the ground-truth column.
Without it, an `accuracy` term is refused before anything is sent, and a judge grades with no reference. The
command does not resume, so a rerun will score every row again
([Offline GRPO scoring](../../agent-docs/training-methods/grpo/rewards/whitecircle.md#offline-grpo) ↗).

## Run

```bash
halo launch grpo/offline examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml -n 8
```

Point the recipe's `dataset:` at your file before launching, since it ships with a placeholder path.
Nothing else has to run, so the families that online RL refuses for weight sync still train here. On
Qwen3.8-Flash-Next, offline GRPO is only CPU-tested. `examples/grpo/offline/` also has GPT-OSS, Gemma
4, Ministral 3, Muse Glimmer, Muse Spark and Nemotron recipes, with the same placeholder. Test a config
with `--max_steps=10 --save_strategy=no` on a slice of your data first.

Context and pipeline parallelism support full fine-tuning on text-only data. Pipeline parallelism also
needs `max_prompt_length` and `max_completion_length` set.

- `advantage_method` converts the group's rewards to advantages. The default, `quantile_norm`, ranks
  them, which is useful when the rewards are discrete or have outliers.
- `loss_type` controls how the loss is averaged over the optimizer step. The default, `dapo`, averages
  over every token in the step. `grpo` averages over completions, giving each one equal weight regardless
  of length. `bnpo` is refused.
- `max_completion_length` is a truncation cap, not a generation budget. If a completion is cut at
  the cap, it trains without a stop token, so set it above what your data contains.
- `kl_beta` above 0 adds a KL anchor to the starting policy, scored once at run start for a full
  fine-tune.
- Keep the learning rate near `5e-6`, because GRPO refines an already-tuned policy.

## What to watch

- `positive/logps_mean` should hold steady or rise, and `negative/logps_mean` fall.
- If `positive/pg_objective_mean` keeps falling through training, the policy has drifted from the
  distribution the data was collected under. Try `kl_beta: 0.05` or a lower learning rate.
- If the loss goes NaN, the cause is probably low-probability tokens on negative-advantage rows. Raise
  `min_log_prob` toward 0 (default `-3.0`) or lower `max_grad_norm` below its `1.0` default.

See the [Offline GRPO reference](../../agent-docs/training-methods/grpo/offline.md) ↗ for every knob,
the advantage formulas and the reference-model rules.
