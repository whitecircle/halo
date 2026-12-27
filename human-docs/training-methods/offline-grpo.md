# Offline GRPO

Offline GRPO trains on completions that are generated and scored elsewhere. You need to have several
completions per prompt, each with a reward. No completions are generated as part of the run.

Use offline GRPO when the scoring is expensive, already done, or must stay reproducible. It is the cheapest
form of GRPO to operate, because you don't need an inference server or Ray, and you can re-run it on the
same dataset.

If you want to generate completions as the model learns, use [Online GRPO (RLVR)](online-grpo.md) or
[Async GRPO with Environments](async-grpo-environments.md).

## Data

The dataset has three columns, and **a group is one row**, so put all the completions of the same prompt in
the same row. Two rows with the same prompt are two different groups, which are then normalized separately. A
singleton group normalizes to an advantage of 0, so it doesn't train anything.

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

Each row is one prompt, with a list of `completions` for that prompt, usually 4–16. Every completion is a list
of messages. You also have a list of `rewards` with one float per completion, in the same order. If you have a
multimodal checkpoint, the prompt can also have images, which are shared by every completion in the group.

If you don't have a dataset yet, you can use
`halo run inference/reward-model/rejection-sample --output_format offline_grpo` to generate candidates against
a served model, score them with a reward model, and write them in this format.

If you have a dataset that has completions but no rewards, you can use
`halo run score-offline-grpo <yaml> --input rows.jsonl --output scored.jsonl --answer_field answer` to score
the rows with the `rewards` list from the YAML ([GRPO Rewards](rewards.md)). The `--answer_field` option names
the column that contains the ground truth. Without it, an `accuracy` term is refused before anything is sent,
and a judge grades with no reference. The command doesn't resume, so if you run it again it scores every row
again ([Offline GRPO scoring](../../agent-docs/training-methods/grpo/rewards/whitecircle.md#offline-grpo) ↗).

## Run

```bash
halo launch grpo/offline examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml -n 8
```

Before you launch, point the `dataset:` in the recipe at your file, because it ships with a placeholder
path. Nothing else has to run, so you can still train the model families that online RL refuses for
weight sync. On Qwen3.8-Flash-Next, offline GRPO is only CPU-tested.

In `examples/grpo/offline/` you'll also find recipes for GPT-OSS, Gemma 4, Ministral 3, Muse Glimmer,
Muse Spark and Nemotron, with the same placeholder. Test a config with
`--max_steps=10 --save_strategy=no` on a slice of your data first.

Context and pipeline parallelism support full fine-tuning on text-only data. Pipeline parallelism also
requires you to set `max_prompt_length` and `max_completion_length`.

- `advantage_method` turns the rewards of the group into advantages. The default is `quantile_norm`,
  which ranks them. This is useful when the rewards are discrete, or when there are outliers.
- `loss_type` controls how the loss is averaged over the optimizer step. The default is `dapo`, which
  averages over all the tokens in the step. `grpo` instead averages over completions, so each completion
  is weighted equally regardless of its length. `bnpo` is refused.
- `max_completion_length` is a truncation limit, not a generation limit. If a completion is truncated at
  this limit, it is trained on without a stop token, so set the limit higher than anything you have in
  your data.
- `kl_beta`, if higher than 0, adds a KL anchor to the starting policy. It is scored once at the start of
  the run for a full fine-tune.
- Keep the learning rate close to `5e-6`, because GRPO is meant to refine an already-tuned policy.

## What to watch

- `positive/logps_mean` should stay level or increase, and `negative/logps_mean` should decrease.
- If you see `positive/pg_objective_mean` going down all through training, the policy has moved away
  from the distribution used to collect the data. You can try `kl_beta: 0.05` or a lower learning
  rate.
- If the loss goes NaN, it is probably because of low-probability tokens on rows with negative
  advantages. You can try raising `min_log_prob` toward 0 (default `-3.0`) or lowering `max_grad_norm`
  below the default of `1.0`.

See the [Offline GRPO reference](../../agent-docs/training-methods/grpo/offline.md) ↗ for every knob,
the advantage formulas and the reference-model rules.
