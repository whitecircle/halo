# Evaluation

There are two ways to evaluate a run: eval rounds during training, and offline CLIs that drive a served model through an environment. Environment-specific commands are on each environment's page ([Code Contests](environments/tasks/code-contests/evaluation.md), [QA Benchmarks](environments/tasks/qa-benchmarks.md)).

## During training

Eval metrics are prefixed with `eval_`. Eval rounds run without prefetch, and a round waits for its slowest episode. An eval pushes the weights first, regardless of `sync_weights_every_n_steps`, so `outcome/success@N` and best-model selection reflect the weights being evaluated and saved. The next step's push is then skipped as redundant.

`num_generations_eval` sets the eval group size, and `1` gives a fast pass@1 eval. `eval_rollout_batch_size` sets the number of rows, not prompts, per rank in one eval round. See [GRPOConfig](../../reference/configuration-reference.md#trl-trainer-configs) and [AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig) for types and defaults.

- `eval_rollout_batch_size` must be a multiple of `num_generations_eval` and at most `max_concurrent_rollouts`, and it requires `dataloader_drop_last: false`. Violating any of these raises at startup ([`eval_rollout_batch_size`](../../reference/configuration-reference.md#asyncrolloutconfig)). If it is unset, `per_device_eval_batch_size` must hold whole groups instead. Either way, the loss forward is chunked by `per_device_eval_batch_size`.
- Under `reasoning_effort: random` ([Effort levels](reasoning.md#effort-levels)), each problem's level is drawn from its text, here and under the offline `--training_config`, so you can compare checkpoints level for level.
- With `num_generations_eval` above 1 and a solve verdict, `eval_outcome/success@<k>` is the fraction of prompts solved by at least one of their `k` valid samples. `eval_outcome/solve_rate` remains the per-sample mean.

### Padding and round means

Every rank runs the same number of rounds, so a short last round is padded with repeats of the split's first rows. The repeats are never rolled out or counted. Two biases remain:

- TRL's loss-time eval metrics (`eval_entropy`, `eval_clip_ratio/*`, `eval_kl`) count a rank whose final round is all padding as 0.
- Every logged eval metric weighs rounds equally, however full.

For exact means, make `len(split) × num_generations_eval` a multiple of `eval_rollout_batch_size × data_parallel_size`, or, for the rollout metrics, run the split in one round.

## Running an evaluation

Two CLIs drive the training episode loop (`play_episode`, through `halo/environments/rollouts/eval_runner.py`) against an OpenAI-compatible endpoint such as vLLM, SGLang or OpenRouter: `eval_env.py` for generic environments (`halo/entrypoints/generic_env_eval.py`) and `eval_code_contests.py` for code contests (`halo/entrypoints/code_contests_eval.py`). Replies are parsed by the training rollout's own parser (`turn_from_chat_completion`).

```bash
python scripts/environments/inference/eval_env.py --env_type qa_search \
    --dataset basicv8vc/SimpleQA --split test --prompt_field problem \
    --base_url http://localhost:8000/v1 --model <served-name> --num_examples 100
```

| Flag | Default | Effect |
|---|---|---|
| `--dataset` / `--config` / `--split` | — / none / `test` | Hub id, `s3://` URI, local data file (its one split) or `save_to_disk` dir; the LiveCodeBench, ICPC-Eval and HLCE adapters stream a Hub id only. A coding benchmark that ships one split reads its own (HLCE, the ICPC World Finals set: `train`) and refuses any other |
| `--base_url` / `--api_key` / `--model` | local vLLM / `$VLLM_API_KEY`, `$OPENAI_API_KEY`, else a placeholder / — | Endpoint and model name |
| `--training_config <yaml>` | none | Grade under a run's contract ([below](#grading-under-a-training-config)) |
| `--num_examples` / `--num_samples` | 100 (50 coding) / 1 | Rows scored; episodes per row |
| `--success_threshold` | `1.0` | `eval_env.py` only: the reward that counts as solved without an environment solve verdict |
| `--max_workers` | 32 (16 coding) | Concurrent episodes |
| `--max_turns` / `--env_kwargs` | the env's own; coding 15 / `{}` | Turn cap override; JSON merged into the env config, which may not carry an option a flag sets (`max_turns`) |
| `--temperature` / `--top_p` / `--max_tokens` / `--request_timeout` | 0.7 (0.2 coding) / 0.95 / 32768 (coding: [Generation budget](environments/tasks/code-contests/evaluation.md#generation-budget)) / 180 s | Sampling, HTTP timeout |
| `--seed` | none | Seeds every request: request `n` of sample `s` of the eval's `r`-th row sends the first 31 bits of SHA-256 over `seed:r:s:n`, so a k-sample run draws the same samples again where the server's seeding is deterministic (batching can still shift a server's seeded output). SGLang honors a request's seed only under `--enable-deterministic-inference`. Refused beside a `seed` in `HALO_EVAL_EXTRA_BODY` |

Every request also sends `top_k`, `min_p` and `repetition_penalty` (the run's `rollout_*` values under `--training_config`, else off), so a served model's `generation_config.json` never filters the eval. [`HALO_EVAL_EXTRA_BODY`](../../reference/configuration-reference.md#environment-variables) adds an endpoint's own options, such as OpenRouter's provider routing.

A message-list `prompt` is passed to the environment as its last `user` turn, the same way as in training. A row is refused before any episode runs if it has no `user` turn or if that turn has a non-text content part.

### Script-specific flags

`eval_env.py` reads `--prompt_field` and `--answer_field`, passes extra columns through `--context_fields`, buckets by `--group_by` and names examples by `--id_field` (default `id`). It exits before reading any row if a field names no column, though the default answer and id columns may be absent. It also refuses a dataset without the answer field when the environment declares `requires_answer`, as the trainer does.

`eval_code_contests.py` takes `--adapter` instead, which fixes the bucket and id fields per benchmark. It also takes `--language`, `--eval_protocol`, `--reasoning_effort` (`low` / `medium` / `high` / `none`), `--include_examples_only` and, on dated benchmarks, `--start_date`, `--end_date` and `--platform` ([Code Contests evaluation](environments/tasks/code-contests/evaluation.md)). An option with a flag of its own is refused in `--env_kwargs`.

### Grading under a training config

`--training_config <yaml>` parses the YAML with the training script's config classes (`TrainingContract` in `halo/entrypoints/eval_contract.py`). The eval uses the run's `RolloutConfig` (backend, template variables, stop tokens, reasoning cap and episode output budget, sampling, request timeout) and its environment config (rewards, `max_turns`, `environment_kwargs` and `environment_type`). An explicit flag overrides the YAML, which overrides the default.

- It reads stop tokens and the reasoning close with the run's own tokenizer, the `tokenizer_subfolder` of `model_name_or_path` at `model_revision` (`tokenizer-compat` for Qwen4).
- It refuses what the trainer refuses, through the same resolvers, before any episode:
  - a `rollout_stop_tokens` entry the config's tokenizer does not know (`resolve_rollout_stop_token_ids`);
  - under vLLM, a reasoning cap the served model type cannot enforce, as on Mistral 4 (`reject_unenforceable_thinking_budget`);
  - under `rollout_thinking: false`, an environment setting that needs [reasoning](reasoning.md#thinking-off) (`reject_settings_without_thinking`).
- The YAML's dataset keys (`dataset`, `prompt_field`, `answer_field`, `context_fields`) are not read: pass the matching flags.
- A relative path in the YAML, a judge's `context_file` included, resolves against the working directory, so run from the repo root, where `halo launch` runs training.
- The eval doesn't join a process group, so a recipe whose `episode_timeout` needs a raised `DIST_NCCL_TIMEOUT_MINUTES` in training can be evaluated without it.
- To compare a checkpoint with its base, serve each under the same `--served-model-name` and rerun the same command.

### The report

Besides mean reward and aggregate telemetry, the report logs:

| Score | Meaning |
|---|---|
| `success@1` | Each row's first scored sample |
| `success@k` | Any of the row's `--num_samples` succeeded |
| `invalid` | Samples scored 0 with no signal, each carrying `error`: an invalid grade (a grading or sandbox outage, an inconclusive code grade, a failed scorer under `on_error: invalid`, a null `answer`) or a raised episode. Unlike in training, they stay in the means |
| `generation_errors` | Samples whose generation failed for a reason other than the episode's own length ([Failed generations](#failed-generations)) |

Neither success score is a benchmark's mean-over-samples pass@1. Reasoning models need a large `--max_tokens`, or the chain of thought is cut before any answer, and they score 0.

Where the environment reports its own verdict (the flag behind `outcome/solve_rate`), that verdict decides whether a sample counts as solved, whatever its shaped reward.

### Failed generations

The OpenAI client retries transport failures on its own. Training's retry policy (`max_retries` and `retry_base_wait` from `--training_config`, else 3 and 1 s) covers what the client does not: it retries vLLM's `not JSON compliant` 400 and re-issues a generation the engine aborted. A generation that still fails ends the episode:

- **Its own length** (a conversation over the served context, or a turn that outran `--request_timeout` on every client retry): the sample is graded on what it earned, like a miss.
- **Any other cause** (a rejected key, an unknown model or route, a malformed request): the sample is a generation error. `reward` and `success` are null, the sample leaves every score but the telemetry line, and `generation_errors` counts it.

A score left with no sample reads `nan`.

## Output files

`--output_path <path.json>` dumps per-example results: `group`, `id`, and per sample `reward`, `success`, `stats`, `error` or `generation_error` where set, plus any recorded trajectory.

`--save_trajectories <path.jsonl>` records the full run. `--trajectory_dir <folder>`, which cannot be combined with it, writes one file per run, named `<model>__<env_type>__<split>.jsonl`, or for the coding script `<model>__<adapter>__<split>__<language>.jsonl` plus `__<eval_protocol>` (other than `harness`) and any contest selection. Assistant turns are saved without their reasoning unless you pass `--save_reasoning`, which saves it under both `thinking` and `reasoning_content`. The meta line records whether it was kept. If you give either path flag an empty path, or `--save_reasoning` without a path flag, the run stops before its environment is built.

Line 1 is a `meta` record of the run's contract: model, env type, dataset, config, split, effective `max_turns`, `rollout`, `training_config`, `seed`, `system_prompt`, tool schemas, and for coding the adapter, contest `selection`, language, `eval_protocol`, effort and `env_grading`.

Each later line is an `episode` addressed by `index` and `id`: `reward`, `success`, `generation_error`, `stats`, the messages, `reasoning_effort` and `info`.

- `context`, the `_`-prefixed `info` fields (code contests' hidden tests and checker) and assistant chain-of-thought are stripped. Other `info` keys stay, so `exam_qa` keeps `expected_answer`.
- The messages keep their `tool_calls`, so the re-grader can replay them. A call the engine cut stays unrun under `cut_tool_calls`, and the re-grader skips it. Its arguments are decoded the same way training decodes them ([Cut tool calls](monitoring.md#cut-tool-calls)).
- Each assistant turn under a reasoning cap records the run's cap as `thinking_cap`. It is also recorded on SGLang, which does not enforce it ([Thinking-cap metric](reasoning.md#thinking-cap-metric)).
- A turn also records `reasoning_tokens`, the reasoning it sampled, when it was counted under a resolved single-token reasoning close. This needs a vLLM `--training_config` run with a reasoning cap, against a server started with `--return-tokens-as-token-ids`.

## Re-grading recorded trajectories

Only `eval_code_contests.py` dumps carry the meta a re-grade needs, so an `eval_env.py` dump is refused. A wall-clock grade inflates under host load, so a high-concurrency sweep can mark a correct, fast solution TIME-LIMIT-EXCEEDED. Generate in parallel, then re-grade in one bounded process:

```bash
python scripts/environments/inference/regrade_trajectories.py \
    "$HALO_DATA_ROOT/eval/trajectories"/*.jsonl --max_workers 64 --output_path regraded.jsonl
```

It rebuilds each problem's hidden tests by `index` under the meta line's contest `selection`. A refused call or a mislabeled language takes no submission slot, and a repeat of a graded program takes its slot and the earlier grade. Every admitted `submit_solution` is replayed under the recorded `env_grading`, the grading settings the meta line records:

- up to the episode's own submission budget (the rebuilt environment's `max_submissions` for an episode that stamped none);
- stopping at the first failing test, without `max_grading_seconds`.

A file is refused before any grade when:

- an episode's `index` lies past the rebuilt problems: the dataset is not the one the run scored;
- `env_grading` names a field the grading contract does not declare, or holds a value it refuses (an unknown `comparison` or `verdict_detail`, a non-positive time limit).

A `selection` that records no `include_examples_only` is read as including the examples-only problems.

Per file it reports the protocol and, over the `n` episodes with a verdict, `s@1` and `s@2`. `s@1` is the fraction of episodes whose first admitted submission passes every test, and `s@2` the fraction where any submission within the budget does. An episode with a `generation_error` is excluded from `n` and counted in `generation_errors`. Keep `--max_workers` at or below the core count.

## Smoke-testing a config

Point the eval at the training YAML and a few rows before a long run:

```bash
python scripts/environments/inference/eval_env.py --training_config <config>.yaml \
    --dataset <the config's dataset> --model <served-name> \
    --num_examples 5 --max_workers 4 --save_trajectories /tmp/smoke.jsonl
```

It checks what would otherwise cost a whole run to find out: the server's tool-call parser, `rollout_stop_tokens` against the tokenizer (an unresolved name raises), the chat template, the sandbox or judge backend, and the dataset columns.
