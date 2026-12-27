# Evaluation

There are two ways to evaluate a run: eval rounds during training, and offline CLIs that drive a served model through an environment. Environment-specific commands are on each environment's page ([Code Contests](environments/tasks/code-contests/evaluation.md), [QA Benchmarks](environments/tasks/qa-benchmarks.md)).

## During training

Eval metrics are prefixed with `eval_`. Eval rounds run without prefetch, and a round waits for its slowest episode.

An eval starts by pushing the weights, regardless of `sync_weights_every_n_steps`, so that `outcome/success@N` and best-model selection reflect the weights being evaluated and saved. The push of the next step is then skipped as redundant.

`num_generations_eval` sets the eval group size, and setting it to `1` gives you a fast pass@1 eval. `eval_rollout_batch_size` sets the number of rows per rank in one eval round, which is not the number of prompts. For types and defaults, see [GRPOConfig](../../reference/configuration-reference.md#trl-trainer-configs) and [AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig).

- `eval_rollout_batch_size` must be a multiple of `num_generations_eval` and at most `max_concurrent_rollouts`, and it requires `dataloader_drop_last: false`. Violating any of these raises at startup ([`eval_rollout_batch_size`](../../reference/configuration-reference.md#asyncrolloutconfig)). If it is unset, `per_device_eval_batch_size` must hold whole groups instead. Either way, the loss forward is chunked by `per_device_eval_batch_size`.
- Under `reasoning_effort: random` ([Effort levels](reasoning.md#effort-levels)), each problem's level is drawn from its text, here and under the offline `--training_config`, so you can compare checkpoints level for level.
- With `num_generations_eval` above 1 and a solve verdict, `eval_outcome/success@<k>` is the fraction of prompts solved by at least one of their `k` valid samples. `eval_outcome/solve_rate` remains the per-sample mean.

### Padding and round means

Every rank runs the same number of rounds, so when the last round would be short, it is padded with repeats of the first rows in the split. The padding is never rolled out and never counted. There are still two biases:

- For TRL's loss-time eval metrics (`eval_entropy`, `eval_clip_ratio/*`, `eval_kl`), a rank whose final round is all padding counts as 0.
- Every logged eval metric weights rounds equally, without regard to how full each round is.

If you want exact means, `len(split) × num_generations_eval` has to be a multiple of `eval_rollout_batch_size × data_parallel_size`. For the rollout metrics, you can also run the split in a single round.

## Running an evaluation

Two CLIs run the training episode loop (`play_episode`, through `halo/environments/rollouts/eval_runner.py`) against an OpenAI-compatible endpoint, such as vLLM, SGLang or OpenRouter.

`eval_env.py` (`halo/entrypoints/generic_env_eval.py`) is for generic environments, and `eval_code_contests.py` (`halo/entrypoints/code_contests_eval.py`) is for code contests. Replies are parsed with the same parser as the training rollouts (`turn_from_chat_completion`).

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

Every request also carries `top_k`, `min_p` and `repetition_penalty`. Those come from the run's `rollout_*` values under `--training_config`, and are off without it. That way the `generation_config.json` of the served model never filters the eval. You can add an endpoint's own options with [`HALO_EVAL_EXTRA_BODY`](../../reference/configuration-reference.md#environment-variables), such as OpenRouter's provider routing.

A message-list `prompt` is passed to the environment as its last `user` turn, the same way it is done in training. A row that does not have a `user` turn, or that has a non-text content part in that turn, is refused before any episode runs.

### Script-specific flags

`eval_env.py` reads `--prompt_field` and `--answer_field`, passes extra columns through `--context_fields`, buckets by `--group_by` and names examples by `--id_field` (default `id`). It exits before reading any row if a field names no column, though the default answer and id columns may be absent. It also refuses a dataset without the answer field when the environment declares `requires_answer`, as the trainer does.

`eval_code_contests.py` takes `--adapter` instead, which fixes the bucket and id fields per benchmark. It also takes `--language`, `--eval_protocol`, `--reasoning_effort` (`low` / `medium` / `high` / `none`), `--include_examples_only` and, on dated benchmarks, `--start_date`, `--end_date` and `--platform` ([Code Contests evaluation](environments/tasks/code-contests/evaluation.md)). An option with a flag of its own is refused in `--env_kwargs`.

### Grading under a training config

`--training_config <yaml>` parses the YAML with the config classes the training script uses (`TrainingContract` in `halo/entrypoints/eval_contract.py`). It carries over the run's `RolloutConfig` (backend, template variables, stop tokens, reasoning cap and episode output budget, sampling, request timeout) and its environment config (rewards, `max_turns`, `environment_kwargs` and `environment_type`). You can override the YAML with an explicit flag, and the YAML overrides the default.

- It reads the stop tokens and the reasoning close with the tokenizer that the run uses, which is the `tokenizer_subfolder` of `model_name_or_path`, at `model_revision` (`tokenizer-compat` for Qwen4).
- It refuses the same things the trainer refuses, using the same resolvers, before any episode starts:
  - A `rollout_stop_tokens` entry that the config's tokenizer does not know (`resolve_rollout_stop_token_ids`)
  - Under vLLM, a reasoning cap that the served model type cannot enforce, as on Mistral 4 (`reject_unenforceable_thinking_budget`)
  - Under `rollout_thinking: false`, an environment setting that requires [reasoning](reasoning.md#thinking-off) (`reject_settings_without_thinking`)
- It does not read the dataset keys of the YAML (`dataset`, `prompt_field`, `answer_field`, `context_fields`). You need to pass the matching flags.
- Any relative path in the YAML, including the `context_file` of a judge, is relative to the working directory, so run from the root of the repository, which is where `halo launch` runs training.
- It does not join a process group, so if a recipe needs a raised `DIST_NCCL_TIMEOUT_MINUTES` for its `episode_timeout` in training, you can evaluate it without that.
- If you are comparing a checkpoint to its base, serve each under the same `--served-model-name`, and rerun the same command.

### The report

Besides mean reward and aggregate telemetry, the report logs:

| Score | Meaning |
|---|---|
| `success@1` | Each row's first scored sample |
| `success@k` | Any of the row's `--num_samples` succeeded |
| `invalid` | Samples scored 0 with no signal, each carrying `error`: an invalid grade (a grading or sandbox outage, an inconclusive code grade, a failed scorer under `on_error: invalid`, a null `answer`) or a raised episode. Unlike in training, they stay in the means |
| `generation_errors` | Samples whose generation failed for a reason other than the episode's own length ([Failed generations](#failed-generations)) |

The two success scores are not the same as the mean-over-samples pass@1 of a benchmark. Reasoning models need a large `--max_tokens`, otherwise the chain of thought is cut off before any answer is produced, and they score 0.

If the environment reports its own verdict (the flag behind `outcome/solve_rate`), that is what is used to decide if a sample counts as solved, whatever its shaped reward is.

### Failed generations

The OpenAI client already retries transport failures by itself. The retry policy from training (`max_retries` and `retry_base_wait` from `--training_config`, else 3 and 1 s) covers what the client does not. It retries vLLM's `not JSON compliant` 400, and it re-issues a generation that the engine aborted. If a generation still fails, the episode ends:

- **Its own length** (a conversation over the served context, or a turn that outran `--request_timeout` on every client retry): the sample is graded on what it earned, like a miss.
- **Any other cause** (a rejected key, an unknown model or route, a malformed request): the sample is a generation error. `reward` and `success` are null, the sample is excluded from every score except the telemetry line, and `generation_errors` counts it.

A score left with no sample reads `nan`.

## Output files

`--output_path <path.json>` writes the per-example results. Each has a `group` and `id`, and per sample a `reward`, `success`, `stats`, and `error` or `generation_error` if set, plus the trajectory if one was recorded.

`--save_trajectories <path.jsonl>` records the full run. `--trajectory_dir <folder>`, which can't be used together with it, writes one file per run, named `<model>__<env_type>__<split>.jsonl`, or for the coding script `<model>__<adapter>__<split>__<language>.jsonl` plus `__<eval_protocol>` (unless it is `harness`) and any contest selection.

Assistant turns are saved without their reasoning by default. Pass `--save_reasoning` to save it under both `thinking` and `reasoning_content`. The meta line says whether it was kept. If you give either path flag an empty path, or `--save_reasoning` without a path flag, the run stops before its environment is built.

Line 1 is a `meta` record of the run's contract: model, env type, dataset, config, split, effective `max_turns`, `rollout`, `training_config`, `seed`, `system_prompt`, tool schemas, and for coding the adapter, contest `selection`, language, `eval_protocol`, effort and `env_grading`.

Each later line is an `episode` addressed by `index` and `id`: `reward`, `success`, `generation_error`, `stats`, the messages, `reasoning_effort` and `info`.

- `context`, the `_`-prefixed `info` fields (code contests' hidden tests and checker) and assistant chain-of-thought are stripped. Other `info` keys stay, so `exam_qa` keeps `expected_answer`.
- The messages keep their `tool_calls`, so the re-grader can replay them. A call the engine cut stays unrun under `cut_tool_calls`, and the re-grader skips it. Its arguments are decoded the same way training decodes them ([Cut tool calls](monitoring.md#cut-tool-calls)).
- Each assistant turn under a reasoning cap records the run's cap as `thinking_cap`. It is also recorded on SGLang, which does not enforce it ([Thinking-cap metric](reasoning.md#thinking-cap-metric)).
- A turn also records `reasoning_tokens`, the reasoning it sampled, when it was counted under a resolved single-token reasoning close. This needs a vLLM `--training_config` run with a reasoning cap, against a server started with `--return-tokens-as-token-ids`.

## Re-grading recorded trajectories

Only `eval_code_contests.py` dumps carry the meta that a re-grade needs, so an `eval_env.py` dump is refused.

A wall-clock grade is inflated by load on the host, so a high-concurrency sweep can cause a TIME-LIMIT-EXCEEDED for a correct, fast solution. Generate in parallel, and then re-grade in a single process with bounded concurrency:

```bash
python scripts/environments/inference/regrade_trajectories.py \
    "$HALO_DATA_ROOT/eval/trajectories"/*.jsonl --max_workers 64 --output_path regraded.jsonl
```

It rebuilds the hidden tests of each problem by `index` under the contest `selection` in the meta line. A refused call or a mislabeled language does not take a submission slot. A repeat of a program that has already been graded does, and it gets the earlier grade. Every `submit_solution` that was admitted is replayed under the recorded `env_grading`, which is the grading settings on the meta line:

- up to the submission budget of the episode itself (or the rebuilt environment's `max_submissions` if the episode did not stamp one);
- stopping at the first failing test, without `max_grading_seconds`.

A file is refused before any grading happens if either of these is true:

- The `index` of an episode is out of range for the rebuilt problems, meaning that this is not the dataset that the run scored.
- The `env_grading` in the file names a field that is not declared in the grading contract, or has a value that the contract refuses (an unknown `comparison` or `verdict_detail`, or a non-positive time limit).

If a `selection` does not record `include_examples_only`, it is read as including the examples-only problems.

For each file, the tool reports the protocol and, over the `n` episodes that have a verdict, `s@1` and `s@2`. `s@1` is the fraction of episodes in which the first admitted submission passes every test, and `s@2` is the fraction in which any submission within the budget does. Episodes with a `generation_error` are excluded from `n` and counted in `generation_errors`. Keep `--max_workers` at or below the number of cores.

## Smoke-testing a config

Before a long run, point the eval at the training YAML with a few rows:

```bash
python scripts/environments/inference/eval_env.py --training_config <config>.yaml \
    --dataset <the config's dataset> --model <served-name> \
    --num_examples 5 --max_workers 4 --save_trajectories /tmp/smoke.jsonl
```

This catches the mistakes that would otherwise cost a full run to find. It checks the tool-call parser that the server uses, `rollout_stop_tokens` against the tokenizer (an unresolved name raises), the chat template, the sandbox or judge backend, and the dataset columns.
