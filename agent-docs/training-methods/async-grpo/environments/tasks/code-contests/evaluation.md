# Evaluation

Use `scripts/environments/inference/eval_code_contests.py` to score a served model on this environment. See
[Evaluation](../../../evaluation.md) for flags, output files and re-grading that apply to every environment.

## Evaluation protocols

`eval_protocol` names the contract a run is scored under:

| Protocol | Pins | Measures |
|---|---|---|
| `harness` (default) | Nothing: the configured budgets stand | The agentic loop the recipes train: attempts-until-accept within the budget |
| `leaderboard` | `max_submissions: 1`, `max_test_calls: 0` | One graded program per sample, scratchpad closed. The prompt, tool-call format and grader stay this environment's, so its numbers are not a benchmark's published ones |

- A configured value that contradicts a pin raises at construction. An effort profile's tool budgets are
  validated and then give way to the pins (logged).
- Under `leaderboard`, the model only learns that the scratchpad is closed from the tool's reply,
  via a [budget-0 call](tools.md#refused-calls), which is not a refusal.

## Running an evaluation

```bash
python scripts/environments/inference/eval_code_contests.py --adapter codeforces \
    --dataset open-r1/codeforces --config verifiable --split test \
    --training_config examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-full-ep1-stage1-codeforces.yaml \
    --base_url http://localhost:8000/v1 --model <served-name> \
    --num_examples 100 --num_samples 4 --reasoning_effort high
```

- `--adapter` scores raw rows, so it accepts every [adapter](datasets.md#adapters) except `hardtests`, whose suites
  join only in its prepared pool. `--env_type` is `codeforces` or `code_contests`. If you omit it, the training
  config's `environment_type` is used, or `codeforces` if that is not set.
- `--training_config` supplies the recipe's rollout settings and language list. A policy trained on
  `[python, cpp]` names a language in every call, which `--language python` alone refuses.
- `--eval_protocol` selects the protocol, defaulting to the one in the training config, or `harness` if there is none.
  The report title and trajectory meta name it.
- If the training config was written under a different protocol, its tool budgets give way to the pins of the
  protocol named by the flag (logged). If the config names the same protocol, it raises if it contradicts a pin,
  and so does `--env_kwargs`.
- Grading knobs with no flag go through `--env_kwargs` and are recorded in the trajectory meta.

### Scoring

`success@1` and `success@k` are bucketed by the adapter's field (rating here). Neither is a benchmark's
mean-over-samples pass@1 ([Running an evaluation](../../../evaluation.md#running-an-evaluation)).

- A problem counts as solved when the episode's last graded submission passes every test. Shaping never changes
  this, and the coding CLI does not accept `--success_threshold`.
- [Examples-only problems](datasets.md#examples-only-problems) are left out, and the count is logged, unless you
  pass `--include_examples_only`. The trajectory meta records the flag with the selection. If the adapter marks
  no examples-only problems, the flag exits before reading any rows.
- `success@1` is the first scored sample of each row. The
  [re-grader](../../../evaluation.md#re-grading-recorded-trajectories) scores each episode on its first submission
  (`s@1`) or any within its budget (`s@2`). They only agree on a `leaderboard` run with `--num_samples 1`.

## Generation budget

- `--reasoning_effort` defaults to the training config's effort, with `reasoning_effort: null` meaning
  `none`. With no config, or one without the key, it falls back to `medium`, matching training.
- `--max_tokens` defaults to the training config's `rollout_max_tokens`, or 32768 if there isn't one. The
  reasoning level never changes this.
- Without `--training_config`, no reasoning cap is sent. If the training config sets a cap, the vLLM
  server needs a [reasoning parser](../../../reasoning.md#reasoning-cap), otherwise it rejects the
  request.
- Evaluate a non-thinking model with `--reasoning_effort none`, on a server without a think-tag parser, which
  would read its whole answer as reasoning. `none` does not turn thinking off. It sets no level, so the request
  has no `reasoning_effort` and the template uses its own default. Qwen3/3.5/3.6 therefore still think unless the
  server's `--default-chat-template-kwargs` sets `enable_thinking: false` or you pass a `--training_config` with
  `rollout_thinking: false`, which sends it on every request.
- Evaluate a policy trained with `rollout_thinking: false` under that run's `--training_config`, so that every
  request carries `enable_thinking: false`, at whatever level `--reasoning_effort` picks
  ([Thinking off](../../../reasoning.md#thinking-off)). A server default cannot switch thinking off for a request
  that carries a level, because vLLM sets `enable_thinking` from that level.
- The eval treats the server as SGLang only when `--training_config` names `rollout_backend: sglang`, and then
  drops the reasoning cap as training does.

## LiveCodeBench window

A LiveCodeBench release is cumulative (every problem since May 2023), so score a window after the model's
training cutoff:

```bash
python scripts/environments/inference/eval_code_contests.py --adapter livecodebench \
    --dataset livecodebench/code_generation_lite --config release_v6 \
    --start_date 2025-01-01 --end_date 2025-04-30 --platform atcoder,codeforces \
    --eval_protocol leaderboard --base_url http://localhost:8000/v1 --model <served-name> \
    --num_examples 0 --num_samples 4
```

- `--start_date` / `--end_date` (`YYYY-MM-DD`) are inclusive, compare the row's `contest_date` by calendar day,
  and may each stay open.
- `--platform` takes `atcoder` and `codeforces`. `leetcode` is refused: its rows are functional, which a
  stdin/stdout environment cannot grade.
- Rows come newest release file first, and each file is in its stored order, which is not newest-first.
  `--num_examples` (default 50) takes the first problems of the window in that order, and `0` scores the whole
  window.
- A date in any other format, a start after the end, an unknown platform, or a window or platform filter on any
  adapter but `livecodebench` exits before a row is read. A row without a parsable `contest_date` raises under a
  window.

The selection is recorded in the trajectory meta
([re-grading](../../../evaluation.md#re-grading-recorded-trajectories)).
