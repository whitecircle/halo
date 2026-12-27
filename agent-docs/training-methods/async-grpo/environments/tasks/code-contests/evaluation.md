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

- `--adapter` scores raw rows, so you can use any [adapter](datasets.md#adapters) except `hardtests`, whose
  suites are only joined in its prepared pool. `--env_type` is `codeforces` or `code_contests`. If you don't
  specify it, the `environment_type` from the training config is used, or `codeforces` if that is not set.
- The recipe's rollout settings and language list come from `--training_config`. If the policy was trained on
  `[python, cpp]`, it names a language in every call, and `--language python` alone refuses such a call.
- `--eval_protocol` selects the protocol. It defaults to the one in the training config, or to `harness` if
  there is none. The report title and the trajectory meta name the protocol.
- If the training config was written under a different protocol, the pins of the protocol named by the flag
  override its tool budgets, and this is logged. If the config names the same protocol, it raises when it
  contradicts a pin, and so does `--env_kwargs`.
- Grading knobs that do not have a flag are passed through `--env_kwargs` and are recorded in the trajectory
  meta.

### Scoring

`success@1` and `success@k` are bucketed by the adapter's field, which is rating here. Neither is the
mean-over-samples pass@1 of a benchmark
([Running an evaluation](../../../evaluation.md#running-an-evaluation)).

- An episode's problem counts as solved if the last submission that was graded passes every test. Shaping
  never changes this, and the coding CLI does not accept `--success_threshold`.
- Unless you pass `--include_examples_only`, [examples-only problems](datasets.md#examples-only-problems) are
  excluded and their number is logged. The trajectory meta records the flag together with the selection. If
  the adapter does not mark any problems as examples-only, the flag exits before reading any rows.
- `success@1` is the first sample that is scored for each row. The
  [re-grader](../../../evaluation.md#re-grading-recorded-trajectories) scores each episode on its first
  submission (`s@1`) or on any submission within its budget (`s@2`). They only agree on a `leaderboard` run
  with `--num_samples 1`.

## Generation budget

- The default for `--reasoning_effort` is the effort from the training config, with `reasoning_effort: null`
  meaning `none`. If there is no training config, or it does not have that key, the default is `medium`, the
  same as in training.
- The default for `--max_tokens` is the `rollout_max_tokens` from the training config, or 32768 if there is no
  training config or it does not set that key. The reasoning level never changes this.
- If no `--training_config` is passed, no reasoning cap is sent. If the training config sets a cap, the vLLM
  server needs to have a [reasoning parser](../../../reasoning.md#reasoning-cap), otherwise it rejects the
  request.
- To evaluate a non-thinking model, use `--reasoning_effort none` and point at a server that does not have a
  think-tag parser, because the parser would read the whole answer as reasoning. `none` does not turn thinking
  off. It does not set a level, so the request has no `reasoning_effort` and the template uses its own
  default. Qwen3/3.5/3.6 therefore still think, unless the server's `--default-chat-template-kwargs` sets
  `enable_thinking: false`, or you pass a `--training_config` with `rollout_thinking: false`, which sends it
  on every request.
- If you are evaluating a policy that was trained with `rollout_thinking: false`, use the `--training_config`
  of that run. Every request then has `enable_thinking: false`, whatever level you pick with
  `--reasoning_effort` ([Thinking off](../../../reasoning.md#thinking-off)). A server default cannot do this
  for a request that has a level, because vLLM sets `enable_thinking` from that level.
- The eval only treats the server as SGLang if `--training_config` names `rollout_backend: sglang`, in which
  case it also drops the reasoning cap, as training does.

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

- `--start_date` and `--end_date` (`YYYY-MM-DD`) are inclusive, and they compare the `contest_date` of the row
  by calendar day. You may leave each of them open.
- `--platform` takes `atcoder` and `codeforces`. `leetcode` is refused, because its rows are functional and a
  stdin/stdout environment cannot grade them.
- The rows are taken newest release file first. Within a file they come in the order they are stored in, which
  is not newest-first. `--num_examples` (default 50) takes the first problems of the window in that order, and
  `0` scores the whole window.
- If a date is in any other format, the start is after the end, the platform is unknown, or you use a window
  or platform filter on any adapter but `livecodebench`, the command exits before it reads a row. Under a
  window, a row without a parsable `contest_date` raises.

The selection is recorded in the trajectory meta
([re-grading](../../../evaluation.md#re-grading-recorded-trajectories)).
