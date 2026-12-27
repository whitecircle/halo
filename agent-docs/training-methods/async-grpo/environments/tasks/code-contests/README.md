# Code Contests Environment

`CodeContestsEnvironment` (`halo/environments/tasks/coding/code_contests.py`) trains a model on competitive
programming. The model tries a solution in a scratchpad tool and submits it with `submit_solution`, which runs it
against the hidden tests in a [sandbox](../../sandbox.md). The reward's `environment` term is 1 if the submission
passes every hidden test and 0 otherwise.

Two registry names share the class: `code_contests` (`output_comparison: exact`) and `codeforces` (token
comparison). The environment uses native tool calls, so the server needs a
[tool-call parser](../../../episodes.md#tool-calls) for the model family.

Recipes are in `examples/grpo/environmental/<family>/<backend>/`, and the canonical one is
`examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml`.

## Configuration

```yaml
environment_type: codeforces
max_turns: 16
environment_kwargs:
  language: python           # or cpp / c, or a list ([python, cpp])
  timeout_per_test: 5
  max_grading_seconds: 150
  reasoning_effort: random
  reasoning_effort_profiles:   # reasoning_budget: an episode's free reasoning tokens; reasoning_price: per 1,000 past it
    low: {reasoning_budget: 40000, reasoning_price: 0.008, max_submissions: 1, max_test_calls: 2}
    medium: {reasoning_budget: 50000, reasoning_price: 0.006, max_submissions: 2, max_test_calls: 4}
    high: {reasoning_budget: 60000, reasoning_price: 0.004, max_submissions: 3, max_test_calls: 6}
rewards:
  - source: environment
  - source: judge            # the audit veto
    name: audit
    checks: environment      # the environment's rubric: Reward → Audit judge
```

| Knob | Default | Effect |
|---|---|---|
| [`language`](tools.md#languages) | `python` | `python`, `cpp`, `c`, or a list the model picks from |
| [`output_comparison`](grading.md#comparison) | `exact` (`tokens` under `codeforces`) | `exact`: trimmed equality, `\r\n` and `\r` read as `\n`. `tokens`: whitespace-token equality |
| [`verdict_detail`](grading.md#verdict-detail) | `outcome` | `outcome`: a failed test's verdict class alone. `full`: adds outputs, exit status and stderr |
| [`timeout_per_test`](grading.md#time-limits) | 15 s | Per-test cap when the problem declares none; the interpreted-language floor |
| `max_time_limit` | 15 s | Clamp on every per-test limit; below `timeout_per_test` it is refused |
| `compiled_time_limit_scale` | `1.0` | Multiplies a compiled language's limit |
| [`max_grading_seconds`](grading.md#grading-budget) | `None` | Wall-clock budget for one grade |
| `max_output_size` | 1,000,000 | Stdout characters, at least 1. Over-cap stdout is OUTPUT LIMIT EXCEEDED, not truncated. A test's cap rises to 4× its expected output |
| `stop_on_first_failure` | `false` | Stop at the first failing test. The grade is unchanged; `outcome/test_pass_frac` becomes a lower bound |
| `max_submissions` / `max_test_calls` | 2 / 5 | Per-episode tool budgets, set here (not in `tool_budgets`, which raises) and overridable per effort level. These are the values to tune, with `max_turns` (15) as a backstop |
| [`eval_protocol`](evaluation.md#evaluation-protocols) | `harness` | `leaderboard` pins both tool budgets |
| [`notes`](tools.md#notes) | `false` | `true` adds the notes harness, with the reasoning step on or off |

`timeout_per_test`, `max_time_limit` and `compiled_time_limit_scale` must be finite and above 0, or construction
raises. A non-positive `max_grading_seconds` raises there too.

`sandbox_backend` and `sandbox_url` select the [sandbox](../../sandbox.md#choosing-a-backend) that both tools
and the grader run on. A backend that does not confine the program, including `local`, warns.

## Reasoning effort

`reasoning_effort` is `medium` here by default. The class itself does not set any per-level defaults. The
`reasoning_budget` and `reasoning_price` of a profile are the
[reasoning length terms](../../../reasoning.md#reasoning-length-reward), and the chat template only states the
level ([Effort templates](../../../reasoning.md#effort-templates)).

Two profile keys allow more iteration, as well as more reasoning, at a higher level. `max_submissions` (int
≥ 1) limits the number of graded `submit_solution` calls. `max_test_calls` (int ≥ 0) limits the number of
scratchpad runs.

- Both are bound at reset and enforced on each call. If the level is undetermined at reset, the
  constructor's budgets are kept. A value below its minimum raises at construction.
- Neither is stated to the model. A call past its budget is [refused](tools.md#refused-calls).

## Shipped recipes

The table below gives the economy that the thinking recipes share, which is their prices and limits. The
no-thinking curriculum, described after the table, uses the same economy except where it says otherwise. A CPU
test pins both ([Economy invariants](reward.md#economy-invariants)).

By "curriculum recipes", the table means the three thinking Qwen3.6 vLLM stages,
`qwen3.6-35b-a3b-code-contests-full-ep1-stage{1-codeforces,2-hard,3-extra-hard}.yaml`.

| Setting | Value |
|---|---|
| [`reasoning_budget` / `reasoning_price`](../../../reasoning.md#reasoning-length-reward) | low 40000 / 0.008, medium 50000 / 0.006, high 60000 / 0.004 per 1,000 tokens past the budget; budgets 100000 / 135000 / 170000 in stage 3 |
| [`reasoning_price_cap` / `reasoning_floor`](../../../reasoning.md#sizing) | 0.28 / 0.25 |
| [`max_submissions` / `max_test_calls`](#reasoning-effort) | low 1 / 2, medium 2 / 4, high 3 / 6; curriculum 1 / 6, 2 / 8, 3 / 8 |
| [`max_turns`](../../../episodes.md#trajectory-length) | 16; 18 in the curriculum recipes |
| [`rollout_max_tokens`](../../../episodes.md#trajectory-length) | 30000 per turn; 38192 in the curriculum recipes |
| [`rollout_max_answer_tokens`](../../../reasoning.md#answer-room) | 8192 on vLLM, so the engine closes a turn's reasoning at 21,808 tokens (30,000 in the curriculum recipes); unset on SGLang |
| [`rollout_max_episode_tokens`](../../../episodes.md#episode-output-budget) | 131072 over all turns; 128000 on gpt-oss, so the prompt and tool schema fit its 131072 window; 160000 in the curriculum recipes, 200000 in stage 3 |
| [`rollout_stop_tokens`](../../../episodes.md#tool-calls) | `<\|im_start\|>` on the Qwen3.6 vLLM recipes, so a model past a forced close cannot open a chat turn whose `<think>` restarts the reasoning cap; `<\|call\|>` on the gpt-oss recipes (the harmony tool-call terminator) |
| [`judge` term `audit`](reward.md#audit-judge) | `openai/gpt-6-luna`, `view: full`, `max_view_chars: 900000`, nine checks (six vetoes; eleven under [notes](tools.md#notes), `false_record` logged and `unexplained_program` 0.2), `weight: -0.7` (−0.9 under notes), `on_error: invalid` |
| [Shaping](reward.md#reward-ladder) (`environment_kwargs`) | `submission_reward` 0.1, `resubmission_penalty` 0.2, `no_tool_use_penalty` 0.2, `turn_overflow_penalty` 0.35, `length_cutoff_penalty` 0.08 with `max_length_cutoff_recoveries: 2`, `tool_error_penalty` 0.05 |
| [`language`](tools.md#languages) | `python`; `[python, cpp]` in the curriculum recipes |

The no-thinking curriculum,
`qwen3.6-35b-a3b-code-contests-notes-no-thinking-full-ep1-stage{1-codeforces,2-hard,3-extra-hard}.yaml`, runs
the same stages, but with [`rollout_thinking: false`](../../../reasoning.md#thinking-off) and the
[notes harness](tools.md#notes), starting from a [notes SFT checkpoint](#notes-sft-checkpoint).

The profiles have no length terms at all: no floor, no price cap and no answer room. They keep only
`max_submissions` and `max_test_calls`. `rollout_max_tokens` is 16384 and `rollout_max_episode_tokens` is
98304, and all of it is visible output. The [audit judge](reward.md#audit-judge) is given
`notes-no-thinking.txt` as its context.

The shaping and check prices are the same as in the thinking curriculum, except that `resubmission_penalty` is
0.1 and the judge's is −0.9 over 9 units, to which `unexplained_program` adds 2. A failure there has no free
stop, so using up every submission left must cost less than running out
([Economy invariants](reward.md#economy-invariants)).

`qwen3.6-35b-a3b-code-contests-notes-full-ep1-codeforces.yaml` starts from the base and runs the notes harness
on the stage-1 pool, with the reasoning step on. It has the thinking curriculum's caps and length terms, but
uses the notes recipes' `resubmission_penalty` of 0.1, so one more failed submission costs 0.2. The
`reasoning_floor` (0.15) and `reasoning_price_cap` (0.18) stay under that, and as the cap comes down, the
per-level prices drop to 0.005, 0.004 and 0.003 per 1,000 tokens.

`carry_reasoning` is left off, so no turn can see the reasoning from an earlier turn, and the notes carry what
the later turns need. Past turns are rendered without the empty think block (`preserve_thinking: false`,
[RL chat template](../../../../../models/qwen3_5.md#rl-chat-template)). The judge gets `notes-thinking.txt` as
its context.

`qwen3.8-27b-code-contests-notes-full-ep1-codeforces.yaml` uses the same economy as the 35B recipe, but on the
dense Qwen3.8-27B, with its own [effort template](../../../reasoning.md#effort-templates) and its own sizing.
Each rank's 48 train rows are run 16 at a time, because it sets `max_concurrent_rollouts: 16`, while the 35B
recipe sets 96 and runs them at once. The eval round has 16 rows per rank. The packing bins hold 32,768
tokens, and the `request_timeout` is 2000. The `episode_timeout` and the watchdog it needs are in
[Shipped recipes](../../../setup.md#shipped-recipes).

All notes recipes set `stop_on_first_failure: true`. Otherwise, a wrong program would be graded to the end,
which would use up the [grading budget](grading.md#grading-budget) on tests that are already decided. A slow
but correct Python program on a large pool needs the budget they set, `max_grading_seconds: 300`.

In stages 2 and 3 of the no-thinking curriculum, `max_turns` is raised to 22, and medium and high effort get
10 and 12 test runs, where stage 1 gives both 8.

Every stage of the no-thinking curriculum samples at `rollout_temperature: 0.7`. At 1.0, a notes-SFT policy
derails its programs in the middle of a line, and the same happens with a policy that was trained at 0.7.

Every stage, and both thinking notes recipes, use 96 Ray actors and run 288 episodes per step with
`prefetch_depth: 2`. Each actor is a separate process with its own sandbox gate. The launch therefore sets
`HALO_SANDBOX_MAX_CONCURRENCY=1`, and the host runs at most 96 jails at a time
([Concurrency and sizing](../../sandbox.md#concurrency-and-sizing)).

### Notes SFT checkpoint

You start the no-thinking curriculum from a model that has been fine-tuned on teacher episodes of the notes harness, with one row per assistant turn, rendered with the recipe's chat template.

The episodes must come from the current harness, with its status-line messages and with the notes read from the model's own calls. If a model was trained under a different reply rule, it writes its working in the visible message, which `reasoning_in_actions` vetoes, so its stage 1 starts with most episodes vetoed.

The last checkpoint of the SFT run is a `text_only_model` export. The weight sync forwards parameter names verbatim, so you need to run `scripts/after_training/reattach_vision_tower.py` ([Post-training scripts](../../../../../reference/scripts-reference.md#post-training-scripts)) on it to restore the composite layout and the MTP head that the servers load. The `model_name_or_path` of stage 1 is a placeholder for the restored checkpoint.

## Pages

- [Tools](tools.md)
- [Grading](grading.md)
- [Reward](reward.md)
- [Datasets](datasets.md)
- [Evaluation](evaluation.md)
- [Sandboxes](../../sandbox.md)
