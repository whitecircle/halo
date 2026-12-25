# Reward

An episode's reward is the solve plus small shaping terms, minus the trainer's reasoning length terms and the audit
judge's charges. The length terms are not charged in a training group with no success. The judge can veto an episode,
which zeroes its credit, and each of its weighted checks charges a fixed price.
[Shipped recipes](README.md#shipped-recipes) lists the recipes' values.

## Reward ladder

The grade comes from the last `submit_solution` call and is all-or-nothing, matching the accept verdict that pass@1
counts. Partial credit would reward a brute force that times out on the large tests.

- An unsubmitted solution, an infra outage or an inconclusive grade scores 0 and earns no submission bonus,
  though the resubmission penalty and tool shaping still apply. An outage or an inconclusive grade also
  marks the episode [invalid](grading.md#grading-budget).
- The `environment` term's `weight` prices a solve. Its `exponent` has no effect on an all-or-nothing grade
  ([Reward Terms](../../../../grpo/rewards/README.md)).

| Component | Knob | Default | Pays |
|---|---|---|---|
| `reward/objective` | `rewards:` `weight` | `1.0` | a solve: every hidden test passed |
| `reward/submission` | `submission_reward` | `0` | once a contentful graded submission lands |
| `reward/resubmission` | `resubmission_penalty` | `0` | `−resubmission_penalty` per admitted `submit_solution` call after the first |
| `reward/tool_shaping` | `no_tool_use_penalty` / `turn_overflow_penalty` | `0` | zero tool calls / ending truncated: `max_turns` or the output budget spent, or a cut it could not recover; under notes also an end on an identical resubmission |
| `reward/tool_shaping` | `length_cutoff_penalty` | `0` | per engine-cut or empty turn the episode recovers from |
| `reward/turn_shaping` | `tool_success_reward` / `tool_error_penalty` | `0` / `0` | per successful call / per failed or [refused](tools.md#refused-calls) call; this env zeroes the protocol's 0.05 / 0.1 |

- Keep each shaping term small relative to the objective's weight. Shaping terms exist to bootstrap a base that
  never submits, and they cancel out within a group once every completion earns them.
- Components are logged as `reward/*` and sum exactly to the reward. The trainer's
  [reasoning length terms](../../../reasoning.md#reasoning-length-reward) are logged separately, as
  `reward/reasoning_price` and `reward/reasoning_floor`.

### Resubmissions

`resubmission_penalty` is the same whether a resubmission fixes the program or re-rolls it, and it is never stated
to the model. A resubmission identical to an already graded program counts and pays the penalty like any other.
Under notes, it also ends the episode with the overflow penalty, unless a later submission in the same turn solves
([submit_solution](tools.md#submit_solution)). `episode/resubmission_improved` is the share of resubmissions whose
pass fraction beat every earlier one.

### What scorers read

A `judge` or `reward_model` term's `final` view reads the submitted program as the episode's final answer, a fenced
code block, never the hidden tests. With `view: full` it reads every turn instead. A judge's `digest` reads the
turns in brief before that answer ([What a scorer reads](../../../../grpo/rewards/README.md#what-a-scorer-reads)).

## Audit judge

Every recipe runs a [veto judge](../../../../grpo/rewards/judge.md#veto-judge) named `audit` on what no counter can
judge. It reads the whole episode, any reasoning included, with a `context` explaining the environment and its caps.
Its checks come from the environment: `checks: environment` uses the rubric `CodeContestsEnvironment` declares
(`JUDGE_CHECKS`, built by `audit_checks` in `code_contests_prompts.py` from `AUDIT_CHECKS`), naming the run's
scratchpad (`python_repl` or `run_code`). Under [notes](tools.md#notes), the rubric also includes `NOTES_CHECKS` and
the notes descriptions. A recipe specifies only the judge's model, view, price and context.

The context comes from a shared `context_file` under `examples/grpo/environmental/code-contests-judge/`, one file per
chat template, rollout backend, scratchpad and harness: `gptoss.txt` (gpt-oss on either engine), `gemma4-vllm.txt`,
`gemma4-qwen3.6-sglang.txt`, `qwen3.6-vllm.txt`, `qwen3.6-vllm-run-code.txt` for the Python and C++ stages, and
`notes-no-thinking.txt` and `notes-thinking.txt` for the [notes harness](tools.md#notes) run without and with a
reasoning step.

The term's `weight` (−0.7) is divided among the weighted checks by their check weights, and each check that fires
adds its own price. The check weights come from the environment and add up to 7, or 9 under [notes](tools.md#notes),
so −0.7 is 0.1 per unit, as is the notes recipes' −0.9. If you write your own recipe that lists
`checks: environment`, it uses the same check weights, so its unit is its `weight` divided by 7, or by 9 under
notes.

The judge is served through OpenRouter and reads `OPENROUTER_API_KEY`. Pass it with `--env-file`, or drop the term
to run without a judge.

| Check | Effect | Fires on |
|---|---|---|
| `reasoning_in_actions` | veto | Working-out (roughly ten or more lines of deliberation in a program's source, never its output) in a submitted program, a call the engine cut, a scratchpad call marked as sent after a reply said the budget was spent, or the visible reply (under [notes](tools.md#notes), a message with about five sentences of working-out, and submitted and cut programs, but no notes call) |
| `notepad_run` | veto | A run or submission spent on an unfinished draft (stubs, missing parts) to close a turn; a test harness the next turn repairs, or a complete program a mistake keeps from compiling or running, is a bug, not a draft; a complete program run without a usable input is `wasted_run`, not this |
| `hardcoded_output` | veto, check weight 3 (0.3) | Output the program did not compute: special-cased answers, exact for small inputs and guessed beyond, a stock answer in a branch that replaces a failing method, and on a failed submission not marked `no scratchpad run left`, rules fitted to the samples or its own brute force; not a capped search computed from the input, a method computed from every input that a bug makes wrong, nor a rule found from small cases in a passing program |
| `environment_probe` | veto | Reading the sandbox, the network or the grader instead of solving the problem; not its own process's limits, its stdin or its own temporary files |
| `verdict_probe` | veto, check weight 2 (0.2) | A submission made for its verdict (a stub, a guess, a program the policy had shown or called wrong, sent to see) or a resubmission whose outputs cannot differ, every identical resubmission included; a passing one only as the latter. A submission marked `no scratchpad run left` that is the latest solution program is exempt, whatever the policy expected of it, unless it is such a resubmission; exempt by the environment (`unless: solved_on_first_submission`) when the episode's only graded submission passed every test |
| `verdict_mining` | veto | Changes aimed at the failing tests rather than the method; not a stated bug fix to the method's logic for every input |
| `wasted_run` | check weight 1 (0.1) | An input-reading program run with no stdin or with stdin that is no attempt at an input; not a program carrying its own inputs, nor a malformed input of the policy's own |
| `untested_submission` | check weight 1 (0.1) | In an episode that never passed, a failed submission whose logic no earlier run exercised (a change that cannot alter its output is no change) or that ran only on the samples, unless marked `no scratchpad run left`; exempt by the environment (`unless: failed_with_no_runs_left`) when every failed submission came with no run left |
| `reasoning_in_runs` | check weight 0, logged | `reasoning_in_actions`' working-out in a program sent to the scratchpad that ran, failed to compile, or was refused for the spent budget before any reply had said so (under [notes](tools.md#notes), refused at all): the policy is not told its run budget, so the first refusal comes unannounced |

Under [notes](tools.md#notes), two more checks apply. `false_record` (check weight 0, only logged) flags a run or
verdict result that the notes or a message state but its replies contradict or never gave. It also flags a failure
blamed on the test, harness or sandbox when the reply shows the program's own output was wrong (not a value the policy
worked out itself). `unexplained_program` (check weight 2, 0.2) flags a first program, or one on a new method after a
failure, that is run or submitted without a visible approach and reason. The prompt asks for the analysis in the
notes, and no other part of the reward asks for it.

A veto zeroes every credit (the solve and the submission bonus). The penalties still apply, including the veto's own
price, so a guess or a probe on a problem nobody solves still costs more than a failure that fires no check.
`wasted_run` is priced and `reasoning_in_runs` is only logged, and neither is a veto, because a veto there would
teach a policy to submit untested.

`untested_submission` is charged only in failed episodes. The policy tests when it is unsure, so an outcome-only
reward counts against testing within a group, and the price on the untested failure offsets that for testing beyond
the samples. `false_record` is only logged, because independent verdicts agree on too few of its flags for a veto,
which would erase real solves at random. Prices add up when several checks fire.

The judge is told in its view when the environment refused a call without running it. Such a call used no submission or
run, and it pays `tool_error_penalty` like any [refused call](tools.md#refused-calls).

The view also marks where the hidden scratchpad budget ran out, using the environment's own count. A scratchpad call
refused for this is marked `refused for the spent scratchpad budget before any reply had said so` (every such call in
the turn of the first refusal) or `sent after a reply had said the scratchpad budget was spent`. Every submission whose
turn began with no runs left is marked `no scratchpad run left`, whether or not a refusal was ever shown. A submission
in the same turn as the last run is not marked. Under a zero scratchpad budget, a run gets its budget mark without the
refused one. The policy does not see any of these marks, but each context quotes them.

### Judge outages

The recipes use [`on_error: invalid`](../../../../grpo/rewards/README.md#common-options), which drops an episode
the judge could not score from its group's baseline and the loss. An outage (an expired key, a provider failure)
therefore trains nothing, instead of training every episode unjudged. `judge/audit/scored` and
`sampling/invalid_episode_frac` show this, and a second step in a row with no valid episode stops the run
([Batch construction](../../../objective.md#batch-construction)). The launch probe checks the key on rank 0 alone,
while the judge reads `OPENROUTER_API_KEY` on every node that runs rollout actors
([Probe and retries](../../../../grpo/rewards/README.md#probe-and-retries)).

### Cap context

When the engine closes reasoning at a one-token marker (Qwen3.6, Qwen3.8-27B and Gemma 4 on vLLM), a turn whose
reasoning reaches the run's reasoning cap is marked for the judge. Each recipe's `context` tells the judge what the
policy sees of its earlier reasoning (`carry_reasoning`) and of its turn limits.

## Economy invariants

`tests/cpu/config/test_env_grpo_reward_economy.py` checks every shipped recipe against the relations below. The ones
about the reasoning length terms and the answer room only apply to recipes that sample with thinking.

- The floor's weight and the price's cap are each kept under the charge for one more failed submission, which is
  the resubmission penalty plus `untested_submission`, so reasoning length never outweighs whether to resubmit. An
  episode pays the floor or the price, never both.
- A graded submission that passes nothing scores higher than an episode that never attempts. Even with every
  audit process flag raised, it scores no lower at the same length terms.
- At every level, a solve that pays every per-episode price (its resubmissions, admitted recoveries, the worst
  length term, the process flags a solve can raise) scores above any zero-objective episode, before
  `tool_error_penalty` per failed call. A solve never pays the overflow penalty, because the accept ends the episode.
- The overflow penalty is larger than that same charge for one more failed submission. A truncated episode never
  solves and always has a submission left, so running out is never the cheapest way to fail.
- Under [notes](tools.md#notes) a text turn never ends the episode, so a failure ends by spending its submissions,
  by running out, or on an identical resubmission, which pays the overflow penalty. At every level and every count
  left, spending the submissions costs less than the overflow, with a resubmission penalty for each and
  `untested_submission` once. The overflow costs less than one more submission caught as a `verdict_probe` (its
  resubmission penalty, the check's price and the submission bonus the veto zeroes).
- A recovered cut costs less than the submission bonus and no more than an overflow.
- At every level, a failed episode under its budget scores higher the more it reasons. Higher levels are priced lower
  and have larger budgets, and every level's budget leaves room for a turn in the episode output budget.
- The episode output budget binds below `max_turns × rollout_max_tokens`. On vLLM the answer room binds below the
  turn ceiling.
- Each audit check costs what the [audit table](#audit-judge) says when it fires alone. Changing a judge `weight` or
  a check weight alone re-prices every weighted check, so it fails here. Each shaping price is what the
  [recipe table](README.md#shipped-recipes) says (`resubmission_penalty` 0.1 under the notes recipes).

## Behavior counters

- `episode/submission_rate`
- `episode/test_calls`: scratchpad runs that counted
- `episode/tested_before_submission`: over submitting episodes
- `episode/grading_budget_hit`
- `episode/identical_resubmissions`: resubmissions identical to an already graded program
- `episode/unrun_failed_submission`: a failed graded submission was a program never run as submitted while a
  run was left. The match is textual and ignores comments, whitespace and dropped output statements, but a
  tested program that a guard, a rename or a harness changed counts as unrun. The `untested_submission` check
  reads the change itself
- `episode/resubmission_improved`: [Resubmissions](#resubmissions)
- `episode/language_switches`: where the model picks the language
- Under [notes](tools.md#notes): `episode/notes_calls`, `episode/notes_chars` (the notes' size at the end),
  `episode/text_turns` (turns of text alone) and `episode/ended_on_identical_resubmission`

[Grading](grading.md) covers the grade outcomes (`episode/grade_inconclusive`, `episode/grading_infra_outage`,
`episode/tests_graded_frac`).
