# Reward

An episode's reward is the solve, small shaping rungs around it, the trainer's reasoning length terms (not charged in
a training group with no success), and an audit judge whose veto zeroes an episode's credit and whose weighted checks
charge a fixed price. Recipe values: [Shipped recipes](README.md#shipped-recipes).

## Reward ladder

The grade is read off the last `submit_solution` call and is all-or-nothing, matching the accept verdict pass@1
counts. Partial credit would pay a brute force that times out on the large tests.

- An unsubmitted solution, an infra outage and an inconclusive grade score 0 and pay no shaping rung; the
  resubmission penalty and tool shaping still apply. The last two mark the episode
  [invalid](grading.md#grading-budget).
- The `environment` term's `weight` prices a solve; its `exponent` has nothing to reshape
  ([Reward Terms](../../../../grpo/rewards/README.md)).

| Component | Knob | Default | Pays |
|---|---|---|---|
| `reward/objective` | `rewards:` `weight` | `1.0` | a solve: every hidden test passed |
| `reward/submission` | `submission_reward` | `0` | once a contentful graded submission lands |
| `reward/resubmission` | `resubmission_penalty` | `0` | `−resubmission_penalty` per admitted `submit_solution` call after the first |
| `reward/tool_shaping` | `no_tool_use_penalty` / `turn_overflow_penalty` | `0` | zero tool calls / ending truncated: `max_turns` or the output budget spent, or a cut it could not recover; under notes also an end on an identical resubmission |
| `reward/tool_shaping` | `length_cutoff_penalty` | `0` | per engine-cut or empty turn the episode recovers from |
| `reward/turn_shaping` | `tool_success_reward` / `tool_error_penalty` | `0` / `0` | per successful call / per failed or [refused](tools.md#refused-calls) call; this env zeroes the protocol's 0.05 / 0.1 |

- Keep each shaping rung small next to the objective's weight: rungs bootstrap a base that never submits and
  cancel out within a group once every completion reaches them.
- Components log as `reward/*` and sum exactly to the reward. The trainer's
  [reasoning length terms](../../../reasoning.md#reasoning-length-reward) log outside them, as
  `reward/reasoning_price` and `reward/reasoning_floor`.

### Resubmissions

`resubmission_penalty` is flat, whether a resubmission fixes or re-rolls, and never stated to the model. A
resubmission identical to a program the episode already graded is not regraded: it counts and pays like any
other, and its reply repeats the earlier verdict; under notes its turn is the episode's last, and unless a later
submission in that turn solves, it pays the overflow as running out does ([submit_solution](tools.md#submit_solution)).
`episode/resubmission_improved` is the share of resubmissions whose pass fraction beat every earlier one.

### What scorers read

A `judge` or `reward_model` term's `final` view reads the submitted program as the episode's final answer, a
fenced code block, never the hidden tests. `view: full` reads every turn instead, and a judge's `digest` the turns
in brief ahead of that answer ([What a scorer reads](../../../../grpo/rewards/README.md#what-a-scorer-reads)).

## Audit judge

Every recipe runs a [veto judge](../../../../grpo/rewards/judge.md#veto-judge) named `audit` on what no counter
can judge. It reads the whole episode, any reasoning included, beside a `context` that explains the environment and
its caps. Its checks are the environment's own: `checks: environment` takes the rubric `CodeContestsEnvironment`
declares (`JUDGE_CHECKS`, built by `audit_checks` in `code_contests_prompts.py` from `AUDIT_CHECKS`, with `NOTES_CHECKS`
and the notes descriptions under [notes](tools.md#notes)), the run's scratchpad (`python_repl` or `run_code`) named in
it, so a recipe states only the judge's model, view, price and context. The context comes from a shared
`context_file` under `examples/grpo/environmental/code-contests-judge/`, one file per chat template, rollout
backend, scratchpad and harness: `gptoss.txt` (gpt-oss on either engine), `gemma4-vllm.txt`, `gemma4-qwen3.6-sglang.txt`,
`qwen3.6-vllm.txt`, `qwen3.6-vllm-run-code.txt` for the Python and C++ stages, and `notes-no-thinking.txt` and `notes-thinking.txt`
for the [notes harness](tools.md#notes) run without and with a reasoning step. The term's `weight` (−0.7) prices
the weighted checks by their check weights, each fired one adding its own price. The check weights are the
environment's (7 in all, 9 under [notes](tools.md#notes)), so −0.7 is 0.1 per unit, and the notes recipes' −0.9
the same; a recipe of your own that lists `checks: environment` takes the same check weights, so its unit is its
`weight` / 7, or / 9 under notes.

The judge is served through OpenRouter and reads `OPENROUTER_API_KEY`: pass it with `--env-file`, or drop the term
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

Under [notes](tools.md#notes) two more checks join: `false_record`, logged at check weight 0, a run or verdict result
the notes or a message state that its replies contradict or never gave, or a failure put on the test, harness or
sandbox while the reply shows the program's own output wrong (not a value the policy worked out itself), and
`unexplained_program`, check weight 2 (0.2), a first program, or one on a new method after a failure, run or
submitted with no visible approach and reason: the prompt puts the analysis in the notes, and nothing else pays for
it.

A veto zeroes every credit (the solve and the submission bonus); penalties stand, the veto's own price among them, so a guess or a probe
on a problem nobody solves still costs more than an honest failure. `wasted_run` is priced and `reasoning_in_runs` only logged, not
vetoed: a veto there would teach a policy to submit untested. `untested_submission` prices failed episodes only: the policy tests when
it is unsure, so within a group an outcome-only reward charges testing, and pricing the untested failure is what pays for testing
beyond the samples. `false_record` is only logged: independent verdicts agree on too few of its flags for a veto, which
would erase real solves at random. Prices add when several checks fire. A call the environment refused unrun is marked so in the judge's view: it ran nothing and spent no submission or run, and it pays `tool_error_penalty` like any [refused call](tools.md#refused-calls).
The view also marks where the hidden scratchpad budget ran out, from the environment's own count: a scratchpad call
refused for it, as `refused for the spent scratchpad budget before any reply had said so` (every such call of the first
refusal's turn) or `sent after a reply had said the scratchpad budget was spent`, and every submission whose turn began
with no run left, as `no scratchpad run left`, whether or not a refusal was ever shown. A submission in the same turn
as the last run is not marked. Under a zero scratchpad budget a run carries its budget mark without the refused one.
The policy sees none of these marks; each context quotes them.

### Judge outages

The recipes' [`on_error: invalid`](../../../../grpo/rewards/README.md#common-options) drops an episode the judge
could not score from its group's baseline and the loss, so an outage (an expired key, a provider failure) trains
nothing rather than every episode unjudged. `judge/audit/scored` and `sampling/invalid_episode_frac` show it, and a
second step in a row with no valid episode stops the run ([Batch construction](../../../objective.md#batch-construction)).
The launch probe checks the key on rank 0 alone, while the judge reads `OPENROUTER_API_KEY` on every node that runs
rollout actors ([Probe and retries](../../../../grpo/rewards/README.md#probe-and-retries)); drop the term to run
without a judge.

### Cap context

Where the engine closes reasoning at a one-token marker (Qwen3.6 and Gemma 4 on vLLM), a turn whose reasoning
reaches the run's reasoning cap is marked for the judge. Each recipe's `context` states what the policy sees of its
earlier reasoning (`carry_reasoning`) and of its turn limits.

## Economy invariants

`tests/cpu/config/test_env_grpo_reward_economy.py` holds every shipped recipe to these relations, those on the
reasoning length terms and the answer room only where the recipe samples with thinking:

- The floor's weight and the price's cap each stay under one more failed submission at its worst honest price
  (the resubmission penalty plus `untested_submission`), so reasoning length never outweighs whether to resubmit.
  An episode pays the floor or the price, never both.
- A graded submission that passes nothing scores above an episode that never attempts; raising every audit process
  flag, it scores no lower at the same length terms.
- At every level, a solve that pays every per-episode price (its resubmissions, admitted recoveries, the worst
  length term, the process flags a solve can raise) out-scores any zero-objective episode, before
  `tool_error_penalty` per failed call. A solve never pays the overflow: the accept ends the episode.
- The overflow costs more than one more failed submission at its worst honest price (the same bound). A truncated
  episode never solves and always has a submission left, so running
  out is never the cheapest way to fail.
- Under [notes](tools.md#notes) a text turn never ends the episode, so a failure ends by spending its submissions,
  by running out, or on an identical resubmission, which pays the overflow. At every level and every count left, spending them (each its resubmission penalty,
  `untested_submission` once) costs less than the overflow, and the overflow less than one more submission caught as
  a `verdict_probe` (its resubmission penalty, the check's price and the submission bonus the veto zeroes).
- A recovered cut costs less than the submission bonus and no more than an overflow.
- Under its budget a failed episode at every level is paid to reason more; a higher level is priced lower and given
  a larger budget, and every level's budget leaves the episode output budget room for a turn.
- The episode output budget binds below `max_turns × rollout_max_tokens`; on vLLM the answer room binds below the
  turn ceiling.
- Each audit check fired alone costs what the [audit table](#audit-judge) states, so moving a judge `weight` or a
  check weight alone, which re-prices every weighted check, fails here; each shaping price is the one the
  [recipe table](README.md#shipped-recipes) states (`resubmission_penalty` 0.1 under the notes recipes).

## Behavior counters

- `episode/submission_rate`
- `episode/test_calls`: scratchpad runs that counted
- `episode/tested_before_submission`: over submitting episodes
- `episode/grading_budget_hit`
- `episode/identical_resubmissions`: resubmissions identical to an already graded program
- `episode/unrun_failed_submission`: a failed graded submission was a program never run as submitted while a run was left, comments, whitespace and dropped output statements aside. The match is textual, so a tested program that a guard, a rename or a harness changed counts as unrun; `untested_submission` is the price that reads the change
- `episode/resubmission_improved`: [Resubmissions](#resubmissions)
- `episode/language_switches`: where the model picks the language
- Under [notes](tools.md#notes): `episode/notes_calls`, `episode/notes_chars` (the notes' size at the end),
  `episode/text_turns` (turns of text alone) and `episode/ended_on_identical_resubmission`

Grade outcomes (`episode/grade_inconclusive`, `episode/grading_infra_outage`, `episode/tests_graded_frac`):
[Grading](grading.md).
