# Tools

The model gets two tools (three under [notes](#notes)): a scratchpad that runs a program on an input it supplies, and `submit_solution`, the
only graded channel. Their per-episode budgets, `max_test_calls` and `max_submissions`, are set per
[effort level](README.md#reasoning-effort).

- Neither tool states its budget, in its description or in any reply, and a refusal names what to do, never a
  number.
- Neither tool refuses or penalizes a program for its comments or for what a run showed. The
  [audit judge](reward.md#audit-judge) handles both.
- A scratchpad run's output is truncated at the point where adding the rest would push the reply past
  `max_observation_chars`, with a `…[truncated N chars]` marker, so the notices after it are kept. A submission's
  reply that passes the cap is cut from the end.

## Scratchpad

If the run fixes `python`, the scratchpad is `python_repl`. Otherwise it is `run_code`.

- A run executes the program in the grading sandbox, on whatever `stdin` the call passes in (empty by
  default). It is never run on the graded tests.
- Each call is one-shot, so nothing a run writes is saved for the next one.
- The time limit of a run is the [per-test time limit](grading.md#time-limits) that its language is graded at.
- Any error comes first in the reply (the compiler's first diagnostics, or the signal and stderr tail of a
  crash), and then stdout ([Using it from Python](../../sandbox.md#using-it-from-python)).
- If a run hits a [sandbox fault](../../sandbox.md#sandbox-faults), the episode ends.
- A run with an empty or whitespace-only `stdin` is never refused, because a self-test may embed its input. It
  still uses one of `max_test_calls`. The reply includes a note that no `stdin` was passed, unless the build
  failed.

## submit_solution

`submit_solution` grades a complete stdin/stdout program against the hidden tests ([Grading](grading.md)). There
is no fallback to a fenced code block.

- The episode ends when a submission passes every hidden test, just as it does on reaching `max_submissions`.
  A submission made later in the same turn is not graded.
- A program identical to one already graded in the episode is not graded again. The reply repeats the earlier
  grade under `Identical to submission k, already graded: …` (`episode/identical_resubmissions`). The repeat
  uses one of `max_submissions` and incurs the resubmission penalty, and its turn is trained on. A change to
  comments or trailing whitespace does not count as a change. The offline re-grader gives a repeat its slot.
- Under [notes](#notes), a turn of text never ends the episode, but if a turn contains a repeat, it is the
  last turn of the episode. The other calls in the turn still run, and a later submission in it is graded.
  Unless one of them solves, the episode ends uncompleted and not truncated, and it pays the overflow penalty
  in the same way as running out does (`episode/ended_on_identical_resubmission`). Without this rule, a repeat
  would be the cheapest way to end a failing episode. The reply adds
  `The task ends once this turn's remaining calls have run.` and the submit tool's description states the
  rule.

## Refused calls

A call is refused when:

- It is past its budget. For the scratchpad, the reply is
  `Error: Not run: this task's scratchpad budget is spent. Submit your solution with submit_solution.` For
  a `submit_solution` past `max_submissions` in the same turn, it is
  `Error: Not graded: this task's submission budget is spent.`
- Its arguments do not bind. This includes an undeclared argument, such as `language` on a single-language
  run (`Error: <tool>: unknown argument 'language'; …`), a list or object as `code` or `stdin`, a
  `language` that is not in the run's list, and a value that ends with its own closing tag (a `stdin`
  ending in `</stdin>`, see [Argument binding](../../protocols/native-tool-use.md#argument-binding)).
- Its program is [evidently in another language](#evident-language) than its `language` names.

A refused call pays `tool_error_penalty`, never `tool_success_reward`. It uses up its turn but does not
count against `max_test_calls` or `max_submissions`, and it is not graded. A turn where every call was
refused or unknown is [untrainable](../../../objective.md#untrainable-turns).

These are not refusals:

- A call to a tool with a budget of 0 (`ToolDisabled`: the
  [`leaderboard`](evaluation.md#evaluation-protocols) scratchpad, `max_test_calls: 0`) gets the same reply
  and penalty, but its turn is not flagged.
- A submission after an accept in the same turn, if the budget still admits it, is returned to the budget and is
  neither paid nor charged. It is counted in `episode/tool_calls`, but not as a successful call.

## Languages

`language` is `python`, `cpp`, `c`, or a list the model picks from
([sandbox languages](../../sandbox.md#languages)).

- With a list, both tools take a required `language` argument, and each program is graded in the language its
  call names. The episode's last language is its `language` [metrics](../../../monitoring.md#logged-metrics)
  slice.
- With one language, the tools declare no `language` argument and refuse a call that names one.
- The tool descriptions name the toolchain (compile flags, Python version) on `local` and `bubblewrap`. On `remote`,
  `modal`, `baseten` and `daytona` they name none.

### Evident language

With a language list, a program evidently written in another of its languages is not run:

```text
Error: Not run: this looks like cpp code sent with language "python"; send it again with language "cpp". No scratchpad run was spent.
```

With `submit_solution`, the message is `Not graded` instead, and in both cases the call is
[refused](#refused-calls). Such a call is charged `tool_error_penalty`, but it does not use any budget, does
not grade anything, and does not change the `language` slice.

A turn consisting only of such calls is untrainable, so no solve reinforces the wasted turn.

The check (`find_evident_language` in `program_source.py`) only acts when a Python parse and the program's
textual marks agree. A program that it misses runs as labeled. A submission after an accept gets the
post-accept reply, whatever its label.

## Notes

Setting `notes: true` adds a `notes` tool and makes the episode a notes harness. The notes are then the one
place where a policy keeps its working across turns. The message of each turn is a status line, and the notes
hold the analysis and what later turns need. The tool is defined in `halo/environments/tools/notes.py`.

- Notes are kept in named sections, and one call's `text` can hold any number of them. Each section is a line
  `## <name>` followed by its text, and any text before the first header is section `main`. By default the
  call has `mode: replace`, which sets each section given and deletes a section whose text is empty, while
  `append` extends each one. A header of the form `## <name> (append)` or `## <name> (replace)` sets the mode
  for its own section, whatever mode the call sets. Sections that are not mentioned are left alone. An append
  is a no-op if its text is only whitespace, or if its lines are the same as the lines its section already
  ends with, compared as whole lines, with their indentation and without trailing whitespace. The reply names
  the sections the notes hold (`Notes saved; sections: idea, tests.`).
- If a notes call has no section, or a header that writes its mode in a different form (`## tests(append)`,
  `## tests (Append)`), it is [refused](#refused-calls) and changes nothing.
- The model's only copy of its notes is the notes calls themselves, which stay in the conversation as written.
  No turn shows the notes in any other form, and each prompt is the conversation itself. If a family's turn
  ends at its first tool call (gpt-oss, at `<|call|>`), the notes are written in a turn of their own.
- The system prompt narrows its brief-summary rule to a status line, which says what the turn does and what
  the last result showed. The analysis goes in the notes, the one place where working is kept for later turns.
  The prompt asks for `problem`, `idea`, `tests` and `next` sections, and for the analysis a strong contestant
  would give before writing the first program. It also asks for one notes call per turn that gives only the
  changed sections, with `tests` headed `## tests (append)`. The rule is the same with reasoning on or off.
- A turn of text alone does not end the episode. The policy gets a message that nudges it to act. If a text
  turn comes at `max_turns`, or when the [episode output budget](../../../episodes.md#episode-output-budget)
  does not allow for another turn, the episode ends truncated, which incurs the overflow penalty. The counters
  are in [Behavior counters](reward.md#behavior-counters).
- To the [audit judge](reward.md#audit-judge), the notes are the policy's working, and it reads them alongside
  the reasoning where that is shown (`NOTES_CHECK_DESCRIPTIONS`). There, `reasoning_in_actions` covers
  submitted and cut programs and also a visible message that contains working-out (about five sentences of
  it). When a scratchpad call is refused for the spent budget, it is `reasoning_in_runs` whatever its
  [mark](reward.md#audit-judge). A notes call is never a `notepad_run`. `verdict_probe` also reads the
  messages and notes for intent, and it leaves a run that the policy misread and recorded as matching to
  `false_record`. Two checks audit the notes: `false_record` (logged) and `unexplained_program` (0.2).

## Recovery nudges

Without notes, the episode ends ungraded on a final text answer. After a cut or empty turn, the nudge
([Unproductive turns](../../../episodes.md#unproductive-turns)) therefore asks the model for a tool call, and
it names `submit_solution`. If the turn was cut off while the model was writing its call, the message asks the
model to call again, and to leave its working out of the program's comments.
