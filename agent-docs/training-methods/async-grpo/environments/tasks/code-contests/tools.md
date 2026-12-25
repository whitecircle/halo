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

The scratchpad is `python_repl` when the run fixes `python`, else `run_code`.

- It runs a program in the grading sandbox on the `stdin` the call supplies (empty by default), never on the
  graded tests.
- Each call is one-shot: nothing a run writes is kept for the next.
- A run gets the [per-test time limit](grading.md#time-limits) its language is graded at.
- The reply leads with any error (the compiler's first diagnostics, or a crash's signal and stderr tail), then
  stdout ([Using it from Python](../../sandbox.md#using-it-from-python)).
- A [sandbox fault](../../sandbox.md#sandbox-faults) ends the episode.
- If `stdin` is empty or only whitespace, the reply adds a note that none was passed, unless the build failed.
  The run still uses one of `max_test_calls`. It is never refused, since a self-test may embed its input.

## submit_solution

`submit_solution` grades a complete stdin/stdout program against the hidden tests ([Grading](grading.md)). There
is no fallback to a fenced code block.

- If a submission passes every hidden test, the episode ends, the same as on reaching `max_submissions`. A
  submission made later in the same turn is not graded.
- A program identical to one already graded in the episode is not graded again. The reply repeats the earlier grade
  under `Identical to submission k, already graded: …` (`episode/identical_resubmissions`). The repeat uses one of
  `max_submissions` and incurs the resubmission penalty, and its turn is trained on. Comments and trailing
  whitespace do not count as a change. The offline re-grader gives a repeat its slot.
- Under [notes](#notes), a turn of text never ends the episode, but a turn holding a repeat is the episode's last.
  The turn's other calls still run, and a later submission in it is graded. Unless one solves, the episode ends
  uncompleted and not truncated, and pays the overflow penalty as running out does
  (`episode/ended_on_identical_resubmission`). Without that, a repeat would be the cheapest way to end a failing
  episode. The reply adds `The task ends once this turn's remaining calls have run.` and the submit tool's
  description states the rule.

## Refused calls

A call is refused when:

- it is past its budget: the scratchpad replies
  `Error: Not run: this task's scratchpad budget is spent. Submit your solution with submit_solution.`, and
  `submit_solution` past `max_submissions` in the same turn replies
  `Error: Not graded: this task's submission budget is spent.`;
- its arguments do not bind: an undeclared argument such as `language` on a single-language run
  (`Error: <tool>: unknown argument 'language'; …`), a list or object as `code` or `stdin`, a `language`
  outside the run's list, or a value ending in its own closing tag (a `stdin` ending `</stdin>`, see
  [Argument binding](../../protocols/native-tool-use.md#argument-binding));
- its program is [evidently in another language](#evident-language) than its `language` names.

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

For `submit_solution` the message says `Not graded` instead, and in both cases the call is
[refused](#refused-calls). It pays `tool_error_penalty`, uses no budget, grades nothing and leaves the `language`
slice unchanged. A turn of only such calls is untrainable, so no solve reinforces the wasted turn. The check
(`find_evident_language` in `program_source.py`) only acts when a Python parse and the program's textual marks
agree. A program it misses runs as labeled. A submission after an accept gets the post-accept reply, whatever its
label.

## Notes

`notes: true` adds a `notes` tool and turns the episode into a notes harness. The notes are then the one place a
policy's working is kept across turns. Each turn's message is a status line, and the notes hold the analysis and what
later turns need. The tool lives in `halo/environments/tools/notes.py`.

- The notes are kept in named sections. One call's `text` can hold any number of sections, each a line `## <name>`
  followed by its text. Text before the first header is section `main`. `mode: replace` (the default) sets each given
  section and deletes one given an empty text, and `append` extends each. A header `## <name> (append)` or
  `## <name> (replace)` gives its section that mode, whatever mode the call sets. Sections that are not mentioned are
  left alone. An append does nothing when its text is whitespace alone, or when its lines are the same as the lines its
  section already ends with, compared whole with their indentation and without trailing whitespace. The reply names the
  sections the notes hold (`Notes saved; sections: idea, tests.`).
- A notes call with no section, or with a header that writes its mode in another form (`## tests(append)`,
  `## tests (Append)`), is [refused](#refused-calls) and changes nothing.
- The notes calls stay in the conversation as written, and they are the model's only copy of its notes. No turn shows
  them in any other form, and each prompt is the conversation itself. A family whose turn ends at its first tool call
  (gpt-oss, at `<|call|>`) writes its notes in a turn of their own.
- The system prompt narrows its brief-summary rule to a status line. The message says what the turn does and what the
  last result showed, and the analysis goes in the notes, the one place where working is kept for later turns. The
  prompt asks for `problem`, `idea`, `tests` and `next` sections, and for the analysis a strong contestant would give
  before writing the first program. It asks for one notes call per turn, giving only the changed sections, with `tests`
  headed `## tests (append)`. The rule is the same with reasoning on or off.
- A turn of text alone does not end the episode, and it gets a nudge message to act. A text turn at `max_turns`, or when
  the [episode output budget](../../../episodes.md#episode-output-budget) affords no further turn, ends the episode
  truncated, which incurs the overflow penalty. See [Behavior counters](reward.md#behavior-counters) for the counters.
- The [audit judge](reward.md#audit-judge) reads the notes as the policy's working, next to its reasoning where it is
  shown (`NOTES_CHECK_DESCRIPTIONS`). There, `reasoning_in_actions` covers a visible message carrying working-out
  (about five sentences of it) as well as submitted and cut programs. A scratchpad call refused for the spent budget is
  `reasoning_in_runs` whatever its [mark](reward.md#audit-judge), and a notes call is never a `notepad_run`.
  `verdict_probe` also reads the messages and notes for intent, and leaves a run the policy misread and recorded as
  matching to `false_record`. Two checks audit the notes: `false_record` (logged) and `unexplained_program` (0.2).

## Recovery nudges

Outside notes, a final text answer ends the episode ungraded, so the nudge after a cut or empty turn
([Unproductive turns](../../../episodes.md#unproductive-turns)) asks for a tool call and names `submit_solution`.
If the turn was cut while writing its call, it asks the model to call again and to keep its working out of the
program's comments.
