# Grading

`submit_solution` grades through `grade_solution` (`halo/environments/tasks/coding/grading.py`), which uses the
per-test verdicts, comparators and checker in `verdicts.py`. The offline re-grader shares this code, so the same
rules grade online and offline, but it always stops at the first failing test and runs without
`max_grading_seconds` ([Re-grading](../../../evaluation.md#re-grading-recorded-trajectories)). The
[reward ladder](reward.md#reward-ladder) turns the grade into reward.

## Grading rules

- One sandbox session is used for the whole grade, through its batch (`run_batch`). A test is only started
  after the previous one is judged, so if `stop_on_first_failure` or the [grading budget](#grading-budget)
  stops the grade, no test is started after that.
- A compiled submission is built once on every backend except `remote`, which sends the source with every
  test, so its service rebuilds per test. `bubblewrap` runs every test in a single jail
  ([Batch jails](../../sandbox.md#batch-jails)), while `local`, `modal`, `baseten` and `daytona` reset the
  session after each test.
- The verdict contains only the non-passing tests. Tests that failed in the same way are grouped, so there is
  one entry per distinct verdict, and there are at most five entries.

### Build failures

A compile failure is graded once against the whole pool, as is Python source that does not compile on `local`
and `bubblewrap`.

| Backend | Compile error, `outcome` | Compile error, `full` | Python syntax error |
|---|---|---|---|
| `bubblewrap` | Compiler's first error | Compiler's first error | First error in both modes, no run |
| `local` | Verdict class alone | Compiler's first error | First error in both modes, no run |
| `remote`, `modal`, `baseten`, `daytona` | Verdict class alone | Compiler's first error | Runs; graded as the sandbox reports it |

- `bubblewrap` shows the error, because its one build runs before any test, on an empty stdin.
- `local` withholds it, because a program can force a rebuild that reads a test's input.
- `remote` withholds it, because its build shares each test's request. It may run another Python version, so Python
  source runs there.
- A Python syntax error quotes the source alone (`SyntaxError: invalid syntax (line 3)`).

### Comparison

- `exact` comparison spuriously fails correct solutions to Codeforces problems, so the `codeforces` preset
  compares tokens.
- Tokens are compared with an absolute or relative error tolerance of `1e-6`, but only when the expected token
  looks like a float, so integer answers are still compared exactly. If the problem statement gives a looser
  bound, the problem is graded under that bound. The bound is applied to the kind it names: "absolute or
  relative error does not exceed 10^{-4}" loosens both, "an absolute error of 10^{-2} or a relative error of
  10^{-6}" loosens each to its own, and a bound that names no kind loosens both. A tighter bound never
  tightens the default, since the expected outputs are the digits printed by a reference solution.

### Verdict detail

`outcome` reports the verdict class of each failed test and nothing else: `FAIL`, `RUNTIME ERROR`,
`TIME LIMIT EXCEEDED`, `OUTPUT LIMIT EXCEEDED`, `COMPILATION ERROR` ([build failures](#build-failures)), or
`ERROR` for a test lost to infra, in which case its text goes to the log. Stderr, exit status and output size
are not included, because each of these can carry the hidden input. If you set `stop_on_first_failure`, only
the first failure reaches the policy, as on Codeforces.

`full` also includes the signal or exit status and stderr tail of a runtime error, the size and cap of an
output overrun, the text of an infra error, and the expected and produced output of a wrong answer. A second
submission is then a free test oracle, so probing earns more than testing in the scratchpad.

Scratchpad runs on the model's own inputs show their output in both modes.

### Time limits

- The per-test limit is the payload's `time_limit`, or `timeout_per_test` if it is not set. Interpreted
  languages are floored at `timeout_per_test`, so a C++-tuned limit cannot fail a correct CPython solution.
  Compiled languages are scaled by `compiled_time_limit_scale`. Both are clamped to `max_time_limit`.
- On `local` and `bubblewrap`, the cap is wall clock from the program's exec, including the interpreter's
  startup but excluding the sandbox's launch ([Limits](../../sandbox.md#limits)). `remote` uses its service's
  own clock. The build runs before this, under its own limit.
- If the language list mixes interpreted and compiled languages, the system prompt states the floor,
  scale and clamp.
- A payload without `time_limit` gets each language's limit appended to the task message
  (`Each test of this problem runs under 5 s in python, 10 s in cpp.`).
- On `local` / `bubblewrap` a compiled program's stack is raised to the memory limit, as on Codeforces, up to the
  process's hard stack limit ([Limits](../../sandbox.md#limits)).

### Grading budget

The tests of a problem are run one after another, so a problem with hundreds of tests stalls the round.
`max_grading_seconds` puts a time limit on a single grade, and it is checked between tests. Set it high
enough to grade a correct solution, since an ungraded test is never counted as passed.

- A grade that is stopped after a failed test counts as a wrong answer.
- If the grade stopped before any failure, it is 0. The episode is then marked invalid and excluded
  from the group baseline (`episode/grade_inconclusive`).
- `episode/tests_graded_frac` tells you when a grade was partial.

### Special judges

A per-problem `checker` (Python) in the payload replaces comparison. It runs as
`python checker.py input.txt correct_output.txt solution_output.txt`, and the submission is accepted only if
the checker exits cleanly and its last stdout token is `1`. The checker runs at the 15 s infra default, never
the solution's limit.

### Infra errors

- If tests are lost to the backend and none passed or failed, the episode is marked invalid and excluded from
  the group baseline (`episode/grading_infra_outage`).
- If some tests are lost while others pass and none fail, the grade is inconclusive, as with a
  budget stop.
- These are verdicts, not infra errors: a build that goes past the compile limit is a compile error, a program that
  replaces its working directory is a runtime error, and a program that floods its output is an output-limit or
  runtime error. If a program removes its working directory, the next test runs in a fresh one.

[Sandbox faults](../../sandbox.md#sandbox-faults) lists other routes into an infra error.
