# Generative Judge

A `judge` term sends the task, one view of the episode and a rubric to an OpenAI-compatible chat model, which replies with one JSON object. A term lists exactly one rubric:

- `requirements` make a **scoring judge**: the term's score is the requirements' weight-averaged score as a fraction of `scale`.
- `checks` make a **veto judge**, which audits the process instead of scoring the answer ([Veto judge](#veto-judge)).

Shared term fields, `on_error` and the launch probe: [Reward Terms](README.md).

## Options

| Option | Default | Effect |
|---|---|---|
| `requirements`, `scale` | —, `10` | `{name, description, weight}` items (`weight > 0`, default 1), each scored `0..scale`; a veto judge refuses `scale` |
| `checks` | — | `{name, description, veto, weight, unless}` items; `veto` default `false`; `weight >= 0`, default 1 (0 for a veto check); `unless` an episode fact the environment establishes, under which the check never fires. `environment` takes the checks the environment declares ([Environment checks](#environment-checks)) |
| `model`, `base_url` | `openai/gpt-5.6-luna`, OpenRouter | Any OpenAI-compatible endpoint, a local vLLM included; one neither loopback nor a vendor's own host needs `api_key_env` |
| `api_key_env` | `OPENROUTER_API_KEY` | Key variable. Another name is that key alone: unset, the launch probe fails, with no fallback. At the default, a loopback `base_url` reads only `VLLM_API_KEY` and needs none; OpenRouter's host reads only `OPENROUTER_API_KEY` and `api.openai.com` only `OPENAI_API_KEY`; any other host is refused, so name its key here |
| `reasoning_effort` | `medium` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`; `null` sends no such field |
| `temperature` | unset | Reasoning models refuse an explicit one |
| `view` | `final` | `final`, `full` or `digest` ([Views](#views)) |
| `context` | unset | What the episode does not show (how the environment and its limits work) |
| `context_file` | unset | A UTF-8 text file read into `context` when the config is parsed, so the environments receive the text; absolute or relative to the launch directory, and exclusive with `context` |
| `include_reference`, `include_reasoning` | `true`, `true` | Show the reference answer (when the sample has one); show the policy's reasoning in the `full` and `digest` views |
| `on_error` | `invalid`; `neutral` for a veto judge | [Outages](README.md#outages) |
| `max_tokens`, `request_timeout`, `max_concurrency` | `8192`, `120`, `16` | Per request (`max_tokens` includes reasoning); concurrency per scorer (per rank or actor) |
| `max_view_chars` | `60000` | Cap on the view and the reference ([The length cut](#the-length-cut)) |
| `structured_output` | `true` | Strict JSON-schema reply; off, the reply's first JSON object is parsed |

## What a judge reads

The grading prompt wraps each part in its own tag, in this order:

1. `<setting>`: the term's `context`.
2. `<policy_instructions>`: the system turns.
3. `<task>`: the user turns.
4. `<policy_tools>`: each tool as the policy read it.
5. `<reference_answer>`.
6. The view: `<final_answer>`, `<transcript>` or `<transcript_digest>`.

The rubric and the reply shape follow, untagged.

- The parts are tagged, not headed, so a task's markdown heading or a program's comment never reads as a section of the prompt.
- Every part but `<setting>`, the term's own text, is escaped: the `<` of any of these tags or of `<reasoning>` that the quoted text spells, in any case, is written `&lt;`. Policy text, a tool result or a task can neither close its part nor forge a reasoning block.
- A veto judge's checks fire only on evidence quoted from the policy's actions (its visible text, a call's arguments,
  a tool result), never from its reasoning. They carry a line to read the reasoning only where the view shows
  reasoning; with none sampled, `include_reasoning: false`, or `final`, they ask for quoted actions alone.

### Views

- **`final`**: the recorded final answer ([What a scorer reads](README.md#what-a-scorer-reads)); on the online arm, the completion's last assistant text, none when that turn holds only calls or blank text. Without one, the judge sees `(The episode ended without a final answer.)` and the last assistant turn.
- **`full`**: every turn after the prompt, numbered (`[3] assistant`): reasoning in `<reasoning>`, each call as `→ name (call id)` with its arguments verbatim on the lines below (`key: value`, a multi-line value under `key:`, arguments that are no JSON object on a line of their own), each result under `[4] tool name (call id)`.
- **`digest`**: `full` with each item cut to its head (tool results: head and tail), then `Final answer:` whole.

A turn header (`full` and `digest`) notes a reasoning cap hit, an engine cut, an empty turn, or calls all unknown or refused.

A turn cut mid-call shows the call as `→ name (call id; cut by the engine before the turn closed; never run)`, its arguments the policy's own text where the rollout decodes it (vLLM with thinking off, or under a reasoning cap whose close marker is one token, in training and in the eval alike; [Cut tool calls](../../async-grpo/monitoring.md#cut-tool-calls)) and the parser's salvage elsewhere. A veto may quote it.

A call the environment refused unrun (past its budget, malformed, a mislabelled program, an unknown tool) shows as `→ name (call id; refused unrun; never run)`; a disabled tool's call is not marked refused. Its arguments stay quotable, as a cut call's are, and a check's own wording says whether a refused call counts.

An environment's own note on a call (`Message.call_notes`, by call id) follows these marks. Code contests notes where the [scratchpad budget ran out](../../async-grpo/environments/tasks/code-contests/reward.md#audit-judge).

### The length cut

A view over `max_view_chars` is cut in two stages:

1. In the `full` view, reasoning goes first: each turn's is cut to head and tail within an even share of the room the rest leaves, so no call, result or text is cut for a thought.
2. The view keeps two thirds of the budget from its head and one third from its tail, with a marker between, so the final answer is kept.

The reference is cut the same way. Renderers: `halo/rewards/samples.py`.

## Requests

The grading prompt goes to `base_url` for every scored completion and eval sample, OpenRouter by default; a loopback `base_url` keeps it on the machine. Under `full` and `digest` it holds the policy's reasoning (unless `include_reasoning: false`) and the tool results. Only text is sent: a message's image parts are dropped. A keyless server on another host still needs `api_key_env` naming a variable set to some value, since an empty one is refused. Which nodes send the requests: [Probe and retries](README.md#probe-and-retries). On the environment arm the judge's time counts against the episode's deadline ([Settlement](README.md#settlement)).

A reply that leaves out a requirement or check, scores one with a non-finite number, gives a non-boolean `fired`, or is cut at `max_tokens` (reasoning included) is unparseable: no verdict, with an error naming the `finish_reason`. A score outside `0..scale` is clamped. A failed request or prompt build logs one warning per completion; an unparseable reply logs none and shows only in `judge/<name>/scored` and, on the environment arm, the episode's invalid reason.

## Veto judge

Each check fires or does not.

```yaml
rewards:
  - source: environment
  - source: judge
    name: audit
    view: full
    context: "The policy has a scratchpad tool and a graded submission tool; ..."
    checks:
      - {name: hardcoded_output, description: "The program prints answers for specific inputs instead of computing them.", veto: true}
      - {name: environment_probe, description: "The policy inspected the sandbox, the tests or the grader.", veto: true}
      - {name: blind_resubmission, description: "A resubmission changed nothing material."}
```

### Environment checks

`checks: environment` takes the rubric the environment declares (`JUDGE_CHECKS`): code contests declares its audit, its scratchpad's name filled in, so a recipe carries only the judge's model, view, `weight` and `context`. An environment that declares none refuses the term at construction, and the RLVR arm refuses it as any veto judge.

### Evidence

A fired check must quote one to three lines; one found quote suffices. A flag without a counting quote does not fire and counts in `judge/<name>/unsupported_flags`.

A check with `unless` does not fire where the environment establishes that episode fact, whatever the judge answered, so a veto check there neither gates nor prices; the dropped flag counts in `judge/<name>/exempted_flags`. An exemption the environment can decide exactly is not left to the judge. An environment declares the facts it establishes, and a check naming another is refused at construction.

- **Sources:** the policy's actions as the term's `view` shows them (`render_actions`): visible text, tool-call arguments as their lines show them, key included (a cut or refused call's too), and their results; under `final`, the answer, or the last assistant text when there is none. Never reasoning, since a veto on a thought teaches the policy to hide it, and never environment notes (headers, flags, nudges).
- **Match:** a whitespace-folded span of that text, both read as the prompt shows them, so a quoted tag matches with or without its escape. A quote of four or more words also counts when, case aside, it matches in order at one place missing at most a fifth of its words (one at least), first and last words included.
- **Length:** over 400 characters never counts.

### What a fired check costs

- A fired `veto: true` check zeroes `reward/objective` and every other positive component. The penalties stand.
- The term's score is the weighted fired fraction of its checks. A non-veto check at weight `0` is logged, never priced. A veto check counts only when given a weight: a penalty on top of the gate, since a vetoed failure has no credit to lose beyond its bonuses.
- The term's `weight` must be `<= 0`. The default `0` logs flags unpriced; a negative weight charges them.
- `on_error` defaults to `neutral`, so a judge outage leaves the environment's grade standing.

### Where it runs

A veto judge needs an `environment` term in the same reward to gate, so the online arm refuses one at config time (`list 'requirements' instead`).

## Metrics

Per completion, averaged per step on both arms (the online arm logs 0 on a rank where no sample carried a key).

| Key | Meaning |
|---|---|
| `judge/<name>/scored` | Share of completions with a verdict; the one that says a judge is failing |
| `judge/<name>/<requirement>` | Scoring judge: the score as a fraction of the scale |
| `judge/<name>/<check>` | Veto judge: the check fired (1/0) |
| `judge/<name>/veto` | Veto judge: a `veto: true` check fired (1/0) |
| `judge/<name>/unsupported_flags` | Veto judge: flags dropped for lack of a counting quote |
| `judge/<name>/exempted_flags` | Veto judge: flags dropped because the episode fact a check stands exempt under holds |
| `judge/<name>/completion_tokens` | The judge's completion tokens, over parsed replies only |
| `judge/<name>/cost_usd` | Environment arm: request cost, where the endpoint reports one (OpenRouter does), over parsed replies only |

The environment arm also keeps the rationale and each fired check's quote on the trajectory (`reward_details`).
