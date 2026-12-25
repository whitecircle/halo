# Generative Judge

A `judge` term sends the task, one view of the episode and a rubric to an OpenAI-compatible chat model, which replies with one JSON object. A term lists exactly one rubric:

- `requirements` make a **scoring judge**: the term's score is the requirements' weight-averaged score as a fraction of `scale`.
- `checks` make a **veto judge**, which audits the process instead of scoring the answer ([Veto judge](#veto-judge)).

[Reward Terms](README.md) covers the shared term fields, `on_error` and the launch probe.

## Options

| Option | Default | Effect |
|---|---|---|
| `requirements`, `scale` | —, `10` | `{name, description, weight}` items (`weight > 0`, default 1), each scored `0..scale`; a veto judge refuses `scale` |
| `checks` | — | `{name, description, veto, weight, unless}` items; `veto` default `false`; `weight >= 0`, default 1 (0 for a veto check); `unless` an episode fact the environment establishes, under which the check does not fire. `environment` takes the checks the environment declares ([Environment checks](#environment-checks)) |
| `model`, `base_url` | `openai/gpt-5.6-luna`, OpenRouter | Any OpenAI-compatible endpoint, including a local vLLM. `api_key_env` is required for any host that is not loopback or a vendor's own |
| `api_key_env` | `OPENROUTER_API_KEY` | The key variable. If you name another one, only that key is read, and if it is unset, the launch probe fails, with no fallback. At the default, a loopback `base_url` reads only `VLLM_API_KEY` and needs none. OpenRouter's host reads only `OPENROUTER_API_KEY` and `api.openai.com` only `OPENAI_API_KEY`. Any other host is refused, so name its key here |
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

- The parts are wrapped in tags rather than headings, so a task's markdown heading or a program's comment does not look like a section of the prompt.
- Every part but `<setting>`, the term's own text, is escaped. If the quoted text contains any of these tags or `<reasoning>`, in any case, its `<` is written `&lt;`. So policy text, a tool result or a task can neither close its part nor forge a reasoning block.
- A veto judge's checks need evidence quoted from the policy's actions (its visible text, a call's arguments, a tool
  result), not from its reasoning. They include a line to read the reasoning only when the view shows it. With no
  reasoning sampled, `include_reasoning: false`, or `final`, they ask for quoted actions only.

### Views

- **`final`**: the recorded final answer ([What a scorer reads](README.md#what-a-scorer-reads)). On the online arm it is the completion's last assistant text, or none if that turn holds only calls or blank text. Without a final answer, the judge sees `(The episode ended without a final answer.)` and the last assistant turn.
- **`full`**: every turn after the prompt, numbered (`[3] assistant`). Reasoning is in `<reasoning>`, and each result is under `[4] tool name (call id)`. Each call is `→ name (call id)` with its arguments verbatim on the lines below: `key: value`, a multi-line value under `key:`, and arguments that are not a JSON object on a line of their own.
- **`digest`**: `full` with each item cut to its head, or to its head and tail for a tool result, then `Final answer:` whole.

A turn header (`full` and `digest`) notes a reasoning cap hit, an engine cut, an empty turn, or calls that are all
unknown or refused.

A turn cut mid-call shows the call as `→ name (call id; cut by the engine before the turn closed; never run)`. Its arguments are the policy's own text when the rollout decodes it, or the parser's salvage otherwise. The rollout decodes it on vLLM with thinking off, or under a reasoning cap whose close marker is one token, in training and in eval alike ([Cut tool calls](../../async-grpo/monitoring.md#cut-tool-calls)). A veto may quote such a call.

A call the environment refused unrun (past its budget, malformed, a mislabelled program, an unknown tool) is marked `→ name (call id; refused unrun; never run)`. Its arguments can still be quoted, like a cut call's, and a check's own wording says whether a refused call counts. A call to a disabled tool is not marked refused.

An environment's own note on a call (`Message.call_notes`, by call id) comes after these marks. The code contests environment uses one to say where the [scratchpad budget ran out](../../async-grpo/environments/tasks/code-contests/reward.md#audit-judge).

### The length cut

A view over `max_view_chars` is cut in two stages:

1. In the `full` view, reasoning is cut first. Each turn's reasoning keeps its head and tail within an even share of the space left after everything else, so no call, result or text is cut to make room for reasoning.
2. The view keeps two thirds of the budget from its head and one third from its tail, with a marker between, so the final answer is kept.

The reference is cut the same way. The renderers are in `halo/rewards/samples.py`.

## Requests

The grading prompt goes to `base_url` for every scored completion and eval sample. `base_url` defaults to OpenRouter, and a loopback `base_url` keeps the prompt on the machine. Under `full` and `digest`, the prompt includes the policy's reasoning (unless `include_reasoning: false`) and the tool results. Only text is sent, so image parts in messages are dropped. If you use a keyless server on another host, you still need to set `api_key_env` to a variable holding some value, since an empty one is refused. [Probe and retries](README.md#probe-and-retries) says which nodes send the requests. On the environment arm, the judge's time counts against the episode's deadline ([Settlement](README.md#settlement)).

A reply that is missing a requirement or check, scores one with a non-finite number, gives a non-boolean `fired`, or is cut at `max_tokens` (including reasoning) is unparseable. It gives no verdict, and the error names the `finish_reason`. A score outside `0..scale` is clamped. A failed request or prompt build logs one warning per completion. An unparseable reply logs no warning and shows up only in `judge/<name>/scored` and, on the environment arm, in the episode's invalid reason.

## Veto judge

Each check either fires or does not.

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

`checks: environment` uses the rubric the environment declares (`JUDGE_CHECKS`). For code contests, that is its audit with the scratchpad's name filled in, so a recipe only has to set the judge's model, view, `weight` and `context`. An environment that declares no rubric refuses the term at construction, and the RLVR arm refuses it as it does any veto judge.

### Evidence

A fired check must quote one to three lines, and one matching quote is enough. A flag without a counting quote is dropped and counted in `judge/<name>/unsupported_flags`.

A check with `unless` does not fire where the environment establishes that episode fact, regardless of the judge's answer. The environment can decide the fact exactly, so the exemption is not left to the judge. A veto check there neither applies the veto nor adds a penalty. The dropped flag is counted in `judge/<name>/exempted_flags`. An environment declares the facts it establishes, and a check that names another fact raises at construction.

- **Sources:** a quote comes from the policy's actions as the term's `view` shows them (`render_actions`): its visible text, its tool-call arguments as their lines show them, key included, and the results. A cut or refused call's arguments count too. Under `final` the source is the answer, or the last assistant text if there is none. Reasoning is not a source, because a veto on a thought would teach the policy to hide it. Neither are environment notes (headers, flags and nudges).
- **Match:** a quote matches a whitespace-folded span of that text, both read as the prompt shows them, so a quoted tag matches with or without its escape. A quote of four or more words also matches when, case aside, its words appear in order in one place, first and last words included. Up to a fifth of the words may be missing there, and one always may.
- **Length:** a quote over 400 characters does not count.

### What a fired check costs

- A fired `veto: true` check zeroes `reward/objective` and every other positive component, while the penalties
  stand.
- A term's score is the weighted fired fraction of its checks. A non-veto check at weight `0` is logged but does not contribute to the score. A veto check only counts if given a weight, and its weight is a penalty added on top of the gate, since a vetoed failure has no credit to lose beyond its bonuses.
- The term's `weight` must be `<= 0`. The default `0` logs flags without a penalty, and a negative weight turns them into a penalty.
- `on_error` defaults to `neutral`, so a judge outage leaves the environment's grade standing.

### Where it runs

A veto judge requires an `environment` term in the same reward to gate on, so the online arm rejects one at config time (`list 'requirements' instead`).

## Metrics

Metrics on both arms are per completion and averaged per step, and the online arm logs 0 on a rank where no sample
carried a key.

| Key | Meaning |
|---|---|
| `judge/<name>/scored` | Share of completions with a verdict; it drops when a judge is failing |
| `judge/<name>/<requirement>` | Scoring judge: the score as a fraction of the scale |
| `judge/<name>/<check>` | Veto judge: the check fired (1/0) |
| `judge/<name>/veto` | Veto judge: a `veto: true` check fired (1/0) |
| `judge/<name>/unsupported_flags` | Veto judge: flags dropped for lack of a counting quote |
| `judge/<name>/exempted_flags` | Veto judge: flags dropped because the episode fact in the check's `unless` holds |
| `judge/<name>/completion_tokens` | The judge's completion tokens, over parsed replies only |
| `judge/<name>/cost_usd` | Environment arm: request cost, where the endpoint reports one (OpenRouter does), over parsed replies only |

The environment arm also keeps the rationale and each fired check's quote on the trajectory (`reward_details`).
