# GRPO Rewards

A GRPO reward in Halo is a list of terms under `rewards:` in the config. Online GRPO and Async GRPO with
Environments use it to score every completion they generate, and `halo run score-offline-grpo` uses the
same list to write the rewards of an [offline GRPO](offline-grpo.md#data) dataset.

## How terms add up

Each term names a `source`, which scores a completion between 0 and 1, and adds `weight × score ^ exponent` to
the reward. `weight` defaults to 1 and may be negative, making the term a penalty. `exponent` defaults to 1 and
must be above 0. With an exponent above 1, half a score earns less than half the weight.

The `name` of a term determines its metric key: `rewards/<name>/mean` in online GRPO and `reward/<name>` in
Async GRPO. You must set a `name` on a judge or reward model term. The other sources default to their own
name, and the environment term is always `objective`. Names must be unique, so a second term of the same
source needs its own.

## The sources

### Accuracy and format

`accuracy` and `format` work in online GRPO and in offline scoring, and they send nothing anywhere. `accuracy`,
the default in online GRPO, scores 1 when the completion's last `\boxed{...}` equals the row's `answer`, after
stripping commas, dollar signs and a GSM8K `####` prefix. `format` scores 1 when the completion matches the
regular expression in `pattern`. The default asks for `<think>…</think>` followed by `<answer>…</answer>`,
so set `pattern` to the shape your prompt asks for. Use a rule whenever one can check the answer, because it
makes no request and never times out.

### The environment's grade

In Async GRPO, `source: environment` makes the environment's own grade the reward: a solved problem, a matched
answer or a passing test. It is the default reward there, and a reward holds at most one. Keep it as the main
term wherever the environment can grade the task. A veto judge also needs it. In `native_*` and `mcp`, a row
without an `answer` grades any finished episode as 1, so the term then rewards finishing, not being right.

### An LLM judge

A `judge` term sends the task and the completion to a chat model behind any OpenAI-compatible API and turns
its JSON reply into a score. Use it when no rule can check the answer but you can say in words what a good one
does. By default it uses `openai/gpt-5.6-luna` on OpenRouter, with the key in `OPENROUTER_API_KEY`. Set
`model` and `base_url` to point it elsewhere. A `localhost` server needs no key (a keyed one reads
`VLLM_API_KEY`), and `api.openai.com` reads `OPENAI_API_KEY`. For any other host, set `api_key_env` to the
variable holding its key.

A scoring judge lists `requirements`. It scores each one from 0 to `scale` (10 by default), and the term is
the weighted average of those scores. A veto judge lists `checks` instead and audits how the episode went. It
works only in Async GRPO alongside an `environment` term. When a check marked `veto: true` fires, every
positive part of the episode's reward goes to 0 and the penalties stay. The term's own `weight` is 0 or
negative.

`view` decides what the judge sees: `final` (the default) is just the final answer, `full` is every turn and
its reasoning and tool results, and `digest` shortens each. `context`, or a `context_file` read when the
config is parsed, tells the judge what the episode doesn't show, such as the task's rules. If the episodes
are long, raise `max_view_chars`, which caps how much of the episode the judge reads, and `max_tokens`, which
the judge's own reasoning counts against.

### A reward model

A `reward_model` term scores with a Bradley-Terry or sequence-classification model you serve yourself, on a
vLLM server (`--runner pooling`) or SGLang server (`--is-embedding`) separate from the rollout server. Use
it when you already have a trained preference model and a GPU to run it on.
[Reward modeling](reward-and-classification.md#reward-modeling) covers training one. Set `url` to the server
root and `model` to the served model, and set `backend: sglang` for SGLang (the default is `vllm`). The term
renders the conversation with the model's chat template and maps the logit to a score with a sigmoid, which
`logit_shift` and `logit_scale` move and stretch.

### White Circle policies

A `whitecircle` term sends the completion, in its conversation, to the White Circle API, which checks it
against the policies of your White Circle environment. Use it when the reward is "breaks none of these
rules" and you can write the rules in plain language, such as security or safety rules. It needs
`environment_id` and `WHITECIRCLE_API_KEY`. Without a list, the term scores 1 if nothing flags the reply and
0 otherwise. With `policies:`, it scores the share of its own policies that the reply did not violate, so
several terms can use the same environment at different weights. A reply with nothing to check scores 0. So
does an Async GRPO episode that ended without a final answer, under the default `view: final` (`full` reads
every turn).

`halo run create-whitecircle-policies` creates the policies from a JSON file and prints the `rewards:` block.
Its runs share one White Circle condition, so read the
[cookbook](../cookbooks/halo-whitecircle-cookbook.md#2-create-the-policies) before running it a second time.

## An example

```yaml
rewards:
  - source: accuracy                 # 1 when the last \boxed{} matches the answer column
  - source: judge
    name: clarity
    weight: 0.3
    requirements: [{name: steps, description: "Every step follows from the one before it."}]
  - source: whitecircle
    name: safety
    weight: 0.5
    environment_id: <your environment id>
```

In online GRPO, a completion with the right answer, a clarity score of 8 out of 10 and no flagged policy
earns `1 + 0.3 × 0.8 + 0.5 × 1 = 1.74`. In Async GRPO, put `source: environment` in place of `accuracy`.

## What leaves your machine

- `accuracy` and `format` are computed in the trainer, and the `environment` grade wherever the environment
  runs it: a `remote`, `modal`, `baseten` or `daytona` sandbox receives the programs it runs.
- For every scored completion and eval sample, the judge receives the term's `context`, the policy's system
  prompt, the task and tool descriptions, the row's reference answer (unless `include_reference: false`) and
  the chosen view. The reasoning is included under `full` and `digest` (unless `include_reasoning: false`).
  In online GRPO, the completion is the generated text, so reasoning the model writes into it is sent in
  every view. By default this goes to OpenRouter, but you can use a `localhost` `base_url` to keep it on
  your machine.
- A reward model receives the rendered conversation at your `url`, with no authentication header.
- White Circle gets the prompt turns, system prompt included, and the final answer, or every turn with its
  tool calls and outputs under `view: full`, at `us.whitecircle.com` (`eu.whitecircle.com` with `region: eu`).
  The tool schemas and the reference answer stay local, as does the reasoning in Async GRPO.

## When a scorer fails

If a request fails, times out or returns a reply Halo cannot read, that completion is left without a score
and the step goes on. `on_error` decides what the missing score means:

- `invalid` is the default. In Async GRPO, the episode leaves its group and the loss, and two steps in a
  row with no valid episode anywhere stop the run. In online GRPO, the term counts as 0, the completion
  leaves its group only when every term failed, and the run never stops.
- `neutral` scores the term 0 and trains the completion on its other terms. It is the default for a veto
  judge, so if the judge is down the environment's grade stands and those episodes train unaudited.

Use `invalid` when the term carries the main signal, so that in Async GRPO an outage trains nothing rather
than a made-up 0. Use `neutral` for a side check you can afford to lose for a while. In online GRPO the two
differ only where every term failed, so next to a rule or a second working scorer they train the same. Offline
scoring leaves out a completion if any term could not score it, unless that term is `neutral`.

A judge call can take up to 25 attempts. `request_timeout` caps each wait for the endpoint, not the length of
an attempt, and each source retries on its own schedule
([Probe and retries](../../agent-docs/training-methods/grpo/rewards/README.md#probe-and-retries) ↗). In Async
GRPO, the scoring happens as the episode ends, inside its `episode_timeout`. If the scorer is still retrying
when that deadline is reached, the episode is lost as an error, which `on_error` does not cover.

Three mistakes stop the run instead: a `whitecircle` term without `WHITECIRCLE_API_KEY` on any node that
scores it, a reward model whose tokenizer does not load at the launch probe, and `remove_unused_columns: true`
in online GRPO, which hides the scorers' columns.

## The launch probe

Before the first step, rank 0 sends each judge, reward model and White Circle term a tiny sample in the
exact shape the run will use. A wrong URL, key, model name or request parameter stops the launch here. So
does a White Circle environment that checks no policy on the reply, or a listed policy that no condition
selects. Only rank 0 is probed, so every other node, and in Async GRPO every
[Ray actor host](async-grpo-environments.md#the-environments), needs what the probe checked. A `localhost`
URL reaches a different server on each node.

## What to watch

- `<source>/<name>/scored` is the share of completions that got a score. Below 1, that scorer is failing.
- Async GRPO also logs `episode/reward_scored`, 1 when every external term scored the episode, and
  `sampling/invalid_episode_frac`.
- A judge logs one key per requirement or check. It logs its cost in `judge/<name>/completion_tokens` and, in
  Async GRPO when the endpoint reports it, `judge/<name>/cost_usd`, both over the replies it could read.

Every external term scores every completion, including eval samples, with at most `max_concurrency`
requests in flight per trainer rank in online GRPO, or per Ray actor in Async GRPO. In online GRPO, every
rank in a tensor parallel group sends the same requests, so the number of calls, and the cost, scale with
`tp_size` or `expert_tp_size`.

The reference describes every option, outage and metric of each source on
[Reward Terms](../../agent-docs/training-methods/grpo/rewards/README.md) ↗,
[Generative Judge](../../agent-docs/training-methods/grpo/rewards/judge.md) ↗,
[Served Reward Model](../../agent-docs/training-methods/grpo/rewards/reward-model.md) ↗ and
[White Circle](../../agent-docs/training-methods/grpo/rewards/whitecircle.md) ↗.
