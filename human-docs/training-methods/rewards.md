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

You can use `accuracy` and `format` in online GRPO as well as in offline scoring. They don't send anything
anywhere.

The default in online GRPO is `accuracy`. It is 1 if the last `\boxed{...}` in the completion is equal to the
row's `answer`, after removing commas, dollar signs and a GSM8K `####` prefix.

`format` is 1 if the completion matches the regular expression in `pattern`. The default pattern asks for
`<think>…</think>` followed by `<answer>…</answer>`, so change it to the shape your prompt asks for.

If a rule can check the answer, use it, because a rule doesn't make any requests and never times out.

### The environment's grade

In Async GRPO, `source: environment` makes the environment's own grade the reward, whether that's a solved
problem, a matched answer or a passing test. It's the default reward in Async GRPO, and a reward can hold only
one such term. Use it as the main term whenever the environment can grade the task. It's also required if you
have a veto judge. In `native_*` and `mcp`, if a row doesn't have an `answer`, any finished episode is graded
1, so the reward is then for finishing, not for being right.

### An LLM judge

A `judge` term sends the task and the completion to a chat model behind any OpenAI-compatible API, and turns
its JSON reply into a score. Use it when no rule can check the answer, but you can describe in words what a
good answer does.

By default, it uses `openai/gpt-5.6-luna` on OpenRouter. It reads the key from `OPENROUTER_API_KEY`. To use a
different model or provider, set `model` and `base_url`. If you set `base_url` to a server on `localhost`, no
key is needed, unless the server is keyed, in which case the judge reads `VLLM_API_KEY`. If you set `base_url`
to `api.openai.com`, it reads `OPENAI_API_KEY`. For any other host, set `api_key_env` to the name of the
environment variable that holds the key.

A scoring judge lists `requirements`. It scores each requirement from 0 to `scale` (10 by default), and the
term is the weighted average of those scores.

A veto judge lists `checks` instead and audits how the episode went. It only works in Async GRPO, together
with an `environment` term, and its own `weight` is 0 or negative. If a check marked `veto: true` fires,
every part of the episode's reward that is positive goes to 0, but the penalties are left alone.

The `view` parameter controls what the judge sees: `final` is just the final answer (the default), `full` is
every turn including its reasoning and tool results, and `digest` shortens each. You can add `context`, or a
`context_file`, which is read when the config is parsed, to tell the judge about things that are not visible
in the episode, like the rules of the task. If your episodes are long, raise `max_view_chars`, which caps how
much of the episode the judge reads, and `max_tokens`, which the judge's own reasoning counts against.

### A reward model

A `reward_model` term scores with a Bradley-Terry or sequence-classification model that you serve yourself.
It runs on a vLLM server (`--runner pooling`) or an SGLang server (`--is-embedding`), separate from the
rollout server. Use it if you already have a trained preference model and have a GPU to run it on. To train
one, see [Reward modeling](reward-and-classification.md#reward-modeling).

Set `url` to the root of the server and `model` to the model that is served on it. If you are using SGLang,
set `backend: sglang` (the default is `vllm`).

The term uses the model's chat template to render the conversation, then maps the logit to a score with a
sigmoid. You can use `logit_shift` and `logit_scale` to move and stretch that sigmoid.

### White Circle policies

A `whitecircle` term asks the White Circle API to check the completion, in its conversation, against the
policies of your White Circle environment. It's a good fit when the reward is "breaks none of these rules"
and you can write the rules in plain language, such as security or safety rules. The term needs
`environment_id` and `WHITECIRCLE_API_KEY`.

If you don't pass a list, the term is 1 if nothing flags the reply and 0 otherwise. If you pass one with
`policies:`, the term is the share of its own policies that the reply did not violate, so you can use
several terms with the same environment, each at a different weight.

A reply that has nothing to check scores 0. The same is true for an Async GRPO episode that ended without a
final answer, under the default `view: final` (`full` reads every turn).

`halo run create-whitecircle-policies` creates the policies listed in a JSON file and prints the `rewards:`
block. Its runs all use the same White Circle condition, so read the
[cookbook](../cookbooks/halo-whitecircle-cookbook.md#2-create-the-policies) before you run it a second time.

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

- `accuracy` and `format` are computed in the trainer. The `environment` grade is computed wherever the
  environment runs it, so a `remote`, `modal`, `baseten` or `daytona` sandbox gets the programs it runs.
- For every scored completion and eval sample, the judge gets the term's `context`, the policy's system
  prompt, the task and tool descriptions, the row's reference answer (unless `include_reference: false`) and
  the chosen view. The reasoning is included under `full` and `digest`, unless `include_reasoning: false`. In
  online GRPO the completion is the generated text, so any reasoning the model writes into it is sent in every
  view. By default this goes to OpenRouter, but you can use a `localhost` `base_url` to keep it on your
  machine.
- A reward model gets the rendered conversation at your `url`, with no authentication header.
- White Circle gets the prompt turns, including the system prompt, and the final answer. Under `view: full` it
  gets every turn with its tool calls and outputs instead of only the final answer. The data goes to
  `us.whitecircle.com`, or to `eu.whitecircle.com` with `region: eu`. The tool schemas and the reference
  answer stay on your machine, as does the reasoning in Async GRPO.

## When a scorer fails

If a request fails, times out or returns a reply Halo cannot read, the completion is left without a score
and the step continues. `on_error` decides what a missing score means:

- `invalid` is the default. In Async GRPO, the episode leaves its group and the loss. If no valid episode
  is left anywhere two steps in a row, the run stops. In online GRPO, the term counts as 0, the completion
  leaves its group only if every term failed, and the run never stops.
- `neutral` scores the term 0 and trains on the completion with its other terms. It is the default for a
  veto judge, so if the judge is down the environment's grade stands and those episodes are trained on
  unaudited.

Use `invalid` for the term that carries the main signal. That way, in Async GRPO, an outage trains nothing
rather than a made-up 0. Use `neutral` for a side check that you can afford to lose for a while.

In online GRPO, the two only differ where every term failed, so next to a rule or a second scorer that is
working, they train the same. In offline scoring, a completion is left out if any term could not score it,
unless that term is `neutral`.

A judge call can take up to 25 attempts, and each source retries on its own schedule
([Probe and retries](../../agent-docs/training-methods/grpo/rewards/README.md#probe-and-retries) ↗).
`request_timeout` limits how long each wait for the endpoint can take, but it does not limit the length of an
attempt.

In Async GRPO, the scoring happens as the episode ends and has to fit in the `episode_timeout`. If the scorer
is still retrying when that deadline is reached, the episode is lost as an error, which is not covered by
`on_error`.

The run stops instead if you use a `whitecircle` term and any node that scores it has no
`WHITECIRCLE_API_KEY`, if a reward model's tokenizer does not load at the launch probe, or if you set
`remove_unused_columns: true` in online GRPO, which hides the scorers' columns.

## The launch probe

Before the first step, rank 0 sends a tiny sample to each judge, reward model and White Circle term, in
the exact shape the run will use. This is where a wrong URL, key, model name or request parameter stops
the launch. The launch also stops here if a White Circle environment checks no policy on the reply, or if
no condition selects a policy you listed.

Only rank 0 is probed, so everything the probe checked also has to work on every other node, and in Async
GRPO on every [Ray actor host](async-grpo-environments.md#the-environments). A `localhost` URL reaches a
different server on each node.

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
