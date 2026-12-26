# Reasoning Budgets

The chat template only tells the model the episode's effort level, and nothing else about its reasoning. A level's
profile can set a reasoning budget and price for the whole episode, which the trainer charges against. The engine's
per-turn reasoning cap is run-wide and the same at every level. No budget, price or cap is put in the prompt.

## Effort levels

| Knob (`environment_kwargs`) | Default | Effect |
|---|---|---|
| `reasoning_effort` | `null` on `EnvironmentBase`, `medium` on `code_contests` | `low` / `medium` / `high` / `random` / `null` |
| `reasoning_effort_profiles` | empty at every level | per-level keys |

- `random` draws one level for the whole generation group, so the group shares its conditioning. In an eval
  round, it draws from the problem's text. That way, every checkpoint scores the problem at the same level.
- A row can carry its own level, which reaches its episode as a `reasoning_effort` column named in
  `context_fields`. That takes precedence over the environment's `reasoning_effort`. If the cell is null, the
  environment's value is used.
- If the environment's level is `random`, the trainer replaces the level of every row with the group's draw,
  in training and in its eval rounds. Otherwise, and in the standalone eval, the row's cell is read. A cell
  that is not `low`, `medium`, `high` or null raises, because a row's own `random` would draw differently
  across its group. The training script checks every rank's rows at startup and refuses such a cell, whatever
  the environment's level. The standalone eval draws from the problem's text only for a missing or null cell.
- Only levels that the environment draws can switch on the [reasoning length terms](#reasoning-length-reward)
  ([Construction checks](#construction-checks)). If a level is only set by a row, it is priced only if a drawn
  level is.
- A profile takes `reasoning_budget` (an int ≥ 0) and `reasoning_price` (≥ 0), the
  [reasoning length terms](#reasoning-length-reward). Environment classes add keys, such as tool budgets for
  code contests ([Reasoning effort](environments/tasks/code-contests/README.md#reasoning-effort)).
- The environment raises at construction if it gets an unknown level or key, a value below its minimum, a
  non-int count, or a `reasoning_price` without a `reasoning_budget`.

## Effort templates

Most families' stock templates do not state a level, so their RL runs pin an effort template. The file is the hub
template cut to text-only tool use, plus one system line read off `reasoning_effort`. It also reads `preserve_thinking`
where the hub template renders an empty reasoning block on a past turn. Set `chat_template:` and
`force_chat_template: true`, and serve the same file (`VLLM_CHAT_TEMPLATE` or `SGLANG_CHAT_TEMPLATE` in the compose
files; [Chat template](episodes.md#chat-template)). Each family's page says where its file renders differently from its
hub template.

| Family | `jinja-templates/…` | Level line | `enable_thinking: false` |
|---|---|---|---|
| [gpt-oss](../../models/gpt-oss.md#chat-template) | `gpt-oss/gpt-oss-harmony.jinja` | native, `medium` when none is passed | refused: always reasons |
| [Qwen3 (hybrid)](../../models/qwen3.md#rl-chat-template) | `qwen3/qwen3-reasoning-effort.jinja` | below | closes the block |
| [Qwen3 Instruct-2507](../../models/qwen3.md#rl-chat-template) | `qwen3/qwen3-instruct-2507-reasoning-effort.jinja` | below | refused: never reasons |
| [Qwen3.5](../../models/qwen3_5.md#rl-chat-template) | `qwen3/qwen3.5-reasoning-effort.jinja` | below | closes the block |
| [Qwen3.6](../../models/qwen3_5.md#rl-chat-template) | `qwen3/qwen3.6-reasoning-effort.jinja` | below | closes the block |
| [Qwen3.8-27B](../../models/qwen3_5.md#rl-chat-template) | `qwen3/qwen3.8-reasoning-effort.jinja` | native: `low`, `medium`; `high` as `xhigh` | closes the block, states no level |
| [GLM-4.7-Flash](../../models/glm4.md#rl-chat-template) | `glm/glm4.7-reasoning-effort.jinja` | below | closes the block |
| [GLM-5.3-Flash](../../models/glm5-next.md#rl-chat-template) | `glm/glm5.3-reasoning-effort.jinja` | below, in place of the hub's level turn | refused: always reasons |
| [Gemma 4](../../models/gemma4.md#rl-chat-template) | `gemma4/gemma4-reasoning-effort.jinja` | below | drops `<\|think\|>` and closes the channel, past turns too |
| [Laguna](../../models/laguna.md#rl-chat-template) | `laguna/laguna-reasoning-effort.jinja` | below | closes the block |
| [Step-3.7 Flash](../../models/step3p7.md#rl-chat-template) | `step3p7/step3.7-reasoning-effort.jinja` | native: `Reasoning: <level>` | refused: always reasons |
| [LFM-2 MoE](../../models/lfm2.md#rl-chat-template) | `lfm2/lfm2-reasoning-effort.jinja` | below | refused: never reasons |
| [Ling 2.0](../../models/bailing.md#rl-chat-template) | `ling/ling-reasoning-effort.jinja` | below | refused: never reasons |
| [Muse Glimmer](../../models/muse-glimmer.md#recipe-settings) | `muse-glimmer/muse-glimmer-reasoning-effort.jinja` | native: `Reasoning strength: <level>.` | refused: the level is its one reasoning switch |

The Qwen3.5, Qwen3.6, Qwen3.8, GLM-5.3, Laguna and Step-3.7 files render an empty block on a past turn by default. A run
on one of them that carries no reasoning sets `rollout_chat_template_kwargs: {preserve_thinking: false}`. With reasoning
on and none carried, a history of empty blocks leads a model to end its turn inside its reasoning.

A family that never reasons still needs the level line, because nothing else tells the policy which level's contract it
runs under (code contests' tool budgets). Such a run keeps `rollout_thinking: true`, serves no reasoning parser and
does not set a reasoning length term, which would read every episode as reasoning nothing.

| Level | Line |
|---|---|
| `low` | `Reasoning effort: low. Keep your reasoning short: take the most direct approach and act on it.` |
| `medium` | `Reasoning effort: medium. Reason as far as the problem needs, without exhaustive exploration.` |
| `high` | `Reasoning effort: high. Reason thoroughly: weigh alternatives and check your work before you act.` |

For any other level, the line is just `Reasoning effort: <level>.`. If the render has no level, there is no
line.

`reasoning_effort` is sent as a top-level field on the request. On SGLang, it is copied into
`chat_template_kwargs`. The trainer's own renders also use it, and `rollout_chat_template_kwargs` refuses it.

Effort templates are not enabled by default, so you can use a stock template as-is. Before any server check,
the training script checks the run's template and refuses each setting that the template cannot render
(`verify_rollout_template`).

- **Levels** (`verify_template_states_effort`): the script refuses a template that raises at a level an episode can run
  at: the environment's levels, including a fixed one, and the levels set by the dataset's rows. Under
  `reasoning_effort: random`, or where the rows set a level other than the environment's, it also refuses a template
  that renders the same generation prompt at two of those levels. A template that takes a level with thinking on and
  raises at it beside `enable_thinking: false`, as Qwen4's does, gets an error that names `rollout_thinking: false`.
- **`rollout_thinking: false`**: the script refuses a template that renders one generation prompt either way
  (`verify_template_closes_thinking`, [below](#thinking-off)).
- **`carry_reasoning: true`**: the script refuses a template that drops a tool-calling turn's reasoning, as the harmony
  file does (`verify_template_carries_reasoning`).
- **`preserve_thinking`**: the script refuses a template that renders a probe tool loop the same with the setting and
  without it, as the stock Qwen3.6 template does at `false`. The probe holds turns with and without reasoning on both
  sides of a user turn (`verify_template_reads_preserve_thinking`).

## Thinking off

The policy is sampled without a reasoning block under `rollout_thinking: false`, so its visible messages and
tool calls are all it produces
([AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig)). With the code-contests
[notes harness](environments/tasks/code-contests/tools.md#notes), the policy does its work in its notes, and
its message is a status line. The template still states the effort level, and a profile's non-reasoning keys
(code contests' tool budgets) still hold, so effort levels apply here too.

- The config adds `enable_thinking: false` to `rollout_chat_template_kwargs`. That is passed with every
  request, and is also used in the trainer's own renders. Unless the request has its own `enable_thinking` in
  its kwargs, vLLM derives it from the top-level `reasoning_effort`. The qwen3 reasoning parser in vLLM treats
  a turn under `enable_thinking: false` as content.
- The chat template must read the switch. Before any server check, the training script renders a generation
  prompt with `enable_thinking` false and true, and refuses the template if it renders both the same way. The
  [effort templates](#effort-templates) that read the switch close the block in the same way as their hub
  version. If the template is from a family that always reasons, or never does, it renders the same prompt
  either way, and it is refused.
- Serve the same file and leave the rest of the server flags as they are, including `--reasoning-parser`. The
  [startup probe](episodes.md#chat-template) refuses a server if it does not answer the probe, or if the
  generation prompt it renders differs from the trainer's in any way. The request carries the switch, so there
  is no derived toggle that can explain a difference.

The following settings read reasoning that no turn has, so they are refused at config parse time:

- `reasoning_floor` above 0: an episode with no reasoning is below its budget by the whole amount, so every
  failed episode would be charged at full weight, which would push the policy back toward reasoning.
- `reasoning_price_cap` other than the default, and `reasoning_terms_in_failed_groups`.
- `rollout_max_thinking_tokens` and `rollout_max_answer_tokens`: a cap counts a turn's sampled tokens as
  reasoning up to a close that the turn never writes.

The training script, the trainer constructor and any eval that loads the training config all call the
environment's `reject_settings_without_thinking`. This also refuses:

- A `carry_reasoning` setting. There is no reasoning to send back, because no turn reasons.
- A `reasoning_budget` or `reasoning_price` in any level's profile.
- Code contests without the [notes harness](environments/tasks/code-contests/tools.md#notes), because the
  reply rule of the task then leaves a policy that doesn't reason nowhere to work.

## Reasoning cap

`rollout_max_tokens` bounds the whole turn, reasoning and answer together.

The run-wide per-turn reasoning cap is `rollout_max_thinking_tokens` (vLLM's `thinking_token_budget`). Past
that cap, a turn may generate at most `rollout_max_answer_tokens` ([Answer room](#answer-room)). The types and
defaults are in [AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig).

- The cap on reasoning length is `rollout_max_thinking_tokens`, or
  `rollout_max_tokens − rollout_max_answer_tokens` if that is not set. If neither is set, there is no cap. On
  hitting the cap the engine closes the reasoning, even if it is in the middle of a thought.
- The total length of a turn is `rollout_max_tokens`, or the cap plus `rollout_max_answer_tokens` if that is
  smaller. An episode output budget reduces the cap and total of a late turn
  ([Trajectory length](episodes.md#trajectory-length)).
- Setting either knob to a value that is not in `[1, rollout_max_tokens)` is refused when the config is
  parsed.
- On vLLM, you need a reasoning parser on the server for a cap. The server enforces the cap on the image's
  Model Runner V2 ([Rollout Servers](../../infrastructure/rollout-servers.md#vllm)).
- Under the `qwen3` parser, the engine counts from the last `<think>` in the prompt and the turn. If a turn
  starts a chat turn of its own after its reasoning was forcibly closed, it writes a new `<think>`, which is
  counted and cut again. The trainer only counts the reasoning of the turn up to its first close. Stop turns
  on `<|im_start|>` (`rollout_stop_tokens`), as in the Qwen3.6 code-contests recipes.
- For Mistral 4, a vLLM cap is refused at trainer construction and when an eval loads a training config. The
  family is served through vLLM's `mistral_common` tokenizer. This tokenizer encodes the `[THINK]` and
  `[/THINK]` markers as plain text, so the budget would never start counting
  ([Mistral4](../../models/mistral4.md#serving)). Such families are listed in
  `UNENFORCEABLE_THINKING_BUDGET_MODEL_TYPES`, on the vLLM client (`halo/weight_sync/clients/vllm.py`).

### Answer room

`rollout_max_answer_tokens` limits what a turn can generate past its reasoning cap. Without it, a turn whose
reasoning the engine closed can keep reasoning in its visible output (comment lines in a tool call, for example)
until `rollout_max_tokens` cuts it off.

The answer room is `rollout_max_tokens` less the cap, or `rollout_max_answer_tokens` where that is smaller.
Without a cap, it is the whole turn. The model is never told what it is.

### SGLang

SGLang doesn't accept `thinking_token_budget`, the vLLM field that carries the cap.

- `rollout_max_thinking_tokens` is refused when the config is parsed.
- The cap that `rollout_max_answer_tokens` implies is dropped from the request, with one warning per process,
  so nothing caps reasoning below `rollout_max_tokens`. The knob then only sets the answer room that an output
  budget keeps for a late turn.
- The level is still passed to the template, and only the [reasoning length terms](#reasoning-length-reward)
  hold down reasoning length.

## Thinking-cap metric

`episode/thinking_cap_turns` is the number of turns whose reasoning (sampled ids through
`rollout_reasoning_end_token`) reached the reasoning cap of the run. If an output budget leaves a late turn
with a narrower cap, this metric ignores that cap.

It is only logged on a capped vLLM run with `train_on_sampled_tokens` and a `rollout_reasoning_end_token` that
encodes to a single added token. gpt-oss needs six tokens to move into the final channel, so it does not log
this metric, and neither do the standalone eval scripts.

## Reasoning length reward

Two trainer-side terms are added to the task reward before advantages are computed. Both compare an episode's reasoning
tokens, summed over its turns, with its level's `reasoning_budget`. The price charges an episode for the tokens past the
budget, and the floor charges a failed episode for its shortfall under it.

In each level's profile, `reasoning_budget` is the number of reasoning tokens an episode gets free (`0` prices every
token), and `reasoning_price` is the reward units charged per 1,000 reasoning tokens past it (`0` turns it off).
`reasoning_price_cap` is the most the price charges one episode, `reasoning_floor` weighs the [floor](#floor), and
`reasoning_terms_in_failed_groups` charges both terms in a [failed group](#failed-groups) too. Both terms are off by
default. Types and defaults are in [AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig).
The per-level keys go in the effort profiles, the rest at the top level:

```yaml
environment_kwargs:
  reasoning_effort: random
  reasoning_effort_profiles:
    low: {reasoning_budget: 40000, reasoning_price: 0.008}
    medium: {reasoning_budget: 50000, reasoning_price: 0.006}
    high: {reasoning_budget: 60000, reasoning_price: 0.004}
reasoning_floor: 0.25
```

- Only reasoning tokens are counted, so the model's visible output, code and tool calls are free. An episode
  whose level has no budget set is not charged for either term.
- The price is 0 inside the budget and the floor is 0 past the budget, so an episode pays at most one of the
  two terms. A short solve pays neither, so the policy can stay terse on easy problems.
- If you use `drop_degenerate_groups` (the default), both terms only contribute to the gradient through groups
  that the environment's reward separates, because the drop leaves these terms out of its comparison
  ([Advantages](objective.md#advantages)).
- Watch `reward/reasoning_price` and `reward/reasoning_floor`, which are each logged while their term is on.

### Price

An episode over budget, including a solve, is charged
`-min(reasoning_price_cap, price × (tokens − budget) / 1000)`.

- Price the lowest level of reasoning most highly, so the same trace costs the most where you asked for the
  least reasoning.
- At `reasoning_budget: 0` every token is priced, so group-relative advantages then reward the sibling that
  reasons less, regardless of outcome. Pair the price with the floor, under which a failed episode loses less
  the closer its reasoning comes to the budget. `tests/cpu/config/test_env_grpo_reward_economy.py` checks this
  property of every shipped recipe.

### Floor

A baseline episode that earned no objective and reasoned under its level's budget is charged
`-reasoning_floor × (budget − tokens) / budget`. An episode that did not reason pays the whole weight.

- The floor is never applied to a solve, or to an episode that is outside the group baseline or has no
  assistant turn.
- It is computed on the total, not on a per-turn average, so an extra short turn never reduces the score.
- This is the only term that rewards more reasoning, so it can reward padding the reasoning in failing
  episodes. Watch the first-submission pass rate against the reasoning length.

### Failed groups

A training group with no baseline episode that earned the objective (a positive `reward/objective`; a veto zeroes
it) is not charged either term.

- Shaping and judge terms can still separate a group like this, so it can train. If the length terms were charged
  there, they would be most of what distinguishes its attempts, and the advantage would train reasoning length, not
  the task, wherever the task is out of reach.
- A group with at least one success is charged in full, including its failures. Eval episodes are
  always charged.
- `outcome/reasoning_terms_waived_frac` logs the waived share of training episodes.
- `reasoning_terms_in_failed_groups: true` charges both terms in failed groups too.

### Construction checks

When the trainer is constructed, it reads the levels the environment can draw (all three under `random`) and
refuses:

- a profile `reasoning_budget` or `reasoning_price` while the environment's `reasoning_effort` is unset;
- `reasoning_price_cap` off its default while no drawn level prices reasoning, or
  `reasoning_terms_in_failed_groups` while no drawn level prices reasoning and the floor is off;
- `reasoning_floor` while the environment draws no level, or while a drawn level sets no `reasoning_budget`
  above 0;
- a drawn level's `reasoning_budget` that neither its price nor the floor reads;
- `reasoning_budget` or `reasoning_price` in `rollout_chat_template_kwargs`, where the template could state
  it;
- the floor, and the price while failed groups are waived, if the reward prices no success above zero (no
  environment term, or one of weight ≤ 0), because every episode would read as failed.

### Sizing

Keep `reasoning_price_cap` and `reasoning_floor` each below what the environment charges for the decisions it prices.
An episode pays at most one of them, so a failed episode pays at most the larger. The code-contests recipes keep both
below the charge for one more failed submission, which is itself below the charge for running out
([Shipped recipes](environments/tasks/code-contests/README.md#shipped-recipes)).
