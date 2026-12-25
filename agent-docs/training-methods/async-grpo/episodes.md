# Episodes

An episode is one multi-turn conversation: the engine samples an assistant turn, the environment responds, and the
loop continues until a final answer, `max_turns`, or a spent budget. The knobs are top-level
[`AsyncRolloutConfig`](../../reference/configuration-reference.md#asyncrolloutconfig) fields, except
`carry_reasoning`, `max_length_cutoff_recoveries` and `length_cutoff_penalty`, which go in `environment_kwargs`,
`max_turns`, which goes in `EnvironmentConfig`, and `max_prompt_length`, `chat_template` and `force_chat_template`,
which are script arguments. Reasoning budgets have [their own page](reasoning.md).

## Sampling

`rollout_temperature`, `rollout_top_p`, `rollout_top_k`, `rollout_min_p` and `rollout_repetition_penalty` control
the engine's sampling. [AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig)
documents their ranges and the cuts refused under a sequence-level ratio
([Trust region masks](objective.md#trust-region-masks)). Rollout and eval requests send all five, so the model's
`generation_config.json` defaults are never used. TRL's own sampling fields do not reach a sampler and are
refused if set ([Rollout backend](setup.md#rollout-backend)).

## Trajectory length

`rollout_max_tokens` caps a single turn, reasoning and answer together. `rollout_max_episode_tokens` caps the total
sampled across an episode's assistant turns, including recovery turns. An episode that uses up its `max_turns`
([per environment](environments/README.md#registry)) ends truncated. `max_prompt_length` drops dataset rows whose
rendered prompt is longer than this, and `max_train_row_tokens` bounds the memory a training row uses.

### Episode output budget

`rollout_max_episode_tokens` is enforced per turn and is never stated to the model.

- A turn's `max_tokens` is its own cap or the episode's remaining budget, whichever is smaller, and its reasoning
  cap is reduced by the same amount so the turn keeps its [answer room](reasoning.md#answer-room).
- An episode left with less than that room ends truncated and is settled like a `max_turns` overflow. Watch
  `episode/output_budget_exhausted`.
- The budget is passed as `max_tokens`, so it applies on both engines.

### Context window

The trajectory is never truncated, and a row over the model's context window raises on every rank together. The
startup check warns when the worst-case episode overflows the served window
([Rollout backend](setup.md#rollout-backend)), so size `rollout_max_episode_tokens` to fit. The check counts the
environment's system prompt and tool schema as the chat template renders them, and a template that cannot render
that preamble fails the run at startup.

An episode that outgrows the served window ends on what it earned, as in an [eval](evaluation.md), so the longest
failures keep their row and reward. `episode/context_overflow` counts them. Such an episode is never sent to an
external reward term. Each term scores 0 for it, and that alone never takes it out of the group
([Settlement](../grpo/rewards/README.md#settlement)). SGLang refuses a request whose prompt plus `max_tokens` exceeds
the window, while vLLM clamps `max_tokens`, so on SGLang an episode like this ends up to `rollout_max_tokens` earlier.
Under `train_on_sampled_tokens: false`, its whole render can exceed the window, ending on a tool result no engine
served, and the episode then leaves the batch instead of raising.

You cannot set `max_completion_length` here. The script pins it to `rollout_max_tokens` (TRL only reads it as
the `dr_grpo` normalizer) and raises if you set it to another explicit value.

### Training-row cap

If a per-turn row exceeds `max_train_row_tokens` (prompt plus completion), it leaves the batch while the rest of the
episode's turns train. A whole-trajectory row over the cap trains at zero weight. Setting the cap logs
`sampling/rows_over_cap_frac`, the share of rows left out.

The episode budget leaves tool output between turns unbounded, so it does not replace this cap.

On an EP group spanning NVLink domains, the load-time dispatch gate also uses the cap as its row length, with
`per_device_train_batch_size` rows (and `per_device_eval_batch_size` where an evaluation runs). If the cap is
not set, the gate uses the context window and refuses above the cross-node 8,192 tokens per rank
([DeepEP](../../infrastructure/deepep.md#dispatch-token-ceiling)).

## Tool calls

Native-tool environments send their `tools` schema, so the server needs the matching `--tool-call-parser`.
[Rollout Servers](../../infrastructure/rollout-servers.md#running-it) gives the value for each family.

- A server with no parser is refused at startup ([Startup preflight](../../infrastructure/rollout-servers.md#startup-preflight)).
- A wrong parser leaves the calls as text, with no `tool_calls`, so each turn looks like a final answer and
  the episodes tie. The run raises once `tool_parser_watch_rounds` rounds (default `2`) contain the
  template's call opening in a turn's text and no call parses anywhere. A parsed call switches the watch off
  for the rest of the run ([Tool parsers](../../infrastructure/rollout-servers.md#running-it)).
- [ReAct](environments/protocols/react.md) environments send no `tools` and are served without a parser.

`rollout_stop_tokens` (default empty) lists special-token strings to send as `stop_token_ids`. Use it for a tool-call
terminator that the served `generation_config.json`, the server's only other source of stop ids, may not list
([Collators](../../data/collators.md#eos-pad-and-the-response-template)). For example, gpt-oss with harmony disabled
ends a call with `<|call|>` and hallucinates the result if neither source stops it there, so the gpt-oss recipes set
`["<|call|>"]`. On a tool environment, trainer construction refuses a family whose terminator is not an eos token and
is not listed in either the checkpoint's generation config or `rollout_stop_tokens`. An unknown name raises there too.

## Unproductive turns

A turn is unproductive when it is:

- **cut**: the engine stopped it at its token cap;
- **empty**: the model ended it with neither a tool call nor visible content;
- **rejected**: every tool call named a nonexistent tool or was refused without running
  ([Untrainable turns](environments/protocols/native-tool-use.md#untrainable-turns)).

Such a turn is handled this way:

- A cut or empty turn is retried with a nudge message, within `max_turns` and `max_length_cutoff_recoveries`. The two
  kinds share the second cap, and `null` leaves only `max_turns`. A rejected turn is answered with the refusals. It uses
  up a turn but does not count toward that cap.
- If the turn it answers had reasoning, the nudge also says that a call written inside the reasoning is not run.
  Otherwise it says the same without mentioning reasoning.
- Every cut turn is counted under `episode/length_cutoff_turns`, and every empty one under `episode/empty_turns`,
  including the turn that ends the episode. Under the native protocol, a turn cut at its token cap with a tool call
  that the server's parser salvaged is also counted under `episode/length_cutoff_in_call_turns`.
- The native protocol charges `length_cutoff_penalty` (default `0`) per recovered cut or empty turn
  ([Native tool-use](environments/protocols/native-tool-use.md#reward)).
- An unproductive turn ends the episode truncated, settled like a `max_turns` overflow, if it is past the cap, on the
  episode's last turn, or on the last turn the output budget affords.
- The rows of unproductive turns train only under a negative advantage
  ([Untrainable turns](objective.md#untrainable-turns)).
- The engine's next request leaves out a cut or empty turn that shows nothing (no visible text, no tool call, no
  carried reasoning), because Mistral's templates raise on an empty assistant message. If a nudge then follows a user
  turn, it is joined to that turn. The trajectory and the turn's row keep the turn. The
  [single re-tokenized row](objective.md#single-row-fallback) renders what the request showed, so a later turn trains
  after the context the engine read. Under carried reasoning, a turn whose only output is a thought appears in its
  retry's request and in no later one, so the single row invalidates the episode when that retry trains
  ([Single-row fallback](objective.md#single-row-fallback)).

The next turn runs under the same caps as any other. With [carried reasoning](#carried-reasoning), a retry continues
the thought from where it was cut, so a per-turn cap only binds once `length_cutoff_penalty` charges cuts.

### Engine aborts

An engine abort never reaches the environment. The actor re-issues the turn up to `max_retries` times (default `3`),
then the episode errors into a masked row.

## Carried reasoning

`carry_reasoning: true` (default off) sends the latest assistant turn's reasoning back, so the next turn continues
that thought. Earlier turns stay visible text, so a request grows by at most one turn's reasoning.

- The trainer refuses it under `rollout_backend: sglang`, where it is unverified.
- If carried reasoning or a reasoning term is on and a step's turns carry no reasoning, the trainer warns once.
  The server most likely runs without a reasoning parser.
- The template controls where a carried thought is rendered. The stock Qwen3.6 template renders it only on turns after the last user message, so a recovery nudge leaves it unrendered unless you set `rollout_chat_template_kwargs: {preserve_thinking: true}`. The stock Qwen3.5 template has no such variable, while the shipped Qwen3.6 effort template always renders it. With thinking on and `preserve_thinking: false`, it renders no block for a turn without reasoning ([RL chat template](../../models/qwen3_5.md#rl-chat-template)).

## Chat template

Two setups are safe:

- **Built-in** (default): set no `chat_template:` on the trainer and no `--chat-template` on the server, so both load
  the checkpoint's.
- **Custom**: set `chat_template: <file>.jinja` and `force_chat_template: true` on the trainer and
  `--chat-template <same file>` on the server. The file must be visible inside the server's container
  (`/jinja-templates/…` under either compose file). A relative path raises at server start, and
  `restart: unless-stopped` then restarts the server in a loop.

Rows train on the engine's prompt ids, so a mismatch is invisible in the loss. The startup probe asks each server to
render a no-tool prompt under two of the run's contracts, and refuses one whose prompt does not change with the level
where the trainer's does, because the reasoning terms would then charge for a contract the model never read.

Any other difference in the first contract logs a warning with the first differing token, because the engine also
derives a thinking toggle that the trainer's render does not have. With [thinking off](reasoning.md#thinking-off), the
request carries that toggle, so a difference at any probed level is refused, as is an unanswered probe or a reply
without prompt ids. With thinking on, an unanswered probe is skipped with a warning. If the trainer's template cannot
render the probe, it is also skipped with a warning.

A `chat_template:` that differs from the one the checkpoint ships raises unless you set `force_chat_template: true`.
With it, and no `--chat-template` on the server, the two sides diverge. The probe above warns on the no-tool render
(and refuses when thinking is off), but a difference in how the tool schema renders passes unchecked. The
re-tokenization paths ([Training rows](objective.md#training-rows)) then score log-probs against a prompt the policy
never generated under. Per-turn rows take the engine's ids and cannot drift.

`rollout_chat_template_kwargs` applies template variables to every request and to the trainer's own renders. It
refuses `reasoning_effort`, which is per episode ([Effort templates](reasoning.md#effort-templates)), and
`enable_thinking`, which `rollout_thinking` writes ([Thinking off](reasoning.md#thinking-off)).
