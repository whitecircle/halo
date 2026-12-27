# Episodes

An episode is a single multi-turn conversation. The engine samples an assistant turn, the environment
responds, and the loop continues until there is a final answer, `max_turns` is reached, or a budget is spent.

The knobs are top-level fields of
[`AsyncRolloutConfig`](../../reference/configuration-reference.md#asyncrolloutconfig), with these exceptions:
`carry_reasoning`, `max_length_cutoff_recoveries` and `length_cutoff_penalty` go in `environment_kwargs`,
`max_turns` goes in `EnvironmentConfig`, and `max_prompt_length`, `chat_template` and `force_chat_template`
are script arguments. Reasoning budgets are covered on [their own page](reasoning.md).

## Sampling

The engine samples with `rollout_temperature`, `rollout_top_p`, `rollout_top_k`, `rollout_min_p` and
`rollout_repetition_penalty`. See
[AsyncRolloutConfig](../../reference/configuration-reference.md#asyncrolloutconfig) for their ranges and for
the cuts that are refused under a sequence-level ratio
([Trust region masks](objective.md#trust-region-masks)).

All five are sent on every rollout and eval request, so the defaults in the model's `generation_config.json`
are never used. TRL's own sampling fields do not reach the sampler and are refused if you set them
([Rollout backend](setup.md#rollout-backend)).

## Trajectory length

`rollout_max_tokens` caps a single turn, with reasoning and answer combined. `rollout_max_episode_tokens` caps
the total sampled across all the assistant turns of an episode, including recovery turns. If an episode uses
up its `max_turns` ([per environment](environments/README.md#registry)) it ends truncated.

`max_prompt_length` drops any rows from the dataset whose rendered prompt is longer than this.
`max_train_row_tokens` bounds the memory that a training row takes up.

### Episode output budget

`rollout_max_episode_tokens` is enforced per turn, and the model is never told about it.

- A turn's `max_tokens` is the smaller of its own cap and whatever budget is left in the episode. Its
  reasoning cap is reduced by the same amount, so the turn keeps its [answer room](reasoning.md#answer-room).
- If an episode is left with less than that room, it ends truncated and is settled the same way as a
  `max_turns` overflow. Watch `episode/output_budget_exhausted`.
- The budget is passed as `max_tokens`, so it applies to both engines.

### Context window

The trajectory is never truncated. If a row goes over the model's context window, the run raises on every rank
together.

When the run starts, a check warns you if the worst-case episode would overflow the served window
([Rollout backend](setup.md#rollout-backend)), so size `rollout_max_episode_tokens` to fit. The check counts
the system prompt and tool schema of the environment, as the chat template renders them. If the template
cannot render that preamble, the run fails at startup.

An episode that goes over the served window ends with what it earned, the same way as in an
[eval](evaluation.md). That way the longest failures keep their row and reward. `episode/context_overflow`
counts these episodes. Such an episode is never sent to an external reward term. Each term scores it 0, and
that alone never takes it out of the group ([Settlement](../grpo/rewards/README.md#settlement)).

SGLang refuses a request if its prompt plus `max_tokens` exceeds the window, while vLLM clamps `max_tokens`.
So on SGLang, an episode like this ends up to `rollout_max_tokens` earlier.

With `train_on_sampled_tokens: false`, the whole render of such an episode can be longer than the window,
because it may end on a tool result that no engine served. The episode then leaves the batch instead of
raising.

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

Environments that use native tools send their `tools` schema, so you need the matching
`--tool-call-parser` on the server. [Rollout Servers](../../infrastructure/rollout-servers.md#running-it)
shows the value for each family.

- A server with no parser is refused at startup ([Startup preflight](../../infrastructure/rollout-servers.md#startup-preflight)).
- A wrong parser leaves the calls as text, with no `tool_calls`, so each turn looks like a final answer and
  the episodes tie. The run raises once `tool_parser_watch_rounds` rounds (default `2`) contain the
  template's call opening in a turn's text and no call parses anywhere. A parsed call switches the watch off
  for the rest of the run ([Tool parsers](../../infrastructure/rollout-servers.md#running-it)).
- [ReAct](environments/protocols/react.md) environments send no `tools` and are served without a parser.

`rollout_stop_tokens` (empty by default) is a list of special-token strings to send as `stop_token_ids`. It is
meant for a tool-call terminator that the served `generation_config.json` may not list, as this is the only
other source of stop ids for the server
([Collators](../../data/collators.md#eos-pad-and-the-response-template)).

For example, gpt-oss with harmony disabled ends a tool call with `<|call|>`, and hallucinates the result if
neither source stops it there. That is why the gpt-oss recipes set `["<|call|>"]`.

On a tool environment, trainer construction refuses a family if its terminator is not an eos token and is not
listed in either the generation config of the checkpoint or `rollout_stop_tokens`. An unknown name also raises
there.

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
- A cut or empty turn ends the episode truncated, settled like a `max_turns` overflow, if it is past the cap, on the
  episode's last turn, or on the last turn the output budget affords.
- The rows of unproductive turns are only trained on under a negative advantage
  ([Untrainable turns](objective.md#untrainable-turns)).
- If a cut or empty turn shows nothing (no visible text, no tool call, no carried reasoning), the engine's
  next request leaves it out, because Mistral's templates raise on an empty assistant message. If a nudge is
  then sent after a user turn, it is joined to that turn. The trajectory and the turn's row both keep the
  turn. The [single re-tokenized row](objective.md#single-row-fallback) renders what the request showed, so a
  later turn is trained after the context that the engine read. If reasoning is carried and a turn only
  contains a thought, that turn is included in the request for its retry, but in none after that. The single
  row therefore invalidates the episode if that retry is trained on
  ([Single-row fallback](objective.md#single-row-fallback)).

The next turn runs under the same caps as any other. With [carried reasoning](#carried-reasoning), a retry continues
the thought from where it was cut, so a per-turn cap only binds once `length_cutoff_penalty` charges cuts.

### Engine aborts

The environment never sees an engine abort. The actor re-issues the turn up to `max_retries` times (default
`3`) before the episode errors out into a masked row.

## Carried reasoning

Set `carry_reasoning: true` to have the latest assistant turn's reasoning sent back, so the next turn
continues that thought. It is off by default. Earlier turns stay visible text, so a request grows by at most
one turn's worth of reasoning.

- It has not been verified with `rollout_backend: sglang`, so the trainer refuses it there.
- If you're using carried reasoning or a reasoning term, and the turns of a step have no reasoning, the trainer warns you once. The most likely cause is that the server is running without a reasoning parser.
- The template is what decides where a carried thought is rendered. The stock Qwen3.6 template only renders it on turns after the last user message, so a recovery nudge leaves it out unless you set `rollout_chat_template_kwargs: {preserve_thinking: true}`. The stock Qwen3.5 template doesn't have this variable. The Qwen3.6 effort template that ships with Halo always renders it. When you have thinking on and `preserve_thinking: false`, it doesn't render a block for a turn that has no reasoning (see [RL chat template](../../models/qwen3_5.md#rl-chat-template)).

## Chat template

There are two safe ways to set up the template:

- **Built-in** (the default): don't set `chat_template:` on the trainer, and don't set `--chat-template` on
  the server. Both then load the checkpoint's template.
- **Custom**: set `chat_template: <file>.jinja` and `force_chat_template: true` on the trainer, and
  `--chat-template <same file>` on the server. The file must be accessible inside the server's container,
  which is `/jinja-templates/…` under either compose file. If you use a relative path here, the server raises
  when it starts, and because of `restart: unless-stopped` it restarts in a loop.

A row is trained on the engine's prompt tokens, so a mismatch between the trainer's chat template and the
engine's does not show up in the loss.

To catch this, at startup each server is probed. The probe asks the server to render a no-tool prompt under
two of the run's contracts, and refuses a server whose prompt does not change with the level where the
trainer's does. Otherwise, the reasoning terms would charge for a contract that the model never read.

If there is any other difference in the first contract, a warning is logged that shows the first token that
differs, because the engine also derives a thinking toggle that the trainer's render does not have.

If you use [thinking off](reasoning.md#thinking-off), the probe request includes that toggle, so any
difference at any of the probed levels is refused, as is a probe that is not answered or a reply without
prompt ids. If thinking is on, an unanswered probe is skipped with a warning. The probe is also skipped with a
warning if the trainer's template cannot render it.

If the `chat_template:` you supply differs from the one shipped with the checkpoint, it raises unless you set
`force_chat_template: true`. If you set that and do not pass `--chat-template` on the server, the two sides
use different templates. The probe above warns you on the no-tool render (and refuses if thinking is off), but
it does not catch a difference in how the tool schema is rendered. The re-tokenization paths
([Training rows](objective.md#training-rows)) then score log-probs on a prompt that the policy never generated
under. Per-turn rows use the engine's ids, so they cannot drift.

`rollout_chat_template_kwargs` lets you pass template variables to every request, and also to the trainer's
own renders. It refuses `reasoning_effort`, which is per episode
([Effort templates](reasoning.md#effort-templates)), and `enable_thinking`, which `rollout_thinking` writes
([Thinking off](reasoning.md#thinking-off)).
