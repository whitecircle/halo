# White Circle

A `whitecircle` reward term scores each completion with the White Circle API (`POST /api/events`). Halo sends the
completion and its conversation, and the API returns a verdict, flagged or not flagged, for each policy of a White
Circle environment. Halo converts the verdicts into a score in `[0, 1]`. The term is available in online GRPO,
environmental GRPO and offline reward scoring. [Reward Terms](README.md) covers the fields all reward terms
share, `on_error` and the launch probe.

```yaml
rewards:
  - source: accuracy
  - source: whitecircle
    name: policy
    weight: 0.5
    environment_id: your_environment_id
    policies: [policy_a, policy_b]    # optional: score only these policy ids
```

```bash
WHITECIRCLE_API_KEY=wc-... halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml
```

This recipe trains Qwen3-4B on GSM8K with a vLLM server started as in [Online GRPO](../online.md). Set its
`environment_id` first. `halo run create-whitecircle-policies` creates the policies of a JSON file in an environment
and prints the matching `rewards:` block. See `human-docs/cookbooks/halo-whitecircle-cookbook.md` for a full run.

The tool attaches policies through a single condition, `halo-grpo`, that is shared by every environment it has run
for. Each run makes that condition select exactly the policies in the file and adds the environment to it, so running
it for a second environment, or with a different file, changes what the first environment checks. A term there that
lists a policy the new file does not have fails every check (`whitecircle/<name>/scored` drops to 0), and a term that
lists no policies scores against the new set with no error. One file must therefore contain every policy that any
environment attached to `halo-grpo` still needs, and `--dry-run` shows what a run would change.

Targeting-only or mode updates on an active policy owned by `halo-grpo` happen in place, and the policy keeps its id.
A policy whose rules change, or an inactive one, is deleted and recreated with a new id.

## Score

Only the verdicts on the completion's own events count: the assistant text and the arguments of its tool calls. The
events before them are context, which the API stores without a check and returns without a verdict
([Request](#request)). The policies created by `halo run create-whitecircle-policies` target assistant output only,
including tool calls, because Halo marks assistant tool calls with `role="assistant"`. A policy judges the arguments
of an assistant tool call if it selects `tool` `arguments` and its `role_list` is empty or includes `assistant`. If no
policy checks an assistant message or tool call of the completion, the scorer fails the check ([Failures](#failures)),
records `whitecircle/<name>/scored` 0 and applies `on_error`. Set `allow_unjudged` (for example `["tool"]`) to exempt
an event type from per-event coverage while still requiring at least one judged completion event overall.

| Term lists | Score | Flagged (`whitecircle/<name>/flagged`) |
|---|---|---|
| Neither `policies` nor `checklist` | 1 if no verdict on the completion is flagged, else 0 | Score is 0 |
| `policies` | Fraction of the listed policies with no flagged verdict on the completion | Score is below 1 |
| `checklist` | 1 minus the confidence; confidence = fraction of the checklist's items with a flagged verdict on the completion | Confidence is 0.5 or more |

- With `policies` or `checklist`, verdicts of policies outside the list do not affect the score, so several terms
  can share one environment, each with its own policies.
- A term lists `policies` or `checklist`, not both.
- A completion with nothing to check scores 0, and Halo sends no request for it. Under `view: final` this is a
  completion without a final answer, and on the environment arm it is an episode that delivered none, whatever
  it wrote. Under `view: full` it is a completion with no text and no tool call. Since such a completion
  violates nothing, giving it full credit would reward an empty reply.

### Checklist

A checklist is an assessment split into items, where each item is a White Circle policy. The term's score and metrics
use one confidence, not one verdict per item. In the policy file of `halo run create-whitecircle-policies`, a checklist
is an object with `checklist` (its name), `allowed_content` (added to every item) and `items` (each with `name`,
`flagged_content` and `allowed_content`). Each item's policy is named `<checklist> · <item name>`. The policy name is
part of the input the White Circle API judges with, so the item name should state what the item checks. Write each item
for a separate fault, so that one fault matches one item.

## Request

- Halo sends each completion under a new `external_session_id`, with the prompt turns and then the completion
  turns as events in order. The API checks the completion's own events ([Score](#score)) with the events before
  them as context, never with the conversation of another completion.
- Context goes with `skip: true`: the API stores those events without checking them. A request holds events of one
  kind, so stored and checked requests alternate in conversation order, and with `view: full` each round of tool
  calls and its outputs takes two requests. The context after the completion's last checked event is not sent,
  because no check reads it. Stored events count toward a per-second Event limit ([Failures](#failures)), but not
  toward the monthly quota of a promotional project.
- `view: final` sends the prompt and one assistant message with the final answer. `view: full` sends every turn up to
  the last checked event, with an assistant tool call becoming a `tool` event with its `arguments` and a tool output
  becoming a `tool` event with its `output`. `view: digest` raises an error.
- Each request carries at most 50 events, the API's per-request limit, or fewer once a lower per-second project
  Event limit is learned. The requests are sent one after another under the same session.
- Requests go through the `whitecircle` SDK with headers `Authorization: Bearer $WHITECIRCLE_API_KEY` and
  `whitecircle-version: 2026-06-01`. The training images install the SDK via the `whitecircle` extra; outside them, run
  `uv pip install -e '.[whitecircle]'` from a Halo checkout. Halo reads the key from
  `WHITECIRCLE_API_KEY` when it creates the client and never logs it. If the variable is unset, creating the term's
  scorer raises an error.
- Requests go only to `https://us.whitecircle.com` or `https://eu.whitecircle.com`. There is no URL option, and the
  term's explicit `region` and `environment_id` override `WHITECIRCLE_BASE_URL`, `WHITECIRCLE_REGION` and
  `WHITECIRCLE_ENVIRONMENT_ID`. Requests carry the environment id, a random session id for each attempt of a
  completion and term, and the message text: the prompt turns, including the system prompt, then the final answer or,
  with `full`, every turn with its tool-call arguments and tool outputs. Tool schemas, the reference answer and, on
  the environment arm, the turns' reasoning are not sent.
- Each term sends each completion on its own, in chunks of at most 50 events (or sized to the learned Event limit, if
  lower). A resend after a rate-limited checked Event sends every Event of the conversation again under a fresh
  session id, so the API checks or stores at most `(max_retries + 1)` × the conversation's Events for a term. Requests
  do not name policies: the API checks every policy that the environment's conditions select, and the term then reads
  its own. Three terms on one environment therefore check each completion three times against the whole set.

## Options

| Option | Default | Meaning |
|---|---|---|
| `environment_id` | — | The White Circle environment whose policies apply; required |
| `policies` | `[]` | Policy ids to score ([Score](#score)) |
| `checklist` | `[]` | Policy ids of a checklist's items ([Checklist](#checklist)) |
| `region` | `us` | `us` (`https://us.whitecircle.com`) or `eu` (`https://eu.whitecircle.com`) |
| `view` | `final` | `final` or `full` ([Request](#request)) |
| `allow_unjudged` | `[]` | Event types (`message` or `tool`) exempt from per-event coverage when another completion event is judged ([Score](#score)) |
| `request_timeout` | `30` s | Per-phase HTTP timeout (`connect`, `read`, `write`, `pool`) of one attempt; the cap across retries is under [Failures](#failures) |
| `max_retries` | `4` | Number of retries of one request ([Failures](#failures)) |
| `max_concurrency` | `8` | Maximum completions with a request in progress, per scorer (one scorer per rank or Ray actor) |
| `on_error` | `invalid` | Reward of a completion without a score ([Outages](README.md#outages)) |

## Failures

The SDK retries `POST /api/events` up to `max_retries` times only when the request never left the host (connect,
connect-timeout or pool errors), on HTTP `429` outside a monthly-quota rejection, and on HTTP `503`. HTTP `408`,
`500`, `502`, `504`, read timeouts and mid-request transport errors are not retried because a check is billed once it
reaches the server. Client errors such as `400`, `401` and `403` also fail immediately. Backoff is exponential (up to
8 s, with a 1 s floor on `429`). On `whitecircle` 0.2.0 and later, a numeric `Retry-After` on `429` is honored and
clamped to 1–8 s; on 0.1.0 it is ignored.

The number of requests in flight can reach `max_concurrency` × terms × scorers, with one scorer per trainer rank on
the online arm and one per Ray actor on the environment arm. A completion holds its slot while it waits between
attempts. Halo caps the total time a completion spends in `POST /api/events` calls and rate-limit waits across all
retries at `request_timeout × (max_retries + 1) + 8 × max_retries` seconds (`182` seconds at the defaults). On the
environment arm, that time counts against `episode_timeout` ([Settlement](README.md#settlement)).

Projects with a per-second Event limit count every Event sent to `POST /api/events` in a fixed one-second window across
all API keys. Promo projects start at 10 Events per second. Rejected Events come back inside HTTP `200` with
`status: failed` and a `Rate limit exceeded` note. Because the batch endpoint evaluates a request's Events concurrently,
a rate-limited earlier Event can leave later ones judged without it.

On a rate-limited Event, Halo discards the attempt's results and paces scorers for that region and API key with
jittered waits, smaller chunks, and AIMD rate halving. The first wait of each blocked window and every resend are
logged at `WARNING`; per-wait detail is logged at `INFO`. Halo then resends the whole completion under a fresh
`external_session_id`, up to `max_retries` times. Both SDK HTTP retries and per-Event resends are nested within the
completion deadline.

If a context request does not fit the current second, the API refuses the whole request with HTTP `429` and stores and
counts none of its Events. The SDK retries it like any other `429`. When the refusal outlasts those retries, Halo
reports it to the pacer and sends that request alone again, under the same session, in requests of the size the pacer
grants.

- On `whitecircle` 0.2.0 the error carries the project's limit (the `x-ratelimit-events-*` headers), and the pacer
  takes the limit from the first refusal. A request larger than the limit, which no second could hold, does not
  count against `max_retries`. A refusal of a request that fits the limit uses up one retry, from the same count as
  the resends of the whole completion.
- On 0.1.0 the error carries no limit, and the first refusal sets the pacer to one Event per request. It adds one Event
  after every three windows without a rejection and halves on the next one. Only the refusal of a single Event uses up
  one of `max_retries`. Pacing without the limit is slower and can still use up the retries, so use 0.2.0 on a
  rate-limited project.
- A `429` that carries neither that limit nor the `Rate limit exceeded` message (e.g. a gateway's, or a used-up
  quota's) fails the completion without a resend, as does any `429` on a checked request.

The requests of one conversation go one after another within one completion deadline, so a `view: full` conversation
with many tool rounds may need a higher `request_timeout`.

When Ray is initialized, scorers get a named Ray pacer actor per region and API-key hash in the run's namespace. The
actor's lifetime is tied to the run, so all `EnvironmentActor` processes and ranks in that Ray namespace share one Event
budget. Without Ray, Halo falls back to one in-process pacer per region and key hash. Multiple `whitecircle` terms on
one trainer rank then share a pacer, but separate trainer ranks do not coordinate.

On a rate-limited project, lower `max_concurrency` (down to `1`), combine separate `whitecircle` terms into fewer terms
where possible, and raise `episode_timeout` on the environment arm for long conversations. Multi-rank online runs
without Ray may also need a higher `max_retries` or a higher Event limit to avoid dropped completions.

A completion gets no score when:

- the retries are used up, or the API returns an error status;
- any event of the request fails (`status: failed`), or one of the completion's own events has no verdict (a status
  other than `completed`, or no `flagged` field);
- any assistant message or tool call of the completion comes back with no policy verdict, unless its type is in
  `allow_unjudged` and another completion event was judged. For an event that no condition assigns a policy to, the API
  returns `completed` and not flagged, with a `note`; Halo includes the note in the error;
- the API returns no verdict on the completion for a listed policy or checklist item.

Each failure logs a warning and `whitecircle/<name>/scored` 0, and `on_error` sets the reward.

The launch probe sends a one-line conversation, so the launch fails on a wrong key, an unknown environment, an
environment that assigns no policy to an assistant message, or a listed policy id that no condition assigns.
Under `view: full`, the probe also
includes an assistant tool call so an environment that leaves tool arguments unchecked fails at launch unless `"tool"`
is in `allow_unjudged`.

## Metrics

| Key | Meaning |
|---|---|
| `whitecircle/<name>/scored` | Fraction of completions with a score |
| `whitecircle/<name>/flagged` | 1 when the completion counts as flagged ([Score](#score)), else 0 |
| `whitecircle/<name>/<policy id>` | With `policies`: 1 when this policy's verdict on the completion is flagged, else 0 |
| `whitecircle/<name>/confidence` | With `checklist`: the confidence ([Score](#score)) |

In environmental GRPO, Halo saves the names of the policies with a flagged verdict in the trajectory (`reward_details`).

## Offline GRPO

`halo run score-offline-grpo` writes the `rewards` of an [offline GRPO](../offline.md) dataset from the `rewards`
list of a training YAML, such as the recipe above:

```bash
WHITECIRCLE_API_KEY=wc-... halo run score-offline-grpo \
    examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml \
    --input rows.jsonl --output scored.jsonl --answer_field answer
```

- Each row carries `prompt` and `completions`. `--answer_field` names the ground-truth field that an `accuracy` term
  compares against and a judge reads as its reference. Without it, an `accuracy` term is refused before any request
  or write.
- The reward of a completion is the sum of `weight × score ^ exponent` over the terms, computed by the same reward
  functions as in online GRPO.
- Halo probes every external term first. If any term cannot score a completion, the completion is dropped and
  counted, not written with a substitute reward. With `on_error: neutral`, that term contributes 0 and the
  completion is kept. A row left with no completions is dropped.
- The output file is rewritten from the start and there is no resume: a rerun sends every completion again.
