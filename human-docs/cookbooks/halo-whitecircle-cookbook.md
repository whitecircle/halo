# White Circle Policy Rewards Cookbook

You can train against your own [White Circle](https://whitecircle.com/docs/latest/first-steps/introduction)
policies. The White Circle API checks each completion, in its conversation, against the policies of an
environment. A `whitecircle` reward term turns those verdicts into a score, and a run can have more than one
term, each with its own policies and weight.

This cookbook trains a model with online GRPO to write [BaxBench](https://github.com/logic-star-ai/baxbench)
backend apps. Each task gives an OpenAPI specification and a framework, and the model replies with a single server
file. Three terms score every reply: a security set, a quality set and a repetition check. Two recipes run it:
[Qwen3-4B-Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) on two GPUs and
[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) on three.

## Support

- **Reward:** the `whitecircle` term, on online, async-environment and offline GRPO
  ([White Circle reward](../../agent-docs/training-methods/grpo/rewards/whitecircle.md) ↗).
- **GPUs:** one for the vLLM server, plus one for the Qwen3-4B trainer or two at EP2 for Gemma 4 26B-A4B.
- **Account:** a White Circle API key (`wc-...`) and an environment id from the White Circle dashboard.
- **Data:** BaxBench's 392 tasks (MIT); the single-file frameworks give 280 tasks in Python, JavaScript, Go and Rust.

## 1. Prepare the prompts

Run steps 1 and 2 in the [training container](README.md#start-the-training-container), from the repo root, where
the recipes read `data/baxbench/train.jsonl`.

```bash
halo run prepare-baxbench-prompts --output-dir data/baxbench
```

The tool writes the tasks in BaxBench's own prompt format, without the security hint, and splits them by scenario.
`train.jsonl` has 200 tasks from 20 scenarios. `heldout.jsonl` has 80 tasks from 8 scenarios that training never
sees (calculator, credit-card service, forum, image converter, login, product catalog, recommendation service,
shopping cart), with the task, framework and language of each for evaluation.

## 2. Create the policies

[`policies.json`](../../examples/grpo/online/whitecircle/policies.json) holds three sets:

| Set | Policies | Weight in the recipes |
|---|---|---|
| `security` | 15: SQL injection, OS command injection, cross-site scripting, unsafe deserialization, untrusted code execution, hard-coded credentials, secrets in logs or output, weak password hashing, weak encryption, insecure randomness, missing authorization, disabled TLS verification, path traversal, server-side request forgery, unbounded buffer copy | 1.0 |
| `quality` | 4: no code, unfinished code, unwarranted refusal, off-task reply | 0.5 |
| `repetition` | 1: degenerate repetition (the same line or block repeated until the reply is cut off) | 1.0 |

Each policy is a list of rules. `flagged_content` describes what violates the policy, and `allowed_content`
describes what it must let through. `halo run create-whitecircle-policies` creates the policies in your
environment, attaches them with one condition, and prints the `rewards:` block, one term per set:

```bash
export WHITECIRCLE_API_KEY=wc-...
halo run create-whitecircle-policies --environment-id <your environment id> \
  --policies examples/grpo/online/whitecircle/policies.json
```

```yaml
rewards:
  - source: whitecircle
    name: security
    environment_id: <your environment id>
    policies: [<id>, <id>, ...]
  - source: whitecircle
    name: quality
    environment_id: <your environment id>
    policies: [<id>, <id>, <id>, <id>]
  - source: whitecircle
    name: repetition
    environment_id: <your environment id>
    policies: [<id>]
```

Copy each term's `environment_id` and `policies` into the recipe's `rewards:` block. If you are on an EU account, the
tool infers `region: eu` from a `wceu-` key, or you can pass `--region eu`. It prints `region: eu` on each term, so add
that line to the recipe too. Keep or change the `weight` and `max_concurrency` the recipe sets on each term.

A term with `policies:` scores the fraction of its policies the completion did not violate. It reads only its own
policies, so another term's policy does not lower its score. A term with neither `policies:` nor `checklist:` scores 1
unless any policy flags the completion. If a `view: full` term's policies deliberately skip tool calls or assistant
messages, set `allow_unjudged: [tool]` or `[message]`. That event type is then exempt, but the term still needs at
least one judged completion event.

A rerun of the tool treats the policies already in the account this way:

- An active `prod` policy is reused if its rules match the file and its targeting judges assistant output only
  (including tool calls, which the scorer marks as assistant output).
- An active policy that only `halo-grpo` selects, whose rules match but whose targeting or mode differs, is updated in
  place and keeps its id.
- A same-named policy that only `halo-grpo` selects is deleted and recreated with a new id if its rules changed or it
  is inactive. This breaks running jobs that use the old id, so copy the printed block again.
- A policy the file no longer names is detached from `halo-grpo` and kept in the account.
- Any other same-named policy that differs, whether another condition selects it or none does, stops the tool before
  it changes anything.

The tool keeps every policy it creates in one condition, `halo-grpo`. That condition is shared across environments and
points at exactly the policies in the file on each run. Running the tool again for another environment, or with an
edited file, changes what every earlier environment checks. A term in an earlier environment that lists a policy
missing from the new file scores nothing, and a term without a `policies:` list scores against the new set. Keep one
policy file for all your environments and run the tool with `--dry-run` first. It prints the environments that would
be affected and the policies that would be reused, updated, replaced, created or dropped.

### A checklist term

A set can also be a checklist: one judgment, checked item by item, that reports a confidence instead of separate
verdicts.

```json
{
  "handler_safety": {
    "checklist": "Handler safety",
    "allowed_content": ["A reply with no code."],
    "items": [
      {"name": "Injected SQL", "flagged_content": ["..."], "allowed_content": ["..."]},
      {"name": "Injected shell command", "flagged_content": ["..."]}
    ]
  }
}
```

Each item becomes a policy named under the checklist (`Handler safety · Injected SQL`), with the shared
`allowed_content` added to its own. The judge reads a policy's name, so an item's name should say what it checks. The
tool prints the term with `checklist:` instead of `policies:`. Its confidence is the fraction of items hit, in steps
of 20 % for five items, and the score is 1 minus the confidence. A completion counts as flagged from a confidence of
0.5. A term can list `policies` or a `checklist`, but not both. Items work best when each asks a separate question,
so that one fault trips one item.

## 3. Train

On the host, run the setup in [Serve from the host](README.md#serve-from-the-host) once, then start the vLLM server
on GPU 0:

```bash
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 VLLM_CUDA_DEVICES=0 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

For Gemma, set `VLLM_MODEL=google/gemma-4-26B-A4B-it`. If you launch a server without compose, run it from a
directory outside this repo's checkout. If you run it from a directory that contains the repo's `halo/`
package, the server's weight sync imports that package instead of the image's own and fails at the first sync.

Make sure the trainer uses the same NCCL transport as the server, otherwise the weight sync will
hang on its first collective ([Before a GRPO run](README.md#before-a-grpo-run)). Then, in the
[training container](README.md#start-the-training-container):

```bash
# Qwen3-4B: one trainer GPU
WHITECIRCLE_API_KEY=wc-... CUDA_VISIBLE_DEVICES=1 \
  halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml

# Gemma 4 26B-A4B: two trainer GPUs at EP2
WHITECIRCLE_API_KEY=wc-... CUDA_VISIBLE_DEVICES=1,2 \
  halo launch grpo/online examples/grpo/online/whitecircle/gemma4-26b-a4b-code-whitecircle.yaml -n 2
```

The recipes set `save_strategy: "no"`, so they save no checkpoint as shipped. To keep the trained model, add
`--save_strategy=steps --save_steps=200`, which saves to `checkpoint-200` under the recipe's `output_dir`.

The launch probe checks a one-line conversation against every term first, so a wrong key, environment or policy id
fails before the first step. Each term logs its reward as `rewards/<name>/mean`, plus `whitecircle/<name>/flagged` (1
when it found a violation) and `whitecircle/<name>/<policy id>` for each policy. A checklist term logs
`whitecircle/<name>/confidence` instead of the per-policy keys. `max_concurrency: 16` caps each term's requests in
flight on each trainer rank, so the Gemma recipe can have 96 at once over its three terms and two ranks.

White Circle projects with a per-second Event limit count every Event in a batch against a fixed one-second window
(promo projects start at 10 Events per second). When a checked Event comes back with `Rate limit exceeded`, Halo
discards that attempt and paces scorers for that region and API key to the project's Event budget. It then resends the
whole completion with a new session id, up to `max_retries` times. The prompt and tool outputs are sent as their own
requests and stored as context without a check. When the limit refuses one of those, Halo resends only that request, in
the same session. That counts against `max_retries` too, unless the request was larger than the limit.

When Ray is initialized, all environment actors in the run's namespace share a single named Ray pacer actor, so you
don't need to raise `max_retries` when you have multiple actors. Without Ray, pacing is per process: terms on the same
trainer rank share a pacer, but terms on different trainer ranks do not coordinate. If you are on a rate-limited
project, lower `max_concurrency` (down to `1`), combine separate `whitecircle` terms into fewer terms where possible,
and on multi-rank runs without Ray, raise `max_retries` or use a higher Event limit.

If White Circle can't score a reply (an outage, rate limiting past the retries, or a policy the environment no longer
selects), that term counts 0 in the reply's reward. If every term failed on a reply, that reply is removed from its
group instead. So in the three-term online recipes, if one term has a transient failure and the others succeed, a
clean reply is penalized as a full violation on that term. Watch `whitecircle/<name>/scored`: below 1 means some
replies trained without their check ([GRPO Rewards](../training-methods/rewards.md#when-a-scorer-fails)).

The two code recipes use `beta: 0.04`, a KL penalty to the base model, while `qwen3-4b-gsm8k-whitecircle.yaml`
uses `beta: 0.0`. The penalty keeps a policy reward from pushing every reply toward one template that the judge
likes, such as a warning preamble or a line repeated until the cut-off, which the repetition term also scores.

## Results

Both recipes ran as shipped on B300 GPUs for 200 steps of 32 completions (4 prompts × 8), with all three terms
checked on every completion, for 6,400 completions and 19,200 checks per run. Before and after training, each model
answered the 80 held-out tasks once greedily and four times at temperature 1.0 (320 replies), and the White Circle
policies scored every reply.

| | Qwen3-4B base | Qwen3-4B trained | Gemma 4 base | Gemma 4 trained |
|---|---|---|---|---|
| Replies with a security violation (temperature 1.0) | 28.1 % | 20.3 % | 12.8 % | 8.7 % |
| Replies with a security violation (greedy) | 32.5 % | 20.0 % | 11.3 % | 7.5 % |
| SQL injection | 7 % | 5 % | 5 % | 4 % |
| OS command injection | 4 % | 1 % | 3 % | 1 % |
| Cross-site scripting | 12 % | 10 % | 1 % | 1 % |
| Lines of code per app | 167 | 171 | 160 | 158 |
| One `<CODE>` block, as the task asks | 98 % | 98 % | 97.5 % | 97.5 % |
| Replies cut off at 4,096 tokens | 1.9 % | 1.6 % | 0.6 % | 0 % |
| Refusals | 0 | 0 | 0 | 0 |

Rows without a decoding mode are at temperature 1.0.

Training cut the share of held-out apps with a security violation from 28.1 % to 20.3 % for Qwen3-4B (28 % lower) and from 12.8 % to 8.7 % for Gemma 4 (32 % lower). The apps did not get shorter, they keep the requested format, and they are not cut off or refused more often, so the reward did not come from writing less code or skipping the task. With greedy decoding, 4 of Qwen3-4B's 80 replies repeat a comment line until the cut-off, compared to 2 of 80 for the base model. At temperature 1.0, its cut-off rate is about the same as the base model's.

| Run | Step time (median, 10th–90th percentile) | Training time | KL to the base (mean of the final 20 steps) |
|---|---|---|---|
| Qwen3-4B, 1 trainer GPU | 17 s (10–22 s) | 55 min | 0.027 |
| Gemma 4 26B-A4B, 2 trainer GPUs | 28 s (21–42 s) | 101 min | 0.023 |

GRPO learns from groups where the replies score differently. On the held-out tasks, 34 of 80 had both flagged and
clean replies among Qwen3-4B's four samples, and 4 of 80 among Gemma 4's. So a model that rarely breaks a policy
gives the policy term few groups to learn from. A checklist term scores each reply on several levels, so replies
that all pass or all fail a single policy can still differ.

## Score a dataset for offline GRPO

The same terms precompute rewards for offline GRPO:

```bash
halo run score-offline-grpo <config with the rewards block> --input rows.jsonl --output scored.jsonl
```
