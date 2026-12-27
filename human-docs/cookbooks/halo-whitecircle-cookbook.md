# White Circle Policy Rewards Cookbook

You can train against your own [White Circle](https://whitecircle.com/docs/latest/first-steps/introduction)
policies. The White Circle API checks each completion, in its conversation, against the policies of an
environment. A `whitecircle` reward term turns those verdicts into a score, and a run can have more than one
term, each with its own policies and weight.

This cookbook trains a model with online GRPO to write [BaxBench](https://github.com/logic-star-ai/baxbench)
backend apps. Each task gives an OpenAPI specification and a framework, and the model replies with a single server
file. Three terms score every reply: a security set, a quality set and a repetition check. Two recipes run it:
[Qwen3-4B-Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) on two GPUs and
[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) on three. A third, shorter one adds a policy term
to a [GSM8K run](#a-first-run-on-gsm8k).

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

A policy is a list of rules, where `flagged_content` describes the content that violates the policy, and
`allowed_content` describes the content that the policy must let through. To create the policies in your
environment, run `halo run create-whitecircle-policies`. It attaches them with a single condition and
prints the `rewards:` block, one term per set:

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

Copy the `environment_id` and `policies` of each term into the `rewards:` block in the recipe, and keep the
`weight` and `max_concurrency` that the recipe sets there. If you're on an EU account, the tool infers
`region: eu` from your `wceu-` key, or you can pass the `--region eu` flag. It prints a `region: eu` line for
each term, so copy that into the recipe too.

A term with `policies:` scores the fraction of its policies that the completion did not violate. It only looks
at its own policies, so a policy in another term doesn't lower its score. If a term has neither `policies:`
nor `checklist:`, it scores 1 unless any policy flags the completion. See
[White Circle reward](../../agent-docs/training-methods/grpo/rewards/whitecircle.md#options) ↗ for the rest of
the options.

When you run the tool again, it handles the policies already in your account like this:

- If a policy is active and matches the file, the tool reuses it.
- If a policy has the same rules but a different targeting or mode, the tool updates it in place and keeps its
  id.
- A policy whose rules have changed, or that is inactive, is deleted and recreated with a new id. This breaks
  any running jobs that use the old id, so you need to copy the printed block again.
- If a policy isn't named in the file anymore, the tool detaches it from its own condition, but keeps it in
  your account.
- If a policy with the same name exists but is different, and the tool doesn't own it, the tool stops before
  it changes anything.

Every policy made by this tool is in the same condition, `halo-grpo`. This condition is shared across
environments, and on each run it points at exactly the policies that are in the file. If you run the tool
again for another environment, or with an edited file, it changes what all of your earlier environments check.
A term in one of them that lists a policy missing from the new file scores nothing, and a term without a
`policies:` list scores against the new set.

Keep one file with your policies for all your environments, and run the tool with `--dry-run` first. It prints
which environments would be affected and what it would change.

### A checklist term

A set can also be a checklist, a single judgment that is made by checking its items one by one and that
reports a confidence instead of separate verdicts.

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

Each checklist item becomes a policy. It's named under the checklist (`Handler safety · Injected SQL`) and
gets the shared `allowed_content` added to its own. The judge reads a policy's name, so an item's name should
say what it checks. The tool prints the term with `checklist:` instead of `policies:`.

The confidence is the fraction of the items that were hit. For a checklist of five items, it moves in steps of
20 %. The score is 1 minus the confidence, and a completion counts as flagged from a confidence of 0.5. You
can use either `policies` or a `checklist` in a term, but not both. The items work best when they each ask
about a separate thing, so that one fault trips one item.

## 3. Train

Run the setup from [Serve from the host](README.md#serve-from-the-host) once on the host, and then launch the
vLLM server on GPU 0:

```bash
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 VLLM_CUDA_DEVICES=0 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

For Gemma, set `VLLM_MODEL=google/gemma-4-26B-A4B-it`. If you launch a server without compose, run it from a
directory outside this repo's checkout. If you run it from a directory that contains the repo's `halo/`
package, the server's weight sync imports that package instead of the image's own and fails at the first sync.

Make sure the trainer uses the same NCCL transport as the server, otherwise the weight sync will
hang on its first collective ([Before a GRPO run](README.md#before-a-grpo-run)). Then, in the
[training container](README.md#start-the-training-container), launch the recipe you put your policy ids in:

```bash
# Qwen3-4B: one trainer GPU
WHITECIRCLE_API_KEY=wc-... CUDA_VISIBLE_DEVICES=1 \
  halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml \
  --save_strategy=steps --save_steps=200 --output_dir=/data/checkpoints/qwen3-4b-code-whitecircle

# Gemma 4 26B-A4B: two trainer GPUs at EP2
WHITECIRCLE_API_KEY=wc-... CUDA_VISIBLE_DEVICES=1,2 \
  halo launch grpo/online examples/grpo/online/whitecircle/gemma4-26b-a4b-code-whitecircle.yaml -n 2 \
  --save_strategy=steps --save_steps=200 --output_dir=/data/checkpoints/gemma-4-26b-a4b-code-whitecircle
```

The recipes set `save_strategy: "no"`, so they don't save a checkpoint unless you pass the save flags above.
If you do, the trained model ends up in `checkpoint-200`, and you can smoke-test and serve it like any other
checkpoint ([Smoke-test a checkpoint](README.md#smoke-test-a-checkpoint)). Load Gemma's with
`AutoModelForImageTextToText`.

The launch probe checks a one-line conversation against each term before anything else, so if you have a wrong
key, environment or policy id, the run fails before the first step.

The two code recipes set `beta: 0.04`, which is a KL penalty to the base model. This keeps a policy reward
from pushing every reply into one template that the judge likes, such as a warning preamble.

### What to watch

- `rewards/<name>/mean` is the reward of each term, and `whitecircle/<name>/<policy id>` is 1 if that policy
  flagged a reply. For a checklist term, you get `whitecircle/<name>/confidence` instead of the per-policy
  keys.
- `whitecircle/<name>/scored` is the share of replies that got a verdict. If it is below 1, some replies were
  trained without their check. If White Circle can't score a reply, that term counts as 0 in the reply's
  reward, as a full violation would. If every term failed on a reply, that reply is removed from its group
  instead ([GRPO Rewards](../training-methods/rewards.md#when-a-scorer-fails)).

### Rate limits

`max_concurrency: 16` caps each term's requests in flight on each trainer rank, so the Gemma recipe can have 96 at once
over its three terms and two ranks. A White Circle project can also have a per-second Event limit, which starts at 10
for promo projects and counts every Event of every request.

Halo paces itself to that limit and resends a refused completion up to `max_retries` times. Without Ray, as in these
recipes, each trainer rank paces alone, so several ranks can still exceed the limit together. Lower
`max_concurrency`, combine separate terms into fewer where possible, and raise `max_retries` if replies still go
unscored ([Failures](../../agent-docs/training-methods/grpo/rewards/whitecircle.md#failures) ↗).

### A first run on GSM8K

`qwen3-4b-gsm8k-whitecircle.yaml` adds one White Circle term to a math run whose main reward is a correct answer, and
needs no prompt file. Copy it:

```bash
cp examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml gsm8k-whitecircle.yaml
```

Set `environment_id`, and list the policies to score under `policies:`. With the file from step 2, list only the
repetition policy, because its "No code" policy would flag a math reply. Then launch against the same Qwen3-4B server:

```bash
WHITECIRCLE_API_KEY=wc-... CUDA_VISIBLE_DEVICES=1 halo launch grpo/online gsm8k-whitecircle.yaml \
  --output_dir=/data/checkpoints/qwen3-4b-gsm8k-whitecircle
```

## Results

Both code recipes were run as shipped on B300 GPUs for 200 training steps, with 32 completions per step (4
prompts × 8 completions) and all three terms checked on every completion, for a total of 6,400 completions and
19,200 checks per run. Before and after training, each model answered each of the 80 held-out tasks once
greedily and four times at temperature 1.0 (320 replies), and the White Circle policies were used to score all
of the replies.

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

Training cut the share of held-out apps with a security violation from 28.1 % to 20.3 % for Qwen3-4B (28 % lower) and
from 12.8 % to 8.7 % for Gemma 4 (32 % lower). The apps kept their length and the requested format, and they
are not cut off or refused more often, so the reward did not come from writing less code or skipping the task. With
greedy decoding, 4 of Qwen3-4B's 80 replies repeat a comment line until the cut-off, compared to 2 of 80 for the base
model.

| Run | Step time (median, 10th–90th percentile) | Training time | KL to the base (mean of the final 20 steps) |
|---|---|---|---|
| Qwen3-4B, 1 trainer GPU | 17 s (10–22 s) | 55 min | 0.027 |
| Gemma 4 26B-A4B, 2 trainer GPUs | 28 s (21–42 s) | 101 min | 0.023 |

GRPO learns from groups where the replies score differently. On the held-out tasks, 34 of 80 had both flagged and
clean replies among Qwen3-4B's four samples, and 4 of 80 among Gemma 4's. So a model that rarely breaks a policy
gives the policy term few groups to learn from. A checklist term scores each reply on several levels, so replies
that all pass or all fail a single policy can still differ.

## Score a dataset for offline GRPO

The same reward terms can also score completions you already have. Each input row has a `prompt` and its
`completions`, and the command writes the `rewards` column according to the `rewards:` list in the YAML:

```bash
WHITECIRCLE_API_KEY=wc-... halo run score-offline-grpo gsm8k-whitecircle.yaml \
  --input rows.jsonl --output scored.jsonl --answer_field answer
```

`--answer_field` names the column with the ground truth this recipe's `accuracy` term compares against. If
you're using one of the code recipes, you don't need this flag, because they have no such term.

A completion that any term can't score is dropped and counted. There's no resume, so rerunning the command
sends every completion again. Train on the result with [Offline GRPO](../training-methods/offline-grpo.md).
