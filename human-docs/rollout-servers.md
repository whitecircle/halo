# Rollout Servers

On-policy RL generates with the model while it trains. Halo does this in a separate inference
container, vLLM or SGLang. The trainer talks to it over HTTP and pushes fresh weights into it over
NCCL. The training process never imports either engine, so you start, stop and scale the server
yourself.

[Online GRPO (RLVR)](training-methods/online-grpo.md) and
[Async GRPO with Environments](training-methods/async-grpo-environments.md) require a server running
before you launch. No other method does.

**The server must own GPUs that no trainer rank uses.** NCCL needs a different device for every
member of the sync group, so split the GPUs with `CUDA_VISIBLE_DEVICES` on both sides. If they
overlap, group formation fails at its 120 s deadline.

## Start a vLLM server

Build the image from `Dockerfile.vllm`, or pull it:

```bash
make build-vllm        # or pull public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.2 and set VLLM_IMAGE to it

VLLM_MODEL=Qwen/Qwen3-30B-A3B VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 \
    docker compose -f docker-compose.vllm.yml up -d vllm-server

curl -s localhost:8000/health
```

This server uses GPUs 6 and 7, so set `TRAINER_CUDA_DEVICES=0,1,2,3,4,5` when starting the trainer,
since its default `0,1,2,3,4,5,6` would overlap GPU 6. The compose file also needs `HALO_SCRATCH`,
the trainer's large scratch volume, even to start the server alone, so set it once in the repo-root
`.env`. Use the server image from the same Halo release as the trainer. The trainer refuses a vLLM
server older than 0.32.0, and it refuses an earlier release's `halo:vllm-0.32.0` image, which does
not name an engine build.

`docker-compose.vllm.yml` already passes the flags RL needs. You normally set `VLLM_MODEL`,
`VLLM_CUDA_DEVICES`, `VLLM_TP` to match your device list, `VLLM_GPU_MEM`, `VLLM_TOOL_PARSER`
(below), `VLLM_REASONING_PARSER` if you cap reasoning, and `VLLM_CHAT_TEMPLATE` to the trainer's
`chat_template:` file, which the compose file mounts under `/jinja-templates/`. See
[Rollout Servers → vLLM](../agent-docs/infrastructure/rollout-servers.md#vllm) ↗ for every variable
and its default.

To serve a Ministral 3 Hub release, add `--config-format mistral` through `VLLM_EXTRA_ARGS`, which
applies the tower's llama-4 query scale. Without it, the trainer refuses a window past position
16,384, so cap it with `--max-model-len 16384`
([Dense mistral3 towers](../agent-docs/infrastructure/rollout-servers.md#dense-mistral3-towers) ↗).

To serve Qwen4-35B-A3B, point the server at a local copy of the release and add
`--tokenizer <release>/tokenizer-compat --limit-mm-per-prompt '{"image":0,"video":0}'` through
`VLLM_EXTRA_ARGS`, at `VLLM_TP=1`. The root tokenizer has no chat template. The trainer only accepts
this server on one GPU, as a push into it has only been run on this shape
([Qwen4](../agent-docs/models/qwen4_exp.md#environment-grpo-on-vllm) ↗). On SGLang, add
`--tokenizer-path <release>/tokenizer-compat --json-model-override-args '{"language_model_only": true}'`
through `SGLANG_EXTRA_ARGS` (`--language-model-only` makes SGLang fail at start for this model),
with `SGLANG_TP=1`, `SGLANG_TOOL_PARSER=qwen3_coder` and `SGLANG_REASONING_PARSER=qwen3`
([Qwen4 on SGLang](../agent-docs/models/qwen4_exp.md#environment-grpo-on-sglang) ↗).

### Tool parsers

A wrong tool parser leaves tool calls as plain text, so no tool runs and every episode scores the
same. A run on a tool-using environment stops by its second round with an unparsed tool call. Set
the parser per family:

- `qwen3_xml`: Qwen3.5/3.6, Qwen3-Coder, Qwen3.8-Flash-Next and Qwen4-35B-A3B, which
  also take `VLLM_REASONING_PARSER=qwen3`.
- `gpt_oss_text`: GPT-OSS, loaded with `VLLM_TOOL_PARSER_PLUGIN`.
- `glm47`: GLM-4.7-Flash and GLM-5.3-Flash.
- `gemma4`, `lfm2`, `poolside_v1`, `step3p5`: Gemma 4, LFM-2, Laguna and
  Step-3.7 Flash.
- `muse_glimmer`: Muse Glimmer, which also takes `VLLM_REASONING_PARSER=muse_glimmer`.
- `hermes` (default): most others, Qwen3 included.
- No parser (`VLLM_TOOL_CALLING_FLAGS=`): ReAct environments, which send no tool
  schema.

The reasoning parsers and attention backends a few families need are in the
[reference](../agent-docs/infrastructure/rollout-servers.md#vllm) ↗.

### Serve bf16 weights

You can't update the weights of a quantized engine, because an update cannot reach the transformed
tensors it stores. Serve bf16 weights instead. For GPT-OSS, that means converting the release to
bf16, since the stock checkpoint is MXFP4.

The one exception is `rollout_weight_precision: fp8_block` for a validated family. Export the
server's checkpoint with `scripts/before_training/export_block_fp8.py`, serve it with the triton MoE
backend, and on SGLang also export `SGLANG_ENABLE_JIT_DEEPGEMM=0` before `docker compose up`. Each
sync then pushes block-FP8 weights, which saves engine memory and speeds up SGLang decode, at the
cost of a slower sync than bf16
([FP8 rollouts](../agent-docs/infrastructure/rollout-servers.md#fp8-rollouts) ↗).

The trainers send every sampling field with each request, so the run config decides how rollouts
sample, not the checkpoint's `generation_config.json`.

## SGLang instead

Async GRPO can use SGLang with `rollout_backend: sglang`. Online GRPO is
vLLM-only.

```bash
make build-sglang      # or pull public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.2 and set SGLANG_IMAGE to it
SGLANG_MODEL=Qwen/Qwen3-30B-A3B SGLANG_MODEL_DIR=/path/to/checkpoints SGLANG_CUDA_DEVICES=7 \
    docker compose -f docker-compose.sglang.yml up -d
```

Use an SGLang image from Halo 1.3.0 or later, or build one with `make build-sglang`, for Mistral 3
models (Ministral 3, Devstral Small 2). The trainer refuses an earlier image because it lacks the
patch required for the weight updates.

The variables mirror vLLM's (`SGLANG_MODEL`, `SGLANG_PORT`, `SGLANG_CUDA_DEVICES`,
`SGLANG_TP`, `SGLANG_GPU_MEM`), with two differences:

- `SGLANG_MODEL_DIR` is required. It is the host directory holding a local
  `SGLANG_MODEL`; for a hub id, name any existing directory.
- By default `SGLANG_TOOL_PARSER` reads the parser off the chat template. On a template it can't read
  (the Qwen3 2507 releases, Ling-mini-2.0), that disables the parser, which the trainer refuses on a
  tool-using environment. Set `SGLANG_TOOL_PARSER=qwen25` for Qwen3 and `hermes` for Ling
  ([Tool parsers on SGLang](../agent-docs/infrastructure/rollout-servers.md#tool-parsers-on-sglang) ↗).

The image and the compose file set `NCCL_CUMEM_ENABLE=1`, which weight sync requires on the server.
If you start a container with `0`, or from an SGLang image published before Halo 1.3.1, set it to
`1` ([Rollout Servers → SGLang](../agent-docs/infrastructure/rollout-servers.md#sglang) ↗).

Weight sync requires this repository's SGLang image (the trainer refuses to run against any other).
It matches NCCL with the training image and patches the Gemma 4 router so that a synced router
weight is used.

The engines differ in which families they can update online, and the scripts refuse an unsupported
pair at startup and say why. See the [Supported Matrix](supported-matrix.md#rollout-engines) for the
lists. Use vLLM unless you need SGLang.

## Where the server lives

On a single machine, give the server the spare GPUs and the trainer the rest. Use
`network_mode: host` for both containers, because the server dials back to the trainer on its group
port and then on a random NCCL port, and a bridge network publishes neither.

![Separate inference node: the trainer and its Ray actors on node 1, the rollout server on node 2 joined to the
trainer's NCCL group on port 51216 while actors post to it over HTTP, with the port, Ray and EFA settings listed
below](../agent-docs/assets/diagrams/multi_node_separate_inference.png)

You can also run the server on its own node. In this case, the trainer binds the weight-sync group
and the server's workers dial back to it. The Ray actors reach the server over HTTP.

![Dedicated rollout nodes: one training node, two inference nodes with one rollout_server_configs entry each and its
own group port, and a GPU-less actor tier joined through ray_address posting round-robin across the
servers](../agent-docs/assets/diagrams/multi_node_dedicated_rollout.png)

At scale, each inference node gets its own entry in `rollout_server_configs` and its own
`group_port`, and the actors round-robin across the servers. You can also run the environment actors
on GPU-less nodes in the same Ray cluster.

### Across nodes

The compose files use TCP sockets for the sync by default, so switch it to the fabric. On EFA hosts,
add the overlay after the base compose file and start the trainer with `make ... EFA=1`:

```bash
docker compose -f docker-compose.vllm.yml -f docker-compose.vllm.efa.yml up -d vllm-server
```

SGLang has the same pair (`docker-compose.sglang.efa.yml`). Both the trainer and the server must run
images built from this repo, because a mismatched fabric stack will form the group and then hang on
the first collective. Check the transport before training:

```bash
halo run weight-sync-transport --server_url http://<server>:8000 --backend vllm --expect efa
```

## How the trainer finds it

Async GRPO takes `rollout_server_url` to name one server, or `rollout_server_configs` to name
several (a list of `{url, group_port}`; two or more turn prefetch on by default). Online GRPO takes
`vllm_server_host` and `vllm_server_port`. The weight-sync port is bound on the trainer host:
`rollout_group_port` for async GRPO (a server entry without its own `group_port` uses it plus the
entry's index) and `vllm_group_port` for online GRPO
([fields and defaults](../agent-docs/reference/configuration-reference.md#asyncrolloutconfig) ↗).

- Give each server its own group port, even when they run on different hosts, since they all bind on
  the trainer. Setting `rollout_sync_topology: single_group` forms one group over all the servers,
  sends each chunk once, and uses the one `rollout_group_port`
  ([how it fails](../agent-docs/infrastructure/rollout-servers.md#one-group-over-every-server) ↗).
- If the server can't dial back to the trainer's address on the route to it, for example due to
  asymmetric routing on a multi-homed host, you can specify the trainer's address by setting
  `VLLM_GROUP_HOST` or `SGLANG_GROUP_HOST` in the trainer's environment, or by adding a `group_host`
  entry for each server. The trainer must be able to bind to this address.
- The group port accepts unauthenticated connections until the trainer closes its
  communicator, so keep it reachable from trusted hosts only.
- The trainer refuses a group address that is behind NAT or a port mapping. Set
  `HALO_WEIGHT_SYNC_BIND_ALL=1` to listen on every interface instead, but only where no untrusted
  host can reach the port.

## What weight sync does

After an optimizer step, the trainer streams the whole model over NCCL into the running engine
without restarting it or writing a checkpoint to disk. Every server pauses for the push. In-flight
requests keep their tokens and resume under the new weights: vLLM freezes them, SGLang requeues
them.

A LoRA run on SGLang can send only the adapter. With `rollout_adapter_sync: true`, it pushes the frozen
base once, then loads the small adapter after each step without pausing the server. Launch the server
with `SGLANG_LORA_MAX_RANK` set to at least `lora_r`. vLLM supports adapter sync only for Inkling-2-Small
and Inkling-2-Mini. Use `halo:vllm-0.34.0rc1.dev1133` and set `rollout_adapter_dir`. Both models keep
their launch weights without a base push. Mini takes attention adapters only.
Give each live run its own servers and its own `rollout_adapter_dir`, because a run's first sync unloads
every `halo-adapter-*` version on the servers and deletes every `halo-adapter-*` directory in
`rollout_adapter_dir`. The trainer refuses a model or server it cannot serve this way and names the
reason ([Adapter sync](../agent-docs/infrastructure/rollout-servers.md#adapter-sync) ↗).

MoE models must be served with `--moe-backend triton` (`--moe-runner-backend triton` on SGLang),
which is also the compose default. The backends the engine selects on its own repack the expert
weights after loading, so an update would write to the wrong layout without an error. The trainer
refuses a server that reports one of these.

## When it goes wrong

| Sign | Cause and fix |
| --- | --- |
| 400 on every rollout, zero tokens back | The server cannot take a reasoning cap. Set `VLLM_REASONING_PARSER`, or drop the run's reasoning cap, and leave `VLLM_USE_V2_MODEL_RUNNER` unset. |
| `… the server parsed no call` by the second round | Wrong tool-call parser on a tool-using environment; the calls came back as text. A missing parser is refused at startup. If the parser is right and the model only writes malformed calls so far, raise `tool_parser_watch_rounds` or set it to `null`. |
| `No token carried a policy gradient …` | If every group is tied or dropped, read the shares in the message. A run that has not trained yet stops after `zero_gradient_round_limit` rounds in a row, so raise it for a very sparse reward. After its first trained round, a streak only warns. |
| `… does not report the toolkit's image`, or another `cannot serve this run` at startup | The server is a hand-run or upstream one, an earlier release's vLLM image, or the vLLM tag of another family. Build or pull this release's image of the tag named in the message, and pass the flags it names. |
| `… renders this prompt differently from the trainer`, or `… renders the same prompt whatever the episode's reasoning effort` | The server's chat template is not the trainer's. Serve the file the run's `chat_template:` names with `VLLM_CHAT_TEMPLATE` or `SGLANG_CHAT_TEMPLATE`. |
| `Could not bind the weight-transfer group port` | Another process holds the port, two servers share one, or an outbound connection took it. Give each server its own `group_port`, reserve it or pick one outside `32768–60999`, and remove stale containers. |
| `/health` is 200 but nothing generates | A trainer died mid-sync and left the engine paused. Resume it, or restart the container if the push had started. |
| A server restarted during the run | Between syncs the trainer reconnects, warns and pushes the current weights. A server that fails mid-push stays paused and logs `RESTART the … server`: restart the container. |
| Two `400`s in the SGLang log as the trainer connects | The trainer is clearing a group and session that an earlier trainer may have left behind. A fresh server has neither, so both calls answer `400` and the trainer logs `holds no weight-update group or update session`. There is nothing to fix. |
| The first sync stops with `… was still running 5s after …` | The server's half of the weight-sync group failed or never joined. The message carries the server's reply, or a list of causes if there was no reply; a server running without `NCCL_CUMEM_ENABLE=1` is one. Restart a server the message says is left paused, or that stays paused. |
| A run looks stuck after its server stopped | This is a slow failure, not a hang. With the server killed, the run raised 253–258 s after the fault on both engines, naming the server, at `rollout_connection_timeout: 180`. A frozen SGLang server (`docker pause`) took about 20 minutes at two trainer ranks. |

Group formation and first-collective hangs are in
[Troubleshooting](troubleshooting.md#rl-runs-vllm--sglang).

For throughput, run one engine per GPU rather than two engines with half the memory each. Give each
server container its own CPU cores, and leave prefix caching on for multi-turn environments.

## Go deeper

- [Rollout Servers](../agent-docs/infrastructure/rollout-servers.md) ↗: every
  flag, the sync internals, measured transport rates and the full
  troubleshooting table.
- [Online GRPO (RLVR)](training-methods/online-grpo.md) ·
  [Async GRPO with Environments](training-methods/async-grpo-environments.md)
- [Supported Matrix](supported-matrix.md#rollout-engines) ·
  [Clusters and Multi-Node](clusters.md) ·
  [Troubleshooting](troubleshooting.md)
