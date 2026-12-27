# Rollout Servers

In on-policy RL, you generate with the model while you train it. Halo does the generation in a
separate inference container, either vLLM or SGLang, and the trainer talks to it over HTTP and
pushes fresh weights into it over NCCL. The training process never imports either engine, so you are
responsible for starting, stopping and scaling the server.

[Online GRPO (RLVR)](training-methods/online-grpo.md) and
[Async GRPO with Environments](training-methods/async-grpo-environments.md) require that you have a
server running before you launch. No other method has this requirement.

**The server must own GPUs that no trainer rank uses.** If they overlap, group formation fails at
its 120 s deadline, because NCCL requires a different device for every member of the sync group. Set
`CUDA_VISIBLE_DEVICES` on both sides to split the GPUs.

## Start a vLLM server

Build the image from `Dockerfile.vllm`, or pull it:

```bash
make build-vllm        # or pull public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.2 and set VLLM_IMAGE to it

VLLM_MODEL=Qwen/Qwen3-30B-A3B VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 \
    docker compose -f docker-compose.vllm.yml up -d vllm-server

curl -s localhost:8000/health
```

This server uses GPUs 6 and 7. The trainer's default is `0,1,2,3,4,5,6`, which would overlap with
GPU 6, so start the trainer with `TRAINER_CUDA_DEVICES=0,1,2,3,4,5`.

The compose file needs `HALO_SCRATCH` set, even if you only start this server and not the trainer.
It is the large scratch volume that the trainer uses, so set it once in the `.env` file in the root
of the repo.

Use the server image from the same release of Halo that you use for the trainer. The trainer refuses
a vLLM server older than 0.32.0. It also refuses the `halo:vllm-0.32.0` image from an older release
of Halo, because that image doesn't name an engine build.

The `docker-compose.vllm.yml` file already passes the flags that you need for RL. The values that
you usually need to set are `VLLM_MODEL`, `VLLM_CUDA_DEVICES`, `VLLM_TP` to match your list of
devices, `VLLM_GPU_MEM`, `VLLM_TOOL_PARSER` (see below), `VLLM_REASONING_PARSER` if you are capping
reasoning, and `VLLM_CHAT_TEMPLATE` to the `chat_template:` file that you use on the trainer. The
compose file mounts that file under `/jinja-templates/`.

See [Rollout Servers → vLLM](../agent-docs/infrastructure/rollout-servers.md#vllm) ↗ for all of the
variables and their defaults.

If you're serving a Ministral 3 Hub release, pass `--config-format mistral` in `VLLM_EXTRA_ARGS`. This
applies the tower's llama-4 query scale. The trainer refuses a window past position 16,384 without it,
so you need to cap the window with `--max-model-len 16384` in that case
([Dense mistral3 towers](../agent-docs/infrastructure/rollout-servers.md#dense-mistral3-towers) ↗).

For Qwen4-35B-A3B, use a local copy of the release, at `VLLM_TP=1`, and pass
`--tokenizer <release>/tokenizer-compat --limit-mm-per-prompt '{"image":0,"video":0}'` through
`VLLM_EXTRA_ARGS`. The root tokenizer has no chat template. The trainer only accepts this server on one
GPU, as a push into it has only been run on this shape
([Qwen4](../agent-docs/models/qwen4_exp.md#environment-grpo-on-vllm) ↗).

To serve it on SGLang, pass
`--tokenizer-path <release>/tokenizer-compat --json-model-override-args '{"language_model_only": true}'`
through `SGLANG_EXTRA_ARGS`, with `SGLANG_TP=1`, `SGLANG_TOOL_PARSER=qwen3_coder` and
`SGLANG_REASONING_PARSER=qwen3`
([Qwen4 on SGLang](../agent-docs/models/qwen4_exp.md#environment-grpo-on-sglang) ↗).
`--language-model-only` makes SGLang fail at start for this model.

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

You can't update the weights of a quantized engine, because an update can't reach the transformed
tensors that the engine stores. The weights you serve have to be bf16. For GPT-OSS, that means
converting the release to bf16, since the stock checkpoint is MXFP4.

The one exception is `rollout_weight_precision: fp8_block` for a validated family. Export the
server's checkpoint with `scripts/before_training/export_block_fp8.py` and serve it with the triton
MoE backend. On SGLang, also export `SGLANG_ENABLE_JIT_DEEPGEMM=0` before `docker compose up`.
Block-FP8 weights are then pushed on each sync. That saves engine memory and speeds up SGLang
decode, but the sync is slower than with bf16
([FP8 rollouts](../agent-docs/infrastructure/rollout-servers.md#fp8-rollouts) ↗).

No matter what is in the checkpoint's `generation_config.json`, the trainers send every sampling
field with each request, so the run config is what controls how rollouts are sampled.

## SGLang instead

Async GRPO can use SGLang with `rollout_backend: sglang`. Online GRPO is
vLLM-only.

```bash
make build-sglang      # or pull public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.2 and set SGLANG_IMAGE to it
SGLANG_MODEL=Qwen/Qwen3-30B-A3B SGLANG_MODEL_DIR=/path/to/checkpoints SGLANG_CUDA_DEVICES=7 \
    docker compose -f docker-compose.sglang.yml up -d
```

For Mistral 3 models (Ministral 3, Devstral Small 2), use an SGLang image from Halo 1.3.0 or later,
or build one yourself with `make build-sglang`. The trainer refuses an earlier image, because it is
missing the patch required for the weight updates.

The variables mirror the vLLM ones (`SGLANG_MODEL`, `SGLANG_PORT`, `SGLANG_CUDA_DEVICES`, `SGLANG_TP`
and `SGLANG_GPU_MEM`), with two differences:

- `SGLANG_MODEL_DIR` is required. It is the directory on the host that contains the local
  `SGLANG_MODEL`. If `SGLANG_MODEL` is a hub id, you can put any directory that exists.
- By default, `SGLANG_TOOL_PARSER` reads the parser from the chat template. This does not work for some
  templates (the Qwen3 2507 releases, Ling-mini-2.0). There it disables the parser, which the trainer
  refuses to run with on a tool-using environment. Use `SGLANG_TOOL_PARSER=qwen25` for Qwen3 and
  `hermes` for Ling. See
  [Tool parsers on SGLang](../agent-docs/infrastructure/rollout-servers.md#tool-parsers-on-sglang) ↗.

Weight sync requires `NCCL_CUMEM_ENABLE=1` on the server. The image and the compose file set it by
default, but if you're starting a container with this variable set to `0`, or from an SGLang image
published before Halo 1.3.1, you need to set it to `1`
([Rollout Servers → SGLang](../agent-docs/infrastructure/rollout-servers.md#sglang) ↗).

Weight sync also requires this repository's SGLang image (the trainer refuses to run against any
other). This image matches NCCL with the training image and has a patch to the Gemma 4 router so
that a synced router weight is used.

The engines differ in which families they can update online. If you request a pair that is not
supported, the scripts refuse it at startup and tell you why. See the
[Supported Matrix](supported-matrix.md#rollout-engines) for the lists. Use vLLM unless you need
SGLang.

## Where the server lives

On a single machine, give the server the spare GPUs and the trainer the rest. Set
`network_mode: host` on both containers, because the server dials back to the trainer on its group
port and then on a random NCCL port, and a bridge network doesn't publish either of those.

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

By default the compose files use TCP sockets for the sync, so switch it to the fabric. If you are on
EFA hosts, add the following overlay after the base compose file and start the trainer with
`make ... EFA=1`:

```bash
docker compose -f docker-compose.vllm.yml -f docker-compose.vllm.efa.yml up -d vllm-server
```

SGLang comes with the same pair (`docker-compose.sglang.efa.yml`). The trainer and the server must
both run images built from this repo, because two mismatched fabric stacks form the group and then
hang on the first collective. Check the transport before you start training:

```bash
halo run weight-sync-transport --server_url http://<server>:8000 --backend vllm --expect efa
```

## How the trainer finds it

Async GRPO takes either `rollout_server_url`, which names a single server, or
`rollout_server_configs`, which names several in a list of `{url, group_port}`. Two or more servers
turn prefetch on by default. Online GRPO takes `vllm_server_host` and `vllm_server_port`.

The weight-sync port is bound on the trainer host. For async GRPO that is `rollout_group_port`, and
a server entry without its own `group_port` uses that port plus the entry's index. For online GRPO
it is `vllm_group_port`
([fields and defaults](../agent-docs/reference/configuration-reference.md#asyncrolloutconfig) ↗).

- Give each server its own group port, even if the servers are on different hosts, because they all
  bind on the trainer. If you set `rollout_sync_topology: single_group`, then all of the servers are
  put into one group, and the trainer sends each chunk only once. This uses the one
  `rollout_group_port`
  ([how it fails](../agent-docs/infrastructure/rollout-servers.md#one-group-over-every-server) ↗).
- If the server cannot dial back to the address of the trainer on the route to it, for example
  because of asymmetric routing on a multi-homed host, you can set `VLLM_GROUP_HOST` or
  `SGLANG_GROUP_HOST` in the trainer's environment, or add a `group_host` entry for each server, to
  specify the address of the trainer. The trainer must be able to bind to this address.
- The group port accepts unauthenticated connections until the trainer closes its communicator, so
  only allow connections from trusted hosts.
- The trainer refuses a group address that is behind NAT or a port mapping. If you want it to listen
  on all interfaces instead, set `HALO_WEIGHT_SYNC_BIND_ALL=1`, but only do this if no untrusted
  host can reach the port.

## What weight sync does

After an optimizer step, the trainer pushes the whole model to the running engine over NCCL, without
restarting the engine or writing a checkpoint to disk. Every server pauses for the push, and requests in
flight keep their tokens and continue under the new weights. vLLM freezes them, and SGLang requeues them.

If you're running LoRA on SGLang, you can choose to sync only the adapter. Set
`rollout_adapter_sync: true` and the trainer pushes the frozen base model to the server once, and then
loads the small adapter after each step without pausing the server. You must set `SGLANG_LORA_MAX_RANK`
to at least `lora_r` when launching the server.

On vLLM, only Inkling-2-Small and Inkling-2-Mini can be served this way, and only from
`halo:vllm-0.34.0rc1.dev1133`. You must also set `rollout_adapter_dir`. Both models keep their launch
weights, so there is no base push. Mini takes attention adapters only.

If you have several live runs at the same time, you must use separate servers and a separate
`rollout_adapter_dir` for each, because the first sync of a run unloads all `halo-adapter-*` versions
from the servers and deletes all `halo-adapter-*` directories in `rollout_adapter_dir`.

The trainer refuses a model or server that it cannot serve this way, and tells you why
([Adapter sync](../agent-docs/infrastructure/rollout-servers.md#adapter-sync) ↗).

The backends the engine selects on its own repack the expert weights after loading, so an update
would land in the wrong layout without raising an error. MoE models must be served with
`--moe-backend triton` (`--moe-runner-backend triton` on SGLang), which is also the compose default.
The trainer refuses a server that reports one of the backends that repack.

## When it goes wrong

| Sign | Cause and fix |
| --- | --- |
| 400 on every rollout, zero tokens back | The server cannot take a reasoning cap. Set `VLLM_REASONING_PARSER`, or drop the run's reasoning cap, and leave `VLLM_USE_V2_MODEL_RUNNER` unset. |
| `… the server parsed no call` by the second round | The tool-call parser is wrong for this tool-using environment. The calls came back as plain text. On such an environment, a missing parser is refused at startup. If the parser is right but the model has only produced malformed tool calls so far, you can raise `tool_parser_watch_rounds` or set it to `null`. |
| `No token carried a policy gradient …` | If every group is tied or dropped, read the shares in the message. A run that has not trained yet stops after `zero_gradient_round_limit` rounds in a row, so raise it for a very sparse reward. After its first trained round, a streak only warns. |
| `… does not report the toolkit's image`, or another `cannot serve this run` at startup | The server is a hand-run or upstream one, an earlier release's vLLM image, or the vLLM tag of another family. Build or pull this release's image of the tag named in the message, and pass the flags it names. |
| `… renders this prompt differently from the trainer`, or `… renders the same prompt whatever the episode's reasoning effort` | The server's chat template is not the trainer's. Serve the file the run's `chat_template:` names with `VLLM_CHAT_TEMPLATE` or `SGLANG_CHAT_TEMPLATE`. |
| `Could not bind the weight-transfer group port` | Another process is using the port, two servers are using the same one, or an outbound connection took it. Give each server its own `group_port`, reserve the port or choose one outside the `32768–60999` range, and remove any stale containers. |
| `/health` is 200 but nothing generates | A trainer died mid-sync and left the engine paused. Resume it, or restart the container if the push had started. |
| A server restarted during the run | Between syncs the trainer reconnects, warns and pushes the current weights. A server that fails mid-push stays paused and logs `RESTART the … server`: restart the container. |
| Two `400`s in the SGLang log as the trainer connects | The trainer is clearing a group and session that an earlier trainer may have left behind. A fresh server has neither, so both calls answer `400` and the trainer logs `holds no weight-update group or update session`. There is nothing to fix. |
| The first sync stops with `… was still running 5s after …` | The server's half of the weight-sync group failed or never joined. The message carries the server's reply, or a list of causes if there was no reply; a server running without `NCCL_CUMEM_ENABLE=1` is one. Restart a server the message says is left paused, or that stays paused. |
| A run looks stuck after its server stopped | This is a slow failure, not a hang. With the server killed, the run raised 253–258 s after the fault on both engines, naming the server, at `rollout_connection_timeout: 180`. A frozen SGLang server (`docker pause`) took about 20 minutes at two trainer ranks. |

For hangs during group formation or the first collective, see
[Troubleshooting](troubleshooting.md#rl-runs-vllm--sglang).

For throughput, it's better to run one engine per GPU than to run two engines with half the memory
each. Also give each server container its own CPU cores, and leave prefix caching on for multi-turn
environments.

## Go deeper

- [Rollout Servers](../agent-docs/infrastructure/rollout-servers.md) ↗: every
  flag, the sync internals, measured transport rates and the full
  troubleshooting table.
- [Online GRPO (RLVR)](training-methods/online-grpo.md) ·
  [Async GRPO with Environments](training-methods/async-grpo-environments.md)
- [Supported Matrix](supported-matrix.md#rollout-engines) ·
  [Clusters and Multi-Node](clusters.md) ·
  [Troubleshooting](troubleshooting.md)
