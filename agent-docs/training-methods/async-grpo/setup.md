# Servers and Launch

## GPU split

The trainer GPUs must not overlap the server's, because NCCL needs a distinct device for every rank of the sync
group. Nothing checks this up front, so use `CUDA_VISIBLE_DEVICES` to keep them apart. The compose files put the
server on GPU 7 (`docker-compose.vllm.yml` puts its trainer on 0–6). If they overlap, or a server never joins, group
formation fails in `init_communicator()` at the `HALO_WEIGHT_SYNC_FORMATION_TIMEOUT_SECONDS` deadline (120 s) on
either engine. The INFO line logged just before that names the trainer device.

## Rollout backend

`rollout_backend: vllm` is the default, and `sglang` is the other choice.

- A model the engine cannot update online is refused at construction
  ([which families each serves](../../infrastructure/rollout-servers.md#which-families-each-engine-serves)).
- SGLang also refuses `rollout_max_thinking_tokens` ([SGLang](reasoning.md#sglang)) and
  [`carry_reasoning`](episodes.md#carried-reasoning).
- TRL's `top_p`, `top_k`, `min_p`, `repetition_penalty` and `generation_kwargs` do not reach a sampler, so setting
  one of them away from its TRL default is refused at trainer construction. The first four have `rollout_*`
  equivalents ([Sampling](episodes.md#sampling)). `temperature` is force-set to `rollout_temperature`, so log-probs
  are scored at the sampling temperature.

At startup, rank 0 waits for each server up to `rollout_connection_timeout` and raises past it, so a server that is
still loading cannot skip the checks. It then probes each server:

- It raises when one turn cannot fit the served window. A turn needs `max_prompt_length`, the environment's measured
  prompt overhead and `rollout_max_tokens` together.
- It warns if the multi-turn worst case does not fit, which is the same prompt budget plus the smaller of
  `max_turns × rollout_max_tokens` and `rollout_max_episode_tokens`.
- It raises on a server off Halo's image or launched without a flag the run needs
  ([Startup preflight](../../infrastructure/rollout-servers.md#startup-preflight)).
- `verify_backend()` sends every external reward term (`judge`, `reward_model`, `whitecircle`) one probe sample from
  rank 0 and fails the launch on a term that returns no verdict
  ([Probe and retries](../grpo/rewards/README.md#probe-and-retries)).

Before those probes, every rank raises if the run's chat template cannot render a setting the run uses: thinking
off, an effort level an episode can run at, carried reasoning or `preserve_thinking`
([Effort templates](reasoning.md#effort-templates), [Thinking off](reasoning.md#thinking-off)).

## Starting a server

```bash
make build-vllm
VLLM_MODEL=<hub-id-or-path> VLLM_CUDA_DEVICES=7 \
    docker compose -f docker-compose.vllm.yml up -d vllm-server

make build-sglang
SGLANG_MODEL=<hub-id-or-path> SGLANG_CUDA_DEVICES=7 \
    docker compose -f docker-compose.sglang.yml up -d sglang-server
```

Compose exits with an error if a file's host path is unset. The vLLM file needs `HALO_SCRATCH`, a large volume that
the server and the training service both mount at the same path. It holds a checkpoint the server boots from and
`rollout_adapter_dir`. The SGLang file needs `SGLANG_MODEL_DIR`, the directory it mounts read-only. Export these, or
set them once in the repo-root `.env`, which compose reads.

Check `/health` (`:8000` for vLLM, `:30000` for SGLang) before launching the trainer. The code-contests recipes
raise `rollout_connection_timeout` to 180 s. See [Rollout Servers](../../infrastructure/rollout-servers.md#vllm)
for the parsers, `--moe-backend triton` and the other launch flags.

## Candidate log-probs

`score_centering_top_k` reads candidate log-probs from an SGLang server of Halo's image, which returns them as flat
arrays. vLLM is refused, and a startup probe refuses a server that does not return them
([Candidate log-probs](../../infrastructure/rollout-servers.md#candidate-log-probs)).

## Launching the trainer

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node=4 \
    scripts/training/grpo/environmental.py <config>
```

- Add `--expert_parallel_size=4` for MoE expert distribution.
- `halo launch grpo/environmental <config> --nproc 4` builds the same `torchrun` line. You still set the device split
  and `DIST_NCCL_TIMEOUT_MINUTES` yourself.
- `accelerate launch` works only for plain data parallelism on a dense model. On a MoE it refuses the EP layers that
  weight sync needs.
- Context and Pipeline Parallelism are rejected at config time.

## Expert parallelism group size

Dense models and `ep1` configs (no expert distribution) skip this. Set `expert_parallel_size` to the trainer-GPU count
to form one DeepEP dispatch group, as the recipes do. `ep_size: 2` also runs as several 2-rank groups, and node-local
groups repeat across NVLink domains. Within one domain, a group larger than `ep_size: 2` but narrower than the domain is
rejected at config time: `ep4` on 4 trainer GPUs passes, but on 8 it does not
([DeepEP](../../infrastructure/deepep.md#reliable-ep-group-shapes)).

- `ep_size: 8` needs 9 GPUs or a second node, since the server holds one.
- ZeRO-3 (`fsdp_reshard_after_forward: true`) is rejected wherever an expert-distribution group exists, because
  its backward all-gather races the DeepEP combine. It only runs at `ep_size: 1` with no expert TP, and not
  alongside attention TP with data parallelism
  ([ZeRO-2 vs ZeRO-3](../../parallelism/data-parallelism.md#zero-2-vs-zero-3-reshard_after_forward)).
- With `beta > 0` and no PEFT, the script loads a frozen reference model. It loads the reference the same way as the
  policy (run dtype, `model_revision`, attention, `reset_sinks`), from `model_name_or_path` and never from a resume
  checkpoint, and passes it to TRL in place of TRL's fp32 copy
  ([Online GRPO](../grpo/online.md#grpo-objective-for-verifiable-rewards)). Every rank holds an unsharded dense
  replica, which is refused before it loads if it exceeds half the free GPU memory or 80% of the node's available
  host RAM across its ranks ([sizing](../grpo/online.md#grpo-objective-for-verifiable-rewards)). To avoid holding a
  reference, use `beta: 0`, or `use_peft: true` with an attention target off TP (which refuses adapters).

## Weight synchronization

A forced sync happens at train-begin, after the resume restore and before the first rollout or `eval_on_start`.
Prefetch also starts there, so no rollout uses pre-restore weights. Later syncs happen at the start of a step, before
that round's generation.

- `sync_weights_every_n_steps` (default `1`) trades freshness for pause time. On slow environments, sync every 2–4
  steps.
- `rollout_group_port` (default `51216`, either backend) is bound on the trainer host, one listener per server, so two servers on the same port collide even on different hosts. With several servers, it is the base: an entry with no `group_port` binds `rollout_group_port + index`, or its own kernel-assigned port if the base is `0` (under `single_group` it is the one port of the one group). TRL's `vllm_group_port` is refused here, though Online GRPO reads it.
- An error on any rank raises on all ranks together, at startup and on every push. The exception is an engine
  restarted between syncs, where the client reconnects and re-sends, with a warning
  ([Streaming and quiesce](../../infrastructure/rollout-servers.md#streaming-and-quiesce)).
- Each EP layer's expert gather assembles the full expert set on the forwarding rank alone, which also holds the
  layer issued ahead (`HALO_WEIGHT_SYNC_GATHER_AHEAD`, 1 by default). That rank's peak therefore scales with total
  expert count, not `ep_size` ([Streaming and quiesce](../../infrastructure/rollout-servers.md#streaming-and-quiesce)).

## Multiple servers and prefetch

Prefetch rolls out the next rounds while the current one trains, so each round trains `prefetch_depth` rounds stale
(one optimizer step each at the default `steps_per_generation`), and the
[importance sampling correction](objective.md#importance-sampling-correction) covers the lag. With `enable_prefetch`
unset, prefetch is on for two or more servers and off for a single one (`rollout_server_url`, default
`http://localhost:8000`, or a one-entry `rollout_server_configs`), where the step stays serial with no weight lag.
`true` prefetches on a single server too, and `false` never prefetches.

```yaml
rollout_server_configs:
  - {url: "http://localhost:8000", group_port: 51216}
  - {url: "http://localhost:8001", group_port: 51217}
```

- `rollout_sync_topology: single_group` forms one weight-sync group over every server and broadcasts each chunk once.
  The default, `per_server`, sends each chunk to each server over its own group. `auto` picks `single_group` when two or
  more servers report the same model and the same weight-loading flags
  ([One group over every server](../../infrastructure/rollout-servers.md#one-group-over-every-server)). `single_group`
  takes one `rollout_group_port` and no per-entry `group_port`. Online GRPO talks to one server, so it has no such
  field.
- With `rollout_adapter_sync: true` (LoRA), only the adapter is sent and nothing is paused. A round in flight
  finishes on the adapter version it started with, and rounds drawn later use the newest. SGLang takes one base
  push first.
  For Inkling-2-Small and Inkling-2-Mini, vLLM keeps the base it launched with and loads each adapter from
  `rollout_adapter_dir` ([Adapter sync](../../infrastructure/rollout-servers.md#adapter-sync)).
- Every push pauses all servers at once. The rounds in flight wait for the push to finish, then resume under the new
  weights with the tokens they hold (vLLM freezes them, SGLang requeues them), so one server can overlap a round with
  the update the same way several can.
- Prefetch runs `prefetch_depth` rounds deep (default `1`). Each step pops the oldest submitted round, then submits
  its own prompts. The worker collects all pending rounds at once and delivers them in submission order, so a round
  is trained `prefetch_depth` rounds after it was drawn.
- Until the pipeline is full, each step is a cold round: it collects its own prompts synchronously and submits them
  too. A run starts with `prefetch_depth` cold rounds, each of which is trained twice.
- Raise `prefetch_depth` if every step misses while the servers drain at the end of each round, so that the next
  round's episodes fill them. Each round in flight holds its own `max_concurrent_rollouts`, so the servers hold KV for
  up to `prefetch_depth` rounds, every sync lands on all of them, and an eval round shares the servers with them.
- `rollout_actor_budget` and an explicit `max_concurrent_rollouts` are both refused below `1`. A `prefetch_depth`
  above `1` is refused when prefetch is off, and the error names `enable_prefetch: false` or the opt-in a
  one-server run left unset.

`async/prefetch_hit_rate` tells you which phase bounds the step, not whether the servers are healthy. On a short
single-turn environment it should approach 1. If it is below about 0.8, add servers or raise `max_concurrent_rollouts`
or `rollout_actor_budget`. On a multi-turn environment the round takes longer than the update, so it sits near 0 at
`prefetch_depth: 1`, and a deeper pipeline raises it.

### Prefetch across a resume

A checkpoint stores each rank's submitted-but-untrained rounds, oldest first, as `prefetch_pending-<rank>-of-<world>.pt`, and a resume resubmits them in that order before its first round. The same file also holds the run's halting counters, so a resume at a different world size, or from a checkpoint with no file, restarts their patience at zero and logs it.

By default, saves fall on a generation round boundary because `steps_per_generation` matches
`gradient_accumulation_steps` and `num_iterations` is 1. A save inside a round also stores each rank's scored
micro-batches in training order, even with prefetch off. They keep the old log-probabilities, importance ratios,
replay routing and optimizer skip decision.
Training finishes that round before it takes a pending one. The servers still sample the pending prompts again,
so later completions can differ. Saves at round boundaries omit the batch.

Routing replay adds 2 bytes per recorded token per layer per selected expert. For 16 rows of 32,768 recorded
tokens each, 48 layers and 8 experts per token, the routing data alone adds 384 MiB per rank.

- With `ignore_data_skip`, the loader starts the epoch over. Halo discards the active batch but keeps pending prompts.
- All ranks drop the batch with a warning if one rank lacks it or its [position](../../parallelism/data-loading.md#per-trainer-sampling)
  or optimizer step differs. Keep `steps_per_generation`, `num_iterations`, `gradient_accumulation_steps`,
  `beta`, `routing_replay` and `skip_update_masked_frac` unchanged to reuse it. Without a saved batch, a mid-round resume applies the offset
  to the first round it collects. Under prefetch that can skip rows and repeat prompts.
- If you resume under a smaller `prefetch_depth`, the oldest rounds that fit in the new depth are resubmitted,
  with a warning, and the newer ones are not trained. If you resume under a larger one, the run starts with cold
  rounds until the pipeline is full.
- If there is no file for this world size, or it was drawn under another group size, round size or DP slice,
  the resume starts with cold rounds: those batches are skipped and the next ones train twice.
- Under TP or ETP only the leader submits prompts. Followers still restore their own scored micro-batches.
- If a file is present on only some ranks (a non-shared filesystem under a different rank-to-node placement, or a torn copy), the resume raises. Resume with the same placement that saved it, or delete the `prefetch_pending-*` files for cold rounds, which also resets the halting counters the files carry.

![One rollout server (compose default, prefetch unset): the push pauses the engine, so step time is sync + round + update](../../assets/diagrams/environmental_grpo_single_server.png)

![Two rollout servers with prefetch: step time is sync + max(round, update)](../../assets/diagrams/environmental_grpo_multi_server.png)

## Multi-node

Point `ray_address` at the cluster head ([Ray Cluster](../../infrastructure/ray.md#multi-node)) and give each
inference node its own `rollout_server_configs` entry and `group_port`, plus `group_host` where the trainer's routable
address differs per server.

- Use resolvable host names. A loopback URL is refused at startup when the run spans several nodes, because each node
  would reach a different engine or none, and only the forwarding rank's node takes weight pushes. A single-node launch
  keeps its loopback URL only while its Ray cluster has no other live node, since actors can be placed on any node in
  the cluster.
- On a local Ray, `rollout_actor_budget` is a per-node budget, split over the node's rollout ranks. On a shared one it
  is the cluster-wide total, split over every rollout rank. Actors are soft-pinned to the rank's node
  ([pool sizing](../../infrastructure/ray.md#pool-sizing)).
- The trainer's NCCL address must be routable from the serving nodes. By default it is the trainer's address on the
  route to each server. If the server cannot dial that back (NAT, asymmetric routing), set `VLLM_GROUP_HOST` or
  `SGLANG_GROUP_HOST` ([Group rendezvous](../../infrastructure/rollout-servers.md#group-rendezvous)).
- The sync runs over EFA when both sides use their EFA overlays
  ([Servers on other nodes](../../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)), otherwise
  over sockets.
- When both sides share one host, run the trainer container with `--network=host` too, or `localhost:8000` resolves
  inside its own namespace.

![Two-node topology: trainer and Ray actors on node 1, rollout server on node 2](../../assets/diagrams/multi_node_separate_inference.png)

![Four node roles: a training node, two inference nodes and a GPU-less actor tier](../../assets/diagrams/multi_node_dedicated_rollout.png)

## Shipped recipes

The recipes live in `examples/grpo/environmental/<family>/<backend>/`. `gemma4`, `gptoss` and `qwen3_5` each have
`vllm/` and `sglang/` (`sglang/` has ep1 files only), and the rest are `inkling2/vllm/`, `qwen4_exp/vllm/`,
`qwen4/{vllm,sglang}/` and the dense `muse_glimmer/{vllm,sglang}/`. In a filename, `-lora-` or `-full-` names the
adapter and `-ep<N>` the expert distribution, where `-ep1` means none and any other N means an N-rank DeepEP group (2, 4
or 8). The dense Muse Glimmer recipes have no `-ep<N>` and the dense Qwen3.8-27B one has `-ep1`. Each recipe's header
has its launch line and server flags. There is one template at the root, `environmental-grpo-template.yaml`
(`react_math`). `code-contests-judge/` has the audit judge's `context_file`s, which the code-contests recipes share
([Reward](environments/tasks/code-contests/reward.md)).

Start from `gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml` for a tool-heavy graded environment, or
`qwen3_5/vllm/qwen3.6-35b-a3b-react-math-full-ep4.yaml` for a light two-tool one.

- Every family recipe runs `beta: 0`. The root template runs `0.01`.
- The code-contests recipes drive two servers with prefetch on, at `episode_timeout: 2700`. Launch them with
  `DIST_NCCL_TIMEOUT_MINUTES=60` ([timeout bounds](performance.md#sizing-a-run)). The Qwen3.6 curriculum stages and the
  notes recipes use `episode_timeout: 3600` (the Qwen3.8-27B one uses `5400`) and need `DIST_NCCL_TIMEOUT_MINUTES=120`.
  The Muse Glimmer recipes drive two servers with prefetch off. Every other recipe (exam-QA, react-math, the root
  template) runs one server with prefetch off.
