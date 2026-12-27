# Rollout Servers

A rollout server is a **separate inference container**, running vLLM 0.32.0 or SGLang 0.5.22, that generates the rollouts during RL. The trainer sends prompts over HTTP and pushes updated weights back over a per-server NCCL group through the clients in `halo/weight_sync/`. The trainer never imports either engine, because the stacks are ABI-incompatible. Inkling-2-Small and Inkling-2-Mini share a second vLLM tag, `halo:vllm-0.34.0rc1.dev1133`. Both load adapters by path and keep their launch weights ([Adapter sync](#adapter-sync)). [Online GRPO](../training-methods/grpo/online.md) is vLLM-only, and [Async GRPO with Environments](../training-methods/async-grpo/README.md) selects the engine with `rollout_backend`. Every other server knob is engine-neutral:

```yaml
rollout_backend: vllm            # default; or sglang
rollout_server_configs:          # one entry per server
- url: "http://localhost:8000"
  group_port: 51216              # optional; server N defaults to rollout_group_port + N (0: kernel-assigned)
- url: "http://localhost:8001"
  group_port: 51217
  group_host: "127.0.0.1"        # optional per-server override of VLLM_/SGLANG_GROUP_HOST
```

Every entry needs a `url`. The group ports are bound on the trainer host, and Halo enforces that they are
unique across servers. By default they are in the ephemeral port range of Linux, 32768 to 60999. Either
reserve them with `net.ipv4.ip_local_reserved_ports` or use ports that are outside of that range.

The config refuses any other key, a missing `url`, a `group_port` outside 0 to 65535, and a non-default
`rollout_server_url` combined with a non-empty list. The mechanics on the trainer side (prefetch and its
staleness, sync cadence, trajectory length) are covered in
[Async GRPO → Weight synchronization](../training-methods/async-grpo/setup.md#weight-synchronization).

| | vLLM 0.32.0 | SGLang 0.5.22 |
|---|---|---|
| Trainers | online GRPO, online SDPG, async GRPO | async GRPO |
| Sampled-token ids | `--return-tokens-as-token-ids` (server flag) | per-request `return_meta_info` |
| IS-reference logprobs (the sampling distribution's) | `--logprobs-mode processed_logprobs` (server flag; the default `raw_logprobs` is pre-temperature and refused at any `rollout_temperature` ≠ 1) | default (post-temperature, pre-nucleus; keep `SGLANG_RETURN_ORIGINAL_LOGPROB` unset) |
| [R3 routing replay](../training-methods/async-grpo/objective.md#routing-replay) | `--enable-return-routed-experts` + `--moe-backend triton` | `--enable-return-routed-experts` + `--moe-runner-backend triton` |
| Reasoning cap (`rollout_max_thinking_tokens`) | enforced engine-side by Model Runner V2 with a reasoning parser; refused for Mistral 4 ([Reasoning cap](../training-methods/async-grpo/reasoning.md#reasoning-cap)) | refused at config time |
| Expert layout on sync | the layout the family's `ExpertLayout` writes, per-expert or fused, under its hub keys | the same, read by 0.5.22's per-family loaders |
| Trainer expert distribution (EP/ETP) | supported | supported |

When a request leaves out a sampling field, vLLM and SGLang both fill it in from the model's
`generation_config.json` (vLLM runs with `--generation-config auto`, SGLang with
`--sampling-defaults model`). To keep a model default such as Qwen3.6's `top_k: 20` from ever
filtering the distribution that the trainer scores, every request sets `top_k`, `min_p` and
`repetition_penalty` explicitly.

Async GRPO and its evals send `rollout_top_k`, `rollout_min_p` and `rollout_repetition_penalty`,
while online GRPO sends TRL's own. SGLang refuses a `top_k` of `0`.

Use vLLM unless a run needs SGLang specifically.

## Weight sync

Both engines get the **full model** on every sync, including a merged LoRA, unless you serve the adapter of a
LoRA run separately ([Adapter sync](#adapter-sync)). There is no delta path, so each bf16 sync of gpt-oss-20b
moves 41.8 GB. The sharded weights are reassembled in a collective that every rank joins.

One rank, called the **forwarding rank**, owns the clients and is the one that sends. It is global main, or TP
rank 0 under TP. If something goes wrong there, the failure is recorded, but the rank keeps participating in
every remaining collective. The whole world then raises together at the end of the sync, with the failing rank
and its cause named. The failures that are recorded this way are an engine 500, a tensor that is refused, a
host OOM when taking the snapshot, and a failed receive when the rank still holds earlier experts, in which
case it drops them.

If the rank does not have anything to drop, it holds no more than the other ranks do, so a failed receive
raises on that rank right away, and the other ranks wait for the NCCL watchdog, as they would if a rank never
entered a collective.

The gather **first reshards the FSDP2 modules**, because a forward leaves transient unsharded parameters
registered while the optimizer steps the shards. If the gather read those, it would send a policy that is
one step behind. In a LoRA run, each adapter is folded into its base weight out of place as that weight is
sent, one tensor's temporaries at a time
([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)).

### Group rendezvous

Each client hosts its group's rendezvous on the trainer. The rendezvous is a TCP store on `group_port`, and
the engine's workers dial it at the advertised group address to fetch the NCCL bootstrap. The store accepts
connections without authentication until the client closes its communicator. A host that can reach the port
while a group forms can run code in the server, because vLLM's workers unpickle what they read from the store.
SGLang's c10d reads raw bytes, but it makes the same trust assumption. **The group port must be reachable only
by trusted hosts.**

The store listens on the advertised address alone. That is `group_host` / `VLLM_GROUP_HOST` /
`SGLANG_GROUP_HOST` if you set one. If you do not, it is loopback when this host binds the server's address
itself, and otherwise this host's address on the route to the server, the interface the kernel would send
from. A server that no route reaches is refused.

Names are resolved once, to IPv4, and the engine is sent the resulting address. Some addresses raise before
the engine is asked to join: one that this host cannot bind (such as a NAT or port-mapped address), `0.0.0.0`,
a name that resolves to loopback for a remote server, and a name with no IPv4 address, as IPv6 is unsupported.

Before it sends the join request, the client binds the listener on `group_port` and passes it to torch's
`TCPStore` as `master_listen_fd`. At `0`, the kernel picks the port and the engine is sent that one. You get
`Could not bind the weight-transfer group port` if another socket already holds the port. The client fails at
that point, and no server is left waiting on a group that cannot form.

For a trainer that the server reaches through NAT or a port mapping, set `HALO_WEIGHT_SYNC_BIND_ALL=1`. The
store then listens on every interface and advertises the configured address without resolving it. The mapping
has to keep the port, and the trainer has to be able to reach its own advertised address, because the store's
own client connects to it.

### Streaming and quiesce

The push is **streamed**. An update is a series of declared chunks, wrapped in one quiesce.

On vLLM that is `/start_weight_update`, N calls to `/update_weights` and `/finish_weight_update`, which
closes the layerwise-reload phase. On SGLang it is N calls to `/update_weights_from_distributed`, inside a
`/begin_weight_update` … `/end_weight_update` session, which itself is wrapped in `/pause_generation` and
`/continue_generation`.

The forwarding rank stages one chunk at a time on its sync GPU. It never stages the whole model, which at
400B would be about 800 GB. It keeps packed, double-buffered buffers on vLLM and typed chunks on SGLang,
each the size of its chunk. A chunk is cut before `HALO_WEIGHT_SYNC_CHUNK_MB` (1 GiB) is exceeded, and a
tensor larger than that gets its own chunk.

Staging a chunk in pinned host memory instead would cause it to cross PCIe twice before it can reach the
NIC. That gave 19–24 GB/s, compared to 53–80 GB/s when staged on the device. Both numbers are from 8× B300
nodes over EFA. The vLLM one was measured on vLLM 0.26.0 and the SGLang one was measured on SGLang 0.5.17.

The sync's expert gather hands each layer over the EP group's ring to the forwarding rank alone. It is a
SUM-reduce over byte windows (`gather_cat_to_rank`), so the result is bit exact, and every rank other than the
forwarding one holds one window instead of an assembled layer.

Compared to an all-gather, the ring reduce moves about the same number of bytes over each link, but it saves
the assembly on the peers and the repeat in the other EP groups. It also overlaps with the send.

Under deferred DP, the EP groups that do not hold the forwarding rank join no expert collective. In the group
that does hold it, expert-TP shards still gather across their own group.

The gather for layer k+1 is issued on a side stream before layer k is forwarded.
`HALO_WEIGHT_SYNC_GATHER_AHEAD` controls how many layers ahead to gather, 1 by default and 0 for strictly in
turn. Each layer ahead keeps one more assembled layer on the forwarding GPU. All ranks issue the gathers in
the same collective order.

Gathered checkpoint saves still use the all-rank gather.

During a sync, the forwarding rank holds the assembled EP layer being sent, the snapshot of the chunk being
sent and the engine path's staged copy of that chunk, and its peak is the sum of these. The assembled layer is
about 13 GB for one 397B layer, plus the same again for the layer issued ahead. The snapshot and the staged
copy are each the size of the chunk. The staged copy is SGLang's arena, which has grown to the largest chunk,
or vLLM's packed buffers. So at 397B with the default one layer ahead, the peak is 12.9 + 12.9 + 8.6 + 8.6 GB,
calculated from the fused bank's 8.6 GB, and `HALO_WEIGHT_SYNC_GATHER_AHEAD=0` makes it 12.9 GB less.

vLLM stages a whole chunk before broadcasting it, which means that a single server also holds one chunk's
packed copy. Lower `HALO_WEIGHT_SYNC_CHUNK_MB` to bound it. The number of servers does not change the figure,
because each chunk is staged once and every server's client broadcasts from that one read-only buffer, in both
`per_server` and `single_group` (`halo/weight_sync/staging.py`). For a family whose hub split is a reverse
converter (Step-3.7), the split copies are held beside the layer too.

When you have several servers (`rollout_server_configs`), they share one snapshot per parameter, and it is
released once every server has it. Under `per_server`, the servers are sent each chunk on concurrent threads,
each over a group of its own. Since the threads share the forwarding rank's GPU, NICs and process, the fan-out
takes the sum of the per-server times, and two servers each push at half of one server's rate. With
`rollout_sync_topology: single_group`, each chunk is sent once ([below](#one-group-over-every-server)). `auto`
picks this for a homogeneous fleet.

A server stops serving for as long as the gather runs, which is minutes at 397B, because the quiesce spans the
streaming from the first full chunk until the last one lands. All servers are paused together on every push
([single vs multi-server](../training-methods/async-grpo/setup.md#multiple-servers-and-prefetch)).

- **vLLM** is paused with `/pause?mode=keep`. In-flight generations (the prefetched rounds) freeze and
  then resume under the new weights, and the sampling-logprob IS ratio corrects for that staleness. The
  pause's default `clear_cache=True` preempts the running requests, so when they resume, they recompute
  their KV under the new weights. vLLM's default `abort` mode would return every in-flight request as a
  fragment with an ordinary stop reason.
- **SGLang** is paused with `{"mode": "retract"}`. In-flight requests return to its queue with the
  tokens they hold, and they are resumed with their KV rebuilt under the new weights. The post-update
  cache flush skips the queue while it is paused. The `abort` mode would drop the requests, and
  re-issuing them from scratch favors short turns, as those are the ones that finished before the push.
  On Qwen3-0.6B with one push per round, that left the mean completion 5% shorter. A turn that the
  engine aborts for any other reason is re-issued
  ([Engine aborts](../training-methods/async-grpo/episodes.md#engine-aborts)).

Pausing the servers does not cost the episode or the request any of its time. Every rank credits the push to
the `episode_timeout` of its in-flight episodes and, through the Ray actors' clock, to the `request_timeout`
of their requests. You can see how many requests timed out despite this in `async/requests_expired_in_sync`.

A chunk cannot be replayed. When a server fails before any chunk lands, as when its engine was restarted
between syncs, it is recovered by reconnecting and re-flushing. When it fails after a chunk lands, it is left
with neither the old policy nor the new one. On SGLang, a `partially updated` reply means that the loader
wrote part of the chunk (the first one included). On vLLM, the layerwise reload materializes any layer that
straddles the boundary from uninitialized storage. If it was closing the update that failed, every chunk is
loaded but none is finished.

The abort therefore leaves that engine **paused** and refuses every later sync on that client. The raise names
the server's reply and says `left PAUSED`. You then have to restart the container.

A vLLM server is left the same way if the first chunk sent to it fails, without a reconnect. Opening the
session unloaded the model, and the failed chunk ended the session, so the close that would restore the model
is refused, and the raise says that the server holds `no model`. When a resume fails after a good push, it is
retried three times. After that it raises and names the server, because otherwise every rollout would queue
until its request timeout.

The formation of one group, which is the engine's join and the trainer's rendezvous, is bounded by
`HALO_WEIGHT_SYNC_FORMATION_TIMEOUT_SECONDS` (120 s). This bound does not reach the SGLang process group,
where the watchdog uses the chunk deadline. Each chunk has one deadline on both engines, 600 s
(`HALO_NCCL_SYNC_TIMEOUT_SECONDS`), for the update request that declares it and the drain of its sends
together. If a chunk fails, the stream is drained under a deadline of 30 s. If that expires, the group is
aborted, so the trainer is not parked.

Sending happens on its own thread and the trainer waits for it (along with the declare), because NCCL has no
deadline of its own and can hold the send in the host. For an SGLang group, the communicator is created inside
the first broadcast, which waits there for the engine's half.

If the engine refuses a chunk, the trainer still reads the reply. But if the send is still running 5 s after
the engine refused the chunk or its call failed (or after the deadline), the trainer aborts the send together
with its own half of the group. The exception it raises then says that the broadcast `was still running`, in
addition to the reply from the engine or the error from the call.

If the engine does not respond, the exception lists the causes ([NCCL transport](#nccl-transport-sglang)) and
says to restart a server that stays paused, because an engine stuck in the same NCCL call does not accept a
resume either.

Until rank 0 reaches the push's verdict, the other ranks are blocked in their next collective.

With the default configuration, if the engine never answers a first chunk, the other ranks are blocked for up to about 23 minutes on SGLang (the chunk deadline, then the abort and drain, then the reconnect's bounded close and layout read), and up to about 21 minutes on vLLM (the deadline and the close, after which it is not reconnected).

If an SGLang engine does answer the reconnect, but the replay waits out a second chunk deadline, the other ranks are blocked for up to about 27 minutes.

All of these are less than `DIST_NCCL_TIMEOUT_MINUTES`, which is 30 minutes. If you raise `HALO_NCCL_SYNC_TIMEOUT_SECONDS`, keep the watchdog above them.

The close of an SGLang group is bounded the same way. If a server does not answer `/health`, it is aborted
outright. A destroy that is still blocked after 30 s, as under a wedged engine that never enters its half, is
aborted too, so that the failure that led to the close is raised.

Because an abort runs on its own thread, the close returns after 30 s even if torch's abort does not. Torch's
abort waits on a communicator that another thread may be destroying. The group is not released if it is left
that way.

SGLang's `/health` generates through the scheduler, so the client calls it before the destroy can hold the
scheduler for longer than the 20 s the server allows a step.

To wait for a server, the client first uses `/v1/models`, which is not blocked by a pause and answers before
the warm-up generate. After that it waits through the 503s of `/health` until the warm-up generate completes,
since the first forward of that generate can exceed the 60 s generation probe on a cold kernel cache.

An SGLang join first destroys the group and closes the update session, in case a dead trainer left them
behind. A server that holds neither answers both calls with a `400`
(`The group to be destroyed does not exist.`, `no weight-update session is open`), and the client logs that as
nothing to clear. Any other answer stops the join with the server's reply, because the server would refuse the
join under that name or the next update's `/begin_weight_update`. You need to restart that server.

A teardown that the server refuses (SGLang's group destroy, vLLM's `/shutdown_weight_transfer_engine`) is
logged with the server's reply and does not raise, since teardown happens on a path that is already failing or
ending.

SGLang drops the group's name before it runs the destroy, so the next join's clean-up reads that as nothing to
clear. If that join is then refused by the server, it fails with the server's reply.

When an update session opens, vLLM unloads the model. If a chunk fails, the session ends with the model still
unloaded. Before it opens a session, the client therefore reads `instance_id` from `/server_info`, and if it
finds that the server was restarted between two syncs, it reconnects and sends again instead of opening a
session on an engine that has no group.

If no close can end the session, the server is left paused and needs to be restarted.

Reconnecting does not result in stranded allocator pools, because both clients send from their own CUDA
streams but allocate their buffers on the caller's stream, which is recorded for the send stream.

If `HALO_WEIGHT_SYNC_MEM_LOG=1` is set, each rank logs a `[mem rankNN] weight-sync pre/post` line both before
and after each sync. If `reserved` is much higher than `peak_alloc` on the forwarding rank, allocator pools
are being stranded ([Debugging](../reference/debugging.md#3-gpu-memory-profiling)).

### One group over every server

With `rollout_sync_topology: single_group`, the trainer (rank 0) and the workers of every server are in the
same NCCL group, so each chunk is broadcast once. This field belongs to environmental GRPO, which drives
several servers. Online GRPO talks to one server and doesn't have this field.

No engine patch is involved, because both engines take the `rank_offset` and `world_size` of the join as
given. The rank of a worker is `rank_offset + tp_rank` on SGLang and
`rank_offset + dp_index * (TP * PP) + rank_in_dp` on vLLM. Each server takes the next block after the server
before it.

- **GPU visibility.** NCCL does peer-to-peer between the servers on a host, and it needs each server process
  to be able to see the GPU of every peer. So mount all the GPUs into each server, and then use
  `CUDA_VISIBLE_DEVICES` to select, like the compose files do. When each server can only see its own GPU, as
  with one GPU per container or pod, the first push fails with `invalid device ordinal`. Leave such servers on
  `per_server`.
- **Layout.** The `node` label of an entry (it defaults to the URL host) is used to order the servers. They
  are ordered by node, and servers on the same node are kept in the order they appear in the config. The
  servers on each node are then one contiguous block of ranks, so a ring over the group crosses each node's
  links once. Two labels that resolve to the same address raise, for example an IP and a DNS name for the same
  node, so use the same `node` for both of them. Neither engine reports its host, so the servers are placed
  based on the labels, and if a server's TP spans nodes, it cannot be placed.
- **`auto` resolves.** Under `rollout_sync_topology: auto`, two or more servers get `single_group` if their
  `/server_info` report one served model and one value of every flag `verify_group_servers` compares. A single
  server gets `per_server`. The same goes for every fleet that does not qualify, which means a mixed fleet, a
  server that does not answer, a pipeline-parallel server, local servers beside remote ones with no
  `group_host`, a node split across labels, a per-entry `group_port` or differing `group_host` values. The
  pool decides this when it forms the groups, from what it reads off the servers (`resolve_sync_topology`,
  `halo/weight_sync/group_eligibility.py`), and logs `Weight-sync topology <name>: <why>` once. It never
  overrides an explicitly set `single_group` or `per_server`. A `node` label is refused under `auto`, because
  it only orders one group. After a restart, the pool re-forms the topology it resolved and does not read it
  again.
- **Config.** One group means one rendezvous on `rollout_group_port` and one `group_host`. If an entry has its
  own `group_port`, if the `group_host` values differ or if there is a `node` label under `per_server`, the
  same validator (`validate_sync_topology`) raises at config build and again at pool build. A mix of servers
  on this host and remote ones is a problem for the one advertised address. It is either loopback, which the
  remote ones cannot dial, or the external NIC, where firewalls drop the local ones' hairpin traffic, so
  formation refuses that mix unless `group_host` is set. In the startup preflight, `verify_group_servers`
  refuses servers that serve different models, that disagree on any launch flag `/server_info` reports (dtype,
  quantization, MoE backend, parsers, strict tool calling, routing capture, `torch.compile`), or that do not
  answer for them. When a server does not report a flag, that flag is not compared. Each server's image
  identity is checked when its engine world is read. SGLang with `--pp-size > 1` is refused at formation,
  because its stages would all rank `rank_offset + tp_rank`. `per_server` is not affected by this.
- **Formation.** The join RPCs of all the servers and the trainer's half start at the same time, because
  vLLM's join blocks until the whole group has joined, and SGLang's first collective needs all the ranks. If
  any one of them fails, the first failure destroys every engine's half and raises an error that names the
  server. The group name has a generation number (`weight_update_group_g{n}`). An SGLang join clears a dead
  trainer's group under the group name. It also does this under the per-server name when a client joins for
  the first time, and after that only if the client formed that name. If the `instance_id` of a vLLM server
  cannot be read, formation is refused, because a restart of that server could not be told from a live group.
- **A sync.** Each server is probed (for vLLM, its `instance_id`), and then they are all paused and their
  sessions are opened together. The log shows the pause for each server and how long the first chunk waited
  for the slowest. On SGLang, a membership probe follows, which is an empty declare that a server holding the
  group answers as a no-op. Each chunk is declared on all the servers and sent once. The slowest server sets
  the pace, and the new weights go live on each server at its own close.
- **A re-form.** If either check finds a server that restarted, Halo re-forms the group once, with all the
  servers paused, and replays the sync. If there is a second miss, Halo closes the sessions, resumes every
  server and raises. Only the servers that lost the group have their layout and launch read again, because a
  server that kept its group is still the engine it formed with, and the read would stall on a scheduler
  parked behind the lost member's destroy. Halo aborts the trainer's half before any server destroys its own,
  since a lost member never enters a graceful destroy. The wait is bounded and logs its expiry, but a survivor
  that stays parked is not freed by it. If the session close of an SGLang join gets no answer in 30 s, the
  join raises with the server's name. That server must be restarted.
- **Bounded waits.** A re-form or teardown has several bounded waits, for a layout read, a group destroy, an
  abort or a session close. Each of them logs its server, purpose and bound once when it starts, and once more
  when the bound expires, which means that its call is still running after the join or ended in a request
  timeout. A re-form waits out the destroy of a survivor to its bound, because SGLang has no route to abort a
  server's half. The survivor's scheduler runs `destroy_process_group` on the old group inline. It serves no
  other request until that returns, about 60 s after a peer died. An SGLang re-form after a server restart
  therefore takes about 60 s. An SGLang release stops the rendezvous socket from listening, so a destroy or
  abort that is left parked does not hold the group port, though it keeps the store alive through its group.
- **A failure after the first declare is global.** If a server refuses its declare after the peers have
  accepted theirs, the peers are stuck in a receive that no trainer-side call can free. The group therefore
  aborts the trainer's half, marks every server unusable, leaves it paused and raises `RESTART the … servers:`
  with the failed one first. The pause stays until all servers are restarted, and chunk 0 is not replayed.
  Every server is also left paused if the close fails on one of them, because the group cannot sync that one
  alone. The raise then names its reply and every server to restart. A resume that fails after a good push is
  retried three times, per server.
- **Not covered.** On SGLang, `single_group` depends on the membership probe
  (`trainers/grpo/test_sglang_membership_probe.py`), because an engine-side bounded receive, a dedicated
  SGLang membership route and engines that report their host and NCCL environment would need changes to the
  image. No gain over `per_server` is measured. The tests cover 1, 2, 4 and 8 servers per engine, cross-node
  and in colocated containers, in the GPU rows of `test_single_group_sync.py` and
  `test_sync_topology_auto.py`. The `single_group` row sets its bound on the second push of a group, after
  process and communicator warm-up, and reports the first beside it. The transfer (the push less a one-tensor
  push's fixed cost) is bounded at 1.5× one server's, and the fixed cost at 20 ms per extra server.

### Adapter sync

If you set `rollout_adapter_sync: true`, the policy is served as a LoRA adapter next to the frozen base
instead of being folded into the weights.

SGLang takes each version in the request body, or from `rollout_adapter_dir`. The latter is a directory that
the trainer and every server mount at the same path. vLLM requires `rollout_adapter_dir`, and it only serves
adapters for Inkling-2-Small and Inkling-2-Mini (`adapter_sync_backends` on the family spec).

- **First sync.** The base is synced as described above, with the adapters left out (`fold_adapters=False`),
  and then the adapter is loaded. If this is a restarted trainer, it first retires all the `halo-adapter-*`
  versions that its predecessor left on the engines. It deletes all the `halo-adapter-*` directories under
  `rollout_adapter_dir`, including ones from versions that no engine lists anymore (because of a server
  restart since, or an eviction), and the `.halo-adapter-*` directory staged for a write that a killed trainer
  did not finish. For that reason, a given set of servers and directory belongs to only one run at a time. If
  a second live run is sharing the servers, its versions are unloaded. If it is sharing the directory, its
  version directories are deleted, including a version that it is in the middle of writing. Adapters and
  directories with any other name belong to someone else and are left alone. That includes `halo-adapters-*`,
  because the dash is part of the prefix.
- **Each later sync.** The adapter is gathered whole on the forwarding rank. There, B is multiplied by
  `lora_alpha / r` (or `/ sqrt(r)` under rsLoRA) in fp32 and rounded to bf16, once. The adapter is then loaded
  on the engines under a new name with `lora_alpha = r`, so that the engine's own scaling is exactly 1. Since
  the sync doesn't open a pause or a session, the rounds that are in flight keep running.
- **Transport.** SGLang gets the adapter through `/load_lora_adapter_from_tensors` with a plain pickle inside
  the JSON body, one copy per tensor parallel rank. The route's own `ForkingPickler` form passes CPU tensors
  by file descriptor and CUDA tensors by IPC handle, so it can only work on a single host. A per-version
  directory needs the same directory to be mounted in the trainer and in all the engines, so it cannot be used
  where the containers cannot be given bind mounts. A path load of a 7 to 27 MB adapter took 0.03 to 0.04 s on
  Qwen3.5-35B-A3B. With `rollout_adapter_dir` set, rank 0 writes each version to that directory as a PEFT
  directory, readable by all users (staged beside the final directory as `.<version>.<random>` and then
  renamed), and the servers load it by path: `/load_lora_adapter` on SGLang and `/v1/load_lora_adapter` on
  vLLM. The vLLM route needs `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, so the preflight refuses a vLLM server
  that reports the variable off, because its load route would answer 404. A version's directory is removed
  when the version leaves the servers, which happens when the version is retired, when a load fails on any
  server, and at the first sync of a `train()` (**First sync**). When a server refuses a load, the error
  message names `rollout_adapter_dir` and the mount next to the answer from the engine.
- **Selection.** Each episode leases the newest version, and that version is used for the entire episode. Its requests include the version, as `model: <model_name>:<version>` on SGLang and `model: <version>` on vLLM, so a multi-turn episode and a prefetched round keep the version they started with. When no version is published, the request raises an error, because otherwise the engine would serve the base. The `isr_engine_reference` re-score also uses the newest version, named the same way.
- **Base no push carries.** Families with `weight_sync_refusal` set are never pushed, and can only run on backends listed in their spec's `adapter_sync_backends`. On vLLM, Small supports attention LoRA, with or without expert LoRA, over its frozen NVFP4/MXFP8 experts, and Mini supports attention LoRA only. The trainer does not form a weight-sync group, and the preflight skips its quantization and MoE-runner checks. All servers must serve the trainer's launch base from the start, by the match under **Restart**, and a server with a different base fails the sync.
- **Retirement.** After each load, the ranks combine the versions their episodes still hold, and rank 0
  unloads the rest. An episode that is canceled at its deadline can outlive its lease, and SGLang's unload
  then waits for its request. On SGLang, unloading frees the adapter's slot and its host copy. GPU memory does
  not change, because the adapter pool is allocated at launch (86,103 MiB measured through ten load and unload
  cycles of Qwen3-0.6B on SGLang 0.5.22). vLLM's `/v1/unload_lora_adapter` only removes the name from the API
  server, and the workers keep the adapter until it is evicted by `--max-cpu-loras`. If a request names an
  adapter that is not registered, SGLang loads it back from its recorded path, which is how an adapter that
  was evicted past `--max-loaded-loras` comes back. Upstream SGLang 0.5.22 also does this for an adapter that
  was explicitly unloaded, and serves it again. Halo's SGLang image forgets the name when an adapter is
  explicitly unloaded (`lora_unload_forgets_name` on `/server_info`), so a request for that adapter gets a 400
  "never been loaded". On either image, a retired version has no directory to load from, and a version sent
  through the tensors route has no path.
- **Restart.** Each server's `/v1/models` is probed on every step that is not a sync. A refused connection is
  retried for about a second, and there is one log line per outage. If a server does not have the newest
  version, it has restarted. An episode only goes to servers that hold the version it leased. A server that
  lacks it is skipped, and one that answers "not loaded" is excluded for that version while the episode is
  replayed on another. When a restarted server was launched with the trainer's base, it loads the newest
  version at once, and no base push is needed. It counts as a match when all of these hold: its served model
  name equals the `model_name` its requests name; its model path names the same hub-cache snapshot (repo and
  commit) that the trainer's hub id resolves to through its cache at the commit the trainer loaded, or the
  same real path; a reported `revision` equals that commit; and the run did not grow the vocabulary. The name
  and path come from `served_model_name` and `model_path` on `/server_info` for SGLang. For vLLM, the name
  comes from `/v1/models` and the path from `model_config.model` on `/server_info`. If you serve a hub model,
  launch the engine with `--revision <commit>`, or it will not match and takes the full push. Any other
  restarted server stays out of routing until the next sync pushes the base and the adapter again. Its
  weight-sync client reconnects before that, because the old communicator has no peer and a push into it would
  wait out the broadcast deadline. The old client is dropped, with no destroy, probe or request sent to the
  vanished peer. Like the first sync, the base push retires the versions and directories of a predecessor, but
  it spares this run's. If a server kept its adapters, it keeps each version that an episode still leases
  until the first sync after the episode ends. The group re-forms itself under `single_group`. If a server is
  down at a sync, the sync fails and names the server.
- **Launch flags.** Setting `SGLANG_LORA_MAX_RANK` enables the compose flags ([variables](#sglang)). For vLLM, the server needs `--enable-lora`, `--max-lora-rank` of at least `lora_r`, `--max-loras` of at least 2, `--max-cpu-loras` of at least `prefetch_depth` + 2 and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` (set in the Inkling 2 image). The startup preflight refuses a server whose rank, module list or loaded-adapter limit is too small for the run (`prefetch_depth` + 2 versions of the adapter are live at the same time). It also refuses an SGLang server with a quantized base, data-parallel replicas or speculative decoding. A vLLM server may have all three, and its base is the quantized release of Inkling 2. With replicas, pass `--api-server-count 1` to vLLM: one API server loads an adapter on every replica, and vLLM's default of one API server per replica refuses to start together with runtime adapter loading. With speculative decoding, the draft model does not use the adapter, but under vLLM's default `rejection_sample_method` the target model checks each drafted token, so the rollouts are still correct. Only the speedup depends on how far the adapter has moved the model. The module list check is only for SGLang, since its engine silently drops a module that is not in `--lora-target-modules`. SGLang answers a load past `--max-loaded-loras` with success and unloads its least recently used adapter, and an adapter that was loaded by tensors cannot come back after that. Its requests answer 400 "Failed to implicitly load", which no route reads as a missing adapter, so the preflight also counts every adapter that an SGLang server lists under a name outside `halo-adapter-*` against the limit. An adapter that is loaded after the preflight is not counted. vLLM lists every adapter that is registered, but `--max-cpu-loras` sizes a cache that is refilled from an adapter's directory, so adapters that are registered on vLLM are not counted.
- **Repeat scores.** On one B200, vLLM scored the same 20 completion tokens 16 times with the same rank-16
  Inkling-2-Mini adapter. The largest mean absolute gap between two repeats was 0.0395 nats per token with the
  default LoRA shrink kernel and zero with `split_k=1`. The default splits K 64 ways below 128 tokens and 8 ways
  at 128 tokens and above.

  To use the rank-16 table from that replay, first export `HALO_SCRATCH` as the absolute path to a large writable
  volume on the server host. Run this block and then `make up-vllm-inkling2-mini` in the same shell. Compose passes
  `VLLM_TUNED_CONFIG_FOLDER` through and mounts `HALO_SCRATCH` at the same path.

  The block writes one file per GPU model. vLLM replaces spaces and hyphens in the GPU name with underscores,
  so `NVIDIA B300 SXM6 AC` needs `NVIDIA_B300_SXM6_AC_SHRINK.json`. Check the server log for
  `Using tuned LoRA kernel configs from` followed by the path to the `_SHRINK.json` file. A missing shrink file
  leaves the default split in effect. vLLM can warn about a missing expand table even when the shrink table loaded.

  vLLM looks up `max_loras`, `num_slices`, `m`, `k` and `n` in that order. It needs an exact key for each
  slice count (1, 4 and 6 for Inkling 2 attention) and takes the nearest key at the other levels.

  ```bash
  export VLLM_TUNED_CONFIG_FOLDER="${HALO_SCRATCH:?}/mini-lora-kernels"
  python3 - <<'PY'
  import json
  import os
  import subprocess
  from pathlib import Path

  folder = Path(os.environ["VLLM_TUNED_CONFIG_FOLDER"])
  folder.mkdir(parents=True, exist_ok=True)
  sizes = {}
  for m, block_k in [(127, 256), (128, 32)]:
      kernel = dict(block_m=32, block_n=16, block_k=block_k, split_k=1, num_warps=4,
                    num_ctas=1, group_size_m=8, num_stages=2, max_nreg=None)
      sizes[m] = {2304: {16: kernel}}
  table = {2: {slices: sizes for slices in (1, 4, 6)}}
  names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
  for name in set(names.splitlines()):
      gpu = name.replace(" ", "_").replace("-", "_")
      (folder / f"{gpu}_SHRINK.json").write_text(json.dumps(table))
  PY
  ```

- **Cost.** On SGLang 0.5.22, Qwen3.5-35B-A3B with `--enable-lora` and no adapter decoded 2.6% slower than a
  warm base, and 3.0% to 4.6% slower when an adapter was selected. vLLM did not meet the 5% bar, so Halo only
  serves an adapter on it where no merged push exists (Inkling-2-Small and Inkling-2-Mini).

These are refused at construction, with the reason in the message:

- vLLM for any family but Inkling-2-Small and Inkling-2-Mini, vLLM without `rollout_adapter_dir`, and a
  `weight_sync_refusal` family on a backend outside its `adapter_sync_backends`
- `routing_replay: rollout`, a `model_name` that is unset or holds a colon, QLoRA, TP, PP and CP
- native expert LoRA unless `halo:vllm-0.34.0rc1.dev1133` serves it on [Inkling-2-Small](../models/inkling2.md#rollouts)
  at the attention adapters' rank and scaling
- Mini's expert and loop message-gate adapters ([Mini](../models/inkling2.md#inkling-2-mini))
- a LoRA variant (DoRA and every other `LoraConfig` field PEFT tags as one), `lora_bias`, `modules_to_save`,
  `rank_pattern` and `alpha_pattern`
- a grown vocabulary, any trainable parameter that is not an adapter, and adapters not in bf16
- an adapted module other than the attention and dense-MLP linears (`ADAPTER_SERVABLE_MODULES`), and one whose hub
  name a converter fuses or splits

Every weight sync refuses router bias-update balancing.

The SGLang path is tested by `tests/gpu/trainers/grpo/test_adapter_sync_e2e.py`, on the pinned 0.5.22 with
Qwen3-0.6B. The server in that test already holds someone else's adapter and a version from a dead trainer.
Over four runs, the mean log-probs of the served adapter were 0.0001 to 0.0007 nats from the trainer's, while
the served base was 0.03 from the trainer's base, and a merged push was 0.0004 to 0.04 from the served
adapter.

You can export a saved adapter offline in the same form with `export_engine_adapter.py`. The script writes the
version directory that a sync would publish for that adapter and refuses what the engine cannot serve
([Scripts](../reference/scripts-reference.md#post-training-scripts)).

### Served weights stay in checkpoint layout

The sync writes bf16 checkpoint-layout tensors into the server's parameter storage in place, so any load-time transformation of that storage silently corrupts every later update.

On vLLM, the MoE backends auto-selected on Blackwell (`FLASHINFER_TRTLLM` / `CUTLASS`) repack the expert weights, so `--moe-backend triton` is **required** for MoE RL. The `triton` runner in SGLang loads bf16 unpacked, but the `flashinfer_trtllm*`, aiter and quantized runners repack after the load, and updating them is not validated.

This is also why you cannot use quantized serving, unless the run declares `rollout_weight_precision: fp8_block` ([FP8 rollouts](#fp8-rollouts)). The [startup preflight](#startup-preflight) refuses a quantized server under a bf16 run.

For gpt-oss, use the **BF16** checkpoint, not the stock MXFP4 `openai/gpt-oss-20b`. The stock checkpoint's expert loader silently drops every synced bf16 expert weight, while the biases load. The only symptom is a slow drift in the log-ratio. [Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang) describes the checkpoint layout and expert un-fusing.

### FP8 rollouts

`rollout_weight_precision: fp8_block` (online GRPO on vLLM, environmental GRPO on either engine) pushes the
text decoder's attention and MLP projections, including the shared and routed experts, as DeepSeek-style block
FP8. Each 128x128 block is stored as float8_e4m3fn values with one fp32 power-of-two `weight_scale_inv`, with
zero padding at an edge. The trainer stays bf16.

The quantizer (`halo/kernels/lowp/block_fp8.py`) runs on the sync GPU after the PEFT fold and the expert
gather. A fused expert bank is split per expert on the way out, because that is the layout vLLM's FP8 expert
loader reads. Routers and gates, linear-attention (GDN, Mamba) blocks, embeddings, the head, norms, vision
towers and MTP heads all stay bf16.

The only family that has been validated, by a GPU row, is Qwen3.5 MoE, and Qwen3.6 ships under its types. Halo
only takes the model types that a spec names (`MoEFamilySpec.fp8_rollout_refusal`), so a composite that wraps
its text tower in other towers is also refused. All other families, including dense ones, are refused at
startup with their reason, as are adapter sync and QLoRA.

Serve a checkpoint written by the same plan:

```bash
python scripts/before_training/export_block_fp8.py --input_dir <bf16 checkpoint> --output_dir <fp8 checkpoint>
```

The checkpoint holds the same tensors as the push, with the same names, dtypes, shapes and bytes, plus a
`quantization_config`. That config says `fp8`, `dynamic` activations and block `[128, 128]`. The config also
lists every bf16 linear in `modules_to_not_convert` by exact module path, because that is how vLLM matches the
list.

When you launch the server from this checkpoint, also pass `--moe-backend triton`, so that it keeps the TRITON
FP8 MoE backend and the checkpoint layout, with no repack.

In a push, a weight and its scale are sent in the same chunk. They are put in a co-load group keyed on the fp8
dtype, because vLLM's layerwise reload waits until both have landed before it re-derives the kernel tensors
for a layer.

The [startup preflight](#startup-preflight) checks that the server's weight format matches the run's
precision. It only reads the quantization method (`fp8`), and not the block size or activation scheme, which
come from the served checkpoint's `config.json` and are not verified by the trainer.

A pushed policy served from a bf16 checkpoint that was booted with online `--quantization fp8` also reports
`fp8`, so you should serve the exported checkpoint.

vLLM reports the format it resolved from the checkpoint. SGLang reports its `--quantization` argument on
`/server_info`. For a few architectures only, that argument is filled from the checkpoint's own
`quantization_config`. If it is not set, the client reads the config itself from the checkpoint at the
server's `model_path`. It reads either from that directory or from the same hub snapshot in the trainer's own
cache, as allowed by the compose file's same-path mounts. If the trainer is unable to read it, a bf16 run
passes unchecked, but an `fp8_block` run is refused until the server is launched with `--quantization fp8`
(`SGLANG_EXTRA_ARGS`), which keeps the checkpoint's block layout.

On Qwen3.5-35B-A3B (vLLM 0.32.0, triton MoE), pushing the quantized weights in place is bit-exact against a
fresh boot of the same checkpoint.

Against the trainer's bf16 log-probs, the mean per-position gap in the same setup grows from 0.042 to 0.064
nats on prompts (p99 0.38 to 0.56). The first-push parity probe therefore uses a bound of 1.5 nats for
`fp8_block`, as opposed to 1 ([First-push parity probe](#first-push-parity-probe)). The larger
trainer-versus-engine gap is absorbed by the importance-sampling correction or score centering
([Trainer and engine noise](../training-methods/async-grpo/objective.md#trainer-and-engine-noise)).

The fp8 push is slower than the bf16 one on every topology measured, because the experts are sent per expert
(about 62,500 weights and scales for Qwen3.5-35B-A3B, as opposed to 1,026 tensors, 80 of which are fused
expert banks) and the engine's loader runs once per tensor.

With one vLLM server (ep2 trainer), the push takes 4.3 s, compared with 1.4 s for bf16. In the timed push,
which takes 5.9 s against 1.7 s, the engine's loader takes 3.0 s against 0.9 s, about 33 microseconds more per
tensor over 62,546 tensors. The bank-level quantization takes another 0.4 s. It is a single batched call per
bank, split into a few slices for a very large bank, and the client gets the experts as views of its result.
The rest is the trainer's per-tensor staging and emit.

On an ep8 trainer with two TP1 servers on another node over EFA, the push takes 7.84 s against 2.24 s on
SGLang under `single_group`, and 5.64 s against 2.68 s on vLLM per server. At these rates, halving the bytes
on the wire does not make up for the per-tensor loading. The whole step gets longer, from 33.5 to 39.7 s on
SGLang (+19%) and from 33.5 to 35.9 s on vLLM (+7%). TRL's `step_time`
[does not include the push](../training-methods/async-grpo/monitoring.md#step-timings).

What `fp8_block` saves is engine memory, so you can fit a larger model on fewer engine GPUs. It also speeds up
memory-bound decode on SGLang.

The same push works on SGLang when the server runs with `SGLANG_ENABLE_JIT_DEEPGEMM=0` and, as always,
`--moe-runner-backend triton`. The SGLang compose file only passes the variable through when it is set, so
export it before `docker compose up`. With this setting, the pushed weights are bit for bit those of a fresh
boot of the exported checkpoint, and the gap to the bf16 trainer is the same as vLLM's (mean 0.063 nats, p99
0.57).

If you leave DeepGEMM enabled, SGLang requantizes the dense scales of a block-FP8 checkpoint to UE8M0 when it
boots. The first chunk that carries dense fp8 weights and scales then fails inside `load_weights`, with an
empty message, and the server says "partially updated" and stays paused. The preflight cannot read the
variable, because `/server_info` lists the resolved server arguments and the launch command, not the
environment. The client appends the remedy to a chunk failure that carries that answer
(`CHUNK_FAILURE_REMEDIES`), per server and under `single_group`.

On vLLM, decode speed is flat (-0.9% on a single server). With SGLang's triton runner, and with DeepGEMM
turned off, decode is 26% faster on a single B300 at 256 x 1,024, and rollouts on the two-server EFA run above
went from 8.26 s for bf16 to 7.34 s (-11%).

### vLLM server patches

The release image applies six runtime patches, through `sitecustomize` in the API server and in every
engine-core worker (`docker/vllm/patches/`). The build asserts every one of them.

The Inkling 2 tag uses five of these patches, all except the split top-p guard. The six patches are:

- **Layerwise reload** (`vllm_layerwise_reload_patch.py`). During a layerwise reload, vLLM moves each layer to
  the meta device and wraps its `weight_loader`s. This leaves model code that writes with a direct
  `param.copy_()` (gpt-oss experts and attention `sinks`) without any effect. The reload then re-registers the
  saved tensors. This causes every sync to revert those weights, even though `/update_weights` returns
  `200 OK`. The patch prevents this by excluding them from the reload (`SKIP_LAYER_NAMES`: `RoutedExperts` /
  `FusedMoE`, `OAIAttention` and `Gemma4Router`, since the partial load for that one would materialize an
  uninitialized buffer). The names are checked against the classes of the installed vLLM through the MRO.
  Without this patch, the server logs `RoutedExperts: Failed to load weights` once for each expert layer, for
  every sync, and `sampling/logratio_mean` drifts negative
  (`YaRNScalingRotaryEmbedding: Failed to load weights` is benign). Do not override `PYTHONPATH` at
  `docker run`, because that would drop `/opt/nccl_compat` and weight transfer initialization would fail
  (`No module named 'halo'`).
- **Weight-transfer re-init** (`vllm_weight_transfer_reinit_patch.py`). With it,
  `/init_weight_transfer_engine` destroys the previous NCCL communicator before creating a new one. In stock
  0.32.0 the previous communicator is dropped, not destroyed, so every trainer connection leaks a
  communicator, and that communicator holds device memory on each engine-core worker. Eventually
  `ncclCommInitRank` fails, but the server still answers `/health` with `200`. The trainer aborts its own side
  of the communicator on `close_communicator()`. On SGLang, the client clears a stale registration at every
  join, and it also asks the engine to destroy the group (`/destroy_weights_update_group`). Both backends are
  cycled in `tests/gpu/trainers/grpo/test_weight_transfer_reinit.py`.
- **Two thinking-budget patches** (`vllm_reasoning_forced_end_patch.py`,
  `vllm_thinking_budget_completion_patch.py`). They act when the analysis channel overruns its budget, and let
  the gpt-oss parser force its whole move into the final channel. The budget is the one on Model Runner V2
  ([GPT-OSS](../models/gpt-oss.md#serving-for-grpo-vllm)).
- **Split top-p guard** (`vllm_topp_split_guard_patch.py`). For the top-k-off rows of a batch of no more than
  64, vLLM uses a split top-p pipeline. The patch adds the no-mask check in logit space from the monolithic
  kernel to the split pipeline. Without the check, a budget cut (the forced token gets a logit of 1e9) at
  `rollout_top_p < 1` makes the mask cover the whole row. The engine then samples token 0 and reports a NaN
  log-prob. The Inkling 2 build keeps the forced token in this pipeline, which that tag's build asserts, so
  this patch ships on `halo:vllm-0.32.0` only.
- **Image identity** (`vllm_image_identity_patch.py`). The engine build, together with these patches, is
  reported on `/server_info` as `VLLM_HALO_PATCHES`, in the format `<vllm.__version__>|<patch>,<patch>,...`.
  The trainer refuses a server that does not report this or that reports a build other than the one that its
  family's tag pins ([Startup preflight](#startup-preflight)). The report is only emitted if `sitecustomize`
  runs, so if you override `PYTHONPATH`, you lose it along with the patches.

Python only imports the first `sitecustomize` it finds on the path, so Halo's runs the next one on `sys.path`
after installing its hook. Modal's runtime has its own `sitecustomize`, which it uses to put its dependencies
on the path. The build checks that the next one on the path runs.

**Build-time source edits** come from `docker/vllm/patches/patch_vllm_source.py`, run through
`docker/engine_source_patch.py`, the same patcher that the SGLang image uses. They turn off vLLM's harmony
pipeline for gpt-oss, point the server log at stderr and move FlashInfer CUTLASS to the end of the unquantized
MoE backends.

The `halo:vllm-0.32.0` build alone also runs `docker/vllm/patches/patch_vllm_qwen4.py`, which makes vLLM serve
the composite Qwen4 release.

The config parser reads a `qwen4_moe` `config.json` as the Qwen3.8-Flash-Next composite, whose classes Qwen4's
rename. The model types and architecture are Flash-Next's, and the registry takes
`Qwen4MoeForConditionalGeneration` on that model. Any choice in the engine that is keyed on either name is
then Flash-Next's. The patch fails the build once vLLM registers the released name itself.

The same build also runs `docker/vllm/patches/patch_vllm_qsa_order.py`, which sorts the key blocks that each
query selected in Flash-Next's sparse attention, the one that Qwen4 also runs.

The two top-k kernels both write their selections in arrival order, and the attention's online softmax sums
them in that order. Without the sort, identical requests differ once a query selects
([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)). The patch fails the build if there is a second
top-k launch in the family's CUDA path.

You can check the order on a GPU with
`docker run --gpus 1 --entrypoint python3 halo:vllm-0.32.0 /opt/halo/verify_qsa_selection_order.py`.

Each edit asserts its pre- and post-image. You can re-check a running container with
`python3 /opt/halo/patch_vllm_source.py --verify` (and `patch_vllm_qwen4.py --verify`,
`patch_vllm_qsa_order.py --verify`).

**Model Runner V2** is the only runner that the Inkling 2 build ships, and it is pinned on `halo:vllm-0.32.0`
(`VLLM_USE_V2_MODEL_RUNNER=1`). It enforces thinking budgets, and it is the only runner that R3 capture starts
on.

If you use speculative decoding, V2 computes prompt log-probs before the drafter. The drafter graph in V1
overwrites the target's hidden states, so its prompt log-probs are garbage
([vllm#53488](https://github.com/vllm-project/vllm/issues/53488)). The `isr_engine_reference` startup probe
refuses a server whose prompt log-probs do not follow from its tokens, for whatever reason
([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)).

**Build gates** (`docker/vllm/verify_image.py`, `docker/vllm/patches/verify_topp_split_guard.py` on
`halo:vllm-0.32.0` and `docker/vllm/verify_topp_budget_cut.py` on the Inkling 2 tag,
`docker/vllm/plugins/verify_gptoss_plugins.py`) assert:

- the engine build each tag pins (`vllm.__version__`);
- that Model Runner V2 is the runner the engine starts (the switch on `halo:vllm-0.32.0`; no V1 runner on the
  Inkling 2 tag);
- the patches, the transformers/tokenizers pins and the `ncclUniqueId` pickle shim;
- the weight-transfer wire (init and update request fields, the packed chunk boundary, the routes);
- that `/pause` accepts `mode=keep` and resets the prefix cache under it;
- that split top-p keeps a budget-cut row whole while masking an ordinary row as upstream does;
- that the gpt-oss parser plugins drive Model Runner V2's budget;
- that `EngineArgs` carries `weight_transfer_config` / `enable_return_routed_experts` and
  `KernelConfig.moe_backend`;
- the per-family [config-schema parity](#config-schema-parity).

The parity gate does not have a Qwen4 fixture, because it also runs on the Inkling 2 tag. On
`halo:vllm-0.32.0`, vLLM's own `ModelConfig` must parse a `qwen4_moe` composite `config.json` to Flash-Next's
config, a per-layer attention geometry and Flash-Next's model class. The registry serves that class under the
released name too. A green build proves that the server can be synced.

### Partly loaded layers

During a layerwise reload, vLLM counts every tensor a module holds, except for the tensors on its skip list
(`SKIP_LOAD_TENSORS`), and when it has seen that many, it processes the module.

If a module has only received some of its tensors, it is processed at `/finish_weight_update` instead. The
missing tensors are then materialized with `torch.empty_strided`, that storage is then copied over the live
parameter, and the update still returns `200 OK`. If a module has received no tensors at all, it keeps the
ones it has. A tensor that is on the skip list is not counted and is not moved to the meta device.

The trainer may hold a hub tensor as a buffer, and the engine may hold the same tensor as a parameter next to
the pushed ones. That tensor then also has to be pushed. An example is the router bias in Ling 2.0. In vLLM
this is called `GateLinear.expert_bias`, and the reload counts it, which is why the family spec declares it
(`engine_loaded_buffers`). The gather forwards it whenever `moe_router_enable_expert_bias` is set, the flag
that both engines use to create the tensor.

If you don't push it, the served router bias is whatever that storage is holding. The model still looks like
it works, but most of the prompt log-probs move. Weight-sync RL runs with `moe_balancing: none`, so the buffer
has the value of its checkpoint, and pushing it leaves it where the server loaded it.

The other router biases stay out of the push and stay exact:

| Family | Hub tensor | Why vLLM keeps it |
|---|---|---|
| GLM-4 MoE Lite | `gate.e_score_correction_bias` | the name is on the skip list (`docker/vllm/verify_image.py` asserts it) |
| LFM-2 MoE | `expert_bias`, mapped onto `gate.e_score_correction_bias` | the same |
| Step-3.7 | `moe.router_bias` | it sits alone on a module that receives nothing |
| Gemma 4 | `layer_scalar` (not a bias) | the same |

Laguna's bias and GPT-OSS's `router.bias` are pushed regardless, because these are trainer parameters. SGLang's loaders copy by name and count nothing, so any tensor that is left out keeps its value, for every family. Ling's bias lands on a parameter with the same name there.

`tests/cpu/grpo/test_weight_sync_engine_loaded_buffers.py` compares the push of every syncable family with its gathered checkpoint. `tests/gpu/trainers/grpo/test_weight_push_exact.py` uses a live server to prove, for each family and engine, that the served log-probs stay bit-identical after an unchanged push ([Coverage](#coverage)). The TP=2 rows stop there.

In all the other rows, the trainer takes one real optimizer step and pushes the result. The served log-probs must then be within twice the gap to the trainer that was measured before the step (at least 0.01 nats), since even with identical weights the two forwards disagree ([noise](../training-methods/async-grpo/objective.md#trainer-and-engine-noise)). On the fixed rows used in the test, that gap is 0.02 to 0.06 nats for Qwen3 MoE, Qwen3.5/3.6, GLM-4 MoE Lite and Ling 2.0, 0.16 for LFM-2, 0.31 to 0.47 for Gemma 4, 0.38 to 0.40 for GPT-OSS and 0.60 to 0.65 for Laguna.

At the top of this range, the bar is too loose to catch a small sync error, so the bit-identical rows, the CPU test and `--reach` are what check the sync there. `--reach` scales each forwarded name, one at a time, and requires the served log-probs to move, because an engine that drops a name still answers `200`.

### First-push parity probe

This probe catches a scrambled or mis-shaped load, in which the engine stacks or reshapes a tensor incorrectly
and serves a different model. It does not check that the engine has consumed every pushed name. An engine that
has no mapping for a tensor in its loader answers `200` and keeps the launch value.

After the first push from a trainer (online GRPO's, or the environmental trainer's forced start push), every
rank scores one fixed 1,100-token counting row with the trainer's own log-prob path
(`_get_per_token_logps_and_entropies`). Rank 0 also scores the same row with the client's
`score_completion_logprobs`. If the client is a pool, the row is scored on its first server. The row is cut to
the served window, and the trainer scores it at temperature 1.0, which matches the engine's prefill.

If the mean gap is above 1 nat per position (1.5 under `rollout_weight_precision: fp8_block`;
`PARITY_MAX_MEAN_GAP_NATS`), a warning is logged. That bound is above the 0.65 floor measured on Laguna. No
other family, QLoRA trainer or composite has been measured, so the default is to warn rather than stop a run
that may work. `HALO_WEIGHT_SYNC_PARITY_PROBE=raise` stops every rank on a gap, and `off` skips the probe. The
probe is also skipped under context parallelism, because the batches shard the row. Later pushes do not probe.

The probe only sees a dropped name on a resumed run or a server launched from a different revision. On a fresh
run, the trainer and the engine start with the same weights, so the name looks exact until training moves it.

`test_weight_push_exact.py --reach` checks the names one by one against a live server. The recorded loader
names ([GLM-5 Next](../models/glm5-next.md#rl-weight-sync)) pin the names for each engine on the CPU tier.

### Construction gates

If the selected engine cannot take a sync for a model, the online and async GRPO trainers refuse the model at
construction, on every rank alike (`reject_unsyncable_model`, `halo/trainers/grpo/rollout/weight_push.py`).
Their scripts also check the family earlier, against the checkpoint's config (`reject_unsyncable_config`),
before the datasets, the model load and the server preflights:

- **The family.** The reason is either a fact about the engine, which its client lists
  (`UNSERVABLE_MODEL_TYPES`, [below](#which-families-each-engine-serves)), or a `weight_sync_refusal` on the
  family spec. No engine run has validated the sync of Inkling, Inkling 2, Qwen3-Next, Nemotron-H and Cohere2
  MoE, so these have the second on both engines. On the backends that the spec lists in
  `adapter_sync_backends`, `rollout_adapter_sync` lifts it ([Adapter sync](#adapter-sync)).
- **A text tower the push does not reach.** With `text_only_model`, a composite is loaded as its text tower,
  and the push sends the tower's own names (`model.layers.*`). The composite that the server loads never maps
  those. This only passes where the engine serves the tower inside its composite alone
  (`COMPOSITE_SERVED_TOWERS` on the client: Qwen4's on both engines), and there the push spells each name as
  the composite does. For such a tower to be admitted, all of these must hold
  ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)): the trainer sets `VALIDATED_COMPOSITE_PUSH`
  (environment GRPO, and online GRPO and SDPG, which push to vLLM alone); `rollout_adapter_sync` is off; the
  policy is the tower alone, since a policy that holds the whole composite would also push its vision tower,
  and no engine run has taken that; and the run sets no environment GRPO field that the engine's client lists
  in `COMPOSITE_SERVED_UNVALIDATED_FIELDS` (SGLang's: `routing_replay` and `rollout_max_answer_tokens`). If no
  rank can read the `config.json` of a `text_only_model` run, that run is refused too.
- **A stock module tree no engine layout covers**. This happens in three cases:
  - A family that has an EP layer, but no live one. This happens with `use_grouped_gemm: false` at
    `ep_size: 1`. The experts are shipped in the layout that the EP layer's gather produces. The fused tensors
    of the stock module tree sit under module names, and the engine's loader silently drops them. Set
    `use_grouped_gemm: true` (the default for torchrun) to have the EP layers installed.
  - A dense checkpoint under a spelling that is claimed by a MoE family: `lfm2_vl` over `lfm2`, `mistral3`
    over `mistral` for Mistral Small 3.x, and `gemma4` with `enable_moe_block: false`.
    `reject_unsyncable_config` refuses it based on the config, before the load. No weight sync into its
    composite class has been validated and no `use_grouped_gemm` remedy applies, so train it offline. The
    exception is `mistral3` over `ministral3`. A full-weight sync takes it (`synced_dense_towers` on the
    family spec), but `rollout_adapter_sync` refuses it ([Dense mistral3 towers](#dense-mistral3-towers)).
  - Any MoE that has no family spec. Whether a model is a MoE is determined from the number of routed experts
    in the config. SGLang's loaders silently drop its fused experts, with a `200`. vLLM's loaders only take
    them if the checkpoint uses `gate_proj`/`up_proj` names, and they drop `w1`/`w3` names. No weight sync
    into this type of MoE has been run, so train it offline, or [add the family](../models/adding-a-model.md).
- **A bnb-quantized (QLoRA) base**, and PEFT LoRA on a weight that the dense push does not send. EP expert
  weights take native expert LoRA instead.
- **An adapter on one half of a tied embedding pair**, whether that is a LoRA or a `modules_to_save` copy,
  applied to either `embed_tokens` or `lm_head` of a model with `tie_word_embeddings: true`. During training,
  the model has different weights for each half. But when you launch a server from the checkpoint, the two
  halves are the same tensor. vLLM ties the head's parameter to the embedding's parameter, and SGLang shares
  the module ([PEFT → Tied embedding pairs](../optimization/peft.md#tied-embedding-pairs)).
- **GptOss without live sinks.** `reset_sinks: true` under `flash_attention_2` removes the sinks. But the sync
  only forwards `named_parameters()`, so the servers keep the pretrained sinks while the trainer has none. The
  run is then off-policy, and does not become on-policy again. On-policy GptOss needs `reset_sinks: false`
  with FA4 or eager attention, as in the shipped GRPO configs. `train_sinks: true` (SFT-only) is also refused.
- **Enabled bias-update balancing**, either adopted or transient, because the push does not carry a bias that
  changes between syncs. The shipped GRPO scripts downgrade `moe_balancing` to `none` themselves.
- **A declared buffer the EP layer no longer holds** ([Partly loaded layers](#partly-loaded-layers)). If this
  were not refused here, an upstream rename would raise mid-push, after the engine has taken a chunk.

Offline GRPO needs no server, so none of these gates apply.

### Startup preflight

Before the second model load, rank 0 waits for each server to come up and reads its `/server_info`. Anything
the server reports that is wrong is then refused on every rank (`verify_server_flags`,
`halo/trainers/grpo/rollout/engine_preflight.py`).

A field that is not in the reply is treated as unread, so a healthy server is not refused because of a renamed
field upstream.

This work only happens on rank 0. The other ranks wait for it to finish over the c10d store
(`DIST_STORE_TIMEOUT_HOURS`). The 30-minute NCCL watchdog does not cover that store, so a server that is slow
to load ends in a `ConnectionError` that names `rollout_connection_timeout`. Group formation works the same
way (`rollout/weight_sync_group`).

On rank 0, at most `HALO_PREFLIGHT_PARALLELISM` servers are probed at the same time. The results are read in
the order of the servers.

The launch-flags line for each server also shows the engine's own launch facts from `/server_info` (parallel
sizes, batch caps, attention backend, graph mode; `ServerFlags.extras`). A server that does not answer is
logged as unread.

| Refused | Because |
|---|---|
| A server off Halo's image (no `VLLM_HALO_PATCHES` in `vllm_env`, or one naming a build neither vLLM tag pins; no `halo_patches` on SGLang) | Upstream takes the same routes at the same version, but without the patches the experts revert behind a `200`. Each client also refuses it at group formation. You can still use it for serving only, without a sync |
| A vLLM server on the other tag: Inkling 2 Small or Mini on `halo:vllm-0.32.0`, any other family on `halo:vllm-0.34.0rc1.dev1133` (`FAMILY_IMAGES` on the client) | The release serves neither Inkling 2 Small nor Mini. No other family has run on the Inkling 2 build. The refusal names the tag and the `make` target that serve the family |
| A server whose image lacks a patch the served family needs (`REQUIRED_PATCHES` on the client against the `halo_patches` names; an image that reports only its identity has none) | A push is acknowledged while part of the model keeps serving the launch weights. For `mistral3` on SGLang, every push answers `500`, and Qwen4 on SGLang decodes its reasoning and tool markers away |
| A vLLM server launched without `--config-format mistral` and with a window past the trained tower's llama-4 scale start (`original_max_position_embeddings`: 16,384 on Ministral 3) | On a `config.json` vLLM applies no llama-4 query scale, and `/server_info` does not show which route `auto` took, so every token past the start may be scored off-policy ([Dense mistral3 towers](#dense-mistral3-towers)) |
| An SGLang server whose window reaches past a tower's scale start other than 16,384 (Devstral Small 2: 8,192) | SGLang 0.5.22 scales every `ministral3` tower from 16,384, so it diverges from the trainer past the earlier of the two starts ([Dense mistral3 towers](#dense-mistral3-towers)) |
| A MoE on a backend other than `triton` | The auto backends repack expert weights and a push corrupts them |
| A quantized server under a bf16 run, or a server not serving `fp8` under `rollout_weight_precision: fp8_block` (SGLang's format read as in [FP8 rollouts](#fp8-rollouts); an unreadable one passes a bf16 run and refuses an fp8 one) | A push lands in tensors of a different format, where it is transformed or dropped, behind a `200` |
| Servers of a `single_group` run that serve different models or launch flags | One broadcast reaches all of them, and each would load it differently |
| `VLLM_ENFORCE_STRICT_TOOL_CALLING` on, with a tool-bearing environment | A grammar the trainer's log-probs never see |
| No tool parser, with a tool-bearing environment (`/server_info` on SGLang, the `400` a tool-bearing request gets on vLLM) | Calls stay text, and every episode scores alike with no error |
| `routing_replay: rollout` with no `--enable-return-routed-experts`, or with `--enable-torch-compile` | No rows, or corrupt ones |
| `routing_replay: rollout` on an SGLang server under attention DP (`attn_dp_size` above 1) with a `--moe-a2a-backend` other than `none`, `deepep` or `deepep_v2`; a reply that names no backend passes | That backend routes each attention-DP rank's own tokens, captured from row 0, but 0.5.22 reads a rank's routes at its offset in the batch gathered across ranks. That gives every rank above 0 the routes of other tokens |
| A server on more than one rank (tensor, pipeline or data parallel), for a tower it serves only inside its composite | Every push spelled as the composite has gone to a server of one rank, so nothing shows the names reach each rank's slice or copy of the model |
| An SGLang server launched with `--max-queued-requests` or `--disaggregation-mode` | A push pauses by re-queuing every running request, which a full queue aborts with a `503`; a disaggregated prefill server keeps its chunked request through the pause, and the cache flush after the update fails |
| No reasoning parser, with `reasoning_price`, `reasoning_floor`, `carry_reasoning` or a vLLM reasoning cap | A cap makes every rollout return a `400`, the price charges nothing and the floor scores maximal under-use |
| `train_on_sampled_tokens` and a vLLM server whose logprobs carry no `token_id:` entries | Every turn trains on a re-tokenized render |
| `score_centering_top_k` and a server whose one-token probe does not return that many candidates, as a distribution holding the sampled token (an SGLang image without the flat arrays) | No candidates, or the wrong ones, reach the objective ([Candidate log-probs](#candidate-log-probs)) |
| A server that, timed on a 64-token completion (the better of two, one idle sequence), would need over twice `request_timeout` to decode a full `rollout_max_tokens` turn (`verify_turn_deadline`); over half of it only warns, since a loaded server decodes slower per sequence | A timed-out episode trains as a masked row, so the batch only contains the episodes that finished quickly ([Monitoring](../training-methods/async-grpo/monitoring.md#halts)) |
| A server whose prompt does not move with the reasoning level, where the trainer's does (`verify_server_chat_template`) | Its template ignores the level, and the reasoning terms charge for a contract the model never read ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)) |
| With `rollout_thinking: false`, a server whose generation prompt differs from the trainer's at any probed level, that does not answer the probe (a busy server timing it out), or whose reply to it carries no prompt ids (`verify_server_chat_template`) | Its template differs or goes unchecked, and one that ignores `enable_thinking` samples a reasoning block the trainer's render closes ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)) |

**Hub names.** The sync forwards every tensor under the key a gathered checkpoint would use. It applies the
family's `export_key_renames`, then the revert that transformers applies on save of what it converted on load
(`export_conversions` in `halo/checkpoint/hub_layout.py`, the list that the gathered save inverts). That is
how Step-3.7's per-layer `moe.*` stacks and a SigLIP tower's `vision_model` level reach the engine under their
hub names.

A one-to-one rename is streamed one tensor at a time. If a reverse converter claims a tensor, it is held until
its sources are complete, because the engine loads one tensor at a time. Examples include a fused
`gate_up_proj` that the hub stores split, and the fused q/k/v in a vision tower. The held dense tensors are
bounded by `HALO_WEIGHT_SYNC_CHUNK_MB`. Experts are not, because the gather keeps them alive until it flushes
the layer anyway.

### Candidate log-probs

With `score_centering_top_k: K`, the rollout engine returns the log-probs of the K most probable tokens at
every generated token, and the objective subtracts them as a tail mass.

You can only do this with `rollout_backend: sglang` and `train_on_sampled_tokens: true`. vLLM is refused,
because it returns one JSON object per candidate through a single-threaded API server. On Qwen3.5-35B-A3B (256
x 1,024 tokens, one B300), that cost 65% of rollout throughput at K=16 and 80% at K=32. Running two API
servers only gets you 1.72x back. SGLang returns flat arrays, and that costs nothing beyond run noise (about
4%) at either K. Online GRPO only rolls out through vLLM.

To get the candidates, the trainer sends its request to the chat route with `top_logprobs: K`, `return_meta_info` and `return_flat_raw_output_top_logprobs`. The reply then carries `meta_info.output_top_logprobs_{val,idx}_flat_b64` (`float32` and `int32`, respectively, with their `_dtype` fields), `output_top_logprobs_shape` and `output_top_logprobs_null_prefix`, the number of leading rows that are not filled in, which are treated as unused.

Each turn is converted to two arrays: `int32` ids, with `-1` for an unused slot, and `float32` log-probs, with `-inf` for one. These are carried to the batch as `[rows, completion_width, K]`, alongside the completions. SGLang's float32 minimum is treated as probability zero.

The candidates are the temperature-scaled softmax over the entire vocabulary, and the log-prob of the sampled token is exactly its candidate entry. This is only true for a plain sampler, i.e. `top_p` 1, `top_k` off, `min_p` 0 and no repetition penalty. For this reason, the run refuses any cut or penalty before it even preflights its servers.

Every request also states each filter explicitly, because otherwise the engine would fill in an omitted filter from the model's `generation_config.json` (Qwen3.5 has `top_k` 20 and `top_p` 0.95).

If `SGLANG_RETURN_ORIGINAL_LOGPROB` is set, the values are returned pre-temperature, which the sampler probe refuses at a temperature other than 1.

A one-token probe at startup refuses an image that does not return the arrays or whose candidates are not a distribution that contains the sampled token at its own log-prob.

A flat reply takes 0.17 MB per 1,000 tokens at K=16 and 0.33 MB at K=32, and decoding and parsing it takes
under 1 ms.

If a turn returns no candidates, or fewer rows than it sampled tokens, the batch fails on every rank. It also
fails if a row has been re-tokenized from the render.

### Which families each engine serves

Both engines read experts in the layout that the family's `ExpertLayout` writes. For Qwen3 MoE, Qwen3-Next,
GLM-4 MoE Lite, GLM-5 Next, Laguna, Bailing and LFM-2, that means per-expert tensors. Qwen3.5/3.6 and Gemma 4
use the fused pair, and GptOss uses the interleaved pair.

The two pinned releases can take an online update for different families. Each client lists the families it
cannot update, with the loader fact for each (`UNSERVABLE_MODEL_TYPES`), and the
[construction gate](#construction-gates) quotes that fact.

| Family (`model_type`) | vLLM 0.32.0 | SGLang 0.5.22 | Loader fact |
|---|:--:|:--:|---|
| Mistral4 (`mistral4`) | ✗ | ✗ | neither registers a class ([Mistral4](../models/mistral4.md#serving)) |
| Ling 3.0 (`bailing_hybrid`) | ✗ | ✗ | both register `BailingMoeV3ForCausalLM`; no online update into it is validated |
| Ring (`bailing_moe_linear`) | ✗ | ✗ | the checkpoints declare `BailingMoeLinearV2ForCausalLM`; both register `BailingMoeV2_5ForCausalLM` |
| Zaya (`zaya`) | ✗ | ✗ | vLLM ships no class; SGLang's loader reads the pre-transformers-5.14 per-expert checkpoint (`zaya_block.experts.local_experts.N.linear_fc1`) |
| DeepSeek-V4 (`deepseek_v4`) | ✗ | ✗ | both map per-expert `w1/w2/w3` where the gather emits the fused pair |
| Laguna (`laguna`) | ✓ | ✗ | SGLang's `load_weights` asserts every routed-expert tensor of every sparse layer per call; vLLM's loader drops the exported balancing bias ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)) |
| Step-3.7 (`step3p7`, `step3p5`) | ✓ | ✗ | `Step3p5ForCausalLM.load_weights` asserts full parameter coverage per call |
| Muse Spark (`muse_spark`, `muse_spark_text`) | ✗ | ✗ | neither registers a class ([Muse Spark](../models/muse-spark.md#serving)) |
| Qwen4 (`qwen4_moe`, `qwen4_moe_text`) | ✓ | ✓ | Each image serves the composite release on Flash-Next's model through its source edit (`COMPOSITE_SERVED_TOWERS`) and takes an update for its text tower alone. Online and environment GRPO push the tower spelled as the composite on vLLM ([on vLLM](../models/qwen4_exp.md#environment-grpo-on-vllm)), and environment GRPO does on SGLang ([on SGLang](../models/qwen4_exp.md#environment-grpo-on-sglang)) |

A MoE that has no family spec is refused on both engines. The family spec itself refuses full-weight sync for
Inkling, Inkling 2, Qwen3-Next, Nemotron-H and Cohere2 MoE on both ([construction gates](#construction-gates)).
Inkling-2-Small and Inkling-2-Mini can run on vLLM, but only with [adapter sync](#adapter-sync). The
following families sync on both engines, expert distribution included:

- dense families, but no dense checkpoint under a MoE family's spelling other than
  [Ministral 3](#dense-mistral3-towers)
- GptOss, Qwen3 MoE, Qwen3.5/3.6 MoE, GLM-4 MoE Lite, Gemma 4, Ling 2.0 and LFM-2 MoE
- GLM-5 Next ([RL weight sync](../models/glm5-next.md#rl-weight-sync))
- Qwen3.8-Flash-Next ([RL weight sync](../models/qwen4_exp.md#rl-weight-sync)), on SGLang only through an
  image carrying the mix-up patch below

Muse Glimmer is one of the dense families. Its rows in `test_weight_push_exact.py --family muse_glimmer`, `--reach` included, passed on both engines on 8× B300, one run each, on the 1.3.0 release candidates of the two images ([Muse Glimmer](../models/muse-glimmer.md#rollout-engines)).

For per-family server flags, see the pages of [Muse Glimmer](../models/muse-glimmer.md#rollout-engines), [Step-3.7](../models/step3p7.md#serving-for-grpo-vllm), [Nemotron-H](../models/nemotron-h.md#checkpoints-and-serving) and [GLM-5 Next](../models/glm5-next.md#rl-weight-sync). The vLLM column covers `halo:vllm-0.32.0`, and the Inkling 2 tag serves Small and Mini ([vLLM](#vllm)).

The engine's own `load_weights` receives hub names and full unsharded tensors from the sync. Each TP rank narrows its slice there, and under `--ep-size` the loader keeps its local experts. Most MoE loaders (Qwen3 MoE, GLM-4, gpt-oss, Bailing, LFM-2) give no server-side signal if an expert name is not covered by that mapping. They `continue` before their `not found in params_dict` warning, and the update returns `200 OK`, so the engine keeps its launch experts under a synced router. The server test tier catches this in its expert-only round, but in a run, the construction gate is the only guard.

The SGLang image and client are built around six facts about the loaders of SGLang 0.5.22:

- **Routers that cache a derived form.** In upstream SGLang, the Gemma 4 router folds `scale` into its norm
  once, and caches the result behind a latch, so syncing `scale` later has no effect on routing.
  `docker/sglang/patches/patch_sglang.py` makes the Gemma 4 router release its latch when it loads a `scale`.
  The patch also asserts that the GLM-4 gates still read their fp32 weight live. It checks its pre- and
  post-images at image build time, and is kept in the image, in `/opt/halo/`, for `--verify`.
- **A copy of the hyper-connection mix-up weight.** On SM100-family GPUs (B200, B300), each `GatedResidual` in
  Qwen3.8-Flash-Next makes a padded and permuted copy of `input_mix_weight_up` the first time it mixes at most
  24 tokens (which is the CUDA-graph capture). It never makes the copy again, so an update to
  `input_mix_weight_up` does not reach the copy that it is using. The image therefore gives the weight a
  loader that writes the weight and rewrites the copy in place. The image reports `hyperconnection_mix_up`
  among the `halo_patches` names on `/server_info`. The family's `REQUIRED_PATCHES` entry makes the
  [startup preflight](#startup-preflight) refuse an image that lacks the name.
- **No `qwen4_moe`.** SGLang 0.5.22 ships transformers 5.19.0, which does not have `qwen4_moe`, so the release
  of Qwen4-35B-A3B cannot be parsed. The image parses a `qwen4_moe` `config.json` as the composite of
  Qwen3.8-Flash-Next, whose classes Qwen4's rename, with the model types and the architecture of Flash-Next
  (but `source_model_type` keeps the release's). The release's tokenizer treats the `<think>` and
  `<tool_call>` tokens as special, so the image also makes every chat reply of the release keep special
  tokens. The name it reports is `qwen4_moe_release`, which is what `REQUIRED_PATCHES` names for Qwen4, in
  addition to `hyperconnection_mix_up` ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-sglang)).
- **Fused a-projection halves.** In GLM-4 MoE Lite, the MLA loaders concatenate `q_a_proj` and
  `kv_a_proj_with_mqa` from a cache that is local to a single `load_weights` call. If a half arrives alone, it
  is dropped. The client declares the two halves as a group in `CO_LOADED_PARAM_GROUPS`, which makes the
  chunker keep them in the same chunk. If the pair is still incomplete at the close, the client refuses the
  close. A block with no `q_lora_rank` has no `q_a_proj`, so every push first scopes the pair to the modules
  of the model being pushed.
- **The triton runner** (`SGLANG_MOE_RUNNER_BACKEND=triton`, the compose default) is the runner R3 capture
  needs, and is also the runner whose weights an update reaches unchanged.
- **A processor wrapper with no preprocess cache.** Llava and `mistral3` take their image processor through
  `LlavaMultimodalProcessor`, which never runs the base constructor. `/update_weights_from_distributed` and
  `/flush_cache` clear the processor's preprocess cache after the weights land, raise `AttributeError` and answer
  `500`. The image makes the wrapper return the processor it selects (a port of sgl-project/sglang#45868) and reports
  `llava_selected_processor`, which `REQUIRED_PATCHES` names for `mistral3`.

#### Dense mistral3 towers

Ministral 3 (`mistral3` over a dense `ministral3` tower) takes the full-weight sync on both engines. The weights land in whatever class each engine serves it as. `tests/gpu/trainers/grpo/test_weight_push_exact.py --family mistral3` is the test for Ministral 3 3B. It covers the unchanged push, the scaled control, the push after a real step, and, with `--reach`, a push of each forwarded name. Devstral Small 2 is also a `mistral3` over a dense `ministral3` tower, and is admitted by type. However, it only ships FP8 weights and no row has run on it.

The tower applies a position-dependent scaling to the queries. The scaling starts from `original_max_position_embeddings` in `rope_parameters`. For Ministral 3 and Devstral Small 2 the number is 16,384 and 8,192 respectively, and beta is 0.1. The two engines read these values in different ways:

- **vLLM 0.32.0**: If a Hub repo ships a `params.json`, vLLM serves it as `PixtralForConditionalGeneration` (`--config-format` `auto` resolves to `mistral` there), which applies the scale from `params.json`. A `config.json` (an HF-format export, or `--config-format hf`) is served as `Mistral3ForConditionalGeneration`. This class reads the scale from `config.llama_4_scaling`, which is only set for the `params.json` route. So the `config.json` route gets no scaling. Both routes take the push. `/server_info` reports the launch flag, not what `auto` resolved to, so the startup preflight only treats a launch with an explicit `--config-format mistral` as scaled, and refuses any other launch that has a window that reaches past where the scaling starts. For a Hub release, use `--config-format mistral`. For anything else, use `--max-model-len` at the start of the scaling. The `hf` route is for a Halo export, which ships only `config.json`. But on a Hub release, vLLM loads `consolidated.safetensors` whenever it is in the repo, so there you need `--load-format hf --tokenizer-mode hf` for `--config-format hf` to start.
- **SGLang 0.5.22** reads `llama_4_scaling_beta` out of `rope_parameters`, but reads the start from a
  top-level `original_max_position_embeddings` that is not present in the tower's config. That means SGLang
  scales every `ministral3` tower from its default of 16,384, which is the start for Ministral 3. If you serve
  any other tower (Devstral Small 2) with a `--context-length` that goes past the tower's start, the startup
  preflight refuses the server. SGLang also requires the `llava_selected_processor` patch above to be in the
  image, whichever tower it serves. Without this patch, every update answers `500`. SGLang images published
  before Halo 1.3.0 do not have the patch. Use an SGLang image from Halo 1.3.0 or later, or build your own
  image with `make build-sglang`.

On one 20,480-token row of Ministral 3 3B (H200, bf16), the trainer's prompt log-probs were on average 0.017
to 0.018 nats away from the server's below position 16,384, on every route. Past that position, the mean gap
was 0.062 on vLLM's `config.json` route. On its `params.json` route and on SGLang, it was 0.019.

## vLLM

`Dockerfile.vllm` builds `halo:vllm-0.32.0`. The image is based on the upstream `vllm/vllm-openai:v0.32.0`
(CUDA 13) and has the native NCCL weight-transfer engine, the patches above, the gpt-oss parser plugins, R3
capture (base64-npy `routed_experts` per completion choice), the EFA userspace and `nvidia-nccl-cu13` at
`uv.lock`'s exact pin.

The image also sets `VLLM_SERVER_DEV_MODE=1`, which exposes the pause and update routes, so do not expose
the server to untrusted networks.

A mismatched NCCL fails or hangs `ncclCommInitRank` at `/init_weight_transfer_engine`, so rebuild the image
after any bump of the pin. The build asserts that the installed NCCL wheel and the `libnccl.so.2` that a
process resolves both match the lock. `VLLM_NCCL_SO_PATH` points pynccl at that wheel, instead of the older
system copy in the base image.

The same Dockerfile also builds a second tag, `halo:vllm-0.34.0rc1.dev1133`, based on the vLLM Inkling 2 build ([Rollout server images](docker.md#rollout-server-images)). It is built with `make build-vllm-inkling2` (`--build-arg VLLM_ENGINE=inkling2`). This tag contains the source edits for Inkling 2 (`docker/vllm/patches/patch_vllm_inkling2.py`). With these edits, vLLM can read the model's `config.json` as the release ships it, and can serve LoRA on Small's SM100-family Blackwell NVFP4/MXFP8 experts (other expert backends refuse LoRA). The same image serves [Mini's attention adapters](../models/inkling2.md#inkling-2-mini). It also has `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` set, and no split top-p guard or runner pin. All other families are served from `halo:vllm-0.32.0`.

The client recognizes a server as a Halo image through its identity row, which must name the engine build that one of the two tags pins (`IMAGE`, `FAMILY_IMAGES` on `VLLMWeightSyncClient`; each build asserts its own). Only `halo:vllm-0.32.0` forms a weight-sync group. If the row names another build, including the Inkling 2 tag's, the server is refused before any join. Neither Small nor Mini forms a group.

If the server has no such row, the client first reads `GET /version` and refuses the server if it is older than 0.32.0 or does not report a version, because the packed transfer geometry (`packed`, `packed_buffer_size_bytes`, `packed_num_buffers`) is sent to `/init_weight_transfer_engine`, which older engines refuse. No other engine build is validated. If the row of a Halo image names its patches but not an engine build, the image is refused with the image remedy: build or pull the current tags.

### Config-schema parity

The server parses every checkpoint with its own transformers, which is 5.19.0 in the base image and 5.23.0 on
the Inkling 2 tag. `Dockerfile.vllm` asserts that this version is in the range that vLLM declares, and at
image build `docker/vllm/parity/check.py` checks that vLLM's `ModelConfig` resolves what Halo exports, to a
per-layer attention geometry, for every family whose EP layer admits weight sync and that the vLLM client does
not list as unservable.

The check uses one `config.json` fixture per family. The fixtures are rendered from the tiny roster config in
`tests/common/models.py` (Ling 2.0 through a checked-in vendor config module), except for Step-3.7, which uses
the release config at a pinned revision. Step-3.7 also has a control under `unparseable/` that must be
refused. If the server can parse this control, the build fails, because the rewrite would then be redundant.

`tests/cpu/checkpoint/test_vllm_parity_fixtures.py` fails if the roster or the fixtures drift out of sync. A
transformers bump on either side fails the build, not the first live sync.

Step-3.7 is the one family whose export is not in transformers' own serialization. The transformers on
the server does have a native `step3p7` class, but vLLM's config parsing raises
`AmbiguousGlobalPerLayerAttributeError` on it. The server can therefore only read the family through the
`auto_map` modules in the release, so the exports have to carry the source repo's config schema and those
modules ([Exported `config.json`](../reference/checkpoints.md#exported-configjson)).

### Running it

`docker-compose.vllm.yml` runs the server with `network_mode: host` and `ipc: host`. The workers first
connect to the trainer's rendezvous, on its group port. After that they connect to NCCL's bootstrap,
which is on an ephemeral port of the trainer. A bridge network does not publish either of those ports,
so formation times out at "1/2 clients joined".

The compose file itself does not build anything. It uses the image given by `VLLM_IMAGE`.

It also needs `HALO_SCRATCH`, the scratch volume of the training service, even to start the server
alone, because compose interpolates the whole file. You can set it once in the repo-root `.env`.

```bash
make build-vllm      # or: export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0
VLLM_MODEL=Qwen/Qwen3-30B-A3B VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 TRAINER_CUDA_DEVICES=0,1,2,3,4,5 \
  docker compose -f docker-compose.vllm.yml up vllm-server
```

Without compose, the ENTRYPOINT is `vllm serve`, and any arguments that you pass replace the image's
`CMD` entirely. If you leave out a load-bearing flag, the server silently loses weight transfer and
falls back to the auto MoE backend, which repacks the experts. You need to restate all of these
flags:

```bash
docker run --gpus all --network=host --ipc=host \
  halo:vllm-0.32.0 Qwen/Qwen3-4B-Instruct-2507 --port 8000 \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-auto-tool-choice --tool-call-parser hermes
```

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_IMAGE` | `halo:vllm-0.32.0` | The image Compose runs. For the prebuilt release, set it to `public.ecr.aws/whitecircle/halo:vllm-0.32.0`. Inkling-2-Small (`make up-vllm-inkling2`) and Inkling-2-Mini (`make up-vllm-inkling2-mini`) both use `halo:vllm-0.34.0rc1.dev1133` |
| `VLLM_MODEL` | `Qwen/Qwen3-0.6B` | Hub id or local checkpoint |
| `VLLM_PORT` | `8000` | Bound on the host; drives the serve command, the healthcheck, the container's `VLLM_SERVER_URL` and the Makefile's |
| `VLLM_CUDA_DEVICES` | `7` | Server GPUs, which must be disjoint from `TRAINER_CUDA_DEVICES` (default `0,1,2,3,4,5,6`; a rank cannot broadcast to itself). Select them with `CUDA_VISIBLE_DEVICES` in a container that sees every GPU. Hiding devices instead (`--gpus device=N`) breaks the cross-container P2P import, and `/init_weight_transfer_engine` fails with `unhandled cuda error` |
| `VLLM_TP` / `VLLM_GPU_MEM` | `1` / `0.85` | `--tensor-parallel-size` / `--gpu-memory-utilization` |
| `VLLM_MOE_BACKEND` | `triton` | Keep `triton` for MoE RL |
| `VLLM_ENABLE_R3` | *(unset)* | Any value adds `--enable-return-routed-experts`; MoE models only (the engine exits on a dense one, and the `restart` policy loops it forever) |
| `VLLM_ATTENTION_BACKEND` | *(unset = auto)* | `--attention-backend`; GLM-4 MoE Lite (MLA) on Blackwell needs `CUTLASS_MLA` ([MLA backend](../reference/checkpoints.md#serving-on-vllm--sglang)) |
| `VLLM_SPECULATIVE_CONFIG` | *(unset)* | `--speculative-config` JSON for a checkpoint with an MTP head ([Throughput](#throughput)) |
| `VLLM_PREFIX_CACHING_FLAG` | `--enable-prefix-caching` | `--no-enable-prefix-caching` turns the cache off |
| `VLLM_ENFORCE_STRICT_TOOL_CALLING` | `0` | Env var the server reads, also the image's ENV; grammar-constrained tool calling stays off so the served distribution is the policy's |
| `VLLM_TUNED_CONFIG_FOLDER` | *(unset)* | Env var the server reads: tuned Triton MoE tile configs, visible inside the container |
| `VLLM_TOOL_PARSER` | `hermes` | `--tool-call-parser`; per-family values below |
| `VLLM_TOOL_CALLING_FLAGS` | `--enable-auto-tool-choice --tool-call-parser $VLLM_TOOL_PARSER` | Set empty (`VLLM_TOOL_CALLING_FLAGS=`) to serve with no tool parser, as the ReAct recipes do |
| `VLLM_TOOL_PARSER_PLUGIN` / `VLLM_REASONING_PARSER_PLUGIN` | *(unset)* | Parser plugin paths (gpt-oss: the baked `/opt/gpt_oss_text_tool_parser.py`, `/opt/gpt_oss_reasoning_parser.py`) |
| `VLLM_REASONING_PARSER` | *(unset)* | Required whenever a turn can carry a reasoning cap (`rollout_max_thinking_tokens`, or `rollout_max_tokens` less `rollout_max_answer_tokens`), because without one vLLM answers every request carrying `thinking_token_budget` with a 400. Leave it unset for a checkpoint that does not think. On Qwen3-30B-A3B-Instruct-2507, vLLM 0.32.0's `qwen3` parser returned the plain answer after a tool result as reasoning, and the turn's content came back empty |
| `VLLM_CHAT_TEMPLATE` | *(unset)* | The same `.jinja` the trainer's `chat_template:` uses, visible inside the container, where compose mounts the repo's `jinja-templates/` at `/jinja-templates` |
| `VLLM_TRUST_REMOTE_CODE` | *(unset)* | Any value adds `--trust-remote-code`, which the Bailing (Ling 2.0) and Step-3.7 repos need |
| `VLLM_EXTRA_ARGS` | *(unset)* | Further flags, appended last, such as `--served-model-name` when the server's path differs from the trainer's model id |
| `TRAIN_IMAGE` | `halo:blackwell` | The image of the compose file's optional trainer service |

The flag-valued variables are all of the form `${VAR:+--flag ${VAR}}`, so if you don't set one, its flag
is omitted, and vLLM never reads them as environment variables.

The compose file sets these load-bearing flags:

- `--weight-transfer-config '{"backend": "nccl"}'` enables the transfer engine.
- `--return-tokens-as-token-ids`: if you use `train_on_sampled_tokens`, Halo needs to recover the sampled
  ids from the logprobs, and vLLM only spells them out there if you set this flag. A server without it is
  refused by the [preflight](#startup-preflight), because otherwise every turn would fall back to
  re-tokenizing a chat-template re-render, and the run would train on tokens that were never sampled by
  the engine. You can set `train_on_sampled_tokens: false` if you do want that path.
- `--logprobs-mode processed_logprobs` returns the logprobs of the sampling distribution, including
  temperature and top-p. The trainer scores at the sampling temperature, and it divides by these logprobs.
  The default is `raw_logprobs`, which are the logprobs before temperature, and with those every IS weight
  would be π^T / π^1, even though `sampling/is_ratio_mean` still reads about 1. The trainer probes each
  server at startup (temperature 2 must halve the top-1/top-2 gap) and refuses a raw server, unless the
  temperature is 1. Under this mode, if you set a top-p < 1, a top-k or a min-p, it also renormalizes
  every uncertain position, which a per-sequence log-ratio reads as drift. Do not set any of these under
  the geometric band (`isr_geo_band_min/max`), OPSM (`isr_opsm_delta`) or an online `sequence_*`
  `vllm_importance_sampling_mode` (also probed and refused).
- `--enable-prefix-caching`: without it, every turn of a multi-turn episode re-prefills the full
  context for that episode. R3 refuses to start without it.

The server uses the model's native window, since `--max-model-len` is not set. At startup, the trainer checks
that `max_prompt_length` plus the generation of a single turn does not exceed that window (read from
`/v1/models`), and raises an error if it does. If only the worst-case multi-turn budget exceeds the window, it
logs a warning.

The compose file passes `VLLM_USE_V2_MODEL_RUNNER` through bare. If you do not set it, the image's `1` is
used. But if you set it to `0`, the server falls back to the V1 runner, where R3 refuses to start and the
gpt-oss budget loses its patches. A value of `false` or an empty value (including an empty key in `.env`)
kills the server with a bare `ValueError`, since vLLM reads the variable with `int()`.

The Inkling 2 build does not have a V1 runner and does not declare `VLLM_USE_V2_MODEL_RUNNER` at all. It
checks the name itself, and any value other than `1` raises `ValueError` ("Model Runner V1 has been removed")
at startup.

**Tool parsers are per family.** In a native-tool environment (`code_contests`, `swe`, `mcp`, `qa_search`,
open-book `exam_qa`), if you forget to set a parser, or set the wrong one, the calls stay in the text and
there are no `tool_calls`, so all episodes tie. The [preflight](#startup-preflight) refuses a server that has
no parser. But if it has the wrong parser, you will only see it in the replies. The trainer therefore looks at
the opening that its chat template renders for a tool call, and if it finds that opening in the text of two
rounds with no call parsed anywhere, it raises. The watch is in
`halo/trainers/grpo/environmental/tool_call_watch.py`. As soon as a call is parsed, the watch is over for that
run, so a malformed call later on never trips it. A turn that the engine cut off does not count, because any
parser leaves a partial call as text.

You can change the number of rounds with `tool_parser_watch_rounds`. If a model writes the opening in prose,
set it to `null` to turn the watch off. The recipes of ReAct environments serve without a parser, because
these environments do not send a `tools` schema and parse the actions from the text.

| Family | `--tool-call-parser` |
|---|---|
| Qwen3, the 2507 releases included; most others | `hermes` (JSON inside `<tool_call>` tags) |
| Qwen3.5 / 3.6, Qwen3-Coder | `qwen3_xml` (hermes does not parse their XML `<function=…>` calls) |
| Qwen3.8-Flash-Next | `qwen3_xml`, with `--reasoning-parser qwen3`; `qwen3_xml` and `qwen3_coder` are one parser class in 0.32.0 (same `<tool_call>` around `<function=…>`/`<parameter=…>` XML; the template opens `<think>` in the generation prompt) |
| GPT-OSS | plugin `gpt_oss_text` via `VLLM_TOOL_PARSER_PLUGIN`; reasoning plugin `/opt/gpt_oss_reasoning_parser.py`, parser `openai_gptoss` ([GPT-OSS](../models/gpt-oss.md#serving-for-grpo-vllm)) |
| GLM-4.7-Flash, GLM-5.3-Flash | `glm47` (`<tool_call>` with `<arg_key>`/`<arg_value>` pairs, the format both write); reasoning parser `glm45` (vLLM registers `glm47` as the same parser) |
| Gemma 4 | `gemma4` (hermes leaves its `<\|tool_call>call:…<tool_call\|>` calls as text); with a reasoning cap (`rollout_max_thinking_tokens`, or `rollout_max_tokens` less `rollout_max_answer_tokens`) also `VLLM_REASONING_PARSER=gemma4` |
| LFM-2 | `lfm2` (pythonic calls between `<\|tool_call_start\|>` and `<\|tool_call_end\|>`) |
| Laguna | `poolside_v1` (`<tool_call>` with `<arg_key>`/`<arg_value>` pairs) |
| Step-3.7 Flash | `step3p5` (`<tool_call>` around `<function=…>`/`<parameter=…>` XML) |
| Muse Glimmer | `muse_glimmer`, with `--reasoning-parser muse_glimmer` ([Muse Glimmer](../models/muse-glimmer.md#rollout-engines)) |

**Transport.** The two containers in the compose file are both no-fabric by default
(`NCCL_IB_DISABLE=1` and `NCCL_NET=Socket` on each, `NCCL_P2P_LEVEL=NVL` on the server), so the two
ends of the cross-container group are both set to NVLink and sockets. If the two containers are on
different nets, they form the group and then hang at the first collective. If you set `NCCL_PROTO` on
the trainer, you need to set it the same way on the server (both files pass it through).

On an EFA host, layer `docker-compose.vllm.efa.yml` on top of this file (see
[Servers on other nodes](#servers-on-other-nodes-efa)).

`VLLM_GROUP_HOST` (or `group_host` per entry) is the trainer address that the server dials back to. It
does not change anything else. You do not need it for a same-host stack (see
[Group rendezvous](#group-rendezvous)).

## SGLang

`Dockerfile.sglang` builds `halo:sglang-0.5.22` from `lmsysorg/sglang:v0.5.22`. It aligns NCCL with the
training images (upstream's wheel trails `uv.lock`'s pin), installs the EFA userspace and applies the loader
patches an online update needs ([above](#which-families-each-engine-serves)).

Another patch is in the prefill result loop. When a request is retracted while its prefill runs, the patched loop
steps its log-prob offset over it. Upstream leaves the offset behind, so each later request in the batch reads
another request's log-probs and the `isr_engine_reference` re-score is silently wrong.

The image also changes how a hybrid recurrent family, such as Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4, GLM-5
Next or Nemotron-H, stores its state. A decoding request writes that state every `--mamba-track-interval`
tokens (256 by default) into one of two slots. Upstream rotates the slots on a guess at the next launch, while
the image rotates them on the result of the launch that wrote one. With the guess, the prefix cache can keep a
later state under an earlier prefix, after a prefill between two decodes or a prompt one token short of a
multiple of the interval. Every request that matches the prefix then starts from that state with no error (the
ordinary-decode part of sgl-project/sglang#60046).

The build asserts the weight-sync routes, request schemas, rendezvous convention, the two join clean-up
replies and the expert loader layouts the client relies on (`docker/sglang/verify_image.py`). It also drives
the patched code on a retracted request and over the launch orders of overlap scheduling. An explicit
`/unload_lora_adapter` also forgets the adapter's name, which upstream keeps and serves again from its path
([Adapter sync](#adapter-sync)).

The SGLang image keeps SGLang's own transformers (5.19.0) and torch. If you only want to serve a model, you
can run upstream (`SGLANG_IMAGE=lmsysorg/sglang:v0.5.22`). To sync weights into the server, though, you need
this image, which identifies itself on `/server_info` ([Startup preflight](#startup-preflight)). No newer
SGLang release is validated.

DeepEP v2 (`--moe-a2a-backend deepep_v2`) forces `--moe-runner-backend deep_gemm` and leaves gpt-oss off its
model allowlist, and no online update into that runner is validated.

```bash
make build-sglang    # or: export SGLANG_IMAGE=public.ecr.aws/whitecircle/halo:sglang-0.5.22
SGLANG_MODEL=Qwen/Qwen3-0.6B SGLANG_MODEL_DIR=/path/to/checkpoints docker compose -f docker-compose.sglang.yml up
```

| Variable | Default | Purpose |
|---|---|---|
| `SGLANG_MODEL` | *(required)* | Hub id or local checkpoint directory |
| `SGLANG_MODEL_DIR` | *(required)* | Host directory mounted read-only at the same path: the one holding a local `SGLANG_MODEL`, any existing directory for a hub id (`down` needs both too) |
| `SGLANG_IMAGE` | `halo:sglang-0.5.22` | The image compose runs |
| `SGLANG_PORT` | `30000` | Bound on the host |
| `SGLANG_TP` / `SGLANG_GPU_MEM` | `1` / `0.85` | `--tp-size` / `--mem-fraction-static` |
| `SGLANG_CUDA_DEVICES` | `7` | Server GPUs, disjoint from the trainer's |
| `SGLANG_TOOL_PARSER` | `auto` | `--tool-call-parser`; `auto` reads the parser off the chat template and **disables it** on a template it cannot detect ([below](#tool-parsers-on-sglang)); `qwen25` for the Qwen3 2507 releases, `hermes` for Ling-mini-2.0 |
| `SGLANG_MOE_RUNNER_BACKEND` | `triton` | Keep `triton` for MoE RL and R3 |
| `SGLANG_ENABLE_R3` | *(unset)* | Any value adds `--enable-return-routed-experts` |
| `SGLANG_LORA_MAX_RANK` | *(unset)* | At least the run's `lora_r`; adds `--enable-lora --max-lora-rank` and the three rows below for `rollout_adapter_sync` ([Adapter sync](#adapter-sync)) |
| `SGLANG_LORA_TARGET_MODULES` / `SGLANG_MAX_LOADED_LORAS` / `SGLANG_MAX_LORAS_PER_BATCH` | `q_proj k_proj v_proj o_proj` / `8` / `3` | `--lora-target-modules` (every adapted projection), `--max-loaded-loras` (`prefetch_depth` + 2 or more, plus the adapters loaded outside the run), `--max-loras-per-batch` (2 or more) |
| `SGLANG_REASONING_PARSER` | *(unset)* | `--reasoning-parser` (`gpt-oss` for harmony models) |
| `SGLANG_CHAT_TEMPLATE` | *(unset)* | The same `.jinja` the trainer uses, visible inside the container, where compose mounts the repo's `jinja-templates/` at `/jinja-templates` |
| `SGLANG_ATTENTION_BACKEND` | *(unset)* | `triton` for GLM-4 MoE Lite on Blackwell: its MLA head size has no kernel in the default backend (`Unsupported head dimensions`) |
| `SGLANG_TRUST_REMOTE_CODE` | *(unset)* | Any value adds `--trust-remote-code`, which the Bailing (Ling 2.0) repos need |
| `SGLANG_ENABLE_JIT_DEEPGEMM` | *(unset; passed through only when set)* | `0` for `rollout_weight_precision: fp8_block` ([FP8 rollouts](#fp8-rollouts)) |
| `SGLANG_EXTRA_ARGS` | *(unset)* | Further flags, appended last. `--enable-deterministic-inference` for GLM-4 MoE Lite: under triton attention its greedy logits differ between a prefill and a prefix-cache hit, which the tier's zero-noise probe refuses |

`SGLANG_GROUP_HOST` belongs to the trainer (the `VLLM_GROUP_HOST` equivalent). Under RL the engine behaves as
follows:

- **Sampled ids** arrive per request. SGLang's OpenAI `logprobs` reports tokens as text, so the trainer sets
  `return_meta_info` + `return_prompt_token_ids` and reads `meta_info.output_token_logprobs`.
- **Logprobs are post-temperature, pre-nucleus**: SGLang divides the logits by the temperature before it takes
  the log-softmax that it reports. After that, top-p, top-k and min-p only renormalize the sampling
  probabilities. The reported values are therefore the IS reference at any temperature, and no cut moves the
  geometric band. With `SGLANG_RETURN_ORIGINAL_LOGPROB`, the values are raw instead, and the startup probe
  refuses them.
- **A length cut-off is a `stop_reason`**, not a `finish_reason`, and `get_finish_reason`
  (`halo/inference/response.py`) reads either.
- **R3**: the capture hook is bypassed by the fused runners (`triton_kernel`, `flashinfer_trtllm`,
  `flashinfer_mxfp4`). When sampled ids are captured, the payload (base64 raw int32, decoded by the model's
  own layer and top-k counts) is in each choice's `meta_info`. Otherwise it is at response level under
  `sglext.routed_experts`. The rows cover the full sequence. The capturer exits at start for a dense model.
  The same happens for Gemma 4, which has no `num_experts_per_tok` and no routing replay on either engine. For
  the families with a passing R3 row, see [Coverage](#coverage).
- **`--enable-torch-compile`** is refused under `routing_replay: rollout`, because the rows that are captured
  under it are corrupt. Without replay, on 0.5.22, a server with it does not start on Qwen3-30B-A3B, and it
  takes about 10 minutes to start on gpt-oss-20b.
- **`rollout_max_thinking_tokens` is refused** for every model, because SGLang ignores unknown request fields.
  You can steer SGLang using `reasoning_effort` instead, but this only gets through to the chat template. A
  cap from `rollout_max_answer_tokens` does not reach any request field either. You get a warning about it
  once.
- **Plain data-parallel replicas (`--dp-size > 1`) take no update**. The engine asserts that `dp_size == 1` on
  the update routes. The client refuses to form a group with them, because the replicas restart `tp_rank` from
  0, so they collide on `rank_offset + tp_rank`. Attention DP (`--attn-dp-size N`) is accepted, and the client
  reads the layout from `/server_info`. Under R3, it needs an all-to-all backend whose routes read back
  correctly. See [Startup preflight](#startup-preflight). The compose file does not set one.
- **`isr_engine_reference`** re-scores through `/generate` with `logprob_start_len`.

### Tool parsers on SGLang

When you pass `--tool-call-parser auto`, SGLang matches the chat template against its own rules: `gpt-oss` for
gpt-oss, `qwen3_coder` for Qwen3.5, Qwen3.6 and Qwen3.8-Flash-Next, `gemma4` for Gemma 4, `glm47` for
GLM-4.7-Flash, and `lfm2` for LFM-2. If no rule matches, it logs a single warning,
`could not detect tool-call parser from chat template. Disabling tool-call parser.`, and serves with no
parser.

You can see this in `/server_info`, and on a native-tool environment the [preflight](#startup-preflight)
refuses it.

Qwen3-30B-A3B-Instruct-2507 and Ling-mini-2.0 match no rule, because their templates do not have an
`enable_thinking` toggle for the `qwen` rule to match.

Qwen3.8-Flash-Next also needs `--reasoning-parser qwen3` to split out the reasoning from the content. Its
template opens `<think>` in the generation prompt, so a parser that starts outside of reasoning leaves
`</think>` in the content.

For the Qwen3 2507 releases, use `SGLANG_TOOL_PARSER=qwen25`. This setting ran on Qwen3-30B-A3B-Instruct-2507,
where 0.5.22 logs it as the old spelling of `qwen`.

For Ling-mini-2.0, use `SGLANG_TOOL_PARSER=hermes`, the parser that was used for its rows.

GLM-5.3-Flash writes tool calls in the format of GLM-4.7, so use `SGLANG_TOOL_PARSER=glm47`.

`auto` reads the chat template from the tokenizer at the model path. This does not work for Qwen4-35B-A3B,
which does not include a template in its root tokenizer. For this model, use `SGLANG_TOOL_PARSER=qwen3_coder`
and `SGLANG_REASONING_PARSER=qwen3`, as described in
[Qwen4 on SGLang](../models/qwen4_exp.md#environment-grpo-on-sglang).

No grammar is applied during sampling. In upstream's code, one of the parsers, `glm47` (the parser that `auto`
resolves to on GLM-4.7), builds a full-assistant grammar for every request that has a tool. The sampler uses
this grammar to mask tokens, and the log-probs it returns include the effect of the mask, but the trainer
scores the distribution as if the mask were not applied. `docker/sglang/patches/patch_sglang.py` removes that
flag. The build also asserts on the real parser that `tool_choice: auto` does not carry a constraint for any
parser that a family resolves to, so any malformed tool call remains as text for the environment to score,
just as on vLLM. On GLM-4.7-Flash, this patch makes no visible difference for the prompts that were run.

### NCCL transport (SGLang)

The group is ordinary NCCL, over CUDA IPC between the containers on one host (`P2P/CUMEM`, NVLink) and the
fabric across nodes. The one engine-side requirement is **cuMem parity**. SGLang sets `NCCL_CUMEM_ENABLE=0`
process-wide unless you set it, but the trainer's NCCL has cuMem on, and the mismatch fails the first
cross-container buffer import (`ncclP2pImportShareableBuffer ... invalid argument`, then
`The full weights of the ModelRunner are partially updated`). The SGLang image sets `NCCL_CUMEM_ENABLE=1` and
`docker-compose.sglang.yml` passes the same default, so a server started from the image either way matches the
trainer. A launch that sets `0`, or a server from an SGLang image published before Halo 1.3.1, does not match,
so set `NCCL_CUMEM_ENABLE=1` there.

Both base compose files set `NCCL_SOCKET_IFNAME=^docker,veth`. In the vLLM file, this is set for its training
service as well. Without this setting, if the host is running other containers, NCCL enumerates the bridge
and veth interfaces of those containers. These interfaces do not carry any host-to-host traffic, so the first
collective after the sync hangs, or the interfaces disappear with their container, giving you
`Call to bind failed: No such device` and then a `400` on the update.

Override this setting to pin NCCL to a single NIC on a multi-homed host. All of the collectives must be able
to use that NIC, because this variable is process-wide and also filters what the default process group and
DeepEP pick. It does not set the group address.

## Servers on other nodes (EFA)

If both containers can use the fabric, the weight-sync group uses it. Every image installs one EFA userspace
whole (`docker/efa/install_efa_userspace.sh`), which is rdma-core, AWS libfabric and one build of the
`aws-ofi-nccl` plugin. The full inventory is on [Docker](docker.md#rdma-networking-infiniband-and-efa).

NCCL's protocol selection depends on the whole stack, down to rdma-core. The `aws-ofi-nccl` plugin probes
libfabric for in-order RDMA writes at init and forces `NCCL_PROTO=simple` if the probe fails. The answer comes
from rdma-core's EFA provider. The MOFED `libefa` of the NGC base image fails the probe, and the one from the
script above passes it.

If two containers answer differently, they form the group with different protocol tables and hang at the first
collective. A version mismatch of the plugin has the same symptom. Run images built from the same script on
both ends. If you cannot rebuild the pair, set `NCCL_PROTO=simple` on both.

The upstream engine bases do not include an EFA userspace, and NCCL then falls back to using sockets, with no
message.

On the server side, layer the EFA overlay on top of the base compose file:

```bash
docker compose -f docker-compose.vllm.yml -f docker-compose.vllm.efa.yml up -d vllm-server
SGLANG_MODEL=... SGLANG_MODEL_DIR=... docker compose -f docker-compose.sglang.yml -f docker-compose.sglang.efa.yml up -d
```

Every overlay adds three things: `devices: /dev/infiniband` (a `-v` bind mount does not grant access),
`ulimits: memlock: -1` and
`NCCL_NET=Libfabric NCCL_NET_PLUGIN=ofi NCCL_IB_DISABLE=0 NCCL_SOCKET_IFNAME=^lo,docker,veth,tailscale`.
The plugin's net is named there, so if the plugin is missing or mismatched, group formation fails, and
does not fall back to sockets.

`lo` is excluded too. If only the other interfaces were excluded, loopback would still be ranked first,
and a server that advertises `127.0.0.1` fails group formation with a trainer on another node
(`remote process exited or there was a network error`).

The trainer needs the same environment variables, and `make ... EFA=1` adds them to every `DOCKER_RUN`
(along with `--device=/dev/infiniband`, and it drops the socket forcing from `test-gpu-vllm` and
`test-gpu-sglang`). If you use your own `docker run`, you need to pass all of these yourself.

`NCCL_NET` and `NCCL_NET_PLUGIN` are global to the process, so they apply to the sync group as well as
every collective the trainer uses. If you leave the trainer on `Socket` on an EFA host, it sends everything
over TCP, which breaks DeepEP. [Multi-node training](../parallelism/multi-node.md#rdma-fabrics) already
uses this environment.

You don't need `nvidia_peermem`, because GPUDirect RDMA goes through dmabuf. You do need `/dev/gdrdrv` for
cross-node DeepEP, but not for the sync.

Set the entry's `group_host` (or `VLLM_GROUP_HOST` / `SGLANG_GROUP_HOST`) if the server cannot reach the
trainer at its address on the route to the server (asymmetric routing). Online GRPO only has the env var.

If the trainer cannot bind the address, as behind NAT or a port mapping, it raises an error unless you set
`HALO_WEIGHT_SYNC_BIND_ALL=1` ([Group rendezvous](#group-rendezvous)).

Before training, verify the transport on a GPU that the server does not own, from a trainer
container launched the same way as the trainer:

```bash
python scripts/profiling/weight_sync_transport.py --server_url http://<server>:8000 --backend vllm --expect efa
```

It pushes one real parameter of the served checkpoint, unchanged, through the trainer's own sync path
(`--model_id` when the served id is a server-side path or an alias). It reports the transport NCCL
formed on (`NET/Libfabric/…/GDRDMA` is EFA with GPUDirect; `NET/IB`, `NET/Socket`, `P2P/CUMEM`, `SHM`),
whether the plugin forced the simple protocol, the `aws-ofi-nccl` build, the libfabric provider and
GB/s. It exits 1 when the group fails to form or the served model changed, and `--expect` adds the
transport to that gate ([flags](../reference/scripts-reference.md#profiling--benchmarks)).

On 8× B300 nodes, from a trainer node to a server node, the streamed path reaches 53 GB/s through the vLLM
client over EFA (measured on vLLM 0.26.0), 80 GB/s through the SGLang client (measured on SGLang 0.5.17) and 9.7
GB/s over sockets. The NIC line rate is about 100 GB/s per GPU. The vLLM client is limited by its one HTTP round
trip per chunk, so its rate rises with `HALO_WEIGHT_SYNC_CHUNK_MB` (73 GB/s at 8 GiB, measured on vLLM 0.26.0).
The SGLang client is limited by the fabric.

## Checking a server

```bash
curl -s localhost:8000/health          # vLLM (30000 for SGLang)
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Say OK"}],"max_tokens":16}'
```

The eval runners in `scripts/environments/inference/` take the server URL as the OpenAI base and
`--training_config <yaml>` to sample under the training contract. `make test-gpu-vllm` and
`make test-gpu-sglang` run the GPU tiers against a live server, including a behaviorally verified
weight sync (greedy output must change after a broadcast). The server must own a GPU outside
`TRAINER_CUDA_DEVICES` ([Contributing → Dev loop](../contributing/README.md#dev-loop)).

## Throughput

**Decode is CPU-bound at RL concurrency.** The engine core is a single Python thread, so it saturates a
core once a few dozen sequences are running. With more sequences running, each step takes longer, so the
speed of each sequence goes down, while the aggregate throughput goes up, but sub-linearly.

Fewer steps per token help, but gains at the kernel level, like tuned MoE tiles or another attention
backend, do not show. A trainer on the same host also slows down every step, so pin each server container
to its own cores (`docker run --cpuset-cpus`, or `cpuset:` in compose).
[Sizing a run](../training-methods/async-grpo/performance.md#sizing-a-run) covers batch sizes and timeouts.

**Servers × TP.** Use the fewest servers that hold the model, with one engine per GPU. Two engines on the
same GPU only time-slice it, and if they start at the same time, they fail their memory profiling. With
fewer servers, you also have less sync fan-out.

The request load on each server is `max_concurrent_rollouts × rollout ranks / num_servers` per round in
flight, because each rollout rank (the leader of a TP/ETP group) builds its own actor pool
([Ray → Pool sizing](ray.md#pool-sizing)). With prefetch, there are `prefetch_depth` of those rounds.
Requests are dispatched round-robin regardless of load. Each rank starts at the server its data-parallel
rank names, so a round that is narrower than the server count still spreads.

**Prefix caching** stays on ([Running it](#running-it)). The `mode=keep` pause that wraps each update flushes
the cache, so no cached prefix is ever served with stale weights.

You need to turn it off with speculative decoding, because speculation can poison the align-mode prefix cache
and there is no guard in the engine for this pair. Set `VLLM_PREFIX_CACHING_FLAG=--no-enable-prefix-caching`,
which R3 refuses.

**Speculative decoding (MTP).** If your checkpoint has a multi-token-prediction head (Qwen3.5/3.6 or
Nemotron-H, with `mtp.*` tensors), you can use it to draft with
`VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1}'`. The default rejection sampling keeps
the target distribution, up to the bf16 rounding that the batch shape of a draft changes
([Serving](../optimization/mtp-heads.md#serving), also for SGLang's flags). The `processed_logprobs` are from
the target logits, and the thinking budget is enforced on the target.

The sync also updates the drafter's embeddings and `lm_head`, since they are the same modules as the target's.
The MTP layer is not updated, and keeps its launch weights. This only affects acceptance, which is logged per
round on vLLM as [`rollout/spec_acceptance`](../training-methods/async-grpo/monitoring.md#rollout).
Step-3.5/3.7 are the exception, as they keep one head per draft layer. Nemotron-H's family is refused by the
sync.

The head must be stored in the server base. If a run did not [train it](../optimization/mtp-heads.md), its
exports do not have it, and vLLM refuses them at startup. SGLang does not check this for Qwen3.5/3.6, so its
export must carry the tail. `patch_vocab` and `convert_to_bf16` write a stored head back for Qwen3.5/3.6,
Qwen3-Next, GLM-4 Lite and Nemotron-H. They drop it for any other family.

With speculation on, a request with `min_p > 0` or a `logit_bias` raises. Never use `ngram` on a
linear-attention family, because of an unguarded output-corruption bug. `suffix` fails at startup on Model
Runner V2. The prompt-log-prob probe passes under MTP on that runner (Qwen3.6-35B-A3B, one speculative token).

**Strict tool calling** is disabled (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0` is set in the image's ENV, so it is
disabled when you start a server manually too). With the default strict level, the GLM parsers (`glm45` and
`glm47`) would use a structural-tag grammar on `tool_choice: auto`, which would mask tokens that the trainer's
log-probabilities never see masked, and it would add CPU work per step. A `--tool-strict-level` above `auto`,
or a strict tool, would add other parsers. With strict calling disabled, a malformed tool call becomes text,
which the environment scores.

**Triton MoE tile configs.** If you use `--moe-backend triton`, vLLM looks for a tuned config for each shape
(`E=<experts>,N=<intermediate>,device_name=<GPU>.json`) in `VLLM_TUNED_CONFIG_FOLDER` and then in vLLM's
`fused_moe/configs`, and logs `Using default MoE config` if neither matches. The configs matter for
prefill-heavy phases, and not for decode, which is CPU-bound. You can write a config by running
`benchmarks/kernels/benchmark_moe.py --tune` in the vLLM image (you need to `pip install ray` first). Pass
`--tp-size 1` and `--batch-size` with the decode batch and the prefill chunk.

**Generation volume** determines the step time once prefetch overlaps collection with training (`async/prefetch_hit_rate` > 0.8). Step time then follows the mean number of tokens per episode.

`rollout_max_tokens` caps a turn. On vLLM, the engine also caps the CoT at the run's reasoning cap, which is `rollout_max_thinking_tokens` or, if that is not set, `rollout_max_tokens` minus `rollout_max_answer_tokens`. Below that cap, and on SGLang at all times, the only thing that holds an episode's reasoning to its level's budget is the reasoning price. By default, a training group with no success is not charged for it.

**fp32 heads.** Both engines serve bf16 logits by default, while the trainer's chunked scoring is fp32. Each engine has a switch to make it serve fp32 logits: `--enable-fp32-lm-head` on SGLang and `--hf-overrides '{"head_dtype":"float32"}'` on vLLM. Under compose you pass either one through `*_EXTRA_ARGS` (keep the single quotes in the vLLM value). The served weight is still bf16, so this does not affect the sync.

You should only use these switches with `use_chunked_grpo_logprobs: true`. If you use them with the full path, you get a mismatch in the other direction, because that path scores bf16 ([size of the gap](../training-methods/async-grpo/performance.md#chunked-log-probs)).

**Memory.** On dedicated server GPUs, raise `--gpu-memory-utilization` / `--mem-fraction-static` to 0.9. If
you use `isr_engine_reference`, serve at 0.80 or lower, or use a smaller `--max-num-batched-tokens`, because
its `prompt_logprobs` re-scores allocate outside of the memory profile of the engine. Do not pass
`--enforce-eager`. The in-place sync keeps the CUDA graphs that the engine captured valid, and graph decode is
several times faster on long generations. On B200, set `VLLM_ATTENTION_BACKEND=FLASH_ATTN` only where
FlashInfer JIT-fails on compute capability 10.0.

**Sync cadence.** Set `sync_weights_every_n_steps: 2–4` for slow environments
([Async GRPO](../training-methods/async-grpo/setup.md#weight-synchronization)).

## Coverage

These rows passed against a live server on Halo 1.2.0, or on the later version or image a row names, on one node with each server at TP=1 unless a row says otherwise. A dash is a shape the code admits with no row on that engine.

**Weight push** (`test_weight_push_exact.py`). A push of the unchanged checkpoint leaves every served log-prob bit-identical. This holds for dense Qwen3-0.6B, both plain and at TP=2, and for gpt-oss-20b, every full fine-tuning checkpoint of the second table below and Step-3.7 at `ep1` and `ep2`, on each engine that takes the family. On 1.3.0rc2 it also holds for the tiny Qwen3.8-Flash-Next composite at two ranks on both engines. The Step-3.7 release passes at EP=2 against a vLLM server at TP=2. On the 1.3.1 candidate, Qwen4's tiny composite, pushed from its text tower, passes on both engines at `ep1`, `ep2` and `ep2 --reach`. The release's full push from one rank is bit-identical on vLLM, whose image sorts the sparse-attention selection. On SGLang it stays within twice the server's own repeat noise past position 2,051 ([on vLLM](../models/qwen4_exp.md#environment-grpo-on-vllm), [on SGLang](../models/qwen4_exp.md#environment-grpo-on-sglang)).

**Async GRPO, full fine-tuning.** The vLLM rows ran on Qwen3-30B-A3B at 2 ranks and gpt-oss-20b at 4, the SGLang rows on
gpt-oss-20b at 2 and 4, and the dense rows on Qwen3-0.6B.

| Trainer shape | vLLM | SGLang |
|---|---|---|
| Plain FSDP2, dense | 1 and 2 ranks | - (a weight push and the re-init row ran, with no training loop) |
| `ep1`; `ep1` ZeRO-3 | ran | ran |
| `ep1` with `fsdp_shard_ep1_experts: false` | ran | - |
| EP=2, EP=4 | ran | ran |
| EP=2 as two groups, on one domain and on two simulated domains | ran | - |
| TP=2 | ran, also TP=2 × DP=2 | ran, gpt-oss included (its hand-sliced `sinks` are sent once from the gathered drain) |
| EP=2 + TP=2, EP=2 + ETP=2 | ran | ran |
| HSDP on two simulated domains | ran | - |
| Attention LoRA | `ep1`, EP=2, pure ETP=2, EP=2 + ETP=2 | `ep1`, EP=2 + ETP=2 |
| Native expert LoRA | EP=2, EP=4, EP=2 resume | EP=2, EP=4, EP=2 resume |
| Resume | EP=2, `ep1` LoRA | `ep1`, `ep1` LoRA |
| Prefetch | EP=2 at depth 1 and 2 | `ep1` at depth 1 |
| Two servers | EP=2 at prefetch depth 1; one rank at depth 1 and 2 | 2 ranks, no prefetch |
| R3 | `ep1`, EP=2, chunked, prefetch depth 1 | `ep1`, `ep1` LoRA, TP=2, `ep1` resume, chunked, prefetch depth 1 |
| R2 | EP=2 | EP=2 |
| A server at TP=2 | Qwen3-30B-A3B at `ep1` | Qwen3-30B-A3B at `ep1` |
| Trainer and server on two machines ([overlays](#servers-on-other-nodes-efa)) | Qwen3-30B-A3B at `ep1` | Qwen3-30B-A3B at `ep1` |

This table covers the other checkpoints, in async GRPO at 2 ranks:

| Checkpoint | vLLM | SGLang |
|---|---|---|
| Qwen3-30B-A3B | R2 and R3 at EP=2 | `ep1`, EP=2, each also with R3 |
| Qwen3.5-35B-A3B | R2 and R3 at EP=2 | R3 at EP=2 |
| Qwen3.6-35B-A3B | EP=2, TP=2, `ep1` attention LoRA, R2 and R3 at EP=2 | `ep1`, EP=2, `ep1` attention LoRA, R3 at EP=2 |
| GLM-4.7-Flash | `ep1`, EP=2, TP=2, each also with R3; R2 at EP=2 | `ep1`, EP=2, each also with R3 |
| LFM2-24B-A2B | `ep1`, EP=2, TP=2, each also with R3; R2 at EP=2 | `ep1`, EP=2, each also with R3 |
| Gemma 4 26B-A4B | `ep1`, EP=2, `ep1` attention LoRA | `ep1`, EP=2, `ep1` attention LoRA |
| Laguna-XS-2.1 | `ep1`, EP=2, R2 and R3 at EP=2 | refused |
| Ling-mini-2.0 | `ep1`, EP=2, R2 and R3 at EP=2 | R2 and R3 at EP=2 |
| Inkling-2-Small | on the 1.3.0 training image: attention and expert LoRA at EP=2 through adapter sync, 16 rounds each against `halo:vllm-0.34.0rc1.dev1133` at TP=2 ([Inkling 2](../models/inkling2.md#measured)) | refused |
| Qwen4-35B-A3B | on the 1.3.1 candidate, attention LoRA: `ep1`, also under a 64-token thinking budget; R2 and R3 at `ep1` and EP=2; the recipe on one trainer rank for 24 steps, under R2 and R3 for four steps each and under a 3,072-token reasoning cap for eight ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)) | on the 1.3.1 candidate, attention LoRA: `ep1`; the recipe on one trainer rank for four steps and a resume ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-sglang)) |

Online GRPO and SDPG ran on Qwen3-30B-A3B (`ep1`, EP=2, EP=2 × DP=2, EP=2 on two simulated domains, EP=2 + TP=2, EP=2 +
ETP=2, attention and expert LoRA) and Qwen3-0.6B (FSDP2, one rank, TP=2, TP=2 × DP=2, ZeRO-3, HSDP on two simulated
domains, LoRA). Online GRPO also ran on gpt-oss-20b, Qwen3.6-35B-A3B, Gemma 4 26B-A4B and Qwen4-35B-A3B at EP=2, and both ran on Qwen4's tiny composite ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)). Step-3.7 ran as a weight
push on a tiny hub-layout checkpoint and on the release, with no training loop, and on the release as one step of expert
LoRA at EP=4. The R2 and R3 rows show that capture and replay work;
[Trainer and engine noise](../training-methods/async-grpo/objective.md#trainer-and-engine-noise) covers what they change.

An SGLang server under its own expert parallelism (`SGLANG_TP=2 SGLANG_EXTRA_ARGS="--ep-size 2"`) takes the
sync for Qwen3 MoE. That does not work for gpt-oss, as measured on SGLang 0.5.17 (not re-run on 0.5.22).
gpt-oss fails at start under `--ep-size`, because its bf16 fused expert loader only narrows the TP dimension
and copies the global expert count into the local storage (`_load_w2`).

## Troubleshooting

This table covers server-side symptoms. Trainer-side weight-sync errors (group address, port bind, transport
mismatch, SGLang cuMem) have their own rows in
[Troubleshooting](../reference/troubleshooting.md#symptom--cause--fix).

| Symptom | Cause → fix |
|---|---|
| Every completion hangs after a trainer died mid-sync, with vLLM's `/health` still 200 and SGLang's hanging too | SIGKILL (`docker rm -f`) skipped the client's `atexit` resume, so the engine stays paused. The next trainer refuses it at startup (`is PAUSED`, or `paused or wedged` after a 60 s probe on SGLang, which has no pause route) → POST `/resume` (vLLM) or `/continue_generation` (SGLang), or restart it if that sync had already streamed part of the model. On vLLM, the update session unloads the model when it opens and `/resume` then takes the engine down, so restart it |
| A server dies mid-run and the trainer goes on for minutes | The timeouts of the rollouts and the sync run out first. If an engine was killed (`docker kill`, one server), the run raises 253–258 s after the fault and names the server, on either engine at `rollout_connection_timeout: 180`. If it was frozen (`docker pause`, SGLang at 2 ranks), the run raises after about 20 minutes → let it raise or stop the run, then restart the server |
| Group formation times out, "1/2 clients joined" | A bridge network hides the rendezvous port → `network_mode: host` on both containers |
| `POST /destroy_weights_update_group` and `POST /end_weight_update` answer `400` as a trainer connects (SGLang) | The join's clean-up asking for a group and session an earlier trainer may have left; the trainer logs `holds no weight-update group or update session` → nothing to do ([Streaming and quiesce](#streaming-and-quiesce)) |
| First sync takes minutes, `/health` unanswered | One-time NCCL group init per server; the engine pauses mid-update → wait |
| 400 on every rollout (vLLM) | A reasoning cap without a reasoning parser → set `VLLM_REASONING_PARSER`; otherwise rollouts return zero tokens and the run trains on all-masked batches |
| `… hold '<marker>' … and the server parsed no call` at the second round | Wrong tool parser, or vLLM `--tool-call-parser` without `--enable-auto-tool-choice` ([parsers](#running-it)) |
| Log-ratio drifts on SGLang while the server log stays clean | The MoE loaders skip unmapped expert names without a warning → a clean log proves nothing; the construction gates are the guard |
| `RoutedExperts: Failed` (vLLM log) | Layerwise-reload patch missing → expert syncs silently reverted; rebuild (`make build-vllm`) |
| `/init_weight_transfer_engine` answers 500 (`NCCL error: unhandled cuda error`) while `/health` is 200 | Re-init patch missing → a stranded communicator per connection; rebuild and recreate the container |
| After a refused adapter load or a failed weight-sync call, the next one answers 500 with the earlier call's error (vLLM at tensor-parallel size above 1, either tag) | vLLM's multiprocess executor raises at the first failed reply and leaves the later workers' replies queued. Until the server restarts, every later call that all workers answer (an adapter load, `/init_weight_transfer_engine`, `/pause`, `/update_weights`, the session open and close) reads those workers' replies to an earlier call, so a call only a later worker refuses can answer 200 → restart the server after a refused call. The trainer's error for a refused adapter load says so |
