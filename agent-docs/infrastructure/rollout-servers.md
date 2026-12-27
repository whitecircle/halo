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

`url` is required. Group ports are bound on the trainer host and must be unique across servers, which is enforced.
The defaults are inside Linux's ephemeral port range (32768–60999), so reserve them with
`net.ipv4.ip_local_reserved_ports` or pick ports outside that range. The config refuses any other key, a missing
`url`, a `group_port` outside 0–65535, and a non-default `rollout_server_url` alongside a non-empty list. The
trainer-side mechanics (prefetch and its staleness, sync cadence, trajectory length) are on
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

If a request omits a sampling field, both engines fill it from the model's `generation_config.json`
(vLLM `--generation-config auto`, SGLang `--sampling-defaults model`), so every request sets `top_k`,
`min_p` and `repetition_penalty` explicitly. This means a model default such as Qwen3.6's `top_k: 20`
never filters the distribution that the trainer scores. Async GRPO and its evals send
`rollout_top_k`, `rollout_min_p` and `rollout_repetition_penalty`, and online GRPO sends TRL's own.
SGLang refuses a `top_k` of `0`.

Use vLLM unless a run needs SGLang specifically.

## Weight sync

Both engines receive the **full model** on every sync, including a merged LoRA, unless a LoRA run serves
its adapter separately ([Adapter sync](#adapter-sync)). There is no delta path, so a bf16 sync of
gpt-oss-20b moves 41.8 GB. Reassembling the sharded weights is a collective that every rank joins.

One rank, the **forwarding rank** (global main, or TP rank 0 under TP), owns the clients and sends. If it fails there,
the failure is recorded and the rank stays in every remaining collective, so the whole world raises together at the
end of the sync, naming the failing rank and its cause. The recorded failures are an engine 500, a refused tensor, a
host OOM on the snapshot, and a failed receive while the rank holds earlier experts, which it then drops. With nothing
to drop, the rank holds no more than its peers do, so a failed receive raises there at once and the peers wait for the
NCCL watchdog, as under any collective a rank never enters.

The gather **reshards the FSDP2 modules first**, because a forward leaves transient unsharded parameters
registered while the optimizer steps the shards, and reading those parameters would send a policy one step
behind. In a LoRA run, it folds each adapter into its base weight out of place as it sends it, one tensor's
temporaries at a time ([PEFT](../optimization/peft.md#weight-sync-to-the-rollout-server-in-online-rl)).

### Group rendezvous

Each client hosts its group's rendezvous on the trainer: a TCP store on `group_port` that the engine's
workers dial at the advertised group address to fetch the NCCL bootstrap. The store takes
unauthenticated connections until the client closes its communicator. vLLM's workers unpickle what
they read from it, so a host that reaches the port while a group forms can run code in the server.
SGLang's c10d reads raw bytes under the same trust assumption. **The group port must be reachable
only by trusted hosts.**

The store listens on the advertised address alone. That address is `group_host` / `VLLM_GROUP_HOST` /
`SGLANG_GROUP_HOST` when set, otherwise loopback when this host binds the server's address itself, otherwise this
host's address on the route to the server, the interface the kernel would send from. A server no route reaches is
refused. A name is resolved once to IPv4, and the engine is sent that address. An address this host cannot bind, such
as a NAT or port-mapped address, raises before the engine is asked to join. So do `0.0.0.0`, a name that resolves to
loopback for a remote server, and a name with no IPv4 address, as IPv6 is unsupported.

The client binds the listener on `group_port` before the join request and passes it to torch's `TCPStore` as
`master_listen_fd`. At `0` the kernel picks the port, and the engine is sent that one. If another socket already holds
the port, the client fails with `Could not bind the weight-transfer group port`, and no server is left waiting on a
group that cannot form.

`HALO_WEIGHT_SYNC_BIND_ALL=1` makes the store listen on every interface and advertise the configured
address unresolved, for a trainer the server reaches through NAT or a port mapping. The mapping must
keep the port, and the trainer must be able to reach its own advertised address, because the store's
own client dials it.

### Streaming and quiesce

The push is **streamed**: an update is a sequence of declared chunks inside one quiesce. On vLLM the calls
are `/start_weight_update`, N × `/update_weights` and `/finish_weight_update`, which closes the
layerwise-reload phase. On SGLang they are N × `/update_weights_from_distributed` inside a
`/begin_weight_update` … `/end_weight_update` session, between `/pause_generation` and
`/continue_generation`.

The forwarding rank stages one chunk at a time on its sync GPU, never the whole model (about 800 GB at
400B). It keeps packed, double-buffered buffers on vLLM and typed chunks on SGLang, each the size of its
chunk. A chunk is cut before `HALO_WEIGHT_SYNC_CHUNK_MB` (1 GiB) is exceeded, and a larger tensor goes
alone. Staging a chunk in pinned host memory instead makes it cross PCIe twice before the NIC sees it, which
gave 19–24 GB/s against 53–80 GB/s staged on the device. Both rates are from 8× B300 nodes over EFA, the
vLLM one measured on vLLM 0.26.0 and the SGLang one measured on SGLang 0.5.17.

The sync's expert gather delivers each layer to the forwarding rank alone, over the EP group's ring. It SUM-reduces
byte windows (`gather_cat_to_rank`), so the result is bit exact and every other rank holds one window instead of an
assembled layer. A ring reduce moves about as many bytes per link as an all-gather, but it saves the assembly on peers
and the repeat in other EP groups, and it overlaps with the send. Under deferred DP, the EP groups that do not hold the
forwarding rank join no expert collective, but expert-TP shards still gather across their group. The gather for layer
k+1 is issued on a side stream before layer k is forwarded (`HALO_WEIGHT_SYNC_GATHER_AHEAD`, 1 by default, 0 for
strictly in turn), in the same collective order on every rank. Each layer ahead keeps one more assembled layer on the
forwarding GPU. Gathered checkpoint saves keep the all-rank gather.

The forwarding rank's peak during a sync is the assembled EP layer being sent (about 13 GB for one 397B layer, and the
same again for the layer issued ahead), plus the snapshot of the chunk being sent and the engine path's staged copy of
it, each the size of that chunk. The staged copy is SGLang's arena, grown to the largest chunk, or vLLM's packed
buffers. At 397B with the default one layer ahead, the peak is 12.9 + 12.9 + 8.6 + 8.6 GB, calculated from the fused
bank's 8.6 GB, and 12.9 GB less at `HALO_WEIGHT_SYNC_GATHER_AHEAD=0`. vLLM stages a whole chunk before broadcasting it,
so a single server also holds one chunk's packed copy. Lower `HALO_WEIGHT_SYNC_CHUNK_MB` to bound it. Staging happens
once per chunk, and every server's client broadcasts from that one read-only buffer, in both `per_server` and
`single_group`, so the figure does not grow with the number of servers (`halo/weight_sync/staging.py`). A family whose
hub split is a reverse converter (Step-3.7) also holds the split copies beside the layer.

With several servers (`rollout_server_configs`), one snapshot per parameter is shared and released once every server
has it. Under `per_server`, each chunk is sent to every server on concurrent threads, each server over a group of
its own. The threads share the forwarding rank's GPU, NICs and process, so the fan-out takes the sum of the
per-server times: two servers each push at half of one server's rate. `rollout_sync_topology: single_group` sends
each chunk once ([below](#one-group-over-every-server)), and `auto` picks it for a homogeneous fleet.

The quiesce spans the streaming, from the first full chunk until the last one lands, so a server stops serving
for as long as the gather runs (minutes at 397B). Every push pauses all servers together
([single vs multi-server](../training-methods/async-grpo/setup.md#multiple-servers-and-prefetch)).

- **vLLM** is paused with `/pause?mode=keep`, so in-flight generations (the prefetched rounds) freeze
  and resume under the new weights, and the sampling-logprob IS ratio corrects that staleness. The
  pause's default `clear_cache=True` preempts the running requests, so they recompute their KV under
  the new weights when they resume. vLLM's default `abort` would return every in-flight request as a
  fragment with an ordinary stop reason.
- **SGLang** is paused with `{"mode": "retract"}`, so in-flight requests return to its queue with the
  tokens they hold and resume with their KV rebuilt under the new weights. The post-update cache flush
  skips that queue while it is paused. `abort` would drop the requests, and re-issuing them from
  scratch favors short turns (the ones that finished before the push): on Qwen3-0.6B, one push per
  round left the mean completion 5% shorter. A turn the engine aborts for any other reason is re-issued
  ([Engine aborts](../training-methods/async-grpo/episodes.md#engine-aborts)).

The paused window is not charged to either the episode or the request. Every rank credits the push to the
`episode_timeout` of its in-flight episodes and, through the Ray actors' clock, to the `request_timeout` of
their requests. `async/requests_expired_in_sync` counts how many requests timed out despite this.

A chunk cannot be replayed. If a server fails before any chunk lands, such as an engine restarted between syncs, it is
recovered by reconnecting and re-flushing. If it fails after a chunk lands, it is left with neither the old policy nor
the new. On SGLang, a `partially updated` reply means its loader wrote part of the chunk (the first one included). On
vLLM, the layerwise reload materializes any layer straddling the boundary from uninitialized storage. If closing the
update fails, every chunk is loaded but none is finished. The abort therefore leaves that engine **paused** and refuses
every later sync on that client. The raise names the server's reply and says `left PAUSED`. Restart the container.

If the first chunk to a vLLM server fails, the server is left the same way, without a reconnect. Opening the session
unloaded the model and the failed chunk ended the session, so the close that would restore the model is refused, and
the raise says it holds `no model`. If a resume fails after a good push, it is retried three times and then raises
naming the server, because otherwise every rollout would queue until its request timeout.

`HALO_WEIGHT_SYNC_FORMATION_TIMEOUT_SECONDS` (120 s) bounds the formation of one group, which is the engine's join
and the trainer's rendezvous. It does not reach the SGLang process group, where the watchdog uses the chunk
deadline. Each chunk runs under one 600 s deadline on both engines (`HALO_NCCL_SYNC_TIMEOUT_SECONDS`), which covers
the update request that declares it and the drain of its sends. If a chunk fails, the stream is drained under a 30 s
deadline, and if that expires the group is aborted instead of parking the trainer.

The send runs on its own thread, waited on together with the declare, because NCCL has no deadline of its own and can
hold it in the host. An SGLang group creates its communicator inside its first broadcast, and waits there for the
engine's half. The engine's refusal of the chunk is still read. If the send is still running 5 s after the engine
refused the chunk or its call failed, or after the deadline, it is aborted with the trainer's half of the group. The
raise then says the broadcast `was still running`, beside the engine's reply or the call's error. With no answer from
the engine it lists the causes ([NCCL transport](#nccl-transport-sglang)) and says to restart a server that stays
paused, because an engine held in the same NCCL call does not take a resume either.

Until rank 0 reaches the push's verdict, the other ranks wait in their next collective. With the defaults, an engine that never answers a first chunk holds them for up to about 23 minutes on SGLang and 21 on vLLM. On SGLang that is the chunk deadline, then the abort and drain, then the reconnect's bounded close and layout read. On vLLM it is the deadline and the close, after which it is not reconnected. An engine that answers the reconnect while the replay waits out a second deadline holds them for up to about 27 minutes on SGLang. All of these are under the 30-minute `DIST_NCCL_TIMEOUT_MINUTES`, so keep the watchdog above them when you raise `HALO_NCCL_SYNC_TIMEOUT_SECONDS`.

Closing an SGLang group is bounded the same way. A server that does not answer `/health` is aborted outright. If a
destroy is still blocked after 30 s, as under a wedged engine that never enters its half, it is aborted too, so that
the failure that brought the close raises. An abort runs on its own thread, so the close returns after 30 s even when
torch's abort does not, as that abort waits on a communicator that another thread may be destroying. A group left
that way is not released.

SGLang's `/health` generates through the scheduler, so the client calls it before the destroy can hold the scheduler
for longer than the 20 s the server allows a step. It waits for a server on `/v1/models`, which a pause does not block
and which answers before the warm-up generate. Then it waits through `/health`'s 503s until that generate finishes,
because its first forward can exceed the 60 s generation probe on a cold kernel cache.

An SGLang join first destroys the group and closes the update session a dead trainer may have left. If the server holds
neither, it answers both with a `400` (`The group to be destroyed does not exist.`, `no weight-update session is open`),
which the client logs as nothing to clear. Any other answer stops the join with the server's reply, because the server
would refuse the join under that name or the next update's `/begin_weight_update`. Restart that server. A teardown the
server refuses (SGLang's group destroy, vLLM's `/shutdown_weight_transfer_engine`) is logged with its reply and raises
nothing, as teardown runs on a path that is already failing or ending. SGLang drops the group's name before its destroy
runs, so the next join's clean-up reads it as nothing to clear, and a join the server then refuses fails with its reply.

vLLM unloads the model when an update session opens, and a failed chunk ends the session with it, so the client reads
`instance_id` from `/server_info` before opening each session. If the server restarts between syncs, the client
reconnects and re-sends rather than opening a session on an engine with no group. A session that no close can end leaves
the server paused, and it needs to be restarted.

Both clients send from their own CUDA streams and allocate their buffers on the caller's stream, which
is recorded for the send stream, so a reconnect does not strand allocator pools. Set
`HALO_WEIGHT_SYNC_MEM_LOG=1` to get a `[mem rankNN] weight-sync pre/post` line per rank bracketing each
sync. If `reserved` is much higher than `peak_alloc` on the forwarding rank, allocator pools are being
stranded ([Debugging](../reference/debugging.md#3-gpu-memory-profiling)).

### One group over every server

With `rollout_sync_topology: single_group`, the trainer (rank 0) and every server's workers form one NCCL group,
so each chunk is broadcast once. This belongs to environmental GRPO, which drives several servers, while online
GRPO talks to one server and has no such field. Both engines take the join's `rank_offset` and `world_size` as
given, so no engine patch is involved. SGLang ranks a worker `rank_offset + tp_rank` and vLLM
`rank_offset + dp_index * (TP * PP) + rank_in_dp`, with each server taking the next block after the one before it.

- **GPU visibility.** Servers on one host communicate over NCCL peer-to-peer, which requires every peer's GPU to be
  visible to each server process. Mount all GPUs into each server and select with `CUDA_VISIBLE_DEVICES`, as the compose
  files do. If each server only sees its own GPU (one GPU per container or pod), the first push fails with
  `invalid device ordinal`, so keep those servers on `per_server`.
- **Layout.** Servers are ordered by their entry's `node` label (default: the URL host), with config order kept within a
  node. This makes each node's servers one contiguous rank block, so a ring over the group crosses each node's links
  once. Two labels that resolve to the same address raise, including an IP and a DNS name of one node, so give both the
  same `node`. Neither engine reports its host, so the placement relies on the label, and a server whose TP spans nodes
  cannot be placed.
- **`auto` resolves.** With `rollout_sync_topology: auto`, the pool uses `single_group` for two or more servers whose
  `/server_info` report one served model and one value of every flag `verify_group_servers` compares. A single server
  gets `per_server`, and so does any fleet that does not qualify: a mixed fleet, a server that does not answer, a
  pipeline-parallel server, local servers beside remote ones with no `group_host`, a node split across labels, a
  per-entry `group_port` or differing `group_host` values. The pool reads the servers when it forms the groups
  (`resolve_sync_topology`, `halo/weight_sync/group_eligibility.py`), logs `Weight-sync topology <name>: <why>` once,
  and never overrides an explicit `single_group` or `per_server`. `auto` refuses a `node` label, which only orders one
  group. A restart re-forms the topology it resolved and does not read it again.
- **Config.** The group has one rendezvous on `rollout_group_port` and one `group_host`. A per-entry `group_port`,
  differing `group_host` values and a `node` label under `per_server` raise at config build and again at pool build,
  from one validator (`validate_sync_topology`). With some servers on this host and others remote, the one advertised
  address is either loopback, which the remote ones cannot dial, or the external NIC, where firewalls drop the local
  ones' hairpin traffic. Formation refuses that mix unless `group_host` is set. `verify_group_servers` (startup
  preflight) refuses servers that serve different models or disagree on any launch flag `/server_info` reports (dtype,
  quantization, MoE backend, parsers, strict tool calling, routing capture, `torch.compile`), and a server that does not
  answer for them. A flag a server does not report is not compared. The image identity is checked per server when its
  engine world is read. SGLang with `--pp-size > 1` is refused at formation, because its stages would all rank
  `rank_offset + tp_rank`, but `per_server` is not affected.
- **Formation.** Every server's join RPC and the trainer's half start together, because vLLM's join blocks until the
  whole group has arrived and SGLang's first collective needs every rank. The first failure destroys every engine's half
  and raises, naming the server. The group name carries a generation (`weight_update_group_g{n}`). An SGLang join clears
  a dead trainer's group under the group's name. It does the same under the per-server name on a client's first join,
  and later only if it formed that name. A vLLM server whose `instance_id` cannot be read refuses formation, because its
  restart could not be told from a live group.
- **A sync.** Each server is probed (vLLM's `instance_id`), and then all are paused, with their sessions opened
  together. The log shows each server's pause and how long the first chunk waited on the slowest. SGLang then takes a
  membership probe, an empty declare that a server holding the group answers as a no-op. Each chunk is declared on every
  server and sent once, paced by the slowest server, and new weights go live on each server at its own close.
- **A re-form.** If either check finds a server that restarted, Halo re-forms the group once, with every server paused,
  and replays the sync. On a second miss it closes the sessions, resumes every server and raises. The re-form reads the
  layout and launch again only of the servers that lost the group, because a server that kept its group is still the
  engine it formed with, and a scheduler parked behind the lost member's destroy would stall the read. It aborts the
  trainer's half before any server destroys its own, because a lost member never enters a graceful destroy. The wait is
  bounded and logs its expiry, but a survivor that stays parked is not freed by it. An SGLang join whose session close
  gets no answer in 30 s raises naming the server, which then needs a restart.
- **Bounded waits.** Every bounded wait of a re-form or teardown (a layout read, a group destroy, an abort, a session
  close) logs its server, purpose and bound once when it starts, and once more when the bound expires. A wait expires
  when its call is still running after the join or ended in a request timeout. A survivor's destroy during a re-form is
  waited out to its bound, because SGLang has no route to abort a server's half. Its scheduler runs
  `destroy_process_group` on the old group inline and serves no other request until that returns, about 60 s after a
  peer died, so an SGLang re-form after a server restart takes about 60 s. An SGLang release stops the rendezvous
  socket from listening, so a destroy or abort left parked does not hold the group port, though it keeps the store
  alive through its group.
- **A failure after the first declare is global.** If a server refuses its declare after the peers have accepted theirs,
  the peers are left parked in a receive no trainer-side call frees. The group therefore aborts the trainer's half,
  marks every server unusable and leaves it paused, and raises `RESTART the … servers:` with the failed one first. The
  pause stays until all servers are restarted, and chunk 0 is not replayed. A close that fails on one server also leaves
  every server paused, because the group cannot sync that one alone, and the raise names its reply and every server to
  restart. A resume that fails after a good push is retried three times, per server.
- **Not covered.** SGLang `single_group` rests on the membership probe
  (`trainers/grpo/test_sglang_membership_probe.py`), since an engine-side bounded receive, a dedicated SGLang
  membership route and the engines' reporting of host and NCCL environment would need image changes. No gain over
  `per_server` is measured. The GPU rows of `test_single_group_sync.py` and `test_sync_topology_auto.py` run 1, 2, 4
  and 8 servers per engine, cross-node and in colocated containers. The `single_group` row bounds the second push of a
  group, after process and communicator warm-up, and reports the first beside it. The bound on the transfer (the push
  less a one-tensor push's fixed cost) is 1.5× one server's, and the bound on the fixed cost is 20 ms per extra server.

### Adapter sync

`rollout_adapter_sync: true` serves a LoRA policy as an adapter next to the frozen base rather than folded into the
weights. SGLang takes each version in the request body or from `rollout_adapter_dir`, a directory the trainer and every
server mount at the same path. vLLM requires `rollout_adapter_dir` and serves adapters only for Inkling-2-Small and
Inkling-2-Mini (`adapter_sync_backends` on the family spec).

- **First sync.** The base goes out as above with adapters left out (`fold_adapters=False`), and the adapter is then
  loaded. A restarted trainer first retires the `halo-adapter-*` versions its predecessor left on the engines. It
  removes every `halo-adapter-*` directory under `rollout_adapter_dir`, including those of versions no engine lists
  any more (a server restarted since, or an eviction), and the `.halo-adapter-*` stage of a write that a killed
  trainer cut short. The servers and the directory therefore belong to one run at a time. If a second live run shares
  the servers, its versions are unloaded, and if it shares the directory, its version directories are removed,
  including a version it is writing. Adapters and directories under other names are someone else's and stay, including
  `halo-adapters-*`, because the dash is part of the prefix.
- **Each later sync.** The adapter is gathered whole on the forwarding rank, where B is multiplied by
  `lora_alpha / r` (or `/ sqrt(r)` under rsLoRA) in fp32 and rounded to bf16 once. It is then loaded under a new
  name with `lora_alpha = r`, so the engine's own scaling is exactly 1. The sync does not open a pause or a session,
  so rounds in flight keep running.
- **Transport.** SGLang takes `/load_lora_adapter_from_tensors` with a plain pickle inline in the JSON body, one copy
  per tensor parallel rank. The route's own `ForkingPickler` form hands CPU tensors over by file descriptor and CUDA
  tensors by IPC handle, so it only works on one host. A per-version directory needs the same mount in the trainer and
  in every engine, and so cannot be used where containers forbid bind mounts. A path load of a 7 to 27 MB adapter took
  0.03 to 0.04 s on Qwen3.5-35B-A3B. With `rollout_adapter_dir` set, rank 0 writes each version there as a PEFT
  directory, readable by every user (staged beside it as `.<version>.<random>`, then renamed), and the servers load it
  by path: `/load_lora_adapter` on SGLang, `/v1/load_lora_adapter` on vLLM. The vLLM route needs
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, so the preflight refuses a vLLM server that reports the variable off, whose
  load route would answer 404. A version's directory is removed when the version leaves the servers: at its retirement,
  when a load fails on any server, and at the first sync of a `train()` (**First sync**). When a server refuses a load,
  the error names `rollout_adapter_dir` and the mount beside the engine's answer.
- **Selection.** Every episode leases the newest version for its entire duration. Its requests send
  `model: <model_name>:<version>` on SGLang and `model: <version>` on vLLM, so a multi-turn episode and a prefetched
  round keep the version they started with. If no version is published, the request raises, because the engine would
  otherwise serve the base. The `isr_engine_reference` re-score names the newest version the same way.
- **Base no push carries.** A family with `weight_sync_refusal` set is never pushed. It runs only on a backend listed in its spec's `adapter_sync_backends`. On vLLM, Small supports attention LoRA with or without expert LoRA over its frozen NVFP4/MXFP8 experts. Mini supports attention LoRA only. Every server must serve the trainer's launch base from the start, by the match under **Restart**. The preflight skips its quantization and MoE-runner checks, and the trainer forms no weight-sync group. A server serving a different base fails the sync.
- **Retirement.** After each load, the ranks combine the versions their episodes still hold, and rank 0 unloads the
  rest. An episode cancelled at its deadline can outlive its lease, and SGLang's unload then waits for its request.
  On SGLang, unloading frees the adapter's slot and its host copy. GPU memory stays flat, since the adapter pool is
  allocated at launch (86,103 MiB through ten load and unload cycles of Qwen3-0.6B on SGLang 0.5.22). vLLM's
  `/v1/unload_lora_adapter` only drops the name in the API server, and the workers keep the adapter until
  `--max-cpu-loras` evicts it. SGLang loads an unregistered name back from its recorded path when a request names
  it, which is how an adapter evicted past `--max-loaded-loras` returns. Upstream 0.5.22 also does this for an
  explicitly unloaded adapter and serves it again. Halo's image forgets the name on an explicit unload
  (`lora_unload_forgets_name` on `/server_info`), so such a request answers 400 "never been loaded". On either
  image, a retired version has no directory to load from, and a tensors-route version has no path.
- **Restart.** Every step that is not a sync probes each server's `/v1/models`, retrying a refused connection for about
  a second and logging once per outage. A server that lacks the newest version has restarted. An episode is routed only
  to servers that hold the version it leased: one that lacks it is skipped, and one that answers "not loaded" is
  excluded for that version and the episode replayed on another. A restarted server that launched with the trainer's
  base loads the newest version at once, with no base push. It matches when all of these hold: its served model name
  equals the `model_name` its requests name; its model path names the same hub-cache snapshot (repo and commit) as the
  trainer's hub id resolved through its cache at the commit the trainer loaded, or the same real path; a reported
  `revision` equals that commit; and the run did not grow the vocabulary. SGLang reports the name and path on
  `/server_info` as `served_model_name` and `model_path`, while vLLM reports the name on `/v1/models` and the path as
  `model_config.model` on `/server_info`. A hub model needs `--revision <commit>` on the engine for the match, and an
  engine without it takes the full push. Any other restarted server stays out of routing until the next sync pushes the
  base and the adapter again. Its weight-sync client reconnects first, because its old communicator has no peer and a
  push into it would wait out the broadcast deadline. The old client is dropped without a destroy, probe or request to
  the vanished peer. That base push retires a predecessor's versions and directories as the first sync does, but spares
  this run's. A server that kept its adapters keeps each version an episode still leases until the first sync after the
  episode ends. Under `single_group`, the group re-forms itself. A server that is down at a sync fails the sync with the
  server named.
- **Launch flags.** Setting `SGLANG_LORA_MAX_RANK` turns on the compose flags ([variables](#sglang)). On vLLM, the server needs `--enable-lora`, `--max-lora-rank` of at least `lora_r`, `--max-loras` of at least 2, `--max-cpu-loras` of at least `prefetch_depth` + 2 and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` (set in the Inkling 2 image). The startup preflight refuses a server whose rank, module list or loaded limit is too small for the run (`prefetch_depth` + 2 versions are live at once). It also refuses an SGLang server with a quantized base, data-parallel replicas or speculative decoding. A vLLM server may have all three. It serves Inkling 2's quantized release as the base. With replicas, pass `--api-server-count 1`: one API server loads an adapter on every replica, and vLLM's default of one per replica refuses to start beside runtime adapter loading. The draft runs without the adapter, but under vLLM's default `rejection_sample_method` the target checks every drafted token, so the rollouts stay correct and only the speedup depends on how far the adapter has moved the model. The module check is for SGLang only, because its engine drops a module outside `--lora-target-modules` without a trace. SGLang answers a load past `--max-loaded-loras` with success and unloads its least recently used adapter. An adapter loaded by tensors cannot come back after that: its requests answer 400 "Failed to implicitly load", which no route reads as a missing adapter. The preflight therefore also counts every adapter an SGLang server lists under a name outside `halo-adapter-*` against the limit. One loaded after the preflight is not counted. vLLM lists every registered adapter, but `--max-cpu-loras` sizes a cache it refills from an adapter's directory, so adapters registered there are not counted.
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

- **Cost.** On Qwen3.5-35B-A3B, SGLang 0.5.22 decoded 2.6% slower with `--enable-lora` and no adapter than a warm
  base, and 3.0 to 4.6% slower with an adapter selected. vLLM missed the 5% bar, so it only serves an adapter where
  no merged push exists (Inkling-2-Small and Inkling-2-Mini).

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

Router bias-update balancing is refused by every weight sync. `tests/gpu/trainers/grpo/test_adapter_sync_e2e.py` runs
the SGLang path on the pinned 0.5.22 with Qwen3-0.6B, on a server that already holds someone else's adapter and a dead
trainer's version. Over four runs, the served adapter's mean log-probs were 0.0001 to 0.0007 nats from the trainer's,
the served base was 0.03 from the trainer's base, and a merged push was 0.0004 to 0.04 from the served adapter.

To export a saved adapter offline in the same form, use `export_engine_adapter.py`. It writes the version directory that
a sync would publish for it and refuses what the engine cannot serve
([Scripts](../reference/scripts-reference.md#post-training-scripts)).

### Served weights stay in checkpoint layout

The sync writes bf16 checkpoint-layout tensors into the server's parameter storage in place, so any
load-time transformation of that storage silently corrupts every later update. On vLLM, the
auto-selected Blackwell MoE backends (`FLASHINFER_TRTLLM` / `CUTLASS`) repack expert weights, so
`--moe-backend triton` is **required** for MoE RL. On SGLang, the `triton` runner loads bf16 unpacked,
but the `flashinfer_trtllm*`, aiter and quantized runners repack after the load, and an update into
them is not validated.

The same rule excludes quantized serving, unless the run declares `rollout_weight_precision: fp8_block` ([FP8 rollouts](#fp8-rollouts)), and the [startup preflight](#startup-preflight) refuses a quantized server under a bf16 run. For gpt-oss, use the **BF16** checkpoint, not the stock MXFP4 `openai/gpt-oss-20b`. The stock checkpoint's expert loader silently drops every synced bf16 expert weight while the biases load, and the only symptom is a slow log-ratio drift. [Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang) covers the checkpoint layout and expert un-fusing.

### FP8 rollouts

`rollout_weight_precision: fp8_block` (online GRPO on vLLM, environmental GRPO on either engine) pushes the text
decoder's attention and MLP projections, shared and routed experts included, as DeepSeek-style block FP8. Each 128x128
block is float8_e4m3fn values plus one fp32 power-of-two `weight_scale_inv` (zero padding at an edge). The trainer stays
bf16. The quantizer (`halo/kernels/lowp/block_fp8.py`) runs on the sync GPU after the PEFT fold and the expert gather,
and a fused expert bank goes out split per expert, the layout vLLM's FP8 expert loader reads. Routers and gates,
linear-attention (GDN, Mamba) blocks, embeddings, the head, norms, vision towers and MTP heads stay bf16. The only
validated family is Qwen3.5 MoE, which a GPU row covered, and Qwen3.6 ships under its types. Only the model types its
spec names are taken (`MoEFamilySpec.fp8_rollout_refusal`), so a composite that wraps its text tower in other towers is
refused too. Every other family, dense ones included, is refused at startup with its reason, as are adapter sync and
QLoRA.

Serve a checkpoint written by the same plan:

```bash
python scripts/before_training/export_block_fp8.py --input_dir <bf16 checkpoint> --output_dir <fp8 checkpoint>
```

It writes the same tensors the push sends (name, dtype, shape, bytes) and a `quantization_config` (`fp8`, `dynamic`
activations, block `[128, 128]`) that lists every bf16 linear in `modules_to_not_convert` by exact module path, since
vLLM matches that list by exact path. Launch the server on it with `--moe-backend triton`, which keeps the TRITON FP8
MoE backend and the checkpoint layout (no repack). A weight and its scale travel in one chunk (a co-load group keyed
on the fp8 dtype), because vLLM's layerwise reload re-derives a layer's kernel tensors once both have landed.

The [startup preflight](#startup-preflight) checks that the server's weight format matches the run's precision. It
only reads the quantization method (`fp8`), not the block size or activation scheme, which come from the served
checkpoint's `config.json` and are not verified by the trainer. A pushed policy served from a bf16 checkpoint booted
with online `--quantization fp8` also reports `fp8`, so serve the exported checkpoint. vLLM reports the format it
resolved from the checkpoint. SGLang reports its `--quantization` argument on `/server_info`, which the checkpoint's
own `quantization_config` fills for a few architectures only. When it is not set, the client reads that config from
the checkpoint at the server's `model_path`, either from that directory or from the same hub snapshot in the
trainer's own cache, as the compose file's same-path mounts allow. If the trainer cannot read it, a bf16 run passes
unchecked, but an `fp8_block` run is refused until the server is launched with `--quantization fp8`
(`SGLANG_EXTRA_ARGS`), which keeps the checkpoint's block layout.

On Qwen3.5-35B-A3B (vLLM 0.32.0, triton MoE), pushing the quantized weights in place is bit-exact against a
fresh boot of the same checkpoint. Against the trainer's bf16 log-probs the mean per-position gap grows from 0.042 to
0.064 nats on prompts (p99 0.38 to 0.56), so the first-push parity probe's bound is 1.5 nats for `fp8_block` against 1
([First-push parity probe](#first-push-parity-probe)). The larger trainer-versus-engine gap is absorbed by the
importance-sampling correction or score centering
([Trainer and engine noise](../training-methods/async-grpo/objective.md#trainer-and-engine-noise)).

The fp8 push is slower than bf16 on every topology measured, because the experts are sent per expert (about 62,500
weights and scales for Qwen3.5-35B-A3B against 1,026 tensors, 80 of which are fused expert banks) and the engine's
loader runs once per tensor. With one vLLM server (ep2 trainer), the push takes 4.3 s against 1.4 s for bf16. In the
timed push, which takes 5.9 s against 1.7 s, the engine's loader takes 3.0 s against 0.9 s, about 33 microseconds more
per tensor over 62,546 tensors. The bank-level quantization takes 0.4 s. It is a single batched call per bank, split
into a few slices for a very large bank, and the client gets the experts as views of its result. The rest is the
trainer's per-tensor staging and emit.

With two TP1 servers on another node over EFA (ep8 trainer), the push takes 7.84 s against 2.24 s on SGLang under
`single_group` and 5.64 s against 2.68 s on vLLM per server. The whole step grows from 33.5 to 39.7 s on SGLang (+19%)
and from 33.5 to 35.9 s on vLLM (+7%). TRL's `step_time`
[does not include the push](../training-methods/async-grpo/monitoring.md#step-timings). At these rates, halving the
bytes on the wire does not make up for the per-tensor loading. `fp8_block` saves engine memory, so you can fit a
larger model on fewer engine GPUs, and it speeds up memory-bound decode on SGLang.

SGLang takes the same push when the server runs with `SGLANG_ENABLE_JIT_DEEPGEMM=0` and, as always,
`--moe-runner-backend triton`. Export the variable before `docker compose up`, because the SGLang compose file only
passes it through when it is set. Pushed weights then match a fresh boot of the exported checkpoint bit for bit, and the
gap to the bf16 trainer matches vLLM's (mean 0.063 nats, p99 0.57). With DeepGEMM enabled, SGLang requantizes a
block-FP8 checkpoint's dense scales to UE8M0 at boot. The first chunk carrying dense fp8 weights and scales then fails
inside `load_weights` with an empty message, and the server answers "partially updated" and stays paused. `/server_info`
lists the resolved server arguments and the launch command, not the environment, so the preflight cannot read the
variable. The client appends the remedy to a chunk failure that carries that answer (`CHUNK_FAILURE_REMEDIES`), per
server and under `single_group`.

Decode is flat on vLLM (-0.9% on one server). On SGLang with the triton runner and DeepGEMM off, decode is 26%
faster at 256 x 1,024 on one B300, and rollouts on the two-server EFA run above took 7.34 s against 8.26 s for
bf16 (-11%).

### vLLM server patches

The release image applies six runtime patches through `sitecustomize` in the API server and every engine-core
worker (`docker/vllm/patches/`), and the build asserts every one. The Inkling 2 tag applies five, all but the split
top-p guard:

- **Layerwise reload** (`vllm_layerwise_reload_patch.py`). vLLM's reload moves each layer to the meta device
  and wraps its `weight_loader`s, so model code that writes with a direct `param.copy_()` (gpt-oss experts and
  attention `sinks`) has no effect. The reload then re-registers the saved tensors, so every sync reverts those
  weights while `/update_weights` still returns `200 OK`. The patch excludes them from the reload
  (`SKIP_LAYER_NAMES`: `RoutedExperts` / `FusedMoE`, `OAIAttention`, and `Gemma4Router`, whose partial load
  would materialize an uninitialized buffer), checked against the installed vLLM's classes through the MRO.
  Without the patch, the server logs `RoutedExperts: Failed to load weights` per expert layer per sync, and
  `sampling/logratio_mean` drifts negative (`YaRNScalingRotaryEmbedding: Failed to load weights` is benign). Do
  not override `PYTHONPATH` at `docker run`, because dropping `/opt/nccl_compat` kills weight-transfer init
  (`No module named 'halo'`).
- **Weight-transfer re-init** (`vllm_weight_transfer_reinit_patch.py`) destroys the previous NCCL
  communicator before `/init_weight_transfer_engine` builds the next one. Stock 0.32.0 drops it
  without destroying it, so each trainer connection leaks a communicator holding device memory on
  every engine-core worker, until `ncclCommInitRank` fails while `/health` still answers `200`. The
  trainer aborts its own half on `close_communicator()`. On SGLang, the client also asks the engine
  to destroy the group (`/destroy_weights_update_group`) and clears a stale registration at every
  join. `tests/gpu/trainers/grpo/test_weight_transfer_reinit.py` cycles both backends.
- **Two thinking-budget patches** (`vllm_reasoning_forced_end_patch.py`,
  `vllm_thinking_budget_completion_patch.py`) let the gpt-oss parser force its whole move into the final
  channel when the analysis channel overruns its budget, on Model Runner V2's budget
  ([GPT-OSS](../models/gpt-oss.md#serving-for-grpo-vllm)).
- **Split top-p guard** (`vllm_topp_split_guard_patch.py`) adds the monolithic kernel's logit-space
  no-mask check to the split top-p pipeline vLLM runs for the top-k-off rows of a batch of at most 64.
  Without it a budget cut (the forced token's logit is 1e9) at `rollout_top_p < 1` masks the whole row,
  and the engine samples token 0 and reports a NaN log-prob. It ships on `halo:vllm-0.32.0` alone, because the Inkling 2
  build's pipeline keeps the forced token, which that tag's build asserts.
- **Image identity** (`vllm_image_identity_patch.py`) lists the engine build and these patches as `VLLM_HALO_PATCHES`
  on `/server_info` (`<vllm.__version__>|<patch>,<patch>,...`), where the trainer refuses a server without it, or
  with a build other than the one its family's tag pins ([Startup preflight](#startup-preflight)). It lands only
  where `sitecustomize` ran, so a `PYTHONPATH` override loses it with the patches.

Python only imports the first `sitecustomize` on the path, so Halo's runs the next one on `sys.path` once its hook is
in. Modal's runtime uses its own to put its dependencies on the path, and the build checks that it runs.

**Build-time source edits** (`docker/vllm/patches/patch_vllm_source.py`, through `docker/engine_source_patch.py`, the
patcher the SGLang image shares) turn off vLLM's harmony pipeline for gpt-oss, point the server log at stderr and move
FlashInfer CUTLASS to the back of the unquantized MoE backends. On `halo:vllm-0.32.0` alone,
`docker/vllm/patches/patch_vllm_qwen4.py` makes vLLM serve Qwen4's composite release. The config parser reads a
`qwen4_moe` `config.json` as the Qwen3.8-Flash-Next composite whose classes Qwen4's rename, under Flash-Next's model
types and architecture, and the registry takes `Qwen4MoeForConditionalGeneration` on that model. Every engine choice
keyed on either name is then Flash-Next's, and the patch fails the build once vLLM registers the released name itself.
On the same tag, `docker/vllm/patches/patch_vllm_qsa_order.py` sorts each query's selected key blocks in Flash-Next's
sparse attention, which Qwen4 also runs. Both top-k kernels write a selection in arrival order, and the attention's
online softmax sums it in that order, so without the sort identical requests differ once a query selects
([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)). The patch fails the build if a second top-k launch appears
in the family's CUDA path, and
`docker run --gpus 1 --entrypoint python3 halo:vllm-0.32.0 /opt/halo/verify_qsa_selection_order.py` checks the order on
a GPU. Each edit asserts its pre- and post-image. Run `python3 /opt/halo/patch_vllm_source.py --verify` (and
`patch_vllm_qwen4.py --verify`, `patch_vllm_qsa_order.py --verify`) to re-check a running container.

**Model Runner V2** is pinned on `halo:vllm-0.32.0` (`VLLM_USE_V2_MODEL_RUNNER=1`) and is the only runner the
Inkling 2 build ships. It enforces thinking budgets, and it is the only runner R3 capture starts on. Under
speculative decoding, it computes prompt log-probs before the drafter. The V1 runner's drafter graph overwrites
the target's hidden states, so its prompt log-probs are garbage
([vllm#53488](https://github.com/vllm-project/vllm/issues/53488)). The `isr_engine_reference` startup probe
refuses a server whose prompt log-probs do not follow from its tokens, whatever the cause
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

On `halo:vllm-0.32.0`, a `qwen4_moe` composite `config.json` must parse through vLLM's own `ModelConfig` to
Flash-Next's config, a per-layer attention geometry and Flash-Next's model class, which the registry also serves
under the released name. The parity gate does not have a Qwen4 fixture, because it also runs on the Inkling 2 tag. A
green build proves that the server can be synced.

### Partly loaded layers

vLLM's layerwise reload counts every tensor a module holds, except those on its skip list
(`SKIP_LOAD_TENSORS`), and processes the module once the count is reached. A module that received only
some of its tensors is processed at `/finish_weight_update` instead: the missing tensors are materialized
with `torch.empty_strided`, and that storage is copied over the live parameter. The update still returns
`200 OK`. A module that received nothing keeps its tensors, and a tensor on the skip list is neither
counted nor moved to the meta device.

A hub tensor that the trainer holds as a buffer and the engine holds as a parameter next to pushed ones
therefore has to be pushed too. Ling 2.0's router bias is one example. vLLM calls it `GateLinear.expert_bias`,
which the reload counts, so the family spec declares it (`engine_loaded_buffers`). The gather forwards it
whenever `moe_router_enable_expert_bias` is set, the flag both engines use to create the tensor. If it were left
out, the served router bias would read back as whatever that storage holds, and the model would still look
plausible while most prompt log-probs moved. Weight-sync RL runs `moe_balancing: none`, so the buffer holds its
checkpoint's value and the push leaves it where the server loaded it.

The other router biases stay out of the push and stay exact:

| Family | Hub tensor | Why vLLM keeps it |
|---|---|---|
| GLM-4 MoE Lite | `gate.e_score_correction_bias` | the name is on the skip list (`docker/vllm/verify_image.py` asserts it) |
| LFM-2 MoE | `expert_bias`, mapped onto `gate.e_score_correction_bias` | the same |
| Step-3.7 | `moe.router_bias` | it sits alone on a module that receives nothing |
| Gemma 4 | `layer_scalar` (not a bias) | the same |

Laguna's bias and GPT-OSS's `router.bias` are trainer parameters, so they are pushed anyway. SGLang's loaders
copy name by name and count nothing, so a tensor left out keeps its value on every family, and Ling's bias lands
on a parameter of the same name. `tests/cpu/grpo/test_weight_sync_engine_loaded_buffers.py` checks every
syncable family's push against its gathered checkpoint, and `tests/gpu/trainers/grpo/test_weight_push_exact.py`
proves on a live server, per family and engine, that an unchanged push leaves the served log-probs bit-identical
([Coverage](#coverage)).

The TP=2 rows stop there. The rest take one real optimizer step and push it. The served log-probs must then be within twice the trainer-versus-served gap measured before the step (at least 0.01 nats), since the two forwards disagree even on identical weights ([noise](../training-methods/async-grpo/objective.md#trainer-and-engine-noise)). On the test's fixed rows, that gap is 0.02–0.06 nats on Qwen3 MoE, Qwen3.5/3.6, GLM-4 MoE Lite and Ling 2.0, 0.16 on LFM-2, 0.31–0.47 on Gemma 4, 0.38–0.40 on GPT-OSS and 0.60–0.65 on Laguna. At the top of that range, the bar is too loose to catch a small sync error, so there the bit-identical rows, the CPU test and `--reach` check the sync. `--reach` scales each forwarded name in turn and requires the served log-probs to move, since an engine that drops a name still answers `200`.

### First-push parity probe

The probe catches a scrambled or mis-shaped load, where the engine stacks or reshapes a tensor incorrectly and serves a
different model. It does not check that the engine consumed every pushed name: an engine answers `200` for a tensor its
loader does not map and keeps the launch value. After a trainer's first push (online GRPO's, or the environmental
trainer's forced start push), every rank scores one fixed 1,100-token counting row with the trainer's own log-prob path
(`_get_per_token_logps_and_entropies`), and rank 0 scores the same row through the client's `score_completion_logprobs`
(a pool scores on its first server, and the row is cut to the served window). The trainer scores the row at temperature
1.0, matching the engine's prefill. A mean gap above 1 nat per position (1.5 under
`rollout_weight_precision: fp8_block`; `PARITY_MAX_MEAN_GAP_NATS`) is logged as a warning. The bound is above the 0.65
floor measured on Laguna. No other family, QLoRA trainer or composite has been measured, so the default warns rather
than stopping a run that may work. `HALO_WEIGHT_SYNC_PARITY_PROBE=raise` stops every rank on a gap, and `off` skips the
probe. Context parallelism also skips the probe, because its batches shard the row. Later pushes do not probe.

On a fresh run, the trainer and the engine hold the same weights, so a dropped name looks exact until training
moves it. The probe only sees one on a resumed run or a server launched from another revision.
`test_weight_push_exact.py --reach` checks names one by one against a live server, and the recorded loader names
([GLM-5 Next](../models/glm5-next.md#rl-weight-sync)) pin the names for each engine on the CPU tier.

### Construction gates

The online and async GRPO trainers refuse at construction, on every rank alike, a model that the selected engine
cannot take a sync for (`reject_unsyncable_model`, `halo/trainers/grpo/rollout/weight_push.py`). Their scripts check
the family against the checkpoint's config first (`reject_unsyncable_config`), before the datasets, the model load
and the server preflights:

- **The family.** The refusal is either an engine fact on that engine's client (`UNSERVABLE_MODEL_TYPES`,
  [below](#which-families-each-engine-serves)) or a `weight_sync_refusal` on the family spec. Inkling, Inkling 2,
  Qwen3-Next, Nemotron-H and Cohere2 MoE have the second on both engines, since no engine run has validated their
  sync. `rollout_adapter_sync` lifts it on the backends the spec lists in `adapter_sync_backends`
  ([Adapter sync](#adapter-sync)).
- **A text tower the push does not reach.** A `text_only_model` load of a composite pushes the tower's own names
  (`model.layers.*`), which the composite the server loads never maps. It passes only where the engine serves that
  tower inside its composite alone (`COMPOSITE_SERVED_TOWERS` on the client: Qwen4's on both engines), in which case
  the push spells each name as the composite does. Such a tower is admitted only when all of these hold
  ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-vllm)): the trainer sets `VALIDATED_COMPOSITE_PUSH` (environment
  GRPO, and online GRPO and SDPG, which push to vLLM alone); `rollout_adapter_sync` is off; the policy is the tower
  alone, since a policy holding the whole composite would push its vision tower too, which no engine run has taken;
  and the run sets no environment GRPO field the engine's client lists in `COMPOSITE_SERVED_UNVALIDATED_FIELDS`
  (SGLang's: `routing_replay` and `rollout_max_answer_tokens`). A `text_only_model` run whose `config.json` no rank
  can read is refused too.
- **A stock module tree no engine layout covers**, in three cases:
  - A family with an EP layer but no live one (`use_grouped_gemm: false` at `ep_size: 1`). The experts ship in the
    layout the EP layer's gather emits, and the engine's loader drops the stock tree's fused tensors under module names
    with no error. Set `use_grouped_gemm: true` (the torchrun default) to install the EP layers.
  - A dense checkpoint under a spelling a MoE family claims: `lfm2_vl` over `lfm2`, `mistral3` over `mistral` for
    Mistral Small 3.x, `gemma4` with `enable_moe_block: false`. `reject_unsyncable_config` refuses it off the config,
    before the load. No weight sync into its composite class has been validated and no `use_grouped_gemm` remedy
    applies, so train it offline. The exception is `mistral3` over `ministral3`, which a full-weight sync takes
    (`synced_dense_towers` on the family spec), though `rollout_adapter_sync` refuses it
    ([Dense mistral3 towers](#dense-mistral3-towers)).
  - Any MoE with no family spec, read off the config's routed-expert count. SGLang's loaders drop its fused experts
    with a `200`, and vLLM's only take them when the checkpoint uses `gate_proj`/`up_proj` names and drop `w1`/`w3`
    names. No sync into such a MoE has run, so train it offline or [add the family](../models/adding-a-model.md).
- **A bnb-quantized (QLoRA) base**, and PEFT LoRA on a weight the dense push does not send (EP expert
  weights take native expert LoRA instead).
- **An adapter on one half of a tied embedding pair**: a LoRA or a `modules_to_save` copy on `embed_tokens` or `lm_head`
  of a model with `tie_word_embeddings: true`. Training computes the two halves with different weights, but a server
  launched from the checkpoint holds them as one tensor: vLLM ties the head's parameter to the embedding's, and SGLang
  shares the module ([PEFT → Tied embedding pairs](../optimization/peft.md#tied-embedding-pairs)).
- **GptOss without live sinks.** `reset_sinks: true` under `flash_attention_2` removes the sinks, and the sync
  only forwards `named_parameters()`. The server then keeps the pretrained sinks while the trainer has none, so
  the run is permanently off-policy. On-policy GptOss needs `reset_sinks: false` with FA4 or eager, as the
  shipped GRPO configs set. `train_sinks: true` (SFT-only) is refused too.
- **Enabled bias-update balancing**, adopted or transient, because the push carries no bias that moves between
  syncs. The shipped GRPO scripts downgrade `moe_balancing` to `none` themselves.
- **A declared buffer the EP layer no longer holds** ([Partly loaded layers](#partly-loaded-layers)), because an
  upstream rename would otherwise raise mid-push, after the engine took a chunk.

Offline GRPO needs no server, so none of these gates apply.

### Startup preflight

Before the second model load, rank 0 waits for each server and reads `/server_info`, and whatever it reports wrong is
refused on every rank (`verify_server_flags`, `halo/trainers/grpo/rollout/engine_preflight.py`). A field the reply
does not carry is treated as unread, so a renamed upstream field cannot cause a good server to be refused.

Rank 0 does this work alone, and the peers wait for it over the c10d store (`DIST_STORE_TIMEOUT_HOURS`). The 30-minute
NCCL watchdog does not cover that store, so a server that loads slowly ends in a `ConnectionError` naming
`rollout_connection_timeout`. Group formation joins the same way (`rollout/weight_sync_group`). The servers are probed
concurrently on rank 0, up to `HALO_PREFLIGHT_PARALLELISM` at a time, with the results read in server order. Each
server's launch-flags line also includes the engine's own launch facts from `/server_info` (parallel sizes, batch caps,
attention backend, graph mode; `ServerFlags.extras`), and a server that does not answer is logged as unread.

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
| `routing_replay: rollout` on an SGLang server under attention DP (`attn_dp_size` above 1) with a `--moe-a2a-backend` other than `none`, `deepep` or `deepep_v2`; a reply that names no backend passes | That backend routes each attention-DP rank's own tokens, captured from row 0, but 0.5.22 reads a rank's routes at its offset in the batch gathered across ranks, so every rank above 0 returns other tokens' routes |
| A server on more than one rank (tensor, pipeline or data parallel), for a tower it serves only inside its composite | Every push spelled as the composite has gone to a server of one rank, so nothing shows the names reach each rank's slice or copy of the model |
| An SGLang server launched with `--max-queued-requests` or `--disaggregation-mode` | A push pauses by re-queuing every running request, which a full queue aborts with a `503`; a disaggregated prefill server keeps its chunked request through the pause, and the cache flush after the update fails |
| No reasoning parser, with `reasoning_price`, `reasoning_floor`, `carry_reasoning` or a vLLM reasoning cap | A cap makes every rollout return a `400`, the price charges nothing and the floor scores maximal under-use |
| `train_on_sampled_tokens` and a vLLM server whose logprobs carry no `token_id:` entries | Every turn trains on a re-tokenized render |
| `score_centering_top_k` and a server whose one-token probe does not return that many candidates, as a distribution holding the sampled token (an SGLang image without the flat arrays) | No candidates, or the wrong ones, reach the objective ([Candidate log-probs](#candidate-log-probs)) |
| A server that, timed on a 64-token completion (the better of two, one idle sequence), would need over twice `request_timeout` to decode a full `rollout_max_tokens` turn (`verify_turn_deadline`); over half of it only warns, since a loaded server decodes slower per sequence | A timed-out episode trains as a masked row, so the batch only contains the episodes that finished quickly ([Monitoring](../training-methods/async-grpo/monitoring.md#halts)) |
| A server whose prompt does not move with the reasoning level, where the trainer's does (`verify_server_chat_template`) | Its template ignores the level, and the reasoning terms charge for a contract the model never read ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)) |
| With `rollout_thinking: false`, a server whose generation prompt differs from the trainer's at any probed level, that does not answer the probe (a busy server timing it out), or whose reply to it carries no prompt ids (`verify_server_chat_template`) | Its template differs or goes unchecked, and one that ignores `enable_thinking` samples a reasoning block the trainer's render closes ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)) |

**Hub names.** The sync forwards every tensor under the key a gathered checkpoint would carry, after applying a
family's `export_key_renames` and then transformers' own save-side revert of what the load converted
(`export_conversions` in `halo/checkpoint/hub_layout.py`, the list the gathered save inverts). This is how
Step-3.7's per-layer `moe.*` stacks and a SigLIP tower's `vision_model` level reach the engine under their hub
keys. One-to-one renames stream tensor by tensor. A tensor a reverse converter claims (a fused `gate_up_proj` the
hub stores split, a vision tower's fused q/k/v) is held until its sources are complete, because the engine loads
one tensor at a time. Held dense tensors are bounded at `HALO_WEIGHT_SYNC_CHUNK_MB`. Experts are not, because the
gather keeps them alive until each layer's flush anyway.

### Candidate log-probs

`score_centering_top_k: K` asks the rollout engine for the log-probs of the K most probable tokens at every generated
token, which the objective subtracts as a tail mass. It requires `rollout_backend: sglang` and
`train_on_sampled_tokens: true`. vLLM is refused because it returns one JSON object per candidate through a
single-threaded API server, which cost 65% of rollout throughput at K=16 and 80% at K=32 (Qwen3.5-35B-A3B, 256 x 1,024
tokens, one B300). Two API servers only recover 1.72x. SGLang's flat arrays cost nothing beyond the run noise (about 4%)
at either K. Online GRPO only rolls out through vLLM.

The request is the chat route's `top_logprobs: K` with `return_meta_info` and `return_flat_raw_output_top_logprobs`. The
reply carries `meta_info.output_top_logprobs_{val,idx}_flat_b64` (`float32` and `int32`, with their `_dtype` fields),
`output_top_logprobs_shape` and `output_top_logprobs_null_prefix`, whose unfilled leading rows are treated as unused.
Each turn becomes two arrays, `int32` ids with `-1` for an unused slot and `float32` log-probs with `-inf`, which are
carried to the batch as `[rows, completion_width, K]` alongside the completions. SGLang's float32 minimum is treated as
probability zero.

The candidates are the temperature-scaled softmax over the whole vocabulary, and the sampled token's own log-prob equals its candidate entry exactly. This only holds for a plain sampler (`top_p` 1, `top_k` off, `min_p` 0, no repetition penalty), so the run refuses any cut or penalty before its server preflights. Every request states each filter explicitly, because otherwise the engine fills an omitted one from the model's `generation_config.json` (Qwen3.5: `top_k` 20, `top_p` 0.95). With `SGLANG_RETURN_ORIGINAL_LOGPROB` set, the values come back pre-temperature, which the sampler probe refuses at a temperature other than 1. A one-token startup probe refuses an image that does not return the arrays, or whose candidates are not a distribution that contains the sampled token at its own log-prob.

A flat reply is 0.17 MB per 1,000 tokens at K=16 and 0.33 MB at K=32, decoded and parsed in under 1 ms. A turn that
returns no candidates, or fewer rows than sampled tokens, fails the batch on every rank, as does a row re-tokenized from
the render.

### Which families each engine serves

Both engines read a family's experts in the layout its `ExpertLayout` writes: per-expert tensors for Qwen3 MoE,
Qwen3-Next, GLM-4 MoE Lite, GLM-5 Next, Laguna, Bailing and LFM-2, the fused pair for Qwen3.5/3.6 and Gemma 4, and the
interleaved pair for GptOss. The pinned releases differ in which families they can take an online update for, so each
client lists the families it cannot update, each with the loader fact (`UNSERVABLE_MODEL_TYPES`), and the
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

The family specs for Inkling, Inkling 2, Qwen3-Next, Nemotron-H and Cohere2 MoE refuse full-weight sync on both
engines ([construction gates](#construction-gates)). Inkling-2-Small and Inkling-2-Mini run on vLLM only with
[adapter sync](#adapter-sync). A MoE with no family spec is refused on both. The following families sync on both
engines, expert distribution included:

- dense families, but no dense checkpoint under a MoE family's spelling other than
  [Ministral 3](#dense-mistral3-towers)
- GptOss, Qwen3 MoE, Qwen3.5/3.6 MoE, GLM-4 MoE Lite, Gemma 4, Ling 2.0 and LFM-2 MoE
- GLM-5 Next ([RL weight sync](../models/glm5-next.md#rl-weight-sync))
- Qwen3.8-Flash-Next ([RL weight sync](../models/qwen4_exp.md#rl-weight-sync)), on SGLang only through an image
  carrying the mix-up patch below

Muse Glimmer is one of the dense families. `test_weight_push_exact.py --family muse_glimmer` and its `--reach` rows
passed on both engines on 8× B300, one run each, on the 1.3.0 release candidates of the two images ([Muse Glimmer](../models/muse-glimmer.md#rollout-engines)).

Four pages list per-family server flags: [Muse Glimmer](../models/muse-glimmer.md#rollout-engines), [Step-3.7](../models/step3p7.md#serving-for-grpo-vllm),
[Nemotron-H](../models/nemotron-h.md#checkpoints-and-serving) and [GLM-5 Next](../models/glm5-next.md#rl-weight-sync).
The vLLM column covers `halo:vllm-0.32.0`. The Inkling 2 tag serves Small and Mini ([vLLM](#vllm)).

The sync passes hub names and full unsharded tensors to the engine's own `load_weights`, where each TP
rank narrows its slice and, under `--ep-size`, the loader keeps its local experts. If an expert name
is not covered by that mapping, most MoE loaders (Qwen3 MoE, GLM-4, gpt-oss, Bailing, LFM-2) give no
server-side signal. They `continue` before their `not found in params_dict` warning and the update
returns `200 OK`, so the engine keeps its launch experts under a synced router. The server test tier's
expert-only round catches this. In a run, the construction gate is the only guard.

Six facts about SGLang 0.5.22's loaders shape its image and client:

- **Routers that cache a derived form.** Upstream, the Gemma 4 router folds `scale` into its norm once,
  behind a latch, so a synced `scale` never reaches routing. `docker/sglang/patches/patch_sglang.py`
  makes a load of `scale` release the latch, and asserts that the GLM-4 gates still read their fp32
  weight live. It checks its pre- and post-images at build and stays in the image (`/opt/halo/`) for
  `--verify`.
- **A copy of the hyper-connection mix-up weight.** On SM100-family GPUs (B200, B300), each Qwen3.8-Flash-Next
  `GatedResidual` builds a padded, permuted copy of `input_mix_weight_up` the first time it mixes at most 24 tokens
  (the CUDA-graph capture) and never rebuilds it, so an update does not reach it. The image therefore gives the
  weight a loader that writes it and rewrites the copy in place. It reports `hyperconnection_mix_up` among the
  `halo_patches` names on `/server_info`, and the family's `REQUIRED_PATCHES` entry makes the
  [startup preflight](#startup-preflight) refuse an image that lacks the name.
- **No `qwen4_moe`.** SGLang 0.5.22 ships transformers 5.19.0, which has no `qwen4_moe`, so Qwen4-35B-A3B's release
  does not parse. The image reads a `qwen4_moe` `config.json` as the Qwen3.8-Flash-Next composite, whose classes Qwen4's
  rename, under Flash-Next's model types and architecture (`source_model_type` keeps the release's). It also keeps
  special tokens in every chat reply of the release, because the release's tokenizer marks `<think>` and `<tool_call>`
  special. It reports `qwen4_moe_release`, which `REQUIRED_PATCHES` names for Qwen4 beside `hyperconnection_mix_up`
  ([Qwen4](../models/qwen4_exp.md#environment-grpo-on-sglang)).
- **Fused a-projection halves.** The MLA loaders (GLM-4 MoE Lite) concatenate `q_a_proj` and
  `kv_a_proj_with_mqa` from a cache local to one `load_weights` call and drop a half that arrives alone.
  The client declares the pair (`CO_LOADED_PARAM_GROUPS`), so the chunker keeps it in one chunk, and the
  client refuses the close if the pair is still incomplete by then. A block without `q_lora_rank` has no
  `q_a_proj`, so every push scopes the pair to the pushed model's modules first.
- **The triton runner** (`SGLANG_MOE_RUNNER_BACKEND=triton`, the compose default) is the runner whose
  weights an update reaches unchanged, and the one R3 capture needs.
- **A processor wrapper with no preprocess cache.** Llava and `mistral3` take their image processor through
  `LlavaMultimodalProcessor`, which never runs the base constructor. `/update_weights_from_distributed` and
  `/flush_cache` clear the processor's preprocess cache after the weights land, raise `AttributeError` and answer
  `500`. The image makes the wrapper return the processor it selects (a port of sgl-project/sglang#45868) and reports
  `llava_selected_processor`, which `REQUIRED_PATCHES` names for `mistral3`.

#### Dense mistral3 towers

Ministral 3 (`mistral3` over a dense `ministral3` tower) takes the full-weight sync on both engines, and the weights land in whatever class each one serves it as. `tests/gpu/trainers/grpo/test_weight_push_exact.py --family mistral3` runs Ministral 3 3B: the unchanged push, the scaled control, the push after a real step and, with `--reach`, a push of each forwarded name. Devstral Small 2 is the same composite and tower, admitted by type, but it ships FP8 weights only and no row has run on it. The tower scales queries by position from `original_max_position_embeddings` in `rope_parameters` (16,384 on Ministral 3, 8,192 on Devstral Small 2, beta 0.1), which the engines read differently:

- **vLLM 0.32.0** serves a Hub repo that ships `params.json` as `PixtralForConditionalGeneration` (`--config-format`
  `auto` resolves to `mistral` there), which applies the scale from `params.json`. On a `config.json` (an HF-format
  export, or `--config-format hf`) it serves `Mistral3ForConditionalGeneration`, which reads the scale from
  `config.llama_4_scaling`, a field only the `params.json` path sets, so it applies none. Both routes take the push.
  `/server_info` reports the launch flag and not what `auto` resolved, so the startup preflight only treats an explicit
  `--config-format mistral` as scaled, and refuses any other launch whose window reaches past the scale's start. Serve
  a Hub release with `--config-format mistral`, or anything else with `--max-model-len` at the start. The `hf` route is
  for a Halo export, which ships `config.json` alone. On a Hub release, vLLM takes `consolidated.safetensors` whenever
  the repo ships one, so `--config-format hf` starts there only with `--load-format hf --tokenizer-mode hf`.
- **SGLang 0.5.22** reads `llama_4_scaling_beta` from `rope_parameters` but takes the start from a top-level
  `original_max_position_embeddings` that the tower's config does not carry. As a result, it scales every
  `ministral3` tower from its default, 16,384, which is Ministral 3's start. For any other tower (Devstral Small 2),
  the startup preflight refuses a server whose `--context-length` reaches past the tower's start. Whichever tower it
  serves, SGLang also needs the image's `llava_selected_processor` patch above, without which every update answers
  `500`. SGLang images published before Halo 1.3.0 lack the patch, so serve a 1.3.0 or later image, or build one
  with `make build-sglang`.

On one 20,480-token row of Ministral 3 3B (H200, bf16), the mean gap between the trainer's and the server's prompt
log-probs was 0.017 to 0.018 nats below position 16,384 on every route. Past it the gap was 0.062 on vLLM's
`config.json` route, against 0.019 on its `params.json` route and on SGLang.

## vLLM

`Dockerfile.vllm` builds `halo:vllm-0.32.0` from upstream `vllm/vllm-openai:v0.32.0` (CUDA 13) with the
native NCCL weight-transfer engine, the patches above, the gpt-oss parser plugins, R3 capture (base64-npy
`routed_experts` per completion choice), the EFA userspace and `nvidia-nccl-cu13` at `uv.lock`'s exact pin.
The image sets `VLLM_SERVER_DEV_MODE=1`, which exposes the pause and update routes, so keep the server off
untrusted networks. The build asserts the installed NCCL against the lock and the `libnccl.so.2` a process
resolves, and `VLLM_NCCL_SO_PATH` points pynccl at that wheel rather than the base image's older system
copy. A mismatch fails or hangs `ncclCommInitRank` at `/init_weight_transfer_engine`, so rebuild the image
after any bump of the pin.

The same Dockerfile also builds a second tag, `halo:vllm-0.34.0rc1.dev1133` (`make build-vllm-inkling2`,
`--build-arg VLLM_ENGINE=inkling2`), from vLLM's Inkling 2 build
([Rollout server images](docker.md#rollout-server-images)). It applies Inkling 2's source edits
(`docker/vllm/patches/patch_vllm_inkling2.py`), which let vLLM read its `config.json` as the release ships it and
serve LoRA on Small's SM100-family Blackwell NVFP4/MXFP8 experts. Other expert backends refuse LoRA. The same
image serves [Mini's attention adapters](../models/inkling2.md#inkling-2-mini). The tag sets
`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` and has no split top-p guard and no runner pin. Every other family is
served from `halo:vllm-0.32.0`.

The client accepts a server as Halo's image when its identity row names the engine build that one of the two tags pins (`IMAGE`, `FAMILY_IMAGES` on `VLLMWeightSyncClient`; each build asserts its own). Only `halo:vllm-0.32.0` forms a weight-sync group. A row naming another build, including the Inkling 2 tag's, is refused before any join, and neither Small nor Mini forms a group. For a server with no such row, the client reads `GET /version` first and refuses one older than 0.32.0 or one that reports no version, because the packed-transfer geometry (`packed`, `packed_buffer_size_bytes`, `packed_num_buffers`) goes to `/init_weight_transfer_engine`, which older engines refuse. No other engine build is validated. A Halo image whose row names its patches and no engine build is refused with the image remedy: build or pull the current tags.

### Config-schema parity

The server parses every checkpoint with its own transformers, 5.19.0 in the base image (5.23.0 on the Inkling 2
tag), and `Dockerfile.vllm` asserts that it is inside vLLM's declared range. `docker/vllm/parity/check.py` runs at
image build and checks that vLLM's `ModelConfig` resolves what Halo exports, to a per-layer attention geometry, for
every family whose EP layer admits weight sync and that the vLLM client does not list as unservable. It uses one
`config.json` fixture per family, rendered from the tiny roster config in `tests/common/models.py` (Ling 2.0 through
a checked-in vendor config module), or for Step-3.7 from the release config at a pinned revision. Step-3.7 also has
a control under `unparseable/` that must be refused. If the server can read that control, the build fails, because
the rewrite is then redundant. `tests/cpu/checkpoint/test_vllm_parity_fixtures.py` fails when the roster or the
fixtures drift, and a transformers bump on either side fails the build rather than the first live sync.

Step-3.7 is the one family whose export is not transformers' own serialization. The server's transformers
has a native `step3p7` class, but vLLM's config parsing raises `AmbiguousGlobalPerLayerAttributeError` on
it. The server therefore only reads the family through the release's `auto_map` modules, so its exports
carry the source repo's config schema and those modules
([Exported `config.json`](../reference/checkpoints.md#exported-configjson)).

### Running it

`docker-compose.vllm.yml` runs the server with `network_mode: host` and `ipc: host`. The workers connect
to the trainer's rendezvous on its group port and then to NCCL's bootstrap on an ephemeral trainer port,
and a bridge network publishes neither (formation times out at "1/2 clients joined"). The compose file
takes the image from `VLLM_IMAGE` and does not build anything. It needs `HALO_SCRATCH`, the training
service's scratch volume, even to start the server alone, because compose interpolates the whole file
(set it once in the repo-root `.env`).

```bash
make build-vllm      # or: export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0
VLLM_MODEL=Qwen/Qwen3-30B-A3B VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 TRAINER_CUDA_DEVICES=0,1,2,3,4,5 \
  docker compose -f docker-compose.vllm.yml up vllm-server
```

Without compose, the ENTRYPOINT is `vllm serve`, and any args you pass replace the image's `CMD`
wholesale. Restate every load-bearing flag, or the server silently loses weight transfer and falls
back to the expert-repacking auto MoE backend:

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

The flag-valued variables are `${VAR:+--flag ${VAR}}` slots, so an unset one omits its flag; vLLM never
reads them as env vars. The compose file sets these load-bearing flags:

- `--weight-transfer-config '{"backend": "nccl"}'` enables the transfer engine.
- `--return-tokens-as-token-ids`: `train_on_sampled_tokens` recovers the sampled ids from the logprobs,
  which vLLM only spells out under this flag. The [preflight](#startup-preflight) refuses a server without
  it, because every turn would otherwise fall back to re-tokenizing a chat-template re-render and train on
  tokens the engine never sampled. Set `train_on_sampled_tokens: false` if you want that path.
- `--logprobs-mode processed_logprobs`: the reported logprobs are the sampling distribution's, with
  temperature and top-p applied. The trainer scores at the sampling temperature and divides by them. The
  default `raw_logprobs` are pre-temperature, so every IS weight would be π^T / π^1 while
  `sampling/is_ratio_mean` still reads about 1. The trainer probes each server at startup (temperature 2
  must halve the top-1/top-2 gap) and refuses a raw server whenever the temperature is not 1. Under this
  mode, a top-p < 1, a top-k or a min-p also renormalizes every uncertain position, which a per-sequence
  log-ratio reads as drift. Leave all three off under the geometric band (`isr_geo_band_min/max`), OPSM
  (`isr_opsm_delta`) or an online `sequence_*` `vllm_importance_sampling_mode` (also probed and refused).
- `--enable-prefix-caching`: R3 refuses to start without it, and a multi-turn episode re-prefills its
  entire context on every turn when it is off.

`--max-model-len` is left unset, so the server serves the model's native window. The trainer probes
this at startup by reading `/v1/models` and raises if `max_prompt_length` plus one turn's generation
exceeds it. The worst-case multi-turn budget only warns.

The compose file passes `VLLM_USE_V2_MODEL_RUNNER` through bare, so leaving it unset keeps the image's `1`. Setting
it to `0` falls back to the V1 runner, where R3 refuses to start and the gpt-oss budget loses its patches. vLLM reads
the variable with `int()`, so `false` or an empty value (an empty key in `.env` counts) kills the server with a bare
`ValueError`. The Inkling 2 build has no V1 runner and does not declare the variable. It checks the name itself and
raises `ValueError` ("Model Runner V1 has been removed") at startup for any value other than `1`.

**Tool parsers are per family.** In native-tool environments (`code_contests`, `swe`, `mcp`, `qa_search`, open-book
`exam_qa`), a missing or wrong parser leaves calls as text with no `tool_calls`, so every episode ties. The
[preflight](#startup-preflight) refuses a server with no parser. A wrong one only shows up in the replies, so the
trainer reads the opening its chat template renders for a call and raises when two rounds hold it in their text with no
call parsed anywhere (`halo/trainers/grpo/environmental/tool_call_watch.py`). One parsed call ends the watch for the
run, so a later malformed call never trips it. A turn the engine cut does not count, since any parser leaves a partial
call as text. `tool_parser_watch_rounds` sets the round count, and `null` turns the watch off for a model that writes
the opening in prose. ReAct environments send no `tools` schema and parse actions from the text, so their recipes serve
without a parser.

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

**Transport.** Both containers in the compose file default to the no-fabric recipe (`NCCL_IB_DISABLE=1`
and `NCCL_NET=Socket` on each, `NCCL_P2P_LEVEL=NVL` on the server), so both ends of the cross-container
group are set to NVLink and sockets. Two containers on different nets form the group and then hang at
the first collective. If the trainer pins `NCCL_PROTO`, pin the server the same way (both files pass it
through). On an EFA host, layer `docker-compose.vllm.efa.yml` on top
([Servers on other nodes](#servers-on-other-nodes-efa)). `VLLM_GROUP_HOST` (or an entry's `group_host`)
is the trainer address the server dials back to and does not change anything else. A same-host stack
does not need it ([Group rendezvous](#group-rendezvous)).

## SGLang

`Dockerfile.sglang` builds `halo:sglang-0.5.22` from `lmsysorg/sglang:v0.5.22` to align NCCL with the training images
(upstream's wheel trails `uv.lock`'s pin), install the EFA userspace and apply the loader patches an online update
needs ([above](#which-families-each-engine-serves)). It also patches the prefill result loop to step its log-prob
offset over a request retracted while its prefill ran. Upstream leaves the offset behind, so each later request in the
batch reads another request's log-probs and the `isr_engine_reference` re-score is silently wrong. The image also
changes how a hybrid recurrent family, such as Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4, GLM-5 Next or Nemotron-H, stores
its state. A decoding request writes that state every `--mamba-track-interval` tokens (256 by default) into one of two
slots. The image rotates the slots on the result of the launch that wrote one, while upstream rotates on a guess at the
next launch. After a prefill between two decodes, or a prompt one token short of a multiple of the interval, upstream's
prefix cache can keep a later state under an earlier prefix, and every request that matches the prefix then starts from
it with no error (the ordinary-decode part of sgl-project/sglang#60046). The build asserts the weight-sync routes,
request schemas, rendezvous convention, the two join clean-up replies and the expert loader layouts the client relies
on (`docker/sglang/verify_image.py`). It also drives the patched code on a retracted request and over the launch orders
of overlap scheduling. An explicit `/unload_lora_adapter` also forgets the adapter's name, which upstream keeps and
serves again from its path ([Adapter sync](#adapter-sync)).

The server keeps SGLang's own transformers (5.19.0) and torch. If you only need serving, you can run
upstream (`SGLANG_IMAGE=lmsysorg/sglang:v0.5.22`), but weight sync needs this image, which identifies itself
on `/server_info` ([Startup preflight](#startup-preflight)). No newer release is validated. DeepEP v2
(`--moe-a2a-backend deepep_v2`) forces `--moe-runner-backend deep_gemm` and leaves gpt-oss off its model
allowlist, and no online update into that runner is validated.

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

`SGLANG_GROUP_HOST` belongs to the trainer (the `VLLM_GROUP_HOST` equivalent). Under RL the engine behaves as follows:

- **Sampled ids** arrive per request. SGLang's OpenAI `logprobs` reports tokens as text, so the trainer
  sets `return_meta_info` + `return_prompt_token_ids` and reads `meta_info.output_token_logprobs`.
- **Logprobs are post-temperature, pre-nucleus**: the logits are divided by the temperature before the
  reported log-softmax, and top-p, top-k and min-p only renormalize the sampling probabilities. The reported
  values are therefore the IS reference at any temperature, and no cut moves the geometric band.
  `SGLANG_RETURN_ORIGINAL_LOGPROB` returns raw values instead, which the startup probe refuses.
- **A length cut-off is a `stop_reason`**, not a `finish_reason`; `get_finish_reason`
  (`halo/inference/response.py`) reads either.
- **R3**: the fused runners (`triton_kernel`, `flashinfer_trtllm`, `flashinfer_mxfp4`) bypass the capture
  hook. The payload (base64 raw int32, decoded by the model's own layer and top-k counts) is in each
  choice's `meta_info` when sampled ids are captured, and at response level under `sglext.routed_experts`
  otherwise. The rows cover the full sequence. The capturer exits at start for a dense model and for Gemma
  4, which has no `num_experts_per_tok` and no routing replay on either engine. [Coverage](#coverage)
  lists the families with a passing R3 row.
- **`--enable-torch-compile`** is refused under `routing_replay: rollout`, because capture under it returns corrupt
  rows. Without replay, on 0.5.22, a server with this flag does not start on Qwen3-30B-A3B and takes about 10
  minutes to start on gpt-oss-20b.
- **`rollout_max_thinking_tokens` is refused** for every model, since SGLang ignores unknown request fields.
  Use `reasoning_effort` to steer, which only reaches the chat template. A cap from
  `rollout_max_answer_tokens` reaches no request field and is warned about once.
- **Plain data-parallel replicas (`--dp-size > 1`) take no update**: the engine asserts `dp_size == 1`
  on the update routes, and the client refuses at group formation, since replicas restart `tp_rank` at
  0 and collide on `rank_offset + tp_rank`. Attention DP (`--attn-dp-size N`) is accepted, and the
  client reads the layout from `/server_info`. Under R3, it needs an all-to-all backend whose routes
  read back correctly ([Startup preflight](#startup-preflight)), and the compose file does not set
  one.
- **`isr_engine_reference`** re-scores through `/generate` with `logprob_start_len`.

### Tool parsers on SGLang

`--tool-call-parser auto` resolves where one of SGLang's rules matches the chat template: `gpt-oss` for gpt-oss,
`qwen3_coder` for Qwen3.5, Qwen3.6 and Qwen3.8-Flash-Next, `gemma4` for Gemma 4, `glm47` for GLM-4.7-Flash and `lfm2`
for LFM-2. If no rule matches, it logs one warning
(`could not detect tool-call parser from chat template. Disabling tool-call parser.`) and serves with no parser.
`/server_info` reports this, and the [preflight](#startup-preflight) refuses it on a native-tool environment.
Qwen3-30B-A3B-Instruct-2507 and Ling-mini-2.0 fall into this case because their templates have no `enable_thinking`
toggle for the `qwen` rule to match. Qwen3.8-Flash-Next also needs `--reasoning-parser qwen3` so that its reasoning is
separated from the content. Its template opens `<think>` in the generation prompt, and a parser that starts outside
reasoning leaves `</think>` in the content.

Serve the Qwen3 2507 releases with `SGLANG_TOOL_PARSER=qwen25`, which ran on Qwen3-30B-A3B-Instruct-2507 (0.5.22 logs it
as the old spelling of `qwen`), and Ling-mini-2.0 with `SGLANG_TOOL_PARSER=hermes`, the parser its rows ran on.
GLM-5.3-Flash writes GLM-4.7's call format, so use `SGLANG_TOOL_PARSER=glm47` for it. `auto` reads the template off the
tokenizer at the model path, which does not work for Qwen4-35B-A3B, because its root tokenizer has none. Use
`SGLANG_TOOL_PARSER=qwen3_coder` and `SGLANG_REASONING_PARSER=qwen3` there
([Qwen4 on SGLang](../models/qwen4_exp.md#environment-grpo-on-sglang)).

Sampling is never constrained by a grammar. In upstream's code, `glm47`, the parser `auto` resolves on GLM-4.7,
builds a full-assistant grammar for every tool-bearing request. The sampler masks tokens under it and the log-probs
it reports include the mask, while the trainer scores the unmasked distribution.
`docker/sglang/patches/patch_sglang.py` removes that flag, and the build asserts on the real parser that
`tool_choice: auto` carries no constraint on any parser a family resolves to. A malformed call therefore stays text
the environment scores, as on vLLM. The patch makes no visible difference on GLM-4.7-Flash for the prompts that ran.

### NCCL transport (SGLang)

The group is ordinary NCCL, over CUDA IPC between the containers on one host (`P2P/CUMEM`, NVLink) and the
fabric across nodes. The one engine-side requirement is **cuMem parity**. SGLang sets `NCCL_CUMEM_ENABLE=0`
process-wide unless you set it, but the trainer's NCCL has cuMem on, and the mismatch fails the first
cross-container buffer import (`ncclP2pImportShareableBuffer ... invalid argument`, then
`The full weights of the ModelRunner are partially updated`). The SGLang image sets `NCCL_CUMEM_ENABLE=1` and
`docker-compose.sglang.yml` passes the same default, so a server started from the image either way matches the
trainer. A launch that sets `0`, or a server from an SGLang image published before Halo 1.3.1, does not match,
so set `NCCL_CUMEM_ENABLE=1` there.

Both base compose files set `NCCL_SOCKET_IFNAME=^docker,veth` (the vLLM file sets it for its training service
too). Without it, NCCL on a host running other containers enumerates their bridge and veth interfaces. These
carry no host-to-host traffic, so the first collective after the sync hangs, or they vanish with their
container, which gives `Call to bind failed: No such device` and then a `400` on the update. Override it to
pin one NIC on a multi-homed host. Every collective must be able to use that NIC, because the variable is
process-wide and also filters what the default process group and DeepEP pick. It does not set the group
address.

## Servers on other nodes (EFA)

The weight-sync group uses the fabric when both containers can drive it. Every image installs one EFA userspace
whole (`docker/efa/install_efa_userspace.sh`: rdma-core, AWS libfabric and one `aws-ofi-nccl` build; inventory on
[Docker](docker.md#rdma-networking-infiniband-and-efa)). NCCL's choice of protocol depends on the stack down to
rdma-core. At init, the plugin probes libfabric for in-order RDMA writes and forces `NCCL_PROTO=simple` when the
probe fails. The answer comes from rdma-core's EFA provider (the NGC base's MOFED `libefa` fails it, the
installer's passes). If two containers answer differently, they form the group with different protocol tables and
hang at the first collective, the same symptom as a plugin-version mismatch. Run images built from the same script
on both ends, or set `NCCL_PROTO=simple` on both if the pair cannot be rebuilt. The upstream engine bases ship no
EFA userspace, and NCCL then falls back to sockets with no message.

On the server side, layer the EFA overlay after the base compose file:

```bash
docker compose -f docker-compose.vllm.yml -f docker-compose.vllm.efa.yml up -d vllm-server
SGLANG_MODEL=... SGLANG_MODEL_DIR=... docker compose -f docker-compose.sglang.yml -f docker-compose.sglang.efa.yml up -d
```

Each overlay adds `devices: /dev/infiniband` (a `-v` bind mount does not grant access),
`ulimits: memlock: -1` and
`NCCL_NET=Libfabric NCCL_NET_PLUGIN=ofi NCCL_IB_DISABLE=0 NCCL_SOCKET_IFNAME=^lo,docker,veth,tailscale`.
Naming the plugin's net means that a missing or mismatched plugin fails group formation rather than
falling back to sockets. `lo` is excluded because an excluded-only list still ranks loopback first,
and a server advertising `127.0.0.1` fails formation with a trainer on another node
(`remote process exited or there was a network error`).

The trainer needs the same env. `make ... EFA=1` adds `--device=/dev/infiniband` and those variables to
every `DOCKER_RUN` (and drops the socket forcing from `test-gpu-vllm` / `test-gpu-sglang`), but a
hand-written `docker run` has to pass them itself. `NCCL_NET` / `NCCL_NET_PLUGIN` are process-global and
apply to the sync group and every trainer collective, so a trainer left at `Socket` on an EFA host sends
everything over TCP and breaks DeepEP. [Multi-node training](../parallelism/multi-node.md#rdma-fabrics)
already uses this env. GPUDirect RDMA runs through dmabuf, so `nvidia_peermem` is not needed, and
`/dev/gdrdrv` is required for cross-node DeepEP, not for the sync. Set the entry's `group_host` (or
`VLLM_GROUP_HOST` / `SGLANG_GROUP_HOST`) when the server cannot dial back to the trainer's address on the
route to it (asymmetric routing). Online GRPO only has the env var. If the trainer cannot bind the address,
as behind NAT or a port mapping, it raises unless `HALO_WEIGHT_SYNC_BIND_ALL=1` is set
([Group rendezvous](#group-rendezvous)).

Verify the transport before training, from the trainer container launched as the trainer would be,
on a GPU the server does not own:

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
core from a few dozen concurrent sequences. As the number of running sequences grows, each step takes
longer, so per-sequence speed falls while aggregate throughput rises sub-linearly. Fewer steps per token
help, but kernel-level gains (tuned MoE tiles, another attention backend) do not show. A trainer on the
same host slows down every step, so pin each server container to its own cores (`docker run --cpuset-cpus`,
compose `cpuset:`). [Sizing a run](../training-methods/async-grpo/performance.md#sizing-a-run) covers batch
sizes and timeouts.

**Servers × TP.** Run one engine per GPU, grouped into the fewest servers that hold the model. A second
engine on one GPU only time-slices it (and two starting at once fail their memory profiling), and fewer
servers mean less sync fan-out. The request load on each server is
`max_concurrent_rollouts × rollout ranks / num_servers` per round in flight (`prefetch_depth` of them under
prefetch), because every rollout rank (a TP/ETP group's leader) builds its own actor pool
([Ray → Pool sizing](ray.md#pool-sizing)). Dispatch is round-robin regardless of load. Each rank starts at
the server its data-parallel rank names, so a round narrower than the server count still spreads.

**Prefix caching** stays on ([Running it](#running-it)). The `mode=keep` pause that brackets every update clears the
cache, so no cached prefix serves stale weights. Turn it off with speculative decoding
(`VLLM_PREFIX_CACHING_FLAG=--no-enable-prefix-caching`, which R3 refuses), because speculation can poison the align-mode
prefix cache and the engine has no guard for the pair.

**Speculative decoding (MTP).** If a checkpoint has a multi-token-prediction head (Qwen3.5/3.6 or Nemotron-H, `mtp.*`
tensors), you can draft with it through `VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1}'`.
The default rejection sampling keeps the target distribution, up to the bf16 rounding a draft's batch shape changes
([Serving](../optimization/mtp-heads.md#serving), SGLang's flags too). `processed_logprobs` come from the target logits,
and the thinking budget is enforced on the target. The drafter's embeddings and `lm_head` are the same modules as the
target's, so the sync updates them too. The MTP layer keeps its launch weights, which only affects acceptance, logged
per round on vLLM as [`rollout/spec_acceptance`](../training-methods/async-grpo/monitoring.md#rollout).
Step-3.5/3.7 are the exception, keeping one head per draft layer. The sync refuses Nemotron-H's family. The server base
must store the head, and vLLM refuses at startup the exports of a run that did not
[train it](../optimization/mtp-heads.md), because they lack it. `patch_vocab` and `convert_to_bf16` write a stored
Qwen3.5/3.6, Qwen3-Next, GLM-4 Lite or Nemotron-H head back, and drop any other family's. SGLang does not check this for
Qwen3.5/3.6, so its export must carry the tail. Under speculation, a request with `min_p > 0` or a `logit_bias` raises.
Never use `ngram` on linear-attention families (an unguarded output-corruption bug), and note that `suffix` fails at
startup on Model Runner V2. The prompt-log-prob probe passes under MTP on Model Runner V2 (Qwen3.6-35B-A3B, one
speculative token).

**Strict tool calling** is off (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`, set in the image's ENV, so a hand-run server has
it off too). At the default strict level, the GLM parsers (`glm45`, `glm47`) take a structural-tag grammar at
`tool_choice: auto`, which would mask tokens the trainer's log-probabilities never see masked and add CPU work per step.
A `--tool-strict-level` above `auto` or a strict tool would add other parsers. With strict calling off, a malformed call
becomes text the environment scores.

**Triton MoE tile configs.** `--moe-backend triton` reads a tuned config per shape
(`E=<experts>,N=<intermediate>,device_name=<GPU>.json`) from `VLLM_TUNED_CONFIG_FOLDER` and then from
vLLM's `fused_moe/configs`, and logs `Using default MoE config` when neither matches. The configs
matter for prefill-heavy phases, not decode, which is CPU-bound. To write one, run
`benchmarks/kernels/benchmark_moe.py --tune` in the vLLM image (needs `pip install ray`). Pass
`--tp-size 1` and `--batch-size` with the decode batch and the prefill chunk.

**Generation volume** drives the step time once prefetch overlaps collection with training
(`async/prefetch_hit_rate` > 0.8), and step time then tracks mean episode tokens. `rollout_max_tokens` caps a turn,
and on vLLM the run's reasoning cap (`rollout_max_thinking_tokens`, else `rollout_max_tokens` less
`rollout_max_answer_tokens`) caps CoT engine-side. Below that cap, and on SGLang throughout, only the reasoning price
holds an episode's reasoning to its level's budget, and by default a training group with no success is not charged
it.

**fp32 heads.** Both engines serve bf16 logits by default, while the trainer's chunked scoring is fp32. Each has a switch: `--enable-fp32-lm-head` on SGLang and `--hf-overrides '{"head_dtype":"float32"}'` on vLLM, both passed through `*_EXTRA_ARGS` under compose (keep the single quotes in the vLLM value). The served weight stays bf16, so the sync is unaffected. Use them only with `use_chunked_grpo_logprobs: true`, since the full path scores bf16 and would then mismatch in the other direction ([size of the gap](../training-methods/async-grpo/performance.md#chunked-log-probs)).

**Memory.** On dedicated server GPUs, raise `--gpu-memory-utilization` / `--mem-fraction-static` to 0.9. Under
`isr_engine_reference`, serve at ≤ 0.80 or with a smaller `--max-num-batched-tokens`, because its
`prompt_logprobs` re-scores allocate outside the engine's memory profile. Do not pass `--enforce-eager`,
because the in-place sync keeps captured CUDA graphs valid and graph decode is several-fold faster on long
generations. On B200, pin `VLLM_ATTENTION_BACKEND=FLASH_ATTN` only where FlashInfer JIT-fails on compute
capability 10.0.

**Sync cadence.** Set `sync_weights_every_n_steps: 2–4` for slow environments
([Async GRPO](../training-methods/async-grpo/setup.md#weight-synchronization)).

## Coverage

These rows passed against a live server on Halo 1.2.0, or on the later version or image a row names, on one node with each server at TP=1 unless a row says otherwise.
A dash is a shape the code admits with no row on that engine.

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

An SGLang server under its own expert parallelism (`SGLANG_TP=2 SGLANG_EXTRA_ARGS="--ep-size 2"`) takes the sync
for Qwen3 MoE. gpt-oss does not work this way, as measured on SGLang 0.5.17 (not re-run on 0.5.22). It fails at
start under `--ep-size`, because its bf16 fused expert loader only narrows the TP dimension and copies the global
expert count into local storage (`_load_w2`).

## Troubleshooting

This table covers server-side symptoms. Trainer-side weight-sync errors (group address, port bind, transport
mismatch, SGLang cuMem) have their own rows in
[Troubleshooting](../reference/troubleshooting.md#symptom--cause--fix).

| Symptom | Cause → fix |
|---|---|
| Every completion hangs after a trainer died mid-sync, with vLLM's `/health` still 200 and SGLang's hanging too | SIGKILL (`docker rm -f`) skipped the client's `atexit` resume, so the engine stays paused. The next trainer refuses it at startup (`is PAUSED`, or `paused or wedged` after a 60 s probe on SGLang, which has no pause route) → POST `/resume` (vLLM) or `/continue_generation` (SGLang), or restart it if that sync had already streamed part of the model. On vLLM, the update session unloads the model when it opens and `/resume` then takes the engine down, so restart it |
| A server dies mid-run and the trainer goes on for minutes | Rollouts and the sync run out their timeouts first. A killed engine (`docker kill`, one server) raises 253–258 s after the fault on either engine at `rollout_connection_timeout: 180`, naming the server. A frozen one (`docker pause`, SGLang at 2 ranks) raises after about 20 minutes → let it raise or stop the run, then restart the server |
| Group formation times out, "1/2 clients joined" | A bridge network hides the rendezvous port → `network_mode: host` on both containers |
| `POST /destroy_weights_update_group` and `POST /end_weight_update` answer `400` as a trainer connects (SGLang) | The join's clean-up asking for a group and session an earlier trainer may have left; the trainer logs `holds no weight-update group or update session` → nothing to do ([Streaming and quiesce](#streaming-and-quiesce)) |
| First sync takes minutes, `/health` unanswered | One-time NCCL group init per server; the engine pauses mid-update → wait |
| 400 on every rollout (vLLM) | A reasoning cap without a reasoning parser → set `VLLM_REASONING_PARSER`; otherwise rollouts return zero tokens and the run trains on all-masked batches |
| `… hold '<marker>' … and the server parsed no call` at the second round | Wrong tool parser, or vLLM `--tool-call-parser` without `--enable-auto-tool-choice` ([parsers](#running-it)) |
| Log-ratio drifts on SGLang while the server log stays clean | The MoE loaders skip unmapped expert names without a warning → a clean log proves nothing; the construction gates are the guard |
| `RoutedExperts: Failed` (vLLM log) | Layerwise-reload patch missing → expert syncs silently reverted; rebuild (`make build-vllm`) |
| `/init_weight_transfer_engine` answers 500 (`NCCL error: unhandled cuda error`) while `/health` is 200 | Re-init patch missing → a stranded communicator per connection; rebuild and recreate the container |
| After a refused adapter load or a failed weight-sync call, the next one answers 500 with the earlier call's error (vLLM at tensor-parallel size above 1, either tag) | vLLM's multiprocess executor raises at the first failed reply and leaves the later workers' replies queued. Until the server restarts, every later call that all workers answer (an adapter load, `/init_weight_transfer_engine`, `/pause`, `/update_weights`, the session open and close) reads those workers' replies to an earlier call, so a call only a later worker refuses can answer 200 → restart the server after a refused call. The trainer's error for a refused adapter load says so |
