# Ray Cluster

Ray runs the rollout side of [Async GRPO with Environments](../training-methods/async-grpo/README.md).
Each training rank (one per training GPU) manages a pool of `EnvironmentActor` processes. An actor
plays one episode against the rollout servers and returns the trajectory with its reward. Ray only
handles episode dispatch and results, while weight sync and gradients go over NCCL and generation goes
over HTTP to [Rollout Servers](rollout-servers.md).

On a single node, Ray configures itself. The implementation is in
`halo/environments/rollouts/ray_actors.py` and the trainer's `_init_async_components`, and Ray is
pinned to `ray[default] 2.58.x` in `pyproject.toml`. The [glossary](../reference/glossary.md) defines
the terms.

## Lifecycle

Every rollout rank (each TP/ETP group's leader, or every rank if there is no TP/ETP) calls `ray.init` and builds
its own actor pool at the start of `train()`, so a trainer that is built but never trained does not start Ray.
There is no shared coordinator rank. With `ray_address: null`, the default, each rank starts a local Ray instance,
unless `RAY_ADDRESS` is exported or a `ray start` instance is already running on the host, in which case
`ray.init` joins that.

Three init settings differ from Ray's defaults:

- **The dashboard is off** (`include_dashboard=False`): Ray's dashboard and jobs API have known RCE
  and DNS-rebinding CVEs (CVE-2023-48022, CVE-2025-62593), so Halo never opens port 8265 on a Ray
  instance it starts. There is no YAML knob to re-enable the dashboard, so monitor from the host
  shell instead ([Monitoring](#monitoring)).

    This setting governs only the instances `ray.init` starts. A head launched with `ray start` keeps its own setting
    ([Multi-node](#multi-node)).

- **No idle-worker prestart**: each rank starts or joins Ray through `ensure_ray_initialized`, which sets
  `RAY_prestart_worker_first_driver=0` for that `ray.init` call unless the variable is already exported, so an
  instance the rank starts runs one worker per actor and no idle ones. The raylet reads this setting from its
  own environment when it starts, so like the dashboard setting, it only governs instances that `ray.init`
  starts. See [Multi-node](#multi-node) for how many threads the prestart adds and what to export for a
  `ray start` raylet.

- **Temp-dir fallback**: Ray's object-store socket is an AF_UNIX path, which is capped at about 107
  bytes. When Ray's temp root (`RAY_TMPDIR`, else `TMPDIR`) is longer than 40 characters, Halo points
  Ray's temp dir at a short symlink under `/tmp` (`halo-ray-<uid>-<hash>`) to `<root>/ray`, so the
  sockets use the short path while the session logs and spilled objects stay on the root's volume.

Teardown runs in the `finally` block of `train()`. It stops the prefetch thread and cancels the rounds still
collecting (their episodes run until the actor shutdown), awaits every actor's `shutdown()` in sequence, and
closes the weight-sync communicators. It never calls `ray.shutdown()`, and the actors die by reference counting.
A wedged actor can stall this teardown, so kill the trainer container if exit hangs.

## The actor pool

`EnvironmentActor` is declared `@ray.remote(max_restarts=-1)`, with no other option:

- **Unlimited restarts**: the actors are stateless between episodes, so Ray restarts a dead one
  without leaving a permanent hole in the round robin. Episodes routed to a dead actor become masked
  rows (zero reward, excluded from the loss) and do not crash the run.

    A pool that is wholly dead still halts the run. If no episode on any rank survives a step, Halo
    logs a warning, and raises on the second consecutive empty step (`EMPTY_ROLLOUT_STEP_LIMIT = 2`),
    so the run does not train on all-masked batches.

- **Default resources**: Ray reserves one CPU to place an actor and then releases it, so a running actor
  is not charged anything. This means Ray's scheduler never caps what the pool can use, but the
  environment does ([What bounds actor concurrency](#what-bounds-actor-concurrency)).

- **Asyncio actor**: episode methods are `async def`, so each actor can serve up to Ray's default of 1000
  concurrent calls. `max_concurrent_rollouts` caps the number of episodes in flight per round. The pool size only
  bounds them beyond those 1000 calls per actor, where further calls queue.

- **Soft node affinity**: each rank pins its actors to its own node
  (`NodeAffinitySchedulingStrategy(soft=True, _spill_on_unavailable=True)`), so a shared cluster does
  not scatter one rank's pool cluster-wide, and the affinity never makes a placement fail.

    `_spill_on_unavailable` is required since `soft` alone only spills when a node is dead or
    infeasible. Without it, a live but saturated training node would pin every actor to itself and
    stall, instead of spilling to the CPU actor tier.

- **Environment build at start**: each actor builds its environment and reward scorers when the pool
  starts, so a constructor that fails on a node, or a `whitecircle` term whose key that node lacks,
  fails the run's start on every rank rather than erroring each episode on that node. A judge reads its
  key per request, so a node without it records outages instead
  ([Outages](../training-methods/grpo/rewards/README.md#outages)).

    If the build raises, including from its own timeout, the start fails with the actor's error as Ray
    returns it, a `RayTaskError` that names `EnvironmentActor.build_scorers` and ends with the line of the
    error the actor raised. Only the start's own `episode_timeout` deadline produces the placement error in
    the [Monitoring](#monitoring) table.

The actor and the offline eval driver (`run_episode` in `halo/environments/rollouts/eval_runner.py`) both play
one episode loop, `play_episode` in `halo/environments/rollouts/episode_loop.py`, which handles the reset, the
per-turn caps, the step context, the truncated close, the effort stamp and the cleanup. Both also read replies
with `turn_from_chat_completion` (`halo/environments/rollouts/engine_wire.py`) and retry turns under
`generate_turn` (backoff, engine-abort re-issue). The actor keeps its own aiohttp transport and retryable-4xx
rule, and turns any fault in the episode into a masked row, except when the episode outgrew the served window, in
which case it keeps its row ([Context window](../training-methods/async-grpo/episodes.md#context-window)).

A turn the engine aborts is re-issued for the
same observation, up to `max_retries` times (default `3`), and is not stepped as a length cut. Past
that the episode errors into a masked row.

Dispatch is round-robin over actors and over server URLs, with one asyncio task per prompt, gated by a semaphore of
`max_concurrent_rollouts`. If unset, the cap is the larger of a train round's rows and `eval_rollout_batch_size`, so
a round runs in one wave, and it never falls below the rank's actor count. If you set an explicit cap below a
round's rows, Halo warns with the wave count it implies. The aiohttp connector is unlimited (`limit=0`), so a
request never queues inside it, where the wait would count against its deadline.

Each episode has an `episode_timeout` deadline and each request has a `request_timeout` deadline. Both count
engine-serving time only, so a weight-sync pause is credited back
([Rollout Servers](rollout-servers.md#weight-sync)). The actors read the pause from a zero-CPU clock actor that the
rank's `RolloutManager` feeds at every sync. If a request's deadline reads a dead clock actor, its episode fails
into a masked row, and the clock actor restarts with no pause on record. If the episode expires, the task is
canceled and the episode returns as a masked row.

The cancel is `ray.cancel(force=False)`, since Ray forbids force-cancel on async-actor tasks, so a
hard-wedged task cannot be killed. Any actor failure, including `RayActorError`, also becomes a
masked row, and the in-flight episode is lost and not retried.

## Pool sizing

`rollout_actor_budget` (default 256) is an actor **budget**, split over the **rollout ranks**: every rank, or under
TP/ETP only each group's leader (`data_parallel_size` of them). A rank gets `budget // divisor` actors, at least 1:

- `ray_address: null`: the budget is **per node**. Each node's ranks start a local Ray, and the divisor is the rollout
  ranks on that node (`LOCAL_WORLD_SIZE ÷ TP/ETP group size`). The default is 32 actors per rank on 8 GPUs; a
  node never runs more than the budget, whatever the node count.
- `ray_address` set: the budget is the **cluster-wide total**, and the divisor is every rollout rank in the world. With
  more rollout ranks than budget, the floor of 1 actor per rank overshoots it.

A rank left with fewer than 4 actors, or fewer than its round's rows when that is less, logs a warning on rank 0 at
pool start naming the budget that gives each rank 4.

The split is decided by the config field, not Ray's own `RAY_ADDRESS` environment variable. If you export
`RAY_ADDRESS`, Ray substitutes it for the `address=None` Halo passes and the rank joins the cluster, but with
`ray_address: null` every rank still builds the full pool. Set the config field.

A large run is bounded by three cluster-wide totals: the actors, the in-flight episodes and the per-node sandbox
slots ([What bounds actor concurrency](#what-bounds-actor-concurrency)). The in-flight episodes are
`rollout ranks × max_concurrent_rollouts` per round in flight, and `prefetch_depth` rounds plus a cold or eval round
can be in flight.

Under TP/ETP only the leader of each group rolls out. A follower skips the acquire, the collection and the prefetch
submit, starts no Ray pool, and takes the leader's results from the round entry's broadcast
(`_broadcast_object_from_tp_leader`). Every rank in the group therefore tokenizes identical trajectories, and actor
and rollout-server load scale with `data_parallel_size`, not `world_size`. A follower still joins every fence and
collective the leader joins, writes its prefetch sidecar with no pending rounds and resubmits none on a resume.

Per-server load is `max_concurrent_rollouts × rollout ranks / num_servers` per round in flight
([Rollout Servers → Throughput](rollout-servers.md#throughput)).

Actors are async, so HTTP concurrency does not determine the pool size. Size the pool to the
environment's blocking cost per episode. Sandbox-backed environments (`code_contests`, `swe`) are
CPU-bound and bursty. Search and MCP environments are latency-bound, and adding more actors there only
helps until the remote endpoint rate-limits.

Leave the budget at its default unless you see `async/mean_rollout_latency` rise while the rollout servers are idle.
See
[Async GRPO with Environments → Batch construction](../training-methods/async-grpo/objective.md#batch-construction)
for the trainer-side batch knobs.

## What bounds actor concurrency

The environment class is what limits it, and Ray does not:

- **Sandbox-backed** (`code_contests`, `codeforces`, `swe`, any env with a `python`/code tool): a
  gate of `HALO_SANDBOX_MAX_CONCURRENCY` slots (default: the CPUs the process may use), per
  process. It gates only `local` and `bubblewrap`; `remote`, `modal`, `baseten` and `daytona` are ungated.

    Each actor runs in its own process, so N actors on a node can run N × that many concurrent sandbox
    subprocesses, unless you set the variable so that the slots sum to the core budget.
    [Sandboxes](../training-methods/async-grpo/environments/sandbox.md#concurrency-and-sizing) covers per-run
    rlimits and scratch sizing.

- **Network-bound** (`qa_search`, `react_search`, `mcp`, open-book `exam_qa`): these have no gate, so
  size them against the rate limit of the search or MCP endpoint, not against cores.

On a single node the actors inherit the trainer's environment, so `HALO_SANDBOX_*` set at launch
reaches them; on a shared cluster, [Multi-node](#multi-node) lists what to export.

## Multi-node

The intended large topology is a training node (or nodes), GPU-less CPU nodes for the actor tier,
and inference nodes for the rollout servers.
[Async GRPO with Environments → Multi-node deployment](../training-methods/async-grpo/setup.md#multi-node)
draws the two deployment scenarios.
Start the cluster manually; there are no helper scripts:

```bash
export RAY_prestart_worker_first_driver=0                # on every node, before ray start
ray start --head --port=6379 --include-dashboard=false   # head node
ray start --address="head-node:6379"                     # each worker node
```

Then set `ray_address: "head-node:6379"`. Pass `--include-dashboard=false` on the head, because `ray start`
enables the dashboard wherever the `ray[default]` dashboard dependencies are installed, and the pin installs
them. A `ray.init` that joins the head cannot disable it, so the head would expose the jobs API on port 8265.

Export `RAY_prestart_worker_first_driver=0` before each `ray start` too, since the raylet reads it from its own
environment. Without it, the raylet starts one idle worker per CPU it counts when the first trainer rank joins. A
worker holds about 50 threads regardless of core count, and the actors in your pool need only a few workers, so on a
192-core node the prestart adds about 9,600 threads, most of them in workers that sit idle. That can exhaust a
container's process limit ([Monitoring](#monitoring)).

Halo configures no other Ray ports, so upstream defaults apply. Across nodes, these must hold:

- **Rollout-server URLs must resolve from every actor node**: the actors talk to the servers directly over HTTP.
  The trainer refuses a loopback URL in a run whose launch or Ray cluster spans several nodes, because an actor
  on another node would reach a different engine or none, and with an engine on each node only the forwarding
  rank's would get weight pushes.

- **Actor nodes need the environment's runtime** and no GPU. The coding environments and `swe` need a sandbox and
  a large `TMPDIR`, which holds the whole working tree of an SWE session for its episode. `react_search`,
  `qa_search` and open-book `exam_qa` need outbound network and the backend's key, and `mcp` needs `npx`/`uvx`.
  [Environments](../training-methods/async-grpo/environments/README.md) lists what each environment needs.

- Every module a custom environment's factory reaches must import on each actor node
  ([Register it](../training-methods/async-grpo/environments/custom.md#register-it)).

- **Actor processes inherit the `ray start` daemon's environment, not the trainer's.** Export these before
  `ray start` on each node: `TMPDIR`, the search and MCP keys (`SERPER_API_KEY`, `BRAVE_API_KEY`, `TAVILY_API_KEY`,
  `KEENABLE_API_KEY`), a hosted sandbox's credentials, any HF or proxy variables, and the reward terms' keys, since
  the actors score the terms themselves (a judge's `OPENROUTER_API_KEY`, `OPENAI_API_KEY` or `api_key_env`, and
  `WHITECIRCLE_API_KEY`). Of the trainer's variables only
  `HALO_SANDBOX_BACKEND`, `HALO_SANDBOX_URL`, `HALO_SANDBOX_REPL` and `HALO_SANDBOX_MAX_CONCURRENCY`
  travel with the job to remote actors.

## Data through the object store

Episode results are the heavy Ray payload: a full multi-turn trajectory with token ids, per-token
logprobs, and, under
[R3 routing replay](../training-methods/async-grpo/objective.md#routing-replay),
the routing mask, which stays base64-encoded end to end and so remains compact on this path. The
trainer gathers lightweight per-episode summaries across ranks, never full trajectories.

The object store itself uses Ray's defaults, about 30% of RAM, capped by `/dev/shm`, and Halo does
not configure spilling. The standard launch passes `--ipc=host`, so the container sees the host's
`/dev/shm`, which is what caps the store, and `--shm-size` does not apply
([Docker → Standard training launch](docker.md#standard-training-launch)).

## Monitoring

At every logging step, `log()` logs three cumulative counters: `async/total_rollouts`,
`async/cumulative_mean_rollout_latency` and `async/total_generation_tokens`. They accumulate from the per-episode
summaries the trainer already gathers across ranks each round, so they are totals for the job.

No collective or actor call happens inside `log()`. A `ray.get` fan-out there would block this rank
on single-threaded actors that are busy mid-rollout while its peers move on to the next NCCL call,
and NCCL would time out the job.

From the host you can run `ray status` to see cluster resources and PENDING actors, and `ray logs` to see actor
stderr. Halo's stack-dump helpers only find torchrun PIDs, and actor processes are children of the raylet, so
attach with `python scripts/profiling/py_spy_diag.py dump --pid <actor-pid>`. Actor PIDs show up as
`ray::EnvironmentActor` in `ps`.

| Symptom | Cause → fix |
|---|---|
| Pool start raises: the actors `did not build their environments within episode_timeout` | Ray could not place every actor (no free CPU anywhere in the cluster; a saturated local node spills, it does not pin) or an environment constructor hangs → `ray status` for PENDING actors; free cores or lower `rollout_actor_budget`, or raise `episode_timeout` for a slow constructor |
| `ray.exceptions.RayActorError` in logs | Actor process died (OOM, native crash); the episode is masked and the actor restarts — check `ray logs`, reduce per-node concurrency if OOM |
| `(raylet) … pthread_create failed: Resource temporarily unavailable` and `Some workers of the worker process(…) have not registered within the timeout`; a rank then stops inside `ray.init` (`CoreWorker` construction in a stack dump) while its peers wait in the next collective | The container ran out of processes or threads while a raylet started workers, typically a `ray start` raylet prestarting one idle worker per CPU it counts → export `RAY_prestart_worker_first_driver=0` before `ray start` ([Multi-node](#multi-node)), or raise the limit: `pids.max` of the container's cgroup and of every cgroup above it, or lower `rollout_actor_budget`, since each actor is a Ray worker too |
| Rollouts fail with connection refused on some ranks only | Loopback/unresolvable server URL from an actor node → use routable hostnames in `rollout_server_configs` |
| Search/MCP env scores all zero on a shared cluster | Backend key or `npx`/`uvx` missing from the actor node's env → export before `ray start` |
| Sandbox runs queue far beyond core count | Per-process gate × many actors → set `HALO_SANDBOX_MAX_CONCURRENCY` so slots sum to cores |
| `episode_timeout` errors while the env is healthy | Deadline below real episode latency (long SWE sessions hit this first) → raise it; it must stay under the NCCL watchdog ([`episode_timeout`](../reference/configuration-reference.md#asyncrolloutconfig)) |
