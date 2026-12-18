# Ray Cluster

Ray runs the rollout side of [Async GRPO with Environments](../training-methods/async-grpo/README.md).
Each training rank (one per training GPU) drives a pool of `EnvironmentActor` processes; an actor
plays one episode against the rollout servers and returns the trajectory with its reward. That is
Ray's entire job: weight sync and gradients go over NCCL, generation is HTTP to
[Rollout Servers](rollout-servers.md), and Ray carries only episode dispatch and results.

On a single node Ray configures itself. The implementation lives in
`halo/environments/rollouts/ray_actors.py` and the trainer's `_init_async_components`; the pin is
`ray[default] 2.58.x` (`pyproject.toml`). Terms: [glossary](../reference/glossary.md).

## Lifecycle

Every rollout rank (each TP/ETP group's leader, else every rank) calls `ray.init` and builds its own actor pool at
the start of `train()`, not at trainer construction. There is no shared coordinator rank, and a trainer that is built
but never trained starts no Ray. With `ray_address: null`, the default, each rank starts a local Ray instance; if
`RAY_ADDRESS` is exported or a `ray start` instance already runs on the host, `ray.init` joins that instead.

Three init settings differ from Ray's defaults:

- **The dashboard is off** (`include_dashboard=False`): Ray's dashboard/jobs API carries known
  RCE/DNS-rebinding CVEs (CVE-2023-48022, CVE-2025-62593), so a Ray instance Halo starts never
  opens port 8265. There is no YAML knob to re-enable it; monitor from the host shell instead
  ([Monitoring](#monitoring)).

    It governs only the instances `ray.init` starts. A head launched with `ray start` keeps its own setting
    ([Multi-node](#multi-node)).

- **No idle-worker prestart**: the rank starts or joins Ray through `ensure_ray_initialized`, which sets
  `RAY_prestart_worker_first_driver=0` for that `ray.init` call unless the variable is exported, so an instance the
  rank starts runs one worker per actor and no idle ones. A raylet reads the setting from its own environment as it
  starts, so like the dashboard setting it governs only the instances `ray.init` starts. [Multi-node](#multi-node)
  gives what the prestart costs and the export a `ray start` raylet needs.

- **Temp-dir fallback**: Ray's object-store socket is an AF_UNIX path with a cap of about 107 bytes, so when
  Ray's temp root (`RAY_TMPDIR`, else `TMPDIR`) is longer than 40 characters, Ray gets a short link
  under `/tmp` (`halo-ray-<uid>-<hash>`) to `<root>/ray` as its temp dir: the sockets take the short
  path, while the session logs and spilled objects stay on the root's volume.

Teardown runs in `train()`'s `finally`: the prefetch thread stops, cancelling the rounds still collecting (their
episodes run until the actor shutdown), every actor's `shutdown()` is
awaited sequentially, weight-sync communicators close. `ray.shutdown()` is never called; actors die
by reference counting. A truly wedged actor can stall this teardown; kill the trainer container if
exit hangs.

## The actor pool

`EnvironmentActor` is declared `@ray.remote(max_restarts=-1)` and nothing more:

- **Unlimited restarts**: actors are stateless between episodes, so a restarted actor beats a
  permanent hole in the round-robin. Episodes routed to a dead actor become masked rows (zero
  reward, excluded from the loss) rather than a crash.

    A pool that is wholly dead still halts the run: a step in which no episode anywhere in the world
    survived warns, and the second consecutive one raises (`EMPTY_ROLLOUT_STEP_LIMIT = 2`) rather
    than training on all-masked batches.

- **Default resources**: Ray reserves one CPU to place an actor, then releases it: a running actor
  is charged nothing. So Ray's scheduler never caps what the pool actually consumes; the environment does
  ([What bounds actor concurrency](#what-bounds-actor-concurrency)).

- **Asyncio actor**: episode methods are `async def`, so one actor serves up to Ray's default 1000
  concurrent calls. `max_concurrent_rollouts` caps each round's in-flight episodes. The pool size bounds them only past Ray's default of 1000 concurrent calls per async actor, where further calls queue.

- **Soft node affinity**: each rank pins its actors to its own node
  (`NodeAffinitySchedulingStrategy(soft=True, _spill_on_unavailable=True)`), so a shared cluster does
  not scatter one rank's pool cluster-wide, and placement never fails over it.

    `_spill_on_unavailable` is load-bearing: `soft` alone spills only when the node is dead or
    infeasible, so a live but saturated training node would pin every actor there and stall instead
    of spilling onto the CPU actor tier.

- **Environment build at start**: each actor builds its environment and reward scorers as the pool
  starts, so a constructor that fails on a node, or a `whitecircle` term whose key the node lacks, fails
  the run's start on every rank instead of erroring each episode there. A judge reads its key per
  request, so a node without it books outages instead
  ([Outages](../training-methods/grpo/rewards/README.md#outages)).

    A build that raises, a timeout of its own included, fails the start with the actor's error as Ray returns
    it: a `RayTaskError` that names `EnvironmentActor.build_scorers` and ends with the line of the error the
    actor raised. The placement error in the [Monitoring](#monitoring) table comes only from the start's own
    `episode_timeout` deadline.

The actor and the offline eval driver (`run_episode` in `halo/environments/rollouts/eval_runner.py`) play one
episode loop, `play_episode` in `halo/environments/rollouts/episode_loop.py`: reset, the per-turn caps, the step
context, the truncated close, the effort stamp and the cleanup. Both read replies with
`turn_from_chat_completion` (`halo/environments/rollouts/engine_wire.py`) and retry turns under `generate_turn`
(backoff, engine-abort re-issue). The actor keeps its own aiohttp transport and retryable-4xx rule, and turns any
fault in the episode into a masked row, except an episode that outgrew the served window, which keeps its row
([Context window](../training-methods/async-grpo/episodes.md#context-window)).

A turn the engine **aborts** is re-issued for the
same observation, up to `max_retries` times (default `3`), rather than stepped as a length cut; past
that the episode errors into a masked row.

Dispatch is round-robin over actors and over server URLs, one asyncio task per prompt, gated by a
semaphore of `max_concurrent_rollouts`. Unset, the cap is the larger of a train round's rows and
`eval_rollout_batch_size`, so a round runs in one wave, and it never falls below the rank's actor count. An explicit
cap below a round's rows warns with the wave count it implies. The aiohttp connector is unlimited (`limit=0`), so a request never queues inside it where the wait
would count against its deadline.

Each episode carries an `episode_timeout` deadline and each request a `request_timeout` deadline, both
counting engine-serving time only (a weight-sync pause is credited back:
[Rollout Servers](rollout-servers.md#weight-sync)). The actors read the pause off a zero-CPU clock
actor that the rank's `RolloutManager` feeds at every sync. A request whose deadline reads a dead clock actor fails
its episode into a masked row, and the clock actor restarts with no pause on record. On episode expiry the task is
canceled and the episode returns as a masked row.

The cancel is `ray.cancel(force=False)`, since Ray forbids force-cancel on async-actor tasks, so a
hard-wedged task is not killable. Any actor failure, `RayActorError` included, also becomes a masked
row; the in-flight episode is lost, not retried.

## Pool sizing

`rollout_actor_budget` (default 256) is an actor **budget**, split over the **rollout ranks**: every rank, or under
TP/ETP only each group's leader (`data_parallel_size` of them). A rank gets `budget // divisor` actors, at least 1:

- `ray_address: null`: the budget is **per node**. Each node's ranks start a local Ray, and the divisor is the rollout
  ranks on that node (`LOCAL_WORLD_SIZE ÷ TP/ETP group size`). The default is 32 actors per rank on 8 GPUs; a
  node never runs more than the budget, whatever the node count.
- `ray_address` set: the budget is the **cluster-wide total**, and the divisor is every rollout rank in the world. More
  rollout ranks than budget overshoots through the floor of 1.

A rank left with fewer than 4 actors, or fewer than its round's rows when that is less, logs a warning on rank 0 at
pool start naming the budget that gives each rank 4.

The split keys off the config field, not Ray's own `RAY_ADDRESS` environment variable. An exported `RAY_ADDRESS` joins
the cluster, since Ray substitutes it for the `address=None` Halo passes, while `ray_address: null` still has every
rank build the full pool. Set the config field.

Three cluster-wide totals bound a large run: the actors, the in-flight episodes and the per-node sandbox slots
([What bounds actor concurrency](#what-bounds-actor-concurrency)). In-flight episodes number
`rollout ranks × max_concurrent_rollouts` per round in flight, and `prefetch_depth` rounds plus a cold or eval round
can be in flight.

Under TP/ETP only each group's leader rolls out. A follower skips the acquire, the collection and the prefetch submit,
and starts no Ray pool. It takes the leader's results from the round entry's broadcast
(`_broadcast_object_from_tp_leader`), so every group rank tokenizes identical trajectories, while actor and
rollout-server load scale with `data_parallel_size`, not `world_size`. A follower still joins every fence and
collective the leader joins, writes its prefetch sidecar with no pending rounds and resubmits none on a resume.

Per-server load is `max_concurrent_rollouts × rollout ranks / num_servers` per round in flight
([Rollout Servers — Throughput](rollout-servers.md#throughput)).

Actors are async, so size the pool to the env's blocking per-episode cost, not to HTTP
concurrency. Sandbox-backed envs (`code_contests`, `swe`) are CPU-bound and bursty; search/MCP envs
are latency-bound, where more actors help only until the remote endpoint rate-limits.

Leave the default unless `async/mean_rollout_latency` rises while the rollout servers sit idle. The
trainer-side batch knobs live under
[Async GRPO with Environments — Batch construction](../training-methods/async-grpo/objective.md#batch-construction).

## What bounds actor concurrency

Ray does not bound it; the environment class does:

- **Sandbox-backed** (`code_contests`, `codeforces`, `swe`, any env with a `python`/code tool): a
  gate of `HALO_SANDBOX_MAX_CONCURRENCY` slots (default: the CPUs the process may use), per
  process. It gates `local` and `bubblewrap` only, not `remote`, `modal`, `baseten` or `daytona`.

    Each actor is its own process, so N actors on a node can run N × that many concurrent sandbox
    subprocesses unless the var is set so the slots sum to the core budget. Per-run rlimits and
    scratch sizing: [Sandboxes](../training-methods/async-grpo/environments/sandbox.md#concurrency-and-sizing).

- **Network-bound** (`qa_search`, `react_search`, `mcp`, open-book `exam_qa`): no gate; size against
  the search/MCP endpoint's rate limit, not against cores.

On a single node the actors inherit the trainer's environment, so `HALO_SANDBOX_*` set at launch
reaches them; on a shared cluster, [Multi-node](#multi-node) lists what to export.

## Multi-node

The intended large topology is a training node (or nodes), GPU-less CPU nodes for the actor tier,
and inference nodes for the rollout servers; the two deployment scenarios are drawn in
[Async GRPO with Environments — Multi-node deployment](../training-methods/async-grpo/setup.md#multi-node).
Start the cluster manually; there are no helper scripts:

```bash
export RAY_prestart_worker_first_driver=0                # on every node, before ray start
ray start --head --port=6379 --include-dashboard=false   # head node
ray start --address="head-node:6379"                     # each worker node
```

then set `ray_address: "head-node:6379"`. Pass `--include-dashboard=false` on the head: `ray start` turns the
dashboard on wherever the `ray[default]` dashboard dependencies are installed, as the pin installs them, and a
`ray.init` that joins the head cannot turn it off, so the head would serve the jobs API on 8265.

Export `RAY_prestart_worker_first_driver=0` before each `ray start` as well, since the raylet reads it from its own
environment. Without it the raylet starts one idle worker per CPU it counts when the first trainer rank joins. A worker
holds about 50 threads whatever the core count. The pool's actors take only a few of those workers, so on a 192-core
node the prestart adds about 9,600 threads, most of them in workers that stay idle. That can exhaust a container's
process limit ([Monitoring](#monitoring)).

Halo configures no other Ray ports; upstream defaults apply. Across nodes these must hold:

- **Rollout-server URLs must resolve from every actor node**: actors call the servers directly over
  HTTP. The trainer refuses a loopback URL in a run spanning several nodes, launch or Ray cluster: a scattered actor
  would reach another engine or none, and an engine on each node takes no push but the forwarding rank's.

- **Actor nodes need the environment's runtime**, not GPUs. The coding envs and `swe` need a sandbox and a large
  `TMPDIR`, where an SWE session's whole working tree lives for its episode. `react_search`, `qa_search` and
  open-book `exam_qa` need outbound network and the backend's key, and `mcp` needs `npx`/`uvx`. The per-env list:
  [Environments](../training-methods/async-grpo/environments/README.md).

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

The object store itself runs at Ray's defaults (about 30% of RAM, capped by `/dev/shm`), and Halo
configures no spilling. The standard launch passes `--ipc=host`, so the container sees the host's
`/dev/shm`, whose size caps the store, and `--shm-size` does not apply
([Docker → Standard training launch](docker.md#standard-training-launch)).

## Monitoring

The trainer logs three cumulative counters at every logging step, from `log()`: `async/total_rollouts`,
`async/cumulative_mean_rollout_latency` and `async/total_generation_tokens`. They accumulate from the per-episode
summaries the trainer already gathers across ranks each round, so they are job totals rather than one rank's pool.

No collective and no call into the actors happens inside `log()`. A `ray.get` fan-out there would
block this rank on single-threaded actors busy mid-rollout while its peers move on to the next NCCL
call, and NCCL then times out the job.

From the host, `ray status` shows cluster resources and PENDING actors, and `ray logs` shows actor stderr. Halo's
stack-dump helpers find torchrun PIDs only, and actor processes are children of the raylet, so attach with
`python scripts/profiling/py_spy_diag.py dump --pid <actor-pid>`. Actor PIDs show as `ray::EnvironmentActor` in
`ps`.

| Symptom | Cause → fix |
|---|---|
| Pool start raises: the actors `did not build their environments within episode_timeout` | Ray could not place every actor (no free CPU anywhere in the cluster; a saturated local node spills, it does not pin) or an environment constructor hangs → `ray status` for PENDING actors; free cores or lower `rollout_actor_budget`, or raise `episode_timeout` for a slow constructor |
| `ray.exceptions.RayActorError` in logs | Actor process died (OOM, native crash); the episode is masked and the actor restarts — check `ray logs`, reduce per-node concurrency if OOM |
| `(raylet) … pthread_create failed: Resource temporarily unavailable` and `Some workers of the worker process(…) have not registered within the timeout`; a rank then stops inside `ray.init` (`CoreWorker` construction in a stack dump) while its peers wait in the next collective | The container ran out of processes or threads while a raylet started workers, typically a `ray start` raylet prestarting one idle worker per CPU it counts → export `RAY_prestart_worker_first_driver=0` before `ray start` ([Multi-node](#multi-node)), or raise the limit: `pids.max` of the container's cgroup and of every cgroup above it, or lower `rollout_actor_budget`, since each actor is a Ray worker too |
| Rollouts fail with connection refused on some ranks only | Loopback/unresolvable server URL from an actor node → use routable hostnames in `rollout_server_configs` |
| Search/MCP env scores all zero on a shared cluster | Backend key or `npx`/`uvx` missing from the actor node's env → export before `ray start` |
| Sandbox runs queue far beyond core count | Per-process gate × many actors → set `HALO_SANDBOX_MAX_CONCURRENCY` so slots sum to cores |
| `episode_timeout` errors while the env is healthy | Deadline below real episode latency (long SWE sessions hit this first) → raise it; it must stay under the NCCL watchdog ([`episode_timeout`](../reference/configuration-reference.md#asyncrolloutconfig)) |
