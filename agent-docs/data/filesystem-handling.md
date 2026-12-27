# Filesystem Handling

When multiple ranks download a model, load a dataset, or create a directory, one rank goes first and the others read from the result. Halo picks the coordination scope from whether nodes share a filesystem, with separate control over the read and write sides.

## Env vars

| Var | Governs |
|-----|---------|
| `DIST_SHARED_FILESYSTEM` | Umbrella both sides fall back to; shared unless set |
| `DIST_INPUT_SHARED_FILESYSTEM` | Read side: model/dataset downloads, dataset map/pack, HF caches |
| `DIST_OUTPUT_SHARED_FILESYSTEM` | Write side: checkpoints, `run.log`, dumped artifacts |

See [Environment variables](../reference/configuration-reference.md#environment-variables) for the defaults and
the other `DIST_*` knobs. Each is read through `env_flag`, which treats `1`, `true`, `yes` and `on` as true and
`0`, `false`, `no` and `off` as false (case-insensitive). Any other value, including a typo, warns and returns
the default. An empty value returns the default silently, so a side var set to `""` still falls back to the
umbrella. A recognized value wins over the umbrella in either direction.

Shared suits NFS, Lustre or GPFS: global rank 0 goes first, and all other ranks wait, then read the result.
Non-shared suits per-node local NVMe (cloud, RunPod): each node's local rank 0 works independently, in parallel.

All three must agree on every rank, since they pick the coordination scope. If they differed,
participants of one tag would land in two different scopes and never see each other's keys.
`init_distributed()` therefore broadcasts global rank 0's resolved values for all three
(`resolve_shared_filesystem_consensus()`) and memoizes them. A rank whose own env disagreed warns.

At startup, on multi-node runs only, the output declaration is also checked against the filesystem itself
(`verify_output_filesystem_sharing`). Global rank 0 writes a sentinel under `output_dir`, and every rank looks for
it, waiting up to `DIST_FS_PROBE_TIMEOUT_SECONDS` if the declaration is shared and not at all if per-node. Either
contradiction raises, naming the var to set. A shared mount whose attribute cache outlasts the budget (a larger
`actimeo` or `acdirmax`, or `lookupcache` caching the negative lookup) reads as unshared until the budget is raised.
Declaring it per-node instead would race the writers on every node.

The entry scripts probe before resume detection, and every trainer probes again at construction, so a Python-API run
is checked too. A directory already probed in the process is not probed twice.

If the output is declared shared but is not visible to some rank, only global rank 0 writes
`trainer_state.json` and the save-rank sidecars, so a resume finds every checkpoint incomplete on the other
nodes. If it is declared per-node but is visible everywhere, every node's local rank 0 writes the same
checkpoint paths concurrently.

Every training script checks the input declaration the same way (`verify_input_filesystem_sharing`),
right after `init_distributed()` and before its first Hub read. Global rank 0 writes a sentinel under
`HF_HUB_CACHE` and `HF_DATASETS_CACHE` in one round. If the input is declared shared but is not visible
on the other nodes, those nodes read caches that nobody filled, so their Hub reads fail and each of their
ranks recomputes every dataset map. If it is declared per-node but is visible everywhere, every node's
local rank 0 fills the same cache files at the same time. A cache that global rank 0 cannot write (a
read-only, pre-staged mount) is filled by nobody and is skipped. The one declaration covers both caches,
so both must be on the same kind of storage. An explicit `HF_DATASETS_CACHE` does not follow `HF_HOME`.

The split exists because input and output can need opposite settings on a multi-node run over a slow or flaky
shared mount (NFS/EFS). Input needs to be per-node, because global rank 0 writing the HF and dataset caches and
remote ranks reading those same inodes is a read-after-cross-node-write that NFS surfaces as
`OSError: [Errno 116] Stale file handle`.

Shared output works because each checkpoint file has one writer, per-rank dumps are separate files, and
a shared mount gives you one authoritative copy without a post-hoc gather. You get that combination by
setting `DIST_INPUT_SHARED_FILESYSTEM=0` and leaving the umbrella at its shared default.

## Coordination primitives

The primitives live in `halo/runtime/filesystem.py` (the shared-FS flags, the writer and reader rank predicates,
main-first ordering, `fs_aware_makedirs`, the output-FS probe), `halo/runtime/consensus.py` (the
c10d-store phase, the store and collective rejection joins, `barrier_on_exit`) and `halo/runtime/load_coordination.py`
(the per-node load throttle and its world join).

- `fs_aware_main_first(tag, timeout=None)` is a context manager that makes the body run
  main-rank-first. Every rank runs the body, but the main rank goes first on its own and fills the
  cache, so the others find it there when they run the same code.

    The scope is set by the input flag. If it is shared, the main rank is global rank 0 and all other
    ranks wait. If it is non-shared, the main rank is local rank 0 on each node, only that node's ranks
    wait, and the nodes proceed in parallel. Use it to wrap any download or cache-writing block.

    Waiters block on a c10d key-value store key rather than in a collective. The body is unbounded
    single-rank work, for example a 100B+ `snapshot_download`, and blocking in a collective would
    trip the NCCL watchdog (`DIST_NCCL_TIMEOUT_MINUTES`) on the waiting peers. The wait is bounded by
    `DIST_STORE_TIMEOUT_HOURS`.

    This bounds only the main rank's work. There is no trailing join, so the main rank's own wait for the
    peers is whatever collective comes next, bounded by the watchdog in minutes.

    A misdeclared input flag (shared declared over per-node storage) would leave the peers with a cache they
    cannot see. The input probe refuses that declaration at startup, and Halo's model and dataset loads do
    not rely on this primitive alone either. A model load joins every rank's view of the source and raises on
    every rank if some cannot see it. A dataset load runs on `run_load_rank_first` (below), whose second
    phase is store-joined too, so each peer that cannot see the load rank's cache redoes the download or map
    itself, under the store bound. The ranks then agree on what they loaded, so they hold the same rows, at
    up to one copy of the work per rank.

    The body must not issue a collective, directly or through a helper (`ensure_cache_dir()` and
    `fs_aware_makedirs()` both join across ranks). The peers are waiting on a store key while the main
    rank runs the body, with no matching collective, so the main rank would block alone.

    Every rank must also reach a given `tag` the same number of times and in the same order, so keep
    one tag per call site and never enter one from a rank-dependent branch.

- `hub_metadata_main_first(tag, fetch)` runs `fs_aware_main_first` around a single hub-metadata read
  (`config.json`, a processor config) and returns `fetch(local_files_only=...)`'s result. Tags live under
  `hub_meta/`. Off the load rank `fetch` is told `local_files_only=True`, so it reads the cache that the
  main rank of its scope has just filled, and each scope queries the Hub only once.

    Its timeout is 30 minutes, since a metadata fetch that slow is a dead endpoint. It also resolves the shared-filesystem consensus itself if that has not happened yet, since these reads can happen before `init_distributed()`, and a split scope would put the tag's participants where they never see each other's keys.

- `throttled_load_within_node(max_concurrent)` is a store-coordinated throttle that lets at most
  `max_concurrent` ranks per node through at a time. `joined_node_load(what, max_concurrent)` wraps it
  with an exit joined over the store and backs `max_concurrent_loading` at model load
  ([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)). It is bounded by the
  same `DIST_STORE_TIMEOUT_HOURS`.

- `is_shared_filesystem()`, `is_input_shared_filesystem()` and `is_output_shared_filesystem()` return the
  resolved modes, for picking `is_global_main_process()` or `is_local_main_process()` directly.

- `is_fs_load_rank()` says whether this rank performs shared read-side work (downloads, cache fill,
  the coordinated dataset map), following the input flag.

- `is_fs_save_rank()` says whether this rank writes shared files, following the output flag. On a shared
  output only global rank 0 writes, which avoids the NFS write race. On a non-shared one each node's local
  rank 0 writes its own copy.

    Every gathered or sharded save, the `run.log` tee, and `fs_aware_makedirs` by default route their
    writer choice through it. On a shared output filesystem a gathered EP save adds the first
    `HALO_CHECKPOINT_WRITERS_PER_NODE` local ranks of every node as writers of its
    EP layers. The non-expert tensors stay with the save rank.

- `fs_aware_makedirs(path, writer_rank=is_fs_save_rank)` creates the directory on the right rank, and
  `barrier_on_exit` makes a read-only or full volume raise on every rank. `ensure_cache_dir` creates
  `HF_DATASETS_CACHE` on the local main rank of each node, which is also how it works on shared
  storage, where a second `makedirs` on the same directory is a no-op.

- `reject_across_ranks(local_reason, what, exc_type=RuntimeError)` is the collective you call to join a
  rank-gated body. Every rank calls it, passing its own reason or `None`. If any rank has a reason,
  every rank raises the same `exc_type`, reporting how many ranks failed, which ones, and the first
  one's reason.

    Pass `exc_type` when you want to keep your own error contract (e.g. a config gate that documents
    `ValueError`). Use it in place of a barrier when one rank does work the others wait on, so a
    failure there aborts the job instead of leaving the others stuck in the barrier until the
    watchdog fires.

- `barrier_on_exit(what)` is the context-manager form, for use around a rank-gated write. It records
  the body's exception, then joins it via `reject_across_ranks` where a barrier would stand (one
  all-reduce, so collective order matches a barrier's). The failing rank re-raises its own exception,
  and every peer raises a `RuntimeError` naming the failing ranks. The checkpoint sidecars, adapter
  writes, index writes and the attention warm-up all use it.

- `gather_rank_reasons(local_reason)` is the same gather, but without the raise, for callers that do
  not always raise on failure. Every rank gets the world's reasons, indexed by rank, and
  `gathered_failure_summary(reasons, what)` turns them into the message that `reject_across_ranks`
  raises. The optimizer-shard resume uses this to decide whether to raise or warm restart.

- `run_on_rank0_raising_everywhere(step, describe, exc_type=RuntimeError)` is the same join for work one rank does
  for the world (an external-backend probe, a rollout-server preflight). `step` runs on global rank 0
  alone and its failure is broadcast, so every rank raises `exc_type(describe(error))` together. On rank 0
  it chains the original exception.

- `store_reject_across_ranks(tag, local_reason, what, exc_type=RuntimeError, timeout=None)` is the same
  contract over the c10d store rather than a collective, for joins whose preceding work is unbounded
  single-rank time (a fresh-cache dataset map, a first-run shard download).

    Peers wait on store keys for up to `DIST_STORE_TIMEOUT_HOURS` (or the explicit `timeout`), not the
    NCCL watchdog. It is world-scoped and follows the same rule as a collective: every rank calls it,
    with the same tags in the same order.

    Each rank counts itself in on a single arrival counter, and the last arrival sets the one key the
    others wait on. A failing rank first writes its reason into a numbered slot, which every rank reads
    in a single `multi_get` once they have all arrived. A clean join costs each rank a constant number
    of store requests, O(world) in total on the one store server. A failed one adds each rank's read of
    the failing ranks' slots, O(failures × world) in total.

    The coordinated dataset ops and the sharded-dataset loads go through it, as does
    `DeferredRankFailure.store_reject(tag)` when closing a deferred region. The checkpoint savers use it after the
    per-rank optimizer and sharded-EP shard writes, the gathered save's last part and index, and each pipeline stage's
    parts.

    A rank that dies between joins leaves its peers waiting on the store for the full bound rather
    than the watchdog minutes. The timeout diagnostic names the tag, how many ranks arrived and the
    knob. The launcher's elastic agent usually reaps the group first.

```python
from halo.runtime.filesystem import fs_aware_main_first

with fs_aware_main_first("teacher_model"):
    snapshot_download(teacher_repo_id)   # one rank fetches; the rest read the populated cache
```

- `run_load_rank_first(work, operation_name)` (`halo/data/pipeline/coordinated_map.py`) sequences
  read-side data work. The `is_fs_load_rank()` ranks run `work`, every rank joins on the store, then the
  other ranks run it against the cache and every rank joins again.

    Unlike with `fs_aware_main_first`, a failure on the first run is never retried by the other ranks. The
    join raises the cause on every rank, so a failure on one node takes down every node with the cause,
    and no node is left stuck in its next collective.

> [!WARNING]
> **The coordinated dataset ops are already ordered, so never nest them**
>
> Every coordinated dataset op (`coordinated_map`, `coordinated_filter`, the whole-source load, the pack,
> the flatten) runs through `run_load_rank_first`, which already orders the ranks.

The store joins wait under `DIST_STORE_TIMEOUT_HOURS` instead of the NCCL watchdog, so either side
can wait out the other's unbounded work (the writer's fresh-cache map, or a peer's full recompute
under a misdeclared input flag).

Wrapping a coordinated op in a main-first block (`local_main_process_first()`, `fs_aware_main_first`) breaks it.
The block holds its peers outside the body, so the op's `ensure_cache_dir` barrier and store joins land at
different sequence positions on the main rank and its peers.

The barrier then lines up with the wrong collective, or it blocks alone against a store-key wait, and
the store joins, which every rank has to enter equally often, are off by one from then on.
`tests/cpu/data/test_coordinated_op_not_main_first.py` fails if any call site nests one.

## Where it is applied

| Area | Side | File | Notes |
|------|------|------|-------|
| Model downloads | input | `halo/model_loading/parallel/model_source.py` | `resolve_model_source()` runs the `snapshot_download` fetch in `fs_aware_main_first`, then joins every rank's view of the source over the store and agrees the commit; a source some ranks cannot see raises on every rank ([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)) |
| Dataset loading | input | `halo/data/sources/loading.py` | `run_load_rank_first` wraps the source load (S3, Hub, or local) and the train/test split. A Hub source loads on the load rank of each scope alone, which hands that scope its memory-mapped copy (the pickle of its tables, file paths under the probed `HF_DATASETS_CACHE`), so the other ranks make no Hub request. A rank that cannot open those files raises on every rank, so a shared `HF_DATASETS_CACHE` must be mounted at the same path on every node, which the startup probe does not check. The preprocessed-dataset probe runs once per filesystem scope (`agree_input_probe_across_ranks`) and its verdict is shared. If the probe raises, its cause is raised on every rank. A sharded dataset coordinates per shard with a file lock instead, and joins the world over the store so one rank's shard failure aborts every rank with the cause |
| Dataset map / filter | input | `halo/data/pipeline/coordinated_map.py` | `coordinated_map` / `coordinated_filter` — self-ordering, see the warning above |
| Dataset packing | input | `coordinated_pack` (`coordinated_map.py`) | `coordinated_dataset_operation` around a deterministic `cache_file_name`, on the map worker count. Each worker packs whole 1000-row batches, the unit TRL's `pack_dataset` packs alone, so per-node load ranks with different CPU counts pack the same rows. Unguarded, `pack_dataset` materializes a full corpus copy per rank |
| Tree rows | input | `prepare_tree_dataset` (`halo/data/pipeline/tree_rows.py`) | A run of rows that a map-worker boundary cuts becomes two trees, so the rows depend on the worker count. Every rank builds them with the smallest count of any rank, and the cache name holds that count, so per-node load ranks with different CPU counts build the same rows and never serve a cache built on another count |
| TRL dataset preparation (DPO message rows, KTO, BT reward) | input | `halo/trainers/trl_dataset_prep.py` (`TRLDatasetPrepMixin`) | `coordinated_dataset_transform` (`coordinated_map.py`): the load rank runs TRL's `_prepare_dataset` with its `main_process_first` barriers disabled and the map cache off, then publishes the result as `HF_DATASETS_CACHE/transform-<md5>`, keyed on the rows, the tokenizer and every training argument but the run's identity. The rest load it. Its intermediate maps write to a staging directory next to that copy (`transform-<md5>.tmp-<uuid>`, through `scratch_dataset_maps`), removed when the preparation ends, rather than `$TMPDIR`. Unguarded, TRL would hold the peers in an NCCL barrier for the whole tokenization and write a full copy per rank per run. DPO's rendered text rows take `coordinated_map` and `coordinated_filter` instead ([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)). |
| EP lazy model loading | input | `halo/model_loading/parallel/lazy_plan.py` | A shared prologue orders the meta-device instantiation main-rank-first; each rank then slices its expert range from the safetensors shards |
| Checkpoint saves | output | `halo/checkpoint/parallel/ep.py`, `halo/checkpoint/parallel/save.py`, `halo/trainers/loop/checkpointing.py` | Writer-rank selection via `is_fs_save_rank()`, with HF's `save_on_each_node` aligned to it ([Checkpoints → Multi-node](../reference/checkpoints.md#multi-node)); a non-shared output FS also rejects a multi-node sharded-EP save (the per-rank expert shards are keyed by global rank and would scatter across nodes' local disks with no gather path) |
| Optimizer shards and meta | output | `halo/checkpoint/parallel/optimizer.py` | Every rank writes its own `optimizer_shard_<rank>.pt` and the save rank(s) write `optimizer_meta.pt`, so each node's directory carries its own meta. A resume needs each rank's own shard on its node ([Checkpoints](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)), and one under another layout every shard that overlaps the rank's slices ([Resuming under another layout](../reference/checkpoints.md#resuming-under-another-layout)). Multi-group EP replica dedup runs on a shared output FS only |
| Trainer sidecars | output | `halo/trainers/reference_logps.py`, `halo/trainers/grpo/environmental/async_rollouts.py` | `reference_logps.pt` from the save rank(s), `prefetch_pending-<rank>-of-<world>.pt` from every rank. Each read is rank-joined (`consensus_read`), so a node without its copy fails the resume everywhere |
| Offline GRPO reference scratch | output | `halo/trainers/grpo/offline/reference_cache.py` | `_reference_cache/<launch>/` under `output_dir`: the save rank(s) append and merge the scores, and every rank memory-maps the merged file from its own node's copy. Needs an output filesystem that appends and memory-maps; lifetime and cleanup: [Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model) |
| `run.log` tee | output | `halo/entrypoints/run_setup.py` | Same `is_fs_save_rank()` predicate as the checkpoint writers, so two nodes can never both hold one `run.log` |
| Checkpointing-plan record | output | `halo/callbacks/gradient_checkpointing_plan.py` | `_halo_run_plan.json` in `output_dir` from the save rank(s); each rank reads its own node's copy and the world takes the highest recompute floor any copy sets ([GradientCheckpointingPlanCallback](../training-methods/callbacks.md#gradientcheckpointingplancallback)) |
| Directory creation | either | `fs_aware_makedirs()` | Output dirs on the save rank by default; `HF_DATASETS_CACHE` on each node's local main rank |

## Storage layout

Fresh-run output-dir validation ignores Halo's run logs, filesystem probes, the checkpointing-plan
record and `_reference_cache/` scratch, including NFS `.nfs*` remnants inside it. Checkpoints and unrelated
contents still require a resume, `overwrite_output_dir: true`, or a different output directory.

Put read-only models and datasets on shared storage, and put the HF cache and temp files on local
NVMe.

```bash
export DIST_INPUT_SHARED_FILESYSTEM=0    # the caches are per-node; outputs keep the shared default
export HF_HOME=/local/hf_cache
export HF_DATASETS_CACHE=/local/hf_cache/datasets
export TMPDIR=/local/tmp
```

`HF_DATASETS_CACHE` grows without bound across config sweeps. Each distinct (function, tokenizer, knobs,
dataset, library-version) tuple leaves a permanent `cache-*.arrow` set, plus `packed_*.arrow` for each
packing shape, a `split-*.arrow` pair for each `test_size` split (written to the cache, never the source
dataset, so a read-only dataset still loads), a `transform-*` directory for each TRL preparation and a
`flattened-*.arrow` for each filtered split that takes
[cached teacher targets](../training-methods/distillation/teacher-distillation.md#cached-teacher-targets) or
DPO's [precomputed reference log-probs](../training-methods/preference/dpo.md#reference-model).
`hf cache prune` only reclaims the hub cache, so delete the directory to reclaim the rest. Every cache name
is deterministic, so the next run rebuilds exactly what it needs.

To avoid shared-FS bottlenecks, pre-stage models and datasets to local NVMe before training. Use
`snapshot_download(repo_id, local_dir=...)` on each node (parallel under `DIST_SHARED_FILESYSTEM=0`)
or `rsync`. With `local_dir` set, `huggingface_hub` writes real files rather than symlinks
(otherwise you need `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence the NFS symlink warnings).
Reclaim local space with `hf cache prune` or `hf cache rm <repo>`.

[Launch Recipes](../parallelism/launch-recipes.md) covers multi-node launches.
