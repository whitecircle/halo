# Filesystem Handling

Halo coordinates multiple ranks downloading a model, loading a dataset or creating a directory. One rank goes first, and the others read from its result. How the ranks are grouped depends on whether the nodes share a filesystem, and you can control that separately for reads and writes.

## Env vars

| Var | Governs |
|-----|---------|
| `DIST_SHARED_FILESYSTEM` | Umbrella both sides fall back to; shared unless set |
| `DIST_INPUT_SHARED_FILESYSTEM` | Read side: model/dataset downloads, dataset map/pack, HF caches |
| `DIST_OUTPUT_SHARED_FILESYSTEM` | Write side: checkpoints, `run.log`, dumped artifacts |

See [Environment variables](../reference/configuration-reference.md#environment-variables) for the defaults
and the other `DIST_*` knobs.

These are all read through `env_flag`, which recognizes `1`, `true`, `yes` and `on` as true, and `0`, `false`,
`no` and `off` as false (case-insensitive). Any other value, including a typo, warns and returns the default.
An empty value silently returns the default, so if you set a side var to `""`, it still falls back to the
umbrella. A recognized value wins over the umbrella in either direction.

Shared is for filesystems that all of the nodes can access, like NFS, Lustre or GPFS. In this mode, global
rank 0 goes first on downloads and shared metadata writes, while files split across ranks (per-rank optimizer
shards, per-rank sharded-EP saves, `prefetch_pending-*` sidecars, and striped gathered-EP layer parts up to
`HALO_CHECKPOINT_WRITERS_PER_NODE` per node) are written in parallel by their owning ranks.

Non-shared is for nodes that each have their own local NVMe (cloud, RunPod). In this mode, the local rank 0 on
each node works independently, in parallel.

All three variables must agree on every rank, because they decide the scope of the coordination. If they did
not agree, participants of the same tag would end up in two different scopes and would never see each other's
keys.

`init_distributed()` therefore broadcasts the resolved values of all three from global rank 0
(`resolve_shared_filesystem_consensus()`) and then memoizes them. If a rank's own env disagrees, it warns.

At startup, on multi-node runs only, the output declaration is also checked against the filesystem itself
(`verify_output_filesystem_sharing`). Global rank 0 writes a sentinel under `output_dir` and every rank looks
for it. They wait up to `DIST_FS_PROBE_TIMEOUT_SECONDS` if the declaration is shared, and not at all if it is
per-node. Either contradiction raises, and the error names the var to set.

Even a shared mount can read as unshared, because its attribute cache can outlast the budget (a larger
`actimeo` or `acdirmax`, or `lookupcache` caching the negative lookup). In that case you have to raise the
budget. Do not declare it per-node instead, since that would race the writers on every node.

The entry scripts probe before they look for a checkpoint to resume, and so does every trainer when it is
constructed, so a Python-API run is checked too. A directory that has already been probed in the process is
not probed again.

If you declare the output as shared but it is not visible to some rank, only global rank 0 writes
`trainer_state.json` and the save-rank sidecars. A resume will then find that every checkpoint is incomplete
on the other nodes. If you declare it as per-node but it is visible everywhere, each node's local rank 0
writes the same checkpoint paths at the same time.

Every training script makes the same check on the input declaration (`verify_input_filesystem_sharing`),
right after `init_distributed()` and before its first Hub read. Global rank 0 writes a sentinel into both
`HF_HUB_CACHE` and `HF_DATASETS_CACHE` in the same round.

If you declare the input as shared but it is not visible on the other nodes, then those nodes read from
caches that nobody has filled, which makes their Hub reads fail and each of their ranks recompute every
dataset map.

If you declare the input as per-node but it is visible everywhere, then the local rank 0 of each node
fills the same cache files at the same time.

A cache that global rank 0 cannot write to, such as a read-only, pre-staged mount, is filled by nobody,
so the check skips it.

The one declaration covers both caches, so they must be on the same kind of storage. An
`HF_DATASETS_CACHE` that you set explicitly does not follow `HF_HOME`.

The input/output split exists because on a multi-node run over a slow or flaky shared mount (NFS/EFS), the two
sides can need opposite settings.

Input needs to be per-node, because if global rank 0 writes the HF and dataset caches and the remote ranks
read those same inodes, that is a read-after-cross-node-write, which NFS surfaces as
`OSError: [Errno 116] Stale file handle`.

Shared output works, because each checkpoint file has one writer and the per-rank dumps are separate files. On
a shared mount you also get a single authoritative copy without having to do a post-hoc gather. To get this
combination, set `DIST_INPUT_SHARED_FILESYSTEM=0` and leave the umbrella at its shared default.

## Coordination primitives

The primitives live in `halo/runtime/filesystem.py` (the shared-FS flags, the writer and reader rank predicates,
main-first ordering, `fs_aware_makedirs`, the output-FS probe), `halo/runtime/consensus.py` (the
c10d-store phase, the store and collective rejection joins, `barrier_on_exit`) and `halo/runtime/load_coordination.py`
(the per-node load throttle and its world join).

- `fs_aware_main_first(tag, timeout=None)` is a context manager that runs the body main-rank-first.
  Every rank runs the body, but the main rank runs it first, on its own, and fills the cache. When
  the other ranks run the same code, they find the cache already filled.

    The scope depends on whether the input flag is shared or not. If it is shared, the main rank is
    global rank 0, and all the other ranks wait for it. If it is non-shared, the main rank is local
    rank 0 on each node, only the ranks on the same node wait, and the nodes proceed in parallel. Use
    it to wrap any code that downloads or writes to a cache.

    The waiting ranks block on a key in the c10d key-value store, not in a collective. Because the body
    is unbounded single-rank work, such as a `snapshot_download` of a 100B+ model, waiting in a
    collective would trip the NCCL watchdog (`DIST_NCCL_TIMEOUT_MINUTES`) on the other ranks. The wait
    is bounded by `DIST_STORE_TIMEOUT_HOURS`.

    That only bounds the work done by the main rank. There is no join at the end, so the main rank's own wait
    for the other ranks is whatever collective comes next, and it is bounded by the watchdog in minutes.

    If you misdeclare the input as shared when it is on per-node storage, the other ranks end up with a cache
    that they cannot see. Halo's input probe catches this at startup and refuses to start. The model and
    dataset loads in Halo also do not rely on this primitive on its own.

    A model load joins all the ranks' views of the source, and raises on every rank if some rank cannot see
    it. A dataset load is run on `run_load_rank_first` (below), and its second phase is also joined on the
    store, so if a rank cannot see the cache of the load rank, it redoes the download or map itself, under
    the store bound. The ranks then agree on what they loaded, so they all hold the same rows, at the cost of
    up to one copy of the work per rank.

    Do not issue collectives in the body, directly or through a helper. `ensure_cache_dir()` and
    `fs_aware_makedirs()`, for example, both join across ranks.

    The peers are waiting on a key in the store while the body runs on the main rank. There is no
    matching collective, so the main rank would block alone.

    On top of that, every rank must reach each `tag` the same number of times and in the same order,
    so use a unique `tag` for each call site and do not enter one from a rank-dependent branch.

- `hub_metadata_main_first(tag, fetch)` wraps `fs_aware_main_first` around a single hub-metadata read
  (`config.json`, a processor config) and returns the result of `fetch(local_files_only=...)`. The tags
  are under `hub_meta/`. The ranks other than the load rank call `fetch` with `local_files_only=True`, so
  they use the cache that the main rank of their scope has just populated. This way, each scope queries
  the Hub only once.

    Its timeout is 30 minutes, since a metadata fetch that takes that long is a dead endpoint. It also resolves the shared-filesystem consensus itself if that has not been done yet, because these reads can happen before `init_distributed()`, and with a split scope the participants of the tag would never see each other's keys.

- `throttled_load_within_node(max_concurrent)` is a store-coordinated throttle that lets at most
  `max_concurrent` ranks per node through at a time. `joined_node_load(what, max_concurrent)` wraps it
  with an exit joined over the store, and it's what backs `max_concurrent_loading` at model load
  ([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)). It is bounded by the same
  `DIST_STORE_TIMEOUT_HOURS`.

- `is_shared_filesystem()`, `is_input_shared_filesystem()` and `is_output_shared_filesystem()` return the
  resolved modes, so you can use them to pick `is_global_main_process()` or `is_local_main_process()`
  directly.

- `is_fs_load_rank()` is true on the ranks that do the shared read-side work (downloads, cache fill, the
  coordinated dataset map), following the input flag.

- `is_fs_save_rank()` is true on the ranks that write shared files, following the output flag. On a shared
  output, only global rank 0 writes, which avoids the NFS write race. On a non-shared one, local rank 0 of
  each node writes its own copy.

    Every gathered or sharded save routes its choice of writer through it, as do the `run.log` tee
    and, by default, `fs_aware_makedirs`. On a shared output filesystem, a gathered EP save
    additionally uses the first `HALO_CHECKPOINT_WRITERS_PER_NODE` local ranks on each node as
    writers of its EP layers. The non-expert tensors are still written by the save rank.

- `fs_aware_makedirs(path, writer_rank=is_fs_save_rank)` creates the directory on the right rank. If
  the volume is read-only or full, `barrier_on_exit` makes that raise on every rank. `ensure_cache_dir`
  is the version for `HF_DATASETS_CACHE`, and it creates the directory on the local main rank of each
  node. That is also how it works on shared storage, because a second `makedirs` on the same directory
  is a no-op.

- `reject_across_ranks(local_reason, what, exc_type=RuntimeError)` is the collective to call to join a
  rank-gated body. Every rank calls it, with its own reason or `None`. If any rank has a reason, all
  ranks raise the same `exc_type`, reporting how many ranks failed, which ones, and the reason of the
  first one.

    If you want to keep your own error contract, for example a config gate that documents
    `ValueError`, pass `exc_type`.

    Use this collective in place of a barrier when one rank does work that the others are waiting
    on. If that rank fails, the whole job aborts instead of the other ranks hanging in the barrier
    until the watchdog trips.

- `barrier_on_exit(what)` is the context-manager form, for use around a rank-gated write. It records any
  exception from the body, then calls `reject_across_ranks` at the point where a barrier would be. It performs
  a single all-reduce, so the collective order is the same as a barrier's. The failing rank re-raises its own
  exception, and all of the other ranks raise a `RuntimeError` that names the ranks that failed. The
  checkpoint sidecars, adapter writes, index writes and the attention warm-up all use it.

- `gather_rank_reasons(local_reason)` is the same gather, but without the raise, for callers that don't always
  raise on failure. Every rank gets the reason from each rank in the world, indexed by rank, and
  `gathered_failure_summary(reasons, what)` turns them into the message that `reject_across_ranks` raises. The
  optimizer-shard resume uses this to decide whether to raise or warm restart.

- `run_on_rank0_raising_everywhere(step, describe, exc_type=RuntimeError)` is the same join for work that one
  rank does for the world (an external-backend probe, a rollout-server preflight). `step` runs on global
  rank 0 alone. If it fails, that failure is broadcast and all ranks raise `exc_type(describe(error))`
  together. On rank 0, the original exception is chained.

- `store_reject_across_ranks(tag, local_reason, what, exc_type=RuntimeError, timeout=None)` has the
  same contract, but over the c10d store instead of a collective. It is for joins where the work before
  them is unbounded single-rank time, like a fresh-cache dataset map or a first-run shard download.

    Peers wait on keys in the store. The wait is not bounded by the NCCL watchdog, but it does not last
    longer than `DIST_STORE_TIMEOUT_HOURS` (or the explicit `timeout`).

    The call is world-scoped, so like a collective, every rank has to make it, in the same order and
    with the same tags.

    Each rank increments a single arrival counter, and the last rank to arrive sets the one key that
    the other ranks are waiting on. If a rank fails, it writes its reason into a numbered slot first.
    Every rank reads the numbered slots in a single `multi_get` once they have all arrived.

    A clean join costs each rank a constant number of requests to the store, for a total of O(world) on
    the one store server. A failed join adds to that the cost of each rank reading the slots of the
    failing ranks, O(failures × world) in total.

    This call is the underlying mechanism for the coordinated dataset ops and the sharded-dataset loads. It is
    also what `DeferredRankFailure.store_reject(tag)` uses to close a deferred region.

    The checkpoint savers also use it. They call it after the per-rank optimizer and sharded-EP shard writes,
    after the last part and index of a gathered save, and after each pipeline stage writes its parts.

    If a rank dies between two joins, the rest of the ranks wait on the store for the full bound, not for the
    watchdog minutes. The timeout diagnostic tells you the tag, the number of ranks that have arrived, and the
    knob. The elastic agent in the launcher usually reaps the group before this happens.

```python
from halo.runtime.filesystem import fs_aware_main_first

with fs_aware_main_first("teacher_model"):
    snapshot_download(teacher_repo_id)   # one rank fetches; the rest read the populated cache
```

- `run_load_rank_first(work, operation_name)` (`halo/data/pipeline/coordinated_map.py`) sequences
  read-side data work. The `is_fs_load_rank()` ranks run `work`, every rank joins on the store, then the
  other ranks run it against the cache and every rank joins again.

    Unlike with `fs_aware_main_first`, the other ranks never retry a failure that happens on the first
    run. The join raises the cause on every rank, so a failure on one node takes down all of the nodes
    with the cause, and no node is left stuck in its next collective.

> [!WARNING]
> **The coordinated dataset ops are already ordered, so never nest them**
>
> Every coordinated dataset op (`coordinated_map`, `coordinated_filter`, the whole-source load, the pack)
> runs through `run_load_rank_first`, which already orders the ranks.

The store joins wait under `DIST_STORE_TIMEOUT_HOURS` instead of the NCCL watchdog, so either side can wait
out the other's unbounded work. That's the writer's fresh-cache map, or a peer's full recompute under a
misdeclared input flag.

Wrapping a coordinated op in a main-first block (`local_main_process_first()`, `fs_aware_main_first`) breaks
it. The block holds its peers outside the body, so the op's `ensure_cache_dir` barrier and store joins are
called at different points in the sequence on the main rank and its peers.

The barrier then either lines up with the wrong collective, or it blocks alone against a store-key wait. The
store joins, which have to be entered the same number of times on every rank, are off by one from then on.
`tests/cpu/data/test_coordinated_op_not_main_first.py` fails if there is any call site that nests one.

## Where it is applied

| Area | Side | File | Notes |
|------|------|------|-------|
| Model downloads | input | `halo/model_loading/parallel/model_source.py` | `resolve_model_source()` runs the `snapshot_download` fetch in `fs_aware_main_first`, then joins every rank's view of the source over the store and agrees the commit; a source some ranks cannot see raises on every rank ([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)) |
| Dataset loading | input | `halo/data/sources/loading.py` | `run_load_rank_first` wraps the source load (S3, Hub, or local) and the train/test split. A Hub source loads on the load rank of each scope alone, which hands that scope its memory-mapped copy (the pickle of its tables, file paths under the probed `HF_DATASETS_CACHE`), so the other ranks make no Hub request. A rank that cannot open those files raises on every rank, so a shared `HF_DATASETS_CACHE` must be mounted at the same path on every node, which the startup probe does not check. The preprocessed-dataset probe runs once per filesystem scope (`agree_input_probe_across_ranks`) and its verdict is shared. If the probe raises, its cause is raised on every rank. A sharded dataset coordinates per shard with a file lock instead, and joins the world over the store so one rank's shard failure aborts every rank with the cause |
| Dataset map / filter | input | `halo/data/pipeline/coordinated_map.py` | `coordinated_map` / `coordinated_filter` — self-ordering, see the warning above. The load rank maps with the full `dataset_num_proc` / `HALO_DATASET_NUM_PROC` count while peers wait and read its cache; on pre-sharded per-rank inputs, waiting ranks map concurrently with `1/LOCAL_WORLD_SIZE` of the count each (at least 1) |
| Dataset packing | input | `coordinated_pack` (`coordinated_map.py`) | `coordinated_dataset_operation` around a deterministic `cache_file_name`, on the map worker count. Each worker packs whole 1000-row batches, the unit TRL's `pack_dataset` packs alone, so per-node load ranks with different CPU counts pack the same rows. Unguarded, `pack_dataset` materializes a full corpus copy per rank |
| Tree rows | input | `prepare_tree_dataset` (`halo/data/pipeline/tree_rows.py`) | A run of rows that a map-worker boundary cuts becomes two trees, so the rows depend on the worker count. Every rank builds them with the smallest count of any rank, and the cache name holds that count, so per-node load ranks with different CPU counts build the same rows and never serve a cache built on another count |
| TRL dataset preparation (DPO message rows, KTO, BT reward) | input | `halo/trainers/trl_dataset_prep.py` (`TRLDatasetPrepMixin`) | `coordinated_dataset_transform` (`coordinated_map.py`). The load rank runs TRL's `_prepare_dataset` with its `main_process_first` barriers disabled and the map cache off, then publishes the result as `HF_DATASETS_CACHE/transform-<md5>`. The key is derived from the rows, the tokenizer and every training argument except the run's identity. The other ranks load it from there. The intermediate maps are written to a staging directory next to that copy (`transform-<md5>.tmp-<uuid>`, via `scratch_dataset_maps`) rather than to `$TMPDIR`, and it is removed when the preparation ends. Without this, TRL would hold the other ranks in an NCCL barrier for the whole tokenization, and it would write a full copy per rank per run. DPO's rendered text rows use `coordinated_map` and `coordinated_filter` instead ([DPO → Text rows](../training-methods/preference/dpo.md#text-rows)). |
| EP lazy model loading | input | `halo/model_loading/parallel/lazy_plan.py` | A shared prologue orders the meta-device instantiation main-rank-first; each rank then slices its expert range from the safetensors shards |
| Checkpoint saves | output | `halo/checkpoint/parallel/ep.py`, `halo/checkpoint/parallel/save.py`, `halo/trainers/loop/checkpointing.py` | `is_fs_save_rank()` picks the writer rank, and HF's `save_on_each_node` is aligned to it ([Checkpoints → Multi-node](../reference/checkpoints.md#multi-node)). A non-shared output FS also rejects a multi-node sharded-EP save, because the per-rank expert shards are keyed by global rank and would scatter across the nodes' local disks with no gather path |
| Optimizer shards and meta | output | `halo/checkpoint/parallel/optimizer.py` | Every rank writes its own `optimizer_shard_<rank>.pt` and the save rank(s) write `optimizer_meta.pt`, so each node's directory carries its own meta. A resume needs each rank's own shard on its node ([Checkpoints](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)). Multi-group EP replica dedup runs on a shared output FS only |
| Trainer sidecars | output | `halo/trainers/reference_logps.py`, `halo/trainers/grpo/environmental/async_rollouts.py` | `reference_logps.pt` from the save rank(s), `prefetch_pending-<rank>-of-<world>.pt` from every rank. Each read is rank-joined (`consensus_read`), so a node without its copy fails the resume everywhere |
| Offline GRPO reference scratch | output | `halo/trainers/grpo/offline/reference_cache.py` | `_reference_cache/<launch>/` under `output_dir`: the save rank(s) append and merge the scores, and every rank memory-maps the merged file from its own node's copy. Needs an output filesystem that appends and memory-maps; lifetime and cleanup: [Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model) |
| `run.log` tee | output | `halo/entrypoints/run_setup.py` | Same `is_fs_save_rank()` predicate as the checkpoint writers, so two nodes can never both hold one `run.log` |
| Checkpointing-plan record | output | `halo/callbacks/gradient_checkpointing_plan.py` | `_halo_run_plan.json` in `output_dir` from the save rank(s); each rank reads its own node's copy and the world takes the highest recompute floor any copy sets ([GradientCheckpointingPlanCallback](../training-methods/callbacks.md#gradientcheckpointingplancallback)) |
| Directory creation | either | `fs_aware_makedirs()` | Output dirs on the save rank by default; `HF_DATASETS_CACHE` on each node's local main rank |

## Storage layout

When a fresh run checks its output directory, it ignores Halo's run logs, filesystem probes, the
checkpointing-plan record and the `_reference_cache/` scratch, including any NFS `.nfs*` remnants inside
it. If there are checkpoints or unrelated contents, you still have to resume, set
`overwrite_output_dir: true`, or use a different output directory.

Put read-only models and datasets on shared storage, and put the HF cache and temp files on local NVMe.

```bash
export DIST_INPUT_SHARED_FILESYSTEM=0    # the caches are per-node; outputs keep the shared default
export HF_HOME=/local/hf_cache
export HF_DATASETS_CACHE=/local/hf_cache/datasets
export TMPDIR=/local/tmp
```

`HF_DATASETS_CACHE` grows without bound as you sweep over configs. Every distinct (function, tokenizer,
knobs, dataset, library-version) tuple leaves behind a permanent `cache-*.arrow` set. There is also a
`packed_*.arrow` for each packing shape, a `split-*.arrow` pair for each `test_size` split, a `transform-*`
directory for each TRL preparation and a `flattened-*.arrow` for each split trained from
[cached teacher targets](../training-methods/distillation/teacher-distillation.md#cached-teacher-targets).
The split files are written to the cache, never to the source dataset, so you can still use a read-only
dataset.

`hf cache prune` only reclaims the hub cache. To reclaim the rest, delete the directory. Every cache name
is deterministic, so the next run rebuilds exactly what it needs.

You can avoid shared-FS bottlenecks by pre-staging your models and datasets to local NVMe before
training. Use `snapshot_download(repo_id, local_dir=...)` on each node (with
`DIST_SHARED_FILESYSTEM=0` this is parallel) or `rsync`.

When you set `local_dir`, `huggingface_hub` writes real files instead of symlinks. Otherwise you
need `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence the NFS symlink warnings. You can reclaim local
space with `hf cache prune` or `hf cache rm <repo>`.

See [Launch Recipes](../parallelism/launch-recipes.md) for multi-node launches.
