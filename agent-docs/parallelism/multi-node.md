# Multi-Node Parallelism

Multi-node training runs DP, EP and PP across machines connected by an RDMA network (InfiniBand, RoCE or AWS
EFA). TP, CP and ETP are kept inside each NVLink domain.

`ParallelismConfig` (`halo/distributed/parallelism_config.py`) validates every combination against the
[supported-axis allowlist](README.md#supported-combinations) and the refusals in
`halo/distributed/parallelism_rules.py`.

The [Launch Recipes](launch-recipes.md) page has the runnable launches, SLURM and troubleshooting.

## Scope rules

| Dimension | Scope | Constraint |
|-----------|-------|------------|
| EP | node-local (`ep_scope="node"`) or cross-domain (`"global"`, needs RDMA) | — |
| TP | always NVLink-local | `tp_size <= nvlink_domain_size`, divides it evenly |
| ETP | always NVLink-local | `expert_tp_size` divides the domain |
| CP | always NVLink-local | `cp_size <= nvlink_domain_size` and divides it (Ulysses all-to-all is bandwidth-bound) |
| PP | cross-domain (the only axis meant to be) | stage boundaries fall on domain boundaries, so `pp_size` divides the domain count ([Pipeline Parallelism](pipeline-parallelism.md)) |
| DP | automatic | what the other axes leave ([Stacking the dimensions](README.md#stacking-the-dimensions)) |

EP never reduces DP, since it routes tokens to experts and then returns them to the ranks they came
from.

**NVLink domain and OS node:** On a standard cluster these are the same thing (≤8 GPUs), so
`nvlink_domain_size == gpus_per_node`, and "node-local" means the OS node. On GB200/GB300 NVL72, the
NVLink fabric spans the rack, 72 GPUs across 18 OS nodes. Set `NVLINK_DOMAIN_SIZE` there to run
TP/CP/EP NVLink-wide ([NVL72](#gb200gb300-nvl72-multi-node-nvlink)).

| Term | Definition |
|------|------------|
| `ep_size` | Number of distinct expert subsets |
| `ep_group_size` | Full EP process group = `ep_size * expert_tp_size` (auto-computed) |
| `data_parallel_size` | Distinct batches per step (the DP row above); drives DataLoader sharding |
| `nvlink_domain_size` | GPUs reachable over NVLink (= `gpus_per_node`, or `NVLINK_DOMAIN_SIZE` on NVL72) |

## Node-local vs cross-node EP

| Mode | EP groups | Communication |
|------|-----------|---------------|
| Node-local (`ep_scope="node"`) | Within each NVLink domain (consecutive ranks) | NVLink |
| Cross-node (`ep_scope="global"`) | Span every NVLink domain, contiguous block per domain | NVLink + RDMA |

Cross-node EP uses the **column-block** layout, `CrossNodeLayout` in `halo/distributed/group_layout.py`. Every
group spans all domains and holds a contiguous block of devices in each one. The group-relative rank is
computed as `rdma_rank * members_per_domain + nvl_rank`, which is the order that DeepEP's internode transport
expects. A group's devices have to be contiguous because DeepEP's intranode P2P kernel uses the device offset
to address its CUDA IPC peers.

```text
world=16 (2 domains of 8), ep_group_size=8:
  EP group 0: [0, 1, 2, 3,  8,  9, 10, 11]
  EP group 1: [4, 5, 6, 7, 12, 13, 14, 15]
Single global group (ep_group_size == 16): [0 .. 15]
```

The only valid widths for a group are `ep_group_size = num_domains × d`, where `d` is the number of
members per domain and must divide `nvlink_domain_size`. Anything else is rejected at config time,
because the group cannot be split into equal contiguous blocks per domain. On 4 domains of 8 you can
use 4, 8, 16 and 32. If you have many small domains, then the smallest cross-node group is
`num_domains` wide.

When `ep_group_size < world_size`, then the EP groups form data-parallel replicas
(`num_ep_groups > 1`). This case, like node-local EP across domains, needs the deferred sync below.
The **single global group** (`ep_group_size == world_size`) is different. It does not need
cross-replica deferral, because every collective already spans the same ranks.

Cross-node EP uses DeepEP's hybrid RDMA dispatch, which does not have a deterministic mode, so setting
`full_determinism` on such a group is refused before the model is loaded
([Determinism](expert-parallelism.md#determinism)).

### Deferred cross-replica sync

Every multi-EP-group topology defers, even on a single node, and so does every PP run.
`EPConfig.sweep_reduces_across_replicas` is true when `num_ep_groups > 1` or `pp_size > 1`, with one
exception: when FSDP manages the experts (`fsdp_shard_ep1_experts` at `ep_group_size == 1`). There, FSDP2's
reduce-scatter over the DTensor experts is already the only sync, and deferring on top would sync the experts
twice.

There is no node-count term in the condition, so single-domain `ep2` (four groups on 8 GPUs) and `ep2+tp2`
defer just like node-local `ep8×2`. When a topology is deferred, no in-backward EP grad hook is registered,
neither expert nor router, and all of the averages happen inside a single post-backward sweep, via
`DistributedTrainerMixin._run_deferred_grad_sweep`.

These averages cannot be run from a hook. A post-accumulate hook only runs on ranks that accumulate a
gradient, so a rank that does not get any tokens for a layer in its dispatch would never get to the
collective that its replicas are already waiting in. An all-reduce inside the backward pass over a
different set of ranks would also race with the DeepEP combine that happens inside each group. And if
the ranks do collectives in a different order, they deadlock.

Instead, the sweep agrees each bucket's membership over that bucket's reduce group. If some rank in the
group touched a parameter, it is zero-filled on the ranks where it is absent. If no rank touched it, it
is left without a gradient, so the optimizer applies no weight decay to it. The TP and QLoRA sweeps
agree on theirs in the same way.

A single-group EP run keeps its router hooks, and the same sweep then runs for its expert leg only
(`EPConfig.runs_post_backward_sweep`). That leg uses no collective and divides by
`world_size / expert_tp_size`.

`EPConfig.is_deferred_dp` is narrower: it requires `num_ep_groups > 1`, `ep_group_size > 1`, more than one
NVLink domain, and no expert-TP. There is no condition on attention TP, since `ParallelismConfig` refuses
multi-domain multi-group EP+TP at config time.

`is_deferred_dp` does not gate the sweep. It determines whether FSDP shards the non-expert parameters over
`process_group` (the EP group) instead of the DP world, and when it does, that adds the third leg below.

Across the whole job (or, under PP, across the stage, whose ranks then stand for `world_size`), the
sweep makes every grad the `/world_size` DP average:

- expert shards: `all_reduce(SUM)` over the `expert_replica_group`, then
  `/(world_size / expert_tp_size)`.

    The ETP factor drops out here, since the expert-TP partners are not DP replicas. They are
    holding different slices of the same expert, and consuming the same batch.

    If `expert_tp_size == 1`, then the divisor is `world_size`.

- router, replicated EP submodules and plain non-EP parameters: `all_reduce(AVG)` across the world.
- non-expert FSDP shards, only under `is_deferred_dp`: `all_reduce(AVG)` over the replica group, since
  the reduce-scatter averaged them over the EP group alone. Anywhere else the reduce-scatter already
  covered the full DP scope, so the sweep leaves them alone.

The FSDP average over `ep_group_size` and the replica average over `num_ep_groups` together form the
DP average over `world_size`. The sweep happens once per optimizer step. Its expert
`SUM / world_size` leg is not idempotent, so running the sweep a second time raises instead of
halving every expert gradient.

Deferral does not make single-domain multi-group EP with more than 2 ranks per group safe, so that
shape is refused ([why](expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)).

## Configuration matrix

The layouts below all run on 2 nodes × 8 GPUs (16 total). DP follows
[Stacking the dimensions](README.md#stacking-the-dimensions).

| Config | EP | CP | TP | ETP | EP scope | DP |
|--------|----|----|----|-----|----------|----|
| Node-local EP+CP | 8 | 8 | 1 | 1 | node | 2 |
| Cross-node EP | 16 | 1 | 1 | 1 | global | 16 |
| Node-local EP | 8 | 1 | 1 | 1 | node | 16 |
| Pure ETP per node | 1 | 1 | 1 | 8 | node | 2 |
| EP+TP | 16 | 1 | 2 | 1 | global | 8 |
| EP+ETP per domain | 2 | 1 | 1 | 8 | global | 2 |

See [Topology rules](README.md#topology-rules) for which other EP+TP, EP+CP and cross-domain EP+ETP layouts
pass the config-time checks.

## Gradient synchronization

FSDP2 (`fully_shard`) syncs the non-expert gradients. EP parameters go in `ignored_params`.

| Mode | Non-expert FSDP group | Expert gradients |
|------|----------------------|------------------|
| DP / CP / single-group EP / single-domain EP+CP | All ranks (1D, `world_size`) | The DeepEP combine already sums the group; the post-backward sweep only rescales |
| Multi-group EP (no TP), across domains (node-local EP, EP+CP) or within one (`ep_size=2`) | The EP group above one domain (`is_deferred_dp`), all ranks otherwise | One post-backward cross-replica sweep |
| EP+TP (DP>1) | `(dp, tp)` mesh: per-TP-position DP groups | The combine, plus the sweep once the world holds several EP groups |

**EP+TP groups:** The TP parameters are DTensors, so different TP ranks hold different shards. Syncing over the world group would mix gradient slices from different weight positions. Instead, Halo forms a DP group out of the ranks that are in the same TP position. For 2 nodes × 8 GPUs at TP=8, the groups are `[0,8], [1,9], …`.

**CP** syncs the gradients across all ranks when `cp_size > 1`, even when `data_parallel_size == 1`, because each rank has partial gradients from its sequence chunk. The CP loss includes a `cp_size` factor to cancel out the CP ranks' share of the gradient averaging in FSDP2 ([Context Parallelism → Loss computation](context-parallelism.md#loss-computation)).

**HSDP (`--use_hsdp`):** With HSDP, the model is sharded within each NVLink domain and replicated across
domains, so only one gradient all-reduce crosses RDMA per backward (per step with
[`fsdp_defer_grad_sync`](data-parallelism.md#deferred-gradient-reduce-fsdp_defer_grad_sync)). The default 1D
full-shard path does all of its shard collectives over RDMA. See
[Data Parallelism → HSDP](data-parallelism.md#hsdp-hybrid-sharded-data-parallel) for how the mesh is formed.
HSDP is refused with EP, TP or Expert-TP.

**Multi-EP-group expert grad norm:** With `num_ep_groups > 1`, expert grad norms are only summed within each
EP group. No `expert_replica_group` reduce is needed, because the clip first runs the deferred sweep, so
each replica already has the same averaged expert gradients. Non-expert DTensor shards (TP) and full-world
FSDP shards are reduced over their own tiling group and counted once. The global norm is
`sqrt(expert² + non_expert²)`, and it is computed in `_compute_global_grad_norm`
(`halo/trainers/parallelism/grad_clipping.py`).

## EP+TP mode

TP shards attention as DTensors within each NVLink domain, EP distributes the experts through DeepEP, and FSDP2
syncs DP across the domains. Attention TP leaves `ep_group_size` at `ep_size`, so it adds no expert sharding, and
DP is `world_size / tp_size`. See [Topology rules → EP+TP](README.md#topology-rules) for its rules and
[Tensor Parallelism](tensor-parallelism.md#eptp-mode) for its mechanism and load path.

![EP + TP on two nodes: each node runs a node-local TP group over NVLink while all 16 ranks form one global EP group whose DeepEP all-to-all crosses RDMA, and FSDP2 shards the non-expert parameters over the dp-2 per-TP-position pairs](../assets/diagrams/ep_multi_node_layout.png)

Valid shapes on one node are `ep8/tp8` (DP 1), `ep8/tp4` (DP 2), `ep8/tp2` (DP 4) and `ep2/tp2`
(DP 4). On 2 × 8 the EP group is one global `ep16`, with `tp8` (DP 2), `tp4` (DP 4) or `tp2` (DP 8).

## ParallelismConfig

```python
from halo.distributed.parallelism_config import ParallelismConfig

config = ParallelismConfig(ep_size=8, tp_size=8, ep_scope="node")
```

[Configuration reference → ParallelismConfig](../reference/configuration-reference.md#parallelismconfig) lists
the fields, their defaults and their `ParallelismArguments` spellings.

A hand-built config gets the same defaults as a YAML-built one. It also derives
`data_parallel_size`, `stage_world_size`, `num_ep_groups` per stage, and `requires_rdma`, which is
True only when the EP group spans more than one NVLink domain. `ep_config()` and `cp_config()` build
the process groups.

## DeepEP inter-node communication

`DeepEPDispatcher` (`halo/distributed/expert_parallel/deepep/dispatcher.py`) allocates one
`deep_ep.ElasticBuffer`, built lazily, and shares it across all the MoE layers on an EP group. Set
`HALO_EP_CAPACITY_DEDUP=0` if you want each layer to have its own buffer.

Inside a single NVLink domain, the dispatcher uses the NVLink (non-Gin) path. Across domains, when
`requires_rdma` and `EPConfig.spans_domains` are true, it uses the NCCL Gin backend (GPU-Initiated Networking
over RDMA, e.g. AWS EFA).

The DeepEP backend sets `EP_DISABLE_GIN` to `0` if the EP group spans domains, and to `1` if it does not,
before the first buffer is built. If it is already defined in the environment, that value is kept.

NVLink is several times faster than the network for the all-to-all. A 4 GiB NCCL all-to-all got 444 GB/s of
bus bandwidth on 2 GPUs and 608 GB/s on 4 GPUs, both within one B300 node
([GPU Training Theory → Small messages and large ones](../reference/gpu-training-theory.md#small-messages-and-large-ones)).
An NCCL all-to-all across two 8-GPU B300 nodes over EFA reaches about 173 GB/s
([GPU Training Theory → Across nodes](../reference/gpu-training-theory.md#across-nodes)).

Prefer `ep_scope="node"` unless you need to distribute the experts as widely as possible. Cross-node EP also
means that you hold fewer experts per GPU. For example, for GPT-OSS 20B on 2 nodes × 8 B300, `ep16` global
holds 2 experts per GPU, while `ep8` node-local holds 4.

## RDMA fabrics

Cross-node EP and inter-node FSDP gradient sync go over the node's RDMA NIC. Halo does not set
fabric environment variables in code. NCCL reads them from the process environment (and libfabric
does the same on EFA), so set them in the launcher.

Every Halo image, including the vLLM and SGLang servers, ships one pinned GIN-capable `aws-ofi-nccl`
build ([Docker → RDMA](../infrastructure/docker.md#rdma-networking-infiniband-and-efa)) under NCCL's
default plugin name. NCCL tries it on every host. When libfabric finds no provider, NCCL falls back
to the built-in transports (IB, sockets). The images also set `NCCL_IB_HCA=mlx5`.

The NGC base image's `/etc/shinit_v2` sets `NCCL_NET_PLUGIN=ofi` when it detects EFA hardware. It
only does this for a shell that sources the file. An EFA job therefore sets the variable itself. It
also sets `NCCL_NET=Libfabric`, so that a missing plugin fails instead of falling back to sockets.
Every multi-node `launcher-configs/skypilot/aws/**` task sets both. The images do not set either,
because they slow an IB cluster.

| Fabric | Verify (on the host) | Launch env (beyond image defaults) |
|--------|--------|------------------------------------|
| InfiniBand / RoCE (Mellanox) | `ibstat` → `State: Active` | none; set `NCCL_IB_HCA` only for a non-default HCA |
| AWS EFA | `fi_info -p efa` | `NCCL_NET_PLUGIN=ofi`, `NCCL_NET=Libfabric` |

- **AWS EFA is libfabric, not Mellanox.** The `mlx5` devices are not a cross-node NCCL path on p6
  instances, so without the libfabric plugin NCCL falls back to TCP sockets there. `FI_PROVIDER=efa`
  and `FI_EFA_USE_DEVICE_RDMA=1` are the defaults for the plugin and libfabric.

    `NCCL_PROTO=simple` is optional, but if you set it, set it on every rank of a communicator,
    including a rollout server that joins a weight-sync group
    ([why](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)). The host provides the
    EFA kernel driver and `/dev/infiniband`. Pass them into the container with `--device`, not a
    bind mount.

- **Rollout server on another node:** the same fabric env goes to the server container through its compose EFA
  overlay (`docker-compose.vllm.efa.yml` / `docker-compose.sglang.efa.yml`) and to the trainer through
  `make ... EFA=1`. See
  [Rollout Servers → Servers on other nodes](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)
  for the recipe, preflight and measured rates.

- **Cross-node EP over EFA** also needs proxy GIN: `NCCL_GIN_TYPE=2` and `--device /dev/gdrdrv`. Proxy GIN is
  bound more by its latency per operation than by bandwidth, so it is better to use a narrower dispatch group
  than a wider one. Use cross-node EP for an MoE that is too big for a single node.

    [DeepEP → AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa) has the measured EFA
    collective ceilings and the full GIN prerequisites.

- **Multi-homed nodes:** set `NCCL_SOCKET_IFNAME` to the fast NIC (the ENA interface on AWS, `ib0`
  on IB clusters) when the default route is the management network.

## Model loading

Every rank reads the checkpoint itself, so all of the ranks must be able to find the same one. Before
reading any weights, every load of a policy, frozen reference or teacher, including a trainer's own
model-id load, goes through `resolve_model_source` (`halo/model_loading/parallel/model_source.py`):

- The fetch is done by the main rank first, under the input-filesystem scope. That is global rank 0 on a
  shared input filesystem, and local rank 0 on each node under `DIST_INPUT_SHARED_FILESYSTEM=0`. It fetches
  the repository's top-level files at the revision, which is where a model's config, tokenizer, weights and
  remote code live. It does not fetch weight formats that a repository keeps in subfolders, like gpt-oss's
  `original/` and `metal/`. The default embedding backbone is the exception. sentence-transformers
  pipelines keep their modules in subfolders, so the fetch gets the whole repository, including the `onnx/`
  and `openvino/` exports. Under `HF_HUB_OFFLINE`, the fetching rank reads its cache like any other rank,
  so a pinned revision resolves from a complete cached snapshot.
- Every rank then resolves the source on its own node. This is either the local directory or the snapshot
  in its Hub cache (`HF_HUB_CACHE`, under `HF_HOME` by default). The verdicts are joined over the c10d
  store, so any skew in the fetches between nodes waits under `DIST_STORE_TIMEOUT_HOURS`, not the NCCL
  watchdog.
- A source that some ranks cannot see raises on every rank, and the error names the ranks that cannot
  see it. The usual cause is a local checkpoint that exists on some nodes only. A shared input
  declaration over a node-local `HF_HOME` is refused earlier, at startup, by the cache probe
  ([storage](#shared-vs-node-local-storage)).
- Before the load, the config read and the processor and tokenizer reads for a multimodal checkpoint
  each query the Hub once per filesystem scope. The other ranks in the scope use the cache that the
  main rank of the scope filled. A text model's tokenizer is read on every rank by the loader itself
  (`load_distributed_model`), at the agreed commit, so at large world sizes you should stage the
  snapshot and set `HF_HUB_OFFLINE=1`. A Hub dataset is resolved once per scope
  ([Filesystem Handling](../data/filesystem-handling.md#where-it-is-applied)).
- A per-rank EP-sharded directory (the output of `save_sharded_ep`) is refused as a source on every
  rank, and the error names `merge_ep_shards.py`.
- A Hub source loads its weights at the commit the ranks agreed on, directly from the cache, without
  making another request to the hub. If the per-node caches have different commits (because they were
  staged at different times and loaded offline), it raises, because the nodes would otherwise train on
  different weights.
- Every rank's snapshot of that commit must contain the weight files that global rank 0's snapshot
  names: the safetensors index and its shards, or the single weight file. The config and tokenizer
  reads that happen before the load leave a weightless snapshot in every node's cache, and such a
  snapshot raises.
- `ModelSource` is the agreed source, carrying the revision and the directory this rank reads. The
  lazy loaders stream from that directory, and the eager loads read the agreed commit from the
  cache.
- The text-vs-multimodal probe that names the run reads the config earlier, falling back to the
  model name per rank if the read fails. Its verdict is also joined, so ranks that disagree (e.g.
  one node is missing the source) raise on every rank rather than building different model classes.

The weight load itself depends on the loader:

| Loader | Ranks reading at once | A failure on one rank |
|---|---|---|
| Lazy EP (`ep_lazy_loading`) | all; each streams its own slice to its GPU, one tensor in host memory at a time | fenced: every rank raises the real reason |
| Lazy EP under `init_from_scratch` (each rank draws its slice on CPU) | `max_concurrent_loading` per OS node | joined over the store: the failing rank re-raises its own error, every peer names it |
| Eager `from_pretrained` (`load_whole_model`: DDP/FSDP2, CP, TP on a MoE, the EP fallback; the default embedding backbone) | `max_concurrent_loading` per OS node | the failure is joined over the store, so the failing rank re-raises its own error, and the other ranks all name it. An FP32-master restore failure raises on every rank |
| Native dense TP (`tp_plan`) | all; each places its own shards (its FP32-master restore: `max_concurrent_loading` per OS node, joined) | not fenced: the load runs DTensor collectives |
| Frozen reference / teacher, a trainer's model id | all | joined over the store |

The eager join also waits for a node's final batch no longer than the store timeout. With
`max_concurrent_loading: 1`, eight sequential loads of a large checkpoint can take longer than
`DIST_NCCL_TIMEOUT_MINUTES`.

The lazy EP load does not need to be batched. The maximum amount of host memory it uses is a single tensor
per rank. And because the ranks on a node that read the same shard share its page cache, a shared mount
serves each page only once per node.

If you use a model family that requires remote code, the lazy meta shell fetches the modeling file at the
commit that its config was read from. The copies that transformers places into `HF_MODULES_CACHE` land
whole (`halo/model_loading/remote_code.py`), so ranks that share the cache never import a half-written
module.

## Shared vs node-local storage

Nodes either share one filesystem (NFS, Lustre, GPFS) or each node has its own. `DIST_SHARED_FILESYSTEM` tells
Halo which is the case, and it defaults to shared. You can override it for the read side (model and dataset
caches) with `DIST_INPUT_SHARED_FILESYSTEM`, and for the write side (checkpoints, `run.log`) with
`DIST_OUTPUT_SHARED_FILESYSTEM`.

A multi-node run checks both declarations against the filesystem at startup, and refuses to run if they
contradict it ([Filesystem Handling](../data/filesystem-handling.md)).

On per-node output storage:

- The save rank is the local rank 0 of each node, not the global rank 0, so the whole model is written to the
  directory of each node ([Checkpoints → Multi-node](../reference/checkpoints.md#multi-node)). That same rank
  also writes `run.log`. Optimizer shards stay on the node of the rank that owns them.
- `save_sharded_ep` is refused ([EP → Checkpointing](expert-parallelism.md#checkpointing)).
- A PP save leaves each node with only the parts of the stages that ran on it, so you need to merge the node
  directories with `merge_pp_stages.py` before exporting. `push_to_hub` across nodes is refused
  ([Per-node export](pipeline-parallelism.md#per-node-export)).

## Verified topologies

The table shows runs on real machines. The other rules on this page, including simulated NVL72
domain sizes, are covered by one-host simulations. They build a `ParallelismConfig` with
`gpus_per_node` or `nvlink_domain_size` lower than the world size, so the domain-crossing branches
run over NVLink. These simulations check the rank math and the gradient math, but not the fabric.

The 1.2.0 two-machine rows used per-node storage.

| Shape | Evidence |
|---|---|
| Node-local `ep8×2` with DP, on `gptoss-20b-multinode-ep.yaml`'s layout (B) | 2 × 8 B300 on 1.2.0: 10 steps; a per-node save at step 4, then a resume with the per-rank optimizer state restored and the uninterrupted run's losses (4.349, 3.976 against 4.349, 3.977); evaluation during training |
| Cross-node `ep16` (`ep_scope=global`), gpt-oss-20b | 2 × 8 B300 on 1.2.0: 10 steps, and a gathered save that `from_pretrained` loads with a clean key report and moved weights ([DeepEP → cross-node limits](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)) |
| Trainer → rollout-server weight sync across machines | a 2-rank trainer and a Qwen3-30B-A3B server on another machine, on vLLM and SGLang on 1.2.0 ([Rollout Servers](../infrastructure/rollout-servers.md#servers-on-other-nodes-efa)) |
| PP across machines: the Qwen3-8B `pp2` and gpt-oss-20b `pp2 × ep8` recipes | 2 × 8 B300, one stage per node: 10 steps each with gradient checkpointing on and off ([Pipeline Parallelism → Measured throughput](pipeline-parallelism.md#measured-throughput)) |
| Save, resume and merge on per-node output storage, PP | Two B300 nodes ran the Qwen3-8B `pp2` recipe (with `save_only_model: false`; it ships `true`, which saves no optimizer state) through the whole path: saved per node, resumed with the optimizer and LR scheduler restored and the uninterrupted run's losses, merged with `merge_pp_stages.py` and loaded with `from_pretrained`. Two containers on one host (per-node output directories) also ran gpt-oss-20b `pp2 × ep2` through the same path and resumed from the merged directory with the optimizer restored, no warm restart. Two-process CPU simulations cover per-node optimizer shards, a torn shard set refused everywhere (`tests/cpu/checkpoint/test_nonshared_fs_resume.py`) and an interrupted save passed over by resume detection (`test_interrupted_save_resume.py`) |
| `ep2 × etp4` (`ep_scope=global`), gpt-oss-20b | 2 × 4 B300 over EFA on 1.2.0: the `gptoss-20b-multinode-ep.yaml` recipe, exit 0 on both machines |
| An MTP head: node-local EP and plain FSDP2 | 2 × 4 B300 (`ep_size: 4`) and 2 × 2 B300 (`ep_size: 2`) on 1.2.0, each machine on its own disk ([MTP heads](../optimization/mtp-heads.md#parallel-axes)) |
| Earlier two-machine rows | before 1.2.0. Cross-node EP+ETP was run as `ep2+etp8` on 2 × 8 and `ep2+etp2` on 2 × 2, which no one-host test trains, since training requires DeepEP's cross-node path. The other rows are cross-node EP `ep8` and its 8192 tokens/rank Gin ceiling, node-local `ep8×2` matching single-group `ep16`, and plain FSDP2, HSDP, multi-group EP, EP+TP, EP+CP, pure CP and pure ETP at 2 to 8 GPUs per node |
| `pp2 × etp2` | the PP GPU tier on one 8-GPU host split into simulated NVLink domains, which saves, resumes and exports every PP trainer's checkpoint ([Pipeline Parallelism → Checkpoints and resume](pipeline-parallelism.md#checkpoints-and-resume)) |

## GB200/GB300 NVL72 (multi-node NVLink)

An NVL72 rack is one NVLink domain of 72 GPUs on 18 OS nodes (4 GPUs each), because its NVLink/NVSwitch
fabric gives direct GPU-to-GPU P2P across OS-node boundaries (MNNVL). NVIDIA's 130 TB/s is the sum of
both directions over all 72 GPUs, 0.9 TB/s per GPU per direction. TP, EP and CP can run NVLink-wide
without RDMA. The rack's Grace hosts are aarch64 and the published images are x86_64-only
([Docker](../infrastructure/docker.md)).

Here the NVLink domain is larger than the OS node, so the two units are different. `gpus_per_node`
(`LOCAL_WORLD_SIZE`, 4) is used for filesystem coordination, while `nvlink_domain_size` is used for
node-local TP/CP/EP/ETP grouping, EP's locality unit and `requires_rdma`. Set `NVLINK_DOMAIN_SIZE` to
the NVLink partition size: 72 for a full rack, or the clique size (on Kubernetes, the
`nvidia.com/gpu.clique` partition).

```bash
export NVLINK_DOMAIN_SIZE=72
```

Halo then builds node-local EP/CP groups as contiguous blocks across the domain and sets
`requires_rdma=False` for EP within the domain. If you do not set this variable, Halo caps node-local
TP/CP/EP at `gpus_per_node=4`, and you get a warning if it detects an NVLink fabric anyway.

The only place that reads this variable is `requested_nvlink_domain_size` in
`halo/distributed/nvlink.py`. A malformed value gives you a warning, and a non-positive one gives you a
warning once. Either way, it is treated as unset.

The domain is the unit of tiling, so `tp_size`, `cp_size`, `expert_tp_size` and a node-scope
`ep_group_size` must each divide `nvlink_domain_size` exactly. Groups are contiguous rank blocks, and a
group whose width does not divide the domain would straddle a domain boundary while `requires_rdma`
still said False.

At `NVLINK_DOMAIN_SIZE=72` the legal widths are the divisors of 72, so 1, 2, 3, 4, 6, 8, 9, 12, 18,
24, 36 and 72 are allowed, and 16, 32 and 64 are rejected at config time. Pure EP is even more
restrictive. On a single 72-GPU domain, only `ep_size=2` and `ep_size=72` are valid (see the
[single-domain rule](expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)).

If the number of GPUs in your rack is not a power of two, declare the largest power-of-two divisor
that your model can use, and leave the rest idle. For example, if you have 18 compute trays in a
rack, you can set `NVLINK_DOMAIN_SIZE=64` and use only 16 of them.

`ParallelismConfig` refuses the run before any fabric read if the ranks disagree on
`NVLINK_DOMAIN_SIZE`. A per-node drift would otherwise cause different groups to be created on
different ranks.

`validate_nvlink_domain_against_fabric` (in `halo/distributed/nvlink.py`) is then called at config
time to check the declared value against the hardware.

Both verdicts are computed per domain from the gathered clique ids and node widths, so every rank gets the
same one.

A domain block that spans more than one fabric clique raises. So does a block where all ranks report no
fabric, if the declared domain is wider than their node. The clique comparison cannot catch that case,
because all fabric-less GPUs report the same sentinel. A mixed job, such as an NVL72 rack next to plain
NVL8 trays, has both kinds of block.

A clique that is wider than the declared domain triggers a warning, because node-local parallelism is
capped below the available NVLink width.

If any rank cannot read its clique, no check is done, so all ranks still reach the same verdict.

Each rank reads its own clique id out of process, via `nvidia-smi -q -i <pci_bus_id>`, never through
NVML's Python binding. On a driver mismatch, the binding segfaults inside the C call (it passes a
versioned out-param struct) and kills every rank in `ParallelismConfig.__post_init__`. The id that is
passed is the PCI bus id, because under `CUDA_VISIBLE_DEVICES` masking, passing a device index could
make a rank read the clique id of a different GPU.

**Prerequisites (must already run on the rack):**

| Component | Why |
|-----------|-----|
| NVIDIA Fabric Manager | NVSwitch routing / NVLink partition |
| IMEX service + channels (`/dev/nvidia-caps-imex-channels/`) | GPU-memory export/import for cross-OS-image NVLink P2P; jobs fail without it |
| NCCL ≥ 2.25.2 | MNNVL support. Leave `NCCL_MNNVL_ENABLE` at its default (on). The DeepEP backend sets `EP_DISABLE_GIN=1` for a domain-local EP group, which is classified intranode even when the domain spans OS nodes. Export `EP_DISABLE_GIN=0` to A/B the Gin backend over MNNVL |
| NVSHMEM (`nvidia-nvshmem-cu13`) | DeepEP device linking only, not the V2 transport |

Halo enforces the first two of these. If `nvlink_domain_size > gpus_per_node`, then every rank of a
live multi-rank job runs `verify_mnnvl_prerequisites`, which raises a `ValueError` naming the first
rank that fails if any rank has no IMEX channels, reports an NVLink fabric registration other than
`COMPLETED` ("Fabric State" in `nvidia-smi`), or sees no fabric clique.

If you do not have these, you get a failure deep inside the first collective, because you have
declared cross-OS-node NVLink P2P, and it does not work. At or below the threshold, you only get the
warning about `NVLINK_DOMAIN_SIZE` being unset. Outside of a live job, the same check only logs.

> [!WARNING]
> **DeepEP on NVL72**
>
> If you use NVLink-wide EP across OS-node boundaries, you rely on an NCCL Gin / NVSHMEM build that
> targets MNNVL on Blackwell. Validate it before you rely on rack-wide EP all-to-all.

Use `--nproc_per_node=4` and 18 nodes per rack, because each compute tray is a separate OS node with
4 GPUs. If you are using SLURM, use the `topology/block` plugin with one block per NVL72 domain and
`--segment` to keep the job in a single rack.

| Goal | Layout |
|------|--------|
| Large MoE | Wide node-scope EP at a divisor of the declared domain: `ep_size=72` at `NVLINK_DOMAIN_SIZE=72`, or `ep_size=64` at `NVLINK_DOMAIN_SIZE=64` when the expert count is a power of two |
| Long sequences | CP up to the domain width, at a divisor of it |
| Dense / attention-heavy | TP at a divisor of the domain (8, 9, 12, 18, 24 or 36 at domain 72); `tp_size=16` is refused |
| Multi-rack | TP/EP inside each rack, DP across racks; [PP](pipeline-parallelism.md) is the one axis meant to cross racks |
