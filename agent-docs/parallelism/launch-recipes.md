# Multi-Node Launch Recipes

This page is a collection of runnable commands for multi-node training. Here you'll find the torchrun and SLURM launch commands, how to save and load checkpoints with EP, and how to set up the filesystems.

For the process-group layout, node-local vs cross-node scope and the `ParallelismConfig` API, see [Multi-Node Training](multi-node.md). For provisioning a cluster with SkyPilot, see [SkyPilot](../infrastructure/skypilot.md).

The commands on this page assume N × 8-GPU nodes with an RDMA fabric (InfiniBand/RoCE or AWS EFA, see [RDMA fabrics](multi-node.md#rdma-fabrics)). You run one `torchrun` per node, and it forks the 8 per-GPU ranks. The EP all-to-all uses NVLink inside the node, and RDMA only when `ep_scope="global"` makes the EP group span nodes.

For a ready-to-run example that covers cross-node EP, node-local EP + DP, EP+TP and the NVL72 variant, see `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml`.

The pipeline-parallel recipes, one stage per node, are launched the same way ([Pipeline Parallelism → Launching](pipeline-parallelism.md#launching)).

## torchrun

Launch one `torchrun` per node, and increment `--node_rank`. The config sets `expert_parallel_size: 16` and `ep_scope: global`, which gives you cross-node EP across both nodes. You can override every parallelism field on the command line:

- **Node-local EP + DP:** `--expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true`. The config pins the per-expert loop for `ep16`, and that loop is 28% slower than the grouped GEMM at `ep8`. On one 8× B300 host, it gets 14,402 vs 20,066 tok/s/GPU.

```bash
# Node 0 (master): --node_rank=0 ; Node 1: --node_rank=1
torchrun \
    --nnodes=2 \
    --node_rank=0 \
    --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml
```

You don't need `--nnodes`, `--node_rank` or `--master_*` on a single node. Run `torchrun --nproc_per_node=8 scripts/training/sft.py <config> --expert_parallel_size=8 --use_grouped_gemm=true`.

The `--*_parallel_size` flags set the size of each parallelism axis, either in the YAML or on the CLI. They combine wherever [Supported combinations](README.md#supported-combinations) allows. Every axis needs `torchrun` (see [Two launchers](data-parallelism.md#two-launchers)). If you use `accelerate launch`, which Halo detects through `ACCELERATE_MIXED_PRECISION` or `ACCELERATE_USE_FSDP` (`is_accelerate_launch`), any axis flag raises.

If you run the training script with a plain `python` command, it trains on the one GPU that it binds, no matter how many are visible, because `init_training_script` pins `n_gpu` to 1 and HF never wraps the model in `nn.DataParallel`. The `halo launch` command is only for single-node runs.

On a multi-socket host, add `--numa-binding node` to each `torchrun` invocation. Each rank then runs on the NUMA node that its GPU is attached to, which is useful when the CPU is the bottleneck, as in overhead-bound runs such as TP or small-batch EP (see [NUMA binding](../optimization/throughput-benchmarks.md#numa-binding)).

The log-writing rank, which is global rank 0 on a shared output filesystem, or local rank 0 on each node otherwise, tees its stdout and stderr to `<output_dir>/log/run.log`. This way, a detached run keeps its console output, without needing a shell redirect.

A shell redirect of the launch itself also captures the output of the other ranks, such as a crash on a rank other than 0. The [detached Docker launch](../infrastructure/docker.md#standard-training-launch) redirects with `> "$D/<job>.log" 2>&1`.

If the log directory or `tee` cannot be set up, the log-writing rank logs a warning and the run continues without the file.

## SLURM

Request exactly one task per node. That way `srun` launches one `torchrun` per node, and that `torchrun` forks one process per GPU. If you request `--ntasks-per-node=8`, you get 8 torchruns × 8 = 64 processes per node.

If you try `srun --ntasks-per-node=N <script>`, which is one task per GPU without `torchrun`, Halo refuses it at startup. The step does declare its world via `SLURM_STEP_NUM_TASKS`, but it doesn't provide an `env://` rendezvous (it does not set `MASTER_ADDR` and `MASTER_PORT`), so no process group can be created. You can either use the recipe below, or set `MASTER_ADDR` and `MASTER_PORT` identically in all tasks. If you run one container per `srun` task, forward `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_STEP_NUM_TASKS` and `SLURM_STEP_TASKS_PER_NODE` into the container alongside `MASTER_ADDR` and `MASTER_PORT` (`halo/runtime/ranks.py` ignores `SLURM_NTASKS` and `SLURM_NTASKS_PER_NODE`, so omitting `SLURM_STEP_NUM_TASKS` crashes ranks above 0 with `rank N in a world of 1`, and uneven per-node task counts in `SLURM_STEP_TASKS_PER_NODE` raise `ValueError`).

Only an `srun` step is read as a world. If you run `python` once from an `sbatch` script or an `salloc` shell, it's one process, regardless of how many tasks the job requested.

The ranks must be placed `gpus_per_node` per machine, in order. Every node-local EP/CP/TP/ETP group is a contiguous block of ranks, so `ParallelismConfig` rejects a round-robin placement, like `srun --distribution=cyclic` with an exported rendezvous. You can either run one `torchrun` per node, or use `--distribution=block`.

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8

export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29500

srun bash -c 'torchrun \
    --nnodes=$SLURM_NNODES \
    --node_rank=$SLURM_NODEID \
    --nproc_per_node=$SLURM_GPUS_PER_NODE \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml'
```

The single quotes let each task expand its own `$SLURM_NODEID`. If you leave them out, the batch shell expands the variable once, to `0`, so all the nodes think they are rank 0 and the rendezvous times out with `DistStoreError`.

## Other schedulers

Halo has no scheduler-specific integration. Kubernetes, Kubeflow PyTorchJob, Nomad, Ray, plain SSH,
whatever you use, the launch is the same: one `torchrun` per node, with its `--node_rank`, and all of
them pointing at the same rendezvous endpoint.

Halo only reads rank and topology from the standard torchrun and `SLURM_*` variables, so you need to
map your scheduler's notion of node index to `--node_rank`. On Kubernetes that is
`JOB_COMPLETION_INDEX`, on SkyPilot `SKYPILOT_NODE_RANK`, and on Nomad `NOMAD_ALLOC_INDEX` within a
single group.

The Nomad specs that come with Halo do something different: they declare one group per rank and set
`NODE_RANK` literally ([Nomad](../infrastructure/nomad.md)).

The managed cloud recipes are in [SkyPilot](../infrastructure/skypilot.md) (AWS EFA / Nebius IB) and
[RunPod](../infrastructure/runpod.md) (InfiniBand pods).

## Environment variables

```bash
export DIST_SHARED_FILESYSTEM=1      # default; "0" for per-node local storage
export DIST_NCCL_TIMEOUT_MINUTES=60  # NCCL watchdog; toolkit default 30 (PyTorch's own is 10)
export DIST_STORE_TIMEOUT_HOURS=4    # default; bounds c10d-store waits
export NCCL_SOCKET_IFNAME=<your fast NIC>  # multi-homed node: `ib0` on IB, the ENA iface on AWS
# The image bakes the IB/RoCE NCCL defaults and CUDA_DEVICE_MAX_CONNECTIONS=1
# (agent-docs/infrastructure/docker.md#baked-in-environment-variables); InfiniBand/RoCE needs no fabric env.
# export NVLINK_DOMAIN_SIZE=72        # GB200/GB300 NVL72 only; leave unset on ≤8-GPU nodes
# export NCCL_DEBUG=INFO              # optional; overrides the image's WARN
```

The launch environment for each fabric is in [Multi-Node → RDMA fabrics](multi-node.md#rdma-fabrics): AWS
EFA's plugin variables, the proxy GIN that cross-node EP needs over EFA, and a rollout server on another node.

`DIST_NCCL_TIMEOUT_MINUTES` is the only NCCL watchdog setting, and it must be set identically on every node.
The process group is created before the config is parsed, so a training config that sets `ddp_timeout` to
something other than its default is refused. `init_distributed` pins the value as the default for every later
`dist.new_group()` call, which carries it onto the DTensor meshes of the DP, HSDP and TP axes, since
`init_device_mesh` takes no timeout. The EP/CP/PP subgroups pass it explicitly (`new_group` or `split_group`).

The setting does not bound the DeepEP dispatch/combine kernels, which use the `ElasticBuffer` GPU-side barrier
instead of the PyTorch watchdog.

See
[Configuration Reference → Environment variables](../reference/configuration-reference.md#environment-variables)
for DeepEP's own variables. The backend sets `EP_DISABLE_GIN` from the EP topology, and both images set
`EP_SUPPRESS_NCCL_CHECK`, which DeepEP reads at `import deep_ep`.

## Checkpointing with EP

`save_sharded_ep` picks the save mode, and a sharded save has to be merged before loading:

```bash
python scripts/after_training/merge_ep_shards.py --input_dir checkpoint/ --output_dir merged/
```

See [Expert Parallelism → Checkpointing](expert-parallelism.md#checkpointing) for the two modes, save-rank memory, and every `save_sharded_ep` rejection, and [Checkpoints & Resume](../reference/checkpoints.md) for resume semantics.

## File system

Set `DIST_SHARED_FILESYSTEM=1` (the default) if you have shared storage, like NFS, Lustre or GPFS, or `0` if each node has its own local storage. If your input and output filesystems are different, for example because you have per-node input caches next to a shared mount for checkpoints on a slow NFS export, set `DIST_INPUT_SHARED_FILESYSTEM` and `DIST_OUTPUT_SHARED_FILESYSTEM` separately.

If you use per-node output storage, see [Multi-Node → Shared vs node-local storage](multi-node.md#shared-vs-node-local-storage) for what it changes in a parallel run. See [Filesystem Handling](../data/filesystem-handling.md) for how this is coordinated and probed at startup.

The weights take about 2 bytes per parameter in bf16, which is the same size as a `save_model` export. That's about 14 GB for a 7B MoE model, 40 GB for a 20B model, and 140 GB for a 70B model. In a per-rank sharded save, each rank writes roughly `full / ep_size`.

A training checkpoint keeps the fp32 masters (`fp32_router`, `fp32_experts`, `fp32_non_ep_params`), which take 4 bytes per element. It also saves the optimizer state, which is 4 bytes per parameter for AdamWBF16, unless you set `save_only_model: true`.

## Preflight

Because EP all-to-all traffic goes over NVLink within a node, a marginal lane silently caps your
throughput, or hangs the run.

You can check the health of your links using `scripts/profiling/nvlink_health.py`. This script reads
`nvidia-smi` counters. It does not allocate any GPU, so it is safe to run next to a live job. It
distinguishes between hard faults and FEC-absorbed churn, and returns a non-zero exit code if any link is
unhealthy or down.

Run it before a long launch:

```bash
python scripts/profiling/nvlink_health.py            # summary, exit 1 if unhealthy or down
```

If your dataset is pre-tokenized and sharded per rank (`num_shards >= data_parallel_size`), see
[Data Loading → Pre-processed (sharded) datasets](data-loading.md#pre-processed-sharded-datasets). If
your launch fails, [Troubleshooting](../reference/troubleshooting.md) has the symptoms and fixes
(rendezvous, RDMA, config rejections).
