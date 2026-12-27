# Multi-Node Launch Recipes

This page covers the runnable commands for multi-node training: torchrun and SLURM, EP checkpoint save and load, and filesystem setup. For the process-group layout, node-local vs cross-node scope, and the `ParallelismConfig` API, see [Multi-Node Training](multi-node.md). For SkyPilot cluster provisioning, see [SkyPilot](../infrastructure/skypilot.md).

These recipes assume N × 8-GPU nodes on an RDMA fabric (InfiniBand/RoCE or AWS EFA, see [RDMA fabrics](multi-node.md#rdma-fabrics)). Launch one `torchrun` per node, which forks the 8 per-GPU ranks. The EP all-to-all uses NVLink within a node and RDMA only when `ep_scope="global"` makes the EP group span nodes. For a ready-to-run example covering cross-node EP, node-local EP + DP, EP+TP and the NVL72 variant, see `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml`. The pipeline-parallel recipes, one stage per node, launch the same way ([Pipeline Parallelism → Launching](pipeline-parallelism.md#launching)).

## torchrun

Run one `torchrun` per node, incrementing `--node_rank`. The config ships `expert_parallel_size: 16` with `ep_scope: global`, which is cross-node EP across both nodes, and every parallelism field can be overridden on the command line:

- **Node-local EP + DP:** `--expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true`. The config pins the per-expert loop for `ep16`, and that loop is 28% slower at `ep8` (14,402 vs 20,066 tok/s/GPU on one 8× B300 host).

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

On a single node, drop `--nnodes`, `--node_rank` and `--master_*` and run `torchrun --nproc_per_node=8 scripts/training/sft.py <config> --expert_parallel_size=8 --use_grouped_gemm=true`. Each axis is a `--*_parallel_size` flag, in the YAML or on the CLI, and the flags combine where [Supported combinations](README.md#supported-combinations) allows. Every axis needs `torchrun` ([Two launchers](data-parallelism.md#two-launchers)): `accelerate launch`, detected through `ACCELERATE_MIXED_PRECISION` or `ACCELERATE_USE_FSDP` (`is_accelerate_launch`), raises on any axis flag. A plain `python` launch trains on the one GPU it binds, however many are visible, because `init_training_script` pins `n_gpu` to 1 and HF never wraps the model in `nn.DataParallel`. `halo launch` is single-node only.

On a multi-socket host, add `--numa-binding node` to each `torchrun` so every rank runs on its GPU's NUMA node. This helps when the CPU is the bottleneck, as on overhead-bound runs like TP and small-batch EP ([NUMA binding](../optimization/throughput-benchmarks.md#numa-binding)).

The log-writing rank (global rank 0 on a shared output filesystem, or local rank 0 on each node otherwise) tees its stdout and stderr to `<output_dir>/log/run.log`, so a detached run keeps its console output without a shell redirect. Redirecting the launch itself (`> "$D/<job>.log" 2>&1`, as in the [detached Docker launch](../infrastructure/docker.md#standard-training-launch)) additionally captures the other ranks, such as a crash on a rank other than 0. If the log directory or `tee` cannot be set up, that rank logs a warning and the run continues without the file.

## SLURM

Request exactly one task per node, so that `srun` launches one `torchrun` per node, which forks the per-GPU ranks. With `--ntasks-per-node=8`, you would get 8 torchruns × 8 = 64 processes per node.

`srun --ntasks-per-node=N <script>`, one task per GPU with no `torchrun`, is refused at startup. The step declares its world through `SLURM_STEP_NUM_TASKS`, but it supplies no `env://` rendezvous, so `MASTER_ADDR` and `MASTER_PORT` are unset and no process group can be built. Use the recipe below, or export both identically on every task. If you run a container per task, pass the step's `SLURM_*` variables into it. Only an `srun` step is read as a world. A `python` started once from an `sbatch` script or an `salloc` shell is one process, whatever task count the job asked for.

Ranks must be placed `gpus_per_node` per machine, in order. Every node-local EP/CP/TP/ETP group is a contiguous rank block, so `ParallelismConfig` rejects a round-robin placement (`srun --distribution=cyclic` with an exported rendezvous). Use one `torchrun` per node, or `--distribution=block`.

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

The single quotes make each task expand its own `$SLURM_NODEID`. Unquoted, the batch shell expands it once, to `0`, so every node claims rank 0 and the rendezvous times out with `DistStoreError`.

## Other schedulers

There is no scheduler-specific integration. Any orchestrator (Kubernetes, Kubeflow PyTorchJob, Nomad,
Ray, plain SSH) launches the same way: one `torchrun` per node with its `--node_rank`, all pointing to
the same rendezvous endpoint. Halo reads rank and topology only from the standard torchrun and
`SLURM_*` variables, so you need to map your scheduler's node index onto `--node_rank` (Kubernetes
`JOB_COMPLETION_INDEX`, SkyPilot `SKYPILOT_NODE_RANK`, Nomad `NOMAD_ALLOC_INDEX` within a single
group). The shipped Nomad specs instead declare one group per rank and set `NODE_RANK` literally
([Nomad](../infrastructure/nomad.md)).

[SkyPilot](../infrastructure/skypilot.md) (AWS EFA / Nebius IB) and
[RunPod](../infrastructure/runpod.md) (InfiniBand pods) have the managed cloud recipes.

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

The per-fabric launch environment is in [Multi-Node → RDMA fabrics](multi-node.md#rdma-fabrics): AWS EFA's plugin
variables, the proxy GIN that cross-node EP needs over EFA, and a rollout server on another node.

`DIST_NCCL_TIMEOUT_MINUTES` is the only NCCL watchdog setting, and it must be set identically on every
node. The process group is created before the config is parsed, so a training config that sets
`ddp_timeout` away from its default is refused. `init_distributed` pins the value as the default for
every later `dist.new_group()`, which carries it onto the DTensor meshes of the DP, HSDP and TP axes,
since `init_device_mesh` takes no timeout. The EP/CP/PP subgroups pass it explicitly (`new_group` or
`split_group`). It does not bound the DeepEP dispatch/combine kernels, which use the `ElasticBuffer`
GPU-side barrier instead of the PyTorch watchdog.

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

Set `DIST_SHARED_FILESYSTEM=1` (default) for shared storage (NFS, Lustre, GPFS) or `0` for per-node local storage. Use `DIST_INPUT_SHARED_FILESYSTEM` and `DIST_OUTPUT_SHARED_FILESYSTEM` separately when the two differ (e.g., per-node input caches next to shared-mount checkpoints on a slow NFS export). See [Multi-Node → Shared vs node-local storage](multi-node.md#shared-vs-node-local-storage) for what per-node output storage changes in a parallel run, and [Filesystem Handling](../data/filesystem-handling.md) for how this is coordinated and probed at startup.

Weights take about 2 bytes per parameter in bf16 (7B MoE ≈ 14 GB, 20B ≈ 40 GB, 70B ≈ 140 GB), the same size as a `save_model` export, or roughly `full / ep_size` for a per-rank sharded save. A training checkpoint keeps fp32 masters (`fp32_router`, `fp32_experts`, `fp32_non_ep_params`) at 4 bytes per element and adds the optimizer state (4 bytes per parameter for AdamWBF16), unless `save_only_model: true` is set.

## Preflight

EP all-to-all goes over NVLink inside a node, so a marginal lane silently caps throughput or hangs a run.
`scripts/profiling/nvlink_health.py` reads `nvidia-smi` counters and allocates no GPU, so it is safe to run
next to a live job. It exits non-zero if it finds no links, a link is unhealthy or down, or a GPU has
fewer active links than its peers. Run it before a long launch:

```bash
python scripts/profiling/nvlink_health.py            # summary, exit 1 if the check fails
```

For pre-tokenized, per-rank sharded datasets (`num_shards >= data_parallel_size`), see
[Data Loading → Pre-processed (sharded) datasets](data-loading.md#pre-processed-sharded-datasets). For a
launch that fails, see [Troubleshooting](../reference/troubleshooting.md) for symptoms and fixes
(rendezvous, RDMA, config rejections).
