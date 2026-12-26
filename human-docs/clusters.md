# Clusters and Multi-Node

If you want to train across multiple nodes, you need to run one `torchrun` per node. Each of those
is launched in its own container, and they all need to run the same image.

Halo does not include a scheduler, so you can either use one of the SkyPilot or Nomad templates, or
launch the processes yourself.

## The launch pattern

On every node, start a container like in [Installation](installation.md), add `--network host`, and
run:

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR --master_port=29500 \
    scripts/training/sft.py examples/sft/gptoss/gptoss-20b-multinode-ep.yaml
```

The only argument that differs from node to node is `--node_rank`. Everything else must be the same
on every node, including `--nnodes`, `--nproc_per_node`, the master address and port, the config and
all the parallelism flags. Otherwise the job dies at startup with a process-group error.

- `MASTER_ADDR` needs to be an address that the compute fabric can route to (the InfiniBand or
  private IP, not the public SSH one). All of the nodes need to be able to reach each other on
  port 29500.
- The image needs to be present on all of the nodes before the launch. Either pull it or build it
  with `make build-*`. Flash Attention and DeepEP are compiled into the image, so installing on the
  bare host is not supported.
- On SLURM, you launch one torchrun per node, not one per GPU. Use `--ntasks-per-node=1`, and launch
  it with `srun bash -c 'torchrun --nnodes=$SLURM_NNODES --node_rank=$SLURM_NODEID ...'`. Keep the
  single quotes, because without them every task gets node rank 0.

## Storage

`DIST_SHARED_FILESYSTEM` declares whether nodes share a filesystem.

- **`1` (default): shared** NFS or Lustre. Global rank 0 does the downloads, and writes the model,
  except that a gathered EP save stripes its layers over the first rank of each node. Every rank
  writes its own optimizer shard.
- **`0`: per-node local disk** (RunPod pods, ephemeral NVMe). Every node saves its own copy. You
  don't need to copy anything to resume, as long as each node keeps the `--node_rank` it had. That
  is because the optimizer shards stay on the node that wrote them
  ([what has run on real machines](supported-matrix.md#validation)).

When you start a multi-node run, Halo checks your declarations against `output_dir` and the HF
caches, and refuses to start if one of them contradicts the mount. One input declaration covers both
caches, so `HF_HUB_CACHE` and `HF_DATASETS_CACHE` must be on the same kind of storage.

`DIST_SHARED_FILESYSTEM` is split into two variables: `DIST_INPUT_SHARED_FILESYSTEM` for the read
side and `DIST_OUTPUT_SHARED_FILESYSTEM` for the write side. If you're on a flaky NFS or EFS mount,
set the input side to `0` and keep the output side as a shared filesystem. This prevents remote
ranks from reading files that rank 0 is still writing, which is the source of the
`Stale file handle` error. It also keeps the checkpoints as a single authoritative copy
([Environment Variables](environment-variables.md)).

Here are a few more things to know about storage when you have more than one node:

- **Bounded waits.** When one rank goes first (for example, a download or a dataset pack), the
  others wait for it, up to `DIST_STORE_TIMEOUT_HOURS` (default 4). Increase this value for a
  100B-scale download or for packing an entire corpus. `DIST_STORE_TIMEOUT_HOURS` and
  `DIST_NCCL_TIMEOUT_MINUTES` must be the same on every rank, otherwise your job refuses to start.
- **Same model source everywhere.** If a local checkpoint is missing on some nodes, or the Hub
  caches are at different commits, the run raises on every rank before the load. You can either put
  the checkpoint or `HF_HOME` on a shared mount, or set `DIST_INPUT_SHARED_FILESYSTEM=0`, in which
  case each node downloads its own copy from the Hub (a local checkpoint must then exist on every
  node). Pin `model_revision` to a single commit. When downloading from the Hub, only the top-level
  files of the repo are fetched (config, tokenizer, weights, remote code). Weight dumps in
  subfolders are left on the Hub.
- **FA4 kernel cache.** The kernel cache for FA4 is under `HF_HOME` (or the temp dir if `HF_HOME` is
  read-only). It uses `flock` to lock files. If you have a shared `HF_HOME` that does not support
  `flock` across nodes (Lustre without `flock`, NFS with `nolock`), set
  `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` to node-local storage.

## Network fabric

InfiniBand and RoCE work with the NCCL defaults in the image. Three setups need extra environment:

- **AWS EFA.** Set `NCCL_NET_PLUGIN=ofi NCCL_NET=Libfabric` and pass `--device /dev/infiniband`. If
  you also want expert parallelism across nodes, set `NCCL_GIN_TYPE=2` and pass
  `--device /dev/gdrdrv` as well. Don't set these on an InfiniBand cluster, as they slow it down
  ([RDMA fabrics](../agent-docs/parallelism/multi-node.md#rdma-fabrics) ↗).
- **Multiple NICs.** Set `NCCL_SOCKET_IFNAME` to the fast interface, so that NCCL's bootstrap does
  not use the management network.
- **Rollout server on another node** (RL). The server needs the same fabric
  ([Rollout Servers](rollout-servers.md#across-nodes)).

On an NVL72 rack, set `NVLINK_DOMAIN_SIZE=72` to tell Halo that the NVLink domain is the rack, not
the node. The Grace hosts on the rack (GB200/GB300) are aarch64, which the images don't build for
([Installation](installation.md)).

## Cross-node expert parallelism

Cross-node EP needs an RDMA fabric. With the default `ep_scope: auto`, the EP group becomes global
once it exceeds the NVLink domain. `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml` is a
ready-made config.

![Two nodes at ep16 + tp8: node-local TP groups over NVLink, one global EP group whose all-to-all crosses RDMA, and DP pairs formed by matching TP positions](../agent-docs/assets/diagrams/ep_multi_node_layout.png)

Above one NVLink domain, EP with TP must be a single EP group for the whole job. On 2×8 GPUs,
`ep8 + tp2` forms two EP groups and is rejected at config time, but `ep16 + tp2` with
`ep_scope=global` runs. Pure EP has no such rule: node-local `ep8` on 2×8 is two DP replicas and
runs as is.

## Pipeline parallelism across nodes

PP assigns each stage a whole number of NVLink domains, and if a stage spans multiple domains, it
also does its own collectives across them. There are three recipes for PP across nodes, all for 2 × 8
GPUs. They all put one node in each stage, so only the boundary activations cross nodes, and you
launch them as above:

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR --master_port=29500 \
    scripts/training/sft.py examples/sft/qwen3/qwen3-8b-multinode-pp2.yaml
```

If you want EP inside each stage, use `examples/sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml`. To
split Muse Glimmer 30B, use
`examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-multinode-pp2.yaml`. All three configs set
`save_only_model: true`, so to resume with the optimizer, pass `--save_only_model=false`. If you're
using per-node storage, merge the directories from all the nodes before you load the result
([Per-node PP saves](checkpoints.md#per-node-pp-saves)). See
[Parallelism](parallelism.md#pipeline-parallelism) for what PP covers and what it refuses.

## HSDP

Plain FSDP2 shards every parameter across the whole job, so every all-gather
and reduce-scatter crosses the fabric. `--use_hsdp=true` shards within an NVLink
domain and replicates across domains, so only the gradient all-reduce leaves the
NVLink domain.

This only covers the plain data-parallel path, pure DP or CP. EP, TP, ETP and PP reject it at
startup, and on a single-domain job it does nothing.

## Rollout servers on other nodes

An RL job consists of the trainer ranks, the Ray actors that drive the environments, and one or more
rollout servers. The actors are CPU-only and can run beside the trainer or on GPU-less nodes. The
servers need their own GPUs, because a trainer rank and an engine cannot share one. See
[Rollout Servers](rollout-servers.md#where-the-server-lives) for the layouts and the port and fabric
setup.

## SkyPilot

The `launcher-configs/skypilot/{aws,nebius}/{nodelocal,crossnode}-ep.yaml` files launch GPT-OSS
120B, one task per cloud fabric and EP topology, each with rendezvous, fabric setup and storage
mounts. The [preset table](../agent-docs/infrastructure/skypilot.md#presets) ↗ retargets them to the
other shipped models at launch:

```bash
pip install "skypilot-nightly[aws]"   # or [nebius]
sky launch -c oss-120b launcher-configs/skypilot/aws/crossnode-ep.yaml \
    --env HALO_BUCKET=<your-bucket> --secret HF_TOKEN --secret WANDB_API_KEY
sky logs oss-120b --follow
```

Each YAML has `resources.image_id` commented out with the prebuilt image for its GPUs. Uncomment it
or pass `--image-id` before launching. `HALO_BUCKET` is the S3 bucket mounted at `/data` for caches
and checkpoints, and the shipped value is a placeholder. A multi-node `nodelocal-ep` launch needs
`--network-tier best`. On Nebius, the cross-node gradient sync otherwise runs over TCP with no error
([SkyPilot](../agent-docs/infrastructure/skypilot.md) ↗).

## RunPod

Halo does not ship RunPod automation, only a manual runbook
([RunPod](../agent-docs/infrastructure/runpod.md) ↗). It uses pods in a single datacenter on the
same InfiniBand fabric, `DIST_SHARED_FILESYSTEM=0`, and gathered (not sharded) saves.

## Nomad

`launcher-configs/nomad/` contains batch job specs for a Nomad cluster you already run: a single-GPU
LoRA job, 8-GPU node-local EP, and a two-node EP recipe. Nomad does not provision anything (you need
to set up the GPU clients, the NVIDIA device plugin and a scratch disk), so these are closer to raw
`docker run` than the SkyPilot tasks.

```bash
# scratch_host_path: the clients' large volume (no default)
nomad job plan -var 'scratch_host_path=/path/to/large/volume' launcher-configs/nomad/qwen3.5-35b-a3b-8gpu-ep.nomad.hcl
nomad job run  -var 'scratch_host_path=/path/to/large/volume' launcher-configs/nomad/qwen3.5-35b-a3b-8gpu-ep.nomad.hcl
```

Nomad has no gang scheduling, so a two-node job can half-place, with rank 0 holding 8 GPUs and rank
1 waiting. The spec bounds this with a rendezvous timeout, but it can't prevent it
([Nomad](../agent-docs/infrastructure/nomad.md) ↗).

## Hugging Face Jobs

You can also run a job on managed cloud GPUs (`h200`, `h200x8`, `rtx-pro-6000`) with a single
command. See [Running Halo on Hugging Face Jobs](huggingface-jobs.md) for how to do this with Halo's
prebuilt images from Amazon ECR Public, Storage Buckets and Network Groups.

## Modal

Modal runs serverless training on one GPU, on eight, or on several nodes over RDMA (`B200`, `H200`,
`H100`), using Halo's prebuilt images from Amazon ECR Public, `whitehalo`, and Modal Volumes v2. See
[Running Halo on Modal](modal.md).

## Daytona

For a single Daytona GPU sandbox of up to 8 GPUs (`B300`, `B200`, `H200`, `H100`), using Halo's
prebuilt images and a Daytona volume for checkpoints, see [Running Halo on Daytona](daytona.md).
Halo has no multi-node recipe for Daytona.

## When it hangs

If you hit NCCL timeouts, rendezvous errors or stragglers, see
[Troubleshooting](troubleshooting.md#multi-node-and-clusters).
[Multi-Node](../agent-docs/parallelism/multi-node.md) ↗ and
[Launch Recipes](../agent-docs/parallelism/launch-recipes.md) ↗ have the launch commands for each
topology.
