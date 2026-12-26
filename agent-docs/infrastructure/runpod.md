# Multi-Node EP Training on RunPod InfiniBand Clusters

The repo does not ship RunPod tooling, so this is a manual runbook for multi-node EP on RunPod pods
with InfiniBand.

| Topology | `--ep_scope` | Inter-node traffic | Use |
|----------|--------------|--------------------|-----|
| Node-local EP | `node` | Gradients only (NCCL AllReduce over IB) | Default — EP stays on NVLink |
| Cross-node EP | `global` | Expert all-to-all (RDMA) + FSDP2 weight all-gathers and gradient reduce-scatters | Maximum expert distribution for large MoE; higher communication overhead |

EP does not divide the data-parallel width, so with only EP active `data_parallel_size = world_size`
([Stacking the dimensions](../parallelism/README.md#stacking-the-dimensions)). See
[Multi-Node Parallelism](../parallelism/multi-node.md) for the theory.

## Prerequisites

- At least 2 RunPod pods with InfiniBand and 8 GPUs each (H100/H200 SXM), all in the same data
  center / IB fabric.
- A persistent volume mounted at `/workspace`, at least 500 GB, to hold the weights, the HF cache
  and checkpoints.
- The training image. Point the pod's Container Image at `public.ecr.aws/whitecircle/halo:hopper`,
  which pulls anonymously and so doesn't need registry credentials, or build your own and push it to
  your own registry ([Docker Guide](docker.md), [AWS Auth](aws-auth.md)).
- A HuggingFace token if you're using a gated model, and optionally a WandB key.

Everything the run needs is already in the `halo:hopper` image, including the Mellanox NCCL defaults
(see [Docker](docker.md)).

The default CMD prints `Halo ready.` and exits, which stops a RunPod pod, so you have to override
the CMD with `sleep infinity`.

## Network setup

Designate one pod as Node 0 and take its **IB-routable** IP as `MASTER_ADDR` (not the public SSH IP):

```bash
hostname -I | awk '{print $1}'        # IB-routable IP
ibstat                                # expect State: Active
ib_write_bw -d mlx5_0                 # server on Node 0
ib_write_bw -d mlx5_0 <NODE0_IP>      # client on Node 1 — expect close to the port's line rate
                                      # (HDR 200 Gb/s = 25 GB/s); an order of magnitude below it
                                      # means the fabric is not what the pod advertises
```

If the diagnostics are missing, install them with
`apt-get install -y infiniband-diags perftest libibverbs-dev rdmacm-utils`. `ibstat` and `perfquery` come from
`infiniband-diags`, `ib_write_bw` from `perftest`. The training image has the NCCL fabric transports, but it
doesn't have these diagnostics.

Set only the environment-specific variables. The image covers the rest:

| Variable | Value | Purpose |
|----------|-------|---------|
| `NCCL_SOCKET_IFNAME` | `eth0` / `ib0` / `ibp*` | Override if NCCL auto-detects the wrong interface |
| `DIST_NCCL_TIMEOUT_MINUTES` | `30` (default) | NCCL collective watchdog in minutes; raise for very large cross-node collectives |
| `DIST_SHARED_FILESYSTEM` | `0` | RunPod pods have independent storage |
| `HF_HOME` | `/workspace/hf_cache` | HuggingFace cache on the volume |

The only watchdog setting is `DIST_NCCL_TIMEOUT_MINUTES`. Setting `NCCL_TIMEOUT` does nothing, because PyTorch does not read it. You can see the groups the watchdog covers, and the DeepEP barrier it does not, in [Launch Recipes → Environment variables](../parallelism/launch-recipes.md#environment-variables).

## Per-pod setup

```bash
cd /workspace
git clone https://github.com/whitecircle/halo.git code && cd code
export PYTHONPATH=/workspace/code   # the volume hides the image's own copy at /workspace
hf auth login --token $HF_TOKEN
wandb login $WANDB_API_KEY  # optional

python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -c "import deep_ep; print('DeepEP OK')"
python -c "import halo; print(halo.__file__)"   # /workspace/code/halo/__init__.py
python -c "from flash_attn_interface import flash_attn_func; print('FA3 OK')"

# Optional: pre-fetch the model on every pod (with DIST_SHARED_FILESYSTEM=0 each pod's local rank 0
# fetches it at load otherwise)
export HF_HOME=/workspace/hf_cache
python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/gpt-oss-20b', ignore_patterns=['*/*'])"
```

## EP topologies (2 nodes × 8 GPUs)

| Setup | EP | CP | TP | Scope | DP | Flags |
|-------|----|----|-----|-------|----|-------|
| Node-local EP (default) | 8 | 1 | 1 | `node` | 16 | `--expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true` |
| Long sequence (8K+) | 8 | 8 | 1 | `node` | 2 | `+ --context_parallel_size=8 --packing=false` (CP refuses packing) |
| Cross-node EP | 16 | 1 | 1 | `global` | 16 | `--expert_parallel_size=16 --ep_scope=global` |
| EP+TP (max memory efficiency) | 16 | 1 | 8 | `global` | 2 | `+ --tensor_parallel_size=8` |

- **Node-local EP**: each node runs its own EP group, all on NVLink, and only the gradient AllReduce goes
  across nodes. This is the simplest setup to debug.
- **Cross-node EP**: there is a single EP group over all 16 GPUs. It runs the expert all-to-all over IB
  RDMA, using the NCCL Gin backend. Each GPU holds fewer experts, so you have more memory for
  activations.
- **EP+TP**: the nodes share a single global EP group, subject to the
  [Topology rules](../parallelism/README.md#topology-rules).

[Configuration reference → ParallelismConfig](../reference/configuration-reference.md#parallelismconfig) lists
the flags and their defaults.

## Launch

Run this on each pod at the same time (use `tmux`). Both pods must use the same
`--expert_parallel_size`, `--ep_scope`, `--master_addr`, `--master_port` and `--nnodes`, and only
`--node_rank` differs.

```bash
#!/bin/bash
set -e
export DIST_NCCL_TIMEOUT_MINUTES=30
export HF_HOME=/workspace/hf_cache
export DIST_SHARED_FILESYSTEM=0       # RunPod pods have independent storage
export PYTHONPATH=/workspace/code

NODE_RANK=${1:?Usage: bash launch.sh <node_rank> <master_ip>}
MASTER_ADDR=${2:?Usage: bash launch.sh <node_rank> <master_ip>}
MASTER_PORT=${3:-29500}

cd /workspace/code
torchrun \
    --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    scripts/training/sft.py examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true \
    --output_dir=/workspace/checkpoints/run-001
```

Run `bash launch.sh 0 <master_ip>` on Node 0 and `bash launch.sh 1 <master_ip>` on Node 1. Use the
parallelism flags for your topology from the table above. To resume, add
`--resume_from_checkpoint=true`.

The YAML sets `save_only_model: true`, which makes the checkpoints smaller, but it also means that a
resume is a warm restart.

## Checkpoints and resume

For how checkpoints are formatted, the different save modes and how to resume, see
[Checkpoints & Resume](../reference/checkpoints.md). The notes below are specific to running on RunPod:

- The gathered save, which is the default, all-gathers the expert weights and writes sharded safetensors that
  are loadable with `from_pretrained()`. Every pod's save rank writes its own copy.
- `--save_sharded_ep` raises when the trainer is constructed for a multi-node job on a non-shared filesystem,
  because the per-rank shards would be scattered over the local disks of the pods, and `merge_ep_shards.py`
  needs all the shards in the same directory
  ([Checkpoints → Expert parallelism](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).
- You don't have to rsync anything to resume. When `DIST_SHARED_FILESYSTEM=0`, Halo forces
  `save_on_each_node=True`, so each pod's local rank 0 writes a complete checkpoint to its own disk. To
  resume, rerun `torchrun` on all the pods with `--resume_from_checkpoint=true`.

    Loading the trained EP/CP weights takes no manual step either, because the training scripts load
    the policy from the resumed checkpoint. Leave `model_name_or_path` set to the base model, which
    the reference and teacher models still resolve
    ([why](../reference/checkpoints.md#resume-by-parallelism-mode)).

- The automatic `WANDB_RUN_ID` changes with every launch, so export the same `WANDB_RUN_ID` on every pod
  to resume into one WandB run ([Checkpoints → Multi-node](../reference/checkpoints.md#multi-node)).

## Monitoring

```bash
nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.current.sm,memory.used,memory.total,temperature.gpu --format=csv -l 5
watch -n 2 "perfquery -x | grep -E 'XmtData|RcvData'"   # IB throughput counters
```

A rank that is hung in a collective still reads 100% utilization, so don't rely on utilization alone. Read it
together with board power and the SM clock
([GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)).

Only rank 0 prints training output. If you are having trouble with communication, set `NCCL_DEBUG=INFO` and
`NCCL_DEBUG_SUBSYS=ALL`, then look for `NCCL INFO NET/IB` (connection up) and `NCCL WARN`
(fallbacks/timeouts).

## Troubleshooting

See [Troubleshooting](../reference/troubleshooting.md) for pods that never rendezvous, InfiniBand being
down, a resume that finds no checkpoint on one pod, and more. Any cross-node dispatch is capped at 8,192
tokens per rank by default. If a cross-node EP run is slow, use node-local EP
([DeepEP](deepep.md#expert-parallelism-over-aws-efa)).

## Related pages

- [Multi-Node Parallelism](../parallelism/multi-node.md) · [Expert Parallelism](../parallelism/expert-parallelism.md)
- [Checkpoints & Resume](../reference/checkpoints.md)
- [DeepEP Installation](deepep.md) · [Docker Guide](docker.md)
