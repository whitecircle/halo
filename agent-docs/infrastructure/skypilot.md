# SkyPilot Deployment

SkyPilot provisions the clusters for MoE training on AWS (EFA) and Nebius (InfiniBand). There are four tasks, one per cloud fabric and EP topology, at `launcher-configs/skypilot/{aws,nebius}/{nodelocal,crossnode}-ep.yaml`, each defaulting to GPT-OSS 120B. The [presets](#presets) retarget them at launch, and for another MoE family you change `CONFIG_PATH`.

## Install and authenticate

```bash
pip install "skypilot-nightly[nebius,aws]"   # nightly has best H200 availability
```

For Nebius, install the CLI (`curl -sSL https://storage.ai.nebius.cloud/nebius/install.sh | bash`), run `nebius init`, then run `nebius-setup.sh` from [nebius-solution-library](https://github.com/nebius/nebius-solution-library)`/skypilot`. For AWS, run `aws configure`. Verify either with `sky check`.

## Launch

Every task needs two settings before it can run, and launching without them provisions the nodes and only then
fails. Set `resources.image_id` by uncommenting it in the task or passing `--image-id`
([Docker image](#docker-image)), and point the S3 mount at your bucket with `--env HALO_BUCKET=<your-bucket>`
([Storage](#storage)). Each task also pins its provider's region, `us-east-1` on AWS and `eu-north1` on Nebius,
so change it to match your quota or delete the key for cross-region failover.

```bash
sky launch -c oss-120b launcher-configs/skypilot/nebius/crossnode-ep.yaml \
  --secret HF_TOKEN --secret WANDB_API_KEY   # --secret masks tokens in logs
```

As shipped, `nodelocal-ep` runs EP=8 at node scope on one B200:8 node (`halo:blackwell`) and `crossnode-ep` runs EP=16 at global scope on two H200:8 nodes (`halo:hopper`). Each task reads its run settings from `envs`: `CONFIG_PATH` names the training config, and `MODEL`, `EXPERT_PARALLEL_SIZE`, `EXPERT_PARALLEL_SCOPE`, `OUTPUT_DIR` and `WANDB_PROJECT` are forwarded as `--model_name_or_path`, `--expert_parallel_size`, `--ep_scope`, `--output_dir` and `--project_name`. Every `envs:` key can be set at launch with `--env KEY=VALUE`, and every `resources` field with its `sky launch` flag (`--gpus`, `--num-nodes`, `--memory`, `--disk-size`, `--network-tier`, `--image-id`), so you can retarget a task without editing its YAML. To chain stages, point `MODEL` at a stage-1 `output_dir`. When you change `MODEL`, retarget `OUTPUT_DIR` and `WANDB_PROJECT` as well, or the run writes into the shipped checkpoint directory and project.

The two `crossnode-ep` files are not interchangeable: beyond `cloud` and `region`, they differ in the RDMA fabric setup below (the fabric env, the `/dev/gdrdrv` device and the `setup:` probe), and no launch flag supplies the device or the probe. The two `nodelocal-ep` files differ only in the EFA env the AWS `run:` block exports when there is more than one node.

## Presets

| Model | Task | `--env` | Resources |
|---|---|---|---|
| GPT-OSS 120B | both | none (the default) | as shipped |
| Qwen3.5-122B-A10B | both | `CONFIG_PATH=examples/sft/qwen3_5/qwen3.5-122b-a10b-ep.yaml`, `MODEL=Qwen/Qwen3.5-122B-A10B`, `OUTPUT_DIR=/data/checkpoints/qwen35-122b`, `WANDB_PROJECT=halo-qwen35-122b` | as shipped |
| GPT-OSS 20B | `nodelocal-ep` | `CONFIG_PATH=examples/sft/gptoss/gptoss-20b-multinode-ep.yaml`, `MODEL=openai/gpt-oss-20b`, `OUTPUT_DIR=/data/checkpoints/oss-20b`, `WANDB_PROJECT=halo-20b-nodelocal` | `--num-nodes 2 --network-tier best`, `--gpus H100:8` (AWS) or `H200:8` (Nebius), `--image-id docker:public.ecr.aws/whitecircle/halo:hopper`; `--memory 256+ --disk-size 1500` suffice |

The 120B and 122B models run `nodelocal-ep` on Blackwell only, where a B200's 180 GB per GPU is the minimum and a B300 has headroom. Lower `max_length` if you get an OOM. Both models need the shipped `memory: 512+` and `disk_size: 3000`. Both gpt-oss presets load the release as OpenAI ships it, `openai/gpt-oss-120b` by default and `openai/gpt-oss-20b` for the 20B row, and decode its experts at load ([GPT-OSS → Configs](../models/gpt-oss.md#configs)). The 20B preset keeps EP inside each node and adds cross-node data parallelism over the fabric, so it requires `--network-tier best` ([AWS EFA and Nebius InfiniBand](#aws-efa-and-nebius-infiniband)).

## Cross-node expert parallelism

Cross-node EP distributes the MoE experts across nodes, so a model that is too large for one node can fit. At
EP=16, each rank holds `num_experts / 16` experts, so GPT-OSS-120B's 128 experts give 8 per rank, with node 0
holding experts 0–63 and node 1 holding 64–127. The dispatch runs over NVLink within a node and InfiniBand or
EFA RDMA between nodes.

Set these in the SkyPilot YAML `envs`:

```yaml
envs:
  EXPERT_PARALLEL_SIZE: "16"     # EP group size across both nodes
  EXPERT_PARALLEL_SCOPE: "global"  # cross-node (not node-local)
  MAX_LENGTH: "8192"             # cross-node dispatch ceiling (~8k tokens/rank over Gin); pins any overridden config to it
  DIST_SHARED_FILESYSTEM: "1"    # default; "0" for local-only FS
```

Both `run:` blocks are a plain `torchrun --nnodes=$SKYPILOT_NUM_NODES ... scripts/training/sft.py $CONFIG_PATH`
that forwards `--expert_parallel_size` and `--ep_scope` (and `--max_length` in `crossnode-ep`) from these envs,
without the `halo` CLI. `MAX_LENGTH` is a `crossnode-ep` knob, because the training configs are tuned for a
single NVLink domain, but cross-node dispatch is capped at 8192 tokens/rank
([DeepEP → AWS EFA](deepep.md#expert-parallelism-over-aws-efa)) and is rejected above it.

### AWS EFA and Nebius InfiniBand

The Nebius (IB) tasks keep the image's InfiniBand defaults. A multi-node AWS (EFA) run sets the EFA launch env:
`crossnode-ep` has it in its `envs`, while the AWS `nodelocal-ep` exports it in its `run:` block only when
`SKYPILOT_NUM_NODES > 1`, so a single node stays NVLink-only. `NCCL_PROTO` is left to the plugin's own probe.

```yaml
envs:                       # AWS crossnode-ep; nodelocal-ep exports the first two on >1 node
  NCCL_NET_PLUGIN: ofi
  NCCL_NET: Libfabric
  NCCL_GIN_TYPE: "2"        # cross-node EP only (proxy GIN)
```

Every task sets `config.docker.run_options: ["--ipc=host", "--ulimit", "memlock=-1", "--ulimit",
"stack=67108864", "--shm-size=128g"]`. Only AWS `crossnode-ep` prepends
`"--device", "/dev/gdrdrv"`, because node-local EP needs neither proxy GIN nor GDRCopy.

`crossnode-ep` sets `resources.network_tier: best` so SkyPilot provisions the EFA/InfiniBand interfaces; `nodelocal-ep` omits it, so a multi-node `nodelocal-ep` launch passes `--network-tier best`.

On AWS, SkyPilot attaches only one EFA interface unless you set `aws.use_internal_ips: true` in `~/.sky/config.yaml` (you cannot set it in a task file). That setting requires a private subnet plus `aws.use_ssm` or `aws.ssh_proxy_command`. Without it, all ranks share one NIC.

On Nebius, `--network-tier best` is the only guard for the fabric. The Nebius tasks do not set `NCCL_NET`, so a multi-node `nodelocal-ep` launched without the flag runs the cross-node gradient sync over TCP sockets with no error. On AWS, `NCCL_NET=Libfabric` fails the launch instead.

See [DeepEP → Expert parallelism over AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa) for the GIN-plugin prerequisites and the measured B300 EFA numbers, and [Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics) for the per-fabric env and verification (`fi_info -p efa` or `ibstat`).

### NVL72 racks (GB200/GB300)

On NVL72, the NVLink domain spans the rack (72 GPUs across 18 OS nodes), so node-local grouping should target the rack. Set `NVLINK_DOMAIN_SIZE: "72"` and `EXPERT_PARALLEL_SCOPE: "node"` in `envs`. No change is needed on standard 8-GPU hosts, because the default reads `gpus_per_node`. See [Multi-Node → NVL72](../parallelism/multi-node.md#gb200gb300-nvl72-multi-node-nvlink). The published images are x86_64-only, so you need to build an arm64 image for the rack's Grace (aarch64) hosts first ([Docker](docker.md)).

### NCCL collective timeout

Model loading rarely holds a collective for long, because the source agreement and the eager loads join over the c10d store (`DIST_STORE_TIMEOUT_HOURS`), and the default lazy EP load reads on every rank at once ([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)). A gathered save does, because the non-writing ranks wait in its per-layer expert gathers while the save rank streams each flush to disk ([Checkpoints → Multi-node](../reference/checkpoints.md#multi-node)). Every shipped `crossnode-ep` task sets `DIST_NCCL_TIMEOUT_MINUTES: "60"` in `envs`. Raise it there if a save is slower still.

## Storage

Every shipped task declares two mounts:

```yaml
file_mounts:
  /workspace: {source: ., mode: COPY}                  # the repo
  /data:      {source: "s3://${HALO_BUCKET}/halo", mode: MOUNT}   # bucket from envs; --env HALO_BUCKET=... retargets
```

`HALO_BUCKET` is the placeholder you must set (`--env HALO_BUCKET=<your-bucket>`); `HF_HOME`,
`HALO_DATA_ROOT` (Halo's scratch root) and `OUTPUT_DIR` all resolve under `/data`.

| Mode | Use case | Write |
|------|----------|-------|
| `COPY` | Small datasets (<100GB), read-only | No |
| `MOUNT` | Checkpoints, write-heavy persistence | Yes |
| `MOUNT_CACHED` | Large models/datasets, read-heavy | Yes (async) |

Pre-upload large models (>10GB) to S3 once. `/data` is the bucket's `halo/` prefix, so sync below it:

```bash
aws s3 sync models/qwen3.5-122b-a10b s3://<your-bucket>/halo/models/qwen3.5-122b-a10b/
```

Then point the run at it with `--env MODEL=/data/models/qwen3.5-122b-a10b`, since the shipped tasks
default `MODEL` to a Hub id and keep only their writes under `/data`
(`OUTPUT_DIR: /data/checkpoints/...`). For `MOUNT_CACHED` reads, add a second `file_mounts` entry for
the model prefix and point `MODEL` at it, keeping checkpoints on the `MOUNT`. You can also download
from HF at runtime with `HF_HOME` on a `MOUNT_CACHED` bucket so the cache survives restarts.

In multi-node training, all nodes share a `MOUNT` checkpoint bucket, so any node can save and reload
after preemption. Pull results with `aws s3 sync`, `rsync -Pavz oss-120b:/data/checkpoints/ ./`, or
SSH. Manage buckets with `sky storage ls` / `delete`.

## Docker image

The shipped YAMLs leave `resources.image_id` unset, so uncomment it or pass `--image-id`. Each names the
prebuilt image for its shipped GPUs in a commented line under `resources`, and that image pulls anonymously
with no AWS account or registry login.

Each task's `setup:` block fails fast if `flash_attn` or `deep_ep` is not importable, so you need the prebuilt image and
cannot fall back to a from-source build on a bare node. The `hopper` image is for H100/H200 (`crossnode-ep`, the GPT-OSS
20B preset) and `blackwell` is for B200/B300 (`nodelocal-ep` as shipped). To use your own build, push it to a registry
the nodes can reach and point `image_id` there ([Docker](docker.md)).

```yaml
resources:
  image_id: docker:public.ecr.aws/whitecircle/halo:hopper
```

## Cluster management

```bash
sky status                   # list clusters
sky logs <cluster> --follow  # logs
ssh <cluster>                # SSH in
sky stop <cluster>           # stop, preserve state
sky down <cluster>           # terminate
```

For spot instances with auto-recovery, use a managed job. Launch one with `sky jobs launch` using `use_spot: true` and `job_recovery: failover`, because a plain `sky launch` cluster does not recover from spot preemption. To auto-stop an idle cluster, use `sky launch --idle-minutes-to-autostop 30`. To check pricing, use `sky show-gpus H200`.

## Troubleshooting

- **Cross-node EP hangs**: verify RDMA with `ibstat` (Nebius) or `fi_info -p efa` (AWS); on AWS also confirm `/dev/gdrdrv` reached the container.
- **NCCL errors**: check the NCCL env vars in the YAML and the launch's `--env`; inspect setup with `sky logs <cluster> --status`.

[Troubleshooting](../reference/troubleshooting.md) covers OOM, NCCL timeouts and config rejections.

## Resources

- [SkyPilot docs](https://docs.skypilot.co/) · [YAML spec](https://docs.skypilot.co/en/latest/reference/yaml-spec.html) · [Storage](https://docs.skypilot.co/en/latest/reference/storage.html)
- [Nebius SkyPilot integration](https://docs.nebius.com/3p-integrations/skypilot)
- [Multi-Node](../parallelism/multi-node.md) · [Expert Parallelism](../parallelism/expert-parallelism.md)
