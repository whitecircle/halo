# SkyPilot Deployment

The SkyPilot tasks provision the clusters for MoE training on AWS (EFA) and Nebius (InfiniBand). There are four, one for each cloud fabric and EP topology, in `launcher-configs/skypilot/{aws,nebius}/{nodelocal,crossnode}-ep.yaml`, and the default target of each one is GPT-OSS 120B. The [presets](#presets) change the target at launch time. If you are working on a different MoE family, change `CONFIG_PATH`.

## Install and authenticate

```bash
pip install "skypilot-nightly[nebius,aws]"   # nightly has best H200 availability
```

If you're on Nebius, install the CLI (`curl -sSL https://storage.ai.nebius.cloud/nebius/install.sh | bash`), run `nebius init`, and then run `nebius-setup.sh` from [nebius-solution-library](https://github.com/nebius/nebius-solution-library)`/skypilot`.

If you're on AWS, run `aws configure`.

In either case, run `sky check` to verify that it worked.

## Launch

Before a task can run, you have to set two things. If you don't, the launch provisions the nodes and only then
fails.

Set `resources.image_id` by uncommenting it in the task or by passing `--image-id` (see
[Docker image](#docker-image)). Also point the S3 mount at your bucket by passing
`--env HALO_BUCKET=<your-bucket>` (see [Storage](#storage)).

Each task is also pinned to its provider's region, `us-east-1` on AWS and `eu-north1` on Nebius. Change this
to match your quota, or delete the key to get failover across regions.

```bash
sky launch -c oss-120b launcher-configs/skypilot/nebius/crossnode-ep.yaml \
  --secret HF_TOKEN --secret WANDB_API_KEY   # --secret masks tokens in logs
```

As shipped, `nodelocal-ep` runs EP=8 at node scope on one B200:8 node (`halo:blackwell`), and `crossnode-ep` runs EP=16 at global scope on two H200:8 nodes (`halo:hopper`).

Each task reads its run settings from `envs`. `CONFIG_PATH` names the training config, and `MODEL`, `EXPERT_PARALLEL_SIZE`, `EXPERT_PARALLEL_SCOPE`, `OUTPUT_DIR` and `WANDB_PROJECT` are forwarded as `--model_name_or_path`, `--expert_parallel_size`, `--ep_scope`, `--output_dir` and `--project_name`. You can set every `envs:` key at launch with `--env KEY=VALUE`, and every `resources` field with its `sky launch` flag (`--gpus`, `--num-nodes`, `--memory`, `--disk-size`, `--network-tier`, `--image-id`). That way you can retarget a task without editing its YAML.

To chain stages, point `MODEL` at a stage-1 `output_dir`. When you change `MODEL`, change `OUTPUT_DIR` and `WANDB_PROJECT` too, or the run writes to the checkpoint directory and project that the task ships with.

The two `crossnode-ep` files are not interchangeable: beyond `cloud` and `region`, they differ in the RDMA fabric setup below (the fabric env, the `/dev/gdrdrv` device and the `setup:` probe), and no launch flag supplies the device or the probe. The two `nodelocal-ep` files differ only in the EFA env the AWS `run:` block exports when there is more than one node.

## Presets

| Model | Task | `--env` | Resources |
|---|---|---|---|
| GPT-OSS 120B | both | none (the default) | as shipped |
| Qwen3.5-122B-A10B | both | `CONFIG_PATH=examples/sft/qwen3_5/qwen3.5-122b-a10b-ep.yaml`, `MODEL=Qwen/Qwen3.5-122B-A10B`, `OUTPUT_DIR=/data/checkpoints/qwen35-122b`, `WANDB_PROJECT=halo-qwen35-122b` | as shipped |
| GPT-OSS 20B | `nodelocal-ep` | `CONFIG_PATH=examples/sft/gptoss/gptoss-20b-multinode-ep.yaml`, `MODEL=openai/gpt-oss-20b`, `OUTPUT_DIR=/data/checkpoints/oss-20b`, `WANDB_PROJECT=halo-20b-nodelocal` | `--num-nodes 2 --network-tier best`, `--gpus H100:8` (AWS) or `H200:8` (Nebius), `--image-id docker:public.ecr.aws/whitecircle/halo:hopper`; `--memory 256+ --disk-size 1500` suffice |

The 120B and 122B models run `nodelocal-ep` only on Blackwell, where a B200's 180 GB per GPU is the minimum and a B300 has headroom. If you get an OOM, lower `max_length`. Both models require the shipped `memory: 512+` and `disk_size: 3000`.

Both gpt-oss presets load the release as OpenAI ships it, `openai/gpt-oss-120b` by default and `openai/gpt-oss-20b` for the 20B row. Their experts are decoded at load time ([GPT-OSS → Configs](../models/gpt-oss.md#configs)).

The 20B preset keeps EP within each node and adds cross-node data parallelism over the fabric, which requires `--network-tier best` ([AWS EFA and Nebius InfiniBand](#aws-efa-and-nebius-infiniband)).

## Cross-node expert parallelism

With cross-node EP, the MoE experts are spread across nodes, so you can train a model that would not fit on a
single node. At EP=16, each rank holds `num_experts / 16` experts. For example, GPT-OSS-120B has 128 experts,
so each rank holds 8 of them. Node 0 holds experts 0–63, and node 1 holds experts 64–127.

The dispatch happens over NVLink inside a node and over InfiniBand or EFA RDMA between nodes.

Set these in the SkyPilot YAML `envs`:

```yaml
envs:
  EXPERT_PARALLEL_SIZE: "16"     # EP group size across both nodes
  EXPERT_PARALLEL_SCOPE: "global"  # cross-node (not node-local)
  MAX_LENGTH: "8192"             # cross-node dispatch ceiling (~8k tokens/rank over Gin); pins any overridden config to it
  DIST_SHARED_FILESYSTEM: "1"    # default; "0" for local-only FS
```

Both `run:` blocks are a plain
`torchrun --nnodes=$SKYPILOT_NUM_NODES ... scripts/training/sft.py $CONFIG_PATH` that passes
`--expert_parallel_size` and `--ep_scope` through from these envs (plus `--max_length` in `crossnode-ep`),
without going through the `halo` CLI.

`MAX_LENGTH` is a knob for `crossnode-ep`, because the training configs are tuned for a single NVLink domain,
but cross-node dispatch is capped at 8192 tokens/rank
([DeepEP → AWS EFA](deepep.md#expert-parallelism-over-aws-efa)), and is rejected above that.

### AWS EFA and Nebius InfiniBand

The Nebius (IB) tasks keep the InfiniBand defaults of the image.

The AWS (EFA) tasks set the EFA launch env for a multi-node run. `crossnode-ep` does this in its `envs`. The
AWS `nodelocal-ep` does it in its `run:` block, but only if `SKYPILOT_NUM_NODES > 1`, so a single node stays
NVLink-only.

`NCCL_PROTO` is left to the plugin's own probe.

```yaml
envs:                       # AWS crossnode-ep; nodelocal-ep exports the first two on >1 node
  NCCL_NET_PLUGIN: ofi
  NCCL_NET: Libfabric
  NCCL_GIN_TYPE: "2"        # cross-node EP only (proxy GIN)
```

All of the tasks set `config.docker.run_options: ["--ipc=host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864", "--shm-size=128g"]`. Only the AWS `crossnode-ep` task adds `"--device", "/dev/gdrdrv"` in front of that list, because node-local EP does not need proxy GIN or GDRCopy.

The `crossnode-ep` task sets `resources.network_tier: best`, and that is what makes SkyPilot provision the EFA or InfiniBand interfaces. The `nodelocal-ep` task does not set this, so if you want to launch a multi-node `nodelocal-ep` run, you must pass `--network-tier best`.

On AWS, SkyPilot only attaches one EFA interface unless you set `aws.use_internal_ips: true` in `~/.sky/config.yaml`. This cannot be set in a task file. The setting requires a private subnet, and also requires `aws.use_ssm` or `aws.ssh_proxy_command`. Without it, all of the ranks share the same NIC.

On Nebius, the only thing that guards the fabric is `--network-tier best`. The Nebius tasks do not set `NCCL_NET`, so if you launch a multi-node `nodelocal-ep` run without this flag, the run does not error out, but it does its cross-node gradient sync over TCP sockets. On AWS, `NCCL_NET=Libfabric` fails the launch instead.

See [DeepEP → Expert parallelism over AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa) for the GIN-plugin prerequisites and the measured B300 EFA numbers, and [Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics) for the per-fabric env and verification (`fi_info -p efa` or `ibstat`).

### NVL72 racks (GB200/GB300)

For NVL72, the NVLink domain is the whole rack, 72 GPUs spread over 18 OS nodes, so node-local grouping should target the rack. Set `NVLINK_DOMAIN_SIZE: "72"` and `EXPERT_PARALLEL_SCOPE: "node"` in `envs`.

On a standard 8-GPU host, no change is needed, because the default is to read `gpus_per_node`. See [Multi-Node → NVL72](../parallelism/multi-node.md#gb200gb300-nvl72-multi-node-nvlink).

The published images are x86_64 only, so you need to build an arm64 image for the Grace (aarch64) hosts in the rack first ([Docker](docker.md)).

### NCCL collective timeout

Model loading rarely holds a collective for very long, because the source agreement and the eager loads join over the c10d store (`DIST_STORE_TIMEOUT_HOURS`), and the default lazy EP load reads on every rank at the same time ([Multi-Node → Model loading](../parallelism/multi-node.md#model-loading)).

A gathered save does hold one for a long time, because the ranks that don't write wait in the per-layer expert gathers inside the save, while the save rank is busy streaming each flush to disk ([Checkpoints → Multi-node](../reference/checkpoints.md#multi-node)).

All of the `crossnode-ep` tasks that ship with Halo set `DIST_NCCL_TIMEOUT_MINUTES: "60"` in `envs`. Increase it there if a save takes even longer.

## Storage

Every shipped task declares two mounts:

```yaml
file_mounts:
  /workspace: {source: ., mode: COPY}                  # the repo
  /data:      {source: "s3://${HALO_BUCKET}/halo", mode: MOUNT}   # bucket from envs; --env HALO_BUCKET=... retargets
```

The placeholder you must set is `HALO_BUCKET` (`--env HALO_BUCKET=<your-bucket>`). The paths in
`HF_HOME`, `HALO_DATA_ROOT` (Halo's scratch root) and `OUTPUT_DIR` all resolve under `/data`.

| Mode | Use case | Write |
|------|----------|-------|
| `COPY` | Small datasets (<100GB), read-only | No |
| `MOUNT` | Checkpoints, write-heavy persistence | Yes |
| `MOUNT_CACHED` | Large models/datasets, read-heavy | Yes (async) |

If you have a large model (>10GB), upload it to S3 once, ahead of time. `/data` is the `halo/` prefix
of the bucket, so sync below it:

```bash
aws s3 sync models/qwen3.5-122b-a10b s3://<your-bucket>/halo/models/qwen3.5-122b-a10b/
```

Then set `--env MODEL=/data/models/qwen3.5-122b-a10b` to point the run at the model, because the
default `MODEL` for the shipped tasks is a Hub id, and they only put their writes under `/data`
(`OUTPUT_DIR: /data/checkpoints/...`).

If you want `MOUNT_CACHED` reads, add a second `file_mounts` entry for the model prefix, and point
`MODEL` at that path. Keep the checkpoints on the `MOUNT`.

You can also let the run download from HF at runtime, and put `HF_HOME` on a `MOUNT_CACHED` bucket,
so that the cache survives restarts.

In multi-node training, all of the nodes have a shared `MOUNT` checkpoint bucket, so any node can
save and reload after a preemption. You can pull the results down with `aws s3 sync`,
`rsync -Pavz oss-120b:/data/checkpoints/ ./`, or SSH. You can manage the buckets with
`sky storage ls` / `delete`.

## Docker image

The shipped YAMLs do not set `resources.image_id`, so uncomment it, or pass `--image-id`. Each YAML has a
commented line under `resources` which names the prebuilt image for the GPUs that the YAML is set up to run
on.

The prebuilt images pull anonymously and do not require an AWS account or a login to the registry.

Each task has a `setup:` block that fails fast if `flash_attn` or `deep_ep` is not importable, so you need to
use the prebuilt image and cannot fall back to building from source on a bare node.

The `hopper` image is for H100/H200, used for `crossnode-ep` and the GPT-OSS 20B preset. The `blackwell` image
is for B200/B300, used for `nodelocal-ep` as shipped.

To use your own image, build one, push it to a registry that the nodes can access, and set `image_id` to it
([Docker](docker.md)).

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

A plain `sky launch` cluster does not recover from spot preemption, so for spot instances with auto-recovery, use a managed job, which you launch with `sky jobs launch` using `use_spot: true` and `job_recovery: failover`.

You can auto-stop an idle cluster with `sky launch --idle-minutes-to-autostop 30`, and check the pricing with `sky show-gpus H200`.

## Troubleshooting

- **Cross-node EP hangs**: check RDMA with `ibstat` (Nebius) or `fi_info -p efa` (AWS). If you're on AWS, also check that `/dev/gdrdrv` made it into the container.
- **NCCL errors**: check the NCCL environment variables in the YAML and in the launch's `--env`. You can also check the setup with `sky logs <cluster> --status`.

[Troubleshooting](../reference/troubleshooting.md) covers OOM, NCCL timeouts and config rejections.

## Resources

- [SkyPilot docs](https://docs.skypilot.co/) · [YAML spec](https://docs.skypilot.co/en/latest/reference/yaml-spec.html) · [Storage](https://docs.skypilot.co/en/latest/reference/storage.html)
- [Nebius SkyPilot integration](https://docs.nebius.com/3p-integrations/skypilot)
- [Multi-Node](../parallelism/multi-node.md) · [Expert Parallelism](../parallelism/expert-parallelism.md)
