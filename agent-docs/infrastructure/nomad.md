# Nomad Deployment

Halo ships three batch job specs for training on an existing HashiCorp Nomad cluster. They are in `launcher-configs/nomad/*.nomad.hcl` and summarized in the table below.

To retarget one, override `config_path` and `model`. You also need to edit the `OUTPUT_DIR` and `WANDB_PROJECT` environment variables in the task, which are hardcoded in each spec and not exposed as variables.

Unlike [SkyPilot](skypilot.md), Nomad does not provision anything. It places containers on clients you already run, so you need to provide the GPU hosts, their drivers and the scratch disk yourself.

## Prerequisites

- **Nomad 1.4+** for the specs' core. The `device` block requires Nomad 0.9+, native service discovery requires 1.3+ and Nomad Variables require 1.4+. The two-node spec also sets the group `max_run_duration`, which requires Nomad 2.0.3+. You can remove that line to run the spec on an older cluster.
- **The `nomad-device-nvidia` device plugin on every GPU client.** It is not included with Nomad, so you have to download it from [releases.hashicorp.com/nomad-device-nvidia](https://releases.hashicorp.com/nomad-device-nvidia/). Put the binary in the `plugin_dir` of the client (default `<data_dir>/plugins`) and enable it:

    ```hcl
    plugin "nomad-device-nvidia" {
      config {
        enabled = true
      }
    }
    ```

    The block label must match the filename of the plugin binary. Check that the clients fingerprint their GPUs by running `nomad node status -verbose <node>` for each client. It lists each GPU as `nvidia/gpu/<model>`.

- **The docker task driver**, plus the NVIDIA Container Toolkit registered with dockerd. The driver applies its `docker.nvidia_runtime` client option (default `nvidia`) when a task requests a GPU device, so the job specs need no `runtime` of their own.
- **`docker.volumes.enabled = true`** on the clients, for the scratch bind mount. This defaults to `false` and is the one client option the specs need that is restrictive out of the box. [Scratch volume](#scratch-volume) has the host-volume alternative for clusters that keep it off.

Two other docker plugin options, `allow_privileged` and `allowed_modes`, do not block these specs. `allow_privileged` (default `false`) only gates `privileged = true`, which none of these specs set. `allowed_modes` gates the `pid_mode`, `ipc_mode`, `userns_mode` and `uts_mode` task fields, and its `ipc` default, `["", "none", "host", "container", "private", "sharable"]`, already admits the `ipc_mode = "host"` used by the EP specs. An operator needs to widen `allowed_modes` again only if they have narrowed it.

The docker driver has no `gpus` field; `resources { device "nvidia/gpu" { count = N } }` is the only way to request GPUs.

## Submit

```bash
# scratch_host_path has no default: a verified large volume on the clients (see Scratch volume below)
nomad job run -var 'scratch_host_path=/path/to/large/volume' \
  launcher-configs/nomad/qwen3.5-35b-a3b-8gpu-ep.nomad.hcl

# retarget without editing — every variable takes -var (or NOMAD_VAR_<name>)
nomad job run \
  -var 'scratch_host_path=/path/to/large/volume' \
  -var 'model=/path/to/large/volume/checkpoints/<your-stage-1-run>' \
  -var 'image=public.ecr.aws/whitecircle/halo:hopper' \
  launcher-configs/nomad/qwen3.5-35b-a3b-8gpu-ep.nomad.hcl
```

You should check your spec before submitting it. `nomad fmt -check` and `nomad job validate` both work without a cluster. The latter then tells you that it is falling back to in-process validation, but in either case, treat it as a schema check. Do not rely on it to validate the driver config, because even against a live server it accepts a nonsense `shm_size`.

To find out if the placement is actually feasible, run `nomad job plan`, which requires a server.

```bash
nomad fmt -check launcher-configs/nomad/                                  # HCL syntax
nomad job validate -var 'scratch_host_path=/path/to/large/volume' <spec>  # jobspec schema
nomad job plan -var 'scratch_host_path=/path/to/large/volume' <spec>      # scheduler dry-run, no allocation
```

## Available jobs

| Spec | Layout | GPUs | Training config |
|---|---|---|---|
| `qwen3-4b-1gpu-lora.nomad.hcl` | single process, `python` | 1 | `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` |
| `qwen3.5-35b-a3b-8gpu-ep.nomad.hcl` | 1 node, `ep8` node-local | 8 | `examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml` |
| `qwen3.5-122b-a10b-2node-ep.nomad.hcl` | 2 Blackwell nodes, `ep8` node-local + cross-node DP | 2 × 8 | `examples/sft/qwen3_5/qwen3.5-122b-a10b-ep.yaml` |

The LoRA job is the entry point. It is a single process on a single GPU, launched with `python` as the header of its
config specifies.

All three specs take the variables `image`, `scratch_host_path`, `config_path`, `model` and `memory_mb`. The 8-GPU job adds `gpus`, and the two-node job adds `gpus_per_node`, `shared_filesystem`, `max_run_duration` and `rendezvous_timeout_s`.

None of the three specs passes `--expert_parallel_size` or `--ep_scope`, so both EP specs take EP size and scope from the training config. The 122B YAML sets `expert_parallel_size: 8`, and `ep_scope` resolves node-local on its own, since the 8-rank EP group fits in one NVLink domain. Passing either on the command line would silently override a retargeted `config_path`.

## Multi-node rendezvous

The two-node spec has two groups: `rank0` and `rank1`. A `distinct_hosts` constraint at the job level keeps the two groups on different clients.

The master address used for torchrun is taken from `rank0`. `rank0` reserves a dynamic port, registers it as a Nomad-native service and uses its own `NOMAD_IP_rendezvous` and `NOMAD_PORT_rendezvous`. `rank1` resolves the service through a `template`, using the spec's `local.master_service` as the key (`halo-qwen35-122b-master`):

```hcl
template {
  data        = <<-EOT
    {{- with nomadService "${local.master_service}" }}
    {{- with index . 0 }}
    MASTER_ADDR={{ .Address }}
    MASTER_PORT={{ .Port }}
    {{- end }}
    {{- end }}
  EOT
  destination = "local/rendezvous.env"
  change_mode = "noop"
}
```

Service discovery is native (`provider = "nomad"`), so you don't need to run Consul. The template sets `change_mode = "noop"` so that a change to the service entry in the middle of a run does not restart a training task.

The template explicitly picks instance 0, because `nomadService` returns a list and a bare `range` would result in one `MASTER_ADDR`/`MASTER_PORT` pair for each registered instance. The shell that sources the file keeps the last pair. So during a redeploy, when both the outgoing and incoming rank 0 hold registrations for the `shutdown_delay` window, a `range` can point rank 1 at the master that is shutting down.

The template deliberately does not set `env = true`. If the service is not registered yet, the `nomadService` query renders an empty file without blocking, and if that file were read straight into the environment, rank 1 would start without `MASTER_ADDR`. Nomad re-renders the file as the service comes up.

Instead, the entrypoint polls the file and fails after a bounded timeout, rather than idling on 8 GPUs. The timeout is `rendezvous_timeout_s` (default: 1800 s).

The entrypoint checks that both `MASTER_ADDR` and `MASTER_PORT` are set. This way, you get the same error message for a half-rendered file, and not an `unbound variable` abort.

The shell variables in the entrypoint are not braced (`$MASTER_ADDR`, not `${MASTER_ADDR:-}`). Nomad does its own `${…}` interpolation on task `args`, and it replaces any name that it does not know with an empty string. With braces, the guard would always evaluate to true, and rank 1 would not be able to rendezvous. For that reason, the script initializes both variables up front, and `set -u` is satisfied without braces.

Both ranks run the same script and branch on `NODE_RANK`. Besides that variable and the rendezvous template, the only difference is that rank 0 has the port reservation, the service registration and a `shutdown_delay`.

### RDMA fabric

The two-node spec does not pass an RDMA device and does not set a fabric env, so cross-node NCCL falls back to TCP sockets until you add both.

In the `config` of both tasks, pass the verbs devices with `devices = [{ host_path = "/dev/infiniband", container_path = "/dev/infiniband" }]`. This is the counterpart of `docker run --device /dev/infiniband`. With that in place, InfiniBand/RoCE runs on the NCCL defaults of the image.

On AWS EFA, you also need to add `NCCL_NET_PLUGIN = "ofi"` and `NCCL_NET = "Libfabric"` to `common_env`. This way, if the plugin is missing, the launch fails instead of falling back to sockets. Node-local EP does not need proxy GIN or `/dev/gdrdrv` ([Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics)).

### Gang scheduling

Nomad has no gang (all-or-nothing) scheduling in OSS, Enterprise or 2.0 ([hashicorp/nomad#18773](https://github.com/hashicorp/nomad/issues/18773)).

Placement is per-allocation and best-effort, so if the two groups don't fit at the same time, the one that fits starts immediately and the other goes to a blocked evaluation. This means that a two-node training job can be half-placed, with rank 0 holding 8 GPUs while rank 1 waits for capacity.

There's nothing the spec can do to prevent this, but it can limit it:

- `max_run_duration` on both groups limits the amount of wall-clock time a half-placed job runs for (Nomad 2.0.3+).
- `rendezvous_timeout_s` makes rank 1 exit with an error rather than waiting forever.
- `restart { attempts = 0 }` and `reschedule { attempts = 0 }` both keep a failed run from starting again. A restart would rerun the same command without `resume_from_checkpoint`, so it would either start over from step 0 or stop at the non-empty `output_dir` check once a checkpoint exists.

If the cluster is busy, run `nomad job plan` first. It tells you up front whether both groups can be
placed.

## Scratch volume

`scratch_host_path` (required, no default) is bind-mounted at the same path inside the container and holds the HF caches, `TMPDIR`, Halo's scratch root (`HALO_DATA_ROOT`) and the checkpoints:

```hcl
volumes = ["${var.scratch_host_path}:${var.scratch_host_path}"]
```

On many hosts, `/mnt` is on the same small device as the root filesystem, so the name of a path does not tell you how much space it has. Check with `findmnt` or `df -h` on the target clients, and use the real large volume when you submit.

The repo source code is already at `/workspace` inside the image, so you don't need to bind-mount any code. It is enough to set `work_dir = "/workspace"`.

To bind-mount something that is not in the alloc directory, you need to set `docker.volumes.enabled = true` on the client. If that is not allowed, declare a host volume on each client and use a volume mount instead of a bind mount. This does not require any change to the client's docker config:

```hcl
# client agent
client {
  host_volume "halo-scratch" {
    path = "/mnt/scratch"
  }
}

# group
volume "scratch" {
  type   = "host"
  source = "halo-scratch"
}

# task
volume_mount {
  volume      = "scratch"
  destination = "/mnt/scratch"
}
```

On a cluster without a shared filesystem, the scratch path is local disk on each client, so the two-node spec sets `DIST_SHARED_FILESYSTEM=0`. Each node's local rank 0 downloads the model to its own HF cache, and saves its own copy of the checkpoint. On resume, each node reads its own copy.

If you use a local `model` path, it must exist on both clients, because the ranks agree on the source before they start loading, and if one node does not have it, they fail together.

Only set `shared_filesystem=1` if the scratch path is a single NFS or Lustre mount on both clients. If the value that you declare is contradicted by the `output_dir` mount, or by the HF caches, the run fails at startup (see [Filesystem handling](../data/filesystem-handling.md)).

See [Multi-Node → Verified topologies](../parallelism/multi-node.md#verified-topologies) for the runs that validate that per-node save and resume works.

## Credentials

`WANDB_API_KEY` and `HF_TOKEN` are read from Nomad Variables by a `template`, which puts them in the task environment. By default, every task has read access to `nomad/jobs/<job id>` through its workload identity, so you don't need an ACL policy:

```bash
nomad var put nomad/jobs/halo-qwen35-35b-ep WANDB_API_KEY=... HF_TOKEN=...
```

A `nomadVar` query blocks forever if the path it names does not exist, and in that case the alloc would be stuck in a pending state while holding its GPU reservation. To avoid that, every spec starts by checking that the path exists, using `nomadVarExists`, and then does a separate check for each key.

If a key is not set and `error_on_missing_key` is left at its default of `false`, the template renders the literal string `<no value>`, so an unguarded line would export `HF_TOKEN=<no value>`:

```hcl
{{- if nomadVarExists "nomad/jobs/halo-qwen35-35b-ep" }}
{{- with nomadVar "nomad/jobs/halo-qwen35-35b-ep" }}
{{- if .WANDB_API_KEY }}
WANDB_API_KEY={{ .WANDB_API_KEY }}
{{- end }}
{{- if .HF_TOKEN }}
HF_TOKEN={{ .HF_TOKEN }}
{{- end }}
{{- end }}
{{- end }}
```

If a variable is missing or only contains some of the keys, the rest are rendered as empty and the task still starts. You only need `HF_TOKEN` if you have gated or private repositories. You do need `WANDB_API_KEY` in practice, because all three of the training configs have `report_to: wandb`, so without a key you need to add `--report_to=none` to the entrypoint.

## Mapping onto `docker run`

The specs use the [standard container flags](docker.md#standard-training-launch), mapped to the docker driver:

| `docker run` | Nomad docker driver |
|---|---|
| `--gpus all` | `resources { device "nvidia/gpu" { count = N } }` |
| `--ipc=host` | `ipc_mode = "host"` |
| `--device /dev/infiniband` | `devices = [{ host_path = "/dev/infiniband", container_path = "/dev/infiniband" }]` (not in the shipped specs — [RDMA fabric](#rdma-fabric)) |
| `--shm-size=128g` | `shm_size = 137438953472` (**bytes**) |
| `--ulimit memlock=-1 --ulimit stack=67108864` | `ulimit { memlock = "-1" stack = "67108864" }` (values are **strings**) |
| `--network host` | `network_mode = "host"` + group `network { mode = "host" }` |
| `-v "$D:$D"` | `volumes = ["$D:$D"]` |
| `-w /workspace` | `work_dir = "/workspace"` |
| `--env-file .env` | `template { … env = true }` over Nomad Variables |
| `-e HF_HOME=…` | `env { HF_HOME = … }` |
| no equivalent | `resources { cpu = … }`: reserved MHz, 40000 in the 8-GPU specs and 8000 in the 1-GPU spec. Lower it on a smaller client or the group will not place |
| no equivalent | `resources { memory = … }`: required, and a hard cap |

There is one setting that is different from `docker run`. `resources.memory` is a hard limit on the cgroup, and the task's writes to `/dev/shm` count toward it as they happen. `docker run`, by contrast, does not cap anything by default.

The `shm_size` setting only limits the size of the tmpfs at `/dev/shm` and does not reserve any memory. Also, the 8-GPU specs set `ipc_mode = "host"`, so the container uses the host's `/dev/shm`, and `shm_size` has no effect ([Docker → Standard training launch](docker.md#standard-training-launch)).

If a task goes over its memory limit, it is OOM-killed, not swapped, and with `restart { attempts = 0 }` that kill ends the job.

By default, the specs set the memory limit to 512 GiB for the 8-GPU jobs and 128 GiB for the single-GPU one. You can change this with `memory_mb`.

The shipped specs have no equivalent for `--cap-add=SYS_PTRACE`, which you need for [py-spy](../reference/debugging.md), because it requires `sys_ptrace` in the client's `allow_caps`, which is not in the default list. You can add `cap_add = ["sys_ptrace"]` to the task config once the client allows you to do that.

The single-GPU job does not set `ipc_mode`, `network_mode` or the `ulimit` block, as a single process does not need these. The loader pins its batches under the default locked-memory limit. The job does set `shm_size` to 16 GiB, because PyTorch dataloader workers break with the 64 MB default in docker.

## Job management

```bash
nomad job status halo-qwen35-35b-ep      # allocations, blocked evaluations
nomad alloc logs -f <alloc-id> sft       # stream training output
nomad alloc exec -task sft <alloc-id> bash
nomad job stop -purge halo-qwen35-35b-ep
```

The training output goes to the Nomad alloc logs. The save rank also writes its console output to `<output_dir>/log/run.log`, and the checkpoints are in `output_dir` on the scratch volume.

## Troubleshooting

- **`device "nvidia/gpu"` never places**: the device plugin is missing or disabled on the clients. Check that `nomad node status -verbose <node>` lists `nvidia/gpu/…` devices.
- **Container starts but sees no GPU**: the NVIDIA Container Toolkit is not registered with dockerd, or the client's `allow_runtimes` does not include `nvidia`.
- **Task fails on the bind mount**: `docker.volumes.enabled` is `false` on the client. Use the host-volume form from above.
- **`ipc_mode = "host"` rejected**: an operator has restricted the docker plugin's `allowed_modes.ipc` to exclude `host`, which it admits by default.
- **Task OOM-killed early, or killed mid-checkpoint**: `resources.memory` is a hard limit, and what the task writes to `/dev/shm` counts against it, so you should increase `memory_mb`.
- **Rank 1 times out at the rendezvous**: rank 0 was never placed. Check `nomad job status` to see the blocked evaluation (see [Gang scheduling](#gang-scheduling)).
- **NCCL or DeepEP faults once training starts**: see [Troubleshooting](../reference/troubleshooting.md) and [DeepEP](deepep.md).

## Resources

- [Nomad job specification](https://developer.hashicorp.com/nomad/docs/job-specification), with its [`device`](https://developer.hashicorp.com/nomad/docs/job-specification/device) and [`template`](https://developer.hashicorp.com/nomad/docs/job-specification/template) blocks, and the [docker driver](https://developer.hashicorp.com/nomad/docs/job-declare/task-driver/docker).
- [NVIDIA device plugin](https://developer.hashicorp.com/nomad/plugins/devices/nvidia) and [Nomad Variables in jobs](https://developer.hashicorp.com/nomad/docs/job-declare/nomad-variables).
- [SkyPilot](skypilot.md), [Multi-Node](../parallelism/multi-node.md) and [Expert Parallelism](../parallelism/expert-parallelism.md).
