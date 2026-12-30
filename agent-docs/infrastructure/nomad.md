# Nomad Deployment

Halo ships three batch job specs for training on an existing HashiCorp Nomad cluster, in `launcher-configs/nomad/*.nomad.hcl` and summarized in the table below. To retarget one, override `config_path` and `model`, and edit the `OUTPUT_DIR` and `WANDB_PROJECT` environment variables in the task, which are hardcoded in each spec rather than exposed as variables.

Unlike [SkyPilot](skypilot.md), Nomad does not provision anything. It places containers on clients you already run, so you need to provide the GPU hosts, their drivers and the scratch disk.

## Prerequisites

- **Nomad 1.4+** for the specs' core (the `device` block needs 0.9+, native service discovery 1.3+, Nomad Variables 1.4+). The two-node spec also sets the group `max_run_duration`, which needs Nomad 2.0.3+; delete that line to run it on an older cluster.
- **The `nomad-device-nvidia` device plugin on every GPU client.** It is not bundled with Nomad; download it from [releases.hashicorp.com/nomad-device-nvidia](https://releases.hashicorp.com/nomad-device-nvidia/), drop the binary in the client's `plugin_dir` (default `<data_dir>/plugins`), and enable it:

    ```hcl
    plugin "nomad-device-nvidia" {
      config {
        enabled = true
      }
    }
    ```

    The block label must match the filename of the plugin binary. Check that the clients fingerprint their GPUs with `nomad node status -verbose <node>`, which lists each GPU as `nvidia/gpu/<model>`.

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

Check your spec before submitting. `nomad fmt -check` and `nomad job validate` both work without a cluster, with validate falling back to in-process validation and saying so. Treat it as a schema check either way, and do not rely on it to verify the driver config, because even against a live server it accepts a nonsense `shm_size`. `nomad job plan` requires a server and tells you whether the placement is actually feasible.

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

The two-node spec has two groups, `rank0` and `rank1`, with a job-level `distinct_hosts` constraint to keep them on different clients. `rank0` reserves a dynamic port, registers it as a Nomad-native service, and uses its own `NOMAD_IP_rendezvous` / `NOMAD_PORT_rendezvous` as the torchrun master address. `rank1` resolves the service via a `template` keyed on the spec's `local.master_service` (`halo-qwen35-122b-master`):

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

Service discovery is native (`provider = "nomad"`), so no Consul is required. `change_mode = "noop"` keeps a mid-run change to the service entry from restarting a training task.

The template picks instance 0 explicitly, because `nomadService` returns a list and a bare `range` would emit one `MASTER_ADDR`/`MASTER_PORT` pair per registered instance. The shell sourcing the file keeps the last pair, so during a redeploy, when both the outgoing and incoming rank 0 hold registrations for the `shutdown_delay` window, a `range` can point rank 1 at the master that is shutting down.

The template does not set `env = true`, because a `nomadService` query against an unregistered service renders an empty file without blocking, and reading that straight into the environment would start rank 1 with `MASTER_ADDR` unset. Nomad re-renders the file as the service appears, and the entrypoint polls it and fails on a bounded timeout (`rendezvous_timeout_s`, default 1800 s) rather than idling on 8 GPUs. It checks `MASTER_PORT` as well as `MASTER_ADDR`, so a half-rendered file gets the same error message instead of an `unbound variable` abort.

Shell variables in that entrypoint are written without braces (`$MASTER_ADDR`, not `${MASTER_ADDR:-}`). Nomad applies its own `${…}` interpolation to task `args` and replaces a name it does not recognize with the empty string, which would make the guard always true and leave rank 1 unable to rendezvous. The script therefore initializes both variables up front, so `set -u` is satisfied without braces.

Both ranks run the same script and branch on `NODE_RANK`. Besides that variable and the rendezvous template, the only difference is that rank 0 has the port reservation, the service registration and a `shutdown_delay`.

### RDMA fabric

The two-node spec does not pass an RDMA device or set a fabric env, so cross-node NCCL falls back to TCP sockets until you add both. In both tasks' `config`, pass the verbs devices with `devices = [{ host_path = "/dev/infiniband", container_path = "/dev/infiniband" }]`, the counterpart of `docker run --device /dev/infiniband`. InfiniBand/RoCE then runs on the image's NCCL defaults. On AWS EFA, also add `NCCL_NET_PLUGIN = "ofi"` and `NCCL_NET = "Libfabric"` to `common_env`, so a missing plugin fails the launch instead of falling back to sockets. Node-local EP needs neither proxy GIN nor `/dev/gdrdrv` ([Multi-Node → RDMA fabrics](../parallelism/multi-node.md#rdma-fabrics)).

### Gang scheduling

Nomad has no gang (all-or-nothing) scheduling in OSS, Enterprise or 2.0 ([hashicorp/nomad#18773](https://github.com/hashicorp/nomad/issues/18773)).

Placement is per-allocation and best-effort, so whichever group fits starts immediately and the other goes to a blocked evaluation. This means a two-node training job can half-place, with rank 0 holding 8 GPUs while rank 1 waits for capacity. The spec can't prevent this, only limit it:

- `max_run_duration` on both groups caps the wall-clock time of a half-placed job (Nomad 2.0.3+).
- `rendezvous_timeout_s` makes rank 1 exit with an error instead of waiting forever.
- `restart { attempts = 0 }` and `reschedule { attempts = 0 }` both keep a failed run dead. A restart would rerun the same command without `resume_from_checkpoint`, so it would either start over from step 0 or stop at the non-empty `output_dir` check once a checkpoint exists.

On a busy cluster run `nomad job plan` first, which reports up front whether both groups can place.

## Scratch volume

`scratch_host_path` (required, no default) is bind-mounted at the same path inside the container and holds the HF caches, `TMPDIR`, Halo's scratch root (`HALO_DATA_ROOT`) and the checkpoints:

```hcl
volumes = ["${var.scratch_host_path}:${var.scratch_host_path}"]
```

On many hosts, `/mnt` is on the same small device as the root filesystem, so the name of a path does not tell you its capacity. Check with `findmnt` or `df -h` on the target clients and use the real large volume when submitting.

The repo ships the source at `/workspace` inside the image, so no code bind-mount is needed; `work_dir = "/workspace"` is enough.

Bind mounts outside the alloc directory need `docker.volumes.enabled = true` on the client. Where that is not allowed, declare a host volume on each client and swap the bind for a volume mount, which needs no client-side docker change:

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

On a cluster without a shared filesystem, the scratch path is per-client local disk, so the two-node spec sets `DIST_SHARED_FILESYSTEM=0`. Each node's local rank 0 fetches the model into its own HF cache and writes its own checkpoint copy, and a resume reads each node's copy. A local `model` path must exist on both clients, because the ranks agree on the source before loading and fail together if one node lacks it. Set `shared_filesystem=1` only when the scratch path is a single NFS/Lustre mount on both clients. A declaration that contradicts the `output_dir` mount or the HF caches fails at startup ([Filesystem handling](../data/filesystem-handling.md)). [Multi-Node → Verified topologies](../parallelism/multi-node.md#verified-topologies) lists the runs that validate per-node save and resume.

## Credentials

`WANDB_API_KEY` and `HF_TOKEN` come from Nomad Variables, read by a `template` into the task environment. Workload identity grants every task read on `nomad/jobs/<job id>` by default, so no ACL policy is needed:

```bash
nomad var put nomad/jobs/halo-qwen35-35b-ep WANDB_API_KEY=... HF_TOKEN=...
```

`nomadVar` blocks forever when the path does not exist, which would leave the alloc pending while holding its GPU reservation. Every spec therefore gates on `nomadVarExists` first and guards each key on its own. With `error_on_missing_key` at its `false` default, an unset key renders the literal string `<no value>`, so an unguarded line would export `HF_TOKEN=<no value>`:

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

If a variable is missing or only holds some of the keys, the rest render as empty and the task still starts. You only need `HF_TOKEN` for gated or private repos. You do need `WANDB_API_KEY` in practice, because all three training configs set `report_to: wandb`, so without a key you need to add `--report_to=none` to the entrypoint.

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

`resources.memory` is the one setting that differs from `docker run`, which by default does not cap anything. It is a hard cgroup limit, and the task's writes to `/dev/shm` count toward it as they happen. `shm_size` only caps that tmpfs and reserves no memory, and the 8-GPU specs set `ipc_mode = "host"`, so the container uses the host's `/dev/shm` and `shm_size` has no effect ([Docker → Standard training launch](docker.md#standard-training-launch)). A task that goes over the limit is OOM-killed rather than swapped, and with `restart { attempts = 0 }` that kill ends the job. The specs default to 512 GiB for the 8-GPU jobs and 128 GiB for the single-GPU one, which you can change with `memory_mb`.

`--cap-add=SYS_PTRACE` (for [py-spy](../reference/debugging.md)) has no counterpart in the shipped specs, because it needs `sys_ptrace` in the client's `allow_caps`, which is not in the default list. Add `cap_add = ["sys_ptrace"]` to the task config once the client permits it.

The single-GPU job drops `ipc_mode`, `network_mode` and the `ulimit` block, which a single process does not need: the loader pins its batches under the default locked-memory limit. It keeps a 16 GiB `shm_size`, because docker's 64 MB default breaks PyTorch dataloader workers.

## Job management

```bash
nomad job status halo-qwen35-35b-ep      # allocations, blocked evaluations
nomad alloc logs -f <alloc-id> sft       # stream training output
nomad alloc exec -task sft <alloc-id> bash
nomad job stop -purge halo-qwen35-35b-ep
```

Training output goes to Nomad's alloc logs, and the save rank also writes its console output to `<output_dir>/log/run.log`; checkpoints go to `output_dir` on the scratch volume.

## Troubleshooting

- **`device "nvidia/gpu"` never places**: the device plugin is missing or disabled on the clients. `nomad node status -verbose <node>` must list `nvidia/gpu/…` devices.
- **Container starts but sees no GPU**: the NVIDIA Container Toolkit is not registered with dockerd, or the client's `allow_runtimes` excludes `nvidia`.
- **Task fails on the bind mount**: `docker.volumes.enabled` is `false` on the client; use the host-volume form above.
- **`ipc_mode = "host"` rejected**: an operator has narrowed the docker plugin's `allowed_modes.ipc` to exclude `host` (its default admits it).
- **Task OOM-killed early, or killed mid-checkpoint**: `resources.memory` is a hard cap, and what the task writes to `/dev/shm` counts against it, so raise `memory_mb`.
- **Rank 1 times out at the rendezvous**: rank 0 was never placed. `nomad job status` shows the blocked evaluation (see [Gang scheduling](#gang-scheduling)).
- **NCCL or DeepEP faults once training starts**: see [Troubleshooting](../reference/troubleshooting.md) and [DeepEP](deepep.md).

## Resources

- [Nomad job specification](https://developer.hashicorp.com/nomad/docs/job-specification) · [`device`](https://developer.hashicorp.com/nomad/docs/job-specification/device) · [`template`](https://developer.hashicorp.com/nomad/docs/job-specification/template) · [docker driver](https://developer.hashicorp.com/nomad/docs/job-declare/task-driver/docker)
- [NVIDIA device plugin](https://developer.hashicorp.com/nomad/plugins/devices/nvidia) · [Nomad Variables in jobs](https://developer.hashicorp.com/nomad/docs/job-declare/nomad-variables)
- [SkyPilot](skypilot.md) · [Multi-Node](../parallelism/multi-node.md) · [Expert Parallelism](../parallelism/expert-parallelism.md)
