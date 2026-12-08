# Running Halo on Daytona

You can train with Halo in a Daytona GPU sandbox: one machine with up to 8
GPUs (`B300`, `B200`, `H200`, `H100` and others), started from Halo's prebuilt
image, with no local GPU and no image build. Environmental GRPO can also send
its code execution to Daytona: `--halo-rollout-backend daytona` runs
code-contests grading and the `swe` tools in Daytona sandboxes while the
trainer runs on your own GPUs
([Daytona Sandboxes](../agent-docs/training-methods/async-grpo/environments/sandbox.md#daytona-sandboxes) ↗).

A GPU sandbox is ephemeral: stopping it deletes it with its disk. Keep
checkpoints on a Daytona volume or push them to the Hub.

## Prerequisites

1. A Daytona API key allowed to create snapshots, volumes and sandboxes, and
   GPU credits on the account (Wallet page of the dashboard). On-demand GPU
   sandboxes need credits.
2. The Daytona SDK on your machine, not in the Halo image:

   ```bash
   pip install "daytona[v0-sdk]>=2,<3"
   export DAYTONA_API_KEY=...
   export HF_TOKEN=hf_...
   ```

## GPUs and Halo images

Daytona needs an image tag other than `latest`, and Halo publishes release
tags such as `1.3.0` ([Installation](installation.md#2-get-the-image)).

| Daytona `gpu_type` | Architecture | Halo image |
| --- | --- | --- |
| `B300`, `B200` | Datacenter Blackwell SM100/SM103 | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` |
| `H200`, `H100` | Hopper SM90 | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |

## Build a snapshot once

A snapshot holds the 45 GB image and the sandbox's resources, so later
sandboxes start without pulling it again. A sandbox started from it gets the
snapshot's GPUs, vCPUs, memory and disk. Each GPU allows up to 16 vCPUs,
192 GiB of memory and 512 GiB of disk.

```python
from daytona import Daytona
from daytona.v0 import CreateSnapshotParams, GpuType, Resources

daytona = Daytona()
daytona.v0.snapshot.create(
    CreateSnapshotParams(
        name="halo-blackwell-1.3.0-8gpu",
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        resources=Resources(cpu=64, memory=1024, disk=1024, gpu=8, gpu_type=GpuType.B300),
    ),
    on_logs=print,
)
```

For one GPU, build a second snapshot with `gpu=1, cpu=16, memory=192, disk=512`.

## SFT on eight GPUs

Save `train_halo_daytona.py`:

```python
import os
import time
import uuid

from daytona import Daytona
from daytona.v0 import CreateSandboxFromSnapshotParams, SessionExecuteRequest, VolumeMount

daytona = Daytona()

volume = daytona.v0.volume.get("halo-runs", create=True)
while volume.state != "ready":
    time.sleep(1)
    volume = daytona.v0.volume.get("halo-runs")

name = f"halo-sft-{uuid.uuid4().hex[:8]}"
try:
    sandbox = daytona.v0.create(
        CreateSandboxFromSnapshotParams(
            name=name,
            snapshot="halo-blackwell-1.3.0-8gpu",
            # A training job makes no toolbox calls, and auto-stop would stop it after
            # the default 15 idle minutes; on a GPU sandbox, stop deletes it.
            auto_stop_interval=0,
            # Daytona refuses a GPU sandbox that is not deleted when it stops.
            auto_delete_interval=0,
            # The TTL bounds what a forgotten sandbox costs.
            ttl_minutes=12 * 60,
            env_vars={
                "HF_TOKEN": os.environ["HF_TOKEN"],
                "PYTHONPATH": "/workspace",
                "HF_HOME": "/root/halo/hf",
                "HF_DATASETS_CACHE": "/root/halo/hf/datasets",
                "TMPDIR": "/root/halo/tmp",
                "HALO_DATA_ROOT": "/root/halo",
            },
            volumes=[VolumeMount(volume_id=volume.id, mount_path="/mnt/halo")],
        ),
        timeout=0,  # an on-demand GPU sandbox waits for free capacity
    )
except Exception:
    # The sandbox can exist although create raised, as when its wait gets a 502.
    daytona.v0.get(name).delete()
    raise
print("sandbox", sandbox.id)
try:
    print(sandbox.process.exec("nvidia-smi -L && df -h /dev/shm").result)

    sandbox.process.create_session("train")
    command = sandbox.process.execute_session_command(
        "train",
        SessionExecuteRequest(
            command=(
                "mkdir -p /root/halo/hf/datasets /root/halo/tmp /mnt/halo/logs && cd /workspace && "
                "halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml -n 8 "
                "--output_dir=/mnt/halo/checkpoints/qwen3-4b-8gpu --report_to=none "
                "> /mnt/halo/logs/qwen3-4b-8gpu.log 2>&1"
            ),
            run_async=True,
        ),
    )

    while (exit_code := sandbox.process.get_session_command("train", command.cmd_id).exit_code) is None:
        time.sleep(60)
        print(sandbox.process.exec("tail -n 3 /mnt/halo/logs/qwen3-4b-8gpu.log").result)
finally:
    # An error or Ctrl-C here would otherwise leave the GPUs billing until the TTL.
    sandbox.delete()
raise SystemExit(exit_code)
```

Run it from your machine with `python train_halo_daytona.py`. The job runs the
Halo 1.3.0 that the image holds at `/workspace`, not your checkout. For one GPU,
use the one-GPU snapshot and `-n 1`.

What goes where:

- `HF_HOME` and `TMPDIR` sit on the sandbox's own disk, which is deleted with
  the sandbox. A volume is a FUSE mount over object storage, too slow for the
  Hub cache and for temporary files.
- `output_dir` and the log sit on the volume, which keeps them after the
  sandbox is deleted.
- `dataset` cannot be set on the command line
  ([Overriding on the command line](configuration.md#overriding-on-the-command-line)):
  upload your own YAML with `sandbox.fs.upload_file(...)` and launch it by path.
- Daytona sets the container's limits, and `/dev/shm` is not yours to size as
  with `docker run --shm-size`. The first `exec` prints it with the GPU list:
  NCCL's shared-memory transport between 8 GPUs fails on Docker's 64 MB
  default.

If your script stops before the job ends, the sandbox keeps training until the
job ends or the TTL deletes it. Find it in the dashboard by the printed ID, and
delete it with `daytona.v0.get("<id>").delete()`.

## Multi-node training

The training recipe on this page covers one sandbox, at most 8 GPUs. Daytona's
guides describe nothing larger. Its SDK reference also describes multi-node GPU
sandboxes, whole 8-GPU nodes with a fabric address per rank, but no guide shows
how to start a process on each rank, and this page has no recipe for them. For
more than one node, see [Clusters and multi-node](clusters.md) or
[Running Halo on Modal](modal.md#multi-node-training).

## Online and environmental GRPO

These methods need a rollout server beside the trainer, in its own container
from the vLLM or SGLang image, and this page has no Daytona recipe for one. Run
the trainer on your own machine. Its code execution can still run on Daytona:

```bash
DAYTONA_API_KEY=... halo launch grpo/environmental <config>.yaml -n 4 --halo-rollout-backend daytona
```

Each episode's code runs in its own Daytona sandbox, created from a CPU
snapshot (`daytona-medium` by default) with its network blocked. The snapshot,
the quota sizing and the failure modes are on the
[Daytona Sandboxes](../agent-docs/training-methods/async-grpo/environments/sandbox.md#daytona-sandboxes) ↗
page.

## Checkpoints on the volume

A sandbox reads the volume at the mount path. To copy a checkpoint to your
machine, start a small CPU sandbox with the same `VolumeMount`, then use
`sandbox.fs.download_file(...)`, or push to the Hub from the training job with
`--push_to_hub=true --hub_model_id=<user>/<name>`.

See also [Installation](installation.md), [Clusters and multi-node](clusters.md)
and [Checkpoints](checkpoints.md).
