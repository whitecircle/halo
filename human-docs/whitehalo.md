# The `whitehalo` launcher and Python SDK

`whitehalo` is the PyPI package that runs Halo's training jobs and tools inside
its prebuilt container images. It needs Python 3.12 or newer and no PyTorch,
Transformers or CUDA build on the host. Its one dependency is `msgspec` with its YAML extra (PyYAML), and it
makes its HTTP calls with the standard library.

On a host, `whitehalo` talks to Docker or Podman, checks that the host is ready
and pulls the image that matches your GPU architecture from Amazon ECR Public.
It writes the container flags for you: `--gpus` (CDI
`--device nvidia.com/gpu` on Podman), `--ipc=host`, `--shm-size=128g`, the
ulimits, the scratch mounts and `.env`. Docker can be the local or rootless
socket, Docker Desktop, the active Docker context or a remote `DOCKER_HOST`.
Podman can be rootless or rootful, through its socket or the daemonless CLI.

On Windows, `whitehalo` can only reach Docker from inside a WSL 2 distro. That could be Docker
Desktop on the WSL 2 engine with WSL integration enabled for that distro, or a Docker daemon running
in the distro. From native Windows Python, every command except `version`, `schema` and
`probe-server` exits with code 2, including dry runs.

Inside a Halo container, `whitehalo` runs `halo launch` or `halo run` directly,
with no nested container.

## Install

```bash
pip install whitehalo
# or run one-off commands with uvx
uvx whitehalo doctor
```

## Check readiness and pull images

```bash
# Check Docker/Podman, x86_64 host arch, NVIDIA driver floor (R580+),
# GPU architecture (Blackwell / Hopper / SM120 warning), toolkit/CDI,
# storage space, scratch disk, .env hygiene, and local images
whitehalo doctor

# Pull and retag the matching prebuilt image from Amazon ECR Public
whitehalo setup

# Include vLLM or SGLang rollout server images for online/environmental GRPO
whitehalo setup --with-vllm
whitehalo setup --with-sglang
# The vLLM image that serves Inkling 2
whitehalo setup --with-vllm-inkling2

# Use Podman, rootless or rootful, instead of Docker
whitehalo setup --engine podman
```

By default, `setup` pulls the tags of the release the package pins, so `whitehalo` 1.3.1 pulls
`public.ecr.aws/whitecircle/halo:blackwell-1.3.1` or `hopper-1.3.1`. It then tags each image locally
twice, as `halo:blackwell-1.3.1` and `halo:blackwell` for example, unless you pass `--no-retag`. Use
`--version` to pull another release and `--moving` for the moving tags. You can see which of these
images you have with `whitehalo images`, and which Halo containers are running with `whitehalo jobs`
(`--all` also shows stopped ones).

## Launch training, tools, and shells

```bash
# Inspect the full container command without executing it
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml --dry-run

# Launch single-GPU or multi-GPU training with YAML field overrides
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml -n 8 -- \
  --learning_rate=1e-5 --report_to=none

# Run a single-process tool against files in your current directory
whitehalo run merge-ep-shards -- --input_dir ./checkpoints/ep --output_dir ./merged

# Probe a vLLM or SGLang rollout server before online/environmental GRPO
whitehalo probe-server http://127.0.0.1:8000

# Open an interactive shell inside the configured Halo container
whitehalo shell
```

`-n`, `-a`, `-p`, `--numa-binding` and `--halo-rollout-backend` work as they do
for [`halo launch`](cli.md#halo-launch). `whitehalo launch` is single-node only and refuses multi-node
`torchrun` flags (`--nnodes`, `--node_rank`, `--master_addr`, `--rdzv_*`) with exit code 2. Your `~/.aws`
is not mounted unless you pass `--aws auto`, or `--aws <dir>` for another directory; it mounts read-only at
`/root/.aws`.

| Flag or option | Behavior and limits |
|---|---|
| `--gpus all \| cpu \| 0,1` | `all` on `launch` and `shell`, `cpu` on `run`. Passing `cpu` (or `none` or `wh.CpuOnly()`) drops `--ipc=host`, `--shm-size` and the ulimits, and sets `NVIDIA_VISIBLE_DEVICES=void` plus `CUDA_VISIBLE_DEVICES=""` so a host whose default Docker runtime is `nvidia` still hides GPUs. |
| `--auto-pull` / `--skip-preflight` | Missing images exit with code `15` without pulling unless you pass `--auto-pull`. Passing `--skip-preflight` skips engine, GPU and local-image inspection, so `--auto-pull` will not pull when `--skip-preflight` is set. |
| `--rdma none \| auto \| infiniband \| efa` | `infiniband` and `auto` pass `--device /dev/infiniband`. `efa` passes each `/dev/infiniband/uverbs*` device individually (falling back to `/dev/infiniband` only when no `uverbs*` node exists) and sets `FI_PROVIDER=efa`. |
| `--docker-runtime` / `DOCKER_RUNTIME` | Docker gets `--runtime nvidia` automatically only when `DefaultRuntime` contains `sysbox` and the `nvidia` runtime is registered. On any other custom default runtime, set `--docker-runtime` or `DOCKER_RUNTIME` yourself. |
| `--scratch auto \| none \| <dir>` | Uses `HALO_SCRATCH` or the largest non-root local mount above 20 GB. `doctor` and the planners warn when `<scratch>/tmp` exceeds 64 characters because Unix domain sockets break past 108 bytes. On a rootless engine without unlimited `RLIMIT_MEMLOCK`, `--ulimit memlock=-1` is omitted with a warning. |
| `--detach` | Replaces `--rm` with `-d` on Docker and Podman so an exited container stays around for `job.status()` and `job.logs()` until you remove it (`whitehalo shell` has no `--detach`). |
| Auto-mounted `output_dir` | Zero-clone launches refuse exact `/`, `/tmp`, `/var`, `/home`, `/root`, `/opt`, `/run` and `/srv` as `output_dir` (a subdirectory such as `/tmp/my-run` is allowed), and refuse any path under `/bin`, `/boot`, `/dev`, `/etc`, `/lib`, `/lib64`, `/proc`, `/sbin`, `/sys` or `/usr` with exit code 2. |

Outside a Halo checkout, `whitehalo launch` runs the recipes in the image's own `/workspace`. It
mounts `./checkpoints` at `/workspace/checkpoints`, or any explicit `--output_dir` path, so your
checkpoints survive `--rm`. If you're in the root of a Halo checkout (a directory containing
`halo/`, `scripts/training/` and `pyproject.toml`), or pass `--repo /path/to/halo`, it mounts that
checkout at `/workspace` instead. The image has the dependencies of the release it was built from,
so for a checkout of `main` between releases you'll need an image built from that checkout
([Installation](installation.md#2-get-the-image)). You can build an image in the checkout with
`make build-blackwell` or `make build-hopper` and then pass it to `whitehalo launch` as
`--image halo:blackwell` or `--image halo:hopper`.

A config file outside a Halo checkout is mounted alone and read-only at its own path. For a local
launch without a checkout, if an absolute `output_dir` in that file goes through a host symlink,
`whitehalo` passes the resolved path to the trainer. An explicit `--output_dir` still wins. If the config
names a dataset or template that lives next to it, that file won't exist in the container, and the
plan warns you with its name. Mount it with `--mount HOST:HOST:ro` and use its absolute path in the
config, since a relative path resolves against `/workspace` in the container.

## Environment values and the container host

A value you pass with `--env NAME=VALUE` stays out of the plan, the printed command and the process
list. If it is a single line, whitehalo passes it to the CLI in a file that has no name on disk, as
`--env-file /dev/fd/N`. Even if the run is killed by a signal, nothing is left in `TMPDIR`.

An env file ends a value at a newline, so whitehalo passes a multi-line value to the container as
`-e NAME`, which reads the value from the docker or podman process's own environment. While that
process is running, your user and root can read the value in `/proc/<pid>/environ`. whitehalo
refuses a multi-line value if its name is one the CLI reads itself. Such a name either starts with
`DOCKER_`, `CONTAINER_`, `CONTAINERS_`, `XDG_`, `LD_` or `DYLD_`, or is already in the CLI's
environment with a different value.

Every value is stored in the container's configuration, where `docker inspect` shows it to anyone
who can reach the daemon.

`DOCKER_HOST` accepts `unix://`, `tcp://`, `http://` and `https://`. Podman's `CONTAINER_HOST`
accepts the same schemes except `https://`. An `ssh://` or `npipe://` host, an `https://` host under
Podman, or a `DOCKER_CERT_PATH` that is not a directory makes the first command that needs the
engine exit with code 2. `probe-server`, `version`, `schema` and all commands inside a Halo
container never read these variables.

With `--engine auto` (the default), whitehalo looks for Docker first: `DOCKER_HOST` or the active
Docker context, then a Docker socket that accepts a connection. Podman comes next, through
`CONTAINER_HOST`, a Podman socket that accepts a connection or refuses your user, or the daemonless
`podman` CLI on a host with no `docker` CLI. Only if it finds none of these does whitehalo fall back
to a Docker socket file that nothing listens on, such as one a stopped daemon left behind, or that
your user may not open. The error then names that daemon or the missing permission.
`--engine docker` follows the same order without the Podman step, and `WHITEHALO_ENGINE=docker` or
`podman` turns `auto` into that engine.

A dry run that cannot reach the engine still prints a plan, with a warning. A
real run asks the engine whether it needs `--runtime nvidia`, whether it is
rootless and which image tag it holds, so its command may differ.

whitehalo counts a process as inside a Halo container when it finds
`/.dockerenv` or `/run/.containerenv` and two of `/etc/cuda_arch`,
`/workspace/scripts/training` and `halo` on `PATH`. `HALO_IN_CONTAINER=1` or `0`
overrides the check. In any other container it runs in Docker mode and needs a
Docker or Podman daemon it can reach.

## Python SDK

Every request, option and report is a strictly typed frozen `msgspec.Struct`
or `StrEnum`.

A relative host path in a request is resolved against the client's directory, `HaloClient(cwd=...)`,
which is the process's working directory unless you pass one. The CLI always uses the current
directory. This applies to the config file, `ExplicitEnvFile` (`--env-file`), `LocalRepo`
(`--repo`), `ExplicitAwsMount` (`--aws`), `ExplicitScratch` (`--scratch`) and the host side of a
`BindMount` (`--mount`). A relative `--mount` host path is a directory there, never a Docker named
volume.

```python
from pathlib import Path
import whitehalo as wh

with wh.HaloClient() as client:
    client.setup()
    client.doctor().raise_for_errors()

    # Built-in example with typed overrides (zero repo clone)
    client.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        nproc=1,
        overrides=(wh.override("report_to", "none"),),
    )

    # Programmatic YAML config + detached job handle
    job = client.sft(
        wh.InlineConfig(
            model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
            output_dir=Path("./checkpoints/qwen3-lora"),
            dataset=("HuggingFaceH4/ultrachat_200k@train_sft",),
            extra=(
                wh.ConfigEntry(key="use_peft", value=True),
                wh.ConfigEntry(key="report_to", value="none"),
            ),
        ),
        nproc=2,
        container=wh.ContainerOptions(
            gpus=wh.DeviceIndices(indices=(0, 1)),
            name="qwen3-lora",
        ),
        detach=True,
    )
    assert isinstance(job, wh.JobHandle)
    print(job.status())
    job.wait()
```

To run a custom training script from a fork, use `wh.custom_method(...)` and
`wh.LocalRepo(path=...)`:

```python
from pathlib import Path
import whitehalo as wh

with wh.HaloClient() as client:
    client.launch(
        wh.LaunchRequest(
            method=wh.custom_method("grpo/my-custom-online"),
            config=wh.config_file(Path("configs/my_run.yaml")),
            nproc=4,
            container=wh.ContainerOptions(repo=wh.LocalRepo(path=Path("/path/to/halo"))),
        )
    )
```

`InlineConfig` writes `run-<sha256[:12]>.yaml` into `<scratch>/tmp/whitehalo-configs` (or
`<cwd>/.whitehalo/configs` when scratch is `none`) for local bind-mounting, so targeting a remote
`tcp://`, `http://` or `https://` `DOCKER_HOST` or `CONTAINER_HOST` outside a Halo container raises
`InvalidRequestError` (exit code 2) before launch. `InlineConfig.extra` raises `ValueError` if it repeats
`model_name_or_path`, `output_dir` or `dataset`, and nested lists or mappings inside `ConfigEntry` take
`wh.ConfigList(items=(...))` and `wh.ConfigTable(entries=(...))` wrappers rather than raw Python `list` or
`dict` objects.

`JobHandle` exposes `status()`, `is_running()`, `snapshot()`, `logs(tail=None)`, `wait(timeout_seconds=None)`
and `stop(timeout_seconds=10)`. `logs()` reads from the container engine API, so for a detached job started
inside a Halo container (`HALO_IN_CONTAINER=1`), `job.logs()` always returns `""` because no container engine
is used, while `job.stop()` signals the local POSIX process group (`SIGTERM`, then `SIGKILL`).

`client.plan_launch(request, write_staged_file=False)`, `client.plan_run(request)` and
`client.plan_shell(request)` return an `ExecutionPlan` without creating host directories or writing staged
YAML files. `HaloClient` provides direct shortcut methods for `sft`, `dpo`, `smpo`, `kto` and `grpo` only;
`classification`, `embedding`, `reward-model`, `self-distill` and `teacher-distill` run through
`client.launch(wh.LaunchRequest(method=wh.TrainingMethod.TEACHER_DISTILL, ...))` (or `client.plan_launch(...)`
to dry-run).

## CLI for agents and scripts

- `--format json`, or a stdout that is not a terminal, prints JSON on stdout
  and sends progress and diagnostics to stderr. `WHITEHALO_FORMAT=json` or
  `text` sets the default.
- `whitehalo schema all` (or `whitehalo schema launch`, one per command) prints
  the draft 2020-12 JSON Schema of the request, response and error structs.
- Every command but `schema` and `version` accepts `--request-json <json-or-@file>`, validated
  strictly by `msgspec`. Only `--format` may be passed alongside it.
- Exit codes: `0` OK, `1` runtime failure, `2` usage/config
  error, `10` CLI missing, `11` engine not running, `12` socket permission
  denied, `13` GPU unavailable, `14` ambiguous GPU architecture, `15` image
  missing, `16` scratch unavailable, `17` rollout server unreachable, `18`
  unsupported host CPU architecture, `19` NVIDIA driver below R580, `20`
  NVIDIA toolkit / Podman CDI missing, `21` low container storage, `130`
  interrupted.

## See also

- [Installation](installation.md) covers the manual Docker pull, `.env` and
  scratch setup.
- [The `halo` CLI](cli.md) lists the `halo launch` and `halo run` flags.
- [Rollout servers](rollout-servers.md) covers serving vLLM or SGLang for
  online RL.
