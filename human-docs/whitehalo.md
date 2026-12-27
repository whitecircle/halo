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

By default, `setup` pulls the tags of the release the package pins, so `whitehalo` 1.3.2 pulls
`public.ecr.aws/whitecircle/halo:blackwell-1.3.2` or `hopper-1.3.2`. It then tags each image locally
twice, as `halo:blackwell-1.3.2` and `halo:blackwell` for example, unless you pass `--no-retag`. Use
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
for [`halo launch`](cli.md#halo-launch). `launch` and `shell` give the
container every GPU, while `run` gives it none. Pass `--gpus all` or
`--gpus 0,1` to a tool that needs a GPU. Your `~/.aws` is not mounted unless
you pass `--aws auto`, or `--aws <dir>` for another directory; it mounts
read-only at `/root/.aws`.

Outside a Halo checkout, `whitehalo launch` runs the recipes in the image's own `/workspace`. It
mounts `./checkpoints` at `/workspace/checkpoints`, or any explicit `--output_dir` path, so your
checkpoints survive `--rm`. If you're in the root of a Halo checkout (a directory containing
`halo/`, `scripts/training/` and `pyproject.toml`), or pass `--repo /path/to/halo`, it mounts that
checkout at `/workspace` instead. The image has the dependencies of the release it was built from,
so for a checkout of `main` between releases you'll need an image built from that checkout
([Installation](installation.md#2-get-the-image)). You can build an image in the checkout with
`make build-blackwell` or `make build-hopper` and then pass it to `whitehalo launch` as
`--image halo:blackwell` or `--image halo:hopper`.

When the config or an override puts `output_dir` outside those mounts, such as `/data/runs/sft` in a
checkout, `whitehalo launch` mounts that directory too. If the path has a date pattern
(`runs/sft-%m%d`), it mounts the directory above the pattern. It refuses to mount a system directory
or your home directory, so give your runs a directory of their own there.

On a remote Docker or Podman host, `whitehalo` can't choose a directory for you, so it refuses the
launch until a mount covers `output_dir`. For `output_dir: checkpoints/sft`, you can pass
`--mount /data/runs:/workspace/checkpoints`. With `--detach` the container stays after the run, so you
get a warning instead.

For a local launch without a checkout, `whitehalo` passes the trainer an `output_dir` outside
`checkpoints/` as its full path on the host, with symlinks resolved. An explicit `--output_dir` still
wins. Other paths, such as `resume_from_checkpoint`, are passed as you wrote them. One under
`checkpoints/` works as it is. For any other path, give the resolved one, and mount it with `--mount`
if it isn't inside `output_dir`.

A config file outside a Halo checkout is mounted alone and read-only at its own path. If the config
names a dataset or template that lives next to it, that file won't exist in the container, and the
plan warns you with its name. Mount it with `--mount HOST:HOST:ro` and use its absolute path in the
config, since a relative path resolves against `/workspace` in the container.

## Environment values and the container host

`--env NAME=VALUE` keeps the value out of the plan, the printed command and the process list.
whitehalo passes single-line values to the CLI in a file that has no name on disk, as
`--env-file /dev/fd/N`. Even if the run is killed by a signal, nothing is left in `TMPDIR`.

An env file ends a value at a newline, so a multi-line value is passed to the container as
`-e NAME`, which reads the value from the docker or podman process's own environment. Your user and
root can read it in `/proc/<pid>/environ` while that process is running. whitehalo refuses a
multi-line value under a name the CLI reads itself, either one that starts with `DOCKER_`,
`CONTAINER_`, `CONTAINERS_`, `XDG_`, `LD_` or `DYLD_`, or one the CLI's environment already holds
with a different value. Every value is stored in the container's configuration, where
`docker inspect` shows it to anyone who can reach the daemon.

`DOCKER_HOST` accepts `unix://`, `tcp://`, `http://` and `https://`. Podman's `CONTAINER_HOST`
accepts the same schemes except `https://`. An `ssh://` or `npipe://` host, an `https://` host under
Podman, or a `DOCKER_CERT_PATH` that is not a directory makes the first command that needs the
engine exit with code 2. `probe-server`, `version`, `schema` and all commands inside a Halo
container never read these variables.

With `--engine auto` (the default), whitehalo tries `DOCKER_HOST` or the active Docker context
first, then a Docker socket that accepts a connection. It then tries Podman: `CONTAINER_HOST`, a
Podman socket that accepts a connection or refuses your user, or the daemonless `podman` CLI on a
host with no `docker` CLI. Only if it finds none of these does whitehalo fall back to a Docker
socket file that nothing listens on, such as one a stopped daemon left behind, or that your user may
not open. In that case, the error names that daemon or the missing permission. `--engine docker`
follows the same order without the Podman step, and `WHITEHALO_ENGINE=docker` or `podman` turns
`auto` into that engine.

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
