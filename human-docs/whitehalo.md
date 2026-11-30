# The `whitehalo` launcher and Python SDK

`whitehalo` is the lightweight PyPI package for Halo. It installs in seconds on
Python 3.12+ with zero PyTorch, Transformers, or CUDA builds on the host, and
launches training jobs and tools inside Halo's prebuilt container images.

- **On a host machine:** talks to Docker (local Unix socket, rootless Docker,
  Docker Desktop, active Docker context, or remote TCP/HTTPS `DOCKER_HOST`) or
  rootless/rootful Podman (socket or daemonless CLI), checks host readiness,
  pulls the architecture-matched image from Amazon ECR Public, and wires all
  required container flags (`--gpus` or Podman CDI `--device nvidia.com/gpu`,
  `--ipc=host`, `--shm-size=128g`, ulimits, scratch mounts, `.env`).
- **Inside a Halo container:** detects the container runtime automatically and
  dispatches directly to `halo launch` / `halo run` without nested containers.
- **Zero-clone or local fork:** runs built-in recipes straight from the image's
  `/workspace` while persisting checkpoints on the host (`./checkpoints`), or
  bind-mounts your local Halo checkout over `/workspace` when modifying Halo
  code.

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

# Target rootless Podman explicitly
whitehalo setup --engine podman
```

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

When run outside a Halo git checkout, `whitehalo launch` mounts
`./checkpoints` at `/workspace/checkpoints` (or mounts any explicit
`--output_dir` path) so saved checkpoints survive `--rm`. Inside a cloned Halo
repo—or with `--repo /path/to/halo`—it mounts that checkout at `/workspace`.
The image keeps its release's dependencies, so a checkout of `main` between
releases needs an image built from it ([Installation](installation.md#2-get-the-image)).
Build one in the checkout with `make build-blackwell` or `make build-hopper`, and
pass it to `whitehalo launch` as `--image halo:blackwell` or `--image halo:hopper`.

A config file outside a Halo checkout is mounted alone, read-only, at its own
path. A dataset or template the config names beside it is missing in the
container, and the plan warns with its name. Mount it with
`--mount HOST:HOST:ro` and give its absolute path in the config, because a
relative path resolves against `/workspace` in the container.

## Environment values and the container host

`--env NAME=VALUE` keeps the value out of the plan, the printed command and the
process list. whitehalo passes single-line values to the CLI in a file that has
no name on disk, as `--env-file /dev/fd/N`. A run killed by any signal leaves
nothing in `TMPDIR`.

An env file ends a value at a newline, so a multi-line value reaches the
container as `-e NAME`, read from the docker or podman process's own
environment. Your user and root can read it in `/proc/<pid>/environ` while that
process runs. whitehalo refuses a multi-line value under a name the CLI reads
itself: one that starts with `DOCKER_`, `CONTAINER_`, `CONTAINERS_`, `XDG_`,
`LD_` or `DYLD_`, or one the CLI's environment already holds with another value.
Every value is stored in the container's configuration, where `docker inspect`
shows it to anyone who can reach the daemon.

`DOCKER_HOST` and `CONTAINER_HOST` take `unix://`, `tcp://`, `http://` and
`https://`. An `ssh://` host, or a `DOCKER_CERT_PATH` that is not a directory,
fails the first command that needs the engine with exit code 2. `probe-server`,
`version`, `schema` and all commands inside a Halo container never read them.

A dry run that cannot reach the engine still prints a plan, with a warning. A
real run asks the engine whether it needs `--runtime nvidia`, whether it is
rootless and which image tag it holds, so its command may differ.

whitehalo counts a process as inside a Halo container when it finds
`/.dockerenv` or `/run/.containerenv` and two of `/etc/cuda_arch`,
`/workspace/scripts/training` and `halo` on `PATH`. `HALO_IN_CONTAINER=1` or `0`
overrides the check. In any other container it runs in Docker mode and needs a
Docker or Podman daemon it can reach.

## Python SDK

Every request, option, and report is a strictly typed frozen `msgspec.Struct`
or `StrEnum`.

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

Custom training scripts in a fork work via `wh.custom_method(...)` and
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

## Agent-native CLI interface

- **Structured JSON responses:** pass `--format json` (or pipe stdout, which
  switches to JSON automatically). Progress and diagnostics go to `stderr`;
  `stdout` carries pure `msgspec.json`.
- **Self-describing JSON Schema:** `whitehalo schema all` (or
  `whitehalo schema launch`) prints draft 2020-12 JSON Schema for all request,
  response, and error structs.
- **Structured request input:** every command accepts
  `--request-json <json-or-@file>` validated strictly by `msgspec`.
- **Deterministic exit codes:** `0` OK, `1` runtime failure, `2` usage/config
  error, `10` CLI missing, `11` engine not running, `12` socket permission
  denied, `13` GPU unavailable, `14` ambiguous GPU architecture, `15` image
  missing, `16` scratch unavailable, `17` rollout server unreachable, `18`
  unsupported host CPU architecture, `19` NVIDIA driver below R580, `20`
  NVIDIA toolkit / Podman CDI missing, `21` low container storage, `130`
  interrupted.

## See also

- [Installation](installation.md) — manual Docker pull, `.env`, and scratch setup.
- [The `halo` CLI](cli.md) — in-container `halo launch` and `halo run` flags.
- [Rollout servers](rollout-servers.md) — serving vLLM or SGLang for online RL.
