# whitehalo

Lightweight, zero-torch launcher and agent-native Python SDK for [Halo](https://github.com/whitecircle/halo).

`whitehalo` does **not** install or compile PyTorch, Flash Attention, DeepEP, DeepGEMM, or CUDA kernels on your host. Instead, it manages and launches prebuilt Halo Docker images (`cr.hf.co/whitecircle/halo`, with `public.ecr.aws/whitecircle/halo` as the fallback) from the host, and runs Halo directly when it is executed inside a Halo container.

## Install

Requires Python 3.12+ (runs cleanly on your host and natively inside Halo Docker containers).

On Windows, `whitehalo` reaches Docker only from inside a WSL 2 distro, for example through Docker Desktop on the WSL 2 engine with WSL integration turned on for that distro, or through a Docker daemon running in the distro. From native Windows Python, every command except `version`, `schema` and `probe-server` stops with exit code 2, dry runs included.

```bash
pip install whitehalo
# or
uvx whitehalo doctor
```

## Quickstart (CLI)

```bash
# 1. Check Docker daemon, NVIDIA runtime, GPU architecture, local images, and scratch disk
whitehalo doctor

# 2. Pull the matching prebuilt Blackwell or Hopper Docker image (no AWS login required)
whitehalo setup
# Include a rollout server image for online / environmental GRPO
# (--with-sglang for SGLang, --with-vllm-inkling2 for Inkling 2's server):
whitehalo setup --with-vllm

# 3. Preview the exact launch command without side effects
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml --dry-run

# 4. Launch training (works with zero repo clone, or bind-mounts your local Halo checkout)
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 -- --report_to=none

# 5. Run a Halo post-training / data / White Circle tool
whitehalo run create-whitecircle-policies -- --environment-id <env_id> --policies policies.json

# 6. Drop into an interactive Halo shell with all mounts, ulimits, and GPU flags configured
whitehalo shell
```

## Quickstart (Python SDK)

Every request and response type is a strictly typed frozen `msgspec.Struct` or `StrEnum`.

```python
from pathlib import Path
from whitehalo import (
    BuiltinExample,
    ConfigEntry,
    ConfigOverride,
    ContainerOptions,
    GpuArch,
    HaloClient,
    ImageRole,
    InlineConfig,
    LaunchRequest,
    SetupRequest,
    TrainingMethod,
)

with HaloClient() as client:
    # Pull the GPU-matched Halo image
    client.setup(SetupRequest(arch=GpuArch.AUTO, roles=(ImageRole.TRAINER,)))

    # Verify Docker/Podman, GPU runtime, image, and scratch space
    report = client.doctor()
    report.raise_for_errors()

    # Launch a built-in example with typed overrides (zero repo clone required)
    result = client.launch(
        LaunchRequest(
            method=TrainingMethod.SFT,
            config=BuiltinExample(relative_path="examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
            nproc=1,
            overrides=(ConfigOverride(key="report_to", value="none"),),
        )
    )

    # Or stage a typed inline YAML config and launch detached
    job = client.sft(
        config=InlineConfig(
            model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
            output_dir=Path("./checkpoints/my-sft"),
            dataset=("HuggingFaceH4/ultrachat_200k@train_sft",),
            extra=(
                ConfigEntry(key="use_peft", value=True),
                ConfigEntry(key="report_to", value="none"),
            ),
        ),
        nproc=4,
        detach=True,
        container=ContainerOptions(name="qwen3-sft"),
    )
```

## Agent-Native Interface

- **Structured JSON responses (`msgspec.json`):** Pass `--format json`, or pipe stdout: JSON mode turns on by itself when stdout is not a terminal. All human progress goes to `stderr`; machine output goes strictly to `stdout`.
- **Self-describing schemas:** `whitehalo schema all` emits JSON Schema for every request, response, and error struct.
- **Structured request input:** Every command but `schema` and `version` accepts `--request-json <json-or-@file>`, validated strictly by `msgspec`. Only `--format` may go beside it.
- **Deterministic exit codes:** `0` OK, `1` runtime failure, `2` usage/validation error, `10` Docker or Podman CLI missing, `11` engine not running, `12` socket permission denied, `13` GPU unavailable, `14` ambiguous GPU architecture, `15` image not pulled, `16` scratch volume missing, `17` rollout server unreachable, `18` unsupported host CPU architecture, `19` NVIDIA driver below R580, `20` NVIDIA Container Toolkit or Podman CDI missing, `21` low container storage, `130` interrupted.

## License

Released under the **Halo License** (`LicenseRef-Halo`: Apache 2.0 + Supplemental Terms in `LICENSE`).
