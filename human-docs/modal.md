# Running Halo on Modal

You can run Halo on Modal's `B200`, `H200` and `H100` GPUs, from one GPU up to
a multi-node RDMA cluster. The jobs use Halo's prebuilt images from Amazon ECR
Public and keep their files on Modal Volumes v2, so you need no local GPU and
no image build.

## Prerequisites

1. Install Modal and authenticate:

   ```bash
   uv tool install modal
   # or: pip install -U modal
   modal setup
   ```

2. Create a Modal secret for Hugging Face, and one for W&B if you log there:

   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_...
   modal secret create wandb-secret WANDB_API_KEY=...
   ```

## Modal GPUs and Halo images

Pin a release tag such as `1.3.0` so Modal caches the 45 GB image once and
later runs start in seconds. The tags Halo publishes are listed in
[Installation](installation.md#2-get-the-image).

| Modal `gpu=` | Architecture and memory | Halo image |
| --- | --- | --- |
| `"B200"` / `"B200:8"` | Datacenter Blackwell SM100 (180 GB / GPU) | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` |
| `"H200"` / `"H200:8"` | Hopper SM90 (141 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| `"H100"` / `"H100:8"` | Hopper SM90 (80 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |

Use Modal Image Builder `2025.06` or newer, or set
`MODAL_IMAGE_BUILDER_VERSION=2025.06`, so Modal keeps its runtime apart from
Halo's Python packages. On the legacy Image Builder, add
`.run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")`
to restore the versions Halo needs.

## SFT on one B200 with whitehalo

Inside a Halo image, `whitehalo` runs Halo directly instead of through Docker,
so you can launch a shipped example or an `InlineConfig` from Python. How it
tells it is inside a Halo container is on [whitehalo](whitehalo.md); if it
tries to reach a Docker daemon, add `"HALO_IN_CONTAINER": "1"` to the
image's `env`.

Save `train_halo_modal.py`:

```python
from pathlib import Path

import modal

app = modal.App("halo-sft-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on the legacy Image Builder.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(hub_model_id: str | None = None) -> int:
    import os
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    overrides = [
        wh.override("output_dir", "/mnt/halo/checkpoints/qwen3-4b-lora"),
        wh.override("report_to", "none"),
    ]
    if hub_model_id:
        overrides.extend(
            [
                wh.override("push_to_hub", True),
                wh.override("hub_model_id", hub_model_id),
            ]
        )

    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=overrides,
    )
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(hub_model_id: str = "") -> None:
    rc = train_sft.remote(hub_model_id=hub_model_id or None)
    if rc != 0:
        raise SystemExit(rc)
```

Run it from your machine:

```bash
modal run train_halo_modal.py --hub-model-id <YOUR_USER>/qwen3-4b-ultrachat-lora
```

This job, like every job on this page, runs the Halo 1.3.0 that the image
holds at `/workspace`, not your checkout, so changes you made to Halo do not
reach it. `halo launch` and `whitehalo launch` run that copy even when you
start them from another directory.

## Your own dataset with InlineConfig

`dataset` cannot be set on the command line
([Overriding on the command line](configuration.md#overriding-on-the-command-line)),
so `wh.InlineConfig` writes your settings to a YAML file and launches from it:

```python
@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_custom() -> int:
    import os
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path("/mnt/halo/checkpoints/qwen3-4b-custom"),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:2000]",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="max_steps", value=50),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=50),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )

    result = wh.sft(cfg)
    volume.commit()
    return result.returncode
```

Run this function by name:

```bash
modal run train_halo_modal.py::train_custom
```

`whitehalo launch` and `halo launch` also work from a `subprocess` call inside
a Modal function.

## Eight GPUs on one node

Request eight GPUs and pass `nproc=8`, and `whitehalo` starts
`torchrun --nproc_per_node=8`. To log to Weights & Biases, attach
`modal.Secret.from_name("wandb-secret")` and drop the `report_to` override:

```python
@app.function(
    image=image,
    gpu="B200:8",  # or "H200:8" with public.ecr.aws/whitecircle/halo:hopper-1.3.0
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=12 * 3600,
)
def train_8gpu() -> int:
    import os
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat.yaml"),
        nproc=8,
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/qwen3-4b-8gpu"),
            wh.override("report_to", "none"),
        ],
    )
    volume.commit()
    return result.returncode
```

Run it with:

```bash
modal run train_halo_modal.py::train_8gpu
```

## Multi-node training

For two or more nodes, such as two nodes of eight GPUs over RDMA, use Modal's
clustered functions and start one `torchrun` per node. `halo launch` and
`whitehalo launch` are single-node and refuse `--nnodes` and `--master_addr`.

A Modal container sees another container's writes to a Volume only after a
commit and a reload, so the Volume is not a live shared filesystem. Set
`DIST_SHARED_FILESYSTEM=0`, keep `HF_HOME` and `TMPDIR` on the node's local
disk, and give each node its own output directory on the Volume
([Clusters and multi-node](clusters.md#storage)):

```python
import subprocess
import modal.experimental


@app.function(
    image=image,
    gpu="B200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env={
        "DIST_SHARED_FILESYSTEM": "0",
        "HF_HOME": "/tmp/halo/hf",
        "HF_DATASETS_CACHE": "/tmp/halo/hf/datasets",
        "TMPDIR": "/tmp/halo/tmp",
        "HALO_DATA_ROOT": "/tmp/halo",
    },
    timeout=24 * 3600,
)
@modal.experimental.clustered(size=2, rdma=True)
def train_multinode() -> None:
    import os

    cluster = modal.experimental.get_cluster_info()
    master_addr = cluster.container_ips[0]
    node_out = Path(f"/mnt/halo/checkpoints/gptoss-20b-ep/node-{cluster.rank}")
    for directory in (Path("/tmp/halo/hf/datasets"), Path("/tmp/halo/tmp"), node_out):
        directory.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    subprocess.run(
        [
            "torchrun",
            f"--nnodes={len(cluster.container_ips)}",
            f"--node_rank={cluster.rank}",
            "--nproc_per_node=8",
            f"--master_addr={master_addr}",
            "--master_port=29500",
            "scripts/training/sft.py",
            "examples/sft/gptoss/gptoss-20b-multinode-ep.yaml",
            f"--output_dir={node_out}",
            "--report_to=none",
        ],
        check=True,
    )
    volume.commit()
```

Run it with the command below. To log to W&B, add
`modal.Secret.from_name("wandb-secret")` and drop `--report_to=none`.

```bash
modal run train_halo_modal.py::train_multinode
```

## Online and environmental GRPO

These methods need a vLLM server beside the trainer. On Modal, run both in one
container: vLLM on one GPU, the trainer on the others, with the trainer pushing
its weights to vLLM over NCCL on localhost after each step.

Halo's trainer image has no vLLM, so the script builds one image from two
release images: the trainer image, plus the vLLM image's packages and patches
in `/opt/vllm-env`. A small `vllm-serve` wrapper starts vLLM from there with
the vLLM image's own settings.

Save `grpo_halo_modal.py`:

```python
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"

image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .run_commands("python3 -m venv --without-pip /opt/vllm-env")
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
        ]
    )
    # PYTHONSAFEPATH keeps the trainer's /workspace off vLLM's import path.
    .run_commands(
        "printf '%s\\n' '#!/bin/bash' "
        "'export PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PYTHONSAFEPATH=1' "
        f"'export VLLM_NCCL_SO_PATH={VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2' "
        "'export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1' "
        "'exec /opt/vllm-env/bin/python -m vllm.entrypoints.cli.main serve \"$@\"' "
        "> /usr/local/bin/vllm-serve && chmod +x /usr/local/bin/vllm-serve"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

app = modal.App("halo-online-grpo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train(
    config: str = "examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml",
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
) -> None:
    for subdir in ("hf/datasets", "tmp"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    server = subprocess.Popen(
        [
            "vllm-serve", model,
            "--port", "8000",
            "--gpu-memory-utilization", "0.85",
            "--weight-transfer-config", '{"backend": "nccl"}',
            "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs",
            "--enable-prefix-caching",
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        cwd="/",
    )
    try:
        while True:  # the port answers once the model has loaded
            if server.poll() is not None:
                raise RuntimeError("vLLM exited before it was ready")
            try:
                urllib.request.urlopen("http://localhost:8000/health", timeout=5)
                break
            except OSError:
                time.sleep(5)
        subprocess.run(
            ["halo", "launch", "grpo/online", config, "-n", "3", "--",
             "--output_dir=/mnt/halo/checkpoints/online-grpo", "--report_to=none"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "1,2,3"},
            cwd="/workspace",
            check=True,
        )
    finally:
        server.terminate()
        server.wait(timeout=60)
        volume.commit()
```

Run it:

```bash
modal run grpo_halo_modal.py
```

On 4× H100 the first run builds the image in about 8 minutes. After that,
vLLM is ready in about 3 minutes, and the smoke config trains 3 steps with a
weight sync after each.

- **B200:** use `blackwell-1.3.0` and `gpu="B200:4"`.
- **A bigger model:** give vLLM more GPUs (`CUDA_VISIBLE_DEVICES=0,1` and
  `--tensor-parallel-size 2`) and the trainer the rest (`-n`).
- **Environmental GRPO:** launch `grpo/environmental` with an environmental
  config. An environment that calls tools natively also needs
  `--enable-auto-tool-choice --tool-call-parser <parser>` on the server
  ([Environment GRPO](training-methods/async-grpo-environments.md)).
- When the function stops vLLM at the end, vLLM 0.32 prints an
  `AttributeError` traceback as it shuts down. Training has already finished.

## Checkpoints on the Volume

List and download them with:

```bash
modal volume ls halo-runs /checkpoints
modal volume get halo-runs /checkpoints/qwen3-4b-lora ./local-qwen3-4b-lora
```

## Serving with vLLM

To serve a trained model or a LoRA adapter, for example to score it, use the
vLLM image of your Halo release, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
Inkling 2 is served from its own vLLM image ([Installation](installation.md)).
On Image Builder `2025.06`, a Modal function on either image fails in Modal's
own startup with
`No module named 'grpclib'`, before your code runs. Python runs only the first
`sitecustomize` module on its path. The image's `PYTHONPATH` puts Halo's first,
which loads the vLLM patches, so Modal's own, which puts Modal's dependencies
on the path, never runs. Install the Modal client into the image, so that Modal
imports from the image's own packages:

```python
import modal

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    # Off for a server other people can reach; see below.
    .env({"VLLM_SERVER_DEV_MODE": "0"})
)
```

For Modal 1.7.0 the install adds Modal and eight packages it needs, and changes
no version already in the image. Keep the image's `PYTHONPATH`: with Modal's
path first or alone, Modal starts, but none of Halo's vLLM patches load
([vLLM server patches](../agent-docs/infrastructure/rollout-servers.md#vllm-server-patches) ↗).

The image turns on vLLM's development routes, which RL weight sync drives. They
let any caller sleep or pause the engine, load weights into it and call methods
on its workers, so turn them off with `VLLM_SERVER_DEV_MODE=0` on a server that
only answers requests
([the routes](../agent-docs/infrastructure/rollout-servers.md#vllm) ↗).

In the function, start `vllm serve` with the flags in
[A LoRA adapter on vLLM](checkpoints.md#a-lora-adapter-on-vllm) and your
adapter's path on the Volume. Until the model has loaded, the port refuses
connections, so poll `http://localhost:8000/health` until it answers 200
before you send the first request. For clients outside Modal, expose the port
as a web endpoint. Modal's
[vLLM example](https://modal.com/docs/examples/vllm_inference) shows how.

## Volume and image settings

- Create the Volume with `version=2`. Halo checkpoints and Hub caches hold
  many files and large `.safetensors` shards, and Volumes v2 avoid v1's
  file-count limits and commit faster.
- Call `volume.commit()` before the function returns. Other containers see
  writes to `/mnt/halo` only after the commit.
- `.entrypoint([])` clears the image's NGC entrypoint script,
  `/opt/nvidia/nvidia_entrypoint.sh`, which Modal does not need.

See also [Installation](installation.md), [whitehalo](whitehalo.md),
[Clusters and multi-node](clusters.md) and [Checkpoints](checkpoints.md).
