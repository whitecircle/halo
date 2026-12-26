# Running Halo on Modal

You can run Halo on Modal's `B200`, `H200` and `H100` GPUs, from a single GPU up to a multi-node
RDMA cluster. The jobs use Halo's prebuilt images from Amazon ECR Public and keep their files on
Modal Volumes v2, so you don't need a local GPU or an image build.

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

Pin your image tag to a specific release, for example `1.3.1`, so that Modal caches the image once
and later runs start in seconds. [Installation](installation.md#2-get-the-image) lists the tags that
Halo publishes.

| Modal `gpu=` | Architecture and memory | Halo image |
| --- | --- | --- |
| `"B200"` / `"B200:8"` | Datacenter Blackwell SM100 (180 GB / GPU) | `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` |
| `"H200"` / `"H200:8"` | Hopper SM90 (141 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.1` |
| `"H100"` / `"H100:8"` | Hopper SM90 (80 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.1` |

Use Modal Image Builder `2025.06` or newer, or set `MODAL_IMAGE_BUILDER_VERSION=2025.06`. This
isolates the Modal runtime from the Python package versions in Halo.

If you're using the legacy Image Builder, then add
`.run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")` to your image, to
restore the versions Halo expects.

## SFT on one B200 with whitehalo

If you're inside a Halo image, `whitehalo` runs Halo directly, without Docker. This lets you launch
a shipped example or an `InlineConfig` from Python. See [whitehalo](whitehalo.md) for how it detects
that it's running in a Halo container. If it tries to reach a Docker daemon, add
`"HALO_IN_CONTAINER": "1"` to the image's `env`.

Save `train_halo_modal.py`:

```python
from pathlib import Path

import modal

app = modal.App("halo-sft-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on the legacy Image Builder.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'"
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

Like every job on this page, this one runs the Halo 1.3.1 that the image has at `/workspace`, not
your checkout, so your changes to Halo don't reach it. `halo launch` and `whitehalo launch` run that
copy too, even if you run them from a different directory.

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

Request eight GPUs and pass `nproc=8` to `whitehalo`, which starts `torchrun --nproc_per_node=8`. To
log to Weights & Biases, attach `modal.Secret.from_name("wandb-secret")` and drop the `report_to`
override:

```python
@app.function(
    image=image,
    gpu="B200:8",  # or "H200:8" with public.ecr.aws/whitecircle/halo:hopper-1.3.1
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

For two or more nodes, e.g. two nodes of eight GPUs over RDMA, use Modal's clustered functions and
start one `torchrun` per node. `halo launch` and `whitehalo launch` are single-node, so they refuse
`--nnodes` and `--master_addr`.

A Modal container does not see another container's writes to a Volume until they are committed and
it reloads the Volume, so the Volume is not a live shared filesystem. Set
`DIST_SHARED_FILESYSTEM=0`, keep `HF_HOME` and `TMPDIR` on the node's local disk, and give each node
its own output directory on the Volume ([Clusters and multi-node](clusters.md#storage)):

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

These methods need a rollout server running alongside the trainer, in its own container from the
vLLM or SGLang image. This page has no Modal recipe for that, so run them on your own machine. For
online GRPO, Hugging Face Jobs has a recipe that starts the server and the trainer as two jobs
([Online GRPO in a network group](huggingface-jobs.md#online-grpo-in-a-network-group)).

## Checkpoints on the Volume

List and download them with:

```bash
modal volume ls halo-runs /checkpoints
modal volume get halo-runs /checkpoints/qwen3-4b-lora ./local-qwen3-4b-lora
```

## Serving with vLLM

To serve a trained model or a LoRA adapter, for example to score it, use the
vLLM image of your Halo release, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`.
Inkling 2 is served from its own vLLM image ([Installation](installation.md)).

```python
import modal

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    # Off for a server other people can reach; see below.
    .env({"VLLM_SERVER_DEV_MODE": "0"})
)
```

Keep the image's `PYTHONPATH`. It puts Halo's `sitecustomize` first, which loads the vLLM patches
and then runs Modal's own, and that puts Modal's dependencies on the path. If Modal's path comes
first or alone, Modal starts but none of Halo's vLLM patches load
([vLLM server patches](../agent-docs/infrastructure/rollout-servers.md#vllm-server-patches) ↗).

The vLLM images before 1.3.1 never run Modal's `sitecustomize`, so on Image Builder `2025.06` a
function on one of those images fails in Modal's own startup with `No module named 'grpclib'`,
before your code runs. To fix this, add
`.run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")` to the image.
For Modal 1.7.0 this installs Modal and eight packages it needs, and changes no version already in
the image.

The image has the development routes enabled in vLLM (see
[the routes](../agent-docs/infrastructure/rollout-servers.md#vllm) ↗), which are needed for RL
weight sync. They let any caller sleep or pause the engine, load weights into it and call methods on
its workers. Set `VLLM_SERVER_DEV_MODE=0` to disable the routes if you only want your server to
answer requests.

In your function, start vLLM with `vllm serve`, passing the flags from
[A LoRA adapter on vLLM](checkpoints.md#a-lora-adapter-on-vllm) and the path to your adapter on the
Volume. Connections to the port are refused until the model is loaded, so poll
`http://localhost:8000/health` until it returns 200 and only then send your first request.

If you would like to use the model from outside of Modal, expose the port as a web endpoint, as in
Modal's [vLLM example](https://modal.com/docs/examples/vllm_inference).

## Volume and image settings

- Create the Volume with `version=2`. Halo checkpoints and Hub caches have many files and large
  `.safetensors` shards, and Volumes v2 don't have the file-count limits of v1 and commit faster.
- Call `volume.commit()` before the function returns. Other containers only see the files written to
  `/mnt/halo` after the commit.
- `.entrypoint([])` clears the entrypoint script that the NGC image has,
  `/opt/nvidia/nvidia_entrypoint.sh`. Modal does not need it.

See also [Installation](installation.md), [whitehalo](whitehalo.md),
[Clusters and multi-node](clusters.md) and [Checkpoints](checkpoints.md).
