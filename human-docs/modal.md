# Running Halo on Modal

Run Halo training jobs on **Modal** GPUs (`B200`, `H200`, `H100`, single-GPU,
multi-GPU, and multi-node RDMA clusters) using Halo's prebuilt **Amazon ECR
Public** container images (`public.ecr.aws/whitecircle/halo:*`) and persistent
**Modal Volumes v2** — with zero local GPU or Dockerfile build.

## Prerequisites

1. **Install Modal and authenticate:**

   ```bash
   uv tool install modal
   # or: pip install -U modal
   modal setup
   ```

2. **Create Modal Secrets for Hugging Face (and optionally W&B):**

   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_...
   modal secret create wandb-secret WANDB_API_KEY=...
   ```

## Matching Modal GPUs to Halo images

Halo publishes architecture-specific images with no floating `:latest` tag.
Pin a release tag such as `1.3.0rc2` so Modal caches the 45 GB image once and
subsequent runs start in seconds.

| Modal `gpu=` | Architecture & VRAM | Halo image |
| --- | --- | --- |
| `"B200"` / `"B200:8"` | Datacenter Blackwell SM100 (180 GB / GPU) | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2` |
| `"H200"` / `"H200:8"` | Hopper SM90 (141 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2` |
| `"H100"` / `"H100:8"` | Hopper SM90 (80 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2` |

> **Important (Modal Image Builder):** Upgrade your workspace to Modal Image
> Builder `2025.06` or newer (or run with `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
> so Modal keeps its runtime isolated from Halo's Python packages. On workspaces
> still using Modal's legacy Image Builder, add
> `.run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")`
> to restore the versions Halo requires.

## Recipe 1: Python quickstart with `whitehalo` on 1× B200

Inside the Modal container, `whitehalo` automatically detects that it is
already inside a Halo image (`ExecutionMode.CONTAINER`) and runs Halo directly
without Docker — letting you launch built-in examples or typed `InlineConfig`
runs cleanly from Python.

Save `train_halo_modal.py`:

```python
from pathlib import Path

import modal

app = modal.App("halo-sft-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2")
    .entrypoint([])
    # Keep Halo's required versions on workspaces still using Modal's legacy Image Builder,
    # and install the lightweight zero-torch whitehalo SDK/CLI inside the container.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0rc2'"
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

Run it from your laptop (the first run caches the Halo image on Modal; later
runs start in seconds):

```bash
modal run train_halo_modal.py --hub-model-id <YOUR_USER>/qwen3-4b-ultrachat-lora
```

## Recipe 2: Programmatic `InlineConfig` (custom dataset & hyperparameters)

Because Halo's config parser requires `dataset` inside YAML rather than as a
CLI override, `whitehalo.InlineConfig` stages a validated YAML file for you
automatically:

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

Invoke this function directly by name:

```bash
modal run train_halo_modal.py::train_custom
```

You can also invoke the CLI directly inside a Modal function via `subprocess`
using `whitehalo launch ...` (or `halo launch ...`).

## Recipe 3: Multi-GPU single node (`B200:8` or `H200:8`)

Request 8 GPUs on Modal and pass `nproc=8` — `whitehalo` / `halo launch` runs
`torchrun --nproc_per_node=8` automatically over NVLink. To enable Weights &
Biases logging, also attach `modal.Secret.from_name("wandb-secret")` and drop
the `report_to` override:

```python
@app.function(
    image=image,
    gpu="B200:8",  # or "H200:8" with public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2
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

## Recipe 4: Multi-node training with `@modal.experimental.clustered`

For 2+ nodes (e.g. 2× 8× H100/H200/B200 over RDMA), use Modal Clustered
Functions and launch one `torchrun` per node (`halo launch` / `whitehalo launch`
is single-node only and rejects `--nnodes` / `--master_addr`).

Halo defaults to `DIST_SHARED_FILESYSTEM=1` and verifies that all nodes see a
live shared filesystem via a rank-0 sentinel file. Because each Modal container
has an independent view of a Modal Volume until reload/commit, set
`DIST_SHARED_FILESYSTEM=0`, keep `HF_HOME`/`TMPDIR` on node-local ephemeral
disk, and isolate each node's checkpoint output path on the shared Volume (see
[Clusters and Multi-Node](clusters.md#storage)):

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

Run it with (add `modal.Secret.from_name("wandb-secret")` and drop
`--report_to=none` to log to W&B):

```bash
modal run train_halo_modal.py::train_multinode
```

## Inspecting and downloading checkpoints from Modal Volumes

```bash
modal volume ls halo-runs /checkpoints
modal volume get halo-runs /checkpoints/qwen3-4b-lora ./local-qwen3-4b-lora
```

## Caveats and tips

- **Always use Modal Volumes v2 (`version=2`):** Halo checkpoints and HF Hub
  caches contain many files and large `.safetensors` shards; Volumes v2 avoid
  v1 file-count limits and commit faster.
- **Always call `volume.commit()` before returning:** Writes to `/mnt/halo`
  are only persisted across containers once committed (guard with
  `cluster.rank == 0` on multi-node runs).
- **Clear the NGC banner entrypoint (`.entrypoint([])`):** Halo images ship
  `/opt/nvidia/nvidia_entrypoint.sh`, which Modal does not need on native
  R620+ B200/H200 hosts.
- **Related docs:** [Installation](installation.md),
  [The `whitehalo` launcher & SDK](whitehalo.md),
  [Clusters and Multi-Node](clusters.md),
  [Checkpoints](checkpoints.md).
