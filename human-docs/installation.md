# Installation

Halo runs in a Docker (or rootless Podman) image with the full Python stack, including PyTorch 2.11
(CUDA 13), Transformers, TRL, Flash Attention, and DeepEP. Don't `pip install` the training stack on
the host, since the compiled kernels only exist in the image.

If you want a CLI and Python SDK on the host, install `whitehalo`. It checks
your setup, pulls the right image and launches containers for you, without
compiling any ML dependencies:

```bash
pip install whitehalo
whitehalo doctor
whitehalo setup
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
```

See [The `whitehalo` launcher and Python SDK](whitehalo.md) for the SDK, rootless Podman and the
JSON mode for agents. The manual steps below do the same work with the repo and Docker directly.

You need an NVIDIA driver R580 or newer on the host
([Docker](../agent-docs/infrastructure/docker.md) ↗), Docker with the NVIDIA Container Toolkit (or
rootless Podman with NVIDIA CDI), and git. The images are x86_64 only, so Grace-based GB200/GB300
hosts (aarch64) need an arm64 build, which the Dockerfile does not support.

## 1. Clone the repo

The configs, scripts and `make` targets live in the repo:

```bash
git clone https://github.com/whitecircle/halo
cd halo
```

## 2. Get the image

Pick the image that matches your GPUs:

| GPU | Image | Attention |
| --- | --- | --- |
| B200 / B300 | `halo:blackwell` | Flash Attention 4 + 2 |
| H100 / H200 | `halo:hopper` | Flash Attention 3 + 2 |
| A100, RTX 3060 / 3090 / 4090 (single GPU, LoRA/QLoRA) | `halo:blackwell` | Flash Attention 2 / SDPA; no DeepEP; not validated |
| RTX PRO 6000, RTX 50-series (no expert parallelism) | `halo:blackwell` | Flash Attention 2 / SDPA; no DeepEP, which needs NVLink between the GPUs; not validated |

On a 12 GB card you can run the [Qwen3-4B QLoRA recipe](../examples/sft/qwen3/qwen3-4b-ultrachat-qlora.yaml)
as is, and the [LoRA recipe](../examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml) with the settings in its
header. One person ran both on an RTX 3060, once each, and they peaked at 7.7 and 10.0 GiB
([#255](https://github.com/whitecircle/halo/issues/255)).

Pull a prebuilt image from Amazon ECR Public (no login or AWS account needed) and
give it the local name:

```bash
# Blackwell
docker pull public.ecr.aws/whitecircle/halo:blackwell
docker tag public.ecr.aws/whitecircle/halo:blackwell halo:blackwell

# Hopper
docker pull public.ecr.aws/whitecircle/halo:hopper
docker tag public.ecr.aws/whitecircle/halo:hopper halo:hopper
```

Don't skip the retag, because the local name is what this guide, the `make` targets and the compose
files use, with `halo:blackwell` as the default. On Hopper, pass `IMAGE=halo:hopper` to `make` and
set `TRAIN_IMAGE=halo:hopper` for compose.

- `:blackwell` and `:hopper` track the latest release. To pin it, use `:blackwell-1.3.2` or
  `:hopper-1.3.2`.
- There is no `latest` tag, so you can't accidentally pull a Blackwell image on a Hopper host.
- `:blackwell-1.3.2` is a 14.3 GB download, and `:hopper-1.3.2` is a 14.6 GB download. Once
  unpacked, the Blackwell image takes up 30.6 GB of the disk where Docker's data directory lives.
- The RL rollout servers are in the same repository. They are tagged `:vllm-0.32.0` and
  `:sglang-0.5.22`, and pinned as `:vllm-0.32.0-1.3.2` and `:sglang-0.5.22-1.3.2`. Inkling 2's
  server is tagged `:vllm-0.34.0rc1.dev1133`, and pinned as `:vllm-0.34.0rc1.dev1133-1.3.2`.

Each published image contains the dependencies for its release, so use it with the checkout of that
release's tag. A checkout of `main` needs an image built from it, because `main` moves ahead of the
published images between releases.

If you mix the two across the move to transformers 5.26.0, `import halo` fails in both directions: a
checkout on that pin fails on a 1.3.0 image, and an older checkout fails on an image built on the pin.

To build from source (no token or registry login):

```bash
make build-blackwell     # or: make build-hopper
```

The first build takes a while because it compiles DeepEP from source in both images. It also
compiles DeepGEMM and Mixture-of-Kittens in the Blackwell image and Flash Attention in the Hopper
image. The published images of 1.3.1 and earlier do not include Mixture-of-Kittens, the kernels that
back `moe_backend: mok`, and it is built for B300 alone, so that setting needs B300 GPUs and the
Blackwell image of 1.3.2 or later.

## 3. Create a `.env` file

Put your secrets in `.env` at the repo root. `.env.example` is a template:

```bash
# gated models and datasets on the HuggingFace Hub
HF_TOKEN=hf_...
# Weights & Biases logging
WANDB_API_KEY=...
# only for s3:// datasets
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=...
```

You don't need to set the keys you don't use, and you can leave the file empty if you're running on
a public model without tracking. Keep each comment on its own line, since `docker run --env-file`
takes everything after the `=` as the value.

Halo itself never loads `.env`. If you're running `docker run` yourself, you need to pass
`--env-file .env`. `make train` and the `training` service in `docker-compose.vllm.yml` do this for
you.

## 4. Point caches at a large disk

Model weights, dataset caches and checkpoints can add up to hundreds of gigabytes, which is usually
too much for the root filesystem. Find the large volume you want to use and check its size, since a
path called `/mnt` may still be on the root disk.

```bash
df -h                             # find the volume with real space
findmnt -T /mnt -no TARGET,AVAIL  # the filesystem that actually holds /mnt
```

The container points `HF_HOME`, `HF_DATASETS_CACHE`, `TMPDIR` and `HALO_DATA_ROOT`
([what each one is for](environment-variables.md#paths)) at that volume, but checkpoints still go to
the recipe's `output_dir`, which is relative to the repo root (`checkpoints/<run>`).

Either clone the repo onto that volume, or pass
`--output_dir=/path/to/large-volume/checkpoints/<run>` at launch time.

## 5. Start a container

From the repo root:

```bash
D=/path/to/large-volume   # the volume you checked in step 4
docker run --rm -it --gpus all \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=128g \
    --cap-add=SYS_PTRACE --env-file .env \
    -e HF_HOME="$D/hf" -e HF_DATASETS_CACHE="$D/hf/datasets" \
    -e TMPDIR="$D/tmp" -e HALO_DATA_ROOT="$D" \
    -v "$(pwd)":/workspace -v "$D:$D" -v ~/.aws:/root/.aws -w /workspace \
    halo:blackwell bash
```

- `--ipc=host`, `--shm-size=128g` and the two ulimits are for NCCL across GPUs, a rollout server in a
  second container and the environment sandbox. For a single process on a single GPU you don't need any
  of them, with two exceptions. Raise `--shm-size` when the batches your DataLoader workers hold at once
  (workers × prefetch factor) are larger than docker's 64 MB `/dev/shm`, and keep the stack ulimit when
  an environment grades compiled programs in the local sandbox
  ([what each flag does](../agent-docs/infrastructure/docker.md#standard-training-launch) ↗).
- `--cap-add=SYS_PTRACE` lets you attach py-spy to a hung run. Without it, you can only do that on hosts
  where `kernel.yama.ptrace_scope` is 0.
- For an RL run, add `--network host` so the trainer can reach a rollout server that compose started on
  the same host.
- Drop `-v ~/.aws:/root/.aws` unless you read S3 through your AWS profile.

`make train` runs the same command, but with `--network host` and without `--cap-add=SYS_PTRACE`. It
mounts the volume named by `HALO_SCRATCH`, or when that is unset, the local mount other than `/`
with the most free space:

```bash
make train CONFIG=examples/sft/qwen3/qwen3-4b-ultrachat.yaml NPROC=8
```

If your Docker default runtime rejects `--gpus` (e.g. `sysbox-runc`), set `DOCKER_RUNTIME=nvidia` on
any `make` target.

## 6. Verify

Inside the container:

```bash
nvidia-smi                                                   # GPUs visible
python -c "import torch; print(torch.cuda.is_available())"   # True
halo launch --list                                           # CLI works, methods indexed
```

If a check fails, the usual causes are a missing `--gpus all`, the wrong image
for your GPU architecture, or a missing NVIDIA Container Toolkit. See
[Troubleshooting](troubleshooting.md).

## Next steps

Start with [Quickstart](quickstart.md) to run your first job, then
[Writing a config](configuration.md) to change it. See
[Docker](../agent-docs/infrastructure/docker.md) ↗ for image internals, the multi-container RL setup
and registry publishing. Building outside the image is unsupported, but
[DeepEP](../agent-docs/infrastructure/deepep.md) ↗ and
[Flash Attention](../agent-docs/optimization/flash-attention.md) ↗ list the pins you'd need.
