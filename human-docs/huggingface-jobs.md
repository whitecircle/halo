# Running Halo on Hugging Face Jobs

You can run Halo on Hugging Face Jobs using Halo's prebuilt images from Amazon ECR Public, either
through the `hf jobs` CLI or through Python with `huggingface_hub.run_job`. You don't need a local
GPU or an image build.

## Prerequisites

1. Install `huggingface_hub` 1.8.0 or newer, the first version with
   `-v hf://...` and `Volume`:

   ```bash
   # Install into your Python environment (provides both the Python SDK and the `hf` CLI):
   pip install -U "huggingface_hub>=1.8.0"
   # or with uv:
   uv pip install "huggingface_hub>=1.8.0"

   # CLI-only alternative (isolated tool env; does not expose `huggingface_hub` to local Python scripts):
   uv tool install "huggingface_hub>=1.8.0"
   ```

2. Log in with a token that has `job.write`, and `repo.write` if you push
   checkpoints to the Hub:

   ```bash
   hf auth login
   hf auth whoami
   ```

   Hugging Face Jobs needs a Pro, Team or Enterprise plan with compute billing
   on. A fine-grained token without the Jobs permission gets
   `403 Forbidden ... missing permissions: job.write`.

3. Create a private Storage Bucket for checkpoints and the model cache:

   ```bash
   hf buckets create halo-runs --private
   ```

   Anything you want to keep needs to be saved to your bucket, because the job's container disk is
   deleted when the job exits.

   Personal buckets are public by default. If you want to make an existing one private, run
   `hf buckets settings /halo-runs --private`.

## Hardware flavors and Halo images

Pin a release tag such as `1.3.1` so your jobs are reproducible. The tags Halo
publishes, all of them pullable without a login, are listed in
[Installation](installation.md#2-get-the-image).

| HF Jobs `--flavor` | GPUs and memory | Local storage | Halo image |
| --- | --- | --- | --- |
| `h200` | 1× H200 (141 GB) | 3 TB | `public.ecr.aws/whitecircle/halo:hopper-1.3.1` |
| `h200x2` / `h200x4` / `h200x8` | 2–8× H200 (282–1128 GB) | 6–24 TB | `public.ecr.aws/whitecircle/halo:hopper-1.3.1` |
| `rtx-pro-6000` (`x2`/`x4`/`x8`) | 1–8× RTX PRO 6000 (96–768 GB) | 475 GB–3.8 TB | `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` |

Run `hf jobs hardware` to see current pricing and availability for your
account. In every Halo training image the working directory is `/workspace`,
and `halo`, `hf` and `uv` are on `PATH`.

## SFT from Python

This job runs Qwen3-4B LoRA SFT on one H200, keeps checkpoints in your bucket
and pushes the trained adapter to the Hub:

```python
import os
from huggingface_hub import Volume, get_token, run_job

hf_token = os.environ.get("HF_TOKEN") or get_token()
if not hf_token:
    raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",
    command=[
        "halo",
        "launch",
        "sft",
        "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
        "--",
        "--output_dir=/outputs/qwen3-4b-lora",
        "--push_to_hub=true",
        "--hub_model_id=my-user/qwen3-4b-ultrachat-lora",
        "--report_to=none",
    ],
    flavor="h200",
    timeout="2h",
    name="halo-sft-h200",
    env={
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/outputs/hf",
        "HF_DATASETS_CACHE": "/tmp/hf-datasets",
    },
    secrets={"HF_TOKEN": hf_token},
    volumes=[
        Volume(type="bucket", source="my-user/halo-runs", mount_path="/outputs"),
    ],
)

print(f"Submitted HF Job: {job.id} ({job.url})")
```

This job, like every training job on this page, runs the Halo 1.3.1 in the image at `/workspace`,
not your checkout, so your changes to Halo don't reach it. `halo launch` and `whitehalo launch` run
that copy even if you call them from another directory.

### whitehalo inside a job

To use [whitehalo](whitehalo.md) in the job, for its `--request-json` input or its JSON output, run
it with `uvx whitehalo==1.3.1`. It depends only on `msgspec` and PyYAML, so it does not touch the
image's `torch`. Inside a Halo image it runs Halo directly, not through Docker. If it tries to talk
to a Docker daemon, add `HALO_IN_CONTAINER=1` to the job's environment.

```python
import os
from huggingface_hub import Volume, get_token, run_job

hf_token = os.environ.get("HF_TOKEN") or get_token()
if not hf_token:
    raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",
    command=[
        "uvx",
        "whitehalo==1.3.1",
        "launch",
        "sft",
        "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
        "--",
        "--output_dir=/outputs/qwen3-4b-lora",
        "--push_to_hub=true",
        "--hub_model_id=my-user/qwen3-4b-ultrachat-lora",
        "--report_to=none",
    ],
    flavor="h200",
    timeout="2h",
    name="whitehalo-sft-h200",
    env={
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/outputs/hf",
        "HF_DATASETS_CACHE": "/tmp/hf-datasets",
    },
    secrets={"HF_TOKEN": hf_token},
    volumes=[
        Volume(type="bucket", source="my-user/halo-runs", mount_path="/outputs"),
    ],
)

print(f"Submitted HF Job: {job.id} ({job.url})")
```

## SFT from the CLI

Preview the job spec with `--dry-run`, which submits nothing and costs nothing:

```bash
hf jobs run --dry-run \
  --name halo-sft-h200 \
  --flavor h200 \
  --timeout 2h \
  --secrets HF_TOKEN \
  --secrets WANDB_API_KEY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e HF_DATASETS_CACHE=/tmp/hf-datasets \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
  uvx whitehalo==1.3.1 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --output_dir=/outputs/qwen3-4b-lora \
    --push_to_hub=true \
    --hub_model_id=<YOUR_USER>/qwen3-4b-ultrachat-lora
```

To submit, replace `--dry-run` with `--detach`. `halo launch`, the CLI the
image ships, works in place of `uvx whitehalo==1.3.1 launch`.

```bash
export HF_TOKEN=hf_...
export WANDB_API_KEY=...   # omit --secrets WANDB_API_KEY and add --report_to=none to disable W&B

hf jobs run --detach \
  --name halo-sft-h200 \
  --flavor h200 \
  --timeout 2h \
  --secrets HF_TOKEN \
  --secrets WANDB_API_KEY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e HF_DATASETS_CACHE=/tmp/hf-datasets \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
  uvx whitehalo==1.3.1 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --output_dir=/outputs/qwen3-4b-lora \
    --push_to_hub=true \
    --hub_model_id=<YOUR_USER>/qwen3-4b-ultrachat-lora
```

## Your own config and dataset

You can't set `dataset` on the command line
([Overriding on the command line](configuration.md#overriding-on-the-command-line)), so set it in a
YAML file of your own. Mount the file's directory with `-v ./configs:/configs:ro`. `hf jobs run`
uploads the directory to a bucket and mounts it read-only.

Save `./configs/sft-custom.yaml`:

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
dataset:
  - HuggingFaceH4/ultrachat_200k@train_sft[:2000]
conversation_field: messages
assistant_message_template: "<|im_start|>assistant\n"
test_size: 0.05

use_peft: true
lora_r: 64
lora_alpha: 128
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

per_device_train_batch_size: 4
gradient_accumulation_steps: 4
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 10
max_steps: 50
max_length: 4096
packing: true

output_dir: /outputs/qwen3-4b-custom
eval_strategy: "no"
save_strategy: steps
save_steps: 50
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 4
```

Submit the job:

```bash
hf jobs run --detach \
  --name halo-sft-custom \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e HF_DATASETS_CACHE=/tmp/hf-datasets \
  -v ./configs:/configs:ro \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
  uvx whitehalo==1.3.1 launch sft /configs/sft-custom.yaml
```

A Hub dataset repository mounts read-only the same way, without a copy on the
container's disk: `-v hf://datasets/<org>/<dataset>:/data:ro`.

## Eight H200 GPUs

Pass `--nproc 8`, and Halo starts `torchrun` over all eight GPUs:

```bash
hf jobs run --detach \
  --name halo-sft-h200x8 \
  --flavor h200x8 \
  --timeout 4h \
  --secrets HF_TOKEN \
  --secrets WANDB_API_KEY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e HF_DATASETS_CACHE=/tmp/hf-datasets \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
  uvx whitehalo==1.3.1 launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml --nproc 8 -- \
    --output_dir=/outputs/qwen3-4b-full
```

## RTX PRO 6000

The auto-selected FlashAttention-4 does not run on the RTX PRO 6000, and neither does expert
parallelism, since DeepEP needs NVLink between the GPUs
([Supported hardware](supported-matrix.md#runtime)). Nothing has been validated on this card. Use
the Blackwell image with `--attn_implementation=sdpa`:

```bash
hf jobs run --detach \
  --name halo-sft-rtx6000 \
  --flavor rtx-pro-6000 \
  --timeout 2h \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e HF_DATASETS_CACHE=/tmp/hf-datasets \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.1 -- \
  uvx whitehalo==1.3.1 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --attn_implementation=sdpa \
    --output_dir=/outputs/qwen3-4b-rtx6000 \
    --report_to=none
```

## Online GRPO in a network group

If two jobs are in the same network group (`--network-group`, `--network-alias`), they can reach
each other on any port, so you can run Halo's vLLM rollout server and the GRPO trainer as two
separate jobs next to each other.

The image's entrypoint is `vllm serve`, and its `CMD` holds the default server flags. When you
launch the job, your command replaces both, so you need to start it with `vllm serve` and pass the
server flags that the trainer needs yourself
([Rollout servers](rollout-servers.md#start-a-vllm-server)):

```bash
# 1. Start the pinned vLLM rollout server in network group "halo-grpo"
hf jobs run --detach \
  --name halo-grpo-vllm \
  --flavor h200 \
  --timeout 4h \
  --network-group halo-grpo \
  --network-alias vllm \
  -e VLLM_SERVER_DEV_MODE=1 \
  --secrets HF_TOKEN \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1 -- \
  vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --port 8000 \
    --dtype auto \
    --weight-transfer-config '{"backend":"nccl"}' \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching

# 2. Launch the Halo GRPO trainer in the same network group using a shipped config
hf jobs run --detach \
  --name halo-grpo-trainer \
  --flavor h200x4 \
  --timeout 4h \
  --network-group halo-grpo \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
  bash -lc 'uvx whitehalo==1.3.1 launch grpo/online \
    examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml --nproc 4 -- \
    --vllm_server_host="${HF_NETWORK_GROUP_PREFIX}vllm" \
    --vllm_server_port=8000 \
    --output_dir=/outputs/grpo-online \
    --save_strategy=steps \
    --save_steps=3'
```

## Monitoring and troubleshooting

```bash
hf jobs ls                  # list running and recent jobs
hf jobs logs <job_id>       # stream stdout and stderr
hf jobs stats <job_id>      # live GPU/CPU/RAM utilization
hf jobs inspect <job_id>    # full status and metadata
hf jobs wait <job_id>       # wait for completion
hf jobs cancel <job_id>     # stop a running job
```

- If you want to debug in a shell, register an SSH public key with Hugging Face, pass `--ssh` to
  `hf jobs run`, and then connect with `hf jobs ssh <job_id>`.
- On a smaller flavor, pass `--dataloader_num_workers=0` if your DataLoader workers are crashing
  with `SIGBUS` or `Bus error`.
- If a dataset `map` or `filter` dies with
  `One of the subprocesses has abruptly died during map operation`, check that `HF_DATASETS_CACHE`
  is on the job's own disk, like in the commands above. `load_dataset` renames the folder it created
  in the cache right after it is done writing to it. If a bucket mount is still uploading the files,
  it saves them under the old name, and the map workers can't find them. A job that kept this cache
  on the bucket leaves it in a broken state for the next job, so delete it with
  `hf buckets rm --recursive <YOUR_USER>/halo-runs/hf/datasets/ --include 'hf/datasets/*'`. Keep the
  filter, because an older `hf` without it also deletes paths that only start with that name.
- If the map workers run out of memory instead, lower their number with
  `-e HALO_DATASET_NUM_PROC=<n>` ([Environment variables](environment-variables.md#when-to-set-the-others)).
- `save_strategy: "no"` writes no weights. If you want them saved, use `save_strategy: steps` with
  `save_only_model: true`, `--push_to_hub=true`, or both.

See also [Installation](installation.md), [whitehalo](whitehalo.md),
[The `halo` CLI](cli.md), [Clusters and multi-node](clusters.md) and
[Checkpoints](checkpoints.md).
