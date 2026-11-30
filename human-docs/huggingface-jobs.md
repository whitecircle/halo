# Running Halo on Hugging Face Jobs

Run Halo training jobs directly on **Hugging Face Jobs** (`hf jobs` or
`huggingface_hub.run_job`) using Halo's prebuilt **Amazon ECR Public** container
images (`public.ecr.aws/whitecircle/halo:*`) — no local GPU, no Docker build,
and no manual cluster setup.

## Prerequisites

1. **Install `huggingface_hub >= 1.8.0` (minimum version required for `-v hf://...` and `Volume`):**

   ```bash
   # Install into your Python environment (provides both the Python SDK and the `hf` CLI):
   pip install -U "huggingface_hub>=1.8.0"
   # or with uv:
   uv pip install "huggingface_hub>=1.8.0"

   # CLI-only alternative (isolated tool env; does not expose `huggingface_hub` to local Python scripts):
   uv tool install "huggingface_hub>=1.8.0"
   ```

2. **Authenticate with a token that includes `job.write` (and `repo.write` to push checkpoints):**

   ```bash
   hf auth login
   hf auth whoami
   ```

   Hugging Face Jobs requires a Pro, Team, or Enterprise plan with compute
   billing enabled. Fine-grained tokens without Jobs permissions return
   `403 Forbidden ... missing permissions: job.write`.

3. **Create a private persistent Storage Bucket (recommended):**

   Job container disks are ephemeral and discarded when the job exits. Personal
   buckets default to public visibility, so pass `--private` when storing
   checkpoints or caches (for an existing bucket, switch visibility with
   `hf buckets settings /halo-runs --private`):

   ```bash
   hf buckets create halo-runs --private
   ```

## Matching HF Jobs hardware flavors to Halo images

Halo publishes architecture-specific images (`:hopper-*` for SM90 and
`:blackwell-*` for SM100/SM103) with no floating `:latest` tag. Pin a release
tag such as `1.3.0rc2` for reproducible jobs.

| HF Jobs `--flavor` | GPUs & VRAM | Local storage | Halo image | Notes |
| --- | --- | --- | --- | --- |
| `h200` | 1× H200 (141 GB) | 3 TB | `public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2` | Validated SM90 (FlashAttention-3 + DeepEP) |
| `h200x2` / `h200x4` / `h200x8` | 2–8× H200 (282–1128 GB) | 6–24 TB | `public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2` | Validated multi-GPU SM90 (`--nproc 2/4/8`) |
| `rtx-pro-6000` (`x2`/`x4`/`x8`) | 1–8× RTX PRO 6000 (96–768 GB) | 475 GB–3.8 TB | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2` | Workstation Blackwell SM120 — pass `--attn_implementation=sdpa` |

Run `hf jobs hardware` to see current pricing and availability for your account.
All `public.ecr.aws/whitecircle/halo:*` images are publicly pullable with no
registry login; inside every Halo trainer image, `WORKDIR` is `/workspace` and
`halo`, `hf`, and `uv` are on `PATH`.

## Recipe 1: Python SDK quickstart (`huggingface_hub.run_job`)

Launch Qwen3-4B LoRA SFT on 1× H200 from Python, persist checkpoints to a
Hugging Face Storage Bucket, and push the trained LoRA adapter directly to the
Hub:

```python
import os
from huggingface_hub import Volume, get_token, run_job

hf_token = os.environ.get("HF_TOKEN") or get_token()
if not hf_token:
    raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2",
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
    },
    secrets={"HF_TOKEN": hf_token},
    volumes=[
        Volume(type="bucket", source="my-user/halo-runs", mount_path="/outputs"),
    ],
)

print(f"Submitted HF Job: {job.id} ({job.url})")
```

### Using the `whitehalo` CLI inside a Job

If you want `whitehalo`'s strict `--request-json`, structured JSON output, or
typed `InlineConfig` staging inside the container, invoke
`uvx whitehalo==1.3.0rc2` (zero `torch` reinstall; installs from PyPI in ~0.1s,
auto-detects that it is already inside a Halo container, and runs directly
without Docker):

```python
import os
from huggingface_hub import Volume, get_token, run_job

hf_token = os.environ.get("HF_TOKEN") or get_token()
if not hf_token:
    raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2",
    command=[
        "uvx",
        "whitehalo==1.3.0rc2",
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
    },
    secrets={"HF_TOKEN": hf_token},
    volumes=[
        Volume(type="bucket", source="my-user/halo-runs", mount_path="/outputs"),
    ],
)

print(f"Submitted HF Job: {job.id} ({job.url})")
```

## Recipe 2: CLI quickstart (`hf jobs run`)

Preview the resolved Job spec first with `--dry-run` (free, does not submit):

```bash
hf jobs run --dry-run \
  --name halo-sft-h200 \
  --flavor h200 \
  --timeout 2h \
  --secrets HF_TOKEN \
  --secrets WANDB_API_KEY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 -- \
  uvx whitehalo==1.3.0rc2 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --output_dir=/outputs/qwen3-4b-lora \
    --push_to_hub=true \
    --hub_model_id=<YOUR_USER>/qwen3-4b-ultrachat-lora
```

Remove `--dry-run` and pass `--detach` to submit (you can also replace
`uvx whitehalo==1.3.0rc2 launch` with `halo launch` to use the baked-in CLI directly):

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
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 -- \
  uvx whitehalo==1.3.0rc2 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --output_dir=/outputs/qwen3-4b-lora \
    --push_to_hub=true \
    --hub_model_id=<YOUR_USER>/qwen3-4b-ultrachat-lora
```

## Recipe 3: Custom YAML config and dataset

Halo's config parser refuses `--dataset=...` as a CLI override because `dataset`
accepts `str | list[str]`. Put `dataset` in a local YAML file and mount your
config directory with `-v ./configs:/configs:ro` (`hf jobs run` automatically
syncs local directories to a bucket and mounts them read-only).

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
  -v ./configs:/configs:ro \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 -- \
  uvx whitehalo==1.3.0rc2 launch sft /configs/sft-custom.yaml
```

You can also mount a Hub dataset repository read-only without copying it into
container storage: `-v hf://datasets/<org>/<dataset>:/data:ro`.

## Recipe 4: Multi-GPU training (8× H200)

Pass `--nproc 8` so Halo invokes `torchrun` across all eight GPUs:

```bash
hf jobs run --detach \
  --name halo-sft-h200x8 \
  --flavor h200x8 \
  --timeout 4h \
  --secrets HF_TOKEN \
  --secrets WANDB_API_KEY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 -- \
  uvx whitehalo==1.3.0rc2 launch sft examples/sft/qwen3/qwen3-4b-ultrachat.yaml --nproc 8 -- \
    --output_dir=/outputs/qwen3-4b-full
```

## Recipe 5: Workstation Blackwell (`rtx-pro-6000`)

RTX PRO 6000 (96 GB) is workstation Blackwell (SM120), which lacks datacenter
SM100 `tcgen05` / FlashAttention-4 kernels. Use the Blackwell image with
`--attn_implementation=sdpa`:

```bash
hf jobs run --detach \
  --name halo-sft-rtx6000 \
  --flavor rtx-pro-6000 \
  --timeout 2h \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -v hf://buckets/<YOUR_USER>/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2 -- \
  uvx whitehalo==1.3.0rc2 launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --attn_implementation=sdpa \
    --output_dir=/outputs/qwen3-4b-rtx6000 \
    --report_to=none
```

## Recipe 6: Online GRPO with Network Groups

HF Jobs network groups (`--network-group` and `--network-alias`) let Halo's
vLLM rollout server and GRPO trainer run as sibling GPU jobs reachable over any
port. Because HF Jobs executes the command directly (bypassing the image's
default `CMD`), pass Halo's rollout server flags (`--weight-transfer-config`,
`--return-tokens-as-token-ids`, `--logprobs-mode processed_logprobs`) explicitly
and invoke `vllm serve` (the vLLM base image does not provide a bare `python`
binary):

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
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0rc2 -- \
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
  public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 -- \
  bash -lc 'uvx whitehalo==1.3.0rc2 launch grpo/online \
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

- **Interactive debugging:** pass `--ssh` on `hf jobs run` (after registering an
  SSH public key on Hugging Face) and connect via `hf jobs ssh <job_id>`.
- **Shared memory:** if a smaller flavor triggers DataLoader `SIGBUS` / `Bus error`
  crashes, pass `--dataloader_num_workers=0` as a Halo override.
- **Checkpoints:** setting `save_strategy: "no"` writes no weights; use
  `save_strategy: steps` with `save_only_model: true` and/or `--push_to_hub=true`.
- **Related docs:** [Installation](installation.md), [The `whitehalo` launcher & SDK](whitehalo.md),
  [The `halo` CLI](cli.md), [Clusters and Multi-Node](clusters.md),
  [Checkpoints](checkpoints.md).
