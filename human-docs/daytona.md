# Running Halo on Daytona

`--halo-rollout-backend daytona` runs the code that environmental GRPO's policy
writes in [Daytona sandboxes](https://www.daytona.io/docs/en/sandboxes/) instead of
on your training host. A Daytona GPU sandbox can also run training itself from Halo's
prebuilt image; the recipe below uses one machine of up to 8 GPUs.

## Environmental GRPO with Daytona sandboxes

The trainer and the rollout servers stay on your 8-GPU host. Each test run
and each submission grade gets its own Daytona sandbox, with its network
blocked, deleted when the call ends. The policy's programs can't read your
host's files or `.env` secrets, which the default `local` sandbox exposes.

This example trains Qwen3.6-35B-A3B on code contests with LoRA at EP4. Read
[Before a GRPO run](cookbooks/README.md#before-a-grpo-run) first: the recipe's
`dataset` is a placeholder, and its judge reward needs `OPENROUTER_API_KEY`.

1. Add the keys to the repo-root `.env`, which the training container reads
   through `--env-file .env`. The recipe logs to W&B:

   ```bash
   DAYTONA_API_KEY=dtn_...
   OPENROUTER_API_KEY=sk-or-...
   WANDB_API_KEY=...
   ```

2. From a host shell set up as in
   [Serve from the host](cookbooks/README.md#serve-from-the-host), start two
   vLLM servers on GPUs 4–7:

   ```bash
   export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1
   export VLLM_MODEL=Qwen/Qwen3.6-35B-A3B
   export VLLM_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
   export VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3
   VLLM_CUDA_DEVICES=4,5 VLLM_TP=2 VLLM_PORT=8000 \
     docker compose -p qwen36-rollout-0 -f docker-compose.vllm.yml up -d vllm-server
   VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 VLLM_PORT=8001 \
     docker compose -p qwen36-rollout-1 -f docker-compose.vllm.yml up -d vllm-server
   ```

3. In the training container, copy the recipe, set its `dataset`, and launch
   the trainer on GPUs 0–3:

   ```bash
   cp examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-lora-ep4.yaml qwen3.6-grpo.yaml
   CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
     halo launch grpo/environmental qwen3.6-grpo.yaml -n 4 \
     --halo-rollout-backend daytona \
     --output_dir=/data/checkpoints/qwen3.6-35b-a3b-grpo-daytona
   ```

Size the run to your Daytona quota. `max_concurrent_rollouts: 50` caps a
round's episodes in flight on each of the recipe's four ranks, so an eval round
runs 200 at once. Prefetch rolls out the next training round beside it, 24
episodes a rank (`gradient_accumulation_steps: 24`), so up to 296 episodes run
at once, each using at most one sandbox at a time. Each sandbox has the default
`daytona-medium` size of 2 vCPUs and 4 GiB, so 296 sandboxes need 592 vCPUs and
1,184 GiB. Past the quota, a create fails and its episode is voided.

If your quota is smaller, raise it, or lower `max_concurrent_rollouts` together
with `eval_rollout_batch_size`, since the trainer refuses an eval round larger
than the cap. A cap below a rank's Ray actor count is raised to that count. The
recipe's `rollout_actor_budget: 128` gives each of the four ranks 32 actors, so
for a cap under 32 lower the budget too.

To change the snapshot or the timeouts, set `sandbox_backend: daytona` and
`sandbox_options` under `environment_kwargs`
([Daytona Sandboxes](../agent-docs/training-methods/async-grpo/environments/sandbox.md#daytona-sandboxes) ↗).

## Training in a GPU sandbox

Halo's images cover Daytona's `B300`, `B200`, `H200` and `H100` GPU types. The
driver below creates the sandbox with `auto_delete_interval=0`, which Daytona
asks of a GPU sandbox, so stopping it deletes it and its disk: write checkpoints
to a Daytona volume or push them to the Hub.

Use `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` for B300 and B200 and
`public.ecr.aws/whitecircle/halo:hopper-1.3.1` for H200 and H100.

### SFT Qwen3-4B on 8× B300

This recipe fine-tunes Qwen3-4B on UltraChat on one 8× B300 sandbox and pushes
the model to the Hub. You need `DAYTONA_API_KEY` and an `HF_TOKEN` with write
access.

1. Save the training config as `qwen3-4b-daytona.yaml`. It is the shipped
   `examples/sft/qwen3/qwen3-4b-ultrachat.yaml` with its output on the volume,
   a push to the Hub and no W&B logging:

   ```yaml
   model_name_or_path: Qwen/Qwen3-4B-Instruct-2507

   dataset:
   - HuggingFaceH4/ultrachat_200k@train_sft
   conversation_field: messages
   assistant_message_template: "<|im_start|>assistant\n"
   test_size: 0.01

   per_device_train_batch_size: 2
   per_device_eval_batch_size: 2
   num_train_epochs: 1.0
   gradient_accumulation_steps: 8
   learning_rate: 2.0e-05
   lr_scheduler_type: cosine
   warmup_steps: 32
   max_length: 4096
   packing: true
   gradient_checkpointing: false

   output_dir: /mnt/halo/checkpoints/qwen3-4b-ultrachat
   eval_strategy: steps
   eval_steps: 500
   save_total_limit: 3
   save_only_model: true
   push_to_hub: true
   hub_model_id: <your-user>/qwen3-4b-ultrachat

   logging_steps: 1
   report_to: none
   dataloader_num_workers: 4
   ```

2. Save the driver as `train_halo_daytona.py`. It builds the snapshot on its
   first run, creates the volume and the sandbox, uploads the config, trains,
   prints the log every minute and deletes the sandbox at the end:

   ```python
   import contextlib
   import os
   import sys
   import time
   import uuid
   from pathlib import Path

   from daytona import Daytona, DaytonaNotFoundError
   from daytona.v0 import (
       CreateSandboxFromSnapshotParams,
       CreateSnapshotParams,
       GpuType,
       Resources,
       SessionExecuteRequest,
       VolumeMount,
   )

   IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
   SNAPSHOT = "halo-blackwell-1.3.1-8xb300"
   GPUS = 8
   CONFIG = Path(sys.argv[1])
   RUN = CONFIG.stem

   daytona = Daytona()

   # The snapshot holds the image and the sandbox size, so only the first run pulls the image.
   try:
       daytona.v0.snapshot.get(SNAPSHOT)
   except DaytonaNotFoundError:
       daytona.v0.snapshot.create(
           CreateSnapshotParams(
               name=SNAPSHOT,
               image=IMAGE,
               resources=Resources(cpu=16 * GPUS, memory=192 * GPUS, disk=512 * GPUS, gpu=GPUS, gpu_type=GpuType.B300),
           ),
           on_logs=print,
       )

   volume = daytona.v0.volume.get("halo-runs", create=True)
   while volume.state != "ready":
       time.sleep(1)
       volume = daytona.v0.volume.get("halo-runs")

   name = f"halo-{RUN}-{uuid.uuid4().hex[:8]}"
   params = CreateSandboxFromSnapshotParams(
       name=name,
       snapshot=SNAPSHOT,
       auto_stop_interval=0,    # an auto-stop deletes a GPU sandbox, training included
       auto_delete_interval=0,  # required for GPU sandboxes
       ttl_minutes=12 * 60,     # caps the cost of a sandbox you forget
       env_vars={
           "HF_TOKEN": os.environ["HF_TOKEN"],
           "PYTHONPATH": "/workspace",
           "HF_HOME": "/root/halo/hf",
           "HF_DATASETS_CACHE": "/root/halo/hf/datasets",
           "TMPDIR": "/root/halo/tmp",
           "HALO_DATA_ROOT": "/root/halo",
       },
       volumes=[VolumeMount(volume_id=volume.id, mount_path="/mnt/halo")],
   )
   try:
       sandbox = daytona.v0.create(params, timeout=0)  # waits for free GPU capacity
   except BaseException:
       with contextlib.suppress(DaytonaNotFoundError):  # create may have failed before the sandbox existed
           daytona.v0.get(name).delete()
       raise

   log = f"/mnt/halo/logs/{RUN}.log"
   try:
       print(sandbox.process.exec("nvidia-smi -L && df -h /dev/shm").result)
       sandbox.process.exec("mkdir -p /root/halo/hf/datasets /root/halo/tmp /root/halo/configs /mnt/halo/logs")
       sandbox.fs.upload_file(CONFIG.read_bytes(), f"/root/halo/configs/{CONFIG.name}")

       sandbox.process.create_session("train")
       command = sandbox.process.execute_session_command(
           "train",
           SessionExecuteRequest(
               command=f"cd /workspace && halo launch sft /root/halo/configs/{CONFIG.name} -n {GPUS} > {log} 2>&1",
               run_async=True,
           ),
       )
       while (exit_code := sandbox.process.get_session_command("train", command.cmd_id).exit_code) is None:
           time.sleep(60)
           print(sandbox.process.exec(f"tail -n 3 {log}").result)
   finally:
       sandbox.delete()
   sys.exit(exit_code)
   ```

3. Run it from your machine:

   ```bash
   pip install "daytona[v0-sdk]>=2,<3"
   export DAYTONA_API_KEY=dtn_... HF_TOKEN=hf_...
   python train_halo_daytona.py qwen3-4b-daytona.yaml
   ```

The config pushes the model to the Hub under `hub_model_id`, and the run writes
its checkpoints and `logs/qwen3-4b-daytona.log` to the `halo-runs` volume.

- For H100 or H200, use the `hopper-1.3.1` image and that `GpuType`. For fewer
  GPUs, lower `GPUS`. The snapshot name carries the size, so each size gets its
  own snapshot.
- The Hub cache and `TMPDIR` go on the sandbox disk. The volume is a FUSE mount
  over object storage and is too slow for them.
- Daytona sizes `/dev/shm`, and you can't pass `--shm-size`. The first `exec`
  prints its size: NCCL between 8 GPUs fails on 64 MB.
- To read a checkpoint from the volume, mount it in a small CPU sandbox and call
  `sandbox.fs.download_file(...)`.

### Limits

- **One machine.** The recipe runs in one sandbox. For more than 8 GPUs, use
  [Clusters and multi-node](clusters.md) or [Modal](modal.md#multi-node-training).
- **No GRPO trainer in a sandbox.** Online and environmental GRPO need a rollout
  server in its own container next to the trainer, and a sandbox runs only
  one container. Run the trainer on your own GPUs as in
  [Environmental GRPO with Daytona sandboxes](#environmental-grpo-with-daytona-sandboxes).

See also [Installation](installation.md), [Rollout servers](rollout-servers.md)
and [Checkpoints](checkpoints.md).
