# Running Halo on Daytona

With `--halo-rollout-backend daytona`, the code that environmental GRPO's policy writes runs in
[Daytona sandboxes](https://www.daytona.io/docs/en/sandboxes/) instead of on your training host. You
can also run training itself in a Daytona GPU sandbox using Halo's prebuilt image. The training
recipe below uses one machine of up to 8 GPUs.

## Environmental GRPO with Daytona sandboxes

The trainer and rollout servers stay on your 8-GPU host, but each test run and each submission grade
gets its own sandbox. The sandboxes are created by Daytona, their network is blocked, and each one
is deleted when its call ends.

The policy's programs can't read your host's files or the secrets in `.env`, which the default
`local` sandbox exposes.

The recipe below trains Qwen3.6-35B-A3B on code contests with LoRA at EP4. Read
[Before a GRPO run](cookbooks/README.md#before-a-grpo-run) first, because the `dataset` in the
recipe is a placeholder, and the judge reward needs `OPENROUTER_API_KEY`.

1. Add the keys to the `.env` file in the repo root, which the training container reads with
   `--env-file .env`. The recipe logs to W&B:

   ```bash
   DAYTONA_API_KEY=dtn_...
   OPENROUTER_API_KEY=sk-or-...
   WANDB_API_KEY=...
   ```

2. Start two vLLM servers on GPUs 4–7, from a host shell set up as in
   [Serve from the host](cookbooks/README.md#serve-from-the-host):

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

3. In the training container, copy the recipe:

   ```bash
   cp examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-lora-ep4.yaml qwen3.6-grpo.yaml
   ```

   Set its `dataset`, then launch the trainer on GPUs 0–3:

   ```bash
   CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
     halo launch grpo/environmental qwen3.6-grpo.yaml -n 4 \
     --halo-rollout-backend daytona \
     --output_dir=/data/checkpoints/qwen3.6-35b-a3b-grpo-daytona
   ```

The size of the run has to fit your Daytona quota. `max_concurrent_rollouts: 50` limits the number
of episodes that can be in flight for a round on each of the recipe's four ranks, so a round of eval
runs 200 episodes at once. Prefetch rolls out the next training round at the same time, which is 24
episodes per rank (`gradient_accumulation_steps: 24`), so up to 296 episodes can be running
concurrently, each using at most one sandbox at a time.

Each sandbox is the default `daytona-medium`, 2 vCPUs and 4 GiB, so running 296 sandboxes at once
needs 592 vCPUs and 1,184 GiB. If you go over your quota, a create fails and its episode is voided.

If your quota is smaller than that, you can either raise it or lower `max_concurrent_rollouts` and
`eval_rollout_batch_size` together, since the trainer refuses an eval round that is larger than the cap.

If the cap is lower than the number of Ray actors per rank, it is raised to that number. The recipe sets
`rollout_actor_budget: 128`, which gives each of the four ranks 32 actors. To get a cap below 32, you need to
lower the budget as well.

To change the snapshot or the timeouts, set `sandbox_backend: daytona` and `sandbox_options` under
`environment_kwargs`
([Daytona Sandboxes](../agent-docs/training-methods/async-grpo/environments/sandbox.md#daytona-sandboxes) ↗).

## Training in a GPU sandbox

Halo's images work with Daytona's `B300`, `B200`, `H200` and `H100` GPU types. The driver below
creates the sandbox with `auto_delete_interval=0`, which Daytona requires for GPU sandboxes, so
stopping the sandbox deletes it and its disk. Write checkpoints to a Daytona volume or push them to
the Hub.

Use `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` for B300 and B200 and
`public.ecr.aws/whitecircle/halo:hopper-1.3.1` for H200 and H100.

### SFT Qwen3-4B on 8× B300

This recipe fine-tunes Qwen3-4B on UltraChat on one 8× B300 sandbox and pushes
the model to the Hub. You need `DAYTONA_API_KEY` and an `HF_TOKEN` with write
access.

1. Save the training config as `qwen3-4b-daytona.yaml`. This is the shipped
   `examples/sft/qwen3/qwen3-4b-ultrachat.yaml` with its output on the volume, a push to the Hub and
   no W&B logging:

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

2. Save the driver as `train_halo_daytona.py`. It creates the volume and the sandbox, uploads the
   config, trains, prints the log every minute and deletes the sandbox at the end. On its first run
   it starts by building the snapshot:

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
   GPUS = 8
   SNAPSHOT = f"halo-blackwell-1.3.1-{GPUS}xb300"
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

The run pushes the model to the Hub under the config's `hub_model_id`. Its checkpoints and
`logs/qwen3-4b-daytona.log` are written to the `halo-runs` volume.

- Use the `hopper-1.3.1` image and the matching `GpuType` on an H100 or H200. Lower `GPUS` if you
  want fewer GPUs. The snapshot name includes the size, so each size gets its own snapshot.
- The Hub cache and `TMPDIR` are put on the sandbox's own disk, because the volume is a FUSE mount
  over object storage and too slow for either.
- Daytona decides the size of `/dev/shm`, and you can't pass `--shm-size`. The first `exec` prints
  the size because NCCL between 8 GPUs fails with 64 MB.
- To read a checkpoint from the volume, mount it in a small CPU sandbox and call
  `sandbox.fs.download_file(...)`.

### Limits

- **One machine.** The recipe runs in a single sandbox, so use
  [Clusters and multi-node](clusters.md) or [Modal](modal.md#multi-node-training) for more than 8
  GPUs.
- **No GRPO trainer in a sandbox.** Online and environmental GRPO need a rollout server running in
  its own container, next to the trainer, and a sandbox only runs one container. Follow
  [Environmental GRPO with Daytona sandboxes](#environmental-grpo-with-daytona-sandboxes) to run the
  trainer on your own GPUs.

See also [Installation](installation.md), [Rollout servers](rollout-servers.md)
and [Checkpoints](checkpoints.md).
