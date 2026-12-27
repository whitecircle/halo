# Troubleshooting

This page covers the most common things that go wrong and how to fix them. For the full list of
symptoms and causes, see [Troubleshooting](../agent-docs/reference/troubleshooting.md) ↗ in the
reference.

## First things to check

- Make sure you're in the right Docker image: `halo:blackwell` for B200/B300, `halo:hopper` for
  H100/H200. The host has no usable Python, so an import error for `flash_attn` or `deep_ep` almost
  always means you're in the wrong image.
- Make sure the container was started with `--gpus all` and `--env-file .env`. Halo never loads
  `.env` itself, so if you start the container by hand you need to pass the flag. The GPU `make`
  targets (`train`, `test-gpu-*`) and the compose `training` service pass it for you. If `HF_TOKEN`
  or `WANDB_API_KEY` is unset inside the container, check that flag first.
- Check that the disk holding your caches has space. Run `df -h` on wherever `HF_HOME`,
  `HF_DATASETS_CACHE`, `TMPDIR` and `HALO_DATA_ROOT` resolve.

## Single-node

| Symptom | Cause → fix |
| --- | --- |
| CUDA out of memory | Try these in order: `gradient_checkpointing: true`, a smaller `per_device_train_batch_size` or `max_length`, then sharding (TP for dense, EP or ETP for MoE) or LoRA/QLoRA. |
| CUDA out of memory while a dense model loads under plain FSDP2 or DDP | Every GPU loads the whole model before it is sharded, so the model must fit on one GPU. Use TP ([Parallelism](parallelism.md)). |
| Config rejected at startup (`must divide`, `not supported`, …) | The validator refuses shapes that would hang or crash during the run. The message names the rule. See [Parallelism](parallelism.md) for valid shapes. |
| `expert_parallel_size=N on a single M-GPU NVLink domain forms K concurrent >2-rank DeepEP dispatch groups` | EP between 2 and the NVLink domain size on a single-domain job. Use `ep_size=2`, `ep_size` = the domain size, or `ep4 + etp2` for a 4-way split on 8 GPUs. `ep4 + tp2` is rejected the same way. |
| Missing dataset column | Each method reads fixed columns ([Datasets](data.md)). When you mix sources, only their common columns are kept. |
| Host RAM spike or OOM while loading the model | By default half the node's ranks load at once, capped at 4. Set `max_concurrent_loading: 1`. |
| Loss degrades only past ~2048 tokens | Halo pins fp32 matmuls to full precision at model load, because TF32 rounding corrupts long-context RoPE in remote-code models that compute it with a matmul. You see this only after setting `HALO_FP32_MATMUL_PRECISION` to `high` or `medium`. Unset it. |
| Garbage output or an index crash right after dataset mapping | The map's output depends on a value the cache fingerprint cannot hash. Grep the log for `Dataset-map cache fingerprint` and clear `HF_DATASETS_CACHE`. |
| `Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg` at the first step on H100 or H200 | Qwen3.5, Qwen3.6, Qwen3-Next, Qwen3.8-Flash-Next, Qwen4-35B-A3B and Ring-mini-linear-2.0 can hit this on the Hopper image. The image's Triton 3.6 builds one backward kernel of their linear-attention layers wrong on Hopper, so the kernel library refuses it. Halo's loaders replace it with a slower plain-PyTorch version, so if you see this error, the model was loaded outside them or `FLA_DISABLE_BACKEND_DISPATCH` is set. Load through Halo and unset it ([details](../agent-docs/reference/troubleshooting.md#symptom--cause--fix) ↗). |
| Zaya raises when gradient checkpointing is on | Zaya can't train with it, because the recompute faults in cuDNN. Set `gradient_checkpointing: false`. |
| `None of the inputs have requires_grad=True. Gradients will be None` on an image batch | A frozen vision tower under reentrant checkpointing, or its blocks before the first trained one, will trigger this warning from torch because there is nothing to train. Ignore it. Blocks with adapters or trained parameters do not trigger it, and they do take their gradient. |
| `This rank's batch holds no image while the vision tower trains under data parallelism` | A text row's gradient reductions cannot pair with an image rank's, so the step would hang. This happens under `accelerate launch`, or with a frozen embedding, a trained tower and gradient checkpointing off. Launch with `torchrun`, turn checkpointing on, train the embedding, or drop the text-only rows. A fine-tune can set `freeze_vision_tower: true`; with LoRA, keep `lora_target_modules` off the tower. |
| `packing=True … is refused for model_type=…` (or `padding_free …`) at startup | The rows would mix their documents with no sign in the loss. If the message names `attn_implementation`, use a flash backend. Otherwise turn the option off, or set `allow_cross_document_linear_attention: true` where the message offers it ([Attention backends](supported-matrix.md#attention-backends)). |
| `Optimizer step N: the global gradient norm is nan; the update is skipped` | One step produced NaN or inf gradients, so Halo skipped that step's update and the run continued. If this happens more than `max_consecutive_nonfinite_steps` times in a row, though, the run is stopped. Check the batches from those steps, or the model's numerics, and then resume from the last checkpoint. |
| `moe_backend='mok' needs the mok package` or `moe_backend='mok' runs on SM103 (B300) only` at model load | The Mixture-of-Kittens kernels are not in the published images of 1.3.1 and earlier, and the image builds them for B300 only ([Installation](installation.md#2-get-the-image)). Run the Blackwell image of 1.3.2 or later on B300, or set `moe_backend: deepep`. |
| `fp32 training is not supported under Expert Parallelism` at model load | `bf16: false` without `fp16` trains in fp32, which DeepEP can't handle because its buffer is sized for 2-byte tokens. Train in bf16, or keep fp32 masters with `fp32_non_ep_params` or `fp32_experts` (Gemma 4 refuses `fp32_non_ep_params` under EP). |
| A write error mid-run | A cache or output landed on the small root filesystem. Recheck the four cache variables. |
| `Resume checkpoint(s) … are incomplete on at least one node` | The save stopped partway, so `trainer_state.json`, which is written last, is missing. Resume from an earlier checkpoint or remove the incomplete one ([Checkpoints](checkpoints.md#resume)). |
| `optimizer_meta.pt is missing beside the per-rank optimizer shards` (or `is unreadable`) at resume | This is the optimizer half of an interrupted save. Either use an earlier checkpoint to resume from, or set `allow_optimizer_warm_restart: true` to continue from the weights with fresh optimizer moments. |

## Multi-node and clusters

| Symptom | Cause → fix |
| --- | --- |
| Nodes never join, or the rendezvous times out | The torchrun arguments differ between the nodes, a node started late, the master address is not routable on the fabric (you get a TCPStore connect timeout that names the host and port), or a stale process is holding the port (`pkill -f torchrun`). |
| Hang at step 0, then a watchdog timeout | A rank never reached a collective. Dump the stack of every rank ([below](#getting-eyes-on-a-hung-run), once per node) and look for the rank that is in a different place than its peers (the data loader, another branch). A collective does not block the CPU, so the stack of a rank waiting for one shows the first line that needed a result from the GPU, which can be later than the collective that is stuck. If every rank is waiting, use PyTorch's flight recorder to find the collective that they disagree on ([Debugging](../agent-docs/reference/debugging.md#4-diagnosing-multi-node-hangs) ↗). |
| Watchdog timeout during a large gathered checkpoint save | Slow work outlasted the watchdog. Raise `DIST_NCCL_TIMEOUT_MINUTES` (default 30). It is the only watchdog setting, and a config's `ddp_timeout` is refused. |
| A rank waits hours, then aborts during a download, a dataset map or pack, or a queued model load | The rank going first outlasted `DIST_STORE_TIMEOUT_HOURS` (default 4). Raise it. |
| `Output filesystem is declared SHARED but …`, `Input filesystem …` (or `… declared PER-NODE …`) at startup | The filesystem flag doesn't match how `output_dir` (Output) or the HF caches (Input) are mounted. Set `DIST_OUTPUT_SHARED_FILESYSTEM` or `DIST_INPUT_SHARED_FILESYSTEM` (or the `DIST_SHARED_FILESYSTEM` umbrella) to `1` for a shared FS or `0` for per-node disks, or move the directory the message names. On NFS whose attribute cache outlasts the probe, raise `DIST_FS_PROBE_TIMEOUT_SECONDS`. |
| `OSError: [Errno 116] Stale file handle` while loading a model or dataset cache | A cross-node read-after-write on NFS/EFS. Set `DIST_INPUT_SHARED_FILESYSTEM=0` and keep the output side shared ([Clusters](clusters.md#storage)). |
| `Resolving the checkpoint '<path>' failed on K of N rank(s)`, or `The checkpoint '<repo>' each rank resolved differs across ranks` | Some nodes can't see the model source, or they have different commits in their Hub caches. Put the checkpoint or `HF_HOME` on a shared mount, or set `DIST_INPUT_SHARED_FILESYSTEM=0`. Either way, pin `model_revision` to one commit. |
| `Dataset <path>: the ranks … that must hold the same rows loaded different ones`, or `The shard index of <path> differs across ranks` | Nodes read different copies of the dataset. Re-sync or delete the stale copy (`$HALO_DATA_ROOT/s3_datasets/<md5>` for an S3 source) and relaunch. |
| `Each pipeline stage owns N ranks … not a multiple of the NVLink domain`, or a stage left with a single rank | A stage needs whole domains and at least two ranks, so PP needs at least two nodes ([Parallelism](parallelism.md#pipeline-parallelism)). |
| `does not support Pipeline Parallelism (PP)`, or a PP refusal naming a model, a LoRA or an option | That trainer, family or option has no PP path ([what PP refuses](parallelism.md#pipeline-parallelism)). Drop it, or train without PP. |
| Slow cross-node traffic on AWS | EFA needs its own environment ([Clusters](clusters.md#network-fabric)). The same variables slow down an InfiniBand cluster if left set. |
| `Xid 145` NVLink messages flood dmesg | This is usually just normal FEC churn. The `halo run nvlink-health` command exits non-zero on hard errors, a link that's down, or a GPU that has fewer active links than its peers. It also fails if it finds no links, which can mean that all links are inactive or that the host has no NVLink. If the check passes, a high volume of `Xid 145` messages alone doesn't indicate a fault. |

## RL runs (vLLM / SGLang)

Server setup is in [Rollout Servers](rollout-servers.md), which also covers
tool parsers, reasoning caps and port binding.

| Symptom | Cause → fix |
| --- | --- |
| The weight-sync group never forms | Start both containers with `network_mode: host`, because a bridge network would hide the ports that the server dials back on. Under SGLang, serve from the image that this repo's `Dockerfile.sglang` builds. |
| `vLLM server … runs vLLM …; this client speaks the weight-transfer protocol of vLLM >= 0.32.0` | The server is older than the trainer's weight-sync client. Serve from this release's vLLM image ([Rollout Servers](rollout-servers.md)). |
| Trainer exits at start with `Errno 98` on the weight-sync port | The default port `51216` (and one more per extra server) is in the ephemeral range of Linux. Either reserve it in `net.ipv4.ip_local_reserved_ports`, or set `rollout_group_port` (`vllm_group_port` under online GRPO) to a port outside `32768–60999`. |
| Weight sync hangs at the first collective after the group formed | The containers are using different NCCL transports or fabric builds. Serve from Halo's images, with the same fabric setup on both ends, and check the transport ([Rollout Servers](rollout-servers.md#across-nodes)). |
| Rewards look fine but the policy degrades | Watch `sampling/logratio_mean` ([Monitoring](monitoring.md#rl-health)): a steady negative drift means a broken sync or a drifting KL-free run. |
| Rollouts much slower in the run than on the server alone | The vLLM engine core is a single CPU thread. The trainer and the sandboxes compete for it when they share its cores, so give each server its own cores with `--cpuset-cpus` and run one engine per GPU. |
| Startup rejection under `rollout_backend: sglang` | Look at the [Supported Matrix](supported-matrix.md#rollout-engines) to see whether your model family is supported for weight sync on this engine. `rollout_max_thinking_tokens` and `carry_reasoning` only work on vLLM. Drop the knob that the message names, or use `rollout_backend: vllm` if the matrix lists your family under vLLM. |
| `ncclP2pImportShareableBuffer ... invalid argument` in the SGLang log on the first update | The two containers have different cuMem settings. Set `NCCL_CUMEM_ENABLE=1` on the server (the image and compose file both default to this) and restart the server, since it holds a half-written model. |
| `… cannot serve this run: it serves no tool parser …` at startup, with `could not detect tool-call parser from chat template` in the SGLang log | The default `auto` turned the parser off on this template (the Qwen3 2507 releases, Ling-mini-2.0). Set `SGLANG_TOOL_PARSER=qwen25` for Qwen3, `hermes` for Ling ([Rollout Servers](rollout-servers.md#sglang-instead)). |
| `… cannot serve this run: routing_replay: rollout needs the routed experts …` | Start the server with `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1`. `--enable-torch-compile` on SGLang is refused with it too, since it returns corrupt rows. |
| `… does not support weight sync …` right after launch | No engine takes a full-weight push for this family. For Inkling-2-Small and Inkling-2-Mini, use environmental GRPO on vLLM with `rollout_adapter_sync: true` ([Rollout Servers](rollout-servers.md#what-weight-sync-does)). Mini takes attention adapters only. For families without [adapter sync](supported-matrix.md#rollout-engines), use [Offline GRPO](training-methods/offline-grpo.md). |
| Rollout server restarts forever with `VLLM_ENABLE_R3` or `SGLANG_ENABLE_R3` set | Routed-experts capture is MoE-only. The engine exits on a dense model, and the compose `restart` policy loops it, so unset the variable for a dense model. |
| SGLang exits at start with "Unsupported head dimensions" | Use the Triton attention backend for GLM-4 MoE Lite on Blackwell. Pass `--attention-backend triton` to the server, or set `SGLANG_ATTENTION_BACKEND=triton` for compose. |
| `GENERATION is paused or wedged` at startup | A previous trainer died while it was attached to the engine. Lift the pause with `POST /resume` (vLLM) or `/continue_generation` (SGLang). If that trainer's sync had already started sending, restart the container instead. |
| "Excluded N of M `lora_target_modules` matches from PEFT injection" at startup | This is expected. Those modules have no stock LoRA fit (a Gemma 4 vision-tower projection wrapper, DeepSeek-V4's grouped `o_a_proj`), while everything else is adapted. |
| `a vLLM reasoning cap can be enforced but the importance-sampling correction is off` | Turn `train_on_sampled_tokens` and `vllm_importance_sampling_correction` back on. |
| `consecutive steps produced no valid episode anywhere in the world` | The run stops after two steps in a row with nothing to train on. The end of the message tells you why. If it says `reward term 'audit' scored nothing`, the judge is down, so fix `OPENROUTER_API_KEY` or the provider and then resume the run. A rollout error there points at the server or the sandbox. |
| A `bubblewrap` sandbox fails to start (`Can't mount proc on /newroot/proc`, `loopback: Failed RTM_NEWADDR`) | The container lacks the rights the sandbox needs ([Async GRPO](training-methods/async-grpo-environments.md#the-environments) lists them). |
| `pthread_create failed: Resource temporarily unavailable` from the raylet as an environment run starts, then a rank stuck in `ray.init` | When the first trainer rank connects to a Ray that `ray start` launched, that Ray starts one idle worker per CPU it counts, each with about 50 threads. On a many-core host, this can use up the container's thread limit. Export `RAY_prestart_worker_first_driver=0` in the shell that runs `ray start`. A Ray that is already running does not read the trainer's export, and a Ray that Halo starts itself runs without those workers ([Async GRPO](training-methods/async-grpo-environments.md#the-environments)). The pool's actors are also Ray workers. If they alone reach the limit, raise the container's process limit (`pids.max` of its cgroup and of every cgroup above it) or lower `rollout_actor_budget`. |

## Getting eyes on a hung run

Attach from a second shell in the same container:

```bash
halo run py-spy-diag dump                 # Python stacks of every rank on this node
halo run py-spy-diag record --duration 30 # flame graphs (dataloader stalls)
halo run nvlink-health                    # NVLink preflight and verdict
```

If the host has `kernel.yama.ptrace_scope` set to 1 or 2, py-spy can only attach to a container that
is launched with the `--cap-add=SYS_PTRACE` flag. At 3, it cannot attach at all. Launch every
training container with this flag. The `make` targets do not add it for you.

To find out where time is being spent, turn on `enable_torch_profiler: true` and run
`halo run trace-report` ([Monitoring](monitoring.md#profiling)). For the full toolbox, including
PyTorch's flight recorder for mismatched NCCL collectives, see
[Debugging](../agent-docs/reference/debugging.md) ↗.
