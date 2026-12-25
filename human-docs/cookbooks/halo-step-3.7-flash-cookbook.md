# Step-3.7 Flash Cookbook

[Step-3.7 Flash](https://huggingface.co/stepfun-ai/Step-3.7-Flash) is StepFun's MoE with 198B parameters,
about 11B of them active. It routes each token to eight of 288 experts, plus a shared one. Its 45 layers mix 12
full-attention and 33 sliding-window layers. The checkpoint includes a vision encoder; the recipe trains on
text.

## Support

See the Step-3.7 Flash row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes.
Online RL is only supported on vLLM ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `stepfun-ai/Step-3.7-Flash`, plain bf16, which trains without a conversion. The `-FP8` and
  `-NVFP4` siblings are for serving only.
- **GPUs:** LoRA runs at EP8 on eight GPUs, 36 experts per GPU, on packed rows of 16,384 tokens. A full
  fine-tune takes two 8-GPU machines.
- **Disk:** about 403 GB for the download and about 400 GB for each merged or full save. A run holds two saves
  while it replaces the older one.
- **What ran:** on the release, only weight sync into vLLM. A push at EP2 left the served log-probs unchanged
  on 2,010 positions, and expert LoRA took one async GRPO step at EP4 on four GPUs, both against a server on two
  GPUs. The SFT recipe has not run at full size. Its footprint of about 65 GB per GPU before activations is
  computed, so try a short run first. Pipeline parallelism and ETP ran on tiny models only.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

This run spreads one EP16 group across two machines, so it needs an
[RDMA fabric](../clusters.md#network-fabric). Start a container on both machines and run the same command in
each. Only `NODE_RANK` differs ([Clusters](../clusters.md#the-launch-pattern)):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml \
  --use_peft=false --merge_expert_lora_on_save=false --learning_rate=5e-6 \
  --expert_parallel_size=16 --ep_scope=global --max_length=8192 \
  --output_dir=/data/checkpoints/step-3.7-flash-sft
```

The overrides turn the LoRA recipe into a full fine-tune. By arithmetic it holds about 115 GB per GPU before
activations. On one 8-GPU machine the same sum gives about 213 GB of a B300's 288 GB, which is marginal and
unmeasured. If the machines share no filesystem, set `DIST_SHARED_FILESYSTEM=0` in both containers.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- One pipeline stage per machine with EP8 inside it, which sends less data between them. On a full fine-tune of
  GLM-5.3-Flash it ran 1.61 times as fast as EP16 on two 8× B300 machines; neither is measured on this model:
  `--pipeline_parallel_size=2 --expert_parallel_size=8 --ep_scope=node --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --fp32_grad_reduce=false`.
  The recipe's eight accumulation steps become eight microbatches of one packed row each. On per-node storage,
  [merge the two directories](../checkpoints.md#per-node-pp-saves) before loading the result.

### LoRA

```bash
halo launch sft examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/step-3.7-flash-lora
```

The recipe adapts attention, its per-head gate `g_proj` and the routed experts. The attention names also match
the vision encoder's projections. On text rows those adapters get no gradient and stay at zero.

Keep `merge_expert_lora_on_save: true`. Each save then folds the adapters into the base and writes a full
checkpoint. Without it you save an expert adapter that `halo run merge-peft-adapters` refuses, because the
release names its expert layers differently from the model that trained.

### GRPO

No recipe ships for this family, so start from the environment template. Read
[Before a GRPO run](README.md#before-a-grpo-run) first. This setup is the shape that ran on the release: expert
LoRA at EP4 on GPUs 0–3, and one vLLM server on GPUs 4 and 5. On the host:

```bash
VLLM_MODEL=stepfun-ai/Step-3.7-Flash VLLM_CUDA_DEVICES=4,5 VLLM_TP=2 VLLM_TRUST_REMOTE_CODE=1 \
VLLM_CHAT_TEMPLATE=/jinja-templates/step3p7/step3.7-reasoning-effort.jinja \
VLLM_TOOL_PARSER=step3p5 VLLM_REASONING_PARSER=step3p5 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml step37-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`. Also add
`rollout_chat_template_kwargs: {preserve_thinking: false}`, so past turns don't show the model empty `<think>`
blocks. Then launch:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 halo launch grpo/environmental step37-grpo.yaml -n 4 \
  --model_name_or_path=stepfun-ai/Step-3.7-Flash --attn_implementation=sdpa \
  --chat_template=jinja-templates/step3p7/step3.7-reasoning-effort.jinja --force_chat_template=true \
  --expert_parallel_size=4 --beta=0.0 \
  --use_peft=true --lora_r=32 --lora_alpha=64 --lora_target_modules=gate_up_proj,down_proj \
  --merge_expert_lora_on_save=true \
  --output_dir=/data/checkpoints/step-3.7-flash-grpo
```

One step peaked at 140 GiB on the GPU that sends the weights. No longer run exists, so watch the first rounds.
Keep `--beta=0.0`. Above zero, expert-only LoRA needs a second, unsharded copy of the model on every GPU, and
one this large is refused before it loads. To start from your SFT run, give both sides
`/data/checkpoints/step-3.7-flash-lora/checkpoint-<step>`.

## Settings that matter

- **Remote code.** Train with `trust_remote_code: false`, the default, and serve with
  `VLLM_TRUST_REMOTE_CODE=1`. Transformers has its own class for this model, which can't be built from the
  repo's remote config. vLLM is the reverse: it can read only the repo's config.
- **Attention.** Keep `attn_implementation: sdpa`. Halo then runs the sliding-window layers, and the full layers
  on packed rows, on FlexAttention. That refuses `full_determinism` on more than one GPU, unless you set
  `HALO_FLEX_SLIDING=0`.
- **Batch size.** Keep `per_device_train_batch_size: 1` with `packing` and scale with
  `gradient_accumulation_steps`. A larger batch becomes one wider row, and the cost of the 12 full-attention
  layers grows with the square of its length.
- **Reasoning.** The model always opens `<think>`. In chat rows without reasoning, the last reply trains an
  empty block, which teaches the model to skip its reasoning. To keep it, put the reasoning in each reply's
  `reasoning_content` key.
- **Row length.** EP across machines takes at most 8,192 tokens per GPU, batch size times `max_length`.
- **Router balancing.** `moe_balancing: bias_update` trains the router's own correction bias, which ships in
  every checkpoint. The model has no auxiliary loss.

## Limits

- No CP or TP: the attention has no context-parallel wrapper, and its head count changes from layer to layer.
- LoRA does not run under pipeline parallelism, and expert LoRA does not run under ETP.
- Images are untrained. The release ships no processor config that transformers can read, so an image run stops
  when it loads the processor. Pipeline parallelism refuses image rows as well.
- `text_only_model` is refused, because transformers has no text-only class for this model. Text rows train on
  the full checkpoint, and each save carries the vision encoder along.
- `save_sharded_ep` is refused: the offline merge can't restore the release's tensor names.
- Online RL is only supported on vLLM. SGLang's loader expects every parameter in each update, which a chunked weight
  sync can't provide. A full fine-tune under GRPO at EP4 does not fit four GPUs.
- With `fp32_non_ep_params: true`, the first weight sync stops on a size limit. Set
  `HALO_WEIGHT_SYNC_CHUNK_MB=1536` on the trainer to pass it.
- The release's three MTP layers are dropped at load, so exports can't draft with them and MTP head training is
  refused.

## Export and serve

Gathered and merged saves write the release's tensor names, its `config.json` and the remote-code files that
config needs, so vLLM loads a save the way it loads the release. You can smoke-test it with
`AutoModelForImageTextToText`, without `trust_remote_code` ([snippet](README.md#smoke-test-a-checkpoint)). The
weights need at least two B300s. vLLM has served the release. No full-size export is on record, so check a few
replies.

Serve from the [host](README.md#serve-from-the-host) with vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/step-3.7-flash-lora/checkpoint-<step> VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 \
VLLM_TRUST_REMOTE_CODE=1 VLLM_TOOL_PARSER=step3p5 VLLM_REASONING_PARSER=step3p5 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

## Reference

- [Step-3.7 Flash model notes](../../agent-docs/models/step3p7.md) ↗: the checkpoint layout, the config a save
  carries, weight sync into vLLM
- [Supervised Fine-Tuning](../training-methods/sft.md)
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/stepfun-ai/Step-3.7-Flash)
