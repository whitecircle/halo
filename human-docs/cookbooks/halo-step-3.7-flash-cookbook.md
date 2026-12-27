# Step-3.7 Flash Cookbook

[Step-3.7 Flash](https://huggingface.co/stepfun-ai/Step-3.7-Flash) is a 198B-parameter MoE model from StepFun
with about 11B active parameters. Each token is routed to eight of 288 experts, plus a shared expert. The 45
layers are a mix of 12 full-attention and 33 sliding-window layers. The checkpoint includes a vision encoder,
but the recipe trains on text.

## Support

For the supported modes, see the Step-3.7 Flash row of the
[Supported Matrix](../supported-matrix.md#model-families). Online RL is supported only on vLLM
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `stepfun-ai/Step-3.7-Flash`, the plain bf16 checkpoint, which trains without any conversion.
  The `-FP8` and `-NVFP4` checkpoints are for serving only.
- **GPUs:** LoRA at EP8 runs on eight GPUs, 36 experts per GPU, on packed rows of 16,384 tokens. A full
  fine-tune takes two 8-GPU machines.
- **Disk:** about 403 GB for the download and about 400 GB for each merged or full save. A run holds two saves
  while it replaces the older one.
- **What ran:** on the release, only weight sync into vLLM has been tested. A push at EP2 changed no served
  log-probs across 2,010 positions, and expert LoRA has completed a single async GRPO step at EP4 on four
  GPUs, both with the server on two GPUs. The SFT recipe has not been run at full size. Its memory footprint
  of about 65 GB per GPU before activations is computed, not measured, so try a short run first. Pipeline
  parallelism and ETP have only been run on tiny models.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

This run has one EP16 group spread across two machines, so it needs an
[RDMA fabric](../clusters.md#network-fabric). Start a container on each machine, then run the same command
in both, except for `NODE_RANK`, which is different on each machine
([Clusters](../clusters.md#the-launch-pattern)):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml \
  --use_peft=false --merge_expert_lora_on_save=false --learning_rate=5e-6 \
  --expert_parallel_size=16 --ep_scope=global --max_length=8192 \
  --output_dir=/data/checkpoints/step-3.7-flash-sft
```

These overrides turn the LoRA recipe into a full fine-tune. It holds about 115 GB per GPU by arithmetic,
before activations. On one 8-GPU machine the same sum is about 213 GB of a B300's 288 GB, which is marginal
and has not been measured. If the machines do not share a filesystem, set `DIST_SHARED_FILESYSTEM=0` in both
containers.

### Other layouts

Add one of these to the full fine-tune command. If the command already sets a flag, the new value
replaces it.

- Put one pipeline stage on each machine and use EP8 inside it, which sends less data between the machines. On a full fine-tune of GLM-5.3-Flash, this was 1.61 times as fast as EP16 on two 8× B300 machines, but neither is measured on this model. The flags are `--pipeline_parallel_size=2 --expert_parallel_size=8 --ep_scope=node --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --fp32_grad_reduce=false`. The recipe uses eight accumulation steps, which become eight microbatches of one packed row each in this layout. If you're using per-node storage, [merge the two directories](../checkpoints.md#per-node-pp-saves) before you load the result.

### LoRA

```bash
halo launch sft examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/step-3.7-flash-lora
```

The recipe adapts the attention, its per-head gate `g_proj` and the routed experts. The attention names also
match the vision encoder's projections. On text rows, these adapters receive no gradient and remain at zero.

Keep `merge_expert_lora_on_save: true`. Each save then merges the adapters into the base model and writes a
full checkpoint. Without this, you save an expert adapter that `halo run merge-peft-adapters` refuses to
merge, because the release uses different names for the expert layers than the model that was trained.

### GRPO

There is no GRPO recipe for this family, so start from the environment template. Read
[Before a GRPO run](README.md#before-a-grpo-run) first. The setup below is the shape that ran on the release:
expert LoRA at EP4 on GPUs 0–3 and one vLLM server on GPUs 4 and 5. On the host:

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

One step peaked at 140 GiB on the GPU that sends the weights. Nothing longer has been run, so you should watch
the first rounds. Keep `--beta=0.0`. Anything above zero means that you need a second, unsharded copy of the
model on every GPU for expert-only LoRA. A copy this large is refused before loading. To start from your SFT
run, give both the server and the trainer `/data/checkpoints/step-3.7-flash-lora/checkpoint-<step>`.

## Settings that matter

- **Remote code.** Train with `trust_remote_code: false`, which is the default, and serve with
  `VLLM_TRUST_REMOTE_CODE=1`. Transformers has its own class for this model, and it can't be built from the
  remote config in the repo. vLLM is the other way around: it can only read the config from the repo.
- **Attention.** Keep `attn_implementation: sdpa`. Halo then uses FlexAttention for the sliding-window layers,
  and for the full-attention layers on packed rows. With it, `full_determinism` is refused on more than one
  GPU, unless you set `HALO_FLEX_SLIDING=0`.
- **Batch size.** Keep `per_device_train_batch_size: 1` with `packing`, and scale with
  `gradient_accumulation_steps`. If you increase the batch size, you get one wider row, and the cost of the 12
  full-attention layers grows with the square of its length.
- **Reasoning.** The model always starts by opening `<think>`. If you train on chat rows without reasoning,
  the last reply trains an empty block, which teaches the model to skip its reasoning. To keep the reasoning,
  put it in the `reasoning_content` key of each reply.
- **Row length.** With EP across machines, you can use at most 8,192 tokens per GPU, which is the batch size
  times `max_length`.
- **Router balancing.** `moe_balancing: bias_update` trains the router's own correction bias, which is saved
  in every checkpoint. There is no auxiliary loss for this model.

## Limits

- No context parallelism (CP) and no tensor parallelism (TP), because there is no context-parallel wrapper for
  the attention here, and the number of heads changes from layer to layer.
- LoRA does not work with pipeline parallelism, and expert LoRA does not work with ETP.
- Images are not trained. The release does not contain a processor config that transformers can load, so an
  image run stops when it tries to load the processor. Pipeline parallelism also refuses image rows.
- `text_only_model` is refused, because transformers has no text-only class for this model. Text rows train on
  the full checkpoint, and every save includes the vision encoder.
- `save_sharded_ep` is refused, because offline merging is not able to restore the tensor names in this
  release.
- Only vLLM is supported for online RL, because SGLang's loader expects to receive every parameter in each
  update, which a chunked weight sync cannot provide. A full fine-tune with GRPO at EP4 does not fit on four
  GPUs.
- With `fp32_non_ep_params: true`, the first weight sync stops on a size limit. You can get past this by
  setting `HALO_WEIGHT_SYNC_CHUNK_MB=1536` on the trainer.
- The three MTP layers from the release are dropped when the model is loaded, so exports can't use them for
  drafting, and training an MTP head is refused.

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
