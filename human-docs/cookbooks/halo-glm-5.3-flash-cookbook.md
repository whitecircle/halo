# GLM-5.3-Flash Cookbook

[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) is Z.ai's MoE with 321B parameters, 18B of
them active. It routes each token to eight of 288 experts, plus a shared one. Of its 45 layers, 34 run KDA
linear attention and 11 run DeepSeek sparse attention (DSA). The checkpoint takes text and images; the recipe
trains on text.

## Support

See the GLM-5 Next (GLM-5.3-Flash) row of the [Supported Matrix](../supported-matrix.md#model-families) for the
modes, and [Rollout engines](../supported-matrix.md#rollout-engines) for online RL, which has not run.

- **Checkpoint:** `zai-org/GLM-5.3-Flash`, which ships in fp8. You convert it to bf16 before training.
- **GPUs:** LoRA runs at EP8 on eight B300s, 36 experts per GPU, on padded rows of up to 16,384 tokens. A full
  fine-tune takes two such machines.
- **Disk:** the conversion needs about 330 GB for the download and 650 GB for its output. Each merged or full
  save then takes about 612 GiB, and a run holds two of them while it replaces the older one.
- **What ran:** all on B300s, on the converted release. The LoRA recipe ran for five steps, and a merged save
  took about 8 minutes. In a separate benchmark, LoRA at EP8 on rows of up to 16,384 tokens ran at 2,390
  tokens/s per GPU and peaked at 177 GiB. The full fine-tune ran on two machines in both layouts shown on this
  page. Tree packing and ETP ran on tiny models only, and online RL has not run.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Convert the checkpoint

Expert parallelism needs plain bf16 experts, so convert the release once:

```bash
halo run convert-glm5-bf16 --model_id zai-org/GLM-5.3-Flash \
  --output_dir /data/models/GLM-5.3-Flash-BF16
```

The tool converts the checkpoint shard by shard, so it never holds the full model in host memory. The output
directory must not exist yet.

Both machines read the converted checkpoint from disk in the full fine-tune. Either put it on shared storage,
or copy it to the same path on each one and set `DIST_SHARED_FILESYSTEM=0` in both containers.

### Full fine-tune

This run uses one pipeline stage per machine and EP8 within each stage. Start a container on each of the two
machines and run the same command in both. They differ only in `NODE_RANK`
([Clusters](../clusters.md#the-launch-pattern)):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/glm5_next/glm-5.3-flash-ultrachat-ep-lora.yaml \
  --model_name_or_path=/data/models/GLM-5.3-Flash-BF16 \
  --use_peft=false --merge_expert_lora_on_save=false --learning_rate=5e-6 \
  --pipeline_parallel_size=2 --max_length=8192 \
  --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
  --fp32_non_ep_params=false --fp32_grad_reduce=false \
  --output_dir=/data/checkpoints/glm-5.3-flash-sft
```

The overrides in this command turn the LoRA recipe into a full fine-tune. The recipe's eight accumulation
steps are now the eight microbatches in the pipeline. You need one row per microbatch, so the batch size is
eight rows. You also have to set `max_length` to something close to the longest row in your data, because the
pipeline pads every row to it.

The two `fp32` flags are off, because a pipeline stage has to hold its full gradient for the whole step, and
fp32 would double the size of that copy.

On two 8× B300 machines, this layout ran at 2,423 tokens/s per GPU at `max_length: 8192`, and it peaked at 219
GiB. On per-node storage each machine only stores its own stage of the model, so you need to
[merge the directories](../checkpoints.md#per-node-pp-saves) before you can load the result.

### Other layouts

Add one of these to the full fine-tune command. If the command already sets a flag, the new value
replaces it.

- One EP16 group across both machines, when you can't use pipeline parallelism. It ran at 1,504 tokens/s per
  GPU, and it needs an [RDMA fabric](../clusters.md#network-fabric):
  `--pipeline_parallel_size=1 --expert_parallel_size=16 --ep_scope=global --per_device_train_batch_size=1 --per_device_eval_batch_size=1`

### LoRA

```bash
halo launch sft examples/sft/glm5_next/glm-5.3-flash-ultrachat-ep-lora.yaml -n 8 \
  --model_name_or_path=/data/models/GLM-5.3-Flash-BF16 \
  --output_dir=/data/checkpoints/glm-5.3-flash-lora
```

The recipe adapts the attention projections of both layer types and the routed experts. The dense layers,
shared experts, DSA indexer and router stay frozen. Each save folds the adapters into the base and writes the
full model. To save only the adapter, add `--merge_expert_lora_on_save=false` and merge the step you keep:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/glm-5.3-flash-lora/checkpoint-<step> \
  --output_dir /data/models/glm-5.3-flash-merged
```

### GRPO

There is no GRPO run for this family. The code admits it on both engines, and there are weight-push tests for
a tiny GLM-5 Next checkpoint on both, but none of these have been run against a live server. If you do try it,
start from the environment template ([Before a GRPO run](README.md#before-a-grpo-run)):

- On the trainer, set `force_chat_template: true` and pin `jinja-templates/glm/glm5.3-reasoning-effort.jinja`,
  and serve that same file. Also add `rollout_chat_template_kwargs: {preserve_thinking: false}`, so the model
  doesn't see empty `<think>` blocks in past turns.
- For the parsers on the server, set `VLLM_TOOL_PARSER=glm47` and `VLLM_REASONING_PARSER=glm45`, or
  `SGLANG_TOOL_PARSER=glm47` and `SGLANG_REASONING_PARSER=glm45`.

### Tree packing

Tree packing is what you want when many rows start with the same long text, for example a document followed by
different questions.

If you used ordinary packing here, both attention types would be able to read across the documents in a row,
so Halo refuses it. Tree packing keeps documents apart, and it stores only one copy of a prefix that several
rows share.

Copy the recipe:

```bash
cp examples/sft/glm5_next/glm-5.3-flash-ultrachat-ep-lora.yaml glm-5.3-tree.yaml
```

Set its `dataset`, then launch. In `--tree_share_markers`, specify the text that marks the end of the
shared part, here `Questions:`. It must appear once in a row for that row to share its prefix:

```bash
halo launch sft glm-5.3-tree.yaml -n 8 \
  --model_name_or_path=/data/models/GLM-5.3-Flash-BF16 \
  --packing=true --tree_packing=true "--tree_share_markers=Questions:" \
  --lora_target_modules=q_proj,k_proj,v_proj,b_proj,f_a_proj,f_b_proj,g_a_proj,g_b_proj,q_a_proj,q_b_proj,kv_a_proj_with_mqa,o_proj,gate_up_proj,down_proj \
  --output_dir=/data/checkpoints/glm-5.3-flash-tree
```

The target list is the recipe's, minus `kv_b_proj`, which can't be adapted under tree packing. Rows that don't
have the marker are still packed, but each is kept separate from the others
([Tree Packing](../../agent-docs/optimization/tree-packing.md) ↗).

## Settings that matter

- **Router balancing.** Keep `moe_balancing: bias_update`. The router has its own correction bias, which this
  setting trains and which is included in every checkpoint. With `auto` you get the auxiliary loss here, and
  that can't run under pipeline parallelism.
- **Chat template.** The recipe pins `jinja-templates/glm/glm5-chat.jinja`, which is GLM-5's own non-thinking
  turn. If you train and serve a model with it, the model answers without reasoning. The template also raises
  on tool calls. To train on tool data, copy the recipe, remove the `chat_template` and `force_chat_template`
  lines and keep `assistant_message_template: "<|assistant|>"`. The rows are then rendered with the release's
  own template.
- **Row length.** Across machines, EP takes at most 8,192 tokens per GPU (batch size times `max_length`). On a
  single machine, LoRA rows can reach 32,760 tokens with the settings and the allocator option listed under
  [Throughput](../../agent-docs/models/glm5-next.md#throughput) ↗.
- **Kernels.** Keep `attn_implementation: sdpa`. Halo then uses its own kernels for the DSA layers and the
  model's hyper-connections, and you don't have to set anything. LoRA at EP8 on 8,192-token rows takes 21.9 s
  per step with these kernels and 48.5 s without them. If one fails on your GPU, `HALO_DSA_MATMUL=0` puts the
  stock code back for the DSA layers and `HALO_HC_KERNELS=0` does so for the hyper-connections.

## Limits

- EP8 alone holds too much optimizer state for a full fine-tune. With one data-parallel copy on each of two
  machines, it ran out of memory in the first optimizer step.
- There is no CP, because the linear-attention layers scan the whole sequence in order, and no TP, because neither
  attention type has a sharding plan.
- LoRA does not run under pipeline parallelism, and expert LoRA does not run under ETP.
- `text_only_model` is refused, because transformers has no text-only class for this model. Text rows train on
  the full checkpoint as it is.
- Image rows are refused under pipeline parallelism. No GPU test trains this family on images in any layout.
- The release's MTP layer is dropped at load, so exports ship without it and you can't train the head.

## Export and serve

EP and merged saves both use the release's own tensor names, with one tensor per expert, which is the layout
that both engines read. To smoke-test the saves, use `AutoModelForImageTextToText`
([snippet](README.md#smoke-test-a-checkpoint)). You need at least three B300s for the weights.

vLLM and SGLang both have the model registered, but no engine has served a Halo export of it. Four GPUs is a
computed fit. Each one holds about 165 GB of weights. From the [host](README.md#serve-from-the-host), start
vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/glm-5.3-flash-lora/checkpoint-<step> VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 \
VLLM_EXTRA_ARGS="--limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0" \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

Or with SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/glm-5.3-flash-lora/checkpoint-<step>" \
SGLANG_CUDA_DEVICES=0,1,2,3 SGLANG_TP=4 \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

- The `VLLM_EXTRA_ARGS` above serves text only and skips vLLM's vision profiling. Remove it to send
  images.
- If you serve a checkpoint that was trained with the release's template, set the parsers listed under
  [GRPO](#grpo). vLLM's default parser is `hermes`, and it leaves GLM's tool calls as text.

## Reference

- [GLM-5 Next model notes](../../agent-docs/models/glm5-next.md) ↗: the attention layers, the measured rates,
  tree packing, weight sync
- [Hyper-Connection Kernels](../../agent-docs/optimization/hyper-connection-kernels.md) ↗
- [Supervised Fine-Tuning](../training-methods/sft.md)
- [Model card](https://huggingface.co/zai-org/GLM-5.3-Flash)
