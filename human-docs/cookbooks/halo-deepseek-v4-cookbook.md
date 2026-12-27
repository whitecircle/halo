# DeepSeek-V4 Cookbook

[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) is a 284B text MoE model with 43
layers. It has 256 routed experts, six of which are picked per token, and a shared expert. The first three
layers route by token id, via a fixed table, and the rest use a learned router. The model mixes sliding-window
attention with two kinds of attention that read compressed keys and values. It does not use flash kernels or
packed rows.

## Support

See the DeepSeek-V4 row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes. The scripts
refuse online RL ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `deepseek-ai/DeepSeek-V4-Flash`, or its `-Base` sibling. Both come as FP8 with FP4 experts,
  so you need to [convert](#convert-the-checkpoint) one to BF16 first.
- **GPUs:** eight for LoRA at EP8, with 32 experts per GPU, at 8,192 tokens. A full fine-tune requires two
  eight-GPU nodes.
- **Disk:** about 740 GB for the conversion, which downloads 160 GB and writes 580 GB. The LoRA recipe merges
  each checkpoint, so each one takes another 580 GB, and while a save replaces the last one there are two of
  them on disk.
- **What ran:** only training, saving and resuming, and only on tiny random models. The LoRA recipe has not
  been run on the released model, nor have the two-node layouts. The memory fit is calculated, but the speed
  is unknown. Start with the [tiny smoke test](#tiny-smoke-test) before you try a few steps of LoRA with
  `--max_steps=5 --save_strategy=no`.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Convert the checkpoint

```bash
halo run convert-deepseek-v4-bf16 --model_id deepseek-ai/DeepSeek-V4-Flash \
  --output_dir /data/models/deepseek-v4-flash-bf16
```

The converter needs about 580 GB of free RAM on the host, as it builds the whole model in memory. It also
drops the MTP tail from the release.

### Full fine-tune

There is no ready-made recipe for this, so the command turns off the adapters of the LoRA recipe. The trained
experts and their optimizer state do not fit on eight B300s, and EP16 across two nodes is about 155 GB per GPU
before activations
([the math](../../agent-docs/parallelism/large-scale-scenarios.md#other-300b-class-checkpoints) ↗). You have
to start it on each node, as in [Clusters](../clusters.md#the-launch-pattern). The converted checkpoint needs
to be at the same path on both nodes, and if the nodes do not have a shared filesystem, also set
`DIST_SHARED_FILESYSTEM=0` in both containers:

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/deepseek_v4/v4-flash-ultrachat-lora-ep.yaml \
  --model_name_or_path=/data/models/deepseek-v4-flash-bf16 \
  --use_peft=false --merge_expert_lora_on_save=false --learning_rate=5e-6 \
  --expert_parallel_size=16 --ep_scope=global \
  --output_dir=/data/checkpoints/deepseek-v4-flash-sft
```

Keep `per_device_train_batch_size × max_length` at 8,192 or below, which is the limit for experts spread
across nodes.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- Two pipeline stages, one per node, with EP8 inside each stage. That way, only the activations between the two stages go over the network: `--pipeline_parallel_size=2 --pipeline_microbatches=8 --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --gradient_accumulation_steps=1 --expert_parallel_size=8 --ep_scope=node --train_sampling_strategy=random`

In a pipeline, you don't have gradient accumulation. The microbatches replace it, and you have to use the same
batch size for evaluation as for training.

A pipeline also pads all the rows to `max_length`, so you should set `max_length` close to the longest row in
your dataset. The `batch_rebalance` sampler from the recipe is refused, because all the GPUs in a pipeline
must read the same rows.

If your nodes do not share a filesystem, you need to
[merge their directories](../checkpoints.md#per-node-pp-saves) before loading a checkpoint.

### LoRA

```bash
halo launch sft examples/sft/deepseek_v4/v4-flash-ultrachat-lora-ep.yaml -n 8 \
  --model_name_or_path=/data/models/deepseek-v4-flash-bf16 \
  --output_dir=/data/checkpoints/deepseek-v4-flash-lora
```

The recipe applies LoRA to attention (`q_a_proj`, `q_b_proj`, `o_b_proj`) through PEFT. It also adapts the
experts (`gate_up_proj`, `down_proj`) through Halo's grouped expert LoRA. The recipe writes a full checkpoint
at every save, with both adapters folded into the base.

If you want to save small adapters instead, apply LoRA to attention only:

```bash
halo launch sft examples/sft/deepseek_v4/v4-flash-ultrachat-lora-ep.yaml -n 8 \
  --model_name_or_path=/data/models/deepseek-v4-flash-bf16 \
  --lora_target_modules=q_a_proj,q_b_proj,o_b_proj --merge_expert_lora_on_save=false \
  --output_dir=/data/checkpoints/deepseek-v4-flash-attention-lora
```

Merge one afterwards. `--streaming` folds it shard by shard, so the model never has to fit in memory:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/deepseek-v4-flash-attention-lora/checkpoint-<step> \
  --output_dir /data/models/deepseek-v4-flash-lora-merged --streaming
```

### GRPO

The online and async GRPO scripts refuse DeepSeek-V4 ([Limits](#limits)). You can train it with
[Offline GRPO](../training-methods/offline-grpo.md), which takes pre-generated, scored completions and doesn't need a
server.

### Tiny smoke test

You can check the pipeline on two GPUs, without the 580 GB checkpoint. First create a random three-layer
model, one of whose layers routes by token id, at the path that the recipe reads (about 175 MB):

```bash
python - <<'PY'
from transformers import AutoTokenizer
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
build_tiny_family_checkpoint(TINY_MOE_FAMILIES["deepseek_v4"], "/mnt/models/deepseek-v4-tiny", tokenizer)
PY
```

Run this from the root of the repo, in the same container that you launch from, since `/mnt/models` is not on
the `/data` volume. Keep the tokenizer argument, because without one there is no tokenizer in the directory.
Then train for ten steps:

```bash
halo launch sft examples/sft/deepseek_v4/v4-tiny-random-smoke-ep.yaml -n 2 \
  --output_dir=/data/checkpoints/deepseek-v4-tiny-smoke
```

The weights are random, so the loss says nothing about quality. The run saves no checkpoint.

## Settings that matter

- **One document per row.** `packing` and `padding_free` are refused with every backend. As the compressed
  attention cuts its windows at fixed positions in the row, a second document in the row would read the first
  document's keys and values.
- **Row lengths.** The rows are not all the same length when they are not packed. Every GPU has to wait for
  the GPU that has the longest row in the step. The recipe sets `train_sampling_strategy: batch_rebalance` to
  group rows of similar length together. That sampler is refused when you run ETP or pipeline parallelism, or
  when you use a pre-sharded dataset. In those cases, you have to change the sampler to `random`.
- **Attention.** The model only runs eager attention. Halo changes any other attention label to `eager` and
  gives you a warning. The heads are 512 wide, which is twice what a flash kernel can take. SDPA would drop
  the attention sinks that the model learned. Eager attention has to build the full score matrix, so be
  careful when you raise `max_length`.
- **Router balancing.** The recipe sets `moe_balancing: bias_update`, which is what `auto` would do. It
  updates the router's own `e_score_correction_bias`, which is saved in every checkpoint. The three token-id
  layers do not get a bias, as they have a fixed choice of experts.
- **LoRA targets.** Don't include `o_a_proj`. It's a grouped projection, and stock LoRA can't adapt it. Halo
  skips it and logs a warning. `o_b_proj` gets the adapter for the output projection.
- **Expert adapters.** If you're adapting the experts, keep `merge_expert_lora_on_save: true`. If you set it
  to `false`, the run saves an adapter that you can resume in Halo, but there is no tool that can merge it,
  because the release uses different names for the expert layers.
- **Chat template.** The release does not ship with a chat template, so the recipe pins
  `jinja-templates/deepseek-v4/deepseek-v4-chat.jinja`. It only renders system, user and assistant text. It
  does not render tool calls or reasoning.

## Limits

- There is no CP, because it would split the sequence and cut the compression windows at every shard edge.
- There is no TP, because all the query heads share a single key-value head and the attention can't be
  sharded.
- Pipeline parallelism works for full fine-tuning only. It has run on tiny models, and the three token-id
  layers have to stay on the first stage, which an even split keeps.
- ETP has only been run on tiny models, and it refuses LoRA on the experts.
- There is no online RL for this family. Neither engine's loader can load the fused experts that Halo pushes,
  so the scripts stop as soon as they have read the config.
- You cannot add tokens beyond the number of rows in the embedding. The token-id table has no experts for
  them, so Halo refuses the resize.
- You cannot train an MTP head. Setting `mtp_loss_weight` raises.

## Export and serve

A gathered save uses the release's names, but it saves the experts of each layer as one fused pair, where the
release has one tensor per expert. Transformers loads this as is. You can smoke-test it with
`AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)) on a host with GPUs that have a combined
memory of about 580 GB.

vLLM and SGLang both expect one tensor per expert, so you need to rewrite the checkpoint before you try
either:

```bash
halo run unfuse-moe-experts --input_dir /data/checkpoints/deepseek-v4-flash-lora/checkpoint-<step> \
  --output_dir /data/models/deepseek-v4-flash-lora-served
```

Serving the rewritten checkpoint is not verified on either engine, so compare its answers with the
transformers ones before you rely on it. The copy takes another 580 GB.

## Reference

- [DeepSeek-V4 model notes](../../agent-docs/models/deepseek-v4.md) ↗: the expert layer, the attention types, the
  conversion and the serving loaders
- [SFT](../training-methods/sft.md), [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
