# DeepSeek-V4 Cookbook

[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) is a 284B text MoE with 43 layers and 256
routed experts plus a shared expert, six picked per token. Its first three layers choose experts from a fixed table by
token id, and the rest use a learned router. Its attention mixes sliding-window layers with two kinds that read
compressed keys and values, and it runs without flash kernels or packed rows.

## Support

See the DeepSeek-V4 row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes. The scripts
refuse online RL ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `deepseek-ai/DeepSeek-V4-Flash`, or its `-Base` sibling. Both ship FP8 weights with FP4 experts, so
  [convert](#convert-the-checkpoint) one to BF16 first.
- **GPUs:** eight at EP8 for LoRA, 32 experts per GPU, at 8,192 tokens. A full fine-tune needs two eight-GPU nodes.
- **Disk:** about 740 GB for the conversion, 160 GB of download and 580 GB of output. Each checkpoint of the LoRA recipe
  is merged, so it takes another 580 GB, and two exist while a save replaces the last one.
- **What ran:** training, saving and resuming on tiny random models only. Neither the LoRA recipe nor the two-node
  layouts have run on the released model: their memory fit is computed and their speed is unknown. Start with the
  [tiny smoke test](#tiny-smoke-test), then try a few steps of LoRA with `--max_steps=5 --save_strategy=no`.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Convert the checkpoint

```bash
halo run convert-deepseek-v4-bf16 --model_id deepseek-ai/DeepSeek-V4-Flash \
  --output_dir /data/models/deepseek-v4-flash-bf16
```

The converter builds the whole model in host memory, so the host needs about 580 GB of free RAM. It drops the release's
MTP tail.

### Full fine-tune

No recipe ships for this, so the command turns off the LoRA recipe's adapters. The trained experts and their optimizer
state do not fit eight B300s, and EP16 over two nodes comes to about 155 GB per GPU before activations
([the arithmetic](../../agent-docs/parallelism/large-scale-scenarios.md#other-300b-class-checkpoints) ↗). Run it on each
node, as in [Clusters](../clusters.md#the-launch-pattern), with the converted checkpoint at the same path on both. If
the nodes share no filesystem, also set `DIST_SHARED_FILESYSTEM=0` in both containers:

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/deepseek_v4/v4-flash-ultrachat-lora-ep.yaml \
  --model_name_or_path=/data/models/deepseek-v4-flash-bf16 \
  --use_peft=false --merge_expert_lora_on_save=false --learning_rate=5e-6 \
  --expert_parallel_size=16 --ep_scope=global \
  --output_dir=/data/checkpoints/deepseek-v4-flash-sft
```

Keep `per_device_train_batch_size × max_length` at 8,192 or below. That is the limit for experts spread across nodes.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- Two pipeline stages, one per node, with EP8 inside each, so only the activations between stages cross the network:
  `--pipeline_parallel_size=2 --pipeline_microbatches=8 --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --gradient_accumulation_steps=1 --expert_parallel_size=8 --ep_scope=node --train_sampling_strategy=random`

The microbatches replace gradient accumulation, and the evaluation batch must equal the training batch. A pipeline
pads every row to `max_length`, so set it near your longest row. The recipe's `batch_rebalance` sampler is refused
here, because the GPUs of one pipeline must read the same rows. If the nodes do not share a filesystem,
[merge their directories](../checkpoints.md#per-node-pp-saves) before you load a checkpoint.

### LoRA

```bash
halo launch sft examples/sft/deepseek_v4/v4-flash-ultrachat-lora-ep.yaml -n 8 \
  --model_name_or_path=/data/models/deepseek-v4-flash-bf16 \
  --output_dir=/data/checkpoints/deepseek-v4-flash-lora
```

The recipe adapts attention (`q_a_proj`, `q_b_proj`, `o_b_proj`) through PEFT and the experts (`gate_up_proj`,
`down_proj`) through Halo's grouped expert LoRA. Each save folds both into the base and writes a full checkpoint.

To save small adapters instead, adapt attention only:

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

This checks the pipeline on two GPUs without the 580 GB checkpoint. Build a random three-layer model, one of its layers
routing by token id, at the path the recipe reads (about 175 MB):

```bash
python - <<'PY'
from transformers import AutoTokenizer
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
build_tiny_family_checkpoint(TINY_MOE_FAMILIES["deepseek_v4"], "/mnt/models/deepseek-v4-tiny", tokenizer)
PY
```

Run it from the repo root in the same container as the launch, because `/mnt/models` is not on the `/data` volume. The
tokenizer argument matters: without one the directory holds no tokenizer. Then train ten steps:

```bash
halo launch sft examples/sft/deepseek_v4/v4-tiny-random-smoke-ep.yaml -n 2 \
  --output_dir=/data/checkpoints/deepseek-v4-tiny-smoke
```

The weights are random, so the loss says nothing about quality. The run saves no checkpoint.

## Settings that matter

- **One document per row.** `packing` and `padding_free` are refused on every backend. The compressed attention cuts its
  windows at fixed positions of the row, so a second document would read the first one's keys and values.
- **Row lengths.** Unpacked rows differ in length, and every GPU waits for the longest row of its step. The recipe sets
  `train_sampling_strategy: batch_rebalance`, which groups rows of similar length. Switch it to `random` under ETP
  or pipeline parallelism and on a pre-sharded dataset, where it is refused.
- **Attention.** The model runs eager attention only, and Halo switches any other label to `eager` with a warning. Its
  heads are 512 wide, twice what a flash kernel takes, and SDPA would drop its learned attention sinks. Eager attention
  builds the full score matrix, so raise `max_length` with care.
- **Router balancing.** The recipe sets `moe_balancing: bias_update`, which `auto` would also choose. It updates the
  router's own `e_score_correction_bias`, which is saved in every checkpoint. The three token-id layers take no bias,
  because their choice of experts is fixed.
- **LoRA targets.** Leave `o_a_proj` out. It is a grouped projection that stock LoRA can't adapt, so Halo skips it with
  a warning, and `o_b_proj` carries the output projection's adapter.
- **Expert adapters.** Keep `merge_expert_lora_on_save: true` when you adapt the experts. With `false` the run saves an
  adapter that Halo can resume but no tool can merge, because the release names its expert layers differently.
- **Chat template.** The release ships none, so the recipe pins `jinja-templates/deepseek-v4/deepseek-v4-chat.jinja`. It
  renders system, user and assistant text only: no tool calls and no reasoning.

## Limits

- There is no CP, because a split sequence would cut the compression windows at every shard edge.
- There is no TP, because the attention shares one key-value head across all query heads and can't be sharded.
- Pipeline parallelism takes full fine-tuning only. It has run on tiny models, and the three token-id layers must stay
  on the first stage, which an even split keeps.
- ETP has run on tiny models only, and it refuses LoRA on the experts.
- There is no online RL for this family. Neither engine's loader takes the fused experts Halo pushes, so the scripts
  stop right after they read the config.
- You can't add tokens beyond the embedding's rows. The token-id table has no experts for them, so Halo refuses the
  resize.
- There is no MTP head training, and setting `mtp_loss_weight` raises.

## Export and serve

A gathered save uses the release's names, but it stores each layer's experts as one fused pair where the release has one
tensor per expert. Transformers loads it as is. Smoke-test it with `AutoModelForCausalLM`
([snippet](README.md#smoke-test-a-checkpoint)) on a host whose GPUs hold about 580 GB together.

vLLM and SGLang both read one tensor per expert, so rewrite the checkpoint before you try either:

```bash
halo run unfuse-moe-experts --input_dir /data/checkpoints/deepseek-v4-flash-lora/checkpoint-<step> \
  --output_dir /data/models/deepseek-v4-flash-lora-served
```

The copy takes another 580 GB. Serving it is not verified on either engine, so compare its answers with the transformers
ones before you rely on it.

## Reference

- [DeepSeek-V4 model notes](../../agent-docs/models/deepseek-v4.md) ↗: the expert layer, the attention types, the
  conversion and the serving loaders
- [SFT](../training-methods/sft.md), [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
