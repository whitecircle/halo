# Command A+ Cookbook

[Command A+](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) is a 200B+ Cohere2 MoE with a
vision-language wrapper around it. The sigmoid router selects eight of its 128 routed experts for each
token. It also has four shared experts that are used for every token, and their output is averaged with the
routed output. The recipe trains on text.

## Support

The [Supported Matrix](../supported-matrix.md#model-families) has a row for Command A+ (Cohere2 MoE) that
lists the supported modes. The scripts refuse online RL
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `CohereLabs/command-a-plus-05-2026-bf16`, pinned to the revision used in the recipe.
- **GPUs:** eight B300s at EP8, 16 experts per GPU, 1,024 tokens.
- **Disk:** 438 GB for the download, and around the same for each full save.
- **What ran:** EP8 on the full checkpoint, on Halo 1.0.0 or earlier. At 1,024 tokens it peaked at about 255
  GiB of the B300's 267.7 GiB, with FA2 attention. The FA4 shape that the recipe uses now has not been run on
  the release, and its speed is unmeasured. All other modes, including LoRA, have only passed GPU tests on a
  tiny model, so you should try a short run first.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/command-a-plus-sft
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP8 + CP2, for long sequences: `--context_parallel_size=2`
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert instead of placing whole experts:
  `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP2 + ETP4, for a group that mixes both: `--expert_parallel_size=2 --expert_tensor_parallel_size=4`

CP can go up to 8, the checkpoint's number of key-value heads.

### LoRA

```bash
halo launch sft examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj \
  --output_dir=/data/checkpoints/command-a-plus-lora
```

The first three names also match the vision tower's projections, where the adapters receive no gradient from
text rows and stay at zero. Merge the adapter tensor by tensor, so the whole model never has to be in host
memory:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/command-a-plus-lora/checkpoint-<step> \
  --output_dir /data/checkpoints/command-a-plus-lora-merged --streaming
```

To adapt the experts too, add `gate_proj,up_proj,down_proj` to the targets. The same merge folds them.

### Images

A dataset with images takes the vision path, which has not trained on this family yet. Copy the recipe:

```bash
cp examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml command-a-images.yaml
```

Point `dataset` at conversations with images ([SFT](../training-methods/sft.md#data)), then launch:

```bash
halo launch sft command-a-images.yaml -n 8 --freeze_vision_tower=true \
  --output_dir=/data/checkpoints/command-a-plus-images
```

Image tokens count toward `max_length`, so if they push a row past it, the run stops. The recipe's 1,024
tokens leave little room, so you have to use small images, or filter out rows that are too long first.

`--freeze_vision_tower=true` keeps the vision tower as it shipped and trains only the text model. Leave
packing off, because image runs refuse it.

### GRPO

The online and async GRPO scripts refuse Command A+ (see [Limits](#limits)). You can train it using
[Offline GRPO](../training-methods/offline-grpo.md), which takes pre-generated, scored completions and doesn't
need a server.

## Settings that matter

- **Sequence length.** The recipe uses `max_length: 1024` to leave room for DeepEP to grow its buffer. At
  4,096 the allocation fails when a longer batch forces the buffer to grow.
- **Host memory.** Each rank loads the whole model into host memory before keeping its own experts, and four
  ranks load at the same time. The experts alone then take about 1.6 TB (computed). If your host has less
  memory, you can use `--max_concurrent_loading=1`, which needs about 0.4 TB for the experts.
- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient`. The model does not have a
  usable auxiliary loss, and does not have an exportable bias slot, so plain `bias_update` raises. The
  exported checkpoints are served without the transient bias, so when two experts are nearly tied, training
  and serving can pick different ones. If you would rather train without balancing and serve exactly what you
  trained, you can remove this line.
- **Precision.** The experts are trained in BF16, because FP32 master weights and their optimizer state would
  take 16 bytes per parameter, which would not fit at about 26B expert parameters per GPU.
- **Packing.** The recipe leaves `packing: false`, matching the shape that its memory numbers came from. Text
  data can be packed, and packed documents are kept apart.

## Limits

- There is no online RL for this family, since weight sync has not been validated on either engine. The online
  and async GRPO scripts refuse it at startup, before the model loads.
- There is no pipeline parallelism, because the checkpoint ties its output head to its embeddings, which PP refuses.
- LoRA does not run under TP, expert adapters do not run under ETP, and attention TP can't be combined with ETP.
- Serving an export is not tested end to end, and the steps below follow from the engines' loaders.

## Export and serve

You can smoke-test the gathered save with `AutoModelForImageTextToText` and `AutoTokenizer`, or
`AutoProcessor` for images ([snippet](README.md#smoke-test-a-checkpoint)). It uses the hub's tensor names,
including the vision tower, and keeps the experts as transformers' fused pair.

vLLM 0.32.0 can read the fused experts. To serve from the [host](README.md#serve-from-the-host), run it on
port 8000:

```bash
VLLM_MODEL=/data/checkpoints/command-a-plus-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 \
VLLM_TOOL_CALLING_FLAGS= \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

Setting `VLLM_TOOL_CALLING_FLAGS=` serves without a tool parser, because Halo has not validated any tool
parsers for this model family.

In SGLang, the Cohere2 loader in 0.5.22 reads one tensor per expert, so it skips the fused pair without an
error. Rewrite the checkpoint first, which gives it the hub's exact layout. If you are serving a merged LoRA
checkpoint, you don't need to do this, as it already has that layout:

```bash
halo run unfuse-moe-experts --input_dir /data/checkpoints/command-a-plus-sft/checkpoint-<step> \
  --output_dir /data/checkpoints/command-a-plus-sft-unfused
```

Then start it on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/command-a-plus-sft-unfused" SGLANG_CUDA_DEVICES=0,1,2,3 SGLANG_TP=4 \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

## Reference

- [Cohere2 MoE model notes](../../agent-docs/models/cohere2-moe.md) ↗: routing, the CP wrapper, test coverage,
  the engines' loaders
- [SFT](../training-methods/sft.md), [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16)
