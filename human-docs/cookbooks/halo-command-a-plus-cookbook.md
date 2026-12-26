# Command A+ Cookbook

[Command A+](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) is a 200B+ Cohere2 MoE inside a
vision-language wrapper. It has 128 routed experts, and a sigmoid router picks eight of them per token. It
also has four shared experts that run on every token, and their output is averaged with the routed output.
The recipe trains on text.

## Support

See the Command A+ (Cohere2 MoE) row in the [Supported Matrix](../supported-matrix.md#model-families) for
the supported modes. The scripts refuse online RL
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `CohereLabs/command-a-plus-05-2026-bf16`, pinned to the revision in the recipe.
- **GPUs:** eight B300s at EP8, 16 experts per GPU, at 1,024 tokens.
- **Disk:** the download takes 438 GB, and each full save about as much.
- **What ran:** EP8 on the full checkpoint, on Halo 1.0.0 or earlier. At 1,024 tokens it peaked at about 255 GiB of
  the B300's 267.7 GiB, with FA2 attention. The recipe's current FA4 shape has not run on the release, and its
  speed is unmeasured. Every other mode, LoRA included, passes GPU tests on a tiny model only, so try a short run
  first.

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

The first three names also match the vision tower's projections, whose adapters get no gradient from text rows
and stay at zero. Merge the adapter tensor by tensor, so host memory never holds the whole model:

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

Image tokens count toward `max_length`, and a row they push past it stops the run. The recipe's 1,024 tokens
leave little room, so use small images or filter long rows first. `--freeze_vision_tower=true` keeps the tower
as it shipped and trains the text model alone. Leave packing off, because image runs refuse it.

### GRPO

The online and async GRPO scripts refuse Command A+ ([Limits](#limits)). You can train it with
[Offline GRPO](../training-methods/offline-grpo.md), which takes pre-generated, scored completions and doesn't
need a server.

## Settings that matter

- **Sequence length.** `max_length: 1024` leaves room for DeepEP to grow its buffer. At 4,096 the allocation
  fails once a longer batch forces the buffer to grow.
- **Host memory.** Each rank reads the whole model into host memory before it keeps its own experts, and four ranks
  load at once. The experts alone then take about 1.6 TB (computed). On a smaller host, add
  `--max_concurrent_loading=1`, which needs about 0.4 TB for them.
- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient`. The model has no usable auxiliary
  loss and no exportable bias slot, so plain `bias_update` raises. Exported checkpoints serve without the
  transient bias, so near-tied expert picks can differ between training and serving. If you would rather train
  unbalanced and serve exactly what you trained, remove the line.
- **Precision.** The experts train in BF16. FP32 master weights with their optimizer state cost 16 bytes per
  parameter, so they would not fit at about 26B expert parameters per GPU.
- **Packing.** The recipe keeps `packing: false` to stay on the shape its memory numbers came from. Text data can
  be packed, and packed documents stay apart.

## Limits

- There is no online RL for this family, since weight sync has not been validated on either engine. The online
  and async GRPO scripts refuse it at startup, before the model loads.
- There is no pipeline parallelism, because the checkpoint ties its output head to its embeddings, which PP refuses.
- LoRA does not run under TP, expert adapters do not run under ETP, and attention TP can't be combined with ETP.
- Serving an export is not tested end to end, and the steps below follow from the engines' loaders.

## Export and serve

The gathered save uses the hub's tensor names, vision tower included, and keeps the experts as transformers'
fused pair. Smoke-test it with `AutoModelForImageTextToText` and `AutoTokenizer`, or `AutoProcessor` for images
([snippet](README.md#smoke-test-a-checkpoint)).

vLLM 0.32.0 reads the fused experts. To serve from the [host](README.md#serve-from-the-host), run it on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/command-a-plus-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 \
VLLM_TOOL_CALLING_FLAGS= \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

`VLLM_TOOL_CALLING_FLAGS=` serves without a tool parser, since Halo has validated none for this family.

SGLang's Cohere2 loader in 0.5.22 reads one tensor per expert, so it skips the fused pair without an error.
Rewrite the save first, which gives the checkpoint the hub's exact layout. A merged LoRA checkpoint already has it
and needs no rewrite:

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
