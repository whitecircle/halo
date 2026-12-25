# Command A+ Cookbook

[Command A+](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) is a 200B+ Cohere2 MoE inside a
vision-language wrapper. It has 128 routed experts, and a sigmoid router picks eight of them per token. It
also has four shared experts that run on every token, and their output is averaged with the routed output.
The recipe trains on text.

## Support

See the Command A+ (Cohere2 MoE) row in the [Supported Matrix](../supported-matrix.md#model-families) for
the supported modes. The scripts refuse online RL
([Rollout engines](../supported-matrix.md#rollout-engines)).

Only EP8 has run on the full checkpoint, on Halo 1.0.0 or earlier. The other configurations (CP, TP, ETP, EP+CP, EP+TP
and LoRA) pass the GPU tests on a tiny model, so try a short run before a long one.

- **Checkpoint:** `CohereLabs/command-a-plus-05-2026-bf16`, pinned to the revision in the recipe.
- **GPUs:** eight B300s at EP8, 16 experts per GPU, at 1,024 tokens. The model card asks for four B200s
  for BF16 inference.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/command-a-plus-sft
```

### Other layouts

Add one of these to the full fine-tune command:

- EP8 + CP2, for long sequences: `--context_parallel_size=2` (the recipe already turns packing off)
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP2 + ETP4, experimental: `--expert_parallel_size=2 --expert_tensor_parallel_size=4`

### LoRA

```bash
halo launch sft examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj \
  --output_dir=/data/checkpoints/command-a-plus-lora
```

The GPU tests cover a merged save and an exact resume of a LoRA run, including expert adapters, on a tiny
model.

### GRPO

The online and async GRPO scripts refuse Command A+ ([Limits](#limits)). You can train it with
[Offline GRPO](../training-methods/offline-grpo.md), which takes pre-generated, scored completions and doesn't
need a server.

## Settings that matter

- **Sequence length.** `max_length: 1024` peaks at about 255 GiB of the B300's 267.7 GiB, leaving
  room for DeepEP to grow its buffer. At 4,096 the allocation fails once a longer batch forces the
  buffer to grow.
- **Router balancing.** The recipe sets `moe_balancing: bias_update_transient` at the default
  `router_balancing_rate` of 1.0e-3. The model has no usable auxiliary loss and no exportable bias slot,
  so plain `bias_update` raises. Exported checkpoints serve without the transient bias, so near-tied
  expert picks can differ between training and serving. If you would rather train unbalanced and serve
  exactly what you trained, remove the line.
- **Precision.** The experts train in BF16 (`fp32_experts: false`), since FP32 masters for 200B of
  expert parameters would not fit.
- **Pinned settings.** The recipe pins the model revision the memory numbers were measured on, and
  leaves attention to the loader, which picks FA4 on Blackwell. The numbers were measured with FA2; the
  fit on FA4 is computed, not measured. It also keeps `packing: false` to stay on that shape, although
  text data can be packed.

## Limits

- There is no online RL for this family, since weight sync has not been validated on either engine.
  The online and async GRPO scripts refuse it at startup, before the model loads.
- No pipeline parallelism: Cohere2 MoE is not a registered pipeline family.
- Serving an export is not tested end to end, and the steps below follow from the engines' loaders.

## Export and serve

The gathered save uses the hub's tensor names, vision tower included, and keeps the experts as
transformers' fused pair.

- **transformers:** load the save with `AutoModelForImageTextToText` and `AutoTokenizer`, or
  `AutoProcessor` for images ([snippet](README.md#smoke-test-a-checkpoint)).
- **vLLM 0.32.0:** point it at the save, and it will read the fused experts from there. It ties the
  output head to the embeddings, so it won't load a save whose training untied the head. Training
  keeps them tied unless you train the output head on its own.
- **SGLang 0.5.22:** run `halo run unfuse-moe-experts` first. SGLang's Cohere2 loader reads one tensor
  per expert, so it skips the fused pair without an error. The rewrite gives the checkpoint the hub's
  exact layout.

## Reference

- [Cohere2 MoE model notes](../../agent-docs/models/cohere2-moe.md) ↗: routing, the CP wrapper, test
  coverage
- [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16)
