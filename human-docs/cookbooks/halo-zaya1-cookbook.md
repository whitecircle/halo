# ZAYA1 Cookbook

[ZAYA1-8B](https://huggingface.co/Zyphra/ZAYA1-8B) routes each token to one of its 16 experts, and
its attention uses a convolution over the sequence (CCA). It is native in transformers, so hub
`main` loads without a revision pin or remote code.

## Support

See the Zaya (ZAYA1) row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes.
Online RL is not supported ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `Zyphra/ZAYA1-8B` at hub `main`.
- **GPUs:** one for plain training, or eight at EP8 (two experts per GPU), at 16,384 tokens.
- **What ran:** both recipes ran three steps on eight B300s, and peaked at 66 GiB reserved per GPU under EP8 and
  80 GiB under plain FSDP2. Teacher distillation of ZAYA1-8B ran 100 steps at EP4 on four H200s. On B300s,
  the full fine-tune and LoRA also ran three steps on one GPU, and pure ETP2 on two.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

On one GPU:

```bash
halo launch sft examples/sft/zaya/zaya-1-8b-ultrachat.yaml \
  --output_dir=/data/checkpoints/zaya1-8b-sft
```

At EP8 on eight GPUs:

```bash
halo launch sft examples/sft/zaya/zaya-1-8b-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/zaya1-8b-sft-ep8
```

For one GPU you need a B200 or B300, since a run on 16,384-token rows needs about 102–124 GB. ZAYA1's state alone
takes about 72 GB, so an 80 GB GPU has no room for a useful row. The EP8 recipe fits eight 80 GB GPUs as shipped.
For longer rows, add `--max_length=32768 --gradient_accumulation_steps=2` to it.

### Other layouts

Add one of these to the one-GPU full fine-tune command; a flag it already sets takes the new value.

- Plain FSDP2 on eight B200s or B300s, for more throughput: `-n 8`
- Plain FSDP2 on eight 80 GB GPUs: `-n 8 --max_length=8192 --gradient_accumulation_steps=8`
- Pure ETP2, to shard every expert across two GPUs: `-n 2 --expert_tensor_parallel_size=2`
- EP4 + ETP2, for a 4-way expert split: `-n 8 --expert_parallel_size=4 --expert_tensor_parallel_size=2`

### LoRA

```bash
halo launch sft examples/sft/zaya/zaya-1-8b-ultrachat.yaml \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj_current,v_proj_delayed,o_proj \
  --output_dir=/data/checkpoints/zaya1-8b-lora
```

Leave `conv_qk_depthwise` and `conv_qk_grouped` out of the targets. Halo replaces the CCA convolution's forward,
which would bypass an adapter there, so the run raises.

### GRPO

ZAYA1 can't train with online or async GRPO ([Limits](#limits)), so use
[Offline GRPO](../training-methods/offline-grpo.md) instead, which trains on pre-generated, scored
completions and doesn't need a server.

## Settings that matter

- **Gradient checkpointing stays off.** Halo refuses it in every mode, so keep
  `gradient_checkpointing: false`. Recomputing CCA's convolutions causes a cuDNN fault in Halo's
  CUDA 13.2 images.
- **Launcher.** Use `halo launch` or `torchrun`. `accelerate launch` is refused unless you set
  `use_grouped_gemm: false`.
- **Router balancing.** `auto` selects `bias_update`, which updates the router's own
  `balancing_biases` after each step, so the final bias is saved in every checkpoint.
  `router_balancing_rate` is the step size. ZAYA1 has no auxiliary loss, which is why the recipes set
  `output_router_logits: false`.
- **Packing.** The recipes pack documents, and each packed document is isolated from the others:
  attention, the CCA convolution and the delayed value projection all restart at every document
  boundary.
- **Trained turns.** The recipes set `train_on_last_assistant_only: true`, so only the last reply of each
  conversation trains.

## Limits

- No gradient checkpointing, in any mode.
- CP and TP are not supported, since the sequence convolution in CCA breaks a sequence split and the
  attention has no TP plan.
- Pipeline parallelism is not supported, since a stage cut would break the fp32 residual stream and
  the router state that each layer passes to the next.
- Online RL is not supported. vLLM 0.32.0 has no native ZAYA1 class and SGLang 0.5.22's loader reads
  only the legacy per-expert layout, so Halo refuses weight sync to either engine at startup, before it
  loads the model.
- There is no reward or classification training, since transformers has no sequence-classification head for
  this family.
- The legacy checkpoint `Zyphra/ZAYA1-8B-legacy` doesn't load. Start from hub `main`.

## Export and serve

The gathered save writes the two native fused expert tensors per layer, which `from_pretrained` then
loads. You can also use `save_sharded_ep: true` at EP8 and rebuild the same layout with
`halo run merge-ep-shards`.

You can't serve a Halo export with either pinned engine. vLLM only has its generic transformers
backend, which is untested on this family, and SGLang's loader only reads the legacy layout. Use
transformers with `AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)).

## Reference

- [Zaya model notes](../../agent-docs/models/zaya.md) ↗: the router state, the gradient-checkpointing refusal, packing
- [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/Zyphra/ZAYA1-8B)
