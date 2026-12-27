# Qwen3-Next Cookbook

[Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) is a text-only MoE with 512 routed
experts plus a shared expert, and it activates ten per token. Of its 48 layers, 12 use full attention and 36 use
GatedDeltaNet linear attention. The routed experts hold 97% of its parameters.

## Support

See the Qwen3-Next row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes.
Online RL is not supported ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `Qwen/Qwen3-Next-80B-A3B-Instruct`. The Thinking release can be loaded with the same class,
  but this recipe's chat template doesn't write a think block, so use a different template for that model.
- **GPUs:** eight at EP8, which puts 64 experts on each GPU, at 16,384 tokens. The expert weights, gradients
  and optimizer moments alone take about 77 GB per GPU before you count activations. That means you need B200s
  or B300s for this recipe, and it won't fit on an 80 GB H100.
- **Disk:** about 163 GB for the model download, and the same amount again for each full save.
- **What ran:** only tiny models, where EP matches the reference model. The tests for the export, the merged
  LoRA save and a resume also pass there under EP, ETP and EP+ETP. The 80B checkpoint has not been trained in
  any run, and the memory figure above is computed, so try a few steps with `--max_steps=5` before a long run.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/qwen3_next/qwen3-next-80b-a3b-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3-next-80b-a3b-sft
```

### Other layouts

Add one of these to the full fine-tune command. If the command already sets a flag, the new value
replaces it.

- Pure ETP8, experimental, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, experimental, a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

### LoRA

```bash
halo launch sft examples/sft/qwen3_next/qwen3-next-80b-a3b-ultrachat-ep.yaml -n 8 \
  --use_peft=true --lora_r=32 --lora_alpha=64 --learning_rate=1e-4 --moe_balancing=none \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --merge_expert_lora_on_save=true \
  --output_dir=/data/checkpoints/qwen3-next-80b-a3b-lora
```

The first four targets are the attention ones, and they adapt the 12 layers that use full attention. The other
three targets go to Halo's grouped expert LoRA, and `merge_expert_lora_on_save` folds both halves into each
save.

If you only want an adapter for attention, drop the last three targets and that flag, and then run
`halo run merge-peft-adapters` on the result. The router stays frozen under these targets, so there is no
routing to balance.

### MTP head

A normal run drops the release's `mtp.*` multi-token-prediction head, so its checkpoints don't have one. To
keep a head that a server can use for drafting, train it beside the model:

```bash
halo launch sft examples/sft/qwen3_next/qwen3-next-80b-a3b-ultrachat-ep.yaml -n 8 \
  --mtp_loss_weight=0.3 --mtp_loss_type=soft --mtp_train_scope=detached \
  --output_dir=/data/checkpoints/qwen3-next-80b-a3b-mtp
```

`detached` trains the head without changing the model's own objective. `soft` fits the head to the model's
next-token distribution. On Qwen3.6-35B-A3B, `soft` held the release head's acceptance and `hard` lowered it
([MTP heads](../../agent-docs/optimization/mtp-heads.md#hard-and-soft) ↗). Neither has run on the Qwen3-Next
release.

### GRPO

You can't train Qwen3-Next with online or async GRPO ([Limits](#limits)). Use
[Offline GRPO](../training-methods/offline-grpo.md) instead. It trains on pre-generated, scored
completions and doesn't require a server.

## Settings that matter

- **Attention.** Keep `attn_implementation: flash_attention_2`. The recipe pins this for its packed rows, on
  Blackwell and Hopper alike. If you are not packing rows, you can use FA4 on Blackwell.
- **Packing.** Packed documents are only kept separate by the `fla` and `causal-conv1d` kernels. They are
  installed in the images. Halo refuses `packing` where they are missing.
- **Router balancing.** If you leave `moe_balancing` unset, you get `aux_loss`, which balances through the
  loss, and the model exports as it trained. `bias_update` raises because the router has no bias slot.
  `bias_update_transient` only balances during training. If two experts are very close in score, they can then
  be picked differently by the trainer and the server.
- **Chat template.** The recipe pins `qwen3-multiturn.jinja`, which drops system turns and writes replies with
  no think block. The save carries this template, so serve with it. Without the think block, replies are much
  worse on Qwen3.6-35B-A3B. On this model that is not measured, so check the first `loss` values.

## Limits

- There is no CP, because the linear-attention layers can't be split across ranks along the sequence.
- There is no TP or pipeline parallelism, because this model family has no TP attention entry and no stage
  spec. Both are refused by name.
- Expert adapters are refused when `expert_tensor_parallel_size` is greater than 1. Attention LoRA under pure
  ETP has not been tested on this family.
- Online RL is not supported. Both of the engines load the per-expert names, but no weight sync into either
  has been validated, so Halo refuses online and async GRPO at startup, before the model is loaded.

## Export and serve

The gathered save splits the experts back into one tensor per expert, as the hub stores them. Transformers reads
it directly, and so do the loaders of vLLM and SGLang. You can smoke-test it with `AutoModelForCausalLM`
([snippet](README.md#smoke-test-a-checkpoint)). Then serve it from the [host](README.md#serve-from-the-host)
with vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/qwen3-next-80b-a3b-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

No test has served an export of this family on either engine, so compare a few replies with the smoke test's.

## Reference

- [Qwen3-Next model notes](../../agent-docs/models/qwen3-next.md) ↗: the EP layer, the checkpoint layout, each
  refused mode with its reason
- [SFT](../training-methods/sft.md) and [Offline GRPO](../training-methods/offline-grpo.md)
- [Model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)
