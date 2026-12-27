# Qwen3-Next Cookbook

[Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) is a text-only MoE with 512 routed
experts plus a shared expert, and it activates ten per token. Of its 48 layers, 12 use full attention and 36 use
GatedDeltaNet linear attention. The routed experts hold 97% of its parameters.

## Support

See the Qwen3-Next row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes.
Online RL is not supported ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `Qwen/Qwen3-Next-80B-A3B-Instruct`. The Thinking release loads through the same class, but the
  recipe's chat template writes no think block, so give that model a template of its own.
- **GPUs:** eight at EP8, 64 experts per GPU, at 16,384 tokens. The expert weights, gradients and optimizer
  moments take about 77 GB per GPU before any activation, so the recipe needs B200s or B300s and does not fit an
  80 GB H100.
- **Disk:** about 163 GB for the download, and the same again for each full save.
- **What ran:** tiny models only. There, EP matches the reference model, and the tests for the export, the merged
  LoRA save and a resume under EP, ETP and EP+ETP pass. No run has trained the 80B checkpoint, and the memory
  figure above is computed. Try a few steps with `--max_steps=5` before a long run.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/qwen3_next/qwen3-next-80b-a3b-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3-next-80b-a3b-sft
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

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

The four attention targets adapt the 12 full-attention layers. The other three go to Halo's grouped expert LoRA,
and `merge_expert_lora_on_save` folds both halves into each save. For an attention-only adapter, drop the last
three targets and that flag, then merge the result with `halo run merge-peft-adapters`. The router stays frozen
under these targets, so there is no routing to balance.

### MTP head

A normal run drops the release's `mtp.*` multi-token-prediction head, so its checkpoints carry none. To keep a
head that a server can draft with, train it beside the model:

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

Qwen3-Next can't train with online or async GRPO ([Limits](#limits)), so use
[Offline GRPO](../training-methods/offline-grpo.md) instead, which trains on pre-generated, scored
completions and doesn't need a server.

## Settings that matter

- **Attention.** Keep `attn_implementation: flash_attention_2`, which the recipe pins for its packed rows on
  Blackwell and Hopper alike. Rows that are not packed can take FA4 on Blackwell.
- **Packing.** Packed documents stay apart only with the `fla` and `causal-conv1d` kernels, which the images hold.
  Halo refuses `packing` where they are missing.
- **Router balancing.** Unset, `moe_balancing` resolves to `aux_loss`, which balances through the loss and exports
  as it trained. `bias_update` raises because the router has no bias slot. `bias_update_transient` only balances
  training, so near-tied expert picks can then differ between trainer and server.
- **Chat template.** The recipe pins `qwen3-multiturn.jinja`, which drops system turns and writes replies with no
  think block. The save carries that template, so serve under it. Without the think block, replies read far worse
  on Qwen3.6-35B-A3B; on this model that is not measured, so check the first `loss` values.

## Limits

- There is no CP, because the linear-attention layers can't split the sequence across ranks.
- There is no TP or pipeline parallelism, because the family has no TP attention entry and no stage spec. Both are
  refused by name.
- Expert adapters are refused when `expert_tensor_parallel_size` is above 1. Attention LoRA under pure ETP is not
  tested on this family.
- Online RL is not supported. Both engines load the per-expert names, but no weight sync into either is validated, so
  Halo refuses online and async GRPO at startup, before loading the model.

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
