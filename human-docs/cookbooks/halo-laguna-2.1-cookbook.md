# Laguna 2.1 Cookbook

Poolside's [Laguna S 2.1](https://huggingface.co/poolside/Laguna-S-2.1) and
[Laguna XS 2.1](https://huggingface.co/poolside/Laguna-XS-2.1) use a sigmoid router with a correction
bias to route to 256 experts plus a shared expert. S has 48 layers and selects ten experts per token; XS
has 40 layers and selects eight.

## Support

See the Laguna S / XS 2.1 row in the [Supported Matrix](../supported-matrix.md#model-families) for the
modes. Online RL is only supported on vLLM ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoints:** `poolside/Laguna-S-2.1` and `poolside/Laguna-XS-2.1`, loaded through the hub's
  remote code at a pinned revision.
- **GPUs:** S runs at EP8 on eight GPUs (32 experts per GPU) or EP4 on four. XS runs on one GPU.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

Laguna S on eight GPUs:

```bash
halo launch sft examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/laguna-s-2.1-sft
```

The recipe trains without gradient checkpointing, and this shape has not been run on the full-size model.
Its fit on a B300 is calculated, not measured: about 114 GB of activations per row, plus about 75 GB of
state. On smaller GPUs, add `--gradient_checkpointing=true`. On four GPUs, launch with `-n 4` and add
`--expert_parallel_size=4 --max_length=2048 --gradient_accumulation_steps=8` to keep the same tokens per
step. EP4 on eight GPUs is rejected at startup.

A full fine-tune of Laguna XS on a single GPU, using the `flash_adamw` optimizer to fit in one B300:

```bash
halo launch sft examples/sft/laguna/laguna-xs-2.1-ultrachat.yaml \
  --output_dir=/data/checkpoints/laguna-xs-2.1-sft
```

### Other layouts

- Pure ETP2 on Laguna S, which passes tiny-model GPU tests only: in the full fine-tune command replace
  `-n 8` with `-n 4 --expert_parallel_size=1 --expert_tensor_parallel_size=2 --max_length=2048
  --gradient_accumulation_steps=8 --gradient_checkpointing=true`.

### LoRA

```bash
halo launch sft examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --merge_expert_lora_on_save=true \
  --output_dir=/data/checkpoints/laguna-s-2.1-lora
```

These targets adapt attention and the experts. `halo run merge-peft-adapters` merges the expert
adapters afterwards, or `merge_expert_lora_on_save` folds them into each save.

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. This setup serves the SFT checkpoint of Laguna S (about
118B parameters) from vLLM on GPUs 0–3 and trains at EP4 with `flash_adamw` on GPUs 4–7. On the host:

```bash
VLLM_MODEL=/data/checkpoints/laguna-s-2.1-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 VLLM_ENABLE_R3=1 \
VLLM_TOOL_PARSER=poolside_v1 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template, set `dataset`, `environment_type` and `rewards`, then
launch:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml laguna-grpo.yaml
CUDA_VISIBLE_DEVICES=4,5,6,7 halo launch grpo/environmental laguna-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/laguna-s-2.1-sft/checkpoint-<step> \
  --trust_remote_code=true --attn_implementation=sdpa \
  --expert_parallel_size=4 --optim=flash_adamw \
  --routing_replay=rollout --beta=0.0 \
  --output_dir=/data/checkpoints/laguna-s-2.1-grpo
```

`routing_replay: rollout` is experimental. It passed on Laguna-XS-2.1 at EP2, but Laguna S at EP4 has not been run
with it. To train without replay, drop `VLLM_ENABLE_R3=1` and `--routing_replay=rollout`.

## Settings that matter

- **Attention.** Keep `attn_implementation: sdpa`. The pinned modeling code only passes the sliding
  window through the attention mask, which flash attention ignores, so a flash kernel would run the
  sliding-window layers as full attention. Through the remote code, Halo uses SDPA with a warning if
  you don't set the key, and refuses a flash label. SDPA doesn't allow `padding_free`, so the recipes
  use `packing`.
- **Pad and EOS tokens.** `pad_token: "〈|PAD|〉"` and `eos_token: "〈|EOS|〉"` use the CJK angle
  brackets U+3008 and U+3009, not ASCII `<` and `>`, which would add new tokens without an error.
- **Remote code.** The recipes set `trust_remote_code: true` and pin `model_revision` to the
  revisions Halo validated against.
- **Router balancing.** `auto` picks `aux_loss`, but the released checkpoints set
  `router_aux_loss_coef: 0.0`, so the term stays off unless you set a coefficient in
  `model_init_kwargs`. `bias_update` trains the router's own correction bias, which ships in the
  checkpoint.
- **Tool parser.** Set `VLLM_TOOL_PARSER=poolside_v1` for vLLM. The default `hermes` leaves Laguna's
  tool calls as text and the run stops by its second round.

## Limits

- Laguna attention can't be used with CP or TP, since it has no wrapper for either.
- Pipeline parallelism passes tiny-model GPU tests only. It cuts only on whole four-layer attention
  periods and refuses a nonzero aux-loss coefficient (the released checkpoints ship `0.0`).
- There is no SGLang weight sync. SGLang 0.5.22's Laguna loader expects every expert weight in every
  update, which a chunked update can't provide, so online RL runs on vLLM.
- vLLM 0.32.0 drops the exported correction bias, so a model trained with `bias_update` never serves
  on the trained bias there.

## Export and serve

Gathered saves use the hub's per-expert layout. You can smoke-test with `AutoModelForCausalLM`, passing
`trust_remote_code=True` to both `from_pretrained` calls ([snippet](README.md#smoke-test-a-checkpoint)).
To serve from the [host](README.md#serve-from-the-host), run vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/laguna-s-2.1-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 \
VLLM_TOOL_PARSER=poolside_v1 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

## Reference

- [Laguna model notes](../../agent-docs/models/laguna.md) ↗: routing, the hub key spellings, why CP and
  TP are missing
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [Laguna S 2.1](https://huggingface.co/poolside/Laguna-S-2.1),
  [Laguna XS 2.1](https://huggingface.co/poolside/Laguna-XS-2.1)
