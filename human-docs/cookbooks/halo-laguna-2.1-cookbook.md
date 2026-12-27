# Laguna 2.1 Cookbook

Poolside's [Laguna S 2.1](https://huggingface.co/poolside/Laguna-S-2.1) and
[Laguna XS 2.1](https://huggingface.co/poolside/Laguna-XS-2.1) use a sigmoid router with a correction
bias to route to 256 experts plus a shared expert. S has 48 layers and selects ten experts per token; XS
has 40 layers and selects eight.

## Support

See the Laguna S / XS 2.1 row in the [Supported Matrix](../supported-matrix.md#model-families) for the
modes. Online RL is only supported on vLLM ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoints:** `poolside/Laguna-S-2.1` and `poolside/Laguna-XS-2.1`, loaded through the hub's remote code at a
  pinned revision.
- **GPUs:** S runs at EP8 on eight GPUs (32 experts per GPU) at 8,192 tokens, or at EP4 on four. XS runs on one GPU
  at 2,048 tokens.
- **What ran:** a Laguna S fine-tune on four B300s at 11,298 tok/s per GPU, on Halo 1.1.0 or earlier, and async GRPO
  on Laguna XS against vLLM at EP1 and EP2. The XS recipe ran three steps on one B300. The S recipe has no recorded
  run at its own shape and its fit is computed, so try a short run first. ETP, pipeline parallelism and LoRA pass GPU
  tests on a tiny model only.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

Laguna S on eight GPUs:

```bash
halo launch sft examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/laguna-s-2.1-sft
```

The recipe as-is doesn't use gradient checkpointing. Its fit on a B300 is calculated, not measured, and comes
to about 114 GB of activations plus about 75 GB of state. On smaller GPUs, add
`--gradient_checkpointing=true`.

A full fine-tune of Laguna XS on a single GPU, using the `flash_adamw` optimizer to make it fit on one B300:

```bash
halo launch sft examples/sft/laguna/laguna-xs-2.1-ultrachat.yaml \
  --output_dir=/data/checkpoints/laguna-xs-2.1-sft
```

### Other layouts

Add one of these to the Laguna S command. If the command already sets a flag, the new value replaces
it.

- Four GPUs at EP4, which keeps the same number of tokens per step:
  `-n 4 --expert_parallel_size=4 --max_length=2048 --gradient_accumulation_steps=8`
- Pure ETP8, which shards every expert instead of placing whole experts:
  `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, which splits the experts 4 ways across eight GPUs:
  `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

EP4 alone on eight GPUs is rejected at startup. If you have two 8-GPU machines, pipeline parallelism puts half
of the layers on each of them. PP refuses `flash_adamw`, so the command changes the optimizer. Run this on
both machines, changing only `NODE_RANK` ([Clusters](../clusters.md#the-launch-pattern)):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml \
  --pipeline_parallel_size=2 --pipeline_microbatches=8 \
  --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
  --gradient_checkpointing=true --optim=adamw_torch_fused \
  --output_dir=/data/checkpoints/laguna-s-2.1-pp2
```

### LoRA

```bash
halo launch sft examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --output_dir=/data/checkpoints/laguna-s-2.1-lora
```

These targets adapt attention and the routed experts. Merge the saved adapter into the hub checkpoint, which needs
its remote code:

```bash
halo run merge-peft-adapters --adapter_dir /data/checkpoints/laguna-s-2.1-lora/checkpoint-<step> \
  --output_dir /data/checkpoints/laguna-s-2.1-lora-merged --streaming --trust_remote_code
```

To write a merged checkpoint at every save instead, train with `--merge_expert_lora_on_save=true`.

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first.

This setup trains Laguna XS at EP2 on GPUs 2 and 3 against a server on one GPU, which is the layout that
passed on the full checkpoint.

On the host, start a server with the SFT checkpoint:

```bash
VLLM_MODEL=/data/checkpoints/laguna-xs-2.1-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0 \
VLLM_CHAT_TEMPLATE=/jinja-templates/laguna/laguna-reasoning-effort.jinja \
VLLM_TOOL_PARSER=poolside_v1 VLLM_REASONING_PARSER=poolside_v1 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml laguna-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`, and add `reasoning_effort: random` under `environment_kwargs`.
Then launch:

```bash
CUDA_VISIBLE_DEVICES=2,3 halo launch grpo/environmental laguna-grpo.yaml -n 2 \
  --model_name_or_path=/data/checkpoints/laguna-xs-2.1-sft/checkpoint-<step> \
  --trust_remote_code=true --attn_implementation=sdpa \
  --chat_template=jinja-templates/laguna/laguna-reasoning-effort.jinja --force_chat_template=true \
  --expert_parallel_size=2 --beta=0.0 \
  --output_dir=/data/checkpoints/laguna-xs-2.1-grpo
```

The trainer and the server must read the same template file. If you don't pass a `reasoning_effort`, vLLM
leaves the reasoning inside each reply. In that case, start the server with
`VLLM_EXTRA_ARGS="--default-chat-template-kwargs '{\"enable_thinking\": true}'"`.

With `beta: 0.0`, the KL term is dropped, so no second copy of the model is loaded. Laguna S takes the same
two commands with its own checkpoint, `VLLM_TP=4` on four GPUs and EP4 with `flash_adamw` on the other four.
GRPO on S has not been run.

To have the update replay the expert picks that the server made, start the server with `VLLM_ENABLE_R3=1` and
add `--routing_replay=rollout`. It is experimental, and it passed on Laguna XS at EP2.

## Settings that matter

- **Attention.** Leave `attn_implementation: sdpa` as is. The modeling code that Halo pins only applies the
  sliding window through the attention mask. Flash attention does not respect the mask, so it would run the
  sliding-window layers as full attention. Halo refuses flash labels with the remote code. SDPA does not allow
  `padding_free`, so the recipes use `packing`.
- **Pad and EOS tokens.** `pad_token: "〈|PAD|〉"` and `eos_token: "〈|EOS|〉"` use the CJK angle brackets U+3008
  and U+3009. If you used the ASCII `<` and `>`, you would be adding new tokens, without an error.
- **Remote code.** The recipes set `trust_remote_code: true` and pin `model_revision` to the revisions Halo
  was validated against. If you turn off remote code, transformers loads its own Laguna classes, which compute
  the same forward.
- **Router balancing.** `auto` gives you `aux_loss`, but the released checkpoints have
  `router_aux_loss_coef: 0.0`, so you need to set a coefficient in `model_init_kwargs` to get the term.
  `bias_update` trains the correction bias that the router itself uses, which ships in the checkpoint.
- **Tool parser.** For vLLM, set `VLLM_TOOL_PARSER=poolside_v1`. The default `hermes` tool parser leaves
  Laguna's tool calls as text and the run stops by its second round.

## Limits

- Attention in Laguna cannot be used with CP or TP, because there is no wrapper for either.
- Pipeline parallelism can only cut a model on whole four-layer attention periods, so S can be cut into up to
  12 stages, and XS into up to 10. Pipeline parallelism also refuses to work with adapters, and with a
  non-zero aux-loss coefficient.
- Expert adapters are refused under ETP.
- There is no SGLang weight sync. SGLang 0.5.22 has a loader for Laguna that expects every expert weight in
  every update, which is not possible with a chunked update, so online RL runs on vLLM.
- vLLM 0.32.0 drops the correction bias that is exported, so if you train with `bias_update`, the model never
  serves on the trained bias there. If you run GRPO on such a model, use `--routing_replay=rollout`.

## Export and serve

You can smoke-test a gathered save with `AutoModelForCausalLM`, passing `trust_remote_code=True` to both
`from_pretrained` calls ([snippet](README.md#smoke-test-a-checkpoint)). The gathered saves use the hub's
per-expert layout. To serve from the [host](README.md#serve-from-the-host), start vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/laguna-s-2.1-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 \
VLLM_TOOL_PARSER=poolside_v1 VLLM_REASONING_PARSER=poolside_v1 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

The reasoning parser splits a reply only when the request asks for thinking: send a `reasoning_effort`, or
`enable_thinking: true` in `chat_template_kwargs`.

## Reference

- [Laguna model notes](../../agent-docs/models/laguna.md) ↗: routing, the hub key spellings, the RL chat template,
  why CP and TP are missing
- [SFT](../training-methods/sft.md), [Async GRPO with Environments](../training-methods/async-grpo-environments.md),
  [Offline GRPO](../training-methods/offline-grpo.md)
- Model cards: [Laguna S 2.1](https://huggingface.co/poolside/Laguna-S-2.1),
  [Laguna XS 2.1](https://huggingface.co/poolside/Laguna-XS-2.1)
