# Gemma 4 MoE Cookbook

[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) is a text and image model that
routes each token to eight of its 128 experts. The shipped recipes train on text. The router lives
outside of the expert block, and the global attention layers use a 512-wide head, which no flash
kernel supports.

## Support

See the Gemma 4 MoE row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes,
and [Rollout engines](../supported-matrix.md#rollout-engines) for what online RL has run on vLLM and
SGLang.

- **Checkpoint:** `google/gemma-4-26B-A4B-it`.
- **GPUs:** eight at EP8, 16 experts per GPU, at 32,768 tokens. Online and environment GRPO train on two
  to four GPUs beside the rollout servers.
- **What ran:** the SFT, DPO, SMPO and reward recipes made short runs on the full checkpoint, and SFT at EP2 ran three
  steps on two B300s with 16,384-token rows. Embedding ran only as a benchmark config built from its recipe. Async
  GRPO ran on both engines at ep1, with and without LoRA, and at EP2. Online GRPO ran on vLLM at EP2. The
  self-distillation and offline GRPO recipes have no run on record, and image rows ran on tiny models only.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-sft
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP2 on two B300s, with shorter rows: `-n 2 --expert_parallel_size=2 --max_length=16384`
- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, for a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

### LoRA

```bash
halo launch sft examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-lora
```

These targets only adapt the language model. The names also exist on the vision tower's projections,
but PEFT can't adapt the wrapper class, so Halo skips those and logs a warning. To adapt the vision
tower as well, use `all-linear`.

### Images

Copy the SFT recipe:

```bash
cp examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml gemma4-images.yaml
```

Point its `dataset` at rows with images. The images can be in the message content, or in a column
that `images_field` names. Then launch with packing off, because images can't be packed:

```bash
halo launch sft gemma4-images.yaml -n 8 --packing=false \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-images
```

Rows with and without images can share a dataset. Add `--freeze_vision_tower=true` to train only the text
layers on them. The DPO, SMPO, reward, self-distillation and offline GRPO scripts read image rows too; the
row format is in [Dataset Formats](../../agent-docs/data/dataset-formats.md#sft-vlm) ↗.

### Other methods

All of these run at EP8. The preference and reward recipes train on 4,096-token pairs, and the DPO recipe
trains LoRA adapters:

```bash
halo launch dpo examples/preference/gemma4/dpo-gemma4-26b-a4b-tulu3-prefmix-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-dpo
halo launch smpo examples/preference/gemma4/smpo-gemma4-26b-a4b-tulu3-prefmix-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-smpo
halo launch reward/reward-model examples/reward/gemma4/rm-gemma4-26b-a4b-skywork-pref80k-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-reward
halo launch embedding examples/embedding/gemma4/embedding-gemma4-26b-a4b-gooaq-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-embedding
halo launch self-distill examples/distillation/gemma4/self-distill-gemma4-26b-a4b.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-self-distill
```

- **Reward.** The recipe trains without gradient checkpointing and reserves 96 GiB per GPU. On 80 GB GPUs
  add `--gradient_checkpointing=true`.
- **Embedding.** The recipe shows the EP path. A dense embedding model is the practical default.
- **Self-distillation.** The run stops on a row longer than `max_length`, 16,384 tokens in the recipe.

Offline GRPO also runs at EP8. Copy the recipe:

```bash
cp examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-gsm8k.yaml gemma4-offline-grpo.yaml
```

Its `dataset` holds a placeholder. Set it to your scored completions, then launch:

```bash
halo launch grpo/offline gemma4-offline-grpo.yaml -n 8 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-offline-grpo
```

Method pages: [Preference](../training-methods/preference.md),
[Reward and classification](../training-methods/reward-and-classification.md),
[Embedding](../training-methods/embedding.md), [Distillation](../training-methods/distillation.md),
[Offline GRPO](../training-methods/offline-grpo.md).

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. This is online GRPO on single-turn math with
a rule-based reward. On the host, serve the model on GPU 0:

```bash
VLLM_MODEL=google/gemma-4-26B-A4B-it VLLM_CUDA_DEVICES=0 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, train at EP2 on GPUs 1–2:

```bash
CUDA_VISIBLE_DEVICES=1,2 halo launch grpo/online \
  examples/grpo/online/gemma4/online-grpo-gemma4-26b-a4b-dapo-math.yaml -n 2 \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-online-grpo
```

You can train code against White Circle policies the same way. The
[White Circle cookbook](halo-whitecircle-cookbook.md) does this with
`examples/grpo/online/whitecircle/gemma4-26b-a4b-code-whitecircle.yaml`.

The environment GRPO recipes train on code contests. This one is a full fine-tune at EP4 that uses two vLLM
servers, on GPUs 4–7. The server from above holds GPU 0 and port 8000, so stop it on the host first. Then
start these two on the SFT checkpoint:

```bash
export VLLM_MODEL=/data/checkpoints/gemma-4-26b-a4b-sft/checkpoint-<step>
export VLLM_CHAT_TEMPLATE=/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
export VLLM_TOOL_PARSER=gemma4 VLLM_REASONING_PARSER=gemma4
VLLM_CUDA_DEVICES=4,5 VLLM_TP=2 VLLM_PORT=8000 \
  docker compose -p gemma4-rollout-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 VLLM_PORT=8001 \
  docker compose -p gemma4-rollout-1 -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the recipe:

```bash
cp examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-full-ep4.yaml gemma4-grpo.yaml
```

Set its `dataset`, then launch on GPUs 0–3:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
  halo launch grpo/environmental gemma4-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/gemma-4-26b-a4b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/gemma-4-26b-a4b-grpo
```

The rest of the configs in `examples/grpo/environmental/gemma4/vllm/` use LoRA or ep1 instead. For the ep1
configs in `examples/grpo/environmental/gemma4/sglang/`, run SGLang on ports 30000 and 30001, with
`SGLANG_CHAT_TEMPLATE` set to the same file and `SGLANG_REASONING_PARSER=gemma4`.

## Settings that matter

- **Attention.** Leave `attn_implementation: sdpa` as is. Halo redirects any flash label to SDPA, and
  uses FlexAttention for the sliding-window layers and, when the rows are short, matmul attention for
  the global layers. At 16,384 tokens, this runs 3.9 times as fast as plain SDPA for full SFT (EP2 on
  two B300s).
- **Chat template.** The SFT, preference, self-distillation and offline GRPO recipes all use
  `gemma4-chat.jinja`. With thinking off, the template from the hub opens a served reply with an empty
  thought channel, but trains each reply without one. This file makes training write the channel as
  well. Use it for the 26B-A4B and 31B. The E2B and E4B use their stock template, which has no such gap
  ([details](../../agent-docs/models/gemma4.md#training-chat-template)).
- **Batch size.** Leave `per_device_train_batch_size: 1` and use `gradient_accumulation_steps` to scale.
  Packing builds a dense mask over the whole batch, which means its memory use grows with the square of
  `batch size × max_length`.
- **Precision.** `fp32_experts: true` is the default in the recipe. `fp32_non_ep_params` is refused when
  using EP, and `fp32_router` does nothing since the router is not in the EP layer.
- **No router balancing.** Leave `moe_balancing: none`. Gemma 4 doesn't come with an auxiliary loss, and
  if you explicitly set a bias mode, it raises.
- **RL.** The environment GRPO recipes set `use_chunked_grpo_logprobs: true` because of the 262k-token
  vocabulary. You also need `VLLM_TOOL_PARSER=gemma4` on their vLLM servers. With `hermes`, the tool
  calls are left as text, and the run stops by its second round.

## Limits

- There is no CP or TP, since Gemma 4 attention has no wrapper for either.
- There is no pipeline parallelism, since Gemma 4 models can carry per-layer embeddings and shared key-value
  layers, which a stage cut would break.
- `padding_free` is refused, since no variable-length kernel serves this attention. Use `packing`.
- Image runs refuse `packing` and `train_on_last_assistant_only`. Audio rows are refused, because the 26B-A4B
  has no audio input.
- Embedding, online GRPO and environment GRPO train on text only.
- There is no routing replay. Halo refuses `routing_replay` for Gemma 4 on both engines, so don't set
  `VLLM_ENABLE_R3` or `SGLANG_ENABLE_R3`.

## Export and serve

Gathered saves are written as the fused expert pair that both engines read. You can smoke-test them
with `AutoModelForImageTextToText` and `AutoProcessor`, which also accept images
([snippet](README.md#smoke-test-a-checkpoint)). To serve from the
[host](README.md#serve-from-the-host), run SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/gemma-4-26b-a4b-sft/checkpoint-<step>" \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

SGLang weight sync needs this repo's SGLang image, which patches the Gemma 4 router.

## Reference

- [Gemma 4 model notes](../../agent-docs/models/gemma4.md) ↗: the attention path and its benchmarks, the
  precision flags, why CP and TP are missing
- [Online GRPO](../training-methods/online-grpo.md) and
  [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/google/gemma-4-26B-A4B-it)
