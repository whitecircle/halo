# LFM-2 MoE Cookbook

Liquid AI's [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) and
[LFM2-24B-A2B](https://huggingface.co/LiquidAI/LFM2-24B-A2B) mix short-convolution layers with
full-attention layers. They use a sigmoid router with selection bias to pick four experts per token,
out of 32 on the 8B and 64 on the 24B. This page also covers the distillation recipes for the family's
dense models, LFM2.5-1.2B and the vision-language LFM2.5-VL-1.6B.

## Support

Check the LFM-2 MoE row in the [Supported Matrix](../supported-matrix.md#model-families) for the available
modes. Both vLLM and SGLang are supported for online RL
([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoints:** `LiquidAI/LFM2.5-8B-A1B` and `LiquidAI/LFM2-24B-A2B`, both text-only. The dense ones are
  `LiquidAI/LFM2.5-1.2B-Instruct` and `LiquidAI/LFM2.5-VL-1.6B`.
- **GPUs:** the 8B runs at EP2 on two GPUs (16 experts per GPU) at 16,384 tokens, and the 24B runs at EP4 on four
  GPUs or EP8 on eight. The dense recipes are written for eight GPUs.
- **What ran:** async GRPO ran on LFM2-24B-A2B with two trainer GPUs, on vLLM at ep1, EP2 and TP2 and on SGLang at
  ep1 and EP2. On B300s, every two-GPU SFT and LoRA command below ran three steps on the 8B, and the four-GPU
  command on the 24B. The dense recipes have no full run on record.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

LFM2.5-8B-A1B on two GPUs:

```bash
halo launch sft examples/sft/lfm2/lfm2.5-8b-a1b-ultrachat-ep2.yaml -n 2 \
  --output_dir=/data/checkpoints/lfm2.5-8b-a1b-sft
```

LFM2-24B-A2B on four GPUs:

```bash
halo launch sft examples/sft/lfm2/lfm2.5-8b-a1b-ultrachat-ep2.yaml -n 4 \
  --model_name_or_path=LiquidAI/LFM2-24B-A2B --expert_parallel_size=4 \
  --output_dir=/data/checkpoints/lfm2-24b-a2b-sft
```

On eight GPUs, change these to `-n 8` and `--expert_parallel_size=8`. EP4 on eight GPUs is rejected at
startup.

The recipe leaves `report_to` at its default, `none`. To log to Weights & Biases, copy the recipe
and add `report_to: wandb`, since this field can't be overridden on the command line.

### Other layouts

Add one of these to the two-GPU full fine-tune command; a flag it already sets takes the new value.

- EP2 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP2, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=2`
- EP8 on eight GPUs, for more throughput: `-n 8 --expert_parallel_size=8`

TP shards only the full-attention layers (6 of 24 on the 8B), so per-GPU memory drops much less than half.

### LoRA

```bash
halo launch sft examples/sft/lfm2/lfm2.5-8b-a1b-ultrachat-ep2.yaml -n 2 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,out_proj \
  --output_dir=/data/checkpoints/lfm2.5-8b-a1b-lora
```

`out_proj` is also the output projection of every short-convolution block (18 of 24 layers on the 8B),
so this adapter trains both kinds of layer.

### Other methods

These recipes train the dense models. Two of them distill LFM2.5-1.2B from Qwen3-4B, on general chat and on
tool calls:

```bash
halo launch teacher-distill examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-uld.yaml -n 8 \
  --output_dir=/data/checkpoints/lfm2.5-1.2b-uld
halo launch teacher-distill examples/distillation/lfm2/distill-lfm2.5-1.2b-from-qwen3-4b-tools-uld-hybrid.yaml -n 8 \
  --output_dir=/data/checkpoints/lfm2.5-1.2b-tools-uld
```

The two models have different tokenizers, so the recipes use the `uld` and `uld_hybrid` losses, which compare
them on aligned text. Both train LoRA adapters and keep the teacher on every GPU. A row over 4,096 tokens on
either tokenizer is dropped. Image rows are refused.

The self-distillation recipe teaches LFM2.5-VL-1.6B from itself, with the answer shown only to the teacher pass.
Copy it:

```bash
cp examples/distillation/lfm2/self-distill-lfm2.5-vl-1.6b.yaml lfm2-vl-self-distill.yaml
```

Its `dataset` holds a placeholder. Set it to conversations in a `prompt` column with the reference answer in an
`answer` column, then launch:

```bash
halo launch self-distill lfm2-vl-self-distill.yaml -n 8 \
  --output_dir=/data/checkpoints/lfm2.5-vl-1.6b-self-distill
```

If your conversations are in another column, add `--conversation_field=<column>`. Rows may carry images.

Method page: [Distillation](../training-methods/distillation.md).

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. This setup serves the SFT checkpoint from
vLLM on GPUs 0–1 and trains on GPUs 2–3. On the host:

```bash
VLLM_MODEL=/data/checkpoints/lfm2.5-8b-a1b-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 \
VLLM_TOOL_PARSER=lfm2 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml lfm2-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`, then launch:

```bash
CUDA_VISIBLE_DEVICES=2,3 halo launch grpo/environmental lfm2-grpo.yaml -n 2 \
  --model_name_or_path=/data/checkpoints/lfm2.5-8b-a1b-sft/checkpoint-<step> \
  --expert_parallel_size=2 --beta=0.0 \
  --output_dir=/data/checkpoints/lfm2.5-8b-a1b-grpo
```

- **Effort levels.** The checkpoint's own template states no effort level. To draw levels on LFM2-24B-A2B, add
  `--chat_template=jinja-templates/lfm2/lfm2-reasoning-effort.jinja --force_chat_template=true` and start the server
  with `VLLM_CHAT_TEMPLATE=/jinja-templates/lfm2/lfm2-reasoning-effort.jinja`.
- **SGLang.** SGLang 0.5.22 can also serve and weight-sync LFM-2, and it finds the tool parser by itself. Add
  `--rollout_backend=sglang --rollout_server_url=http://localhost:30000` to the trainer.
- **Routing replay.** It is experimental. `--routing_replay=rollout` trains through the engine's own expert
  choices and needs `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` on the server.

## Settings that matter

- **Router balancing.** Sigmoid routing can collapse onto a few experts during SFT, so the recipe sets
  `moe_balancing: bias_update`, which `auto` also selects under EP. The updates go into the router's
  own `expert_bias`, which is saved in every checkpoint and used for routing in the served model. LFM-2
  has no router auxiliary loss. Without EP or grouped GEMM, nothing carries the bias, so freeze the
  router instead with `freeze_layers_patterns: ["*.feed_forward.gate.weight"]`. Online and environment
  GRPO turn balancing off, because a weight push carries no bias that moves.
- **Gradient checkpointing.** The SFT recipe runs 16,384-token packed rows without gradient checkpointing. A row
  holds about 43 GB of activations on the 8B and 70 GB on the 24B, by computation. That fits a B200 or B300. Use
  `--gradient_checkpointing=true` on 80 GB GPUs.
- **Tool parser.** You need `VLLM_TOOL_PARSER=lfm2` for vLLM. The default `hermes` leaves LFM-2's tool
  calls as text, and the run stops by its second round.

## Limits

- There is no CP, because the short-convolution layers can't split the sequence across ranks.
- There is no pipeline parallelism either, since the checkpoints tie their output head to the embeddings, which
  Halo refuses to split across stages.
- There is no reward or classification training, because transformers has no sequence-classification head for this
  family.
- There is no online or environment GRPO on LFM2.5-VL, because neither engine takes its weight sync.

## Export and serve

The gathered saves use the hub's per-expert layout (`experts.{i}.w1/w3/w2`), which both engines can load. You can
smoke-test with `AutoModelForCausalLM`, or `AutoModelForImageTextToText` for LFM2.5-VL
([snippet](README.md#smoke-test-a-checkpoint)). To serve, run SGLang on the [host](README.md#serve-from-the-host),
port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/lfm2.5-8b-a1b-sft/checkpoint-<step>" \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

The LFM2.5-1.2B runs save adapters. [Merge them](README.md#smoke-test-a-checkpoint) into the student before you
serve it.

## Reference

- [LFM-2 model notes](../../agent-docs/models/lfm2.md) ↗: the EP layer, packing across the conv
  layers, balancing
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B),
  [LFM2-24B-A2B](https://huggingface.co/LiquidAI/LFM2-24B-A2B),
  [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct),
  [LFM2.5-VL-1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B)
