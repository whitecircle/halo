# Qwen3 MoE Cookbook

[Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) is a text MoE with 128
routed experts. It activates eight per token and uses full attention on every layer. Qwen3 MoE is the reference
MoE family in Halo: EP, TP, CP, expert TP and pipeline parallelism all run on it. No recipe ships for it, so this
page carries the config.

## Support

See the Qwen3 MoE row of the [Supported Matrix](../supported-matrix.md#model-families) for every mode,
and [Rollout engines](../supported-matrix.md#rollout-engines) for the online RL runs on each engine.

- **Checkpoint:** `Qwen/Qwen3-30B-A3B-Instruct-2507`, pinned below.
- **GPUs:** four at EP4, 32 experts per GPU, at 8,192 tokens. EP8 on eight GPUs puts 16 on each.
- **What ran:** on the released checkpoint, every four-GPU SFT, LoRA, SMPO and reward command below for three steps
  on B300s, online GRPO on vLLM, environment GRPO on vLLM and SGLang, and a 20-step pipeline check at `pp2` × `ep4`.
  A benchmark step at EP8 trained 14,063 tokens/s per GPU on eight B300s, with batches of eight 4,096-token rows.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

Save this as `qwen3-moe-sft.yaml` in the repo root:

```yaml
model_name_or_path: Qwen/Qwen3-30B-A3B-Instruct-2507
model_revision: 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
moe_balancing: aux_loss

dataset:
- HuggingFaceH4/ultrachat_200k@train_sft
conversation_field: messages
test_size: 0.01
assistant_message_template: "<|im_start|>assistant\n"
pad_token: <|endoftext|>
eos_token: <|im_end|>

expert_parallel_size: 4
fp32_router: true

packing: true
max_length: 8192
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 8

learning_rate: 5.0e-06
lr_scheduler_type: cosine
warmup_steps: 32
num_train_epochs: 1.0

save_steps: 1000
save_total_limit: 1
save_only_model: true
eval_strategy: steps
eval_steps: 300
logging_steps: 1
report_to: wandb
remove_unused_columns: false
output_dir: /data/checkpoints/qwen3-30b-a3b-sft
```

```bash
halo launch sft qwen3-moe-sft.yaml -n 4
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP8 on eight GPUs, for fewer experts per GPU: `-n 8 --expert_parallel_size=8`
- EP4 + CP2, for long sequences: `--context_parallel_size=2 --packing=false`
- EP4 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP4, experimental, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=4`
- EP4 on the Mixture-of-Kittens kernels, B300 only: `--moe_backend=mok`

### LoRA

```bash
halo launch sft qwen3-moe-sft.yaml -n 4 \
  --use_peft=true --learning_rate=1e-4 --moe_balancing=none \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj \
  --output_dir=/data/checkpoints/qwen3-30b-a3b-lora
```

The router is frozen here, so there is no routing to balance. To train the experts as well, add
`gate_proj,up_proj,down_proj` to the list of target modules. Under EP the experts are trained as grouped
expert adapters. Use `--merge_expert_lora_on_save=true` to save a merged checkpoint, or run
`halo run merge-peft-adapters` on the saved adapter later.

### Other methods

The dense preference and reward recipes read public pairs and pin no chat template, so they take this model with
three overrides:

```bash
halo launch smpo examples/preference/qwen3_5/smpo-qwen3.5-9b-tulu3-prefmix.yaml -n 4 \
  --model_name_or_path=Qwen/Qwen3-30B-A3B-Instruct-2507 --expert_parallel_size=4 --fp32_router=true \
  --output_dir=/data/checkpoints/qwen3-30b-a3b-smpo
halo launch reward/reward-model examples/reward/qwen3_5/rm-qwen3.5-9b-skywork-pref80k.yaml -n 4 \
  --model_name_or_path=Qwen/Qwen3-30B-A3B-Instruct-2507 --expert_parallel_size=4 --fp32_router=true \
  --output_dir=/data/checkpoints/qwen3-30b-a3b-rm
```

See [Preference](../training-methods/preference.md) and
[Reward and classification](../training-methods/reward-and-classification.md) for the methods.

### GRPO

Before you start, read [Before a GRPO run](README.md#before-a-grpo-run). For single-turn tasks with a
checkable answer, you need one vLLM server for [online GRPO](../training-methods/online-grpo.md). On the
host:

```bash
VLLM_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 VLLM_CUDA_DEVICES=0 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

This template trains on competition math with an exact-answer reward. Run it in the training
container:

```bash
CUDA_VISIBLE_DEVICES=1,2 halo launch grpo/online examples/grpo/online/rlvr-online-grpo-template.yaml -n 2 \
  --model_name_or_path=Qwen/Qwen3-30B-A3B-Instruct-2507 --expert_parallel_size=2 --moe_balancing=none \
  --output_dir=/data/checkpoints/qwen3-30b-a3b-online-grpo
```

If the model solves too few prompts for GRPO to get signal from the group, add `--use_sdpg=true` to use
[online SDPG](../training-methods/distillation.md#online-sdpg).

For multi-turn tasks, use environment GRPO. Stop the server above, then serve the SFT checkpoint on GPUs 0–1:

```bash
VLLM_MODEL=/data/checkpoints/qwen3-30b-a3b-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 VLLM_ENABLE_R3=1 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml qwen3-moe-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`, then launch on GPUs 2–3:

```bash
CUDA_VISIBLE_DEVICES=2,3 halo launch grpo/environmental qwen3-moe-grpo.yaml -n 2 \
  --model_name_or_path=/data/checkpoints/qwen3-30b-a3b-sft/checkpoint-<step> \
  --expert_parallel_size=2 --moe_balancing=none --routing_replay=rollout --beta=0.0 \
  --output_dir=/data/checkpoints/qwen3-30b-a3b-grpo
```

`routing_replay: rollout` is experimental. It makes the trainer replay the server's expert choices. To train
without it, drop the flag and `VLLM_ENABLE_R3`.

For SGLang, add `--rollout_backend=sglang --rollout_server_url=http://localhost:30000` and launch the server
with `SGLANG_CUDA_DEVICES=0 SGLANG_ENABLE_R3=1 SGLANG_TOOL_PARSER=qwen25`.

## Settings that matter

- **Attention.** Leave `attn_implementation` unset for SFT. Halo picks FA4 if you are running on Blackwell and
  FA3 (or FA2) if you are running on Hopper.
- **Router balancing.** `aux_loss` uses the coefficient in the checkpoint, `router_aux_loss_coef`, which is
  0.001 here. `bias_update` raises, because the router has no bias slot. `bias_update_transient` only balances
  the router during training, and exported checkpoints are served without the bias.
- **Mixture-of-Kittens.** `moe_backend: mok` runs the expert exchange and the experts in a single kernel. It
  requires B300s and an image that you build using `make build-blackwell`
  ([Installation](../installation.md)). It also pads every step to the full token budget, so you should keep
  `packing: true`. A single MoE layer at EP4 was measured to run at 0.90× the speed of DeepEP at 8,192 tokens
  per GPU and 0.98× at 16,384. No whole step has been measured, so measure your own before you switch
  ([Mixture-of-Kittens backend](../../agent-docs/parallelism/expert-parallelism.md#mixture-of-kittens-backend)
  ↗).
- **Shared prefixes.** If many rows in your dataset start with the same long document, you can use
  `tree_packing: true` with `tree_share_markers` to store the document only once per packed row
  ([Tree Packing](../../agent-docs/optimization/tree-packing.md) ↗).
- **Tool and reasoning parsers.** Qwen3 tool calls parse with vLLM's default `hermes` parser. Do not set
  `VLLM_REASONING_PARSER`, because the `qwen3` parser returns the 2507 checkpoint's plain answers as
  reasoning. On SGLang, set `SGLANG_TOOL_PARSER=qwen25`. The default `auto` cannot read the 2507 chat template
  and turns off the parser with a single line of logging. The trainer then refuses to start on an environment
  that uses tools
  ([Tool parsers on SGLang](../../agent-docs/infrastructure/rollout-servers.md#tool-parsers-on-sglang) ↗).

## Limits

- EP4 is rejected at startup on eight GPUs. Use EP8, or EP4 with `--expert_tensor_parallel_size=2`.
- Pipeline parallelism requires `moe_balancing: none`, since the stage split drops the aux loss and the router has
  no bias slot.
- LoRA is refused under TP, EP + TP and PP. Expert adapters are also refused with expert TP.
- Mixture-of-Kittens runs pure EP at 1, 4 or 8 only. It refuses expert LoRA, `fp32_experts`, TP, expert TP, CP and
  PP.

## Export and serve

The gathered save writes the hub's per-expert layout, which transformers, vLLM and SGLang read
directly. You can smoke-test it with `AutoModelForCausalLM`
([snippet](README.md#smoke-test-a-checkpoint)). Both pinned engines have served the hub checkpoint and
taken its weight sync, but neither has a recorded run on a trained export, so check the first one
you serve. To serve it from the [host](README.md#serve-from-the-host), run SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/qwen3-30b-a3b-sft/checkpoint-<step>" \
SGLANG_CUDA_DEVICES=0 SGLANG_TOOL_PARSER=qwen25 \
  docker compose -f docker-compose.sglang.yml up -d
```

To serve 4-bit weights on vLLM, quantize the save in the training container:

```bash
halo run quantize-to-lowp --input_dir /data/checkpoints/qwen3-30b-a3b-sft/checkpoint-<step> \
  --output_dir /data/models/qwen3-30b-a3b-nvfp4 --format nvfp4 --export_format compressed-tensors
```

Then serve `/data/models/qwen3-30b-a3b-nvfp4` with vLLM and `VLLM_MOE_BACKEND=auto`, since the compose default is for
bf16 weight sync. On one H200 this export of the released checkpoint raised the held-out loss by 0.0063
([Low-precision compute](../../agent-docs/optimization/low-precision-moe-kernels.md#serving-the-export-with-vllm) ↗).

## Reference

- [Qwen3 model notes](../../agent-docs/models/qwen3.md) ↗: the EP layer, CP and TP, balancing
- [SFT](../training-methods/sft.md), [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
