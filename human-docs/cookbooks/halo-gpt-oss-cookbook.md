# GPT-OSS Cookbook

[GPT-OSS](https://huggingface.co/openai/gpt-oss-20b) is OpenAI's open-weight MoE, released in two text-only
sizes, 20B and 120B. The 20B has 32 experts and the 120B has 128, and both pick four per token. Its attention
uses a learned per-head "sink" logit, which not every kernel supports.

## Support

See the GPT-OSS row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes,
and [Rollout engines](../supported-matrix.md#rollout-engines) for online RL with vLLM and SGLang.

- **Checkpoints:** the SFT recipes load OpenAI's own `openai/gpt-oss-20b` and `openai/gpt-oss-120b`, and Halo
  decodes their MXFP4 experts to bf16 at load. The other recipes load the BF16 mirror of the 20B,
  `unsloth/gpt-oss-20b-BF16`.
- **GPUs:** eight at EP8 for the 20B, four experts per GPU, at 8,192 tokens. The 120B recipe spans two eight-GPU
  nodes at EP16, which H100 or H200 need. At EP8 on eight B300s its memory fits, last checked on code before 1.2.0.
- **What ran:** on Halo 1.2.0, short runs of the 20B on B300s covered SFT on one and two eight-GPU nodes, the
  pipeline recipe, and the DPO, SMPO, reward, classification, embedding, self-distillation and offline GRPO
  recipes. One node at EP8 trained 19,989 tokens/s per GPU at 63.1 GiB, on packed 8,192-token rows with
  `moe_balancing: bias_update` and no gradient checkpointing. Online GRPO ran at EP2 on vLLM, and environment
  GRPO on both engines. The two-node 120B recipe has no recorded run.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/gptoss/gptoss-20b-multinode-ep.yaml -n 8 \
  --expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true \
  --output_dir=/data/checkpoints/gpt-oss-20b-sft
```

These overrides adapt the shipped two-node EP16 recipe to run on a single eight-GPU node. They also turn on
grouped GEMM, which is faster at EP8. Keep them on two nodes too: EP8 inside each node ran 4.5 times as fast as
EP16 across two nodes of B300s.

The 120B on eight B300s:

```bash
halo launch sft examples/sft/gptoss/gptoss-120b-multinode-ep.yaml -n 8 \
  --expert_parallel_size=8 --ep_scope=node \
  --output_dir=/data/checkpoints/gpt-oss-120b-sft
```

On H100 or H200 the 120B needs two nodes. Run this on each, with its own `NODE_RANK`
([Clusters](../clusters.md#the-launch-pattern)):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/gptoss/gptoss-120b-multinode-ep.yaml \
  --output_dir=/data/checkpoints/gpt-oss-120b-sft
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP8 + CP2, for long sequences: `--context_parallel_size=2 --packing=false`
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, to place experts on four ranks and split each one in two: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

On two nodes, `examples/sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml` runs pipeline parallelism with one stage per
node and EP8 inside each stage. Launch it like the 120B recipe. On a fast link, EP8 with data parallelism is faster
([Clusters](../clusters.md#pipeline-parallelism-across-nodes)).

### LoRA

```bash
halo launch sft examples/sft/gptoss/gptoss-20b-multinode-ep.yaml -n 8 \
  --expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true \
  --use_peft=true --lora_r=64 --lora_alpha=128 --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj,gate_up_proj,down_proj \
  --lora_modules_to_save=embed_tokens,lm_head,router --merge_expert_lora_on_save=true \
  --output_dir=/data/checkpoints/gpt-oss-20b-lora
```

The expert targets (`gate_up_proj`, `down_proj`) go to Halo's grouped expert LoRA, which
`merge_expert_lora_on_save` folds into each save. Without that flag, train on the BF16 mirror, because
`halo run merge-peft-adapters` can't merge an adapter into the release's MXFP4 experts. An adapter trained with
neutralized sinks (the SFT default) merges with them neutralized.

### Other methods

Each of these trains the 20B's BF16 mirror at EP8 on public data:

```bash
halo launch dpo examples/preference/gptoss/dpo-gptoss-20b-tulu3-prefmix-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-dpo
halo launch smpo examples/preference/gptoss/smpo-gptoss-20b-tulu3-prefmix-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-smpo
halo launch reward/reward-model examples/reward/gptoss/rm-gptoss-20b-skywork-pref80k-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-rm
halo launch classification examples/classification/gptoss/clf-gptoss-20b-mage-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-clf
halo launch embedding examples/embedding/gptoss/embedding-gptoss-20b-gooaq-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-embedding
halo launch self-distill examples/distillation/gptoss/self-distill-gptoss-20b.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-self-distill
```

DPO trains LoRA on attention, so its reference is the base model with the adapter turned off. If you do a full
fine-tune under EP, pass `--use_peft=false --precompute_ref_log_probs=true`. Otherwise every GPU has to hold a
second whole model.

Offline GRPO trains the same mirror at EP8. Copy the recipe:

```bash
cp examples/grpo/offline/gptoss/offline-grpo-gptoss-20b-gsm8k.yaml gpt-oss-offline-grpo.yaml
```

Its `dataset` is a placeholder. Set it to your scored completions, which
[Offline GRPO](../training-methods/offline-grpo.md#data) shows how to build, then launch:

```bash
halo launch grpo/offline gpt-oss-offline-grpo.yaml -n 8 \
  --output_dir=/data/checkpoints/gpt-oss-20b-offline-grpo
```

Method pages: [Preference](../training-methods/preference.md),
[Reward and classification](../training-methods/reward-and-classification.md),
[Embedding](../training-methods/embedding.md) and [Distillation](../training-methods/distillation.md).

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. For a single-turn task with a checkable
answer, start one vLLM server for [online GRPO](../training-methods/online-grpo.md). On the host:

```bash
VLLM_MODEL=unsloth/gpt-oss-20b-BF16 VLLM_CUDA_DEVICES=0 VLLM_TOOL_CALLING_FLAGS= \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container:

```bash
CUDA_VISIBLE_DEVICES=1,2 halo launch grpo/online \
  examples/grpo/online/gptoss/online-grpo-gptoss-20b-ep-smoke.yaml -n 2 \
  --output_dir=/data/checkpoints/gpt-oss-20b-online-grpo
```

This run takes three steps on GSM8K and doesn't save anything. For a real run you have to add `--max_steps`
and `--save_strategy=steps`.

The environment GRPO recipes train on code contests. The one below is a full fine-tune at EP4 with two vLLM
servers on GPUs 0–3. Stop the server you started above. Then start these servers to serve the SFT checkpoint:

```bash
export VLLM_MODEL=/data/checkpoints/gpt-oss-20b-sft/checkpoint-<step>
export VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja
export VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text
export VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss
VLLM_CUDA_DEVICES=0,1 VLLM_TP=2 VLLM_PORT=8000 \
  docker compose -p gptoss-rollout-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_CUDA_DEVICES=2,3 VLLM_TP=2 VLLM_PORT=8001 \
  docker compose -p gptoss-rollout-1 -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the recipe:

```bash
cp examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-full-ep4.yaml gpt-oss-grpo.yaml
```

Set its `dataset`, then launch on GPUs 4–7:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 DIST_NCCL_TIMEOUT_MINUTES=60 \
  halo launch grpo/environmental gpt-oss-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/gpt-oss-20b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/gpt-oss-20b-grpo
```

The other configs in `examples/grpo/environmental/gptoss/vllm/` use either LoRA or ep1. If you're using one of
the ep1 configs, start your servers with `VLLM_ENABLE_R3=1` too, because these configs use routing replay.

If you'd rather run the same task on SGLang, use the configs in `examples/grpo/environmental/gptoss/sglang/`.
Start their servers on ports 30000 and 30001 with `SGLANG_TP=2`, `SGLANG_CHAT_TEMPLATE` set to the same
harmony file, `SGLANG_REASONING_PARSER=gpt-oss` and `SGLANG_ENABLE_R3=1`.

### Low-precision training

```bash
halo launch sft examples/sft/gptoss/gptoss-20b-multinode-ep.yaml -n 8 \
  --expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true --lowp_precision=mxfp4 \
  --output_dir=/data/checkpoints/gpt-oss-20b-mxfp4-qat
```

The command runs every forward with the experts rounded to MXFP4. That way, the weights adapt to it.

It is experimental, and it does not save any time. On eight H200s, it ran at 0.99× the speed of bf16
([Low-precision compute](../../agent-docs/optimization/low-precision-moe-kernels.md#the-simulated-path) ↗).

## Settings that matter

- **Chat template.** SFT uses `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` with
  `force_chat_template: true`. The SFT completion marker doesn't match any turn in `gpt-oss-harmony.jinja`, so
  with that template you would train on nothing and the loss would stay near zero. RL uses harmony, and the
  server must serve the same file.
- **Attention sinks.** SFT neutralizes the sinks (`reset_sinks: true`, which is the default) and then saves
  them in this state. RL sets `reset_sinks: false` to keep them live but frozen, so the trainer scores using
  the same sinks that the server uses. If you want to use the pretrained sinks in GRPO, then you should also
  run SFT with `--reset_sinks=false`.
- **Router balancing.** The released configs set `router_aux_loss_coef: 0.9`, and that drowns out the loss.
  The `multinode-ep` and DPO recipes set it to `0.001` in `model_init_kwargs`. Do the same for any other run
  that uses `aux_loss` for balancing, which is what `auto` selects for GPT-OSS. If you set
  `--moe_balancing=bias_update` instead, it trains the router bias that comes with the release, and both
  engines serve it from the checkpoint. Online and environment GRPO turn balancing off, because a weight push
  carries no bias that moves.
- **RL rollouts.** The environment GRPO recipes set `rollout_stop_tokens: ["<|call|>"]`. Without this stop, a
  turn can go on past its tool call and the model writes the result itself.

## Limits

- An RL server must serve a BF16 checkpoint. Halo refuses a quantized server at startup, because vLLM's MXFP4
  loader doesn't accept a bf16 expert update
  ([GPT-OSS model notes](../../agent-docs/models/gpt-oss.md#configs) ↗).
- Live sinks (`reset_sinks: false`) require a kernel that supports them, so FA2, SDPA and CP are refused. On
  Blackwell, that kernel is FA4. On H100 or H200, you can use `--attn_implementation=eager` or
  `flex_attention`. Both of these hold the full score matrix, and they refuse `packing`, so memory limits the
  row length ([Known issues](../../agent-docs/optimization/flash-attention.md#known-issues) ↗).
- On Hopper, pass `--attn_implementation=flash_attention_3` to the DPO, SMPO, reward, classification and
  offline GRPO recipes. They pin FA4, which is only in the Blackwell image.
- Self-distillation holds about 65 GB of activations, so on an 80 GB GPU you need
  `--gradient_checkpointing=true`.
- QLoRA doesn't work with EP. It only runs under plain data parallelism, and with stock experts.
- Pipeline parallelism requires `moe_balancing: bias_update` or `none`, because the stage split drops the aux
  loss.

## Export and serve

The gathered save is bf16 in the hub layout, so transformers, vLLM and SGLang can load it directly. Smoke-test
it with `AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)). Then serve it from the
[host](README.md#serve-from-the-host) with SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/gpt-oss-20b-sft/checkpoint-<step>" SGLANG_REASONING_PARSER=gpt-oss \
  docker compose -f docker-compose.sglang.yml up -d
```

`halo run quantize-to-lowp` produces an MXFP4 model in Halo's own block-scaled layout. No serving engine reads
that layout. The one that vLLM does read is refused for GPT-OSS, because its experts are stored fused.

```bash
halo run quantize-to-lowp --input_dir /data/checkpoints/gpt-oss-20b-mxfp4-qat/checkpoint-<step> \
  --output_dir /data/models/gpt-oss-20b-mxfp4 --format mxfp4 --verify
```

## Reference

- [GPT-OSS model notes](../../agent-docs/models/gpt-oss.md) ↗: sink policies, the expert layout, the vLLM serving
  flags
- [SFT](../training-methods/sft.md), [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b),
  [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)
