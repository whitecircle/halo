# GLM-4.7-Flash Cookbook

[GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) is a GLM-4 MoE Lite model. It has 64
routed experts plus a shared expert, and uses a sigmoid router that chooses four experts per token.
Its attention uses low-rank projections (MLA) to compress queries and keys. The release also includes
a multi-token-prediction (MTP) head for speculative decoding.

## Support

See the GLM-4 MoE Lite row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes and
[Rollout engines](../supported-matrix.md#rollout-engines) for online RL.

- **Checkpoint:** `zai-org/GLM-4.7-Flash`. The full-size GLM-4.5 and GLM-4.7 are another architecture, which
  Halo has no expert parallelism for.
- **GPUs:** eight at EP8, eight experts per GPU, at 30,720 tokens.
- **What ran:** the SFT recipe made a short run on the full checkpoint. Async GRPO ran on two trainer GPUs, on
  vLLM at ep1, EP2 and TP2 and on SGLang at ep1 and EP2. The MTP recipe itself has not been measured, and
  pipeline parallelism ran on tiny models only.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/glm4/glm-4.7-flash-ultrachat-ep.yaml -n 8 \
  --output_dir=/data/checkpoints/glm-4.7-flash-sft
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP8 + CP2, for long sequences: `--context_parallel_size=2 --packing=false`
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, for a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

EP+CP requires EP to fill the NVLink domain, so on eight GPUs, EP8 is the only EP size you can use
with CP.

### LoRA

```bash
halo launch sft examples/sft/glm4/glm-4.7-flash-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj \
  --output_dir=/data/checkpoints/glm-4.7-flash-lora
```

These targets adapt attention. Don't include the shared experts, because EP has no route for an adapter
on them.

### MTP head

This recipe trains the MTP head that ships with the release, over a frozen trunk, so that a server
can use it for drafting ([MTP heads](../../agent-docs/optimization/mtp-heads.md) ↗):

```bash
halo launch sft examples/sft/glm4/glm-4.7-flash-mtp-head-only.yaml -n 8 \
  --output_dir=/data/checkpoints/glm-4.7-flash-mtp-head
```

The run scores held-out rows before its first step and at its last, and exits non-zero if acceptance fell.
Expect that here: a separate fit at this learning rate, on other rows, fell from 0.7685 to 0.7649 acceptance.
Served on vLLM, it reached 0.7317 against the release head's 0.7450. After a non-zero exit the last checkpoint
holds the rejected head, so serve `zai-org/GLM-4.7-Flash` instead.

### GRPO

Start by reading [Before a GRPO run](README.md#before-a-grpo-run).

Then you can start the GRPO run on top of your SFT checkpoint. The trainer runs on GPUs 4 through 7, and vLLM
serves the SFT checkpoint on GPUs 0 through 3.

The template used for SFT does not render any tools. So for RL you use the upstream template that renders tool
calls, `jinja-templates/glm/glm-native.jinja`, and the server must be serving the same file. If your run draws
different reasoning effort levels, pin `jinja-templates/glm/glm4.7-reasoning-effort.jinja` on both sides
instead (see [Effort templates](../../agent-docs/training-methods/async-grpo/reasoning.md#effort-templates)
↗).

On the host:

```bash
VLLM_MODEL=/data/checkpoints/glm-4.7-flash-sft/checkpoint-<step> \
VLLM_CHAT_TEMPLATE=/jinja-templates/glm/glm-native.jinja VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 \
VLLM_TOOL_PARSER=glm47 VLLM_REASONING_PARSER=glm45 VLLM_ATTENTION_BACKEND=CUTLASS_MLA \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the template:

```bash
cp examples/grpo/environmental/environmental-grpo-template.yaml glm47-grpo.yaml
```

Set `dataset`, `environment_type` and `rewards`, then launch:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 halo launch grpo/environmental glm47-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/glm-4.7-flash-sft/checkpoint-<step> \
  --chat_template=jinja-templates/glm/glm-native.jinja --force_chat_template=true \
  --expert_parallel_size=4 --beta=0.0 \
  --output_dir=/data/checkpoints/glm-4.7-flash-grpo
```

- **Thinking.** The generation prompt in the template opens a `<think>` block, so the model thinks in rollouts
  even though SFT was done on the non-thinking render. Use `--rollout_thinking=false` for non-thinking
  rollouts.
- **SGLang.** Start the server with `SGLANG_ATTENTION_BACKEND=triton`, `SGLANG_REASONING_PARSER=glm45` and
  `SGLANG_CHAT_TEMPLATE` set to the same template file. In the trainer, use
  `--rollout_backend=sglang --rollout_server_url=http://localhost:30000`.
- **Routing replay.** With `--routing_replay=rollout`, you train through the engine's own expert choices. This
  is experimental and requires `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` on the server.

## Settings that matter

- **Attention.** The recipe pins GLM to `flash_attention_2`, which is also the default it would get on
  Blackwell. Halo uses FA2 for GLM's 256-wide latent attention, even with CP and `full_determinism`
  enabled ([why](../../agent-docs/optimization/flash-attention.md#model-specific-handling) ↗), to be
  safe. CP also refuses an explicit `sdpa` label.
- **Router balancing.** The recipe uses `moe_balancing: bias_update`, which is what `auto` would choose.
  It updates the router's own `e_score_correction_bias`, which is saved in every checkpoint, so the
  served model also routes on the trained bias. There is no auxiliary loss for the router to use
  instead. Online and environment GRPO turn balancing off, because a weight push carries no bias that
  moves.
- **Chat templates.** Multi-turn SFT uses `glm-chat.jinja`. The `glm-instruct.jinja` template raises an
  error if there's more than one assistant turn. The role token alone matches both thinking and
  non-thinking turns, so keep `assistant_message_template: "<|assistant|>"`.
- **Tool parser.** vLLM needs `VLLM_TOOL_PARSER=glm47`. The default `hermes` parser can't read GLM's
  tool calls, so the run stops by its second round.

## Limits

- On Blackwell, you must use an MLA attention backend that supports GLM's head size, on both engines. Set
  `VLLM_ATTENTION_BACKEND=CUTLASS_MLA` or `SGLANG_ATTENTION_BACKEND=triton`. The server exits at startup with
  the SGLang default.
- Pipeline parallelism has only passed GPU tests on tiny models.
- MTP head training runs under FSDP2, EP and ETP. It is refused with CP, TP, pipeline parallelism and
  adapters.
- There is no reward or classification training, because transformers does not have a sequence-classification
  head for this family.

## Export and serve

If your run used EP, its gathered saves have the hub's per-expert layout, which both engines can read.

A run without EP saves the checkpoint in the same layout it was loaded in. If that was the fused pair, you
need to run `halo run unfuse-moe-experts` before you can serve it.

First, smoke-test it with `AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)). Then serve it
from the [host](README.md#serve-from-the-host) with SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/glm-4.7-flash-sft/checkpoint-<step>" SGLANG_ATTENTION_BACKEND=triton \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

A checkpoint from the SFT recipe doesn't have an MTP head, so a server can't use it to draft. The checkpoint
from the MTP recipe does. Serve that one, or the release, with drafting enabled in vLLM. Prefix caching is
disabled because drafting can corrupt the cache:

```bash
VLLM_MODEL=/data/checkpoints/glm-4.7-flash-mtp-head/checkpoint-<step> VLLM_ATTENTION_BACKEND=CUTLASS_MLA \
VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1}' \
VLLM_PREFIX_CACHING_FLAG=--no-enable-prefix-caching \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

## Reference

- [GLM-4 model notes](../../agent-docs/models/glm4.md) ↗: the CP and TP plans for MLA, chat templates,
  serving
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/zai-org/GLM-4.7-Flash)
