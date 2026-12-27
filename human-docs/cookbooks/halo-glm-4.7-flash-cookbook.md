# GLM-4.7-Flash Cookbook

[GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) is a GLM-4 MoE Lite model with 64 routed
experts and a shared expert. It uses a sigmoid router that picks four experts per token, and its
attention compresses queries and keys through low-rank projections (MLA). The release also ships a
multi-token-prediction (MTP) head for speculative decoding.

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

EP+CP needs EP to fill the NVLink domain, so EP8 is the only EP size that pairs with CP on eight GPUs.

### LoRA

```bash
halo launch sft examples/sft/glm4/glm-4.7-flash-ultrachat-ep.yaml -n 8 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj \
  --output_dir=/data/checkpoints/glm-4.7-flash-lora
```

These targets adapt attention. Leave the shared experts out of the list, because EP has no route for an
adapter on them.

### MTP head

This recipe fits the MTP head the release ships, over a frozen trunk, so a server can draft with it
([MTP heads](../../agent-docs/optimization/mtp-heads.md) ↗):

```bash
halo launch sft examples/sft/glm4/glm-4.7-flash-mtp-head-only.yaml -n 8 \
  --output_dir=/data/checkpoints/glm-4.7-flash-mtp-head
```

The run scores held-out rows before its first step and at its last, and exits non-zero if acceptance fell.
Expect that here: a separate fit at this learning rate, on other rows, fell from 0.7685 to 0.7649 acceptance.
Served on vLLM, it reached 0.7317 against the release head's 0.7450. After a non-zero exit the last checkpoint
holds the rejected head, so serve `zai-org/GLM-4.7-Flash` instead.

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first. This setup serves the SFT checkpoint from
vLLM on GPUs 0–3 and trains on GPUs 4–7.

RL uses `jinja-templates/glm/glm-native.jinja`, the upstream template with tool calls, because the SFT
template renders no tools. The server must serve the same file. If the run draws effort levels, pin
`jinja-templates/glm/glm4.7-reasoning-effort.jinja` on both sides instead
([Effort templates](../../agent-docs/training-methods/async-grpo/reasoning.md#effort-templates) ↗). On the host:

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

- **Thinking.** The template's generation prompt opens `<think>`, so rollouts start in thinking mode, while SFT
  trained on the non-thinking render. To keep rollouts non-thinking, add `--rollout_thinking=false`.
- **SGLang.** Start the server with `SGLANG_ATTENTION_BACKEND=triton`, `SGLANG_CHAT_TEMPLATE` pointing at the same
  file, and `SGLANG_REASONING_PARSER=glm45`. Add
  `--rollout_backend=sglang --rollout_server_url=http://localhost:30000` to the trainer.
- **Routing replay.** It is experimental. `--routing_replay=rollout` trains through the engine's own expert
  choices and needs `VLLM_ENABLE_R3=1` or `SGLANG_ENABLE_R3=1` on the server.

## Settings that matter

- **Attention.** The recipe pins `flash_attention_2`, which is what Blackwell would select unpinned
  anyway. Halo keeps GLM's 256-wide latent attention on FA2 as a precaution, even under CP and
  `full_determinism` ([why](../../agent-docs/optimization/flash-attention.md#model-specific-handling)
  ↗). CP also refuses an explicit `sdpa` label.
- **Router balancing.** The recipe sets `moe_balancing: bias_update`, which `auto` would also choose. It
  updates the router's own `e_score_correction_bias`, which is saved in every checkpoint, so the served
  model routes on the trained bias. The router has no auxiliary loss to use instead. Online and
  environment GRPO turn balancing off, because a weight push carries no bias that moves.
- **Chat templates.** SFT uses `glm-chat.jinja` for multi-turn data. `glm-instruct.jinja` raises on more
  than one assistant turn. Keep `assistant_message_template: "<|assistant|>"`: the role token alone
  matches both thinking and non-thinking turns.
- **Tool parser.** vLLM needs `VLLM_TOOL_PARSER=glm47`. The default `hermes` parser can't read GLM's
  tool calls, so the run stops by its second round.

## Limits

- On Blackwell, both engines need an MLA attention backend that supports GLM's head size, so set
  `VLLM_ATTENTION_BACKEND=CUTLASS_MLA` or `SGLANG_ATTENTION_BACKEND=triton`. With SGLang's default,
  the server exits at startup.
- Pipeline parallelism passes tiny-model GPU tests only.
- MTP head training runs under FSDP2, EP and ETP. CP, TP, pipeline parallelism and adapters are refused with it.
- There is no reward or classification training, because transformers has no sequence-classification head for this
  family.

## Export and serve

Gathered saves under EP write the hub's per-expert layout, which both engines read. A run without EP keeps the
layout the checkpoint was loaded in. If that was the fused pair, you need to run `halo run unfuse-moe-experts`
before serving it.

Smoke-test it with `AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)), then serve
it from the [host](README.md#serve-from-the-host) with SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/glm-4.7-flash-sft/checkpoint-<step>" SGLANG_ATTENTION_BACKEND=triton \
  docker compose -f docker-compose.sglang.yml up -d sglang-server
```

An SFT checkpoint carries no MTP head, so a server can't draft from it. The MTP recipe's checkpoint does. Serve
it, or the release, with drafting on vLLM. Prefix caching is off because drafting can corrupt the cache:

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
