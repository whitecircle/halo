# GPT-OSS Cookbook

[GPT-OSS](https://huggingface.co/openai/gpt-oss-20b) is OpenAI's open-weight MoE, released in 20B and
120B sizes. Its attention uses a learned per-head "sink" logit, and its experts store the gate and up
projections interleaved. Halo's SFT recipes load both sizes from OpenAI's release, and the other
recipes load the BF16 mirror of the 20B.

## Support

See the GPT-OSS row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes,
and [Rollout engines](../supported-matrix.md#rollout-engines) for online RL with vLLM and SGLang.

- **Checkpoints:** `unsloth/gpt-oss-20b-BF16` (32 experts, top-4) and `unsloth/gpt-oss-120b-BF16` (128
  experts, top-4). The SFT recipes use OpenAI's own `openai/gpt-oss-20b` (EP or PP) and
  `openai/gpt-oss-120b` (EP), decoding the MXFP4 experts to bf16 at load, so they don't need a mirror.
- **GPUs:** the 20B recipe runs at EP8 on eight GPUs. The 120B recipe is a two-node EP16 layout
  (`examples/sft/gptoss/gptoss-120b-multinode-ep.yaml`, [Clusters](../clusters.md)), which H100 or H200
  need. At EP8 on eight B300s it last ran on code before 1.2.0.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/gptoss/gptoss-20b-multinode-ep.yaml -n 8 \
  --expert_parallel_size=8 --ep_scope=node --use_grouped_gemm=true \
  --output_dir=/data/checkpoints/gpt-oss-20b-sft
```

These overrides adapt the shipped two-node EP16 recipe to run on a single eight-GPU node. They also
turn grouped GEMM back on, which the file turns off because at EP16, with two experts per rank, there
are few launches to fuse. At EP8 it is faster than the per-expert loop.

### Other layouts

Add one of these to the full fine-tune command:

- EP8 + CP2, for long sequences: `--context_parallel_size=2 --packing=false`
- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`

Or replace its `--expert_parallel_size=8` with one of these:

- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- A 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

On two nodes, `examples/sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml` runs pipeline parallelism with
one stage per node and EP8 inside each stage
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
`merge_expert_lora_on_save` folds into each save. `halo run merge-peft-adapters` can merge a saved adapter
afterwards, but only on a BF16 base, since it merges by stored key and the MXFP4 release stores the
experts as `_blocks` and `_scales`. An adapter trained with neutralized sinks (the SFT default,
`reset_sinks: true`) merges with them neutralized.

### GRPO

Read [Before a GRPO run](README.md#before-a-grpo-run) first, since the shipped recipes train on code
contests. The commands below run a full fine-tune at EP4, with two vLLM servers on GPUs 0–3.

On the host, start the servers on the SFT checkpoint:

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

In the training container, copy the recipe, set its `dataset`, and launch on GPUs 4–7:

```bash
cp examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-full-ep4.yaml gpt-oss-grpo.yaml
CUDA_VISIBLE_DEVICES=4,5,6,7 DIST_NCCL_TIMEOUT_MINUTES=60 \
  halo launch grpo/environmental gpt-oss-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/gpt-oss-20b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/gpt-oss-20b-grpo
```

The other configs in `examples/grpo/environmental/gptoss/vllm/` use LoRA or ep1. The ep1 configs use
routing replay, so start their servers with `VLLM_ENABLE_R3=1` too. The `sglang/` configs run the same
task on SGLang: serve them on ports 30000 and 30001 with `SGLANG_CHAT_TEMPLATE` set to the same harmony
file, `SGLANG_REASONING_PARSER=gpt-oss` and `SGLANG_ENABLE_R3=1`.

## Settings that matter

- **Chat template.** SFT uses `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` with
  `force_chat_template: true`. Under `gpt-oss-harmony.jinja`, the SFT completion marker matches no
  turn, so the run trains on nothing and the loss stays near zero. RL uses harmony, and the server must
  serve the same file.
- **Attention sinks.** SFT neutralizes them (`reset_sinks: true`, the default) and saves them that way.
  RL sets `reset_sinks: false` to keep them live and frozen, so the trainer scores with the same sinks
  the server serves. A later stage runs the sinks it loads, so if you want to carry the pretrained
  sinks into GRPO, run SFT with `--reset_sinks=false` too.
- **Router aux-loss coefficient.** The hub config sets `router_aux_loss_coef: 0.9`, which swamps the SFT
  loss. The `multinode-ep` SFT recipes set it to `0.001` in `model_init_kwargs`, and you should do the same
  for any other run that balances with `aux_loss`, which is what `auto` selects for GPT-OSS.
- **RL rollouts.** The environment GRPO recipes set `rollout_stop_tokens: ["<|call|>"]`. On a checkpoint
  whose `generation_config.json` does not list `<|call|>`, a turn would run past its tool call and the
  model would write the result itself. Halo refuses such a tool-using run without the field when it
  builds the trainer. The recipes also set `use_chunked_grpo_logprobs: true`, because the vocabulary of
  about 201k tokens makes the full logits plane too large.

## Limits

- The recipes that load a frozen reference or teacher keep the BF16 mirror. A weight sync into an MXFP4
  server drops every expert weight without an error, so an RL rollout server serves a BF16 checkpoint
  whatever the trainer loaded ([GPT-OSS model notes](../../agent-docs/models/gpt-oss.md#configs) ↗).
- Live sinks (`reset_sinks: false`) need a kernel that accepts a sink argument. FA2 and SDPA are refused,
  as is CP. On Blackwell, that kernel is FA4, which the GRPO recipes pin. On the Hopper image, FA3 takes
  no sink, so use `--attn_implementation=flex_attention` or `eager` on H100 or H200. Both refuse
  `packing`, so an SFT run there also needs `--packing=false`, and neither is fused, so memory bounds the
  row length ([Known issues](../../agent-docs/optimization/flash-attention.md#known-issues) ↗).
- `packing: true` requires a flash attention backend, and is refused with eager, SDPA and flex
  attention.
- The DPO, SMPO, reward, classification and offline GRPO recipes pin FA4, so they only run on Blackwell,
  where the unpinned scripts also use FA4. On other GPUs, the unpinned scripts use SDPA; on Hopper, pass
  `--attn_implementation=flash_attention_3`. The self-distillation recipe also needs
  `--gradient_checkpointing=true` on an 80 GB GPU, since it trains on 16,384-token rows without gradient
  checkpointing.

## Export and serve

The gathered save interleaves the experts back into the hub layout, so transformers, vLLM and SGLang
can load it directly. Smoke-test with `AutoModelForCausalLM`
([snippet](README.md#smoke-test-a-checkpoint)). Then serve it from the
[host](README.md#serve-from-the-host) with SGLang on port 30000:

```bash
SGLANG_MODEL="$HALO_SCRATCH/checkpoints/gpt-oss-20b-sft/checkpoint-<step>" \
  docker compose -f docker-compose.sglang.yml up -d
```

## Reference

- [GPT-OSS model notes](../../agent-docs/models/gpt-oss.md) ↗: sink policies, the expert layout, the
  vLLM serving flags
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b),
  [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)
