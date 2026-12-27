# Qwen3.5 / Qwen3.6 MoE Cookbook

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) share one architecture. Each has 256 routed
experts plus a shared expert and activates eight per token. Of the 40 layers, 10 use full attention and
30 use GatedDeltaNet linear attention. The checkpoints take text and images, and most recipes train on text.

## Support

See the Qwen3.5 / Qwen3.6 MoE row of the [Supported Matrix](../supported-matrix.md#model-families)
for the supported modes, and [Rollout engines](../supported-matrix.md#rollout-engines) for the
online RL runs.

- **Checkpoints:** `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0`,
  `Qwen/Qwen3.5-35B-A3B` at `59d61f3ce65a6d9863b86d2e96597125219dc754`, and `Qwen/Qwen3.5-122B-A10B`.
- **GPUs:** eight at EP8, 32 experts per GPU, at 33,000 tokens for the 35B and 16,384 for the 122B.
- **What ran:** one 20-step run of the 35B SFT recipe on eight B300s, with Halo 1.2.0 and a warm Triton cache,
  measured about 17,200 tokens/s per GPU at 155.5 GiB peak. Both MTP recipes ran, the joint one for 5 steps. LoRA,
  online GRPO on vLLM, and environment GRPO on both engines ran on Qwen3.6-35B-A3B. The 122B ran in throughput
  benchmarks, not from its recipe. A small GPU test at EP2 covers images.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

The recipe trains Qwen3.5. To train Qwen3.6, override the model, its revision and the chat template:

```bash
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=Qwen/Qwen3.6-35B-A3B --model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --chat_template=jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-sft
```

The 122B has its own recipe for one B200 or B300 node. On two nodes, start it with one `torchrun` per node
([Clusters](../clusters.md#the-launch-pattern)) and add `--expert_parallel_size=16 --ep_scope=global --max_length=8192`.

```bash
halo launch sft examples/sft/qwen3_5/qwen3.5-122b-a10b-ep.yaml -n 8 --output_dir=/data/checkpoints/qwen3.5-122b-sft
```

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, experimental, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, experimental, a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`
- EP8 on the [Mixture-of-Kittens](../../agent-docs/parallelism/expert-parallelism.md#mixture-of-kittens-backend) ↗
  kernels, on B300 with an image you build, unmeasured on this family: `--moe_backend=mok --fp32_experts=false`

### LoRA

```bash
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=Qwen/Qwen3.6-35B-A3B --model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --chat_template=jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja --moe_balancing=none \
  --use_peft=true --learning_rate=1e-4 --lora_target_modules=q_proj,k_proj,v_proj,o_proj \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-lora
```

### MTP head

The Qwen3.6 release ships an `mtp.*` head that a server can draft with. You can train it over your frozen fine-tune,
or inside the fine-tune:

```bash
halo launch sft examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-head-only.yaml -n 8 \
  --model_name_or_path=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> \
  --mtp_head_source=Qwen/Qwen3.6-35B-A3B \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-mtp-head
halo launch sft examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-joint.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-mtp-joint
```

The first command scores held-out rows before its first step and then again at its last, and exits non-zero if
acceptance went down. If that happens, the last checkpoint of the run contains the rejected head. Don't serve
it.

Fitting a head over the export from another run has only been done on tiny models. Over the release, the head
served at 0.834 acceptance on vLLM after 150 steps, compared with 0.831 for the release head, so there is no
measured served gain.

To serve the head on vLLM, use `VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1}'` and
`VLLM_PREFIX_CACHING_FLAG=--no-enable-prefix-caching`, because drafting can poison the prefix cache. On
SGLang, use [its one-draft flags](../../agent-docs/optimization/mtp-heads.md#serving) ↗.

### Images

The dense model's document-QA recipe takes the MoE with a few overrides:

```bash
halo launch sft examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml -n 8 \
  --model_name_or_path=Qwen/Qwen3.6-35B-A3B --model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --expert_parallel_size=8 --fp32_router=true --moe_balancing=bias_update_transient \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-docvqa
```

This has no recorded run on the MoE, so try `--max_steps=20` first. Add `--freeze_vision_tower=true` to train the
language model only ([SFT on images](../../agent-docs/training-methods/sft.md#vision-language-models) ↗).

### Other methods

For [offline GRPO](../training-methods/offline-grpo.md), copy the recipe:

```bash
cp examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml qwen3.6-offline-grpo.yaml
```

Set its `dataset` to your scored completions, then launch:

```bash
halo launch grpo/offline qwen3.6-offline-grpo.yaml -n 8 --output_dir=/data/checkpoints/qwen3.6-35b-a3b-offline-grpo
```

[Distillation](../training-methods/distillation.md) teaches a dense Qwen3.5-9B from Qwen3.6-35B-A3B, and every GPU
holds both models:

```bash
halo launch teacher-distill examples/distillation/qwen3_5/distill-qwen3.5-9b-from-qwen3.6-35b-a3b.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3.5-9b-from-qwen3.6-35b-a3b
```

### GRPO

Before you start, read [Before a GRPO run](README.md#before-a-grpo-run). Each pair below is a server command
to run on the host, then a trainer command to run in the training container. Stop one server before starting
the next one.

[Online GRPO](../training-methods/online-grpo.md) trains single-turn math:

```bash
VLLM_MODEL=Qwen/Qwen3.6-35B-A3B VLLM_CUDA_DEVICES=0 VLLM_TOOL_CALLING_FLAGS= \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

```bash
CUDA_VISIBLE_DEVICES=1,2 halo launch grpo/online \
  examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-dapo-math.yaml -n 2 \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-online-grpo
```

To check the setup first, run `online-grpo-qwen3.6-35b-a3b-smoke.yaml` from the same directory for three steps.
Environment GRPO trains multi-turn math with a calculator and Python:

```bash
VLLM_MODEL=Qwen/Qwen3.6-35B-A3B VLLM_CUDA_DEVICES=4,5,6,7 VLLM_TP=4 VLLM_REASONING_PARSER=qwen3 VLLM_TOOL_CALLING_FLAGS= \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 halo launch grpo/environmental \
  examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-react-math-full-ep4.yaml -n 4 \
  --rollout_max_thinking_tokens=6144 --output_dir=/data/checkpoints/qwen3.6-35b-a3b-react-math
```

The thinking cap closes a turn's reasoning at 6,144 tokens, which leaves 2,048 of the turn for its answer. The
`-aime-` recipe launches the same way. The `-exam-qa-` one is closed-book until you set `open_book: true`, which gives
it a search tool. For it, replace `VLLM_TOOL_CALLING_FLAGS=` with `VLLM_TOOL_PARSER=qwen3_xml`.

The code-contests recipes run on two servers. This is the EP4 full fine-tune, from your SFT checkpoint:

```bash
export VLLM_MODEL=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step>
export VLLM_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
export VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3
VLLM_CUDA_DEVICES=4,5 VLLM_TP=2 VLLM_PORT=8000 \
  docker compose -p qwen36-rollout-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 VLLM_PORT=8001 \
  docker compose -p qwen36-rollout-1 -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the recipe:

```bash
cp examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-full-ep4.yaml qwen3.6-grpo.yaml
```

Set its `dataset`, then launch:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
  halo launch grpo/environmental qwen3.6-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-grpo
```

The headers of the other configs in `examples/grpo/environmental/qwen3_5/vllm/` show how to launch their servers and
trainer:

- `-lora-ep1` and `-lora-ep4` train attention LoRA on the same GPUs.
- `-stage1-codeforces`, `-stage2-hard` and `-stage3-extra-hard` are a curriculum at ep1 on six trainer GPUs. Run them
  in order, each from the previous stage's checkpoint, which you pass with `--model_name_or_path`. Serve
  `Qwen/Qwen3.6-35B-A3B` in all three.
- `-notes-` configs carry the model's working between turns as notes. The `-no-thinking-` ones start from a
  [notes SFT checkpoint](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/README.md#notes-sft-checkpoint) ↗.

The configs in `examples/grpo/environmental/qwen3_5/sglang/` train at ep1, the full fine-tune on six GPUs and LoRA on
four. Serve them from two one-GPU SGLang servers on ports 30000 and 30001, with `SGLANG_CHAT_TEMPLATE` on the same
template file and `SGLANG_REASONING_PARSER=qwen3`.

### FP8 rollouts

A server with block-FP8 weights uses less memory. Export its checkpoint in the training container:

```bash
halo run export-block-fp8 --input_dir /data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> \
  --output_dir /data/models/qwen3.6-35b-a3b-fp8
```

Point the rollout server at that directory, then add
`--rollout_weight_precision=fp8_block --model_name=/data/models/qwen3.6-35b-a3b-fp8` to the code-contests
command. The trainer stays in bf16. On Qwen3.5-35B-A3B, pushing weights to one vLLM server took 4.3 s in FP8
vs 1.4 s in bf16 ([FP8 rollouts](../../agent-docs/infrastructure/rollout-servers.md#fp8-rollouts) ↗).

## Settings that matter

- **Router balancing.** The SFT recipes that train the trunk set `moe_balancing: bias_update_transient`. Plain
  `bias_update` raises here, because the router has no bias slot. The transient bias only balances training,
  and exported checkpoints are served without the bias, so the trainer and the server can pick different
  experts when there is a near tie. `aux_loss` balances the routing through the loss, so its effect is already
  in the exported weights. The GRPO recipes, and LoRA, whose router is frozen, use `none`.
- **Chat template.** The SFT recipes for Qwen3.5 use `qwen3-multiturn.jinja`, which doesn't render a think
  block on the assistant turns. With it, Qwen3.6 starts at an `eval_loss` of about 3.3, so the full and LoRA
  commands on this page use `qwen3.6-reasoning-effort.jinja`, which renders an empty think block before every
  reply. Train and serve under the same render.
- **Shared prefixes.** When many rows in the dataset open with the same long document, copy the SFT recipe and
  add `tree_packing: true` and `tree_share_markers: ["\nQuestions:\n"]`, where the marker is the text that
  ends the shared part. See [Tree Packing](../../agent-docs/optimization/tree-packing.md) ↗.
- **Tool and reasoning parsers.** To parse the XML tool calls in vLLM, set `VLLM_TOOL_PARSER=qwen3_xml`. The
  default `hermes` parser leaves them as text, and the run stops by its second round. If you also want to cap
  thinking, you need to set `VLLM_REASONING_PARSER=qwen3`. Otherwise every request fails with a 400
  ([Reasoning caps and budgets](../training-methods/async-grpo-environments.md#reasoning-caps-and-budgets)).
- **Qwen3.5 in RL.** Set the recipe's `chat_template` and the server's template to
  `jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja`
  ([Effort templates](../../agent-docs/training-methods/async-grpo/reasoning.md#effort-templates) ↗).

## Limits

- There is no CP, because the linear-attention layers can't have the sequence split across ranks.
- TP is limited to 2, because the checkpoints have two KV heads. Only the 10 full-attention layers are
  sharded, so per-GPU memory goes down much less than `1/tp_size` would suggest.
- Pipeline parallelism only works on the text tower. If you use it, set `text_only_model: true` and
  `moe_balancing: none`.
- Online RL refuses `text_only_model: true`. On SGLang, `rollout_max_thinking_tokens` and `carry_reasoning`
  are also refused at startup.
- The MTP head from the hub checkpoint is dropped from saves, unless the run trains it.

## Export and serve

The gathered saves keep the language-model experts fused, the same as the hub checkpoints, and transformers,
vLLM and SGLang read that layout directly. You can smoke-test with `AutoModelForImageTextToText` and `AutoTokenizer`
([snippet](README.md#smoke-test-a-checkpoint)). To serve it from the
[host](README.md#serve-from-the-host), use vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 \
VLLM_TOOL_PARSER=qwen3_xml \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

With `text_only_model: true`, the vision tower and processor files are dropped from the export. This puts them back,
with the base's MTP head:

```bash
halo run reattach-vision-tower --input_dir /data/checkpoints/<text-only-export> \
  --model_id Qwen/Qwen3.6-35B-A3B --output_dir /data/checkpoints/<text-only-export>-vl
```

## Reference

- [Qwen3.5 / Qwen3.6 model notes](../../agent-docs/models/qwen3_5.md) ↗: why CP is blocked, the text-only export,
  chat templates
- [SFT](../training-methods/sft.md), [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [3.5 35B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B),
  [3.6 35B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [3.5 122B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B)
