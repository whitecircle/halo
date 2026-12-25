# Qwen3.5 / Qwen3.6 MoE Cookbook

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) are the same model family. Each has 256
routed experts plus a shared expert and picks eight per token. Of the 40 layers, 10 use full attention and
30 use GatedDeltaNet linear attention. The checkpoints are multimodal, but the recipes train their
language model on text.

## Support

See the Qwen3.5 / Qwen3.6 MoE row of the [Supported Matrix](../supported-matrix.md#model-families)
for the supported modes, and [Rollout engines](../supported-matrix.md#rollout-engines) for the
online RL runs.

- **Checkpoints:** `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0` and
  `Qwen/Qwen3.5-35B-A3B` at `59d61f3ce65a6d9863b86d2e96597125219dc754`. For the 122B-A10B, train from
  `examples/sft/qwen3_5/qwen3.5-122b-a10b-ep.yaml` at EP8 on one node. On two nodes, launch one `torchrun` per
  node ([Clusters](../clusters.md#the-launch-pattern)) and add
  `--expert_parallel_size=16 --ep_scope=global --max_length=8192`.
- **GPUs:** eight at EP8, 32 experts per GPU, at 33,000 tokens. One run on eight B300s with Halo 1.2.0 and a
  warm Triton cache measured about 17,200 tokens/s per GPU at 155.5 GiB peak.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

The shipped recipe trains Qwen3.5. To train Qwen3.6, override the model and its revision:

```bash
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=Qwen/Qwen3.6-35B-A3B \
  --model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-sft
```

To train Qwen3.5, drop `--model_name_or_path` and set
`--model_revision=59d61f3ce65a6d9863b86d2e96597125219dc754`.

### Other layouts

Add one of these to the full fine-tune command:

- EP8 + TP2, when attention memory is the limit: `--tensor_parallel_size=2`
- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, experimental, a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

### LoRA

```bash
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml -n 8 \
  --model_name_or_path=Qwen/Qwen3.6-35B-A3B \
  --model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --use_peft=true --learning_rate=1e-4 \
  --lora_target_modules=q_proj,k_proj,v_proj,o_proj \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-lora
```

### MTP head

You can train the `mtp.*` head the release ships, so a server can draft with it. The recipe below trains it over a
frozen trunk, and `qwen3.6-35b-a3b-mtp-joint.yaml` trains it inside a fine-tune. A fit raises a stale head's
acceptance and leaves a healthy head's about the same. The recipe fits chat rows rendered with a think block, not a
server's own samples. After its 150 steps, the head served at 0.834 acceptance on vLLM, on 64 first-turn prompts,
compared to 0.831 for the release head. The release head alone reads 0.83 to 0.84 across launches, so no served gain
is measured. The `joint` recipe's effect over a fine-tune is not measured.

```bash
halo launch sft examples/sft/qwen3_5/qwen3.6-35b-a3b-mtp-head-only.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-mtp-head
```

The fit scores held-out rows before its first step and again at its last, and exits non-zero if acceptance fell.
Its last checkpoint then holds the rejected head, so serve the checkpoint the fit started from. If you want to keep
a head current during a fine-tune without changing the trunk's objective, use `mtp_train_scope: detached`. Serve
with `VLLM_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":1}'`, or on SGLang with
[its one-draft flags](../../agent-docs/optimization/mtp-heads.md#serving) ↗.

### GRPO

The shipped recipes train Qwen3.6, most of them on code contests. Read
[Before a GRPO run](README.md#before-a-grpo-run) first. The one below is a full fine-tune at EP4 that
uses two vLLM servers on GPUs 4–7. If you're training Qwen3.5, set the recipe's `chat_template` and the
servers' template to `jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja`
([Effort templates](../../agent-docs/training-methods/async-grpo/reasoning.md#effort-templates) ↗).

On the host, start the servers on the SFT checkpoint, the last step directory under that run's `output_dir`
(`/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step>`):

```bash
export VLLM_MODEL=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step>
export VLLM_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
export VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3
VLLM_CUDA_DEVICES=4,5 VLLM_TP=2 VLLM_PORT=8000 \
  docker compose -p qwen36-rollout-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_CUDA_DEVICES=6,7 VLLM_TP=2 VLLM_PORT=8001 \
  docker compose -p qwen36-rollout-1 -f docker-compose.vllm.yml up -d vllm-server
```

In the training container, copy the recipe, set its `dataset`, and launch on GPUs 0–3:

```bash
cp examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-full-ep4.yaml qwen3.6-grpo.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
  halo launch grpo/environmental qwen3.6-grpo.yaml -n 4 \
  --model_name_or_path=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-grpo
```

The other configs in `examples/grpo/environmental/qwen3_5/vllm/` change the environment, the adapter or the EP
size. Two full fine-tune ep1 code-contests curricula are also provided:
`qwen3.6-35b-a3b-code-contests-full-ep1-stage*` and
`qwen3.6-35b-a3b-code-contests-notes-no-thinking-full-ep1-stage*`. Run a curriculum's `-stage1-codeforces`,
`-stage2-hard` and `-stage3-extra-hard` in order, each from the previous stage's checkpoint. The headers of these
configs show how to launch them, with six trainer GPUs, two TP=1 servers on GPUs 6 and 7, and
`DIST_NCCL_TIMEOUT_MINUTES=120`. Stages 2 and 3 name a placeholder checkpoint of the previous stage under
`checkpoints/`, so pass `--model_name_or_path` with the checkpoint from your own run.
`qwen3.6-35b-a3b-code-contests-notes-full-ep1-codeforces.yaml` runs the notes harness with the reasoning step on,
from the base model.

The notes curriculum trains without a reasoning step (`rollout_thinking: false`), starting from a [notes SFT checkpoint](../../agent-docs/training-methods/async-grpo/environments/tasks/code-contests/README.md#notes-sft-checkpoint) ↗ ([Thinking off](../../agent-docs/training-methods/async-grpo/reasoning.md#thinking-off) ↗).

The `sglang/` configs (ep1) run on SGLang. The full fine-tune needs two TP=1 servers on GPUs 6 and 7
and a six-GPU trainer:

```bash
export SGLANG_MODEL="$HALO_SCRATCH/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step>"
export SGLANG_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja SGLANG_REASONING_PARSER=qwen3
SGLANG_CUDA_DEVICES=6 SGLANG_PORT=30000 \
  docker compose -p qwen36-sglang-0 -f docker-compose.sglang.yml up -d sglang-server
SGLANG_CUDA_DEVICES=7 SGLANG_PORT=30001 \
  docker compose -p qwen36-sglang-1 -f docker-compose.sglang.yml up -d sglang-server
```

```bash
cp examples/grpo/environmental/qwen3_5/sglang/qwen3.6-35b-a3b-code-contests-full-ep1.yaml qwen3.6-grpo-sglang.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 DIST_NCCL_TIMEOUT_MINUTES=60 \
  halo launch grpo/environmental qwen3.6-grpo-sglang.yaml -n 6 \
  --model_name_or_path=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> \
  --output_dir=/data/checkpoints/qwen3.6-35b-a3b-grpo-sglang
```

## Settings that matter

- **Attention.** The SFT recipe and the GRPO recipes pin `flash_attention_2`. Without the pin,
  Blackwell would run FA4, and FA2 on packed SFT rows
  ([Attention backends](../supported-matrix.md#attention-backends)).
- **Packing or padding-free.** Both pack documents without cross-document attention on this family. If you don't
  set `attn_implementation`, FA2 is loaded for either, and the shipped recipes use `packing: true` with
  fixed-length rows. If your rows share a long prefix, you can pack them as trees on FA2 (`tree_packing: true`;
  [Tree Packing](../../agent-docs/optimization/tree-packing.md) ↗).
- **Router balancing.** The SFT recipes that train the trunk use `moe_balancing: bias_update_transient`, and the GRPO
  recipes use `none`. Plain `bias_update` raises because the router has no bias slot. In SFT, `auto` picks `aux_loss`,
  which balances through the loss, so its effect is already in the exported weights. The transient bias only balances
  training. Exported checkpoints are served without it, so near-tied expert picks can differ between trainer and
  server.
- **Chat template.** The SFT recipes use `qwen3-multiturn.jinja`, which renders assistant turns with no think block.
  On this render, `eval_loss` is about 3.3 at step 0 on Qwen3.6-35B-A3B and about 0.83 after two updates. The two MTP
  recipes use `qwen3.6-reasoning-effort.jinja`, which renders an empty think block before every reply. Train and serve
  under the same render.
- **Long context.** The SFT recipe sets `fp32_non_ep_params: true` for stable training at 33,000 tokens.
- **Tool parser and reasoning cap.** Set `VLLM_TOOL_PARSER=qwen3_xml` so vLLM parses the XML tool calls. The
  default `hermes` leaves them as text, and the run stops by its second round. The code-contests recipes also
  cap each turn's reasoning to leave room for the answer, which requires `VLLM_REASONING_PARSER=qwen3`, or
  every request fails with a 400
  ([Reasoning caps and budgets](../training-methods/async-grpo-environments.md#reasoning-caps-and-budgets)).
- **SGLang rollouts.** `rollout_max_thinking_tokens` and `carry_reasoning` are refused at startup, and
  only `rollout_max_tokens` bounds a turn.

## Limits

- There is no CP, because the linear-attention layers can't split the sequence across ranks.
- Pipeline parallelism takes the text tower only, so set `text_only_model: true`, and use
  `moe_balancing: none`. Packed rows keep their documents apart, with one packed row per microbatch
  ([Qwen3.5 / Qwen3.6 model notes](../../agent-docs/models/qwen3_5.md) ↗).
- TP is capped at 2 because the checkpoints have two KV heads. Only the 10 full-attention layers are
  sharded, so per-GPU memory drops much less than `1/tp_size`.
- Online RL refuses `text_only_model: true`.
- Saves drop the hub checkpoint's `mtp.*` multi-token-prediction head unless the run
  [trains it](../../agent-docs/optimization/mtp-heads.md). `reattach-vision-tower` restores the base's untrained head for a
  text-only export.

## Export and serve

The gathered saves keep the language-model experts fused, the same as the hub checkpoints, and Transformers,
vLLM 0.32.0 and SGLang 0.5.22 read that layout directly. If your loader needs the per-expert layout, run
`halo run unfuse-moe-experts` to rewrite the save.

Smoke-test with `AutoModelForImageTextToText` and `AutoTokenizer`
([snippet](README.md#smoke-test-a-checkpoint)). To serve it from the
[host](README.md#serve-from-the-host), use vLLM on port 8000:

```bash
VLLM_MODEL=/data/checkpoints/qwen3.6-35b-a3b-sft/checkpoint-<step> VLLM_CUDA_DEVICES=0,1,2,3 VLLM_TP=4 \
VLLM_TOOL_PARSER=qwen3_xml \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

With `text_only_model: true`, the vision tower and processor files are dropped from the export. To
rebuild the multimodal checkpoint, run:

```bash
halo run reattach-vision-tower --input_dir /data/checkpoints/<text-only-export> \
  --model_id Qwen/Qwen3.6-35B-A3B --output_dir /data/checkpoints/<text-only-export>-vl
```

## Reference

- [Qwen3.5 / Qwen3.6 model notes](../../agent-docs/models/qwen3_5.md) ↗: why CP is blocked, the
  text-only export, chat templates
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- Model cards: [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B),
  [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
