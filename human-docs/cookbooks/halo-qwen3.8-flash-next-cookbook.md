# Qwen3.8-Flash-Next Cookbook

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) is a 180B multimodal MoE with 512 routed
experts plus a shared expert, and it activates ten per token. Of its 48 layers, 36 use GatedDeltaNet linear attention
and 12 use sparse attention. One layer looks embeddings up in a 95 GiB n-gram table, which Halo keeps in host
memory. Support for this family is experimental, and the recipes train its text tower.

## Support

See the Qwen3.8-Flash-Next row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes,
and [Rollout engines](../supported-matrix.md#rollout-engines) for online RL, which has not run on the release.

- **Checkpoint:** `Qwen/Qwen3.8-Flash-Next`.
- **GPUs:** eight at EP8, 64 experts per GPU. Full fine-tuning runs at 8,192 tokens and peaks at about 154 GB per
  GPU. LoRA runs at 16,384 tokens and peaks at about 97 GB. Both were measured on eight B300s.
- **Host RAM:** 95 GiB free on each node for the n-gram table, beside what the ranks use. All ranks of a node
  share one copy.
- **Disk:** 360 GB for the download and about 360 GB for a save. Later saves of the same run hard-link the table,
  about 100 GB, instead of writing it again.
- **What ran:** on the release, the full and LoRA recipes for 14 steps at a time on eight B300s, and full
  fine-tuning at `pp2` × `ep8` for 13 steps on two 8-GPU machines. ETP, EP+ETP, image rows, DPO and KTO ran on tiny
  models only. No GRPO run has trained the release.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Full fine-tune

```bash
halo launch sft examples/sft/qwen4_exp/qwen3.8-flash-next-ep8-full.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3.8-flash-next-sft
```

The n-gram table stays frozen. Everything else in the text tower trains.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- Pure ETP8, to shard every expert instead of placing whole experts: `--expert_parallel_size=1 --expert_tensor_parallel_size=8`
- EP4 + ETP2, a 4-way expert split: `--expert_parallel_size=4 --expert_tensor_parallel_size=2`

Neither has run on the release.

### LoRA

```bash
halo launch sft examples/sft/qwen4_exp/qwen3.8-flash-next-ep8-lora.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3.8-flash-next-lora
```

The recipe adapts attention, the GatedDeltaNet projections and the routed experts. Keep its
`merge_expert_lora_on_save: true`, which writes a merged checkpoint at every save. Without it the run saves an
adapter with an expert half that no tool can fold into this multimodal base.

### GRPO

This recipe is config-checked only: no GPU run has trained it. It is async GRPO with environments, a full fine-tune
on exam questions with the trainer at EP8 on one node and a vLLM server on a second. Read
[Before a GRPO run](README.md#before-a-grpo-run) first, and put both ends on the same fabric
([Across nodes](../rollout-servers.md#across-nodes)).

On the server node's host:

```bash
export VLLM_MODEL=Qwen/Qwen3.8-Flash-Next
export VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3
VLLM_CUDA_DEVICES=0,1,2,3,4,5,6,7 VLLM_TP=8 VLLM_PORT=8000 \
  docker compose -p flash-next-rollout -f docker-compose.vllm.yml up -d vllm-server
```

In the training container on the other node, copy the recipe:

```bash
cp examples/grpo/environmental/qwen4_exp/vllm/qwen3.8-flash-next-exam-qa-full-ep8.yaml flash-next-grpo.yaml
```

Set the `url` under `rollout_server_configs` to the server node's address, then launch:

```bash
DIST_NCCL_TIMEOUT_MINUTES=60 halo launch grpo/environmental flash-next-grpo.yaml -n 8 \
  --output_dir=/data/checkpoints/qwen3.8-flash-next-grpo
```

The run trains the whole multimodal model. Leave `text_only_model` out, because a text tower's weight names would
match nothing on the server. The weight push into vLLM and SGLang is checked on tiny models only, and no SGLang
recipe ships.

### Pipeline parallelism on two nodes

Each node runs one stage with EP8 inside it. The first stage peaked at about 124 GB per GPU and the second at 84 GB,
so use this layout when one node runs short of memory. Start it on both nodes, as in
[Clusters](../clusters.md#the-launch-pattern):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/qwen4_exp/qwen3.8-flash-next-ep8-full.yaml \
  --pipeline_parallel_size=2 --pipeline_microbatches=8 --moe_balancing=none \
  --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --gradient_accumulation_steps=1 \
  --output_dir=/data/checkpoints/qwen3.8-flash-next-pp2-ep8
```

The eight microbatches take the place of gradient accumulation, and the eval batch must equal the train batch.
Leave gradient checkpointing on: without it, the first step ran out of memory. If the nodes do not share storage,
set `DIST_SHARED_FILESYSTEM=0` on both, or the run stops at startup. Then merge their directories before loading the
result ([Per-node PP saves](../checkpoints.md#per-node-pp-saves)).

## Settings that matter

- **`text_only_model: true`.** SFT needs it for Liger's fused loss, which avoids a logits plane over the 248k
  vocabulary. The save then holds the text tower alone, with no vision tower and no `mtp.*` head.
- **`eos_token`.** Leave it unset. The n-gram history restarts after the checkpoint's own `eos_token_id`, so a
  run that would change that id stops at startup.
- **Router balancing.** Set `moe_balancing` yourself. Under the fused loss, `auto` falls back to `none` with a
  warning. The full recipe uses `bias_update_transient`, which only balances training, so near-tied expert picks can
  differ between trainer and server. LoRA and pipeline runs use `none`.
- **Attention.** Keep `attn_implementation: sdpa`. Halo runs its own block-sparse kernel on the sparse layers,
  which made the LoRA recipe 1.57 times as fast on eight B300s. `full_determinism` takes the slower tiled path.
- **LoRA targets.** List them, as the recipe does. An adapter on `index_qk_proj` never gets a gradient, and one on
  the n-gram layer's `conv1d` raises.
- **Chat template.** The SFT recipes pin `qwen3-multiturn.jinja`, which drops system turns and writes no think
  block. Serve under the same template.

## Limits

- There is no CP or TP, because the linear-attention layers can't split the sequence across ranks and the attention
  class has no TP support.
- No `padding_free` or tree packing: the sparse layers run on SDPA, which can't read their document boundaries. Use
  `packing`, which keeps documents apart in every layer.
- `expert_parallel_size: 1` without ETP loads the whole model, about 235 GiB, on every GPU.
- No adapters or image data under pipeline parallelism.
- No `save_sharded_ep: true`: the merge tool has no model to read the n-gram table from.
- No MTP head training: the release's draft layer reads internal streams that Halo's head does not get.
- Quantized checkpoints and `init_from_scratch` are refused, because the n-gram table comes only from the bf16
  release.
- No full fine-tune under `accelerate launch` with FSDP: its save would lose the table.

## Export and serve

A save holds the text tower with the n-gram table under the hub's names, and stock transformers loads it. You can
smoke-test it with `AutoModelForCausalLM` ([snippet](README.md#smoke-test-a-checkpoint)). That class holds the table as a
parameter, so the load takes about 360 GB. The [host's](README.md#serve-from-the-host) vLLM server reads the save
as it is:

```bash
VLLM_MODEL=/data/checkpoints/qwen3.8-flash-next-sft/checkpoint-<step> \
VLLM_CUDA_DEVICES=0,1,2,3,4,5,6,7 VLLM_TP=8 \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
```

An untrained full-size save served this way returned the release's prompt log-probs exactly. SGLang registers only
the multimodal class, so for SGLang, or to get the vision tower back, rebuild the full checkpoint first:

```bash
halo run reattach-vision-tower --model_id Qwen/Qwen3.8-Flash-Next \
  --input_dir /data/checkpoints/qwen3.8-flash-next-sft/checkpoint-<step> \
  --output_dir /data/checkpoints/qwen3.8-flash-next-sft-vl
```

Set no reasoning parser when you serve an SFT checkpoint. The SFT recipes' template writes no think block, so the
`qwen3` parser would return a whole reply as reasoning.

The tool also copies the release's MTP head back. That head never saw your training, so a server that drafts with
it accepts fewer tokens.

## Reference

- [Qwen3.8-Flash-Next model notes](../../agent-docs/models/qwen4_exp.md) ↗: the n-gram table, the sparse attention
  kernel and its benchmark, pipeline stages, weight sync
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
