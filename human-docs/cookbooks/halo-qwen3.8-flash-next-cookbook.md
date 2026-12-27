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

The recipe trains LoRA on the attention, the GatedDeltaNet projections and the routed experts. Keep its
`merge_expert_lora_on_save: true`, which makes the run write a merged checkpoint at every save. Without it,
you get an adapter whose expert half no tool can merge into this multimodal base.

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

The run trains the whole multimodal model. Do not set `text_only_model`, because the weight names of a text
tower would match nothing on the server. The weight push into vLLM and SGLang has only been checked on tiny
models, and no SGLang recipe ships.

### Pipeline parallelism on two nodes

Here each node runs one stage, with EP8 inside the stage. The first stage used about 124 GB per GPU at its
peak and the second used 84 GB, so use this layout when you are short on memory on a single node. Start it on
both nodes, as described in [Clusters](../clusters.md#the-launch-pattern):

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/qwen4_exp/qwen3.8-flash-next-ep8-full.yaml \
  --pipeline_parallel_size=2 --pipeline_microbatches=8 --moe_balancing=none \
  --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --gradient_accumulation_steps=1 \
  --output_dir=/data/checkpoints/qwen3.8-flash-next-pp2-ep8
```

The eight microbatches replace gradient accumulation, and the eval batch has to be the same size as the train
batch. Leave gradient checkpointing on, because the first step ran out of memory without it.

If the nodes do not have shared storage, you need to set `DIST_SHARED_FILESYSTEM=0` on both or the run stops
at startup. You then have to merge their directories together before loading the result
([Per-node PP saves](../checkpoints.md#per-node-pp-saves)).

## Settings that matter

- **`text_only_model: true`.** SFT needs this for Liger's fused loss, which avoids a logits plane over the
  248k vocabulary. The save then only contains the text tower, with no vision tower and no `mtp.*` head.
- **`eos_token`.** Do not set this. The n-gram history restarts after the `eos_token_id` in the checkpoint, so
  if you were to change this id, the run would stop at startup.
- **Router balancing.** Set `moe_balancing` yourself. If you use the fused loss, `auto` falls back to `none`
  with a warning. The full recipe uses `bias_update_transient`, which only applies to training and so can lead
  to different expert picks between the trainer and the server when there are near-ties. LoRA and pipeline
  runs use `none`.
- **Attention.** You should keep `attn_implementation: sdpa`. Halo has its own block-sparse kernel for the
  sparse layers, and this made the LoRA recipe 1.57 times as fast on eight B300s. `full_determinism` takes the
  slower tiled path.
- **LoRA targets.** You should list the targets yourself, as in the recipe. An adapter on `index_qk_proj`
  never receives a gradient, and an adapter on the n-gram layer's `conv1d` raises.
- **Chat template.** The SFT recipes use `qwen3-multiturn.jinja`, which drops system turns and doesn't write a
  think block. Serve with the same template.

## Limits

- There is no CP or TP, because the layers with linear attention can't split the sequence across ranks, and
  the attention class doesn't support TP.
- You can't use `padding_free` or tree packing, because the layers that use sparse attention run on SDPA,
  which can't read the document boundaries. Use `packing`, which keeps documents separate in every layer.
- If you set `expert_parallel_size: 1` and don't enable ETP, the whole model (about 235 GiB) is loaded on
  every GPU.
- You can't use adapters or image data with pipeline parallelism.
- `save_sharded_ep: true` is not supported, because the merge tool doesn't have a model to read the n-gram
  table from.
- You can't train the MTP head, because the draft layer in the release reads from internal streams that Halo's
  head doesn't get.
- Quantized checkpoints and `init_from_scratch` are refused, because the n-gram table can only come from the
  bf16 release.
- You can't do a full fine-tune with FSDP under `accelerate launch`, because its save would lose the table.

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

When you serve an SFT checkpoint, don't set a reasoning parser. The SFT recipes' template doesn't write a
think block, so the `qwen3` parser would return the whole reply as reasoning.

The tool also copies the release's MTP head back. That head has never seen your training, so a server that
uses it to draft accepts fewer tokens.

## Reference

- [Qwen3.8-Flash-Next model notes](../../agent-docs/models/qwen4_exp.md) ↗: the n-gram table, the sparse attention
  kernel and its benchmark, pipeline stages, weight sync
- [Async GRPO with Environments](../training-methods/async-grpo-environments.md)
- [Model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
