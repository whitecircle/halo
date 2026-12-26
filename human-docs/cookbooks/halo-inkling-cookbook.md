# Inkling Cookbook

[Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small) is Thinking Machines' 266B-parameter MoE
with 12B active. Of its 42 layers, 40 route each token to six of 256 experts, beside two shared experts that always
run. Five of every six layers attend within a 512-token window, and a learned bias on the attention logits takes
the place of rotary embeddings. The model also reads images and audio.

## Support

See the Inkling-Small row of the [Supported Matrix](../supported-matrix.md#model-families) for the modes. The scripts
refuse online RL ([Rollout engines](../supported-matrix.md#rollout-engines)).

- **Checkpoint:** `thinkingmachines/Inkling-Small`, in bf16. transformers builds it with no remote code.
- **GPUs:** sixteen B300s on two nodes with an RDMA fabric between them, 16 experts per GPU, two rows of up to
  4,096 tokens per GPU. A LoRA run is sized for one eight-GPU node, 32 experts per GPU.
- **Disk:** 532 GB for the release, and about as much for each full checkpoint.
- **What ran:** the full fine-tune layout ran on the release on 2×8 B300s, on Halo 1.0.0 or earlier and on
  text-only rows. It peaked at about 246 GB of a 288 GB card. ETP, LoRA, images and pipeline parallelism have run
  on tiny models only, and the one-node LoRA memory below is computed.

## Recipes

Run these in the [training container](README.md#start-the-training-container).

### Download the checkpoint

Fetch the release before the first launch, once on shared storage or on both nodes if each has its own disk:

```bash
hf download thinkingmachines/Inkling-Small
```

It lands in `HF_HOME`, where the recipe looks for it. Each rank then reads only its own experts from the files.
With a disk per node, also run `export DIST_SHARED_FILESYSTEM=0` in both containers, or a two-node run stops at
startup.

### Full fine-tune

Start the container on both nodes and run this in each, with that node's `NODE_RANK` (0 or 1) and the same
`MASTER_ADDR`:

```bash
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py examples/sft/inkling/inkling-small-multinode-ep16.yaml \
  --output_dir=/data/checkpoints/inkling-small-sft
```

EP16 spreads the experts over both nodes, since one node can't hold them beside the optimizer state of a full
fine-tune. The recipe trains on UltraChat, unpacked, and saves every 1,000 steps. Steps took 3.7 to 4.1 seconds in
the measured run. [Clusters](../clusters.md#the-launch-pattern) covers the addresses, ports, SLURM and what AWS EFA
needs.

The recipe saves weights only. Add `--save_only_model=false` if you need to resume with the optimizer state.

### Other layouts

Add one of these to the full fine-tune command; a flag it already sets takes the new value.

- One pipeline stage per node, when the network between the nodes is too slow for cross-node EP. The experts stay
  inside a node and only the stage boundary crosses. Try a short run first, since this has run on tiny models only:
  `--pipeline_parallel_size=2 --expert_parallel_size=8 --ep_scope=node --per_device_train_batch_size=8 --per_device_eval_batch_size=8 --pipeline_microbatches=8`

### LoRA

A LoRA run keeps no optimizer state for the frozen weights, so the layout below puts the model on one node:

```bash
halo launch sft examples/sft/inkling/inkling-small-multinode-ep16.yaml -n 8 \
  --expert_parallel_size=8 --ep_scope=node --moe_balancing=none \
  --use_peft=true --lora_target_modules=q_proj,k_proj,v_proj,o_proj --learning_rate=1e-4 \
  --output_dir=/data/checkpoints/inkling-small-lora
```

The weights come to about 66 GB per GPU by calculation: 64.4 GB of experts and 1.5 GB of everything else.
Activations come on top and are not measured, so watch the first steps on a card smaller than a B300. No LoRA recipe
ships for this model, so tune the learning rate on your data.

To adapt the experts too, add `gate_up_proj` and `down_proj` to the list and set
`--merge_expert_lora_on_save=true`. Each save is then the merged model, because no tool merges this family's expert
adapters afterwards.

### Images

Copy the full fine-tune recipe and point `dataset` at rows with images ([SFT](../training-methods/sft.md#data)).
Image rows train under EP and ETP. Only tiny models have trained on them, so start with a short run.

### GRPO

The online and async GRPO scripts refuse Inkling ([Limits](#limits)). You can train it with
[Offline GRPO](../training-methods/offline-grpo.md), which takes pre-generated, scored completions and doesn't need
a server.

## Settings that matter

- **Pad token.** Keep `pad_token: "<|unused|>"`. The tokenizer ships no pad token, and this one never appears in
  text.
- **Tokens per GPU.** Under EP16, keep `per_device_train_batch_size` × `max_length` at 8,192 or less, and the eval
  batch too. The recipe sits exactly on this cross-node dispatch limit. For longer rows, drop the batch to 1.
- **Packing.** Keep `packing: false`. The model's short convolutions read across packed documents, so Halo refuses
  `packing` and `padding_free` unless you set `allow_cross_document_linear_attention: true`.
- **Balancing.** `moe_balancing: bias_update` keeps the experts evenly loaded in a full fine-tune. It moves the
  routing bias that ships with the model, and saves carry the result. The loss never reads the router logits, so
  there is no auxiliary loss to tune. With frozen experts, set `none`.
- **Attention.** Keep `attn_implementation: sdpa`. No flash-attention kernel takes the bias this model adds to its
  attention logits.
- **Cross-node timeouts.** If the first step times out now and then in a DeepEP combine, set
  `HALO_DEEPEP_NUM_SMS=16` on every node.

## Limits

- There is no CP, because the short convolutions run along the sequence and a CP shard would cut them at every
  chunk edge.
- There is no TP, because the attention heads differ by layer type and carry convolutions, which the sharding
  planner can't split.
- Pipeline stages must hold whole groups of six layers, so 42 layers allow at most seven stages. Halo picks a valid
  split, which is uneven at two stages. Each stage fills whole nodes, so two stages need two nodes.
- Pipeline parallelism takes no packing, no LoRA and no image rows.
- Expert adapters are refused under ETP.
- Sharded EP saves (`save_sharded_ep: true`) are refused, because the merge tool can't write this model's names.
- There is no MTP head training. `mtp_loss_weight` is refused, and the release's eight MTP layers are dropped at load.
- There is no online or async GRPO, since weight sync into the engines' Inkling loaders has not been validated.

## Export and serve

The full fine-tune saves a gathered checkpoint under the release's own tensor names, without the MTP layers.
Smoke-test it with `AutoModelForImageTextToText` in place of `AutoModelForCausalLM`
([snippet](README.md#smoke-test-a-checkpoint)).

An attention LoRA run saves an adapter. `--streaming` merges it one tensor at a time, so the 532 GB base never has
to fit in host memory:

```bash
halo run merge-peft-adapters --streaming \
  --adapter_dir /data/checkpoints/inkling-small-lora/checkpoint-<step> \
  --output_dir /data/models/inkling-small-merged
```

This page has no server command. vLLM 0.32.0 has a loader for the model, but no engine has served a Halo export
of it.

## Reference

- [Inkling model notes](../../agent-docs/models/inkling.md) ↗: the EP layer, loading, image training, why CP and TP
  are out, the two-node measurements
- [SFT](../training-methods/sft.md), [Clusters](../clusters.md), [Parallelism](../parallelism.md)
- [Model card](https://huggingface.co/thinkingmachines/Inkling-Small)
