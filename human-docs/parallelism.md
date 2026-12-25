# Parallelism

Plain data parallelism needs no flags. `halo launch <method> <config> -n 8` (or
`torchrun --nproc_per_node=8`) shards the model across 8 GPUs with FSDP2. Each GPU loads the whole
model before the wrap, so a dense model must fit on one GPU at its load dtype. If it doesn't, use TP
to shard it as it loads
([Data Parallelism](../agent-docs/parallelism/data-parallelism.md#fsdp2-strategy-by-mode) ↗). Add a
mode below only if the model or sequence doesn't fit.

| Need | Mode | Flag |
| --- | --- | --- |
| Shard MoE experts across GPUs | EP | `--expert_parallel_size=N` |
| Shard each expert's FFN | ETP | `--expert_tensor_parallel_size=N` |
| Shard dense weights (attention and FFN) | TP | `--tensor_parallel_size=N` |
| Split a long sequence across GPUs | CP | `--context_parallel_size=N` |
| Split a model's layers across nodes | PP | `--pipeline_parallel_size=N` |
| Cut cross-node FSDP traffic (DP or CP) | HSDP | `--use_hsdp=true` |

EP can be combined with one of TP, CP or ETP. EP+TP also shards a MoE's attention, and EP+CP is
useful for a MoE with long context. PP can be combined with EP or with pure ETP inside each stage.

The data-parallel size is what remains after PP, CP, TP and ETP are applied. EP does not reduce it,
since an EP rank is also a data-parallel rank
([formula](../agent-docs/parallelism/README.md#stacking-the-dimensions) ↗).

## How EP groups work

![Tokens routed to the ranks owning their experts and returned to the rank they came from](../agent-docs/assets/diagrams/ep_token_routing.png)

Each token is sent to the rank that holds its expert, then routed back to the rank it came from.

![Two EP dispatch groups inside one NVLink domain, with the ranks holding the same expert slice forming DP replicas](../agent-docs/assets/diagrams/ep_group_hierarchy.png)

Ranks are grouped into dispatch groups of size `ep_size`. Ranks holding the same expert slice are DP
replicas, and their expert gradients are averaged after the backward pass. Most of the rules below
are about how these groups may be shaped.

## Rules that save you a wasted run

Halo checks the layout at startup and rejects an invalid shape with a message that names the rule.
Most of these checks happen at config time. The CP and TP model checks (head counts, attention
classes) happen before any weights are loaded, and an unsupported LoRA layout under TP fails at
trainer construction.

- **Allowed combinations** are in the
  [Supported matrix](supported-matrix.md#parallelism-modes).
- **Within one NVLink domain, EP fills the domain or uses `ep_size=2`.** EP=4 on 8 GPUs is rejected, as is
  `ep4 + tp2`. If you want to split the experts 4 ways across 8 GPUs, use `ep4 + etp2`
  ([why](../agent-docs/parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs) ↗).
- **Every other layout rule** is in
  [Topology rules](../agent-docs/parallelism/README.md#topology-rules) ↗: what
  stays inside one NVLink domain, EP+CP, HSDP and the FSDP knobs. The NVLink
  domain is the node, or the rack on NVL72 with `NVLINK_DOMAIN_SIZE=72`.
- **LoRA under TP** trains in dense SFT on pure TP with DP=1, and only with `lora_dropout: 0.0` in
  the config. If you leave it out, TRL uses its default of 0.05, which Halo refuses because the
  ranks would draw different dropout masks.
- **LoRA, QLoRA and the trainers each mode covers** are in the
  [Supported matrix](supported-matrix.md#peft-quantization-and-data) and its
  [Training methods](supported-matrix.md#training-methods) table.

## Context parallelism

![Ulysses attention: each rank holds a sequence chunk, all-to-all swaps it for a head slice of the full sequence, then swaps back](../agent-docs/assets/diagrams/ulysses_attention_flow.png)

CP splits the sequence across ranks and switches to a head split for the attention itself, so the
result is exact. It adds two all-to-alls per attention layer. The head counts must be divisible by
`cp_size`, and the collator pads the sequence length to fit.

## Pipeline parallelism

![Tokens/s/GPU with and without pipeline parallelism: on two 8-GPU machines over a fast link PP runs 4.0% below dp16 and 15.9% below ep8 with DP; forced onto plain TCP sockets it leads dp16 by 13.8×; on one machine it runs 8.5% below dp8 and 9.2% above ep8; on GLM-5.3-Flash it leads ep16 by 1.61×](../agent-docs/assets/benchmarks/pp_throughput.png)

`pipeline_parallel_size` divides the decoder layers into stages, each a whole number of NVLink
domains. With one domain per stage, only the boundary activations leave a domain; with more, the
collectives inside a stage cross domains too. It needs at least two nodes, so `pp2` on a single
8-GPU node under one `torchrun` is rejected. The one-host rows in the figure run two 4-GPU
`torchrun` agents, which count as two nodes. Inside a stage, PP runs FSDP2, EP or pure ETP. The
methods and families it covers, multimodal text towers and Qwen3.8-Flash-Next included, are in the
[Supported matrix](supported-matrix.md#model-families). Any other model is refused by name before a
weight loads.

- **When it helps.** On a fast link between machines, PP does not speed up a model that fits on one
  machine. It runs 4.0% below `dp16` and 15.9% below `ep8` with DP. It is faster on a slow link,
  where it runs at 13.8× `dp16` forced onto plain TCP sockets, and it is faster than layouts that
  cross the link with experts (3.82× over `ep16`). It also helps when the experts and optimizer
  state do not fit on one machine: GLM-5.3-Flash runs 1.61× over `ep16` with PP, and `ep8` with DP
  runs out of memory ([rows](../agent-docs/parallelism/pipeline-parallelism.md#measured-throughput)
  ↗).
- **Batches.** `pipeline_microbatches` replaces gradient accumulation and must
  divide `per_device_train_batch_size`. Every batch pads to `max_length`, so use
  `packing` with one packed row per microbatch. Inkling, GLM-5 Next and
  DeepSeek-V4 refuse packing under PP and train on padded rows.
- **Gradient checkpointing.** Turn it off where you can afford the memory. The shipped recipes do,
  and run 19–23% faster than with it, at about twice the allocated peak. Reentrant checkpointing is
  refused, so if you keep checkpointing on, set `use_reentrant: false`.
- **Refusals.** PP refuses LoRA and any PEFT model, QLoRA, tied embeddings, `accelerate launch`,
  `padding_free`, `torch_compile`, Muon and FlashAdamW, `save_sharded_ep`, image data and `aux_loss`
  with a live coefficient. So a MoE without an exportable bias trains with `moe_balancing: none`
  ([every refusal and why](../agent-docs/parallelism/pipeline-parallelism.md#rejected-combinations) ↗).

[Clusters](clusters.md#pipeline-parallelism-across-nodes) has the launch recipes
and the per-node merges.

## Picking a shape

Sharding costs throughput, so use the least that fits
([Performance](performance.md)).

The reference has a page per mode and one for multi-node runs:
[Expert](../agent-docs/parallelism/expert-parallelism.md) ↗ ·
[Context](../agent-docs/parallelism/context-parallelism.md) ↗ ·
[Tensor](../agent-docs/parallelism/tensor-parallelism.md) ↗ ·
[Expert-Tensor](../agent-docs/parallelism/expert-tensor-parallelism.md) ↗ ·
[Pipeline](../agent-docs/parallelism/pipeline-parallelism.md) ↗ ·
[Multi-Node](../agent-docs/parallelism/multi-node.md) ↗.
