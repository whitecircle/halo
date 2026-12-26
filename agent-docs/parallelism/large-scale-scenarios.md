# Large-Scale Scenarios for Qwen3.5-397B-A17B

This page has the per-rank memory arithmetic, reachable parallelism layouts and launch recipes for
`Qwen/Qwen3.5-397B-A17B` on 2, 3, 4 and 8 nodes of 8 × B300 (288 GB). Every constraint here
is enforced in code and named by its symbol. The memory columns are arithmetic from the shape below,
so treat them as a plan. The mechanisms are on
[Multi-Node](multi-node.md), [Expert Parallelism](expert-parallelism.md),
[Launch Recipes](launch-recipes.md), [Qwen3.5](../models/qwen3_5.md) and
[GPU Training Theory → Why N GPUs are not N times faster](../reference/gpu-training-theory.md#why-n-gpus-are-not-n-times-faster).

Two things decide every cell, and they pull in opposite directions. `nvlink_domain_size` decides whether
EP's per-layer all-to-all stays on NVLink or crosses the slow fabric. The routed experts are 386.5 B of the
396.8 B total, and only `X = ep_size × expert_tp_size` shards them, so they need `X ≥ 16` to fit at 8 bytes
per parameter.

On an 8-GPU domain, `X ≥ 16` forces the EP group across the domain boundary. The other way across it
is [Pipeline parallelism](pipeline-parallelism.md), where whole-node stages keep EP on NVLink, but
that has costs that matter for this model ([Pipeline-parallel cells](#pipeline-parallel-cells)).

## NVLink domain width

`nvlink_domain_size` (auto = `gpus_per_node`; set `NVLINK_DOMAIN_SIZE` on NVL72) is the unit of
locality every validator divides by, and it decides which axis can go over RDMA. The dispatcher decides
this from topology alone. When `EPConfig.spans_domains = num_domains > 1 and not node_local`
(`halo/distributed/expert_parallel/config.py`) holds, the elastic backend sets `EP_DISABLE_GIN=0`,
turning Gin on.

`num_domains` counts NVLink domains, not OS nodes, so a group inside one NVL72 rack stays on NVLink
even though it spans up to 18 hosts.

At `ep_scope=global` across domains, this model's 60 MoE layers put 240 all-to-alls over the EP group
on that fabric per microbatch. The count is arithmetic from the layer count and the autograd graph:
each MoE layer issues a forward dispatch and combine, plus their two backward mirrors.

The mirrors come from `DeepEPDispatchFunction.backward`, a combine, and `DeepEPCombineFunction.backward`, a
dispatch (`halo/distributed/expert_parallel/deepep/dispatcher.py`). Under gradient checkpointing, recompute
replays cached results without issuing new collectives, so the count stays at 240. The cache is itself a memory
term ([GC replay cache](#per-rank-memory-model)).

Over EFA, the cost is worse than the count suggests, because cross-domain dispatch is latency-bound
there. Its layout exchange round-trips through a CPU proxy, so its cost grows with the number of
cross-node operations, not with the bytes
([DeepEP → AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).

- **Domain = 8** (a standard 8 × B300 node). For models that fit at `ep_group_size <= 8`, node-local
  EP groups are replicated across domains as DP replicas, and their cross-replica average is
  deferred to a post-backward sweep ([Multi-Node](multi-node.md#deferred-cross-replica-sync)), so
  there is no per-layer traffic on RDMA.

    At 397B the experts alone are 386 GB per rank, which does not fit, so the EP group must cross
    the domain boundary at global scope or PP must split the layers across domains. If your fabric
    is latency-bound, narrow the dispatch group with EP+ETP ([Recommended cell](#recommended-cell)).

- **Domain = 72** (GB200/GB300 NVL72). With a node-scope EP group, any width that divides the
  declared domain works over NVLink and `requires_rdma` stays false, which makes wide EP the
  attractive shape.

    For this model, that means declaring a 64-wide domain ([Recommended cell](#recommended-cell));
    see [Scale & Limits](../reference/scale-and-limitations.md) for the fabric check and bring-up
    advice.

## Model shape

The fields come from `hf_hub_download("Qwen/Qwen3.5-397B-A17B", "config.json")` at revision
`8472618112abcbd45acbcdc58436aff4233c23f7`. The checkpoint is a VLM
(`architectures: ["Qwen3_5MoeForConditionalGeneration"]`, `model_type: qwen3_5_moe`), and every field
below is from `text_config` (`qwen3_5_moe_text`).

| Field | Value | Field | Value |
|---|---|---|---|
| `num_hidden_layers` | 60 (all MoE, `mlp_only_layers: []`) | `num_attention_heads` | 32 |
| `hidden_size` | 4096 | `num_key_value_heads` | 2 |
| `num_experts` | **512** | `head_dim` | 256 |
| `num_experts_per_tok` | 10 | `attn_output_gate` | `true` (q_proj emits 2 × `NH·head_dim`) |
| `moe_intermediate_size` | 1024 | `vocab_size` | 248320 |
| `shared_expert_intermediate_size` | 1024 (one shared expert per layer) | `tie_word_embeddings` | **false** (top level) |
| `intermediate_size` | absent — no dense FFN | `max_position_embeddings` | 262144 |

`layer_types` is `["linear_attention"]*3 + ["full_attention"]` repeated 15×, which gives
45 gated-DeltaNet layers and 15 full-attention layers (`full_attention_interval: 4`). The linear
layers carry `linear_num_value_heads: 64`, `linear_num_key_heads: 16`, head dims 128,
`linear_conv_kernel_dim: 4`.

These parameter counts are derived from those fields (the fused expert layout is
`gate_up_proj [512, 2048, 4096]` and `down_proj [512, 1024, 4096]`):

| Group | Params | Sharded by |
|---|---:|---|
| Routed experts `P_e` | **386.55 B** | `X = ep_size × expert_tp_size` |
| Gated-DeltaNet (45) | 5.31 B | FSDP2 only |
| Full attention (15) | 1.57 B | FSDP2, or TP |
| `embed_tokens` + `lm_head` (untied) | 2.03 B | FSDP2 only |
| Vision tower | 0.45 B | FSDP2 only |
| **Shared experts + routers `P_r`** | **0.88 B** | **nothing** — see below |
| Non-expert `P_ne` (the five non-expert rows above + norms) | **10.25 B** | |
| **Total** | **396.80 B** | |
| Active per token (top-10 + shared + attention + head) | **17.35 B** | |

`EPQwen3_5MoELayer` owns the router `gate`, the `shared_expert` and the `shared_expert_gate`. The whole layer is
in FSDP2's ignored set (`_fsdp_excluded_params`), TP never visits it (`apply_tp_to_attention_only`), and EP
syncs these gradients by hand (`replicated_named_params`) without sharding them. So `P_r` is a full copy on
every rank and no axis reduces it. It is 0.88 B parameters, about 7 GB at 8 bytes per parameter. Under
`fp32_router` its 0.13 B router parameters are fp32, at 16 bytes per parameter, which adds 1 GB.

## Per-rank memory model

The FSDP-managed non-expert share is `P_f = P_ne − P_r = 9.37 B`. `F` is the FSDP shard width for it,
not `data_parallel_size`. It defaults to every rank of the job (`F = stage_world_size`), so
`ep4 + etp8` on 4 nodes shards non-expert parameters 32-way even at `DP = 4`. ETP partners hold
identical replicas of them.

Two topologies narrow `F`. Under TP, the `(dp, tp)` mesh reduces it to `DP`. Under
`EPConfig.is_deferred_dp`, which is multi-group EP across domains (the `× N replicas` rows below),
FSDP shards over the EP group, so `F = ep_group_size` and the average across replicas happens in the
post-backward sweep ([Multi-Node](multi-node.md#deferred-cross-replica-sync)).

| Term | Bytes per rank | 397B value |
|---|---|---|
| Routed experts | `8·P_e/X` | 193 / 97 / 48 GB at `X` = 16 / 32 / 64 |
| Replicated router + shared expert | `8·P_r`, plus `8·P_router` under `fp32_router` | **7 GB, always** (8 GB with `fp32_router`) |
| FSDP non-expert, ZeRO-2 (default) | `2·P_f + 8·P_f/F` | 19 GB resident + 5 / 2 / 1 GB at `F` = 16 / 32 / 64 |
| Activations, GC on | `(2·L·H + 6·k·I_moe)·b·S` | **4.5 GB** at `b1 s8192`, **18.1 GB** at `b1 s32768` |
| GC replay cache (EP) | `L_moe·b·S·(r·(2·H_pad + 12·k) + 2·H_pad)` | **35 / 40 / 42 GB** at `b1 s8192`, `ep` = 16 / 32 / 64; 4× at `s32768` |
| Load-time peak (separate) | `2·(P_ne + P_e/ep_size)` | see the `Load` column |

The 8 bytes per parameter are 2 for the weight, 2 for the gradient and 4 for optimizer state.
`AdamWBF16` (`halo/optimizers/adamw_bf16.py`) allocates `exp_avg` and `exp_avg_sq` with
`zeros_like(p)`, so both are bf16 and there is no master copy and no error-feedback buffer.
`fp32_grad_reduce` upcasts only inside the reduce, with no storage.
The stock AdamW is refused under EP unless `fp32_non_ep_params` is set ([why](../optimization/bf16-optimizer.md#usage)),
and fp32 expert masters (`fp32_experts`) would take the expert term to 16 bytes per parameter, where no cell below fits.

The activation term is one bf16 layer input per layer (`2·L·H·b·S`) plus the recomputed layer's
expert intermediates (`6·k·I_moe·b·S`: gate_up, SiLU product, down input at top-`k` = 10). The
45 linear layers also hold an fp32 recurrent state of
`64 × 128 × 128 × 4 B ≈ 4 MB` per sequence per layer (≈190 MB at `b=1`).

The GC replay cache lets the recompute skip the all-to-all
([DeepEP → How Halo drives DeepEP](../infrastructure/deepep.md#how-halo-drives-deepep)). Each MoE
layer keeps the received tokens from its first pass (`[R, H_pad]` bf16), their top-`k` expert ids
(int64) and weights (fp32), and its combined output (`[b·S, H_pad]` bf16). Every layer's cache is
alive when the backward starts.

DeepEP sends a token once per destination rank, so `R = r·b·S`, where `r` is the number of distinct
ranks a token's top-`k` experts land on. Under uniform routing this is
`ep·(1 − C(E − E/ep, k) / C(E, k))`, which is 7.7 / 8.8 / 9.4 at `ep` = 16 / 32 / 64. `H_pad` is the
hidden size rounded up to a multiple of 256 on the elastic backend and the hidden size itself on
legacy (both 4096 here). Under EP+ETP `r` counts the `ep_size`-wide dispatch group, and under PP
each in-flight microbatch holds its own. At this model the cache is 8–9× the activation term, and it
decides the 2-node cells.

ZeRO-3 would remove the 19 GB resident term but is rejected under EP and under TP+DP
(`_reject_fsdp_settings`). Every layout on this page is EP, so
`fsdp_reshard_after_forward: false` is mandatory.

A B300's driver reports 287.4 GB (267.7 GiB, NVIDIA says 288 GB), and reserved memory, which is higher
than allocated, counts against this. [Nemotron-H's 32,000-token recipe](../models/nemotron-h.md#memory)
allocates 227–235 GB and reserves 268–283 GB, 98.5% of the 287.4 GB on its top rank (computed). The
plans count allocated memory, so the matrix marks a cell between 230 and 260 GB with a warning sign and
one above 260 GB with a cross.

The DeepEP arena is a separate term, allocated once per model and shared by every layer. It is receive-side and
grows linearly with dispatch-group width: at this model's `hidden=4096`, `top_k=10`, an `ep64` group at 8192
tokens per rank costs 4.06 GiB on top of the columns below
([DeepEP → Buffer sizing](../infrastructure/deepep.md#buffer-sizing) has the formula and growth law). A build or
grow takes 1.5x the capacity needed, so the arena can sit up to 1.5x above that figure.

This does not change the `ep_size` choice at any of these cells, since a wide dispatch group still
saves more expert memory than its larger arena takes. The one exception is
`HALO_EP_CAPACITY_DEDUP=0`, which gives every layer its own arena, so that figure is multiplied by
the 60 MoE layers, giving 243.8 GiB, which exceeds the card.

If the arena does not fit, the error is a CUDA OOM inside `ElasticBuffer` at the first MoE forward,
after the whole model has loaded, and it does not mention EP capacity.

## What loads at all

Only three loaders shard at load time: `WeightAction.EXPERT_SHARD`
(`halo/model_loading/lazy_safetensors/`, planned by `WeightPlanner` in
`halo/model_loading/parallel/lazy_plan.py`), the PP stage loader (its stage's layers, plus the EP
slice under PP+EP) and HF `tp_plan="auto"` for dense models.

Every other branch of `_dispatch_model_loading` materializes all 396.8 B on a single GPU, which is
794 GB and never starts. That rules out plain FSDP2, pure TP (MoE TP has no shard-aware load), pure
ETP (`ep_size == 1` sets `experts_per_rank = num_experts`, so every rank reads every expert) and pure
CP before any memory argument. A dense model hits the same ceiling: plain FSDP2/DDP loads it whole
onto every GPU, and TP is the way past one GPU
([Data Parallelism](data-parallelism.md#fsdp2-strategy-by-mode)).

The EP lazy loader slices by `ep_size`, not `X`, because ETP partners share `dispatch_ep_rank` and load
the same experts at full intermediate width. The intermediate dim is split later, at EP patching time, in
`_init_fused_glu_params` and `_store_separate_glu_params`
(`halo/distributed/expert_parallel/moe_layer/compute.py`), which also hold one layer's full-width original
alongside the new shard. So `ep2 + etp8` holds `ep16`'s expert and non-expert shares and a 407 GB load
peak.

## Scenario matrix

`X = ep_size × expert_tp_size`. `Steady` = experts + replicated + FSDP non-expert + activations + GC
replay cache at `b1`. `Load` = the separate per-rank peak while weights stream in. All EP cells require
`512 % ep_size == 0`, and `reject_unsupported_model` rejects any other size off `config.json` at the
top of the model load, after the checkpoint download and before the process groups, the meta shell or
any weight read.

The `Layout` column also shows the fabric. On an 8-GPU domain, every `global` row above one node
runs its dispatch and combine over RDMA, 240 times per microbatch, while every `node` row stays on
NVLink.

| Nodes | Layout | X | DP | Experts | Non-exp | Steady 8k | Steady 32k | Load | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1** (8) | `ep8` node | 8 | 8 | 386 | 35 | **>420** | — | 117 | ✗ experts alone are 1.5× HBM |
| 1 | `ep4`+`etp2` · `ep2`+`etp4` | 8 | 4 · 2 | 386 | 35 | **>420** | — | 214 · 407 | ✗ same expert share — `X` cannot exceed the 8 GPUs |
| **2** (16) | **`ep16` global** | 16 | 16 | 193 | 31 | **263** | 383 | 69 | ✗ the replay cache takes full fine-tuning past the budget; frozen layers or `s4096` (244, ⚠) fit |
| 2 | `ep16` global + `tp8` | 16 | 2 | 193 | 55 | **288** | 407 | 69 | ✗ TP collapses `F` to 2 |
| 2 | `ep2` + `etp8` global | 16 | 2 | 193 | 31 | 240 | 291 | **407** | ✗ load peak |
| 2 | `ep8` node · `ep4` node · `ep2` node | ≤8 | 16 | 386–1,544 | 35–63 | **>420** | — | 117–407 | ✗ experts alone exceed HBM |
| 2 | `pp2` × `ep8` node | 8 per stage | 8 | 206 | 27 | 268 | 373 | 66 | ✗ stage 0 holds 32 of the 60 layers and two microbatches' replay caches ([PP cells](#pipeline-parallel-cells)) |
| **3** (24) | `ep3/6/12/24` global | 3–24 | 24 | — | — | — | — | — | ✗ `512 % ep_size ≠ 0` at load ([The 3-node case](#the-3-node-case)) |
| 3 | `ep2/4/8` node | ≤8 | 24 | 386–1,544 | 35–63 | **>420** | — | 117–407 | ✗ experts alone exceed HBM |
| 3 | `ep3` + `etp8` global | 24 | 3 | 129 | 29 | 178 | 240 | **278** | ✗ `512 % 3 ≠ 0`, and the `ep_size`-governed load peak would not fit either |
| 3 | `ep2/4/8/16` global | — | — | — | — | — | — | — | ✗ rejected at config (`_reject_ep_group`) |
| 3 | `pp3` × `ep8` node | 8 per stage | 8 | 155 | 17 | 198 | 279 | 51 | ✓ at 8k, the one legal 3-node layout, at the [PP costs](#pipeline-parallel-cells), its peak on stage 1; ✗ at 32k, where stage 0's three microbatches in flight set the peak |
| **4** (32) | **`ep32` global** | 32 | 32 | 97 | 28 | **169** | 303 | 45 | ✓ |
| 4 | `ep4` + `etp8` global | 32 | 4 | 97 | 28 | 149 | 221 | 214 | ✓ experimental axis |
| 4 | `ep32` global + `tp8` | 32 | 4 | 97 | 39 | 180 | 314 | 45 | ✓ but strictly worse than `ep32` |
| 4 | `ep16` global × 2 replicas | 16 | 32 | 193 | 31 | 263 | 383 | 69 | ✗ as `ep16` at 2 nodes; both groups still span all 4 domains (4 contiguous ranks per domain, column-block layout), so dispatch stays on RDMA. The win here is the narrower 16-rank dispatch group, not domain locality |
| 4 | `pp4` × `ep8` node | 8 per stage | 8 | 103 | 16 | 154 | 258 | 36 | ✓ EP on NVLink and no 8192 tokens/rank cap, at the [PP costs](#pipeline-parallel-cells); ⚠ at 32k |
| **8** (64) | **`ep64` global** | 64 | 64 | 48 | 27 | **122** | 263 | 33 | ✓ memory to spare; tokens/rank still capped at 8192 |
| 8 | `ep8` + `etp8` global | 64 | 8 | 48 | 27 | 108 | 206 | 117 | ✓ EFA-latency pick, experimental axis |
| 8 | `ep32` global × 2 replicas | 32 | 64 | 97 | 28 | 169 | 303 | 45 | ✓ narrower EP group |
| 8 | `ep16` global × 4 replicas | 16 | 64 | 193 | 31 | 263 | 383 | 69 | ✗ as `ep16` at 2 nodes |
| any | plain FSDP2 · pure TP · pure ETP · pure CP | — | — | — | — | — | — | **794** | ✗ no shard-aware load |
| any | any EP + CP | — | — | — | — | — | — | — | ✗ `reject_unsupported_ulysses_model` |

No single-node shape can train this model. Routed experts are only ever divided by `X`, which is at
most 8 on 8 GPUs, so every legal single-node shape puts the same 386 GB of expert state on each GPU,
which is more than a B300's 288 GB.

The floor is two nodes with `ep16 --ep_scope=global`, and a run only fits there with frozen layers
or at `s4096`. Four nodes is the first comfortable size. On a single node, the way out is to freeze
the experts, with either LoRA on EP experts or `unfreeze_layers_patterns`, which by arithmetic takes
them from 8 to 2 bytes per parameter. No run has validated the cell.

`Steady 32k` is not reachable on the `global` rows. Cross-node EP dispatches `per_device_train_batch_size × max_length`
tokens per rank in one MoE forward (or, under PP, one microbatch's rows × `max_length`). `reject_unsupported_model`
refuses a declared budget above `HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK` (8192) before any weight is read, and the
dispatcher re-checks at buffer sizing. Above it, a proxy-GIN dispatch wedges in transit rather than erroring.

So every `ep_scope=global` row is capped at 8192 tokens per rank, whatever its memory column says. The `node`-scope rows
have no such cap, but intra-node ep8 at about 64k tokens per rank or more needs `ep_buffer_backend: legacy`
([DeepEP → Transport backend](../infrastructure/deepep.md#transport-backend)).

TP is a net loss for this model. `apply_tp_to_attention_only` shards only q/k/v/o of the 15
full-attention layers, 1.57 B of the 10.25 B non-expert parameters. Embeddings and `lm_head` are
replicated by design, and the 45 gated-DeltaNet layers are not touched. `_find_attention` looks for
`self_attn`, `attention`, and `attn`, but the linear block is `linear_attn`, so the loop skips those
layers and warns which ones it left replicated.

TP also divides `data_parallel_size`, and therefore `F`, which raises the non-expert term.

CP is not supported. `reject_unsupported_ulysses_model`
(`halo/distributed/context_parallel/model_rules.py`) raises on `Qwen3_5MoeGatedDeltaNet` and, on a meta
shell, on any `linear_attention` entry in `layer_types`, because `causal_conv1d_fn` needs a cross-rank halo
and `chunk_gated_delta_rule` is a recurrent scan. Long context comes from the activation headroom at 4–8
nodes.

## The 3-node case

24 GPUs is three NVLink domains, and nothing in the code requires a power of two. `world_size %
nvlink_domain_size == 0` passes, and `ParallelismConfig` validates world 24 exactly as it does world
16. What fails is the model, at both EP scopes.

At world 24, global-scope EP must be a multiple of 3. `CrossNodeLayout` (built by
`_reject_ep_group`) requires `ep_group_size % num_domains == 0` with `num_domains = 3`, and
`nvlink_domain_size % members_per_domain == 0`, which leaves exactly `ep_size ∈ {3, 6, 12, 24}`.
Since `512` is `2⁹`, every one of these fails `512 % ep_size == 0`.

`reject_unsupported_model` raises that off `config.json` at the top of the model load, before any
process group. `_reject_ep_group` refuses the rest at global scope, in order: `ep_size=16` first, on
`reject_cross_node_ep_group` (`24 % 16 ≠ 0`), then `ep_size ∈ {2, 4, 8}` on `CrossNodeLayout`,
because they cannot tile 3 domains equally.

The single EP+ETP shape at world 24 is `ep_size=3, expert_tp_size=8`, which fails on the same
divisor.

Node-scope EP caps `X` at 8. `_reject_ep_group` requires `nvlink_domain_size % ep_group_size == 0`,
so `ep_size ∈ {2, 4, 8}`, and you still need `8·P_e/8 = 386 GB` of experts per rank before anything
else. The same ceiling rules out node-scope EP at 2, 4 and 8 nodes too.

No EP layout works here without PP. At 24 GPUs, only `pp3 × ep8` fits outside experimental PP+ETP. Each stage is
one node, holding 20, 24 or 16 of the 60 layers, so `ep8` node-local divides the 512 experts and stage 1 carries
155 GB of them ([Pipeline-parallel cells](#pipeline-parallel-cells)). `pp3 × etp8` also passes the config gate
with the same expert share per rank, but PP+ETP is only verified on tiny models. `pp3 × ep2` passes the gate but
does not fit. Without PP, use 2 nodes (`ep16` global) or 4 (`ep32` global).

## Pipeline-parallel cells

`Qwen3_5MoeTextModel` is [PP-registered](pipeline-parallelism.md#model-support), so with whole-node
stages and `ep8` inside each, every dispatch stays on NVLink and only the boundary activations cross
RDMA. The default split is head-weighted on the 4-layer `layer_types` period (`[32, 28]` at `pp2`,
`[20, 24, 16]` at `pp3`, `[16, 16, 16, 12]` at `pp4`). The matrix row is the stage with the highest peak,
which is stage 0 at `pp2`, and at `pp3` stage 1 at 8k and stage 0 at 32k. It differs from an unsplit run
in three ways:

- the experts and the replicated router and shared expert hold only the stage's layers:
  `8·P_e·L_stage/60/ep_size`;
- the FSDP term adds the unsharded stage gradient the schedule holds across the microbatch loop:
  `4·P_f,stage + 8·P_f,stage/F`, with `F` the stage's 8 ranks;
- under 1F1B stage `s`, counted from 0, keeps up to `pp_size - s` microbatches' layer inputs and GC replay
  caches in flight, so stage 0 keeps `pp_size`, and at `pp3` stage 1 keeps the two behind its 198 GB at 8k.

Under PP, the 8192 tokens/rank cross-node dispatch ceiling does not apply (node-local `ep8` still
needs `ep_buffer_backend: legacy` past about 64k tokens per rank), and 3 nodes become usable. EP is
still the recommended layout wherever one fits, because of three PP limits:

- **No router balancing.** The split severs the aux-loss path and Qwen3.5 has no checkpoint slot for a
  bias, so the run takes `moe_balancing: none` and its 512 experts at top-10 train unbalanced
  ([PP + EP](pipeline-parallelism.md#pp--ep-moe)).
- **The bubble.** With `9 × (pp_size − 1)` microbatches, the bubble stays at 10%, and
  `per_device_train_batch_size` must be a multiple of the microbatch count
  ([Configuration](pipeline-parallelism.md#configuration)).
- **The PP refusals.** `save_sharded_ep`, PEFT and expert LoRA, and layer-indexed
  `unfreeze_layers_patterns` are refused ([Rejected combinations](pipeline-parallelism.md#rejected-combinations)),
  and `fp32_grad_reduce` doubles the held stage gradient
  ([Attention, masks, and checkpointing](pipeline-parallelism.md#attention-masks-and-checkpointing)).

## Recommended cell

On an 8-GPU domain, every EP-only layout puts the dispatch on RDMA. Pick the widest EP group that
loads, and narrow the dispatch group (EP+ETP) if the fabric is latency-bound. PP keeps the dispatch
on NVLink, at the [costs above](#pipeline-parallel-cells).

| Nodes | Cell | Crosses on | Steady `b1 s8192` | Why |
|---|---|---|---:|---|
| 2 | `ep16 --ep_scope=global` + `unfreeze_layers_patterns` | RDMA all-to-all | ≈155 GB partial (263 GB full FT, ✗) | the only layout that loads; full fine-tuning fits only at `s4096`, no headroom for 32k or `b>1` |
| 3 | `pp3` × `ep8` node, `moe_balancing: none` | boundary activations only | 198 GB | the one layout that fits outside experimental PP+ETP ([The 3-node case](#the-3-node-case)); trains unbalanced |
| 4 | **`ep32 --ep_scope=global`** | RDMA all-to-all | 169 GB | the first point that is comfortably within memory, but the binding limit is the 8192 tokens/rank cross-node dispatch ceiling, not the 90 GB spare |
| 8 | **`ep64 --ep_scope=global`** | RDMA all-to-all | 122 GB | memory headroom to spare, but the same 8192 tokens/rank ceiling on `b × max_length`. Use `ep8 + etp8` if the fabric is EFA |

**On NVL72, declare a 64-GPU domain, not 72.** `_reject_ep_group` requires
`nvlink_domain_size % ep_group_size == 0`, and `72 % 64 = 8`.

At `NVLINK_DOMAIN_SIZE=72`, only `ep2` and `ep72` pass validation: `ep4`/`ep8` are caught by the racy-EP guard (which
is scope-blind on a single domain) and `ep16`/`ep32`/`ep64` by the divisibility rule. `512 % 72 ≠ 0` then rejects
`ep72` at model load, so of these widths a 512-expert model only keeps `ep2`, whose `8·P_e/2` of expert state per
rank does not fit on any GPU.

The working recipe is `NVLINK_DOMAIN_SIZE=64` over 16 of the rack's 18 compute trays, with
`ep_size=64, ep_scope=node`. This gives one dispatch group per rack, 8 experts per rank and about 48 GB of expert
state, with `requires_rdma` false. The cost is 8 of 72 GPUs idle, 11%. The domain is the tiling unit, so the
legal `ep_group_size` values are its divisors ([Multi-Node](multi-node.md#gb200gb300-nvl72-multi-node-nvlink)).

With `world=512` across 8 racks at domain 64, every node-scope `ep_size` that divides 64 is accepted
(the racy guard is a no-op across multiple domains). `ep64` gives 8 EP groups, one per rack, averaged
by the deferred cross-replica sweep.

At 2 nodes, freezing layers is the lever. `unfreeze_layers_patterns` leaves untouched parameters at 2 bytes
each, since they keep the weight but have no gradient or optimizer state. Unfreezing the top 20 of 60 layers,
plus routers and `lm_head`, halves the expert term from `8·P_e/X` to `4·P_e/X`, from 193 to 97 GB at `X=16`.

If the fabric is the bottleneck, narrow the dispatch group. Cross-node EP over EFA is latency-bound
in proxy-Gin ([DeepEP → AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).

`ep64` gives each rank 56 cross-node dispatch partners, while `ep8 + expert_tp_size=8` gives the same `X=64`
with 7, because `_reject_expert_tp` enforces exactly one ETP group per NVLink domain, so
`expert_tp_size == members_per_domain` and `ep_size == num_domains`. EP+ETP is an experimental axis, and its
expert-TP reduce happens in token space, outside the span of the DeepEP dispatch and combine.

On InfiniBand, Gin can be device-initiated (IBGDA), which removes the CPU proxy from each operation. Before choosing plain `ep64` there, measure it against `ep8 + etp8`, and size its microbatch against the arena term above. The dispatch group of `ep8 + etp8` is 8 wide, so its arena is an eighth of `ep64`'s at the same tokens/rank.

## Launch recipes

Launch one `torchrun` per node. There is no 397B config shipped, so start from the 122B sibling
config and change it per [YAML knobs](#yaml-knobs).

```bash
torchrun --nnodes=$NNODES --node_rank=$NODE_RANK --nproc_per_node=8 \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  scripts/training/sft.py <your-397b-config>.yaml <layout flags>
```

| Nodes | Layout flags |
|---|---|
| 2 | `--expert_parallel_size=16 --ep_scope=global` |
| 3 | `--pipeline_parallel_size=3 --expert_parallel_size=8 --ep_scope=node`, with the PP keys of [Pipeline-parallel cells](#pipeline-parallel-cells) (`moe_balancing: none`, `max_length`, `pipeline_microbatches`) |
| 4 | `--expert_parallel_size=32 --ep_scope=global` |
| 8 | `--expert_parallel_size=64 --ep_scope=global` |
| 8, EFA | `--expert_parallel_size=8 --expert_tensor_parallel_size=8 --ep_scope=global` |

### Environment

The fabric env is the standard one from [Multi-Node → RDMA fabrics](multi-node.md#rdma-fabrics) (EFA
or InfiniBand, proxy GIN), and the rest comes from
[Launch Recipes](launch-recipes.md#environment-variables). This model changes these variables:

```bash
export DIST_NCCL_TIMEOUT_MINUTES=90    # default 30; a 397B gathered save takes minutes
export DIST_STORE_TIMEOUT_HOURS=8      # default 4; a single-rank 794 GB download can outlast it
# GB200/GB300 NVL72 only — 64, not 72: ep_group_size must DIVIDE the domain, and 512 % 72 != 0.
# Launch on 16 of the rack's 18 compute trays; the other 8 GPUs sit idle.
export NVLINK_DOMAIN_SIZE=64
```

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` works with the `ElasticBuffer` and addresses
allocator fragmentation under variable-shape packing. It costs throughput under EP, so only set it
if the run does not fit without it
([measured](../optimization/throughput-benchmarks.md#allocator-expandable-segments)).

### YAML knobs

Base your config on `examples/sft/qwen3_5/qwen3.5-122b-a10b-ep.yaml`, which is the closest shipped
shape. The following values differ from it or are load-bearing at 397B:

| Knob | Value | Why |
|---|---|---|
| `expert_parallel_size` / `ep_scope` | per the table above / `global` | node-scope EP caps `X` at 8 and cannot hold `P_e` |
| `attn_implementation` | `flash_attention_2` | when unset, these packed rows use FA2 on Blackwell too (unpacked rows use FA4, see [Qwen3.5 → Configs](../models/qwen3_5.md#configs)) and FA3 on Hopper. The pin keeps Hopper on FA2 as well, and an explicit FA2 is used as is |
| `packing` / `padding_free` | `true` / `false` | fixed-length rows, as the shipped recipe |
| `fsdp_reshard_after_forward` | `false` | ZeRO-3 is rejected under EP |
| `gradient_checkpointing` | `true` | the activation column assumes it |
| `bf16` + `optim` | as shipped | AdamWBF16 is on by default when `bf16: true` and `optim` is `adamw_torch_fused` or `adamw_torch` outside accelerate-managed DDP. Both are already the defaults, so you do not need to write either key to get the 8 B/param cost. Use `optim: muon` or `flash_adamw` to opt out |
| `fp32_experts` / `fp32_non_ep_params` | omit | the 35B configs set them; fp32 masters would take the expert term to 16 bytes per parameter and OOM every cell |
| `text_only_model` | `true` | loads `Qwen3_5MoeForCausalLM`, which drops the vision tower and MTP tail from the build and the export ([Qwen3.5 → EP layer](../models/qwen3_5.md#ep-layer)). `aux_loss` trains on either class |
| `moe_balancing` | `aux_loss` | trains and exports by construction. Strict `bias_update` raises, since Qwen3.5 has no checkpoint slot for a routing bias ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)) |
| `router_balancing_rate` | well below `1e-3`, only under `bias_update_transient` (the 122B recipe's mode) | refused under an explicit `aux_loss` or `none`. The sign step lands on softmax probabilities, whose uniform scale is `1/512` here — the default γ is ~50% of it |
| `fp32_router` | `true` | +1 GB per rank (the 0.13 B router weights at 16 B/param, not in the matrix columns) |
| `fp32_grad_reduce` | `true` | a bf16 reduce's error grows with world size (fp32 is about 2.2× tighter on 8 GPUs, [BF16 optimizer](../optimization/bf16-optimizer.md#master-weight-and-grad-reduce-options)); no storage cost outside PP, where it doubles the held stage gradient |
| `use_grouped_gemm` / `use_liger_kernel` | `true` / `true` | one grouped launch replaces a matmul per local expert ([Grouped GEMM](../optimization/grouped-gemm.md)) |
| `liger_kernel_config.fused_linear_cross_entropy` | `true` | opt-in: this family defaults to Liger's plain cross-entropy. The fused loss never materializes `[b, S, 248320]` — 4 GB per copy at `S=8192` |
| `max_concurrent_loading` | leave unset | this gate is node-local: unset, it adapts to the node (`min(4, max(1, local_world_size // 2))`, so 4 on an 8-GPU node and 2 on a 4-GPU tray), and an explicit value is used verbatim. The lazy EP checkpoint load bypasses it, so at load it bounds the EP fallback and an `init_from_scratch` draw outside PP, whose stages draw unthrottled. It also bounds the optimizer-shard reads in a resume |
| `save_sharded_ep` | `true` on the pure-EP cells (`ep16`/`ep32`/`ep64`) | every rank writes its own shard, which avoids funneling 794 GB through one rank. This requires a single EP group spanning all ranks (`ep_group_size == world_size`, exactly these cells) and a shared output filesystem. It is **rejected under ETP**, so the `ep8+etp8` cell uses the layer-streaming gathered save. Merge before serving ([Checkpoints](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)) |
| `per_device_train_batch_size` | `1` | the activation column is `b=1`; raise only at 8 nodes and only after step 1's peak is known |
| `max_length` | `8192` on every `ep_scope=global` cell | doubling it doubles the activation column, but on cross-node EP the hard limit is the 8192 tokens/rank dispatch ceiling above, not memory. Only raise the ceiling after validating a larger dispatch end-to-end on your fabric ([DeepEP → AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)) |
| `unfreeze_layers_patterns` | required at 2 nodes | see [Recommended cell](#recommended-cell) |
| `save_total_limit: 1` + `save_only_model: true` | as shipped | a bf16 checkpoint is ~800 GB per save |

Pre-shard the corpus with `scripts/before_training/prepare_dataset.py --num_shards N`,
`N >= data_parallel_size`, because at 64 ranks the on-the-fly path materializes the dataset per rank.

## Other 300B-class checkpoints

The table below applies the same arithmetic to the other three checkpoints in the 200–320B class on 8 × B300
([Budget](#per-rank-memory-model)): 8 bytes per parameter on the trained experts, `X = ep_size × expert_tp_size`,
non-expert weights gathered whole under ZeRO-2. Every figure is arithmetic except the three GLM-5.3-Flash rows marked
measured ([rates](../models/glm5-next.md#throughput)).

| Checkpoint | Routed experts | Cell | Expert leg / rank | Static / rank | What binds |
|---|---:|---|---:|---:|---|
| **GLM-5.3-Flash** (321B; 42 MoE layers × 288 × `M=2048, H=4096`) | 304 B | 2 × 8, `ep16 --ep_scope=global` | 19.0 B → 152 GB | Measured, GC on: 68.8 GiB after load, 212.7–214.1 GiB peak, 1,504 tok/s/GPU | the 8192 tokens/rank cross-node dispatch ceiling. Needs the bf16 conversion (~650 GB) |
| GLM-5.3-Flash | 304 B | 2 × 8, `pp2 × ep8` | 19.0 B → 152 GB | Measured, GC on: 57.1 / 54.0 GiB after load, 218.0–218.7 / 197.5–197.9 GiB peak, 2,423 tok/s/GPU | padded rows only, as packing is refused; 1.61× `ep16` |
| GLM-5.3-Flash | 304 B | 2 × 8, `ep8` with DP | 38.0 B → 304 GB | Measured: out of memory in the first optimizer step, 243–250 GiB allocated of 267.7 | optimizer state on 40.2B trainable per rank: weights and gradients fit, AdamWBF16's moments do not |
| GLM-5.3-Flash on EFA | 304 B | 2 × 8, `ep2 --expert_tensor_parallel_size=8 --ep_scope=global` | same `X=16` | ~200 GB steady by arithmetic; the ~338 GB load peak (`2·(P_ne + P_e/ep_size)`) is over the device | one cross-node dispatch partner per rank instead of 8 (one ETP group per domain, [EP+ETP](expert-tensor-parallelism.md#process-groups-epetp-combo)); experimental axis |
| **Step-3.7-Flash** (198B; 42 MoE layers × 288 × `M=1280, H=4096`) | 190 B | 1 × 8, `ep8` | 23.8 B → 190 GB | ~213 GB (+15 GB gathered non-expert, +6 GB shards) | ~75 GB left on the 288 GB device for activations and the allocator's reserve at `max_length: 8192` with checkpointing — marginal, unmeasured |
| Step-3.7-Flash | 190 B | 2 × 8, `ep16 --ep_scope=global` | 11.9 B → 95 GB | ~115 GB | the 8192 tokens/rank dispatch ceiling |
| **DeepSeek-V4-Flash** (284B; 43 MoE layers × 256 × `M=2048, H=4096`, 3 of them hash-routed) | 277 B | 2 × 8, `ep16 --ep_scope=global` | 17.3 B → 138 GB | ~155 GB | the 8192 tokens/rank dispatch ceiling. Needs the bf16 conversion (~580 GB output) |

All `ep16` rows use cross-node EP, so they inherit its
`per_device_train_batch_size × max_length ≤ 8192` constraint.

## Pre-flight checklist

### Before the launch

- `512 % ep_size == 0`, `expert_tp_size | moe_intermediate_size`, TP head divisibility and the
  declared tokens/rank budget are checked off `config.json` before any weight is read
  (`reject_unsupported_model`, at the top of `load_distributed_model`, after
  the checkpoint download). The Ulysses and PP structure refusals run on a meta-device shell, also
  before any weight is read.
- Scratch: a single checkpoint is about 800 GB with `save_only_model: true` (as shipped), and about
  2.4 TB with optimizer shards (AdamWBF16 adds 4 bytes per parameter).

    Rotation deletes the previous checkpoint only after the new one completes, so
    `save_total_limit: 1` still transiently holds both. Budget about 1.6 TB free per save, and about
    4.8 TB with optimizer shards. The trainer checks the peak against `output_dir`'s volume at construction
    ([Checkpoints](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)). Confirm the volume with `findmnt`/`df -h` before pointing `HF_HOME`,
    `HF_DATASETS_CACHE`, `TMPDIR` and `HALO_DATA_ROOT` at it.

    Budget for the merge too on the `save_sharded_ep` cells. `merge_ep_shards.py` streams, so its peak host
    RAM is about one merged MoE layer, not the 800 GB artifact, but `--delete_input_shards` only frees the
    per-rank shards once the merged checkpoint is complete, so the volume briefly holds both.

- Host RAM at load: the EP lazy path reads safetensors straight to GPU and needs almost none. Every
  slice is a view over the mmapped shard, so anonymous RSS stays near the process baseline (about
  one tensor at a time) and `max_concurrent_loading` never applies.

    `free` shows page cache the size of the checkpoint (about 800 GB here; 398 / 628 / 582 GB for the
    Step-3.7 / GLM-5.3 / DeepSeek-V4 Flash artifacts of [the 300B table](#other-300b-class-checkpoints)),
    which is shared by the node's ranks and can be reclaimed. Each rank's file-backed RSS reaches its
    dense and own expert slices while its shard handles are open, and this is not a leak.

    The gate+up fan-in costs a 2× transient on the GPU (about 1 GB per layer). If `ep_lazy_loading` is off
    or the checkpoint layout is lazy-incompatible, the fallback stages the entire model in CPU RAM for
    each concurrent loader, so set `max_concurrent_loading: 1` when `free -g` is tight. `fp32_experts`
    doubles the expert bank it stages ([EP → Model loading](expert-parallelism.md#model-loading)).

- Host RAM at save and resume: a run that keeps optimizer state (`save_only_model: false`) sends each rank's
  optimizer shard through host RAM, about 28 GB per rank at `ep64` and 102 GB at `ep16`. At `ep16`, an 8-GPU
  node holds about 410 GB during a save, where the default `max_concurrent_loading` admits 4 ranks at a time,
  and 820 GB during a resume, where every rank keeps its copy until the collective apply.

    Every recommended cell runs one EP group, so each rank has its own expert state. If you run a job
    wide enough to hold several EP groups, which are DP replicas, the expert state is written once per
    replica group instead
    ([Checkpoints](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)).

    A `save_sharded_ep` save, with or without optimizer state, also holds each rank's entire expert slice
    in host RAM at once, unthrottled: about 48 GB per rank and 386 GB per 8-GPU node at `ep16`, with the
    numbers halving as `ep_size` doubles. Rank 0 holds about 20 GB more for the replicated half.

- Run the hardware gates on every node: `scripts/profiling/nvlink_health.py` (a non-zero exit means it
  found no links, or a fault that can silently cap or hang the EP all-to-all), `nvidia-smi` (8 GPUs, near-zero used
  memory, no ECC/Xid), and the fabric check for your interconnect
  ([RDMA fabrics](multi-node.md#rdma-fabrics)).

- Shard the dataset to `num_shards >= data_parallel_size`, which is `stage_world_size / max(tp, cp, etp)`,
  not the GPU count.

- Before loading the real weights, dry-run on the smaller Qwen3.5 MoE sibling (`Qwen/Qwen3.5-35B-A3B`).
  One 8-GPU host cannot form a recommended cell, because each needs its own node count, but two `torchrun`
  agents on that host ([`--nnodes=2 --nproc_per_node=4`](pipeline-parallelism.md#measured-throughput))
  train `pp2` × `ep4` and pass the config gates for `ep8 --ep_scope=global` and `ep2` + `etp4`. To check
  the real cell's config, build a `ParallelismConfig` with its `world_size` and `gpus_per_node` on CPU.

### After step 1

| Check | Expected | If not |
|---|---|---|
| Peak memory (`EfficiencyCallback`) | within ~15% of the matrix cell | recheck `P_e`/`P_ne`; the replicated `P_r` term is the usual surprise |
| `grad_norm` | finite, same order as a 35B-A3B run of the same recipe | see [Debugging](../reference/debugging.md) |
| `moe/*` metrics present and non-zero | `MoEMetricsCallback` logs them under `aux_loss` (`BalancingBiasCallback` under a bias-update mode); the `pp3` cell logs none, since PP turns `MoEMetricsCallback` off | this checkpoint keeps its expert fields on `text_config`, and `resolve_expert_count` / `resolve_router_topk` resolve the text config before reading them. Silent zeros mean the model is not being seen as MoE and `moe_balancing` has resolved to `none`, so the router is training unbalanced |
| Packing took the varlen path | no dense-mask warning from `select_data_collator` | a non-varlen `_attn_implementation` uses a dense mask over the flattened batch, and on some families it also stops isolating documents ([Document isolation](../data/collators.md#document-isolation-under-packing)). Pin `flash_attention_2` |
| Expert balance (`MoEMetricsCallback`, or `BalancingBiasCallback` under a bias-update mode) | no expert at 0 tokens across a step | raise `router_aux_loss_coef` under `aux_loss`; under `bias_update_transient` raise `router_balancing_rate` — but see the 512-expert scale caveat in [Callbacks](../training-methods/callbacks.md#balancingbiascallback) before doubling it |
| Achieved TFLOPS | compare this model's cells at the same `X`, e.g. `ep64` against `ep8 + etp8`, which have the same parameters per rank. Achieved TFLOPS is only comparable across layouts with equal parameters per rank ([Metrics](../optimization/throughput-benchmarks.md#metrics)). tok/s/GPU on an `ep8 + etp8` cell looks lower by construction, since eight ETP partners share one batch, so compare TFLOPS, which counts each rank's own compute | a 2×+ shortfall on EFA is the proxy-Gin per-operation latency: narrow the dispatch group (`ep8 + etp8`) |
| Step time variance | stable after 3 warmup steps | a slow rank is usually a degraded NVLink lane or a straggler NIC |
| First checkpoint | written, and loadable with `from_pretrained` — on the `save_sharded_ep` cells only after `merge_ep_shards.py`, since the artifact is per-rank (`format: "ep_sharded"`) and every loader refuses it unmerged. The gathered `ep8+etp8` row loads directly | raise `DIST_NCCL_TIMEOUT_MINUTES` before blaming the fabric |
