# Pipeline Parallelism

PP splits a model's decoder layers into contiguous **stages**, each of which owns a block of ranks. It
is the outermost dimension of parallelism, and each stage spans whole NVLink domains. With one domain
per stage, the only traffic that leaves a domain at every microbatch is the pipeline's point-to-point
boundary activations. PP does not speed up a model that fits on a single machine when the
inter-machine link is fast ([measured](#measured-throughput)).

The only other sharding PP composes with is on the expert axes, either EP or pure ETP, never both. FSDP2 data
parallelism runs inside each stage. Every other pairing is refused by the
[capability matrix](README.md#supported-combinations). For the bubble arithmetic and the bandwidth argument,
see [GPU Training Theory → Pipeline parallelism](../reference/gpu-training-theory.md#pipeline-parallelism).

## Why PP is the cross-node dimension

Each mode sends this per-step traffic across RDMA:

| Mode | What crosses | Volume |
|---|---|---|
| FSDP2 1D full-shard | per-shard-group param all-gather + grad reduce-scatter | ~2–3× param bytes |
| HSDP | one gradient all-reduce of each rank's shard | `2·(Rd−1)/Rd × param bytes / Rs` per rank (`Rd` domains of `Rs` ranks), plus a param replica per domain |
| EP `ep_scope=global` | DeepEP dispatch/combine | sparse token bytes per MoE layer |
| TP / CP | **forbidden cross-node** | — |
| **PP** | **boundary activations, point-to-point** | `2·B·S·H` bytes (bf16) per microbatch per stage edge, each direction (`× hc_mult` / `× hc_count` for the hyper-connection families — [cost below](#boundary-cost)) |

[When pipeline parallelism is worth it](README.md#when-pipeline-parallelism-is-worth-it) covers when this
trade speeds up a run and when it does not (inside one domain, or on an NVL72 rack).

## Launching

You can set `pipeline_parallel_size` on any script whose trainer declares `PP_REFUSAL = None`: SFT,
SMPO, DPO, KTO, offline GRPO, Bradley-Terry reward and classification
([Trainer support](#trainer-support)). Any other script refuses it before a model loads, with
`<Trainer> does not support Pipeline Parallelism (PP): <its PP_REFUSAL>`. The model's backbone must
also be registered ([Model support](#model-support)). Any other backbone is refused by name on the
meta shell, on every rank, before a weight is read.

Launch one `torchrun` per node (`halo launch` is single-node). Every stage is a whole number of NVLink
domains holding at least two ranks, so a run spans at least two domains, which is two nodes at the
default domain sizing. Three recipes ship, each one stage per node on 2 × 8 GPUs:

| Recipe | Shape |
|---|---|
| `examples/sft/qwen3/qwen3-8b-multinode-pp2.yaml` | Qwen3-8B, `pp2`, FSDP2 inside each stage |
| `examples/sft/gptoss/gptoss-20b-multinode-pp2-ep8.yaml` | gpt-oss-20b, `pp2` × `ep8`, `moe_balancing: bias_update` |
| `examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-multinode-pp2.yaml` | Muse Glimmer 30B, `pp2`, FSDP2 inside each stage; ran as a two-node simulation on one host |

If you are using a per-node output filesystem, each node only has the parts of its own stage. Before
you call `from_pretrained`, you need to merge the node directories with
`scripts/after_training/merge_pp_stages.py` ([Per-node export](#per-node-export)).

## Rank layout

Each stage takes a contiguous block of `world_size / pipeline_parallel_size` ranks, and every other mode runs unchanged inside one stage:

```text
stage_world_size = world_size / pipeline_parallel_size
pp_rank          = global_rank // stage_world_size
```

A **pipeline chain** is the set of ranks with the same intra-stage position in every stage. Chain
members are `stage_world_size` apart, share a data-parallel coordinate, and process the same batch.
Stage 0 reads `input_ids` and the last stage reads `labels`. The trainer's dataloader shards by the
stage-local DP rank, never the global rank.

**Stage boundaries fall on NVLink-domain boundaries** (`stage_world_size % nvlink_domain_size == 0`,
enforced at config time). TP, ETP, CP and node-scope EP groups are domain-local rank blocks, and a
global-scope EP group fits inside its stage's ranks, so every group stays strictly inside one stage.
Because of this rule, `pp_size` must divide the number of domains, so `pp2` on a single 8-GPU node
(`stage_world_size = 4`) is rejected at the default domain sizing. Single-rank stages are also
rejected, since the stage FSDP wrap assumes DP ≥ 2.

## Configuration

The four knobs, their defaults and constraints are covered in the
[Configuration reference → ParallelismConfig](../reference/configuration-reference.md#parallelismconfig):
`pipeline_parallel_size`, `pipeline_microbatches`, `pipeline_schedule` and `pipeline_split`. They interact
with the trainer's batch settings in the following ways:

- The microbatches are the gradient accumulation. If you do not set `pipeline_microbatches`, it inherits the
  value of `gradient_accumulation_steps` and the trainer is then run with `gradient_accumulation_steps=1`.
  Setting both raises. Under `1f1b`, a count lower than `pp_size` is raised to `pp_size` with a warning.
- `per_device_train_batch_size` is the number of rows the chain processes in an optimizer step. It is split
  into the microbatches, so it has to be a multiple of the microbatch count. The recipes run 8 rows in 8
  microbatches.
- `data_parallel_size` is divided by `pipeline_parallel_size`, because one batch is consumed by a whole chain.
- If you set `pipeline_split`, it must sum to the number of layers and the boundaries must fall on the period
  of `layer_types` (see [Split-offset constraint](#split-offset-constraint)).
- You have to set `max_length`. The pipeline freezes its P2P shapes on the first step, so it pads every batch
  to `max_length`. Offline GRPO has no `max_length` key, so it pads to
  `max_prompt_length + max_completion_length`, both of which are required. If you set `max_length` to the
  model's context window, you get a warning, because every row then does full-window compute. The train
  dataloader runs with `drop_last=True`, which is forced and logged if the config leaves it off.

The number of microbatches is what determines the size of the bubble. The trainer warns if you go
below `4 × pp_size` microbatches. At `2 × pp_size` the 1F1B bubble, `(pp − 1)/(m + pp − 1)`, is a
fifth of the step at `pp_size = 2`, and it rises toward a third as you increase `pp_size`. To keep
the bubble at 10%, you need `9 × (pp_size − 1)` microbatches.

**Raising `pp_size` does not shrink the bubble.** With one row per microbatch, which is what packing
requires, and no ETP, the number of microbatches is `m = T × pp_size`, where
`T = global_batch_tokens / (world_size × max_length)`. So the 1F1B bubble, `(pp − 1)/(m + pp − 1)`,
increases with `pp_size` and approaches `1/(1 + T)`. What determines the bubble is the global batch
you accept, not the number of stages.

At world 512, `max_length` 8192 and `pp8`, a 4.2M-token step gives `m = 8` and a 47% bubble. A 10%
bubble requires `m = 63`, or about 33M tokens per step. Only an interleaved (virtual-stage) schedule
would change this, and none is wired.

By default Halo uses a **head-weighted** partition, which takes into account that the last stage has
to run the `lm_head` matmul and the cross-entropy. For Qwen3-8B these operations cost about as much
compute as 3 decoder layers. The last stage is given a layer budget that is reduced by that cost, and
snapped to the `layer_types` period. The earlier stages take the difference.

If there are leftover layers that the earlier stages cannot split evenly, they go to the middle stages
first, before stage 0, which holds the embedding and, under 1F1B, has the most microbatches in flight.

For example, the 36 layers of Qwen3-8B are partitioned `[9, 10, 10, 7]` at `pp4`. Any partition is
gradient-exact. Only throughput changes. You can see the chosen partition in the logs at startup.

## Model support

A stage is the real backbone with its layer list sliced. If it is not the last stage, its final norm is
neutralized. If it is not the first stage, it drops the input embedding (found through
`get_input_embeddings`, including any norm it carries) and runs from `inputs_embeds`. This way each
stage inherits the family's rotary embeddings, mask construction, `layer_types` handling and EP layers.

Families are registered in `PP_FAMILY_SPECS` (`halo/distributed/pipeline_parallel/families.py`), one
`PPFamilySpec` per family, keyed by its backbone class. A spec with `validated=True` is registered, since its
stages reproduce the unsplit model on the pipeline GPU tier. `tests/cpu/conventions/test_pp_family_roster.py`
makes sure every such family has a GPU row that runs it, and a MoE one also has a row with its experts
distributed. A spec with a `refusal` is refused with that reason. A backbone no spec registers is refused by
name, with `<Backbone> is not registered for pipeline parallelism (PP_FAMILY_SPECS); registered: ...`.
`reject_unsupported_pp_structure` (`model_rules.py`) checks, in order, the decoder-layer list, the family
refusal, a composite that splits only as its text class (`text_only_model: true`), the tie gate, the head
transform, live MTP layers and the registration, so a tied or MTP-carrying checkpoint names that reason first.

| Family (backbone) | Verdict | Constraint |
|---|---|---|
| Qwen3 dense (`Qwen3Model`) | registered | period = `layer_types` pattern when sliding is enabled. 0.6B, 1.7B and 4B ship `tie_word_embeddings=True` and are refused by the tie gate; 8B and up are untied |
| Qwen3.5 / 3.6 dense and MoE text towers (`Qwen3_5TextModel`, `Qwen3_5MoeTextModel`) | registered | period 4 (`L,L,L,F`), so `pp_size` ≤ 8 for a 32-layer checkpoint, 10 for 40 layers. Qwen3.5-2B and 4B ship `tie_word_embeddings=True` and are refused by the tie gate; 9B, 35B-A3B and Qwen3.6-35B-A3B are untied. `text_only_model: true` for the shipped multimodal checkpoints; packed rows keep their documents apart on the markers each stage rebuilds ([Packing](#packing)); the family has no exportable bias slot and `aux_loss` is severed, so balance with `none` |
| GPT-OSS 20b / 120b (`GptOssModel`) | registered | period 2, so `pp_size` ≤ 12 for 20b (24 layers), 18 for 120b (36 layers). `bias_update` or `none` balancing |
| Qwen3 MoE (`Qwen3MoeModel`) | registered | any split offset (no `layer_types`). The family has no exportable bias slot and `aux_loss` is severed, so balance with `none`: `auto` resolves to `aux_loss` and is refused at the hub's `router_aux_loss_coef: 0.001` |
| GLM-4 MoE Lite (`Glm4MoeLiteModel`) | registered | any split offset; layer 0 is dense. `auto` resolves to `bias_update` on the EP layers (`gate.e_score_correction_bias`). The hub's `num_nextn_predict_layers: 1` is metadata and passes |
| Laguna S / XS 2.1 (`LagunaModel`) | registered | period-4 `full,s,s,s` list, so `pp_size` ≤ 12 for S (48 layers), 10 for XS (40 layers). `auto` resolves to `aux_loss`, which the released `router_aux_loss_coef: 0.0` leaves off; `bias_update` balances and exports through `experts.e_score_correction_bias` |
| Inkling (`InklingTextModel`) | registered | period 6 (5 sliding : 1 full), so `pp_size` ≤ 7 for Inkling-Small (42 layers). `auto` resolves to `bias_update` on the EP layers; packing is refused ([Packing](#packing)). The shipped composite `InklingForConditionalGeneration` trains text-only, as Step-3.7's does |
| Step-3.7 Flash text tower (`Step3p7TextModel`) | registered | period-4 `full,s,s,s` list ([split offsets](#split-offset-constraint)). The family ships only the composite `Step3p7ForConditionalGeneration`; a text-only run of it is admitted (tower and projector re-emitted in every checkpoint), image data is refused. The hub's `num_nextn_predict_layers: 3` is metadata and passes. `auto` resolves to `bias_update` on the EP layers |
| DeepSeek-V4 (`DeepseekV4Model`) | registered | hyper-connection boundary, any split offset. All `hash_moe` layers (`mlp_layer_types`, the first 3 by default) must be on stage 0, since their `tid2eid` router needs `input_ids`, which only stage 0 has. Balance with `bias_update` or `none`. Eager attention only (family). Offline GRPO takes one row per batch ([Row positions](../training-methods/grpo/offline.md#row-positions)) |
| GLM-5 Next text tower (`Glm5NextTextModel`) | registered | hyper-connection boundary, any split offset; a stage may not begin on a `shared` DSA indexer layer (`indexer_types`; GLM-5.3-Flash ships all `full`). The composite `Glm5NextForConditionalGeneration` trains text-only, as Step-3.7's does; packing is refused ([Packing](#packing)). `auto` resolves to `aux_loss` and is refused at a live `router_aux_loss_coef`; `bias_update` balances and exports through `gate.e_score_correction_bias` |
| Qwen3.8-Flash-Next and Qwen4-35B-A3B text towers (`Qwen4ExpTextModel`, `Qwen4MoeTextModel`) | registered | hyper-connection boundary, any split offset; later stages take the token ids their PLE layers read ([Token ids on later stages](#token-ids-on-later-stages)), and each stage saves its own n-gram tables ([Checkpoints and resume](#checkpoints-and-resume)). `text_only_model: true`, or the composite text-only, which no test has split on Qwen4's ([Qwen4-35B-A3B](../models/qwen4_exp.md#qwen4-35b-a3b)); full fine-tuning with `moe_balancing: none` ([Qwen3.8-Flash-Next](../models/qwen4_exp.md#pipeline-parallelism)) |
| Nemotron-H text class (`NemotronHModel`) | registered | any split offset, as its blocks follow no period and each reads its mask by its own `block_type`; without a cache every Mamba layer scans from a zero state. `text_only_model: true`, since the composite keeps its head below its root and is refused. `auto` resolves to `bias_update` on the EP layers. The hub's `num_nextn_predict_layers: 1` is metadata and passes |
| Muse Glimmer text tower (`MuseGlimmerTextModel`) | registered | period 4 over both `layer_types` and `layer_rope_theta`, so `pp_size` ≤ 13 on 52 layers. A text-only run of the composite is admitted, but image data is refused, and so is a row holding a `<|patch|>` or `<|video|>` id: the composite's forward replaces placeholder ids and embeds id 0's row in their place, whereas stage 0 embeds the placeholder's own row ([Muse Glimmer](../models/muse-glimmer.md#parallelism)) |
| Zaya (`ZayaModel`) | refused | two tensors cross every layer boundary, the fp32 residual stream and the accumulating EDA router state (`prev_router_hidden_states`), a mixed-dtype boundary the single-activation contract does not carry, and the loop also selects `layer_types` by list position |
| Gemma 4 (`Gemma4TextModel`) | refused | per-layer embeddings sliced by enumerate position, and the trailing KV-shared layers read an earlier layer's K/V through a forward-threaded dict |
| Inkling 2 (`Inkling2TextModel`) | refused | each decoder layer reads a learned mix of every completed residual block before it (`block_states`), a stack the loop grows layer by layer, which one activation at a stage boundary does not carry |
| Inkling-2-Mini (`Inkling2LoopTextModel`) | refused | Inkling 2's `block_states` stack, and its looped layers run once per pass, each pass restarting from the states before the loop and reading the previous pass's block states |
| Any other backbone (Bailing, Mistral 4, LFM-2, Cohere2 MoE, Qwen3-Next, …) | not registered | refused by name |

Models with **live** MTP tail layers are refused, because MTP re-embeds `input_ids` in the middle of the
backbone and would need a second cross-stage stream. Live means built, with a decoder list longer than
`num_hidden_layers`. So an MTP count that a native family ships as checkpoint metadata passes
(`num_nextn_predict_layers`, `mtp_num_hidden_layers`, `num_mtp_layers`), and transformers drops those weights
at load.

**Hyper-connection families** carry the widened residual between layers. In DeepSeek-V4 and GLM-5 Next,
`hc_head` collapses a `[batch, seq, hc_mult, hidden]` stream. In Qwen3.8-Flash-Next, `hyper_connection_mixer`
collapses a flat `[batch, seq, hc_count * hidden]` stream. That mixer is its only post-layers module, and it
is declared as its final norm. Off the last stage, each spec neutralizes the collapse, as it does the norm. It
binds a mid-chain forward that takes the received stream and feeds it to the layer loop, rather than
re-widening it. It also refuses anything but the full stream. Any split offset is exact, because all three
select per-layer inputs by the layer's own attributes (`layer_types_rebase_safe`).

### Token ids on later stages

Some model families have layers that re-read the token ids partway through the network. When a family has
layers like this, it declares the backbone kwarg that they take the token ids through
(`PPFamilySpec.token_ids_kwarg`). Qwen3.8-Flash-Next does this for its per-layer embeddings (PLE), which look
up their n-grams from `ple_input_ids`.

Every rank in a chain already has the batch, so the runner passes the non-first stages of a family like this
the microbatch's `input_ids` as a `token_ids` kwarg. The ids are split with the rows, and none are passed
across a stage boundary.

A stage that should take the token ids and is given none raises.

DeepSeek-V4 has no kwarg declared, because its `hash_moe` layers stay on stage 0.

### Boundary cost

Each stage edge carries one bf16 tensor per microbatch in each direction (the activation forward,
its gradient back), and nothing else. Masks, `position_ids` and `labels` are re-sliced locally on
every rank from the batch it already holds, and shape inference exchanges meta tensors once.

| Boundary | bytes/token, one direction | 32k-token microbatch, one crossing | NVLink 5 (900 GB/s, spec) | EFA (92.8 to 96.2 GB/s, measured below) |
|---|---:|---:|---:|---:|
| plain residual, `H=4096` | 8 KiB | 256 MiB | 0.3 ms | 2.9 ms |
| hyper-connection stream, `H=4096, hc_mult=4` (GLM-5.3-Flash, DeepSeek-V4-Flash) | 32 KiB | 1 GiB | 1.2 ms | 11.2 ms |
| hyper-connection stream, `H=2560, hc_count=4` (Qwen3.8-Flash-Next) | 20 KiB | 640 MiB | 0.75 ms | 7.0 to 7.2 ms |

Forward plus backward doubles each cell. `1f1b` waits on every P2P batch before the dependent compute, so
these times are added to the step time instead of overlapping compute. torch also keeps
`2 × pipeline_microbatches` boundary buffers per mid-chain stage for the whole run, which is 16 GiB at 8
microbatches of 32k tokens on the `hc_mult=4` stream (4 GiB for a plain residual). Only
`pipeline_parallel_size` affects the traffic, and the position of the cut does not.

Measured between two B300 nodes over EFA, NCCL send/recv from each rank to its peer on the other node
moves 92.8 GB/s per GPU pair at 256 MiB and 96.2 GB/s at 1 GiB. It sustains that rate with all eight
pairs sending at once (776 GB/s in total). The EFA column above uses those rates.

### Split-offset constraint

GptOss, Qwen3, Qwen3.5/3.6, Step-3.7, Laguna and Inkling choose each layer's attention mask from its position in
the layer list, and Muse Glimmer does the same for its NoPE layers, reading them off `layer_rope_theta[i]`.
`POSITION_INDEXED_LAYER_FIELDS` (`partition.py`) names the lists that are read this way. If a stage did not start
on a whole number of periods of these lists, its sliding-window layers would get a full causal mask, or a NoPE
layer would be rotated, so `validate_partition` raises at split time, on every rank. The hyper-connection families
(`layer_types_rebase_safe`) are exempt. The period is the smallest shift `p` that leaves every such list unchanged
(`layer_types[p:] == layer_types[:-p]`). Even a ragged list has one: Step-3.7-Flash's 45 layers are 11 whole
`full,s,s,s` periods plus one layer, so its period is 4.

This caps the number of stages at `pp_size <= num_layers // period`.

The default splitter snaps each boundary to the period, and leaves the ragged tail on the last stage. For
example, with `pp2`, 45 layers and a period of 4, it uses the split `[24, 21]`. A manual `pipeline_split`
is not snapped, so with 60 layers a hand-written split of `[30, 30]` is rejected, but the default split of
`[32, 28]` passes.

## PP + EP (MoE)

The EP dispatch and combine happen inside each stage, because the EP groups have the stage's rank
offset built in, and only the P2P activations go across stages. PP + EP is the shape to use for a
large MoE across nodes.

- **Every stage must carry at least one MoE layer** at `ep_group_size > 1` (EP and PP+ETP). Choose a
  `pipeline_parallel_size` or `pipeline_split` that puts MoE layers on every stage. A partition with a
  dense stage raises at setup, because that stage would run a different collective program than its MoE
  peers and deadlock at the gradient norm.
- The FSDP wrap for a stage is EP-aware. Either the EP layers are ignored by FSDP (`ep_group_size>1`), or
  they are sharded as DTensors on the stage mesh (`ep_group_size==1` with `fsdp_shard_ep1_experts`). If
  you set `fsdp_shard_ep1_experts: false` at `ep_group_size==1`, it is rejected under PP.
- EP gradients are synced in a single deferred post-backward sweep
  (`EPConfig.sweep_reduces_across_replicas`), not in per-backward hooks. Those would be called on every
  microbatch, so they would re-scale gradients that have already been synced. The sweep is turned off at
  `ep_group_size == 1` with the default `fsdp_shard_ep1_experts`, where FSDP2's own reduce-scatter syncs
  the experts. Router and replicated averages are reduced over the rank block of the stage, never over
  the world.
- The gradient norm is exact and identical on every rank. If all the stage parameters are DTensors, it is
  one world all-reduce of each rank's local squared norm. Otherwise, it is stage-scoped reduces and then
  one sum across the pipeline chain.
- For router balancing, `bias_update` can be used as long as the family's EP layers export the bias, and its
  counter all-reduce is stage-scoped. `bias_update_transient` is refused. The split also breaks the HF
  aux-loss path, so `aux_loss` is rejected at split time when `router_aux_loss_coef` is live. If the family
  exports the bias, and only then, the error message points you to `bias_update`. `MoEMetricsCallback` is
  skipped under PP.
- Gradient checkpointing works. The recompute replays the DeepEP dispatch and combine from each frame instead
  of issuing new ones, so it works with the schedule's in-flight microbatches
  ([EP checkpoint scope](expert-parallelism.md#gradient-checkpoint-dispatch-replay)). Each microbatch sizes
  its own dispatch, because the DeepEP capacity generation is registered on `PipelineStageModule`.
- In the equivalence gates, gpt-oss is checked against a bf16 ep1 twin
  (`tests/gpu/parallelism/pp/test_pp_ep_vs_unsplit.py`). The expert-output sum is unfused on both sides,
  because the fused un-permute rounds a rank's local top-k sum once. All other registered MoE families are
  checked against their unsplit ep1 twin through the real trainer at `ep2` (`test_pp_family_vs_reference.py`).
  This second gate runs in fp32 under ETP, and for hyper-connection families also wherever no DeepEP dispatch
  runs, because the base and scale gradients of such a family are 4 to 5 orders of magnitude smaller than the
  largest gradient in the layer, and bf16 accumulation order decides them. A bf16 `ep2` row does not score
  these parameters, and the fp32 ETP row does.
- As a correctness smoke test, one released checkpoint has been run through the split.
  Qwen3-30B-A3B-Instruct-2507 was run at `pp2 × ep4` with `moe_balancing: none`, as two `torchrun`
  agents on one host, and it tracks `ep8` over 20 steps with a mean relative loss gap of 3.4e-4 (largest
  1.16e-3).

## PP + ETP (MoE)

Here pure expert-tensor parallelism is used within each stage (`expert_parallel_size: 1`,
`expert_tensor_parallel_size: k`). Each rank holds a `k`-way shard of every expert, split along the FFN
intermediate dimension. The partners' outputs are then summed in token space by `SumAcrossGroup`. The stage
has `stage_world_size / k` data-parallel replicas.

- ETP partners are **not** DP replicas, because they hold shards of the same expert and are fed the same
  batch. The deferred sweep divides the expert leg by `stage_world_size / expert_tp_size`.
- The ETP all-reduce is part of the model's math, in the forward and backward pass, so it is not
  deferred. This is only safe because with `ep_size == 1` there is no DeepEP combine to interleave with
  the all-reduce, so adding EP on top is rejected.
- The equivalence gate (`tests/gpu/parallelism/pp/test_pp_etp_vs_unsplit.py`) is run in fp32. That is
  because ETP changes the order in which the sums are computed to produce the output of an expert. In
  bf16, this flips near-tied top-k picks, without there being a sync bug. Saving, exporting (each expert
  as a whole, under the global layer names) and exact resume are all covered on GPU
  (`test_pp_ep_resume.py --mode etp2`) and on CPU
  (`tests/cpu/checkpoint/test_pp_sharded_save_roundtrip.py`).

## Rejected combinations

The [capability-matrix allowlist](README.md#supported-combinations) refuses the first five before any rank
math, and the rest are refused by their own gate.

| Combination | Why |
|---|---|
| PP + TP | transformers reconciles a `replicated_with_grad_allreduce` plan entry (Qwen3 `q_norm`/`k_norm`) with a per-backward all-reduce hook the schedule disables on non-final microbatches, so the hook re-reduces accumulated history. |
| PP + CP | The pipeline loss normalizer is stage-wide with no cancelling `× cp_size`, so every gradient comes out `cp_size×` too small, silently. |
| PP + EP + TP | The deferred expert sweep needs FSDP to shard non-expert params over the EP group, while EP+TP shards them over the 2-D `(dp, tp)` mesh. |
| PP + EP + CP | The deferred sweep divides by the number of stage ranks, as if each one were a distinct DP replica, but CP ranks are not. Every expert gradient therefore comes out `cp_size×` too small. |
| PP + EP + ETP | The expert-TP all-reduce cannot be deferred, so at `ep_size > 1` it interleaves with the DeepEP combine of the same backward in an order not guaranteed to agree across ranks ([PP + ETP](#pp--etp-moe)). |
| PP + HSDP | HSDP's 2-D mesh is built over the whole world and cannot be restricted to a stage's rank block. |
| PP + `fsdp_reshard_after_forward` / `fsdp_reshard_after_backward: false` | The schedule pins each stage unsharded across the backward and drives FSDP's post-backward itself. |
| PP + tied embeddings | The embedding on stage 0 and the head on the last stage diverge from step 1. The structure gate refuses to load such a model, since config validation cannot see the model. A composite that is loaded through its text class is judged on what either config level declares, and its stage config saves that tie. |
| PP + an unregistered or refused family | Refused by the structure gate on the meta shell ([Model support](#model-support)). |
| PP + PEFT / expert LoRA | The adapter save writes stage-local layer indices from one stage, the PP resume restores no adapter, and `layers_to_transform` / `all-linear` resolve against re-based layers. A model that is already PEFT-wrapped when you pass it (a `PeftModel`, or tuner layers injected in place) is refused at the split as well. The split drops the `PeftModel` (and any prompt encoder on it) and keeps only the tuner layers inside the backbone. So no adapter is saved, and the stage parts carry `base_model.model.*` / `.base_layer` names that `from_pretrained` cannot load. |
| PP + `save_sharded_ep` | The per-rank partial format carries no stage layer offset, so shards from different stages would collide. |
| PP + `push_to_hub` on per-node output storage across nodes | The Trainer uploads from global rank 0, whose node lacks the other stages' parts. Upload from a shared output directory, or from the [merged](#per-node-export) one. |
| PP + `torch_compile` | The schedule captures the stage module at setup, so a compiled wrapper installed afterwards never runs. |
| PP + reentrant GC | Reentrant checkpointing runs its forward under `no_grad`, which makes FSDP2 skip registering the pre-backward hooks. You can use `use_reentrant: false`, where `every_n_layers` counts from the first local layer of each stage. |
| PP + `optim: muon` / `flash_adamw` | The stage-local optimizer build and the per-stage optimizer shards a resume restores are validated with the AdamW family only. |
| PP + `moe_balancing: bias_update_transient` | The transient side-buffer is a plain attribute the stage split and the PP resume never carry. |
| PP + `lowp_precision` other than `bf16` | `lowp_keep_first_blocks`/`lowp_keep_last_blocks` would apply to every stage's own ends instead of the network's. |
| PP + `moe_backend: mok` | MoK runs pure EP alone, so `_reject_mok` refuses every other axis at config time ([Mixture-of-Kittens backend](expert-parallelism.md#mixture-of-kittens-backend)). |
| PP + quantized (QLoRA) loading | The stage loader materializes plain weights, never bitsandbytes `Params4bit`, and the stage's FSDP2 wrap cannot shard `Params4bit` either. The adapter QLoRA trains is PEFT, which is also refused above. |
| PP + `accelerate launch` | Accelerate owns the FSDP/DDP wrap the pipeline replaces. Launch with `torchrun`. |
| PP + padding-free collators | Their flattened width varies per batch while the P2P buffers are frozen, and the single row cannot be microbatched. Use [packing](#packing). |
| PP + `activation_offloading` | TRL implements it by wrapping `training_step`, which the PP schedule never calls. |
| PP + image-bearing VLM training | The vision tower and projector are not in any stage. The run is refused if there is image evidence (a dataset image column, embedded image parts, or a collator declaring image columns). A text-only run of a composite checkpoint is admitted and re-emits the tower unchanged, and `text_only_model: true` drops it from the build. |
| PP + a row holding a media placeholder id, on a composite whose forward replaces placeholder ids | Stage 0 embeds the raw ids, so each placeholder gets its own row, while such a composite's forward embeds a placeholder as another id, even when the batch has no media (`replaces_media_placeholder_ids`, `halo/models/media_placeholders.py`). Of these, PP loads only Muse Glimmer whole, and its forward embeds each as id 0. For such a model, `run_trainer` refuses a train or eval row whose token-id columns hold an id the model config names as `image_token_id`, `video_token_id`, `audio_token_id`, `image_token_index` or `video_token_index`. The error names the token, the column and the row, and it comes once the trainer has tokenized and before the first step (`reject_pp_media_placeholder_rows`, `halo/entrypoints/data_setup.py`). Only a map-style `datasets.Dataset` split is scanned: a streaming split or a datatrove token source is not read. Text that spells a placeholder tokenizes to its id. Every other composite PP loads whole embeds a quoted placeholder with its own row on both paths, so its rows are not read. |
| PP + layer-indexed `freeze_layers_patterns` / `unfreeze_layers_patterns` | Each stage's layers are re-based to index 0, so a global index selects the wrong layer ([Configuration](../reference/configuration-reference.md#commonscriptarguments)). |
| PP + a stage that is not a whole number of NVLink domains, or a one-rank stage | Every intra-stage group must stay inside one stage, and the stage FSDP wrap assumes DP ≥ 2 ([Rank layout](#rank-layout)). |
| PP + `fsdp_defer_grad_sync`, or `fsdp_shard_ep1_experts: false` where EP layers meet `ep_group_size == 1` | The schedule already reduces once per step; with ep1 experts unsharded, a MoE stage and a dense stage run different collective programs and deadlock at the gradient norm ([PP + EP](#pp--ep-moe)). |
| PP-only knobs at `pipeline_parallel_size: 1`; `pipeline_microbatches` with `gradient_accumulation_steps > 1`; a `per_device_train_batch_size` the microbatch count does not divide; an unset `max_length` | Nothing reads the knobs there; the microbatches are the accumulation and split the per-device batch; the P2P shapes freeze at `max_length` ([Configuration](#configuration)). |
| PP + live MTP tail layers, or a head transform the last stage cannot reproduce | MTP re-embeds `input_ids` mid-backbone ([Model support](#model-support)), and the last stage applies the family's head path itself ([Fused head](#fused-head-and-loss-on-the-last-stage)). |
| PP + `aux_loss` with a live `router_aux_loss_coef`, or a stage with no MoE layer at `ep_group_size > 1` | The split severs the aux-loss path; a dense stage runs a different collective program than its MoE peers and deadlocks ([PP + EP](#pp--ep-moe)). |
| PP + `compute_metrics` on DPO, KTO or offline GRPO, or an eval batch size other than the train one | No pipeline reproduces their prediction convention; the P2P shapes are frozen ([Evaluation](#evaluation)). |
| PP + DPO/KTO with positional `model`/`args`, a live `ref_model`, or reference log-probs not precomputed | The PP reference contract is precompute-only ([Trainer support](#trainer-support)). |
| PP + `packing` on a model whose conv / linear-attention layers read no boundary at all (GLM-5 Next and Inkling in the roster), on GatedDeltaNet layers without their segment-aware kernels, or with more than one packed row per microbatch | No marker reaches those layers, the torch fallbacks drop the markers, and FlashAttention isolates documents only at batch size 1 ([Packing](#packing)). |

## Fused head and loss on the last stage

The last stage folds `lm_head` and the cross-entropy into its forward and returns the summed loss, so
the `[microbatch, seq, vocab]` logits plane and its gradient are never materialized. The head runs
over token chunks of `max(1, 128M // vocab_size)` rows (`logit_chunk_rows`), each under a
non-reentrant checkpoint. At `V=201088`, `S=8192` and one microbatch row, this removes 3.29 GB of
bf16 logits and an equal amount of logit gradient. The loss and activation gradients are unchanged.
The head weight's gradient is reassociated per chunk (about 7e-7 relative in fp32 and 1e-2 in bf16).

The fused loss is on by default, and you can go back to the logits path with
`HALO_PP_FUSED_HEAD_LOSS=0`. `PipelineLossAdapter.stage_loss` only fuses the causal-LM CE on raw-logit
predictions, which is the default `causal_lm_token_loss` with no `predictions_fn`. Only SFT uses this.
Every other trainer declares its own token loss. The forward-only pass used for `compute_metrics`
un-fuses and returns real logits. The gate is `tests/gpu/parallelism/pp/test_pp_fused_head_loss.py`. It
runs pp2×dp2 on a tiny Qwen3 (fp32, sequence length 1024, vocabulary 65536), with and without GC, and
checks that the loss matches within `1e-6` relative and every gradient within `1e-5`. On this test, the
fused loss cuts last-stage peak memory from 1045.9 to 470.9 MiB.

The last stage applies the same transform the family's `*ForCausalLM.forward` applies around
`lm_head` (Cohere's `logit_scale`, Gemma's softcap, Granite's division) to the logits it returns and
inside the fused loss. The chunked GRPO log-probs apply the same transform, which is verified
against the family's forward (`halo/models/head_transform.py`). A family whose forward it does not
reproduce is refused on every rank.

## Attention, masks, and checkpointing

- Padding masks are exact. A mid-stage forward builds a bitwise identical mask, because the mask is built
  only from `inputs_embeds`, the 2D mask and `position_ids`. The masks are equivalence-gated on ragged
  right-padded batches under eager, SDPA and FA4 varlen.
- The schedule has no JIT compile stalls, because the loader compiles the FA4 kernels before the split.
- Under PP, Liger's `cross_entropy` and `fused_linear_cross_entropy` are force-disabled. A stage forward
  is run without labels, so FLCE would claim a saving that it does not deliver. And `cross_entropy` would
  rebind `F.cross_entropy` process-wide, which would affect the last-stage loss. The stage loss does its
  own chunked fp32 CE ([Liger](../optimization/liger-kernels.md)).
- Non-reentrant gradient checkpointing is gradient-exact, because the per-microbatch phase holds FSDP's
  reduction off and recompute cannot trigger a premature reduce-scatter.
- The schedule reduce-scatters once per step, so the stage holds its unsharded gradient for the whole
  microbatch loop. Until then, each rank holds a full gradient of its stage's FSDP-managed parameters: 2
  bytes per parameter in bf16, and 4 with `fp32_grad_reduce` or `fp32_non_ep_params`, which config
  validation warns about.
- Turn GC off when you have the memory, dense or with EP. Under `1f1b` the first stage holds up to
  `pp_size` microbatches over its share of the layers, as much as accumulating over the same microbatches
  without PP. TRL's `SFTConfig` turns `gradient_checkpointing` on by default, so the Qwen3-8B and gpt-oss
  recipes turn it off ([Measured throughput](#measured-throughput)).

## Measured throughput

Between machines on a fast link, PP does not speed up a model that fits on one machine. It runs 4.0% below `dp16` on Qwen3-8B and 15.9% below `ep8` with DP on gpt-oss-20b. It leads when the alternative sends attention or experts across the link, when the link is slow, or when the model's experts and optimizer state do not fit on one machine. On one machine, the only gain is with EP, where it halves the dispatch group.

Rates are tokens per second per GPU over the steady steps on B300 with Halo 1.2.0, one run per arm. Within a block, the arms train the same rows at the same tokens per GPU per step. Peaks are allocated GiB, the highest rank of each stage. Every gpt-oss row uses grouped GEMM and `moe_balancing: bias_update`, and the Qwen3-8B and gpt-oss rows use packed `HuggingFaceH4/ultrachat_200k`.

A PP rate counts attended tokens. A PP batch is padded to `max_length`, and the count comes from its `attention_mask`, or the `row_lengths` of packed rows, so the rate `EfficiencyCallback` logs is the same for any layout on the same rows. Halo 1.2.0, which ran these measurements, counted every padded row instead, so it logged 17,709 for the 17,608 below, 15,820 for 15,715 and 2,556 for GLM-5.3-Flash's 2,423. The PP rates on this page divide the attended tokens of the matching non-PP arm, on the same rows, by PP's step time.

![Tokens/s/GPU on B300. Two 8-GPU machines on a fast link: Qwen3-8B pp2 × dp8 at 17,608 is 4.0% below dp16 and 1.63× dp8 × tp2; gpt-oss-20b pp2 × ep8 at 15,715 is 15.9% below ep8 with DP and 3.82× ep16. Forced onto plain TCP sockets, pp2 × dp8 holds 15,414 where dp16 falls to 1,117. One machine: pp2 × dp4 is 8.5% below dp8, and pp2 × ep4 is 9.2% above ep8. GLM-5.3-Flash full fine-tune: pp2 × ep8 at 2,423 is 1.61× ep16, and ep8 with DP runs out of memory](../assets/benchmarks/pp_throughput.png)

### Two machines on a fast link

These numbers come from two 8-GPU machines over EFA, one stage per machine, at `max_length` 4096 on Qwen3-8B and 8192 on gpt-oss-20b, with m=8 (a 1/9 bubble). Each rate is the median of 10 steps.

| Model | Layout | GC off | Peak | GC on | Peak |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | `dp16` | 18,337 | 42.2 | 15,000 | 24.5 |
| | `pp2 × dp8` | **17,608** | 41.3 / 28.6 | **14,810** | 22.1 / 20.7 |
| | `dp8 × tp2` | 10,780 | 31.0 | 6,663 | 20.5 |
| gpt-oss-20b | `ep8` with DP | 18,685 | 63.1 | 14,932 | 39.0 |
| | `pp2 × ep8` | **15,715** | 53.3 / 28.5 | **12,796** | 25.9 / 18.0 |
| | `ep16` global | 4,115 | 60.9 | 3,806 | 31.1 |

- Against DP, with any experts local, PP is 4.0% slower than `dp16` with GC off and 1.3% slower with it on. Against `ep8` with DP, it is 15.9% and 14.3% slower.
- PP beats the TP and cross-node EP layouts, again GC off then on, by 1.63× and 2.22× over `dp8 × tp2` and by 3.82× and 3.36× over `ep16`, whose dispatch crosses the link in every MoE layer. Both PP rates repeat within 0.4%.
- PP's memory saving falls on its last stage. With GC off, that stage peaks at 0.68× the DP row on Qwen3-8B and 0.45× on gpt-oss-20b, versus 0.98× and 0.84× on the first stage.
- Turning off GC raises PP's own rate by 18.9% on Qwen3-8B and 22.8% on gpt-oss-20b, for 1.9× and 2.1× the allocated peak. The whole-device peaks are 49.2 GiB on stage 0 and 35.7 GiB on stage 1 for Qwen3-8B, and 70.4 and 40.8 GiB for gpt-oss-20b.

### A slow link

Here the same two machines are forced onto plain TCP sockets, with Qwen3-8B and GC off. PP runs at 13.8× the rate of `dp16`. `pp2 × dp8` gets 15,414, or 0.875× of its fast-link rate, while `dp16` drops to 1,117, or 0.061× of its own.

### A model too large for one machine's expert group

These rates are from a GLM-5.3-Flash full fine-tune on two 8-GPU machines with GC on, m=8, one padded row of about 7,750 tokens per microbatch and stages of 24 and 21 layers. `pp2 × ep8` runs at 2,423 (12.82 s a step), 1.61× the 1,504 (20.63 s) of `ep16` global, and peaks at 218.7 / 197.9 GiB against 214.1. With torch's general attention kernel and upstream's hyper-connections, the same arms run at about 1,060 and 913, a 1.16× lead ([GLM-5 Next → Throughput](../models/glm5-next.md#throughput)). `ep8` with DP runs out of memory in the first optimizer step, because at 40.2B trainable per rank AdamWBF16's state takes the allocation to 243–250 GiB of 267.7.

### Qwen3.5 and 3.6 text towers

These also fit in `ep8` with DP. Each runs its text tower through its class on two 8-GPU machines, at `max_length` 8192 on packed rows, m=8 and `moe_balancing: none`, and each rate is the median of steps 4–13 on the same rows. On Qwen3.5-35B-A3B with GC off, `pp2 × ep8` runs at 15,306 tok/s/GPU against 15,758 for `ep8` + DP (0.97×), at 126.7 / 62.7 GiB against 148.7. With GC on it runs at 12,202 against 12,994 (0.94×), at 59.5 / 39.1 GiB against 91.0. On Qwen3.6-35B-A3B with GC off it runs at 15,202 against 15,698 (0.97×), at 126.5 / 63.0 GiB against 149.0. PP is 3 to 6% slower here, but it saves memory, most of all on the last stage.

A one-step save was merged with `merge_pp_stages.py` and its tower was reattached with `reattach_vision_tower.py`, and it loaded as the composite with no missing or unexpected keys.

### Qwen3.8-Flash-Next and Nemotron 3.5 Super VL

`pp2 × ep8` at m=8 runs out of memory in the first step with GC off on Qwen3.8-Flash-Next and Nemotron 3.5 Super VL, at about 260 of 267.7 GiB. With GC on, 13 steps ran at 16.89 and 13.69 s a step, 1,940 and 2,394 tok/s/GPU as logged by 1.2.0, which counted padding, at 115.7 / 78.2 and 100.9 / 96.8 GiB.

### One 8-GPU machine

The following rows run with GC off at `max_length` 8192, 524k tokens (64 rows) per step and m=16 (a 1/17 bubble). Each rate is the median of steps 6 through 15.

A single `torchrun` refuses an NVLink domain that is smaller than its node (`nvlink_domain_size` must be a multiple of `gpus_per_node`). The `pp2` rows therefore use two `torchrun` agents in the same container, with `--nnodes=2 --nproc_per_node=4`, one with `--node_rank=0` on `CUDA_VISIBLE_DEVICES=0,1,2,3` and the other with `--node_rank=1` on `4,5,6,7`. Halo sees each agent as a 4-GPU node and each half is one stage. The traffic between the halves stays on the host, over NCCL shared memory, so these rows measure the schedule and the narrower groups, not an inter-node link. The `dp8` and `ep8` rows use one agent on the host's 8-GPU domain.

| Model | Layout | tok/s/GPU | Peak |
|---|---|---:|---:|
| Qwen3-8B | `dp8` | 21,359 | 68.5 |
| | `pp2 × dp4` | **19,537** | 66.3 / 40.4 |
| gpt-oss-20b | `ep8` | 19,989 | 63.1 |
| | `pp2 × ep4` | **21,836** | 62.6 / 36.5 |

- The dense model has nothing to offset the bubble, and `pp2 × dp4` is 8.5% slower than `dp8`.
- With EP, halving the dispatch group cuts the DeepEP cost by more than the bubble adds, so `pp2 × ep4` is 9.2% faster than `ep8`. Both gpt-oss rates are still increasing over this window, so take the gap as a median of one run each.

## Packing

`packing: true` works with PP. PP pads every batch to `max_length`, so packing is the way to avoid full-window
compute when you have short rows. Each stage rebuilds the segment markers that a model's conv or
linear-attention layers use. It builds them from the `position_ids` in its microbatch, the same way the
packing collator builds them for a flattened row. `segment_markers_for` gives `seq_idx` for GatedDeltaNet,
LFM-2 ShortConv and Nemotron-H's Mamba, and `cu_seq_lens` for the delta rule. Qwen3.5 / 3.6,
Qwen3.8-Flash-Next, Qwen4-35B-A3B and Nemotron-H therefore keep the documents in a packed row separate.
GatedDeltaNet needs its segment-aware kernels for this, as it does without PP.

Halo refuses to pack if there is a layer that does not look at any boundary at all, whether or not you set
`allow_cross_document_linear_attention`, because such a layer would otherwise carry its state over from one
document to the next. `find_unmarked_sequence_mixer` is the function that finds these layers, and they are
KDA, Lightning Attention-2 and Inkling's short convolutions. In the roster, that is GLM-5 Next and Inkling.
They still run, but with padded rows, where each row contains a single document. DeepSeek-V4 refuses
multi-document rows on every path
([Document isolation](../data/collators.md#document-isolation-under-packing)).

The function that enforces this rule is `reject_pipeline_packed_rows` in `halo/models/segment_markers.py`. The
collator factory calls it when PP keeps the packed rows. `reject_pp_collator` calls it again on the final
collator of the trainer, no matter what built it.

Under PP, the packing collator does not flatten to `[1, B*L]`. It keeps the `[B, L]` shape of its rows, and
the schedule splits dim 0 into microbatches. It is this split that flattens the rows, so when a microbatch
reaches the stage it is of shape `[1, max_length]`. Setup enforces one requirement:

```yaml
packing: true
per_device_train_batch_size: 4    # must equal the microbatch count
pipeline_microbatches: 4
```

A microbatch with multiple packed rows would leak attention across documents under FlashAttention, which only
derives `cu_seqlens` from `position_ids` if the batch size is 1. The result would be about 1.9 nats of
log-prob error. The gate is independent of the backend
([Document isolation](../data/collators.md#document-isolation-under-packing)).

The tail padding is inert, because its positions restart at 0 every `PAD_TAIL_SEGMENT_CHUNK` (256) tokens, so
it forms a few segments of its own with ignored labels.

Each stage builds these markers once per microbatch, in `PipelineStageModule._segment_kwargs` in
`halo/distributed/pipeline_parallel/stage.py`, from a single host read of the row. On a flash backend, it also
builds the varlen set: `cu_seq_lens_q/k` and the longest segment, as a host-int `max_length_q/k`. The schedule
only splits tensors that have a batch dimension, so the markers that the packing collator builds for a
flattened row cannot be passed in with the batch.

Without the varlen set, each attention layer would have to derive it from `position_ids` again, which costs
three host syncs per layer, and another three in the recompute. A masked microbatch or a microbatch with a
single document gets none, and neither does a non-flash backend on a model family without markers.

## Per-step metrics

Only the last stage computes the loss, but HF logs metrics from global rank 0, which is on the first
stage. To get the last stage's per-step scalars logged, the trainer reads them from
`PipelineLossAdapter.metrics_fn` and broadcasts them down the chain, one fp32 vector per step. Every
rank in the chain then logs the same values.

## Evaluation

Evaluation goes through the schedule on every PP trainer, so you get `eval_loss` as you would normally,
and every rank logs the same broadcast value.

If you do not supply `compute_metrics`, the schedule computes its own loss, microbatched. If you do,
there is a single forward-only pass, and both the loss and the predictions are derived from the merged
output of the last stage. A forward-only drive skips the gradient reduction at the end of the schedule,
so evaluation does not reshard the stage for each batch.

`compute_metrics` is served where a pipeline can reproduce the trainer's prediction convention and
**rejected at construction** elsewhere:

| Trainer | Under PP | Prediction |
|---|---|---|
| SFT | served | whatever `preprocess_logits_for_metrics` returns, hoisted onto the last stage (required) |
| Classification | served | pooled `[B, num_labels]` |
| Reward (BT) | served | `[pairs, 2]` chosen/rejected scores |
| SMPO | served | `[pairs, 2]` chosen/rejected rewards |
| DPO | rejected | TRL hands metrics the raw plane of the `[chosen ⧺ rejected]` concat; PP rows are interleaved |
| KTO | rejected | TRL's convention is the raw plane, `[rows, max_length, vocab]` broadcast to every chain rank |
| Offline GRPO | rejected | its `prediction_step` returns no predictions in any mode |

- `per_device_eval_batch_size` must match `per_device_train_batch_size` if the run evaluates,
  because the P2P shapes are frozen. If the last batch is partial, it is padded with all-ignore
  rows, which contribute 0 and are trimmed off before scoring.
- For SFT, `preprocess_logits_for_metrics` is run on the last stage before the broadcast, so it must
  be row-independent, as argmax and top-k are. SFT `compute_metrics` without it is refused.
- The evaluation gather is done over the data-parallel replicas, because all the chain ranks return
  the same predictions.
- DPO and KTO require their precomputed reference columns to be present in the eval dataset too.

## Loading

Loading is **stage-aware**. Every rank first builds the whole model shell on the meta device and
plans the checkpoint against that key space. It then keeps only the plans for its stage's decoder
layers and re-bases them, so `layers.5` on disk becomes `layers.1` on a stage starting at layer 4.
Exactly those tensors are then streamed from safetensors. `load_pp_stage_model`
(`halo/model_loading/parallel/pp.py`) does this by narrowing the whole-model plan through
`StageKeyFilter`. The peak load memory per rank is

```text
P_ne_layers / pp_size + embeddings + final norm + head        (+ the EP expert slice / ep_size)
```

The embeddings, final norm and head are materialized on every stage and dropped by `build_pipeline_stage`
right after. Under PP+EP, the PP layer filter narrows the EP planner's output.

The structure gate runs on the meta shell before any weight is read and before the loader's first cross-rank
verdict, so an unregistered family, a refused one or a tied checkpoint fails identically on every rank. The
coverage gate raises if any parameter or persistent buffer is left on the meta device, or if a re-based key
does not match any parameter or buffer on the sliced stage. Both verdicts are stage-local, so they are joined
and raised on every rank.

Anything that is not in the checkpoint, such as a `score` head on a base LM, is initialized the same way as
in the EP lazy loader ([EP → Model loading](expert-parallelism.md#model-loading)).

A stage's lazy load runs the EP loader's size check before streaming anything, so planned tensors that add up to more than the total memory of the device are refused on every rank, with both sizes named ([EP → Model loading](expert-parallelism.md#model-loading)). The planned tensors include the embeddings, the final norm and the head that the stage drops after the build. The empty storage for a cross-stage tensor whose shard this node lacks does not count.

The stage loader loads the configured FP32 masters (`fp32_non_ep_params`, `fp32_router`, `fp32_experts`) at FP32 ([Load precision](../models/README.md#load-precision)). PP **requires a safetensors checkpoint**, except under `init_from_scratch` ([Pre-training](../training-methods/pretraining.md#random-initialization)). QLoRA loading and `lowp_precision != bf16` are rejected. The stage load happens on all ranks at the same time, and `max_concurrent_loading` does not apply ([Multi-Node → Model loading](multi-node.md#model-loading)).

## Checkpoints and resume

`save_pp_checkpoint` (`halo/checkpoint/parallel/pp.py`) writes one complete-tensor part set per stage, using
the unsplit model's hub names, plus a merged standard index. A directory on a shared output filesystem
therefore loads with plain `from_pretrained` and serves like an EP-gathered save. See
[Checkpoints → The four on-disk layouts](../reference/checkpoints.md#the-four-on-disk-layouts) for the layout,
the name revert and the index exchange.

The input embedding, including any norm it carries, lives only on stage 0, so no two stages write it. A stage
that holds an external table (Qwen3.8-Flash-Next's n-gram tables) writes that table next to its parts, using
the unsplit model's names, in files under that stage's part prefix. The stage-aware loader attaches the table
by those names, so on resume each stage reads its own table from its own files.

The **writer set** follows the output filesystem (`DIST_OUTPUT_SHARED_FILESYSTEM`, falling back to
the `DIST_SHARED_FILESYSTEM` umbrella):

| Artifact | Shared output FS | Per-node output FS |
|---|---|---|
| Stage parts `model-ppSSSSS-of-PPPPP-*.safetensors`, with the stage's [external tables](../reference/checkpoints.md#external-tables) as `model-ppSSSSS-of-PPPPP-tableNN-*` | one rank per stage (`stage_local_rank == 0`) | one rank per stage per **node** (`is_pp_shard_writer`) |
| Index, `config.json`, tokenizer, a text-only run's untouched vision tower (`model-wrapper-*`) | global rank 0 | one rank per node; the index is the full one |
| `optimizer_meta.pt`, `scheduler.pt`, `trainer_state.json`, `router_balancing_biases.pt`, `moe_expert_token_counts.json` (every stage's layers), offline GRPO's `reference_logps.pt` | global rank 0 | one rank per node, whole |
| `optimizer_shard_<rank>.pt`, `rng_state_<rank>.pth` | every rank | every rank, on its own node |

You can resume a complete directory on a different `pp_size`, because the parts use the same names as the
unsplit model, and the **weights are topology-independent**. The **optimizer** is not, though. Its shards are
stage-local, so restoring them is gated on the topology fingerprint and `pp_stage_partition`, both recorded in
`optimizer_meta.pt`, and any drift raises.

A checkpoint saved at `pp_size` 3 or more by Halo 1.3.0 or any earlier version can hold a different split than
the one that the default computes. In that case the error prints the split that was saved, both as a
`pipeline_split` value and in its command-line form, so you can resume the run with that.

PP+EP loads its expert weights only at construction, so resume the run through the training scripts, which
repoint the load at the checkpoint
([Resume by parallelism mode](../reference/checkpoints.md#resume-by-parallelism-mode)).

Every PP trainer's save, resume and export is exercised on GPU through the real trainer, on one host. For
SFT, resume is covered in `tests/gpu/parallelism/pp/test_pp_resume.py` (dense `pp2`), export in
`test_pp_sft_trainer_e2e.py`, and both with experts in `test_pp_ep_resume.py` (gpt-oss `pp2 × ep2` and
`pp2 × etp2`). On per-node storage, the SFT checkpoint is also merged with `merge_pp_stages.py` and
resumed from the merge, and the Qwen3-8B recipe was saved, resumed, merged and loaded with
`from_pretrained` on two nodes ([Verified topologies](multi-node.md#verified-topologies)). The other
trainers are covered in `test_pp_trainer_checkpoints.py`, one row per trainer and two for offline GRPO
(with and without the KL reference that each checkpoint saves as `reference_logps.pt`). Each resume there
restores the optimizer bit for bit and replays the unbroken run.

### Per-node export

On per-node output storage, each node's directory holds the full index but only the parts of the
stages that node ran, plus the wrapper parts. It also holds only its own ranks' optimizer shards and
RNG states. It can only resume the topology and rank placement that wrote it. If a node is asked for
another stage's layers, every rank fails and names the placement. Every after-training tool refuses
the directory and names the parts it does not have. To export, or to resume from one directory, copy
each node's directory onto one host and merge:

```bash
python scripts/after_training/merge_pp_stages.py \
    --input_dir /copies/node0/checkpoint-500 /copies/node1/checkpoint-500 \
    --output_dir /models/merged
```

The inputs must have identical indexes that name stage parts, so an ordinary checkpoint is refused. They
must also have the same `global_step`, because two steps of the same run share an index and an optimizer
meta. The only thing that tells them apart is `trainer_state.json`.

Every part, including the table files of a stage, is taken from the first input that contains it. The
optimizer shards, the RNG states and the prefetch states of each input are included, alongside a single
`optimizer_meta.pt`. These files are hard-linked when the output is on the same filesystem as the inputs,
so that the optimizer state is not stored twice, and copied with their mode otherwise. The config,
tokenizer, trainer state and scheduler are taken from the first input.

The merge refuses, before its first write, if a part is missing from every input, if metas or steps differ, if a node has no trainer state while another has it, if a per-rank file is held at two different sizes, or if a rank's shard is missing from every input. The index is written last. The merged directory loads with `from_pretrained`, uploads like a shared-filesystem save, and resumes exactly on the save's topology. A linked file survives the deletion of its input, and a later training save into either directory replaces the link rather than writing through it ([Checkpoints & Resume](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).

## Constraints inherited from `torch.distributed.pipelining`

- **Fixed shapes.** The input shapes are frozen on the first step, and a different shape on a later step
  raises `PipeliningShapeError`. For this reason, the trainer pads all batches to `max_length`.
- **Bare tensors only.** Every stage returns a tensor. Per-example side tensors, such as advantages,
  reference log-probs and pool positions, are threaded through the runner's dict-target side channel,
  which is split in lockstep with the rows.
- **Microbatch invariance.** The per-microbatch losses must **sum** to the full-batch loss, so the
  denominator for the whole batch is passed as a step-level normalizer.
- `PipelineRunner` uses torch's **private** FSDP2 and schedule members, so it asserts at construction time
  that they exist. If a torch upgrade renames one of them, it raises immediately, and the error names PP
  as needing re-validation.

## Trainer support

Like `SUPPORTS_CP`, PP is declare-to-enable per trainer. `PP_REFUSAL` names the mechanism that the error
of a refusing trainer points at, and it is `None` for a trainer that supports PP.

A trainer that supports PP declares its pipeline-loss contract as a `PipelineLossAdapter`, returned by
`_pp_loss_adapter()` (`halo/trainers/parallelism/pipeline_loss_adapter.py`).
`_configure_pipeline_parallel` calls `_pp_loss_adapter()` once, before anything reads the adapter, so
the adapter builder is free to seed the per-step state that its loss closes over.

The refusals are pure functions in `halo/trainers/parallelism/pipeline_rules.py`. The training-argument,
PEFT and multimodal gates run before the stage split, together with each trainer's own
`_reject_unsupported_pp_options` (DPO and KTO: keyword `model`/`args`, no live `ref_model`, the
precompute-only reference, `compute_metrics`). The collator, pad-token and EP-coverage gates run after
`super().__init__`. The rank-local verdicts (image evidence, a stage with no EP layer) are joined across
ranks.

[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) lists which trainers enable PP.
Their pipeline-loss contracts are:

| Trainer | Contract notes |
|---|---|
| SFT | canonical causal-LM |
| SMPO | interleaved pairs; percentile clips stay rejected (batch-global quantiles are not microbatch-decomposable) |
| Reward (BT) | interleaved pairs over scores pooled in the loss; needs `num_labels: 1`, and a `margin` column in the train dataset or in no batch |
| Classification | every loss variant; single-label needs `num_labels >= 2`; `predictions_fn` broadcasts pooled `[B, num_labels]` |
| DPO | precompute-only: reference log-probs as dataset columns; limits: [DPO](../training-methods/preference/dpo.md) |
| KTO | `apo_zero_unpaired` only: KL-free, per-row decomposable, precompute-only; the default `kto` loss needs a world-global KL baseline |
| Offline GRPO | all three loss types and both PG formulations; `max_prompt_length` + `max_completion_length` required. `kl_beta > 0` scores the reference once at construction by a forward-only sweep through the pipeline and ships it per completion token as a dataset column (sized, indexable, unsharded datasets); the scores ride every checkpoint (`reference_logps.pt`) |

The error from a refusing trainer names its `PP_REFUSAL`. The trainers that refuse are embedding (the in-batch
similarity matrix *is* the loss), SDPG (a second, differently-shaped forward through the same model), online and
async GRPO (the weight sync sends the full `named_parameters()` from one rank set, which no PP rank holds), and
teacher and self distillation (a second forward per microbatch through a distinct frozen teacher).

## Code map

`halo/distributed/pipeline_parallel/` holds `families.py` (the family specs and the hyper-connection
stream forwards), `model_rules.py` (the structure and run-settings gates), `partition.py` (the split
and `validate_partition`), `stage.py` (`build_pipeline_stage` and the stage-to-global naming),
`stage_losses.py`, `groups.py` (chain and stage groups) and `runner.py` (`PipelineRunner` over torch's
`Schedule1F1B` / `ScheduleGPipe`). The stage-aware loader is `halo/model_loading/parallel/pp.py`. The
trainer side is `PipelineTrainerMixin` (`halo/trainers/parallelism/pipeline_trainer.py`, inert at
`pp_size == 1`), `pipeline_rules.py`, `pipeline_loss_adapter.py` and the stage clip in
`grad_clipping.py`.
