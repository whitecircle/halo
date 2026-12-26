# Parallelism

On top of data parallelism, five strategies address different bottlenecks: TP for model size, CP for sequence length, EP
for expert distribution, ETP for expert FFN width and PP for depth across NVLink domains. You can combine them within
the supported set below. Each strategy frees one kind of memory and adds one kind of collective
([GPU Training Theory → Many GPUs](../reference/gpu-training-theory.md#many-gpus)).

Multi-GPU DP modes sync gradients through FSDP2, which pure TP at DP=1 and a single GPU skip.
`DistributedTrainerMixin` selects the sharding strategy based on the active mode. See the
[Data Parallelism Guide](data-parallelism.md) for launchers and Accelerate configs.

## Parallelism modes

- **Expert parallelism (EP)** distributes MoE expert layers across GPUs, using DeepEP all-to-all or Mixture-of-Kittens' fused kernels under `moe_backend: mok` ([backend](expert-parallelism.md#mixture-of-kittens-backend)). Each GPU holds a subset of experts and routes tokens to the owning GPU, while the router stays replicated on every rank. It applies to MoE models. See the [Expert Parallelism Guide](expert-parallelism.md).
- **Expert tensor parallelism (ETP)** (experimental) shards each expert's FFN weights `expert_tp_size`-way. Pure ETP replicates the experts, while EP+ETP also distributes them under EP. It applies to MoE models. See [Expert Tensor Parallelism](expert-tensor-parallelism.md).
- **Tensor parallelism (TP)** shards dense attention and MLP weights across GPUs via DTensor with all-reduce. It is for large dense models such as Llama 70B+ and Mistral Large that exceed single-GPU memory. Plain FSDP2 and DDP load the whole model onto every GPU first ([why](data-parallelism.md#fsdp2-strategy-by-mode)), while TP's HF `tp_plan` load shards the weights as it reads them, so TP gets past that limit inside one NVLink domain. Across domains, PP's stage loader does. See the [Tensor Parallelism Guide](tensor-parallelism.md).
- **Context parallelism (CP)** splits long sequences across GPUs using Ulysses-style attention with all-to-all, for long-context training at 32K+ tokens. See the [Context Parallelism Guide](context-parallelism.md).
- **Pipeline parallelism (PP)** splits the decoder layers into stages, one contiguous rank block each. It is the only axis meant to cross NVLink domains, and it is off by default ([why](#when-pipeline-parallelism-is-worth-it)). See [Pipeline Parallelism](pipeline-parallelism.md).

[Supported Models → Compatibility matrix](../models/README.md#compatibility-matrix) lists which MoE families each axis wraps.

## Supported combinations

Every mode that leaves a DP dimension to shard over uses FSDP2 (`fully_shard`, per [unit of decoder layers](data-parallelism.md#shard-groups)). See [FSDP2 strategy by mode](data-parallelism.md#fsdp2-strategy-by-mode) for what each mode shards and how EP's routers and experts sync outside FSDP2.

| Mode | Data Parallel Size | Notes |
|------|-------------------|-------|
| No parallelism | `world_size` | Standard multi-GPU |
| EP only | `world_size` | EP orthogonal to DP; full DP preserved |
| TP only | `world_size / tp_size` | DTensor mesh reduces effective DP |
| CP only | `world_size / cp_size` | Ulysses attention reduces effective DP |
| EP+CP | `world_size / cp_size` | Only CP reduces DP |
| EP+TP | `world_size / tp_size` | Attention sharded (node-local TP), experts distributed; TP adds no expert sharding |
| ETP (pure, `ep_size=1`) | `world_size / expert_tp_size` | Expert FFN sharded `expert_tp_size`-way; experts replicated. MoE only — a dense model raises. See [ETP guide](expert-tensor-parallelism.md) |
| EP+ETP | `world_size / expert_tp_size` | Experts distributed `ep_size`-way and each expert's FFN sharded `expert_tp_size`-way (`ep_group_size = ep_size × expert_tp_size`). Experimental. The expert-TP reduce runs in token space, outside the DeepEP dispatch→combine span |
| PP | `world_size / pp_size` | Stages are contiguous rank blocks of whole NVLink domains; every other axis runs unchanged inside one stage. See [Pipeline Parallelism](pipeline-parallelism.md) |
| PP+EP | `world_size / pp_size` | EP inside each stage; the cross-replica expert average is deferred to a post-backward sweep |
| PP+ETP | `world_size / (pp_size × expert_tp_size)` | Pure ETP (`ep_size=1`) inside each stage. The deferred sweep divides the expert leg by `stage_world_size / expert_tp_size` — ETP partners share a batch and are not DP replicas |
| Anything else | Not supported | Rejected at config time with the mechanism named (below) |

The supported set is an **allowlist** (`SUPPORTED_AXIS_SETS` in
`halo/distributed/parallelism_rules.py`), which `reject_unsupported_axes` checks first, before any
rank math, so a combination nobody considered is refused rather than run unvalidated. Adding one
means adding the equivalence gate that proves its gradients against an unsplit reference. Rejections
quote the flags you typed and the mechanism from `AXIS_SET_MECHANISMS` that would break, for example:

- **TP+CP.** TP shards attention over a DTensor `(dp, tp)` mesh while CP's Ulysses groups partition the same ranks a second, incompatible way.
- **TP+ETP.** With or without EP, attention TP and expert TP would shard the same ranks along two different axes. Use EP+TP or pure ETP.
- **ETP+CP.** Expert-TP partners must see the same tokens, since they hold shards of one expert and `SumAcrossGroup` sums their outputs element-wise in token space. CP hands each rank a different sequence chunk, so that sum would add unrelated tokens.
- **Other PP sets.** PP pairs only with EP or pure ETP; the full PP refusal list is in [Pipeline Parallelism → Rejected combinations](pipeline-parallelism.md#rejected-combinations).

### Topology rules

Inside an allowed set, `reject_invalid_composition` checks the layout against the NVLink domain
(`nvlink_domain_size`: the OS node, or the rack on NVL72), also before the model loads:

- **Locality.** `tp_size`, `cp_size` and `expert_tp_size` divide the domain (`_reject_tp`,
  `_reject_cp_locality`, `_reject_expert_tp`). A node-scope `ep_group_size` divides the domain; a
  global one must tile the stage's ranks as equal contiguous per-domain blocks (`_reject_ep_group`,
  [Multi-Node](multi-node.md#node-local-vs-cross-node-ep)). `world_size` is a multiple of both
  `gpus_per_node` and the domain (`ParallelismConfig._resolve_nvlink_domain`).
- **One domain, one dispatch group.** Within a single domain pure EP runs at `ep_size == 2` or with
  `ep_group_size` filling the domain; `ep4` on 8 GPUs is refused (`_reject_single_domain_multigroup_ep`,
  [mechanism and evidence](expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)).
- **EP+TP.** `ep_size` is a multiple of `tp_size`. TP leaves `ep_group_size` at `ep_size`, so the
  single-domain rule applies unchanged: `ep2+tp2` and `ep8+tp2` on 8 pass, `ep4+tp2` is refused.
  Across domains the EP group must be a single global one (`ep_size == world_size`,
  `ep_scope: global`), because multi-group EP there defers its replica average by sharding over the
  EP group, while EP+TP shards over the `(dp, tp)` mesh (`_reject_tp`).
- **EP+CP.** EP is node-local with `ep_group_size == nvlink_domain_size`; global-scope EP is refused
  (`_reject_ep_cp`). `cp_size` only has to divide the domain, so `ep8+cp2`, `ep8+cp4` and `ep8+cp8` all
  run on one 8-GPU node.
- **EP+ETP.** The ETP groups stay inside one domain. EP may cross domains as a single EP group with
  exactly one ETP group per domain. Multi-group EP+ETP across domains is refused, since expert TP keeps
  the deferred replica average off (`_reject_expert_tp`,
  [ETP validation rules](expert-tensor-parallelism.md#validation-rules)).
- **`moe_backend: mok`** takes pure EP alone: TP, ETP, CP and PP are refused beside it, `expert_parallel_size`
  is 1, 4 or 8 with each EP group node-local, and the single-domain rule above applies at 4 and 8 (`_reject_mok`,
  [Mixture-of-Kittens backend](expert-parallelism.md#mixture-of-kittens-backend)).
- **HSDP** composes with pure DP and CP only (`_reject_hsdp`), and the FSDP shaping knobs have their
  own per-axis rules (`_reject_fsdp_settings`,
  [Data Parallelism → Limitations](data-parallelism.md#limitations)).
- **Model shape.** `reject_unsupported_model` reads `config.json` before any weight. It checks that `num_experts`
  is divisible by `ep_size`, `expert_tp_size` divides the expert FFN width, head counts are divisible by
  `tp_size`, and the declared per-rank token budget is under DeepEP's cross-domain dispatch ceiling
  ([DeepEP backend](expert-parallelism.md#deepep-backend)). Then `reject_unsupported_structure` checks a
  meta-device shell of the model, still before any weight: the Ulysses refusals and CP head counts under CP
  ([Context Parallelism](context-parallelism.md#requirements)), and the zero-shard check under selective TP
  ([Tensor Parallelism](tensor-parallelism.md#limitations)).

## Communication and data flow

Halo groups ranks in two ways:

- **`DeviceMesh` (DTensor)** for the data-parallel and tensor axes, where the sharding is static and
  the collective is determined by the tensor layout. For example, `fully_shard` reduce-scatters FSDP
  parameters, and TP's linears sum their activations over the `tp` group.

    The meshes are built in one place, `halo/distributed/mesh.py`: a 1D `(dp,)` mesh, a 2D HSDP
    `(dp_replicate, dp_shard)` mesh (replicate across NVLink domains, shard within one), and the
    `(tp,)` / `(dp, tp)` tensor mesh. The trainer reads the resulting groups through its accessors
    (`tp_group`, `tp_local_rank`, `dp_group`).

- **Hand-built process groups**, made by `build_groups` in `halo/runtime/collectives.py`, for EP, CP and PP,
  whose communication DTensor cannot express. EP routing is data-dependent, since the router picks each
  token's experts at runtime. EP and CP run custom all-to-all kernels (DeepEP dispatch/combine, the Ulysses
  swap of sequence and heads) rather than a layout-inferred redistribution, and PP sends point-to-point along
  a pipeline chain (`halo/distributed/pipeline_parallel/groups.py`). On an NCCL default group bound to its
  device, as `init_distributed` starts it, all groups of one kind come from one `split_group`, a single
  communicator split. A `dist.new_group` per group would instead split the world communicator once per group
  and block every rank on each split, which for `ep8` is 136 world-wide splits on 1,024 ranks and 520 on
  4,096.

    DeepEP also needs contiguous rank blocks for its intra-node kernel, which a mesh's row-major
    order cannot produce. `EPConfig` (`halo/distributed/expert_parallel/config.py`) builds the EP,
    expert-replica, dispatch (sub-EP) and expert-TP groups, and `CPConfig`
    (`halo/distributed/context_parallel/config.py`) builds the CP groups. All of them, and
    `ParallelismConfig`, take their membership from the two layouts in
    `halo/distributed/group_layout.py`, `NodeLocalLayout` and the cross-node `CrossNodeLayout`.

This is what crosses the wire:

| Mode | Collective | Over |
|---|---|---|
| FSDP2 | all-gather params (forward), reduce-scatter grads (backward) | `(dp,)` mesh |
| HSDP | all-gather/reduce-scatter within a domain, then an all-reduce of each rank's gradient shard across replicas, once per shard group per backward | `(dp_replicate, dp_shard)` mesh |
| TP | all-reduce / all-gather per layer | `(tp,)` axis |
| CP | Ulysses all-to-all (sequence ↔ heads) around attention | CP group |
| EP | DeepEP all-to-all dispatch → local expert GEMM → all-to-all combine; under `moe_backend: mok`, one MoK kernel per direction over NVLink symmetric memory | EP dispatch group |
| EP+ETP | expert-TP all-reduce in token space, outside the dispatch→combine span | expert-TP group |
| PP | boundary activation forward, its gradient back, point to point | pipeline chain (one rank per stage) |

Backward mirrors the table, since every activation all-to-all / all-reduce has an autograd transpose.
By default, FSDP2 reduce-scatters after every accumulation micro-step's backward, and
[`fsdp_defer_grad_sync`](data-parallelism.md#deferred-gradient-reduce-fsdp_defer_grad_sync) holds it to
the last. The EP gradient sync runs on the last micro-step. The router hooks run during its backward,
once per recompute under reentrant checkpointing (repeating the average is harmless), and then the
deferred sweep runs.

EP gradients sync outside FSDP2. The replicated router all-reduces over the world group (the stage under
PP), and expert gradients all-reduce over the expert-replica group only when a run holds more than one
EP group. `fp32_grad_reduce` runs that reduction in fp32 over bf16 storage.

Only the data-parallel axis splits the global batch. See [Distributed Data Loading](data-loading.md) for
which ranks share a batch in each mode and how the loader shards it.

### Stacking the dimensions

`data_parallel_size` is the number of distinct batches. Each pipeline stage takes
`world_size / pp_size` ranks, and TP, CP or ETP divide each stage:

```text
data_parallel_size = world_size / pp_size / max(tp_size, cp_size, expert_tp_size)
```

EP does not reduce it. The divisor is a max because no two of TP, CP and ETP may exceed 1 at once.
CP and ETP ranks shard parameters even though they share a batch, and
[FSDP2 strategy by mode](data-parallelism.md#fsdp2-strategy-by-mode) gives the shard group of each
mode.

HSDP changes how the plain-DP or CP shard group is meshed and is not a separate layer. Under
`--use_hsdp` FSDP2 shards within one NVLink domain and replicates across domains, so on a single
domain it is a no-op ([HSDP](data-parallelism.md#hsdp-hybrid-sharded-data-parallel)).

Node-local EP+CP spans several domains without HSDP. EP dispatch/combine and CP Ulysses all-to-all stay
node-local on NVLink, FSDP shards the non-expert parameters within the EP group, and the cross-replica
DP average is deferred to one post-backward sweep over RDMA per step. EP+TP and EP+ETP also span
domains, but without replicating the DP dimension across them. EP+TP shards attention across the NVLink
domain, and EP+ETP shards the expert FFN there.

## torch.compile

`torch.compile` gains at most 1% on EP MoE, and PP refuses it, so keep `torch_compile` off and Liger on ([torch.compile](../optimization/torch-compile.md)).

## Limitations per axis

Each axis page lists the knobs it rejects, every one traced to the code that raises:
[EP](expert-parallelism.md#limitations) · [ETP](expert-tensor-parallelism.md#limitations) ·
[TP](tensor-parallelism.md#limitations) · [CP](context-parallelism.md#limitations) ·
[PP](pipeline-parallelism.md#rejected-combinations) · [DP](data-parallelism.md#limitations). No trainer
refuses EP, ETP or TP. CP and PP are declared per class (`SUPPORTS_CP` / `PP_REFUSAL`), as
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) lists. The
[Compatibility matrix](../models/README.md#compatibility-matrix) shows which family runs which axis.

## Recommendations

| Model | Short Seq (<32K) | Long Seq (>32K) | Max Memory Efficiency |
|---|:--:|:--:|:--:|
| Dense | Standard or TP | CP where the family has a wrapper, else TP | TP |
| MoE with CP and TP | EP or EP+TP | EP+CP | EP+TP or pure ETP |
| MoE with TP, no CP | EP or EP+TP | EP at max single-GPU seq | EP+TP or pure ETP |
| MoE with CP, no TP | EP | EP+CP | pure ETP |
| MoE with neither | EP | EP at max single-GPU seq | pure ETP |
| VLM without a TP plan (Qwen3-VL) | Standard | Standard, CP on text-only batches | ZeRO-3 FSDP2 (`fsdp_reshard_after_forward: true`) |

If a model is too large for one NVLink domain, add PP across domains where its family is
[PP-registered](pipeline-parallelism.md#model-support). For a MoE, use EP (or experimental pure ETP)
inside each stage ([When PP is worth it](#when-pipeline-parallelism-is-worth-it)).

The [Compatibility matrix](../models/README.md#compatibility-matrix) gives each family's CP, TP and PP
verdicts and its qualifiers (Zaya trains without gradient checkpointing in every mode).

## Additional guides

- [Data Parallelism (FSDP)](data-parallelism.md): FSDP strategies, Accelerate configs, mixin internals
- [Large-Scale Scenarios](large-scale-scenarios.md): pick a layout by NVLink-domain size; start here for any multi-node job
- [Multi-Node Parallelism](multi-node.md): cross-node EP/CP/TP, EP scopes, RDMA setup
- [Multi-Node Launch Recipes](launch-recipes.md): runnable torchrun/SLURM launches, EP checkpoint save/load
- [Distributed Data Loading](data-loading.md): data loading across parallelism modes
- [Checkpoints and Resume](../reference/checkpoints.md): distributed checkpoint formats (gathered vs sharded) and resume

## When pipeline parallelism is worth it

On a single 8-GPU machine, run as two 4-GPU agents, PP runs 8.5% below `dp8` on Qwen3-8B and 9.2% above `ep8` on gpt-oss-20b. On gpt-oss, halving the dispatch group saves more in DeepEP cost than the bubble adds. Across domains, the layouts differ in which traffic crosses RDMA. Global-scope EP puts four latency-bound all-to-alls on RDMA per MoE layer per microbatch (dispatch and combine, each repeated in backward). PP keeps EP node-local and sends `2 × (pp_size − 1)` point-to-point activations per microbatch. On an NVL72 rack, an EP group that divides the declared domain runs at node scope on NVLink, so none of its all-to-alls cross RDMA ([Large-Scale Scenarios](large-scale-scenarios.md#nvlink-domain-width)).

On two 8-GPU B300 machines connected by a fast link, DP that keeps any experts on one machine is faster than PP, which runs 4.0% below `dp16` and 15.9% below `ep8` with DP. On the same link, PP runs at 1.63× the rate of `dp8 × tp2` and 3.82× that of `ep16`, whose expert dispatch crosses the link. With both machines forced onto plain TCP sockets, PP runs at 13.8× the rate of `dp16`. GLM-5.3-Flash is too large for one machine's expert group, so `ep8` with DP runs out of memory, and PP runs at 1.61× the rate of `ep16`. See [Measured throughput](pipeline-parallelism.md#measured-throughput) for the rows.

PP is not a drop-in replacement, and it refuses [these combinations](pipeline-parallelism.md#rejected-combinations). See [Large-Scale Scenarios](large-scale-scenarios.md) and [Capabilities & Limitations at Scale](../reference/scale-and-limitations.md) for the layouts that work without it.
