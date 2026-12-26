# Expert Tensor Parallelism (ETP)

`expert_tp_size` shards only the expert FFN weights (`gate_proj`, `up_proj`, `down_proj`) across
NVLink-local groups. It lowers per-rank expert memory without touching attention. It comes in two
shapes:

- **Pure ETP** (`ep_size=1, expert_tp_size>1`): each expert's FFN is sharded `expert_tp_size` ways.
  The experts are replicated, not distributed.
- **EP+ETP** (`ep_size>1` and `expert_tp_size>1`, experimental): the experts are distributed `ep_size`
  ways, and each expert's FFN is sharded `expert_tp_size` ways, so
  `ep_group_size = ep_size · expert_tp_size`. The EP group is split into `expert_tp_size` DeepEP
  dispatch groups that are coupled by a strided expert-TP all-reduce.

Pure ETP can also be used within each pipeline stage ([PP + ETP](pipeline-parallelism.md#pp--etp-moe)).
However, EP+ETP cannot be combined with PP.

Use ETP when the expert weights still don't fit on a rank after EP distribution, but the attention does
fit on a single GPU. It reduces the per-rank expert memory by about a factor of `expert_tp_size`, but
this comes at the cost of reducing DP, since the ranks of one ETP group share a batch.

You cannot use `expert_tp_size` with attention TP or CP ([why](README.md#supported-combinations)).

| Term | Meaning |
|------|---------|
| `ep_size` | How many distinct expert subsets |
| `expert_tp_size` | How many ranks shard the FFN weights of each expert subset |
| `ep_group_size` | Full EP process group = `ep_size * expert_tp_size` (auto-computed) |

## Forward path

```text
layer inputs → AgreeAcrossGroup (broadcast from the group's first rank fwd, identity bwd) → router
tokens, routing weights → SumGradAcrossGroup (identity fwd, all-reduce bwd)
       → dispatch (sub-EP via DeepEP)
       → expert_compute (TP-sharded weights → partial output)
       → combine (sub-EP via DeepEP)
       → SumAcrossGroup (all-reduce SUM fwd, identity bwd) → output
```

On every family, `use_grouped_gemm: true` turns the expert compute into one grouped GEMM over the local
shards. On gpt-oss-20b, this is 68.6% faster than the per-expert loop at ep4 × etp2, and it reaches
3.17× the loop's rate at pure etp8. Both figures are at equal peaks (8× B300, sequence length 4096,
Halo 1.2.0, three rounds).

The all-reduce across the expert-TP ranks happens in token space at the layer boundary, **outside** the
DeepEP dispatch-to-combine span (`EPMoELayerBase._dispatch_compute_combine`). Summing the per-shard
partials there gives exactly the same result as summing them in recv space (`combine(Σ) = Σ combine`),
because the combine is linear in the expert outputs.

The all-reduce must stay outside that span. If it were inside, it would couple the dispatch groups within
DeepEP's intranode combine barrier, and under FSDP2 multi-stream drift they would form a circular wait and
time out the barrier.

The sum only gives the right answer if all the partners pick the same experts for each token. Otherwise, a
token gets one partner's share of one expert and the other's share of a different expert, and its MoE output
is then a third or more away from any route the router can take.

Even if the batches are identical, the layer inputs are not guaranteed to be bit-for-bit the same
([Limitations](#limitations)), so `EPMoELayerBase.__call__` makes every tensor argument of the expert-TP layer
the copy held by the group's first rank (`AgreeAcrossGroup`) before any hook or the forward runs. The router,
the experts and the shared expert of every partner then all read this one copy.

If a family's router sits beside its EP layer, the family names that router with `_SIBLING_ROUTER_ATTR` (Gemma
4), and `apply_ep_layers` hooks the input of that router in the same way, using a closure over the group that
a PEFT `modules_to_save` copy of the router keeps. Of its own call arguments, Gemma 4's EP layer makes only
the hidden states agree (`_agreed_call_inputs`), because the picks and weights it gets come from that router,
which computed them from the agreed input, as a router inside an EP layer does.

The broadcast happens at the entry of the layer, in the gap that the expert-TP all-reduce already uses,
and never between dispatch and combine. It runs in every forward of the layer on every partner. That
includes the recompute of a checkpoint and the no-grad passes. Its backward is the identity, because
`SumGradAcrossGroup` has already summed the gradient of the routed input, and each partner gives its own
upstream graph the full gradient.

On B300, the agreement cost Qwen3.5-35B-A3B at EP2 x ETP2 0.8% of a step, which is within run-to-run
noise. Gemma 4 agrees two tensors per layer, the input of the router and the hidden states of the
experts.

The two all-reduces are the Megatron-LM scatter-gather pattern, a matched autograd pair in
`halo/distributed/grad_reduce.py` that TP also uses:

- `SumGradAcrossGroup`, the scatter half, is an identity in the forward and an `all_reduce(SUM)` in
  the backward over `expert_tp_group`. It is applied to both the layer input tokens and the routing
  weights.

    Because the gate multiply happens on this rank's partial expert output, `d(loss)/d(weights)`
    here is a partial whose true value is the sum over the group. Without the second application,
    the router and every upstream tensor reached through it would silently be trained on a gradient
    scaled by `1/expert_tp_size`.

- `SumAcrossGroup` (the gather half) sums the partial expert outputs with an `all_reduce(SUM)` in
  the forward pass on the combined output. Its backward is the identity, which is correct because
  `SumGradAcrossGroup` handles the reduction of the input gradient and each shard's weight gradient
  is correct on its own.

The trainer's expert sweep (`_run_deferred_grad_sweep`, `halo/trainers/parallelism/grad_sync.py`) and the
router hook (`build_dp_average_grad_hook`, `halo/distributed/expert_parallel/moe_layer/grad_sync.py`) divide
the gradients by these counts:

| Parameter | Divisor | Rationale |
|---|---|---|
| Expert weights | `world_size / expert_tp_size` | Each shard sees that many distinct batches |
| Router weights | `world_size` | Duplicates within expert TP cancel |
| Non-expert params | `world_size` | FSDP2 `fully_shard`, duplicates cancel |

Under PP every `world_size` here is the stage's rank count.

## Quick start

```bash
# Pure ETP on 8 GPUs: experts replicated, expert FFN sharded 8-way (ep_group_size=8).
# CLI flags override any expert_parallel_size set in the YAML.
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=1 \
    --expert_tensor_parallel_size=8 \
    --use_grouped_gemm=true

# 2-GPU correctness test (expert_tp_size=2, ep_size=1)
torchrun --nproc_per_node=2 \
    tests/gpu/parallelism/ep/test_ep_modes_vs_reference.py --model gpt_oss_20b --mode etp
```

## Validation rules

`halo/distributed/parallelism_rules.py` rejects a config that breaks one of these rules before the
model is loaded:

- `expert_tp_size` must divide the NVLink domain, which is `gpus_per_node` on a standard node and
  the rack on NVL72.
- With `ep_scope=node`, `ep_group_size` must divide the NVLink domain too. With `ep_scope=global` it
  must tile the world as equal contiguous per-domain blocks, and divisibility alone is not enough
  for that ([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).
- Cross-node EP (`ep_scope=global`) with ETP is supported only as **one ETP group per NVLink
  domain**, with `expert_tp_size == EP members per domain` and `ep_size == domains spanned`. The ETP
  all-reduce must stay on NVLink, so a finer split that would straddle a domain boundary is
  rejected.
- Multi-domain multi-group EP+ETP is rejected, because expert TP disables the deferred cross-replica
  DP path (`is_deferred_dp`) and FSDP2's DP-wide reduce-scatter would then race the narrower DeepEP
  combine across domains.

    On 2×8, this rule and not the one above refuses `ep2+etp4` and `ep4+etp2` at either scope,
    because both leave `ep_group_size=8` under a 16-rank world. The shape that works there is
    `ep2+etp8`.

- On a single NVLink domain, the EP rule looks at `ep_group_size`. `ep_size > 2` is refused when
  `ep_group_size` is smaller than the domain, so `ep3+etp2` on 12 GPUs is refused like bare `ep4`
  ([single-domain rule](expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)), while `ep4+etp2`
  on 8 GPUs fills the domain and passes. `ep2+etp2` on 8 GPUs passes too, because its dispatch groups are 2
  ranks wide. `make bench` measures `ep4+etp2`. The GPU test matrix runs `ep2+etp4` (the 8-GPU Mistral4 and
  Cohere2 MoE matrices in `tests/gpu/manifest.py`), which is the same 8-way split, but with 2-rank dispatch
  groups and at DP 2 instead of 4.

Within a stage, ETP counts toward the max of TP, CP and ETP, so it reduces data parallelism
([Stacking the dimensions](README.md#stacking-the-dimensions)). With 8 GPUs and `ep_group_size = 8`,
you get DP 8 with EP-only `ep8`, DP 4 with `ep4+etp2`, DP 2 with `ep2+etp4` and DP 1 with pure ETP
`etp8`.

## Process groups (EP+ETP combo)

`EPConfig._build_expert_tp_groups` builds one of two layouts depending on the EP scope, and both
keep the ETP all-reduce on NVLink.

Under node-local EP (`ep_scope=node`), the entire EP group is in a single domain, so the DeepEP
dispatch takes the contiguous part: `dispatch_ep_rank = ep_rank % ep_size` and
`expert_tp_rank = ep_rank // ep_size`. Dispatch groups are contiguous chunks of `ep_size` ranks
(DeepEP requires contiguous P2P buffers), and ETP groups are strided, with one rank from each chunk.
On 8 GPUs with `ep_size=4, expert_tp_size=2`:

```text
EP group:           [0,1,2,3,4,5,6,7]
Sub-EP (dispatch):  [0,1,2,3]  [4,5,6,7]          ← DeepEP, size = ep_size = 4
ETP groups:         [0,4] [1,5] [2,6] [3,7]       ← NCCL all-reduce of FFN shards
```

Cross-node EP (`ep_scope=global`) mirrors this layout. The contiguous block of ranks in each domain
is one ETP group, while the dispatch group strides across the domains over the internode Gin path.
This gives you `expert_tp_rank = ep_rank % expert_tp_size` and
`dispatch_ep_rank = ep_rank // expert_tp_size`. For example, on 16 GPUs (2×8) with
`ep_size=2, expert_tp_size=8`:

```text
EP group:           [0..15]   (domain0 [0-7], domain1 [8-15])
ETP groups:         [0-7]  [8-15]                 ← node-local NCCL all-reduce
Sub-EP (dispatch):  [0,8] [1,9] ... [7,15]        ← cross-node DeepEP, size = ep_size = 2
```

This cross-node shape gives each rank the expert memory of a much larger pure-EP group. For example,
gpt-oss-20b with `ep_size=2, expert_tp_size=8` uses about 18 GB per rank on two 8-GPU B300 nodes over
RDMA (before 1.2.0), which is the footprint of EP=16. You save expert memory but get no extra
throughput, because the eight ETP partners are working on the same batch. Validate convergence on your
own config before a long run.

## Weight sharding

In ETP, the expert FFN weights are sharded along the intermediate dimension `M`. The recipe depends
on the model's expert layout (see `halo/distributed/expert_parallel/moe_layer/compute.py` and
`families/`).

- GptOss uses an interleaved GLU, so its fused `gate_up_proj [E, H, 2M]` is `[g0,u0,g1,u1,…]`. ETP
  de-interleaves it with `gate = [...,::2]` and `up = [...,1::2]`. Then it shards each half along
  dim 2 to `[E, H, M/tp]` and `down_proj [E, M, H]` along dim 1.
- The other families that store a fused `gate_up_proj` all store it as contiguous halves,
  `[gate(M) | up(M)]`, and use the base `_init_fused_glu_params` for sharding. Slicing the fused
  tensor along dim 2 would mismatch the gate/up pairing, so ETP splits the halves first and stores
  `gate_proj`, `up_proj` and `down_proj` as separate parameters.
- Qwen3 and Bailing keep separate GLU projections. For them the base `_store_separate_glu_params`
  shards `M` and stores `gate_proj`/`up_proj [E, H, M/tp]` and `down_proj [E, M/tp, H]` in matmul
  convention for [Grouped GEMM](../optimization/grouped-gemm.md).
- Nemotron-H has no gate. Its experts operate on a latent, with `up_proj [E, L, M/tp]` and
  `down_proj [E, M/tp, L]`, and the expert-TP sums are done inside the latent projections.

## Checkpoints

[Checkpoints](../reference/checkpoints.md) covers the save formats, the resume paths and the merge
scripts. One step is unique to ETP: a gathered save all-gathers each expert attribute's TP shards
within `expert_tp_group` (see `EPGatherMixin.EXPERT_TP_SHARD_DIMS`) before the dispatch-EP gather. That
produces the full runtime tensors, and then the family's `ExpertLayout` writes them as it would without
ETP:

- GptOss re-interleaves.
- Families with contiguous halves concatenate the gate and up along dim 2 and transpose back from
  matmul convention.
- GLM4/GLM-5 Next/Laguna/LFM2/Qwen3-Next (`FUSED_SPLIT_PER_EXPERT`) split this to per-expert names.
- Qwen3/Bailing (`SEPARATE_GLU`) write per-expert `experts.{i}.{gate,up,down}_proj.weight`.
- Nemotron-H (`SEPARATE_MLP`) writes per-expert `experts.{i}.{up,down}_proj.weight`.

The result is a regular HuggingFace checkpoint, and when `expert_tp_size > 1`, ETP sharding is
re-applied at model patching.

## Limitations

**Trainers.** No trainer refuses ETP or EP. For the matrix, see
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility).

**Models.** ETP is supported on every EP-capable MoE family ([roster](expert-parallelism.md#supported-models))
except one whose spec sets `expert_tp_refusal`
([restrictions](expert-parallelism.md#per-family-ep-restrictions)). `reject_unsupported_model` refuses such a
family based on `config.json`. A dense model raises at load, because pure ETP has `ep_group_size > 1`, which
`reject_ep_without_family` refuses when no EP layer wraps the model.

ETP shards only the expert FFN weights. The router stays replicated in every family, whether it is outside the
EP layer and managed by FSDP, as in Gemma 4, or inside the EP layer and kept in sync by the EP router hook, as
in all other families, including Zaya.

`expert_tp_size` has to divide the intermediate size of each expert. Otherwise the top units of
every expert would be silently dropped. `reject_unsupported_model` checks this off `config.json` at
the top of the model load, using `resolve_expert_ffn_width`.

**Axis combinations.** Pure ETP, EP+ETP and pure ETP inside PP stages are allowed
([allowlist](README.md#supported-combinations)).

**Knobs.** ETP inherits the [EP knob rules](expert-parallelism.md#limitations), where `has_ep_group`
is `ep_group_size > 1` (which pure ETP satisfies). The fp32-training refusal is the exception. It
keys on `expert_parallel_size > 1`, because pure ETP never reaches DeepEP's 2-byte transport. In
addition to those rules:

| Knob | Under ETP | Gate |
|---|---|---|
| expert LoRA | rejected at config time — the replicated adapter half would receive partial gradients and drift across ranks | `ParallelismConfig` |
| `save_sharded_ep` | rejected — the merge script cannot reconstruct TP-sharded expert weights | `reject_unmergeable_ep_sharded_save` |
| `use_hsdp` | rejected — an ETP run keeps its non-expert parameters on the EP path's 1-D FSDP | `_reject_hsdp` |
| `init_from_scratch` | accepted ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws) | `model_loading/parallel/sharded_init.py` |
| `lowp_backend: native` | rejected — no test runs DeepGEMM on expert-TP shards; `simulated` is supported | `_reject_expert_tp` |
| `use_peft` / attention LoRA | supported — pure ETP leaves attention unsharded, so the adapter is a genuine replica | — |
| online GRPO `rollout_func` | rejected, as under TP — it replaces the generation that hands every ETP partner its leader's completions, so partners would feed different tokens into the expert-TP all-reduce | `reject_unshared_rollout_func` |

ETP partners must have identical batches, because `SumAcrossGroup` sums element-wise in token space.
Halo keeps them identical through the rank layout, the DP-rank-sharded dataloader and the ETP-leader
rollout broadcast. **Nothing checks this at runtime**. If you use a custom data path that bypasses
those, it sums unrelated tokens and you get no error.

Even identical batches do not guarantee bitwise-identical activations. fla's Triton autotuners pick a
kernel configuration per rank by timing the first call for each key. Two different configs can round a
linear-attention output differently in the last bit.

Partners that read the same directory for
[`TRITON_CACHE_DIR`](../reference/configuration-reference.md#environment-variables) agree on every key
already present in that directory. They can still split on a key that is tuned cold (a fresh or read-only
cache, a new sequence length bucket, two ranks of the same container timing the same key at the same
time), and they can disagree run after run when they read different directories, as partners do in
containers or on nodes that mount no common cache.

The model families that run fla before a router are Qwen3.5/3.6 MoE, Qwen3-Next, Qwen4-35B-A3B and
Qwen3.8-Flash-Next (Gated DeltaNet), GLM-5 Next and Ling 3.0 (Kimi Delta Attention) and
Ring-mini-linear-2.0 (Lightning Attention-2). Under pure ETP, EP+ETP and ETP in PP stages, the agreement
([Forward path](#forward-path)) keeps such a split at the rounding level. Every MoE layer routes, and
returns its output, the same way on the partners, so their residual streams differ only by rounding, and
their gradients are averaged like those of any replica. Attention TP and EP+TP agree the input of each
MoE block in the same way
([Identical-input requirement](tensor-parallelism.md#identical-input-requirement)).

## Troubleshooting

- `ep_size * expert_tp_size` must fit within one NVLink domain under `ep_scope=node`. If you see
  "Node-local EP group size (N) cannot exceed the NVLink domain (M)", reduce one of them or set
  `ep_scope=global`.
- If you see "Cross-node EP+ETP supports one ETP group per NVLink domain only", set
  `expert_tensor_parallel_size` to the number of EP members in each domain and `expert_parallel_size`
  to the number of domains (both numbers are in the error message), or set `ep_scope=node`.
- If you see "Sharded EP save (save_sharded_ep=True) is not supported with
  expert_tensor_parallel_size=N", use the default gathered save.
- If you run into an OOM, raise `expert_tp_size`, or use EP+TP if attention is also a bottleneck. The
  two are mutually exclusive.
