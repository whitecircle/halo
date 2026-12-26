# Expert Tensor Parallelism (ETP)

`expert_tp_size` shards expert FFN weights only (`gate_proj`, `up_proj`, `down_proj`) across
NVLink-local groups, cutting per-rank expert memory without touching attention. It has two shapes:

- **Pure ETP** (`ep_size=1, expert_tp_size>1`): each expert's FFN is sharded `expert_tp_size` ways,
  and the experts are replicated, not distributed.
- **EP+ETP** (`ep_size>1` and `expert_tp_size>1`, experimental): the experts are distributed `ep_size`
  ways, and each expert's FFN is sharded `expert_tp_size` ways, so
  `ep_group_size = ep_size · expert_tp_size`. The EP group is split into `expert_tp_size` DeepEP
  dispatch groups that are coupled by a strided expert-TP all-reduce.

Pure ETP also runs inside each pipeline stage ([PP + ETP](pipeline-parallelism.md#pp--etp-moe)); EP+ETP
does not compose with PP.

Use ETP when the expert weights don't fit per rank after EP distribution, but the attention fits on
a single GPU. It reduces the per-rank expert memory by about a factor of `expert_tp_size`, at the
cost of reducing DP, since ranks in the same ETP group share a batch.

`expert_tp_size` cannot be combined with attention TP or CP
([why](README.md#supported-combinations)).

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

With `use_grouped_gemm: true`, expert compute is one grouped GEMM over the local shards on every
family. On gpt-oss-20b, this is 68.6% faster than the per-expert loop at ep4 × etp2, and it runs at
3.17× the loop's rate at pure etp8, at equal peaks (8× B300, sequence length 4096, Halo 1.2.0, three
rounds).

The expert-TP all-reduce happens at the layer boundary, in token space, **outside** the DeepEP
dispatch-to-combine span (`EPMoELayerBase._dispatch_compute_combine`). Because the combine is linear in
the expert outputs, summing the per-shard partials in token space gives exactly the same result as
summing them in recv space (`combine(Σ) = Σ combine`).

The all-reduce must stay outside that span. Inside, it would couple the dispatch groups within DeepEP's
intranode combine barrier, and under FSDP2 multi-stream drift they would form a circular wait and time out
the barrier.

The sum is only correct if every partner selects the same experts for every token. Otherwise, a token gets one
partner's share of one expert and the other's share of another, and its MoE output is then a third or more away
from any route the router can take. Even identical batches do not guarantee bitwise-identical layer inputs
([Limitations](#limitations)), so `EPMoELayerBase.__call__` makes every tensor argument of an expert-TP layer the
group's first rank's copy (`AgreeAcrossGroup`) before any hook or the forward runs. The router, the experts and
the shared expert of every partner then read that one copy. A family whose router sits beside its EP layer names
it (`_SIBLING_ROUTER_ATTR`, Gemma 4), and `apply_ep_layers` hooks that router's input the same way, through a
closure over the group that a PEFT `modules_to_save` copy of the router keeps. Of its own call arguments, Gemma
4's EP layer agrees the hidden states alone (`_agreed_call_inputs`), because the picks and weights it is passed
come from that router, which computed them from the agreed input, as a router inside an EP layer does.

The broadcast happens at the entry of the layer, in the gap that the expert-TP all-reduce already uses
and never between dispatch and combine. It runs in every forward of the layer on every partner, including
the recompute of a checkpoint and the no-grad passes. Its backward is the identity, because
`SumGradAcrossGroup` has already summed the routed input gradient, and each partner gives its own
upstream graph the full gradient.

On B300, the agreement cost Qwen3.5-35B-A3B at EP2 x ETP2 0.8% of a step, which is within run-to-run
noise. Gemma 4 agrees two tensors per layer: the router's input and the experts' hidden states.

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

`halo/distributed/parallelism_rules.py` enforces these before model loading:

- `expert_tp_size` must divide the NVLink domain (= `gpus_per_node` on a standard node, the rack on
  NVL72).
- `ep_group_size` must divide the NVLink domain (`ep_scope=node`). Under `ep_scope=global` it must
  tile the world as equal contiguous per-domain blocks, which divisibility alone does not ensure
  ([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).
- Cross-node EP (`ep_scope=global`) + ETP is supported as **one ETP group per NVLink domain** only:
  `expert_tp_size == EP members per domain` and `ep_size == domains spanned`. A finer split that
  would straddle a domain boundary is rejected, since the ETP all-reduce must stay on NVLink.
- Multi-domain multi-group EP+ETP is rejected. Expert TP disables the deferred cross-replica DP path
  (`is_deferred_dp`), so FSDP2's DP-wide reduce-scatter would race the narrower DeepEP combine
  across domains.

    This rule, not the one above, refuses `ep2+etp4` and `ep4+etp2` on 2×8 at either scope, since
    both leave `ep_group_size=8` under a 16-rank world; `ep2+etp8` is the working shape.

- On a single NVLink domain, the EP rule keys on `ep_group_size`. `ep4+etp2` on 8 GPUs passes because it fills the
  domain, and `ep_size > 2` with `ep_group_size` short of the domain is refused, like bare `ep4` (`ep3+etp2` on 12;
  [single-domain rule](expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)). `ep2+etp2` on 8 passes
  because its dispatch groups are 2 ranks wide. `make bench` measures `ep4+etp2`, and the GPU test matrix runs
  `ep2+etp4` (the 8-GPU Mistral4 and Cohere2 MoE matrices, `tests/gpu/manifest.py`), which is the same 8-way split
  through 2-rank dispatch groups, but at DP 2 instead of 4.

ETP reduces data parallelism, since within a stage it counts toward the max of TP, CP and ETP
([Stacking the dimensions](README.md#stacking-the-dimensions)). On 8 GPUs at `ep_group_size = 8`,
EP-only `ep8` runs at DP 8, `ep4+etp2` at DP 4, `ep2+etp4` at DP 2 and pure ETP `etp8` at DP 1.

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

Under cross-node EP (`ep_scope=global`) the layout is mirrored: each domain's contiguous block is
one ETP group, and the dispatch group strides across domains over the internode Gin path. That gives
`expert_tp_rank = ep_rank % expert_tp_size` and `dispatch_ep_rank = ep_rank // expert_tp_size`. For
example, on 16 GPUs (2×8) with `ep_size=2, expert_tp_size=8`:

```text
EP group:           [0..15]   (domain0 [0-7], domain1 [8-15])
ETP groups:         [0-7]  [8-15]                 ← node-local NCCL all-reduce
Sub-EP (dispatch):  [0,8] [1,9] ... [7,15]        ← cross-node DeepEP, size = ep_size = 2
```

This cross-node shape gives each rank the expert memory of a much larger pure-EP group. On two 8-GPU
B300 nodes over RDMA (before 1.2.0), gpt-oss-20b at `ep_size=2, expert_tp_size=8` uses about 18 GB per
rank, the footprint of EP=16. The eight ETP partners share one batch, so this shape saves expert memory
and adds no throughput. Validate convergence on your own config before a long run.

## Weight sharding

ETP shards the intermediate dimension `M` of expert FFN weights; the recipe is keyed on the model's
expert layout (`halo/distributed/expert_parallel/moe_layer/compute.py` + `families/`).

- GptOss fuses an interleaved GLU: `gate_up_proj [E, H, 2M]` is `[g0,u0,g1,u1,…]`. ETP
  de-interleaves it (`gate = [...,::2]`, `up = [...,1::2]`), shards each half along dim 2 to
  `[E, H, M/tp]` and shards `down_proj [E, M, H]` along dim 1.
- Every other family that stores a fused `gate_up_proj` stores contiguous halves,
  `[gate(M) | up(M)]`, sharded through the base `_init_fused_glu_params`. ETP splits the halves
  first and stores separate `gate_proj`/`up_proj`/`down_proj` parameters, because slicing the fused
  tensor along dim 2 would mismatch the gate/up pairing.
- Qwen3 and Bailing keep separate GLU projections. The base `_store_separate_glu_params` shards `M`
  and stores matmul-convention `gate_proj`/`up_proj [E, H, M/tp]`, `down_proj [E, M/tp, H]` for
  [Grouped GEMM](../optimization/grouped-gemm.md).
- Nemotron-H has no gate and runs its experts on a latent: `up_proj [E, L, M/tp]`,
  `down_proj [E, M/tp, L]`, with the expert-TP sums inside the latent projections.

## Checkpoints

[Checkpoints](../reference/checkpoints.md) covers save formats, resume paths and merge scripts. The
ETP-unique step is that a gathered save all-gathers each expert attribute's TP shards within
`expert_tp_group` (`EPGatherMixin.EXPERT_TP_SHARD_DIMS`) before the dispatch-EP gather, giving the full
runtime tensors, which the family's `ExpertLayout` then writes as it would without ETP:

- GptOss re-interleaves.
- Contiguous-halves families concatenate gate and up along dim 2 and transpose back from matmul
  convention.
- GLM4/GLM-5 Next/Laguna/LFM2/Qwen3-Next (`FUSED_SPLIT_PER_EXPERT`) split that to per-expert names.
- Qwen3/Bailing (`SEPARATE_GLU`) write per-expert `experts.{i}.{gate,up,down}_proj.weight`.
- Nemotron-H (`SEPARATE_MLP`) writes per-expert `experts.{i}.{up,down}_proj.weight`.

The result is a regular HuggingFace checkpoint, and when `expert_tp_size > 1`, ETP sharding is
re-applied at model patching.

## Limitations

**Trainers.** No trainer refuses ETP or EP
([Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) has the matrix).

**Models.** ETP is supported on every EP-capable MoE family ([roster](expert-parallelism.md#supported-models))
except one whose spec sets `expert_tp_refusal`
([restrictions](expert-parallelism.md#per-family-ep-restrictions)), which `reject_unsupported_model` refuses
based on `config.json`. ETP shards only the expert FFN weights. The router stays replicated in every family,
whether it lives outside the EP layer and is FSDP-managed (Gemma 4) or inside it and is synced by the EP router
hook (everyone else, including Zaya). A dense model raises at load, because pure ETP has `ep_group_size > 1`,
which `reject_ep_without_family` refuses where no EP layer wraps.

`expert_tp_size` must divide the intermediate size of each expert, otherwise the top units of every
expert would be silently dropped. `reject_unsupported_model` checks this off `config.json` at the
top of the model load, via `resolve_expert_ffn_width`.

**Axis combinations.** Pure ETP, EP+ETP and pure ETP inside PP stages are allowed
([allowlist](README.md#supported-combinations)).

**Knobs.** ETP inherits the [EP knob rules](expert-parallelism.md#limitations), where `has_ep_group`
is `ep_group_size > 1` (which pure ETP satisfies), except the fp32-training refusal, which keys on
`expert_parallel_size > 1` because pure ETP never reaches DeepEP's 2-byte transport. In addition to
those rules:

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
The rank layout, the DP-rank-sharded dataloader and the ETP-leader rollout broadcast keep them
identical. **Nothing checks this at runtime**, so a custom data path that bypasses those would sum
unrelated tokens with no error.

Even identical batches do not guarantee bitwise-identical activations. fla's Triton autotuners choose a
kernel config per rank by timing the first call of each key, and two configs can round a linear-attention
output differently in the last bit. Partners that read the same cache directory
([`TRITON_CACHE_DIR`](../reference/configuration-reference.md#environment-variables)) agree on every key
already in it. They can still split on a key that is tuned cold (a fresh or read-only cache, a new
sequence-length bucket, two ranks of one container timing it at once), or run after run when the partners
read different directories, as partners in containers or on nodes that mount no common cache do. The
families that run fla ahead of a router are Qwen3.5/3.6 MoE, Qwen3-Next, Qwen4-35B-A3B and
Qwen3.8-Flash-Next (Gated DeltaNet), GLM-5 Next and Ling 3.0 (Kimi Delta Attention) and
Ring-mini-linear-2.0 (Lightning Attention-2). Under pure ETP, EP+ETP and ETP in PP stages the agreement
([Forward path](#forward-path)) keeps such a split at rounding level. Every MoE layer routes, and returns
its output, alike on the partners, so their residual streams differ only by rounding, and their gradients
are averaged as any replica's are. Attention TP and EP+TP agree each MoE block's input the same way
([Identical-input requirement](tensor-parallelism.md#identical-input-requirement)).

## Troubleshooting

- "Node-local EP group size (N) cannot exceed the NVLink domain (M)": `ep_size * expert_tp_size`
  must fit one domain under `ep_scope=node`. Reduce either, or use `ep_scope=global`.
- "Cross-node EP+ETP supports one ETP group per NVLink domain only": set
  `expert_tensor_parallel_size` to the EP members per domain and `expert_parallel_size` to the domain
  count, both quoted in the message, or use `ep_scope=node`.
- "Sharded EP save (save_sharded_ep=True) is not supported with expert_tensor_parallel_size=N": use
  the default gathered save.
- If you hit OOM, raise `expert_tp_size`, or use EP+TP if attention is also a bottleneck. The two
  are mutually exclusive.
