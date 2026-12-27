# Tensor Parallelism (TP)

Tensor parallelism (TP) splits large weight matrices across GPUs. Use it when a dense model is too large to
fit on a single GPU. TP's HF-native load places each rank's shard as it reads, while plain FSDP2 and DDP load
the whole model onto every GPU first ([Data Parallelism](data-parallelism.md#fsdp2-strategy-by-mode)).

The data-parallel size is `data_parallel_size = world_size / tp_size`, and all ranks participate in gradient
sync (`ParallelismConfig` in `halo/distributed/parallelism_config.py`).
[GPU Training Theory → Tensor parallelism](../reference/gpu-training-theory.md#tensor-parallelism) explains
why TP's all-reduce has to stay on NVLink.

> [!WARNING]
> **TP saves little memory on a fine-grained MoE**
>
> On MoE models, TP is applied to **attention only**. The experts stay replicated (they belong to EP), and so
> do `embed_tokens` and `lm_head`, on purpose. On a fine-grained MoE, those are nearly all the parameters, so
> increasing `tp_size` adds collectives and saves little memory. Every rank in the TP group still holds the
> full set of experts.
>
> By arithmetic, a full fine-tune of a 35B-A3B at `tp_size=2` on two GPUs (DP 1, no FSDP2 wrap) needs about
> 280 GB per rank before activations (weights, AdamW-bf16 states and gradients), which is nearly all of a
> B300's 288 GB. At DP > 1, FSDP2 shards the gradients and optimizer state of the replicated parameters, but
> not the weights it gathers.
>
> The MoE shapes that are useful are **EP**, **EP+ETP** (for expert memory) and **EP+TP** (only when attention
> itself is the bottleneck).

Halo supports two mechanisms for TP: HF-native TP, enabled with `tp_plan="auto"` and used for dense
models, and Halo's own selective attention TP. Both place their sharded parameters on the TP mesh as
**DTensors**, so a single `full_tensor()` walk is enough to reconstruct either. The one exception is a
parameter that was sliced by hand (GptOss's `sinks`), which remains a plain tensor and requires its own
gradient and checkpoint handling ([Gradient sync](#gradient-sync-and-the-grad-norm)).

Both TP mechanisms also run the linears on their local shards, without DTensor dispatch
([Local-shard linears](#local-shard-linears)).

## Supported models

**Native HF TP** works on the dense models that declare `base_model_tp_plan`: Llama, Mistral, Qwen3,
Qwen3.5/3.6 dense and any other dense HF model that declares the plan. With `tp_plan="auto"`, attention,
the MLP and the head's vocabulary dimension are sharded, and the embedding's is sharded as well if the
[pair is tied](#tied-embeddings-under-hf-native-tp).

**Selective TP** (only attention is sharded, through `apply_tp_to_attention_only()`; MoE is handled by
EP, and embedding/lm_head are replicated):

| Model | Notes | Page |
|---|---|---|
| GPT-OSS | Attention sinks sharded as non-DTensor, all-gathered at save | [gpt-oss.md](../models/gpt-oss.md) |
| Qwen3 MoE | colwise Q/K/V + rowwise O | [qwen3.md](../models/qwen3.md) |
| Qwen3.5 / Qwen3.6 MoE | Double-width `q_proj` shards uniformly | [qwen3_5.md](../models/qwen3_5.md) |
| GLM-4 MoE Lite | MLA — of the colwise projections only `q_b_proj` / `kv_b_proj` shard (`o_proj` is still rowwise) | [glm4.md](../models/glm4.md) |
| LFM-2 MoE | Standard GQA pattern | [lfm2.md](../models/lfm2.md) |
| Mistral4 | MLA — same as GLM-4 | [mistral4.md](../models/mistral4.md) |
| Cohere2 MoE | Standard GQA pattern; the tied lm_head stays replicated | [cohere2-moe.md](../models/cohere2-moe.md) |

Every MoE under **pure** TP goes through `load_tp_moe_model`, not `tp_plan="auto"`, because HF's auto plan
shards the biases on the MoE experts incorrectly. The attention classes that are supported are listed in
`TP_SHARDABLE_ATTENTION_CLASSES` in `halo/distributed/tensor_parallel/parallelize_attention.py`.

**Not supported:** any model family not listed in the table above. The attention class for these families is
not in any registry, so a run with `tp_size > 1` does not shard any layers, and it raises rather than leave
every weight replicated. A dense checkpoint whose plan does not shard any decoder layer (Qwen3-VL) also raises
at the HF-native load. The [Compatibility matrix](../models/README.md#compatibility-matrix) has the verdict
for each family, and the family's page has the reason.

## Load paths

`load_distributed_model` (`halo/model_loading/parallel/loader.py`) takes one of three paths:

| Path | When | Mechanism |
|---|---|---|
| `load_tp_model` | Pure TP, dense, `ep_size=1` | `from_pretrained(distributed_config=DistributedConfig(tp_plan="auto"))` — HF-native |
| `load_tp_moe_model` | Pure TP, MoE, `ep_size=1` | `apply_tp_to_attention_only()`; experts replicated |
| `load_ep_tp_model` | EP+TP | the EP loader slices each rank's experts, lazy or eager, then `apply_tp_to_attention_only()` |

On the HF-native path, `finish_hf_tp_load` checks that the load materialized what the plan called for. It
raises if the plan shards no decoder parameters, since the run would then be `tp_size` replicas.

It also raises if a parameter that the plan says should be sharded was loaded as a plain tensor
(`reject_plan_sharded_plain_params` in `halo/distributed/tensor_parallel/hf_plan.py`). Later on, such a
tensor would be treated as a replica, so the average over replicated gradients would mix disjoint slices of
the parameter across the TP group.

Parameters that are hand-sliced (`register_hand_sliced` in
`halo/distributed/tensor_parallel/plain_params.py`) are exempt from the second check.

### Tied embeddings under HF-native TP

`load_tp_model` shards a tied embedding/head pair as a single vocabulary-parallel weight. transformers
decides how to shard a backbone's `embed_tokens` by looking at the TP plan of the backbone. If the plan
doesn't name it, transformers plans it as `embedding_rowwise`. The ForCausalLM's
`lm_head: colwise_gather_output` agrees with that, both sharding on `Shard(0)` of the vocabulary
dimension. transformers shards the model module by module, and ties the weights together afterwards, so
both ends are the same DTensor.

This gives the pair a single weight, a single gradient and a single exported key, and it halves the
per-rank memory of the embedding and head at `tp_size=2`.

Because the pair is sharded, the vocabulary is a TP dimension, so `colwise_gather_output` refuses a
`vocab_size` that `tp_size` doesn't divide. In that case transformers' `ColwiseParallel.validate_param`
raises at load and names the layer. All of the tied dense models in the roster divide evenly (Qwen3
151936, Qwen3.5 248320). If you use a vocabulary-patched checkpoint that doesn't, reduce `tp_size` to a
divisor.

Sharding the pair does not work for an architecture that plans only **one** end of it (a multimodal wrapper
class that does not declare an `lm_head` entry, or a backbone that does not ship a `base_model_tp_plan`).
The tie would give the unplanned end a weight of the other kind, and the first forward would fail on a mix
of plain and DTensor operands. For the load, `toolkit_tp_plan`
(`halo/distributed/tensor_parallel/hf_plan.py`) therefore drops the lone entry, and the pair stays
replicated. The load warns that this costs a full copy of those weights per rank.

`toolkit_tp_plan` also names an untied `embed_tokens` under the no-op `replicate` style when the backbone
plan does not already include it. Otherwise transformers would shard it along the vocabulary dimension, and
DTensor's embedding backward returns a replicated gradient next to that shard. AdamWBF16 refuses such a
gradient, and the norm clip counts it `tp_size` times. The head use of a tied pair returns the gradient
sharded, so there both ends stay sharded.

Every TP rank holds an untied `embed_tokens` whole, at any `tp_size`. In bf16 that takes
`vocab_size × hidden_size × 2` bytes, or 1.16 GiB for a 151,936 × 4,096 table, and the gradient and each of
AdamWBF16's two moments take the same amount again.

`validate_tied_pair_consistent` then fails the load if the loaded pair is not tied, or if the sharding of
the pair does not match the applied plan.

If your checkpoint has both tied keys on disk, as with the Qwen3-0.6B and Qwen3-1.7B exports, transformers
checks whether the two keys match before tying them. When it has to compare two DTensors, that means an
all-reduce on the default process group, and all ranks must reach it.

For this reason, `load_tp_model` does not use `max_concurrent_loading` to throttle the checkpoint load. If
it did, the rank that is loading would block inside the collective while the other ranks are waiting for
their own turn, and the job would hang until the NCCL watchdog fires.

Even without throttling, the checkpoint load never holds the model in host RAM, because transformers
streams the checkpoint key by key, and each rank loads its shard directly onto its GPU.

The FP32-master restore that follows, `fp32_non_ep_params`, does use host RAM. It stages each full FP32
tensor in host memory, so that step is throttled (see
[Multi-Node → Model loading](multi-node.md#model-loading)).

## The selective-TP plan

`apply_tp_to_attention_only` (`halo/distributed/tensor_parallel/parallelize_attention.py`) walks the
model and shards each attention projection according to its style (using `shard_linear`, which
distributes the values on rank 0 into DTensor placements):

| Module | Strategy | Notes |
|--------|----------|-------|
| `self_attn.{q,k,v}_proj` | `colwise` | per-head |
| `self_attn.{q_b,kv_b}_proj` | `colwise` | MLA: only the head-dim expansion shards |
| `self_attn.{o,out}_proj` | `rowwise` | the all-reduce point |
| `self_attn.sinks` | sliced (`shard_sinks_param`) | GptOss, one slice per head shard |
| per-head norms (`q_norm`/`k_norm`, LFM2 `q_layernorm`/`k_layernorm`) | replicated + grad all-reduce | see below |
| `embed_tokens` / `lm_head` | replicated | the plan never visits them: DTensor-sharding them faults cuBLAS under EP+TP |

The head counts are checked for divisibility by the TP size before anything is sharded.
`num_attention_heads % tp_size == 0` must always hold, and for standard GQA
`num_key_value_heads % tp_size == 0` must also hold. The colwise split of Q, K and V ignores head
boundaries. If a count is not divisible by the TP size, it would split a head, and the check raises
instead. MLA models skip the KV-head check, because they shard by query head and replicate the KV
compression.

**Per-head norm gradients.** A norm that is applied after a colwise projection is a replicated
`(head_dim,)` parameter, shared across all of the heads. A colwise projection returns only the heads on
this rank, so the gradient on this rank only covers those heads. The true gradient is the SUM over the TP
group, not the average that a replica would get.

`apply_tp_to_attention_only` detects these norms by looking at the attention module, never by a name
list. It takes any child that is not in the plan and has trainable parameters, and records its name
through `register_per_head_norm_params`. Once per optimizer step, `_sync_tp_replicated_grads` sums
the gradients of the recorded norms across the TP group. A norm that is missing from that set is
AVG-reduced like a plain replica, which gives it `1/tp_size` of its true gradient.

The MLA families are exempt from this, because their `q_a`/`kv_a` norms are applied before the
colwise expansion, and the input gradient of that expansion is already summed over the TP group. The
rope half of the `kv_a_proj_with_mqa` output bypasses `kv_b_proj`, so for that half a forward hook
(`register_mla_rope_grad_reduction`) sums the gradient over the TP group.

Halo does not use transformers' own `ReplicatedWithGradAllReduce`, because it installs a forward
pre-hook that registers a post-accumulate-grad hook, and that hook re-reduces whatever is in `.grad` on
every backward. With gradient accumulation, that means the contribution of each earlier micro-batch is
multiplied by `tp_size` again on every micro-step.

On the HF-native `tp_plan="auto"` path, Halo removes the pre-hook using
`retarget_hf_replicated_grad_hooks` before the first forward. It then registers the norms for the same
step-time SUM. The function raises an error if the plan asks for transformers' reduction but no
pre-hook is found. It also raises if a forward has already registered that reduction. The tests for
this are `tests/gpu/parallelism/tp/test_tp_attention_norm_grad.py` (attention-only TP) and
`tests/cpu/parallelism/test_tp_hf_norm_grad_accumulation.py` (HF-native plan).

MoE layers are never in this plan. In EP+TP the experts belong to EP, and in pure-TP MoE they stay
replicated.

### Identical-input requirement

Every TP rank must call `model.forward` with the same `input_ids` and `attention_mask`, in both shapes
and values, because the column- and row-parallel collectives assume that each rank is computing a
partial result for the same hidden states.

If the inputs are not the same, nothing raises an error. If the shapes are different, the job stops at
the first all-reduce in the forward, and remains there until the NCCL watchdog kills it (you can see
this in py-spy as ranks stuck in different sub-modules of the same forward). If the shapes are the
same, all the all-reduces complete, but they sum together partial results for different inputs, so the
run is wrong with no error.

This matters when a trainer gets data from an external service on a per-rank basis. For that reason,
`DistributedOnlineGRPOTrainer` overrides `_generate_single_turn` and broadcasts the vLLM rollout
tuple from the TP-group leader.

Halo does not call `assert_rank_uniform` (`halo.runtime.consensus`) anywhere itself, but if you have
a custom trainer, add a call to it at the tensor you suspect. Pass `tuple(t.shape)` to compare a
shape, and `strict=True` if you want it to raise instead of only warning.

Qwen3.5/3.6 MoE is the only TP-capable family that runs fla layers ahead of a router, and there identical
inputs do not produce identical activations. This family runs its GatedDeltaNet layers whole on every TP
rank, using the fla kernels that each rank has tuned for itself, and two configs can round an output
differently in the last bit.
[Expert Tensor Parallelism → Limitations](expert-tensor-parallelism.md#limitations) explains when this
happens.

If the router is close to a tie for a token, the TP partners would then route that token to different
experts, and the next sharded attention would sum heads computed from the different versions of it. Both MoE
TP loads, pure TP and EP+TP, therefore finish by calling `install_moe_input_agreement`. It makes every MoE
block, either an EP layer or HF's block, and any router that the EP layer names next to it, take the copy of
its input that the TP group's first rank holds, before the router reads it. The copy goes through
`AgreeAcrossGroup`, which is a broadcast in forward and the identity in backward. That happens in every
forward, including the recompute of an activation checkpoint and the no-grad passes.

The partners then pick the same experts for every token, and their residual streams differ only by rounding.
Each MoE layer broadcasts a single `[tokens, hidden]` tensor per forward. On B300, this cost Qwen3.5-35B-A3B
at EP2 x TP2, a full fine-tune on four GPUs, about 2.3% of a step (459.6 ms with it and 449.1 ms without,
the means of three runs a side after a warm-up).

A config can end up with a dense MLP in every layer even if it keeps its expert count. For example, Qwen3
MoE does this if you set `decoder_sparse_step` to a value greater than the model's depth, and Mistral 4
does this if you set `first_k_dense_replace` to the model's depth. A model like this still uses the
pure-TP MoE load, but it doesn't route anything and it gets no hook.

If a model has MoE blocks (`is_moe_block`: experts held at a spelling a family spec declares), but none
are claimed by the EP roster, it is refused at load.

## Local-shard linears

Every TP linear in either mechanism calls `F.linear` directly on its local shards
(`weight.to_local()`), and issues explicit c10d collectives before and after it, instead of going
through DTensor dispatch (`halo/distributed/tensor_parallel/local_linears.py`). Going through
DTensor costs about ten dispatches per linear and copies the activation inside every functional
all-reduce. The parameters are still DTensors, with the same placements, so FSDP2, checkpointing,
export, the optimizer, the clip and the weight sync all see the same layout.

Each style issues the same collectives that its DTensor redistributes would have run, on the same
values and group:

| Style | Weight / bias | Forward | Backward |
|---|---|---|---|
| `colwise` | `Shard(0)` / `Shard(0)` | local output shard | input gradient SUM |
| `colwise_gather_output` | `Shard(0)` / `Shard(0)` | output all-gathered on the last dim | this rank's gradient slice; input gradient SUM |
| `rowwise` | `Shard(1)` / replicated | in-place output SUM, then the bias | identity |
| `rowwise_split_input` | `Shard(1)` / replicated | this rank's input slice; in-place output SUM, then the bias | input gradient all-gathered |

When the HF-native load finishes, `finish_hf_tp_load` calls `install_planned_local_forwards` to install
this forward on every planned `nn.Linear`. The selective plan shards and installs it in one step.
`apply_lowp_compute` re-installs it around the dense MLP projections that `lowp_precision` retypes, so
that their fake-quant matmul runs on the local shards.

Embeddings (`embedding_rowwise`), the MoE and activation styles, and a Linear subclass that has its own
forward keep transformers' forward. A projection called outside its FSDP unit's forward, with FSDP2's
`(dp, tp)` shard still registered, raises rather than computing part of its output.

The results are bit-identical to DTensor dispatch, except for the biased `o_proj` in GPT-OSS, which
differs in the last bit. DTensor added `bias / tp_size` to each rank's partial result. Here, a rowwise
bias is added once after the SUM, in the dtype of the matmul.
`tests/cpu/parallelism/test_tp_local_linears.py` covers every TP family of the tiny roster at TP 2, and
both plans under FSDP2 at dp 2 × tp 2 and under activation checkpointing.

On 8× B300 at sequence length 4096 (Halo 1.2.0, three rounds), Qwen3-8B TP2 is 57.5% faster than
DTensor dispatch, with a bitwise-identical step-1 loss, and gpt-oss-20b ep8 × tp2 is 11.0% faster.

## Quick start

```bash
# Pure TP=4 on 4 GPUs (no data parallelism)
torchrun --nproc_per_node=4 scripts/training/sft.py \
    examples/sft/qwen3/qwen3-4b-ultrachat.yaml \
    --tensor_parallel_size=4
```

`--tensor_parallel_size` is the only TP flag, and there is no `--tensor_parallel_plan`. Dense TP
always passes `distributed_config=DistributedConfig(tp_plan="auto")`. Do not set `device_map`,
because `tp_plan` and `device_map` are mutually exclusive.

## TP + data parallelism

With TP, data parallelism is done with a 2D `(dp, tp)` mesh. TP is inside a node and FSDP2 is used across the
replicas.

Plain `dist.all_reduce` or DDP cannot reduce DTensor gradients, but FSDP2's `fully_shard` understands the
semantics of DTensors. The loader creates the mesh and attaches it to the model. The trainer then wraps the
model over the DP dimension with `apply_fsdp2_for_tp` (`halo/distributed/fsdp.py`), reusing the same mesh.
EP+TP also uses this same entry point, passing its EP modules as `ignored_params`. Pure TP (DP=1) skips FSDP.

All the ranks of a TP group share one batch, so one TP group is one replica, and increasing `tp_size` divides
the number of replicas
([GPU Training Theory → Tensor parallelism](../reference/gpu-training-theory.md#tensor-parallelism)).

## Gradient sync and the grad norm

There are four kinds of parameters in a TP run, and each needs a different reduction. If a parameter
gets the wrong kind, nothing raises. The loss still comes out finite, but you are optimizing a
different objective.

| Kind | Produced by | Grad sync | Grad-norm bucket |
|---|---|---|---|
| DTensor shard | either mechanism — HF's `tp_plan` styles, selective attention TP | DTensor / FSDP2 | summed over the axes its mesh names |
| **Plain slice** | hand-sliced GptOss `sinks` (`register_hand_sliced`) | none — the slices are already disjoint | summed over the TP group |
| Replica | `embed_tokens`/`lm_head` under selective TP, router, norms outside attention | `_sync_tp_replicated_grads` averages over the TP group (the local `dp` shards once FSDP2 wraps them — TP siblings hold the same shard) | counted once, no TP reduce |
| Per-head attention norm | a norm after a colwise projection (`q_norm`/`k_norm`) | `_sync_tp_replicated_grads` **sums** over the TP group | counted once, no TP reduce |

A plain slice is not distinguishable from a replica by its tensor type. The mesh cannot tell them apart
either, because once FSDP2 wraps the run for DP they are both 1-D `dp` DTensors.

The place where the two are distinguished is `_tp_sharded_plain_param_ids()`
(`halo/trainers/parallelism/grad_sync.py`). It uses the hand-sliced registry (`hand_sliced_suffixes`), which
`register_hand_sliced` fills in with the suffix and shard dim of each param that is sliced by hand. Both
`_sync_tp_replicated_grads` and `_sharded_grad_bucket` key off it. Anything a TP plan shards is a DTensor
whose gradient reduces itself, so the plan has no entries here.

A slice classified as a replica breaks two things.

The TP-group average mixes another rank's heads into every slice's gradient. And the norm is only
computed over the local slice, so the global norm depends on the rank, and the TP peers then clip
the same parameter by different coefficients.

`tests/gpu/parallelism/tp/test_tp_correctness.py` and `test_tp_dp_correctness.py` catch this. Both
compare against an unsharded single-GPU grad norm.

## EP+TP mode

EP+TP (`load_ep_tp_model`) shards attention with TP and distributes MoE experts with EP over the
same GPU groups. The router, `embed_tokens`/`lm_head` and the norms stay replicated. `ep_size` must
be a multiple of `tp_size`, TP must stay NVLink-local, and DP is `world_size / tp_size`. See
[Topology rules](README.md#topology-rules) for the full rules and
[Multi-Node Parallelism](multi-node.md#eptp-mode) for the example shapes and the gradient-sync
groups.

If expert memory is the only bottleneck in an MoE model, shard the expert FFN with
[ETP](expert-tensor-parallelism.md) instead. Attention TP and expert TP are mutually exclusive.

**Numerics.** EP+TP in bf16 has a deterministic offset from an unsplit reference. The offset is due
to bf16 reduction order, not a sync bug. TP changes the order in which reductions are done in the
attention layers that feed the router. That causes a few near-tied top-k expert selections to flip,
and shifts the mass of entire experts. Gradient scales and directions still match.

For gpt-oss-20b (top-4-of-32), the offset measured 0.060 in loss before 1.2.0. So instead of using
the generic parallel-vs-baseline bound, the correctness gate uses `TOL.router_pick_flip_loss_abs`
(0.1), the same tolerance used in the EP+ETP gate.

## Limitations

**Trainers.** No trainer rejects TP. The trainer-level rejections are for knobs that aren't supported (LoRA
outside dense SFT and `load_best_model_at_end`, both covered below, and online GRPO's `rollout_func`). See
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) for the matrix.

**Models.** There is no per-family "supports TP" flag. Selective TP shards exactly the attention classes in
`TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`), and if a
`tp_size > 1` run shards zero layers, it raises and names the model's attention classes, which is how the
[unsupported families](#supported-models) are rejected. The check runs on a meta-device shell before any
weight is read (`reject_unsupported_structure`) and again when the plan is applied.

A run that shards only some of the layers, such as a hybrid stack with `GatedDeltaNet` layers
(Qwen3.5/3.6) or short-conv layers (LFM-2), only warns. It is numerically correct, but the layers that
are not sharded keep a full replica on every rank, so per-rank memory falls by far less than `1/tp_size`.

The head-divisibility check from [the selective plan](#the-selective-tp-plan) also applies to the dense
HF-native `tp_plan="auto"` path. `reject_unsupported_model` calls `validate_tp_head_divisibility` on
every load path, off `config.json`, before any weights are read. transformers does not check head counts
on its own, so without this you would only find out on the first forward pass, when the reshape fails,
after the entire checkpoint has already been loaded onto every rank.

**Axis combinations.** TP composes with EP only. [Supported combinations](README.md#supported-combinations) has the
allowlist and the EP+TP topology rules.

**Knobs.** Everything below raises unless the verdict says otherwise.

| Knob | Under TP | Gate |
|---|---|---|
| `use_peft` / LoRA | native PEFT LoRA on ordinary colwise/rowwise linears is supported for dense SFT with pure TP and DP=1, with `lora_dropout: 0.0` set explicitly (TRL otherwise defaults to the rejected 0.05); other trainers, MoE, EP+TP and unsupported adapter options are rejected | `reject_lora_under_tp`, `verify_native_tp_lora_model` |
| native EP expert LoRA | rejected, because the grouped expert adapters attach to the EP-distributed expert weights, which both TP gates skip by param identity, so no adapter shape under EP+TP is covered for gradients or for save/merge. Train expert LoRA under EP without TP | same |
| QLoRA / `load_in_4bit` | rejected — the TP loaders materialize plain de-quantized weights | `model_loading/parallel/load_rules.py` |
| `fsdp_reshard_after_forward` | rejected at `data_parallel_size > 1`, because a plain all-gather on TP-sharded DTensor parameters has no sharding strategy registered | `_reject_fsdp_settings` |
| `fsdp_reshard_after_backward: false` | rejected — the TP setup shards through its own `fully_shard` calls | same |
| `fsdp_defer_grad_sync` | rejected at `data_parallel_size == 1`, because there's no FSDP2 wrap, so there's no reduce to defer | same |
| `fsdp_shard_ep1_experts: false` | rejected — the TP path shards `ep1` experts unconditionally | same |
| `use_hsdp` | rejected — TP builds its own `(dp, tp)` mesh | `_reject_hsdp` |
| `init_from_scratch` | accepted ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws) | `model_loading/parallel/tp.py` |
| `accelerate launch` | rejected — TP requires `torchrun` | `reject_unsupported_run`, `reject_custom_parallelism_under_accelerate` |
| `ref_model` (explicit) | warned — the reference is never parallelized, so every rank holds a whole dense replica; its log-probs match the policy's up to kernel numerics | `warn_unparallelized_reference` |
| `load_best_model_at_end` | supported under pure TP, where the reload distributes each checkpoint tensor into the live placements; rejected as a full fine-tune under TP+DP and under a MoE carrying EP layers | `reject_unreloadable_best_model` |
| `use_liger_kernel` | supported; `cross_entropy` and `fused_linear_cross_entropy` are forced off (warned when explicitly enabled) | `halo/model_loading/liger/dispatch.py` |
| `added_special_tokens` that grow the vocab | rejected on a dense **tied** model, whose embedding is a vocab-sharded DTensor that `resize_token_embeddings` cannot re-shard. Patch the vocab offline (`scripts/before_training/patch_vocab.py`) instead | `configure_run_tokenizer` (`is_input_embedding_tp_sharded`) |
| `gradient_checkpointing`, `packing`, `padding_free`, `lowp_precision`, `moe_balancing` | not gated under TP | — |
| `torch_compile` | not gated and unmeasured under TP: the local-shard linears and their collectives trace without a graph break ([Graph breaks](../optimization/torch-compile.md#graph-breaks)), but FA4 still breaks it at every attention call. Use Liger | — |

## Multi-node

TP has to stay **within a domain**, because it needs an all-reduce at NVLink bandwidth after every
layer. Running TP across nodes over InfiniBand would bottleneck every pass. Run TP within nodes and
FSDP across nodes. Halo enforces `nvlink_domain_size % tp_size == 0` at config time.

```bash
# Each node (set --node_rank per node)
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    scripts/training/sft.py <config>.yaml --tensor_parallel_size=4
```

The NCCL watchdog (`DIST_NCCL_TIMEOUT_MINUTES`) covers the TP mesh too
([Launch Recipes → Environment variables](launch-recipes.md#environment-variables)).

## Checkpoint saving

The TP rung of the ladder uses `save_tp_checkpoint` (`halo/checkpoint/parallel/save.py`), which
always gathers. There is no per-rank TP save. Every TP rank reconstructs the full tensors, and one
rank, the save rank, writes a normal HF checkpoint.

Before the write, the state dict is passed through `normalize_gathered_state_dict` (hub expert
layout, save dtype), the same as in the FSDP2 and CP writers. `stream_gathered_checkpoint` streams
the write, which bounds the host RAM usage of the save rank to one chunk plus the shards it is
filling and writing ([Checkpoints](../reference/checkpoints.md)).

The gather happens in two phases, and both phases are collective. It hangs unless every TP-mesh rank
calls them. First, `chunked_saveable_tensors` reconstructs the full tensors of all parameters that
are sharded by either mechanism, via `DTensor.full_tensor()`. Then, `gather_hand_sliced_params`
(`halo/checkpoint/parallel/writing.py`) all-gathers the hand-sliced GptOss `sinks`.

When you resume from a checkpoint, every TP shape loads the trained weights at construction (Path B),
and the configured FP32 masters come with them ([Load precision](../models/README.md#load-precision)).
TP+DP refuses any other way of reloading, because FSDP2 over TP stacks a strided `dp` shard on top of
the `tp` shard, and `distribute_tensor` does not invert that 2-D placement for packed projections
([Checkpoints](../reference/checkpoints.md#resume-by-parallelism-mode)).

## Troubleshooting

- If you see "tp_plan and device_map are mutually exclusive", that means `device_map` is set. Remove
  it.
- It's normal for non-main ranks to be silent. transformers logging drops to ERROR there, and the
  script logger follows `log_level_replica`.
- If you get a DTensor `all_reduce` error under DDP, then DDP is trying to reduce TP's DTensors, which
  it cannot do. Use FSDP2 instead.
- If you get an OOM under TP with FSDP2, use gradient checkpointing.
