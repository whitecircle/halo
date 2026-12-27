# Tensor Parallelism (TP)

Tensor parallelism (TP) shards large weight matrices across GPUs. Use it when a dense model does not fit on a
single GPU. Its HF-native load places each rank's shard as it reads, while plain FSDP2 and DDP load the whole model
onto every GPU first ([Data Parallelism](data-parallelism.md#fsdp2-strategy-by-mode)).
`data_parallel_size = world_size / tp_size`, and all ranks participate in gradient sync (`ParallelismConfig`,
`halo/distributed/parallelism_config.py`).
[GPU Training Theory → Tensor parallelism](../reference/gpu-training-theory.md#tensor-parallelism) explains why its
all-reduce has to stay on NVLink.

> [!WARNING]
> **TP saves little memory on a fine-grained MoE**
>
> On MoE models, TP shards **attention only**. The experts stay replicated (EP owns them), and so do
> `embed_tokens` and `lm_head`, on purpose. On a fine-grained MoE those are nearly all the parameters, so
> raising `tp_size` adds collectives and saves little. Every TP rank still holds the full expert set. By
> arithmetic, a full fine-tune of a 35B-A3B at `tp_size=2` on two GPUs (DP 1, no FSDP2 wrap) needs about 280 GB
> per rank before activations (weights, AdamW-bf16 states and gradients), nearly all of a B300's 288 GB. At
> DP > 1, FSDP2 shards their gradients and optimizer state, but not the weights it gathers. The useful MoE
> shapes are **EP**, **EP+ETP** (expert memory) and **EP+TP** (only when attention itself is the bottleneck).

Halo shards through two mechanisms: HF-native TP (`tp_plan="auto"`, for dense models) and its own
selective attention TP. Both put their sharded parameters on the TP mesh as **DTensors**, so a single
`full_tensor()` walk reconstructs either. The exception is a parameter sliced by hand (GptOss `sinks`),
which stays a plain tensor and needs its own gradient and checkpoint handling
([Gradient sync](#gradient-sync-and-the-grad-norm)). Both run their linears on the local shards,
without DTensor dispatch ([Local-shard linears](#local-shard-linears)).

## Supported models

**Native HF TP** covers the dense models that declare `base_model_tp_plan`: Llama, Mistral, Qwen3,
Qwen3.5/3.6 dense and any other dense HF model that declares the plan. With `tp_plan="auto"`, attention,
the MLP and the head's vocabulary dimension are sharded, and the embedding's is sharded too if the
[pair is tied](#tied-embeddings-under-hf-native-tp).

**Selective TP** (attention only, `apply_tp_to_attention_only()`; MoE handled by EP,
embedding/lm_head replicated):

| Model | Notes | Page |
|---|---|---|
| GPT-OSS | Attention sinks sharded as non-DTensor, all-gathered at save | [gpt-oss.md](../models/gpt-oss.md) |
| Qwen3 MoE | colwise Q/K/V + rowwise O | [qwen3.md](../models/qwen3.md) |
| Qwen3.5 / Qwen3.6 MoE | Double-width `q_proj` shards uniformly | [qwen3_5.md](../models/qwen3_5.md) |
| GLM-4 MoE Lite | MLA — of the colwise projections only `q_b_proj` / `kv_b_proj` shard (`o_proj` is still rowwise) | [glm4.md](../models/glm4.md) |
| LFM-2 MoE | Standard GQA pattern | [lfm2.md](../models/lfm2.md) |
| Mistral4 | MLA — same as GLM-4 | [mistral4.md](../models/mistral4.md) |
| Cohere2 MoE | Standard GQA pattern; the tied lm_head stays replicated | [cohere2-moe.md](../models/cohere2-moe.md) |

Every MoE under **pure** TP uses `load_tp_moe_model`, not `tp_plan="auto"`, because HF's auto plan
incorrectly shards MoE expert biases. The supported attention classes are listed in
`TP_SHARDABLE_ATTENTION_CLASSES` in `halo/distributed/tensor_parallel/parallelize_attention.py`.

**Not supported:** every family absent from the table above. Their attention class is in no registry, so a
`tp_size > 1` run shards zero layers and raises rather than leaving every weight replicated. A dense checkpoint
whose plan shards no decoder layer (Qwen3-VL) raises at the HF-native load. The
[Compatibility matrix](../models/README.md#compatibility-matrix) has the verdict for each family, and the
family's page has the reason.

## Load paths

`load_distributed_model` (`halo/model_loading/parallel/loader.py`) takes one of three paths:

| Path | When | Mechanism |
|---|---|---|
| `load_tp_model` | Pure TP, dense, `ep_size=1` | `from_pretrained(distributed_config=DistributedConfig(tp_plan="auto"))` — HF-native |
| `load_tp_moe_model` | Pure TP, MoE, `ep_size=1` | `apply_tp_to_attention_only()`; experts replicated |
| `load_ep_tp_model` | EP+TP | the EP loader slices each rank's experts, lazy or eager, then `apply_tp_to_attention_only()` |

The HF-native path checks what the load materialized against its plan (`finish_hf_tp_load`). It raises if
the plan shards no decoder parameter, since the run would be `tp_size` replicas. It also raises if a
plan-sharded parameter materialized as a plain tensor (`reject_plan_sharded_plain_params`,
`halo/distributed/tensor_parallel/hf_plan.py`). Downstream, such a slice would be treated as a replica, and
the replicated-gradient average would mix disjoint slices across the TP group. Hand-sliced parameters
(`register_hand_sliced`, `halo/distributed/tensor_parallel/plain_params.py`) are exempt.

### Tied embeddings under HF-native TP

`load_tp_model` shards a tied embedding/head pair as one vocabulary-parallel weight. transformers plans a
backbone's `embed_tokens` as `embedding_rowwise` when the backbone's TP plan does not name it, and the
ForCausalLM's `lm_head: colwise_gather_output` agrees with that on `Shard(0)` of the vocabulary dimension.
transformers shards the model module by module and ties the weights afterwards, so both ends land on the
same DTensor. This gives the pair one weight, one gradient and one exported key, and halves the embedding
and head memory per rank at `tp_size=2`.

Sharding the pair makes the vocabulary a TP dimension, so `colwise_gather_output` refuses a
`vocab_size` that `tp_size` does not divide: transformers' `ColwiseParallel.validate_param` raises
at load and names the layer. Every tied dense model in the roster divides evenly (Qwen3 151936,
Qwen3.5 248320). If you use a vocabulary-patched checkpoint that does not, lower `tp_size` to a
divisor.

An architecture that plans only **one** end of the pair cannot do this (a multimodal wrapper class
that does not declare an `lm_head` entry, or a backbone that does not ship a `base_model_tp_plan`).
The tie would give the unplanned end a weight of the other kind, and the first forward would fail on
mixed plain/DTensor operands.

For the load, `toolkit_tp_plan` (`halo/distributed/tensor_parallel/hf_plan.py`) drops that lone entry to
keep the pair replicated, and the load warns that those weights cost a full copy per rank. It also names an
untied `embed_tokens` under the no-op `replicate` style whenever the backbone plan leaves it out. Otherwise
transformers would vocabulary-shard it, and DTensor's embedding backward returns a replicated gradient next
to the shard, which AdamWBF16 refuses and the norm clip counts `tp_size` times. A tied pair keeps both ends
sharded, since its head use returns the gradient sharded. An untied `embed_tokens` is whole on every TP rank
at any `tp_size`. It takes `vocab_size × hidden_size × 2` bytes in bf16 (1.16 GiB for a 151,936 × 4,096
table), plus a gradient and each of AdamWBF16's two moments at the same size.
`validate_tied_pair_consistent` then fails the load if the loaded pair is untied, or if its sharding
disagrees with the applied plan.

`load_tp_model` does not throttle the load with `max_concurrent_loading`, because transformers compares
the two tied keys before tying them when the checkpoint has both on disk (the Qwen3-0.6B/1.7B export
shape). On two DTensors that comparison is an all-reduce on the default process group, and every rank
must reach it. A rank-serialized load would block the loading rank inside that collective while its peers
wait their turn, and the job would hang until the NCCL watchdog fires.

The unthrottled checkpoint load never holds the model in host RAM: transformers streams the checkpoint key
by key and puts each rank's shard directly on its GPU. The FP32-master restore after it
(`fp32_non_ep_params`) does stage each full FP32 tensor in host memory, so that step is throttled
([Multi-Node → Model loading](multi-node.md#model-loading)).

## The selective-TP plan

`apply_tp_to_attention_only` (`halo/distributed/tensor_parallel/parallelize_attention.py`) walks the
model and shards each attention projection under its style (`shard_linear`, rank 0's values
distributed into DTensor placements):

| Module | Strategy | Notes |
|--------|----------|-------|
| `self_attn.{q,k,v}_proj` | `colwise` | per-head |
| `self_attn.{q_b,kv_b}_proj` | `colwise` | MLA: only the head-dim expansion shards |
| `self_attn.{o,out}_proj` | `rowwise` | the all-reduce point |
| `self_attn.sinks` | sliced (`shard_sinks_param`) | GptOss, one slice per head shard |
| per-head norms (`q_norm`/`k_norm`, LFM2 `q_layernorm`/`k_layernorm`) | replicated + grad all-reduce | see below |
| `embed_tokens` / `lm_head` | replicated | the plan never visits them: DTensor-sharding them faults cuBLAS under EP+TP |

Head divisibility is checked before sharding: `num_attention_heads % tp_size == 0` always, and
`num_key_value_heads % tp_size == 0` for standard GQA. The colwise split of Q/K/V ignores head
boundaries, so an indivisible count would split a head, and the guard raises instead. MLA models skip the
KV-head check, since they shard by query head and keep the KV compression replicated.

**Per-head norm gradients.** A norm applied after a colwise projection is a replicated `(head_dim,)`
parameter shared across heads. Since a colwise projection only returns this rank's heads, each
rank's gradient only covers its own heads, so the true gradient is the SUM over the TP group, not
the average a replica would get.

`apply_tp_to_attention_only` finds these norms structurally (any unplanned attention child with
trainable parameters, never a name list) and records their names through
`register_per_head_norm_params`. `_sync_tp_replicated_grads` then sums them once per optimizer step.
If a name is missing from that set, it is AVG-reduced as a plain replica and gets `1/tp_size` of its
true gradient.

MLA families are exempt because their `q_a`/`kv_a` norms sit before the colwise expansion, whose
input gradient is already summed over the TP group. The rope half of their `kv_a_proj_with_mqa`
output bypasses `kv_b_proj`, so a forward hook (`register_mla_rope_grad_reduction`) sums its
gradient over the TP group.

Halo does not use transformers' own `ReplicatedWithGradAllReduce`, because its forward pre-hook
registers a post-accumulate-grad hook that re-reduces whatever is in `.grad` on every backward. Under
gradient accumulation, each earlier micro-batch's contribution is then multiplied by `tp_size` again
per micro-step. On the HF-native `tp_plan="auto"` path, `retarget_hf_replicated_grad_hooks` removes
that pre-hook before the first forward and registers the norms for the same step-time SUM. It raises if
the plan asks for that reduction and no pre-hook is found, or if a forward already registered it.
`tests/gpu/parallelism/tp/test_tp_attention_norm_grad.py` (attention-only TP) and
`tests/cpu/parallelism/test_tp_hf_norm_grad_accumulation.py` (the HF-native plan) guard this.

MoE layers are never in this plan. In EP+TP the experts belong to EP, and in pure-TP MoE they stay
replicated.

### Identical-input requirement

Every TP rank must call `model.forward` with identical `input_ids` and `attention_mask` shapes and
values, because the column- and row-parallel collectives assume each rank computes a partial result for
the same hidden states. Mismatched inputs do not raise an error. If the shapes differ, the job stops at
the first all-reduce of the forward until the NCCL watchdog ends it (visible in py-spy as ranks stuck
at different sub-modules of one forward). If the shapes match, every all-reduce completes and sums
partial results of different inputs, so the run is wrong with no error.

This affects trainers that pull per-rank data from an external service.
`DistributedOnlineGRPOTrainer` overrides `_generate_single_turn` to broadcast the vLLM rollout tuple
from the TP-group leader. If you have a custom trainer, add an `assert_rank_uniform` call
(`halo.runtime.consensus`) at the tensor you suspect. Pass `tuple(t.shape)` to compare a shape, and
`strict=True` to raise instead of warn. Halo does not call it anywhere itself.

Qwen3.5/3.6 MoE is the one TP-capable family that runs fla ahead of a router, and there identical inputs do
not produce identical activations. Its GatedDeltaNet layers run whole on every TP rank, on fla kernels each
rank tunes for itself, and two configs can round an output differently in the last bit
([Expert Tensor Parallelism → Limitations](expert-tensor-parallelism.md#limitations) says when). A router
near a tie would then send a token to different experts on one partner, and the next sharded attention would
sum heads computed from the two versions of that token. Both MoE TP loads, pure TP and EP+TP, therefore end
with `install_moe_input_agreement`. Every MoE block, an EP layer or HF's block, and any router an EP layer
names beside it, then takes the TP group's first rank's copy of its input before its router reads it
(`AgreeAcrossGroup`, a broadcast in forward and the identity in backward). This happens in every forward,
including a checkpoint's recompute and the no-grad passes. Every partner then picks the same experts for
every token, and the partners' residual streams differ only by rounding. Each MoE layer broadcasts one
`[tokens, hidden]` tensor per forward. On B300, this cost Qwen3.5-35B-A3B at EP2 x TP2, a full fine-tune on
four GPUs, about 2.3% of a step (459.6 ms with it and 449.1 ms without, the means of three runs a side after
a warm-up).

A config can keep its expert count and still build a dense MLP in every layer (Qwen3 MoE with
`decoder_sparse_step` past the depth, Mistral 4 with `first_k_dense_replace` at the depth). It still
takes the pure-TP MoE load, routes nothing and gets no hook. A model with MoE blocks (`is_moe_block`:
experts held at a spelling a family spec declares) none of which the EP roster claims is refused at load.

## Local-shard linears

Every TP linear, in either mechanism, computes `F.linear` on its local shards (`weight.to_local()`),
with explicit c10d collectives before and after, rather than dispatching through DTensor. DTensor
costs about ten dispatches per linear and copies the activation inside every functional all-reduce
(`halo/distributed/tensor_parallel/local_linears.py`). The parameters remain DTensors in the same
placements, so FSDP2, checkpoints, export, the optimizer, the clip and the weight sync all see the
same layout. Each style runs the collectives its DTensor redistributes would have run, on the same
values and group:

| Style | Weight / bias | Forward | Backward |
|---|---|---|---|
| `colwise` | `Shard(0)` / `Shard(0)` | local output shard | input gradient SUM |
| `colwise_gather_output` | `Shard(0)` / `Shard(0)` | output all-gathered on the last dim | this rank's gradient slice; input gradient SUM |
| `rowwise` | `Shard(1)` / replicated | in-place output SUM, then the bias | identity |
| `rowwise_split_input` | `Shard(1)` / replicated | this rank's input slice; in-place output SUM, then the bias | input gradient all-gathered |

When the HF-native load finishes, `finish_hf_tp_load` calls `install_planned_local_forwards` to install
this forward on every planned `nn.Linear`. The selective plan shards and installs it in one step.
`apply_lowp_compute` re-installs it around the dense MLP projections `lowp_precision` retypes, so their
fake-quant matmul runs on the local shards. Embeddings (`embedding_rowwise`), the MoE and activation
styles, and a Linear subclass with a forward of its own keep transformers' forward. A projection called
outside its FSDP unit's forward, with FSDP2's `(dp, tp)` shard still registered, raises rather than
computing part of its output.

The results are bit-identical to DTensor dispatch, except for the biased `o_proj` in GPT-OSS, which
differs in the last bit. A rowwise bias is added once after the SUM, in the matmul's dtype, while
DTensor added `bias / tp_size` to each rank's partial. `tests/cpu/parallelism/test_tp_local_linears.py`
covers every TP family of the tiny roster at TP 2, and both plans under FSDP2 at dp 2 × tp 2 and under
activation checkpointing.

Compared with DTensor dispatch on 8× B300 at sequence length 4096 (Halo 1.2.0, three rounds), Qwen3-8B
TP2 is 57.5% faster with a bitwise-identical step-1 loss, and gpt-oss-20b ep8 × tp2 is 11.0% faster.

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

TP with data parallelism uses a 2D `(dp, tp)` mesh, with TP within a node and FSDP2 across replicas. DTensor
gradients cannot be reduced with plain `dist.all_reduce` or DDP, but FSDP2's `fully_shard` understands DTensor
semantics. The loader builds the mesh and attaches it to the model, and the trainer wraps over the DP dimension with
`apply_fsdp2_for_tp` (`halo/distributed/fsdp.py`), reusing that mesh. EP+TP uses the same entry point, passing its EP
modules as `ignored_params`. Pure TP (DP=1) skips FSDP. TP ranks share one batch, so each TP group is one replica,
and raising `tp_size` divides the number of replicas
([GPU Training Theory → Tensor parallelism](../reference/gpu-training-theory.md#tensor-parallelism)).

## Gradient sync and the grad norm

A TP run has four kinds of parameter, each needing a different reduction. Getting the kind wrong
does not raise: the loss stays finite, but the objective changes.

| Kind | Produced by | Grad sync | Grad-norm bucket |
|---|---|---|---|
| DTensor shard | either mechanism — HF's `tp_plan` styles, selective attention TP | DTensor / FSDP2 | summed over the axes its mesh names |
| **Plain slice** | hand-sliced GptOss `sinks` (`register_hand_sliced`) | none — the slices are already disjoint | summed over the TP group |
| Replica | `embed_tokens`/`lm_head` under selective TP, router, norms outside attention | `_sync_tp_replicated_grads` averages over the TP group (the local `dp` shards once FSDP2 wraps them — TP siblings hold the same shard) | counted once, no TP reduce |
| Per-head attention norm | a norm after a colwise projection (`q_norm`/`k_norm`) | `_sync_tp_replicated_grads` **sums** over the TP group | counted once, no TP reduce |

A plain slice is indistinguishable from a replica by tensor type, and once FSDP2 wraps the run for
DP they are both 1-D `dp` DTensors, so the mesh cannot tell them apart either.

`_tp_sharded_plain_param_ids()` (`halo/trainers/parallelism/grad_sync.py`) is where the two are told apart. It reads the
hand-sliced registry (`hand_sliced_suffixes`), which `register_hand_sliced` fills in with each suffix and its shard dim
when a param is sliced by hand. Both `_sync_tp_replicated_grads` and `_sharded_grad_bucket` key off it. Everything a TP
plan shards is a DTensor whose gradient reduces itself, so the plan contributes no entries here.

A slice classified as a replica breaks two things. The TP-group average mixes another rank's heads
into every slice's gradient, and the norm counts only the local slice, so the global norm depends on
the rank and TP peers clip the same parameter by different coefficients.
`tests/gpu/parallelism/tp/test_tp_correctness.py` and `test_tp_dp_correctness.py` guard against
this, both comparing against an unsharded single-GPU grad norm.

## EP+TP mode

EP+TP (`load_ep_tp_model`) shards attention with TP and distributes MoE experts with EP on the same
GPU groups. The router, `embed_tokens`/`lm_head` and norms stay replicated. `ep_size` must be a
multiple of `tp_size`, TP stays NVLink-local, and DP is `world_size / tp_size`. See
[Topology rules](README.md#topology-rules) for the full rules and
[Multi-Node Parallelism](multi-node.md#eptp-mode) for the example shapes and the gradient-sync
groups.

If only expert memory is the bottleneck in an MoE, shard the expert FFN with
[ETP](expert-tensor-parallelism.md) instead. Attention TP and expert TP are mutually exclusive.

**Numerics.** EP+TP in bf16 has a deterministic offset from an unsplit reference. TP changes the
reduction order in the attention layers that feed the router, so a few near-tied top-k expert picks
flip and the mass of whole experts shifts. Gradient scale and direction still match, and the cause
is bf16 reduction order, not a sync bug.

The offset measured 0.060 in loss on gpt-oss-20b (top-4-of-32, before 1.2.0), so the correctness
gate uses `TOL.router_pick_flip_loss_abs` (0.1, shared with the EP+ETP gate) instead of the generic
parallel-vs-baseline bound.

## Limitations

**Trainers.** No trainer rejects TP. The trainer-level gates reject unsupported knobs (LoRA outside dense SFT and
`load_best_model_at_end` below, online GRPO's `rollout_func`). See
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) for the matrix.

**Models.** There is no per-family "supports TP" flag. Selective TP shards exactly the attention classes in
`TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`), and if a
`tp_size > 1` run shards zero layers, it raises and names the model's attention classes. The
[unsupported families](#supported-models) are rejected this way. The check runs on a meta-device shell before
any weight is read (`reject_unsupported_structure`), and again when the plan is applied.

A run that shards some layers but not all (a hybrid stack, e.g. Qwen3.5/3.6 `GatedDeltaNet` or LFM-2
short-conv) only warns. The numerics are correct, but the layers that are not sharded keep a full
replica per rank, so per-rank memory falls by far less than `1/tp_size`.

The head-divisibility check from [the selective plan](#the-selective-tp-plan) also applies to the dense
HF-native `tp_plan="auto"` path: `reject_unsupported_model` runs `validate_tp_head_divisibility` on every
load path, off `config.json` before any weight is read. transformers doesn't check head counts itself, so
without this the run would fail on the first forward's reshape, after the entire checkpoint is already on
every rank.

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

TP requires an NVLink-bandwidth all-reduce after every layer, so it must stay **within a domain**.
Cross-node TP over InfiniBand would bottleneck every pass. Run TP within nodes and FSDP across
nodes. `nvlink_domain_size % tp_size == 0` is enforced at config time.

```bash
# Each node (set --node_rank per node)
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    scripts/training/sft.py <config>.yaml --tensor_parallel_size=4
```

The NCCL watchdog (`DIST_NCCL_TIMEOUT_MINUTES`) covers the TP mesh too
([Launch Recipes → Environment variables](launch-recipes.md#environment-variables)).

## Checkpoint saving

`save_tp_checkpoint` (`halo/checkpoint/parallel/save.py`) is the ladder's TP rung, and it always
gathers. All TP ranks reconstruct the full tensors, and a single save rank writes a standard HF
checkpoint, run through `normalize_gathered_state_dict` (hub expert layout, save dtype) like the
FSDP2 and CP writers. There is no per-rank TP save. The write is streamed through
`stream_gathered_checkpoint`, so the save rank's host RAM is bounded by one chunk plus the shards it
is filling and writing ([Checkpoints](../reference/checkpoints.md)).

`chunked_saveable_tensors` reconstructs every sharded parameter of either mechanism with
`DTensor.full_tensor()`, and `gather_hand_sliced_params` (`halo/checkpoint/parallel/writing.py`)
all-gathers the hand-sliced GptOss `sinks` after it. Both are collective: every TP-mesh rank must
call them, or the gather hangs.

On resume, every TP shape loads the trained weights at construction (Path B), including the configured
FP32 masters ([Load precision](../models/README.md#load-precision)). TP+DP refuses any other reload,
because FSDP2 over TP stacks a strided `dp` shard on the `tp` shard, a 2-D placement `distribute_tensor`
does not invert for packed projections
([Checkpoints](../reference/checkpoints.md#resume-by-parallelism-mode)).

## Troubleshooting

- If you see "tp_plan and device_map are mutually exclusive", it means `device_map` is set. Remove
  it.
- Quiet non-main ranks are expected: transformers drops to ERROR off the main rank, and the script
  logger follows `log_level_replica`.
- If you see a DTensor `all_reduce` error under DDP, DDP has encountered TP's DTensors, which it cannot
  reduce. Use FSDP2 instead.
- If you hit an OOM under TP with FSDP2, use gradient checkpointing.
