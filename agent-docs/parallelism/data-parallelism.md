# Data Parallelism

For `torchrun` multi-GPU training, gradient synchronization is handled by PyTorch FSDP2 (`fully_shard`).
`DistributedTrainerMixin` applies it for you, based on the active parallelism mode. You can also use
`accelerate launch` with a pre-built config for FSDP v2 or plain DDP, as long as the run uses none of
EP/CP/TP/ETP/PP.

Whether the model is wrapped depends on the **wrap width** that the mode passes. For plain DP, CP and EP
that is the rank block, and under deferred DP it is the EP group. Only TP passes the mesh's DP dimension
(`data_parallel_size`). A CP run is therefore wrapped over the whole rank block even at
`data_parallel_size == 1`, while a single GPU and pure TP skip the wrap.

QLoRA does not use FSDP2. All of its floating-point parameters start from rank 0's copy, and its
trainable gradients are averaged in one bucketed all-reduce sweep per optimizer step
(`HALO_GRAD_BUCKET_MB`, [Configuration](../reference/configuration-reference.md#environment-variables)).

## Two launchers

The `torchrun` launcher uses FSDP2 exclusively. It is the only way to run EP, CP, TP, ETP or PP, because the
mixin is what coordinates FSDP2 with the gradient hooks of each of those modes. See
[How the mixin manages FSDP](#how-the-mixin-manages-fsdp) for more.

`accelerate launch` is for regular multi-GPU training with FSDP or DDP that doesn't use EP, CP, TP, ETP or PP.
In that case the two launchers produce equivalent results. `accelerate launch` reads an accelerate config YAML
that can use FSDP or DDP. Any EP, CP, TP, ETP or PP configuration raises under `accelerate launch`
(`reject_custom_parallelism_under_accelerate`).

Dense models are fine with `accelerate launch`, with either FSDP or DDP, even with the default
`use_grouped_gemm: true`, because the grouped-GEMM EP layers only come into play for MoE models.

An **MoE** model with `use_grouped_gemm: true` is rejected at load under any `accelerate launch`. The EP
layers require the mixin-managed FSDP2 path. Either launch with `torchrun` or set `use_grouped_gemm: false`
and train the MoE model with accelerate.

## FSDP2 strategy by mode

The mixin applies `fully_shard` (`reshard_after_forward=False` by default, configurable via
`ParallelismConfig.fsdp_reshard_after_forward`) wherever the mode leaves a DP dimension to shard
over. What gets sharded depends on the mode:

| Mode | What's sharded | Note |
|------|----------------|------|
| No parallelism / CP | All params | CP attention coordinates the sequence split independently |
| EP / ETP / EP+CP / EP+TP | Non-EP params only | EP modules (router + experts) are excluded from FSDP via `ignored_params`. With one EP group, the router syncs through the EP layer's own post-accumulation grad hooks (`halo/distributed/expert_parallel/moe_layer/grad_sync.py`) and the experts through one post-backward sweep. At `num_ep_groups > 1`, single-node shapes included, that sweep takes the router too. **Multi-group EP across nodes** (`is_deferred_dp`) additionally shards non-EP params over the EP group. An `ep_size==1` MoE stays on plain world-wide FSDP. See [Multi-Node → deferred cross-replica sync](multi-node.md#deferred-cross-replica-sync) |
| TP (DP > 1) | Per [shard group](#shard-groups), 2D `(dp, tp)` mesh | DTensor-compatible grad sync across the DP dim |
| TP (DP == 1, pure TP) | None | Nothing to sync across DP |
| PP (alone, or with EP / pure ETP) | The stage's params, over its rank block | As the rows above, scoped to the stage; the schedule reduces once per optimizer step ([PP + EP](pipeline-parallelism.md#pp--ep-moe)) |
| Single GPU | None | — |

With plain FSDP2 and DDP, every GPU loads the whole model before it is wrapped, regardless of
`fsdp_reshard_after_forward`. A dense model therefore has to fit on one GPU at its load dtype. If it is
too large for that, TP can shard it as it loads through the HF-native `tp_plan` load
([Tensor Parallelism](tensor-parallelism.md)), and across NVLink domains PP has a stage loader that reads
only the layers of each stage ([Pipeline Parallelism → Loading](pipeline-parallelism.md#loading)).

Frozen parameters can also be left out of the wrap. The plain-DP, CP, EP and EP+TP wraps exclude those
whose dtype no trainable parameter shares (a base under differently typed adapters). The exclusion works
one parameter at a time, which keeps a trainable child of the same module in its shard group
(`_fsdp_excluded_params` in `halo/trainers/parallelism/mode_setup.py`).

If a trainable parameter is in no group, it has no reduce-scatter. This can only happen in an EP layer,
where the layer's hooks or the deferred sweep have to average the parameter instead. If neither does,
trainer construction raises on every rank rather than letting it drift across DP ranks
(`reject_unsynced_trainable_params`).

FSDP2 requires all the parameters in the same shard group to have the same original dtype, and it
asserts this at the first forward.

A decoder layer's trainable parameters have mixed dtypes when `fp32_router` keeps the router in fp32 at
`ep_group_size == 1` under `fsdp_shard_ep1_experts`, or when a `modules_to_save` copy of the router sits
next to bf16 adapters. In such a layer, the wrap first shards the smallest submodule that holds each set
of the other dtype as a nested group.

The forward pre-hook of the decoder layer also unshards these nested groups, because the EP layers in
LFM2, DeepSeek-V4 and Inkling, and GPT-OSS under `bias_update`, read the router's weight without calling
the router. The root post-backward callback of FSDP2 then reduces the gradient of the nested group.

If a module itself has trainable parameters of two different dtypes, it cannot be split and the wrap
raises. If all the trainable parameters in a layer have the same dtype, no extra group is created.

On gpt-oss-20b with `ep_size: 1`, the fp32 router runs at 10,647 tok/s/GPU against 10,883 for bf16, at the
same 104 GiB peak (2× B300, sequence length 4096, batch 1, Halo 1.1.0 or earlier). With the router in fp32 and
the experts replicated (`fsdp_shard_ep1_experts: false`, which keeps the router out of FSDP2), the same run
set gave 8,770–9,060 at 153 GiB.

FSDP2 shards parameters, gradients and optimizer states across the DP ranks, so the optimizer state per rank
takes about `dp_size` times less memory than in DDP, which replicates all of it on each rank.

The setup code lives in `halo/distributed/fsdp.py`. `IdentityParamSet` is used for `ignored_params` because it
tests membership by `id()`. A plain set would call `__eq__` on the tensors at a hash collision, and this
raises when EP's fused 3D expert weights are compared against standard 2D weights.

### Shard groups

The unit of sharding under ZeRO-2, which is the default, is a shard group of two consecutive decoder layers
(`LAYERS_PER_UNIT`, `halo/distributed/fsdp.py`). The module that embeds the input ids has a group of its own,
and so does the root. A unit all-gathers its parameters in one collective and reduce-scatters its gradients in
another. Compared with one-layer groups, that is half the collectives, copy launches and FSDP2 hook calls, and
every group adds this host work to a host-bound step.

A unit closes early when the layers run out, for example at the end of a pipeline stage with an odd number of
layers. The other reason to close early is a next layer whose trainable dtype, outside of its nested groups,
is different from that of the unit.

You can resume a run at a different unit size, and you can even switch between ZeRO-2 and ZeRO-3 that way.
FSDP2 shards each parameter separately, so the unit size does not change the state-dict keys, shapes and
placements, the saved weights and optimizer shards, or the weight sync.

Measured on 8× B300 at sequence length 4096, with Halo 1.2.0 and three rounds, the throughput change of units
of two against one-layer groups is gpt-oss-20b ep1 +11.3%, Qwen3-8B CP2 +8.2%, gpt-oss-20b ep4 × etp2 +3.2%,
Qwen3-8B TP2 +2.1%, gpt-oss-20b ep2 +1.4%, Qwen3-8B FSDP2 +0.8%, gpt-oss-20b ep8 −0.5%.

Regardless of unit size, ZeRO-2 keeps every layer's parameters gathered from its forward to its backward, so
the memory that a unit adds is gradient memory. Until the backward of its first layer is done, a unit has to
hold the unreduced gradients and the gathered parameters of its later layer. A one-layer group would have
already reduced and freed those. The unit also has to hold a reduce-scatter buffer, in the reduce dtype, that
spans both layers. At sequence length 4096 this adds 0.36 GiB on Qwen3-8B FSDP2 and 1.54 GiB on gpt-oss-20b
ep1, which is about the size of one decoder layer of bf16 weights.

Under ZeRO-3 (`fsdp_reshard_after_forward: true`), a group stays at one decoder layer. FSDP2 keeps the running
group and the one it is prefetching, so using units of two would mean four gathered layers at the peak of the
backward rather than two. That would give up the memory that ZeRO-3 is chosen to save.

At either end of the unit, the wrap replaces torch's hooks with its own (`_install_unit_hooks`,
`halo/distributed/fsdp.py`). The first layer's pre-forward and the last layer's post-forward bracket the
unit's forward, and each later layer casts its inputs as if it were a group of its own. A recompute runs none
of these hooks, because transformers' `GradientCheckpointingLayer` checkpoints `forward`, which is inside
them.

It is different if the decoder loop checkpoints the layer's `__call__`, as Bailing/Ling remote code does,
because the hooks then run in the recompute. A per-layer reentrant checkpoint recomputes the unit's last layer
first. torch's hooks would start the group there, and they would reduce and reshard the unit before its other
layers run their backward. The unit hooks avoid this by registering the post-backward hook in the first
layer's recompute, which a reentrant forward under `no_grad` could not do. Each later layer of the unit
re-gathers whatever was freed by a reshard after the forward.

Like a one-layer group, a unit reduces from its post-backward hook inside the backward. The checkpoint
placement does not change this, and neither does having checkpointing off, non-reentrant or reentrant, on
every layer or every `every_n_layers`. `tests/cpu/parallelism/test_fsdp2_layer_units.py` verifies that unit
sizes 2 and 3 give the same bits as one-layer groups across these shapes and both placements. It tests several
forwards per backward, both ZeRO modes, LoRA, ep1 EP layers, a pipeline stage, HSDP and TP, and it pins the
FSDP2 members the hooks drive.

With the `__call__` placement, if some layers are checkpointed and there are several forwards per backward, a
unit matches one-layer groups only up to rounding. A one-layer group folds the gradients of the later forwards
into a single reduce after the backward, while a unit reduces the gradients of each forward inside it. Both
add the same sum, but in a different order.

The group that holds `embed_tokens` has to be one whose `__call__` runs before the lookup, because
`fully_shard` unshards a group from a forward pre-hook. On a multimodal wrapper, that means the composite
`model.model`, which builds `inputs_embeds` itself and then passes them into the decoder backbone below it
(`input_embedding_backbone`, `halo/models/introspection/module_tree.py`).

Llama 4 has a composite with no `.model` that holds `language_model` itself, and such a composite embeds at
its root. The embedding is then in the group of the wrap's root, which is the module whose `__call__` a
wrapper above the composite cannot bypass.

The wrap takes `model.model`, whatever the text stack is called, as long as the layer backbone sits under it.

The probe reads the plain transformers tree under all the wrappers, because a `PeftModel` forwards attributes
to the head module, and the adapter's tuner bypasses the head module's `__call__`. The CP wrapper's `.model`
is the head module too.

A tied embedding is reserved for the root group, and does not depend on any of this. An untied embedding does.
A model has an untied embedding if it has a classification head (no `lm_head`), a `modules_to_save` copy of
the embedding, or a second embedding table (Gemma 4's per-layer inputs).

Some parameters in the embedding and root groups of a composite are reached only by image or audio rows. A rank that is missing one of those inputs would enter the reduce-scatter with a shorter list of parameters than its peers. To handle this, before reducing, those groups agree which parameters any rank holds a gradient for and zero-fill the gradients that are missing (`_agree_unsharded_grad_presence`). If no rank reached a parameter, it is left with `grad is None`. The agreement costs one small all-reduce per group per backward, or two under HSDP.

With this, mixed image and text rows train under `torchrun` without `freeze_vision_tower`, and Gemma 4 12B's `embed_audio` reduces beside a text rank.

Two setups cannot pair those reductions. If you use either one with a data-parallel size above 1, the training forward raises on a batch that is missing an input that your training data has and that goes to a trainable media module (`_refuse_a_batch_holding_no_image` in `halo/entrypoints/data_setup.py`). Otherwise the step would hang until the collective times out.

For vision that input is `pixel_values`, and for audio it is `input_features` together with `input_features_mask`. You do not need to provide audio input for an image-only run, even if the audio projector is trainable.

- Accelerate-managed FSDP2 takes no such wrap. Launch with `torchrun`.
- With gradient checkpointing off, a frozen input embedding next to a trainable tower does not pair when a decoder layer trains too, or under ZeRO-3 (`unfreeze_layers_patterns` matching the tower but not the embedding). A text row's first trained layer has no gradient-carrying input, so that layer's group is reduced in order on an image rank but at the end of the backward on a text rank. On an image rank alone, under ZeRO-3, the tower's group also re-gathers at its backward. If you turn on gradient checkpointing, the input-grad hook gives the embedding's output a gradient on every row, and the same setup pairs. Either train the embedding or turn on gradient checkpointing.

You can also run both setups with `freeze_vision_tower: true`, or with batches that carry every required input on every rank. A tower next to a trained head works at ZeRO-2 as long as no decoder layer trains, because only end-of-backward groups are reduced then. If you train a tower on its own, rows that do not reach it leave the loss without a gradient, and autograd raises in the backward.

An adapter run is refused in the same way, because its embedding is frozen unless you train it with `modules_to_save`. The hook on the model below the adapters cannot tell that this is an adapter run, so `run_trainer` carries the hook onto the `PeftModel` that the loop calls (`carry_image_refusal_above_adapters`). The hook fires there first, and its message names the parameter that the adapter reached. `freeze_vision_tower` is refused in an adapter run, so keep the tower out of `lora_target_modules` or use one of the remedies above.

With checkpointing on, the reduces from those adapters pair up, and a tower block gets the same gradient under reentrant checkpointing as under non-reentrant ([Tower blocks under reentrant checkpointing](#tower-blocks-under-reentrant-checkpointing)).

Two setups raise instead of wrapping:

- Parameters on multiple devices, for example `device_map="auto"` under `torchrun`, on both the DP
  and TP paths. Use `device_map=None` (or `load_distributed_model()`).

    The check cannot skip the wrap instead of raising. It is rank-local, but the mesh construction
    that comes after it is collective, so a rank that bailed out would hang its peers and train
    unsharded without any gradient sync.

- A generative decoder with a layer list that the backbone probe cannot reach. The probe looks for
  `.layers`, `.h` or `.layer` (`DECODER_LAYER_LIST_ATTRS`). The message tells you the class name, and
  for a decoder you fix this by adding its spelling to `DECODER_LAYER_LIST_ATTRS` in
  `halo/models/introspection/module_tree.py`.

    If it were wrapped anyway, you would get a single root shard group that is all-gathered for the
    whole forward. The run would report that it wrapped successfully, but the per-rank memory
    ceiling that FSDP2 exists to remove would still be there.

    A SentenceTransformer or a BERT-family classification backbone carries no such list by
    construction. Models like these are still wrapped at the root.

## ZeRO-2 vs ZeRO-3 (`reshard_after_forward`)

`fsdp_reshard_after_forward` controls how FSDP2 keeps parameters between forward and backward. Both
modes shard gradients and optimizer states across the DP ranks.

- `false` is the default, and it is analogous to ZeRO-2 (SHARD_GRAD_OP). The backward does not have to gather the parameters again, because they are kept gathered after the forward. That is faster, but uses more memory at its peak.
- `true` is analogous to ZeRO-3 (FULL_SHARD). It lowers peak memory by resharding the parameters after the forward and re-gathering them in the backward, and that costs an extra all-gather per layer. Each decoder layer is also its own [shard group](#shard-groups).

You can set it with `--fsdp_reshard_after_forward`. It is only allowed if the backward re-gather is a
plain all-gather, which is the case for pure DP, for CP, for TP with `data_parallel_size==1`, and for
a MoE with `ep_group_size==1` (in the last case, EP is a no-op, so it issues no collectives and the
re-gather cannot race anything).

`ParallelismConfig` rejects it when `has_ep_group` is true (`ep_group_size>1`), because the re-gather
can race the DeepEP combine (in the case of real EP), or the Expert-TP reduce (in the case of pure
ETP). It also rejects TP with `data_parallel_size>1`, because a plain all-gather on TP-sharded DTensor
parameters has no registered sharding strategy. In that case, use activation checkpointing to reduce
peak memory.

You can also keep parameters unsharded between the microsteps of a gradient-accumulation window by
setting `fsdp_reshard_after_backward: false` (torch `set_reshard_after_backward`). Without this, even
with SHARD_GRAD_OP, after each module's backward FSDP2 reshards it and re-all-gathers it for the next
microstep's forward. You pay a full parameter re-gather on each accumulation microstep, even though the
weights don't change in between.

On NVLink, turning these re-gathers off gives you about 4–10% higher throughput (Halo 1.1.0 or earlier).
On 8× B300, dense Qwen3-8B SFT is 3.7% faster with `false` in one setup (packed `sft.py`, batch 2,
`gradient_accumulation_steps: 8`) and 9.7% faster in another (4k tokens, batch 1, accumulation 8).
gpt-oss-20b EP8 is 3.6% faster. The measured peak does not change, because with the default ZeRO-2 wrap
(`reshard_after_forward=False`), the parameters are already unsharded during each forward and backward.

If your trainer's NCCL is running over TCP sockets (the no-fabric compose recipe, `NCCL_NET=Socket`), one
re-gather takes about 15 s at gpt-oss-20b scale. At `gradient_accumulation_steps: 24`, that is about 6
minutes of each optimizer step.

The last backward in the window still reshards, because the trainer arms the flag for each microstep from
`accelerator.sync_gradients` (see `_set_window_end` in `halo/trainers/parallelism/grad_sync.py`). You get
one re-gather per optimizer step instead of one per microstep. The savings grow with
`gradient_accumulation_steps`, and are 0 when it is 1.

The last reshard is mandatory too. FSDP2's `post_backward` hook clears the `.grad` of the unsharded
parameters before it reduce-scatters onto the sharded DTensors. If a module were left unsharded,
`model.parameters()` would give you tensors that have no `.grad`, and these are not the tensors that the
optimizer captured. The grad norm would be 0 and no clipping would happen. Calling `unshard()` would also
have no effect on this module, so the optimizer's update would never reach the next forward pass.

`fsdp_reshard_after_backward: false` keeps the parameters in one unsharded copy per GPU, in the FSDP
parameter dtype. The copy is kept between the microsteps of a window, and is freed at the last backward
of the window. Peak memory doesn't change under ZeRO-2, because each forward and backward already holds
that copy.

The flag only applies on the plain-DP, CP and EP torchrun paths. It contradicts
`fsdp_reshard_after_forward: true`, and is rejected if you set both. It is also rejected under TP, and
under PP, whose schedule already pins each stage unsharded.

### Deferred gradient reduce (`fsdp_defer_grad_sync`)

By default, FSDP2 reduce-scatters each module's gradients after every microstep's backward, and HSDP
adds the cross-domain all-reduce. One window therefore does `gradient_accumulation_steps` full-gradient
reductions. With `fsdp_defer_grad_sync: true` it does one. The reduce is disabled for microsteps 1..n-1
using torch's `set_requires_gradient_sync`, which is toggled from `accelerator.sync_gradients`
alongside the reshard after the backward. Autograd accumulates the unsharded gradients locally in the
meantime, and the last backward of the window reduces them.

The sum is the same but is added in a different order, with the microsteps before the ranks, so bf16
runs match the default up to rounding. The rows of
`tests/gpu/trainers/sft/test_sft_fsdp_defer_grad_sync.py` cover DP, HSDP, TP+DP, CP+DP and MoE (ep1,
EP, multi-group EP). On all of them, the per-step loss stays within about 4e-4 of the default, and the
final weights within about 2% of how much they moved. For comparison, DP and HSDP are both correct, and
their losses on the same data are 1.2e-3 apart.

The table gives tok/s/GPU and peak allocated memory in GiB for packed `sft.py` on B300 (4k tokens,
batch 2, gradient checkpointing, Halo 1.1.0 or earlier). Each row is the mean of 3 runs unless noted,
apart from the two `gradient_accumulation_steps: 4` rows on one 8-GPU node. Those are single runs from
a separate run set, whose tok/s values the trainer logs to four significant figures:

| Run | GA | default | `fsdp_defer_grad_sync` | + `fsdp_reshard_after_backward: false` | peak allocated |
|---|---|---|---|---|---|
| Qwen3-8B, 8 GPUs, NVLink | 4 | 15,670 | 16,460 (+5.0%) | 17,130 (+9.3%) | 32.6 → 45.9 |
| Qwen3-8B, 8 GPUs, NVLink | 8 | 16,458 | 16,985 (+3.2%) | 17,673 (+7.4%) | 32.6 → 46.0 |
| Qwen3-8B, 2 nodes × 2 GPUs, EFA | 4 | 14,794 | 16,107 (+8.9%) | — | 40.2 → 51.7 |
| same, `use_hsdp` (1 run) | 4 | 14,945 | 16,910 (+13.1%) | — | 55.5 → 63.1 |
| same, NCCL on TCP sockets (1 run) | 4 | 2,024 | 3,084 (+52%) | — | 40.2 → 51.7 |
| Qwen3-30B-A3B, `ep_size: 1`, 8 GPUs, NVLink | 4 | 12,100 | 13,600 (+12.4%) | — | 95.3 → 145.0 |

Over NVLink, this gains you a few percent, because the dense reduce-scatters are mostly overlapped by the
backward already. You gain more when the fabric is more expensive, or when there are more gradient bytes per
token, as in an `ep_size==1` MoE that reduces every expert for 3B active parameters. The flag pairs with
`fsdp_reshard_after_backward: false`, which removes the matching all-gathers that happen every microstep. The
spread between the three runs is within 2.4% of the mean (1.3% on one node).

The flag holds one unsharded gradient copy per GPU for the duration of the window, in the reduce dtype. That
is 2 bytes per parameter, or 4 when the reduce is in fp32 (`fp32_grad_reduce`, `fp32_non_ep_params` or
`bf16: false`), because FSDP2 upcasts the accumulator. Since the default already holds the sharded gradient,
the peak goes up by (1 − 1/shard width) of that copy at equal dtypes. In the table, that is 7/8 of the bf16
gradient on 8 GPUs, 3/4 on 2 × 2, and 1/2 under `use_hsdp`, where the shard width is the 2-GPU node.

With `ep_size==1` and an MoE model, the experts are managed by FSDP2, so the copy covers all of them.
With `ep_size>1`, the experts are FSDP-ignored, so the copy only covers the non-expert parameters.

The flag saves nothing with `gradient_accumulation_steps: 1`. It is useful when the reduction is a
visible share of the step, such as when you have a large DP width, a slow inter-node fabric, or small
microbatches. You also need enough memory on your GPUs to hold the copy.

The hooks that EP uses to reduce the router gradient during the backward are gated on the same
`sync_gradients` value. The deferred EP sweep, the TP replicated-gradient sweep and the gradient clip
all happen after the last backward in the window, so they see the same reduced gradients as they would
without this flag.

This flag is rejected under PP, because the PP schedule already reduces the gradients once per step. It
is also rejected under TP if `data_parallel_size==1`, because there is no FSDP2 wrap to defer.

The flag is rejected under QLoRA, because there is no FSDP2 wrap there either, and its sweep already
runs once per step. It is also rejected with `fsdp_reshard_after_forward: true`, because the unsharded
gradient that is held is the thing that ZeRO-3 exists to shard.

With `accelerate launch` this flag is ignored, and a warning is logged, because accelerate already uses
`no_sync` to skip the reduction on non-final microsteps.

### EP1 expert sharding

At `ep_group_size==1` (`ep_size==1` and `expert_tp_size==1`), the MoE experts are replicated and the DeepEP dispatch is a no-op. By default (`fsdp_shard_ep1_experts: true`), FSDP shards the experts, and its reduce-scatter is their only gradient sync. The gradients are equivalent, and the memory freed scales with DP. On gpt-oss-20b at batch 1 and 4, this runs faster than replicated experts ([Throughput Benchmarks](../optimization/throughput-benchmarks.md#ep-only-batch-scaling)).

Set it to `false` to keep a full replicated copy on every DP rank, with the EP modules as FSDP `ignored_params`. `fp32_non_ep_params`, `fp32_experts` and [`moe_backend: mok`](expert-parallelism.md#mixture-of-kittens-backend) require this at ep1. If you leave it at `true`, `fp32_non_ep_params` raises on a MoE, `fp32_experts` is skipped with a warning, and `moe_backend: mok` is refused at config time. The flag has no effect when `ep_group_size>1`.

The wrap broadcasts the replicated copies, the router and native expert LoRA adapters included, from DP rank 0, so adapters that each rank drew from its own RNG stream start identical.

Setting this to `false` raises at config time if you are using TP or CP, because the setup paths for
those unconditionally FSDP-shard ep1 experts. It is only honored on the pure-DP path.

The two flags together make up the EP1 sharding matrix (MoE, `ep_group_size==1`):

| `fsdp_shard_ep1_experts` | `fsdp_reshard_after_forward` | experts | non-expert params |
|---|---|---|---|
| `true` (default) | `false` (default) | ZeRO-2 (sharded) | ZeRO-2 |
| `true` | `true` | ZeRO-3 | ZeRO-3 |
| `false` | `false` | replicated | ZeRO-2 |
| `false` | `true` | replicated | ZeRO-3 |

You can use all four cells for SFT and for online or async GRPO. The GPU test rows cover the first three.

When `ep_group_size==1`, the MoE is still EP-wrapped (using the grouped-GEMM path), but `has_ep_group` is
`False`. So the GRPO weight-sync gather goes by the model's live EP layers when it reshapes the EP experts,
not by `has_ep_group`.

The layer's `gather_expert_state_dict` materializes the FSDP-sharded experts (using `materialize_dtensor`)
before reshaping them to the hub checkpoint layout that the rollout engine loads. Without this, the experts
would arrive in the EP-internal layout, which the server rejects, and the weight-sync NCCL broadcast would
hang.

## HSDP (Hybrid Sharded Data Parallel)

Halo's default DP path is 1D full-shard, which works on multi-node. HSDP is a bandwidth optimization
for it. 1D full-shard spreads the non-expert parameters across all the DP ranks, so in a multi-node job
the all-gather and reduce-scatter of every shard group cross the inter-node fabric, and that is an
order of magnitude slower than NVLink
([link rates per GPU](../reference/gpu-training-theory.md#the-wires)).

HSDP shards within each NVLink domain and **replicates** across domains, which keeps the
bandwidth-heavy collectives on NVLink. RDMA only carries the all-reduce of each rank's gradient shard
across the replicas. That all-reduce happens once per shard group in every backward, or only in the
last backward of a window if you set
[`fsdp_defer_grad_sync`](#deferred-gradient-reduce-fsdp_defer_grad_sync).

To use HSDP, pass `--use_hsdp`. There is no knob for the shard size, because the layout is derived from the
topology. The shard width is `nvlink_domain_size` and the replica count is `num_nvlink_domains`.

Halo applies FSDP2 over the 2D `(dp_replicate, dp_shard)` mesh that `build_dp_mesh` builds
(`halo/distributed/mesh.py`), through `apply_fsdp2_for_dp()`. The gradient norm sums the shard norms over the
`dp_shard` sub-group only.

The wrap gives every replica the first replica's shard of every parameter in FSDP2's shard groups, including
frozen ones. It also gives every replica DP rank 0's copy of every FSDP-ignored parameter, which is a whole
copy on every rank, because HSDP does not distribute experts.

FSDP2 would not do this by itself. Unlike DDP, it does not broadcast module state, and the replicas only share
the gradient average. Anything that came from a rank's own RNG stream (LoRA adapters, a resized vocabulary's
new rows, a fresh head) would then stay different on each replica for the whole run, and all the losses would
look normal.

- **Scope:** HSDP runs under pure DP and CP only. Every other mode rejects `use_hsdp` at config time
  (`halo/distributed/parallelism_rules.py`).

    TP and EP+TP shard on their own `(dp, tp)` mesh, and an Expert-TP run keeps its non-expert parameters on the EP path's 1-D FSDP. Multi-group EP already shards over the EP group, and a single global EP group must keep 1D FSDP so that its backward collectives have the same membership as the DeepEP combine.

- **Trade-off:** HSDP uses more memory than 1D full-shard, because you have one replica of the
  parameters per domain. Use it if you are limited by inter-node DP bandwidth and not by memory per
  GPU.
- **Checkpoint size:** each replica saves its own optimizer shards
  ([Checkpoints](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)).
- **Single domain:** HSDP is a no-op if you only have one domain. `is_hsdp` stays False and the mesh
  falls back to 1D.

```bash
# Multi-node pure-DP with HSDP: non-expert params shard within each node
# and replicate across nodes. Run on each node with its own NODE_RANK.
torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    scripts/training/sft.py config.yaml --use_hsdp=true
```

## Accelerate launch configs

Use these for standard multi-GPU without EP/CP/TP/ETP/PP. Only the FSDP v2 configs shard, and `multigpu_dp_config.yaml`
is plain DDP.

| Config file | Strategy | Use case |
|-------------|----------|----------|
| `fsdp2_gradop_config.yaml` | FSDP2, `reshard_after_forward=false` | **Recommended default** — same FSDP2 as the torchrun path; shards optimizer states + gradients |
| `fsdp2_full_config.yaml` | FSDP2, `reshard_after_forward=true` | Full param sharding (ZeRO-3) for lower steady-state memory, multi-node included; the model must still fit on one GPU at load ([above](#fsdp2-strategy-by-mode)) |
| `multigpu_dp_config.yaml` | DDP (`MULTI_GPU`) | Standard DDP, full replication, no memory savings. `mixed_precision: 'no'`; Halo's `bf16: true` still applies |

```bash
accelerate launch \
    --config_file launcher-configs/accelerate/fsdp2_gradop_config.yaml \
    scripts/training/sft.py \
    examples/sft/qwen3/qwen3-4b-ultrachat.yaml
```

The two FSDP v2 configs are set apart by `fsdp_reshard_after_forward`. The full config also sets
`fsdp_cpu_ram_efficient_loading: true`, but every rank still loads the full weights and buffers, so a frozen
reference or teacher computes the same before and after `accelerator.prepare`.

The flag matters when a tensor is not in the checkpoint, for example a classification or reward head on a base
checkpoint. In that case transformers leaves the missing tensor on the meta device on every rank except the
local rank 0 of each node. Halo therefore turns the flag off for its loads, so that every rank initializes the
head (`full_weights_on_every_rank` in `halo/model_loading/checkpoint_coverage.py`).

Neither config supports hybrid sharding. For that, use `torchrun` FSDP2 with
[`--use_hsdp`](#hsdp-hybrid-sharded-data-parallel).

> [!WARNING]
> **Avoid accelerate FSDP v1**
>
> There is a known PyTorch bug that can corrupt the model state after checkpoint saves during
> training with FSDP v1 SHARD_GRAD_OP and FULL_SHARD. The mixin warns you when you launch accelerate
> with FSDP v1 at either strategy. Use the FSDP v2 configs or DDP. The `torchrun` path only uses
> FSDP2, so it is not affected.

## Data parallel size

`data_parallel_size` is derived in [Stacking the dimensions](README.md#stacking-the-dimensions) and
listed per mode in [Supported combinations](README.md#supported-combinations).

## How the mixin manages FSDP

Under `torchrun`, `DistributedTrainerMixin` (`halo/trainers/distributed_trainer.py`) manages FSDP2. Its
`_configure_distributed_modes()` is called after `super().__init__()` and runs the mode ladder in
`ModeSetupMixin._wrap_for_parallel_mode`.

HF's own FSDP wiring is disabled before this happens, because `_init_distributed_config` blanks `fsdp` in
the config of every distributed trainer. Accelerate's DDP wrapping is also skipped whenever the mixin syncs
gradients (`AcceleratorMixin._inner_training_loop`).

Anything that reads the parameters outside of a forward calls `reshard_fsdp2_modules`
(`halo/distributed/fsdp.py`) first. That includes the optimizer build in `create_optimizer`, every
checkpoint writer, `save_model` and RL weight sync.

A forward leaves the transient unsharded parameters registered (`reshard_after_forward=False`, and the root
module never reshards after its forward). If you read the parameters without resharding, you get these
objects, which the optimizer never steps. Parameter groups built on them would update orphans, a checkpoint
writer would save state that is one step behind, and the DTensor probe in the PEFT save would mis-route.

The trainer passes the compute dtype (`bf16` / `fp16`) and `fp32_grad_reduce` to the FSDP2 entry points, which build
the mixed-precision policy (`mixed_precision_policy`, `halo/distributed/fsdp.py`). The policy all-gathers and computes
in the compute dtype, so fp32 parameters under `fp32_non_ep_params` are still gathered in bf16. It reduces in fp32
under `fp32_grad_reduce` or `fp32_non_ep_params`. See
[BF16 Optimizer](../optimization/bf16-optimizer.md#master-weight-and-grad-reduce-options) for the two options and
their memory.

### Tower blocks under reentrant checkpointing

The first pass of a reentrant checkpoint runs under `no_grad`, and its outputs only carry a gradient if one of the positional inputs does. transformers has an input-grad hook for this, but the hook only reaches a tower that declares `get_input_embeddings`. SigLIP, SigLIP 2, Pixtral and Llama 4's vision model all declare one. Qwen3-VL, Qwen3.5/3.6, Qwen3.8-Flash-Next, GLM-5 Next, MiniMax-M3-VL, Step-3.7, Gemma 4 and Nemotron-H do not. Inkling's tower has no checkpointed layer, and in Llama 4 the blocks take their hidden state as a keyword argument, which a checkpoint's graph does not see.

If a block has an adapter or a trained parameter behind a frozen patch embedding, it would therefore not get a gradient. This applies especially to MoE models, where reentrant checkpointing is forced.

`GradientCheckpointingLayer.__call__` closes this for every layer it runs, tower or not (`_with_gradient_carrying_input`, `halo/models/gradient_checkpointing.py`). Under a reentrant checkpoint with no gradient-carrying positional input, it moves a keyword hidden state to its positional slot. If the layer holds a trainable parameter, or takes a gradient in another argument, it takes a detached alias of its first floating input. This covers adapters, a fine-tune of some blocks and a frozen block fed by a trained module beside its hidden state, and each later block already has its input. A layer that holds no float for this raises at its forward.

A block with nothing trainable and no gradient arriving takes no new input, and neither does any layer under non-reentrant checkpointing or with checkpointing off. A frozen tower, or a run whose adapters stay off it, therefore steps bit for bit as it would under transformers' own call. torch's `None of the inputs have requires_grad=True` warning fires on those blocks and does not indicate a fault. A frozen tower of Llama 4's shape recomputes its blocks, because its hook-given input reaches them, but produces the same loss and gradients.

The tower's gradient on an image rank then reaches the reduce through the [agreement](#shard-groups), so these runs pair under `torchrun`. `accelerate launch` has no agreement, so it is refused with checkpointing on too. `tests/cpu/parallelism/test_reentrant_tower_gradient.py` compares a reentrant step to a non-reentrant one on each composite, in one process and on gloo ranks across ZeRO-2 and ZeRO-3, HSDP, accumulation windows, a TP text stack, and expert layers with fused and split experts.

### Layers recomputed more than once per backward

If a loss makes a layer run more than once before a single backward, gradient checkpointing recomputes that
layer once per run. Env-GRPO does this by scoring each turn row in its own forward. The GRPO log-prob
scorers do it by running one backbone call per row or chunk.

In transformers, `GradientCheckpointingLayer` checkpoints the layer's `forward`, which sits inside FSDP2's
hooks, so each forward registers its own post-backward hook, and each run's gradient is reduce-scattered
inside the backward. There is one reduce-scatter per forward per layer group, overlapping the backward, or
one per window under `fsdp_defer_grad_sync`.

If a group's hooks run inside a reentrant checkpoint, the group is hooked only in the first recompute that
the backward reaches. This applies to a nested dtype group inside a checkpointed layer and to a module
whose call the checkpoint wraps. The other recomputes find the group mid-backward, re-gather its parameters
and accumulate into their unsharded gradients. The root's final callback then skips a one-layer group as
already reduced.

To handle this, `training_step` runs `complete_fsdp2_post_backward` (`halo/distributed/fsdp.py`) over every
shard group after every microstep's backward. This runs FSDP2's own `post_backward` on each group that is
still gathered or holds an unsharded gradient, and then makes the compute stream wait on the reductions it
issued, as the root's final callback does.

It also reads the window flags of each group. A `fsdp_defer_grad_sync` microstep folds the leftovers into
the deferred accumulator with no collective, and a `fsdp_reshard_after_backward: false` microstep keeps the
group gathered. If every forward was hooked, it finds nothing to do and the step is bit-identical.

`reject_unfinished_fsdp2_backward` then raises if a group that was armed to reduce still holds an
unsharded gradient, or a group that was armed to reshard is still gathered. Which groups reduce is read
off each rank's own gradients, so every rank must run each layer the same number of times per backward
(env-GRPO pads its row count across ranks).

The completion reads FSDP2 internals (`FSDPParamGroup`), and
`tests/cpu/parallelism/test_fsdp2_post_backward_internals.py` pins every member it touches, and the defect, against
the installed torch. `tests/cpu/parallelism/test_fsdp2_reentrant_recompute.py` checks K-forward steps of transformers
layers against an unsharded reference and pins their per-forward reduce-scatter count.

## Limitations

**Trainers.** Every trainer runs on plain DP, the fallback mode, and none declares a DP restriction.

**Models.** Every model runs on plain DP, dense and MoE. The MoE-only rejections are the table rows below
that name a MoE.

**Axis combinations.** DP is the batch count, not an axis in the
[allowlist](README.md#supported-combinations). FSDP2's shard group per mode is in
[Stacking the dimensions](README.md#stacking-the-dimensions). HSDP runs on pure DP and CP only.

**Knobs.** Everything below raises unless the verdict says otherwise.

| Knob | Under plain DP | Gate |
|---|---|---|
| `use_grouped_gemm: true` + MoE + `accelerate launch` | rejected — the EP layers need the mixin-managed FSDP2 path. Use `torchrun`, or `use_grouped_gemm: false` | `reject_unsupported_model` |
| multi-device `device_map` (e.g. `"auto"`) under `torchrun` | rejected — the FSDP2 setup cannot skip a rank-local bail-out before a collective mesh build | `halo/distributed/fsdp.py` |
| `bf16_optimizer: false` with a stock AdamW `optim` on a MoE with `fsdp_shard_ep1_experts: false` | rejected, because fused AdamW cannot mix the unsharded plain expert tensors with FSDP2 DTensors. At the default `fsdp_shard_ep1_experts: true` the experts are DTensors too, and it is allowed | `reject_stock_adamw_on_mixed_params` |
| `fp32_non_ep_params` on a MoE at the default `fsdp_shard_ep1_experts: true` | rejected — the FSDP-managed experts stay bf16 beside fp32 dense params in one shard group, which FSDP2 refuses. Set `fsdp_shard_ep1_experts: false` | `reject_unsupported_model` |
| `fsdp_defer_grad_sync: true` or `fsdp_reshard_after_backward: false` with `fsdp_reshard_after_forward: true` | rejected, because across the window each holds unsharded state that ZeRO-3 exists to shard. Use them under ZeRO-2 | `_reject_fsdp_settings` |
| `use_hsdp`, `fsdp_reshard_after_forward`, `fsdp_reshard_after_backward`, `fsdp_defer_grad_sync`, `fp32_grad_reduce` under `accelerate launch` | warned and ignored — accelerate owns the wrap | `AcceleratorMixin._warn_knobs_unapplied_under_accelerate` |
| `bf16_optimizer` auto-enable under accelerate DDP | warned and skipped — replicated DDP is outside the validated stochastic-rounding matrix; set it explicitly to override | `resolve_bf16_optimizer` |
| accelerate FSDP v1 at `SHARD_GRAD_OP` / `FULL_SHARD` | warned — a known PyTorch bug can corrupt model state after a save. Use the FSDP2 configs or DDP | `halo/trainers/parallelism/mode_setup.py` |
| `use_hsdp` on a single NVLink domain | warned — no-op; the replica axis engages once the job spans domains | `_reject_hsdp` |
| QLoRA / `load_in_4bit` | supported on a **dense** model. On a MoE, the grouped-GEMM loader takes over and rejects a quantized base (`use_grouped_gemm` is on by default), so set `use_grouped_gemm: false`, under either launcher. QLoRA skips FSDP2, so `use_hsdp`, `fsdp_reshard_after_forward`, `fsdp_reshard_after_backward` and `fsdp_defer_grad_sync` raise under it | `model_loading/parallel/load_rules.py`, `reject_fsdp_knobs_under_qlora` |
| `use_peft` / LoRA, `packing`, `padding_free`, `torch_compile`, `gradient_checkpointing` | supported and ungated | — |
| `lowp_precision != "bf16"` | SFT and teacher distillation (student only) | `parallelism_config_from_args` |
| `lowp_backend: native` | SFT only | `parallelism_config_from_args` |
| `init_from_scratch` | SFT only ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws and which loads refuse it) | `parallelism_config_from_args`, `model_loading/parallel/load_rules.py` |

## Common issues

- **HuggingFace FSDP fields in the training YAML** (`fsdp`, `fsdp_config`) do nothing for a
  multi-GPU `torchrun` run, because the trainer blanks `fsdp` at construction and the mixin's own accelerator
  carries no HF FSDP plugin. Leave them out and use the knobs on this page.
- **Gradient checkpointing with EP, CP or a MoE** uses reentrant checkpointing even when the config
  sets `use_reentrant: false` (several example configs do). See
  [Flash Attention](../optimization/flash-attention.md#usage) for the rule and its PP exception.
