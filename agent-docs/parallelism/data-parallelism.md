# Data Parallelism

For `torchrun` multi-GPU training, PyTorch FSDP2 (`fully_shard`) handles gradient synchronization.
`DistributedTrainerMixin` applies it automatically, based on the active parallelism mode. To train
without EP/CP/TP/ETP/PP, you can also use `accelerate launch` with a pre-built config for FSDP v2 or
plain DDP.

The wrap decision is based on the **wrap width** each mode passes: the rank block for plain DP, CP and
EP, the EP group under deferred DP, and the mesh's DP dimension (`data_parallel_size`) only under TP. A
CP run at `data_parallel_size == 1` is still wrapped over the whole rank block, while a single GPU and
pure TP skip the wrap. QLoRA skips FSDP2. It starts every floating-point parameter from rank 0's copy and
averages its trainable gradients in one bucketed all-reduce sweep per optimizer step
(`HALO_GRAD_BUCKET_MB`, [Configuration](../reference/configuration-reference.md#environment-variables)).

## Two launchers

`torchrun` uses FSDP2 exclusively and is required for any EP/CP/TP/ETP/PP run, since the mixin
coordinates FSDP2 with each mode's gradient hooks ([How the mixin manages FSDP](#how-the-mixin-manages-fsdp)).

`accelerate launch` reads an accelerate config YAML (FSDP or DDP) and is for standard multi-GPU without
EP/CP/TP/ETP/PP, where both paths produce equivalent results. It raises for those modes
(`reject_custom_parallelism_under_accelerate`). Dense models run under `accelerate launch` (FSDP or DDP) even
at the default `use_grouped_gemm: true`, because the grouped-GEMM EP layers only activate for MoE models.

An **MoE** model with `use_grouped_gemm: true` is rejected at load under any `accelerate launch`,
because the EP layers require the mixin-managed FSDP2 path. Launch with `torchrun`, or set
`use_grouped_gemm: false` to train the MoE under accelerate.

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

Plain FSDP2 and DDP load the whole model onto every GPU before the wrap, whatever
`fsdp_reshard_after_forward` is set to, so a dense model must fit on one GPU at its load dtype. For a
model too large for one GPU, TP's HF-native `tp_plan` load shards it as it loads
([Tensor Parallelism](tensor-parallelism.md)), and across NVLink domains PP's stage loader reads only
each stage's layers ([Pipeline Parallelism → Loading](pipeline-parallelism.md#loading)).

The plain-DP, CP, EP and EP+TP wraps also exclude the frozen parameters whose dtype no trainable parameter
shares (a base under differently typed adapters). They do so one parameter at a time, so a trainable child
of their module stays in its shard group (`_fsdp_excluded_params` in
`halo/trainers/parallelism/mode_setup.py`). A trainable parameter left out of every group has no
reduce-scatter, and only an EP layer can leave one out. Unless its hooks or the deferred sweep average it,
trainer construction raises on every rank rather than let it drift across DP ranks
(`reject_unsynced_trainable_params`).

FSDP2 asserts one original dtype per shard group at the first forward. If a decoder layer's trainable
parameters mix dtypes (the router that `fp32_router` keeps in fp32 at `ep_group_size == 1` under
`fsdp_shard_ep1_experts`, or its `modules_to_save` copy beside bf16 adapters), the wrap first shards the
smallest submodule holding each set of the other dtype as a nested group. The layer's forward pre-hook
unshards those groups too, because the LFM2, DeepSeek-V4 and Inkling EP layers, and GPT-OSS under
`bias_update`, read the router's weight without calling the router. FSDP2's root post-backward callback
then reduces its gradient. A module that itself has trainable parameters of two dtypes cannot be split,
and the wrap raises. A layer whose trainable parameters share one dtype gets no extra group.

On gpt-oss-20b at `ep_size: 1`, the fp32 router runs 10,647 tok/s/GPU against 10,883 for bf16, at the same 104
GiB peak (2× B300, sequence length 4096, batch 1, Halo 1.1.0 or earlier). In the same run set, the fp32 router
over replicated experts (`fsdp_shard_ep1_experts: false`, which keeps the router out of FSDP2) ran 8,770–9,060
at 153 GiB.

FSDP2 shards parameters, gradients and optimizer states across the DP ranks, so per-rank optimizer-state
memory is about `dp_size` times smaller than DDP's full per-rank replication. The setup code lives in
`halo/distributed/fsdp.py`. `IdentityParamSet` is used for `ignored_params` because it tests membership
by `id()`. A plain set would trigger tensor `__eq__` on a hash collision, which raises when comparing
EP's fused 3D expert weights against standard 2D weights.

### Shard groups

Under ZeRO-2 (the default), each shard group is a unit of two consecutive decoder layers (`LAYERS_PER_UNIT`,
`halo/distributed/fsdp.py`), plus one group for the module that embeds the input ids and one for the root. A unit
all-gathers its parameters in one collective and reduce-scatters its gradients in one, so it issues half the
collectives, copy launches and FSDP2 hook calls of one-layer groups. Every group adds that host work to a
host-bound step.

A unit ends early when the layers run out (including a pipeline stage with an odd number of layers) or when the
next layer's trainable dtype, outside its nested groups, differs from the unit's. FSDP2 shards each parameter
separately, so the state-dict keys, shapes and placements, the saved weights and optimizer shards, and the
weight sync are the same at any unit size. You can resume a run at a different unit size, including after a
switch between ZeRO-2 and ZeRO-3.

The throughput change of units of two against one-layer groups on 8× B300 at sequence length 4096 (Halo 1.2.0,
three rounds) is gpt-oss-20b ep1 +11.3%, Qwen3-8B CP2 +8.2%, gpt-oss-20b ep4 × etp2 +3.2%, Qwen3-8B TP2 +2.1%,
gpt-oss-20b ep2 +1.4%, Qwen3-8B FSDP2 +0.8%, gpt-oss-20b ep8 −0.5%.

ZeRO-2 keeps every layer's parameters gathered from its forward to its backward at any unit size, so a unit adds
gradient memory. Until its first layer's backward ends, a unit holds its later layer's unreduced gradients and
gathered parameters, which a one-layer group would have reduced and freed. It also holds a reduce-scatter buffer,
in the reduce dtype, that spans both layers. This adds 0.36 GiB on Qwen3-8B FSDP2 and 1.54 GiB on gpt-oss-20b ep1
at sequence length 4096, about one decoder layer of bf16 weights.

ZeRO-3 (`fsdp_reshard_after_forward: true`) keeps one decoder layer per group. FSDP2 holds the running group as
well as the one its prefetch gathers, so units of two would gather four layers at the backward's peak rather
than two, giving up the memory that ZeRO-3 is chosen to save.

The wrap replaces torch's hooks with its own at the unit's two ends (`_install_unit_hooks`,
`halo/distributed/fsdp.py`). The first layer's pre-forward and the last layer's post-forward bracket the unit's
forward, and each later layer casts its inputs as its own group would. transformers' `GradientCheckpointingLayer`
checkpoints `forward`, inside these hooks, so a recompute runs none of them.

If the decoder loop checkpoints the layer's `__call__` instead (Bailing/Ling remote code), the hooks run in the
recompute, and torch's hooks would begin the group at the unit's last layer, which a per-layer reentrant checkpoint
recomputes first, and then reduce and reshard the unit before its other layers run their backward. The unit hooks
instead register the post-backward hook in the first layer's recompute, which a reentrant forward under `no_grad`
could not, and each later layer re-gathers whatever a reshard after forward freed.

A unit reduces from its post-backward hook inside the backward, the same way a one-layer group does, under either
placement and with checkpointing off, non-reentrant or reentrant, on every layer or every `every_n_layers`.
`tests/cpu/parallelism/test_fsdp2_layer_units.py` checks that unit sizes 2 and 3 match one-layer groups bit for
bit across these shapes and both placements. It covers several forwards per backward, both ZeRO modes, LoRA, ep1
EP layers, a pipeline stage, HSDP and TP, and pins the FSDP2 members the hooks drive.

Under the `__call__` placement, with some layers checkpointed and several forwards per backward, a unit matches
one-layer groups only to rounding. The unit reduces each forward's gradients inside the backward, while a one-layer
group folds the later ones into a single reduce after it, so the same sum is added in a different order.

`fully_shard` unshards a group from a forward pre-hook, so `embed_tokens` has to sit in a group whose `__call__`
runs before the lookup. On a multimodal wrapper, that is the composite `model.model`, which builds
`inputs_embeds` itself before handing them to the decoder backbone below it (`input_embedding_backbone`,
`halo/models/introspection/module_tree.py`). A composite with no `.model` that holds `language_model` itself
(Llama 4) embeds at its root, so the group holding the embedding is the wrap's root, the module whose `__call__`
a wrapper above the composite cannot bypass.

The wrap takes `model.model` whenever the layer backbone sits under it, whatever the text stack is called. The
probe reads the plain transformers tree under every wrapper, because a `PeftModel` forwards attributes to the
head module, whose `__call__` the adapter's tuner bypasses, and the CP wrapper's `.model` is the head too. A
tied embedding is reserved for the root group and does not depend on any of this, but an untied one does. A
model has an untied one under a classification head (no `lm_head`), as a `modules_to_save` copy or as a second
embedding table (Gemma 4's per-layer inputs).

On a composite, the embedding and root groups also hold parameters that only image or audio rows reach, so a rank missing one of those inputs would enter their reduce-scatter with a shorter list than its peers. Before reducing, those groups agree which parameters any rank holds a gradient for and zero-fill the missing gradients (`_agree_unsharded_grad_presence`), at the cost of one small all-reduce per group and backward, two under HSDP. Parameters no rank reached keep `grad is None`. This lets Gemma 4 12B's `embed_audio` reduce beside a text rank, and mixed image and text rows train under `torchrun` without `freeze_vision_tower`.

Two setups cannot pair those reductions. When you use one at data-parallel sizes above 1, the training forward raises if a batch lacks an input that the training data carries and that reaches a trainable media module, because the step would otherwise hang until the collective timeout (`_refuse_a_batch_holding_no_image`, `halo/entrypoints/data_setup.py`). Vision needs `pixel_values`, and audio needs `input_features` and `input_features_mask`. An image-only run does not require audio input, even if the audio projector is trainable.

- Accelerate-managed FSDP2 takes no such wrap. Launch with `torchrun`.
- A frozen input embedding beside a trainable tower with gradient checkpointing off does not pair once a decoder layer trains too or under ZeRO-3 (`unfreeze_layers_patterns` matching the tower but not the embedding). A text row's first trained layer has no gradient-carrying input, so that layer's group reduces at the end of the backward on a text rank and in order on an image rank. Under ZeRO-3, the tower's group also re-gathers at its backward on an image rank alone. Checkpointing's input-grad hook gives the embedding's output a gradient on every row, so the same setup pairs with checkpointing on. Train the embedding or turn checkpointing on.

Both setups also work with `freeze_vision_tower: true` or with batches that carry every required input on every rank. At ZeRO-2 with no decoder layer training, only end-of-backward groups reduce, so a tower beside a trained head works. A tower training alone leaves the loss without a gradient on rows that do not reach it, and autograd raises at backward.

An adapter run gets the same refusal, because its embedding is frozen unless `modules_to_save` trains it. `run_trainer` carries the hook onto the `PeftModel` the loop calls (`carry_image_refusal_above_adapters`). There it fires before the hook on the model below, which cannot tell an adapter run, and its message names the parameter the adapter reached. Keep `lora_target_modules` off the tower, since `freeze_vision_tower` is refused there, or take a remedy above.

With checkpointing on, the reduces from those adapters pair up, and a tower block gets the same gradient under reentrant checkpointing as under non-reentrant ([Tower blocks under reentrant checkpointing](#tower-blocks-under-reentrant-checkpointing)).

Two setups raise rather than wrap:

- Parameters on multiple devices (e.g. `device_map="auto"` under `torchrun`), on the DP and TP paths
  alike. Use `device_map=None` (or `load_distributed_model()`).

    The check cannot skip the wrap instead of raising, because it is rank-local while the mesh
    construction after it is collective. If one rank bailed out, it would hang its peers and train
    unsharded with no gradient sync.

- A generative decoder whose layer list the backbone probe cannot reach (`DECODER_LAYER_LIST_ATTRS`:
  `.layers`, `.h`, `.layer`). The message names the class. For a decoder, the fix is to add its spelling
  to `DECODER_LAYER_LIST_ATTRS` (`halo/models/introspection/module_tree.py`).

    Wrapping it anyway would give a single root shard group that is all-gathered for the whole
    forward, and the run would report a successful wrap while keeping the per-rank memory ceiling
    FSDP2 exists to remove. Models that carry no such list by construction (a SentenceTransformer, a
    BERT-family classification backbone) are still wrapped at the root.

## ZeRO-2 vs ZeRO-3 (`reshard_after_forward`)

`fsdp_reshard_after_forward` controls how FSDP2 keeps parameters between forward and backward. Both
modes shard gradients and optimizer states across the DP ranks.

- `false` (default), the ZeRO-2 analog (SHARD_GRAD_OP): parameters stay gathered after the forward, so the backward skips a re-gather. It runs faster at a higher peak memory.
- `true`, the ZeRO-3 analog (FULL_SHARD): parameters reshard after the forward and re-gather in the backward. This lowers peak memory at the cost of one extra all-gather per layer, and each decoder layer is its own [shard group](#shard-groups).

Set it with `--fsdp_reshard_after_forward`. It is allowed only where the backward re-gather is a plain
all-gather: pure DP, CP, TP at `data_parallel_size==1`, and an `ep_group_size==1` MoE (its no-op EP
issues no collectives, so the re-gather does not race anything).

`ParallelismConfig` rejects it when `has_ep_group` (`ep_group_size>1`), because the re-gather can race
the DeepEP combine (real EP) or the Expert-TP reduce (pure ETP). It also rejects TP with
`data_parallel_size>1`, since a plain all-gather on TP-sharded DTensor parameters has no registered
sharding strategy. Use activation checkpointing to lower peak memory in that case.

`fsdp_reshard_after_backward: false` also keeps parameters unsharded across a gradient-accumulation
window's microsteps (torch `set_reshard_after_backward`). Even under SHARD_GRAD_OP, FSDP2 otherwise
reshards each module after its backward and re-all-gathers it on the next microstep's forward, so
each accumulation microstep pays one full parameter re-gather for weights that did not change in
between.

Over NVLink, turning the re-gathers off gains about 4–10% throughput (Halo 1.1.0 or earlier). On 8× B300,
dense Qwen3-8B SFT runs 3.7% (packed `sft.py`, batch 2, `gradient_accumulation_steps: 8`) to 9.7% (4k
tokens, batch 1, accumulation 8) faster with `false`, and gpt-oss-20b EP8 runs 3.6% faster. Under the
default ZeRO-2 wrap (`reshard_after_forward=False`) the parameters are already unsharded through each
forward and backward, so the measured peak is unchanged. With the trainer's NCCL on TCP sockets (the
no-fabric compose recipe, `NCCL_NET=Socket`) one re-gather takes about 15 s at gpt-oss-20b scale, or
about 6 minutes of every optimizer step at `gradient_accumulation_steps: 24`.

The window's last backward still reshards, since the trainer arms the flag per microstep from
`accelerator.sync_gradients` (`_set_window_end`, `halo/trainers/parallelism/grad_sync.py`). This leaves one
re-gather per optimizer step rather than one per microstep, so the saving scales with
`gradient_accumulation_steps` and is zero at 1.

The last reshard is also mandatory. FSDP2's `post_backward` clears the unsharded parameters' `.grad`
before reduce-scattering onto the sharded DTensors. If a module were left unsharded,
`model.parameters()` would return grad-less tensors the optimizer never captured, so the grad norm
would be 0 and nothing would be clipped. `unshard()` would also no-op on it, so the optimizer's
update would never reach the next forward.

`fsdp_reshard_after_backward: false` keeps one unsharded parameter copy per GPU (at the FSDP parameter
dtype) between a window's microsteps and frees it at the window's last backward. Under ZeRO-2, each
forward and backward already holds that copy, so peak memory is unchanged. The flag applies on the
plain-DP, CP and EP torchrun paths only. It is rejected with `fsdp_reshard_after_forward: true`, which it
contradicts, under TP, and under PP, whose schedule already pins each stage unsharded.

### Deferred gradient reduce (`fsdp_defer_grad_sync`)

FSDP2 reduce-scatters every module's gradients after each microstep's backward (HSDP adds the
cross-domain all-reduce), so a window runs `gradient_accumulation_steps` full-gradient reductions.
`fsdp_defer_grad_sync: true` turns these off for microsteps 1..n-1 via torch's
`set_requires_gradient_sync`, toggled from `accelerator.sync_gradients` alongside the backward
reshard. Autograd then accumulates the unsharded gradients locally, and the window's last backward
reduces them once.

This is the same sum in a different order (microsteps before ranks), so bf16 runs match the default to
rounding. Across the DP, HSDP, TP+DP, CP+DP and MoE (ep1, EP, multi-group EP) rows of
`tests/gpu/trainers/sft/test_sft_fsdp_defer_grad_sync.py`, per-step loss stays within about 4e-4 of the
default and the final weights within about 2% of their movement. That loss gap is under the 1.2e-3
spread between DP and HSDP, both correct, on the same data.

Rates are in tok/s/GPU and peak allocated memory in GiB, measured on B300 with Halo 1.1.0 or earlier
using packed `sft.py` (4k tokens, batch 2, gradient checkpointing). The two rows at
`gradient_accumulation_steps: 4` on one 8-GPU node are single runs from a separate run set, whose tok/s
the trainer logs to four significant figures. The other rows are the mean of 3 runs unless noted:

| Run | GA | default | `fsdp_defer_grad_sync` | + `fsdp_reshard_after_backward: false` | peak allocated |
|---|---|---|---|---|---|
| Qwen3-8B, 8 GPUs, NVLink | 4 | 15,670 | 16,460 (+5.0%) | 17,130 (+9.3%) | 32.6 → 45.9 |
| Qwen3-8B, 8 GPUs, NVLink | 8 | 16,458 | 16,985 (+3.2%) | 17,673 (+7.4%) | 32.6 → 46.0 |
| Qwen3-8B, 2 nodes × 2 GPUs, EFA | 4 | 14,794 | 16,107 (+8.9%) | — | 40.2 → 51.7 |
| same, `use_hsdp` (1 run) | 4 | 14,945 | 16,910 (+13.1%) | — | 55.5 → 63.1 |
| same, NCCL on TCP sockets (1 run) | 4 | 2,024 | 3,084 (+52%) | — | 40.2 → 51.7 |
| Qwen3-30B-A3B, `ep_size: 1`, 8 GPUs, NVLink | 4 | 12,100 | 13,600 (+12.4%) | — | 95.3 → 145.0 |

Over NVLink, the dense reduce-scatters mostly overlap the backward, so you gain a few percent. The
gain grows with the gradient bytes per token (an `ep_size==1` MoE reduces every expert for 3B active
parameters) and with the fabric's cost. It pairs with `fsdp_reshard_after_backward: false`, which
removes the matching per-microstep all-gathers. The three-run spread stays within 2.4% of the mean
(1.3% on one node).

The flag holds one unsharded gradient copy per GPU across the window, in the reduce dtype: 2 bytes per
parameter, or 4 when the reduce runs in fp32 (`fp32_grad_reduce`, `fp32_non_ep_params` or `bf16: false`),
because FSDP2 upcasts the accumulator. The default already holds the sharded gradient, so at equal dtypes the
peak rises by (1 − 1/shard width) of that copy. The table's peaks grow by 7/8 of the bf16 gradient on 8 GPUs,
3/4 on 2 × 2, and 1/2 under `use_hsdp`, whose shard width is the 2-GPU node.

For an `ep_size==1` MoE, the copy covers every expert, since FSDP2 manages them. At `ep_size>1` the
experts are FSDP-ignored and only the non-expert parameters hold it. The flag saves nothing at
`gradient_accumulation_steps: 1`. Use it when the reduction is a visible share of the step (large DP
width, slow inter-node fabric, small microbatches) and the GPUs have memory for the copy.

The in-backward EP router hooks are gated on the same `sync_gradients`. The deferred EP sweep, the TP
replicated-gradient sweep and the gradient clip all run after the window's last backward, so they read
the same reduced gradients as with the flag off. The flag is rejected under PP, whose schedule already
reduces once per step, and under TP at `data_parallel_size==1`, which has no FSDP2 wrap to defer. It is
also rejected under QLoRA, which has no wrap and whose sweep already runs once per step, and with
`fsdp_reshard_after_forward: true`, since the held unsharded gradient is the state ZeRO-3 exists to
shard. Under `accelerate launch` it is warned about and ignored, because accelerate's `no_sync` already
skips the reduce on non-final microsteps.

### EP1 expert sharding

At `ep_group_size==1` (`ep_size==1` and `expert_tp_size==1`), the MoE experts are replicated and the
DeepEP dispatch is a no-op. By default (`fsdp_shard_ep1_experts: true`), FSDP shards the experts,
and its reduce-scatter is their only gradient sync. The gradients are equivalent, and the memory
freed scales with DP. On gpt-oss-20b at batch 1 and 4, this runs faster than replicated experts
([Throughput Benchmarks](../optimization/throughput-benchmarks.md#ep-only-batch-scaling)).

Set it to `false` to keep a full replicated copy on every DP rank, with the EP modules as FSDP `ignored_params`. `fp32_non_ep_params`, `fp32_experts` and [`moe_backend: mok`](expert-parallelism.md#mixture-of-kittens-backend) require this at ep1. At `true`, the first raises on a MoE, the second is skipped with a warning, and the third is refused at config time. The flag has no effect when `ep_group_size>1`. The wrap broadcasts the replicated copies, the router and native expert LoRA adapters included, from DP rank 0, so adapters each rank drew from its own RNG stream start identical.

Setting this to `false` raises at config time under TP or CP, since their setup paths FSDP-shard ep1
experts unconditionally. It is only honored on the pure-DP path.

The two flags compose into the EP1 sharding matrix (MoE, `ep_group_size==1`):

| `fsdp_shard_ep1_experts` | `fsdp_reshard_after_forward` | experts | non-expert params |
|---|---|---|---|
| `true` (default) | `false` (default) | ZeRO-2 (sharded) | ZeRO-2 |
| `true` | `true` | ZeRO-3 | ZeRO-3 |
| `false` | `false` | replicated | ZeRO-2 |
| `false` | `true` | replicated | ZeRO-3 |

All four cells are admitted for SFT and online/async GRPO, and the GPU test rows cover the first three. At
`ep_group_size==1`, the MoE is still EP-wrapped (grouped-GEMM path) but `has_ep_group` is `False`, so the GRPO
weight-sync gather keys the EP expert reshape on the model's live EP layers, not on `has_ep_group`.

The layer's `gather_expert_state_dict` materializes the FSDP-sharded experts (`materialize_dtensor`)
before reshaping them to the hub checkpoint layout the rollout engine loads. Without this, the
experts would arrive in the EP-internal layout, which the server rejects, and the weight-sync NCCL
broadcast would hang.

## HSDP (Hybrid Sharded Data Parallel)

The default DP path, 1D full-shard, works on multi-node, and HSDP is a bandwidth optimization on top of
it. With 1D full-shard, non-expert parameters are sharded across every DP rank, so in a multi-node job
every shard group's all-gather and reduce-scatter crosses the inter-node fabric, which is an order of
magnitude slower than NVLink ([link rates per GPU](../reference/gpu-training-theory.md#the-wires)).

HSDP shards within each NVLink domain and **replicates** across domains, so the bandwidth-heavy
collectives stay on NVLink. Only the all-reduce of each rank's gradient shard across replicas crosses
RDMA. It runs once per shard group in every backward, or only in a window's last backward when you set
[`fsdp_defer_grad_sync`](#deferred-gradient-reduce-fsdp_defer_grad_sync).

Pass `--use_hsdp` to enable it. The layout is derived from the topology and there is no shard-size knob: the
shard width is `nvlink_domain_size` and the replica count is `num_nvlink_domains`. `apply_fsdp2_for_dp()`
applies FSDP2 over the 2D `(dp_replicate, dp_shard)` mesh built by `build_dp_mesh` (`halo/distributed/mesh.py`).
The gradient norm sums the shard norms over the `dp_shard` sub-group only.

The wrap then gives every replica the first replica's shard of every parameter in FSDP2's shard
groups, frozen ones included. It also gives every replica DP rank 0's copy of every FSDP-ignored
parameter, which is a whole copy on every rank because HSDP does not distribute experts. FSDP2,
unlike DDP, does not broadcast module state, and the replicas share only their gradient average.
Without this, anything a rank drew from its own RNG stream (LoRA adapters, a resized vocabulary's new
rows, a fresh head) would stay different on each replica for the whole run while every loss looked
normal.

- **Scope:** HSDP runs under pure DP and CP only. Every other mode rejects `use_hsdp` at config time
  (`halo/distributed/parallelism_rules.py`).

    TP and EP+TP shard on their own `(dp, tp)` mesh, and an Expert-TP run keeps its non-expert parameters on the EP path's 1-D FSDP. Multi-group EP already shards over the EP group, and a single global EP group must keep 1D FSDP so that its backward collectives have the same membership as the DeepEP combine.

- **Trade-off:** HSDP keeps one parameter replica per domain, so it uses more memory than 1D
  full-shard. Use it when inter-node DP bandwidth, not per-GPU memory, is the bottleneck.
- **Checkpoint size:** each replica saves its own optimizer shards
  ([Checkpoints](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)).
- **Single domain:** HSDP is a no-op there. `is_hsdp` stays False and the mesh falls back to 1D.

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

The two FSDP v2 configs differ in `fsdp_reshard_after_forward`. The full config also sets
`fsdp_cpu_ram_efficient_loading: true`, but every rank still loads the full weights and buffers, so a frozen
reference or teacher computes the same before and after `accelerator.prepare`. With that flag, transformers
leaves a tensor the checkpoint lacks (a classification or reward head on a base checkpoint) on the meta device
off each node's local rank 0. Halo's loads therefore turn the flag off for the load (`full_weights_on_every_rank`
in `halo/model_loading/checkpoint_coverage.py`), so every rank initializes the head.

Neither config supports hybrid sharding. For that, use `torchrun` FSDP2 with
[`--use_hsdp`](#hsdp-hybrid-sharded-data-parallel).

> [!WARNING]
> **Avoid accelerate FSDP v1**
>
> FSDP v1 SHARD_GRAD_OP and FULL_SHARD have a known PyTorch bug that can corrupt model state after
> checkpoint saves during training. The mixin warns when accelerate is launched with FSDP v1 at
> either strategy. Use the FSDP v2 configs or DDP. The `torchrun` path is FSDP2-only, so it is
> unaffected.

## Data parallel size

`data_parallel_size` is derived in [Stacking the dimensions](README.md#stacking-the-dimensions) and
listed per mode in [Supported combinations](README.md#supported-combinations).

## How the mixin manages FSDP

Under `torchrun`, `DistributedTrainerMixin` (`halo/trainers/distributed_trainer.py`) manages FSDP2.
Its `_configure_distributed_modes()` runs the mode ladder (`ModeSetupMixin._wrap_for_parallel_mode`)
after `super().__init__()`. HF's own FSDP wiring is disabled before that, because
`_init_distributed_config` blanks `fsdp` on every distributed trainer's config. Accelerate's DDP
wrapping is skipped whenever the mixin syncs gradients (`AcceleratorMixin._inner_training_loop`).

Anything that reads parameters outside a forward calls `reshard_fsdp2_modules` (`halo/distributed/fsdp.py`)
first. This includes the optimizer build (`create_optimizer`), every checkpoint writer, `save_model` and RL
weight sync. A forward leaves the transient unsharded parameters registered (`reshard_after_forward=False`;
the root never reshards after its forward), so without resharding a read sees objects the optimizer never
steps. Parameter groups built over them update orphans, a writer saves state one step stale, and the PEFT
save's DTensor probe mis-routes.

The trainer passes the compute dtype (`bf16` / `fp16`) and `fp32_grad_reduce` to the FSDP2 entry points, which build
the mixed-precision policy (`mixed_precision_policy`, `halo/distributed/fsdp.py`). The policy all-gathers and computes
in the compute dtype, so fp32 parameters under `fp32_non_ep_params` are still gathered in bf16. It reduces in fp32
under `fp32_grad_reduce` or `fp32_non_ep_params`. See
[BF16 Optimizer](../optimization/bf16-optimizer.md#master-weight-and-grad-reduce-options) for the two options and
their memory.

### Tower blocks under reentrant checkpointing

A reentrant checkpoint runs its first pass under `no_grad`, and its outputs carry a gradient only if a positional input does. transformers' input-grad hook reaches a tower only through a declared `get_input_embeddings`. SigLIP, SigLIP 2, Pixtral and Llama 4's vision model declare one, while Qwen3-VL, Qwen3.5/3.6, Qwen3.8-Flash-Next, GLM-5 Next, MiniMax-M3-VL, Step-3.7, Gemma 4 and Nemotron-H do not. Inkling's tower has no checkpointed layer, and Llama 4's blocks take their hidden state by keyword, which a checkpoint's graph does not see. A block that holds an adapter or a trained parameter behind a frozen patch embedding would therefore get no gradient, especially on a MoE, where reentrant checkpointing is forced.

`GradientCheckpointingLayer.__call__` closes this for every layer it runs, tower or not (`_with_gradient_carrying_input`, `halo/models/gradient_checkpointing.py`). Under a reentrant checkpoint with no gradient-carrying positional input, it moves a keyword hidden state to its positional slot. If the layer holds a trainable parameter, or takes a gradient in another argument, it takes a detached alias of its first floating input. This covers adapters, a fine-tune of some blocks and a frozen block fed by a trained module beside its hidden state, and each later block already has its input. A layer that holds no float for this raises at its forward.

A block with nothing trainable and no gradient arriving takes no new input, and neither does any layer under non-reentrant checkpointing or with checkpointing off. A frozen tower, or a run whose adapters stay off it, therefore steps bit for bit as it would under transformers' own call. torch's `None of the inputs have requires_grad=True` warning fires on those blocks and does not indicate a fault. A frozen tower of Llama 4's shape recomputes its blocks, because its hook-given input reaches them, but produces the same loss and gradients.

The tower's gradient on an image rank then reaches the reduce through the [agreement](#shard-groups), so these runs pair under `torchrun`. `accelerate launch` has no agreement, so it is refused with checkpointing on too. `tests/cpu/parallelism/test_reentrant_tower_gradient.py` compares a reentrant step to a non-reentrant one on each composite, in one process and on gloo ranks across ZeRO-2 and ZeRO-3, HSDP, accumulation windows, a TP text stack, and expert layers with fused and split experts.

### Layers recomputed more than once per backward

If a loss runs a layer more than once before one backward, gradient checkpointing recomputes it once per
run. Env-GRPO does this by scoring each turn row in its own forward, and the GRPO log-prob scorers do it by
running one backbone call per row or chunk. transformers' `GradientCheckpointingLayer` checkpoints the
layer's `forward`, which is inside FSDP2's hooks. So every forward registers its own post-backward hook, and
each run's gradient is reduce-scattered inside the backward. One reduce-scatter runs per forward per layer
group, overlapping the backward, or one per window under `fsdp_defer_grad_sync`.

If a group's hooks run inside a reentrant checkpoint, it is hooked in only the first recompute the
backward reaches. This applies to a nested dtype group inside a checkpointed layer and to a module whose
call the checkpoint wraps. The other recomputes find the group mid-backward, re-gather its parameters
and accumulate into their unsharded gradients, and the root's final callback skips a one-layer group as
already reduced.

So after every microstep's backward, `training_step` runs `complete_fsdp2_post_backward`
(`halo/distributed/fsdp.py`) over every shard group. This runs FSDP2's own `post_backward` on each group
that is still gathered or holds an unsharded gradient, then makes the compute stream wait on the reductions
it issued, as the root's final callback does. It reads each group's window flags: a `fsdp_defer_grad_sync`
microstep folds the leftovers into the deferred accumulator with no collective, and a
`fsdp_reshard_after_backward: false` microstep keeps the group gathered. If every forward was hooked, it
finds nothing to do and the step is bit-identical.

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
