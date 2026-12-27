# Expert Parallelism (EP)

EP splits the MoE experts across GPUs to reduce per-GPU expert memory while keeping full data
parallelism. Unlike CP, TP and ETP, it never reduces `data_parallel_size`. Every GPU processes
different data and holds a different expert slice, with tokens routed to the correct experts via a
DeepEP all-to-all.

Use it when expert layers exceed single-GPU memory.
[GPU Training Theory → Rows per expert in an MoE layer](../reference/gpu-training-theory.md#rows-per-expert-in-an-moe-layer)
explains why the tokens-per-expert count sets the speed of every expert GEMM.

EP requires [DeepEP](https://github.com/deepseek-ai/DeepEP), or on B300 the opt-in
[`moe_backend: mok`](#mixture-of-kittens-backend), and has no NCCL fallback. FSDP2 syncs the
non-EP gradients, and the EP layers and the trainer sync the rest
([Gradient synchronization](#gradient-synchronization)). [Expert Tensor
Parallelism](expert-tensor-parallelism.md) further shards each expert's FFN inside the EP group.

Every family's EP layer subclasses `EPMoELayerBase` (`halo/distributed/expert_parallel/moe_layer/layer.py`),
which builds the layer and runs its forward (dispatch, expert compute, combine). Expert compute, routing,
gradient-sync hooks, native expert LoRA, the balancing bias, and the collective half of the checkpoint
export are each a mixin in `moe_layer/`. The layout half of the export is model-side: each family declares
it as `MoEFamilySpec.expert_layout`, and `to_hub_expert_tensors` (`halo/models/moe/expert_layout.py`)
applies it in both the gather and `merge_ep_shards.py`. Callers get the layers through
`named_ep_layers(model)`.

![EP token routing: each rank routes its own batch's tokens by router top-k, DeepEP's dispatch all-to-all sends every token to the rank that owns its expert, a grouped GEMM runs the local experts, and the combine all-to-all returns each token to its origin rank](../assets/diagrams/ep_token_routing.png)

## Supported models

| Model | HF Class | EP Layer | Per-family page |
|---|---|---|---|
| GPT-OSS | `GptOssMLP` | `EPGptOssMoELayer` | [gpt-oss.md](../models/gpt-oss.md) |
| Qwen3 MoE | `Qwen3MoeSparseMoeBlock` | `EPQwen3MoELayer` | [qwen3.md](../models/qwen3.md#qwen3-moe) |
| Qwen3.5 / Qwen3.6 MoE | `Qwen3_5MoeSparseMoeBlock` | `EPQwen3_5MoELayer` | [qwen3_5.md](../models/qwen3_5.md) |
| Qwen3-Next | `Qwen3NextSparseMoeBlock` | `EPQwen3NextMoELayer` (subclasses `EPQwen3_5MoELayer`) | [qwen3-next.md](../models/qwen3-next.md) |
| Qwen3.8-Flash-Next / Qwen4-35B-A3B | `Qwen4ExpTextSparseMoeBlock`, `Qwen4MoeTextSparseMoeBlock` (Qwen4) | `EPQwen4ExpMoELayer` (subclasses `EPQwen3NextMoELayer`) | [qwen4_exp.md](../models/qwen4_exp.md) |
| GLM-4 MoE Lite | `Glm4MoeLiteMoE` | `EPGlm4MoELayer` | [glm4.md](../models/glm4.md) |
| Laguna | `LagunaSparseMoeBlock` | `EPLagunaMoELayer` (subclasses `EPGlm4MoELayer`) | [laguna.md](../models/laguna.md) |
| Inkling | `InklingMoE` | `EPInklingMoELayer` | [inkling.md](../models/inkling.md) |
| Inkling 2 | `Inkling2SparseMoeBlock` | `EPInkling2MoELayer` | [inkling2.md](../models/inkling2.md) |
| Inkling-2-Mini | `Inkling2LoopSparseMoeBlock` | `EPInkling2LoopMoELayer` | [inkling2.md](../models/inkling2.md#inkling-2-mini) |
| Bailing MoE / Ling | `BailingMoeV2SparseMoeBlock`, `BailingMoeV3SparseMoeBlock` (Ling 3.0) | `EPBailingMoELayer` | [bailing.md](../models/bailing.md) |
| LFM-2 MoE | `Lfm2MoeSparseMoeBlock` | `EPLfm2MoELayer` | [lfm2.md](../models/lfm2.md) |
| Gemma 4 MoE | `Gemma4TextExperts` | `EPGemma4MoELayer` | [gemma4.md](../models/gemma4.md) |
| Mistral4 | `Mistral4MoE` | `EPMistral4MoELayer` | [mistral4.md](../models/mistral4.md) |
| DeepSeek-V4 | `DeepseekV4SparseMoeBlock` | `EPDeepseekV4MoELayer` | [deepseek-v4.md](../models/deepseek-v4.md) |
| Zaya | `ZayaSparseMoeBlock` | `EPZayaMoELayer` | [zaya.md](../models/zaya.md) |
| Cohere2 MoE | `Cohere2MoeSparseMoeBlock` | `EPCohere2MoELayer` | [cohere2-moe.md](../models/cohere2-moe.md) |
| GLM-5 Next | `Glm5NextTextMoE` | `EPGlm5NextMoELayer` | [glm5-next.md](../models/glm5-next.md) |
| Step-3.7 Flash | `Step3p7SparseMoeBlock` | `EPStep3p7MoELayer` | [step3p7.md](../models/step3p7.md) |
| Nemotron-H | `NemotronHMoE` | `EPNemotronHMoELayer` | [nemotron-h.md](../models/nemotron-h.md) |
| Muse Spark Open | `MuseSparkMoE` | `EPMuseSparkMoELayer` | [muse-spark.md](../models/muse-spark.md) |

The source of truth is `MOE_LAYER_MAP` in `halo/distributed/expert_parallel/families/roster.py`, built
from its explicit import of every family class.

- **Bailing / Ling** models need `trust_remote_code=True` and have no aux router loss. Under EP they
  are balanced via the native `expert_bias` in the gate (`moe_balancing: auto` resolves to
  `bias_update`), so the gate is trained unfrozen. See
  [Bailing → Router balancing](../models/bailing.md#router-balancing).
- **LoRA** is applied to attention via PEFT, and to experts via the native grouped adapters. The
  native adapters take the expert names listed in `lora_target_modules`. The attention adapters are
  replicated across EP ranks, while the expert adapters are rank-local and gathered on save.

    The grouped adapters honor `r` / `alpha` / `dropout` / `use_rslora`, with `r` a multiple of 8 for
    the grouped GEMM's stride. A knob with no grouped implementation (`use_dora`,
    `lora_target_parameters`) is rejected, so it never applies to the attention half alone
    ([PEFT](../optimization/peft.md#expert-targets-and-fully-trained-modules-on-moe-models)).

### Per-family EP restrictions

A family declares ten capabilities, nine on its `MoEFamilySpec` and one on its EP layer, all on by default,
so the table below only shows where a family turns one off. Every family absent from the table inherits the
defaults and can run the full EP surface, except for `moe_backend: mok`, which is off unless a family
declares `supports_mok` ([Mixture-of-Kittens backend](#mixture-of-kittens-backend)). This table is validated
against the specs and classes by `tests/cpu/parallelism/test_docs_limitation_tables.py`.

| Family | Restricted capability | Declaration |
|---|---|---|
| Bailing MoE / Ling | transient balancing bias — bias-update balancing requires the native `expert_bias` slot here, because routing happens entirely inside the hub gate. Without the slot it raises instead of falling back to a trainer-only side-buffer ([MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)) | `_supports_transient_balancing_bias` |
| Gemma 4 MoE | routing replay | `FAMILY.supports_routing_replay` |
| Gemma 4 MoE | `fp32_non_ep_params` — refused at load ([Precision control](#precision-control)) | `FAMILY.supports_fp32_non_ep_params` |
| Inkling | RL weight sync — no sync into either pinned engine's Inkling loader validated | `FAMILY.weight_sync_refusal` |
| Inkling 2 | RL weight sync — no sync into either pinned engine's Inkling 2 loader validated; `rollout_adapter_sync` on vLLM pushes none ([Adapter sync](../infrastructure/rollout-servers.md#adapter-sync)) | `FAMILY.weight_sync_refusal` |
| Inkling-2-Mini | RL weight sync refused. Attention LoRA uses vLLM [adapter sync](../infrastructure/rollout-servers.md#adapter-sync). | `FAMILY.weight_sync_refusal` |
| Inkling-2-Mini | routing replay — a looped layer routes once per pass, so a replayed selection would need one per pass | `FAMILY.supports_routing_replay` |
| Zaya | gradient checkpointing | `FAMILY.supports_gradient_checkpointing` |
| Zaya | routing replay | `FAMILY.supports_routing_replay` |
| Cohere2 MoE | RL weight sync — no end-to-end sync validated against either pinned server | `FAMILY.weight_sync_refusal` |
| Cohere2 MoE | lazy loading — no lazy load of the Command A+ checkpoint has been checked against `from_pretrained` | `FAMILY.supports_lazy_loading` |
| Nemotron-H | RL weight sync — both pinned engines serve the release, but no sync into either is validated | `FAMILY.weight_sync_refusal` |
| Nemotron-H | training the composite through the release's modeling file — its forward hands the text tower no `seq_idx` and reads no `image_grid_hw` | `FAMILY.remote_composite_refusal` |
| Qwen3-Next | RL weight sync — both pinned engines load the per-expert keys the gather emits, but no sync into either is validated | `FAMILY.weight_sync_refusal` |
| Muse Spark Open | expert TP — `experts.post_expert_norm` normalizes each expert's whole output before its routing weight, so the sum of the shards' partial outputs after the combine is another function; refused at load ([Muse Spark](../models/muse-spark.md#what-is-refused)) | `FAMILY.expert_tp_refusal` |
| Muse Spark Open | image rows — no row has carried `MuseSparkProcessor`'s pixel inputs to the vision tower; refused before the load ([Muse Spark](../models/muse-spark.md#what-is-refused)) | `FAMILY.image_rows_refusal` |
| Muse Spark Open | expert LoRA over the NVFP4 release's frozen banks — no merge folds a delta into the packed experts and no pinned engine serves the family's adapters; refused off `config.json`, before the process groups ([NVFP4 release](../models/muse-spark.md#nvfp4-release)) | `FAMILY.frozen_expert_lora_refusal` |

There is a second class of restrictions on weight syncing that is not covered by that table. It is
keyed on model type and engine.

Each client has a list of model types that its pinned release cannot take an online update for. It is
called `UNSERVABLE_MODEL_TYPES` and is in `halo/weight_sync/clients/`. `reject_unsyncable_model` then
refuses that model and backend combination when the trainer is constructed, and the error message
quotes the fact from the loader.

The SGLang list is longer than the vLLM list because Laguna and Step-3.7 only sync on vLLM. See
[Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves) for the full
list and the reason for each.

The attention side is handled by each axis on its own. `TP_SHARDABLE_ATTENTION_CLASSES` is the list of
families that can be sharded with TP ([TP](tensor-parallelism.md#supported-models)). The Ulysses
wrapper registry is the list of families that can be split with CP
([CP](context-parallelism.md#supported-model-architectures)). See
[Callbacks](../training-methods/callbacks.md#balancingbiascallback) for router balancing per family.

## EP grouping

`ep_size` must evenly divide `num_experts`, because DeepEP dispatch assumes the same number of
experts on every rank.

`reject_unsupported_model` checks this against `config.json` at the top of `load_distributed_model`,
and raises before the process groups and meta shell are even created.
`EPConfig.finalize_expert_assignment` also checks it, but later, once the EP groups exist.

`ep_group_size` must evenly divide the NVLink domain for node-local EP. For `ep_scope="global"`, the
bound is the world (the stage under PP). Divisibility is necessary there but not sufficient, because
the group must also tile the world, or the stage, as equal contiguous per-domain blocks
([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).

If you are running on a single 8-GPU node, every pure-EP job is DP=8, and changing `ep_size` only
changes how many DeepEP dispatch groups you have.

![EP groups: world 4 at ep_size 2 forms two 2-rank DeepEP dispatch groups, each rank owning 16 of 32 experts while still reading its own batch (dp 4); ranks holding the same expert slice are DP replicas averaged after the backward](../assets/diagrams/ep_group_hierarchy.png)

With 32 experts, world size 4 and `ep_size=2` you get two EP groups, each with 2 GPUs. Each GPU
holds 16 experts, and DP is 4.

If EP is node-local, consecutive ranks are assigned within a domain. If EP is cross-node
(`ep_scope="global"`) the column-block layout is used (see
[Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).

With `ep_scope="auto"`, Halo uses node-local EP if `ep_group_size <= nvlink_domain_size`, otherwise
it uses cross-node EP. You can also force NVLink-only groups with `"node"`, or use `"global"` for
groups that span domains over RDMA.

### Single-domain multi-group EP races and hangs

With `ep_size=4` on 8 GPUs (two 4-rank groups) in a single NVLink domain, the DeepEP combine barriers in
the two groups race with FSDP2's DP-wide NCCL collectives. Here the unit is the NVLink domain, not the OS
node. On NVL72 that is the whole rack.

On 8×B300, measured against a clean `ep8` control, both DeepEP backends fail, but in different ways. The
`legacy` buffer (DeepEP V1) deadlocks deterministically at about step 2, with `DeepEP timeout check failed`
followed by `cudaErrorLaunchFailure`. The `elastic` buffer, which is the default (DeepEP V2), faults with
`CUDA error: Invalid access of peer GPU memory over nvlink`. The problem is not affected by whether
gradient checkpointing is enabled, and `CUDA_DEVICE_MAX_CONNECTIONS=1` (which is set in the images) does
not cover it either.

`ParallelismConfig.is_racy_single_domain_multigroup_ep` is true when you have a single NVLink domain,
`ep_size > 2`, and `ep_group_size < nvlink_domain_size`. It keys on `ep_group_size`, not `ep_size`.

`parallelism_rules._reject_single_domain_multigroup_ep` rejects these configs when they are created,
before the model is loaded, including a config you built yourself.

The race is not fixed by deferring the cross-replica average. FSDP2 still shards the non-expert
parameters over all ranks on the domain, because `is_deferred_dp` only engages across domains. So the
reduce-scatter from FSDP2 is over the entire domain, while each combine is over a subset of it.

The safe single-node pure-EP shapes are either one group or 2-rank groups:

- When `ep_size` matches the number of GPUs in the job, you form a single group. `ep4` on 4 GPUs runs
  clean (this is the online-GRPO shape where the training GPUs join EP and the rest are reserved for a
  separate vLLM server). But `ep4` on 8 GPUs races.
- `ep_size == gpus_per_node` forms a single group across the node (`ep8` on 8 GPUs).
- `ep_size == 2` forms many 2-rank groups and runs clean.

With 8 GPUs, the only way to use a 4-way expert split is EP+ETP (`ep4 + etp2`). The gate accepts it because `ep_group_size` then fills the domain, even though the dispatch groups that DeepEP creates are still 4 ranks wide. `make bench` measures it, and the GPU test matrix runs `ep2 + etp4` ([ETP validation rules](expert-tensor-parallelism.md#validation-rules)).

Attention TP does not get around the gate. It does not change `ep_group_size`, so `ep4 + tp2` is rejected for the same reason that bare `ep4` is.

### Multi-node multi-group EP is supported

When a job has several EP groups across nodes (`num_ep_groups > 1`), the groups act as data-parallel
replicas. That can be node-local EP across domains, or a cross-node EP group that is replicated
within a larger cluster. Halo avoids the race condition here by keeping every backward-time
collective inside the EP group and doing the cross-replica DP average in a single sweep after the
backward pass. On two 8-GPU machines, node-local `ep8×2` matched single-group `ep16` in a run before
1.2.0 ([Verified topologies](multi-node.md#verified-topologies)).

This sweep applies to every shape with more than one EP group, including the single-node ones (`ep2`,
`ep2+tp2`). [Multi-Node → deferred cross-replica sync](multi-node.md#deferred-cross-replica-sync)
describes how it works.

## Quick start

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=8 --use_grouped_gemm=true
```

The recipe pins the per-expert loop for ep16, but for ep8 grouped GEMM is faster
([Grouped GEMM](../optimization/grouped-gemm.md#grouped-vs-the-loop-path)).

The EP patching and gradient sync are automatic. If you are using EP from Python, pass
`parallelism_config=ParallelismConfig(ep_size=8)`. `trainer.save_model()` gathers the expert slices,
and `trainer.cleanup_ep()` destroys the DeepEP buffers (the workspaces used by MoK under
`moe_backend: mok`) before exit.

## Configuration

The EP-related flags (`expert_parallel_size`, `ep_scope`, `nvlink_domain_size`, `use_grouped_gemm`,
`ep_buffer_backend`, `moe_backend`, the `fp32_*` masters and `fp32_grad_reduce`) are described in
[Configuration reference → ParallelismConfig](../reference/configuration-reference.md#parallelismconfig)
together with their defaults. `save_sharded_ep` is covered under the
[checkpoint flags](../reference/configuration-reference.md#model-checkpoint-and-from-scratch-flags).

Set `bf16=True`. If your activations don't fit in memory, also set `gradient_checkpointing=True`. Otherwise
leave it off, as disabling GC is the single biggest lever you have to increase throughput
([Maximizing achieved TFLOPS](../optimization/throughput-benchmarks.md#maximizing-achieved-tflops)). If you
set `gradient_checkpointing=True`, the trainer calls `enable_scoped_gradient_checkpointing()` and then sets
`args.gradient_checkpointing=False` to prevent HF Trainer from turning it back on.

**`fp32_grad_reduce`** upcasts the router gradient (which is always reduced) and the expert cross-replica
gradient (only if `num_ep_groups > 1`) to fp32 for the reduction, then downcasts back to bf16 for the write.
Enable it for EP runs that use many ranks or multiple nodes, because reducing in bf16 is lossy and the error
increases with the number of ranks.

### Precision control

| Flag | Scope | Effect |
|---|---|---|
| `fp32_router` | Router/gate weights | FP32 master. In a family that upcasts at use, such as DeepSeek-V4 or Inkling, the routing matmul runs in FP32 everywhere. Otherwise it runs in the dtype that the router weight has at the forward. That is FP32 wherever no FSDP2 group casts it: `ep_group_size > 1`, `fsdp_shard_ep1_experts: false`, a frozen router whose dtype no trainable parameter shares (the wrap leaves it out of its shard groups), and any run that FSDP2 does not wrap (one rank, TP at `data_parallel_size == 1`, an unwrapped copy). It is BF16 under FSDP2's `param_dtype` where FSDP2 wraps an `ep_group_size == 1` router under `fsdp_shard_ep1_experts`, which gets its own shard group |
| `fp32_experts` | Expert weights | FP32 master, BF16 compute. No effect when FSDP2 manages the replicated experts (`fsdp_shard_ep1_experts` at `ep_group_size == 1`). Set `fsdp_shard_ep1_experts: false` to get fp32 expert masters there |
| `fp32_non_ep_params` | Attention, embed, norm | FP32 master, BF16 compute |

Only the EP layers look at `fp32_router` and `fp32_experts`. If you set either and your model has no EP layer (a dense model, a family that doesn't have one, or `use_grouped_gemm: false` at `ep_group_size == 1`), the run is refused at load.

Training checkpoints save these masters in fp32, but exports write them in bf16 ([What gets saved](../reference/checkpoints.md#what-gets-saved)). When the model is constructed, the checkpoint's values for these masters are restored before the EP layers adopt them, through a single shared selector (`halo/model_loading/parallel/fp32_masters.py`, [Load precision](../models/README.md#load-precision)).

`fp32_non_ep_params: true` always implies `fp32_router: true`. All model families except Gemma 4 place the router inside the EP layer, and the upcast skips the EP layer, so with this you get an FP32 master for all non-expert weights.

**Gemma 4: `fp32_non_ep_params` is refused under EP at load**, before the model is even built, because
the family spec sets `supports_fp32_non_ep_params=False`. In this family the router (`Gemma4TextRouter`)
is part of the parent decoder layer, and the norms re-emit activations at weight dtype. So with the fp32
upcast, DeepEP would get fp32 tokens to send over its 2-byte transport.

`fp32_router` is also a no-op here for the same reason, and it warns. The router is outside the EP
layer, so it stays in BF16. Only `fp32_experts` has an effect.

Setting `bf16=True` turns on AdamWBF16 automatically. It uses 6 bytes per parameter instead of 12, and
it applies stochastic rounding when writing the weights. AdamWBF16 takes precedence over the
dtype-grouped optimizer, so `fp32_non_ep_params` does not select the optimizer. The mix is handled by
AdamWBF16 itself. It uses the fused stochastic-rounding kernel for its bf16 parameters and the standard
in-place AdamW for its fp32 parameters ([BF16 Optimizer](../optimization/bf16-optimizer.md)).

## DeepEP backend

[DeepEP](../infrastructure/deepep.md) covers installation, buffer sizing, transport and fabric tuning. An
EP run has to account for the following:

- **One dispatch ceiling.** It is enforced at config time against the declared budget, and again at buffer
  sizing:

    - Cross-node (Gin) dispatch is capped by `HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK` (default 8192, `0`
      disables). Above that, an EFA proxy-GIN dispatch wedges without raising. Intra-node NVLink dispatch
      has no cap of its own, but with the default `elastic` backend, ep8 deadlocks from about 64k tokens
      per rank. gpt-oss-20b ep8 trains at 65,536 on `ep_buffer_backend: legacy` and at 49,152 on either
      ([DeepEP → Transport backend](../infrastructure/deepep.md#transport-backend)).

    If you're running `ep_scope=global` across multiple NVLink domains, on
    [AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa) for example, the DeepEP
    Gin cap is what limits your `per_device_train_batch_size` × sequence length. See
    [DeepEP → Dispatch token ceiling](../infrastructure/deepep.md#dispatch-token-ceiling) for how the
    config-time budget is derived.

- **The number of tokens dispatched per rank is `per_device_train_batch_size × tokens-per-sequence`**. For
  DPO, SMPO and reward it is doubled, because the chosen and rejected sequences are forwarded together. It
  does not depend on `num_generations` or `gradient_accumulation_steps`. And since the buffer is per-rank,
  increasing `ep_size` does not reduce it. Instead, limit the length of a single sequence. Set
  `per_device_train_batch_size = 1` if you have long sequences, and cap `max_length` for SFT or the rollout
  budget for RL.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` composes with the `ElasticBuffer`**, but it reduces
  throughput with EP ([measured](../optimization/throughput-benchmarks.md#allocator-expandable-segments)), so
  only use it if the run does not fit in memory without it.
- **Dtype contract** (`halo/distributed/expert_parallel/deepep/dispatcher.py`): `topk_weights` must be FP32
  and contiguous. Token tensors keep their dtype across dispatch and combine. The wire zero-pads the feature
  dimension to a multiple of 256 and slices it back symmetrically (GPT-OSS pads its hidden size from 2880 to
  3072), so the gradients are exact.
- **`ep_buffer_backend: legacy`** selects the V1 CUDA-IPC `deep_ep.Buffer`. It is numerically identical, but
  is only compatible with intranode EP. It is rejected at config time if the EP group spans nodes, if the
  dispatch width exceeds 8 NVLink peers or `gpus_per_node`, or if the number of ranks is not one of the rank
  counts for which DeepEP ships a tuned `Config`.

## Mixture-of-Kittens backend

`moe_backend: mok` uses [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) (commit `f3a8bd2`)
instead of DeepEP and the grouped GEMMs. One megakernel per direction runs the routing exchange, all the
routed SwiGLU experts and the weighted combine over NVLink symmetric memory
(`halo/distributed/expert_parallel/mok.py`). The router, bias balancing, routing replay and the family's
shared expert all stay on Halo's path.

- **Families** declare it on their spec (`MoEFamilySpec.supports_mok`), and only Qwen3 MoE and Qwen3.5/3.6 MoE do.
  Halo refuses any other family, including Qwen3-Next, and any model with no MoE block Halo wraps, before loading the
  checkpoint. It also refuses a host without the `mok` package, a run dtype other than bf16 (MoK computes the routed
  experts in bf16 or MXFP8, whatever the run's dtype) and a plain `python` launch, which starts no process group (use
  `torchrun --nproc_per_node=1`). Experts whose hidden or intermediate size is not a multiple of 256 or whose
  activation is not SiLU are refused when the layer is built.
- **Refused at config time:** `expert_parallel_size` other than 1, 4 and 8 (MoK's schedule is also built for 16, 32 and
  64, which no test trains), an EP group spanning NVLink domains, TP, expert TP, CP, PP, expert LoRA, `fp32_experts`,
  `use_grouped_gemm: false`, a non-default `ep_buffer_backend`, and FSDP2-managed experts (`expert_parallel_size: 1`
  needs `fsdp_shard_ep1_experts: false`). Halo also refuses a run that declares no token budget, online SDPG whose hint
  template inserts the answer, which no field bounds, and any low precision on the experts but MoK's MXFP8 recipe below.
  Several EP groups in the one NVLink domain of a single-domain job are refused as under DeepEP, because no MoK test
  runs them. Use one group instead (`expert_parallel_size` at the domain's size, or a job of that many GPUs).
- **MXFP8.** With `lowp_precision: fp8`, `lowp_backend: native` and `lowp_backward_precision: fp8` (and
  `lowp_apply_dense_mlp: false`), the forward, dgrad and wgrad run on MoK's MXFP8 kernels. The format is e4m3
  with an e8m0 scale per 32 elements, the same one that simulated `fp8` trains and that `quantize_to_lowp.py`
  exports. Any other low-precision setting on the experts is refused. Each bank is cast once per optimizer
  step, in the layer's own layout, without a transpose first. The transposed cast of that layout is what MoK
  does normally, so it produces the same bits as casting MoK's layout. The autograd node carries the
  backward-layout cast from the forward to the backward, because the backward cannot ask the cache under
  saved-tensor hooks. The per-step cache holds both layouts in addition to the bf16 bank, and the two layouts
  together take 2 bytes per parameter. Measured as below, with the cast done again every step, MXFP8 runs at
  0.84×, 0.98× and 1.08× DeepEP bf16 on Qwen3-30B-A3B's shapes, 0.93×, 1.02× and 1.15× on the gpt-oss-like one
  and 0.84×, 1.04× and 1.19× on DeepSeek-V3's.
- **Memory.** MoK uses more memory than DeepEP, because it keeps all of the routed activations in its ring
  and, in bf16, also has to transpose all of the banks on every call. On one layer of DeepSeek-V3's experts
  with EP 4 (64 local experts, 5.3 GiB of bf16 banks per rank), the MXFP8 cache uses an additional 5.4 GiB.
  With 4,096 tokens per GPU, the peak memory per step is 23.0 GiB with MoK bf16, 22.4 GiB with MoK MXFP8 and
  12.0 GiB with DeepEP bf16. With 16,384 tokens per GPU, the peaks are 33.8, 35.1 and 16.5 GiB.
- **Fixed buffers.** MoK allocates its buffers once, and the number of tokens must be the same on all of the
  ranks. Halo therefore pads every forward to the token budget of the run, rounding up to the nearest multiple
  of 512. The budget is the row length of the trainer times the number of rows in the largest batch. The row
  length is `max_length`, or `max_train_row_tokens` for environment GRPO, or the prompt plus completion
  budgets for online and offline GRPO. The batches that are compared are the training batch, the evaluation
  batch if the config schedules an evaluation (`eval_strategy` or `eval_on_start`) and the reference
  precompute batch if `precompute_ref_log_probs` is set (`precompute_ref_batch_size`, or the evaluation batch
  if it is not set). The padding rows get a zero router weight, so they don't move any output or gradient.
  They do, however, still get dispatched and computed, so a batch that is shorter than the budget costs the
  same as a full one. A larger evaluation or precompute batch adds its cost to every training step, and the
  config warns about that. A forward that goes over the budget on any rank, like an unscheduled `evaluate()`
  on a larger batch, raises on every rank of the group, because the group agrees on the largest number of
  tokens once per forward (in every MoE layer if `HALO_EP_CAPACITY_DEDUP=0`). A packed GRPO micro-batch
  contains multiple rows, so a `packed_microbatch_tokens` that is larger than the budget is refused when the
  trainer is constructed. A round whose rows cannot be packed into `steps_per_generation` bins of the budget
  raises on every rank when the round is planned. The loss forward for a slot contains only the rows for that
  slot's bin, so no bin within the budget can exceed it.
- **Schedule and ring.** Halo sizes a rank's schedule to the most rows any routing can send it. Each local
  expert's rows are rounded up to 256 (`_schedule_capacity_multiplier`). The schedule has to be this large
  because MoK traps in its kernel, with no message, if a rank is routed more than its schedule holds, and
  MoK's default schedule only holds half of the rows in the group. MoK allocates all routed activations at the
  size of its ring, and Halo saves these activations for the backward pass. They take
  `(hidden + 3 × intermediate) × 2` bytes per row per layer in bf16, and about half that in MXFP8, which saves
  these activations as e4m3 with an e8m0 scale for every 32 elements. A rank's ring is twice its even share,
  `2 × capacity × top_k` rows, and a rank that is routed more than this replays it.
- **Costs Halo adds:** MoK always runs a shared expert, which Halo gives zero weights to, and which costs
  about 1/top-k more expert FLOPs. In bf16, Halo transposes the expert banks into MoK's layout and back again
  on every call (`halo/kernels/batched_transpose.py`). In MXFP8, where the banks are cast once per optimizer
  step, only the weight gradients are transposed back. MoK's backward pass returns the weight gradient for
  every bank, and Halo transposes all of them back on each call, whether or not the bank is being trained, so
  frozen experts, as in attention-only LoRA, do not skip this work.
- **Lifecycle.** The layer builds `MoKExperts` instead of its DeepEP dispatcher. It has no parameters, and MoK
  computes from the layer's own expert banks, so saving, merging, weight syncing and resuming all read the
  same tensors as on the DeepEP path. The layer's first forward runs a single zero token forward and backward
  through MoK before the `ep.mok` span starts, so that the transposes compile and MoK's kernels load outside
  of it. `cleanup_ep` releases MoK's workspaces.
- **Communication SMs** each way are set according to the width of the experts, using `_mok_config`. MoK uses
  40/28 by default, which is 4-14% slower on B300. Halo uses 48 SMs up to an intermediate size of 1024, 42 up
  to 2048, and 36 above that, because narrow experts are communication-bound.
- **Measured** in Halo's EP4 layer on B300 (one MoE layer forward and backward, DeepEP bf16 as the baseline):
  MoK bf16 runs Qwen3-30B-A3B's experts at 0.81×, 0.90× and 0.98× DeepEP bf16 at 4,096, 8,192 and 16,384
  tokens per GPU. On a Qwen3 block it runs at 0.78-0.87× at a gpt-oss-like shape (3072/3072, 32 experts) and
  0.61-0.82× at DeepSeek-V3's. These ratios don't account for gradient checkpointing, which causes a full
  forward pass through MoK (including the exchange) during recomputation, instead of the replay of dispatch
  and combine ([Gradient-checkpoint dispatch replay](#gradient-checkpoint-dispatch-replay)) that DeepEP does.
- **Install.** The Blackwell image builds `mok` at `f3a8bd2` for SM103 (`MOK_ARCH`, one architecture per
  build), so it is refused on B200, which is SM100 ([Docker](../infrastructure/docker.md#building)).

## Gradient synchronization

With one EP group, gradients are synchronized in three ways:

- **Non-EP parameters** are reduce-scattered through FSDP2's `fully_shard` over the DP world, with EP
  modules in `ignored_params`.
- **Router and replicated parameters** are run on the local batch before the all-to-all, so their
  gradients are synced by `all_reduce(SUM) / world_size` in hooks (`register_post_accumulate_grad_hook`,
  `halo/distributed/expert_parallel/moe_layer/grad_sync.py`). When accelerate's
  `GradientState.sync_gradients` is False (accumulation steps), the hooks skip the sync. Under reentrant
  checkpointing, a hook fires once per nested backward. The average absorbs the repeated calls, because
  it is linear in the gradient, but a layer that gets recomputed K times runs K all-reduces of its router
  and shared-expert gradients.
- **Expert parameters** need no collective, because the DeepEP backward has already aggregated them
  within the EP group. Their sync is a divide by `world_size / expert_tp_size`, and it happens once per
  optimizer step in the trainer's post-backward sweep (`_run_deferred_grad_sweep`, called from the clip
  or, if clipping is off, from the optimizer's step pre-hook). It never happens in a hook. Under
  reentrant checkpointing, the backward is re-entered once per segment, so a divide that ran every time a
  hook fired would divide the earlier segments K times. The sweep divides every accumulated expert
  gradient, so a bank that is idle in the sync microbatch but accumulated earlier still gets its gradient
  divided. If a bank has no accumulated gradient, it keeps `grad=None` and the optimizer skips it
  (`EPConfig.runs_post_backward_sweep`, off only without peers or under `fsdp_shard_ep1_experts`).

When you have more than one EP group, the layers don't register hooks. These topologies need a
cross-replica `all_reduce(SUM)`, and a post-accumulate hook can't do that, because it only fires on a
rank that accumulated a gradient. If a rank received no tokens in its dispatch for a layer, its
replicas would be stuck in a collective that it never enters.

`EPConfig.sweep_reduces_across_replicas` makes all of these shapes, including single-node ones, use the
[post-backward sweep](multi-node.md#deferred-cross-replica-sync). The one exception is
`ep_group_size == 1` with `fsdp_shard_ep1_experts`, where the experts are already part of FSDP2.

**Expert-only training** (native expert LoRA, or only the experts unfrozen) means that no part of the
model before the first MoE layer requires a gradient. A rank that received no tokens for its experts
from the dispatch would then compute a constant there, so its backward would skip the DeepEP
collectives its peers enter. That would mean a hang in a barrier, mispaired collectives, or no gradient
on that rank's loss.

To avoid this, `_rank_uniform_dispatch_input` makes such a dispatch input a grad-requiring leaf in a
grad-enabled training forward when `ep_size > 1`. That way, all the ranks create the same
dispatch/combine graph. The gradient of that leaf is discarded afterwards. The cost is one
dispatch-backward all-to-all and the input-gradient path of the expert compute, in the first such layer
of each forward.

**Gradient clipping** is custom because of the distributed experts. The logic is in
`_compute_global_grad_norm` in `halo/trainers/parallelism/grad_clipping.py`. Each rank computes the squared
norm of its local expert gradients, and `all_reduce(SUM)`s it across the expert-TP group, and then across the
dispatch group. The TP shard norms are batch-`all_reduce(SUM)`ed using `._local_tensor`. The total is
`sqrt(expert² + non_expert² + tp_shard²)`.

No reduction is needed across replicas in different EP groups, because the clip runs the deferred sweep first,
and that leaves the replicas identical. The [striped checkpoint save](../reference/checkpoints.md) relies on
this too. Its writers take layers from different EP groups, so if you change the cadence of the sweep in a way
that leaves the groups unequal at the time of a save, you write a mixed checkpoint.

## Determinism

As long as each EP group is within a single NVLink domain, `full_determinism: true` makes the EP path (dispatch, expert compute, combine) reproducible bit for bit, and that includes the gradients of the expert weights. The rest of the model requires its own deterministic kernels.

`full_determinism` enables torch's deterministic-algorithms flag. Under that flag, the conv backward of the gated-DeltaNet families (Qwen3.5/3.6 MoE, Qwen3-Next, Qwen3.8-Flash-Next, Qwen4-35B-A3B) uses its deterministic path, unless you set `CAUSAL_CONV1D_DETERMINISTIC=0` in the launch environment. The QSA layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B also take the tiled path instead of the [block-sparse kernel](../optimization/flash-attention.md#block-sparse-attention-qwen38-flash-next), which is not deterministic in its dK and dV.

By default DeepEP picks each receive slot with an atomic, so the order in which an expert's tokens arrive
changes from one step to the next, which also changes the order in which the expert weight gradient is
summed (whether you use grouped GEMM or the per-expert loop). Attention, router, norm and embedding
gradients remain bit-identical, but the last bits of every expert weight drift, and two runs diverge
within a few steps.

If torch's deterministic-algorithms mode is on (which is what HF's `Trainer` does for `full_determinism`),
the dispatcher builds the `ElasticBuffer` with DeepEP's `deterministic=True`
(`halo/distributed/expert_parallel/deepep/backends.py`). A prologue kernel then places each received token
according to its source rank and token index. The `legacy` V1 buffer already places tokens by prefix sums,
so it does not need this mode.

The rest of the EP path is already deterministic: grouped GEMM, the fused GLU, the atomic-free permute,
the combine, the per-expert loop (`use_grouped_gemm: false`), whose every `index_add_` call writes each
row at most once, and `ep_size == 1`, which has no dispatch at all.

DeepEP asserts at every dispatch and combine, on both buffers, that deterministic mode is not combined with
`torch.utils.deterministic.fill_uninitialized_memory`. That fill is on by default, whether deterministic mode
is or not. So when deterministic mode is on, the dispatcher disables the fill at the first dispatch. It warns
once, and then leaves the fill off for the rest of the process and for every op, not only EP.

On gpt-oss-20b ep2 at 4,096 tokens per rank (2×B300, 30 steps, Halo 1.1.0 or earlier), the deterministic
dispatch alone costs about 2% of throughput, 14.9k vs 15.1k tokens/s/GPU. The whole `full_determinism` mode
costs about 11%, coming out at 13.4k, and most of that is torch's deterministic kernels. Both costs were
measured on this setup. Runs without the mode use the default dispatch.

**Not supported across NVLink domains.** DeepEP has no deterministic cross-domain (hybrid RDMA)
dispatch, so `full_determinism` is refused for an EP group that spans NVLink domains. The check
happens in the entry script when the config is built, before the load, and again in the trainer
constructor for a hand-built config (`parallelism_rules.reject_cross_domain_determinism`). Keep EP
node-local (`ep_scope: node`) and scale across domains with DP. If you have a multi-node NVLink
fabric, set `NVLINK_DOMAIN_SIZE` to the size of the fabric.

`tests/gpu/parallelism/ep/test_ep_deterministic_expert_grads.py` runs a backward again under
`full_determinism` and requires the loss and every gradient to be bit-identical. It runs GPT-OSS on
every two-rank layout (ep2 at the model's top-k and at top-1, the per-expert loop, the `legacy`
buffer, ep1, and pure ETP) and every other family on ep2.

## Gradient-checkpoint dispatch replay

A checkpointed layer's body is executed twice, and the second time must not touch DeepEP.

A new dispatch would use the same `ElasticBuffer`, which invalidates the handle that the backward node in the
original forward still holds. This corrupts every gradient in the model (without raising any error).

To solve this, `DeepEPDispatcher.dispatch` and `combine` cache the detached results under their `owner` layer
in the first pass. The recompute then replays those results through `ReplayDispatchFunction` and
`ReplayCombineFunction`. The only thing that is recomputed is the expert computation. The backward pass still
calls `buffer.combine()` and `buffer.dispatch()` to communicate gradients.

The cache lives on a `RecomputeScope` in `halo/models/gradient_checkpointing.py`. Each time a checkpoint is
called, it creates a new `RecomputeScope` and enters it on the first and second passes. This way, concurrent
frames do not interfere with each other, and a `no_grad` reference or teacher pass cannot reach a scope that
it did not create.

The recompute releases the cache when it exits. The reentrant checkpoint keeps all scopes alive until the loss
is dropped. Without the release, the receive buffers of a layer would stay alive all the way through the
backward of all later layers.

The recompute is detected from the pass counter of the scope, and not from the grad mode, so the replay works
for both reentrant and non-reentrant checkpointing.

EP still requires `use_reentrant=True`. Halo forces this setting, except when using pipeline parallelism (see
[PP + EP](pipeline-parallelism.md#pp--ep-moe)), in which case the stages use non-reentrant checkpointing.

With non-reentrant checkpointing, recomputation happens lazily, when backward first requires a discarded
tensor. Nothing makes all ranks reach the recomputation in the same order, so they desynchronize. This causes
DeepEP to time out on its barrier with `cudaErrorLaunchFailure`. The abort is unrecoverable, and it is not
raised as an exception. Measured on 2 GPUs, reentrant checkpointing is gradient-exact, with a worst relative
gradient error of 4.3e-05 against no checkpointing across all 155 parameters, while non-reentrant
checkpointing aborts.

If a layer has no gradient-carrying input and is checkpointed with `use_reentrant=True`, it takes one where it
holds a trainable parameter. That is how a tower block that is behind a frozen patch embedding gets trained
(see [Data Parallelism](data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

With [routing replay](../training-methods/async-grpo/objective.md#routing-replay), the recompute
uses the expert selection that was saved in the frame.

The expert-load counters only count the grad-driven original pass of a scope. They are gated on the
outer grad mode captured at invocation, so the recompute never double-counts `moe/*` metrics or
bias-update balancing. A `no_grad` forward through a train-mode checkpointed model (the KL reference
pass in offline GRPO) records nothing either.

With `gradient_checkpointing=True` and EP active, Halo installs scopes automatically. These scopes
follow every later re-enable of gradient checkpointing, because
`enable_scoped_gradient_checkpointing` wraps the model's own `gradient_checkpointing_enable`. This
is necessary for online GRPO, where TRL wraps generation in a `disable_gradient_checkpointing`
context. When that exits, it restores a bare checkpoint from the args, once per step. Any layer that
reaches backward without a scope raises.

## Kernels

By default, expert computations use [Grouped GEMM](../optimization/grouped-gemm.md)
(`torch.nn.functional.grouped_mm`) on SM90+ and otherwise a loop over the experts that accumulates with
`index_add_`. Keep the default, because its gain increases with the number of local experts per rank
(`num_experts / ep_size`), and the loop is never faster in the measured grid
([Grouped GEMM guide](../optimization/grouped-gemm.md#grouped-vs-the-loop-path)).

The expert GLU combine (SiLU, tanh-GELU and the clamped SwiGLUs in GptOss, DeepSeek-V4, GLM-5 Next and
Step-3.7) is a fused Triton kernel on every expert path (`halo/kernels/fused_glu.py`). `HALO_FUSED_GLU=0`
forces the eager version. Liger is the default, and you don't gain anything measurable from `torch.compile` on
top of it on EP MoE models ([torch.compile](../optimization/torch-compile.md)).

A layer with a real dispatch group (`ep_size > 1`) traces the kernel its family resolves on its first
forward, before that forward's dispatch (`_warm_expert_kernels`). It runs one grad-enabled pass with a
backward and one under `no_grad`, outside inference mode, so a first forward under
`torch.inference_mode()` still warms the backward kernels a later training forward runs. A layer under
`moe_backend: mok` runs none of this warm-up and warms MoK's kernels instead
([Mixture-of-Kittens backend](#mixture-of-kittens-backend)).

Every grouped-GEMM path, at any `ep_size`, also warms the routing sort, forward and backward, at the layer's
`top_k` and local expert count (`warm_route_sort_kernels`, `halo/kernels/moe_route_sort.py`). The permute's
backward and the weighted unpermute's forward and backward are warmed too (`warm_permute_kernels`,
`halo/kernels/moe_permute.py`).

One token count is enough to warm every dispatch size. These kernels take their row, block and slot counts
with `do_not_specialize`, so Triton compiles no separate binary per class of them (1, a multiple of 16, or
neither). The weighted unpermute's backward takes its routing-weight-gradient switch the same way, so the one
warm compile also serves routing weights that need no gradient.

On CUDA, the routing sort is the counting sort at every `ep_size`. It is sized by the receive counts or, at
`ep_size` 1, by every slot, whereas the torch construction's argsort would pick its kernels by the slot count.
Under `lowp_backend: native`, the warm-up also runs the padded sort, with the host readback that an `ep_size`
1 layer sizes it by, and the permute's padded gather ([Grouped GEMM](../optimization/grouped-gemm.md)).

A first launch also loads its kernel, since CUDA lazy-loads. `index_select` has a separate kernel for an index of up
to 16 rows, so the routing sort's backward uses `gather` to read the gate-weight gradient, which is one kernel at
every receive size. The token permute and GptOss's expert-bias gather use `index_select`, so the permute warm-up
also launches it with an index of one row and of seventeen, at the run dtype and at fp32, the expert biases' dtype
under `fp32_experts` (`_warm_index_select`).

The bf16 grouped GEMM's forward and input gradient each choose between two CUTLASS tiles based on the mean rows per local expert, which follow the routing. The small tile is used for 128 rows or fewer ([Grouped GEMM](../optimization/grouped-gemm.md#tile-selection)). So the same pass runs the layer's own expert FFN, forward and backward, at one row per local expert and at 129 (`_warm_expert_gemm`). The expert adapters are on in this pass even if that first forward has them off.

The backward of this pass computes the gradients of the expert parameters, not just the tokens', so it includes the backward of the expert-bias gather, which is not on the tokens' path. That backward is the one-hot GEMM ([Grouped GEMM](../optimization/grouped-gemm.md#backward-of-a-duplicate-index-gather)), and it runs at those two receive sizes ([Limitations](#limitations)).

Under `lowp_backend: native`, the pass runs the FFN a third time, at 128 rows per local expert, the last of them a padding row, in the layout the padded sort passes to the GEMMs (`seed_aligned_layout`). With `lowp_backward_precision: fp8`, it also warms DeepGEMM's weight-gradient kernel for each trainable expert bank (`warm_fp8_wgrad`).

The warm-up runs on zeros, and its backward is run under identity saved-tensor hooks and leaves no gradient.
The LoRA dropout in the expert FFN uses the RNG, so the warm-up for the GEMM restores the RNG afterwards.

The warm-up is run inside the gradient-checkpointed block. The recompute of that block restores the RNG to
region entry, and without the identity hooks its non-reentrant form would recompute the whole block in the
middle of the forward.

Without the warm-up, a cold kernel is compiled or loaded between `dispatch` and `combine`. All the peers in
the group are already inside DeepEP's barrier at this point. The barrier's budget bounds rank skew, not idle
time.

When `ep_size == 1`, the dispatcher is a no-op, and there is no barrier. The grouped path still does the whole
warm-up, because the receive is the micro-batch's tokens, and their number determines the GEMM tile and the
`index_select` kernel. A rank that first loads one of those in a later step stalls the expert-TP reduce, or
the next collective in FSDP.

The only part of the warm-up that is skipped when there is no dispatch group is the separate activation pass,
because the GEMM warm-up runs the expert FFN, which already runs the activation.

## Model loading

`ep_lazy_loading` builds the model shell with parameters on the meta device and real buffers (`accelerate.init_empty_weights(include_buffers=False)`), and then streams the expert slice for each rank straight from safetensors. The loader is `load_ep_model`, in `halo/model_loading/parallel/ep.py`. The expert-key plan is in `lazy_plan.py`, the per-expert fuser in `expert_fuser.py`, and the shared materializer in `halo/model_loading/lazy_safetensors/`.

The shell is created with the dtype of the run, not the dtype in the checkpoint's config, and float parameters are streamed in that dtype. A float buffer is kept in its stored dtype, unless the fp32 pins of the model family name it (GLM-5 Next's `e_score_correction_bias`). In that case it is loaded in fp32, the same as `from_pretrained`. Parameters with a configured master are read and fused in FP32 instead ([Load precision](../models/README.md#load-precision)).

A per-expert checkpoint, whether it is a per-expert hub or the output of `unfuse_moe_experts.py`, is read
local-only and fused on each rank. If you are using `text_only_model`, then all the keys in the multimodal
checkpoint, including the per-expert ones, get their `language_model.` segment dropped, so that the fuser can
find the fused parameter that it is meant to feed in the text-only class.

The eager fallback only replays the masters that are selected, after the HF model has been constructed. It
uses the same checkpoint mapping and expert layout. Masters that are stored in FP32 must be read a second
time. Masters that are in BF16 safetensors are promoted from the values that are already loaded, without
re-reading their payload.

With `fp32_experts`, FP32 replay materializes the full expert bank before the EP slice. The bank takes twice
the expert bytes of BF16, plus the temporaries used for the conversion. All the eager EP paths (EP, EP+CP,
EP+TP, ETP) stage the full bank on every admitted CPU rank, and then slice it before moving it to the GPU. For
Qwen3-30B-A3B, the eager load at `ep2 × tp2` uses about 34 GiB per GPU, against about 62 GiB with the whole
bank on the GPU. `max_concurrent_loading` limits the number of admitted ranks per node. The lazy path does not
stage the full bank, because it only reads the expert slice for each rank.

The buffers must be real tensors, because a config-less rotary that is built on meta loses its `inv_freq` for
good. It gets the value from constructor arguments that it never stores.

The `from_pretrained(device_map="meta")` route leaves a model's non-persistent buffers on meta. To fill them
in, it builds a twin of the model from the config alone, and then grafts the twin's buffers onto the model.

If the architecture is not one this route can place, the model is built from the config alone. If that fails,
the load raises. It does not fall back to `from_pretrained`, because a `from_pretrained` call inside a meta
context still streams the whole checkpoint into host RAM.

Tensors that are missing from the checkpoint are randomly initialized. This includes the `score` head of a
reward or classification model that is built on top of a base LM checkpoint. The random initialization is done
through the `_init_weights` of the nearest `PreTrainedModel` above the missing tensor, which is the same
dispatch that `from_pretrained` uses. The towers of a composite model therefore initialize their own
parameters. Because the run seeds all ranks the same way, every rank draws the same values.

If some but not all of a module is missing, the load raises an error, because initializing the module would
overwrite the part that did load. A tied shadow (`lm_head.weight`) is left to the `tie_weights()` call after
the model is loaded.

If a parameter or buffer is still on the meta device when it reaches device placement, the load raises an
error too, because filling in either would cause you to train or score on uninitialized memory that is
different on each rank.

Halo also checks the disk side, because a checkpoint can be silently read with a ranged read even if
its shapes are different from the config.

- Every materialized tensor is checked to have the same shape as the live target.
- If a fused expert axis is longer than the number of experts in the config, the load raises an error
  before the read.
- A per-expert fusion must cover the complete contiguous range of experts on the rank and must
  contain both GLU halves.
- Keys that don't exist in the model are logged as a warning, once.
- If two keys in the checkpoint map to the same tensor, Halo raises an error.

The per-rank reads go through the same rank-consensus seam as the save side, so if a shard is torn on one
rank, the whole world fails with the real disk error, instead of the other ranks being left hanging at their
next collective.

With the lazy load, every planned tensor is kept on the GPU until the FSDP2 wrap shards the non-expert
tensors. Before the stream, `reject_oversized_load` (`halo/model_loading/lazy_safetensors/materialization.py`)
adds up what the load would leave on the device: this rank's slices of the experts, the experts that the fuser
will stack from a checkpoint that has one tensor per expert, float parameters at the run's dtype or fp32 as
masters, and buffers at their dtype. If that number is higher than the total device memory
(`torch.cuda.get_device_properties(...).total_memory`, 267.7 GiB on a B300, where `nvidia-smi` reports 275,040
MiB), the load raises on every rank through the same rank-consensus seam, with both numbers, and asks for a
larger `expert_parallel_size` (or `pipeline_parallel_size`). The check only refuses a load that could not fit,
so it doesn't leave any margin, and a load that is just under the total can still run out of memory while it
streams.

The sum does not include the heads that are initialized for keys that are not in the checkpoint, the storage
that the pipeline stage drops, the transient read copies, or the memory that is already on the device. The
last category includes the memory of other processes and, for the lazy loading of an
[MTP head](../optimization/mtp-heads.md), which uses the same check in EP and FSDP2, the memory of the trunk
that was already loaded.

## Checkpointing

| Mode | Writers | Output | Loading |
|---|---|---|---|
| **Gathered** (default) | one rank per node at the default, streaming | HF-standard, auto-sharded | `from_pretrained()` |
| **Sharded** (`save_sharded_ep`) | every rank, in parallel | Per-rank files | `merge_ep_shards.py` first |

**Gathered:** the expert gather is an `all_gather`, so every rank has to take part, but only a **writing
rank** keeps the tensors. On a shared FS, `HALO_CHECKPOINT_WRITERS_PER_NODE` controls how many ranks per node
write ([Environment variables](../reference/configuration-reference.md#environment-variables)). With the
default of `1`, that is global rank 0 on a single node, and the first rank of each node on multiple nodes,
with the layers striped across them. On per-node storage, local rank 0 of each node writes the whole
checkpoint. The RL weight sync is different, because it delivers each layer to the forwarding rank alone
([Rollout Servers](../infrastructure/rollout-servers.md#streaming-and-quiesce)).

`retain` is applied inside the expert gather too, so a non-writing rank participates in every collective but
returns `{}` without doing the layout work that comes afterwards (per-expert split, re-interleave, transpose +
`contiguous`, host copy). The expert-axis gather itself also receives into a single preallocated buffer. Both
of these bound the transient memory on every rank that does not keep anything.

A gathered save streams into a `StreamingShardWriter`, one chunk at a time. The non-expert tensors go out
first, then one EP layer per chunk, and the save ends with `close_as_hf_checkpoint()`.

At any time the save uses host RAM for the current chunk, the part it is currently filling, and one part for
each background write thread (`save_max_shard_size`; `HALO_CHECKPOINT_WRITE_THREADS`). It does not hold the
whole checkpoint in RAM. Under the stripe, each writer uses memory for its own current layer and parts
([Checkpoints](../reference/checkpoints.md)).

By arithmetic, if you write in line at the default `5GB` part size, the peak on the writer is about 12 GB for
gpt-oss-120b (`ep8`) and about 21 GB for Qwen3.5-397B-A17B (`ep64`). Each write thread adds up to one part.

The gathered saves of plain FSDP2, CP and TP go through the same writer, via
`stream_gathered_checkpoint`, and they stream the model out one decoder layer at a time.

**Sharded** saves give you more write bandwidth, because all N ranks write their own slice in
parallel, so the pause during the save is bounded by a single rank's shard.

They don't save memory. A sharded save uses more host memory per node than a gathered one, because
each local rank buffers its own slice. For a gathered save at the default there is one writer per
node, and the EP layers are written round-robin over those writers.

You can't load a sharded save directly. You must run `merge_ep_shards.py` before resuming from it or
serving it. The merge also carries the optimizer shards and their meta, so resuming from the merged
directory is exact on the topology the save was made on. It hard-links the optimizer shards and meta
when the output is on the same filesystem as the input. A later training save into either directory
replaces the linked files rather than writing through them
([Checkpoints & Resume](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).

`save_max_shard_size` does not apply to these files, because a per-rank shard is a single file by design and
the limit only applies to the gathered save. To bound the size of the merged artifact, use
`merge_ep_shards.py --max_shard_size`.

**Sharded** writes out `model-{rank:05d}-of-{world_size:05d}.safetensors` files, along with an index that
carries `ep_size`. `reject_unmergeable_ep_sharded_save()` rejects sharded saves at trainer construction, and
again at save time, if any of the following is true:

- `ep_group_size != world_size`, `expert_tp_size > 1`, or CP.
- You have native expert LoRA or use `merge_expert_lora_on_save`.
- The `model_type` is not claimed by any family spec, or the load converted names that the gathered save
  reverts through transformers' save-side revert (Step-3.7 Flash, a SigLIP tower, a vendor namespace). The
  merge streams key by key and cannot apply that revert.
- The model has external tables (Qwen3.8-Flash-Next's n-gram tables), which the merge has no model to read
  from.
- You have a non-shared, multi-node filesystem.
- The model has no EP layers (dense, or MoE without EP layers). Every save would be a normal gathered
  checkpoint, and a planned merge would wait for shards that never arrive.

PP refuses `save_sharded_ep` on its own gate, because the per-rank format does not carry the stage layer
offset. The merge raises if the shard set is incomplete.

```bash
python scripts/after_training/merge_ep_shards.py --input_dir checkpoint --output_dir merged
```

EP is a **Path B** mode for resuming. It is not possible to load the gathered HF checkpoint into the
EP-fused tree, so the trained weights are loaded when the model is constructed. The training scripts
point the model source at the checkpoint, and the checkpoint loader raises if the live model was
constructed from anything else.

The checkpoint loader then restores the adapters, and the optimizer, scheduler and balancing biases
are restored from the trainer state. The model source is not pointed at a checkpoint saved with
`merge_expert_lora_on_save`, which instead resumes from the base model and its `resume_adapter/`
([Merge-on-save checkpoints](../reference/checkpoints.md#merge-on-save-checkpoints)). An unmerged
sharded save is refused at resume resolution and as a model source. `load_best_model_at_end` is also
refused for an EP full fine-tune. Export the best checkpoint instead. See
[Checkpoints & Resume](../reference/checkpoints.md) for the details.

**Non-EP parameters in EP+TP saves** take three routes: DTensor attention parameters go through
`full_tensor()`, hand-sliced non-DTensor parameters (GptOss `sinks`) are all-gathered over the TP
group, and replicas come from rank 0. All ranks must enter the collectives, even though only one
writes.

## Limitations

**Trainers.** No trainer refuses EP or the `ep_size == 1` grouped-GEMM EP layers.
Online and async GRPO raise at construction for each family whose spec declares a
`weight_sync_refusal` ([Per-family EP restrictions](#per-family-ep-restrictions)).
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) has the matrix.

**Models.** EP is supported on the wrapped families in the [table above](#supported-models), under the
per-family restrictions. A run with `ep_group_size > 1` on a dense model or a MoE with no family spec is
refused at load, before the process groups (`reject_ep_without_family`), and one that still patches no MoE
layers raises.

**Axis combinations.** EP can be combined with one of TP, CP, ETP or PP, and with none of them under
`moe_backend: mok`. [Supported combinations](README.md#supported-combinations) has the allowlist and the
topology rules on top of it.

**Kernel warm-up.** GptOss's expert-bias gradient is a single cuBLAS GEMM contracting over the receive, and cuBLAS
picks the kernel based on the receive's length. The [warm-up](#kernels) only runs it at its own receive sizes, so a
rank can still load a new kernel for it mid-step the first time its receive falls in a new size class.

**Replica start.** With more than one EP group, the copies of a parameter that the groups hold (the expert shards,
and under [deferred DP](multi-node.md#deferred-cross-replica-sync) the non-expert shards too) are not broadcast at
startup, unlike HSDP's replicas ([Data Parallelism → HSDP](data-parallelism.md#hsdp-hybrid-sharded-data-parallel)).
Weights read from the checkpoint are identical everywhere. Values each rank draws from its own RNG (a LoRA adapter,
native expert LoRA included, or an added embedding row) start identical only because every rank is seeded alike, as
the training scripts do. A Python-API run that seeds ranks differently trains those copies apart.

**Knobs.** Everything below raises unless the verdict says otherwise.

| Knob | Under EP | Gate |
|---|---|---|
| QLoRA / `load_in_4bit` | rejected — the EP loaders materialize plain de-quantized weights, losing `Params4bit` | `model_loading/parallel/load_rules.py` |
| fp32 training (`bf16: false`) | rejected at `expert_parallel_size > 1` — DeepEP's buffer carries 2-byte tokens; FP32 storage comes from the `fp32_*` masters ([Precision control](#precision-control)) | `reject_unsupported_run` |
| `use_peft` / LoRA | attention adapters are fine. A PEFT `LoraLayer` **inside** an EP layer, or wrapped **around** one (PEFT's `target_parameters` route), is rejected. Expert LoRA must go through the native grouped adapters | `reject_peft_lora_in_ep_layers` |
| expert LoRA | rejected with `expert_tp_size > 1` at config time, before the checkpoint is downloaded. It is also rejected under [TP](tensor-parallelism.md#limitations), alongside `save_sharded_ep`, and beside a LoRA on either half of a [tied embedding pair](../optimization/peft.md#tied-embedding-pairs). A `modules_to_save` copy that splits the pair, or that both halves share (`ensure_weight_tying`), requires `merge_expert_lora_on_save: true`. A `merge_lora` gather under ETP raises | `_reject_expert_tp`, `reject_lora_under_tp`, `reject_unexportable_tied_embedding_lora`, `halo/checkpoint/parallel/ep.py` |
| `use_grouped_gemm: false` | drops the EP layers at `ep_group_size == 1`; peeled expert-LoRA targets then raise rather than silently vanish | `reject_unrealized_expert_lora` |
| `fsdp_reshard_after_forward` | rejected — the backward all-gather can race the DeepEP combine | `_reject_fsdp_settings` |
| `use_hsdp` | rejected — EP already shards over the EP group | `_reject_hsdp` |
| `bf16_optimizer: false` with a stock AdamW `optim` | rejected at optimizer build ([why](../optimization/bf16-optimizer.md#usage)); `fp32_non_ep_params: true`, `muon` and `flash_adamw` build | `reject_stock_adamw_on_mixed_params` |
| `ref_model` (explicit) | warned — the reference is never parallelized, so every rank holds a whole dense replica; its log-probs match the policy's up to kernel numerics | `warn_unparallelized_reference` |
| `init_from_scratch` | accepted at any `ep_size` and with ETP ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws) | `model_loading/parallel/sharded_init.py` |
| `accelerate launch` | rejected — EP requires `torchrun`; the same rejection covers a grouped-GEMM MoE at `ep_size == 1` | `load_rules.py`, `reject_custom_parallelism_under_accelerate` |
| `save_sharded_ep` | needs a single EP group spanning the world; every rejection is listed under [Checkpointing](#checkpointing) | `reject_unmergeable_ep_sharded_save` |
| `gradient_checkpointing` | supported; `use_reentrant` is forced to `True`, non-reentrant under PP ([rule](../optimization/flash-attention.md#usage)). `gradient_checkpointing_kwargs.every_n_layers` selects the checkpointed decoder layers exactly as on the plain path (lifted out of the kwargs at the EP enable seam and at every re-enable). Rejected for a family whose spec declares `supports_gradient_checkpointing=False` | `_install_ep_gradient_checkpointing` |
| `ep_lazy_loading` | honored on every EP path (EP, EP+CP, EP+TP, pure ETP), while PP+EP always loads stage by stage from safetensors. It falls back to `from_pretrained` + patch when there is no local safetensors snapshot to load from, when the checkpoint is natively quantized (except gpt-oss's MXFP4 release and Mistral Small 4's static-FP8 release, which the lazy loader decodes to bf16 while reading, see `lazy_decodes_mxfp4` and `lazy_decodes_static_fp8` on their specs: [GPT-OSS](../models/gpt-oss.md#configs), [Mistral4](../models/mistral4.md)), or when the lazy loader cannot read its expert layout (`supports_lazy_loading=False` on its spec). Under `init_from_scratch`, it selects the draw of each rank's slice over the draw of the whole model ([Pre-training](../training-methods/pretraining.md#random-initialization)). Both draws and the fallback are the EP paths that `max_concurrent_loading` throttles | `agree_lazy_load`, `load_ep_model` (`halo/model_loading/parallel/ep.py`) |
| `use_liger_kernel` | supported. `swiglu`/`geglu` are off by default only for an **upstream** applier, whose expert-FFN swap the EP layers replace (an explicit `liger_kernel_config` request is honored but inert there). A Halo spec patches the dense and shared-expert MLPs, which the EP layers adopt unchanged, so its fused GLU stays on. RMSNorm, RoPE and CE/FLCE are unaffected by EP | `halo/model_loading/liger/dispatch.py` |
| `moe_balancing` | `aux_loss` is inert (with a warning) on families whose EP layer severs the aux path. `bias_update` raises where nothing carries the bias, and also where the family has no checkpoint slot to export it (Qwen3, Qwen3.5/3.6, Qwen3-Next, Qwen3.8-Flash-Next, Mistral4, Cohere2 MoE). `bias_update_transient` is the trainer-only opt-in for these, and its bias reaches no export. Both bias modes are downgraded to `none` under on-policy weight-sync RL | `callbacks/balancing.py` |
| `full_determinism` | supported within one NVLink domain ([Determinism](#determinism)); rejected for an EP group spanning domains | `parallelism_rules.py` |
| `packing`, `padding_free`, `torch_compile`, `lowp_precision`, `dataset_num_proc` | not gated under EP; `moe_backend: mok` narrows `lowp_precision` ([Mixture-of-Kittens backend](#mixture-of-kittens-backend)) | — (`_reject_mok` under `moe_backend: mok`) |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'deep_ep'` | Install DeepEP ([deepep.md](../infrastructure/deepep.md)) |
| `EP group size (N) must divide world size (M)` / `… the NVLink domain (M)` | Use a size dividing `world_size` (cross-node) or `nvlink_domain_size` (node-local) |
| `DeepEP NVLink barrier timeout` then `cudaErrorLaunchFailure` abort, under GC | `use_reentrant=False` reached the EP path. The trainer forces `True`, so this only happens if you call `enable_scoped_gradient_checkpointing` directly. Do not pin `false` |
| OOM | Enable GC; raise EP size (each doubling roughly halves per-GPU expert memory) |

The [EP-only table](../optimization/throughput-benchmarks.md#ep-only-batch-scaling) has gpt-oss-20b's peak memory per
EP degree on 8× B300, which grows with sequence length and batch.

## Adding a new model

Follow [Adding a Model → Add EP support](../models/adding-a-model.md#add-ep-support). The per-PR
EP correctness gate (gpt-oss-20b, EP=2 against the undistributed forward) is
`torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_modes_vs_reference.py --model gpt_oss_20b --mode ep`;
a new family's EP=2-vs-stock row in `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py` comes from its
`TINY_MOE_FAMILIES` entry.
