# Expert Parallelism (EP)

EP distributes MoE experts across GPUs to cut per-GPU expert memory while keeping full data
parallelism. EP is orthogonal to DP: unlike CP, TP and ETP it never reduces `data_parallel_size`.
Every GPU loads different data and holds a different expert slice; tokens reach the right experts via
DeepEP all-to-all.

Use it when expert layers exceed single-GPU memory. Why the tokens-per-expert count sets the speed of
every expert GEMM:
[GPU Training Theory → Rows per expert in an MoE layer](../reference/gpu-training-theory.md#rows-per-expert-in-an-moe-layer).

EP requires [DeepEP](https://github.com/deepseek-ai/DeepEP), or on B300 the opt-in
[`moe_backend: mok`](#mixture-of-kittens-backend), and has no NCCL fallback. FSDP2 syncs the
non-EP gradients, and the EP layers and the trainer sync the rest
([Gradient synchronization](#gradient-synchronization)). [Expert Tensor
Parallelism](expert-tensor-parallelism.md) further shards each expert's FFN inside the EP group.

Every family's EP layer subclasses `EPMoELayerBase` (`halo/distributed/expert_parallel/moe_layer/layer.py`),
which owns construction and the forward: dispatch, expert compute, combine. Expert compute, routing,
gradient-sync hooks, native expert LoRA, the balancing bias and the collective half of the checkpoint
export are one mixin each in `moe_layer/`. The export's layout half is model-side: each family's
`MoEFamilySpec.expert_layout`, applied by `to_hub_expert_tensors` (`halo/models/moe/expert_layout.py`) in
the gather and in `merge_ep_shards.py` alike. Callers reach the layers through `named_ep_layers(model)`.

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

Source of truth: `MOE_LAYER_MAP` in `halo/distributed/expert_parallel/families/roster.py`, built from its
explicit import of every family class.

- **Bailing / Ling** need `trust_remote_code=True` and have no aux router loss; under EP they balance
  through the gate's native `expert_bias` (`moe_balancing: auto` resolves to `bias_update`), so the
  gate trains unfrozen ([Bailing → Router balancing](../models/bailing.md#router-balancing)).
- **LoRA** targets attention through PEFT and the experts through the native grouped adapters, which
  take the expert names listed in `lora_target_modules`. Attention adapters are replicated across EP
  ranks; expert adapters are rank-local and gathered on save.

    The grouped adapters honor `r` / `alpha` / `dropout` / `use_rslora`, with `r` a multiple of 8 for
    the grouped GEMM's stride. A knob with no grouped implementation (`use_dora`,
    `lora_target_parameters`) is rejected, so it never applies to the attention half alone
    ([PEFT](../optimization/peft.md#moe-models--expert-targets-and-full-trained-modules)).

### Per-family EP restrictions

A family declares ten capabilities, nine on its `MoEFamilySpec` and one on its EP layer, all on by
default; a family turning one off is the whole restriction. Every family absent from the table inherits the
defaults and runs the full EP surface but `moe_backend: mok`, which is off unless a family declares
`supports_mok`, as Qwen3 MoE and Qwen3.5/3.6 MoE do ([Mixture-of-Kittens backend](#mixture-of-kittens-backend)).
The table is pinned against the specs and classes by `tests/cpu/parallelism/test_docs_limitation_tables.py`.

| Family | Restricted capability | Declaration |
|---|---|---|
| Bailing MoE / Ling | transient balancing bias — routing runs entirely inside the hub gate, so bias-update balancing requires the native `expert_bias` slot and raises rather than falling back to a trainer-only side-buffer ([MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)) | `_supports_transient_balancing_bias` |
| Gemma 4 MoE | routing replay | `FAMILY.supports_routing_replay` |
| Gemma 4 MoE | `fp32_non_ep_params` — refused at load ([Precision control](#precision-control)) | `FAMILY.supports_fp32_non_ep_params` |
| Inkling | RL weight sync — no sync into either pinned engine's Inkling loader validated | `FAMILY.weight_sync_refusal` |
| Inkling 2 | RL weight sync — no sync into either pinned engine's Inkling 2 loader validated; `rollout_adapter_sync` on vLLM pushes none ([Adapter sync](../infrastructure/rollout-servers.md#adapter-sync)) | `FAMILY.weight_sync_refusal` |
| Inkling-2-Mini | RL weight sync and adapter sync — no engine run has served it, and its spec lists no adapter-sync backend | `FAMILY.weight_sync_refusal` |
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

A second class of weight-sync restriction sits outside that table, keyed on the model type and
the engine. Each client declares the model types its pinned release cannot take an online update for
(`UNSERVABLE_MODEL_TYPES` in `halo/weight_sync/clients/`), and `reject_unsyncable_model`
refuses that model+backend pair at trainer construction, quoting the loader fact.

The SGLang client's list is the longer of the two: Laguna and Step-3.7 sync on vLLM only. Full roster
with each reason:
[Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves).

Each axis owns its attention-side support. Which families TP can shard is
`TP_SHARDABLE_ATTENTION_CLASSES` ([TP](tensor-parallelism.md#supported-models)), and which CP can
split is the Ulysses wrapper registry
([CP](context-parallelism.md#supported-model-architectures)). Router balancing per family:
[Callbacks](../training-methods/callbacks.md#balancingbiascallback).

## EP grouping

`ep_size` must divide `num_experts` exactly; DeepEP dispatch assumes an equal number of
experts on every rank. `reject_unsupported_model` raises off `config.json` at the top of
`load_distributed_model`, before the process groups and the meta shell.
`EPConfig.finalize_expert_assignment` re-checks it once the EP groups exist.

`ep_group_size` must divide the NVLink domain (node-local). Under `ep_scope="global"` the bound is
the world (the stage under PP), and divisibility alone is not enough: the group must also tile it as
equal contiguous per-domain blocks ([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).

On a single 8-GPU node every pure-EP job is DP=8; what changes is how many DeepEP dispatch groups
form.

![EP groups: world 4 at ep_size 2 forms two 2-rank DeepEP dispatch groups, each rank owning 16 of 32 experts while still reading its own batch (dp 4); ranks holding the same expert slice are DP replicas averaged after the backward](../assets/diagrams/ep_group_hierarchy.png)

With 32 experts, world 4 and `ep_size=2`, two EP groups of 2 GPUs form, each GPU holds 16 experts, and
DP is 4. Node-local EP assigns consecutive ranks within a domain; cross-node EP (`ep_scope="global"`)
uses the column-block layout ([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).

`ep_scope="auto"` picks node-local when `ep_group_size <= nvlink_domain_size`,
else cross-node. `"node"` forces NVLink-only groups; `"global"` spans domains over RDMA.

### Single-domain multi-group EP races and hangs

Inside one NVLink domain (not one OS node; on NVL72 the domain is the rack), `ep_size=4` on
8 GPUs (two 4-rank groups) makes the groups' DeepEP combine barriers
race FSDP2's DP-wide NCCL collectives.

Both backends fail, with different symptoms, measured on 8×B300 against a clean `ep8` control. The
`legacy` buffer (DeepEP V1) deadlocks deterministically at about step 2 (`DeepEP timeout check failed`, then
`cudaErrorLaunchFailure`); the `elastic` default (V2) faults with `CUDA error: Invalid access of peer
GPU memory over nvlink`. Gradient checkpointing on or off does not change this, and
`CUDA_DEVICE_MAX_CONNECTIONS=1` (baked into the images) does not cover it.

The predicate is `ParallelismConfig.is_racy_single_domain_multigroup_ep`: one NVLink domain,
`ep_size > 2` and `ep_group_size < nvlink_domain_size`. It keys on `ep_group_size`, not `ep_size`.
`parallelism_rules._reject_single_domain_multigroup_ep` rejects the shape at config
construction, before the model loads, hand-built configs included. Deferring the cross-replica
average does not help here. On one domain FSDP2 still shards the non-expert parameters over every
rank, as `is_deferred_dp` engages only across domains, so its reduce-scatter spans the whole domain
while each combine spans a subset.

The safe single-node pure-EP shapes form one group or 2-rank groups:

- `ep_size` equal to the job's GPU count forms a single group. `ep4` on 4 GPUs runs clean (the
  online-GRPO shape where training GPUs join EP and a separate vLLM server holds the rest); `ep4` on 8
  races.
- `ep_size == gpus_per_node` forms one group across the node (`ep8` on 8).
- `ep_size == 2` forms many 2-rank groups, clean.

The only 4-way expert split left on 8 GPUs is EP+ETP (`ep4 + etp2`). The gate accepts it because
`ep_group_size` then fills the domain, although its DeepEP dispatch groups stay 4 ranks wide.
`make bench` measures it and the GPU test matrix runs `ep2 + etp4` ([ETP validation rules](expert-tensor-parallelism.md#validation-rules)). Attention TP does not help:
it leaves `ep_group_size` untouched, so `ep4 + tp2` is rejected exactly like bare `ep4`.

### Multi-node multi-group EP is supported

Across nodes, multiple EP groups (`num_ep_groups > 1`) are data-parallel replicas: node-local
EP across domains, or a cross-node EP group replicated within a larger cluster. Halo avoids the
race there by keeping every backward-time collective inside the EP group and deferring the
cross-replica DP average to one post-backward sweep. Node-local `ep8×2` matched
single-group `ep16` on two 8-GPU machines in a run before 1.2.0
([Verified topologies](multi-node.md#verified-topologies)).

That sweep covers every shape holding more than one EP group, the single-node ones (`ep2`,
`ep2+tp2`) included. Mechanism:
[Multi-Node → deferred cross-replica sync](multi-node.md#deferred-cross-replica-sync).

## Quick start

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=8 --use_grouped_gemm=true
```

The recipe pins the per-expert loop for its own ep16; at ep8 grouped GEMM is faster
([Grouped GEMM](../optimization/grouped-gemm.md#grouped-vs-the-loop-path)).

EP patching and gradient sync are automatic. Programmatically, pass
`parallelism_config=ParallelismConfig(ep_size=8)`; `trainer.save_model()` gathers expert slices, and
`trainer.cleanup_ep()` destroys DeepEP buffers (MoK's workspaces under `moe_backend: mok`) before exit.

## Configuration

The EP flags (`expert_parallel_size`, `ep_scope`, `nvlink_domain_size`, `use_grouped_gemm`,
`ep_buffer_backend`, `moe_backend`, the `fp32_*` masters, `fp32_grad_reduce`) and their defaults:
[Configuration reference → ParallelismConfig](../reference/configuration-reference.md#parallelismconfig);
`save_sharded_ep`:
[checkpoint flags](../reference/configuration-reference.md#model-checkpoint-and-from-scratch-flags).

Training args: `bf16=True`, and `gradient_checkpointing=True` where activations do not fit: GC off is the
largest throughput lever ([Maximizing achieved TFLOPS](../optimization/throughput-benchmarks.md#maximizing-achieved-tflops)).
With GC the trainer calls `enable_scoped_gradient_checkpointing()` and sets
`args.gradient_checkpointing=False` so HF Trainer does not re-enable it.

**`fp32_grad_reduce`** upcasts the router gradient (always reduced) and the expert cross-replica
gradient (only when `num_ep_groups > 1`) to fp32 for the collective and writes back bf16. A bf16
reduction is lossy and its error grows with the rank count, so enable it for many-rank or multi-node EP.

### Precision control

| Flag | Scope | Effect |
|---|---|---|
| `fp32_router` | Router/gate weights | FP32 master. The routing matmul runs at the dtype the router weight holds at the forward: FP32 wherever no FSDP2 group casts it (`ep_group_size > 1`, `fsdp_shard_ep1_experts: false`, a frozen router whose dtype no trainable parameter shares, which the wrap leaves out of its shard groups, and any run FSDP2 does not wrap: one rank, TP at `data_parallel_size == 1`, an unwrapped copy); BF16 under FSDP2's `param_dtype` where FSDP2 wraps an `ep_group_size == 1` router under `fsdp_shard_ep1_experts`, which takes its own shard group |
| `fp32_experts` | Expert weights | FP32 master, BF16 compute. No effect when FSDP2 manages replicated experts (`fsdp_shard_ep1_experts` at `ep_group_size == 1`) — set `fsdp_shard_ep1_experts: false` for fp32 expert masters there |
| `fp32_non_ep_params` | Attention, embed, norm | FP32 master, BF16 compute |

`fp32_router` and `fp32_experts` are read only by the EP layers: a run that builds none (a dense model, a family with no EP layer, `use_grouped_gemm: false` at `ep_group_size == 1`) is refused at load.

Training checkpoints keep these masters in fp32 and exports write them bf16
([What gets saved](../reference/checkpoints.md#what-gets-saved)).

Construction restores their checkpoint values before the EP layers adopt them, through one shared
selector (`halo/model_loading/parallel/fp32_masters.py`): [Load precision](../models/README.md#load-precision).

`fp32_non_ep_params: true` unconditionally implies `fp32_router: true`: every family except Gemma 4
keeps its router inside the EP layer, which that upcast skips, so the implication keeps every
non-expert weight an FP32 master.

**Gemma 4: `fp32_non_ep_params` under EP is refused at load**, off the family spec's
`supports_fp32_non_ep_params=False` and before the model is built. Its router (`Gemma4TextRouter`)
lives in the parent decoder layer and its norms re-emit activations at weight dtype, so the upcast
would feed fp32 tokens into DeepEP's 2-byte transport.

`fp32_router` is a warned no-op there for the same reason, since the router is outside the EP layer
and stays BF16. Only `fp32_experts` applies.

AdamWBF16 is auto-enabled with `bf16=True` (6 vs 12 bytes per parameter, stochastic rounding on the
weight write) and takes precedence over the dtype-grouped optimizer, so `fp32_non_ep_params` does not
pick the optimizer. AdamWBF16 handles the mix itself: bf16 parameters take the fused
stochastic-rounding kernel, fp32 parameters the standard in-place AdamW
([BF16 Optimizer](../optimization/bf16-optimizer.md)).

## DeepEP backend

[DeepEP](../infrastructure/deepep.md) owns installation, buffer sizing, transport and fabric tuning.
What an EP run has to plan around:

- **One dispatch ceiling**, refused at config time off the declared budget and re-checked at buffer
  sizing:

    - Cross-node (Gin) dispatch caps at `HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK` (default 8192, `0`
      disables), above which an EFA proxy-GIN dispatch wedges without raising. Intra-node
      NVLink dispatch has no cap of its own, but the default `elastic` backend deadlocks ep8 from about
      64k tokens per rank; gpt-oss-20b ep8 trains at 65,536 on `ep_buffer_backend: legacy` and at 49,152 on
      either ([DeepEP → Transport backend](../infrastructure/deepep.md#transport-backend)).

    The Gin cap is the binding limit on `per_device_train_batch_size` × sequence length for any
    `ep_scope=global` run spanning more than one NVLink domain
    ([AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)). How the config-time
    budget is derived: [DeepEP → Dispatch token ceiling](../infrastructure/deepep.md#dispatch-token-ceiling).

- **The dispatched count is `per_device_train_batch_size × tokens-per-sequence`**, doubled for DPO,
  SMPO and reward, which forward chosen and rejected together. It does not scale with
  `num_generations` or `gradient_accumulation_steps`, and the buffer is per-rank, so raising
  `ep_size` does not lower it. Bound the single-sequence length: `per_device_train_batch_size = 1`
  for long sequences, and cap SFT `max_length` or the RL rollout budget.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` composes with the `ElasticBuffer`** but costs
  throughput under EP, so set it only to fit
  ([measured](../optimization/throughput-benchmarks.md#allocator-expandable-segments)).
- **Dtype contract** (`halo/distributed/expert_parallel/deepep/dispatcher.py`): `topk_weights` must be FP32
  contiguous; token tensors keep their dtype across dispatch/combine. The wire zero-pads the feature
  dimension to a multiple of 256 and slices it back symmetrically (GPT-OSS pads its hidden size 2880
  to 3072), so gradients are exact.
- **`ep_buffer_backend: legacy`** selects the V1 CUDA-IPC `deep_ep.Buffer`: numerically identical,
  intranode only. It is rejected at config time for a cross-node group, a dispatch width above 8
  NVLink peers or above `gpus_per_node`, or a rank count DeepEP ships no tuned `Config` for.

## Mixture-of-Kittens backend

`moe_backend: mok` replaces DeepEP and the grouped GEMMs with [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens)
(commit `f3a8bd2`): one megakernel per direction runs the routing exchange, every routed SwiGLU expert and the weighted
combine over NVLink symmetric memory (`halo/distributed/expert_parallel/mok.py`). The router, bias balancing, routing
replay and the family's shared expert stay on Halo's path.

- **Families** declare it on their spec (`MoEFamilySpec.supports_mok`): Qwen3 MoE and Qwen3.5/3.6 MoE. Any other
  family, Qwen3-Next included, a model with no MoE block Halo wraps, a host without the `mok` package, a run
  dtype other than bf16 (MoK computes the routed experts in bf16 or MXFP8 whatever the run's dtype) and a
  plain `python` launch (it starts no process group; use `torchrun --nproc_per_node=1`) are refused before the
  checkpoint loads; experts whose hidden or intermediate size is not a multiple of 256 or whose activation is not SiLU
  are refused when the layer is built.
- **Refused at config time:** `expert_parallel_size` other than 1, 4 and 8 (MoK's schedule is also built for 16,
  32 and 64, which no test trains), an EP group spanning NVLink domains,
  TP, expert TP, CP, PP, expert LoRA, `fp32_experts`, `use_grouped_gemm: false`, a non-default `ep_buffer_backend`,
  FSDP2-managed experts (`expert_parallel_size: 1` needs `fsdp_shard_ep1_experts: false`), a run that declares no
  token budget, online SDPG whose hint template inserts the answer, which no field bounds, and any low precision on
  the experts but MoK's MXFP8 recipe below. Several EP groups in the one NVLink domain of a single-domain job
  are refused as under DeepEP: no MoK test runs them, and the remedy is one group (`expert_parallel_size` at
  the domain's size, or a job of that many GPUs).
- **MXFP8.** `lowp_precision: fp8`, `lowp_backend: native`, `lowp_backward_precision: fp8` (and
  `lowp_apply_dense_mlp: false`) run MoK's MXFP8 kernels for the forward, dgrad and wgrad: e4m3 with an e8m0 scale per
  32 elements, the format the simulated `fp8` trains and `quantize_to_lowp.py` exports. Any other low-precision
  setting on the experts is refused. Each bank is cast once per optimizer step, in the layer's own layout, whose
  transposed cast is MoK's normal one: the same bits as casting MoK's layout, with no transpose first. The autograd
  node carries the forward's backward-layout cast to the backward, which cannot ask the cache under saved-tensor
  hooks; the per-step cache holds both layouts beside the bf16 bank, 2 bytes a parameter together. Measured as below, with the cast redone every step: 0.84×, 0.98× and 1.08× DeepEP bf16 on Qwen3-30B-A3B's
  shapes, 0.93×, 1.02× and 1.15× on the gpt-oss-like one and 0.84×, 1.04× and 1.19× on DeepSeek-V3's.
- **Memory.** On one layer of DeepSeek-V3's experts at EP 4 (64 local experts, 5.3 GiB of bf16 banks per rank) the
  MXFP8 cache adds 5.4 GiB. A step peaks at 23.0 GiB under MoK bf16 and 22.4 GiB under MoK MXFP8 at 4,096 tokens per
  GPU, against 12.0 GiB on DeepEP bf16, and at 33.8, 35.1 and 16.5 GiB at 16,384: MoK's ring holds every routed
  activation, and the bf16 path transposes every bank on each call.
- **Fixed buffers.** MoK sizes its buffers once and needs the same token count on every rank, so each forward is padded
  to the run's budget rounded up to 512: the trainer's row length (`max_length`, `max_train_row_tokens` for environment
  GRPO, the prompt plus completion budgets for online and offline GRPO) times the rows of the largest batch among the training
  batch, the evaluation batch when the config schedules an evaluation (`eval_strategy`, `eval_on_start`), and the
  reference precompute's under `precompute_ref_log_probs` (`precompute_ref_batch_size`, else the evaluation batch).
  Padding rows carry zero router weight and move no output or gradient, but they are dispatched and computed: a batch
  shorter than the budget pays for the whole of it, and a larger evaluation or precompute batch is paid on every
  training step (the config warns). A forward past the budget on any rank raises on every rank of the group, which
  agrees the largest count once per forward; an unscheduled `evaluate()` on a larger batch is one. Under
  `HALO_EP_CAPACITY_DEDUP=0` the group agrees it in every MoE layer. A packed GRPO micro-batch carries several rows, so a
  `packed_microbatch_tokens` past the budget is refused at construction, and a round whose rows fit no
  `steps_per_generation` bins of the budget raises on every rank when it is planned. The loss forward of a slot
  carries its bin's rows only, so no bin within the budget passes it.
- **Schedule and ring.** A rank's schedule holds the most rows any routing can send it, each local expert's rounded
  up to 256 (`_schedule_capacity_multiplier`): MoK traps in its kernel past it, with no message, and its default
  holds half the group's rows. MoK allocates every routed activation at its ring's size and Halo saves them for the
  backward, `(hidden + 3 × intermediate) × 2` bytes a row per layer in bf16 and about half that under MXFP8, which
  saves them as e4m3 with an e8m0 scale per 32 elements; the ring is twice a rank's even share,
  `2 × capacity × top_k` rows, and a rank routed more replays it.
- **Costs Halo adds:** MoK always runs a shared expert, which Halo gives zero weights (about 1/top-k more expert FLOPs);
  in bf16 the expert banks are transposed to MoK's layout and back on every call
  (`halo/kernels/batched_transpose.py`), and under MXFP8 only the weight gradients transpose back, as each bank is
  cast once per optimizer step. MoK's backward returns every bank's weight gradient and Halo transposes each back on
  every call, whether or not the bank trains, so frozen experts, as under attention-only LoRA, do not skip that work.
- **Lifecycle.** The layer builds `MoKExperts` in place of its DeepEP dispatcher. It holds no parameter and MoK
  computes from the layer's own expert banks, so saves, merges, weight sync and resume read the same tensors as on the
  DeepEP path. Its first forward runs one zero token forward and backward through MoK before the `ep.mok` span, so the
  transposes compile and MoK's kernels load outside it, and `cleanup_ep` releases MoK's workspaces.
- **Communication SMs** each way follow the expert width (`_mok_config`): 48 up to an intermediate size of 1024, 42 up
  to 2048, 36 past it, as narrow experts are communication-bound. MoK's default 40/28 is 4-14% slower on B300.
- **Measured** in Halo's EP4 layer on B300 (one MoE layer forward and backward, DeepEP bf16 as the baseline): MoK bf16 runs
  Qwen3-30B-A3B's experts at 0.81×, 0.90× and 0.98× DeepEP bf16 at 4,096, 8,192 and 16,384 tokens per GPU; on a Qwen3
  block at a gpt-oss-like (3072/3072, 32 experts) and DeepSeek-V3's shape it runs 0.78-0.87× and 0.61-0.82×.
  These ratios leave out gradient checkpointing, whose recompute runs MoK's whole forward again, exchange included,
  where DeepEP replays its dispatch and combine ([Gradient-checkpoint dispatch replay](#gradient-checkpoint-dispatch-replay)).
- **Install.** The Blackwell image builds it at `f3a8bd2` for SM103 (`MOK_ARCH`, one arch per build), so `mok`
  is refused on B200 (SM100) ([Docker](../infrastructure/docker.md#building)).

## Gradient synchronization

Hybrid sync, with one EP group:

- **Non-EP parameters** reduce-scatter through FSDP2's `fully_shard` over the DP world; EP modules
  sit in `ignored_params`.
- **Router and replicated parameters** (`register_post_accumulate_grad_hook`,
  `halo/distributed/expert_parallel/moe_layer/grad_sync.py`): computed on the local batch before
  all-to-all, then `all_reduce(SUM) / world_size`. The hooks skip sync while accelerate's
  `GradientState.sync_gradients` is False (accumulation steps). Under reentrant checkpointing a hook
  fires once per nested backward, which the average absorbs, being linear in the gradient; a layer
  recomputed K times pays K all-reduces of its router and shared-expert gradients.
- **Expert parameters**: the DeepEP backward already aggregates within the EP group, so their sync is a
  divide by `world_size / expert_tp_size`, with no collective. It runs once per optimizer step in the
  trainer's post-backward sweep (`_run_deferred_grad_sweep`, from the clip or, with clipping off,
  the optimizer's step pre-hook), never on a hook: a reentrant recompute re-enters the backward once
  per segment, and a divide repeated per firing would leave the earlier segments divided K times.
  The sweep divides every accumulated expert gradient, so a bank that idles in the sync microbatch
  after accumulating earlier still gets it; a bank with no accumulated gradient keeps `grad=None` and the
  optimizer skips it (`EPConfig.runs_post_backward_sweep`, off only without peers or under
  `fsdp_shard_ep1_experts`).

More than one EP group registers no hooks at all. The cross-replica `all_reduce(SUM)` those
topologies need cannot ride a post-accumulate hook: it fires only where a gradient accumulated, so a
rank whose dispatch delivered no tokens for a layer would leave its replicas hanging in a collective
it never enters.

`EPConfig.sweep_reduces_across_replicas` routes every such shape, single-node included, to the
[post-backward sweep](multi-node.md#deferred-cross-replica-sync). `ep_group_size == 1` under
`fsdp_shard_ep1_experts` is the exception, since FSDP2 already owns those experts.

**Expert-only training** (native expert LoRA, or experts alone unfrozen) leaves nothing upstream of
the first MoE layer requiring a gradient. A rank whose experts received no token would then compute a
constant there, and its backward would skip the DeepEP collectives its peers enter: a barrier hang,
mispaired collectives, or no gradient on its loss at all. `_rank_uniform_dispatch_input` makes such a
dispatch input a grad-requiring leaf in a grad-enabled training forward at `ep_size > 1`, so every
rank builds the same dispatch/combine graph. The leaf's gradient is discarded; the added work is one
dispatch-backward all-to-all and the expert compute's input-gradient path, in the first such layer of
each forward.

**Gradient clipping** is custom because experts are distributed
(`_compute_global_grad_norm`, `halo/trainers/parallelism/grad_clipping.py`). Each rank takes its local
squared expert gradient norm; the TP shard norms are batch-`all_reduce(SUM)`ed via `._local_tensor`;
the expert norms are `all_reduce(SUM)`ed over the expert-TP group, then over the dispatch group; the
total is `sqrt(expert² + non_expert² + tp_shard²)`. Replicas
across EP groups need no reduce: the clip runs the deferred sweep first, which leaves them identical.
The [striped checkpoint save](../reference/checkpoints.md) relies on it: its writers take layers from different EP groups, so a
change to the sweep's cadence that leaves the groups unequal at a save writes a mixed checkpoint.

## Determinism

Under `full_determinism: true` the EP path (dispatch, expert compute, combine) repeats bit for bit,
expert weight gradients included, as long as each EP group sits inside one NVLink domain. The rest of
the model needs its own deterministic kernels. The conv backward of the gated-DeltaNet families (Qwen3.5/3.6 MoE,
Qwen3-Next, Qwen3.8-Flash-Next, Qwen4-35B-A3B) takes its deterministic path under torch's deterministic-algorithms flag,
which `full_determinism` turns on, unless the launch exports `CAUSAL_CONV1D_DETERMINISTIC=0`. The QSA layers of
Qwen3.8-Flash-Next and Qwen4-35B-A3B leave the [block-sparse kernel](../optimization/flash-attention.md#block-sparse-attention-qwen38-flash-next),
whose dK and dV do not repeat, for the tiled path.

DeepEP's default dispatch claims each receive slot with an atomic, so the order an expert's tokens
arrive in changes from step to step, and with it the summation order of the expert weight gradient
(grouped GEMM and per-expert loop alike). Attention, router, norm and embedding gradients stay
bit-identical while every expert weight drifts in its last bits, and two runs diverge within a few
steps. Under torch's deterministic-algorithms mode, which HF's `Trainer` turns on for
`full_determinism`, the dispatcher builds the `ElasticBuffer` with DeepEP's `deterministic=True`
(`halo/distributed/expert_parallel/deepep/backends.py`): a prologue kernel places each received token by
source rank and token index. The `legacy` V1 buffer places tokens by prefix sums already and needs
nothing. The rest of the EP path is deterministic as is: grouped GEMM, the fused GLU, the atomic-free
permute, the combine, the per-expert loop (`use_grouped_gemm: false`), whose every `index_add_` call
writes each row at most once, and `ep_size == 1`, which has no dispatch.

DeepEP asserts at every dispatch and combine, on both buffers, that deterministic mode does not run
beside `torch.utils.deterministic.fill_uninitialized_memory`, which defaults to on whether or not the
mode is. The dispatcher switches the fill off at the first dispatch under the mode, with one warning;
that lasts for the rest of the process and covers every op, not only EP.

The deterministic dispatch alone costs about 2% of throughput (14.9k vs 15.1k tokens/s/GPU), and the whole
`full_determinism` mode about 11% (13.4k), most of it torch's deterministic kernels. Measured on gpt-oss-20b ep2 at
4,096 tokens per rank, 2×B300, 30 steps, Halo 1.1.0 or earlier. Runs without the mode keep the default dispatch.

**Not supported across NVLink domains.** DeepEP's cross-domain (hybrid RDMA) dispatch has no
deterministic mode. `full_determinism` on an EP group spanning domains is refused while the entry
script builds its config, before the load, and again at trainer construction for a hand-built config
(`parallelism_rules.reject_cross_domain_determinism`). Keep EP node-local (`ep_scope: node`) with DP
across domains; on a multi-node NVLink fabric set `NVLINK_DOMAIN_SIZE` to the fabric's size.

`tests/gpu/parallelism/ep/test_ep_deterministic_expert_grads.py` replays a backward under
`full_determinism` and requires the loss and every gradient bit-identical: GPT-OSS on every two-rank
layout (ep2 at the model's top-k and at top-1, the per-expert loop, the `legacy` buffer, ep1, pure
ETP), and every other family on ep2.

## Gradient-checkpoint dispatch replay

A checkpointed layer runs its body twice, and the second run must not touch DeepEP: a fresh dispatch
reuses the same `ElasticBuffer` and invalidates the handle the original forward's backward node
still holds, which corrupts every gradient in the model and raises nothing.

So `DeepEPDispatcher.dispatch` / `combine` cache detached results under their `owner` layer on the first
pass, and the recompute replays them through `ReplayDispatchFunction` / `ReplayCombineFunction`. Only the expert compute is recomputed, and
backward still calls `buffer.combine()` / `buffer.dispatch()` for the gradient communication.

That cache lives on a `RecomputeScope` (`halo/models/gradient_checkpointing.py`), which each
checkpoint invocation creates and both its passes enter, so concurrent frames stay separate and a
`no_grad` reference or teacher pass cannot reach a scope it did not create. The recompute releases the cache as it exits: the reentrant checkpoint
keeps every scope until the loss is dropped, so a layer's receive buffers would otherwise stay alive through
every later layer's backward. The recompute signal is the scope's pass counter, not grad
mode, so replay works in both checkpoint modes.

EP still requires `use_reentrant=True`, and the trainer forces it outside pipeline parallelism, whose
stages run non-reentrant ([PP + EP](pipeline-parallelism.md#pp--ep-moe)). Non-reentrant triggers its
recompute lazily, when backward first needs a discarded tensor. Nothing imposes a common order across
ranks, so they desynchronize and DeepEP's barrier times out with `cudaErrorLaunchFailure`, an
unrecoverable abort that raises nothing. Measured on 2 GPUs, reentrant is gradient-exact (worst
relative gradient error 4.3e-05 vs no checkpointing, across all 155 parameters) and non-reentrant aborts. A layer with no
gradient-carrying input takes one under it where it holds a trainable parameter, which is how a tower
block behind a frozen patch embedding trains ([Data Parallelism](data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

Under [routing replay](../training-methods/async-grpo/objective.md#routing-replay)
the recompute reads the frame's saved expert selection. Expert-load counters record only a scope's
grad-driven original pass, gated on the outer grad mode captured at invocation: the recompute
never double-counts `moe/*` metrics or bias-update balancing, and a `no_grad` forward through a
train-mode checkpointed model (offline GRPO's KL reference pass) records nothing either.

Scopes are installed automatically when `gradient_checkpointing=True` and EP is active, and they
follow every later re-enable: `enable_scoped_gradient_checkpointing` wraps the model's own
`gradient_checkpointing_enable`. Online GRPO depends on this, because TRL wraps generation in
`disable_gradient_checkpointing`, whose exit restores a bare checkpoint from the args once per step.
A layer that entered backward without a scope raises.

## Kernels

Expert compute uses [Grouped GEMM](../optimization/grouped-gemm.md)
(`torch.nn.functional.grouped_mm`) on SM90+ by default; otherwise a per-expert loop accumulates with
`index_add_`. The win scales with local experts per rank (`num_experts / ep_size`): large with many,
smaller with few, and the loop is never faster in the measured grid. Keep the default; the grid is on the
[Grouped GEMM guide](../optimization/grouped-gemm.md#grouped-vs-the-loop-path).

The expert GLU combine (SiLU, tanh-GELU, and the clamped SwiGLUs of GptOss, DeepSeek-V4, GLM-5 Next
and Step-3.7) runs as a fused Triton kernel on every expert path (`halo/kernels/fused_glu.py`;
`HALO_FUSED_GLU=0` forces the eager form). Liger is the default; `torch.compile` adds nothing
measurable on top of it on EP MoE ([torch.compile](../optimization/torch-compile.md)).

Whichever kernel a family resolves, a layer with a real dispatch group (`ep_size > 1`) traces it on
its first forward, before that forward's dispatch (`_warm_expert_kernels`): one grad-enabled
pass with a backward and one under `no_grad`, outside inference mode, so a first forward under
`torch.inference_mode()` still warms the backward kernels a later training forward runs. A layer under
`moe_backend: mok` runs none of this warm-up and warms MoK's kernels instead
([Mixture-of-Kittens backend](#mixture-of-kittens-backend)).

Every grouped-GEMM path,
at any `ep_size`, also runs the routing sort, forward and backward, at the layer's `top_k` and local expert count
(`warm_route_sort_kernels`, `halo/kernels/moe_route_sort.py`), the permute's backward and the weighted unpermute's
forward and backward (`warm_permute_kernels`, `halo/kernels/moe_permute.py`). One token count covers every dispatch
size: the kernels take their row, block and slot counts with `do_not_specialize`, so Triton compiles no separate
binary per class of them (1, a multiple of 16, neither). The routing sort is the counting sort at every `ep_size`
on CUDA, sized by the receive counts or, at `ep_size` 1, by every slot: the torch construction's argsort picks its
kernels by the slot count. The weighted unpermute's backward takes its routing-weight-gradient switch the same way, so the one warm
compile also serves routing weights that need no gradient. Under `lowp_backend: native` the warm-up also runs the
padded sort, with the host readback an `ep_size` 1 layer sizes it by, and the permute's padded gather
([Grouped GEMM](../optimization/grouped-gemm.md)).

A first launch also loads its kernel (CUDA lazy loading).
`index_select` takes a separate kernel for an index of up to 16 rows, so the routing sort's backward reads the
gate-weight gradient through `gather`, one kernel at every receive size. The token permute and GptOss's expert-bias
gather run `index_select`, so the permute warm-up also launches it with an index of one row and of seventeen, at the
run dtype and at fp32, the expert biases' dtype under `fp32_experts` (`_warm_index_select`).

The bf16 grouped GEMM's forward and input gradient pick one of two CUTLASS tiles by the mean rows per local expert,
which follow the routing; the small tile serves 128 rows or fewer
([Grouped GEMM](../optimization/grouped-gemm.md#tile-selection)). So the same pass runs the layer's own expert FFN, forward and backward, at one row per local expert and at 129 (`_warm_expert_gemm`), with the
expert adapters on even when that first forward has them off. Its backward takes the gradients of the expert
parameters as well as the tokens', so it also runs the expert-bias gather's backward, which sits off the tokens'
path: the one-hot GEMM ([Grouped GEMM](../optimization/grouped-gemm.md#the-duplicate-index-gather-trap)), at those two
receive sizes ([Limitations](#limitations)). Under `lowp_backend: native` the pass runs the FFN a third time, at 128
rows per local expert, the last of them a padding row, in the layout the padded sort passes to the GEMMs
(`seed_aligned_layout`). With `lowp_backward_precision: fp8` it also warms DeepGEMM's weight-gradient kernel for each
trainable expert bank (`warm_fp8_wgrad`).

The warm-up's inputs are zeros, and its backward runs under identity saved-tensor hooks. The expert FFN's
LoRA dropout draws, so the GEMM warm-up restores the RNG after it, and its backward leaves no gradient.
The warm-up sits inside the gradient-checkpointed block, whose recompute restores the RNG to region
entry and whose non-reentrant form would otherwise recompute the whole block mid-forward.

Without the warm-up, a cold kernel compiles or loads between `dispatch` and `combine`, where every peer
of the group is already inside DeepEP's barrier, and that barrier's budget bounds rank skew, not
idle time. At `ep_size == 1` the dispatcher is a no-op and there is no barrier, but the grouped path still warms
whole: its receive is the micro-batch's tokens, whose count picks the GEMM tile and the `index_select` kernel, so a
rank first loading one in a later step holds up the expert-TP reduce or FSDP's next collective. Only the separate
activation pass is left to a dispatch group, since the GEMM warm-up's expert FFN runs the activation.

## Model loading

`ep_lazy_loading` builds the model shell with parameters on the meta device and
buffers computed for real (`accelerate.init_empty_weights(include_buffers=False)`), then streams
each rank's expert slice straight from safetensors. The loader is `load_ep_model`
(`halo/model_loading/parallel/ep.py`), with the expert-key plan in `lazy_plan.py`, the per-expert fuser in
`expert_fuser.py` and the shared materializer in `halo/model_loading/lazy_safetensors/`. The shell carries the run's dtype, not the
checkpoint config's. Float parameters stream at that dtype; a float buffer keeps its stored dtype unless the
family's fp32 pins name it (GLM-5 Next's `e_score_correction_bias`), which then loads fp32, as `from_pretrained`
loads it. Configured parameter masters are read and fused at FP32 instead
([Load precision](../models/README.md#load-precision)).

A per-expert checkpoint (a per-expert hub, or `unfuse_moe_experts.py` output) is read local-only and
fused per rank. Under `text_only_model` every key of the multimodal checkpoint drops its
`language_model.` segment, a per-expert one included, which is how the fuser finds the text-only
class's fused parameter it feeds.

The eager fallback replays only selected masters after HF construction, using the same checkpoint
mapping and expert layout. FP32-stored masters need a second read; BF16 safetensors masters
promote the already-loaded values without rereading their payload. Under `fp32_experts`, FP32 replay
materializes the full expert bank before the EP slice: twice the expert bytes of BF16, plus
conversion temporaries. Every eager EP path (EP, EP+CP, EP+TP, ETP) stages this bank on each admitted
CPU rank and slices it before the move to the GPU. That holds Qwen3-30B-A3B's eager load at `ep2 × tp2` to about
34 GiB per GPU, against about 62 GiB with the whole bank on the GPU. `max_concurrent_loading` bounds admitted ranks per
node; the lazy path reads only each rank's expert slice and avoids full-bank staging.

Buffers must be real: a config-less rotary derives `inv_freq` from constructor arguments it never stores, which a
meta build loses irrecoverably. The `from_pretrained(device_map="meta")` route strands the
non-persistent ones on meta, so it builds a config-only twin and grafts them back.

An architecture that route cannot place is built from the config alone. A failure there raises
rather than falling back, since `from_pretrained` inside a meta context still streams the whole
checkpoint into host RAM.

State the checkpoint does not carry (`score` for reward / classification on top of a base LM
checkpoint) is random-initialized through the `_init_weights` of the nearest `PreTrainedModel` above it, exactly as
`from_pretrained` dispatches them, so a composite's tower draws its own parameters; the run's identical seeding makes
every rank draw the same values.

A module only partially absent raises, as initializing it would overwrite the tensors that did load, and a tied
shadow (`lm_head.weight`) is left to the post-load `tie_weights()`. A parameter or buffer that
reaches device placement still on meta raises: filling either would train or score uninitialized
memory that differs on every rank.

The disk side is guarded symmetrically, because a ranged read is silently satisfiable by a checkpoint
whose shapes disagree with the config:

- every materialized tensor's shape is checked against the live target;
- a fused expert axis longer than the config's expert count raises before the read;
- a per-expert fusion must cover the rank's full contiguous expert range with both GLU halves;
- keys matching no model tensor are warned once;
- two disk keys claiming one tensor is refused (an error).

The per-rank reads are fenced through the same rank-consensus seam the save side uses, so a torn
shard on one rank fails the whole world with the real disk error instead of stranding peers at the
next collective.

The lazy load holds every planned tensor on the GPU until the FSDP2 wrap shards the non-expert ones. Before the
stream, `reject_oversized_load` (`halo/model_loading/lazy_safetensors/materialization.py`) sums what the load leaves
on the device: this rank's expert slices, the experts the fuser will stack from a checkpoint stored one tensor per
expert, float parameters at the run's dtype or fp32 as masters, buffers at their dtype. When that sum is above the
device's total memory (`torch.cuda.get_device_properties(...).total_memory`, which on a B300 is 267.7 GiB, where
`nvidia-smi` shows 275,040 MiB) the load raises through the same fence on every rank, with both sizes, and asks for
a larger `expert_parallel_size` (or `pipeline_parallel_size`). It refuses only a load that could not fit, so it takes
no margin, and a load just under the total can still run out of memory while it streams.

The sum leaves out heads initialized for keys the checkpoint lacks, storage a pipeline stage drops, transient read
copies, and memory already on the device: other processes' and, for an [MTP head](../optimization/mtp-heads.md)'s
lazy load, which runs the same check under EP and FSDP2 alike, the trunk loaded before it.

## Checkpointing

| Mode | Writers | Output | Loading |
|---|---|---|---|
| **Gathered** (default) | one rank per node at the default, streaming | HF-standard, auto-sharded | `from_pretrained()` |
| **Sharded** (`save_sharded_ep`) | every rank, in parallel | Per-rank files | `merge_ep_shards.py` first |

**Gathered:** experts are `all_gather`ed (every rank must enter) but only a **writing rank** keeps
the tensors. On a shared FS, `HALO_CHECKPOINT_WRITERS_PER_NODE` ranks per node write
([Environment variables](../reference/configuration-reference.md#environment-variables)): at the default `1`, global
rank 0 on one node and each node's first rank on several, with the layers striped over them. On per-node storage each
node's local rank 0 writes the whole checkpoint. The RL weight sync instead delivers each
layer to the forwarding rank alone ([Rollout Servers](../infrastructure/rollout-servers.md#streaming-and-quiesce)).

`retain` reaches inside the expert gather, so a non-writing rank joins every collective and returns
`{}` without running the layout assembly (per-expert split, re-interleave, transpose + `contiguous`,
host copy) that follows it. The expert-axis gather itself receives into one preallocated buffer.
Both bound the transient memory on every rank that keeps nothing.

The save streams into a `StreamingShardWriter` one chunk at a time, the non-expert tensors first and
then one EP layer per chunk, and finalizes with `close_as_hf_checkpoint()`. Its host RAM holds the
current chunk, the part it is filling and one part per background write thread
(`save_max_shard_size`; `HALO_CHECKPOINT_WRITE_THREADS`), not the whole checkpoint. Under the stripe each writer holds its own current layer and parts
([Checkpoints](../reference/checkpoints.md)). By arithmetic, writing in line at the default `5GB` part size, that peak is about 12 GB on the writer at gpt-oss-120b
(`ep8`) and about 21 GB at Qwen3.5-397B-A17B (`ep64`); each write thread adds up to one part.

The plain FSDP2, CP and TP gathered saves stream through the same writer
(`stream_gathered_checkpoint`), one decoder layer at a time.

**Sharded exists for write bandwidth, not for memory.** N ranks write their own slice in parallel,
so the pause at each save is bounded by one rank's shard. A gathered save at the default has one
writer per node, with the EP layers round-robin over those writers. A sharded save holds more host
memory per node, as every local rank buffers its own slice.

Nothing loads the sharded result directly: `merge_ep_shards.py` must run before resume or serving.
The merge carries the optimizer shards and their meta, hard-linked when the output is on the input's
filesystem, so a resume from the merged directory is exact on the save's topology. A later training save
into either directory replaces the linked files rather than writing through them
([Checkpoints & Resume](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).

`save_max_shard_size` does not apply to these files; a per-rank shard is one file by design. The cap
bounds the gathered save; the merged artifact takes `merge_ep_shards.py --max_shard_size`.

**Sharded** writes `model-{rank:05d}-of-{world_size:05d}.safetensors` plus an index carrying
`ep_size`. `reject_unmergeable_ep_sharded_save()` rejects it at trainer construction (and again at
the save) whenever any of these holds:

- `ep_group_size != world_size`, `expert_tp_size > 1`, or CP;
- native expert LoRA or `merge_expert_lora_on_save`;
- a `model_type` no family spec claims, or a load that converted names the gathered save reverts
  through transformers' save-side revert (Step-3.7 Flash, a SigLIP tower, a vendor namespace; the
  merge streams key by key and cannot apply it);
- a model holding external tables (Qwen3.8-Flash-Next's n-gram tables), which the merge has no model to read from;
- a non-shared multi-node filesystem;
- no EP layers at all (dense, or an MoE without EP layers): every save would be an ordinary
  gathered checkpoint while a planned merge waits for shards that never appear.

PP refuses `save_sharded_ep` on its own gate: the per-rank format carries no stage layer offset. The
merge raises on an incomplete shard set.

```bash
python scripts/after_training/merge_ep_shards.py --input_dir checkpoint --output_dir merged
```

On resume, EP is a **Path B** mode: the gathered HF checkpoint cannot load into the EP-fused tree,
so the trained weights load at model construction. The training scripts repoint the model source at
the checkpoint, and the checkpoint loader raises when the live model was constructed from anything
else.

The loader then restores adapters; optimizer, scheduler and balancing
biases resume from trainer state. A `merge_expert_lora_on_save` checkpoint is the exception to the
repoint: it resumes from the base plus its `resume_adapter/`
([Merge-on-save checkpoints](../reference/checkpoints.md#merge-on-save-checkpoints)). An unmerged
sharded save is refused at resume resolution and as a model source, and
`load_best_model_at_end` is refused under EP full fine-tune (export the best checkpoint instead). See
[Checkpoints & Resume](../reference/checkpoints.md).

**Non-EP parameters in EP+TP saves** take three routes: DTensor attention parameters through
`full_tensor()`, hand-sliced non-DTensor parameters (GptOss `sinks`) all-gathered over the TP group,
and replicas from rank 0. All ranks must enter the collectives even though only one writes.

## Limitations

**Trainers.** No trainer refuses EP or the `ep_size == 1` grouped-GEMM EP layers.
The families whose spec declares a
`weight_sync_refusal` narrow this: online and async GRPO raise at construction for
each of them ([Per-family EP restrictions](#per-family-ep-restrictions)). Matrix:
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility).

**Models.** The wrapped families in the [table above](#supported-models), plus the per-family
restrictions. A `ep_group_size > 1` run on a dense model or a MoE with no family spec is refused at load,
before the process groups (`reject_ep_without_family`), and one that still patches zero MoE layers raises.

**Axis combinations.** EP composes with one of TP, CP, ETP or PP, and with none of them under
`moe_backend: mok`; the allowlist and the topology rules on top of it:
[Supported combinations](README.md#supported-combinations).

**Kernel warm-up.** GptOss's expert-bias gradient is one cuBLAS GEMM contracting over the receive, whose kernel cuBLAS
picks by the receive's length, so the [warm-up](#kernels) runs it at its own receive sizes only and a rank can still
load another kernel for it mid-step the first time its receive falls in a new size class.

**Replica start.** With more than one EP group, the copies the groups hold of a parameter (the expert shards, and
under [deferred DP](multi-node.md#deferred-cross-replica-sync) the non-expert shards too) are not broadcast at
startup, as HSDP's replicas are ([Data Parallelism → HSDP](data-parallelism.md#hsdp-hybrid-sharded-data-parallel)).
Weights read from the checkpoint load identical everywhere; a value each rank draws from its own RNG (a LoRA adapter,
native expert LoRA included, or an added embedding row) starts identical only because every rank is seeded alike, as
the training scripts seed it. A Python-API run that seeds ranks differently trains those copies apart.

**Knobs.** Everything below raises unless the verdict says otherwise.

| Knob | Under EP | Gate |
|---|---|---|
| QLoRA / `load_in_4bit` | rejected — the EP loaders materialize plain de-quantized weights, losing `Params4bit` | `model_loading/parallel/load_rules.py` |
| fp32 training (`bf16: false`) | rejected at `expert_parallel_size > 1` — DeepEP's buffer carries 2-byte tokens; FP32 storage comes from the `fp32_*` masters ([Precision control](#precision-control)) | `reject_unsupported_run` |
| `use_peft` / LoRA | attention adapters are fine; a PEFT `LoraLayer` **inside** an EP layer, or wrapped **around** one (PEFT's `target_parameters` route), is rejected — expert LoRA must go through the native grouped adapters | `reject_peft_lora_in_ep_layers` |
| expert LoRA | rejected with `expert_tp_size > 1` at config time, before the checkpoint downloads; rejected under [TP](tensor-parallelism.md#limitations), alongside `save_sharded_ep`, and beside a LoRA on either half of a [tied embedding pair](../optimization/peft.md#tied-embedding-pairs). A `modules_to_save` copy that splits the pair, or that both halves share (`ensure_weight_tying`), requires `merge_expert_lora_on_save: true`. A `merge_lora` gather under ETP raises | `_reject_expert_tp`, `reject_lora_under_tp`, `reject_unexportable_tied_embedding_lora`, `halo/checkpoint/parallel/ep.py` |
| `use_grouped_gemm: false` | drops the EP layers at `ep_group_size == 1`; peeled expert-LoRA targets then raise rather than silently vanish | `reject_unrealized_expert_lora` |
| `fsdp_reshard_after_forward` | rejected — the backward all-gather can race the DeepEP combine | `_reject_fsdp_settings` |
| `use_hsdp` | rejected — EP already shards over the EP group | `_reject_hsdp` |
| `bf16_optimizer: false` with a stock AdamW `optim` | rejected at optimizer build ([why](../optimization/bf16-optimizer.md#usage)); `fp32_non_ep_params: true`, `muon` and `flash_adamw` build | `reject_stock_adamw_on_mixed_params` |
| `ref_model` (explicit) | warned — the reference is never parallelized, so every rank holds a whole dense replica; its log-probs match the policy's up to kernel numerics | `warn_unparallelized_reference` |
| `init_from_scratch` | accepted at any `ep_size` and with ETP ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws) | `model_loading/parallel/sharded_init.py` |
| `accelerate launch` | rejected — EP requires `torchrun`; the same rejection covers a grouped-GEMM MoE at `ep_size == 1` | `load_rules.py`, `reject_custom_parallelism_under_accelerate` |
| `save_sharded_ep` | needs a single EP group spanning the world; every rejection is listed under [Checkpointing](#checkpointing) | `reject_unmergeable_ep_sharded_save` |
| `gradient_checkpointing` | supported; `use_reentrant` is forced to `True`, non-reentrant under PP ([rule](../optimization/flash-attention.md#usage)). `gradient_checkpointing_kwargs.every_n_layers` selects the checkpointed decoder layers exactly as on the plain path (lifted out of the kwargs at the EP enable seam and at every re-enable). Rejected for a family whose spec declares `supports_gradient_checkpointing=False` | `_install_ep_gradient_checkpointing` |
| `ep_lazy_loading` | honored on every EP path (EP, EP+CP, EP+TP, pure ETP); PP+EP always loads stage by stage from safetensors. Falls back to `from_pretrained` + patch when no local safetensors snapshot resolves, the checkpoint is natively quantized (except gpt-oss's MXFP4 release and Mistral Small 4's static-FP8 release, which the lazy loader decodes to bf16 while reading, `lazy_decodes_mxfp4` and `lazy_decodes_static_fp8` on their specs: [GPT-OSS](../models/gpt-oss.md#configs), [Mistral4](../models/mistral4.md)), or its expert layout is one the lazy loader cannot read (`supports_lazy_loading=False` on its spec); under `init_from_scratch` it selects the draw of each rank's slice over the whole-model draw ([Pre-training](../training-methods/pretraining.md#random-initialization)); both draws and the fallback are the EP paths `max_concurrent_loading` throttles | `agree_lazy_load`, `load_ep_model` (`halo/model_loading/parallel/ep.py`) |
| `use_liger_kernel` | supported. `swiglu`/`geglu` default off only for an **upstream** applier, whose expert-FFN swap the EP layers replace (an explicit `liger_kernel_config` request is honored but inert there). A toolkit spec patches the dense and shared-expert MLPs, which the EP layers adopt unchanged, so its fused GLU stays on. RMSNorm, RoPE and CE/FLCE are unaffected by EP | `halo/model_loading/liger/dispatch.py` |
| `moe_balancing` | `aux_loss` is inert on families whose EP layer severs the aux path (warned); `bias_update` raises where nothing carries the bias, and also where the family has no checkpoint slot to export it (Qwen3, Qwen3.5/3.6, Qwen3-Next, Qwen3.8-Flash-Next, Mistral4, Cohere2 MoE — `bias_update_transient` is the trainer-only opt-in there, and its bias reaches no export); both bias modes are downgraded to `none` under on-policy weight-sync RL | `callbacks/balancing.py` |
| `full_determinism` | supported within one NVLink domain ([Determinism](#determinism)); rejected for an EP group spanning domains | `parallelism_rules.py` |
| `packing`, `padding_free`, `torch_compile`, `lowp_precision`, `dataset_num_proc` | not gated under EP, except that `moe_backend: mok` refuses every low-precision recipe on the experts but MXFP8 forward and backward ([Mixture-of-Kittens backend](#mixture-of-kittens-backend)) | — (`_reject_mok` under `moe_backend: mok`) |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'deep_ep'` | Install DeepEP ([deepep.md](../infrastructure/deepep.md)) |
| `EP group size (N) must divide world size (M)` / `… the NVLink domain (M)` | Use a size dividing `world_size` (cross-node) or `nvlink_domain_size` (node-local) |
| `DeepEP NVLink barrier timeout` then `cudaErrorLaunchFailure` abort, under GC | `use_reentrant=False` reached the EP path. The trainer forces `True` — this only appears if `enable_scoped_gradient_checkpointing` was called directly. Do not pin `false` |
| OOM | Enable GC; raise EP size (each doubling roughly halves per-GPU expert memory) |

gpt-oss-20b peak memory per EP degree on 8× B300: [EP-only table](../optimization/throughput-benchmarks.md#ep-only-batch-scaling)
(it grows with sequence length and batch).

## Adding a new model

Procedure: [Adding a Model → Add EP support](../models/adding-a-model.md#add-ep-support). The per-PR
EP correctness gate (gpt-oss-20b, EP=2 against the undistributed forward) is
`torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_modes_vs_reference.py --model gpt_oss_20b --mode ep`;
a new family's EP=2-vs-stock row in `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py` comes from its
`TINY_MOE_FAMILIES` entry.
