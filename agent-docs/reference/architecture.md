# Architecture

Halo extends HuggingFace Transformers, Accelerate and TRL with Expert, Context, Tensor, Expert-Tensor and
Pipeline parallelism. It also adds alignment methods that TRL does not ship (SMPO, Offline GRPO) and Async
GRPO with Environments. Every trainer subclasses a TRL, Transformers or SentenceTransformers trainer and
adds `DistributedTrainerMixin`.

By default, a save is a standard HuggingFace checkpoint, and there is no Megatron conversion step. The one
opt-in per-rank format, `save_sharded_ep`, needs a merge script before you can reload the checkpoint.

Everything runs inside the prebuilt image (`halo:blackwell` / `halo:hopper`), because the host has no
usable Python ([Docker](../infrastructure/docker.md)).

## Component map

| Layer | Owns | Source | Deeper page |
|---|---|---|---|
| Config | YAML parse, toolkit defaults, strict rejection of unknown or retired keys; env knobs read through one seam; the per-method argument/config dataclasses and the field guards and argument refusals they share | `halo/configs/` (`parser.py` among them), `halo/env.py`, `halo/config_validation.py` | [Configuration](configuration-reference.md#parsing) |
| Trainers | Training loop, loss, gradient clipping, saving | `halo/trainers/` (the spine is `distributed_trainer.py`) | [Trainer Architecture](trainer-architecture.md) |
| Runtime | Process plumbing every layer above shares: rank and node math, process-group construction and timeouts, barriers and broadcasts, cross-rank verdicts and the c10d-store joins, the shared-filesystem scope and main-first ordering, the per-node load throttle, DTensor access | `halo/runtime/` | [Multi-Node](../parallelism/multi-node.md) |
| Distributed | EP/CP/TP/ETP/PP setup, process groups, validation, FSDP2 sharding | `halo/distributed/parallelism_config.py`, `halo/distributed/fsdp.py` | [Parallelism](../parallelism/README.md) |
| Data | Dataset loading, sharding, collators; the dataset tools' drivers (semantic dedup, the offline preparation's run and publish, the S3 commands) | `halo/data/`, `halo/data/collators/` | [Dataset Formats](../data/dataset-formats.md) |
| Callbacks | Throughput, MoE load, router-bias balancing, the checkpointing plan, the MTP acceptance gate | `halo/callbacks/`, `halo/hardware.py` (GPU detection + peak-FLOPs table) | [Callbacks](../training-methods/callbacks.md) |
| Diagnostics | Opt-in and off by default: py-spy capture, torch-profiler traces, CUDA memory snapshots | `halo/diagnostics/` | [Debugging](debugging.md) |
| Kernels | Grouped GEMM, the fused GLU, MoE routing-sort and permute kernels, the expert-bank transpose of `moe_backend: mok` (`batched_transpose.py`), the hyper-connection kernels, the DSA attention backward (`masked_softmax.py`), chunked fp32 log-probs, Flash Attention and FlexAttention on sliding-window and packed layers, low-precision quantization, the JIT kernel caches and the Liger implementation pin (`jit_cache.py`), FLA's launch options (`fla_launch.py`) and the torch gated chunk backward fla selects on SM90 under Triton 3.4.0 to 3.7.0 (`gated_delta_backward.py`) | `halo/kernels/`, `halo/models/attention/selection.py`, `halo/models/attention/sdpa_flex_sliding.py` | [Grouped GEMM](../optimization/grouped-gemm.md) |
| Checkpoints | The flat saver ladder and its rungs (PEFT and expert-LoRA adapters, PP, EP, CP, TP, FSDP2), weight resume, per-rank optimizer shards and the LR scheduler, and the load-coverage gate. Underneath is the sharding-agnostic on-disk layer. Next to it, `tools/` holds the drivers of the offline checkpoint tools (shard and model merges, the bf16, low-precision and fp8 conversions, sink reset, expert unfuse, vision re-attach, vocabulary patch) and the reader and writer of the low-precision calibration files | `halo/checkpoint/parallel/`, `halo/checkpoint/`, `halo/checkpoint/tools/`, `halo/model_loading/checkpoint_coverage.py` | [Checkpoints](checkpoints.md) |
| Optimizers | AdamWBF16 (SR), Muon, FlashAdamW | `halo/optimizers/` | [BF16 Optimizer](../optimization/bf16-optimizer.md) |
| Models | The sharding-agnostic model side: module-tree introspection, composite-config access, the context window, load-time patches (attention selection, GLM-5 Next's DSA masked matmul, GptOss sinks, Zaya, Nemotron-H's Mamba scan, Muse Spark's residual gates, the host n-gram table of Qwen3.8-Flash-Next and Qwen4, hyper-connections), MoE router balancing, the head-path transform contract, the released MTP heads (`halo/models/mtp/`), and what the pinned transformers does not ship: the sequence-classification heads (`halo/models/upstream/seq_cls_heads.py`) and Qwen4's processor (`halo/models/upstream/qwen4_processor.py`), each registered by an import in `halo/model_loading/model_preparation.py` | `halo/models/` | [Adding a Model](../models/adding-a-model.md) |
| Model loading | Model construction that is agnostic to sharding. It builds the model through the `Auto*` class and the coverage-verified `from_pretrained` call, which leaves the full weights on every rank. It applies the family patches and run policies that every loaded model takes, sets the run dtype and casts the loaded parameters, handles the processing class and its `model_max_length` pin, and handles compatibility with remote code. It also runs the post-load repair (non-persistent buffers, FLA's launch options, the external tables that a family holds outside its module state), applies Liger at load (`liger/`) and has the lazy safetensors core that the EP and PP loaders share. Parallelism-aware loading sits on top of it in `parallel/`: the `load_distributed_model` dispatcher (`loader.py`), the keyed `init_from_scratch` draw that every layout shares (`keyed_init.py`), the refusals it runs before any weight is touched (`load_rules.py`), the `ModelSource` that every rank agrees on (`model_source.py`), the whole-model load core (`whole_model.py`), the TP and CP loaders (`tp.py`, `cp.py`), the frozen reference and teacher loads, and the PEFT and freeze-pattern setup | `halo/model_loading/` | [Models](../models/README.md) |
| Rewards | Config-parsed reward terms (`terms.py`), the sample and the views a scorer reads (`samples.py`), the scorers behind the external sources (`scorers/`: the contract, the generative judge that scores or vetoes, the served reward model and the White Circle policy check), the scorer catalog and the settlement of verdicts into one reward (`composer.py`), the TRL adapters (`trl_reward_functions.py`) and the rule-based graders (`graders/`: RLVR graders, answer matching) | `halo/rewards/` | [Reward Terms](../training-methods/grpo/rewards/README.md) |
| Environments | RL environment registry, Ray rollout actors, tools, sandboxes, eval runner, the code-contest test-suite compaction | `halo/environments/` | [Environments](../training-methods/async-grpo/environments/README.md) |
| Weight sync | Trainer-to-rollout-engine weight sync: one client per engine (`VLLMWeightSyncClient`, `SGLangWeightSyncClient`), the backend registry and the pool over several servers, with the one NCCL group of `rollout_sync_topology: single_group` (`group.py`, its rank layout in `group_layout.py`, the `auto` resolution in `group_eligibility.py`), both over the update stream they share (`update_stream.py`: the chunk buffer, the open, the send and the close), the chunking (the chunk budget, the co-load groups, the snapshots on the sync device), and the NCCL transport (the rendezvous listener and the group-address policy, the bounded broadcast waits, the vLLM pynccl communicator and packed broadcast, the SGLang c10d weight-update group, the send-stream buffers); the transport preflight (`transport_check.py`); and the adapter sync of `rollout_adapter_sync` (`adapter_*.py`: the versions on disk, their wire form, their registration on every server and the routing by version) | `halo/weight_sync/` | [Rollout Servers](../infrastructure/rollout-servers.md) |
| Entry-script plumbing | The `scripts/training/**` backbone (`parse_script_args`, `ScriptContext`, the run lifecycle and teardown), run setup (output dir, HF caches, seed, resume detection, the `run.log` tee), the policy load and window pins, script dataset loading; the generation CLIs' runs (resumable S3 generation, reward-model scoring, rejection sampling); the environment tools' runs (the code-contest and generic evals, the re-grade, the code-pool preparation) and the evals' training contract and output writer; a saved adapter's export as the directory a rollout engine loads (`engine_adapter_export.py`); the low-precision calibration pass (`lowp_calibration.py`); root/CLI logging and the `halo launch` / `halo run` surface | `halo/entrypoints/`, `halo/cli.py`, `halo/log.py` | [Scripts](scripts-reference.md) |
| Served endpoints | The OpenAI-compatible client every rollout, judge and batch-generation script talks through: endpoint defaults, key resolution and the loopback test (`endpoints.py`), the async client, one request with the upstream retry and the single-request helper that normalizes a reply (`openai_client.py`), the parallel resumable batch with its JSONL resume store (`batch_requests.py`), and the response record with its finish-reason contract (`response.py`) | `halo/inference/` | [Rollout Servers](../infrastructure/rollout-servers.md) |

Leaf modules keep imports one-way, each holding a contract that several layers share:

| Leaf | Holds |
|---|---|
| `halo/data/turn_markers.py` | what delimits an assistant turn: the response marker, the terminator set, and the construction-time marker refusals |
| `halo/data/completion_spans.py` | the named span policies, the span search, its bounds (`resolve_span_bounds`: the next turn of another role, and the restart after a block the template injects into the model's turn), the one span-to-labels rule (`build_span_labels`) and the completion-only label builders over it |
| `halo/models/introspection/unwrapping.py` | wrapper peeling (framework, toolkit, PEFT) and the plain hub spelling of a name read off a wrapped tree |
| `halo/models/introspection/module_tree.py` | module-tree lookups: the decoder-layer list and the layer index in a dotted name, the backbone owning the list, the module consuming the input embedding, the embedding modules, module paths by identity, the attribute probe |
| `halo/models/introspection/param_roles.py` | parameter roles: embedding/head markers, normalization modules, persistent buffers, fp32 pins |
| `halo/models/peft_adapters.py` | PEFT adapter parameters and the out-of-place LoRA fold, the value PEFT's merge would write |
| `halo/models/peft_targets.py` | the module paths a LoRA config's targets name, read by PEFT's matcher before its transformers v5 rewrite: what a run's config build hands PEFT and what the merge loads a saved adapter onto |
| `halo/models/gradient_checkpointing.py` | the recompute scope both passes of one checkpoint invocation share, expert-load counting off it, the scoped gradient-checkpointing enable, and the input a reentrant checkpoint needs for a layer's trainable parameters to take a gradient (patched onto `GradientCheckpointingLayer.__call__` at import) |
| `halo/models/introspection/modality.py` | the multimodal verdict off a config in hand or a name; no hub read, no collective (the collective probe is `probe_checkpoint` in `halo/model_loading/parallel/model_source.py`) |
| `halo/models/upstream/conversion_overrides.py` | family corrections to transformers' conversion mapping, registered at import behind one guard |
| `halo/models/router_precision.py` | what keeps a stock MoE router on its release's experts in a bf16 model: the fp32 projection off a bf16 weight, autocast off around a router that upcasts by itself, the fp32 pin of the selection bias |
| `halo/models/row_documents.py` | the documents of a training row as spans: where each sits and which of its tokens padding leaves real |
| `halo/models/upstream/upstream_guard.py` | the guard on a toolkit forward written against one transformers release, which raises at load on a release that moved it, and the cache-name alias: a replacement naming `cache` takes `past_key_values=` and `cache_params=` as `cache=`, and a backbone gets its cache under the name its forward declares |
| `halo/models/segment_markers.py` | which families' conv / linear-attention mixers read per-document segment markers, the linear-attention kernel refusal, and the markers built from a row's `position_ids` |
| `halo/models/attention/layout.py` | per-layer attention cost rules off `layer_types` and head geometry, which give the MFU attention term, and `attention_call`, the per-module kernel-call geometry (heads, KV heads, width, window, softcap) that both load-time warm-ups and the FlexAttention call check read |
| `halo/models/attention/tree_plan.py` | the tree-attention plan of a tree-packed row: node recovery from the per-token columns, the index tensors each sequence mixer reads and their batch key |
| `halo/models/moe/family_specs.py` | one frozen `MoEFamilySpec` per MoE family with that family's facts (model types, balancing slot, export renames and config rewrites, expert-weight roots, capability flags), indexed by `model_type`, so no reader has to import the EP package to get a family fact |
| `halo/models/mtp/spec.py` | each family's released MTP head, one `MtpHeadSpec`, or the reason it is refused, and the objective a run asks of it |
| `halo/models/external_tables.py` | the external-table contract the loaders and the gathered writers share: a frozen table held outside the module state as views of its checkpoint parts, its part keys and the files it was last read from or written to |
| `halo/models/head_transform.py` | the head-path contract: each family's declared transform around `lm_head` (scale, softcap, vocabulary cut), verified against its own forward on a meta-device shell |
| `halo/checkpoint/atomic.py` | exclusive staging with ordinary umask permissions (safetensors files included), atomic Torch-file publication, directory fsync — no rank coordination |
| `halo/checkpoint/format.py` | every on-disk checkpoint name two modules share, and the builders that spell them — no model |
| `halo/checkpoint/reading.py` | the raw checkpoint reads, which involve no model: the cascade over the layouts, the JSON configs, the streaming reader, the refusals for partial checkpoints, and the shard walks and header sizing that the tools use |
| `halo/model_loading/quantization_routes.py` | the quantization a checkpoint declares or stores, read off its configs and safetensors headers before any weight, and the decode routes a load may take: the refusal every `from_pretrained_verified` load and `merge_models` runs |
| `halo/model_loading/checkpoint_keys.py` | where each checkpoint key lands on the live names, planned once on transformers' rename rules from key names alone (no shard read, no collective), and the conversion mapping it plans with, so a lazy build and a resume read the same keys |
| `halo/checkpoint/hub_layout.py` | the transformers load conversions a save reverts to write the hub's tensor names, and `ModuleLayoutView`, which reads a saved layout under the live names |
| `halo/checkpoint/writing.py` | save-dtype casts, the stale-file sweep, the merged index, the streaming shard writer, the tied-embedding reconcile |
| `halo/data/sources/paths.py` | S3 / Hub / local classification of a dataset source or destination, string rules plus the ambiguous-spelling refusal's one directory probe, with no boto3 import |
| `halo/data/sources/dataset_cache.py` | the local cache-publish protocol (lock, completion marker, content fingerprint, atomic publish, stale-temp sweep), built on `os`/`shutil`/`filelock` with the fetch injected, shared by both dataset caches so their crash and staleness semantics cannot drift |
| `halo/data/sources/s3_client.py` | S3 transport: the boto3 `S3Client`, the bounded parallel transfer pool and the default-bucket helpers |
| `halo/data/sources/s3_dataset_store.py` | dataset trees on S3: the push protocol, the cached load and the mirrored control-file reads |
| `halo/checkpoint/parallel/writing.py` | the collective half of a gathered write: retain-gated DTensor gather of params AND buffers (with the neutralized GptOss sinks), the conversion-closed chunks and the streamed writer they feed. Every rank has to run it in every gathered save, or the save hangs |
| `halo/checkpoint/parallel/reading.py` | the two reads a resume shares: one file every rank agrees on (`consensus_read`), and a checkpoint's shards opened on every rank (`joined_streaming_reader`) |
| `halo/checkpoint/parallel/disk_budget.py` | the check of the training save's disk use (the rotation peak of checkpoints, with the weights sized from the config and the optimizer state summed over the ranks that write it) against the free space of the output volume, which refuses the run on every rank at trainer construction |
| `halo/checkpoint/parallel/resume_source.py` | which checkpoint a run resumes from (the newest complete on every rank, incomplete ones moved out of rotation's sight) and which weights its policy is built from |
| `halo/data/preprocessed/shard_index.py` | the torch-free `shard_index.json` contract and the stamped-sidecar writer both halves of a preprocessed artifact use |
| `halo/data/conversation.py` | conversation shaping the text and VLM renders share: JSON columns, the image-part spelling, system-prompt folding and the template kwargs |
| `halo/data/chat_render.py` | the text chat render and the tokenization of rendered text, with probe-based special-token ownership; the text twin of `vlm_render.py` |
| `halo/data/vlm_render.py` | the VLM chat render, the processor call, the over-length refusal, image decoding and the placeholder token ids; one render for the batch and the offline bake, so both tokenize a row identically |
| `halo/data/vlm_row_digest.py` | the identity of mapped image rows: a digest per row of its rendered token ids and image files, and one of the processor's settings |
| `halo/data/vlm_detection.py` | whether a run takes the VLM data path: the image-column spellings, a dataset's image evidence and the cross-rank verdicts and refusals off them |
| `halo/data/preprocessed/metadata.py` | the `metadata.json` contract: the recorded `PreprocessingConfig`, the stamp and the compatibility verdicts, readable without importing the bake that wrote the rows |
| `halo/environments/rollout_config.py` | `RolloutConfig`, the rollout defaults `AsyncRolloutConfig` reads, the reasoning-effort levels, the stop-token and reasoning-end id resolvers, and the chat-template checks of `rollout_thinking: false`, `carry_reasoning`, `preserve_thinking` and the effort levels a run binds; pickled to the Ray rollout actors, which keeps the Ray import out of `halo.configs` |
| `halo/config_validation.py` | the bounds guards, the validation base, the declared-default comparison and the argument refusals — standard library only |
| `halo/subclass_registry.py` | the subclass-tree walk, the class-claim maps (a key claimed twice raises), the swap of claimed modules and the package import that registers every family. It imports torch only, so a family registers by subclassing, with no list to edit |
| `halo/rewards/terms.py` | the typed reward terms and their config parse, whose only first-party imports are the endpoint defaults and the `halo/config_validation.py` guards, so `rewards:` parses at config time without the scorers' SDK client |
| `halo/inference/endpoints.py` | the OpenAI-compatible endpoint defaults, key resolution and the loopback test (`is_loopback`) — `halo/env.py` only, so no reader imports the SDK |

`halo/runtime/` therefore holds only what needs a process group or the launcher:

- `ranks.py`: rank and node math
- `process_group.py`: `init_distributed` and the subgroup timeout pin
- `collectives.py`: barriers, broadcasts, fixed-order group creation and the rank-0 object gather
- `consensus.py`: the cross-rank rejection and consensus seams and the c10d-store joins
- `filesystem.py`: the shared-filesystem scope, FS-aware writer ranks, main-first ordering and the
  output-FS probe
- `load_coordination.py`: the per-node load throttle
- `dtensor.py`: DTensor access

Anything that a single rank can compute alone lives in the leaves above. `halo/runtime/` only imports
`halo.env`, `halo.log` and `halo.hardware`, and the parallelism strategies in `halo/distributed/` import it,
never the other way around.

The rank-0 gather is a sum-reduce over the existing ring. A per-peer send would connect every peer to rank
0, and NCCL would keep those buffers for the run. They take about 0.3 GiB per NVLink peer within one NVLink
domain, which came to 2.94 GiB on rank 0 of 8 GPUs against 0.75 GiB over the ring.

## Layer table

A unit may only import units from strictly lower rows.
`tests/cpu/conventions/test_import_layering.py` enforces this and checks that this block matches its
`_LAYERS`.

```text
L0  env
L1  log
L2  hardware, config_validation, subclass_registry, cli
L3  runtime, kernels, inference, checkpoint.model_free
L4  models, diagnostics, rewards
L5  model_loading, optimizers, weight_sync
L6  checkpoint.model_aware, data
L7  distributed, environments
L8  model_loading.parallel, checkpoint.parallel, callbacks, configs
L9  trainers
L10 entrypoints
```

`checkpoint.model_free` is the `halo/checkpoint/` modules that read no model (`format`, `atomic`,
`reading`, `model_card`). Everything else in `halo/checkpoint/` outside `parallel/`, including
`tools/`, is `checkpoint.model_aware`.

## Trainers

Every distributed trainer inherits from a base trainer (`trl.SFTTrainer`, `transformers.Trainer`,
`trl.GRPOTrainer`, …) and from `DistributedTrainerMixin`. The mixin lives in
`halo/trainers/distributed_trainer.py` and composes the concern mixins described in
[Trainer Architecture](trainer-architecture.md). It overrides the methods that are sensitive to
parallelism (accelerator creation, dataloader sharding, gradient clipping, model saving) and leaves the
rest to the base trainer.

Thirteen trainers follow this pattern.
[Trainer Architecture](trainer-architecture.md#trainer-compatibility) explains which axes of parallelism
each one supports and why.

Offline GRPO's frozen-reference scores span three modules:

- `halo/trainers/grpo/offline/reference_cache.py`: bounded, filesystem-aware score storage and the
  memory-mapped token buffers
- `halo/trainers/grpo/offline/reference.py`: the run-start sweep, the ragged payload, the training-checkpoint
  contract and evaluation's original-reference scores
- `halo/trainers/reference_logps.py`: checkpoint identity and persistence, shared with the DPO and KTO
  precompute

Storage, resume and recovery are on
[Offline GRPO → Reference model](../training-methods/grpo/offline.md#reference-model).

## Distributed layer

`ParallelismConfig` (`halo/distributed/parallelism_config.py`) owns the parallelism setup. It validates the requested
combination against the allowlist and refusals in `halo/distributed/parallelism_rules.py`, computes
`data_parallel_size`, and builds the `EPConfig` / `CPConfig` process groups. The process-group membership comes from the
layouts in `halo/distributed/group_layout.py`, and the DeviceMeshes come from `halo/distributed/mesh.py`. The trainer
reads its mode flags (`has_ep_group`, `is_cp_mode`, …) off the config and never re-derives them.

[Parallelism → Parallelism modes](../parallelism/README.md#parallelism-modes) covers what each mode
shards and its backend, and [Supported combinations](../parallelism/README.md#supported-combinations)
covers its data-parallel size.

Four subpackages handle the mechanics:

- `expert_parallel/`: DeepEP dispatch and combine, per-family EP layers, grouped-GEMM expert compute,
  gradient-sync hooks and the expert gather. Under `moe_backend: mok`, `mok.py` runs Mixture-of-Kittens' fused
  exchange and experts instead.
- `context_parallel/`: `UlyssesModel` and sequence splitting
- `tensor_parallel/`: DTensor weight sharding
- `pipeline_parallel/`: layer split, stage module, stage-aware loading, P2P groups and the
  `torch.distributed.pipelining` seam

Inside `expert_parallel/`, `moe_layer/` composes `EPMoELayerBase` from one mixin per concern.
`EPFrozenBankMixin` (`frozen_banks`) adds frozen quantized expert banks to a family layer that lists it. The
`compute`, `routing`, `grad_sync` and `balancing_bias` modules of `moe_layer/` are only imported from inside
`expert_parallel/`, and everything else reaches them through layer instances (`named_ep_layers`).

`halo/model_loading/parallel/` sits above all four subpackages. `load_distributed_model` picks the per-mode
loader from a `ParallelismConfig`, so it is the one place that uses every implementation. The rest of
`halo/model_loading/` is sharding-agnostic.

The collective checkpoint half, `halo/checkpoint/parallel/`, also sits above them, because it gathers through
each implementation. It holds the saver ladder in `save.py`, the EP saves in `ep.py`, the PP saves in `pp.py`,
the adapter saves in `adapters.py`, and the resume logic next to them. These packages import each other
acyclically, which is checked in `tests/cpu/conventions/test_import_layering.py`.

The lazy load's plans live in the dispatch package, next to the loaders, which are the only code that uses
them. `lazy_plan.py` has the expert-key vocabulary, the lazy gate, the per-key weight planner, and the
prologue that the EP and PP loaders share (and that a dense PP load runs too). `expert_fuser.py` stacks the
local experts of a per-expert checkpoint.

`ep.py` and `pp.py` are the loaders, and once their plans are final, they both run the weight load in
`lazy_load.py`. For `init_from_scratch`, `sharded_init.py` draws only the tensors a rank keeps.
`fp32_masters.py` selects the configured FP32 parameter masters from the EP layer registry and streams their
stored values back for eager construction ([Load precision](../models/README.md#load-precision)).

The machinery both lazy loaders share lives in `halo/model_loading/lazy_safetensors/`, which is agnostic
to parallelism:

- `conversion.py`: the conversion-op vocabulary and the key plan translated into it
- `conversion_selection.py`: which transformers conversions a load plans with
- `materialization.py`: per-key weight plans and the shared stream tail
- `meta_shell.py`: meta-shell instantiation

The FSDP2, HSDP and TP axes use a torch `DeviceMesh` (`halo/distributed/mesh.py`). EP and CP use hand-built
groups (`build_groups`), because their all-to-all patterns do not map to a mesh. The trainer gets the DP
and TP mesh groups through the accessors `dp_group` and `tp_group`, and the dispatch, expert-TP and
expert-replica groups from `EPConfig`.

The bucketed gradient all-reduce and the grad-presence agreement live in a leaf,
`halo/distributed/grad_reduce.py`. Every post-backward sweep (deferred EP cross-replica, TP replicated,
QLoRA) uses them. The leaf imports torch, `halo.env` and `halo.runtime`, and nothing that implements
parallelism. It also holds the autograd collectives of TP and expert TP (`SumAcrossGroup`,
`SumGradAcrossGroup`, `AgreeAcrossGroup`).

## A training step

```text
YAML config
   │  HaloArgumentParser: toolkit defaults (use_liger_kernel, bf16, logging_nan_inf_filter, non_blocking)
   ▼
ParallelismConfig  ── validate mode, build process groups
   │
   ▼
load_distributed_model            halo/model_loading/parallel/loader.py
   │  • resolve_attn_implementation → FA4 (SM100+) / FA3 (SM90) / FA2; per-model SDPA/eager overrides
   │  • apply_ep_layers → EP layers (when ep_group_size > 1 — EP or ETP — or grouped GEMM on an MoE)
   │  • UlyssesModel (when cp_size > 1)
   │  • load_pp_stage_model: this rank's stage only (when pp_size > 1)
   │  • attach_mtp_head: the release's head and its forward hooks (when mtp_loss_weight > 0)
   ▼
DistributedTrainerMixin._configure_distributed_modes
   │  • FSDP2 fully_shard (EP modules in ignored_params, except at ep_group_size == 1)
   │  • router grad-sync hooks already attached at EP-layer construction (load);
   │    PEFT modules_to_save router copies re-hooked here
   ▼
trainer.train()  ── HF training loop, DDP wrapping skipped
   │  • forward → loss → backward
   │  • EP-aware global grad-norm clip (DTensor + replica groups)
   │  • AdamWBF16 step (bf16 weights, stochastic rounding — no fp32 master)
   │  • callbacks: EfficiencyCallback (tokens/s/GPU), MoEMetricsCallback,
   │               BalancingBiasCallback
   ▼
trainer.save_model  ── save_checkpoint (halo/checkpoint/parallel/) gathers shards → HF checkpoint
```

See [Flash Attention](../optimization/flash-attention.md) for the backend choice and its per-model
redirects, [Expert Parallelism](../parallelism/expert-parallelism.md) for the EP layers and their FSDP2
treatment, and [Checkpoints & Resume](checkpoints.md) for the gathered save.

## Rollout engine in its own container

Online and async GRPO generate on a rollout engine, which is vLLM, or SGLang under async GRPO's
`rollout_backend: sglang`. The engine runs in its own container and is never imported into the training
environment, because it pins its own torch/transformers stack.

The trainer talks to the engine over HTTP for generation, and uses an NCCL weight-sync client
(`halo/weight_sync/`) for weights. It gathers the weights from every parallel layout before each generation
round that follows an update. Online GRPO hands TRL a `TrlVLLMClient` (`halo/trainers/grpo/rollout/`) in place
of TRL's own `VLLMClient`, which would import the vLLM package.

For images, patches, the families each engine serves and the sync itself, see
[Rollout Servers](../infrastructure/rollout-servers.md). For the trainers, see
[Online GRPO](../training-methods/grpo/online.md) and [Async GRPO](../training-methods/async-grpo/README.md).

## Related pages

[Why This Framework](why-this-framework.md) compares Halo with TRL, Unsloth, Megatron-LM, veRL and MS-SWIFT.
