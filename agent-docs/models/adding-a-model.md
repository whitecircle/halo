# Adding a New Model

| Goal | Track |
|---|---|
| MoE model, need EP | [Add EP support](#add-ep-support) |
| Long-context dense or MoE, need CP | [Add CP support](#add-cp-support) |
| Large model, want TP beyond what `tp_plan` covers | [Add TP support](#add-tp-support) |
| Model not in transformers yet | [Vendoring a model](#vendoring-a-model) |
| Family the auto-detected attention backend cannot run | [Attention backend](#attention-backend) |
| Forward scales, caps or cuts the logits around `lm_head` | [Declare the head transform](#declare-the-head-transform) |
| Release stores a multi-token-prediction tail, or the class ignores one at load | [Declare the MTP head](#declare-the-mtp-head) |
| Family built from `qwen4_exp`'s blocks (hyper-connections, QSA, the PLE n-gram table) | [Qwen4-lineage checklist](qwen4_exp.md#qwen4-lineage-checklist) |
| transformers' conversion mapping misplaces or misses the hub's keys | [Correct the conversion mapping](#correct-the-conversion-mapping) |
| Multimodal composite whose CausalLM transformers does not map, or whose tower stores keys elsewhere | [Text-only load of a composite](#text-only-load-of-a-composite) |
| A forward Halo replaces, or one walking a row's documents | [Replacing an upstream forward](#replacing-an-upstream-forward) |
| New release of a family Halo already supports | [New release of a supported family](#new-release-of-a-supported-family) |

Any `AutoModelForCausalLM` that fits on a single GPU works with plain FSDP, no changes needed ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

Pipeline parallelism is different. It's an allowlist, so a new backbone won't split under PP until its class is included in a `validated=True` `PPFamilySpec` in `PP_FAMILY_SPECS` in `halo/distributed/pipeline_parallel/families.py`. Use `STOCK_FORWARD_PP` if the model's upstream forward splits as-is. Add the spec after the backbone passes the PP GPU rows. If you're adding a MoE model, also add it to `_PP_MOE_FAMILIES` in `tests/gpu/manifest.py`. Until the spec is there, `reject_unsupported_pp_structure` refuses the backbone by name.

Multimodal models work too. The model loaders use `resolve_auto_model_class()` in `halo/model_loading/model_preparation.py` to resolve the model class, so any `model_type` that is in the image-text-to-text mapping in transformers is loaded via `AutoModelForImageTextToText`, rather than dropping the vision tower. The training scripts also detect a VLM from its config and route the model load through `load_distributed_model`, so a MoE VLM gets EP/CP/TP on the multimodal wrapper. `has_routed_experts` finds the experts on the nested `text_config`, and there's no VLM-specific EP-layer work to do.

A prefix-LM family is one where the decoder reads the prefix/suffix split from `token_type_ids` (PaliGemma). Declare it in `PREFIX_LM_MODEL_TYPE_PREFIXES` in `halo/models/attention/prefix_lm.py`. That keeps it off flash kernels and makes the VLM collators write the split ([SFT → Vision-language models](../training-methods/sft.md#vision-language-models)).

You don't have to declare anything for the towers of a composite. FSDP2 puts the input embedding of a composite in the same group as the module that reads it in its forward, either under `.model` or at the root of the wrap if the composite holds `language_model` itself ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

A tower's checkpointed blocks train under reentrant checkpointing even if the tower doesn't declare `get_input_embeddings` ([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

If the checkpoint is missing a tensor, a lazy load draws it with the `_init_weights` of the closest model above it. The coverage gate uses the `_keys_to_ignore_on_load_missing` that the root aggregates from its children.

## Attention backend

Auto-detection handles a family whose attention the installed kernels already run. It does not handle a head dim that no flash kernel accepts, a kernel that doesn't implement the deterministic backward the run asks for, attention sinks, or position IDs that the modeling code never passes on.

There are two places these cases are handled. `resolve_attn_implementation` (`halo/models/attention/selection.py`) narrows the backend based on the family's own capabilities. `apply_family_patches` (`halo/model_loading/model_preparation.py`) applies the family's patches, which are keyed on the backend, and returns the implementation to build the model with (the backend, or a variant of it such as Gemma 4's `sdpa_flex_sliding`). It is called by the policy and frozen loaders and the reward-model scorer on a CUDA device, before their build. The embedding SentenceTransformer load and a trainer's path-string model load (`resolve_trainer_model`) call it on every load, passing `None` if no backend is pinned, which only applies the patches that are not keyed to a backend.

Add the family predicate next to the existing ones and wire it into whichever of the two applies. The per-family matrix is in [Flash Attention](../optimization/flash-attention.md#model-specific-handling).

## Correct the conversion mapping

The `conversion_mapping` in transformers is used to spell the keys of a checkpoint when loading a model, and to revert them when saving it. If an entry is wrong, the result is model weights that are randomly initialized, or an export that no engine reads.

A family corrects the mapping with a single `ConversionOverride` in `CONVERSION_OVERRIDES`, in `halo/models/upstream/conversion_overrides.py`. Never put the correction in `apply_family_patches`, because stock `from_pretrained` never calls that. The leaf registers at import, and it is imported by both `checkpoint_keys.py` and `checkpoint_coverage.py`. That way every load, revert and tool reads the corrected mapping.

An entry is made up of three fields, `key`, `upstream` and `rewrite`. `key` is the `model_type` or the class name. `upstream` is the entries in transformers, given as `(sources, targets)`, and it is empty when transformers ships none. `rewrite` goes from those entries to the ones that should be registered.

If the entries in transformers stop matching what is given in `upstream`, the import raises, because if the rewriting were to proceed on entries that had moved, weights would be misplaced and there would be no other symptom. This way, the mismatch is caught at the pin bump, which is when it is cheapest to fix.

`get_model_conversion_mapping` also hands registered entries to remote-code classes of the same `model_type`. A hub's own modeling file may register with `overwrite=True`, which replaces the entry for the entire process, and a model built from transformers' own classes in the same process then refuses to load (`verify_conversion_overrides_intact`). Run the tool rows with `--trust_remote_code` both on and off for this type of family.

## Text-only load of a composite

For `text_only_model` to work, it needs a text class to build. If the CausalLM mapping in transformers takes the composite's `model_type`, the Auto factory narrows the config itself, and you don't have to declare anything. If your composite isn't in that mapping, you have to declare a `text_only_layout` on the spec. `resolve_text_only_config` then gives the load the text sub-config that it should use. Its `model_type` must have a CausalLM entry, and its conversion mapping also has to drop the composite level, as described [above](#correct-the-conversion-mapping).

`CompositeTextLayout` says where the tensors that the export keeps at the root live in the composite, and `reattach_vision_tower.py` reads it. The defaults are the wrapper layout, so `model.*` becomes `model.language_model.*`, with `lm_head.*` and `mtp.*` in place. All other tensors are taken from the base model. The one exception is an MTP tail that the export trained, which is used instead of the base model's.

If a family also declares `exports_source_config_schema`, its text-only export keeps transformers' own schema, since its source is the composite.

## Replacing an upstream forward

If you replace a forward and its parameters stay upstream's, use the `patch_upstream_forward` function, which is in `halo/models/upstream/upstream_guard.py`. It checks that the names and order of the parameters of the upstream forward are the same as those of the replacement. If upstream changes its parameters in a release, this fails when the model is loaded. If it is called again, it does not change anything. Use `verify_upstream_parameters` from the same module to guard any other upstream signature for which you have written a replacement.

If the replacement forward names `cache`, mark it with the `@takes_legacy_cache_names` decorator from the same module. Otherwise, when a caller passes `past_key_values=` or `cache_params=`, it ends up in `**kwargs`, so the forward runs without a cache. When a Halo forward calls a backbone, it passes the cache under the name `resolve_cache_name(backbone.forward)`, because a remote-code backbone names it `past_key_values`.

If the forward calls a module-level helper, replace that helper, instead of copying the forward. `halo/models/families/nemotron_h.py` does this for the Mamba scan. If the forward walks a packed row, use `row_documents` from `halo/models/row_documents.py`. It gives the span of each document and its unpadded tokens.

transformers wraps the `forward` of a `GradientCheckpointingLayer` class, and it does the checkpointing inside that wrapper. If you set `cls.forward = ...` on one of these layers, you turn off its checkpointing without any error.

So the `forward` of a class must only be set with `patch_layer_forward` (in `halo/models/gradient_checkpointing.py`). It wraps the replacement the same way, and `patch_upstream_forward` already calls it. There's a test, `tests/cpu/conventions/test_class_forwards_through_helper.py`, that fails if there's a bare class-level assignment under `halo/`. You can still patch the `forward` of a single instance (`backbone.forward = ...`), which is not affected.

## Declare the head transform

The chunked GRPO log-probs (`use_chunked_grpo_logprobs`) and the chunked loss of teacher distillation and self-distillation (`use_chunked_distillation_loss`) both take the hidden state from the backbone and compute logits from it themselves, rather than calling `*ForCausalLM.forward`. So does the PP stage seam.

If the `*ForCausalLM.forward` for the family does anything around `lm_head`, such as scaling the hidden state, scaling or dividing the logits, applying a softcap or cutting the vocabulary, you need to declare it. Otherwise the chunked path refuses the family.

To declare it, subclass `HeadTransformSpec` in `halo/models/head_transform.py`. Set `HF_MODULE_NAMES` to the names of the causal-LM classes, and implement `transform`, which builds the `HeadTransform` from the config. The spec is resolved by looking at the MRO of the model's class. If there is no spec for a family, the base spec is used, which applies `final_logit_softcapping` if the config sets it.

`verify_head_transform` checks your declaration. It runs the family's own forward on a meta-device shell, with a backbone that emits a fixed hidden state and a small stand-in output embedding, and raises if the declaration does not reproduce the logits.

`tests/cpu/models/test_head_transform.py` runs this check for every class on the roster. The MoE ones are derived from the EP layer registry. The test also compares the log-probs and gradients from the chunked sweep with the forward of each tiny model it lists.

Add the family's tiny model there, and if the family is dense, add it to the dense roster.

## Declare the MTP head

If your family's release has an MTP tail, it needs one entry in `halo/models/mtp/spec.py`. The entry goes in `MTP_HEAD_SPECS` if the tail is the family's own decoder layers with a projection and norms, and in `MTP_REFUSALS` with the reason otherwise. A class that names a tail in `_keys_to_ignore_on_load_unexpected` without an entry fails `tests/cpu/models/test_mtp_head_spec.py`.

The layer class, index and norm class are read off the trunk. A spec only declares what a release spells its own way: where the tail is placed (`root` for `mtp.*`, `list` for the decoder list's entry at `num_hidden_layers`), the projection and norm paths, any trunk copies the release stores, and a drafter that zeroes the first embedding.

For a spec:

- [ ] Add the release's config and tail keys, read from its safetensors header, to `tests/common/mtp_release_tails.json`, so that the keys in a save are held to them.
- [ ] Add the tiny family to `MTP_TINY_FAMILIES` in `tests/common/mtp_heads.py`. If you are adding a new placement, or a family that has its own head chain, add a `--mode ep` row to `test_sft_mtp_head.py` and to `test_sft_mtp_head_checkpoint.py`. If you are adding a new layer class, reuse the rows of its placement at `--arms soft`.
- [ ] Confirm that the head trains inside the forward. `tests/cpu/models/test_mtp_head.py` checks causality and the soft identity per tiny family, and it fails a head that reads its own target.
- [ ] Serve a `head_only` export on each engine that takes the family, using `test_sft_mtp_head_serving.py`. If either loader checks completeness, the export must write everything that the loader reads, as GLM-4's trunk copies do.
- [ ] Add the family to the table in [MTP heads](../optimization/mtp-heads.md#families) and to its model page.

## New release of a supported family

If a spec already claims a checkpoint's `model_type`, the checkpoint often loads with nothing to add. Check the following before you start training on it:

1. **Read rank 0's `LOAD REPORT`.** transformers prints this when a load is not clean. An `UNEXPECTED`, `MISMATCH` or `CONVERSION` line names a key that the class or the mapping does not take ([Correct the conversion mapping](#correct-the-conversion-mapping)).
2. **New config spellings** go into the registries in `halo/models/moe/config_fields.py`. Add a new `model_type` to `model_types` on the spec. A composite wrapper or text tower is also a `model_type`.
3. **A hub modeling file** (`trust_remote_code`, `model_revision` pinned) may differ from transformers' class. Read it to see what the EP layer assumes: the expert and router spellings on the spec, `_SHARED_EXPERT_REQUIRED`, `_OPTIONAL_ROUTING_KNOBS` and the router's own `_TOPK_WEIGHT_NORM_EPS`.
4. **Add a recipe** under `examples/`. `tests/cpu/config/test_examples_roster.py` checks it against the cached `config.json` for expert count against `expert_parallel_size`, context window and export contract. Name it in the family's [cookbook](../../human-docs/cookbooks/README.md) as well, because `tests/cpu/conventions/test_cookbook_roster.py` fails until you do.
5. **Serving.** Check the [engine table](../infrastructure/rollout-servers.md#which-families-each-engine-serves). An online update of a new release may not land, because that depends on the release's own loader, not its family.

## Add EP support

For background on how EP works, see the [Expert Parallelism guide](../parallelism/expert-parallelism.md). Here are the three things you need to do to add a new family:

- Add a frozen `MoEFamilySpec` constant in `halo/models/moe/family_specs.py` and list it in `MOE_FAMILY_SPECS`. It holds the facts about the family. The offline tools, config writers, weight sync and loaders read these facts by `config.model_type` and don't import EP.
- Add one EP layer class in `halo/distributed/expert_parallel/families/<name>.py` that declares `FAMILY = <SPEC>`.
- Add one import line in `families/roster.py`. This file uses the classes it imports and their `HF_MODULE_NAMES` to build `MOE_LAYER_MAP`. If two classes share the same HF class name, that raises an error when this file is imported.

`tests/cpu/models/test_moe_family_specs.py` holds every spec to exactly one family class, and the spec index refuses a `model_type` two specs claim.

**1. Write the EP layer.** If the forward is the routed template, which routes the flattened tokens and then runs the routed and shared experts, subclass `EPSharedExpertsMoELayerBase`. Provide `route_tokens_to_experts` over the fp32 router logits, as LFM-2 and Cohere2 MoE do. If the router routes itself, override `_route_hidden_states` instead. Qwen3, Qwen3.5, Bailing and DeepSeek-V4 do this, and DeepSeek-V4's hash layers route by input id.

If the routing has the six group-limited knobs from DeepSeek-V3, subclass `EPGroupLimitedMoELayerBase`, which sits on top of `EPSharedExpertsMoELayerBase`. GLM-4, Laguna, Mistral4, GLM-5 Next, Step-3.7, Nemotron-H, Inkling 2 and Muse Spark do this.

Subclass `EPMoELayerBase` directly only if the forward has a different shape, like that of GPT-OSS, Gemma4, Inkling and Zaya. Copy from the closest layout:

| Layout | Closest EP layer |
|---|---|
| Per-expert `nn.ModuleList`, fused to 3D at init | `EPBailingMoELayer` |
| Pre-fused `gate_up_proj [E, 2M, H]`, split into gate/up at init | `EPQwen3MoELayer` |
| Pre-fused `gate_up_proj`, kept fused (contiguous `[gate; up]` halves) | `EPQwen3_5MoELayer`, `EPGlm4MoELayer`, `EPDeepseekV4MoELayer` |
| Interleaved `[g0, u0, g1, u1, …]` (+ expert biases) | `EPGptOssMoELayer` |
| Sigmoid routing, group mask | `EPGlm4MoELayer` |
| Sigmoid routing, expert bias | `EPLfm2MoELayer` |
| Router outside the MoE block (pre-weighted indices arrive) | `EPGemma4MoELayer` |
| Hash + top-k router variants, clamped SwiGLU | `EPDeepseekV4MoELayer` |
| Top-1 + discard slot, cross-layer router state | `EPZayaMoELayer` |
| Top-k on raw logits then activate selected, averaged shared expert | `EPCohere2MoELayer` |
| Gateless experts on a latent, projected in and out around the dispatch | `EPNemotronHMoELayer` |
| Experts on a latent, each expert's output normalized before its routing weight | `EPMuseSparkMoELayer` |
| Identical to a shipped family bar a routing default or a key spelling | subclass that EP layer — `EPLagunaMoELayer(EPGlm4MoELayer)`, `EPQwen3NextMoELayer(EPQwen3_5MoELayer)`, `EPQwen4ExpMoELayer(EPQwen3NextMoELayer)` |

The base (`moe_layer/layer.py`, with its compute, routing, grad-sync, expert-LoRA, gather and balancing-bias mixins) owns dispatch, compute and combine, the GC dispatch replay, the grad-sync hooks, grouped-GEMM and loop compute, fused-GLU parameter init, and `__init__` itself. `__init__` is a template: it resolves the router and the expert container from the declarations below, builds the EP state, adopts the router, and then calls one hook per construction step. A family overrides hooks and keeps that sequence.

`self.top_k` and the shared expert are set for you. `EPSharedExpertsMoELayerBase` provides `forward`, while a layer on `EPMoELayerBase` directly writes its own, with `topk_weights` in FP32 as DeepEP requires. Either way, override the hooks that differ:

| Hook | Default | Overridden by |
|---|---|---|
| `_detect_hidden_dim(router, experts)` | the router projection's input width, else `gate_up_proj`'s | Nemotron-H and Muse Spark, whose wire carries the experts' width, the latent where a release has one; Gemma4 and Zaya reach the fallback by having no bare router projection |
| `_adopt_routing(block)` | `self.top_k = self._find_top_k(block)` | every family with more knobs: a selection function, a correction-bias buffer. Group-limited families inherit `EPGroupLimitedMoELayerBase`, whose `_adopt_routing` resolves the DeepSeek-V3 knobs off block → gate → config |
| `_adopt_shared_experts(block)` | adopt `FAMILY.shared_expert_attrs` | Cohere2 (combination strategy), Qwen3.5/3.6 (a second gate module) |
| `_adopt_expert_compute(block, experts)` | `_resolve_activation` off the container | families owning their combine: GptOss (`alpha`/`limit`), DeepSeek-V4, GLM-5 Next, Step-3.7 (clamp bounds), Bailing (activation on the per-expert module), Inkling 2 (softcapped SwiGLU); Nemotron-H and Muse Spark add their latent projections |
| `_adopt_expert_params(experts, weights_already_sharded)` | `_init_fused_glu_params`, which stores a `SEPARATE_GLU` family's halves apart (Qwen3) | Bailing (stack), GptOss (interleave), Nemotron-H (no gate), `EPFrozenBankMixin` (frozen quantized banks: Inkling 2, Muse Spark) |
| `_init_summary_extras(block)` | `()`; the group-limited base adds its resolved knobs, and every line already prints `wire_width`, and `top_k` where the layer has one | any family with a field worth printing at construction, extending `super()` |

These are the forward's seams, each overridden only where the family differs:

| Hook | Default | Overridden by |
|---|---|---|
| `_route_hidden_states(flat, **kwargs)` | `route_tokens_to_experts` over `_router_logits` | a router that selects itself: Qwen3, Qwen3.5/3.6, Bailing, DeepSeek-V4 |
| `_router_logits(flat)` | the gate's logits | a router whose forward also selects: LFM-2; Nemotron-H, Inkling 2 (fp32); Muse Spark (fp32, times `output_multiplier`) |
| `_gate_weights_at(logits, indices)` | required where routing replay or `_biased_route` runs | Qwen3, Qwen3.5/3.6, Qwen3-Next, Bailing, GPT-OSS and Cohere2 MoE, with the router's own arithmetic |
| `_routing_scores(logits)` | sigmoid, on the group-limited base | Mistral4 (softmax) |
| `_shared_expert_output(hidden)` | the shared expert | Qwen3.5/3.6 (sigmoid gate) |
| `_dispatch_compute_combine(...)` | dispatch, compute, combine; records the expert load | Nemotron-H, Muse Spark (latent projections around it) |
| `_compute_experts(...)` | grouped GEMM or the per-expert loop over the receive | Muse Spark (a zero term reading its trainable post-expert norm, so an empty receive reduces it) |
| `_glu_ffn(x, proj)` / `_grouped_expert_ffn(...)` | the GLU FFN on either stored layout | Nemotron-H (no gate), Muse Spark (a norm on each expert's output) / GptOss (three GEMMs with biases) |
| `_warm_expert_activation(gate_up)` | the combine over a synthetic `[T, 2M]` | GptOss, Nemotron-H |
| `_glu_combine_name()` | read off the `_fused_glu_mul` latch | GptOss, Nemotron-H |

A hook may only read the wrapped module and the `EPConfig`, and there are two things it must not do.

First, a hook must not issue a collective, because some model loading paths patch the layers before every rank has reached the group setup, and a collective issued there deadlocks the job instead of failing it. DeepEP builds its buffer lazily, at the first dispatch, for the same reason.

Second, a hook must not allocate any state that is sized by `world_size`, because such state works at 8 GPUs but runs out of memory at 512. These two rules are pinned per family in `tests/cpu/parallelism/test_ep_prologue_parity.py`.

**2. Declare the spec.** These are the fields in `MoEFamilySpec` that every family-keyed reader consults. If you don't declare a field, the family gets the default that most families share.

- `model_types`: every `config.model_type` that can appear in the family's checkpoints. The family's own type comes first, then the composite wrappers, text towers and remote-code spellings. Halo uses the union to resolve a checkpoint back to its family offline, for sharded merge, lazy load, quantize, unfuse and config export.
- `expert_weight_roots`: every attribute that may be stored as a direct expert `nn.Parameter`, across all of the family's config branches. Some branches are fused, and others are separate under ETP. The default is `GLU_PROJECTIONS`, which covers `gate_up_proj`, `gate_proj`, `up_proj` and `down_proj`. GptOss extends it.

    This field has the widest blast radius. It feeds the name-only weight-sync classifier and `expert_named_params()`, which serves the expert grad sync, the FP32 upcast and the checkpoint skip-set. If you forget a root, a trainable parameter gets no gradient sync, and the scan at construction time raises on it (`reject_unsynced_trainable_params` in `halo/trainers/parallelism/mode_setup.py`).

- `experts_container_attrs`: the attribute the block holds its experts under, default `experts`. Declare all of its spellings across revisions, such as GLM-4's `routed_experts`.
- `fused_contraction_axis`: the axis of the fused 3D tensors that is contracted. The default is the axis you get from the base export's `F.linear` layout, which is `[E, N, K]`, and only GptOss says `1`. The wrong axis block-scales the output dimension on a low-precision export, and every expert is then corrupted on dequantization.
- `shared_expert_attrs`: the attribute name(s) the block may hold its shared expert under. They are tried in order, and the first one that the block has is used as `_shared_expert_attr`, the export key. List all of the spellings across revisions. GLM-4, for one, serves both `shared_experts` and `shared_expert`.
- `export_key_renames`: `(module spelling, hub spelling)` pairs for a family whose in-library module names differ from its checkpoint's, inside an EP layer. The gathered save and the RL weight sync both revert transformers' own `WeightRenaming` entries off the load's record, but `merge_ep_shards.py`, which streams key by key with no model behind it, only reads these pairs, as does the EP layers' own gather. If you do not declare them, a merged save keeps the module spelling, and serving engines skip it (Laguna's module spells `shared_experts` where its hub spells `shared_expert`).
- `balancing_slot`: the slot for the routing bias that the checkpoint exports. Give every spelling of it, the live one first and then the one on the hub, and also the config flag that gates it, such as `use_expert_bias` on LFM-2. If a family doesn't have a slot, strict `bias_update` refuses it. Inspect the release's code and also the engines to see whether the router multiplies in fp32, either because there is a flag for it, such as Step's `need_fp32_gate`, or because it upcasts. Check that the stock router scores in fp32, and that if the release stores the bias in fp32, it is pinned ([Load precision](README.md#load-precision)). `tests/cpu/models/test_router_choice_roster.py` fails the family if its loads or saves round the bias, if its stock block picks other experts than its EP layer, or if its router multiplies in bf16 and it has not been listed there as one that should.
- `engine_loaded_buffers`: the hub tensors that the trainer holds as buffers and that an engine loads together with the parameters of one module, such as `gate.expert_bias` on Ling, and the config field that creates them on the engine. When an engine is only given some of the tensors of a module, vLLM's reload rewrites the module from uninitialized storage ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)). If the push omits a tensor that a syncable family has in its checkpoint, `tests/cpu/grpo/test_weight_sync_engine_loaded_buffers.py` fails until you document in its table why the engine keeps that tensor. The family also needs to have a row per engine in `tests/gpu/trainers/grpo/test_weight_push_exact.py`.
- `hub_conversion_keys`: the conversion-mapping keys that transformers uses for a vendor-namespace hub checkpoint. Each key must resolve to entries in the pinned version of transformers, otherwise the lazy load refuses. If transformers maps no conversions for a text-only class, the class plans with these keys.
- `exports_source_config_schema`: exports carry the `config.json` schema and `auto_map` modules of the source repo, for families that a pinned rollout server can't parse through transformers' serialization ([Checkpoints](../reference/checkpoints.md#exported-configjson)). If the source uses a legacy name for a field, or a float that JSON can't spell, nothing more is needed. If the source doesn't name any modules, it is only carried for a class in transformers' causal mapping. `test_the_no_auto_map_rule_reaches_the_text_class_alone` lists these classes.
- `frozen_expert_slots`: the packed expert layout of the release, which `frozen_quantized_experts` keeps. There is one `FrozenExpertSlot` per projection. It names the live weight, the release's stem and the sidecar scheme that the release writes, which can be `AMAX_DENOMINATOR_SIDECARS`, `MODELOPT_SIDECARS`, or a new `FrozenSidecarScheme`. The EP layer of the family must list `EPFrozenBankMixin` first in its bases. `frozen_expert_lora_refusal` explains why expert adapters over the banks have no export, and it refuses expert targets there ([Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)).
- `fp8_rollout_refusal`: why the family doesn't have a validated block-FP8 rollout server. It defaults to `UNVALIDATED_FP8_ROLLOUT`, and it's `None` once a GPU row has passed.
- `text_only_layout`: for a composite that transformers' CausalLM mapping doesn't name, see [Text-only load of a composite](#text-only-load-of-a-composite).
- `refuses_trl_image_rows`: why the family doesn't train on images with TRL's own vision collator and loss (DPO, KTO). Such a run is refused before the load.
- `image_rows_refusal`: why no method trains the family on images. It is for a composite whose vision inputs no row has carried, like Muse Spark. An image run is refused before the load by `resolve_vlm_run` (`halo/entrypoints/data_setup.py`).
- `remote_composite_refusal`: for a family that transformers also ships natively, why the composite of the release's own modeling file doesn't train. It's refused at the load, unless a text-only route narrows it away.
- `ep_layer_needs_remote_code`: for a family whose native class builds a block no EP layer claims, like Ling 3.0, why the EP layer requires the release's own modeling file. `reject_ep_without_family` refuses an EP group on the native class before the process groups.
- `expert_tp_refusal`: the reason expert tensor parallelism computes a function that differs from the family's own. Expert tensor parallelism sums the partial outputs of an expert's intermediate-axis shards after the combine. A nonlinearity between `down_proj` and the routing weight breaks that sum (Muse Spark's post-expert norm). `reject_unsupported_model` refuses an `expert_tensor_parallel_size` greater than 1 off `config.json`. The per-family ETP rows also skip over the family, through `_ETP_REFUSED_FAMILIES` in `tests/gpu/manifest.py`, which is verified against the specs.
- `supports_lazy_loading`, `supports_gradient_checkpointing`, `supports_routing_replay` and `supports_fp32_non_ep_params`: all default to `True`. If `supports_lazy_loading` is `False`, the EP loader falls back to `from_pretrained` and logs `lazy_family_unverified`. If any of the other three is `False`, the owning gate rejects the run, rather than silently corrupting it.
- `supports_mok`: defaults to `False`. Set to `True` once a GPU row (`tests/gpu/parallelism/ep/test_mok_backend.py`) demonstrates that the family's routed experts are the bias-free SwiGLU that [`moe_backend: mok`](../parallelism/expert-parallelism.md#mixture-of-kittens-backend) computes. Qwen3 and Qwen3.5/3.6 MoE are the families that declare it. If it is not declared, the load refuses `mok` before even loading the checkpoint.
- `weight_sync_refusal`: `None`, or the reason why no end-to-end weight sync into the family's served model is validated.
- `adapter_sync_backends`: the rollout backends that an engine run has validated `rollout_adapter_sync` on for this family. On these backends, it lifts that refusal and the engine client's `ADAPTER_SYNC_REFUSAL`. Defaults to empty.
- `adapter_module_refusals`: `(suffix, reason)` pairs for the modules that adapter sync and engine export refuse. A module is refused if any part of its dotted path ends in the suffix, as with `_message_gate` on Inkling-2-Mini. Defaults to empty.
- `synced_dense_towers`: the dense text towers under the family's composite spelling that a full-weight sync takes, once a GPU row has passed on both engines. Defaults to empty.
- `lazy_decodes_mxfp4`: `False` by default. Set this to `True` (gpt-oss) to allow the lazy loaders to use the family's MXFP4 release and decode its `<proj>_blocks` and `<proj>_scales` experts to bf16. Any other checkpoint-native quantization goes through `from_pretrained`.
- `lazy_decodes_static_fp8`: `False` by default. Set this to `True` (Mistral 4) to allow the lazy loaders to use the family's static-FP8 release (`quant_method: fp8` with no block grid) and decode each fp8 tensor to bf16 using its `_scale_inv` (`StaticFp8Decode`). [Per-family EP restrictions](../parallelism/expert-parallelism.md#per-family-ep-restrictions) publishes which family disables which capability and is pinned against the specs.
- `tool_call_terminator`: the special token that terminates a rendered tool call for a family whose own `generation_config` does not list it as an eos (gpt-oss's `<|call|>`). The trainer refuses to run a tool environment that does not stop on this token. If this field is not set, the gate passes the family without checking, and a served turn then runs past the end of its tool call.
- `toolkit_attention`: Halo implements this attention itself, and the family uses it on CUDA instead of the requested attention. It is for attention terms that no stock kernel takes, like Inkling 2's relative logits and sinks (`inkling2_relative_flex`).
- `eager_only_attention` and `dense_packing_leaks` are attention facts that the resolver and the collator gate read. `eager_only_attention` is why the family only runs eager attention, as for DeepSeek-V4. `dense_packing_leaks` is for a forward that does not pass `position_ids` to its mask, so packing is refused on a dense backend, as for GPT-OSS, Bailing/Ling and GLM-5 Next. Two other attention facts are read off the config, instead of coming from a family declaration. The head widths decide whether attention takes FA4's dedicated head_dim-256 kernel (`uses_fa4_dedicated_head_dim`), and `kv_lora_rank` decides whether it is the multi-head latent attention that this kernel does not train (`has_latent_attention`).
- `attention_reads_row_positions`: the family's attention reads the row index of a token, not only its relative distance to others, so offline GRPO scores each row alone, and it refuses a pipeline batch with more than one row. Packed RL micro-batches are refused too ([Row positions](../training-methods/grpo/offline.md#row-positions)). A llama-4 query scale does not require this flag, because it is read off the tower's `rope_parameters`.
- `unmarked_sequence_mixer`: a sequence mixer that the family's forward reaches without a segment marker, like Inkling's short convolutions. Multi-document rows are refused, and the refusal names the mixer. `allow_cross_document_linear_attention` lifts it ([Document isolation](../data/collators.md#document-isolation-under-packing)).
- `token_indexed_table`: a buffer that the family's routers index by token id, like DeepSeek-V4's `gate.tid2eid`. A new token has no row there, so a vocabulary grow is refused.
- GatedDeltaNet layers need no entry. If a config declares `linear_num_key_heads` / `linear_num_value_heads`, `has_gated_delta_net_layers` (`halo/models/attention/layout.py`) reads `linear_attention` in its `layer_types`, under any `model_type`. That is where packed rows get their segment markers, kernel refusal and multi-document FA2 default. The sites below stay keyed on `model_type`, since dense or spec-less families share their facts, so you should check each one for a new hybrid, Mistral-like or VL family. The `seq_idx` of ShortConv and Nemotron-H's Mamba is covered by `_SEQ_IDX_MODEL_TYPE_PREFIXES` in `halo/models/segment_markers.py`, and self-distillation's image-feature replay by `_VISION_REUSE_MODEL_TYPES` in `halo/trainers/distillation/self_distillation.py`. `apply_family_patches` in `halo/model_loading/model_preparation.py` has a `zaya` branch for Zaya's load patches and a `nemotron_h` branch for Nemotron-H's Mamba scan. Its Flash-Next branch is keyed on the class sets of `find_flash_next_classes`, and covers the host n-gram table and document forwards of Qwen3.8-Flash-Next and Qwen4.

**3. Declare the class contract.** The layer machinery reads these class attributes, and `EPDeepseekV4MoELayer` sets most of them.

- `HF_MODULE_NAMES`: the HF MoE block class name(s) this EP layer replaces, claimed once `families/roster.py` imports the class.
- The expert count is not declared. The base `detect_num_experts()` reads it off the expert container, either as the length of a per-expert `nn.ModuleList` or from its `num_experts`. If the container has neither, it raises at the first build.

    The config-level spellings are separate, and `resolve_expert_count`, `resolve_router_topk` and `resolve_expert_ffn_width` in `halo/models/moe/config_fields.py` hold them for every consumer. If your family's config uses a different name, extend the spellings in that file, not in a single consumer.

- `MoEFamilySpec.expert_layout`: the family's one `ExpertLayout` (`halo/models/moe/expert_layout.py`), which the EP gather, the RL weight sync and `merge_ep_shards.py` all apply through `to_hub_expert_tensors`:

    | Kind | Hub layout | Families |
    |---|---|---|
    | `FUSED` (default) | fused `experts.gate_up_proj` / `down_proj`, `F.linear` convention; `key_prefix=""` drops `experts.` where the EP layer replaces the container itself | Cohere2 MoE, DeepSeek-V4, Qwen3.5/3.6, Qwen3.8-Flash-Next, Mistral4, Inkling, Inkling 2, Muse Spark, Step-3.7, Zaya; Gemma4 bare |
    | `FUSED_SPLIT_PER_EXPERT` | the fused bank split into `experts.{i}.<gate\|up\|down>.weight` | GLM-4, GLM-5 Next, Laguna, Qwen3-Next, LFM-2 (`w1`/`w3`/`w2`) |
    | `SEPARATE_GLU` | gate/up/down stored apart, written per expert | Qwen3, Bailing |
    | `SEPARATE_MLP` | up and down of a gateless expert, written per expert under those names | Nemotron-H |
    | `INTERLEAVED_GLU` | GPT-OSS's interleaved `[g0, u0, ...]` pair with biases, matmul convention | GPT-OSS |

    A `FUSED` family declares `per_expert_keys`, its `(gate, up, down)` per-expert spelling, when transformers also loads that spelling. For DeepSeek-V4 and Cohere2 MoE this is the spelling on the hub. For Qwen3.5/3.6 and Qwen3.8-Flash-Next it is the spelling that `unfuse_moe_experts.py` writes. That tool refuses to run on a family without one, including `SEPARATE_MLP`, whose saves are already per expert.

    A runtime tensor that a layout has no branch for raises rather than being dropped from the export.

- Rollout-engine support is not a family declaration. The rollout engines that Halo pins both read the layout that a family's `ExpertLayout` writes, so nothing here is per engine.

    An engine's weight-sync client (`halo/weight_sync/clients/`) declares which families that engine can take an online update for, as `UNSERVABLE_MODEL_TYPES` (one loader fact per `model_type`). Add an entry there if the engine's loader is not able to take the chunked update. The GRPO scripts then refuse the pair right after reading the config (`reject_unsyncable_config`), and so does the trainer itself, at construction (`reject_unsyncable_model`). They both quote the entry ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

    If the engine cannot enforce a thinking budget for the family, add an entry to that same client's `UNENFORCEABLE_THINKING_BUDGET_MODEL_TYPES` (vLLM's Mistral 4), which is quoted in the budget refusal.

- `SUPPORTS_BIAS_BALANCING`: `True` for in-layer routing selection. It is inherited by every `EPSharedExpertsMoELayerBase` family. Use the shared helpers to do the routing selection. Do not add `self._transient_balancing_bias(...)` by hand. That bias is `None` when balancing is off, and also in native-adoption mode, where the adopted slot is already part of the selection. For score-routed layers (group-limited base, DeepSeek-V4, Inkling, LFM-2), take top-k over `self._selection_scores(scores)`. For logit-routed layers (GPT-OSS, Qwen3, Qwen3.5, Cohere2 MoE), use `self._biased_topk(logits)` or `_biased_route`, the latter also returning the family's unbiased `_gate_weights_at`. The gate weights come from the unbiased scores. `_dispatch_compute_combine` already records the load, so a route never does.

    A layer can also refuse bias balancing per instance, by overriding `enable_bias_balancing` in the layer. DeepSeek-V4 hash layers do this.

    Leave the flag itself `False` when your router lives outside of the EP layer (Gemma4) or when your model family has its own gate that owns a native balancing buffer (Zaya). An explicit `bias_update` on a model where no layer accepts the bias raises.

    Declaring support is also one of the three signals that `moe_balancing: auto` looks at ([`auto` resolution per family](../training-methods/callbacks.md#auto-resolution-per-family)).

- `MoEFamilySpec.balancing_slot`: the balancing slot that the family exports. The first spelling is the path in the live tree that the layer adopts, so that the sign-updates land in the exported state. If the config gates the slot, `config_flag` is the field that is flipped, and the slot also implements the `_materialize_native_balancing_slot` hook, as for LFM-2. If the family does not have a slot, the user can explicitly opt in with `bias_update_transient`.

- `SEVERS_AUX_LOSS`: `True` if the HF way of computing the aux loss is dead under EP, because `outputs.router_logits` stays empty. Bailing, DeepSeek-V4, Inkling, Nemotron-H and Muse Spark are such families. When `moe_balancing: auto` is set, Halo resolves these families to `bias_update` if a slot exports the bias, and to `none` with a warning otherwise (see `resolve_balancing_mode` in `halo/models/moe/balancing.py`; [`auto` resolution per family](../training-methods/callbacks.md#auto-resolution-per-family)).

- `_SHARED_EXPERT_REQUIRED`: `True` by default. If the family declares a shared expert, but the block doesn't have it, Halo raises it as a rename, rather than dropping the FFN from every output. This should only be set to `False` where the block may not have a shared expert, either because a config flag decides, as is the case for Bailing and Cohere2 MoE, or because upstream doesn't have one, as is the case for LFM-2 and Inkling 2.

    You only need to override `replicated_named_params()` when the replicated set has a different shape. The default is derived from the adopted name, so a family with the ordinary single shared expert needs no override. The ones that do are Qwen3.5/3.6 (whose gate is a second module), Nemotron-H (latent projections) and Muse Spark (latent projections and norms).

    Replicated submodules are FSDP-ignored and DP-averaged by the router hook. If you leave one undeclared, it trips the same construction-time scan.

- `_TOPK_WEIGHT_NORM_EPS`: the floor that the family's router adds to a top-k weight sum before dividing by it. The default is `1e-20`, the value used by DeepSeek-V3. Read it off your router. For Qwen3, Qwen3.5/3.6, Cohere2 MoE, Laguna and Step-3.7 it is `0.0`, for LFM-2 it is `1e-6`, and for Muse Spark it is `1e-15`.
- `_ROUTER_ATTR`: the attribute that the router hangs off, on both the block and the EP layer. It defaults to `gate`. For GptOss it is `router`.

    The expert activation function is not declared here. `_resolve_activation` reads `act_fn` from the expert container. If that is missing it reads `hidden_act` from the block, then from the block's config, and it raises if none of them names one.

    If the router is external to the EP layer, like Gemma4's sibling module, declare that by setting `_ROUTER_ATTR = None`. Nothing is adopted, no routing knob is read, and no grad-sync hook is registered. FSDP-ignored experts are synced by the trainer's post-backward sweep.

    A family that does this also sets `_SIBLING_ROUTER_ATTR` to the router's attribute on the module that holds both (Gemma4: `router`). Expert-TP and attention-TP partners then route on one copy of the router's input ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path), [Tensor Parallelism](../parallelism/tensor-parallelism.md#identical-input-requirement)). If the layer's call takes the router's picks and weights, `_agreed_call_inputs` narrows the layer's own agreement to the hidden states, as Gemma4's does.

- `_fused_glu_mul`: the single seam for the GLU combine. `_resolve_activation` latches it from the resolved activation.

    If your model family uses a clamped SwiGLU, rebind that seam in `_adopt_expert_compute` to `resolve_clamped_glu_mul` from `halo/kernels/fused_glu.py`. The clamp can be applied before the activation, as in DeepSeek-V4 and GLM-5 Next, or after it, as is the case for Step-3.7. You get the fused kernel for a SiLU gate, and the same clamps applied eagerly for any other gate.

    You should latch the combine function rather than overriding `_glu_combine`. The construction summary reports the latched callable by name, so with an override the summary may name a combine that isn't the one that runs. The fused `[gate | up]` path also runs the packed form of a latch without calling `_glu_combine`.

- `_OPTIONAL_ROUTING_KNOBS`: for an `EPGroupLimitedMoELayerBase` family only, the routing knobs (any spelling) its block, router and config do not declare, so the shared `_adopt_routing` may substitute a neutral default.

    Everything else is required, so an upstream rename raises instead of silently under-scaling every routed weight. Laguna, Step-3.7, Inkling 2 and Muse Spark have no group limiting and no `norm_topk_prob`. No family opts out of `routed_scaling_factor`.

**4. Expert LoRA.** If your new family introduces a new weight root that is stored, add an entry to `LORA_PROJECTION_COVERAGE` in `halo/models/moe/expert_lora_spec.py`, mapping the root to its logical `gate`, `up` or `down` projection. Without this, `expert_lora` silently never adapts the weight. The test `tests/cpu/peft/test_expert_lora_projection_coverage.py` catches this. It fails if any registered non-bias root is missing an entry.

**5. Sharded-save merge.** For the sharded save to be mergeable, there is no extra work to do for a new family, because `merge_ep_shards.py` resolves the checkpoint to its spec using `find_moe_family_spec(model_type)` and writes the spec's `ExpertLayout`. That is the same transform that the gathered save applies.

A `model_type` with no spec raises at trainer construction when `save_sharded_ep=True` (`reject_unmergeable_ep_sharded_save`). The same thing happens if the conversions applied at load time cannot be reverted by the merge's key-by-key stream, as is the case with a vendor namespace, or with SigLIP's `vision_model` level (`_reject_unmergeable_hub_keys` in `halo/checkpoint/parallel/ep.py`). Use the gathered save for those families.

Add the family to the test `test_full_merge_matches_gathered_save` in `tests/cpu/checkpoint/test_merge_ep_shards.py`.

**6. Buffers.** `finalize_loaded_model()` in `halo/model_loading/finalization.py` is the post-load repair every load path runs. It walks the two fixer chains in `halo/model_loading/buffer_repair.py` (`_ROTARY_FIXERS` for `inv_freq`, `_NON_PERSISTENT_FIXERS` for the rest) and re-ties shared weights. It also sets the FLA launch options that loaded modules need before their first launch (`apply_fla_launch_options`), namely the constant-`NB` q/k norm under `HALO_FLA_L2NORM_FIXED_NB` ([Qwen3.5 → Linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)).

It also attaches the external tables that a family keeps outside of its module state ([Checkpoints](../reference/checkpoints.md#external-tables)). Finally, it runs the kernel warm-ups that the family's patches registered with `register_kernel_warmup` (`halo/models/kernel_warmups.py`), so that a family's Triton kernels are compiled at load time and never in the middle of a run.

If the family has any non-persistent buffers, you need to add a fixer to the matching chain, because transformers 5 re-materializes all non-persistent buffers as `torch.empty_like`. If one of your buffers is not covered, it is still on meta when it reaches device placement, and the trainer raises there rather than train on uninitialized memory.

**7. Tests.** Use the DeepSeek-V4 trio as the template. It has two GPU rows that are registered in `tests/gpu/manifest.py`, and one CPU test.

The EP=2-vs-stock row (`tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family deepseek_v4`) is generated from `TINY_MOE_FAMILIES`, and family-specific checks go in its `FAMILY_CHECKS`.

The trainer test (`tests/gpu/trainers/sft/test_sft_ep_roundtrip.py --family deepseek_v4`) saves using the gathered EP path and reloads the checkpoint as a plain HF model. It is a thin subclass of `EPSftRoundTrip` in `tests/common/ep_sft_roundtrip.py`, so add one beside it and override only the family hooks.

The CPU test lives in `tests/cpu/models/test_deepseek_v4_support.py` and covers model registration, the gather/merge layout and balancing resolution.

You also need to add the family's tiny model to `TINY_MOE_FAMILIES` in `tests/common/tiny_models.py` (it is keyed on `model_type`) and its name to `_TINY_MOE_FAMILY_MARKERS` in the manifest. The merge-on-save and precompute-resume sweeps iterate over all of the entries. The test in `tests/cpu/conventions/test_tiny_family_roster.py` fails if a registered EP family is missing from either one.

The test in `tests/cpu/parallelism/test_ep_family_instantiation.py` builds the EP layer of every registered family, on its tiny model. The test in `tests/cpu/parallelism/test_ep_gc_replay.py` replays that layer's dispatch under gradient checkpointing, for every family whose layer supports it.

A family also has to be added to the roster of each axis it runs:

- A CP wrapper goes in `FAMILIES` in `tests/common/equivalence/cp_equivalence.py`, with `ulysses_cp=True` set
  on its `TinyFamily`.
- A TP-planned attention goes in `TP_MOE_FAMILIES` in
  `tests/gpu/parallelism/tp/test_tp_family_vs_reference.py`.
- A PP backbone goes in `_PP_MOE_FAMILIES` in the manifest.
- Each multimodal wrapper it ships under goes in `TINY_MOE_VLM_FAMILIES`.

A VL family's rows get their grid columns from `VLM_GRID_COLUMNS` and their masked placeholders from `resolve_media_token_ids`, in `halo/data/vlm_render.py`. If TRL's vision path does not carry the family, you need to declare `refuses_trl_image_rows`. `resolve_preference_vlm_run` (in `halo/entrypoints/data_setup.py`) reads it for DPO and KTO.

For a tiny row to mean anything, it has to reach the mechanism it is named after, and it should assert that it reached it. Four kinds of row pass without reaching it:

- A row with a document inside the top-k span of a sparse attention is attended to densely. To exercise the selection, the row needs to be longer than the blocks it can choose from.
- A row with a head dim that no flash kernel accepts never reaches a flash kernel.
- A row with a bias that is nearly zero survives the bf16 cast, so a lost fp32 pin would go unnoticed. `fill_release_scale_bias` in `tests/common/tiny_models.py` refuses a scale at which the bf16 cast does not change anything.
- A row with no zeroed-pixels control can pass with no image.

The image row of a composite builds its batch with `tiny_processor` and `tiny_image_batch` (`tests/common/tiny_processors.py`), so it does not need a released processor in the cache. Until the family has a spec, its tiny model goes in `TINY_UNWRAPPED_COMPOSITE_FAMILIES`.

If the family has 16 query heads per KV head and `head_dim` 128, add a row to `tests/gpu/kernels/test_fa4_gqa_ratio.py` with its head counts. The test checks FA4 against an fp64 reference for the causal, varlen, non-causal and rectangular log-sum-exp calls.

**8. Wire the docs.** A supported family needs `agent-docs/models/<name>.md`, an `examples/sft/<family>/` config, a [cookbook](../../human-docs/cookbooks/README.md) and a row in each family roster. The cookbook links the family page under Reference and names all of the family's recipes (`tests/cpu/conventions/test_cookbook_roster.py`), and each training command it shows is put through the startup checks by `tests/cpu/config/test_cookbook_commands.py`.

Three rosters are pinned to the registries and fail `tests/cpu/parallelism/test_docs_limitation_tables.py` until the row is added: the [compatibility matrix](README.md#compatibility-matrix), the [EP supported-models table](../parallelism/expert-parallelism.md#supported-models) and the human [Supported Matrix](../../human-docs/supported-matrix.md#model-families). A family that turns off an EP capability, or that an engine's client refuses, also needs a row in [Per-family EP restrictions](../parallelism/expert-parallelism.md#per-family-ep-restrictions) and the [engine table](../infrastructure/rollout-servers.md#which-families-each-engine-serves), which are pinned by the same test.

The per-family list in [Supported Models](README.md#per-family-pages) and the human guide's [Supported Models](../../human-docs/models.md) table are maintained by hand.

## Add CP support

The full procedure is in [Context Parallelism → Adding a new model](../parallelism/context-parallelism.md#adding-a-new-model). The machinery lives in `halo/distributed/context_parallel/`.

1. **Write a wrapper** for the model in `families.py`, and declare `HF_MODULE_NAMES`. For the optimized path, copy `Qwen3MoeUlyssesAttention` and subclass `UlyssesAttention`. That path applies RoPE before the all-to-all and uses native GQA. If the Q/K and V head dims are different, copy `Glm4MoeLiteUlyssesAttention` and subclass `MLAUlyssesAttention`.

    There is no accept list to edit. `ULYSSES_ATTENTION_MAP` is read off the `UlyssesAttention` subclass tree, so defining the wrapper registers it, and it raises if you define two wrappers for the same HF name.

2. **Meet the runtime requirements**: CP requires a real Flash Attention implementation (`SUPPORTED_ATTN_IMPLEMENTATIONS` in `model_rules.py`), unless the wrapper declares `REQUIRES_FLASH_ATTN_LABEL = False`, as Bailing's does, in which case any label is fine. Also, `cp_size` must evenly divide both `num_attention_heads` and `num_key_value_heads`.

    Override `_resolve_scaling` if the module computes its scale inline. Override `OUTPUT_PROJECTION` if it names its output projection something other than `o_proj`.

3. **Test** by running `tests/gpu/parallelism/cp/test_cp_correctness.py`. Then add the family to the CP roster, which is `FAMILIES` in `tests/common/equivalence/cp_equivalence.py`, and set `ulysses_cp=True` on its `TinyFamily`. If no family in the roster builds a wrapper, `tests/cpu/conventions/test_tiny_family_roster.py` fails.

The wrapper takes the Q/K/V tensors and cuts out the slice that belongs to the local rank before doing the all-to-all. It applies RoPE on the correct side of the all-to-all for the layout, runs the output projection locally and passes the position IDs through the chunk boundary. The final all-to-all is the base's. The wrapper refuses live per-head buffers, rather than trying to slice them, so GPT-OSS's wrapper raises an error on sinks that are not reset.

CP works for the full-attention blocks, and it also works for the layers claimed by `ULYSSES_GATED_DELTA_MAP` ([Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft)). For every other layer that runs along the sequence axis, the run is refused through `_UNSUPPORTED_SEQUENCE_AXIS_LAYERS` and the `linear_attention` layer type.

## Add TP support

- **A dense model with `base_model_tp_plan`** needs no extra configuration, because `tp_plan="auto"` handles it, as it does for Llama, Mistral and the dense variants of Qwen.
- **Selective TP for a MoE** works both with pure TP and with EP+TP, and it takes two additions. Add the attention's class to `TP_SHARDABLE_ATTENTION_CLASSES` in `halo/distributed/tensor_parallel/parallelize_attention.py`, and add the family to `TP_MOE_FAMILIES` in `tests/gpu/parallelism/tp/test_tp_family_vs_reference.py`. You don't have to opt MoE blocks out, since the selective path only visits attention submodules. `embed_tokens` and `lm_head` stay replicated.

    If your attention has some nonstandard shape, like GLM-4's LoRA-style compression or GPT-OSS's sinks, add a case to `parallelize_attention.py`. If it's not shardable, as in the case of DeepSeek-V4's shared-KV MQA, leave it off the list. `apply_tp_to_attention_only` raises if it ends up patching zero modules.

- MLA attention (a `q_b_proj` / `kv_b_proj` pair) is already handled by that plan. Only the expansions are sharded, the KV-head divisibility check is skipped and `register_mla_rope_grad_reduction` sums the per-rank-partial rope rows of `kv_a_proj_with_mqa` in backward.

    A hybrid stack shards its full-attention layers only, so its per-rank footprint falls by far less than `1/tp_size`.

## Vendoring a model

If the model isn't in transformers yet, or its `trust_remote_code` path conflicts with the v5 pin, vendor the model. Remove the vendoring at step 5 once transformers has the family.

1. **Copy `configuration_*.py` and `modeling_*.py`** into `halo/models/<name>/`. Before importing the modeling module, seed `HARDCODED_CONFIG_FOR_MODELS["<name>"]` (from `transformers.utils.auto_docstring`). Otherwise, `@auto_docstring` raises "Config not found". If a hub checkpoint stores its experts per expert, while your modeling file fuses them, there is no entry for that in transformers' conversion mapping. In that case, you need to declare the layout on the spec, via `expert_layout` with its `per_expert_keys`, which is then read by the gather and the lazy loader.
2. **Register in a module** rather than in the package `__init__.py`, because all of the package inits under `halo/`, except for the `halo/__init__.py` bootstrap, only contain a docstring (`tests/cpu/conventions/test_package_inits.py`). Put the calls in `halo/models/<name>/registration.py`:

    ```python
    AutoConfig.register("<name>", YourConfig)
    AutoModelForCausalLM.register(YourConfig, YourForCausalLM)
    ```

3. **Trigger registration.** Import that module at module level, for its side effects, in `halo/model_loading/model_preparation.py`, which all the loaders import before resolving an `Auto*` class. This is how the seq-cls heads in `halo/models/upstream/seq_cls_heads.py` register.

    `apply_remote_code_compat_shims()` restores transformers APIs that have been removed, `is_torch_fx_available` and `ROPE_INIT_FUNCTIONS['default']`. It also binds names that remote files call without importing them (`DynamicLayer`). A plain function listed to `use_kernelized_func` is left unswapped where `kernels` would refuse it at import, as it would for Laguna 2.1's `apply_rotary_pos_emb`.

    It also patches every loaded remote module for dispatchless eager attention, and converts legacy list-form tied-weight keys to the v5 dict form. `reject_untieable_list_ties` refuses a tied config that carried such a list, because `{}` ties nothing.

4. **Add a CPU test**, `tests/cpu/models/test_<name>_registration.py`, that checks that `AutoModelForCausalLM.from_pretrained` resolves to your class.
5. **Remove the vendoring** once the model is in upstream. Delete the registration test, the directory and its registration import, and re-key any patches, the Liger spec and the EP layer to the upstream module. State the trigger for the removal, which is the upstream PR, in the docstring of `halo/models/<name>/__init__.py`.

If an HF model only needs `trust_remote_code=True` (Bailing/Ling, Laguna), you don't vendor anything, and it takes the shims path.

transformers copies remote code into a module cache that a node's ranks share (`HF_MODULES_CACHE`), and it overwrites a module there in place. `halo/model_loading/remote_code.py` makes each copy land whole, using the checkpoint staging writes, so a rank never imports a module that a peer is still writing. It is imported by every loader, training entry point and `from_pretrained_verified` caller. The remote code that a save writes next to a checkpoint also lands whole.

## Declare Liger coverage

Upstream Liger's `MODEL_TYPE_TO_APPLY_LIGER_FN` is incomplete. It doesn't cover every model that Halo supports, and it covers some only in part. A family that is missing from both registries warns at model load that the run trains unfused, and an explicit `liger_kernel_config` key is refused for it.

To get coverage for a family, add a `LigerFamilySpec` in `halo/model_loading/liger/family_specs.py`. There is no per-family applier module.

1. **Name the classes that fill each role:** `rms_norm`, `gated_rms_norm` (a linear-attention block's `norm(x) * w * act(gate)`, served by `fla`), `glu_mlp`, `causal_lm`.

    Then set the variant parameters:

    - `rms_norm_offset` and `rms_norm_casting_mode` for a Gemma-style `(1 + w)` norm or an fp32 weight multiply
    - `rms_norm_kernel="native"` to serve an offset-free norm with torch's fused `F.rms_norm` instead of Liger's
    - `router_aux_loss_in_head` for a head that adds the router aux loss after the projection
    - `rope=True` only for a full-width `rotate_half` rotary

    `trust_remote_code` families set `remote_classes`, which lists every class their roles name, instead of `modeling_module`. The patch is applied when transformers loads the modeling file. A native family whose hub repos also ship their own modeling file through `auto_map`, like Laguna, sets both.

    For a multimodal wrapper, only list the `model_type` if the text tower can be nothing but this family. Otherwise the dispatch resolves it through `text_config`, which forces the fused loss off, because the wrapper's own head runs.

2. **Declare a role only where the kernel is exact.** Each of these would silently compute a different function: a clamped GLU, a trained output scale, a weightless or gated norm, a partial or interleaved rotary, or a head that truncates the vocabulary.

    Leave it off and say why in the spec comment.

3. **Set `flce_default=True`** only if the `[seq, vocab]` logits plane is the binding memory limit for the family. The generic default is to keep the logits for metrics. **Set `fp32_logits=True`** if the head casts its logits to fp32. `tests/cpu/model_loading/test_liger_family_coverage.py` reads this off the forward.
4. **Set `delegates_to_upstream=True`** in two cases. The first is that upstream already covers the family and the spec is only adding to it (dense Qwen3.5/3.6). The second is that the spec takes over a role that upstream gets wrong (GptOss's norm casting, Gemma 4's EP-surviving dense MLP, the Qwen MoE `swiglu`, which would also swap the routed experts). In the second case, set the withheld flag in `upstream_off`, and the spec must fill the role.

    A MoE family's routed experts never run Liger's fused MoE kernel (`LigerExperts`). If upstream's `swiglu` could swap them, and your spec does not withhold it, the dispatch forces the flag off whenever Halo does not wrap the experts ([Routed experts](../optimization/liger-kernels.md#routed-experts)).

    Your spec only needs to name the roles that it leaves eager or takes over. Upstream's applier runs first, with every other flag it declares.

    A delegating spec is checked by three derived guards. The upstream applier is resolved from liger-kernel's own registry by `model_types`. If upstream stops covering the family, the import raises. It also raises if aliases stop sharing one applier, or if a flag that the added role rides has left its signature.

    The spec must add a role of its own to a native modeling module. If upstream has already swapped in its own version of a named class, the patch raises. It looks at the `__module__` of the class itself, so it can tell the two swaps apart.

    `cross_entropy` is never passed to upstream, whose branch rebinds `F.cross_entropy` for the whole process, so Halo's scoped patch serves it for every family.

5. **The CPU suite gates it.** In `tests/cpu/model_loading/test_liger_family_coverage.py`, every family in the roster has to resolve to an applier, and each class it declares has to exist. Each norm it declares has to be the one the chosen Liger variant computes, and each MLP and head has to be the canonical body.

    `test_liger_upstream_delegation.py` pins the delegation seam. Add the GPU numerics case to `tests/gpu/kernels/test_liger_family_kernels.py`.
