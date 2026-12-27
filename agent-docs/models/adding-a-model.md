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

Plain FSDP works without changes for any `AutoModelForCausalLM` that fits on a single GPU ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

Pipeline parallelism is an allowlist, so a new backbone only splits under PP once its class is in a `validated=True` `PPFamilySpec` in `PP_FAMILY_SPECS` (`halo/distributed/pipeline_parallel/families.py`). Use `STOCK_FORWARD_PP` when the upstream forward splits as-is. Add the spec after the backbone's PP GPU rows pass, and add a MoE to `_PP_MOE_FAMILIES` in `tests/gpu/manifest.py`. Until then, `reject_unsupported_pp_structure` refuses it by name.

Multimodal models work as well. The loaders resolve the class through `resolve_auto_model_class()` (`halo/model_loading/model_preparation.py`), so any `model_type` in transformers' image-text-to-text mapping loads via `AutoModelForImageTextToText` rather than dropping the vision tower. The training scripts detect a VLM from its config and route the load through `load_distributed_model`, so a MoE VLM gets EP/CP/TP on the multimodal wrapper (`has_routed_experts` finds the experts on the nested `text_config`). There is no VLM-specific EP-layer work. A prefix-LM family, whose decoder reads the prefix/suffix split from `token_type_ids` (PaliGemma), is declared in `PREFIX_LM_MODEL_TYPE_PREFIXES` (`halo/models/attention/prefix_lm.py`), which keeps it off flash kernels and has the VLM collators write that split ([SFT → Vision-language models](../training-methods/sft.md#vision-language-models)).

A composite does not have to declare anything for its towers. FSDP2 groups its input embedding with the module whose forward reads it, either under `.model` or at the wrap's root for a composite that holds `language_model` itself ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)). A tower's checkpointed blocks train under reentrant checkpointing whether or not it declares `get_input_embeddings` ([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)). A lazy load draws a checkpoint-absent tensor with the `_init_weights` of the nearest model above it, and the coverage gate reads the `_keys_to_ignore_on_load_missing` the root aggregates from its children.

## Attention backend

Auto-detection covers a family whose attention the installed kernels already run. It does not cover a head dim no flash kernel accepts, a kernel without the deterministic backward the run asks for, attention sinks, or position IDs the modeling never forwards.

These cases are handled in two places. `resolve_attn_implementation` (`halo/models/attention/selection.py`) narrows the backend from the family's own capabilities. `apply_family_patches` (`halo/model_loading/model_preparation.py`) applies the family's patches, keyed on that backend, and returns the implementation the model is built with (the backend, or a variant of it such as Gemma 4's `sdpa_flex_sliding`). The policy and frozen loaders and the reward-model scorer on a CUDA device call it before their build. The embedding SentenceTransformer load and a trainer's path-string model load (`resolve_trainer_model`) call it on every load, with `None` where no backend is pinned, which only applies the patches that are not keyed to a backend.

Add the family predicate next to the existing ones and wire it into whichever of the two applies. The per-family matrix is in [Flash Attention](../optimization/flash-attention.md#model-specific-handling).

## Correct the conversion mapping

transformers' `conversion_mapping` both spells a checkpoint's keys at load and reverts them at save, so a wrong entry shows up as randomly initialized weights or an export no engine reads. A family corrects it with one `ConversionOverride` in `CONVERSION_OVERRIDES` (`halo/models/upstream/conversion_overrides.py`), never inside `apply_family_patches`, which stock `from_pretrained` never calls. The leaf registers at import, and `checkpoint_keys.py` and `checkpoint_coverage.py` both import it, so every load, revert and tool reads the corrected mapping.

An entry names `key` (a `model_type` or class name), `upstream` (transformers' own entries as `(sources, targets)`, empty where it ships none) and `rewrite` (from those entries to the ones to register). If transformers' entries stop matching `upstream`, the import raises, because a rewrite of moved entries would misplace weights with no other symptom. This way the mismatch is caught at the pin bump, where it is cheapest to fix.

`get_model_conversion_mapping` also hands registered entries to remote-code classes of the same `model_type`, and a hub's own modeling file may register with `overwrite=True`, replacing the entry for the whole process. A model built from transformers' own classes in that process then refuses to load (`verify_conversion_overrides_intact`). Run the tool rows for such a family with `--trust_remote_code` both on and off.

## Text-only load of a composite

`text_only_model` needs a text class to build. Where transformers' CausalLM mapping takes the composite's `model_type`, the Auto factory narrows the config itself and you declare nothing. For a composite it does not map, declare `text_only_layout` on the spec. `resolve_text_only_config` then gives the load its text sub-config, whose `model_type` must have a CausalLM entry. Its conversion mapping also needs to drop the composite level ([above](#correct-the-conversion-mapping)).

`CompositeTextLayout` says where the composite stores what the export keeps at the root, and `reattach_vision_tower.py` reads it. Its defaults are the wrapper layout (`model.*` to `model.language_model.*`, `lm_head.*` and `mtp.*` in place). Every other tensor is carried from the base, and an MTP tail the export trained supersedes the base's.

If a family also declares `exports_source_config_schema`, its text-only export keeps transformers' own schema, since its source is the composite.

## Replacing an upstream forward

Use `patch_upstream_forward` (`halo/models/upstream/upstream_guard.py`) to replace a forward whose parameters stay upstream's. It checks the names and order of upstream's parameters against the replacement's, so a release that changes them fails at load, and a second call changes nothing. Guard any other upstream signature a replacement is written for with `verify_upstream_parameters` from the same module. If a replacement names `cache`, mark it with `@takes_legacy_cache_names` from the same module, otherwise a caller's `past_key_values=` or `cache_params=` lands in `**kwargs` and the forward runs with no cache. A Halo forward that calls a backbone passes the cache under `resolve_cache_name(backbone.forward)`, because a remote-code backbone declares `past_key_values`. If the forward calls a module-level helper, replace the helper instead of copying the forward, as `halo/models/families/nemotron_h.py` does for the Mamba scan. A forward that walks a packed row reads `row_documents` (`halo/models/row_documents.py`), which gives each document's span and its unpadded tokens.

Assign a class's `forward` only through `patch_layer_forward` (`halo/models/gradient_checkpointing.py`), which `patch_upstream_forward` calls. transformers checkpoints a `GradientCheckpointingLayer` inside the wrapper it puts around the class's `forward`, so a bare `cls.forward = ...` on such a layer turns its checkpointing off with no error. The helper wraps the replacement the same way. `tests/cpu/conventions/test_class_forwards_through_helper.py` fails on a bare class-level assignment under `halo/`. Patching one instance (`backbone.forward = ...`) is not affected.

## Declare the head transform

The chunked GRPO log-probs (`use_chunked_grpo_logprobs`) and the chunked distillation loss of teacher distillation and self-distillation (`use_chunked_distillation_loss`) both compute logits from the backbone's hidden state rather than calling `*ForCausalLM.forward`, as does the PP stage seam. If that forward applies anything around `lm_head` (a hidden-state scale, a logit scale or division, a softcap, a vocabulary cut), you have to declare it, or the chunked path refuses the family.

To declare it, subclass `HeadTransformSpec` in `halo/models/head_transform.py`, list the causal-LM class names in `HF_MODULE_NAMES`, and build the `HeadTransform` from the config in `transform`. Resolution walks the class's MRO, so a family with no spec gets the base, which applies `final_logit_softcapping` where the config sets it.

`verify_head_transform` checks the declaration. It runs the family's own forward on a meta-device shell, with a backbone that emits a fixed hidden state and a small stand-in output embedding, and raises when the declaration does not reproduce the logits. `tests/cpu/models/test_head_transform.py` runs that check over every roster class, the MoE ones derived from the EP layer registry, and compares the chunked sweep's log-probs and gradients with each listed tiny model's forward. Add the family's tiny model there, and a dense family to the dense roster.

## Declare the MTP head

If a family's release stores an MTP tail, add one entry to `halo/models/mtp/spec.py`: in `MTP_HEAD_SPECS` if the tail is the family's own decoder layers plus a projection and norms, or in `MTP_REFUSALS` with the reason otherwise. `tests/cpu/models/test_mtp_head_spec.py` fails a class naming a tail in `_keys_to_ignore_on_load_unexpected` with neither.

A spec only declares what a release spells its own way: the placement (`root` for `mtp.*`, `list` for the decoder list's entry at `num_hidden_layers`), the projection and norm paths, trunk copies the release stores, and a drafter that zeroes the first embedding. The layer class, index and norm class are read off the trunk.

For a spec:

- [ ] Add the release's config and tail keys to `tests/common/mtp_release_tails.json`, read from its safetensors header, so a save's keys are held to them.
- [ ] Add the tiny family to `MTP_TINY_FAMILIES` (`tests/common/mtp_heads.py`). For a new placement, or a family with its own head chain, add a `--mode ep` row to `test_sft_mtp_head.py` and to `test_sft_mtp_head_checkpoint.py`. For a new layer class, reuse the rows of its placement at `--arms soft`.
- [ ] Confirm that the head trains inside the forward. `tests/cpu/models/test_mtp_head.py` checks causality and the soft identity per tiny family, and fails a head that reads its own target.
- [ ] Serve a `head_only` export on each engine that takes the family, with `test_sft_mtp_head_serving.py`. If either loader checks completeness, the export must write what it reads, as GLM-4's trunk copies do.
- [ ] Add the family to the table in [MTP heads](../optimization/mtp-heads.md#families) and its model page.

## New release of a supported family

A checkpoint under a `model_type` a spec already claims often loads with nothing to add. Check before training it:

1. **Read rank 0's `LOAD REPORT`.** transformers prints one where a load is not clean. An `UNEXPECTED`, `MISMATCH` or `CONVERSION` line names a key the class or the mapping does not take ([Correct the conversion mapping](#correct-the-conversion-mapping)).
2. **New config spellings** extend the registries in `halo/models/moe/config_fields.py`, and a new `model_type` extends the spec's `model_types`. A composite wrapper or text tower is a `model_type` too.
3. **A hub modeling file** (`trust_remote_code`, `model_revision` pinned) may differ from transformers' class. Read it to see what the EP layer assumes: the expert and router spellings on the spec, `_SHARED_EXPERT_REQUIRED`, `_OPTIONAL_ROUTING_KNOBS` and the router's own `_TOPK_WEIGHT_NORM_EPS`.
4. **Add a recipe** under `examples/`. `tests/cpu/config/test_examples_roster.py` checks it against the cached `config.json` for expert count against `expert_parallel_size`, context window and export contract. Name it in the family's [cookbook](../../human-docs/cookbooks/README.md) too, because `tests/cpu/conventions/test_cookbook_roster.py` fails until it is there.
5. **Serving.** Check the [engine table](../infrastructure/rollout-servers.md#which-families-each-engine-serves). Whether an online update lands depends on the release's own loader, not the family.

## Add EP support

EP mechanics are in the [Expert Parallelism guide](../parallelism/expert-parallelism.md). A new family is three pieces:

- a frozen `MoEFamilySpec` constant in `halo/models/moe/family_specs.py`, listed in `MOE_FAMILY_SPECS`. It holds the family's facts, which offline tools, config writers, weight sync and the loaders read by `config.model_type` without importing EP;
- one EP layer class in `halo/distributed/expert_parallel/families/<name>.py` declaring `FAMILY = <SPEC>`;
- one import line in `families/roster.py`, which builds `MOE_LAYER_MAP` from the imported classes' `HF_MODULE_NAMES` (a duplicate HF class name raises at import).

`tests/cpu/models/test_moe_family_specs.py` holds every spec to exactly one family class, and the spec index refuses a `model_type` two specs claim.

**1. Write the EP layer.** Subclass `EPSharedExpertsMoELayerBase` when the forward is the routed template, which routes the flattened tokens and then runs the routed and shared experts. Provide `route_tokens_to_experts` over the fp32 router logits (LFM-2, Cohere2 MoE), or override `_route_hidden_states` when the router routes itself (Qwen3, Qwen3.5, Bailing, and DeepSeek-V4, whose hash layers route by input id). Subclass `EPGroupLimitedMoELayerBase`, which sits on top of it, when routing has the six DeepSeek-V3 group-limited knobs (GLM-4, Laguna, Mistral4, GLM-5 Next, Step-3.7, Nemotron-H, Inkling 2, Muse Spark). Subclass `EPMoELayerBase` directly only when the forward has another shape (GPT-OSS, Gemma4, Inkling, Zaya). Copy from the closest layout:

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

A hook may only read the wrapped module and the `EPConfig`. No hook may issue a collective, because some load paths patch layers before every rank has reached group setup, and a collective there deadlocks the job rather than failing it. This is also why DeepEP builds its buffer lazily, at the first dispatch.

No hook may allocate state sized by `world_size` either, because such state works at 8 GPUs but runs out of memory at 512. Both rules are pinned per family in `tests/cpu/parallelism/test_ep_prologue_parity.py`.

**2. Declare the spec.** Every family-keyed reader consults these `MoEFamilySpec` fields, and a field you leave out takes the default most families share.

- `model_types`: every `config.model_type` its checkpoints carry, the family's own first, then the composite wrappers, text towers and remote-code spellings. That union resolves a checkpoint back to its family offline (sharded merge, lazy load, quantize, unfuse, config export).
- `expert_weight_roots`: every attribute the family may store as a direct expert `nn.Parameter`, across all config branches (fused, or separate under ETP). The default `GLU_PROJECTIONS` covers `gate_up_proj`, `gate_proj`, `up_proj` and `down_proj`, and GptOss extends it.

    This field has the widest blast radius. It feeds `expert_named_params()` (used for the expert grad sync, FP32 upcast and checkpoint skip-set) and the name-only weight-sync classifier. If you miss a root, a trainable parameter gets no gradient sync, and the construction-time scan (`reject_unsynced_trainable_params`, `halo/trainers/parallelism/mode_setup.py`) raises on it.

- `experts_container_attrs`: the attribute the block holds its experts under (default `experts`). Declare every spelling across revisions, as GLM-4's `routed_experts`.
- `fused_contraction_axis`: which axis of the fused 3D tensors contracts. The default is the base export's `F.linear` `[E, N, K]`, and only GptOss says `1`. The wrong axis block-scales the output dim on a low-precision export and corrupts every dequantized expert.
- `shared_expert_attrs`: the attribute name(s) the block may hold its shared expert under, tried in order. The first one the block has becomes `_shared_expert_attr`, the export key. List every spelling across revisions (GLM-4 serves `shared_experts` and `shared_expert`).
- `export_key_renames`: `(module spelling, hub spelling)` pairs for a family whose in-library module names differ from its checkpoint's inside an EP layer. The gathered save and the RL weight sync revert transformers' own `WeightRenaming` entries off the load's record, but `merge_ep_shards.py`, which streams key by key with no model behind it, reads only these pairs, as does the EP layers' own gather. If you do not declare them, a merged save keeps the module spelling, which serving engines skip (Laguna's module spells `shared_experts` where its hub spells `shared_expert`).
- `balancing_slot`: the checkpoint-exported routing-bias slot, every spelling (live first, then the hub respelling) plus the config flag that gates it (LFM-2 `use_expert_bias`). Strict `bias_update` refuses a family without one. Check in the release's code and the engines whether the router multiplies in fp32 (a flag such as Step's `need_fp32_gate`, or an upcast), that the stock router scores in fp32, and that a bias the release stores in fp32 is pinned ([Load precision](README.md#load-precision)). `tests/cpu/models/test_router_choice_roster.py` fails a family whose loads or saves round the bias, whose stock block picks other experts than its EP layer, or whose router multiplies in bf16 without being named there as one that should.
- `engine_loaded_buffers`: hub tensors the trainer holds as buffers and an engine loads beside the parameters of one module (Ling's `gate.expert_bias`), plus the config field that creates them on the engine. vLLM's reload rewrites a module that received part of its tensors from uninitialized storage ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)). `tests/cpu/grpo/test_weight_sync_engine_loaded_buffers.py` fails on a syncable family's checkpoint tensor that the push leaves out until its table says why the engine keeps it, and `tests/gpu/trainers/grpo/test_weight_push_exact.py` needs a row per engine for the family.
- `hub_conversion_keys`: transformers' conversion-mapping keys for a vendor-namespace hub checkpoint. Each must resolve to entries in the pinned transformers, or the lazy load refuses. A text-only class transformers maps no conversions for plans with them.
- `exports_source_config_schema`: exports carry the source repo's `config.json` schema and `auto_map` modules, for a family a pinned rollout server cannot parse through transformers' serialization ([Checkpoints](../reference/checkpoints.md#exported-configjson)). A source that spells a field through a legacy name, or holds a float JSON cannot spell, needs nothing more. A source that names no modules is carried only for a class in transformers' causal mapping, and `test_the_no_auto_map_rule_reaches_the_text_class_alone` lists those.
- `frozen_expert_slots`: the release's packed expert layout, one `FrozenExpertSlot` per projection, which `frozen_quantized_experts` keeps. A slot names the live weight, the release's stem and the sidecar scheme the release writes (`AMAX_DENOMINATOR_SIDECARS`, `MODELOPT_SIDECARS`, or a new `FrozenSidecarScheme`). The family's EP layer lists `EPFrozenBankMixin` first in its bases. `frozen_expert_lora_refusal` says why expert adapters over the banks have no export, which refuses expert targets there ([Frozen expert banks](../optimization/low-precision-moe-kernels.md#frozen-expert-banks)).
- `fp8_rollout_refusal`: why no block-FP8 rollout server is validated for the family (default `UNVALIDATED_FP8_ROLLOUT`), `None` once a GPU row passed.
- `text_only_layout`: a composite transformers' CausalLM mapping does not name ([Text-only load of a composite](#text-only-load-of-a-composite)).
- `refuses_trl_image_rows`: why TRL's own vision collator and loss (DPO, KTO) do not train the family on images, refused before the load.
- `image_rows_refusal`: why no method trains the family on images, for a composite whose vision inputs no row has carried. `resolve_vlm_run` (`halo/entrypoints/data_setup.py`) refuses an image run before the load (Muse Spark).
- `remote_composite_refusal`: why the composite of the release's own modeling file does not train, for a family transformers also ships natively, refused at the load unless a text-only route narrows it away.
- `ep_layer_needs_remote_code`: why the family's EP layer needs the release's own modeling file, for a family whose native class builds a block no EP layer claims (Ling 3.0). `reject_ep_without_family` refuses an EP group on the native class before the process groups.
- `expert_tp_refusal`: why expert TP computes another function for the family. Expert TP sums the partial outputs of an expert's intermediate-axis shards after the combine, and a nonlinearity between `down_proj` and the routing weight breaks that sum (Muse Spark's post-expert norm). `reject_unsupported_model` refuses `expert_tensor_parallel_size` > 1 off `config.json`, and the per-family ETP rows skip the family (`_ETP_REFUSED_FAMILIES` in `tests/gpu/manifest.py`, held to the specs).
- `supports_lazy_loading` / `supports_gradient_checkpointing` / `supports_routing_replay` / `supports_fp32_non_ep_params`: each defaults to `True`. If `supports_lazy_loading` is `False`, the EP loader falls back to `from_pretrained` and logs `lazy_family_unverified`. If any of the others is `False`, the owning gate rejects the run instead of corrupting it silently.
- `supports_mok`: default `False`; `True` once a GPU row (`tests/gpu/parallelism/ep/test_mok_backend.py`) shows the family's routed experts are the bias-free SwiGLU that [`moe_backend: mok`](../parallelism/expert-parallelism.md#mixture-of-kittens-backend) computes (Qwen3 and Qwen3.5/3.6 MoE). Undeclared, the load refuses `mok` before the checkpoint.
- `weight_sync_refusal`: `None`, or the reason no end-to-end weight sync into the family's served model is validated.
- `adapter_sync_backends`: the rollout backends an engine run validated `rollout_adapter_sync` on for the family, where it lifts that refusal and the engine client's `ADAPTER_SYNC_REFUSAL`; empty by default.
- `adapter_module_refusals`: `(suffix, reason)` pairs, empty by default. Adapter sync and engine export refuse a module if any part of its dotted path ends in the suffix, as with `_message_gate` on Inkling-2-Mini.
- `synced_dense_towers`: the dense text towers under the family's composite spelling that a full-weight sync takes, after a GPU row on both engines, empty by default.
- `lazy_decodes_mxfp4`: default `False`; `True` (gpt-oss) lets the lazy loaders take the family's MXFP4 release and decode its `<proj>_blocks` / `<proj>_scales` experts to bf16, where any other checkpoint-native quantization takes `from_pretrained`.
- `lazy_decodes_static_fp8`: default `False`; `True` (Mistral 4) lets the lazy loaders take the family's static-FP8 release (`quant_method: fp8`, no block grid) and decode each fp8 tensor with its `_scale_inv` to bf16 (`StaticFp8Decode`). [Per-family EP restrictions](../parallelism/expert-parallelism.md#per-family-ep-restrictions) publishes which family switches off which capability, pinned against the specs.
- `tool_call_terminator`: the special token that ends a rendered tool call, for a family whose own `generation_config` does not list it as an eos (gpt-oss's `<|call|>`). The trainer refuses a tool environment that does not stop on it. If the field is unset, the gate passes the family without a check, and a served turn runs past its call.
- `toolkit_attention`: Halo's own attention implementation the family runs on CUDA in place of the requested one, for attention terms no stock kernel takes (Inkling 2's relative logits and sinks: `inkling2_relative_flex`).
- `eager_only_attention` and `dense_packing_leaks` are the attention facts the resolver and the collator gate read. The first is the reason the family runs eager only (DeepSeek-V4). The second marks a forward that does not pass `position_ids` to its mask, so packing is refused on a dense backend (GPT-OSS, Bailing/Ling, GLM-5 Next). Two more facts are read off the config rather than declared. The head widths decide whether attention takes FA4's head_dim-256 kernel (`uses_fa4_dedicated_head_dim`), and `kv_lora_rank` decides whether it is the multi-head latent attention that kernel does not train (`has_latent_attention`).
- `attention_reads_row_positions`: the family's attention reads a token's row index and not only relative distance, so offline GRPO scores each row alone and refuses a pipeline batch above one row, and packed RL micro-batches are refused ([Row positions](../training-methods/grpo/offline.md#row-positions)). A llama-4 query scale needs no flag, since it is read off the tower's `rope_parameters`.
- `unmarked_sequence_mixer`: a sequence mixer its forward reaches with no segment marker (Inkling's short convolutions), named in the refusal of multi-document rows, which `allow_cross_document_linear_attention` lifts ([Document isolation](../data/collators.md#document-isolation-under-packing)).
- `token_indexed_table`: a buffer its routers index by token id (DeepSeek-V4's `gate.tid2eid`), which gives a new token no row, so a vocabulary grow is refused.
- GatedDeltaNet layers need no entry. `has_gated_delta_net_layers` (`halo/models/attention/layout.py`) reads `linear_attention` in `layer_types` on a config declaring `linear_num_key_heads` / `linear_num_value_heads`, under any `model_type`. It gives packed rows their segment markers, kernel refusal and multi-document FA2 default. The sites below stay keyed on `model_type`, since dense or spec-less families share their facts, so check each one for a new hybrid, Mistral-like or VL family. `_SEQ_IDX_MODEL_TYPE_PREFIXES` in `halo/models/segment_markers.py` covers the `seq_idx` of ShortConv and Nemotron-H's Mamba. `apply_family_patches` in `halo/model_loading/model_preparation.py` has a `zaya` branch for Zaya's load patches, a `nemotron_h` branch for Nemotron-H's Mamba scan, and a Flash-Next branch, keyed on the class sets of `find_flash_next_classes`, for the host n-gram table and document forwards of Qwen3.8-Flash-Next and Qwen4. `_VISION_REUSE_MODEL_TYPES` in `halo/trainers/distillation/self_distillation.py` covers self-distillation's image-feature replay.

**3. Declare the class contract.** The layer machinery reads these class attributes, and `EPDeepseekV4MoELayer` sets most of them.

- `HF_MODULE_NAMES`: the HF MoE block class name(s) this EP layer replaces, claimed once `families/roster.py` imports the class.
- The expert count is not declared. The base `detect_num_experts()` reads it off the expert container, either as the length of a per-expert `nn.ModuleList` or from its `num_experts`. If the container has neither, it raises at the first build.

    The config-level spellings are separate, and `resolve_expert_count` / `resolve_router_topk` / `resolve_expert_ffn_width` in `halo/models/moe/config_fields.py` hold them for every consumer. If your family's config uses another name, extend the spellings there, not in a single consumer.

- `MoEFamilySpec.expert_layout`: the family's one `ExpertLayout` (`halo/models/moe/expert_layout.py`), which the EP gather, the RL weight sync and `merge_ep_shards.py` all apply through `to_hub_expert_tensors`:

    | Kind | Hub layout | Families |
    |---|---|---|
    | `FUSED` (default) | fused `experts.gate_up_proj` / `down_proj`, `F.linear` convention; `key_prefix=""` drops `experts.` where the EP layer replaces the container itself | Cohere2 MoE, DeepSeek-V4, Qwen3.5/3.6, Qwen3.8-Flash-Next, Mistral4, Inkling, Inkling 2, Muse Spark, Step-3.7, Zaya; Gemma4 bare |
    | `FUSED_SPLIT_PER_EXPERT` | the fused bank split into `experts.{i}.<gate\|up\|down>.weight` | GLM-4, GLM-5 Next, Laguna, Qwen3-Next, LFM-2 (`w1`/`w3`/`w2`) |
    | `SEPARATE_GLU` | gate/up/down stored apart, written per expert | Qwen3, Bailing |
    | `SEPARATE_MLP` | up and down of a gateless expert, written per expert under those names | Nemotron-H |
    | `INTERLEAVED_GLU` | GPT-OSS's interleaved `[g0, u0, ...]` pair with biases, matmul convention | GPT-OSS |

    `per_expert_keys` names the `(gate, up, down)` per-expert spelling, which a `FUSED` family declares when transformers also loads that spelling. For DeepSeek-V4 and Cohere2 MoE this is the hub's, and for Qwen3.5/3.6 and Qwen3.8-Flash-Next it is the one `unfuse_moe_experts.py` writes. That tool refuses a family without one, including `SEPARATE_MLP`, whose saves are already per expert. A runtime tensor that a layout has no branch for raises rather than being dropped from the export.

- Rollout-engine support is not a family declaration. Both pinned engines read the layout the family's `ExpertLayout` writes, so nothing here is per engine.

    Which families an engine can take an online update for is declared on its weight-sync client (`UNSERVABLE_MODEL_TYPES` in `halo/weight_sync/clients/`), one loader fact per `model_type`. Add an entry there when the engine's loader cannot take the chunked update. The GRPO scripts then refuse the pair right after they read the config (`reject_unsyncable_config`), and the trainer refuses it at construction (`reject_unsyncable_model`). Both quote the entry ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). If an engine cannot enforce a thinking budget for the family, add an entry to the same client's `UNENFORCEABLE_THINKING_BUDGET_MODEL_TYPES` (vLLM's Mistral 4), which the budget refusal quotes.

- `SUPPORTS_BIAS_BALANCING`: `True` when routing selection happens in-layer, which every `EPSharedExpertsMoELayerBase` family inherits. Select through the shared helpers and do not add `self._transient_balancing_bias(...)` by hand. It is `None` when balancing is off and in native-adoption mode, where the adopted slot is already part of the selection. Score-routed layers take top-k over `self._selection_scores(scores)` (the group-limited base, DeepSeek-V4, Inkling, LFM-2). Logit-routed layers use `self._biased_topk(logits)` or `_biased_route`, which also returns the family's unbiased `_gate_weights_at` (GPT-OSS, Qwen3, Qwen3.5, Cohere2 MoE). The gate weights come from the unbiased scores. `_dispatch_compute_combine` records the load, so a route never does this itself.

    A layer can refuse per instance by overriding `enable_bias_balancing`, as DeepSeek-V4 hash layers do. Leave it `False` when the router sits outside the EP layer (Gemma4) or when the family's own gate owns a native balancing buffer (Zaya). An explicit `bias_update` on a model where no layer accepts the bias raises.

    Declaring support is also one of the three signals `moe_balancing: auto` reads ([`auto` resolution per family](../training-methods/callbacks.md#auto-resolution-per-family)).

- `MoEFamilySpec.balancing_slot`: the family's exported balancing slot. Its first spelling is the live-tree path the layer adopts, so the sign-updates land in exported state. If a family has no slot, `bias_update_transient` is the user's explicit opt-in. If the config gates the slot, `config_flag` is the field that is flipped, and the slot also implements the `_materialize_native_balancing_slot` hook (LFM-2).

- `SEVERS_AUX_LOSS`: `True` when `outputs.router_logits` stays empty under EP, so the HF aux-loss path is dead (Bailing, DeepSeek-V4, Inkling, Nemotron-H, Muse Spark). In that case, `moe_balancing: auto` resolves the family to `bias_update` if a slot exports the bias, and otherwise to `none` with a warning (`resolve_balancing_mode` in `halo/models/moe/balancing.py`; [`auto` resolution per family](../training-methods/callbacks.md#auto-resolution-per-family)).
- `_SHARED_EXPERT_REQUIRED`: `True` by default, so a declared shared expert that the block does not have raises as a rename rather than dropping the FFN from every output. Set it to `False` only where the block may not have one, either because a config flag decides (Bailing, Cohere2 MoE) or because upstream ships none (LFM-2, Inkling 2).

    `replicated_named_params()` is derived from the adopted name, so a family with the ordinary single shared expert needs no override. Replicated submodules are FSDP-ignored and DP-averaged by the router hook, and an undeclared one trips the same construction-time scan. Override `replicated_named_params()` only when the replicated set has a different shape, as it does for Qwen3.5/3.6 (whose gate is a second module), Nemotron-H (latent projections) and Muse Spark (latent projections and norms).

- `_TOPK_WEIGHT_NORM_EPS`: the floor the family's router adds to a top-k weight sum before dividing by it (default DeepSeek-V3's `1e-20`). Read it off the router: it is `0.0` for Qwen3, Qwen3.5/3.6, Cohere2 MoE, Laguna and Step-3.7, `1e-6` for LFM-2 and `1e-15` for Muse Spark.
- `_ROUTER_ATTR`: the attribute the router hangs off on both the block and the EP layer (default `gate`; GptOss says `router`).

    The expert activation is not declared this way. `_resolve_activation` reads `act_fn` off the expert container, then `hidden_act` off the block, then off its config, and raises if none of them names one.

    Setting `_ROUTER_ATTR = None` declares the router external to the EP layer, as Gemma4's sibling module is. Nothing is adopted, no routing knob is read, and no grad-sync hook is registered. FSDP-ignored experts sync in the trainer's post-backward sweep. Such a family also names the router's attribute on the module holding both in `_SIBLING_ROUTER_ATTR` (Gemma4: `router`), so expert-TP and attention-TP partners route on one copy of its input ([Expert Tensor Parallelism → Forward path](../parallelism/expert-tensor-parallelism.md#forward-path), [Tensor Parallelism](../parallelism/tensor-parallelism.md#identical-input-requirement)). If the layer's call takes that router's picks and weights, `_agreed_call_inputs` narrows the layer's own agreement to the hidden states, as Gemma4's does.

- `_fused_glu_mul`: the single seam for the GLU combine. `_resolve_activation` latches it from the resolved activation.

    A family with a clamped SwiGLU (DeepSeek-V4 and GLM-5 Next clamp before the activation, Step-3.7 after it) rebinds it in `_adopt_expert_compute` to `resolve_clamped_glu_mul` (`halo/kernels/fused_glu.py`), which gives the fused kernel for a SiLU gate and the same clamps eagerly for any other.

    Latch the combine rather than overriding `_glu_combine`. The construction summary names the latched callable, so an override can make the reported combine disagree with the one that runs. The fused `[gate | up]` path also runs a latch's packed form without calling `_glu_combine`.

- `_OPTIONAL_ROUTING_KNOBS`: for an `EPGroupLimitedMoELayerBase` family only, the routing knobs (any spelling) its block, router and config do not declare, so the shared `_adopt_routing` may substitute a neutral default.

    Everything else is required, so an upstream rename raises instead of silently under-scaling every routed weight. Laguna, Step-3.7, Inkling 2 and Muse Spark have no group limiting and no `norm_topk_prob`. No family opts out of `routed_scaling_factor`.

**4. Expert LoRA.** If you add a new stored weight root, add an entry to `LORA_PROJECTION_COVERAGE` (`halo/models/moe/expert_lora_spec.py`) that maps it to the logical `gate`/`up`/`down` projection. Without it, `expert_lora` never adapts that weight and raises no error. `tests/cpu/peft/test_expert_lora_projection_coverage.py` fails on any registered non-bias root missing an entry.

**5. Sharded-save merge.** `merge_ep_shards.py` resolves a checkpoint to its spec through `find_moe_family_spec(model_type)` and writes the spec's `ExpertLayout`, the same transform the gathered save applies, so a family needs nothing more. A `model_type` no spec claims raises at trainer construction under `save_sharded_ep=True` (`reject_unmergeable_ep_sharded_save`). A load whose conversions the merge's key-by-key stream cannot revert raises too, as with a vendor namespace or SigLIP's `vision_model` level (`_reject_unmergeable_hub_keys`, `halo/checkpoint/parallel/ep.py`). Use the gathered save for those families. Add the family to `test_full_merge_matches_gathered_save` in `tests/cpu/checkpoint/test_merge_ep_shards.py`.

**6. Buffers.** `finalize_loaded_model()` (`halo/model_loading/finalization.py`) is the post-load repair that every load path runs. It walks the two fixer chains of `halo/model_loading/buffer_repair.py` (`_ROTARY_FIXERS` for `inv_freq`, `_NON_PERSISTENT_FIXERS` for the rest) and re-ties shared weights. It sets the FLA launch options loaded modules need before their first launch (`apply_fla_launch_options`: the constant-`NB` q/k norm under `HALO_FLA_L2NORM_FIXED_NB`; [Qwen3.5 → Linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)) and attaches the external tables a family keeps outside its module state ([Checkpoints](../reference/checkpoints.md#external-tables)). Finally, it runs the kernel warm-ups its family patches registered with `register_kernel_warmup` (`halo/models/kernel_warmups.py`), so a family's Triton kernels compile at load and never mid-run.

transformers 5 re-materializes every non-persistent buffer as `torch.empty_like`, so if the family has any, add a fixer to the matching chain. An uncovered buffer reaches device placement still on meta, where the trainer raises rather than training on uninitialized memory.

**7. Tests.** Use the DeepSeek-V4 trio as the template: two GPU rows registered in `tests/gpu/manifest.py` and a CPU test. The EP=2-vs-stock row (`tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family deepseek_v4`) is generated from `TINY_MOE_FAMILIES`, and family-specific checks go in its `FAMILY_CHECKS`. The trainer test (`tests/gpu/trainers/sft/test_sft_ep_roundtrip.py --family deepseek_v4`) saves via the gathered EP path and reloads the checkpoint as a plain HF model. It is a thin subclass of `EPSftRoundTrip` in `tests/common/ep_sft_roundtrip.py`, so add one beside it and override only the family hooks. The CPU test (`tests/cpu/models/test_deepseek_v4_support.py`) covers registration, gather/merge layout and balancing resolution.

Also add the family's tiny model to `TINY_MOE_FAMILIES` (`tests/common/tiny_models.py`), keyed by its `model_type`, and its name to `_TINY_MOE_FAMILY_MARKERS` in the manifest. The merge-on-save and precompute-resume sweeps run every entry, and `tests/cpu/conventions/test_tiny_family_roster.py` fails on a registered EP family missing from either. `tests/cpu/parallelism/test_ep_family_instantiation.py` builds every registered family's EP layer on its tiny model, and `tests/cpu/parallelism/test_ep_gc_replay.py` replays its dispatch under gradient checkpointing for every family whose layer supports it.

A family also joins a roster for each axis it runs:

- a CP wrapper joins `FAMILIES` in `tests/common/equivalence/cp_equivalence.py`, with `ulysses_cp=True` on its `TinyFamily`
- a TP-planned attention joins `TP_MOE_FAMILIES` in `tests/gpu/parallelism/tp/test_tp_family_vs_reference.py`
- a PP backbone joins `_PP_MOE_FAMILIES` in the manifest
- each multimodal wrapper it ships under joins `TINY_MOE_VLM_FAMILIES`

A VL family's rows read its grid columns from `VLM_GRID_COLUMNS` and its masked placeholders from `resolve_media_token_ids` (`halo/data/vlm_render.py`). If TRL's vision path does not carry the family, declare `refuses_trl_image_rows`, which `resolve_preference_vlm_run` (`halo/entrypoints/data_setup.py`) reads for DPO and KTO.

A tiny row has to reach the mechanism it names, and it should assert that it did. Four kinds of row pass without
running it:

- A document within a sparse attention's top-k span attends densely, so selection needs a row longer than the blocks it can pick.
- A head dim no flash kernel accepts never reaches flash.
- A bias near zero survives a bf16 cast, so a lost fp32 pin passes. `fill_release_scale_bias` (`tests/common/tiny_models.py`) refuses a scale where the cast changes nothing.
- A row with no zeroed-pixels control can pass with no image.

A composite's image row builds its batch with `tiny_processor` and `tiny_image_batch` (`tests/common/tiny_processors.py`), so it does not need a released processor in the cache. Until a family has a spec, its tiny model sits in `TINY_UNWRAPPED_COMPOSITE_FAMILIES`.

If a family has 16 query heads per KV head and `head_dim` 128, add a row to `tests/gpu/kernels/test_fa4_gqa_ratio.py` with its head counts. The test checks FA4 against an fp64 reference for the causal, varlen, non-causal and rectangular log-sum-exp calls.

**8. Wire the docs.** A supported family needs `agent-docs/models/<name>.md`, an `examples/sft/<family>/` config, a [cookbook](../../human-docs/cookbooks/README.md), and a row in each family roster. The cookbook links the family page under Reference and names every recipe of the family (`tests/cpu/conventions/test_cookbook_roster.py`), and `tests/cpu/config/test_cookbook_commands.py` runs the startup checks on each training command it shows. Three rosters are pinned to the registries and fail `tests/cpu/parallelism/test_docs_limitation_tables.py` until the row lands: the [compatibility matrix](README.md#compatibility-matrix), the [EP supported-models table](../parallelism/expert-parallelism.md#supported-models) and the human [Supported Matrix](../../human-docs/supported-matrix.md#model-families). A family that switches an EP capability off, or that an engine's client refuses, also needs a row in [Per-family EP restrictions](../parallelism/expert-parallelism.md#per-family-ep-restrictions) and the [engine table](../infrastructure/rollout-servers.md#which-families-each-engine-serves), which the same test pins. The per-family list in [Supported Models](README.md#per-family-pages) and the human guide's [Supported Models](../../human-docs/models.md) table are maintained by hand.

## Add CP support

The full procedure is in [Context Parallelism → Adding a new model](../parallelism/context-parallelism.md#adding-a-new-model). The machinery lives in `halo/distributed/context_parallel/`.

1. **Write a wrapper** in `families.py` and declare `HF_MODULE_NAMES`. Copy `Qwen3MoeUlyssesAttention` and subclass `UlyssesAttention` for the optimized path, with RoPE before the all-to-all and native GQA. Copy `Glm4MoeLiteUlyssesAttention` and subclass `MLAUlyssesAttention` when the Q/K and V head dims differ.

    There is no accept list to edit. `ULYSSES_ATTENTION_MAP` is read off the `UlyssesAttention` subclass tree, so defining the wrapper registers it, and a duplicate HF name raises.

2. **Meet the runtime requirements**: CP needs a real Flash Attention implementation (`SUPPORTED_ATTN_IMPLEMENTATIONS` in `model_rules.py`), unless the wrapper declares `REQUIRES_FLASH_ATTN_LABEL = False`, as Bailing's does, in which case any label works. `cp_size` must also divide both `num_attention_heads` and `num_key_value_heads`.

    Override `_resolve_scaling` when the module computes its scale inline, and `OUTPUT_PROJECTION` when it names its output projection something other than `o_proj`.

3. **Test** with `tests/gpu/parallelism/cp/test_cp_correctness.py`, and add the family to the CP roster (`FAMILIES` in `tests/common/equivalence/cp_equivalence.py`, with `ulysses_cp=True` on its `TinyFamily`). `tests/cpu/conventions/test_tiny_family_roster.py` fails on a wrapper no roster family builds.

The wrapper splits Q/K/V into the local-rank slice before the all-to-all, applies RoPE on the correct side of it for the layout, runs the output projection locally and passes position IDs through the chunk boundary. The final all-to-all is the base's. Live per-head buffers are refused rather than sliced, so GPT-OSS's wrapper raises on sinks that are not reset. CP runs on full-attention blocks and on the layers `ULYSSES_GATED_DELTA_MAP` claims ([Dense hybrid SFT](../parallelism/context-parallelism.md#dense-hybrid-sft)). For every other layer that runs along the sequence axis, `_UNSUPPORTED_SEQUENCE_AXIS_LAYERS` and the `linear_attention` layer type refuse the run.

## Add TP support

- **A dense model with `base_model_tp_plan`** needs no extra configuration, because `tp_plan="auto"` covers it (Llama, Mistral, the dense Qwen variants).
- **Selective TP for a MoE**, under pure TP or EP+TP, takes two entries: the attention class in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`) and the family in `TP_MOE_FAMILIES` (`tests/gpu/parallelism/tp/test_tp_family_vs_reference.py`). The selective path only visits attention submodules, so MoE blocks need no opt-out. `embed_tokens` and `lm_head` stay replicated.

    If the attention has a non-standard shape (GLM-4's LoRA-style compression, GPT-OSS's sinks), add a case in `parallelize_attention.py`. A non-shardable attention (DeepSeek-V4's shared-KV MQA) stays off the list, and `apply_tp_to_attention_only` raises when it ends up patching zero modules.

- MLA attention (a `q_b_proj` / `kv_b_proj` pair) is handled by that plan already. Only the expansions shard, the KV-head divisibility check is skipped, and `register_mla_rope_grad_reduction` sums the per-rank-partial rope rows of `kv_a_proj_with_mqa` in backward.

    A hybrid stack shards its full-attention layers only, so its per-rank footprint falls by far less than `1/tp_size`.

## Vendoring a model

If a model isn't in transformers yet, or its `trust_remote_code` conflicts with the v5 pin, vendor it, and remove the vendoring at step 5 once upstream ships the family.

1. **Copy `configuration_*.py` and `modeling_*.py`** into `halo/models/<name>/`. Seed
   `HARDCODED_CONFIG_FOR_MODELS["<name>"]` (`transformers.utils.auto_docstring`) before importing the
   modeling module, or `@auto_docstring` raises "Config not found". A hub checkpoint that stores experts
   per expert while the module fuses them gets no entry in transformers' conversion mapping, so declare
   the layout on the spec (`expert_layout` with its `per_expert_keys`), which the gather and the lazy
   loader read.
2. **Register in a module**, not in the package `__init__.py`, since every package init under `halo/` but the `halo/__init__.py` bootstrap carries a docstring only (`tests/cpu/conventions/test_package_inits.py`). Put the calls in `halo/models/<name>/registration.py`:

    ```python
    AutoConfig.register("<name>", YourConfig)
    AutoModelForCausalLM.register(YourConfig, YourForCausalLM)
    ```

3. **Trigger registration** by adding a module-level side-effect import of that module to `halo/model_loading/model_preparation.py`, which every loader imports before it resolves an `Auto*` class (Halo's seq-cls heads in `halo/models/upstream/seq_cls_heads.py` register this way).

    `apply_remote_code_compat_shims()` restores removed transformers APIs (`is_torch_fx_available`, `ROPE_INIT_FUNCTIONS['default']`). It leaves a plain function listed to `use_kernelized_func` unswapped where `kernels` would refuse it at import (Laguna 2.1's `apply_rotary_pos_emb`), and it binds names remote files call without importing (`DynamicLayer`). It also patches every loaded remote module for dispatchless eager attention and for legacy list-form tied-weight keys, which convert to the v5 dict form. `reject_untieable_list_ties` refuses a tied config that carried one, since `{}` ties nothing.

4. **Add a CPU test**, `tests/cpu/models/test_<name>_registration.py`, verifying `AutoModelForCausalLM.from_pretrained` resolves to your class.
5. **Remove the vendoring** once upstream lands. Delete the directory, its registration import and the registration test, and re-key the EP layer, Liger spec and any patches to the upstream module. Name the removal trigger (the upstream PR) in the docstring of `halo/models/<name>/__init__.py`.

HF models that only need `trust_remote_code=True` (Bailing/Ling, Laguna) take the shims path with no vendoring.

A node's ranks share the module cache transformers copies remote code into (`HF_MODULES_CACHE`), and transformers rewrites a module there in place. `halo/model_loading/remote_code.py`, which every loader, training entry point and `from_pretrained_verified` caller imports, makes each copy land whole through the checkpoint staging writes, so a rank never imports a module a peer is still writing. The same holds for the remote code a save writes beside a checkpoint.

## Declare Liger coverage

Upstream Liger's `MODEL_TYPE_TO_APPLY_LIGER_FN` doesn't cover every supported model, and covers some only in part. A family that neither registry covers warns at model load that the run trains unfused, and refuses an explicit `liger_kernel_config` key. To cover one, add a `LigerFamilySpec` to `halo/model_loading/liger/family_specs.py`. There is no per-family applier module.

1. **Name the classes that fill each role:** `rms_norm`, `gated_rms_norm` (a linear-attention block's `norm(x) * w * act(gate)`, served by `fla`), `glu_mlp`, `causal_lm`.

    Then set the variant parameters:

    - `rms_norm_offset` and `rms_norm_casting_mode` for a Gemma-style `(1 + w)` norm or an fp32 weight multiply
    - `rms_norm_kernel="native"` to serve an offset-free norm with torch's fused `F.rms_norm` instead of Liger's
    - `router_aux_loss_in_head` for a head that adds the router aux loss after the projection
    - `rope=True` only for a full-width `rotate_half` rotary

    A `trust_remote_code` family sets `remote_classes` (every class a role names) instead of `modeling_module`, and its patch applies when transformers loads the modeling file. A native family whose hub repos also ship their own modeling file through `auto_map` (Laguna) sets both.

    Only list a multimodal wrapper's `model_type` when its text tower can be nothing but this family. Otherwise, the dispatch resolves it through `text_config`, which forces the fused loss off because the wrapper's own head runs.

2. **Declare a role only where the kernel is exact.** A clamped GLU, a trained output scale, a weightless or gated norm, a partial or interleaved rotary and a head that truncates the vocabulary would each compute a different function silently.

    Leave it off and say why in the spec comment.

3. **Set `flce_default=True`** only when the `[seq, vocab]` logits plane is the family's binding memory limit. The generic default keeps logits for metrics. **Set `fp32_logits=True`** where the head casts its logits to fp32, which `tests/cpu/model_loading/test_liger_family_coverage.py` reads off its forward.
4. **Set `delegates_to_upstream=True`** when upstream already covers the family and the spec only adds to it (dense Qwen3.5/3.6), or when the spec takes over a role upstream gets wrong (GptOss's norm casting, Gemma 4's EP-surviving dense MLP, the Qwen MoE `swiglu` that would also swap the routed experts). In the second case, the withheld flag goes in `upstream_off`, and the spec must fill that role.

    A MoE family's routed experts never run Liger's fused MoE kernel (`LigerExperts`). Where upstream's `swiglu` could swap them and the spec does not withhold it, the dispatch forces the flag off whenever Halo does not wrap the experts ([Routed experts](../optimization/liger-kernels.md#routed-experts)).

    Upstream's applier runs first with every other flag it declares, and the spec only names the roles it leaves eager
    or takes over.

    Three derived guards check a delegating spec: the upstream applier is resolved from liger-kernel's own registry by `model_types`, and the import raises if upstream stops covering the family, if aliases stop sharing one applier, or if a flag the added role rides has left its signature.

    The spec must add a role of its own to a native modeling module. If upstream has already replaced a named class, the patch raises. It detects this from the class's own `__module__`, which keeps the two swaps apart.

    `cross_entropy` is never passed to upstream, whose branch rebinds `F.cross_entropy` process-wide, so Halo's scoped patch serves it for every family.

5. **The CPU suite gates it.** `tests/cpu/model_loading/test_liger_family_coverage.py` checks every roster family resolves an applier, that each declared class exists, that each declared norm is what the chosen Liger variant computes, and that each declared MLP and head is the canonical body.

    `test_liger_upstream_delegation.py` pins the delegation seam. Add the GPU numerics case to `tests/gpu/kernels/test_liger_family_kernels.py`.
