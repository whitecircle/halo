# DeepSeek-V4

`DeepseekV4ForCausalLM` (transformers-native `deepseek_v4`) is a MoE model that uses a hash-routing bootstrap. `mlp_layer_types` controls how each MoE layer is routed, either `hash_moe` or `moe`, by default `hash_moe` for the first three layers and `moe` for the rest. A `hash_moe` layer selects experts using a frozen `tid2eid[input_ids]` table, while a `moe` layer uses `sqrtsoftplus` top-k routing with a `noaux_tc` correction bias. Each layer also has a shared expert, and the experts use clamped SwiGLU (`swiglu_limit`).

The rest of the model is built around Manifold-Constrained Hyper-Connections (`hc_mult` parallel residual streams), with three attention layer types (sliding window, CSA with a Lightning Indexer, and HCA) over shared-KV MQA with `head_dim=512` and learnable sinks. V4-Flash has 43 layers and 256 routed experts, with top-k 6. On CUDA, the hyper-connections, their mixes and the final `hc_head` collapse run on the [hyper-connection kernels](../optimization/hyper-connection-kernels.md). Those kernels have only been run on tiny models, so there is no measured rate for the V4-Flash release.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support, and these are the
details for each axis:

- CP is not supported, because the CSA and HCA compressors pool non-overlapping token windows along the sequence axis and a CP shard would compress incomplete windows at every chunk boundary. `halo/distributed/context_parallel/model_rules.py` rejects the compressor classes by name.
- TP is not supported, because `DeepseekV4Attention` (shared-KV MQA broadcast to all heads, plus the compressor branch) is not shardable. `apply_tp_to_attention_only` raises when a model ends up with zero shardable attention layers under `tp_size > 1`.
- ETP works. The experts use the shared fused-GLU storage, split via `_init_fused_glu_params`. Pure ETP and EP+ETP train, save and resume on the tiny model (the precompute-resume suites, `--mode etp2` and `ep2etp2`). The full V4-Flash checkpoint has not been run under ETP.
- PP is registered (`DEEPSEEK_V4_PP`). The stages carry the `hc_mult`-widened stream and any split offset is exact, but every `hash_moe` layer must be on stage 0, since its `tid2eid` router reads the `input_ids` of that stage ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).
- RL weight sync does not work. Online and environmental GRPO reject DeepSeek-V4 right after the script reads the config (`reject_unsyncable_config`, which checks each client's `UNSERVABLE_MODEL_TYPES`), and again at trainer construction. The sync calls the engine's `model.load_weights` directly, and neither pinned engine has a loader that takes the gathered names ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

    vLLM 0.32.0 serves V4 in tree, including a bf16 o-projection path, but its routed-expert loader only supports the release's per-expert `experts.{i}.w1/w2/w3` names. A gathered save uses the names transformers' own `save_pretrained` reverts to (`model.layers.N.attn.*`, `model.layers.N.ffn.*`, `head.weight`), with the experts written as the fused pair, which that loader does not support. Serving a BF16 checkpoint on vLLM is unverified.

    SGLang 0.5.22 maps per-expert `w1/w3/w2` names, but the gather emits the fused pair, which no key mapping can fix from the gather side, and no end-to-end sync has been validated for this family. A saved checkpoint reaches that layout through `unfuse_moe_experts.py`, but serving one on SGLang is unverified.
- Offline GRPO always scores through the per-row chunked path, since the compressors cut KV windows at fixed row indices, which a left pad would move. It rejects a pipeline batch above one row ([Row positions](../training-methods/grpo/offline.md#row-positions)).

## Eager-only attention

Upstream disables every non-eager backend (`_supports_flash_attn/_supports_sdpa/_supports_flex_attn = False`). FA2/3/4 cap head_dim at 256 where V4's is 512, SDPA drops the learnable sink column, and the compressors concatenate KV entries after the mask is built, with no BlockMask resize after them. `resolve_attn_implementation` forces `attn_implementation="eager"` with a warning, because the family spec sets `eager_only_attention` (`halo/models/moe/family_specs.py`).

This attention changes two things in a run:

- A row holds one document, so `packing` and `padding_free` are refused on every backend by `reject_compressed_kv_rows` (`halo/models/segment_markers.py`), which keys on the compressed `layer_types` (the config folds the legacy `compress_ratios` spelling into it). The SFT script raises when it first reads the config, before the model load. `prepare_dataset.py` rejects `--pack_sequences` before fetching the input, and the collator factory checks again. A packing or padding-free collator passed straight to the SFT trainer, and SMPO's own `padding_free` forward, raise at trainer construction.

    The CSA and HCA compressors cut their KV windows at fixed indices of the row and judge each window's causality by position. In a multi-document row, positions restart at every document while the windows stay put, so every document after the first attends the compressed KV of the row's first tokens instead of its own. The masked-attention layers alone would isolate documents, since the mask is synthesized from the per-document `position_ids` whenever no cache is live and training runs `use_cache=False`, but no position or segment marker reaches the compressor windows ([Document isolation](../data/collators.md#document-isolation-under-packing)).

- The per-rope-type rotary buffers (`{main,compress}_inv_freq`, on the model-level rotary and inside every compressor/indexer) are recomputed in fp32 by the rotary fixer chain `finalize_loaded_model` walks on every load path.

## EP layer

`EPDeepseekV4MoELayer` (`halo/distributed/expert_parallel/families/deepseek_v4.py`) replaces `DeepseekV4SparseMoeBlock`. It uses the routed forward from `EPSharedExpertsMoELayerBase` but overrides `_route_hidden_states` to handle the routers returning tuples and the hash layers needing `input_ids`, which the decoder layer passes into the MoE block.

- The router logits are fp32 whatever the router weight's dtype, as the release and vLLM compute them. `apply_family_patches` replaces both upstream routers (`halo/models/families/deepseek_v4.py`), which compute them in the weight's dtype, so the EP layer and the stock block pick the same experts. In bf16 the EP layer would pick another top-6 set for 2 to 3% of random inputs, and the upstream router, which rounds the scores as well, for 5 to 6% (V4-Flash's gate weights, layers 10, 20 and 40). A hash layer would keep its experts but weigh them differently. `fp32_router` then only keeps an fp32 master of a router that trains.
- Top-k layers compute scores via `sqrtsoftplus(logits)` and select on `scores + e_score_correction_bias`, plus the balancing bias when enabled. The weights are gathered from the unbiased scores, normalized (`+1e-20`) and scaled by `routed_scaling_factor` (1.5).
- Hash layers (`is_hash`) select `gate.tid2eid[input_ids]`, and the forward raises if `input_ids` is absent, since an `inputs_embeds`-only call cannot hash-route. The table must hold distinct experts per token id: DeepEP dispatch asserts distinct top-k on device, and the EP layer validates the table at init and raises. A vocabulary grow (`added_special_tokens` past the embedding's rows, `patch_vocab.py`) is refused, because the table holds one row per token id and a new token has no expert assignment.
- The experts use clamped SwiGLU, `silu(gate.clamp(max=limit)) * up.clamp(±limit)`, which is latched into `_fused_glu_mul`, the GLU-combine seam, as a single Triton kernel, `GluCombine.clamped_silu(limit)` (`glu_combine=clamped_silu`), with the bound as a runtime argument. Every base GLU path (fused, grouped-GEMM, ETP separate) goes through it.

    The fused form hardcodes SiLU, so it is armed by the same behavioral `is_silu_activation` gate as GLM-4 ([Fused SwiGLU](glm4.md#fused-swiglu)). Any other `hidden_act` falls back to the generic clamp.

- The shared expert is `DeepseekV4MLP` (same clamp), replicated per rank and DP-averaged via the router grad hook. Its output is added after the DeepEP combine.
- Expert storage is the standard fused contiguous-halves layout (`gate_up_proj [E, 2M, H]`), so the base gather/save, the lazy fused-expert loader, native grouped expert-LoRA, and the shard merge (the spec's `FUSED` `ExpertLayout`, reached by resolving `model_type` through `find_moe_family_spec`) all apply unchanged.

## Router balancing

The EP layer re-derives routing from `gate.weight`, so the HF router module never runs and `outputs.router_logits` stays empty. This severs the aux-loss path (`SEVERS_AUX_LOSS`), so `moe_balancing: auto` resolves to `bias_update`, the DeepSeek-V3 sign update from [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback). An explicit `aux_loss` warns and stays off.

The update is written into the gate's own exported `e_score_correction_bias`, so the trained bias ships with every checkpoint. Only top-k layers receive it, since the hash layers' selection is frozen.

## Checkpoint conversion

The release's MTP tail is dropped on load and the BF16 converter drops it too, so exports have no MTP tail and `method=mtp` refuses them. `mtp_loss_weight` also [refuses the family](../optimization/mtp-heads.md).

The hub checkpoints (`deepseek-ai/DeepSeek-V4-Flash[-Base]`) ship fine-grained FP8 dense weights (e4m3, 128×128 blocks, ue8m0 scales) with FP4-packed experts (`config.expert_dtype="fp4"`, two e2m1 nibbles per int8 byte, [1, 32] scale grid). EP requires plain BF16 experts, so convert once:

```bash
D=/path/to/large/volume   # verified with df -h / findmnt
HF_HOME=$D/hf python scripts/before_training/convert_deepseek_v4_bf16.py \
    --model_id deepseek-ai/DeepSeek-V4-Flash --output_dir $D/models/DeepSeek-V4-Flash-BF16
```

You need about 740 GB of disk (about 160 GB of download plus about 580 GB of BF16 output) and about 580 GB of host RAM, because the model is materialized on the CPU. The script loads the model through transformers' dequantizing loader (`FineGrainedFP8Config(dequantize=True)`) and writes every parameter in BF16. The one float it keeps in fp32, as the release stores it, is the routers' selection bias: the buffer `gate.e_score_correction_bias`, stored as `layers.N.ffn.gate.bias`.

The bias sits at 8 to 13, with most of a layer's 256 experts within about 0.1 of each other, and bf16 steps by 0.0625 there. Rounded, the release's biases keep 5 to 8 distinct values on layers 10, 20 and 40, and the router picks another top-6 set for 13 to 20% of random inputs. If the safetensors header of a converted checkpoint lists `...ffn.gate.bias` as `BF16` instead of `F32`, it holds that rounded bias, and no load can restore it: convert the release again. A run trained from such a checkpoint saves the rounded values as `F32`, so check the conversion the run started from.

The family's other fp32 pins (transformers' `_keep_in_fp32_modules_strict`) are parameters, and the converter writes them in bf16: the hyper-connections, the norms, the attention `sinks` and the compressors' and the indexer's `position_bias`. The release already stores the norms in bf16. Rounding the others moves what their modules compute by about as much as rounding that output to bf16 does (release values, layers 3, 10, 20 and 40), and training casts them in any case.

A `from_pretrained` load restores the pins, even from this checkpoint. An eager bf16 forward and backward run with them live (measured on a tiny model on CPU with transformers 5.24.1). Every training loader casts them back to the run dtype ([Load precision](README.md#load-precision)), so V4's parameters train in bf16 under EP, ep1, plain FSDP2 and on one GPU alike. `fp32_experts` and `fp32_non_ep_params` are the supported way to hold masters in fp32. Where the FSDP2 mixed-precision policy then computes pinned modules in bf16, a wrap-time warning lists them (`_warn_fp32_pins_cast_by_policy`). The fp32-sensitive paths upcast internally, so the cast only affects weight-value rounding.

## Liger

`use_liger_kernel: true` uses the fused loss by default, which never materializes the 129k-vocabulary logits, and Liger's scoped cross-entropy on the unfused path. RMSNorm, SwiGLU and RoPE stay eager, because V4 mixes weighted and weightless RMSNorm variants, several of which are fp32-pinned, its SwiGLU is clamped and EP-owned, and its RoPE is interleaved partial with per-rope-type buffers. The fused loss requires `output_router_logits=False`, because it replaces the `lm_head` projection the router aux loss is added after, so the term would silently leave the objective.

## Configs and chat template

`examples/sft/deepseek_v4/` holds two example configs:

- `v4-flash-ultrachat-lora-ep.yaml` runs EP=8 LoRA on the converted checkpoint, using PEFT for `q_a_proj`, `q_b_proj` and `o_b_proj`, and native grouped expert-LoRA for `gate_up_proj` and `down_proj`. This shape has not run on the full-size model, so the fit is computed. It sets `merge_expert_lora_on_save: true`, which folds both halves into a servable checkpoint at every save. `false` writes the mixed adapter, which Halo can resume but no merge tool can fold. The [streaming merge](../optimization/peft.md#streaming-merge) refuses the whole adapter before any write, since the hub layout respells the expert layer path. The recipe also sets `train_sampling_strategy: batch_rebalance`, because it trains one unpacked row per micro-batch. Each optimizer step's rows are then assigned to its accumulation slots by length, so the ranks of a micro-step do not wait on one long row ([Data Loading](../parallelism/data-loading.md)).

    `o_a_proj` is excluded from adapter injection, both by name and under `all-linear`. It is a
    `DeepseekV4GroupedLinear`, which returns one group's width from its block-diagonal forward, so a
    stock LoRA delta added to it has the wrong shape
    ([PEFT](../optimization/peft.md#targets-peft-cannot-adapt)). `o_b_proj`, its sibling mix-down,
    takes the output projection's adapter.

    `q_b_proj` also names each CSA layer's indexer query projection (`compressor.indexer.q_b_proj`, 20 on
    V4-Flash). The indexer passes attention only its top-k indices, so no gradient reaches those adapters.
    Their delta stays zero and adds nothing to the trained or merged weights.
- `v4-tiny-random-smoke-ep.yaml` is an EP=2 pipeline smoke on a tiny random-init checkpoint, and the file holds the recipe that materializes it.

The hub checkpoint has no chat template, because DeepSeek uses an external message encoder, and conversational SFT needs one. Use `jinja-templates/deepseek-v4/deepseek-v4-chat.jinja`, which renders the tokenizer's native `<｜User｜>`/`<｜Assistant｜>` special tokens, with `assistant_message_template: "<｜Assistant｜>"` and `train_on_completions_only: true` (the pad token is the eos token).
