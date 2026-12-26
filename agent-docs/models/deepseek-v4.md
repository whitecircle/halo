# DeepSeek-V4

`DeepseekV4ForCausalLM` is a MoE model with a hash-routing bootstrap, and it is native in transformers as `deepseek_v4`. Its `mlp_layer_types` says for each MoE layer whether it routes as `hash_moe` or `moe`. By default the first three layers are `hash_moe` and the rest are `moe`. In a `moe` layer the experts come from `sqrtsoftplus` top-k routing with a `noaux_tc` correction bias, while a `hash_moe` layer looks them up in a frozen `tid2eid[input_ids]` table. The experts use clamped SwiGLU (`swiglu_limit`), and each layer also has a shared expert.

The rest of the model is built around Manifold-Constrained Hyper-Connections (`hc_mult` parallel residual streams). Attention is shared-KV MQA with `head_dim=512` and learnable sinks, in three layer types: sliding window, CSA with a Lightning Indexer, and HCA. V4-Flash has 43 layers and 256 routed experts, with top-k 6.

On CUDA, the [hyper-connection kernels](../optimization/hyper-connection-kernels.md) run the hyper-connections, their mixes and the final `hc_head` collapse. There is no measured rate for the V4-Flash release, because those kernels have only been run on tiny models.

Per-axis support is in the [compatibility matrix](README.md#compatibility-matrix), and these are the details for each axis:

- CP is not supported. A CP shard would compress incomplete windows at every chunk boundary, because the CSA and HCA compressors pool non-overlapping token windows along the sequence axis. The compressor classes are rejected by name in `halo/distributed/context_parallel/model_rules.py`.
- TP is not supported, because there is no way to shard `DeepseekV4Attention`: its shared-KV MQA is broadcast to all heads, and it has the compressor branch on top. With `tp_size > 1`, `apply_tp_to_attention_only` raises when a model ends up with zero shardable attention layers.
- ETP works. `_init_fused_glu_params` splits the shared fused-GLU storage that the experts use. On the tiny model, both pure ETP and EP+ETP train, save and resume (the precompute-resume suites, `--mode etp2` and `ep2etp2`). The full V4-Flash checkpoint has not been run under ETP.
- PP is registered (`DEEPSEEK_V4_PP`). Any split offset is exact, and the stages carry the `hc_mult`-widened stream. But every `hash_moe` layer must be on stage 0, because that is the stage whose `input_ids` its `tid2eid` router reads ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).
- RL weight sync does not work. The sync calls the engine's `model.load_weights` directly, and neither pinned engine has a loader that takes the gathered names ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). So online and environmental GRPO reject DeepSeek-V4 right after the script reads the config, in `reject_unsyncable_config`, which checks each client's `UNSERVABLE_MODEL_TYPES`. They reject it again when the trainer is constructed.

    vLLM 0.32.0 serves V4 in tree, including a bf16 o-projection path. Its routed-expert loader only supports the release's per-expert `experts.{i}.w1/w2/w3` names, though, and a gathered save writes the experts as the fused pair, which that loader does not support. The other names in a gathered save are the ones transformers' own `save_pretrained` reverts to, `model.layers.N.attn.*`, `model.layers.N.ffn.*` and `head.weight`. Serving a BF16 checkpoint on vLLM is unverified.

    SGLang 0.5.22 maps per-expert `w1/w3/w2` names. The gather emits the fused pair instead, and no key mapping can fix that from the gather side. No end-to-end sync has been validated for this family. A saved checkpoint can be brought to that layout with `unfuse_moe_experts.py`, but serving one on SGLang is unverified.
- The compressors cut the KV windows at fixed row indices, and a left pad would move these, so offline GRPO always scores through the per-row chunked path. It rejects a pipeline batch that has more than one row ([Row positions](../training-methods/grpo/offline.md#row-positions)).

## Eager-only attention

The upstream model code ships with every non-eager attention backend disabled (`_supports_flash_attn/_supports_sdpa/_supports_flex_attn = False`). FA2/3/4 all cap head_dim at 256, while V4's is 512. SDPA drops the learnable sink column. The compressors also concatenate KV entries after the mask is built, and there is no BlockMask resize after them.

The family spec sets `eager_only_attention` (see `halo/models/moe/family_specs.py`), and `resolve_attn_implementation` then forces `attn_implementation="eager"` with a warning.

This attention changes two things in a run:

- Each row holds one document, so `packing` and `padding_free` are refused. `reject_compressed_kv_rows` (`halo/models/segment_markers.py`) refuses them on every backend, looking at the compressed `layer_types` (the config folds the legacy `compress_ratios` spelling into this). The SFT script raises when it first reads the config, before loading the model. `prepare_dataset.py` rejects `--pack_sequences` before it fetches the input, and the collator factory checks again. If you pass a packing or padding-free collator directly to the SFT trainer, it raises when you construct the trainer. The same is true for SMPO's own `padding_free` forward.

    In a multi-document row, every document after the first attends to the compressed KV of the row's first tokens instead of its own. The CSA and HCA compressors cut their KV windows at fixed indices of the row and judge each window's causality by position. Positions start over at the beginning of each document, but the windows stay in the same place.

    No position or segment marker reaches the compressor windows ([Document isolation](../data/collators.md#document-isolation-under-packing)). On their own, the masked-attention layers would isolate the documents, because training runs `use_cache=False` and the mask is synthesized from the per-document `position_ids` whenever no cache is live.

- The per-rope-type rotary buffers (`{main,compress}_inv_freq`, on the model-level rotary and inside every compressor/indexer) are recomputed in fp32 by the rotary fixer chain `finalize_loaded_model` walks on every load path.

## EP layer

`EPDeepseekV4MoELayer` (`halo/distributed/expert_parallel/families/deepseek_v4.py`) replaces `DeepseekV4SparseMoeBlock` and reuses the routed forward from `EPSharedExpertsMoELayerBase`. It overrides `_route_hidden_states` to handle two things: the routers return tuples, and the hash layers need `input_ids`, which the decoder layer passes into the MoE block.

- The router logits are fp32 even if the router weight is not, the same as in the release and vLLM. The upstream routers compute them in the weight's dtype. `apply_family_patches` replaces both of them (`halo/models/families/deepseek_v4.py`), and this way the EP layer and the stock block pick the same experts. In bf16, the EP layer would pick a different top-6 set for 2 to 3% of random inputs. With the upstream router, which also rounds the scores, the number is 5 to 6% (V4-Flash's gate weights, layers 10, 20 and 40). A hash layer would pick the same experts, but it would weigh them differently. `fp32_router` then only keeps an fp32 master of a router that trains.
- For top-k layers the scores are computed as `sqrtsoftplus(logits)`. The experts are selected on `scores + e_score_correction_bias`, plus the balancing bias if it's enabled. The weights come from the unbiased scores. They are normalized (`+1e-20`) and scaled by `routed_scaling_factor` (1.5).
- For hash layers (`is_hash`) the selected experts are `gate.tid2eid[input_ids]`. The forward raises if `input_ids` is absent, because it is not possible to hash-route from `inputs_embeds` only. The table must have distinct experts for each token id, because DeepEP dispatch asserts distinct top-k on device, and the EP layer validates the table at init and raises. A vocabulary grow (`added_special_tokens` past the embedding's rows, `patch_vocab.py`) is refused, because the table has one row per token id and a new token has no expert assignment.
- The experts use clamped SwiGLU, `silu(gate.clamp(max=limit)) * up.clamp(±limit)`. A single Triton kernel, `GluCombine.clamped_silu(limit)` (`glu_combine=clamped_silu`), implements it and is latched into `_fused_glu_mul`, the GLU-combine seam, with the limit as a runtime argument. Every base GLU path (fused, grouped-GEMM, ETP separate) goes through it.

    The fused path is only used for SiLU, because the fused form hardcodes that activation. It is armed by the same behavioral `is_silu_activation` gate as on GLM-4, see [Fused SwiGLU](glm4.md#fused-swiglu). If you have a different `hidden_act`, you get the generic clamp.

- The shared expert is a `DeepseekV4MLP` with the same clamp, replicated on each rank and DP-averaged through the router grad hook. Its output is added after the DeepEP combine.
- Experts are stored in the standard fused contiguous-halves layout (`gate_up_proj [E, 2M, H]`), so the base gather/save, the lazy fused-expert loader, native grouped expert-LoRA and the shard merge all work unchanged. The shard merge uses the spec's `FUSED` `ExpertLayout`, reached by resolving `model_type` through `find_moe_family_spec`.

## Router balancing

The EP layer re-derives the routing from `gate.weight`, so the HF router module never runs and `outputs.router_logits` stays empty. That severs the aux-loss path (`SEVERS_AUX_LOSS`), so `moe_balancing: auto` resolves to `bias_update`, the DeepSeek-V3 sign update from [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback). If you set `aux_loss` explicitly, you get a warning and it stays off.

The update is written into the gate's own exported `e_score_correction_bias`, so the trained bias is included in every checkpoint. Only the top-k layers get the update, because the selection of the hash layers is frozen.

## Checkpoint conversion

The exports don't have an MTP tail, because the release's tail is dropped on load and the BF16 converter drops it too. `method=mtp` therefore refuses them, and `mtp_loss_weight` also [refuses the family](../optimization/mtp-heads.md).

EP requires plain BF16 experts. In the hub checkpoints (`deepseek-ai/DeepSeek-V4-Flash[-Base]`) the experts are FP4-packed (`config.expert_dtype="fp4"`, two e2m1 nibbles per int8 byte, [1, 32] scale grid), and the dense weights are fine-grained FP8 (e4m3, 128×128 blocks, ue8m0 scales), so convert the checkpoint once:

```bash
D=/path/to/large/volume   # verified with df -h / findmnt
HF_HOME=$D/hf python scripts/before_training/convert_deepseek_v4_bf16.py \
    --model_id deepseek-ai/DeepSeek-V4-Flash --output_dir $D/models/DeepSeek-V4-Flash-BF16
```

You need about 740 GB of disk (about 160 GB of download plus about 580 GB of BF16 output) and about 580 GB of host RAM, because the model is materialized on the CPU.

The script loads the model through transformers' dequantizing loader (`FineGrainedFP8Config(dequantize=True)`) and writes every parameter in BF16. Only one float is kept in fp32, as the release stores it: the bias that the routers use to select experts. It is the buffer `gate.e_score_correction_bias`, and it is stored as `layers.N.ffn.gate.bias`.

The bias is between 8 and 13, and most of the 256 experts in a layer are within about 0.1 of each other. bf16 has a step of 0.0625 at that magnitude. Rounded to it, the release's biases have 5 to 8 distinct values on layers 10, 20 and 40, and the router picks a different top-6 set for 13 to 20% of random inputs.

If the safetensors header of a converted checkpoint lists `...ffn.gate.bias` as `BF16` instead of `F32`, then it holds the rounded bias. No load can restore it, so you need to convert the release again. A run trained from such a checkpoint saves the rounded values as `F32`, so check the conversion that the run started from.

The family's other fp32 pins (transformers' `_keep_in_fp32_modules_strict`) are parameters, and the converter writes them in bf16: the hyper-connections, the norms, the attention `sinks` and the compressors' and the indexer's `position_bias`. The release already stores the norms in bf16. Rounding the others moves what their modules compute by about as much as rounding that output to bf16 does (release values, layers 3, 10, 20 and 40), and training casts them in any case.

A `from_pretrained` load restores the pins, even from this checkpoint. An eager bf16 forward and backward run with them live (measured on a tiny model on CPU with transformers 5.24.1). Every training loader casts them back to the run dtype ([Load precision](README.md#load-precision)), so V4's parameters train in bf16 under EP, ep1, plain FSDP2 and on one GPU alike. `fp32_experts` and `fp32_non_ep_params` are the supported way to hold masters in fp32. Where the FSDP2 mixed-precision policy then computes pinned modules in bf16, a wrap-time warning lists them (`_warn_fp32_pins_cast_by_policy`). The fp32-sensitive paths upcast internally, so the cast only affects weight-value rounding.

## Liger

`use_liger_kernel: true` uses the fused loss by default, which never materializes the 129k-vocabulary logits, and Liger's scoped cross-entropy on the unfused path. RMSNorm, SwiGLU and RoPE stay eager, because V4 mixes weighted and weightless RMSNorm variants, several of which are fp32-pinned, its SwiGLU is clamped and EP-owned, and its RoPE is interleaved partial with per-rope-type buffers. The fused loss requires `output_router_logits=False`, because it replaces the `lm_head` projection the router aux loss is added after, so the term would silently leave the objective.

## Configs and chat template

`examples/sft/deepseek_v4/` has two example configs:

- `v4-flash-ultrachat-lora-ep.yaml` runs EP=8 LoRA on the converted checkpoint, with native grouped expert-LoRA for `gate_up_proj` and `down_proj` and PEFT for `q_a_proj`, `q_b_proj` and `o_b_proj`. The fit is computed, because this shape has not been run on the full-size model. The config sets `merge_expert_lora_on_save: true`, so every save folds both halves into a servable checkpoint. With `false` you get the mixed adapter, which Halo can resume but no merge tool can fold. The hub layout respells the expert layer path, so the [streaming merge](../optimization/peft.md#streaming-merge) refuses the whole adapter before writing anything. The config trains one unpacked row per micro-batch, and for that reason it also sets `train_sampling_strategy: batch_rebalance`. This assigns the rows of each optimizer step to its accumulation slots by length, so the ranks of a micro-step don't have to wait on one long row ([Data Loading](../parallelism/data-loading.md)).

    `o_a_proj` is excluded from adapter injection, both by name and under `all-linear`. It is a
    `DeepseekV4GroupedLinear`, and its block-diagonal forward returns only the width of one group, so a
    stock LoRA delta added to it would have the wrong shape
    ([PEFT](../optimization/peft.md#targets-peft-cannot-adapt)). Its sibling mix-down, `o_b_proj`, gets
    the adapter for the output projection.

    `q_b_proj` is also the name of the indexer query projection in each CSA layer
    (`compressor.indexer.q_b_proj`, 20 on V4-Flash). The indexer only passes attention its top-k indices,
    so no gradient reaches those adapters. Their delta stays zero, and it adds nothing to the trained or
    merged weights.
- `v4-tiny-random-smoke-ep.yaml` runs an EP=2 pipeline smoke test on a tiny random-init checkpoint. The file also has the recipe that materializes this checkpoint.

There's no chat template on the hub checkpoint, because DeepSeek uses an external message encoder, and conversational SFT needs one. Use `jinja-templates/deepseek-v4/deepseek-v4-chat.jinja`, and set `assistant_message_template: "<｜Assistant｜>"` and `train_on_completions_only: true` with it (the pad token is the eos token). The template renders the tokenizer's native `<｜User｜>`/`<｜Assistant｜>` special tokens.
