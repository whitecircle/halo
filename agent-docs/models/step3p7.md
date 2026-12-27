# Step-3.7 Flash

`Step3p7ForConditionalGeneration` (`stepfun-ai/Step-3.7-Flash`) is a composite VLM with 198B total parameters and about 11B active: a 196B language backbone plus a 1.8B vision encoder. It is native in transformers (`model_type` `step3p7`, text config `step3p5`), so no remote code is needed. Its 45 text layers interleave 12 full-attention layers and 33 sliding-window layers. Every head has a sigmoid attention gate, and most of the parameters are in a 288-expert sigmoid-routed MoE.

The [compatibility matrix](README.md#compatibility-matrix) lists what is supported on each axis. Pipeline parallelism only takes the text tower. A text-only run of the composite is admitted and re-emits the vision tower in every checkpoint, while image data is refused. Stage boundaries land on the period-4 `layer_types` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

- Starting at index 0, `layer_types` goes through full, sliding, sliding, sliding and repeats. The 12 full-attention layers have 64 heads and half-RoPE (`partial_rotary_factor` 0.5) at θ 5e6. Their llama3 scaling factor of 2 over 131072 original positions gives a maximum of 262144. The 33 sliding-window layers use 96 heads, a window of 512 and full RoPE at θ 10000.

    All layers use GQA with 8 KV heads, plus QK-norm. After the attention kernel, a per-head sigmoid gate (`g_proj`) is applied to the output, so it works on every backend.

    The number of attention heads is not the same for all layers, and is stored in `per_layer_config`. `config.num_attention_heads` raises if you try to access it directly, so the head counts resolve through the per-layer seam of `get_config_field`.

- The norms are Gemma-style RMSNorm, which normalizes in fp32 and uses `weight + 1` for the scaling.
- The first 3 layers are dense MLPs, and the rest (3 to 44) are MoE. Each MoE layer has 288 routed experts with `moe_intermediate_size` 1280, `routed_scaling_factor` 3.0, and one shared expert with `share_expert_dim` 1280. Routing is sigmoid top-8, and it uses a correction bias for selection only: `gate.e_score_correction_bias` is added to the fp32 sigmoid scores to decide the top-k experts, but the combine weights are the unbiased scores, renormalized.

    Layers 43 and 44 have a clamp applied to the routed SwiGLU after its activation, set to 7 in `swiglu_limits`. The shared expert is clamped at 16 in those layers via `swiglu_limits_shared`. No other layers have a clamp.

- The Transformers model does not create the 3 MTP tail layers of the checkpoint (indices 45 to 47), and it ignores their keys when loading, so no export has them. The config still has `num_nextn_predict_layers: 3` as metadata, so vLLM and `generate(use_mtp=True)` refuse an export. `mtp_loss_weight` also [refuses the family](../optimization/mtp-heads.md), because each of the draft layers has its own head and attention widths, different from those of the trunk layers.

## Checkpoint

You can use this release directly from its repo id for training, with no conversion step, because it is plain bf16. It is about 403 GB of shards. The `-FP8` and `-NVFP4` sibling repos are for serving, and they're not meant for training.

The experts are stored on the hub as per-layer fused 3D stacks (`moe.gate_proj [E, M, H]`, `moe.up_proj`, `moe.down_proj`). When you load the model, Transformers uses its weight converter to concatenate these into the native fused `experts.gate_up_proj [E, 2M, H]`, and then splits them again when saving the model. It also renames `moe.router_bias` to `gate.e_score_correction_bias`, `share_expert.*` to `mlp.shared_experts.*`, and the vision tower, which is in a vendor namespace. The embeddings are untied, so there is a separate `lm_head.weight`.

When you save an EP-gathered checkpoint, it is written in the hub layout, which is what the serving engines read. As with every other family, transformers' save-side revert undoes the conversions applied on load, on every streamed chunk ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)). For this family it renames the prefixes back (`moe.gate.weight`, `moe.router_bias`, `share_expert.*`, and the vendor-namespace vision tower) and splits the fused `gate_up_proj` into `moe.gate_proj` and `moe.up_proj`.

The EP SFT round-trip test pins this against a plain `save_pretrained` of the same config. It checks that the on-disk keys match, that the expert halves are bit-exact against the live gathered tensor, that `moe.router_bias` is fp32, and that the model reloads with the same loss.

Nothing restores the hub layout from a module-spelled file. `scripts/after_training/unfuse_moe_experts.py` refuses this family, because its hub layout does not store any per-expert tensors. A transformers load and `save_pretrained` of a module-layout source reverts nothing either, because the load did not consume any conversions. Sharded EP saves (`save_sharded_ep: true`) are refused as well, because the offline merge streams key by key and cannot apply the revert.

The `config.json` saved next to the exported weights is the source checkpoint's own, not transformers'. vLLM 0.32.0 cannot serve this family through transformers' native `step3p7` config class, because vLLM raises `AmbiguousGlobalPerLayerAttributeError` when parsing the config. It can only read the family through the release's `config.json`, together with the modules that its `auto_map` points to, which spell the family in the vendor's keys, namely `moe_num_experts`, `moe_top_k`, `moe_layers_enum`, `attention_other_setting` and per-layer `rope_theta`.

transformers 5.26 reads these keys when loading the model, through `Step3p7TextConfig.attribute_map` and the `kwargs.pop` derivations in `__post_init__`. But when it saves the model, it only writes the native keys, so its own serialization cannot be served. And there is no way to invert that on the save side.

That is why the family spec declares `exports_source_config_schema`. Every config written by Halo then carries forward the config and remote-code modules of the source, and the values this run changed are applied using the source's spellings, including a `patch_vocab.py` `vocab_size` ([Checkpoints](../reference/checkpoints.md#what-gets-saved)). Training is not affected, and because this version of transformers accepts those spellings, the export reloads to exactly the config that was trained.

A source that does not itself declare an `auto_map` (a synthetic checkpoint) has no schema to pass on. The export logs this and keeps the native config.

## Model loading

Halo refuses `text_only_model` for this family, because the checkpoint is a composite VLM and there is no text-only CausalLM sibling in transformers for it. The hub config does have an `AutoModelForCausalLM` entry in its `auto_map`, but it is the remote-code conditional-generation class itself, and `resolve_auto_model_class` rejects it. The composite class is loaded through the shared VLM path, and a text-only dataset still takes the text data path ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

Train with `trust_remote_code: false`, which is the default. The remote-code config, processor and modeling classes in the repo's `auto_map` are there for the serving engines. If you trust them, `AutoConfig` returns the remote config, which the native class cannot build from (`StepRoboticsVisionEncoderConfig` has no `hidden_size`).

There is no native processor config in this repo. There is no `processor_config.json` or `preprocessor_config.json`, and its only processor is remote code, so for a text run the processing class is the native `AutoTokenizer` ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

The tokenizer has a chat template. It uses `<|im_start|>` and `<|im_end|>` for the roles, it has a `reasoning_effort` template variable, and its generation prompt forces `<think>`.

A run with image data requires the native `Step3p7Processor`. If there is no processor config next to the checkpoint, the run stops when it tries to load that processor. `tests/cpu/model_loading/test_run_processing_class.py` tests this on a tiny checkpoint. It checks that a text run without a processor config uses the tokenizer, that an image run without one is refused, and that either run with one uses `Step3p7Processor`. No test trains on image data.

The tokenizer and the model disagree in two places:

- `tokenizer_config.json` sets `model_max_length` to 131072. The model accepts 262144, so set `max_length` explicitly for runs over 128k.
- The model has 128896 rows in its embedding, which is deliberately more than the number of entries in the tokenizer (128815). Do not resize it.

## EP layer

`EPStep3p7MoELayer` (`halo/distributed/expert_parallel/families/step3p7.py`) replaces `Step3p7SparseMoeBlock`.

- The router adds `gate.e_score_correction_bias` to its fp32 sigmoid scores for selection only and takes a plain top-8 (no group limiting). The scores without the bias, renormalized, are the combine weights. The block's `routed_scaling_factor` is folded into them, and this is equivalent because the combine is linear in the expert outputs. The logits are fp32, regardless of the router weight's dtype, because the release asks for that (`need_fp32_gate`) and vLLM requires it to serve the release. The upstream router computes them in the weight's dtype, so `apply_family_patches` replaces it (`halo/models/families/step3p7.py`). In bf16, the logits pick a different set of experts for 2 to 3% of random inputs (measured on layers 5, 20 and 40). `fp32_router` then only keeps an fp32 master of a router that is trained. The same call pins the bias (`moe.router_bias`) for every load and save, since the release stores it in fp32 and transformers does not pin it ([Load precision](README.md#load-precision)). Rounded to bf16, the bias's 288 values fall on 10 to 12 different values, which picks a different top-8 set for 55 to 89% of random inputs on those layers.
- The experts are the fused `Step3p7Experts.gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]` in the module. The unclamped layers use the base fused-SiLU combine.

    The clamped layers use a fused Triton SwiGLU which applies SiLU first and then clamps the activated gate (`GluCombine.clamped_silu(limit, clamp_activated=True)` in `halo/kernels/fused_glu.py`, logged as `glu_combine=silu_then_clamp`). Since the bound is passed to the kernel as a runtime argument, layers with different limits use the same kernel. DeepSeek-V4 and GLM-5 clamp before the activation, and the two forms are not interchangeable.

- The block's own `Step3p7MLP` is reused by reference as the shared expert, so it keeps the `swiglu_limits_shared` clamp. It is added after the DeepEP combine. The 3 dense leading layers keep their plain MLP because EP only swaps the MoE blocks.

ETP uses the shared fused-GLU helper, so at `expert_tp_size > 1` the gate and up halves are stored as separate shards ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

EP loads use the lazy safetensors path. The hub checkpoint has a vendor-specific namespace, so on loading, the top-level prefixes are renamed, `moe.*` becomes `mlp.*`, `moe.gate_proj` and `moe.up_proj` are concatenated from two sources into `gate_up_proj`, and the Step-3.5 vision tower's `in_proj` is chunked and RoPE-permuted.

The lazy loaders plan their keys on the `step3p7` and `step3p5_vision` conversions in transformers, which is what `from_pretrained` does, with the vision entries scoped to the module path of the vision tower. They only read this rank's slice of the experts, from both fan-in sources. The result is bit-exact to `from_pretrained` (`tests/gpu/parallelism/ep/test_lazy_load_converted.py --family step3p7`).

The whole 198B model is never in the host memory of a single rank ([host RAM under the lazy path](../parallelism/large-scale-scenarios.md#other-300b-class-checkpoints)). At ep8, the 8 ranks share a page cache of about 398 GB across the node, which is the checkpoint without the MTP tail. While a rank has its shard handles open, its file-backed RSS goes up to about 65 GB. The 2× transient from the fan-in is on the GPU, at about 0.8 GB per layer.

## Serving for GRPO (vLLM)

vLLM 0.32.0 serves this family from the hub namespace, and both online and async GRPO sync into it. The namespace has the `model.layers.N.moe.gate_proj`, `up_proj` and `down_proj` stacks, the `moe.gate.weight`, the `share_expert.*` weights and the vision tower under its vendor namespace. If vLLM does not know how to map a language-model name, it silently drops it. If it does not know how to map a vision name, it raises an error.

The sync uses the same save-side revert as the gathered save for every key it forwards. It splits the fused `experts.gate_up_proj` gather into the two hub stacks, re-fuses the vision q/k/v into the un-permuted `in_proj`, and returns the `model.language_model.*` and `mlp.*` spellings to the hub's. The served model then receives exactly the tensors that a gathered checkpoint would have.

`tests/cpu/grpo/test_weight_sync_hub_namespace.py` checks the two against `save_pretrained`. On a live server, `tests/gpu/trainers/grpo/test_step3p7_vllm_weight_sync_e2e.py` serves a tiny hub-layout checkpoint and checks that the server's logprobs follow the trainer's, per weight group, without a training loop. On the release at EP=2 against a TP=2 server, an unchanged push forwards 1,378 tensors, and no served log-prob moves on 2,010 positions. Both the hub repo and a Halo export can be served directly, with these points in mind:

- At the release shape (288 experts × 1280 × 4096), the peak on the forwarding GPU is about 19.7 GiB (calculated). One MoE layer gathers 8.44 GiB, and its hub split copies 5.63 GiB next to it. Each 2.81 GiB stack passes alone through its snapshot and send buffer. A 2 s sampler measured what a sync of the release adds on that GPU, which is 18 GiB at EP=2 and 16 GiB at EP=4. If you set `fp32_non_ep_params`, the held vision q/k/v go over the 1 GiB bound on held dense tensors, and the first push raises at that bound. The error names `HALO_WEIGHT_SYNC_CHUNK_MB`, and the push passes with `HALO_WEIGHT_SYNC_CHUNK_MB=1536`. At EP=4 on 4 GPUs, the release gets through one async step of expert LoRA, at a 140 GiB peak on the forwarding GPU, but a full fine-tune runs out of memory at its first optimizer step.

- vLLM cannot parse the transformers-native `step3p7` config, so it needs `--trust-remote-code` (or `VLLM_TRUST_REMOTE_CODE=1` under compose). The composite config is then loaded from the repo's own `configuration_step3p7.py`, and the text tower resolves to vLLM's `step3p5`. A Halo export of this model needs this flag too, but nothing else, since it ships `configuration_step3p7.py` and the modules that file itself imports ([Checkpoint](#checkpoint)).
- As with every MoE family, the server needs `--moe-backend triton` and the layerwise-reload patch ([Rollout Servers](../infrastructure/rollout-servers.md#weight-sync)). The patch already excludes the experts from the reload lifecycle, since they are a `RoutedExperts`.
- The router's selection bias (`moe.router_bias`) is not shipped by the sync, since it is a buffer and the family does not declare `engine_loaded_buffers`. Both sides keep the value that is in the checkpoint, and that is exact because weight-sync RL runs with `moe_balancing: none`. Bias-update balancing is downgraded before any bias state is created.
- The release has `swiglu_limits` of 7, and vLLM's clamped fused-MoE kernel accepts exactly this value and no other. With any other clamp, the server fails to start.
- SGLang is refused for this model family, because `Step3p5ForCausalLM.load_weights` asserts on every call that all parameters are covered, and that is something the chunked online update cannot do ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). Halo refuses it as soon as the script has read the config.
- Set `VLLM_REASONING_PARSER=step3p5` in addition to the tool parser `step3p5` ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).

## RL chat template

Env-GRPO pins `jinja-templates/step3p7/step3.7-reasoning-effort.jinja` with `force_chat_template: true`, and
the rollout server is given the same template
([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is the hub template with the
addition of a single switch, and it renders as the hub template does otherwise
(`tests/cpu/config/test_step3p7_effort_template.py`):

- The level is the hub's own `Reasoning: <level>` line at the top of the system block, which is the wording
  the model was trained on, and not the wording from the
  [effort templates](../training-methods/async-grpo/reasoning.md#effort-templates). The release accepts `low`,
  `medium` and `high`. Other strings are rendered as given, and when no level is given no line is inserted.
- The generation prompt always opens `<think>`. The model has no mode without reasoning, so
  [thinking off](../training-methods/async-grpo/reasoning.md#thinking-off) refuses the family.
- A turn after the last user query is rendered with its reasoning, or an empty `<think>` block if it has none.
  If `preserve_thinking` is set to `false`, then a turn with no reasoning is rendered without a block,
  matching the form of the hub template before that query. If your run samples reasoning but doesn't carry it,
  then you should set `rollout_chat_template_kwargs: {preserve_thinking: false}`, as the
  [Qwen3.6 recipes](qwen3_5.md#rl-chat-template) do.

## Router balancing

There is a native `e_score_correction_bias` buffer on the router. It is stored as `moe.router_bias` in the hub, and is exported with every checkpoint. The modeling has no aux-loss machinery, not even a `router_aux_loss_coef` or an `output_router_logits` parameter. So under the EP layers `moe_balancing: auto` resolves to `bias_update`. [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) then sign-updates the bias, which is the router gate's own selection-only slot, and a served copy of the model routes on it.

If you don't have an EP layer in your tree, i.e. `ep_size=1` and `use_grouped_gemm: false`, then nothing carries the bias and no aux term can get into the loss, so `auto` resolves to `none`, with a warning.

## Attention

Upstream sets `_supports_flash_attn = False`, so SDPA is the only fast backend that is available. Set `attn_implementation: sdpa`. The resolver also redirects any flash request to it.

On CUDA, the model is then built as `sdpa_flex_sliding` ([Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa)). The 33 sliding layers, and the 12 full layers on packed or padded rows, run compiled FlexAttention under a block mask of the dense mask. This avoids computing the tiles outside the window or across documents, which SDPA computes. A full layer over a single unpadded document keeps the causal kernel from SDPA.

The load-time warm-up compiles FlexAttention for each layer type at its own head count (64 for full layers, 96 for sliding layers). Because it compiles without deterministic mode, a run at world size > 1 refuses `full_determinism` ([Troubleshooting](../reference/troubleshooting.md)). Set `HALO_FLEX_SLIDING=0` to keep plain SDPA, which accepts `full_determinism`.

## Limitations

- CP is refused, because `Step3p7Attention` has no Ulysses wrapper registered and validation rejects the model as having no supported attention module ([Context Parallelism](../parallelism/context-parallelism.md#supported-model-architectures)). Nothing architectural prevents a wrapper, since cp 2, 4 and 8 divide both head counts (64 full, 96 sliding) and the 8 KV heads.
- TP is refused because the per-layer head counts do not fit a uniform q/k/v shard plan, so `Step3p7Attention` is not in the selective-TP accept-list and `tensor_parallel_size > 1` is rejected (zero shardable layers).
- Packing keeps documents isolated. The layers are plain full or sliding attention, with no conv or linear-attention mixers, and the forward passes `position_ids` to both mask constructions. Isolation is bit-exact through the dense layers on SDPA and eager. Through the MoE layers, the second document drifts by expert-summation reduction noise, about 1e-7 in fp32.

    You only get this isolation on the training path (`use_cache=False`), because a live cache suppresses the packed mask, as it does on DeepSeek-V4 ([Collators](../data/collators.md#document-isolation-under-packing)).

## Configs

`examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml` trains LoRA and expert LoRA at EP=8 on one 8-GPU node, the
single-node shape with headroom (about 65 GB static of a 288 GB Blackwell card, expected). Full fine-tuning at ep8 is
marginal and unmeasured, holding about 190 GB of experts at 8 B/param and about 213 GB static.

The config points `model_name_or_path` directly at the hub repo (bf16 release). For full fine-tuning, use cross-node EP (`ep_scope: global`, e.g. EP=16 across 2×8), where the Gin dispatch ceiling limits `per_device_train_batch_size × max_length` to 8192 tokens per rank ([DeepEP](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).
