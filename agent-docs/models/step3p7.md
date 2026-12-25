# Step-3.7 Flash

`Step3p7ForConditionalGeneration` (`stepfun-ai/Step-3.7-Flash`) is a composite VLM with 198B total parameters and about 11B active: a 196B language backbone plus a 1.8B vision encoder. It is native in transformers (`model_type` `step3p7`, text config `step3p5`), so no remote code is needed. Its 45 text layers interleave 12 full-attention layers and 33 sliding-window layers. Every head has a sigmoid attention gate, and most of the parameters are in a 288-expert sigmoid-routed MoE.

The [compatibility matrix](README.md#compatibility-matrix) lists what is supported on each axis. Pipeline parallelism only takes the text tower. A text-only run of the composite is admitted and re-emits the vision tower in every checkpoint, while image data is refused. Stage boundaries land on the period-4 `layer_types` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

- `layer_types` cycles full, sliding, sliding, sliding starting at index 0. The 12 full-attention layers have 64 heads and use half-RoPE (`partial_rotary_factor` 0.5) at θ 5e6, with llama3 scaling factor 2 over 131072 original positions, for a 262144 maximum. The 33 sliding-window layers have 96 heads, window 512, and full RoPE at θ 10000.

    All layers use GQA with 8 KV heads and QK-norm. A per-head sigmoid gate (`g_proj`) is applied to the attention output after the kernel, so it works on every backend. Head counts are per layer and live in `per_layer_config`. Reading `config.num_attention_heads` directly raises, so head counts resolve through `get_config_field`'s per-layer seam.

- The norms are Gemma-style RMSNorm, which normalizes in fp32 and scales by `weight + 1`.
- Layers 3 to 44 are MoE and the first 3 are dense MLP. A MoE layer has 288 routed experts with `moe_intermediate_size` 1280, `routed_scaling_factor` 3.0, and one shared expert with `share_expert_dim` 1280. It uses sigmoid top-8 routing with a selection-only correction bias, `gate.e_score_correction_bias`, added to the fp32 sigmoid scores for top-k selection. The combine weights are the unbiased scores, renormalized.

    Layers 43 and 44 clamp the routed SwiGLU at 7 (`swiglu_limits`, applied after the activation) and the shared expert at 16 (`swiglu_limits_shared`). Every other layer is unclamped.

- The checkpoint contains 3 MTP tail layers (indices 45 to 47). Transformers never builds them and ignores their keys on load, so every export ships without them. The config field `num_nextn_predict_layers: 3` is preserved as metadata, so vLLM and `generate(use_mtp=True)` refuse an export. Each draft layer also has its own head and attention widths that differ from the trunk's layers, so `mtp_loss_weight` [refuses the family](../optimization/mtp-heads.md).

## Checkpoint

The release is plain bf16 (about 403 GB of shards), so you can train from the repo id directly, with no conversion step. The sibling `-FP8` and `-NVFP4` repos are serving artifacts and not meant for training.

The hub stores the experts as per-layer fused 3D stacks (`moe.gate_proj [E, M, H]`, `moe.up_proj`, `moe.down_proj`). On load, Transformers' weight converter concatenates them into the native fused `experts.gate_up_proj [E, 2M, H]`, and splits them back on save. It also renames `moe.router_bias` to `gate.e_score_correction_bias`, `share_expert.*` to `mlp.shared_experts.*`, and the vendor-namespace vision tower. The embeddings are untied (a separate `lm_head.weight`).

An EP-gathered save writes its weights in the hub layout the serving engines read. Like every family's, it reverts the load's conversions through transformers' save-side revert on every streamed chunk ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)), here renaming the prefixes back (`moe.gate.weight`, `moe.router_bias`, `share_expert.*`, the vendor-namespace vision tower) and splitting the fused `gate_up_proj` into `moe.gate_proj` and `moe.up_proj`.

The EP SFT round-trip test pins the on-disk keys against a plain `save_pretrained` of the same config, the expert halves bit-exact against the live gathered tensor, the fp32 `moe.router_bias`, and reload-loss equality.

Nothing restores the hub layout from a module-spelled file. `scripts/after_training/unfuse_moe_experts.py` refuses the family, because its hub layout stores no per-expert tensors. A transformers load and `save_pretrained` of a module-layout source does not revert anything, because the load consumed no conversions. Sharded EP saves (`save_sharded_ep: true`) are also refused for the family, because the offline merge streams key by key and cannot apply the revert.

The `config.json` saved beside the exported weights is the source checkpoint's own, not transformers'. vLLM 0.32.0 cannot serve the family through transformers' native `step3p7` config class, because vLLM's config parsing raises `AmbiguousGlobalPerLayerAttributeError` on it. vLLM can only read the family through the release's `config.json` and the modules its `auto_map` points to, which spell the family in the vendor's keys: `moe_num_experts`, `moe_top_k`, `moe_layers_enum`, `attention_other_setting`, and per-layer `rope_theta`.

transformers 5.26 reads these at load (`Step3p7TextConfig.attribute_map` and the `kwargs.pop` derivations in `__post_init__`) but re-emits only the native ones, so its own serialization cannot be served and nothing on the save side can invert it.

The family spec therefore declares `exports_source_config_schema`, so every Halo config write carries the source's config and remote-code modules forward with this run's changed values applied under the source's spellings, including a `patch_vocab.py` `vocab_size` ([Checkpoints](../reference/checkpoints.md#what-gets-saved)). Training is unaffected. This version of transformers accepts those spellings, so the export reloads to exactly the config that was trained.

A source that itself declares no `auto_map` (a synthetic checkpoint) has no schema to pass on, so the export logs that and keeps the native one.

## Model loading

Halo refuses `text_only_model` for this family, because the checkpoint is a composite VLM with no text-only CausalLM sibling in transformers. The hub config's `auto_map` does have an `AutoModelForCausalLM` entry, but it is the remote-code conditional-generation class itself, which `resolve_auto_model_class` rejects. The composite class loads through the shared VLM path. A text-only dataset still takes the text data path ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

Train with `trust_remote_code: false` (the default). The repo's `auto_map` names remote-code config, processor and modeling classes for the serving engines. Trusting it makes `AutoConfig` return the remote config, which the native class cannot build from (`StepRoboticsVisionEncoderConfig` has no `hidden_size`).

The repo ships no native processor config (`processor_config.json` or `preprocessor_config.json`), and its only processor is remote code, so a text run uses the native `AutoTokenizer` as its processing class ([SFT — VLMs](../training-methods/sft.md#vision-language-models)). The tokenizer carries the chat template, which uses `<|im_start|>` and `<|im_end|>` for roles, has a `reasoning_effort` template variable, and has a generation prompt that forces `<think>`. A run with image data requires the native `Step3p7Processor` and stops at its load unless a processor config sits beside the checkpoint. `tests/cpu/model_loading/test_run_processing_class.py` pins this choice on a tiny checkpoint: the tokenizer for a text run without a processor config, the refusal for an image run without one, and `Step3p7Processor` for either run with one. No test trains on image data.

The tokenizer and the model disagree in two places:

- `tokenizer_config.json` sets `model_max_length` to 131072, even though the model accepts 262144. Set `max_length` explicitly for runs over 128k.
- The 128896-row embedding is deliberately wider than the 128815-entry tokenizer, so do not resize.

## EP layer

`EPStep3p7MoELayer` (`halo/distributed/expert_parallel/families/step3p7.py`) replaces `Step3p7SparseMoeBlock`.

- Routing uses fp32 sigmoid scores, adds `gate.e_score_correction_bias` for selection only, and does a plain top-8 (no group limiting). The combine weights are the unbiased scores renormalized, with the block's `routed_scaling_factor` folded in, which is equivalent because the combine is linear in the expert outputs. The logits are fp32 whatever the router weight's dtype, as the release's `need_fp32_gate` asks and vLLM requires to serve it. `apply_family_patches` replaces the upstream router (`halo/models/families/step3p7.py`), which computes them in the weight's dtype. In bf16 they pick another expert set for 2 to 3% of random inputs (measured on layers 5, 20 and 40). `fp32_router` then only keeps an fp32 master of a router that trains. The release stores the bias (`moe.router_bias`) in fp32 and transformers does not pin it, so the same call does, for every load and save ([Load precision](README.md#load-precision)). Rounded to bf16, its 288 values fall onto 10 to 12, which picks another top-8 set for 55 to 89% of random inputs on those layers.
- The experts are the fused `Step3p7Experts.gate_up_proj [E, 2M, H]` and `down_proj [E, H, M]` in the module. The unclamped layers use the base fused-SiLU combine.

    The clamped layers use a fused Triton SwiGLU that applies SiLU first and then clamps the activated gate (`GluCombine.clamped_silu(limit, clamp_activated=True)` in `halo/kernels/fused_glu.py`, logged as `glu_combine=silu_then_clamp`). The bound is a runtime kernel argument, so layers with different limits share one kernel. DeepSeek-V4 and GLM-5 clamp before the activation, and the two forms are not interchangeable.

- The shared expert reuses the block's own `Step3p7MLP` by reference, keeping its `swiglu_limits_shared` clamp, and is added after the DeepEP combine. The 3 dense leading layers keep their plain MLP because EP only swaps MoE blocks.

ETP uses the shared fused-GLU helper, which stores the gate and up halves as separate shards at `expert_tp_size > 1` ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

EP loads use the lazy safetensors path. The hub checkpoint has a vendor namespace, so on load the top-level prefixes are renamed, `moe.*` becomes `mlp.*`, `moe.gate_proj` and `moe.up_proj` are concatenated from two sources into `gate_up_proj`, and the Step-3.5 vision tower's `in_proj` is chunked and RoPE-permuted.

The lazy loaders plan their keys on transformers' `step3p7` and `step3p5_vision` conversions, as `from_pretrained` does, with the vision entries scoped under the tower's module path. They read only this rank's expert slice through both fan-in sources, and the result is bit-exact against `from_pretrained` (`tests/gpu/parallelism/ep/test_lazy_load_converted.py --family step3p7`).

No rank holds the whole 198B model in host memory ([host RAM under the lazy path](../parallelism/large-scale-scenarios.md#other-300b-class-checkpoints)). At ep8 the page cache takes about 398 GB across the node (the checkpoint minus the MTP tail, shared by the 8 ranks), and each rank's file-backed RSS reaches up to about 65 GB while its shard handles are open. The fan-in's 2× transient, about 0.8 GB per layer, is on the GPU.

## Serving for GRPO (vLLM)

Online and async GRPO sync into vLLM 0.32.0, which serves the family from the hub namespace (`model.layers.N.moe.gate_proj` / `up_proj` / `down_proj` stacks, `moe.gate.weight`, `share_expert.*`, the vendor-namespace vision tower). It silently drops any language-model name it does not map, while an unmapped vision name raises.

The sync forwards that namespace by running the gathered save's own save-side revert on every key it forwards. It splits the fused `experts.gate_up_proj` gather into the two hub stacks, fuses the vision q/k/v back into the un-permuted `in_proj`, and returns the `model.language_model.*` and `mlp.*` spellings to the hub's, so the served model receives exactly the tensors a gathered checkpoint would carry.

`tests/cpu/grpo/test_weight_sync_hub_namespace.py` checks the two against `save_pretrained`, and `tests/gpu/trainers/grpo/test_step3p7_vllm_weight_sync_e2e.py` checks that the server's logprobs follow the trainer's, per weight group, on a live server serving a tiny hub-layout checkpoint, with no training loop. On the release at EP=2 against a TP=2 server, an unchanged push forwards 1,378 tensors and moves no served log-prob on 2,010 positions. You can serve the hub repo or a Halo export directly, with these points in mind:

- At the release shape (288 experts × 1280 × 4096), one MoE layer gathers 8.44 GiB, its hub split copies 5.63 GiB beside that, and each 2.81 GiB stack passes alone through its snapshot and send buffer. The peak on the forwarding GPU is about 19.7 GiB (calculated). On the release, a sync adds 18 GiB at EP=2 and 16 GiB at EP=4 on that GPU, as measured by a 2 s sampler. `fp32_non_ep_params` pushes the held vision q/k/v past the 1 GiB bound on held dense tensors, so the first push raises at that bound, naming `HALO_WEIGHT_SYNC_CHUNK_MB`, and passes at `HALO_WEIGHT_SYNC_CHUNK_MB=1536`. At EP=4 on 4 GPUs, the release takes one async step of expert LoRA at a 140 GiB peak on the forwarding GPU, and a full fine-tune runs out of memory at its first optimizer step.

- You need `--trust-remote-code` (`VLLM_TRUST_REMOTE_CODE=1` under compose), because vLLM cannot parse transformers' native `step3p7` config. The composite config is the repo's own `configuration_step3p7.py`, and the text tower resolves to vLLM's `step3p5`. A Halo export ships that module and the ones it imports itself ([Checkpoint](#checkpoint)), so it needs the same flag and nothing else.
- The server needs `--moe-backend triton` and the layerwise-reload patch, as for every MoE family ([Rollout Servers](../infrastructure/rollout-servers.md#weight-sync)). The experts are a `RoutedExperts`, which the patch already excludes from the reload lifecycle.
- The router's selection bias (`moe.router_bias`) is a buffer, and the sync does not ship it because the family declares no `engine_loaded_buffers`. The bias stays at its checkpoint value on both sides, which is exact because weight-sync RL runs `moe_balancing: none`. Bias-update balancing is downgraded before any bias state exists.
- vLLM's clamped fused-MoE kernel accepts `swiglu_limits` of exactly 7 (the release value). Any other clamp fails at server start.
- SGLang is refused for the family right after the script reads the config, because `Step3p5ForCausalLM.load_weights` asserts full parameter coverage in each call, which the chunked online update cannot satisfy ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).
- Set `VLLM_REASONING_PARSER=step3p5` beside the `step3p5` tool parser ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).

## RL chat template

Env-GRPO pins `jinja-templates/step3p7/step3.7-reasoning-effort.jinja` with `force_chat_template: true` and serves the
same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is the hub template with one
switch added, and otherwise renders as the hub does (`tests/cpu/config/test_step3p7_effort_template.py`):

- The level is the hub's own `Reasoning: <level>` line at the top of the system block, the wording the model was
  trained on, not the one from the
  [effort templates](../training-methods/async-grpo/reasoning.md#effort-templates). The release accepts `low`,
  `medium` and `high`. Any other string is rendered as given, and with no level there is no line.
- The generation prompt always opens `<think>`. The model has no mode without reasoning, so
  [thinking off](../training-methods/async-grpo/reasoning.md#thinking-off) refuses the family.
- A turn after the last user query renders its reasoning, or an empty `<think>` block if it has none. With
  `preserve_thinking` set to `false`, a turn with no reasoning renders no block, matching the hub's form before that
  query. A run that samples reasoning but carries none sets
  `rollout_chat_template_kwargs: {preserve_thinking: false}`, as the [Qwen3.6 recipes](qwen3_5.md#rl-chat-template)
  do.

## Router balancing

The router has a native `e_score_correction_bias` buffer (hub key `moe.router_bias`) that exports with every checkpoint. The modeling has no aux-loss machinery (no `router_aux_loss_coef` and no `output_router_logits` parameter), so under the EP layers `moe_balancing: auto` resolves to `bias_update`. [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) sign-updates the gate's own selection-only slot, which a served copy routes on.

On a tree with no EP layer (`ep_size=1` with `use_grouped_gemm: false`) nothing carries the bias and no aux term can reach the loss, so `auto` resolves to `none` with a warning.

## Attention

Upstream sets `_supports_flash_attn = False`, so SDPA is the only fast backend available. Set `attn_implementation: sdpa` (the resolver also redirects any flash request to it).

On CUDA the model is then built as `sdpa_flex_sliding` ([Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa)). The 33 sliding layers, and the 12 full layers on packed or padded rows, run compiled FlexAttention under a block mask of the dense mask, skipping the tiles outside the window and across documents that SDPA computes. A full layer over one unpadded document keeps SDPA's causal kernel. The load-time warm-up compiles each layer type's own head count (64 full, 96 sliding). Because it compiles without deterministic mode, a run at world size > 1 refuses `full_determinism` ([Troubleshooting](../reference/troubleshooting.md)). `HALO_FLEX_SLIDING=0` keeps plain SDPA, which accepts `full_determinism`.

## Limitations

- CP is refused, because `Step3p7Attention` has no Ulysses wrapper registered and validation rejects the model as having no supported attention module ([Context Parallelism](../parallelism/context-parallelism.md#supported-model-architectures)). Nothing architectural prevents a wrapper, since cp 2, 4 and 8 divide both head counts (64 full, 96 sliding) and the 8 KV heads.
- TP is refused because the per-layer head counts do not fit a uniform q/k/v shard plan, so `Step3p7Attention` is not in the selective-TP accept-list and `tensor_parallel_size > 1` is rejected (zero shardable layers).
- Packing keeps documents isolated. The layers are plain full or sliding attention, with no conv or linear-attention mixers, and the forward passes `position_ids` to both mask constructions. Isolation is bit-exact through the dense layers on SDPA and eager. Through the MoE layers, the second document drifts by expert-summation reduction noise, about 1e-7 in fp32.

    This isolation only holds on the training path (`use_cache=False`), because a live cache suppresses the packed mask, as on DeepSeek-V4 ([Collators](../data/collators.md#document-isolation-under-packing)).

## Configs

`examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml` trains LoRA and expert LoRA at EP=8 on one 8-GPU node, the
single-node shape with headroom (about 65 GB static of a 288 GB Blackwell card, expected). Full fine-tuning at ep8 is
marginal and unmeasured, holding about 190 GB of experts at 8 B/param and about 213 GB static.

The config points `model_name_or_path` directly at the hub repo (bf16 release). For full fine-tuning, use cross-node EP (`ep_scope: global`, e.g. EP=16 across 2×8), where the Gin dispatch ceiling limits `per_device_train_batch_size × max_length` to 8192 tokens per rank ([DeepEP](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).
