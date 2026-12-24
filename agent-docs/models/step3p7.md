# Step-3.7 Flash

`Step3p7ForConditionalGeneration` (`stepfun-ai/Step-3.7-Flash`) is a composite VLM of 198B total and about 11B active parameters: a 196B language backbone and a 1.8B vision encoder. It is native in transformers (`model_type` `step3p7`, text config `step3p5`) and needs no remote code. 45 text layers interleave 12 full-attention and 33 sliding-window layers, every head carries a sigmoid attention gate, and a 288-expert sigmoid-routed MoE carries most of the parameters.

Per-axis support: [Compatibility matrix](README.md#compatibility-matrix). Pipeline parallelism takes the text tower only: a text-only run of the composite is admitted and re-emits the vision tower in every checkpoint, image data is refused, and stage boundaries land on the period-4 `layer_types` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

## Architecture

- `layer_types` repeats full, sliding, sliding, sliding from index 0. The 12 full-attention layers have 64 heads and half-RoPE (`partial_rotary_factor` 0.5) at θ 5e6, with llama3 scaling factor 2 over 131072 original positions, to a 262144 maximum. The 33 sliding-window layers have 96 heads, window 512 and full RoPE at θ 10000.

    All layers are GQA with 8 KV heads and QK-norm. A per-head sigmoid gate (`g_proj`) applies to the attention output after the kernel, so it works on every backend. The per-layer head count lives in `per_layer_config`, and a bare `config.num_attention_heads` read raises, so head counts resolve through `get_config_field`'s per-layer seam.

- The norms are Gemma-style RMSNorm: normalize in fp32, scale by `weight + 1`.
- Layers 3 to 44 are MoE, and the first 3 are dense MLP. A MoE layer has 288 routed experts, `moe_intermediate_size` 1280, `routed_scaling_factor` 3.0 and one shared expert (`share_expert_dim` 1280). It routes sigmoid top-8 with a selection-only correction bias, `gate.e_score_correction_bias`, added to the fp32 sigmoid scores for top-k; the combine weights are the unbiased scores, renormalized.

    Layers 43–44 clamp the routed SwiGLU at 7 (`swiglu_limits`, applied after the activation) and the shared expert at 16 (`swiglu_limits_shared`); every other layer runs unclamped.

- The checkpoint ships 3 MTP tail layers (indices 45 to 47). Transformers never builds them and ignores their keys on load, so every export ships without them. The config field `num_nextn_predict_layers: 3` survives as metadata, so vLLM and `generate(use_mtp=True)` refuse an export. Each draft layer has its own head and attention widths that differ from the trunk's layers, so `mtp_loss_weight` [refuses the family](../optimization/mtp-heads.md).

## Checkpoint

The release is plain bf16 (about 403 GB of shards), so train from the repo id directly with no conversion step. The sibling `-FP8` / `-NVFP4` repos are serving artifacts, not training inputs.

The hub spells the experts as per-layer fused 3D stacks (`moe.gate_proj [E, M, H]`, `moe.up_proj`, `moe.down_proj`). Transformers' weight converter concatenates them into the native fused `experts.gate_up_proj [E, 2M, H]` on load and splits them back on save, alongside the renames: `moe.router_bias` to `gate.e_score_correction_bias`, `share_expert.*` to `mlp.shared_experts.*`, and the vendor-namespace vision tower. Embeddings are untied (a separate `lm_head.weight`).

An EP-gathered save writes its weights in the hub layout the serving engines read. Like every family's, it reverts the load's conversions through transformers' save-side revert on every streamed chunk ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)). Here that renames the prefixes back (`moe.gate.weight`, `moe.router_bias`, `share_expert.*`, the vendor-namespace vision tower) and splits the fused `gate_up_proj` back into `moe.gate_proj` and `moe.up_proj`.

The EP SFT round-trip test pins the on-disk keys against a plain `save_pretrained` of the same config, the expert halves bit-exact against the live gathered tensor, the fp32 `moe.router_bias`, and reload-loss equality.

Nothing restores that layout from a module-spelled file: `scripts/after_training/unfuse_moe_experts.py` refuses the family, whose hub layout stores no per-expert tensors. A transformers load and `save_pretrained` of a module-layout source reverts nothing, because the load consumed no conversions. Sharded EP saves (`save_sharded_ep: true`) are refused for the family for the same reason: the offline merge streams key by key and cannot apply the revert.

The `config.json` beside those weights is the source checkpoint's own, not transformers'. vLLM 0.32.0 cannot serve the family through transformers' native `step3p7` config class (its config parsing raises `AmbiguousGlobalPerLayerAttributeError` on it) and reads it only through the release's `config.json` and the modules its `auto_map` names, which spell it in the vendor's keys: `moe_num_experts`, `moe_top_k`, `moe_layers_enum`, `attention_other_setting`, per-layer `rope_theta`.

transformers 5.26 reads those at load (`Step3p7TextConfig.attribute_map` plus the `kwargs.pop` derivations in `__post_init__`) and re-emits only the native ones, so its own serialization is unservable and nothing on the save side can invert it.

The family spec therefore declares `exports_source_config_schema`, and every Halo config write carries the source's config and remote-code modules forward with this run's changed values applied under the source's spellings, a `patch_vocab.py` `vocab_size` included ([Checkpoints](../reference/checkpoints.md#what-gets-saved)). Training is unaffected: this transformers accepts those spellings, so the export reloads to exactly the config that was trained.

A source that itself declares no `auto_map` (a synthetic checkpoint) has no schema to hand on; the export says so and keeps the native one.

## Model loading

The checkpoint is a composite VLM with no text-only CausalLM sibling in transformers, so `text_only_model` is refused for this family. The refusal sees through the hub config's `auto_map`, whose `AutoModelForCausalLM` entry is the remote-code conditional-generation class itself; `resolve_auto_model_class` rejects such an entry. The composite class loads through the shared VLM path; a text-only dataset still takes the text data path ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

Train with `trust_remote_code: false` (the default). The repo's `auto_map` names remote-code config, processor and modeling classes for the serving engines; trusting it makes `AutoConfig` return the remote config, which the native class cannot build from (`StepRoboticsVisionEncoderConfig` has no `hidden_size`).

The repo ships no native processor config (`processor_config.json` / `preprocessor_config.json`; its only processor is remote code), so a text run takes the native `AutoTokenizer` as its processing class ([SFT — VLMs](../training-methods/sft.md#vision-language-models)). It carries the chat template: `<|im_start|>`/`<|im_end|>` roles, a `reasoning_effort` template variable, and a generation prompt that forces `<think>`. An image-data run requires the native `Step3p7Processor` and stops at its load unless a processor config sits beside the checkpoint. `tests/cpu/model_loading/test_run_processing_class.py` pins that choice on a tiny checkpoint: the tokenizer for a text run without a processor config, the refusal for an image run without one, and `Step3p7Processor` for either run with one. No test trains on image data.

Two tokenizer facts to hold:

- `tokenizer_config.json` pins `model_max_length` 131072 while the model accepts 262144; set `max_length` explicitly for runs past 128k.
- The 128896-row embedding is deliberately wider than the 128815-entry tokenizer, so do not resize.

## EP layer

`EPStep3p7MoELayer` (`halo/distributed/expert_parallel/families/step3p7.py`) replaces `Step3p7SparseMoeBlock`.

- Routing: fp32 sigmoid scores plus `gate.e_score_correction_bias` on selection only, plain top-8 with no group limiting. The combine weights are the unbiased scores renormalized, with the block's `routed_scaling_factor` folded into them, which is equivalent because the combine is linear in the expert outputs.

    The logits are fp32 whatever the router weight's dtype, as the release's `need_fp32_gate` asks and vLLM requires to serve it. `apply_family_patches` replaces the upstream router (`halo/models/families/step3p7.py`), which computes them in the weight's dtype: in bf16 they pick another expert set for 2 to 3% of random inputs (measured on layers 5, 20 and 40). `fp32_router` then only keeps an fp32 master of a router that trains.

    The release stores the bias (`moe.router_bias`) in fp32 and transformers does not pin it, so the same call does, for every load and save ([Load precision](README.md#load-precision)). Rounded to bf16 its 288 values fall onto 10 to 12, which picks another top-8 set for 55 to 89% of random inputs on those layers.

- Experts: fused `Step3p7Experts.gate_up_proj [E, 2M, H]` / `down_proj [E, H, M]` in-module. Unclamped layers take the base fused-SiLU combine.

    The clamped layers run a fused Triton post-activation clamped SwiGLU: SiLU first, then clamp the activated gate (`GluCombine.clamped_silu(limit, clamp_activated=True)` in `halo/kernels/fused_glu.py`, logged as `glu_combine=silu_then_clamp`). The bound is a runtime kernel argument, so per-layer limits share one kernel. It is the mirror of DeepSeek-V4/GLM-5's pre-activation clamp and not interchangeable with it.

- Shared expert: the block's own `Step3p7MLP`, adopted by reference (it carries its own `swiglu_limits_shared` clamp), added after DeepEP combine. The 3 dense leading layers keep their plain MLP, because EP swaps MoE blocks only.

ETP uses the shared fused-GLU helper: at `expert_tp_size > 1` the gate/up halves store as separate shards ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

EP loads take the lazy safetensors path. The hub checkpoint keeps a vendor namespace (the top-level prefix renames, `moe.*` to `mlp.*`, the two-source concatenate of `moe.gate_proj` and `moe.up_proj` into `gate_up_proj`, the Step-3.5 vision tower's own chunked, RoPE-permuted `in_proj`).

The lazy loaders plan their keys on transformers' `step3p7` and `step3p5_vision` conversions, as `from_pretrained` does (the vision entries scoped under the tower's module path), while reading only this rank's expert slice through both fan-in sources, bit-exact against `from_pretrained` (`tests/gpu/parallelism/ep/test_lazy_load_converted.py --family step3p7`).

There is no full-model host residency at 198B ([host RAM under the lazy path](../parallelism/large-scale-scenarios.md#other-300b-class-checkpoints)): about 398 GB of page cache node-wide at ep8 (the checkpoint minus the MTP tail, shared by the 8 ranks), and up to about 65 GB of file-backed RSS per rank while its shard handles are open. The fan-in's 2× transient, about 0.8 GB per layer, is on the GPU.

## Serving for GRPO (vLLM)

Online and async GRPO sync into vLLM 0.32.0, which serves the family from the hub namespace (`model.layers.N.moe.gate_proj` / `up_proj` / `down_proj` stacks, `moe.gate.weight`, `share_expert.*`, the vendor-namespace vision tower) and silently drops any language-model name it does not map (an unmapped vision name raises).

The sync forwards that namespace: the same save-side revert the gathered save runs rewrites every forwarded key. The fused `experts.gate_up_proj` gather is split into the two hub stacks, the vision q/k/v are fused back into the un-permuted `in_proj`, and the `model.language_model.*` / `mlp.*` spellings return to the hub's, so the served model receives exactly the tensors a gathered checkpoint would carry.

`tests/cpu/grpo/test_weight_sync_hub_namespace.py` pins the two against `save_pretrained`; `tests/gpu/trainers/grpo/test_step3p7_vllm_weight_sync_e2e.py` proves the server's logprobs follow the trainer's, per weight group, on a live server serving a tiny hub-layout checkpoint, with no training loop. On the release at EP=2 against a TP=2 server, an unchanged push forwards 1,378 tensors and moves no served log-prob on 2,010 positions. Serve the hub repo or a Halo export directly, and note:

- At the release shape (288 experts × 1280 × 4096) one MoE layer gathers 8.44 GiB, its hub split copies 5.63 GiB beside that, and each 2.81 GiB stack passes alone through its snapshot and send buffer: about 19.7 GiB on the forwarding GPU at the peak (calculated). On the release a sync adds 18 GiB at EP=2 and 16 GiB at EP=4 on that GPU, read by a 2 s sampler. `fp32_non_ep_params` takes the held vision q/k/v past the 1 GiB bound on held dense tensors, so the first push raises at that bound, naming `HALO_WEIGHT_SYNC_CHUNK_MB`, and passes at `HALO_WEIGHT_SYNC_CHUNK_MB=1536`. At EP=4 on 4 GPUs the release takes one async step of expert LoRA at a 140 GiB peak on the forwarding GPU, and a full fine-tune runs out of memory at its first optimizer step.

- Pass `--trust-remote-code` (`VLLM_TRUST_REMOTE_CODE=1` under compose), because vLLM cannot parse transformers' native `step3p7` config. The composite config is the repo's own `configuration_step3p7.py`, and the text tower resolves to vLLM's `step3p5`. A Halo export ships that module and the ones it imports itself ([Checkpoint](#checkpoint)), so it needs the same flag and nothing else.
- `--moe-backend triton` and the layerwise-reload patch, as for every MoE family ([Rollout Servers](../infrastructure/rollout-servers.md#weight-sync)); the experts are a `RoutedExperts`, which the patch already excludes from the reload lifecycle.
- The router's selection bias (`moe.router_bias`) is a buffer the sync does not ship, as the family declares no `engine_loaded_buffers`. It stays at its checkpoint value on both sides, which is exact because weight-sync RL runs `moe_balancing: none`: bias-update balancing is downgraded before any bias state exists.
- vLLM's clamped fused-MoE kernel accepts `swiglu_limits` of exactly 7 (the release value); any other clamp fails at server start, not silently.
- SGLang is refused for the family right after the script reads the config: `Step3p5ForCausalLM.load_weights` asserts full parameter coverage in each call, which the chunked online update cannot satisfy ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).
- `VLLM_REASONING_PARSER=step3p5`, beside the `step3p5` tool parser ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).

## RL chat template

Env-GRPO pins `jinja-templates/step3p7/step3.7-reasoning-effort.jinja` with `force_chat_template: true` and serves the
same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is the hub template with one
switch added, and otherwise renders as the hub does (`tests/cpu/config/test_step3p7_effort_template.py`):

- The level is the hub's own `Reasoning: <level>` line atop the system block, the wording the model was trained on,
  not the [effort templates'](../training-methods/async-grpo/reasoning.md#effort-templates) line. The release takes
  `low`, `medium` and `high`; any other string renders as given, and no level renders no line.
- The generation prompt always opens `<think>`: the model has no mode without reasoning, so
  [thinking off](../training-methods/async-grpo/reasoning.md#thinking-off) refuses the family.
- A turn after the last user query renders its reasoning, or an empty `<think>` block when it carries none, unless
  `preserve_thinking` is `false`: then it renders none, the hub's form before that query. A run that samples reasoning
  and carries none sets `rollout_chat_template_kwargs: {preserve_thinking: false}`, as the
  [Qwen3.6 recipes](qwen3_5.md#rl-chat-template) do.

## Router balancing

The router carries a native `e_score_correction_bias` buffer, hub key `moe.router_bias`, that exports with every checkpoint. The modeling has no aux-loss machinery: no `router_aux_loss_coef` and no `output_router_logits` parameter. Under the EP layers `moe_balancing: auto` therefore resolves to `bias_update`: [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) sign-updates the gate's own selection-only slot and a served copy routes on it.

On a tree with no EP layer (`ep_size=1` with `use_grouped_gemm: false`) nothing carries the bias and no aux term can reach the loss, so `auto` resolves to `none` with a warning.

## Attention

Upstream declares `_supports_flash_attn = False`, so SDPA is the only fast backend. Pin `attn_implementation: sdpa`; the resolver diverts any flash request there itself.

On CUDA the model is then built as `sdpa_flex_sliding` ([Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa)): the 33 sliding layers, and the 12 full layers on packed or padded rows, run compiled FlexAttention under a block mask of the dense mask, skipping the tiles outside the window and across documents that SDPA computes. A full layer over one unpadded document keeps SDPA's causal kernel. The load-time warm-up compiles each layer type's own head count (64 full, 96 sliding). Because it compiles without deterministic mode, a run at world size > 1 refuses `full_determinism` ([Troubleshooting](../reference/troubleshooting.md)). `HALO_FLEX_SLIDING=0` keeps plain SDPA, which takes it.

## Limitations

- CP is refused: `Step3p7Attention` has no Ulysses wrapper registered, so validation rejects the model as having no supported attention module ([Context Parallelism](../parallelism/context-parallelism.md#supported-model-architectures)). Nothing architectural blocks a wrapper: both head counts (64 full / 96 sliding) and the 8 KV heads divide cp 2/4/8.
- TP is refused: the per-layer head counts fit no uniform q/k/v shard plan, so `Step3p7Attention` is outside the selective-TP accept-list and `tensor_parallel_size > 1` is rejected (zero shardable layers).
- Packing keeps documents isolated. The layers are plain full or sliding attention with no conv or linear-attention mixers, and the forward passes `position_ids` to both mask constructions. That is bit-exact through dense layers on SDPA and eager; through MoE layers the second document drifts by expert-summation reduction noise, about 1e-7 in fp32.

    The isolation holds on the training path only (`use_cache=False`; a live cache suppresses the packed mask, as DeepSeek-V4). See [Collators](../data/collators.md#document-isolation-under-packing).

## Configs

`examples/sft/step3p7/step-3.7-flash-ultrachat-ep-lora.yaml` trains LoRA + expert-LoRA at EP=8 on one
8-GPU node, the single-node shape with headroom (about 65 GB static of a 288 GB Blackwell card, expected).
Full fine-tuning at ep8 holds about 190 GB of experts at 8 B/param and about 213 GB static, which is marginal and unmeasured.

The config points `model_name_or_path` at the hub repo directly (bf16 release). Full fine-tuning takes cross-node EP (`ep_scope: global`, e.g. EP=16 across 2×8), where the Gin dispatch ceiling caps `per_device_train_batch_size × max_length` at 8192 tokens/rank ([DeepEP](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)).
