# Bailing MoE / Ling

`BailingMoeV2ForCausalLM` is Ant Group's MoE. It uses standard softmax GQA attention (16 heads, 4 KV heads, head_dim 128) and a single shared expert. The sigmoid router selects the top-4 of 8 expert groups, and then the top-8 of the 256 experts within those groups. It loads from the `inclusionAI/*` repos with `trust_remote_code=True`.

See the [compatibility matrix](README.md#compatibility-matrix) for the per-axis support. CP is only supported for Ling 2.0 ([CP wrapper](#cp-wrapper)).

The shipped config trains `inclusionAI/Ling-mini-2.0` (`model_type: bailing_moe`). The sibling `inclusionAI/Ring-mini-linear-2.0` is a different architecture, `BailingMoeLinearV2ForCausalLM` (`model_type: bailing_moe_linear`), which replaces softmax attention with Lightning Attention-2. Both models use the `BailingMoeV2SparseMoeBlock` that the EP layer targets.

## Ling 3.0

Both `inclusionAI/Ling-3.0-tiny` (7.9B, 128 experts) and `inclusionAI/Ling-3.0-flash` (about 122B, 512 experts) are covered by `BailingMoeV3ForCausalLM` (`model_type: bailing_hybrid`).

The MoE block is the same as in V2. It has the same per-expert `gate_proj`/`up_proj`/`down_proj` modules and the same gate arithmetic (sigmoid, `expert_bias` on selection only, group-limited top-k, renormalization, `routed_scaling_factor`). `EPBailingMoELayer` therefore also claims `BailingMoeV3SparseMoeBlock`, and everything above applies. The V3 block returns `(hidden, router_logits)` instead of a tensor, but its decoder layer tests whether the return is a tuple, so the bare tensor returned by the EP layer is accepted.

The attention is different. The layers alternate in groups of `layer_group_size`. Most of the layers are `BailingMoeV3KimiDeltaAttention`, which is KDA linear attention through `fla`, and the remaining layers are `BailingMoeV3MultiLatentAttention`, which is MLA.

Neither layer type keeps the documents of a packed row apart. The MLA layers build their mask from `attention_mask` alone, like the SDPA path in Ling 2.0. The KDA op has a `cu_seqlens` kwarg, but you can't reach it here, because the model forward doesn't pass any extra kwargs to its layers ([Document isolation](../data/collators.md#document-isolation-under-packing)).

Transformers also comes with its own native `bailing_hybrid` class, which you get if you set `trust_remote_code: false` and the config in your checkpoint validates. Ling-3.0-flash's config validates, but Ling-3.0-tiny's doesn't, because its `kda_lower_bound: -5` raises `StrictDataclassFieldValidationError`. The native class builds `BailingHybridMoE`, which none of the EP layers claim, so an EP group on it is refused at load (`reject_ep_without_family`), and Liger warns that nothing is patched. Train Ling 3.0 with `trust_remote_code: true`.

Here are the changes you need to make in your training config to train Ling 3.0:

- Set `attn_implementation: sdpa`. The modeling file only declares the v4-era `_supports_flash_attn_2`, which transformers v5 ignores in favor of `_supports_flash_attn`, and it has no flash attention class for the [template patch](#attention-and-packing) to route to. So if you let Halo auto-select a flash attention label (FA4 on Blackwell, FA3 on Hopper), it is refused at model build. The KDA layers use their own `fla` kernels either way.
- Set `packing: false`. Packing off a varlen backend is refused for the whole family ([Attention and packing](#attention-and-packing)), and `padding_free` requires a flash label, so Ling 3.0 trains on padded batches.
- (Optional) Set `fp32_non_ep_params: true`. This keeps the KDA state in fp32. The modeling file declares `A_log` and `dt_bias` in fp32, but without this flag, the loaders cast them to the run dtype like every other parameter ([Load precision](README.md#load-precision)). With this flag, they train as fp32 masters from their stored fp32 values, along with the other non-expert parameters, while compute stays bf16.

    With this flag at `expert_parallel_size: 1`, you also need to set `fsdp_shard_ep1_experts: false`. The upcast skips every EP-layer parameter, so if you left the replicated experts FSDP-managed, they would stay bf16 in the same fp32 shard group.

    The loader refuses this combination when it reads the model's `config.json` (`reject_unsupported_model`), before any weights are loaded. Above ep1 the sharding knob has no effect, since the experts are FSDP-ignored.

- The config ships with `rope_scaling: null`, and transformers v5 normalizes that into a dict that has no `"factor"` key, which causes the MLA layers to raise a `KeyError` when they try to read `config.rope_scaling["factor"]`. Override `rope_scaling`, but only with the minimal replacement:

    ```yaml
    model_init_kwargs:
      rope_scaling: {rope_type: default, factor: 1.0, mscale_all_dim: 0}
    ```

    If you add `rope_theta` or `partial_rotary_factor` to this dict, it is stored in `rope_parameters` as-is by the v5 setter. This overrides the values that the rotary module sets for itself and halves the rotary dimension.

    The minimal form is enough to get exactly the same frequencies as the stock model, and `mscale_all_dim: 0` means that `factor` is not used.

Two fields in the Ling-3.0-flash config, `expert_swiglu_limit_list` and `share_expert_swiglu_limit_list`, are not read by any of the modeling code that ships with the model, so no clamp is applied and the wrapper stays equivalent.

You must pin `model_revision` for both Ling 3.0 repos, because the workarounds depend on the exact internals of the remote code.

## Attention and packing

The modeling files for Ling 2.0 and Ring are based on the Llama flash template from transformers v4. This template has a table of `ATTENTION_CLASSES`, which are keyed by label. It has a flash class that calls its own mask-only `_flash_attention_forward`, the v4 support flag, and a model that only passes a 2D padding mask to the layers when its label is `flash_attention_2`.

Without a patch, the build refuses every v5 flash label. If you use the one label that the file knows, it runs a packed row as a single causal sequence.

`patch_remote_llama_flash_template` lives in `halo/models/attention/remote_flash_attention.py`. It runs on every remote modeling module loaded by the [remote-class funnel](#remote-code-compatibility), and it patches any file whose flash call has the exact signature of the template:

- The table maps `flash_attention_2/3/4` to the flash class. The flash class keeps its name (the [CP wrapper](#cp-wrapper) claims it by name) and its weights.
- It makes the classes that declare `_supports_flash_attn_2` also declare `_supports_flash_attn`, and the mask switch in the model hold for every flash label.
- It changes the flash call to use transformers' flash dispatch with the attention forward's `position_ids`. On FA4 (Blackwell) and FA3 (Hopper), this makes the documents in a packed row varlen sequences. The model forward drops the varlen set that the packing collator produces, and doesn't pass one to the layers, so the patch derives it from those `position_ids` instead. It does this once per step, and keeps one host copy for all the layers and their checkpoint recompute (`TensorMemo`, `halo/models/attention/tensor_memo.py`). Without this, transformers would test and re-derive the varlen set in every layer.

The SDPA and eager paths in the file don't look at `position_ids`. They only use `attention_mask` to build the causal mask, so a packed row attends across its documents there. Ling 3.0's MLA layers do the same.

The family spec declares this (`dense_packing_leaks`), so on those backends Halo refuses packing at collator selection for Ling 2.0, Ring and Ling 3.0, the same as it does for GPT-OSS ([Document isolation](../data/collators.md#document-isolation-under-packing)).

The shipped config doesn't set `attn_implementation`, so it packs on the flash kernel that is auto-selected. Ring's Lightning-Attention-2 layers carry state across packed documents on every backend, so Halo refuses to pack Ring on flash too, unless the run sets `allow_cross_document_linear_attention: true` ([Document isolation](../data/collators.md#document-isolation-under-packing)).

## EP layer

`EPBailingMoELayer` (`halo/distributed/expert_parallel/families/bailing.py`) replaces `BailingMoeV2SparseMoeBlock`.

- `BailingMoeV2Gate` is the router. It does sigmoid scoring, group-limited top-k, expert bias and normalization, all in fp32, which is also the case on the stock block ([Router precision](#router-precision)).
- The routed experts are `BailingMoeV2MLP` modules, one per expert. At init, they are stacked into 3D tensors and transposed to the matmul convention (`gate_proj [E, H, M]`, `up_proj [E, H, M]`, `down_proj [E, M, H]`). They are computed via 3-call Grouped GEMM.
- The shared experts are replicated per rank and added after the DeepEP combine. You can set `HALO_EP_SHARED_OVERLAP` to compute them on a side stream during the dispatch.
- The lazy loader only materializes the expert range for this rank at load time, and `_adopt_expert_params` stacks it into a 3D slice. At save time, the family's `SEPARATE_GLU` expert layout gathers the experts, transposes them back to `F.linear` convention and re-splits them to per-expert `experts.{i}.{gate,up,down}_proj.weight`.

## Router precision

The modeling file casts the gate's matmul to fp32 and the releases store `gate.expert_bias` in fp32, but the file protects neither, so `patch_remote_bailing_router` (`halo/models/families/bailing.py`) does, through the [remote-class funnel](#remote-code-compatibility):

- It declares the bias in transformers' `_keep_in_fp32_modules_strict`. Every load, frozen and quantized ones included, then holds it in fp32 ([Load precision](README.md#load-precision)), and saves and resumes keep it. A checkpoint that stores it in bf16 loads it upcast. Rounded to bf16, the bias picks another top-8 set for up to 1.2% of random inputs on Ling-3.0-tiny and up to 8.2% on Ring-mini-linear-2.0, and for none on Ling-mini-2.0 (three layers each).
- It runs the gate with autocast off, as the EP layer does. A QLoRA forward's bf16 autocast would take the matmul and the scores to bf16 and pick another set for 8 to 43% of random inputs on the same layers.

## CP wrapper

`BailingMoeV2UlyssesAttention` (`halo/distributed/context_parallel/families.py`) is the CP wrapper for Ling 2.0's attention. This attention is plain softmax GQA, but it is written in the family's own way. It uses a fused `query_key_value` projection that is split into Q, K and V, and an output projection called `dense`. It applies RMSNorm to Q and K before a partial rotary. The softmax scale is never stored in the module, because its own forward computes it inline.

The wrapper is applied to all three subclasses (eager, sdpa and flash), because they hold the same weights and CP replaces the forward regardless.

The wrapper also sets `REQUIRES_FLASH_ATTN_LABEL = False`, because CP calls the flash kernel itself, and the run's label (the auto-selected flash one, or `sdpa`) describes a path that CP has replaced. All other families keep this check.

On Ling-mini-2.0, `context_parallel_size` can be at most 4, because `cp_size` must divide its 4 KV heads.

`Ring-mini-linear-2.0` is rejected, because the validation matches `BailingMoeV2LinearAttention` by name, even though its file reuses the class names of Ling 2.0 for the full-attention layers. Without that match, CP would wrap the few layers that use full attention, and leave the Lightning-Attention-2 recurrence to scan each rank's shard in isolation. Ling 3.0 is not available either, because its KDA layers are a linear recurrence and its MLA layers do not have a wrapper.

## Why TP doesn't work

TP does not patch Bailing attention because no Bailing attention class is registered in `TP_SHARDABLE_ATTENTION_CLASSES` in `halo/distributed/tensor_parallel/parallelize_attention.py`. Only a DTensor plan is missing. There is no architectural barrier to one, because the model that ships uses standard softmax GQA.

## ETP

The per-expert modules are stacked together by `EPBailingMoELayer._adopt_expert_params`, which uses `_store_separate_glu_params`. If `expert_tp_size > 1`, the latter function slices `gate_proj` and `up_proj` along the intermediate dimension `M`, and slices `down_proj` to match. The shared expert stays replicated.

If you are memory bound on the experts, use pure ETP (`ep_size=1`) ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

## Remote-code compatibility

These checkpoints require `trust_remote_code=True`. They also use two APIs that transformers v5 removed, `is_torch_fx_available` and `ROPE_INIT_FUNCTIONS['default']`. You do not need to vendor anything, because `apply_remote_code_compat_shims()` restores both, and it is called automatically by the model-loading utilities. The same funnel applies the flash template patch ([Attention and packing](#attention-and-packing)).

All of the Bailing and Ling model classes also ship with the v4-era list form of `_tied_weights_keys`. transformers 5 reads it as a `{duplicate: source}` dict, and a list crashes `save_pretrained`. The shims convert it to `{}`, because these checkpoints store the `lm_head` untied. If a config has `tie_word_embeddings: true` and carried the list, the loader refuses it rather than training the head untied.

`Ring-mini-linear-2.0` needs a different kind of shim. Its modeling file calls `DynamicLayer()`, but it only imports `Cache` and `DynamicCache`. So you get a `NameError` on the bare global, every time you do a cached forward pass. That includes `generate`, and any check on a reloaded model that doesn't pass `use_cache=False`. Training doesn't use a cache, so you don't see this until after training is done.

The API shims don't help here, because they patch transformers, and the name is never imported. This shim instead binds the class into the loaded module. It uses `get_class_in_module`, the funnel through which every remote class passes. It only binds a name that is missing from the module, so it has no effect on a modeling file that defines its own.

You don't get a usable model out of a plain `from_pretrained` on `Ring-mini-linear-2.0` either. Under transformers 5, each of its non-persistent buffers is re-materialized as `torch.empty_like`. The file's `_init_weights` overrides the one in transformers and doesn't call `super()`, so the Lightning-Attention-2 decay `slope` and the rotary `inv_freq` are never computed.

If the buffers happen to land on zeroed pages, you get finite logits but RoPE doesn't rotate anything. If the allocator reuses memory, all the logits are NaN, because `exp(cumsum(g))` overflows on the garbage slope.

Every load path in Halo recomputes both buffers in `finalize_loaded_model()`. You need to call this function yourself if you reload a trained adapter with a plain `AutoModelForCausalLM` and `PeftModel`.

There is one more shim for Ling 3.0's `modeling_bailing_moe_v3`. This file copies HF's `eager_attention_forward` helper, but without the `ALL_ATTENTION_FUNCTIONS` dispatch. You can set `attn_implementation: sdpa`, and it does change the mask format, but every MLA layer still materializes the `[B, H, S, S]` score plane and an fp32 copy of its softmax. For a row of 80k tokens and 16 heads, that is about 570 GiB (190 GiB in bf16 and 380 GiB for the fp32 copy), which is an instant OOM.

The SDPA dispatch shim is bound through the same funnel. It wraps the module global with an SDPA route. If the config of the attention module has `sdpa`, it uses `F.scaled_dot_product_attention` (linear memory). For any other value, and for any `output_attentions` call, it uses the file's own eager path. If the file already has a real dispatch, it is not touched.

KDA layers use fla's Triton kernels. The autotuners in those kernels re-benchmark whenever they see a new key, and the keys are derived from the shapes. For example, the causal-conv1d key includes `ceil(tokens/1024)`. If a row has a new width, that rank compiles and benchmarks every autotune config while its 7 peers wait in the next collective, at 100% utilization and the power draw of an idle process (see [GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)).

The configs that are measured are saved in the Triton disk cache, which `configure_training_run` anchors on `HF_HOME` (`TRITON_CACHE_DIR`), so this warm-up only happens once per volume. The slow-step pattern above only shows up on a fresh cache.

Fresh caches can also select different configs, which changes the bf16 rounding (see [Docker](../infrastructure/docker.md#baked-in-environment-variables)).

The KDA path goes through the shared delta-rule state kernel, and on Blackwell fla autotunes that kernel only over its `num_warps=2` configs. That restriction therefore also applies to the direct `fla` import in Ling 3.0's remote code ([Qwen3.5 linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)).

On Hopper, Ring's Lightning Attention-2 passes a per-token gate to fla's gated chunk backward and keeps its state in fp32. fla's TileLang kernel refuses this, so the backward runs on the same torch backend there ([Qwen3.5 linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). Rank 0 warns once at load that this backward runs in torch.

The load finds these layers by their decay `slope`, because Ring's config doesn't declare any layer types. The layer groups can't be used for this, because Ling 3.0 declares the same ones and its KDA backward never calls that kernel.

## Router balancing

The Bailing family is aux-loss-free by design. The config sets `moe_router_enable_expert_bias: true` (Ling 3.0 also sets `topk_method: noaux_tc`), and none of the modeling variants in this family compute a load-balancing loss, and there is no `router_aux_loss_coef` in the config.

The native mechanism is a persistent `expert_bias` buffer in the gate, which is added to the sigmoid scores for selection only, so the combine weights stay unbiased.

`EPBailingMoELayer` gives that buffer to `BalancingBiasCallback`. With `moe_balancing: bias_update` (or `auto`, which resolves to that whenever the EP layer is applied), the callback does the DeepSeek-V3 sign updates on `expert_bias` itself. A loaded bias is already fp32 ([Router precision](#router-precision)), and enabling balancing upcasts a from-scratch bf16 bias, so the add doesn't round away the 1e-3 steps.

The EP layer exposes the buffer as a live property, so the updates from the callback and the `router_balancing_biases.pt` file that is restored on resume always reach the buffer that the gate is reading from. The buffer is also part of the checkpoint, so when you gather a save, the final bias is exported with it, and a served checkpoint uses it for routing.

Most EP layers adopt a native slot in the same way. The slots for each family and the exceptions are in the [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) table. The callback also logs the `moe/*` load metrics.

If you set `aux_loss` explicitly, you get a warning and it stays off, because there is no aux term to enable.

If you are not using the EP layer, meaning that you have `use_grouped_gemm: false` at `expert_parallel_size: 1`, no expert loads are counted, so `bias_update` raises at setup. The fallback there is to freeze the gate:

```yaml
freeze_layers_patterns:
  - "*.mlp.gate.weight"
```

## MTP tail

The remote class for Ling-3.0-flash builds its tail (`model.layers.42.*`) as live decoder layers. At the release's `mtp_loss_scaling_factor: 0`, each forward still runs it, so it costs you one more MLA and MoE layer as well as a second `[T, V]` fp32 logits plane, and no gradient reaches it. It is also re-exported, untrained, at every save. The load warns you about the tail with its parameter count.

If you don't want the tail, set `model_init_kwargs: {num_nextn_predict_layers: 0}`. This leaves the main logits unchanged. To train the tail, set `model_init_kwargs: {mtp_loss_scaling_factor: <weight>}`, with `unfreeze_layers_patterns` if the trunk is frozen.

The tail only trains under SFT, and only with `per_device_train_batch_size: 1`, and `per_device_eval_batch_size: 1` on a run that evaluates. The head flattens rows before its shift, and also adds its term to `eval_loss`, so the trainer refuses a larger batch, Context Parallelism and a trainer without a labeled forward. Pipeline parallelism refuses a live tail.

A checkpoint saves the tail under its release keys, and a resume keeps it and its weight. A bias balancing mode moves the tail's `expert_bias` even at weight 0, because it walks every gate. All of this has been verified on tiny configs.

## Serving and weight sync

Only Ling 2.0 (`bailing_moe`) can be served and synced on both pinned engines. vLLM 0.32.0 and SGLang 0.5.22 both register `BailingMoeV2ForCausalLM`, and the weights of a gathered save land in their respective per-expert expert loaders.

Ling 3.0 (`bailing_hybrid`) is also registered on both pinned engines, as `BailingMoeV3ForCausalLM`, but an online update into it has not been validated end to end. The Ring checkpoints use the architecture string `BailingMoeLinearV2ForCausalLM`. It does not match the `BailingMoeV2_5ForCausalLM` registered by both engines, so the server cannot load the base model. Both clients list the two spellings in their `UNSERVABLE_MODEL_TYPES`, so the GRPO scripts refuse either backend before the model load ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

The vLLM server must have `VLLM_TRUST_REMOTE_CODE=1` set and the SGLang server must have `SGLANG_TRUST_REMOTE_CODE=1`, because the repo ships its modeling code. The SGLang server also needs `SGLANG_TOOL_PARSER=hermes`, because `auto` disables the parser on this template ([Tool parsers on SGLang](../infrastructure/rollout-servers.md#tool-parsers-on-sglang)).

`routing_replay` rows pass on Ling-mini-2.0 at EP=2 on both engines ([Coverage](../infrastructure/rollout-servers.md#coverage)).

The trainer holds the gate's `expert_bias` as a buffer, and both engines hold it as a parameter. So the family spec declares it (`engine_loaded_buffers`), and every push forwards it. Otherwise vLLM's reload would overwrite the served bias from fresh storage on the first update ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

## RL chat template

Ling 2.0 is an instruct model (Ring is the reasoning line). No matter what you set `reasoning_effort` to, the
template on the hub always says `detailed thinking off` in the system block, and none of the other Ling
templates ([Configs](#configs)) state a level, either.

Env-GRPO pins `jinja-templates/ling/ling-reasoning-effort.jinja` as the chat template (with
`force_chat_template: true`) and serves that same file
([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). That file is `ling-native.jinja`
with the effort line added after the system text. A model without reasoning still needs that line
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)). The file does not have an
`enable_thinking` switch.

`tests/cpu/config/test_ling_effort_template.py` checks that this template renders the same text as the hub
template, except for that one line.

The model writes its tool calls as hermes JSON, which is the default in vLLM. With SGLang, you need to name
the parser, as above.

## Configs

`examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml` is a config for training `inclusionAI/Ling-mini-2.0` (16B, 256 experts) under EP=8 at 24K max length with `moe_balancing: bias_update`.

The config pins Halo's own `jinja-templates/ling/ling-multiturn.jinja` with `force_chat_template: true`, because the hub templates drift across revisions and the training template must match the served one. `ling-instruct.jinja` is its single-turn sibling, which raises on multi-turn data. `ling3-instruct.jinja` is the Ling 3.0 template. When you need the exact hub render, use `ling-native.jinja`, which is the verbatim upstream `inclusionAI/Ling-mini-2.0` template (system messages and tools).

There is no shipped example config for Ling 3.0, so start from `ling-mini-2-ultrachat-ep.yaml` and apply the Ling-3.0 settings above. A gathered save of Ling-3.0-flash (about 122B) is about 245 GB, so check the target volume before launching.
