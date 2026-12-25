# Bailing MoE / Ling

`BailingMoeV2ForCausalLM` is Ant Group's MoE with standard softmax GQA attention (16 heads, 4 KV heads, head_dim 128) and one shared expert. Its sigmoid router picks the top-4 of 8 expert groups, then the top-8 of the 256 experts within them. It loads from the `inclusionAI/*` repos under `trust_remote_code=True`.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. CP covers Ling 2.0 only ([CP wrapper](#cp-wrapper)).

The shipped config trains `inclusionAI/Ling-mini-2.0` (`model_type: bailing_moe`). The sibling `inclusionAI/Ring-mini-linear-2.0` has a different architecture (`BailingMoeLinearV2ForCausalLM`, `model_type: bailing_moe_linear`), which replaces softmax attention with Lightning Attention-2. Both models use the `BailingMoeV2SparseMoeBlock` that the EP layer targets.

## Ling 3.0

`BailingMoeV3ForCausalLM` (`model_type: bailing_hybrid`) covers `inclusionAI/Ling-3.0-tiny` (7.9B, 128 experts) and `inclusionAI/Ling-3.0-flash` (about 122B, 512 experts).

The MoE block is the same as V2's, with the same per-expert `gate_proj`/`up_proj`/`down_proj` modules and the same gate arithmetic (sigmoid, `expert_bias` on selection only, group-limited top-k, renormalization, `routed_scaling_factor`). `EPBailingMoELayer` therefore also claims `BailingMoeV3SparseMoeBlock`, and everything above applies. The V3 block returns `(hidden, router_logits)` where V2 returns a tensor, but its decoder layer tests the return for a tuple, so the EP layer's bare tensor is accepted.

The attention is different: the layers alternate in groups of `layer_group_size`, and most are `BailingMoeV3KimiDeltaAttention` (KDA linear attention through `fla`), while the rest are `BailingMoeV3MultiLatentAttention` (MLA).

Neither layer type keeps the documents of a packed row apart. The MLA layers build their mask from `attention_mask` alone, as Ling 2.0's SDPA path does, and the KDA op's `cu_seqlens` kwarg is unreachable, since the model forward passes no extra kwargs to its layers ([Document isolation](../data/collators.md#document-isolation-under-packing)).

Transformers also ships a native `bailing_hybrid` class, which `trust_remote_code: false` loads when the checkpoint's config validates. Ling-3.0-flash's does, but Ling-3.0-tiny's `kda_lower_bound: -5` raises `StrictDataclassFieldValidationError`. The native class builds `BailingHybridMoE`, which no EP layer claims, so an EP group on it is refused at load (`reject_ep_without_family`) and Liger warns that nothing is patched. Train Ling 3.0 with `trust_remote_code: true`.

To train Ling 3.0, make these changes in your training config:

- Pin `attn_implementation: sdpa`. The modeling file only declares the v4-era `_supports_flash_attn_2`, which transformers v5 ignores in favor of `_supports_flash_attn`, and it has no flash attention class for the [template patch](#attention-and-packing) to route to. An auto-selected flash label (FA4 on Blackwell, FA3 on Hopper) is therefore refused at model build. The KDA layers use their own `fla` kernels either way.
- Set `packing: false`. Packing off a varlen backend is refused for the whole family ([Attention and packing](#attention-and-packing)), and `padding_free` requires a flash label, so Ling 3.0 trains on padded batches.
- `fp32_non_ep_params: true` keeps the KDA state in fp32 (optional). The modeling file declares `A_log` and `dt_bias` in fp32, but without the flag the loaders cast them to the run dtype with every other parameter ([Load precision](README.md#load-precision)). With the flag, they train as fp32 masters from their stored fp32 values, along with the other non-expert parameters, while compute stays bf16.

    At `expert_parallel_size: 1`, pair it with `fsdp_shard_ep1_experts: false`. The upcast skips every EP-layer parameter, so FSDP-managed replicated experts would otherwise stay bf16 inside the same fp32 shard group. The loader refuses that combination when it reads the model's `config.json` (`reject_unsupported_model`), before any weight loads. Above ep1 the knob has no effect, because the experts are FSDP-ignored.

- Override `rope_scaling`. The config ships `rope_scaling: null`, which transformers v5 normalizes into a dict without a `"factor"` key, so the MLA layers raise `KeyError` when they read `config.rope_scaling["factor"]`. Pass only the minimal replacement:

    ```yaml
    model_init_kwargs:
      rope_scaling: {rope_type: default, factor: 1.0, mscale_all_dim: 0}
    ```

    The v5 setter stores this dict verbatim in `rope_parameters`, so adding `rope_theta` or `partial_rotary_factor` to it overrides what the rotary module sets for itself and halves the rotary dimension. The minimal form reproduces stock frequencies exactly, and `mscale_all_dim: 0` keeps `factor` unused.

`expert_swiglu_limit_list` and `share_expert_swiglu_limit_list` appear in the Ling-3.0-flash config but are read nowhere in the shipped modeling code, so no clamp is applied and the wrapper stays equivalent. Both repos need `model_revision` pinned, because these workarounds depend on the remote code's exact internals.

## Attention and packing

The modeling files for Ling 2.0 and Ring are built on transformers v4's Llama flash template. The template has an `ATTENTION_CLASSES` table keyed by label, a flash class that calls its own mask-only `_flash_attention_forward`, the v4 support flag, and a model that passes the layers a 2D padding mask only when its label is `flash_attention_2`. Without a patch, every v5 flash label is refused at build, and the one the file knows runs a packed row as a single causal sequence.

`patch_remote_llama_flash_template` (`halo/models/attention/remote_flash_attention.py`) runs on every remote modeling module the [remote-class funnel](#remote-code-compatibility) loads and patches any file whose flash call has the template's exact signature:

- the table maps `flash_attention_2/3/4` to the flash class, which keeps its name (the [CP wrapper](#cp-wrapper) claims it by name) and its weights;
- the classes declaring `_supports_flash_attn_2` declare `_supports_flash_attn`, and the model's mask switch holds for every flash label;
- the flash call goes through transformers' flash dispatch with the attention forward's `position_ids`, so a packed row's documents become varlen sequences on FA4 (Blackwell) and FA3 (Hopper). The model forward drops the packing collator's varlen set and passes its layers none, so the patch derives it from those `position_ids`. It does this once per step and keeps one host copy for every layer and for their checkpoint recompute (`TensorMemo`, `halo/models/attention/tensor_memo.py`), where transformers would test and re-derive it in every layer.

The file's SDPA and eager paths build their causal mask from `attention_mask` alone and never read `position_ids`, so a packed row attends across its documents there. Ling 3.0's MLA layers do the same. The family spec declares this (`dense_packing_leaks`), so packing on those backends is refused at collator selection for Ling 2.0, Ring and Ling 3.0, the same as for GPT-OSS ([Document isolation](../data/collators.md#document-isolation-under-packing)). The shipped config leaves `attn_implementation` unset and packs on the auto-selected flash kernel. Ring's Lightning-Attention-2 layers carry state across packed documents on every backend, so packing Ring is refused on flash too, unless the run sets `allow_cross_document_linear_attention: true` ([Document isolation](../data/collators.md#document-isolation-under-packing)).

## EP layer

`EPBailingMoELayer` (`halo/distributed/expert_parallel/families/bailing.py`) replaces `BailingMoeV2SparseMoeBlock`.

- `BailingMoeV2Gate` does sigmoid scoring, group-limited top-k, expert bias and normalization, all in fp32 on the stock block too ([Router precision](#router-precision)).
- The routed experts are `BailingMoeV2MLP` modules, one per expert, stacked into 3D tensors at init and transposed to matmul convention (`gate_proj [E, H, M]`, `up_proj [E, H, M]`, `down_proj [E, M, H]`). They compute through 3-call Grouped GEMM.
- The shared experts are replicated per rank and added after the DeepEP combine. `HALO_EP_SHARED_OVERLAP` opts in to computing them on a side stream during the dispatch.
- At load, the lazy loader materializes only this rank's expert range and `_adopt_expert_params` stacks it into a 3D slice. On save, the family's `SEPARATE_GLU` expert layout gathers, transposes back to `F.linear` convention, and re-splits to per-expert `experts.{i}.{gate,up,down}_proj.weight`.

## Router precision

The modeling file casts the gate's matmul to fp32 and the releases store `gate.expert_bias` in fp32, but the file protects neither, so `patch_remote_bailing_router` (`halo/models/families/bailing.py`) does, through the [remote-class funnel](#remote-code-compatibility):

- It declares the bias in transformers' `_keep_in_fp32_modules_strict`. Every load, frozen and quantized ones included, then holds it in fp32 ([Load precision](README.md#load-precision)), and saves and resumes keep it. A checkpoint that stores it in bf16 loads it upcast. Rounded to bf16, the bias picks another top-8 set for up to 1.2% of random inputs on Ling-3.0-tiny and up to 8.2% on Ring-mini-linear-2.0, and for none on Ling-mini-2.0 (three layers each).
- It runs the gate with autocast off, as the EP layer does. A QLoRA forward's bf16 autocast would take the matmul and the scores to bf16 and pick another set for 8 to 43% of random inputs on the same layers.

## CP wrapper

`BailingMoeV2UlyssesAttention` (`halo/distributed/context_parallel/families.py`) wraps Ling 2.0's attention, which is plain softmax GQA. The wrapper handles the family's own way of writing it: a fused `query_key_value` projection split into Q/K/V, an output projection named `dense`, Q/K RMSNorm applied before a partial rotary, and a softmax scale the module never stores because its own forward computes it inline.

The wrapper claims all three subclasses (eager, sdpa and flash), since they hold the same weights and CP replaces the forward either way.

The wrapper sets `REQUIRES_FLASH_ATTN_LABEL = False`, because CP calls the flash kernel itself and the run's label (the auto-selected flash one, or `sdpa`) describes a path CP has replaced. Every other family keeps the check. `context_parallel_size` is at most 4 on Ling-mini-2.0, since `cp_size` must divide its 4 KV heads.

`Ring-mini-linear-2.0` is rejected because validation matches `BailingMoeV2LinearAttention` by name, even though its file reuses Ling 2.0's full-attention class names. Otherwise, CP would wrap the few full-attention layers and leave the Lightning-Attention-2 recurrence to scan each rank's shard in isolation. Ling 3.0 is also unavailable, because its KDA layers are a linear recurrence and its MLA layers have no wrapper.

## Why TP doesn't work

TP does not patch Bailing attention, because no Bailing attention class is registered in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). Only a DTensor plan is missing, and nothing architectural prevents one, since the shipped model is standard softmax GQA.

## ETP

`EPBailingMoELayer._adopt_expert_params` stacks the per-expert modules through `_store_separate_glu_params`, which at `expert_tp_size > 1` slices `gate_proj` and `up_proj` along the intermediate dim `M` and `down_proj` to match. The shared expert stays replicated. Use pure ETP (`ep_size=1`) if expert memory is the bottleneck ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)).

## Remote-code compatibility

These checkpoints need `trust_remote_code=True` and call APIs that transformers v5 removed (`is_torch_fx_available`, `ROPE_INIT_FUNCTIONS['default']`). `apply_remote_code_compat_shims()` restores both, and the model-loading utilities call it automatically, so nothing needs vendoring. The same funnel runs the flash template patch ([Attention and packing](#attention-and-packing)).

Every Bailing/Ling class also ships the v4-era list form of `_tied_weights_keys`, which transformers 5 reads as a `{duplicate: source}` dict and which crashes `save_pretrained`. The shims convert it to `{}` (these checkpoints store `lm_head` untied). If a config declares `tie_word_embeddings: true` and carried the list, the loader refuses it rather than training the head untied.

`Ring-mini-linear-2.0` needs a different kind of shim. Its modeling file calls `DynamicLayer()` but only imports `Cache` and `DynamicCache`, so the bare global raises `NameError` on every cached forward (`generate`, and any check on a reloaded model that does not pass `use_cache=False`). Training keeps the cache off, so the break only shows up after a run finishes.

The API shims patch transformers, which does not help here because the name is never imported. This shim binds the class into the loaded module through `get_class_in_module`, the funnel every remote class passes through. It only binds names that are absent, so a file that defines its own is left alone.

A bare `from_pretrained` of it does not give a usable model either. transformers 5 re-materializes every non-persistent buffer as `torch.empty_like`, and the file's `_init_weights` overrides transformers' without calling `super()`, so the Lightning-Attention-2 decay `slope` and the rotary `inv_freq` are never computed. If those buffers land on zeroed pages, the logits are finite but RoPE rotates nothing. If the allocator reuses memory, the logits are all NaN, because `exp(cumsum(g))` overflows on the garbage slope.

Every Halo load path repairs both in `finalize_loaded_model()`. A plain `AutoModelForCausalLM` + `PeftModel` reload of a trained adapter has to call it as well.

Ling 3.0's `modeling_bailing_moe_v3` needs one more shim. The file copies HF's `eager_attention_forward` helper without the `ALL_ATTENTION_FUNCTIONS` dispatch, so setting `attn_implementation: sdpa` changes the mask format, but every MLA layer still materializes the `[B, H, S, S]` score plane and its fp32 softmax copy. On an 80k-token row with 16 heads, that is about 570 GiB (190 GiB in bf16 and 380 GiB for the fp32 copy), an instant OOM.

The SDPA dispatch shim is bound through the same funnel and wraps the module global with an SDPA route gated on the attention module's own config. With `sdpa`, it runs `F.scaled_dot_product_attention` (linear memory). Any other value, and any `output_attentions` call, keeps the file's own eager path. A file that already carries a real dispatch is left untouched.

The KDA layers use fla's Triton kernels, whose autotuners re-benchmark on shape-derived keys. The causal-conv1d key includes `ceil(tokens/1024)`, so a new row width makes that rank compile and benchmark every autotune config while its 7 peers wait in the next collective, at 100% utilization and the power draw of an idle process ([GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)).

Measured configs persist in the Triton disk cache, which `configure_training_run` anchors on `HF_HOME` (`TRITON_CACHE_DIR`), so the warm-up runs once per volume and the slow-step pattern appears only against a fresh cache. Fresh caches can pick differently, which changes bf16 rounding ([Docker](../infrastructure/docker.md#baked-in-environment-variables)).

On Blackwell, the KDA path shares the delta-rule state kernel, which fla autotunes only over its `num_warps=2` configs there, so the restriction also covers the direct `fla` import in Ling 3.0's remote code ([Qwen3.5 linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). On Hopper, Ring's Lightning Attention-2 backward passes fla's gated chunk backward a per-token gate and keeps its state in fp32. fla's TileLang kernel refuses that, so the backward runs on the same torch backend there ([Qwen3.5 linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). Rank 0 warns once at load that this backward runs in torch. Ring's config declares no layer types, so the load finds those layers by their decay `slope`. The layer groups cannot identify them, because Ling 3.0 declares the same groups and its KDA backward never calls that kernel.

## Router balancing

Bailing is aux-loss-free by design (`moe_router_enable_expert_bias: true`; Ling 3.0 also declares `topk_method: noaux_tc`). No modeling variant computes a load-balancing loss, and the config has no `router_aux_loss_coef`. The family's native mechanism is the gate's persistent `expert_bias` buffer, which is added to the sigmoid scores for selection only, so the combine weights stay unbiased.

`EPBailingMoELayer` passes that buffer to `BalancingBiasCallback`. Under `moe_balancing: bias_update` (or `auto`, which resolves there whenever the EP layer is applied), the callback applies the DeepSeek-V3 sign-updates to `expert_bias` itself. A loaded bias is already fp32 ([Router precision](#router-precision)), and enabling balancing upcasts the bf16 bias of a from-scratch build, so the add does not round the 1e-3 steps away.

The EP layer exposes it as a live property, so callback updates and the `router_balancing_biases.pt` resume-restore always reach the buffer the gate reads. The buffer is part of the checkpoint, so a gathered save exports the final bias and a served checkpoint routes on it.

Most EP layers adopt a native slot in the same way. The [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) table lists the per-family slots and the exceptions. The callback also logs the `moe/*` load metrics.

An explicit `aux_loss` warns and stays off (there is no aux term to enable). Without the EP layer (`use_grouped_gemm: false` at `expert_parallel_size: 1`), nothing counts expert loads, so `bias_update` raises at setup. Freezing the gate is the fallback there:

```yaml
freeze_layers_patterns:
  - "*.mlp.gate.weight"
```

## MTP tail

Ling-3.0-flash's remote class builds its tail (`model.layers.42.*`) as live decoder layers. At the release's `mtp_loss_scaling_factor: 0`, each forward still runs it, which costs one more MLA and MoE layer and a second `[T, V]` fp32 logits plane. No gradient reaches it, and every save re-exports it untrained. The load warns with its parameter count. Set `model_init_kwargs: {num_nextn_predict_layers: 0}` to build no tail, which leaves the main logits unchanged. To train the tail, set `model_init_kwargs: {mtp_loss_scaling_factor: <weight>}`, with `unfreeze_layers_patterns` for a frozen trunk.

The tail only trains under SFT, at `per_device_train_batch_size: 1`, and `per_device_eval_batch_size: 1` on a run that evaluates. The head flattens rows before its shift and also adds its term to `eval_loss`, so the trainer refuses a larger batch, Context Parallelism and a trainer with no labeled forward. Pipeline parallelism refuses a live tail. A checkpoint stores the tail under its release keys, and a resume keeps it and its weight. A bias balancing mode moves the tail's `expert_bias` even at weight 0, because it walks every gate. All of this was verified on tiny configs.

## Serving and weight sync

Only Ling 2.0 (`bailing_moe`) is servable and syncable on both pinned engines. vLLM 0.32.0 and SGLang 0.5.22 both register `BailingMoeV2ForCausalLM`, and gathered saves land in their per-expert expert loaders.

Ling 3.0 (`bailing_hybrid`) is registered on both pinned engines (`BailingMoeV3ForCausalLM`), but no online update into it has been validated end to end. Ring's checkpoints declare `BailingMoeLinearV2ForCausalLM`, while both engines register `BailingMoeV2_5ForCausalLM`, so the architecture strings do not match and the server cannot load the base model. Both clients list the two spellings in their `UNSERVABLE_MODEL_TYPES`, so RL weight sync is refused at trainer construction on either backend ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

The vLLM server needs `VLLM_TRUST_REMOTE_CODE=1` and the SGLang server `SGLANG_TRUST_REMOTE_CODE=1` (the repo ships its modeling code). The SGLang server also needs `SGLANG_TOOL_PARSER=hermes`, because `auto` disables the parser on this template ([Tool parsers on SGLang](../infrastructure/rollout-servers.md#tool-parsers-on-sglang)). `routing_replay` rows pass on Ling-mini-2.0 at EP=2 on both engines ([Coverage](../infrastructure/rollout-servers.md#coverage)).

The trainer holds the gate's `expert_bias` as a buffer and both engines hold it as a parameter, so the family spec declares it (`engine_loaded_buffers`) and every push forwards it. Otherwise, vLLM's reload would overwrite the served bias from fresh storage on the first update ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

## RL chat template

Ling 2.0 is an instruct model (Ring is the reasoning line). Its hub template pins `detailed thinking off` in the system
block and does not read `reasoning_effort`, and no other Ling template ([Configs](#configs)) states a level. Env-GRPO
pins `jinja-templates/ling/ling-reasoning-effort.jinja` with `force_chat_template: true` and serves the same file
([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). That file is `ling-native.jinja` with the
effort line added after the system text, which a model without reasoning still needs
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)). It has no `enable_thinking` switch.
`tests/cpu/config/test_ling_effort_template.py` checks that it matches the hub render apart from that line. The model
writes its calls as hermes JSON, which is the vLLM default. SGLang needs the parser named, as above.

## Configs

`examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml` trains `inclusionAI/Ling-mini-2.0` (16B, 256 experts) under EP=8 at 24K max length with `moe_balancing: bias_update`.

The shipped config pins Halo's own `jinja-templates/ling/ling-multiturn.jinja` with `force_chat_template: true`, since the hub templates drift across revisions and the training template must match the served one. `ling-instruct.jinja` is its single-turn sibling and raises on multi-turn data. `ling3-instruct.jinja` is the Ling 3.0 template. `ling-native.jinja` is the verbatim upstream `inclusionAI/Ling-mini-2.0` template (system messages and tools), for runs that need the exact hub render.

There is no shipped example config for Ling 3.0, so start from `ling-mini-2-ultrachat-ep.yaml` and apply the Ling-3.0 settings above. A gathered save of Ling-3.0-flash (about 122B) is about 245 GB, so check the target volume before launching.
