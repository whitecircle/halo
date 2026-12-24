# Bailing MoE / Ling

`BailingMoeV2ForCausalLM` is Ant Group's MoE with standard softmax GQA attention (16 heads, 4 KV heads, head_dim 128) and one shared expert. Its sigmoid router picks the top-4 of 8 expert groups, then the top-8 of the 256 experts within them. Loaded from the `inclusionAI/*` repos under `trust_remote_code=True`.

Per-axis support: [Compatibility matrix](README.md#compatibility-matrix). CP covers Ling 2.0 only ([CP wrapper](#cp-wrapper)).

The shipped config trains `inclusionAI/Ling-mini-2.0` (`model_type: bailing_moe`). The sibling `inclusionAI/Ring-mini-linear-2.0` is a different architecture (`BailingMoeLinearV2ForCausalLM`, `model_type: bailing_moe_linear`) that swaps softmax attention for Lightning Attention-2. Both share the `BailingMoeV2SparseMoeBlock` the EP layer targets.

## Ling 3.0

`BailingMoeV3ForCausalLM` (`model_type: bailing_hybrid`) covers `inclusionAI/Ling-3.0-tiny` (7.9B, 128 experts) and `inclusionAI/Ling-3.0-flash` (about 122B, 512 experts).

The MoE block matches V2's (same per-expert `gate_proj`/`up_proj`/`down_proj` modules, same gate arithmetic: sigmoid, `expert_bias` on selection only, group-limited top-k, renormalization, `routed_scaling_factor`), so `EPBailingMoELayer` claims `BailingMoeV3SparseMoeBlock` too and everything above applies. The V3 block returns `(hidden, router_logits)` where V2 returns a tensor; its decoder layer tests the return for a tuple, so the EP layer's bare tensor is accepted.

Attention is what differs: layers alternate in groups of `layer_group_size`, with most layers `BailingMoeV3KimiDeltaAttention` (KDA linear attention through `fla`) and the rest `BailingMoeV3MultiLatentAttention` (MLA).

Neither layer type keeps a packed row's documents apart. The MLA layers build their mask from `attention_mask` alone, like Ling 2.0's SDPA path, and the KDA op's `cu_seqlens` kwarg is unreachable: the model forward passes its layers no extra kwargs ([Document isolation](../data/collators.md#document-isolation-under-packing)).

Transformers also ships a native `bailing_hybrid` class, which `trust_remote_code: false` loads where the checkpoint's config validates (Ling-3.0-flash does; Ling-3.0-tiny's `kda_lower_bound: -5` raises `StrictDataclassFieldValidationError`). It builds `BailingHybridMoE`, which no EP layer claims, so an EP group on it is refused at load (`reject_ep_without_family`) and Liger warns that nothing is patched: train Ling 3.0 under `trust_remote_code: true`.

Four consequences for a training config:

- Pin `attn_implementation: sdpa`. The modeling file declares only the v4-era `_supports_flash_attn_2`, which transformers v5 ignores in favor of `_supports_flash_attn`, and carries no flash attention class for the [template patch](#attention-and-packing) to route, so an auto-selected flash label (FA4 on Blackwell, FA3 on Hopper) is refused at model build. The KDA layers run their own `fla` kernels either way.
- Set `packing: false`. Packing off a varlen backend is refused for the whole family ([Attention and packing](#attention-and-packing)), and `padding_free` needs a flash label, so Ling 3.0 trains on padded batches.
- `fp32_non_ep_params: true` keeps the KDA state in fp32 (optional). The modeling file declares `A_log` and `dt_bias` in fp32; without the flag the loaders cast them to the run dtype with every other parameter ([Load precision](README.md#load-precision)). With it they train, with the other non-expert parameters, as fp32 masters from their stored fp32 values (compute stays bf16).

    At `expert_parallel_size: 1` pair it with `fsdp_shard_ep1_experts: false`: the upcast skips every EP-layer parameter, so FSDP-managed replicated experts would sit bf16 inside the same fp32 shard group. The loader refuses the combination when it reads the model's `config.json` (`reject_unsupported_model`), before any weight loads. Above ep1 the knob has no effect; the experts are FSDP-ignored anyway.

- Override `rope_scaling`. The config ships `rope_scaling: null`, which transformers v5 normalizes into a dict carrying no `"factor"`; the MLA layers then read `config.rope_scaling["factor"]` and raise `KeyError`. Pass the minimal replacement and nothing more:

    ```yaml
    model_init_kwargs:
      rope_scaling: {rope_type: default, factor: 1.0, mscale_all_dim: 0}
    ```

    The v5 setter stores this dict verbatim in `rope_parameters`, so adding `rope_theta` or `partial_rotary_factor` to it overrides what the rotary module sets for itself and halves the rotary dimension. The minimal form reproduces stock frequencies exactly, and `mscale_all_dim: 0` keeps `factor` unused.

`expert_swiglu_limit_list` / `share_expert_swiglu_limit_list` appear in the Ling-3.0-flash config but are read nowhere in the shipped modeling code, so no clamp is applied and the wrapper stays equivalent. Both repos need `model_revision` pinned, because these workarounds depend on the remote code's exact internals.

## Attention and packing

Ling 2.0's and Ring's modeling files are built on transformers v4's Llama flash template: an `ATTENTION_CLASSES` table keyed by label, a flash class that calls its own mask-only `_flash_attention_forward`, the v4 support flag, and a model that hands the layers a 2D padding mask only when its label is `flash_attention_2`. Unpatched, every v5 flash label is refused at build, and the one the file knows runs a packed row as a single causal sequence.

`patch_remote_llama_flash_template` (`halo/models/attention/remote_flash_attention.py`) runs on every remote modeling module the [remote-class funnel](#remote-code-compatibility) loads and patches any file whose flash call has the template's exact signature:

- the table maps `flash_attention_2/3/4` to the flash class, which keeps its name (the [CP wrapper](#cp-wrapper) claims it by name) and its weights;
- the classes declaring `_supports_flash_attn_2` declare `_supports_flash_attn`, and the model's mask switch holds for every flash label;
- the flash call runs through transformers' flash dispatch with the attention forward's `position_ids`, so a packed row's documents become varlen sequences on FA4 (Blackwell) and FA3 (Hopper). The model forward passes its layers no varlen set (the packing collator's is dropped), so the patch derives it from those `position_ids` once per step, one host copy kept for every layer and for their checkpoint recompute (`TensorMemo`, `halo/models/attention/tensor_memo.py`), where transformers would test and re-derive it in every layer.

The file's SDPA and eager paths build their causal mask from `attention_mask` alone and never read `position_ids`, so a packed row attends across its documents there; Ling 3.0's MLA layers do the same. The family spec declares it (`dense_packing_leaks`), so packing on those backends is refused at collator selection for Ling 2.0, Ring and Ling 3.0, as for GPT-OSS ([Document isolation](../data/collators.md#document-isolation-under-packing)). The shipped config leaves `attn_implementation` unset and packs on the auto-selected flash kernel. Ring's Lightning-Attention-2 layers carry state across packed documents on every backend, so packing Ring is refused on flash too unless the run sets `allow_cross_document_linear_attention: true` ([Document isolation](../data/collators.md#document-isolation-under-packing)).

## EP layer

`EPBailingMoELayer` (`halo/distributed/expert_parallel/families/bailing.py`) replaces `BailingMoeV2SparseMoeBlock`.

- Routing: `BailingMoeV2Gate`, sigmoid scoring, group-limited top-k, expert bias, normalization, all in fp32 on the stock block too ([Router precision](#router-precision)).
- Routed experts: per-expert `BailingMoeV2MLP` modules stacked into 3D tensors at init and transposed to matmul convention (`gate_proj [E, H, M]`, `up_proj [E, H, M]`, `down_proj [E, M, H]`). Compute via 3-call Grouped GEMM.
- Shared experts: replicated per rank and added after DeepEP combine (dispatch overlap is the opt-in `HALO_EP_SHARED_OVERLAP` side stream).
- Checkpoint round-trip: the lazy loader materializes only this rank's expert range and `_adopt_expert_params` stacks it into a 3D slice. On save, the family's `SEPARATE_GLU` expert layout gathers, transposes back to `F.linear` convention, and re-splits to per-expert `experts.{i}.{gate,up,down}_proj.weight`.

## Router precision

The modeling file casts the gate's matmul to fp32 and the releases store `gate.expert_bias` in fp32, but the file protects neither, so `patch_remote_bailing_router` (`halo/models/families/bailing.py`) does, through the [remote-class funnel](#remote-code-compatibility):

- It declares the bias in transformers' `_keep_in_fp32_modules_strict`. Every load, frozen and quantized ones included, then holds it in fp32 ([Load precision](README.md#load-precision)), and saves and resumes keep it. A checkpoint that stores it in bf16 loads it upcast. Rounded to bf16, the bias picks another top-8 set for up to 1.2% of random inputs on Ling-3.0-tiny and up to 8.2% on Ring-mini-linear-2.0, and for none on Ling-mini-2.0 (three layers each).
- It runs the gate with autocast off, as the EP layer does. A QLoRA forward's bf16 autocast would take the matmul and the scores to bf16 and pick another set for 8 to 43% of random inputs on the same layers.

## CP wrapper

`BailingMoeV2UlyssesAttention` (`halo/distributed/context_parallel/families.py`) wraps Ling 2.0's attention. The math is plain softmax GQA; what the wrapper carries is the family's spellings: a fused `query_key_value` projection split into Q/K/V, an output projection named `dense`, Q/K RMSNorm applied before a partial rotary, and a softmax scale the module never stores because its own forward computes it inline.

All three eager/sdpa/flash subclasses are claimed: they hold the same weights, and CP replaces the forward either way.

The wrapper sets `REQUIRES_FLASH_ATTN_LABEL = False`: CP calls the flash kernel itself, so the run's label (the auto-selected flash one, or `sdpa`) describes a path CP has replaced; every other family keeps the check. `context_parallel_size` is at most 4 on Ling-mini-2.0, since `cp_size` must divide its 4 KV heads.

`Ring-mini-linear-2.0` is rejected, not wrapped: its file reuses Ling 2.0's full-attention class names. Validation matches `BailingMoeV2LinearAttention` by name, so CP never wraps the few full-attention layers while the Lightning-Attention-2 recurrence scans each rank's shard in isolation. Ling 3.0 is likewise unavailable, because its KDA layers are a linear recurrence and its MLA layers carry no wrapper.

## Why TP doesn't work

No Bailing attention class is registered for TP (`TP_SHARDABLE_ATTENTION_CLASSES`, `halo/distributed/tensor_parallel/parallelize_attention.py`), so TP does not patch Bailing attention. The gap is a missing DTensor plan, not an architectural blocker, since the shipped model is standard softmax GQA.

## ETP

`EPBailingMoELayer._adopt_expert_params` stacks the per-expert modules through `_store_separate_glu_params`, which at `expert_tp_size > 1` slices `gate_proj` / `up_proj` along the intermediate dim `M` and `down_proj` to match; the shared expert stays replicated. Use pure ETP (`ep_size=1`) when expert memory is the bottleneck. See [ETP](../parallelism/expert-tensor-parallelism.md#limitations).

## Remote-code compatibility

These checkpoints need `trust_remote_code=True` and call transformers-v5-removed APIs (`is_torch_fx_available`, `ROPE_INIT_FUNCTIONS['default']`). `apply_remote_code_compat_shims()` restores both and the model-loading utilities call it automatically; no vendoring required. The same funnel runs the flash template patch ([Attention and packing](#attention-and-packing)).

Every Bailing/Ling class also ships the v4-era list form of `_tied_weights_keys`, which transformers 5 reads as a `{duplicate: source}` dict and which crashes `save_pretrained` outright. The shims convert it to `{}` (these checkpoints store `lm_head` untied), and the loader refuses a config declaring `tie_word_embeddings: true` that carried the list, rather than training the head untied.

`Ring-mini-linear-2.0` needs a shim of a different kind: its modeling file calls `DynamicLayer()` but imports only `Cache` and `DynamicCache`, so the bare global raises `NameError` on every cached forward (`generate`, and any check on a reloaded model that does not pass `use_cache=False`). Training keeps the cache off, so the break appears only after a run finishes.

The API shims patch transformers, which cannot work here (the name is never imported); this one binds the class into the loaded module through `get_class_in_module`, the funnel every remote class passes. Absent names only: a file defining its own is untouched.

A bare `from_pretrained` of it is not a usable model either: transformers 5 re-materializes every non-persistent buffer as `torch.empty_like`, and the file's `_init_weights` overrides transformers' without `super()`, so the Lightning-Attention-2 decay `slope` and the rotary `inv_freq` are never computed. Zeroed pages give finite logits from a model whose RoPE is dead; a reused allocator gives all-NaN logits, `exp(cumsum(g))` overflowing on the garbage slope.

Every Halo load path repairs both in `finalize_loaded_model()`. A plain `AutoModelForCausalLM` + `PeftModel` reload of a trained adapter has to call it as well.

Ling 3.0's `modeling_bailing_moe_v3` needs one more: the file copies HF's `eager_attention_forward` helper without the `ALL_ATTENTION_FUNCTIONS` dispatch, so `attn_implementation: sdpa` changes the mask format while every MLA layer still materializes the `[B, H, S, S]` score plane plus its fp32 softmax copy. On an 80k-token row at 16 heads that is about 570 GiB (190 GiB in bf16, 380 GiB for the fp32 copy), an instant OOM.

The SDPA dispatch shim (bound through the same funnel) wraps the module global with an SDPA route gated on the attention module's own config: `sdpa` runs `F.scaled_dot_product_attention` (linear memory), anything else, including any `output_attentions` call, keeps the file's own eager, and a file carrying a real dispatch is untouched.

The KDA layers run fla's Triton kernels, whose autotuners re-benchmark on shape-derived keys. The causal-conv1d key includes `ceil(tokens/1024)`, so a fresh row width makes that rank compile and benchmark every autotune config while its 7 peers spin in the next collective at 100% utilization and the power of an idle process ([GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)).

Measured configs persist in the Triton disk cache, which `configure_training_run` anchors on `HF_HOME` (`TRITON_CACHE_DIR`), so the warm-up is paid once per volume and the slow-step pattern appears only against a fresh cache. Fresh caches can pick differently, which changes bf16 rounding ([Docker](../infrastructure/docker.md#baked-in-environment-variables)).

On Blackwell the KDA path shares the delta-rule state kernel, which fla autotunes only over its `num_warps=2` configs there, so the restriction also covers the Ling 3.0 remote code's direct `fla` import ([Qwen3.5 linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). On Hopper, Ring's Lightning Attention-2 backward hands fla's gated chunk backward a per-token gate and keeps its state in fp32, which fla's TileLang kernel refuses, so it runs on the same torch backend there ([Qwen3.5 linear attention](qwen3_5.md#linear-attention-qwen3_5moegateddeltanet)). Rank 0 warns once at load that this backward runs in torch. Ring's config declares no layer types, so the load finds those layers by their decay `slope`: Ling 3.0 declares the same layer groups, and its KDA backward never calls that kernel.

## Router balancing

Bailing is aux-loss-free by design (`moe_router_enable_expert_bias: true`; Ling 3.0 also declares `topk_method: noaux_tc`): no modeling variant computes a load-balancing loss and the config carries no `router_aux_loss_coef`. The family's native mechanism is the gate's persistent `expert_bias` buffer, added to the sigmoid scores for selection only, while combine weights stay unbiased.

`EPBailingMoELayer` hands that buffer to `BalancingBiasCallback`. Under `moe_balancing: bias_update`, or `auto`, which resolves there whenever the EP layer is applied, the DeepSeek-V3 sign-updates land in `expert_bias` itself. A loaded bias is fp32 ([Router precision](#router-precision)), and enabling balancing upcasts the bf16 one of a from-scratch build, so the 1e-3 steps survive the add.

The EP layer exposes it as a live property, so callback updates and the `router_balancing_biases.pt` resume-restore always reach the buffer the gate reads. Because the buffer is part of the checkpoint, a gathered save exports the final bias and a served checkpoint routes on it.

Most EP layers adopt a native slot the same way; the per-family slots and the exceptions are in the [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) table. `moe/*` load metrics come with the callback.

An explicit `aux_loss` warns and stays off (there is no aux term to enable). Without the EP layer (`use_grouped_gemm: false` at `expert_parallel_size: 1`), nothing counts expert loads, so `bias_update` raises at setup; freezing the gate is the fallback mitigation there:

```yaml
freeze_layers_patterns:
  - "*.mlp.gate.weight"
```

## MTP tail

Ling-3.0-flash's remote class builds its tail (`model.layers.42.*`) as live decoder layers. At the release's `mtp_loss_scaling_factor: 0` each forward runs it (one more MLA + MoE layer and a second `[T, V]` fp32 logits plane), no gradient reaches it, and every save re-exports it untrained; the load warns with its parameter count. `model_init_kwargs: {num_nextn_predict_layers: 0}` builds none and leaves the main logits unchanged. `model_init_kwargs: {mtp_loss_scaling_factor: <weight>}` trains it, with `unfreeze_layers_patterns` for a frozen trunk. Training it is SFT only, at `per_device_train_batch_size: 1`, and `per_device_eval_batch_size: 1` on a run that evaluates. The head flattens rows before its shift and adds its term to `eval_loss` too, so the trainer refuses a larger batch, Context Parallelism and a trainer with no labeled forward. Pipeline parallelism refuses a live tail. A checkpoint carries the tail under its release keys and a resume keeps it and its weight. A bias balancing mode moves the tail's `expert_bias` even at weight 0, as it walks every gate. Verified on tiny configs.

## Serving and weight sync

Only Ling 2.0 (`bailing_moe`) is servable and syncable on both pinned engines: vLLM 0.32.0 registers `BailingMoeV2ForCausalLM`, SGLang 0.5.22 the same spelling, and gathered saves land in their per-expert expert loaders.

Ling 3.0 (`bailing_hybrid`) is registered on both pinned engines (`BailingMoeV3ForCausalLM`), but no online update into it has been validated end to end. Ring's checkpoints declare `BailingMoeLinearV2ForCausalLM` where both engines register `BailingMoeV2_5ForCausalLM`, an architecture-string mismatch, so the server cannot load the base model. Both clients list the two spellings in their `UNSERVABLE_MODEL_TYPES`, so RL weight sync is refused at trainer construction on either backend ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

The vLLM server needs `VLLM_TRUST_REMOTE_CODE=1` and the SGLang server `SGLANG_TRUST_REMOTE_CODE=1` (the repo ships its modeling code). The SGLang server also needs `SGLANG_TOOL_PARSER=hermes`: `auto` disables the parser on this template ([Tool parsers on SGLang](../infrastructure/rollout-servers.md#tool-parsers-on-sglang)). `routing_replay` rows pass on Ling-mini-2.0 at EP=2 on both engines ([Coverage](../infrastructure/rollout-servers.md#coverage)).

The trainer holds the gate's `expert_bias` as a buffer and both engines hold it as a parameter, so the family spec declares it (`engine_loaded_buffers`) and every push forwards it. vLLM's reload would otherwise rewrite the served bias from fresh storage on the first update ([Partly loaded layers](../infrastructure/rollout-servers.md#partly-loaded-layers)).

## RL chat template

Ling 2.0 is an instruct model: its hub template pins `detailed thinking off` in the system block (Ring is the reasoning
line) and reads no `reasoning_effort`, and no other Ling template ([Configs](#configs)) states a level. Env-GRPO pins
`jinja-templates/ling/ling-reasoning-effort.jinja` with `force_chat_template: true` and serves the same file
([Chat template](../training-methods/async-grpo/episodes.md#chat-template)): `ling-native.jinja` plus the effort line
after the system text, which a model without reasoning still needs, and no `enable_thinking` switch
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).
`tests/cpu/config/test_ling_effort_template.py` holds it to the hub render apart from that line. Its calls are hermes
JSON, the vLLM default; SGLang needs the parser named, as above.

## Configs

`inclusionAI/Ling-mini-2.0` (16B, 256 experts) trains under EP=8 at 24K max length with `moe_balancing: bias_update`: `examples/sft/bailing/ling-mini-2-ultrachat-ep.yaml`.

The shipped config pins Halo's own `jinja-templates/ling/ling-multiturn.jinja` with `force_chat_template: true`, because the hub templates drift across revisions and the training template must match the served one. `ling-instruct.jinja` is its single-turn sibling and raises on multi-turn data; `ling3-instruct.jinja` is the Ling 3.0 template. `ling-native.jinja` is the verbatim upstream `inclusionAI/Ling-mini-2.0` template (system messages + tools) for runs that need the exact hub render.

Ling 3.0 has no shipped example config: start from `ling-mini-2-ultrachat-ep.yaml` and apply the Ling-3.0 settings above. A gathered save of Ling-3.0-flash (about 122B) is about 245 GB; check the target volume before launching.
