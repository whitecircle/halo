# Laguna

Poolside's `LagunaForCausalLM` (`poolside/Laguna-S-2.1`, `poolside/Laguna-XS-2.1`) is a MoE with a sigmoid top-k router, fused 3D expert storage, and one shared expert on every token. Both released sizes route to 256 experts: **S** has 48 layers, hidden 3072 and top-10 at 1M positions, and **XS** has 40 layers, hidden 2048 and top-8 at 256K.

Transformers ships `transformers.models.laguna` natively, and the released checkpoints also load through `auto_map`, so you can use either implementation. The shipped configs set `trust_remote_code: true` with a pinned `model_revision` (the revisions the EP path was validated against). With it off, the same checkpoints load into the in-library classes, which compute the same forward. The EP layer claims both, by class name and by `model_type`, and Liger patches both ([Configs](#configs)).

The [compatibility matrix](README.md#compatibility-matrix) shows the per-axis support. Pipeline parallelism splits on whole four-layer `layer_types` periods ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)) and refuses `aux_loss` with a nonzero coefficient. The released checkpoints ship `0.0`.

## EP layer

`EPLagunaMoELayer` (`halo/distributed/expert_parallel/families/laguna.py`) is a subclass of `EPGlm4MoELayer`, from GLM-4 MoE Lite's family, and it claims `LagunaSparseMoeBlock` (`model_type: laguna`).

The two families share the whole contract, so the gather and the sharded merge are inherited unchanged. They both use sigmoid routing, store `gate_up_proj` and `down_proj` as fused 3D tensors, run a shared expert on every token and use the per-expert hub checkpoint layout.

This layer is responsible for the opt-out of the routing knobs, which gives you the default normalizing top-k, and for the floor-free top-k sum below. The key renames between the hub and the module are on the spec, and the warnings about the served bias read `DROPPED_BALANCING_BIAS_MODEL_TYPES` from the vLLM client.

Together with the GLM-4 behaviors that this layer inherits, this is what determines how a Laguna model is loaded:

- **Shared-expert attribute** (inherited). Both of the in-library blocks call the submodule `shared_experts`, but the hub and the remote code call it `shared_expert`. The wrapper registers the submodule using the name that its block actually uses, and records the name in `_shared_expert_attr`.

    The same name is the export key used in `replicated_named_params`, and `EPSharedExpertsMoELayerBase` checks for this same attribute in its `forward`, so the shared leg runs for both.

- **Top-k weight normalization.** Nothing on the in-library block, gate or config can supply `norm_topk_prob`. `LagunaTopKRouter.forward` divides the gathered sigmoid scores by their sum unconditionally, and `LagunaConfig` does not declare the field at all, because `modular_laguna` deletes the inherited one.

    `EPLagunaMoELayer` therefore opts this knob out in `_OPTIONAL_ROUTING_KNOBS`, so it resolves to the normalizing default. GLM-4 MoE Lite, whose gate and config both declare the knob, requires it and raises if it is ever renamed upstream. Skipping the division would scale every token's routed output by the sum of its top-k scores (about 0.9-2.0x, data dependent), with no shape or dtype signal.

    The sum has no floor (`_TOPK_WEIGHT_NORM_EPS = 0.0`), as in the in-library router and both pinned remote revisions, so an all-zero top-k sum gives NaN, the same as upstream. An fp32 sigmoid goes to zero below a logit of about -88.

- **Where the routing knobs live.** In-library GLM-4 puts `routed_scaling_factor`, `num_group`, `topk_group` and `norm_topk_prob` on the router and leaves `n_routed_experts` and `n_group` on the config. The Laguna remote-code revisions put `norm_topk_prob` on the router and declare no groups.

    `EPGroupLimitedMoELayerBase._adopt_routing` checks for a knob in three places, in this order: the block, the gate and the config. It accepts both `n_group` and `num_group`.

    For each knob, an explicit declaration always takes precedence over the default. If no group knob is declared at all, group-limited selection degenerates to a plain top-k.

    If a knob is missing, an error is raised, unless the family has listed the knob in `_OPTIONAL_ROUTING_KNOBS`. Both families list exactly the knobs that they don't have.

- **A missing router bias** (inherited). If a checkpoint does not have `e_score_correction_bias`, lazy loading would leave it on the meta device and the first routing matmul would fault. The EP layer therefore materializes it at zero, which is a no-op additive bias. The released Laguna checkpoints do have it.
- **Hub vs module key spelling.** Laguna is the only family that declares `export_key_renames` in its spec. The module key `mlp.shared_experts.` is `mlp.shared_expert.` on the hub, and the module key `mlp.gate.e_score_correction_bias` is `mlp.experts.e_score_correction_bias` on the hub.

    Transformers declares both renames as `WeightRenaming` entries, so they are applied on read by `from_pretrained` and the lazy loader. `LAGUNA.export_key_renames` mirrors the same two pairs for the three save paths that bypass transformers: the gather, the RL weight sync and `merge_ep_shards.py`. Without them the export writes keys vLLM silently skips.

    The renames are only applied if the live name is different, so if a remote-code revision already uses the name `shared_expert`, it is left as is. See [Checkpoints](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp).

Everything else about routing is the same. The EP layer applies the sigmoid to the logits, adds the correction bias (and any `moe_balancing: bias_update` bias) for selection only, and uses the unbiased scores for the gating. `LagunaTopKRouter.forward` returns `(logits, weights, indices)` but the EP layer only uses the logits and computes the weights and indices itself, since the ones it would get from the router are cached and predate routing replay and balancing.

For gathered saves, the spec's `FUSED_SPLIT_PER_EXPERT` `ExpertLayout` restores the hub format, which is `experts.{i}.{gate,up,down}_proj.weight`.

The two families are balanced differently. `LagunaForCausalLM.forward` declares `output_router_logits`, so `moe_balancing: auto` resolves to `aux_loss`, and GLM-4 MoE Lite's forward does not, so it resolves to `bias_update` there. The released checkpoints have `router_aux_loss_coef: 0.0`, which means that the term is off, with a warning, unless you set a coefficient through `model_init_kwargs`. That term is the shared switch-style aux loss from transformers. It takes a softmax over the raw router logits and counts their top-k, so it balances the routing before the bias is added, not the selection that `e_score_correction_bias` shifts.

You can still set `bias_update` explicitly ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)), because the layer inherits `SUPPORTS_BIAS_BALANCING`. The sign updates then go to the gate's own `e_score_correction_bias` (the inherited native-slot adoption). This way the trained bias is part of the checkpoint and a transformers reload routes on it.

A copy served by vLLM 0.32.0 never routes on the trained bias. In vLLM's Laguna loader the tensor is registered under a different internal name and the exported `mlp.experts.e_score_correction_bias` key is silently dropped. By the loader's code the served bias keeps its zero initialization. The balancing enable path warns about this at run start.

If a checkpoint has a non-zero bias, the trainer routes on it and the engine does not, which leaves a systematic gap on every prompt. The on-policy trainers warn about this at construction. To train through the engine's selection instead, set `routing_replay: rollout`. Its passing rows are on Laguna-XS-2.1 ([Coverage](../infrastructure/rollout-servers.md#coverage)), and none has run on Laguna-S.

Weight syncing for RL only runs on vLLM. SGLang 0.5.22's Laguna loader asserts that every routed expert tensor in every sparse layer is present in each `load_weights` call. An online update that is done in chunks cannot satisfy this, so `rollout_backend: sglang` is refused right after the script reads the config ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## RL chat template

Env-GRPO uses `jinja-templates/laguna/laguna-reasoning-effort.jinja`, pinned with `force_chat_template: true`,
and the same file is served ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is
Laguna-S-2.1's hub template, which is XS-2.1's plus `preserve_thinking`, with thinking on by default. The hub
has no variable for the episode's `reasoning_effort`, so the file adds a line that states it to the system
block, right after the system text
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).
`tests/cpu/config/test_laguna_effort_template.py` checks this template against both hub templates.

- Thinking is on by default. You can turn it off by setting `enable_thinking` to `false`, in which case the
  generation prompt and every assistant turn open with a bare `</think>`, as on the hub
  ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). XS-2.1's own template defaults
  to thinking off, but its model card serves it on.
- When thinking is on, a turn is rendered as `<think>`, its reasoning and `</think>`. A turn that has no
  reasoning is rendered with an empty block or, if `preserve_thinking` is `false`, with the bare `</think>` of
  a turn without thinking. The model card serves with preserved thinking, and warns that dropping reasoning
  can stop the model reasoning in later steps. `carry_reasoning` keeps that form. It is not measured whether a
  run that does not carry reasoning does better with empty blocks or with
  `rollout_chat_template_kwargs: {preserve_thinking: false}`.
- Serve with `VLLM_REASONING_PARSER=poolside_v1`, in addition to the `poolside_v1` tool parser
  ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)). The reasoning parser only splits a
  turn when the request's template kwargs include `enable_thinking: true`. vLLM derives this from the
  request's `reasoning_effort`. If your run has no level, add
  `VLLM_EXTRA_ARGS="--default-chat-template-kwargs '{\"enable_thinking\": true}'"`, or the reasoning of every
  turn ends up in its content.

## Fused SwiGLU

Laguna's experts use a standard SwiGLU, so the base combine latch runs the fused Triton kernel whenever the resolved activation really is SiLU. The kernel and its gate are documented on the base class's page, [GLM-4 MoE Lite → Fused SwiGLU](glm4.md#fused-swiglu).

## Why CP and TP are unavailable

Both are gated by a registry, and Laguna is not in either one:

- **CP** needs a Ulysses attention wrapper. `LagunaAttention` is absent from `ULYSSES_ATTENTION_MAP`, the registered wrappers in `halo/distributed/context_parallel/families.py`, so CP, and therefore EP+CP, is rejected.
- **TP** on a MoE model takes the selective attention-only path (HF's `tp_plan="auto"` mis-shards expert weights), gated on `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). `LagunaAttention` is not listed, so there is nothing for the DTensor path to shard.

ETP is reachable, because the experts use the shared fused-GLU storage and `_init_fused_glu_params` handles `expert_tp_size > 1`. The released checkpoints are not run under ETP, so it is only verified on the tiny model. There, pure ETP and EP+ETP both train, save and resume, which is tested in `tests/gpu/parallelism/ep/test_ep_preference_precompute_resume.py --family laguna --mode etp2` and `--mode ep2etp2`.

## Configs

Two configs are provided: `examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml`, which uses EP=8 on eight GPUs, 32 of the 256 experts per rank, and packs rows of 8,192 tokens, and `examples/sft/laguna/laguna-xs-2.1-ultrachat.yaml`.

The S config uses 8,192 tokens per micro-batch to fill the node, 65,536 tokens per optimizer step, and no gradient checkpointing. A row holds about 114 GB of activations on top of about 75 GB of EP8 state, which fits a B300. This fit is computed, because the shape has not been run on the full-size model. For smaller GPUs, pass `--gradient_checkpointing=true`. For a four-GPU launch, pass `--expert_parallel_size=4`. With `ep_size=4`, there is one dispatch group on four GPUs, but two racy 4-rank groups on eight GPUs, and `ParallelismConfig` rejects those at config time.

Two other settings matter here:

- `attn_implementation: sdpa` is set because the pinned revision of the modeling code never passes `sliding_window` to the attention function. A flash backend would run the sliding-window layers as full attention, while SDPA applies the sliding mask. The loader enforces this for remote code itself: with the label unset, it takes SDPA with a warning, and a pinned flash label raises. SDPA is not a varlen backend, so the collator factory ([Collators](../data/collators.md)) rejects `padding_free` outright. Through the pinned remote code, the model runs plain SDPA. The in-library classes (`trust_remote_code: false`) are built as `sdpa_flex_sliding`, FlexAttention on the sliding layers and on packed full layers ([Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa)).

    The configs set `packing: true`. This keeps documents isolated, but instead of consuming `cu_seqlens` it materializes a dense mask over the flattened batch, with a side up to `per_device_train_batch_size * max_length`.

- Laguna's vocabulary uses the CJK angle brackets U+3008 and U+3009, so they are also in `pad_token: "〈|PAD|〉"` and `eos_token: "〈|EOS|〉"`. If you use ASCII `<` or `>`, new tokens are silently added instead of the existing ones being resolved.

The `laguna` spec in [Liger](../optimization/liger-kernels.md) patches both implementations. It takes the in-library classes, and through `remote_classes` it also takes `LagunaRMSNorm`, `LagunaMLP` and `LagunaForCausalLM` from the pinned hub modeling file. Those are identical to the in-library classes.

You get the RMSNorm, the fused SwiGLU on the dense and shared-expert MLPs, the cross-entropy and an opt-in fused loss with either of these load paths. RoPE stays eager on both, because the full-attention and sliding layers of Laguna rotate half and all of the head respectively, and they share one function.

The CPU parity coverage is in `tests/cpu/parallelism/test_laguna_ep.py`. It is built against the real `transformers.models.laguna` block, and it also covers a block that is shaped like the remote code.
