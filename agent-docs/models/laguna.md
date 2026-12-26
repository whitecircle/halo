# Laguna

Poolside's `LagunaForCausalLM` (`poolside/Laguna-S-2.1`, `poolside/Laguna-XS-2.1`) is a MoE with a sigmoid top-k router, fused 3D expert storage, and one shared expert on every token. Both released sizes route to 256 experts: **S** has 48 layers, hidden 3072 and top-10 at 1M positions, and **XS** has 40 layers, hidden 2048 and top-8 at 256K.

Transformers ships `transformers.models.laguna` natively, and the released checkpoints also load through `auto_map`, so you can use either implementation. The shipped configs set `trust_remote_code: true` with a pinned `model_revision` (the revisions the EP path was validated against). With it off, the same checkpoints load into the in-library classes, which compute the same forward. The EP layer claims both, by class name and by `model_type`, and Liger patches both ([Configs](#configs)).

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Pipeline parallelism cuts on whole four-layer `layer_types` periods ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)) and refuses `aux_loss` with a nonzero coefficient. The released checkpoints ship `0.0`.

## EP layer

`EPLagunaMoELayer` (`halo/distributed/expert_parallel/families/laguna.py`) subclasses GLM-4 MoE Lite's `EPGlm4MoELayer` and claims `LagunaSparseMoeBlock` (`model_type: laguna`). The two families share the whole contract (sigmoid routing, fused `gate_up_proj`/`down_proj` 3D storage, a shared expert on every token, and the per-expert hub checkpoint layout), so the gather and the sharded merge are inherited unchanged.

The layer adds the routing-knob opt-out, which gives the normalizing top-k default, and the floor-free top-k sum below. The key renames between hub and module are on the spec, and the served-bias warnings read `DROPPED_BALANCING_BIAS_MODEL_TYPES` from the vLLM client. Together with the GLM-4 behaviors the layer inherits, these decide a Laguna load:

- **Shared-expert attribute** (inherited). Both in-library blocks name it `shared_experts`, and `shared_expert` is the hub (and remote-code) spelling. The wrapper registers the submodule under whichever name its block actually used and records it in `_shared_expert_attr`.

    This is the name used for the export key in `replicated_named_params`, and `EPSharedExpertsMoELayerBase` reads the same attribute in its `forward`, so the shared leg runs for both.

- **Top-k weight normalization.** `LagunaTopKRouter.forward` divides the gathered sigmoid scores by their sum unconditionally, and `LagunaConfig` declares no `norm_topk_prob` at all (`modular_laguna` deletes the inherited field), so nothing on the in-library block, gate or config can supply it.

    `EPLagunaMoELayer` therefore opts the knob out (`_OPTIONAL_ROUTING_KNOBS`), which resolves it to the normalizing default. GLM-4 MoE Lite, whose gate and config both declare it, requires it and raises on an upstream rename. Skipping the division scales every token's routed output by the sum of its top-k scores (about 0.9-2.0x, data dependent) with no shape or dtype signal.

    The sum has no floor (`_TOPK_WEIGHT_NORM_EPS = 0.0`), as in the in-library router and both pinned remote revisions, so an all-zero top-k sum gives NaN, the same as upstream. An fp32 sigmoid reaches zero below a logit of about -88.

- **Where the routing knobs live.** In-library GLM-4 puts `routed_scaling_factor`, `num_group`, `topk_group` and `norm_topk_prob` on the router and leaves `n_routed_experts` and `n_group` on the config. The Laguna remote-code revisions put `norm_topk_prob` on the router and declare no groups.

    `EPGroupLimitedMoELayerBase._adopt_routing` resolves each knob from the block, then the gate, then the config, accepting both the `n_group` and `num_group` spellings. An explicit declaration always wins over the default. If no group knob is declared at all, group-limited selection degenerates to a plain top-k. Both families list exactly the knobs they lack in `_OPTIONAL_ROUTING_KNOBS`, and any other missing knob raises.

- **A missing router bias** (inherited). A checkpoint without `e_score_correction_bias` would leave it on meta under lazy loading, and the first routing matmul would fault. The EP layer therefore materializes it at zero, which is a no-op additive bias. The released Laguna checkpoints carry it.
- **Hub vs module key spelling.** Laguna is the only family whose spec declares `export_key_renames`: module `mlp.shared_experts.` is hub `mlp.shared_expert.`, and module `mlp.gate.e_score_correction_bias` is hub `mlp.experts.e_score_correction_bias`.

    Transformers declares both as `WeightRenaming` entries, which `from_pretrained` and the lazy loader apply on read. `LAGUNA.export_key_renames` mirrors them for the three save-side paths that bypass transformers: the gather, the RL weight sync and `merge_ep_shards.py`. Without them the export writes keys vLLM silently skips.

    The pairs apply only when the live name actually differs, so a remote-code revision already spelling `shared_expert` is untouched. See [Checkpoints](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp).

The rest of routing is unchanged. The EP layer takes the sigmoid of the logits, adds the correction bias (and any `moe_balancing: bias_update` bias) for selection only, and gates with the unbiased scores. `LagunaTopKRouter.forward` returns `(logits, weights, indices)`, but the EP layer keeps only the logits and recomputes the weights and indices itself, because the cached pair predates routing replay and balancing.

Gathered saves restore the hub layout `experts.{i}.{gate,up,down}_proj.weight` through the spec's `FUSED_SPLIT_PER_EXPERT` `ExpertLayout`.

The two families balance differently. `LagunaForCausalLM.forward` declares `output_router_logits`, so `moe_balancing: auto` resolves to `aux_loss`, while GLM-4 MoE Lite's does not, so it resolves to `bias_update` there. The released checkpoints set `router_aux_loss_coef: 0.0`, so that term stays off, with a warning, unless you set a coefficient through `model_init_kwargs`. The term is transformers' shared switch-style aux loss. It softmaxes the raw router logits and counts their top-k, so it balances the unbiased routing, not the selection `e_score_correction_bias` shifts.

The inherited `SUPPORTS_BIAS_BALANCING` still accepts an explicit `bias_update` ([Callbacks](../training-methods/callbacks.md#moe-balancing-modes)). Under it, the sign updates are applied to the gate's own `e_score_correction_bias` (the inherited native-slot adoption), so the trained bias is part of the checkpoint and a transformers reload routes on it.

vLLM 0.32.0 does not route on the bias. Its Laguna loader registers that tensor under a different internal name and silently drops the exported `mlp.experts.e_score_correction_bias` key, so the served copy never routes on the trained bias (by the loader's code, the served bias keeps its zero initialization). The balancing enable path warns about this at run start. The on-policy trainers warn at construction when a checkpoint has a nonzero bias, because the trainer routes on it and the engine does not, which leaves a systematic gap on every prompt. Set `routing_replay: rollout` to train through the engine's selection instead. Its passing rows are on Laguna-XS-2.1 ([Coverage](../infrastructure/rollout-servers.md#coverage)), and none has run on Laguna-S.

RL weight sync runs on vLLM only. SGLang 0.5.22's Laguna loader asserts every routed-expert tensor of every sparse layer in each `load_weights` call, which a chunked online update cannot satisfy, so `rollout_backend: sglang` is refused right after the script reads the config ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## RL chat template

Env-GRPO pins `jinja-templates/laguna/laguna-reasoning-effort.jinja` with `force_chat_template: true` and serves the
same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is Laguna-S-2.1's hub
template (XS-2.1's plus `preserve_thinking`, thinking on by default) with a line added to the system block after the
system text that states the episode's `reasoning_effort`, which the hub has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).
`tests/cpu/config/test_laguna_effort_template.py` checks it against both hub templates.

- Thinking is on unless you set `enable_thinking` to `false`, which opens the generation prompt and every assistant
  turn with a bare `</think>`, matching the hub
  ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)). XS-2.1's own template defaults to
  thinking off, but its model card serves it on.
- With thinking on, a turn renders `<think>`, its reasoning and `</think>`. A turn that carries no reasoning renders an
  empty block, or the bare `</think>` of a turn without thinking when `preserve_thinking` is `false`. The model card
  serves preserved thinking and warns that dropping reasoning can stop the model reasoning in later steps.
  `carry_reasoning` keeps that form. Whether a run that carries no reasoning does better with empty blocks or with
  `rollout_chat_template_kwargs: {preserve_thinking: false}` is unmeasured.
- Serve with `VLLM_REASONING_PARSER=poolside_v1` alongside the `poolside_v1` tool parser
  ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)). The reasoning parser splits a turn only when
  the request's template kwargs include `enable_thinking: true`, which vLLM derives from the request's
  `reasoning_effort`. If your run has no level, add
  `VLLM_EXTRA_ARGS="--default-chat-template-kwargs '{\"enable_thinking\": true}'"`, or the reasoning of every turn
  ends up in its content.

## Fused SwiGLU

Laguna's experts use a standard SwiGLU, so the base combine latch runs the fused Triton kernel whenever the resolved activation really is SiLU. The kernel and its gate are documented on the base class's page, [GLM-4 MoE Lite → Fused SwiGLU](glm4.md#fused-swiglu).

## Why CP and TP are unavailable

Both are gated by a registry, and Laguna is not in either one:

- **CP** needs a Ulysses attention wrapper. `LagunaAttention` is absent from `ULYSSES_ATTENTION_MAP`, the registered wrappers in `halo/distributed/context_parallel/families.py`, so CP, and therefore EP+CP, is rejected.
- **TP** on a MoE model takes the selective attention-only path (HF's `tp_plan="auto"` mis-shards expert weights), gated on `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). `LagunaAttention` is not listed, so there is nothing for the DTensor path to shard.

ETP is reachable, because the experts use the shared fused-GLU storage and `_init_fused_glu_params` handles `expert_tp_size > 1`. It is only verified on the tiny model, where pure ETP and EP+ETP train, save and resume (`tests/gpu/parallelism/ep/test_ep_preference_precompute_resume.py --family laguna --mode etp2` and `--mode ep2etp2`). The released checkpoints are not run under ETP.

## Configs

Two configs ship: `examples/sft/laguna/laguna-s-2.1-ultrachat-ep.yaml` (EP=8 on eight GPUs, 32 of the 256 experts per rank, packed 8,192-token rows) and `examples/sft/laguna/laguna-xs-2.1-ultrachat.yaml`. The S config fills the node with 8,192 tokens per micro-batch, 65,536 tokens per optimizer step, and trains without gradient checkpointing. A row holds about 114 GB of activations on top of about 75 GB of EP8 state, which fits a B300. This fit is computed, since this shape has not been run on the full-size model. For smaller GPUs, pass `--gradient_checkpointing=true`. For a four-GPU launch, pass `--expert_parallel_size=4`. There, `ep_size=4` is one dispatch group, but on 8 GPUs it is two racy 4-rank groups, which `ParallelismConfig` rejects at config time. Two more settings matter here:

- `attn_implementation: sdpa` is set because the pinned revision's modeling code never passes `sliding_window` to the attention function. A flash backend would run its sliding-window layers as full attention, while SDPA applies the sliding mask. The loader enforces this for remote code itself: with the label unset it takes SDPA with a warning, and a pinned flash label raises. SDPA is not a varlen backend, so the collator factory ([Collators](../data/collators.md)) rejects `padding_free` outright. Through the pinned remote code the model runs plain SDPA. The in-library classes (`trust_remote_code: false`) are built as `sdpa_flex_sliding`, FlexAttention on the sliding layers and on packed full layers ([Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa)).

    The configs use `packing: true`, which keeps documents isolated but materializes a dense mask over the flattened batch (side up to `per_device_train_batch_size * max_length`) instead of consuming `cu_seqlens`.

- `pad_token: "〈|PAD|〉"` and `eos_token: "〈|EOS|〉"` use the CJK angle brackets U+3008/U+3009 of Laguna's vocabulary. ASCII `<`/`>` silently adds new tokens instead of resolving the existing ones.

[Liger](../optimization/liger-kernels.md)'s `laguna` spec patches both implementations. It takes the in-library classes and, through `remote_classes`, the `LagunaRMSNorm`, `LagunaMLP` and `LagunaForCausalLM` of the pinned hub modeling file, which are the in-library classes verbatim. Under either load it covers RMSNorm, the fused SwiGLU on the dense and shared-expert MLPs, cross-entropy and an opt-in fused loss. RoPE stays eager on either path, because Laguna's full-attention layers rotate half the head and its sliding layers all of it through one shared function.

CPU parity coverage lives in `tests/cpu/parallelism/test_laguna_ep.py`, built against the real `transformers.models.laguna` block and covering both it and a remote-code-shaped one.
