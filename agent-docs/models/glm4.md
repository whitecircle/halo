# GLM-4 MoE Lite

`Glm4MoeLiteForCausalLM` is a MoE with sigmoid routing over group-limited top-k, shared experts, and LoRA-style attention compression (`q_a_proj` / `q_b_proj` and `kv_a_proj_with_mqa` / `kv_b_proj`).

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Pipeline parallelism splits it at any layer offset ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

Its MLA-style attention is 256 wide in the query and key (192 + 64) and in the value. It never runs FA4 on Blackwell, including under `full_determinism` and Context Parallelism, because the resolver keeps latent attention at that width on FA2 as a precaution ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). Hopper runs it on FA3.

## EP layer

`EPGlm4MoELayer` (`halo/distributed/expert_parallel/families/glm4.py`) replaces `Glm4MoeLiteMoE`. Laguna shares the shape and subclasses this EP layer ([Laguna](laguna.md)).

- `route_tokens_to_experts()` does the routing, before the DeepEP dispatch. It is a sigmoid, followed by a group mask and then top-k: `topk_group` decides which expert groups are eligible, and `top_k` then picks 4 experts across them.
- Routed experts are `Glm4MoeLiteExperts`, which have fused `gate_up_proj` and `down_proj` as 3D tensors.
- The shared experts are `Glm4MoeLiteMLP`. They are replicated on each rank and added after the DeepEP combine.
- SwiGLU is the activation, applied to the split fused gate_up. Grouped GEMM is used on SM90+.

## Fused SwiGLU

Every base compute path, including the ETP-sharded one, combines the two halves of the GLU through one seam, the `_fused_glu_mul` latch. When this is a Triton `GluCombine` kernel, it fuses the activation and the multiply. The packed `[gate | up]` path calls it as `GluCombine.packed`, and the split-halves path calls `_glu_combine`.

All of the families with gated experts use this seam, except GPT-OSS. `moe_backend: mok` doesn't use it either, because its megakernels run the combine themselves. Inkling 2 uses the seam by binding its eager softcapped-SwiGLU forward to it.

What `_resolve_activation` latches by default is the result of `resolve_fused_glu_mul` (`halo/kernels/fused_glu.py`) for the resolved activation. That is `GluCombine.silu()` for a SiLU gate, `GluCombine.gelu_tanh()` for a tanh-GELU gate (Gemma 4) and `None` otherwise.

There is no flag to set. A family opts in by having a gate that the kernels implement, and if its combine is a variant, it rebinds the same seam. DeepSeek-V4 clamps before the activation, while Step-3.7 clamps after the activation in its two clamped layers. Both use the same SiLU probe to arm their kernels.

GLM-5 Next binds its pre-activation clamp unconditionally, because its experts hardcode that gate. GPT-OSS has its own compute paths for the interleaved bias, so it never reaches this seam.

Each kernel hardcodes its activation, either `x * sigmoid(x)` or the tanh-GELU approximation. The probe therefore only arms a kernel when the block's resolved activation computes that function exactly. Exact (erf) GELU does not arm the tanh-GeGLU kernel.

The probe is a behavioral check. It applies the activation to a fixed fp32 vector and demands a bitwise match.

An `isinstance` or identity check would not work. `ACT2FN["silu"]` is a `SiLUActivation` module, which is neither `nn.SiLU` nor `F.silu`, so it would fail the check and the kernel would be disarmed on every real block. This would cost you throughput with no numerical trace.

If your activation is not one that the probe can match, it runs eager.

## CP wrapper

The DeepSeek-V3 MLA geometry runs on the one Ulysses path, in the shared `MLAUlyssesAttention`. `Glm4MoeLiteUlyssesAttention` (`halo/distributed/context_parallel/families.py`) is the wrapper for `Glm4MoeLiteAttention`, and it only declares its HF class name. Two parts are MLA-specific:

- `kv_b_proj` expands the compressed KV to `qk_nope_head_dim + v_head_dim`. When `v_head_dim` is narrower than `qk_head_dim`, the base class pads V to fit the flash kernel, and it crops the output back afterwards.

    On GLM-4.7-Flash the two match at 256 (192 nope + 64 rope), so the pad and crop are no-ops.

- The shared rope head is one rotary K vector, the trailing part of the output of `kv_a_proj_with_mqa`, `[kv_lora_rank + qk_rope_head_dim]`. Before the Ulysses all-to-all it is broadcast to all KV heads, and this way the head-dim scatter gets a contiguous tensor.

GLM-4 does not use llama-4 position scaling, so the base forward is used as is. RoPE is applied according to `config.rope_interleave`, but only to the rope half.

## TP

Selective TP via `apply_tp_to_attention_only()` needs a tailored plan for the LoRA-style attention:

- `q_b_proj` and `kv_b_proj`, the expansion linears, are sharded colwise.
- `o_proj`, which reduces back over the head dim the expansions split, is sharded rowwise.
- `q_a_proj`, `kv_a_proj_with_mqa` and their layer norms are replicated. These low-rank compressions are often no wider than `tp_size × num_heads`, so sharding them produces degenerate per-rank shapes.

## ETP

The routed experts use fused-GLU contiguous-halves storage, so at `expert_tp_size > 1`, `_init_fused_glu_params` splits the halves before sharding and stores `gate_proj`, `up_proj` and `down_proj` separately ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)). The shared experts stay replicated.

## Router balancing and precision

GLM-4 MoE Lite uses the aux-loss-free router of DeepSeek-V3, which is a sigmoid with a static `e_score_correction_bias`. Since the forward does not have an aux-loss term, `aux_loss` adds no balancing.

Because `Glm4MoeLiteForCausalLM.forward` does not declare `output_router_logits`, `auto` resolves to `bias_update` in any case where the EP layers are present (`ep_size > 1` or `use_grouped_gemm`, the latter being the default under torchrun). The shipped EP configs set this explicitly.

[BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) applies sign updates to the gate's own `e_score_correction_bias`, which is the native slot that the selection arithmetic of this family already reads, so no side buffer is used. The final bias is exported with every checkpoint, and a served copy of the model routes on it.

To freeze the router instead, you can use `freeze_layers_patterns: ["*.mlp.gate.weight"]`.

`fp32_router` sets the router precision. `fp32_non_ep_params` turns it on regardless, because it upcasts the dense attention, the embeddings and lm_head but skips the EP-owned router. The example config sets both.

## Chat templates

This family uses three templates under `jinja-templates/glm/` for training data, plus the [RL chat template](#rl-chat-template), which an env-GRPO run pins. The `glm5-chat.jinja` and `glm5.3-reasoning-effort.jinja` templates beside them are for [GLM-5 Next](glm5-next.md). The first two of the three render the native non-thinking assistant format (`<|assistant|></think>…`):

- `glm-instruct.jinja` renders a single turn and raises on more than one assistant message.
- `glm-chat.jinja` renders multi-turn system, user and assistant messages.
- `glm-native.jinja` is the verbatim upstream `zai-org/GLM-4.7-Flash` template. It renders system messages,
  tools (`<tool_call>` XML arg pairs), thinking via `reasoning_content` or `<think>`, and observation turns.
  Use it when the training render must match native serving byte-for-byte, as with tool data. A call's
  `arguments` reach it as [Tool-call arguments](../data/dataset-formats.md#tool-call-arguments) describes.

None of the three templates injects a per-turn `<|endoftext|>` in the middle of a conversation. Native serving ends an assistant turn at the next role marker, `<|user|>` or `<|observation|>`, and both are in `config.eos_token_id`. Completion masking stops each turn at the same terminator (`halo/data/turn_markers.py`).

`glm-instruct.jinja` and `glm-chat.jinja` put an explicit `<|endoftext|>` at the end of the last assistant turn, so it has a terminator inside the document under packing. `glm-native.jinja` writes none.

The training renders end a row's last turn with the marker the template would write after it if the conversation continued, `<|observation|>` after a tool call or `<|user|>` after an answer ([Collators](../data/collators.md#eos-pad-and-the-response-template)).

Use these templates with `assistant_message_template: "<|assistant|>"`. That way the role token alone marks every assistant turn, and it matches both the thinking and the non-thinking renders. If you used `<|assistant|></think>`, you would silently miss a thinking turn ([Collators](../data/collators.md)).

## RL chat template

An env-GRPO run pins `jinja-templates/glm/glm4.7-reasoning-effort.jinja` with `force_chat_template: true`, and its
servers run `--chat-template` on the same file
([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). It is the hub template plus a system turn
ahead of the tools that states the episode's `reasoning_effort`, which the hub template has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)). GLM-5.3-Flash's hub template states
its level in the same place. Everything else renders as the hub's (`tests/cpu/config/test_glm47_effort_template.py`):

- `enable_thinking: false` closes the block in the generation prompt (`<|assistant|></think>`), which is how a turn
  without reasoning is rendered, so [thinking off](../training-methods/async-grpo/reasoning.md#thinking-off) works
  on it.
- A turn showing no reasoning renders a lone `</think>`, never an empty block, so `preserve_thinking: false` changes
  nothing.
- Reasoning carried on a turn before the last user message renders as a lone `</think>` unless `clear_thinking: false`
  is in `rollout_chat_template_kwargs`.

The tool and reasoning parsers are in [Rollout Servers](../infrastructure/rollout-servers.md#running-it).

## Configs and serving

The release's MTP tail (`model.layers.47.*`) is dropped at load and no export carries it, so `method=mtp` refuses the exports, unless the run [trains the head](../optimization/mtp-heads.md).

`examples/sft/glm4/glm-4.7-flash-ultrachat-ep.yaml` trains GLM-4.7-Flash (47 layers, 64 routed experts, top-k=4) under EP=8, at a `max_length` of 30,720 tokens.

Gathered EP saves and EP-shard merges (`merge_ep_shards.py`) write the per-expert hub layout, which both pinned engines read directly. Both the gather and the merge apply the `FUSED_SPLIT_PER_EXPERT` `ExpertLayout` that is declared in GLM-4's spec. The writers without an EP layer keep the layout as loaded. A checkpoint that was already fused before Halo loaded it therefore stays fused through them, and you need to run `scripts/after_training/unfuse_moe_experts.py` on it before serving ([Serving on vLLM / SGLang](../reference/checkpoints.md#serving-on-vllm--sglang)).

For MLA on Blackwell, vLLM needs `--attention-backend CUTLASS_MLA` and SGLang needs `--attention-backend triton` ([Serving on vLLM / SGLang](../reference/checkpoints.md#serving-on-vllm--sglang)).

RL weight sync works on both engines. On SGLang 0.5.22, the router gate is kept in fp32 and read live, so routing uses the router weights that are synced. The image build asserts this (`docker/sglang/patches/patch_sglang.py`), so if a release caches the weight again, the build fails ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

SGLang's MLA loader fuses `q_a_proj` with `kv_a_proj_with_mqa`, and does so using a cache local to a single request. It drops a half that arrives alone. The client declares the pair in `CO_LOADED_PARAM_GROUPS`, and the chunker keeps both halves in the same chunk ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

To serve this model you must set `SGLANG_ATTENTION_BACKEND=triton`, because the default attention backend used by the engine doesn't have a kernel for this model's head size, and it exits at start.

Also set `SGLANG_EXTRA_ARGS=--enable-deterministic-inference`, because with the triton backend greedy logits are not identical between a prefill and a prefix-cache hit of the same prompt. The server tier has a zero-noise baseline probe that refuses this. Training is able to tolerate it as sampling noise, so this flag is optional for training.
