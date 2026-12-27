# GLM-4 MoE Lite

`Glm4MoeLiteForCausalLM` is a MoE with sigmoid routing over group-limited top-k, shared experts, and LoRA-style attention compression (`q_a_proj` / `q_b_proj` and `kv_a_proj_with_mqa` / `kv_b_proj`).

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Pipeline parallelism splits it at any layer offset ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

Its MLA-style attention is 256 wide in the query and key (192 + 64) and in the value. It never runs FA4 on Blackwell, including under `full_determinism` and Context Parallelism, because the resolver keeps latent attention at that width on FA2 as a precaution ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). Hopper runs it on FA3.

## EP layer

`EPGlm4MoELayer` (`halo/distributed/expert_parallel/families/glm4.py`) replaces `Glm4MoeLiteMoE`. Laguna shares the shape and subclasses this EP layer ([Laguna](laguna.md)).

- Routing is a sigmoid, then a group mask, then top-k: `topk_group` decides which expert groups are eligible, and `top_k` then picks 4 experts across them. `route_tokens_to_experts()` does this before DeepEP dispatch.
- The routed experts are `Glm4MoeLiteExperts`, with fused `gate_up_proj` and `down_proj` 3D tensors.
- The shared experts are `Glm4MoeLiteMLP`, replicated per rank and added after the DeepEP combine.
- The activation is SwiGLU applied to the split fused gate_up, and Grouped GEMM is used on SM90+.

## Fused SwiGLU

The `_fused_glu_mul` latch is the combine seam on every base compute path, the ETP-sharded one included. When it holds a Triton `GluCombine` kernel, it fuses the activation and the multiply: the packed `[gate | up]` path calls `GluCombine.packed`, and the split-halves path calls `_glu_combine`. Every family with gated experts uses this seam except GPT-OSS (and `moe_backend: mok`, whose megakernels run the combine directly); Inkling 2 binds its eager softcapped-SwiGLU forward to it. By default, `_resolve_activation` latches whatever `resolve_fused_glu_mul` (`halo/kernels/fused_glu.py`) returns for the resolved activation, which is `GluCombine.silu()` for a SiLU gate, `GluCombine.gelu_tanh()` for a tanh-GELU gate (Gemma 4) and `None` otherwise.

There is no flag: a family opts in by having a gate the kernels implement. If a family's combine is a variant, it rebinds the same seam. DeepSeek-V4 clamps before the activation, while Step-3.7 clamps after it in its two clamped layers, and both arm their kernels off the same SiLU probe.

GLM-5 Next binds its pre-activation clamp unconditionally, since its experts hardcode that gate. GPT-OSS owns its interleaved-bias compute paths and never reaches the seam.

Each kernel hardcodes its activation (`x * sigmoid(x)` or the tanh-GELU approximation), so the probe arms one only when the block's resolved activation computes that function exactly. Exact (erf) GELU does not arm the tanh-GeGLU kernel.

The probe is behavioral: it evaluates the activation on a fixed fp32 vector and requires bitwise equality. An `isinstance` or identity check would disarm the kernel on every real block, since `ACT2FN["silu"]` is a `SiLUActivation` module that is neither `nn.SiLU` nor `F.silu`, costing throughput with no numerical trace.

An activation the probe cannot match runs eager.

## CP wrapper

`Glm4MoeLiteUlyssesAttention` (`halo/distributed/context_parallel/families.py`) wraps `Glm4MoeLiteAttention` and only declares its HF class name. The rest lives in the shared `MLAUlyssesAttention`, which runs the DeepSeek-V3 MLA geometry on the one Ulysses path. Two parts are MLA-specific:

- `kv_b_proj` expands the compressed KV to `qk_nope_head_dim + v_head_dim`. If `v_head_dim` is narrower than `qk_head_dim`, the base pads V for the flash kernel and then crops the output back.

    On GLM-4.7-Flash the two match at 256 (192 nope + 64 rope), so the pad and crop are no-ops.

- The shared rope head is the trailing part of the output of `kv_a_proj_with_mqa`, `[kv_lora_rank + qk_rope_head_dim]`. It is one rotary K vector that is broadcast to all KV heads before the Ulysses all-to-all, so the head-dim scatter gets a contiguous tensor.

GLM-4 has no llama-4 position scaling, so the base forward is unchanged. RoPE follows `config.rope_interleave` and applies only to the rope half.

## TP

Selective TP via `apply_tp_to_attention_only()` needs a tailored plan for the LoRA-style attention:

- `q_b_proj` and `kv_b_proj`, the expansion linears, are sharded colwise.
- `o_proj`, which reduces back over the head dim the expansions split, is sharded rowwise.
- `q_a_proj`, `kv_a_proj_with_mqa` and their layer norms are replicated. These low-rank compressions are often no wider than `tp_size × num_heads`, so sharding them produces degenerate per-rank shapes.

## ETP

The routed experts use fused-GLU contiguous-halves storage, so at `expert_tp_size > 1`, `_init_fused_glu_params` splits the halves before sharding and stores `gate_proj`, `up_proj` and `down_proj` separately ([ETP](../parallelism/expert-tensor-parallelism.md#limitations)). The shared experts stay replicated.

## Router balancing and precision

GLM-4 MoE Lite uses DeepSeek-V3's aux-loss-free router, a sigmoid with a static `e_score_correction_bias`. Since the forward has no aux-loss term, `aux_loss` adds no balancing. `Glm4MoeLiteForCausalLM.forward` declares no `output_router_logits`, so `auto` resolves to `bias_update` wherever the EP layers are present (`ep_size > 1` or `use_grouped_gemm`, which is the default under torchrun). The shipped EP configs set this explicitly.

[BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback) sign-updates the gate's own `e_score_correction_bias`, the native slot the family's selection arithmetic already reads, so there is no side buffer. The final bias is exported with every checkpoint, and a served copy routes on it. To freeze the router instead, use `freeze_layers_patterns: ["*.mlp.gate.weight"]`.

`fp32_router` sets the router precision. `fp32_non_ep_params` turns it on regardless, because it upcasts the dense attention, the embeddings and lm_head but skips the EP-owned router. The example config sets both.

## Chat templates

This family uses three templates under `jinja-templates/glm/` for training data, plus the [RL chat template](#rl-chat-template), which an env-GRPO run pins. The `glm5-chat.jinja` and `glm5.3-reasoning-effort.jinja` templates beside them are for [GLM-5 Next](glm5-next.md). The first two of the three render the native non-thinking assistant format (`<|assistant|></think>…`):

- `glm-instruct.jinja` renders a single turn and raises on more than one assistant message.
- `glm-chat.jinja` renders multi-turn system, user and assistant messages.
- `glm-native.jinja` is the verbatim upstream `zai-org/GLM-4.7-Flash` template. It renders system messages,
  tools (`<tool_call>` XML arg pairs), thinking via `reasoning_content` or `<think>`, and observation turns.
  Use it when the training render must match native serving byte-for-byte, as with tool data. A call's
  `arguments` reach it as [Tool-call arguments](../data/dataset-formats.md#tool-call-arguments) describes.

None of the three templates injects a per-turn `<|endoftext|>` mid-conversation. Native serving ends an assistant turn at the next role marker, `<|user|>` or `<|observation|>`, both of which are in `config.eos_token_id`, and completion masking stops each turn at that terminator (`halo/data/turn_markers.py`). `glm-instruct.jinja` and `glm-chat.jinja` end the final assistant turn with an explicit `<|endoftext|>`, so it carries an in-document terminator under packing, while `glm-native.jinja` writes none. The training renders close a row's last turn with the marker the template writes after it when the conversation goes on, `<|observation|>` after a tool call or `<|user|>` after an answer ([Collators](../data/collators.md#eos-pad-and-the-response-template)).

Use them with `assistant_message_template: "<|assistant|>"`. The role token alone marks every assistant turn and matches both the thinking and non-thinking renders, whereas `<|assistant|></think>` would silently miss a thinking turn ([Collators](../data/collators.md)).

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

The release's MTP tail (`model.layers.47.*`) drops at load and exports carry none, so `method=mtp` refuses them, unless the run [trains the head](../optimization/mtp-heads.md).

`examples/sft/glm4/glm-4.7-flash-ultrachat-ep.yaml` trains GLM-4.7-Flash (47 layers, 64 routed experts, top-k=4) under EP=8 at a 30,720-token `max_length`.

Gathered EP saves and EP-shard merges (`merge_ep_shards.py`) write the per-expert hub layout, which both pinned engines read directly. The gather and the merge both apply the `FUSED_SPLIT_PER_EXPERT` `ExpertLayout` that GLM-4's spec declares. The writers without an EP layer keep the loaded layout, so a checkpoint that was fused before Halo loaded it stays fused through them and needs `scripts/after_training/unfuse_moe_experts.py` first ([Serving on vLLM / SGLang](../reference/checkpoints.md#serving-on-vllm--sglang)).

On Blackwell, MLA requires `--attention-backend CUTLASS_MLA` for vLLM or `--attention-backend triton` for SGLang ([Serving on vLLM / SGLang](../reference/checkpoints.md#serving-on-vllm--sglang)).

RL weight sync runs on either engine.

SGLang 0.5.22's gate holds its weight in fp32 and reads it live, so a synced router weight reaches routing. The image build asserts this (`docker/sglang/patches/patch_sglang.py`), so a release that caches the weight again fails the build ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

SGLang's MLA loader fuses `q_a_proj` with `kv_a_proj_with_mqa` from a cache local to one request, and it drops a half that arrives alone. The client declares the pair (`CO_LOADED_PARAM_GROUPS`) and the chunker keeps both halves in one chunk ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

To serve it, set `SGLANG_ATTENTION_BACKEND=triton`, because the engine's default backend has no kernel for its head size and exits at start. Also set `SGLANG_EXTRA_ARGS=--enable-deterministic-inference`, because under the triton backend its greedy logits differ between a prefill and a prefix-cache hit of the same prompt, which the server tier's zero-noise baseline probe refuses. Training tolerates that as sampling noise, so the flag is optional there.
