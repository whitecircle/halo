# LFM-2 MoE

`Lfm2MoeForCausalLM` is Liquid AI's hybrid MoE. It interleaves short-convolution and full-attention layers, and uses sigmoid routing with an optional non-trainable `expert_bias` buffer to correct top-k selection. It supports EP, ETP and selective TP, but not CP, because of the sequence-axis short-conv layers.

The [compatibility matrix](README.md#compatibility-matrix) lists the support per axis. Pipeline parallelism refuses the checkpoints at the tie gate, before the registry check, because they tie their head (`tie_word_embeddings` is the config-class default) and ship no `lm_head` tensor.

## EP layer

`EPLfm2MoELayer` (`halo/distributed/expert_parallel/families/lfm2.py`) replaces `Lfm2MoeSparseMoeBlock`.

- Routing uses sigmoid scores. An optional `expert_bias` only affects the top-k selection, and the weights of the selected experts come from the unbiased scores. Those are normalized to sum 1 if `norm_topk_prob` is true (the default) and then multiplied by `routed_scaling_factor`. Because `expert_bias` is a non-trainable buffer, it takes no gradient and does not need a grad-sync hook. The scores are computed in fp32, as in vLLM and SGLang, over logits in the dtype of the router weight. The router in transformers takes the sigmoid of bf16 logits in bf16, where scores tie, and it picks a different top-4 set than the EP layer for 3 to 8% of random inputs (LFM2-8B-A1B, layers 2, 13 and 23). `apply_family_patches` makes the stock block use the same scoring as the EP layer (`halo/models/families/lfm2.py`). It also pins `expert_bias`, because the releases store it in fp32 and a gathered save would otherwise write it in bf16 ([Load precision](README.md#load-precision)).
- The compute uses the fused-GLU Grouped GEMM path, on `gate_up_proj` and `down_proj` stored as fused 3D tensors.
- The family has no shared experts. The EP layer is an `EPSharedExpertsMoELayerBase` subclass with `shared_experts=None`, so it skips the shared leg.
- Gathered saves write the per-expert hub layout (`experts.{i}.w{1,3,2}.weight`) through the spec's `FUSED_SPLIT_PER_EXPERT` `ExpertLayout`. The per-expert loaders in both pinned engines read these names, so either can serve the export and take the RL weight sync. SGLang 0.5.22's LFM-2 loader also reads the fused pair (`experts.gate_up_proj` / `experts.down_proj`, out-features-major as trained). See [Serving on vLLM / SGLang](../reference/checkpoints.md#serving-on-vllm--sglang).

## TP and ETP

TP is selective, and only attention is sharded. `Lfm2MoeAttention` is in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). The `Lfm2MoeSparseMoeBlock` is handled by EP. The short-conv layers stay replicated and only the full-attention layers are sharded, so the per-rank footprint falls by far less than `1/tp_size`.

LFM-2 uses the [fused contiguous-halves ETP layout](../parallelism/expert-tensor-parallelism.md#weight-sharding). When `expert_tp_size > 1`, `_init_fused_glu_params` splits the `[gate(M) | up(M)]` halves and `gate_proj`, `up_proj` and `down_proj` are stored separately. The non-trainable `expert_bias` buffer is replicated across ETP ranks.

## Packing

In both halves of the hybrid stack, documents are kept separate. The attention layers use the packed
`position_ids`. The `Lfm2MoeShortConv` layers use `seq_idx`, which the collators and the padding-free
forward of SMPO emit for them, and which `segment_markers_for` in `halo/models/segment_markers.py`
turns on by model type. Both conv paths respect `seq_idx`, so the cross-document term is exactly zero.

## Why CP isn't supported

LFM-2 is a hybrid model by design. `Lfm2MoeDecoderLayer` interleaves `full_attention` blocks with `Lfm2MoeShortConv` layers, which apply an `nn.Conv1d` over the sequence axis using `causal_conv1d_fn`. The type is chosen per layer by `config.layer_types`.

The short-conv layers mix tokens along the sequence axis, so if you split the sequence across CP ranks with Ulysses, you would cut the convolution's receptive field across the ranks. Qwen3.5/3.6's `Qwen3_5MoeGatedDeltaNet` is also blocked by this. Halo doesn't provide a Ulysses wrapper for the hybrid stack, so you can't use CP on the released LFM-2 checkpoints.

## RL chat template

LFM2-24B-A2B is an instruct model with no reasoning traces, per its model card, and its hub template does not read
`reasoning_effort`. Env-GRPO pins `jinja-templates/lfm2/lfm2-reasoning-effort.jinja` with `force_chat_template: true`
and serves the same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). The file is the
hub template with the effort line added after the system text, which a model without reasoning still needs
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)). It has no `enable_thinking` switch.
`tests/cpu/config/test_lfm2_effort_template.py` checks that it renders the same as the hub template except for that
line. The tool parser is `lfm2` ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).

## Configs

`examples/sft/lfm2/lfm2.5-8b-a1b-ultrachat-ep2.yaml` is the production SFT example. It trains
`LiquidAI/LFM2.5-8B-A1B` on UltraChat with EP2, in packed rows of 16,384 tokens, without gradient
checkpointing, and saves gathered Hugging Face checkpoints.

A single row takes about 43 GB of activations, or about 70 GB on LFM2-24B-A2B. By computation, that fits next
to the EP state on B200/B300, but not on an 80 GB GPU unless you set `--gradient_checkpointing=true`. The
recipe has not run on the full-size model.

The longer row amortizes the fixed cost per micro-batch over twice as many tokens. Each rank still sees 65,536
tokens per optimizer step. [Throughput Benchmarks](../optimization/throughput-benchmarks.md) lists 35,517
tok/s/GPU at 16,384 tokens, against 31,262 at 8,192, but those numbers were measured under a different config.

The test `tests/gpu/trainers/sft/test_sft_families.py --suite lfm2_moe` exercises this path too, on
`LiquidAI/LFM2-24B-A2B` with `--mode fsdp` and `--mode ep`.

The MoE columns of the [compatibility matrix](README.md#compatibility-matrix) do not apply to the LFM2.5 VL
self-distillation example, `examples/distillation/lfm2/self-distill-lfm2.5-vl-1.6b.yaml`, because its
`LiquidAI/LFM2.5-VL-1.6B` checkpoint is dense (`text_config.model_type: lfm2`, no experts).

## Load balancing

As with Bailing, sigmoid routing under SFT can collapse onto a handful of experts. One option is to freeze the router weights with `freeze_layers_patterns: ["*.feed_forward.gate.weight"]`. Another option is to set `moe_balancing: bias_update` on the EP path, which applies the DeepSeek-V3 sign updates to the block's own `expert_bias` buffer. This buffer is adopted whole, so the trained bias is exported with every checkpoint.

If you start from a checkpoint that has `use_expert_bias: false`, then enabling this mode materializes the buffer as zeros in the same sigmoid-score space. This does not change anything at the time of creation, but the exported config flips `use_expert_bias`, so serving engines load and apply the trained bias there too.

`moe_balancing: auto` resolves to `bias_update` here. What `auto` keys on is an `output_router_logits` parameter in `forward`. `Lfm2MoeForCausalLM` does not declare one, so `auto` uses the EP-layer bias wherever the EP layers apply (`ep_size > 1` or `use_grouped_gemm`). The model has no aux-loss path either. There is no `output_router_logits` or `router_aux_loss_coef` field in its config, no router-logit output and no aux term in the loss.

Without the EP layers, nothing carries the bias and no aux term can reach the loss, so `auto` resolves to `none` with a warning. Freeze the router in that case. See [Performance & Balancing Flags](../reference/configuration-reference.md#performance--balancing-flags) and [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback).
