# LFM-2 MoE

Liquid AI's `Lfm2MoeForCausalLM` is a hybrid MoE that interleaves short-convolution and full-attention layers, using sigmoid routing and an optional non-trainable `expert_bias` buffer to correct top-k selection. It supports EP, ETP and selective TP, but not CP, because of the sequence-axis short-conv layers.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Pipeline parallelism refuses the checkpoints at the tie gate, before the registry check, because they tie their head (`tie_word_embeddings` is the config-class default) and ship no `lm_head` tensor.

## EP layer

`EPLfm2MoELayer` (`halo/distributed/expert_parallel/families/lfm2.py`) replaces `Lfm2MoeSparseMoeBlock`.

- Routing uses sigmoid scores, plus an optional `expert_bias`, which only affects top-k selection. The weights of the selected experts come from the unbiased scores, normalized to sum 1 when `norm_topk_prob` is on (default), then scaled by `routed_scaling_factor`. `expert_bias` is a non-trainable buffer, so it takes no gradient and does not need a grad-sync hook. The scores are fp32, as in vLLM and SGLang, over logits at the router weight's dtype. `apply_family_patches` makes the stock block score the same way (`halo/models/families/lfm2.py`): transformers' router takes the sigmoid of bf16 logits in bf16, where scores tie, and picks another top-4 set than the EP layer for 3 to 8% of random inputs (LFM2-8B-A1B, layers 2, 13 and 23). It also pins `expert_bias`, which the releases store in fp32 and a gathered save would otherwise write in bf16 ([Load precision](README.md#load-precision)).
- `gate_up_proj` and `down_proj` are stored as fused 3D tensors, and compute uses the fused-GLU Grouped GEMM
  path.
- The family has no shared experts. The EP layer is an `EPSharedExpertsMoELayerBase` subclass with `shared_experts=None`, so it skips the shared leg.
- Gathered saves write the per-expert hub layout (`experts.{i}.w{1,3,2}.weight`) through the spec's `FUSED_SPLIT_PER_EXPERT` `ExpertLayout`. The per-expert loaders in both pinned engines read these names, so either can serve the export and take the RL weight sync. SGLang 0.5.22's LFM-2 loader also reads the fused pair (`experts.gate_up_proj` / `experts.down_proj`, out-features-major as trained). See [Serving on vLLM / SGLang](../reference/checkpoints.md#serving-on-vllm--sglang).

## TP and ETP

TP is selective and applies only to attention. `Lfm2MoeAttention` is in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`), and EP handles `Lfm2MoeSparseMoeBlock`. Only the full-attention layers are sharded, and the short-conv layers stay replicated, so the per-rank footprint falls by far less than `1/tp_size`.

LFM-2 uses the [fused contiguous-halves ETP layout](../parallelism/expert-tensor-parallelism.md#weight-sharding). `_init_fused_glu_params` splits the `[gate(M) | up(M)]` halves and stores `gate_proj`, `up_proj` and `down_proj` separately when `expert_tp_size > 1`. The non-trainable `expert_bias` buffer is replicated across ETP ranks.

## Packing

Documents are kept separate in both halves of the hybrid stack. The attention layers key on the packed
`position_ids`. For the `Lfm2MoeShortConv` layers, the collators and SMPO's padding-free forward also
emit `seq_idx`, which `segment_markers_for` in `halo/models/segment_markers.py` turns on by model
type. Both conv paths respect it, so the cross-document term is exactly zero.

## Why CP isn't supported

LFM-2 is a hybrid by architecture. `Lfm2MoeDecoderLayer` interleaves `full_attention` blocks with `Lfm2MoeShortConv` layers (an `nn.Conv1d` over the sequence axis via `causal_conv1d_fn`), selected per layer by `config.layer_types`.

The short-conv layers mix tokens along the sequence axis, so a Ulysses sequence split would sever the convolution receptive field across CP ranks. Qwen3.5/3.6's `Qwen3_5MoeGatedDeltaNet` has the same blocker. No Ulysses wrapper is provided for the hybrid stack, so CP is unavailable on released LFM-2 checkpoints.

## RL chat template

LFM2-24B-A2B is an instruct model with no reasoning traces, per its model card, and its hub template does not read
`reasoning_effort`. Env-GRPO pins `jinja-templates/lfm2/lfm2-reasoning-effort.jinja` with `force_chat_template: true`
and serves the same file ([Chat template](../training-methods/async-grpo/episodes.md#chat-template)). The file is the
hub template with the effort line added after the system text, which a model without reasoning still needs
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)). It has no `enable_thinking` switch.
`tests/cpu/config/test_lfm2_effort_template.py` checks that it renders the same as the hub template except for that
line. The tool parser is `lfm2` ([Rollout Servers](../infrastructure/rollout-servers.md#running-it)).

## Configs

The production SFT example is `examples/sft/lfm2/lfm2.5-8b-a1b-ultrachat-ep2.yaml`, which trains
`LiquidAI/LFM2.5-8B-A1B` on UltraChat with EP2 and gathered Hugging Face checkpoints. It uses packed
16,384-token rows without gradient checkpointing. A row holds about 43 GB of activations (about 70 GB on
LFM2-24B-A2B). By computation, that fits next to the EP state on B200/B300 but not on an 80 GB GPU, where
`--gradient_checkpointing=true` makes it fit. The recipe has not run on the full-size model. Each rank still
sees 65,536 tokens per optimizer step, and the longer row spreads the fixed per-micro-batch cost over twice the
tokens ([Throughput Benchmarks](../optimization/throughput-benchmarks.md) lists 35,517 tok/s/GPU at 16,384
against 31,262 at 8,192, measured under another config).

The path is also exercised by `tests/gpu/trainers/sft/test_sft_families.py --suite lfm2_moe`
(`LiquidAI/LFM2-24B-A2B`, `--mode fsdp` and `--mode ep`). The LFM2.5 VL
self-distillation example, `examples/distillation/lfm2/self-distill-lfm2.5-vl-1.6b.yaml`,
uses a dense `LiquidAI/LFM2.5-VL-1.6B` checkpoint (`text_config.model_type: lfm2`,
no experts), so the MoE columns of the [compatibility matrix](README.md#compatibility-matrix) do not apply to it.

## Load balancing

Sigmoid routing can collapse onto a handful of experts under SFT, the same failure mode as Bailing. You can freeze the router weights with `freeze_layers_patterns: ["*.feed_forward.gate.weight"]`, or set `moe_balancing: bias_update` on the EP path. That mode applies the DeepSeek-V3 sign updates to the block's own `expert_bias` buffer, which is adopted whole, so the trained bias is exported with every checkpoint.

On a `use_expert_bias: false` checkpoint the slot is materialized at enable time as a zero buffer in the same sigmoid-score space, which changes nothing at creation. `use_expert_bias` flips in the exported config, so serving engines load and apply the trained bias there too.

`moe_balancing: auto` resolves to `bias_update` here. `Lfm2MoeForCausalLM` has no aux-loss path: there is no `output_router_logits` or `router_aux_loss_coef` field in its config, no router-logit output and no aux term in the loss. Its `forward` does not declare an `output_router_logits` parameter, which is what `auto` keys on, so it uses the EP-layer bias wherever the EP layers apply (`ep_size > 1` or `use_grouped_gemm`).

Without the EP layers, nothing carries the bias and no aux term can reach the loss, so `auto` resolves to `none` with a warning. Freeze the router in that case. See [Performance & Balancing Flags](../reference/configuration-reference.md#performance--balancing-flags) and [BalancingBiasCallback](../training-methods/callbacks.md#balancingbiascallback).
