# Mistral4 (text backbone of Mistral Small 4)

`Mistral4ForCausalLM` is the language model inside `Mistral3ForConditionalGeneration`, the text side of `mistralai/Mistral-Small-4-*` and of any other `mistral3` VLM with a `mistral4` text tower. It follows DeepSeek-V3 and uses softmax and group-topk routing with an always-on shared expert. It also uses MLA (multi-head latent attention) with the llama-4 logarithmic query scale, and YaRN RoPE.

A `mistral3` checkpoint is not a Mistral 4 if its text tower is dense. [Ministral 3](ministral3.md) and Devstral Small 2 use `ministral3`, and Mistral Small 3.x uses `mistral`. A dense tower gets no family and no EP layer, because `find_moe_family_spec_for_config` and `ep_layer_classes_for_config` resolve the family from the text tower, and `quantize_to_lowp` exports it as dense.

Mistral Small 4 still needs the `mistral3` spelling on this spec, for the lookups that only read the root type of a checkpoint (the sharded EP save, `merge_ep_shards`, the expert-adapter streaming merge).

Online and environmental GRPO take a full-weight sync of the `ministral3` tower on both engines (`synced_dense_towers` on this spec). They refuse a `mistral` tower and `rollout_adapter_sync` on either before the load ([Rollout Servers → Construction gates](../infrastructure/rollout-servers.md#construction-gates)).

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. `tests/gpu/parallelism/test_moe_all_parallelism.py --family mistral4` runs EP8, CP8, TP8, EP8+TP2 and EP+ETP (`ep_size=2, expert_tp_size=4`), but not `ep4+etp2`, which is also legal. EP+CP (ep2+cp2) is tested on tiny models, in the LoRA row `tests/gpu/trainers/lora/test_lora_merged_save_resume.py --family mistral4 --cp-size 2` and in the `ep2_cp2` layout of `tests/gpu/parallelism/ep/test_static_fp8_layouts.py`. `tests/cpu/parallelism/test_mistral4_registries.py` pins the EP/CP/TP registry claims.

## EP layer

`EPMistral4MoELayer` (`halo/distributed/expert_parallel/families/mistral4.py`) replaces `Mistral4MoE`.

- The EP layer calls `Mistral4TopkRouter` but only keeps the logits, because balancing and routing replay recompute the weights and indices. `route_tokens_to_experts` then applies the router's softmax and group-limited top-k itself. There is no `e_score_correction_bias`, but `norm_topk_prob` and `routed_scaling_factor` are honored. The softmax is done in fp32 over logits at the router weight's dtype, and both engines take it in fp32 too: vLLM over bf16 logits, as here, and SGLang over the fp32 logits of a bf16 matmul. The transformers router applies the softmax to bf16 logits in bf16, where scores tie, and picks a different top-4 set than the EP layer for up to 1.4% of random inputs (Mistral Small 4, layers 0, 18 and 35). `apply_family_patches` makes the stock block score the way the EP layer does (`halo/models/families/mistral4.py`).
- Because Mistral4 has no bias slot, `moe_balancing: bias_update` raises. The explicit `bias_update_transient` is the trainer-only opt-in ([balancing modes](../training-methods/callbacks.md#moe-balancing-modes)). `Mistral4ForCausalLM.forward` also doesn't declare an `output_router_logits` parameter, so `aux_loss` can't work, and `auto` resolves to `none` with a warning that names the transient opt-in.
- The routed experts are `Mistral4Experts`, which stores a fused `gate_up_proj [E, 2M, H]` (in F.linear convention; the matmul-internal form is `[E, H, 2M]`) and a `down_proj [E, H, M]`. Qwen3.5 and GLM-4 use the same layout, so the shared fused-GLU helpers in `EPMoELayerBase` also cover its compute (Grouped GEMM on SM90+).
- The shared expert is a `Mistral4MLP` that is replicated on each rank, and its output is summed after the DeepEP combine. It is as wide as a routed expert, and its intermediate size is `moe_intermediate_size * n_shared_experts`. The shipped config launches with `HALO_EP_SHARED_OVERLAP=1`, which computes the shared expert on a side stream while the dispatch all-to-all is in progress. This may or may not reduce the step time, depending on the shape ([DeepEP](../infrastructure/deepep.md#dispatch-cost)).
- The layer stores the weights in matmul convention. The export uses the `FUSED` expert layout, which transposes the weights back to F.linear convention when saving, so that `from_pretrained` can load the save as-is.

    The public `mistralai/Mistral-Small-4-119B-*` checkpoint ships every language-model weight in static FP8. The values are `float8_e4m3fn`, and each matrix has one `_scale_inv`, as does each expert in a fused bank. There is no block grid. Under EP, with `ep_lazy_loading: true`, which is the default, the lazy loader reads it as published (`lazy_decodes_static_fp8` on the family spec).

    The lazy loader reads each fp8 tensor with its scale, for this rank's experts only, and `StaticFp8Decode` decodes them to bf16 on the GPU. It uses the same math as the converter, so the resulting weights are bit for bit the same as the bf16 copy. The activation scales are skipped and `quantization_config` is dropped, so no save contains fp8 values or the `quantization_config`.

    A load without EP (ep1, TP or CP alone) or with `ep_lazy_loading: false` is refused at config time, because it would read the whole model through `from_pretrained`, which does not decode static FP8 (`"dequantize": true` included). PP is also outside this route and is refused at config time. For those cases, dequantize the release once with `scripts/before_training/convert_mistral4_bf16.py`, which streams shard by shard and handles both scale layouts.

    The lazy gate refuses a release whose headers are missing a scale, carry another scale layout or store experts one key each. A bank's scale must have the experts on dim 0, because that is the dimension the expert-sharded read slices. After a refusal by the gate, the run refuses the fp8 weights, with the EP patcher's fp8 check as the backstop. If the release stores experts one key each, has a single scale for a whole bank, or has a bank's scale with the experts on another dim, convert it with `convert_mistral4_bf16.py` too, and load the bf16 copy. The converter raises on an fp8 weight that has no scale in its shard, or a scale of any other shape. Such a release needs those scales fixed before either path can read it.

    A LoRA adapter trained over the release merges with `merge_peft_adapters.py --streaming`, which decodes the release as the converter does before folding ([Streaming merge](../optimization/peft.md#streaming-merge)). At EP8 on 8x H200 the release loads faster than the bf16 copy and holds half the page cache, at the same fixed-batch loss.
- The routed-expert SwiGLU runs through the fused Triton kernel (`halo/kernels/fused_glu.py`) when the gate is a genuine SiLU, logged as `glu_combine=silu`.

## Packing

Packed documents are kept separate on both paths. `Mistral4Attention.forward` passes `position_ids` to the
attention interface, which makes flash take the varlen path per document. The dense path builds the packed
mask itself and shows no leakage beyond the noise from the grouped GEMM reduction.

## CP wrapper

`Mistral4UlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces `Mistral4Attention`. It is built on the shared `MLAUlyssesAttention` and handles three MLA specifics:

- `qk_head_dim` (nope + rope) and `v_head_dim` can differ. The flash kernel uses a single head dim for Q, K and V, so V is padded to `qk_head_dim` before the kernel, and the output is cropped back.
- The shared rope head comes from `kv_a_proj_with_mqa`, which generates a single rotary K vector that is broadcast to all heads. The broadcast is materialized before the Ulysses all-to-all, so that the head-dim scatter has a contiguous tensor.
- The llama-4 position scale is computed by transformers' own `get_llama_4_attn_scale` function, using the `position_ids` that the decoder passes to the attention. It is multiplied into Q after RoPE, in `_apply_rotary`, on the local chunk before the all-to-all. A `rope_parameters` without `llama_4_scaling_beta` or `original_max_position_embeddings` is refused at construction, rather than trained unscaled.

RoPE follows `config.rope_interleave`: rotate-half (`apply_rotary_pos_emb`) or interleaved pairs (`apply_rotary_pos_emb_interleave`).

## TP

Selective TP goes through `apply_tp_to_attention_only()`, because `Mistral4Attention` is in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). MLA reuses GLM-4's compress/expand layout, so the same plan works as-is:

- `q_b_proj` and `kv_b_proj` are sharded colwise. These are the head-dim expansions.
- `q_a_proj`, `kv_a_proj_with_mqa`, `q_a_layernorm` and `kv_a_layernorm` are replicated, since these are the low-rank compressions and sharding them would result in degenerate shapes per rank.
- `o_proj` is sharded rowwise.

TP skips the MoE blocks (`Mistral4MoE`, `Mistral4Experts`, `Mistral4MLP`), which are handled by EP.

## ETP

ETP works automatically for Mistral4, because the experts have the same layout as in GLM-4 and LFM-2. They are split into two contiguous halves `[gate(M) | up(M)]`, and stored in matmul convention as `gate_up_proj [E, H, 2M]`.

When `expert_tp_size > 1`, the `EPMoELayerBase._init_fused_glu_params` helper splits the two halves before sharding them. The `gate_proj`, `up_proj` and `down_proj` are then stored as separate tensors on each ETP rank. Each rank keeps the slice of the intermediate dimension `[rank*M/tp : (rank+1)*M/tp]`.

When the model is saved, the gate and up projection shards are all-gathered and concatenated back together into the contiguous halves, and transposed to F.linear convention. The shared expert (`Mistral4MLP`) is left replicated. See [Expert Tensor Parallelism → Limitations](../parallelism/expert-tensor-parallelism.md#limitations).

## Liger kernel

Upstream Liger doesn't have a `mistral4` applier, so Halo covers `mistral4` with a spec of its own, defined in `halo/model_loading/liger/family_specs.py`. A `mistral3` checkpoint resolves through its text tower, so this spec is used for a `mistral4` tower, while the `mistral` applier from upstream is used for a Mistral Small 3.x tower.

With `use_liger_kernel: true`, Halo replaces `Mistral4RMSNorm` with the fused RMSNorm from Liger, and `Mistral4MLP` with Halo's fused SwiGLU. It also routes cross-entropy through Liger, and offers the fused loss on `Mistral4ForCausalLM` for text-only checkpoints. The fused loss is off by default.

A `mistral3` checkpoint is loaded as `Mistral3ForConditionalGeneration`, which runs its own head. For this reason, the Liger dispatch forces the fused loss off for such checkpoints and keeps CE ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

RoPE is not fused, because Liger's `liger_rotary_pos_emb` does not model YaRN with the llama-4 logarithmic scale. The spec leaves `rope` off. If you set `rope: true` in `liger_kernel_config`, it raises `NotImplementedError`.

## Model loading

Both `Mistral3ForConditionalGeneration` and `Mistral4ForCausalLM` are registered under `AutoModelForImageTextToText`, not `AutoModelForCausalLM`, in upstream transformers.

The loaders use `resolve_auto_model_class()` to pick the class. If a `model_type` is in `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` in transformers, it loads through `AutoModelForImageTextToText`. Everything else loads through `AutoModelForCausalLM`. This way the `*ForConditionalGeneration` wrapper is kept intact, so saved checkpoints have the correct `architectures` entry and the vision tower is never dropped.

| `model_type` | Class |
|---|---|
| `mistral3` | `Mistral3ForConditionalGeneration` (Pixtral vision + Mistral4 text, or a dense `ministral3` text tower: [Ministral 3](ministral3.md)) |
| `mistral4` | `Mistral4ForCausalLM` (text only; `mistral4` is the text decoder itself) |

If you want another class, pin it with `auto_load_model(model_class=...)`.

VLM checkpoints get the same selective TP and FSDP2 treatment as the standalone causal LM, because the EP, CP, TP and FSDP plumbing finds the text backbone inside the multimodal wrapper, and it looks there first, at `model.model.language_model`. It then tries the `.layers` of that path, and falls back to `model.model.layers` for the standalone causal LM.

## Configs

Mistral-Small-4-119B (`mistralai/Mistral-Small-4-119B-2603`) trains under EP at 32K max length. A recipe is provided, `examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml`, but its fit is computed, because this shape has not been run on the full-size model.

The model has 128 routed experts, plus 1 shared, with top-4 routing. You can evenly divide the experts across 8 or 16 ranks, so EP=8 (16 experts per rank) and EP=16 are the natural fits.

## Serving

vLLM 0.32.0 does not register any class for Mistral 4. You won't find `mistral4` in its architecture registry, or in any `model_type` mapping. It does register the composite `Mistral3ForConditionalGeneration`, but that class builds its text tower by calling `init_vllm_registered_model` on `text_config`, and the `mistral4` spelling there does not resolve to any class.

The only reason the public `mistralai/Mistral-Small-4-*` repo works in vLLM is that vLLM detects its Mistral-native `params.json` layout, and routes the whole model to `PixtralForConditionalGeneration`. A Halo export is a plain HF-format model, so it doesn't have this path. The only remaining option is the generic transformers backend (`--model-impl transformers`) in vLLM, which is neither pinned nor verified here.

Right after the script reads the config, online and environmental GRPO refuse Mistral4 on both engines, because of the `UNSERVABLE_MODEL_TYPES` in each client ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). Neither vLLM 0.32.0 nor SGLang 0.5.22 has a Mistral4 class registered, and the sync path passes hub-spelled tensors to the server's own loader. SFT, preference and offline methods never use a rollout engine.

You also can't set a vLLM thinking budget. Both the trainer and an eval that reads a training config refuse it, because the budget would never count. vLLM serves this family with its `mistral_common` tokenizer, which encodes `[THINK]`/`[/THINK]` as plain text, while the model writes control tokens.

Offline GRPO always scores through the per-row chunked path, because the query scale steps at a position that would be shifted by a left pad ([Row positions](../training-methods/grpo/offline.md#row-positions)).
