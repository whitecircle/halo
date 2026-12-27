# Mistral4 (text backbone of Mistral Small 4)

`Mistral4ForCausalLM` is the text side of `Mistral3ForConditionalGeneration`, the language model in `mistralai/Mistral-Small-4-*` and in any other `mistral3` VLM with a `mistral4` text tower. It follows DeepSeek-V3 and uses softmax and group-topk routing with an always-on shared expert. It also uses MLA (multi-head latent attention) with the llama-4 logarithmic query scale, and YaRN RoPE.

A `mistral3` checkpoint with a dense tower is not a Mistral 4. [Ministral 3](ministral3.md) and Devstral Small 2 use `ministral3`, and Mistral Small 3.x uses `mistral`. `find_moe_family_spec_for_config` and `ep_layer_classes_for_config` resolve the family through the text tower, so a dense tower gets no family and no EP layer, and `quantize_to_lowp` exports it as dense. The `mistral3` spelling stays on this spec for the lookups that read a checkpoint's root type alone (the sharded EP save, `merge_ep_shards`, the expert-adapter streaming merge), which Mistral Small 4 needs.

Online and environmental GRPO take a full-weight sync of the `ministral3` tower on both engines (`synced_dense_towers` on this spec). They refuse a `mistral` tower and `rollout_adapter_sync` on either before the load ([Rollout Servers → Construction gates](../infrastructure/rollout-servers.md#construction-gates)).

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. `tests/gpu/parallelism/test_moe_all_parallelism.py --family mistral4` runs EP8, CP8, TP8, EP8+TP2 and EP+ETP (`ep_size=2, expert_tp_size=4`), but not `ep4+etp2`, which is also legal. EP+CP (ep2+cp2) is tested on tiny models, in the LoRA row `tests/gpu/trainers/lora/test_lora_merged_save_resume.py --family mistral4 --cp-size 2` and in the `ep2_cp2` layout of `tests/gpu/parallelism/ep/test_static_fp8_layouts.py`. `tests/cpu/parallelism/test_mistral4_registries.py` pins the EP/CP/TP registry claims.

## EP layer

`EPMistral4MoELayer` (`halo/distributed/expert_parallel/families/mistral4.py`) replaces `Mistral4MoE`.

- The EP layer calls `Mistral4TopkRouter` and keeps only the logits, because balancing and routing replay recompute the weights and indices. `route_tokens_to_experts` then applies the router's softmax and group-limited top-k itself. There is no `e_score_correction_bias`, and `norm_topk_prob` and `routed_scaling_factor` are honored. The softmax is fp32 over logits at the router weight's dtype. Both engines take it in fp32 too: vLLM over bf16 logits, as here, and SGLang over the fp32 logits of a bf16 matmul. `apply_family_patches` makes the stock block score the same way (`halo/models/families/mistral4.py`): transformers' router takes the softmax of bf16 logits in bf16, where scores tie, and picks another top-4 set than the EP layer for up to 1.4% of random inputs (Mistral Small 4, layers 0, 18 and 35).
- Mistral4 has no bias slot, so `moe_balancing: bias_update` raises. The explicit `bias_update_transient` is the trainer-only opt-in ([balancing modes](../training-methods/callbacks.md#moe-balancing-modes)). `Mistral4ForCausalLM.forward` also declares no `output_router_logits` parameter, so `aux_loss` cannot work and `auto` resolves to `none` with a warning naming the transient opt-in.
- The routed experts are `Mistral4Experts`, with fused `gate_up_proj [E, 2M, H]` (F.linear convention; the matmul-internal form is `[E, H, 2M]`) and `down_proj [E, H, M]`. Qwen3.5 and GLM-4 use the same layout, so the shared `EPMoELayerBase` fused-GLU helpers cover compute (Grouped GEMM on SM90+).
- The shared expert is a `Mistral4MLP`, replicated on each rank and summed after the DeepEP combine. It is as wide as a routed expert, with an intermediate size of `moe_intermediate_size * n_shared_experts`. The shipped config launches with `HALO_EP_SHARED_OVERLAP=1`, which computes it on a side stream during the dispatch all-to-all. Whether that shortens the step depends on the shape ([DeepEP](../infrastructure/deepep.md#dispatch-cost)).
- The layer stores weights in matmul convention. The export's `FUSED` expert layout transposes them back to F.linear convention at save, so `from_pretrained` reloads the save as-is.

    The public `mistralai/Mistral-Small-4-119B-*` checkpoint ships every language-model weight in static FP8: `float8_e4m3fn` values with one `_scale_inv` per matrix and one per expert of a fused bank, and no block grid. Under EP with `ep_lazy_loading: true` (the default), the lazy loader reads it as published (`lazy_decodes_static_fp8` on the family spec). It reads each fp8 tensor with its scale, for this rank's experts only, and `StaticFp8Decode` decodes them to bf16 on the GPU with the converter's own math, so the weights equal the bf16 copy's bit for bit. The activation scales are skipped and `quantization_config` is dropped, so no save carries fp8 values or the `quantization_config`.

    The lazy gate refuses a release whose headers are missing a scale, carry another scale layout or store experts one key each. The run then refuses its fp8 weights, with the EP patcher's fp8 check as the backstop. A bank's scale must hold the experts on dim 0, which the expert-sharded read slices. A load without EP (ep1, TP or CP alone) or with `ep_lazy_loading: false` is refused at config time, because it would read the whole model through `from_pretrained`, which decodes no static FP8 (`"dequantize": true` included). PP is also outside this route and is refused at config time. For those, dequantize the release once with `scripts/before_training/convert_mistral4_bf16.py`, which streams shard by shard and handles both scale layouts.

    A LoRA adapter trained over the release merges with `merge_peft_adapters.py --streaming`, which decodes the release as the converter does before folding ([Streaming merge](../optimization/peft.md#streaming-merge)). At EP8 on 8x H200 the release loads faster than the bf16 copy and holds half the page cache, at the same fixed-batch loss.
- The routed-expert SwiGLU runs through the fused Triton kernel (`halo/kernels/fused_glu.py`) when the gate is a genuine SiLU, logged as `glu_combine=silu`.

## Packing

Packed documents stay isolated on both paths. `Mistral4Attention.forward` passes `position_ids` to the
attention interface, which makes flash take the varlen path per document. The dense path builds the packed
mask itself and shows no leak beyond grouped-GEMM reduction noise.

## CP wrapper

`Mistral4UlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces `Mistral4Attention`, on the shared `MLAUlyssesAttention`. It handles three MLA specifics:

- `qk_head_dim` (nope + rope) and `v_head_dim` can differ, but the flash kernel takes a single head dim for Q, K and V, so V is padded to `qk_head_dim` before the kernel and the output is cropped back.
- The shared rope head comes from `kv_a_proj_with_mqa`, which produces a single rotary K vector that is broadcast to all heads. The broadcast is materialized before the Ulysses all-to-all so that the head-dim scatter has a contiguous tensor.
- The llama-4 position scale is computed by transformers' own `get_llama_4_attn_scale` from the `position_ids` the decoder passes to the attention. It multiplies Q after RoPE, in `_apply_rotary` on the local chunk before the all-to-all. A `rope_parameters` without `llama_4_scaling_beta` or `original_max_position_embeddings` is refused at construction rather than trained unscaled.

RoPE follows `config.rope_interleave`: rotate-half (`apply_rotary_pos_emb`) or interleaved pairs (`apply_rotary_pos_emb_interleave`).

## TP

Selective TP runs through `apply_tp_to_attention_only()`, as `Mistral4Attention` is in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). MLA reuses GLM-4's compress/expand layout, so the plan applies verbatim:

- `q_b_proj` and `kv_b_proj`, the head-dim expansions, are sharded colwise.
- `q_a_proj`, `kv_a_proj_with_mqa`, `q_a_layernorm` and `kv_a_layernorm`, the low-rank compressions, are replicated, since sharding them produces degenerate per-rank shapes.
- `o_proj` is sharded rowwise.

TP skips the MoE blocks (`Mistral4MoE`, `Mistral4Experts`, `Mistral4MLP`), which are handled by EP.

## ETP

Mistral4's expert layout matches GLM-4 and LFM-2 (contiguous halves `[gate(M) | up(M)]` in matmul-convention `gate_up_proj [E, H, 2M]`), so ETP works automatically through `EPMoELayerBase._init_fused_glu_params`. With `expert_tp_size > 1` the helper splits the halves before sharding and stores `gate_proj`, `up_proj` and `down_proj` separately on each ETP rank (intermediate slice `[rank*M/tp : (rank+1)*M/tp]`).

On save, the gate/up shards are all-gathered, concatenated back into contiguous halves and transposed to F.linear convention. The shared expert (`Mistral4MLP`) stays replicated. See [Expert Tensor Parallelism → Limitations](../parallelism/expert-tensor-parallelism.md#limitations).

## Liger kernel

Upstream Liger does not ship a `mistral4` applier, so Halo covers `mistral4` from its own spec in `halo/model_loading/liger/family_specs.py`. A `mistral3` checkpoint resolves through its text tower, so this spec applies to a `mistral4` tower and upstream's `mistral` applier to a Mistral Small 3.x one.

With `use_liger_kernel: true` it swaps `Mistral4RMSNorm` for Liger's fused RMSNorm and `Mistral4MLP` for Halo's fused SwiGLU, routes cross-entropy through Liger, and offers the fused loss on `Mistral4ForCausalLM` for text-only checkpoints (off by default).

`mistral3` checkpoints load as `Mistral3ForConditionalGeneration`, which runs its own head, so the Liger dispatch forces the fused loss off for them and keeps CE ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

RoPE stays unfused, as Liger's `liger_rotary_pos_emb` does not model YaRN with the llama-4 logarithmic scale. The spec leaves `rope` off, and `rope: true` in `liger_kernel_config` raises `NotImplementedError`.

## Model loading

Both `Mistral3ForConditionalGeneration` and `Mistral4ForCausalLM` are registered upstream under `AutoModelForImageTextToText`, not `AutoModelForCausalLM`. The loaders resolve the class with `resolve_auto_model_class()`: any `model_type` in transformers' `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` loads through `AutoModelForImageTextToText`, everything else through `AutoModelForCausalLM`. This keeps the `*ForConditionalGeneration` wrapper intact, so saved checkpoints carry the right `architectures` entry and the vision tower is never dropped.

| `model_type` | Class |
|---|---|
| `mistral3` | `Mistral3ForConditionalGeneration` (Pixtral vision + Mistral4 text, or a dense `ministral3` text tower: [Ministral 3](ministral3.md)) |
| `mistral4` | `Mistral4ForCausalLM` (text only; `mistral4` is the text decoder itself) |

`auto_load_model(model_class=...)` pins another class.

The text backbone is at `model.model.language_model` inside the multimodal wrapper. The EP, CP, TP and FSDP plumbing checks that path first, then its `.layers`, and falls back to `model.model.layers` for the standalone causal LM, so VLM checkpoints get the same selective TP and FSDP2 treatment.

## Configs

Mistral-Small-4-119B (`mistralai/Mistral-Small-4-119B-2603`) trains under EP at 32K max length. With 128 routed experts plus 1 shared (top-4), the expert count divides evenly across 8 and 16 ranks, so EP=8 (16 experts per rank) and EP=16 are the natural fits. The recipe is `examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml`. Its fit is computed, since this shape has not run on the full-size model.

## Serving

vLLM 0.32.0 registers no Mistral 4 class: `mistral4` appears in neither its architecture registry nor any `model_type` mapping. The composite `Mistral3ForConditionalGeneration` is registered, but it builds its text tower through `init_vllm_registered_model` off `text_config`, whose `mistral4` spelling resolves to no class.

The public `mistralai/Mistral-Small-4-*` repo works in vLLM only because vLLM detects its Mistral-native `params.json` layout and routes the whole model to `PixtralForConditionalGeneration`. A Halo export is plain HF-format, so it has no such path. The one remaining route is vLLM's generic transformers backend (`--model-impl transformers`), which is neither pinned nor verified here.

Online and environmental GRPO refuse Mistral4 on both engines right after the script reads the config, because of each client's `UNSERVABLE_MODEL_TYPES` ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)). The sync path forwards hub-spelled tensors into the server's own loader, and neither vLLM 0.32.0 nor SGLang 0.5.22 registers a Mistral4 class. SFT, preference and offline methods never use a rollout engine.

Setting a vLLM thinking budget is also refused, both by the trainer and by an eval that reads a training config. vLLM serves this family with its `mistral_common` tokenizer, which encodes `[THINK]`/`[/THINK]` as plain text while the model writes control tokens, so the budget never counts.

Offline GRPO always scores through the per-row chunked path, since the query scale steps at a position a left pad would move ([Row positions](../training-methods/grpo/offline.md#row-positions)).
