# Mistral4 (text backbone of Mistral Small 4)

`Mistral4ForCausalLM` is the text side of `Mistral3ForConditionalGeneration`, the language model in `mistralai/Mistral-Small-4-*` and in any other `mistral3` VLM with a `mistral4` text tower. It follows DeepSeek-V3: softmax + group-topk routing with an always-on shared expert, MLA (multi-head latent attention) with the llama-4 logarithmic query scale, and YaRN RoPE.

A `mistral3` checkpoint whose tower is dense is no Mistral 4: [Ministral 3](ministral3.md) and Devstral Small 2 wrap `ministral3`, Mistral Small 3.x wraps `mistral`. `find_moe_family_spec_for_config` and `ep_layer_classes_for_config` resolve the family through the text tower, so such a tower gets no family and no EP layer, and `quantize_to_lowp` exports it as dense. The `mistral3` spelling stays on this spec for the lookups that read a checkpoint's root type alone (the sharded EP save, `merge_ep_shards`, the expert-adapter streaming merge), which Mistral Small 4 needs.

Online and environmental GRPO take a full-weight sync of the `ministral3` tower on both engines (`synced_dense_towers` on this spec). They refuse a `mistral` tower and `rollout_adapter_sync` on either before the load ([Rollout Servers → Construction gates](../infrastructure/rollout-servers.md#construction-gates)).

Per-axis support: [Compatibility matrix](README.md#compatibility-matrix). `tests/gpu/parallelism/test_moe_all_parallelism.py --family mistral4` runs EP8, CP8, TP8, EP8+TP2 and EP+ETP as `ep_size=2, expert_tp_size=4`; the legal sibling `ep4+etp2` is not in it. EP+CP (ep2+cp2) is tested on this model only in the tiny-model LoRA row `tests/gpu/trainers/lora/test_lora_merged_save_resume.py --family mistral4 --cp-size 2`. `tests/cpu/parallelism/test_mistral4_registries.py` pins the EP/CP/TP registry claims.

## EP layer

`EPMistral4MoELayer` (`halo/distributed/expert_parallel/families/mistral4.py`) replaces `Mistral4MoE`.

- Routing: the EP layer calls `Mistral4TopkRouter` and keeps only its logits, since balancing and routing replay recompute the weights and indices. `route_tokens_to_experts` then runs the router's softmax and group-limited top-k itself. There is no `e_score_correction_bias`; `norm_topk_prob` and `routed_scaling_factor` are honored.

    The softmax is fp32 over logits at the router weight's dtype. Both engines take it in fp32 too: vLLM over bf16 logits, as here, and SGLang over the fp32 logits of a bf16 matmul. `apply_family_patches` makes the stock block score alike (`halo/models/families/mistral4.py`): transformers' router takes the softmax of bf16 logits in bf16, where scores tie, and picks another top-4 set than the EP layer for up to 1.4% of random inputs (Mistral Small 4, layers 0, 18 and 35).

- Load balancing: Mistral4 has no bias slot, so `moe_balancing: bias_update` raises and the explicit `bias_update_transient` is the trainer-only opt-in ([balancing modes](../training-methods/callbacks.md#moe-balancing-modes)). `Mistral4ForCausalLM.forward` declares no `output_router_logits` parameter either, so `aux_loss` cannot work and `auto` resolves to `none` with a warning naming the transient opt-in.
- Routed experts: `Mistral4Experts`, fused `gate_up_proj [E, 2M, H]` (F.linear convention; matmul-internal form `[E, H, 2M]`) and `down_proj [E, H, M]`. Same layout as Qwen3.5 / GLM-4, so the shared `EPMoELayerBase` fused-GLU helpers cover compute (Grouped GEMM on SM90+).
- Shared expert: `Mistral4MLP`, replicated per rank, summed after DeepEP combine. Intermediate size = `moe_intermediate_size * n_shared_experts`, as wide as a routed expert. The shipped config launches with `HALO_EP_SHARED_OVERLAP=1`, which computes it on a side stream during the dispatch all-to-all; whether that shortens the step depends on the shape ([DeepEP](../infrastructure/deepep.md#dispatch-cost)).
- Checkpoints: weights stored in matmul convention internally; the export's `FUSED` expert layout transposes back to F.linear convention at save so `from_pretrained` reloads as-is. The public `mistralai/Mistral-Small-4-119B-*` checkpoint ships every language-model weight in static FP8: `float8_e4m3fn` values with one `_scale_inv` per matrix and one per expert of a fused bank, no block grid. Under EP with `ep_lazy_loading: true` (the default) the lazy loader reads it as published (`lazy_decodes_static_fp8` on the family spec): each fp8 tensor is read with its scale, this rank's experts only, and decoded to bf16 on the GPU by `StaticFp8Decode`, the converter's own math, so the weights equal the bf16 copy's bit for bit. The activation scales are skipped and `quantization_config` is dropped, so no save carries fp8 values or the `quantization_config`. A release whose headers miss a scale, carry another scale layout (a bank's scale must hold the experts on dim 0, which the expert-sharded read slices) or store experts one key each is refused at the lazy gate, and the run then refuses its fp8 weights, with the EP patcher's fp8 check as the backstop. A load without EP (ep1, TP or CP alone) or with `ep_lazy_loading: false` would read the whole model through `from_pretrained`, which decodes no static FP8 (`"dequantize": true` included), and PP is outside this route, so each is refused at config time. Dequantize the release once with `scripts/before_training/convert_mistral4_bf16.py` for those, which streams shard by shard and handles both scale layouts. A LoRA adapter trained over the release merges with `merge_peft_adapters.py --streaming`, which decodes the release as the converter does before folding ([Streaming merge](../optimization/peft.md#streaming-merge)). At EP8 on 8x H200 the release loads faster than the bf16 copy and holds half the page cache, at the same fixed-batch loss.
- Activation: the routed-expert SwiGLU runs through the fused Triton kernel (`halo/kernels/fused_glu.py`) when the gate is a genuine SiLU, logged as `glu_combine=silu`.

## Packing

Packed documents stay isolated on both paths. `Mistral4Attention.forward` hands `position_ids` to the
attention interface, so flash takes the varlen path per document. The dense path builds the packed mask itself
and is clean to grouped-GEMM reduction noise.

## CP wrapper

`Mistral4UlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces `Mistral4Attention`, on the shared `MLAUlyssesAttention`. It handles three MLA specifics:

- Mismatched head dims. `qk_head_dim` (nope + rope) and `v_head_dim` can differ, and the flash kernel takes one head dim across Q, K and V, so V is padded to `qk_head_dim` before the kernel and the output cropped back.
- The shared rope head. `kv_a_proj_with_mqa` produces one rotary K vector broadcast to all heads. The broadcast is materialized before the Ulysses all-to-all so the head-dim scatter has a contiguous tensor.
- The llama-4 position scale. transformers' own `get_llama_4_attn_scale` multiplies Q after RoPE, in `_apply_rotary` on the local chunk before the all-to-all, read off the `position_ids` the decoder hands the attention. A `rope_parameters` without `llama_4_scaling_beta` or `original_max_position_embeddings` is refused at construction rather than trained unscaled.

RoPE follows `config.rope_interleave`: rotate-half (`apply_rotary_pos_emb`) or interleaved pairs (`apply_rotary_pos_emb_interleave`).

## TP

Selective TP runs through `apply_tp_to_attention_only()`, as `Mistral4Attention` is in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`). MLA reuses GLM-4's compress/expand layout, so the plan applies verbatim:

- Sharded colwise: `q_b_proj`, `kv_b_proj` (head-dim expansions).
- Replicated: `q_a_proj`, `kv_a_proj_with_mqa`, `q_a_layernorm`, `kv_a_layernorm`, the low-rank compressions, where sharding produces degenerate per-rank shapes.
- Sharded rowwise: `o_proj`.

TP skips the MoE blocks (`Mistral4MoE`, `Mistral4Experts`, `Mistral4MLP`), which EP owns.

## ETP

Mistral4's expert layout matches GLM-4 / LFM-2 (contiguous halves `[gate(M) | up(M)]` in matmul-convention `gate_up_proj [E, H, 2M]`), so ETP works automatically via `EPMoELayerBase._init_fused_glu_params`: with `expert_tp_size > 1` the helper splits halves before sharding and stores `gate_proj` / `up_proj` / `down_proj` separately on each ETP rank (intermediate slice `[rank*M/tp : (rank+1)*M/tp]`).

On save, gate/up shards are all-gathered, concatenated back into contiguous halves, transposed to F.linear convention. The shared expert (`Mistral4MLP`) stays replicated. See [Expert Tensor Parallelism → Limitations](../parallelism/expert-tensor-parallelism.md#limitations).

## Liger kernel

Liger upstream ships no `mistral4` applier; Halo covers `mistral4` from its own spec in `halo/model_loading/liger/family_specs.py`. A `mistral3` checkpoint resolves through its text tower: this spec for a `mistral4` tower, upstream's `mistral` applier for a Mistral Small 3.x one.

With `use_liger_kernel: true` it swaps `Mistral4RMSNorm` for Liger's fused RMSNorm and `Mistral4MLP` for Halo's fused SwiGLU, routes cross-entropy through Liger, and offers the fused loss on `Mistral4ForCausalLM` for text-only checkpoints (off by default).

`mistral3` checkpoints load as `Mistral3ForConditionalGeneration`, whose own head runs, so the Liger dispatch forces the fused loss off for them and keeps CE ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

RoPE stays unfused, as Liger's `liger_rotary_pos_emb` does not model YaRN with the llama-4 logarithmic scale. The spec leaves `rope` off, and `rope: true` in `liger_kernel_config` raises `NotImplementedError`.

## Model loading

Both `Mistral3ForConditionalGeneration` and `Mistral4ForCausalLM` are registered upstream under `AutoModelForImageTextToText`, not `AutoModelForCausalLM`. The loaders resolve the class with `resolve_auto_model_class()`: any `model_type` in transformers' `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` loads through `AutoModelForImageTextToText`, and everything else through `AutoModelForCausalLM`. That keeps the `*ForConditionalGeneration` wrapper intact, so saved checkpoints carry the right `architectures` entry and never drop the vision tower.

| `model_type` | Class |
|---|---|
| `mistral3` | `Mistral3ForConditionalGeneration` (Pixtral vision + Mistral4 text, or a dense `ministral3` text tower: [Ministral 3](ministral3.md)) |
| `mistral4` | `Mistral4ForCausalLM` (text only; `mistral4` is the text decoder itself) |

`auto_load_model(model_class=...)` pins another class.

Inside the multimodal wrapper the text backbone is at `model.model.language_model`. The EP / CP / TP / FSDP plumbing checks that path first (then its `.layers`), falling back to `model.model.layers` for the standalone causal LM, so VLM checkpoints get the same selective TP / FSDP2 treatment.

## Configs

Mistral-Small-4-119B (`mistralai/Mistral-Small-4-119B-2603`) trains under EP at 32K max length. The expert count (128 routed + 1 shared, top-4) divides evenly across 8 and 16 ranks, so EP=8 (16 experts/rank) and EP=16 are the natural fits. Example: `examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml`, whose fit is computed, not measured: this shape has not run on the full-size model.

## Serving

vLLM 0.32.0 registers no Mistral 4 class: `mistral4` appears in neither its architecture registry nor any `model_type` mapping. The composite `Mistral3ForConditionalGeneration` is registered, but it builds its text tower through `init_vllm_registered_model` off `text_config`, whose `mistral4` spelling resolves to no class.

The public `mistralai/Mistral-Small-4-*` repo serves only because vLLM detects its Mistral-native `params.json` layout and routes the whole model to `PixtralForConditionalGeneration`; a Halo export is plain HF-format and has no such path. vLLM's generic transformers backend (`--model-impl transformers`) is the one remaining route, neither pinned nor verified here.

Online and environmental GRPO refuse Mistral4 on both engines right after the script reads the config, off each client's `UNSERVABLE_MODEL_TYPES` ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)): the sync forwards hub-spelled tensors into the server's own loader, and neither vLLM 0.32.0 nor SGLang 0.5.22 registers a Mistral4 class. SFT, preference and offline methods never touch a rollout engine.

A vLLM thinking budget is refused too, by the trainer and by an eval reading a training config: vLLM serves the family with its `mistral_common` tokenizer, whose `[THINK]`/`[/THINK]` markers encode as plain text while the model writes control tokens, so the budget never counts.

Offline GRPO always scores through the per-row chunked path, since the query scale steps at a position a left pad would move ([Row positions](../training-methods/grpo/offline.md#row-positions)).
