# Cohere2 MoE (Command A+)

`Cohere2MoeForCausalLM` (`model_type: cohere2_moe`) is the text backbone of
`CohereLabs/command-a-plus-05-2026-bf16`, a `Cohere2VisionForConditionalGeneration` VLM
(`cohere2_vision`) with a SigLIP vision tower. It is native in transformers, so no `trust_remote_code`
is needed.

The block is Cohere's parallel residual: attention and MLP both read the output of one
`input_layernorm`, and `hidden = residual + attn + mlp`. Attention interleaves sliding-window layers with
interleaved GPT-J-style RoPE and full-attention layers with no positional embedding (NoPE) on a period-4
pattern.

The real checkpoint uses GQA with 128 Q heads and 8 KV heads at head_dim 128. It has 128 routed experts
with top-8 sigmoid selection and top-k renorm, and 4 shared experts combined by `average`
(`(routed + shared) / 2`). The embeddings are tied and the lm_head output is multiplied by `logit_scale`
(the config default is `0.0625`).

The [compatibility matrix](README.md#compatibility-matrix) has the per-axis support. Pipeline parallelism does
not work on the shipped checkpoints, because they tie `lm_head` to `embed_tokens`. It refuses them at the tie
gate, before the registry check.

The ep8, cp8, tp8, ep8+cp2, ep8+tp2, etp8 and ep2+etp4 tests are in
`tests/gpu/parallelism/test_moe_all_parallelism.py --family cohere2_moe`. They use a tiny synthetic
checkpoint. The EP=2 equivalence, SFT and CPU contract suites are
`tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family cohere2_moe`,
`tests/gpu/trainers/sft/test_sft_ep_roundtrip.py --family cohere2_moe` and
`tests/cpu/models/test_cohere2_moe_support.py`.

No LoRA has run at full scale. LoRA is verified on the tiny model by
`tests/gpu/trainers/lora/test_lora_merged_save_resume.py --family cohere2_moe`, with expert and mixed adapters
at ep2, ep1 and ep2+cp2, including merged save and exact resume.

## EP layer

`EPCohere2MoELayer` (`halo/distributed/expert_parallel/families/cohere2_moe.py`) replaces
`Cohere2MoeSparseMoeBlock`. Layers whose `mlp_layer_types` entry is `dense` instantiate a plain MLP
and are never wrapped.

- `Cohere2MoeTopKRouter` picks the top-k on the raw logits, and then only activates the selected scores. The
  activation is softmax over the k scores, or sigmoid with `norm_topk_prob` renorm. The EP layer re-derives
  exactly this from the router's logits. It still calls the router module, so the HF `router_logits` recorder
  keeps firing.

- This architecture doesn't have a bias slot, so `moe_balancing: bias_update` raises. It also doesn't have
  `router_aux_loss_coef`, and its loss never reads `router_logits`, so `aux_loss` cannot work either. `auto`
  resolves to `none` with a warning. The trainer-only opt-in is an explicit `bias_update_transient`
  ([balancing modes](../training-methods/callbacks.md#moe-balancing-modes)).

- The routed experts are `Cohere2MoeExperts`, with a fused `gate_up_proj [E, 2I, H]` and a
  `down_proj [E, H, I]`. This is the same layout as Qwen3.5 and GLM-4, so the shared fused-GLU helpers run its
  compute with grouped GEMM in 2 calls and the fused SwiGLU Triton combine.

- The shared experts are a single fused `Cohere2MoeMLP` with an intermediate size of
  `intermediate_size * num_shared_experts`. It is replicated per rank, and the output is combined after the
  DeepEP combine by `sum` or `average`. Under `average`, the EP layer scales the summed output by 0.5.
- The hub stores one tensor per expert (`experts.{i}.{gate,up,down}_proj.weight`), which
  transformers fuses on load and reverts on save. The gather emits the fused pair, and
  `scripts/after_training/unfuse_moe_experts.py` rewrites a gathered save into the hub's per-expert
  layout.

## CP wrapper

`Cohere2MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces
`Cohere2MoeAttention` on the optimized `[B, S, H, D]` path.

RoPE is only applied to the layers that the HF layer applies it to, which are the sliding-window
layers and those under the `force_rope` dense-prefix override. The other full-attention layers pass
Q and K through without modification (NoPE). The rotary is the interleaved GPT-J form in fp32, and
it matches `apply_rotary_pos_emb` bit-for-bit in bf16.

The real checkpoint has 8 KV heads, so `cp_size` is capped at 8. CP requires a flash attention
implementation.

## TP

TP is selective. `Cohere2MoeAttention` is in `TP_SHARDABLE_ATTENTION_CLASSES`, so `q_proj`, `k_proj`
and `v_proj` are sharded colwise and `o_proj` rowwise, while the embeddings and the tied lm_head stay
replicated. TP skips the MoE blocks, which EP owns.

## Packing

Packed documents are isolated on every backend without any Halo patch. The model forward passes `position_ids`
to the mask construction, and through the layer kwargs to the attention interface, which is what engages both
the dense packed mask and the flash varlen path. `tests/cpu/models/test_cohere2_moe_support.py` pins this
plumbing. If transformers ever drops it, the spy test fails and the family needs the position-ids injection
Zaya runs (`install_packed_position_ids_injection`).

The shipped config keeps `packing: false` to stay on its memory-validated shape. Text-only datasets use the
text pipeline, which supports packing, but image datasets use the VLM processor pipeline, which rejects it.

## Loading and serving

- No lazy load of the Command A+ checkpoint has been checked against `from_pretrained`, so lazy loading is off
  (`supports_lazy_loading=False` on its spec) and every load goes through `from_pretrained`. Each rank
  admitted at a time stages the full set of experts in host memory. The number of ranks that do this at once
  is bounded by `max_concurrent_loading`
  ([ParallelismArguments](../reference/configuration-reference.md#parallelismconfig)).
- A gathered save is written in the hub namespace
  ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)): the SigLIP tower is under
  `model.vision_tower.vision_model.*`, and the text tower is under `model.language_model.*`, with the fused
  expert pair. There is no `lm_head.weight`, because the head is tied.

    vLLM 0.32.0 registers both `Cohere2VisionForConditionalGeneration` and `Cohere2MoeForCausalLM`. Its
    weight loader reads the save as it was written, including the fused pair. It only takes the tower
    with its `vision_model` level, so if a tower key is flattened, the load raises. A top-level
    `lm_head.weight` in the composite raises too.

    The Cohere2 MoE model in vLLM computes logits from the input embeddings, so if training untied the
    head, the export does not load as the composite, while the text-only class drops the head and
    serves the tied one without an error.

    SGLang 0.5.22 also registers both. Its tower loader takes either spelling, but its Cohere2 expert
    loader only reads per-expert keys and drops the fused pair without an error, so run
    `unfuse_moe_experts.py` first.

    Both verdicts come from the pinned engines' loaders, but no export of this family has been served
    end to end.
- RL weight sync is refused as soon as the script has read the config, by the spec's
  `weight_sync_refusal`, because no end-to-end sync has been validated on either pinned engine
  ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).
- Liger is used for the fused SwiGLU (`Cohere2MoeMLP`, the dense and shared-expert path), cross-entropy,
  and the norm if the checkpoint sets `rms_norm_eps`. On a text-only `cohere2_moe` checkpoint the fused loss is
  available too, and is off by default ([Liger Kernels](../optimization/liger-kernels.md#supported-models)).

## Configs

`examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml` is text-only SFT of the VLM checkpoint at `ep8`. With `flash_attention_2`, `max_length: 1024` peaked at about 255 GiB out of the B300's 267.7 GiB, and 4096 ran out of memory when DeepEP resized its elastic buffer.

The recipe pins `model_revision` to the layout these numbers hold for. It leaves the attention setting unset, which makes the loader pick FA4 on Blackwell (128-wide heads, sliding window included). This shape has not been run under FA4.
