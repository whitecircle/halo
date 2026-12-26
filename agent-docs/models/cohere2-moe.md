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

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Pipeline parallelism
refuses the shipped checkpoints at the tie gate, before the registry check, because they tie `lm_head` to
`embed_tokens`.

`tests/gpu/parallelism/test_moe_all_parallelism.py --family cohere2_moe` covers ep8, cp8, tp8, ep8+cp2,
ep8+tp2, etp8 and ep2+etp4 on a tiny synthetic checkpoint. The EP=2 equivalence, SFT and CPU contract
suites are `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family cohere2_moe`,
`tests/gpu/trainers/sft/test_sft_ep_roundtrip.py --family cohere2_moe` and
`tests/cpu/models/test_cohere2_moe_support.py`.
LoRA is verified on the tiny model by `tests/gpu/trainers/lora/test_lora_merged_save_resume.py --family cohere2_moe`
(expert and mixed adapters at ep2, ep1 and ep2+cp2, merged save and exact resume). No LoRA has run at
full scale.

## EP layer

`EPCohere2MoELayer` (`halo/distributed/expert_parallel/families/cohere2_moe.py`) replaces
`Cohere2MoeSparseMoeBlock`. Layers whose `mlp_layer_types` entry is `dense` instantiate a plain MLP
and are never wrapped.

- `Cohere2MoeTopKRouter` picks top-k on the raw logits, then activates only the selected scores, with
  softmax over the k scores or with sigmoid and `norm_topk_prob` renorm. The EP layer re-derives
  exactly that from the router's logits. It still calls the router module, so the HF `router_logits`
  recorder keeps firing.

- This architecture has no bias slot, so `moe_balancing: bias_update` raises. It has no `router_aux_loss_coef`, and its
  loss never reads `router_logits`, so `aux_loss` cannot work either. `auto` resolves to `none` with a warning, and an
  explicit `bias_update_transient` is the trainer-only opt-in
  ([balancing modes](../training-methods/callbacks.md#moe-balancing-modes)).

- The routed experts are `Cohere2MoeExperts`, with fused `gate_up_proj [E, 2I, H]` and
  `down_proj [E, H, I]`. Qwen3.5 and GLM-4 use the same layout, so the shared fused-GLU helpers run its
  compute with grouped GEMM in 2 calls and the fused SwiGLU Triton combine.
- The shared experts are one fused `Cohere2MoeMLP` of intermediate size `intermediate_size *
  num_shared_experts`, replicated per rank and combined after the DeepEP combine by `sum` or `average`.
  Under `average` the EP layer scales the summed output by 0.5.
- The hub stores one tensor per expert (`experts.{i}.{gate,up,down}_proj.weight`), which
  transformers fuses on load and reverts on save. The gather emits the fused pair, and
  `scripts/after_training/unfuse_moe_experts.py` rewrites a gathered save into the hub's per-expert
  layout.

## CP wrapper

`Cohere2MoeUlyssesAttention` (`halo/distributed/context_parallel/families.py`) replaces
`Cohere2MoeAttention` on the optimized `[B, S, H, D]` path. It applies RoPE only where the HF layer
does, on sliding-window layers and under the `force_rope` dense-prefix override. Full-attention
layers otherwise pass Q and K through untouched (NoPE). The rotary is the interleaved GPT-J form in
fp32, matching `apply_rotary_pos_emb` bit-for-bit in bf16. The real checkpoint has 8 KV heads, so
`cp_size` is capped at 8. CP requires a flash attention implementation.

## TP

TP is selective. `Cohere2MoeAttention` is in `TP_SHARDABLE_ATTENTION_CLASSES`, so `q_proj`, `k_proj`
and `v_proj` are sharded colwise and `o_proj` rowwise, while the embeddings and the tied lm_head stay
replicated. TP skips the MoE blocks, which EP owns.

## Packing

Packed documents are isolated on every backend without a Halo patch. The model forward feeds `position_ids`
into mask construction and passes them through layer kwargs to the attention interface, so both the dense
packed mask and the flash varlen path engage. `tests/cpu/models/test_cohere2_moe_support.py` pins this
plumbing, so if transformers drops it, the spy test fails and the family needs the position-ids injection Zaya
runs (`install_packed_position_ids_injection`).

A text-only dataset uses the text pipeline, where packing is supported, while an image dataset uses
the VLM processor pipeline, which rejects it. The shipped config keeps `packing: false` to stay on
its memory-validated shape.

## Loading and serving

- No lazy load of the Command A+ checkpoint has been checked against `from_pretrained`, so lazy loading
  is off (`supports_lazy_loading=False` on its spec) and every load routes through `from_pretrained`.
  Each rank admitted at a time stages the whole expert set in host memory, and `max_concurrent_loading` bounds
  how many do ([ParallelismArguments](../reference/configuration-reference.md#parallelismconfig)).
- A gathered save writes the hub namespace
  ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)): the SigLIP tower under
  `model.vision_tower.vision_model.*`, the text tower under `model.language_model.*`, no
  `lm_head.weight` (the head is tied), and the fused expert pair.

    vLLM 0.32.0 registers `Cohere2VisionForConditionalGeneration` and `Cohere2MoeForCausalLM`, and its
    weight loader reads the save as written, fused pair included. It takes the tower only with its
    `vision_model` level, so a flattened tower key raises. A top-level `lm_head.weight` in the
    composite raises too. Its Cohere2 MoE model computes logits from the input embeddings, so an export
    whose training untied the head does not load as the composite, while the text-only class drops the
    head and serves the tied one without an error.

    SGLang 0.5.22 registers both too, but its Cohere2 expert loader reads per-expert keys only and
    drops the fused pair without an error, so run `unfuse_moe_experts.py` first. Its tower loader takes
    either spelling.

    Both verdicts come from the pinned engines' loaders, but no export of this family has been served
    end to end.
- RL weight sync is refused right after the script reads the config (the spec's `weight_sync_refusal`),
  because no end-to-end sync has been validated on either pinned engine
  ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).
- Liger covers the fused SwiGLU (`Cohere2MoeMLP`, i.e. the dense and shared-expert path), cross-entropy,
  the norm when the checkpoint sets `rms_norm_eps`, and, on a text-only `cohere2_moe` checkpoint, the
  fused loss ([Liger Kernels](../optimization/liger-kernels.md#supported-models)).

## Configs

`examples/sft/cohere2_moe/command-a-plus-ultrachat-ep.yaml` runs text-only SFT of the VLM checkpoint at `ep8`. Under `flash_attention_2`, `max_length: 1024` peaked at about 255 GiB of the B300's 267.7 GiB, and 4096 ran out of memory when DeepEP resized its elastic buffer. The recipe pins `model_revision` to the layout these numbers hold for and leaves attention unset, so the loader picks FA4 on Blackwell (128-wide heads, sliding window included). This shape has not been run under FA4.
