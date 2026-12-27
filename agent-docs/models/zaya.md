# Zaya (Zyphra/ZAYA1)

`ZayaForCausalLM` is Zyphra's 8.84B-parameter MoE. It has 16 routed experts, top-1 routing and about 760M active parameters. It uses CCA (Compressed Convolutional Attention), cross-layer EDA (Evolving Decision Adapter) router state, and a discard-bucket routing slot.

It is natively supported in Transformers (`transformers.models.zaya`), so you can load the family with no remote code and no revision pin.

See the [compatibility matrix](README.md#compatibility-matrix) for support per axis. You have to keep gradient checkpointing off in every mode ([Limitations](#limitations)).

The model has 40 `ZayaDecoderLayer`s, each one a CCA attention and a `ZayaSparseMoeBlock`, so every layer is MoE. The `layer_types` config field assigns a `hybrid` or `hybrid_sliding` type to each layer. This determines the mask, the per-layer `sliding_window` kernel argument, and the RoPE parameters.

The `rope_parameters` config field is a dict, keyed by layer type. If you pass a flat dict, it is stored as-is and the model fails to build with a bare `KeyError`.

The config raises if `num_experts_per_tok` is not `1`, and also if a `hybrid_sliding` layer has no `sliding_window`.

The default config has a hidden size of 2048, a `moe_intermediate_size` of 2048, a `router_hidden_size` of 256, a vocabulary of 262272, 8 attention heads and 2 KV heads at head_dim 128, `cca_time0` and `cca_time1` of 2, and `tie_word_embeddings: true`.

Zaya has an fp32 inter-layer residual. The default bf16 cast at the layer boundary would mismatch the recompute dtype. That is why the FSDP2 mixed precision policy needs `cast_forward_inputs=False`. To decide it, `_should_cast_forward_inputs` (`halo/distributed/fsdp.py`) looks at the `_fp32_interlayer_residual` class attribute. This attribute is stamped on the Zaya modeling class by the load patch.

## Checkpoint format

`Zyphra/ZAYA1-8B` on the hub (`main`) is already in the native format. It has 40 layers and stores the fused `model.layers.{N}.mlp.experts.gate_up_proj` as `[E, 2M, H]` and `down_proj` as `[E, H, M]`. You can load it as is.

`Zyphra/ZAYA1-8B-legacy` is the pre-native format. It has 80 alternating layers and stores the experts one at a time, as `zaya_block.experts.local_experts.{i}.linear_fc{1,2}`.

Transformers cannot read the legacy format. If you want a vocabulary-patched model to train from, derive it from `main` instead, with `scripts/before_training/patch_vocab.py`.

## EP layer

`EPZayaMoELayer` (`halo/distributed/expert_parallel/families/zaya.py`) wraps `ZayaSparseMoeBlock` (router and experts).

- `ZayaRouter` carries the cross-layer EDA state, which means that the router output of layer N is used in layer N+1. The forward returns `(expert_output, prev_router_hidden_states)` with the EDA state attached, as `ZayaSparseMoeBlock` does.

    This state is the only gradient path from the routing loss of layer N+1 to `router.down_proj` and `router_states_scale` in layer N. If you detach it, the EP path silently trains on a different router objective than plain FSDP2.

    If you cut this gradient path, the gradients of those parameters move by about 1e-2 relative, against a floor of about 1e-7 left by the fp32 dispatch boundary. `tests/cpu/parallelism/test_zaya_ep_eda_gradient.py` pins this.

- The router outputs `num_experts + 1` logits per token, where the extra logit corresponds to a discard slot, a learned "send to nowhere" bucket. `ZayaRouter.forward` forces all tokens routed to this slot to have weight 0 and expert index 0 before returning. Under EP (`ep_size > 1`), the EP layer dispatches those zero-weight picks as `-1`, which is DeepEP's "no expert", so the all-to-all never sends them to the rank that owns expert 0. At ep1, nothing is dispatched and the masking done upstream stands.
- Only top-1 routing is supported, which is enforced by the config.
- The weights are stored in the fused `gate_up_proj [E, H, 2M]` and `down_proj [E, M, H]` layout, using the matmul convention, and are transposed when loaded from the checkpoint. The checkpoint uses the `[E, 2M, H]` and `[E, H, M]` layout. The computation is SwiGLU on top of Grouped GEMM.
- The base fused path handles loading and saving, including lazy safetensors loading where each rank only reads its own expert slice. The gathered save emits the two native fused tensors per layer, which can be loaded back in with `from_pretrained`. The loader's structural probe declines a per-expert checkpoint in the `-legacy` layout.
- Routing replay is unsupported (`supports_routing_replay=False` on `ZAYA`), because the EDA state makes a replayed forward non-reproducible.

vLLM 0.32.0 has no native Zaya implementation. If you serve an exported checkpoint, it still resolves through vLLM's transformers backend, and Halo does not validate the generation quality of this family on that path.

RL weight sync is refused at construction on both engines, for different reasons. In vLLM, there is no native served model that the broadcast can land in. In SGLang 0.5.22, the `zaya` loader expects the pre-transformers-5.14 per-expert checkpoint (`zaya_block.experts.local_experts.N.linear_fc1`), not the native fused layout that the trainer holds ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Limitations

Gradient checkpointing is not available in any mode. Although upstream says that it supports it, on the CUDA 13.2 image the backward pass fails with `cuDNN error: CUDNN_STATUS_INTERNAL_ERROR` when it recomputes through the `nn.Conv1d` pair in CCA (`conv_qk_depthwise` and `conv_qk_grouped`). The underlying problem is environmental.

`halo/models/families/zaya.py` therefore contains `patch_zaya_gradient_checkpointing_refusal`. It clears `ZayaPreTrainedModel.supports_gradient_checkpointing` so that `gradient_checkpointing_enable` raises, rather than you finding out deep in the first backward pass.

EP separately refuses per-layer gradient checkpointing (`ZAYA.supports_gradient_checkpointing=False`), because the combination of the cross-layer `prev_router_hidden_states` and a per-layer checkpoint re-wrap causes a polynomial recompute cascade in the backward pass.

TP is also unavailable. This model has `num_key_value_heads=2`, so `tp_size=2` is the only value that divides it evenly. CCA also replaces QKV with `q_proj`, `k_proj`, `v_proj_current` and `v_proj_delayed`, plus an `nn.Conv1d` stack. There is no DTensor sharding primitive for that stack. Upstream does not ship a `base_model_tp_plan`, so the error Halo raises is the only way to get a clear rejection. EP already shards the expert parameters, which dominate the model, so there is no TP wrapper.

CP is not supported. The CCA convolutions run over the sequence axis, and the delayed `v_proj_delayed` shifts each token's value to the previous timestep. Both of these break Ulysses partitioning at the chunk boundaries. There is no handshake for the receptive field of the convolution, which crosses them, and with the delay, a sequence element would have to come from another rank.

PP is also refused (`ZAYA_PP`). The fp32 residual stream and the accumulating EDA router state both cross every layer boundary, and the single-activation pipeline contract has no support for a two-tensor, mixed-dtype boundary ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

For ETP, Zaya uses the shared fused-GLU helper. It stores the gate and up halves as separate shards when `expert_tp_size > 1`, so that each rank has matching intermediate positions. The router, which owns the EDA state, and the masking of the discard slot are still replicated and FSDP-managed.

EP+ETP without GC has the same constraints as plain EP.

## Document isolation under packing

Every mixer is isolated on every backend. `ZayaModel.forward` accepts `position_ids` but never passes them to its layers. For the duration of the model forward, `patch_zaya_packed_document_isolation` (`halo/models/families/zaya.py`) therefore stashes them on each attention module and each CCA projection:

- Attention on the dense backends gets a packed mask that is built from `position_ids` at the model level. On flash, the patch's registry view re-injects them into the flash interface. Without this, a packed row would run as a single causal sequence.
- In CCA, upstream lets the first tokens of a document read the last tokens of the previous one. It applies the q/k conv pair (depthwise, then grouped, kernel 2 each) as two `nn.Conv1d` over the whole row, and then shifts the delayed value by one token. The patched projection folds the two conv weights into one grouped map for each input shift, and applies that map to the q/k states shifted by that amount, zeroing the tokens before the document start. It also resets the delayed value at every document start to the state it has at the start of the row, so each document reads as it would if it were alone.

    On a single-document row, the patch computes the same arithmetic as upstream, and matches it in fp64 for both values and gradients.

    In bf16, the patch replaces the upstream conv with three small GEMMs. It has the same error against fp64 as the upstream conv (6.8e-3 relative on a ZAYA1-8B projection, both measured on CPU). It also keeps the two shifted q/k copies for backward, so it uses about 3 KiB more activation per token per layer than the upstream conv pair (7.9 against 5 KiB).

Cached decoding goes through upstream's path. A cached prefill, however, uses the patched one, which produces the same conv and recurrent state. The patched forward raises if there is an adapter on `conv_qk_depthwise` or `conv_qk_grouped`, because it would bypass that adapter.

## Router balancing

There is no aux loss in `ZayaForCausalLM`. Its `ZayaRouter` has a persistent fp32 `balancing_biases` buffer instead, `num_experts + 1` wide, which it adds to the detached gating probabilities before top-1 selection. The routed weight and its gradient still come from the unbiased path, so the bias only steers which expert is chosen. The buffer is persistent, so it is saved and restored with every checkpoint. If there is no periodic update, the biases stay at their initial values.

`moe_balancing: auto` resolves to `bias_update`. The DeepSeek-V3 auxiliary-loss-free update, `b_i ← b_i + γ·sign(mean_count − count_i)`, is applied to this buffer by [`BalancingBiasCallback`](../training-methods/callbacks.md#balancingbiascallback).

`count_i` is the number of tokens that were routed to expert *i* in the last optimizer step, summed over the DP/EP ranks. The gate masks discarded picks to index 0 with weight 0. The load recorder then re-points them to the last slot in the counter. That way they don't inflate the count for expert 0 or the mean over the real experts. `mean_count` is that mean.

The update is sign-only, with a tiny γ. The bias of the discard slot is clamped.

These counts are produced by `patch_zaya_router_load_recording` in `halo/models/families/zaya.py`, which wraps `ZayaRouter.forward` and scatter-adds the router's own indices. Both EP and plain FSDP2 use the same mechanism, because in both cases the gate is left intact.

```yaml
moe_balancing: auto              # resolves to bias_update for Zaya
router_balancing_rate: 1.0e-3    # gamma; only used when bias_update is active
```

## Kernels

- The attention kernel is configurable: FA2, FA3 and FA4 are supported. If a config doesn't set it (which is the case for the shipped ones), the loader picks FA4 on Blackwell and FA3 on Hopper. All three kernels keep packed documents isolated ([Document isolation under packing](#document-isolation-under-packing)).
- Grouped GEMM (`F.grouped_mm`) is used by default on SM90+. You can disable it with `use_grouped_gemm: false`.
- Upstream Liger doesn't have a `zaya` applier, so Halo covers the family from its own spec (`halo/model_loading/liger/family_specs.py`). By default it enables the fused loss and Liger's RMSNorm. CE is disabled when the fused loss is enabled.

    The fused loss avoids materializing the `[B*S, 262272]` logits plane, which is about 17 GB at batch 1, `S=32k`, so `b=1,S=32k` and `b=2,S=16k` fit.

    Liger's RoPE is not swapped in, because Zaya's RoPE is partial rotary (`rope_parameters` has `partial_rotary_factor: 0.5` for each layer type). Liger's GLU is not swapped in either, because the EP layer replaces the whole MoE block, GLU included.

- `torch.compile` is untested and off by default. Expect graph breaks at DeepEP dispatch boundaries.

## Configs

| Config | EP | Notes |
|---|:--:|---|
| `examples/sft/zaya/zaya-1-8b-ultrachat.yaml` | — | Plain FSDP2, 16K packed rows |
| `examples/sft/zaya/zaya-1-8b-ultrachat-ep.yaml` | 8 (2 of 16 experts per rank) | 16K packed rows |

These two configs both set `gradient_checkpointing: false` and `output_router_logits: false`. They pack rows of 16,384 tokens, and use `gradient_accumulation_steps: 4`, so each rank processes 65,536 tokens per optimizer step.

A row takes about 50 GB of activations, so it fits on an 80 GB GPU alongside EP8's state, which takes about 11 GB.

With plain FSDP2 on eight GPUs, which has about 27 GB of state, you need a B200 or B300 at 16K. Since gradient checkpointing is refused, on 80 GB GPUs you have to use half the `max_length` and twice the gradient accumulation.

On a single GPU, the state alone takes about 72 GB, so there is no fallback on 80 GB GPUs. A single-GPU run needs a B200 or B300 (about 102–124 GB at 16K).

Two of these fits were measured over three steps at 16K on eight B300s, where EP8 peaked at 66 GiB reserved per GPU and FSDP2 at 80 GiB. The others are computed, not measured.

For long-context EP runs, you can raise `max_length` further, for example to 32K with `gradient_accumulation_steps: 2`, because the fused loss avoids materializing the logits tensor.

## Checkpoint save

The general save, merge and resume mechanics are in [Checkpoints & Resume](../reference/checkpoints.md). Zaya needs no family-specific conversion, because the EP gather reconstructs the two fused expert tensors per layer in the on-disk convention, which is the same format that the hub serves and `from_pretrained` reads.

`save_sharded_ep: true` also works, and `merge_ep_shards.py` reconstructs the same layout from the shards. The family-independent limits on sharded saves (no ETP, no CP, no expert LoRA, one EP group) are in [Checkpoints & Resume](../reference/checkpoints.md).
