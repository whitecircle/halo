# Zaya (Zyphra/ZAYA1)

`ZayaForCausalLM` is Zyphra's 8.84B-parameter MoE (16 routed experts, top-1, about 760M active) with CCA (Compressed Convolutional Attention), cross-layer EDA (Evolving Decision Adapter) router state, and a discard-bucket routing slot. It is natively supported in Transformers (`transformers.models.zaya`), so the family loads with no remote code and no revision pin.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. Every mode runs with gradient checkpointing off ([Limitations](#limitations)).

The model stacks 40 `ZayaDecoderLayer`, each one CCA attention plus a `ZayaSparseMoeBlock`, so every layer is MoE. `layer_types` assigns `hybrid` or `hybrid_sliding` to each layer, which selects the mask, the per-layer `sliding_window` kernel argument, and the RoPE parameters. `rope_parameters` is a dict keyed by layer type. A flat dict is stored as-is and fails at model build with a bare `KeyError`.

`num_experts_per_tok` must be `1`, and the config raises otherwise. It also raises for a `hybrid_sliding` layer with no `sliding_window`. The config defaults are hidden size 2048, `moe_intermediate_size` 2048, `router_hidden_size` 256, vocabulary 262272, 8 attention heads with 2 KV heads, head_dim 128, `cca_time0` and `cca_time1` 2, and `tie_word_embeddings: true`.

FSDP2 requires `cast_forward_inputs=False` in its mixed-precision policy, because Zaya carries an fp32 inter-layer residual and the default bf16 cast at the layer boundary would mismatch the recompute dtype. `_should_cast_forward_inputs` (`halo/distributed/fsdp.py`) reads the `_fp32_interlayer_residual` class attribute that the load patch stamps on the Zaya modeling class.

## Checkpoint format

`Zyphra/ZAYA1-8B` `main` on the hub is already in the native format. It has 40 layers and fused `model.layers.{N}.mlp.experts.gate_up_proj` `[E, 2M, H]` and `down_proj` `[E, H, M]`, so you can load it directly.

`Zyphra/ZAYA1-8B-legacy` keeps the pre-native layout, 80 alternating layers with per-expert `zaya_block.experts.local_experts.{i}.linear_fc{1,2}`, which transformers cannot read. If you need a vocabulary-patched training base, derive it from `main` instead (`scripts/before_training/patch_vocab.py`).

## EP layer

`EPZayaMoELayer` (`halo/distributed/expert_parallel/families/zaya.py`) wraps `ZayaSparseMoeBlock` (router and experts).

- `ZayaRouter` carries cross-layer EDA state, so the router output of layer N is used in layer N+1. The forward returns `(expert_output, prev_router_hidden_states)` with the EDA state attached, as `ZayaSparseMoeBlock` does.

    This state is the only gradient path from layer N+1's routing loss to layer N's `router.down_proj` and `router_states_scale`. Detaching it would silently train the EP path on a different router objective than plain FSDP2. Severing it moves those gradients by about 1e-2 relative, against a floor of about 1e-7 left by the fp32 dispatch boundary. `tests/cpu/parallelism/test_zaya_ep_eda_gradient.py` pins this.

- The router emits `num_experts + 1` logits, the extra one being a discard slot, a learned "send to nowhere" bucket. `ZayaRouter.forward` masks tokens routed to it to weight 0 and index 0 before returning. Under EP (`ep_size > 1`), the EP layer dispatches those zero-weight picks as `-1`, DeepEP's "no expert", so the all-to-all never sends them to expert 0's rank. At ep1 nothing is dispatched and the upstream masking stands.
- Routing is top-1 only, which the config enforces.
- The weights are stored as fused `gate_up_proj [E, H, 2M]` and `down_proj [E, M, H]` in matmul convention, transposed on load from the checkpoint's `[E, 2M, H]` and `[E, H, M]`. Compute is SwiGLU on Grouped GEMM.
- The base fused path handles both loading and saving, including lazy safetensors loading (each rank reads only its expert slice). The gathered save emits the two native fused tensors per layer, which `from_pretrained` reads back. The loader's structural probe declines a per-expert checkpoint in the `-legacy` layout.
- Routing replay is unsupported (`supports_routing_replay=False` on `ZAYA`), because the EDA state makes a replayed forward non-reproducible.

vLLM 0.32.0 ships no native Zaya implementation. An exported checkpoint still resolves through vLLM's transformers backend, whose generation quality for this family Halo does not validate.

RL weight sync is refused at construction on both engines, for different reasons. vLLM has no native served model for the broadcast to land in. SGLang 0.5.22's `zaya` loader reads the pre-transformers-5.14 per-expert checkpoint (`zaya_block.experts.local_experts.N.linear_fc1`), not the native fused layout the trainer holds ([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Limitations

Gradient checkpointing is unavailable in every mode. Although upstream claims support, `patch_zaya_gradient_checkpointing_refusal` (`halo/models/families/zaya.py`) clears `ZayaPreTrainedModel.supports_gradient_checkpointing`, so `gradient_checkpointing_enable` raises rather than failing deep in the first backward. The underlying problem is environmental: on the CUDA 13.2 image, backward recompute through CCA's `nn.Conv1d` pair (`conv_qk_depthwise` and `conv_qk_grouped`) fails with `cuDNN error: CUDNN_STATUS_INTERNAL_ERROR`.

EP refuses per-layer gradient checkpointing separately, via `ZAYA.supports_gradient_checkpointing=False`, because the combination of the cross-layer `prev_router_hidden_states` and a per-layer checkpoint re-wrap creates a polynomial backward recompute cascade.

TP is blocked by `num_key_value_heads=2`, which means only `tp_size=2` divides evenly, and by CCA, which replaces QKV with `q_proj`, `k_proj`, `v_proj_current` and `v_proj_delayed`, plus the `nn.Conv1d` stack, which has no DTensor sharding primitive. Upstream ships no `base_model_tp_plan`, so Halo's raise is the only clear rejection. EP already shards the expert parameters, which dominate the model, so there is no TP wrapper.

CP is not supported because the CCA convolutions run over the sequence axis and the delayed `v_proj_delayed` shifts each token's value to the previous timestep, and both break Ulysses partitioning at chunk boundaries. The conv receptive field crosses them with no handshake, and the delay would pull a sequence element from another rank.

PP is refused (`ZAYA_PP`), because the fp32 residual stream and the accumulating EDA router state both cross every layer boundary, and the single-activation pipeline contract has no two-tensor, mixed-dtype boundary ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

ETP uses the shared fused-GLU helper, which stores the gate and up halves as separate shards when `expert_tp_size > 1`, so each rank holds matching intermediate positions. The router, which owns the EDA state, and the discard-slot masking stay replicated and FSDP-managed. EP+ETP without GC has the same constraints as plain EP.

## Document isolation under packing

Every mixer is isolated on every backend. `ZayaModel.forward` accepts `position_ids` but never forwards them to its layers, so `patch_zaya_packed_document_isolation` (`halo/models/families/zaya.py`) stashes them on each attention module and each CCA projection for the duration of the model forward:

- In attention, the dense backends build a packed mask from `position_ids` at the model level. On flash, the patch's registry view re-injects them into the flash interface, without which a packed row runs as a single causal sequence.
- In CCA, upstream applies the q/k conv pair (depthwise then grouped, kernel 2 each) as two `nn.Conv1d` over the whole row, then shifts the delayed value by one token, so a document's first tokens read the previous document's last ones. The patched projection folds the two conv weights into one grouped map per input shift. It applies each map to the q/k states shifted by that much, with the tokens before the document start zeroed, and resets the delayed value to its row-start state at every document start, so each document reads as it would alone.

    On a single-document row the patch computes upstream's arithmetic and matches it in fp64 for values and gradients. In bf16 it replaces the upstream conv with three small GEMMs, and has the same error against fp64 as the upstream conv (6.8e-3 relative on a ZAYA1-8B projection, both measured on CPU). It keeps the two shifted q/k copies for backward, so it uses about 3 KiB more activation per token per layer than the upstream conv pair (7.9 against 5 KiB).

Cached decoding uses upstream's path, but a cached prefill uses the patched one, which writes the same conv and recurrent state. The patched forward raises on an adapter on `conv_qk_depthwise` or `conv_qk_grouped`, since it would be bypassed.

## Router balancing

`ZayaForCausalLM` does not compute an aux loss. Instead, `ZayaRouter` keeps a persistent fp32 `balancing_biases` buffer of width `num_experts + 1`, added to the detached gating probabilities before top-1 selection. The bias therefore steers which expert is chosen, while the routed weight and its gradient come from the unbiased path. Because the buffer is persistent, it is saved and restored with every checkpoint. Without a periodic update, the biases remain at their initial values.

`moe_balancing: auto` resolves to `bias_update`, and [`BalancingBiasCallback`](../training-methods/callbacks.md#balancingbiascallback) applies the DeepSeek-V3 auxiliary-loss-free update `b_i ← b_i + γ·sign(mean_count − count_i)` on that buffer.

`count_i` is the number of tokens routed to expert *i* over the last optimizer step, summed across DP/EP ranks. Discarded picks are masked to index 0 with zero weight by the gate, and the load recorder re-points them to the counter's last slot, so they inflate neither expert 0 nor the real-expert mean. `mean_count` is the mean over the real experts. The update is sign-only with a tiny γ, and the discard-slot bias is clamped.

These counts come from `patch_zaya_router_load_recording` (`halo/models/families/zaya.py`), which scatter-adds the router's own indices inside `ZayaRouter.forward`. EP and plain FSDP2 use the same mechanism, since both keep the gate intact.

```yaml
moe_balancing: auto              # resolves to bias_update for Zaya
router_balancing_rate: 1.0e-3    # gamma; only used when bias_update is active
```

## Kernels

- Attention uses FA2, FA3 or FA4. The shipped configs leave it unset, so the loader picks FA4 on Blackwell and FA3 on Hopper. Packed documents stay isolated on each label ([Document isolation under packing](#document-isolation-under-packing)).
- Grouped GEMM (`F.grouped_mm`) is the default on SM90+. Disable it with `use_grouped_gemm: false`.
- Upstream Liger has no `zaya` applier, so Halo covers the family from its own spec (`halo/model_loading/liger/family_specs.py`). It defaults to the fused loss and Liger's RMSNorm, and CE is off when the fused loss is on.

    The fused loss avoids materializing the `[B*S, 262272]` logits plane, which is about 17 GB at batch 1, `S=32k`, so `b=1,S=32k` and `b=2,S=16k` fit. RoPE is not swapped, because it is partial rotary (`rope_parameters` carries `partial_rotary_factor: 0.5` per layer type). No GLU is swapped, because the EP layer replaces the whole MoE block.

- `torch.compile` is untested and off by default. Expect graph breaks at DeepEP dispatch boundaries.

## Configs

| Config | EP | Notes |
|---|:--:|---|
| `examples/sft/zaya/zaya-1-8b-ultrachat.yaml` | — | Plain FSDP2, 16K packed rows |
| `examples/sft/zaya/zaya-1-8b-ultrachat-ep.yaml` | 8 (2 of 16 experts per rank) | 16K packed rows |

Both set `gradient_checkpointing: false` and `output_router_logits: false` and pack 16,384-token rows at `gradient_accumulation_steps: 4`, so each rank processes 65,536 tokens per optimizer step. A row takes about 50 GB of activations, which fits an 80 GB GPU alongside EP8's about 11 GB of state. Plain FSDP2 on eight GPUs (about 27 GB of state) needs B200/B300 at 16K. Since checkpointing is refused, on 80 GB GPUs it runs half the `max_length` at twice the accumulation. On one GPU the state alone (about 72 GB) leaves no 80 GB fallback, so a single-GPU run needs a B200/B300 (about 102–124 GB at 16K).

Three steps at 16K on eight B300s peaked at 66 GiB reserved per GPU under EP8 and 80 GiB under FSDP2. The other fits are computed, not measured. For long-context EP runs, you can raise `max_length` further (e.g. 32K at `gradient_accumulation_steps: 2`), since the fused loss avoids materializing the logits tensor.

## Checkpoint save

See [Checkpoints & Resume](../reference/checkpoints.md) for the general save / merge / resume mechanics. Zaya needs no family-specific conversion, because the EP gather reconstructs the two fused expert tensors per layer in the on-disk convention, the same format the hub serves and `from_pretrained` reads.

`save_sharded_ep: true` works, and `merge_ep_shards.py` reconstructs the same layout from the shards. The family-independent limits on sharded saves (no ETP, no CP, no expert LoRA, one EP group) are in [Checkpoints & Resume](../reference/checkpoints.md).
