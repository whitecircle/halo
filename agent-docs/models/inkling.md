# Inkling

Thinking Machines' `InklingForConditionalGeneration` (`thinkingmachines/Inkling-Small`, 266B total / 12B active) is a multimodal MoE that routes to 256 experts with top-6 selection beside 2 always-on shared experts, at hidden 4096. Of its 42 layers, 40 are MoE: `dense_mlp_idx: 2` keeps the first two dense.

Attention is hybrid sliding, with 5 sliding layers to 1 full (period 6). It has no RoPE, and position enters as an additive relative-logits bias. Depthwise causal short convolutions (`InklingShortConvolution`) are applied to the projected K/V and around each decoder sublayer.

Transformers ships `transformers.models.inkling` natively ([the image's pin](../infrastructure/docker.md#image-matrix)), so no remote code is needed. The composite config's `model_type` is `inkling_mm_model` and the text config's is `inkling_text`. There is no bare `inkling` spelling.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. The architecture itself rules out CP and TP ([why](#why-cp-and-tp-are-out)). Pipeline parallelism splits the text tower on whole six-layer `layer_types` periods and refuses packing regardless of `allow_cross_document_linear_attention` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)). LoRA is verified on the tiny model only, where `test_lora_merged_save_resume.py --family inkling_text` runs expert and mixed adapters at ep2 and ep1 through a merged save and an exact resume.

## EP layer

`EPInklingMoELayer` (`halo/distributed/expert_parallel/families/inkling.py`) claims `InklingMoE` / `model_type: inkling_mm_model`, `inkling_text`. Its routed experts are fused `gate_up_proj`/`down_proj` tensors, so the base fused-GLU storage and gather apply unchanged. A sharded EP save of the released composite is refused, because the load renames tensors and `merge_ep_shards.py` cannot rename them back.

The same is true for ETP, whose split-shard path and token-space partial-sum reduce are validated by `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family inkling_text --expert-tp-size 2`. The manifest registers it as EP+ETP on 4 GPUs, but if you launch it by hand with `--nproc_per_node=2`, it runs pure ETP. The 2 shared experts are replicated on every ETP rank. Two family quirks keep the EP layer from subclassing GLM-4's:

- **Joint routed+shared normalization.** `InklingTopkRouter` emits `n_routed_experts + n_shared_experts` logits from one projection and normalizes the routed top-k and the shared experts jointly (`logsumexp` over `top_k + n_shared` logits), so the shared experts compete for probability mass.

    The shared FFN is scaled by its resulting share (`gammas`), an extra argument `EPSharedExpertsMoELayerBase`'s shared-expert call cannot pass, so the EP layer runs the shared leg itself.

    The 2 shared experts are a single batched FFN over raw 3-D weights, with no `nn.Linear` projections, so [low precision](../optimization/low-precision-moe-kernels.md) never reaches them. They train in bf16 under `lowp_precision`, and the load logs a warning naming them, while the routed experts and the two dense layers take the format.

- **Selection vs gating split.** Selection runs on `sigmoid(routed_logits) + e_score_correction_bias`, whose second term is a learned routing bias the family ships. The logits are multiplied in fp32, as in the release. `moe_balancing: bias_update` adds its balancing bias on top for selection only, and the returned weights still come from the unbiased logits.

    The causal-LM loss never reads `router_logits`, so there is no aux-loss path and `moe_balancing: auto` resolves to `bias_update`.

The spec's `weight_sync_refusal` refuses online and async GRPO, because no sync into either pinned engine's Inkling loader has been validated. An EP-gathered save of the composite writes the hub's own namespace, `model.llm.*` with the interleaved fused `w13_weight` ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)).

## Loading

The release's MTP tail (`model.mtp.*`, eight layers) is dropped at load, and the exports carry none, so `method=mtp` refuses them. `mtp_loss_weight` also [refuses the family](../optimization/mtp-heads.md).

The hub config spells the expert width `intermediate_size: 2048` beside `dense_intermediate_size: 16384`. transformers 5.26 reads those as `moe_intermediate_size` 2048 and `intermediate_size` 16384, so a run needs no override: the built expert tensors match the hub's shard shapes.

The checkpoint ships Thinking Machines' original namespace (`model.llm.*`, `attn.wq_du`, interleaved `experts.w13_weight`), which transformers converts inside `from_pretrained` (`transformers/conversion_mapping.py`, keyed `inkling_mm_model`).

The lazy loaders plan their keys on the same declarative entries as `from_pretrained`, then translate the converters into a closed op vocabulary (de-interleave, chunk) and apply it at materialization, after the ranged per-expert read. A text-only artifact (an `InklingTextConfig` over the composite's weights) gets no conversions from transformers, so it takes the composite entries the family spec declares in `hub_conversion_keys`. The default lazy path therefore loads the hub checkpoint directly, and each rank reads only its expert slice. `tests/gpu/parallelism/ep/test_lazy_load_inkling.py` pins the result bitwise against `from_pretrained`.

The `from_pretrained` fallback materializes the full checkpoint, 532 GB for Inkling-Small, on each concurrently loading rank, so `max_concurrent_loading: 4` peaks at about 2.1 TB of host RAM.

The family's fp32 pins (`_keep_in_fp32_modules_strict`) are the short convolutions (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`), the router's `gate.global_scale`, and its `e_score_correction_bias` buffer. Every training loader casts the pinned parameters to the run dtype but keeps the buffer fp32 ([Load precision](README.md#load-precision)), so the short convolutions train in bf16 unless the run keeps fp32 masters. The multi-node runs below trained them in bf16.

## Why CP and TP are out

- **Packing.** The attention layers isolate packed documents, but the four depthwise convolutions per layer do not: the modeling reads `seq_idx`, but its conv call sites never forward kwargs, so no collator emission can reach them. `packing` and `padding_free` are refused unless you set `allow_cross_document_linear_attention: true` to accept that mixing ([Document isolation](../data/collators.md#document-isolation-under-packing)).
- **CP.** `InklingShortConvolution` runs over the sequence axis, so a CP shard cuts its receptive field at every chunk boundary, as on LFM-2 and Zaya. The additive relative-logits bias also cannot pass through `flash_attn_func`, which the Ulysses path is built on (`_supports_flash_attn = False` upstream). Validation rejects the conv class by name.

- **TP.** The selective-TP planner shards q, k, v and o structurally, but Inkling's attention has per-layer head geometry (`swa_*` on sliding layers), sequence convolutions on the projected K/V, and a per-head `rel_logits_proj`, none of which the planner can shard. If a plan shards no attention layer, the error names the class.

## Multimodal training

The composite class trains under EP. Patching finds `InklingMoE` under `model.language_model`, and the
vision and audio towers stay replicated, FSDP-managed modules. A batch carrying an image, with its pixel
features scattered at the `image_token_id` placeholders, backpropagates into the vision tower alongside
the expert shards (`tests/gpu/parallelism/ep/test_ep_vlm_inkling.py`, EP=2 against the undistributed
composite).

Image-text SFT uses the VLM data path (`VLMDataCollator` with `processing_inkling`). The multi-node runs below
trained text-only data through the same class. CP rejects this class, so multimodal training runs under EP and
ETP only.

## Multi-node EP

532 GB of bf16 weights do not fit node-local EP=8 alongside full-FT optimizer states, so Inkling-Small trains at `expert_parallel_size: 16` with `ep_scope: global` on 2×8 B300. These points were measured on that topology on Halo 1.0.0 or earlier:

- Keep `per_device_train_batch_size × max_length` within the cross-node Gin dispatch cap of 8192 tokens per rank (`HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK`, [DeepEP](../infrastructure/deepep.md)), however the rows are formed. The shipped config runs batch 2 at 4096 tokens, exactly at the cap.
- Grouped GEMM and the auto SM count (the 24-SM zero-division fallback) run clean at Inkling's shapes. If the first cross-node combine times out intermittently, pin `HALO_DEEPEP_NUM_SMS=16`, because fewer channels shrink the barrier race window.
- One step takes 3.7-4.1 s at batch 2 × 4096 with per-batch padding. This is about 9,400 attended tok/s globally (about 590 per GPU), and the peak is about 246 GB of the 288 GB card. The DeepEP arena grew during the runs without instability.

## Configs

`examples/sft/inkling/inkling-small-multinode-ep16.yaml` runs EP=16 across 2 nodes, with 16 of the 256 experts per rank. Two settings matter here:

- `attn_implementation: sdpa`, because Inkling has no FA dispatch and the Blackwell auto-select would fall back per rank. Every attention call also passes the dense relative bias, which the class declares by not being backend-compatible, so the sliding layers stay on SDPA rather than `sdpa_flex_sliding`.
- `pad_token: "<|unused|>"`, because the tokenizer ships no pad token and id 199998 is a dedicated special token that never appears in text.

Liger covers Inkling's RMSNorm and cross-entropy, and the config runs it. The MLP and head stay eager, because `InklingMLP` scales its output by a trained `global_scale` and the head divides by `logits_mup_width_multiplier` and truncates to `unpadded_vocab_size` before the loss. There is no rotary to fuse.

The division and the cut are the family's declared head transform (`halo/models/head_transform.py`), so offline GRPO's `use_chunked_grpo_logprobs` sweep applies them too.

Inkling loads as a `ConditionalGeneration` class, but the data path follows the run: a text-only SFT run takes the text pipeline, so `packing` is available here under `allow_cross_document_linear_attention: true` ([SFT](../training-methods/sft.md#vision-language-models)).

The shipped config sets `packing: false`. Packed rows would attend the full 8192 tokens per rank per step, while the measurement above ran at about 2.3k real tokens and peaked at 246 of 288 GB. Packing would also let the depthwise convolutions cross document boundaries.

On the CPU, `tests/cpu/models/test_inkling_support.py` covers registration and router parity, joint normalization included. The GPU gates are `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family inkling_text` (with and without `--expert-tp-size 2`), `tests/gpu/parallelism/ep/test_ep_vlm_inkling.py` and `tests/gpu/trainers/lora/test_lora_merged_save_resume.py` (`--family inkling_text`).
