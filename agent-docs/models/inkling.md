# Inkling

Thinking Machines' `InklingForConditionalGeneration` (`thinkingmachines/Inkling-Small`, 266B total / 12B active) is a multimodal MoE that routes to 256 experts with top-6 selection beside 2 always-on shared experts, at hidden 4096. Of its 42 layers, 40 are MoE: `dense_mlp_idx: 2` keeps the first two dense.

Attention is hybrid sliding, with 5 sliding layers to 1 full (period 6). It has no RoPE, and position enters as an additive relative-logits bias. Depthwise causal short convolutions (`InklingShortConvolution`) are applied to the projected K/V and around each decoder sublayer.

Transformers ships `transformers.models.inkling` natively ([the image's pin](../infrastructure/docker.md#image-matrix)), so no remote code is needed. The composite config's `model_type` is `inkling_mm_model` and the text config's is `inkling_text`. There is no bare `inkling` spelling.

The [compatibility matrix](README.md#compatibility-matrix) lists per-axis support. The architecture itself rules out CP and TP ([why](#why-cp-and-tp-are-out)). Pipeline parallelism splits the text tower on whole six-layer `layer_types` periods and refuses packing regardless of `allow_cross_document_linear_attention` ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)). LoRA is verified on the tiny model only, where `test_lora_merged_save_resume.py --family inkling_text` runs expert and mixed adapters at ep2 and ep1 through a merged save and an exact resume.

## EP layer

`EPInklingMoELayer` (`halo/distributed/expert_parallel/families/inkling.py`) claims `InklingMoE` / `model_type: inkling_mm_model`, `inkling_text`. A sharded EP save of the released composite is refused, because the load renames tensors and `merge_ep_shards.py` cannot rename them back. The routed experts use fused `gate_up_proj`/`down_proj` tensors, so the base class's fused-GLU storage and gather work unchanged.

They also work unchanged for ETP. Its split-shard path and token-space partial-sum reduce are validated by `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family inkling_text --expert-tp-size 2`. If you run this test by hand with `--nproc_per_node=2`, it runs as pure ETP, while the manifest registers it as EP+ETP on 4 GPUs. The 2 shared experts are replicated on every ETP rank.

There are two family quirks that keep the EP layer from subclassing GLM-4's:

- **Joint routed+shared normalization.** `InklingTopkRouter` produces `n_routed_experts + n_shared_experts` logits from a single projection. It normalizes the routed top-k and the shared experts together (`logsumexp` over `top_k + n_shared` logits), so the shared experts compete for probability mass.

    The shared FFN is scaled by its resulting share (`gammas`). The shared-expert call in `EPSharedExpertsMoELayerBase` doesn't have a way to pass this extra argument, so the EP layer runs the shared leg itself.

    [Low precision](../optimization/low-precision-moe-kernels.md) never reaches the 2 shared experts, because they are a single batched FFN that operates on raw 3-D weights, with no `nn.Linear` projections. Under `lowp_precision` they are trained in bf16, while the routed experts and the two dense layers take the format. The load logs a warning that names the shared experts.

- **Selection vs gating split.** Experts are selected on `sigmoid(routed_logits) + e_score_correction_bias`. The second term is a learned routing bias that comes with the family. The logits are multiplied in fp32, same as in the release. If you use `moe_balancing: bias_update`, this adds its own balancing bias on top, but only for selection. The weights that are returned still come from the unbiased logits.

    The causal-LM loss never reads `router_logits`, so there is no aux-loss path and `moe_balancing: auto` resolves to `bias_update`.

Online and async GRPO are refused by the spec's `weight_sync_refusal`, because a sync into either pinned engine's Inkling loader has not been validated. When you save the composite with an EP gather, it writes the hub's own namespace, `model.llm.*`, with the interleaved fused `w13_weight` ([Checkpoints](../reference/checkpoints.md#serving-on-vllm--sglang)).

## Loading

The MTP tail (`model.mtp.*`, eight layers) from the release is dropped at load, and the exports do not include it, so `method=mtp` refuses them. `mtp_loss_weight` also [refuses the family](../optimization/mtp-heads.md).

The hub config uses `intermediate_size: 2048` for the expert width, next to `dense_intermediate_size: 16384`. transformers 5.26 reads these as `moe_intermediate_size` 2048 and `intermediate_size` 16384, so no override is needed for a run. The built expert tensors match the shard shapes in the hub.

The checkpoint uses the original namespace from Thinking Machines (`model.llm.*`, `attn.wq_du`, interleaved `experts.w13_weight`). transformers converts it inside `from_pretrained` (`transformers/conversion_mapping.py`, keyed `inkling_mm_model`). The lazy loaders plan their keys based on the same declarative entries, then translate the converters into a closed op vocabulary (de-interleave, chunk) that they apply when materializing the weights, after the ranged per-expert read.

With the default lazy path, you can therefore load the hub checkpoint directly, and each rank only reads its expert slice. `tests/gpu/parallelism/ep/test_lazy_load_inkling.py` pins the result bitwise against `from_pretrained`. If the artifact is text-only (an `InklingTextConfig` over the composite's weights), transformers does not apply any conversions, and the artifact takes the composite entries that the family spec declares in `hub_conversion_keys`.

With the `from_pretrained` fallback, every rank that is loading at the same time materializes the full checkpoint. For Inkling-Small that is 532 GB, so `max_concurrent_loading: 4` peaks at about 2.1 TB of host RAM.

The family pins its short convolutions to fp32 (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`), as well as the router's `gate.global_scale` and `e_score_correction_bias` buffer (`_keep_in_fp32_modules_strict`). The buffer stays fp32 in every training loader, but the pinned parameters are cast to the run dtype ([Load precision](README.md#load-precision)). Unless the run keeps fp32 masters, the short convolutions therefore train in bf16, as they did in the multi-node runs below.

## Why CP and TP are out

- **Packing.** The attention layers isolate packed documents, but the four depthwise convolutions per layer do not: the modeling reads `seq_idx`, but its conv call sites never forward kwargs, so no collator emission can reach them. `packing` and `padding_free` are refused unless you set `allow_cross_document_linear_attention: true` to accept that mixing ([Document isolation](../data/collators.md#document-isolation-under-packing)).
- **CP.** `InklingShortConvolution` runs over the sequence axis, so a CP shard cuts its receptive field at every chunk boundary, as on LFM-2 and Zaya. The additive relative-logits bias also cannot pass through `flash_attn_func`, which the Ulysses path is built on (`_supports_flash_attn = False` upstream). Validation rejects the conv class by name.

- **TP.** The selective-TP planner shards q, k, v and o structurally, but Inkling's attention has per-layer head geometry (`swa_*` on sliding layers), sequence convolutions on the projected K/V, and a per-head `rel_logits_proj`, none of which the planner can shard. If a plan shards no attention layer, the error names the class.

## Multimodal training

The composite class trains under EP. The patching finds `InklingMoE` inside `model.language_model`, and the
vision and audio towers are FSDP-managed modules that stay replicated. If a batch contains an image, its pixel
features are scattered at the `image_token_id` placeholders, and it backpropagates into the vision tower as
well as the expert shards. See `tests/gpu/parallelism/ep/test_ep_vlm_inkling.py` for an EP=2 test against the
undistributed composite.

For image-text SFT, use the VLM data path (`VLMDataCollator` with `processing_inkling`). CP rejects this
class, so EP and ETP are the only modes you can use for multimodal training. The multi-node runs below went
through the same class, with text-only data.

## Multi-node EP

Inkling-Small has 532 GB of bf16 weights, which do not fit in node-local EP=8 with full-FT optimizer states, so it is trained at `expert_parallel_size: 16`, `ep_scope: global`, on 2×8 B300. The following were measured on that topology with Halo 1.0.0 or earlier:

- The cross-node Gin dispatch has a cap of 8192 tokens per rank (`HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK`, [DeepEP](../infrastructure/deepep.md)). Keep `per_device_train_batch_size × max_length` within this cap no matter how you form the rows. The shipped config uses batch 2 at 4096 tokens, exactly at the cap.
- Grouped GEMM and the auto SM count (the 24-SM zero-division fallback) run clean on Inkling's shapes. If you hit intermittent timeouts on the first cross-node combine, pin `HALO_DEEPEP_NUM_SMS=16`, since fewer channels shrink the barrier race window.
- One step takes 3.7-4.1 s at batch 2 × 4096 with per-batch padding, which is about 9,400 attended tok/s globally (about 590 per GPU). Peak memory usage is about 246 GB of the 288 GB card. The DeepEP arena grew during the runs, without instability.

## Configs

`examples/sft/inkling/inkling-small-multinode-ep16.yaml` is an EP=16 run across 2 nodes, with 16 of the 256 experts per rank. It has two important settings:

- `attn_implementation: sdpa`, because Inkling has no FA dispatch and the Blackwell auto-select would fall back per rank. Every attention call also passes the dense relative bias, which the class declares by not being backend-compatible, and because of that the sliding layers stay on SDPA and not on `sdpa_flex_sliding`.
- `pad_token: "<|unused|>"`. The tokenizer does not have a pad token, and id 199998 is a dedicated special token that never appears in text.

Liger is enabled in this config, and it covers the RMSNorm and cross-entropy of Inkling. The MLP and the head stay eager, because `InklingMLP` multiplies its output by a trained `global_scale`, and the head divides by `logits_mup_width_multiplier` and truncates to `unpadded_vocab_size` before the loss. There is no rotary to fuse.

The division and truncation are the declared head transform for the family, which lives in `halo/models/head_transform.py`, so offline GRPO applies the same transform in its `use_chunked_grpo_logprobs` sweep.

Inkling is loaded as a `ConditionalGeneration` class, but the data path is determined by the run. For an SFT run on text only, the text pipeline is used, which means `packing` is available here, under `allow_cross_document_linear_attention: true` ([SFT](../training-methods/sft.md#vision-language-models)).

Packing is off in the shipped config (`packing: false`). If you packed, the rows would attend the full 8192 tokens per rank per step, whereas the measurement above ran at about 2.3k real tokens and had a memory peak of 246 of 288 GB. The depthwise convolutions would also cross document boundaries.

The GPU tests are `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family inkling_text` (with and without `--expert-tp-size 2`), `tests/gpu/parallelism/ep/test_ep_vlm_inkling.py` and `tests/gpu/trainers/lora/test_lora_merged_save_resume.py` (`--family inkling_text`). On the CPU, `tests/cpu/models/test_inkling_support.py` covers registration and router parity, including the joint normalization.
