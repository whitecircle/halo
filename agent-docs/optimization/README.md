# Optimization

These pages show how to set the levers that reduce memory use and improve throughput and hardware utilization during training. To understand why each of them works, see [GPU training theory](../reference/gpu-training-theory.md).

## Foundations

- [GPU training theory](../reference/gpu-training-theory.md) explains the roofline and the limits a training step runs into on one GPU and across many, and why each kernel exists. It marks every number as measured on one B300, a specification or computed.
- [Throughput benchmarks](throughput-benchmarks.md) covers 1.2.0 against 1.1.0 on twelve shapes, comparisons with TRL, NeMo AutoModel and Megatron Bridge, GRPO against Miles, and tokens/s/GPU and achieved TFLOPS on B300 across parallelism modes, sequence lengths and model sizes.
- [Reference benchmarks](reference-benchmarks.md) run a fixed set of rows on real models, measuring a base commit and your checkout in the same job. They check that the same rows train to the same losses and judge each shape's speedup against its noise margin.
- [Halo vs stock TRL](halo-vs-stock-trl.md) compares Halo 1.2.0 against `trl.SFTTrainer` 1.17.1 at matched model, rows and kernels, covering layouts, ratios, TRL's expert parallelism and gpt-oss long context.

## Memory

- [PEFT (LoRA)](peft.md) lets you train a few percent of the parameters at about half the memory. It works across EP and CP, attention-only under ETP, and for dense SFT under pure TP with DP=1. EP+TP and PP reject adapters. You can save adapters for a standalone base or merge them into it.
- [BF16 optimizer](bf16-optimizer.md) is AdamW with bf16 masters and stochastic rounding, at 6 bytes per parameter. It is enabled automatically with `bf16: true` on FSDP, EP and TP.
- [FlashAdamW](flash-adamw.md) uses quantized 8-bit states and 24-bit masters (about 5 bytes per parameter) with AdamW-matching convergence. Set `optim: flash_adamw`.
- [Low-precision compute (FP8/FP4)](low-precision-moe-kernels.md) covers FP8/FP4 matmul over bf16 masters and checkpoints, as a QAT oracle plus a block-scaled weight export (`scripts/after_training/quantize_to_lowp.py`) and a pass that measures nvfp4's static input scales (`scripts/after_training/calibrate_lowp.py`). The same page covers the fused dequantization of the frozen NVFP4/MXFP8 expert banks Inkling 2 trains over ([Frozen expert banks](low-precision-moe-kernels.md#frozen-expert-banks)).
- [Allocator](throughput-benchmarks.md#allocator-expandable-segments): `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` lowers peak reserved memory on dense runs with no throughput cost, so the dense SFT, DPO and SMPO examples launch with it. An EP run sets it only to fit.

![Memory before and after a lever, each row its own run: fsdp_shard_ep1_experts 148.3 to 60.3 GiB on gpt-oss-20b ep1, the length-ordered deal 210.25 to 183.35 GiB on an async GRPO row, the CP fused head loss 53.30 to 46.99 GiB on GLM-4.7-Flash, and expandable segments 13–14% off reserved memory on dense SFT, DPO and SMPO](../assets/benchmarks/memory_levers.png)

## Throughput

- The [Padding-free collator](padding-free-collator.md) concatenates sequences into Flash-Attention blocks instead of padding them, with boundary masking against cross-sample leakage.
- [MTP heads](mtp-heads.md) covers training the multi-token-prediction head that a family's release ships, jointly, detached or over a frozen trunk, with a hard or a soft target. Set `mtp_loss_weight`, `mtp_train_scope` and `mtp_loss_type`.
- [Tree packing](tree-packing.md) stores a shared prefix once and branches after it, so each example trains as it does packed flat, but with fewer tokens.
- [Flash attention](flash-attention.md) is auto-detected per architecture: FA4 on Blackwell (B200/B300), FA3 on Hopper (H100/H200), FA2 on Ampere and Ada, and SDPA on an older GPU.
- [Masked matmul attention](flash-attention.md#masked-matmul-attention) is the tiled matmul with a closed-form backward for GLM-5 Next's sparse-attention layers, about 5× over a forward, its recompute and a backward. It is on by default on Blackwell and Hopper. Set `HALO_DSA_MATMUL=0` to leave them on stock SDPA.
- [Block-sparse QSA attention](flash-attention.md#block-sparse-attention-qwen38-flash-next) runs the sparse-attention layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B on a runtime-length Triton kernel over the selected blocks, with one compile for every pack length. `HALO_QSA_KERNEL=auto` is the default, and `off` keeps the tiled path.
- [Inkling 2 relative-logits attention](../models/inkling2.md#architecture) is a compiled FlexAttention kernel that applies the learned relative logits and the sinks of Inkling 2's attention. A full-attention layer's forward and backward at 8,192 tokens take 41 ms on one B300, against 166 ms eager. It is on by default on CUDA, and `attn_implementation: eager` keeps the eager path.
- [Hyper-connection kernels](hyper-connection-kernels.md) run the hyper-connections and mixes of GLM-5 Next and DeepSeek-V4 in a single launch per step, at about a sixth of the time. `HALO_HC_KERNELS=0` restores the upstream forwards. The same page covers the gated residual of Qwen3.8-Flash-Next and Qwen4-35B-A3B, which is on by default. `HALO_GATED_RESIDUAL_KERNELS=0` restores the upstream forward.
- [Grouped GEMM](grouped-gemm.md) batches the MoE expert matmul via `torch.nn.functional.grouped_mm` and is on by default on SM90+. The same page covers the atomic-free permute and the MoE throughput playbook.
- [Liger kernels](liger-kernels.md) are Triton kernels for a cross-entropy that keeps the logits, RMS normalization, SwiGLU and RoPE. They are on by default, and you can disable them with `use_liger_kernel: false`.
- [torch.compile](torch-compile.md) compiles the spans between MoE/attention graph breaks with Inductor (`torch_compile: true`), gaining at most 1% on EP MoE and running slower in `reduce-overhead` mode.
- With `gradient_checkpointing_plan: auto` ([Checkpointing plan](../training-methods/callbacks.md#gradientcheckpointingplancallback)), Halo measures one fully checkpointed step and checkpoints only the decoder layers the memory budget needs (opt-in, packed SFT rows).
- [Muon optimizer](muon-optimizer.md) uses Newton-Schulz orthogonalization for matrix parameters, with fused Triton momentum and update kernels. Set `optim: muon`.
- [NUMA binding](throughput-benchmarks.md#numa-binding) with `torchrun --numa-binding node` runs each rank on its GPU's NUMA node, which helps overhead-bound rows (TP, small-batch EP) on a multi-socket host. It works only with `torchrun` launches.

## Levers that do not help at these shapes

None of these has shown a whole-step gain above 1% on B300. See the linked pages for the shapes.

- Halo can simulate fp8/fp4 for quantization-aware training and export, but its default is bf16. A whole step in simulated fp8/fp4 at ep8 on B300 runs at 0.10–0.45× the speed of bf16 when the activation round trip is eager. With the fused activation round trip, simulated mxfp4 gets to 0.93–0.99× bf16 on H200 ([Why bf16 is the default](low-precision-moe-kernels.md#why-bf16-is-the-default)).
- At EP 4, one MoE layer on the DeepGEMM adapter runs at 0.70–1.24× DeepEP bf16. In fp8 it only gets ahead on wide experts, from the token counts listed on its page ([DeepGEMM](low-precision-moe-kernels.md#deepgemm-the-native-fp8fp4-path)). It has not been measured for a full step.
- Mixture-of-Kittens (`moe_backend: mok`) has no full-step measurement either. One MoE layer at EP 4 on B300 runs at 0.61–0.98× DeepEP bf16 in bf16, and at 0.84–1.19× in MXFP8. On the DeepSeek-V3 shape it uses about twice the peak memory of DeepEP bf16 ([Mixture-of-Kittens backend](../parallelism/expert-parallelism.md#mixture-of-kittens-backend)).
- EP MoE gains at most 1% from `torch.compile`, and `reduce-overhead` makes it slower ([Benchmark results](torch-compile.md#benchmark-results)).
- Halo does not keep master weights in anything smaller than bf16, which it uses with stochastic rounding ([BF16 optimizer](bf16-optimizer.md)).
- On Blackwell, FA2 is slower than both FA4 and SDPA at head_dim 128 where FA4 runs the model ([FA4 vs FA2 vs SDPA](flash-attention.md#fa4-vs-fa2-vs-sdpa-on-blackwell)). FA2 is kept on purpose for GLM-4.7-Flash, Gemma 2 and Gemma 3 1B at head_dim 256, and for softcapped rows that reach FA4's varlen kernels, so leave the defaults alone for those. FA2 is also the default for packed head_dim-256 GatedDeltaNet rows (Qwen3.5/3.6, Qwen3-Next), where FA4 gives less than 5% improvement ([Model-specific handling](flash-attention.md#model-specific-handling)).
- Measure MoE throughput at batch 4 or higher, because at batch 1 it is noisy from run to run ([Liger benchmarks](liger-kernels.md#benchmarks)).
