# Performance

## Rough numbers

Here are wall-clock throughput numbers on 8× B300, using the Blackwell image, batch 1, 4,096 tokens,
with gradient checkpointing on:

| Shape | Halo 1.2.0, tok/s/GPU | vs 1.1.0 |
| --- | ---: | ---: |
| Qwen3-8B FSDP2 | 15,490 | 1.11× |
| Qwen3-8B CP2 | 8,748 | 1.15× |
| Qwen3-8B TP2 | 7,013 | 1.82× |
| GPT-OSS 20B EP1 | 14,304 | 1.29× |
| GPT-OSS 20B EP8 | 11,896 | 1.15× |
| GPT-OSS 20B EP4 + ETP2 | 9,521 | 2.07× |
| Qwen3.5-35B-A3B EP8 | 8,974 | 1.14× |

![Twelve shapes on 8× B300: 1.2.0 runs each faster than 1.1.0, from 1.11× on Qwen3-8B FSDP2 to 2.07× on GPT-OSS 20B EP4 + ETP2, and peak memory moves by at most 1.65 GiB](../agent-docs/assets/benchmarks/release_comparison.png)

None of the twelve shapes benchmarked against 1.1.0 was slower. Peak memory was within 0.1 GiB of 1.1.0 or lower, except for FSDP2 (+0.36 GiB) and EP1 (+1.54 GiB). Both of those hold two decoder layers per shard group.

At batch 4, GPT-OSS 20B without checkpointing reached about 28,700 tokens/s/GPU at `ep1`, and Qwen3.5-35B-A3B with checkpointing on reached about 16,400 at `ep2`. Both of those were measured on 1.1.0 or earlier. The packed Qwen3.5-35B-A3B recipe reaches 17,225 at `ep8` on real conversations, at 33,000 tokens per row.

Without checkpointing, pipeline parallelism across two machines reaches 17,608 tokens/s/GPU on Qwen3-8B (`pp2`) and 15,715 on GPT-OSS 20B (`pp2 × ep8`). On a fast link, these are 4.0% below `dp16` and 15.9% below `ep8` with DP. For more shapes, see [Throughput Benchmarks](../agent-docs/optimization/throughput-benchmarks.md) ↗ and [Pipeline Parallelism](../agent-docs/parallelism/pipeline-parallelism.md#measured-throughput) ↗.

GLM-5.3-Flash uses two custom kernels. The DeepSeek sparse attention kernel runs the attention as a
tiled matmul over the keys that a query can attend to. The hyper-connection kernels run each
operation (normalize and project, Sinkhorn, collapse, mix) as a single kernel launch. With them, a
hyper-connection and its mix take 16 launches forward and 14 backward, compared to 143 and 306
upstream. DeepSeek-V4 uses the same hyper-connection kernels.

Without the two kernels, GLM-5.3-Flash reaches 1,282 tokens/s/GPU at 8,192 tokens and 893 at 16,384,
with LoRA at `ep8`. With them, it reaches 2,840 and 2,390. A full fine-tune on two 8-GPU machines
reaches 1,504 tokens/s/GPU at `ep16` and 2,423 at `pp2 × ep8`
([GLM-5 Next](../agent-docs/models/glm5-next.md#throughput) ↗).

EP costs throughput, so use the smallest EP size that fits. CP and the other sharding modes also cost
tokens per second, but they let you train longer sequences and larger models.

Before you judge a number, check the tokens per GPU per step,
`T = per_device_train_batch_size × max_length`. On a B300 MoE run, it should be at least about 8,000,
since throughput is still climbing fast below that. Also check the throughput with a warm Triton cache.
On a fresh cache, the first 20 or so steps of a recipe run at about 40% of the steady rate, while the
kernels are being compiled.

To get tokens/s/GPU logged in your own run, set `enable_efficiency_metrics: true`. It counts a batch
once when TP, ETP, CP or PP ranks share it.

## Levers that help

Set these per run:

- **More tokens per step (`T`)**: this has the largest effect on MoE. Increase `per_device_train_batch_size` or `max_length`, and reach the global batch size with `gradient_accumulation_steps`, not with more parallelism.
- **`gradient_checkpointing: false`** if the activations fit. At the same batch size this is faster, at the cost of much higher peak memory, but the largest batch size that fits with checkpointing on can still beat the largest that fits without it. For packed SFT rows, leave checkpointing on and set `gradient_checkpointing_plan: auto`, which measures step 2 and checkpoints only the layers that memory requires ([Callbacks](../agent-docs/training-methods/callbacks.md#gradientcheckpointingplancallback) ↗).
- **`packing: true`** on a corpus of short rows, where `padding_free: true` gains less. You can also set `tree_packing: true` if your SFT rows share long prefixes (GPT-OSS, Qwen3, Qwen3.5/3.6, GLM-5 Next). It stores each prefix once, at the cost of some extra step time on full-attention layers ([Tree Packing](../agent-docs/optimization/tree-packing.md) ↗).
- **`liger_kernel_config: {fused_linear_cross_entropy: true}`** on models with a large vocabulary and on long rows. The logits are never materialized, which reduces peak memory at equal or better speed ([measured](../agent-docs/optimization/liger-kernels.md#crossentropy-vs-fusedlinearcrossentropy) ↗).
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** in front of a dense launch gives a 13–14% reduction
  in peak reserved memory at the same speed. Under EP you lose throughput, so only set it there to fit the run
  ([Allocator](../agent-docs/optimization/throughput-benchmarks.md#allocator-expandable-segments) ↗).
- **`--numa-binding node`** on `torchrun` or `halo launch` places each rank on the CPUs closest to its GPU on
  a multi-socket host. It helps runs where the CPU determines the pace of the step (TP, small-batch EP), which
  gain up to 3.4%. It does nothing for GPU-bound runs
  ([NUMA binding](../agent-docs/optimization/throughput-benchmarks.md#numa-binding) ↗).
- **`fsdp_defer_grad_sync: true` with `fsdp_reshard_after_backward: false`**: under gradient accumulation, the
  run does one gradient reduce and one re-gather per optimizer step. Each GPU holds an unsharded copy of the
  gradients.
- **`use_chunked_grpo_logprobs: true`** for GRPO if you can't fit the full logits, and
  `use_chunked_dpo_logprobs: true` for text-only full fine-tuning DPO with precomputed reference log-probs
  ([Bounded head scoring](../agent-docs/training-methods/preference/dpo.md#bounded-head-scoring) ↗).

You don't have to turn on grouped GEMM for the MoE experts, Flash Attention 4 on Blackwell, Liger or
`AdamWBF16` (6 bytes per parameter instead of 12). They are all on by default, and so are the
atomic-free expert permute, its sync-free routing sort and the fused MoE path.

The TP linears operate on their local shards, and an FSDP2 shard group holds two decoder layers
under ZeRO-2. CP does one Ulysses all-to-all for Q, K and V. Qwen3.8-Flash-Next and Qwen4-35B-A3B
use Triton kernels for their block-sparse attention and gated residual, and Gemma 4 and Step-3.7 use
`sdpa_flex_sliding`.

[Optimization](../agent-docs/optimization/README.md) ↗ links to the page for each lever, which has
its measurements.

## Levers that do not help here

Halo's simulated fp8/fp4 QAT path ran whole training steps at about half bf16's speed or less on B300.
Simulated mxfp4, using the fused round trip, ran at 0.93–0.99× bf16 on H200.

The opt-in DeepGEMM adapter, `lowp_backend: native` (Blackwell image only), has no measured whole-step win,
and neither has `moe_backend: mok`. With the latter, one MoE layer on B300 runs at 0.61–0.98× DeepEP bf16's
speed in bf16 and at 0.84–1.19× in MXFP8. At DeepSeek-V3's shape, it takes about twice the peak memory.
`torch.compile` on an EP MoE run gained at most 1%
([Levers that do not help](../agent-docs/optimization/README.md#levers-that-do-not-help-at-these-shapes) ↗).

![Roofline of one B300: a memory line at 6.65 TB/s meets the 1,388 TFLOP/s sustained GEMM peak at about 210 FLOP/byte; a bf16 GEMM at K = N = 2880 (GPT-OSS's expert width), timed on the device, reaches 45% of the memory line at M = 128 and 88% of the roof at M = 8,192](../agent-docs/assets/diagrams/roofline.png)

Each expert gets about `k / E` of the step's tokens, where `k` is the number of experts per token
and `E` is the total number of experts. That is 1/8 for GPT-OSS 20B (4 of 32) and 1/32 for
Qwen3.6-35B-A3B (8 of 256). A larger `M`, the number of rows in one expert's GEMM, helps here.

An expert GEMM over a few tokens is memory-bound. At 128 token rows against a 16.6 MB expert weight
(GPT-OSS) it takes about 6 µs on a B300, the same as for 24 rows or 232. Two thirds of that time
does not scale with the weight's bytes, according to a fit over four weight sizes. From PyTorch the
same GEMM costs the CPU about 9 µs to launch, longer than the kernel takes to run
([Why a small M is slow](../agent-docs/reference/gpu-training-theory.md#why-a-small-m-is-slow) ↗).

## Compared with other frameworks

On packed 64k and 128k rows on 8 B300s, Halo 1.2.0 trains Qwen3.6-35B-A3B at 1.10–1.12× Megatron Bridge, 1.47×
TRL 1.17.1 and 1.9–2.0× NeMo AutoModel 0.7.0. On dense Qwen3.5-9B at 64k, it trails a tuned Megatron by 11.5%. See the
[framework comparison](../agent-docs/optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison) ↗
for rates, layouts and how to read them, and [Halo vs stock TRL](../agent-docs/optimization/halo-vs-stock-trl.md) ↗ for
the TRL side.

In on-policy GRPO on Qwen3.5-35B-A3B, Halo takes 22% less time per response token than Miles v0.1.3 (0.137 against
0.176 s per 1k tokens, step 14.0 against 18.6 s). One 8× B300 node trained and another served SGLang rollouts.
Halo's trainer node peaks at 63 GiB against 109. With rollouts overlapped, Halo takes 8% less time per response token
([GRPO against Miles](../agent-docs/optimization/throughput-benchmarks.md#grpo-against-miles) ↗).

If you're after memory rather than speed, start with [Parallelism](parallelism.md). If your run is
slower than these numbers and you can't figure out why, turn on the profiler
([Monitoring](monitoring.md)). [GPU Training Theory](../agent-docs/reference/gpu-training-theory.md)
↗ covers the limits a training step hits and how to figure out which one you're hitting.
