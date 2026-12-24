# Performance

## Rough numbers

Wall-clock throughput on 8× B300 with the Blackwell image, at batch 1, 4,096
tokens and gradient checkpointing on:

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

No shape of the twelve benchmarked against 1.1.0 ran slower. Peak memory matched
1.1.0 within 0.1 GiB or dropped, except FSDP2 (+0.36 GiB) and EP1 (+1.54 GiB), which
hold two decoder layers per shard group.

At batch 4, GPT-OSS 20B reached about 28,700 at `ep1` without checkpointing and Qwen3.5-35B-A3B about 16,400
at `ep2` with checkpointing on, both on 1.1.0 or earlier. On real conversations at `ep8`, the packed Qwen3.5-35B-A3B recipe reaches
17,225 at 33,000 tokens per row. Pipeline parallelism across two machines reaches
17,608 on Qwen3-8B (`pp2`) and 15,715 on GPT-OSS 20B (`pp2 × ep8`), without
checkpointing, which on a fast link is 4.0% and 15.9% below `dp16` and `ep8` with DP.
More shapes:
[Throughput Benchmarks](../agent-docs/optimization/throughput-benchmarks.md) ↗ ·
[Pipeline Parallelism](../agent-docs/parallelism/pipeline-parallelism.md#measured-throughput) ↗.

GLM-5.3-Flash runs two kernels of its own. DeepSeek sparse attention runs as a tiled
matmul over the keys a query can reach. Hyper-connections run each operation (normalize
and project, Sinkhorn, collapse, mix) as one kernel launch. A hyper-connection and its mix
take 16 launches forward and 14 backward, against upstream's 143 and 306. DeepSeek-V4 shares the
hyper-connection kernels. LoRA at `ep8` reaches 2,840 at 8,192 tokens
and 2,390 at 16,384, against 1,282 and 893 without them; a full fine-tune on two
8-GPU machines reaches 1,504 at `ep16` and 2,423 at `pp2 × ep8`
([GLM-5 Next](../agent-docs/models/glm5-next.md#throughput) ↗).

Pick the lowest expert-parallel size that fits, since EP costs throughput. CP
and the other sharding modes add sequence length and capacity at a cost in tokens
per second.

Before you judge a number, check the tokens each GPU takes per step,
`T = per_device_train_batch_size × max_length`. On a B300 MoE run it should be
at least about 8,000; below that throughput is still climbing fast. Read it on a warm Triton cache too: on a fresh one, a recipe's first
20 or so steps run at about 40% of the steady rate while kernels compile. Set
`enable_efficiency_metrics: true` to log tokens/s/GPU in your own run; it counts a
batch that TP, ETP, CP or PP ranks share once.

## Levers that help

Set these per run:

- **More tokens per step (`T`)**: raise `per_device_train_batch_size` or `max_length`, and
  fill the global batch with `gradient_accumulation_steps`, not more
  parallelism. It is the largest effect on MoE.
- **`gradient_checkpointing: false`** when the activations fit, at much higher
  peak memory. At equal batch that is faster, but the largest batch that fits
  with checkpointing on can beat the largest that fits with it off. On packed SFT rows keep it on and set
  `gradient_checkpointing_plan: auto` instead: it measures step 2 and
  checkpoints only the layers the memory needs ([Callbacks](../agent-docs/training-methods/callbacks.md#gradientcheckpointingplancallback) ↗).
- **`packing: true`** on a corpus of short rows; `padding_free: true` gains
  less. Where SFT rows share long prefixes (GPT-OSS, Qwen3, Qwen3.5/3.6,
  GLM-5 Next), `tree_packing: true` stores each prefix once, at some extra
  step time on full-attention layers
  ([Tree Packing](../agent-docs/optimization/tree-packing.md) ↗).
- **`liger_kernel_config: {fused_linear_cross_entropy: true}`** on large-vocab
  models and long rows: it never materializes the logits, which cuts peak memory at equal or better speed
  ([measured](../agent-docs/optimization/liger-kernels.md#crossentropy-vs-fusedlinearcrossentropy) ↗).
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** in front of a dense
  launch: 13–14% less peak reserved memory at the same speed. Under EP it costs
  throughput, so set it there only to fit
  ([Allocator](../agent-docs/optimization/throughput-benchmarks.md#allocator-expandable-segments) ↗).
- **`--numa-binding node`** on `torchrun` or `halo launch` on a multi-socket
  host: each rank runs on the CPUs next to its GPU. Runs whose step the CPU paces
  (TP, small-batch EP) gain up to 3.4%; GPU-bound runs are flat
  ([NUMA binding](../agent-docs/optimization/throughput-benchmarks.md#numa-binding) ↗).
- **`fsdp_defer_grad_sync: true` with `fsdp_reshard_after_backward: false`**
  under gradient accumulation: one gradient reduce and one re-gather per
  optimizer step, at an unsharded gradient copy per GPU.
- **`use_chunked_grpo_logprobs: true`** on GRPO when the full logits do not fit, and
  `use_chunked_dpo_logprobs: true` on text-only full fine-tuning DPO with precomputed reference
  log-probs ([Bounded head scoring](../agent-docs/training-methods/preference/dpo.md#bounded-head-scoring) ↗).

Grouped GEMM for MoE experts, Flash Attention 4 on Blackwell, Liger and
`AdamWBF16` (6 bytes per parameter instead of 12) are on by default. So are the
atomic-free expert permute, its sync-free routing sort and the fused MoE path.
TP linears run on their local shards, an FSDP2 shard group holds two decoder
layers under ZeRO-2, and CP runs one Ulysses all-to-all for Q, K and V. Gemma 4
and Step-3.7 run `sdpa_flex_sliding`, and Qwen3.8-Flash-Next and Qwen4-35B-A3B run their
block-sparse attention and gated residual on Triton kernels. Each lever's page carries its measurements:
[Optimization](../agent-docs/optimization/README.md) ↗.

## Levers that do not help here

Halo's simulated fp8/fp4 QAT path ran whole training steps at about half bf16's speed or
less on B300. Simulated mxfp4 with its fused round trip ran at 0.93–0.99× bf16 on H200. The
opt-in DeepGEMM adapter (`lowp_backend: native`, Blackwell image only) has no measured whole-step win. Neither has
`moe_backend: mok`: one MoE layer on B300 runs at 0.61–0.98× DeepEP bf16's speed in bf16 and 0.84–1.19× in
MXFP8, and at DeepSeek-V3's shape it takes about twice the peak memory. `torch.compile` on an EP MoE run gained at most 1%
([Levers that do not help](../agent-docs/optimization/README.md#levers-that-do-not-help-at-these-shapes) ↗).

![Roofline of one B300: a memory line at 6.65 TB/s meets the 1,388 TFLOP/s sustained GEMM peak at about 210 FLOP/byte; a bf16 GEMM at K = N = 2880 (GPT-OSS's expert width), timed on the device, reaches 45% of the memory line at M = 128 and 88% of the roof at M = 8,192](../agent-docs/assets/diagrams/roofline.png)

Each expert gets about `k / E` of the step's tokens, with `k` experts per token
out of `E`: 1/8 on GPT-OSS 20B (4 of 32) and 1/32 on Qwen3.6-35B-A3B (8 of
256). `M` is the number of rows in one expert's GEMM, and a bigger `M` helps
here.

An expert GEMM with few tokens sits in the memory-bound region. At 128 token
rows against GPT-OSS's 16.6 MB expert weight, the GEMM takes about 6 µs on a
B300, as long as it takes for 24 rows or for 232. By a fit over four weight
sizes, two thirds of that time does not scale with the weight's bytes. Called
from PyTorch, the same GEMM costs the CPU about 9 µs to launch, longer than the
kernel runs
([Why a small M is slow](../agent-docs/reference/gpu-training-theory.md#why-a-small-m-is-slow) ↗).

## Compared with other frameworks

On packed 64k and 128k rows on 8 B300s, Halo 1.2.0 trains Qwen3.6-35B-A3B at 1.10–1.12× Megatron Bridge, 1.47× TRL 1.17.1
and 1.9–2.0× NeMo AutoModel 0.7.0. It trails a tuned Megatron by 11.5% on dense Qwen3.5-9B at 64k. Rates, layouts and the
conditions that decide how to read them are in the
[framework comparison](../agent-docs/optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison) ↗; the
TRL side is in [Halo vs stock TRL](../agent-docs/optimization/halo-vs-stock-trl.md) ↗.

In GRPO on Qwen3.5-35B-A3B, with one 8× B300 node training and another serving SGLang rollouts, Halo takes 22% less
time per response token than Miles v0.1.3 on-policy (0.137 against 0.176 s per 1k tokens, step 14.0 against 18.6 s).
Its trainer node peaks at 63 GiB against 109. With rollouts overlapped, Halo takes 8% less time per response token
([GRPO against Miles](../agent-docs/optimization/throughput-benchmarks.md#grpo-against-miles) ↗).

For memory rather than speed, start at [Parallelism](parallelism.md). For a run
slower than these numbers with no obvious cause, turn on the profiler
([Monitoring](monitoring.md)).
[GPU Training Theory](../agent-docs/reference/gpu-training-theory.md) ↗ explains
the limits a training step hits and how to find which one yours is hitting.
