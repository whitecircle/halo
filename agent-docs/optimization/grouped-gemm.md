# Grouped GEMM for MoE Expert Compute

Grouped GEMM (`torch.nn.functional.grouped_mm`) batches a rank's per-expert matmuls into a single kernel launch, which removes the per-expert launch overhead of MoE layers. It runs on SM90+ (Hopper, Blackwell) with the pinned PyTorch 2.11.x and is on by default. Set `use_grouped_gemm: false` to run the per-expert loop instead.

In the MoE expert step, tokens are sorted by expert into contiguous per-expert blocks, and an int32 cumulative-offset tensor is built from them. One `F.grouped_mm` then runs over all the groups, the outputs are scattered back and the routing weights are applied.

The sort (`sort_routing_by_expert` in `halo/kernels/moe_route_sort.py`, called from `_sort_tokens_for_grouped_mm` in `halo/distributed/expert_parallel/moe_layer/compute.py`) also drops the `-1` padding of a DeepEP dispatch, meaning any expert ID outside `[0, experts_per_rank)`. If a padding ID is not filtered out, it misaligns the groups and produces NaN. At `ep_size == 1` there is no dispatch and no padding, so an ID outside that range is an error and raises a device-side assert of its own ([Troubleshooting](../reference/troubleshooting.md#symptom--cause--fix)). Under `lowp_backend: native` it raises a plain `RuntimeError` instead, because the padded sort counts the IDs on the host first.

On CUDA, the sort is a counting sort that takes three Triton launches. The first launch builds a per-block histogram. The second launch scans over the blocks, and also writes the group offsets. The third launch does the placement, and also builds the `inv_map` for the permute.

In the unpadded case, the size of the output is known on the host. At `ep_size > 1`, it is the sum of the host-side receive counts of the dispatch. At `ep_size == 1`, where all the IDs are local, it is all the slots. So the sort never syncs the host and never copies anything to the device. A copy per sort would take a pinned host block each time.

The CUDA sort does not launch a chain of small aten ops between the dispatch and the first grouped GEMM ([DeepEP](../infrastructure/deepep.md#how-halo-drives-deepep)). It also does not compile a kernel per size, whereas the torch construction's argsort picks its kernels by the number of slots.

If you are not on CUDA, the sort is the torch construction, which is a stable argsort and a `scatter_add_` histogram. The two paths produce the same integers in the same order, including the gate-weight gradient (`tests/cpu/kernels/test_moe_route_sort.py`).

With native DeepGEMM compute (`lowp_backend: native`), the sort pads each expert's group out to a whole number of 128-row segments (`pad_align`). A padding row carries token -1, weight 0 and expert -1. The permute gathers it as zeros (`take_padded_rows`, a copy off the receive's own row stride), the unpermute never reads it, and an expert bias adds zero to it.

The counting sort places the padded groups itself. It sizes them from the receive counts, or at `ep_size == 1` from one readback of the histogram of the ids (`local_expert_counts`), and it refuses counts that would put the end of a group past the number of rows they sized.

The padding rows are part of every activation the expert FFN saves for the backward, up to 127 rows per local expert that holds a slot. The peaks on the [kernels page](low-precision-moe-kernels.md#deepgemm-the-native-fp8fp4-path), in contrast, were measured on the dense layout.

The layer passes the groups' layout to the native GEMMs along with the sort (`seed_aligned_layout`), so they do not read the end of a group back.

At `ep_size == 1` and without expert-LoRA dropout, the outputs and the token, router and expert-weight gradients are bit for bit equal to those of the unpadded layout (`tests/gpu/parallelism/ep/test_deepgemm_padded_groups.py`). The dropout mask is drawn over the padding rows as well.

## Performance

Every figure on this page is from Halo 1.1.0 or earlier, except the 1.2.0 rows that open this section and Nemotron-H's backward below.

**Routing sort (1.2.0).** Compared to the torch construction, which issues about 31 small aten ops per MoE layer pass, the counting sort gives a **10.6%** gain on gpt-oss-20b `ep8 × cp2` and 9.0% on Qwen3.5-35B-A3B `ep8`. The other gpt-oss-20b gains are 6.8% at `ep2`, 5.7% at `ep8 × tp2` and 2.2% at `ep8`. All of them come from three rounds on 8× B300 at the [1.2.0 comparison's shapes](throughput-benchmarks.md#120-against-110), with equal peaks and a bitwise equal step-1 loss.

**Row counts (1.2.0).** A plain bf16 GEMM is [4 to 9 times slower](../reference/gpu-training-theory.md#multiples-of-8) when `K` or `N` is off a multiple of 8, and its row count does not slow it. Expert row counts off a multiple of 8 cost grouped GEMM at most 1.23×, on GLM-5.3-Flash's 4096-wide `gate_up` product.

**Receive counts (1.2.0).** Sizing the expert compute from DeepEP's host-side receive counts, with no device read-back, gives a 6.6% gain on gpt-oss-20b `ep4 × etp2` and 2.4% on Qwen3.5-35B-A3B `ep8`. Every other row of the same shapes stays within 0.5%.

**Isolated kernel.** The forward is about 10.2× faster than the per-expert loop, taking 0.11 ms against 1.12 ms (117.42 against 11.51 achieved TFLOPS). This is the median over 50 iterations on one B300 (compute capability 10.3, PyTorch 2.11) on the Blackwell image, at Qwen3-30B-A3B's dimensions (hidden 2048, `moe_intermediate` 768) with 128 experts, 4,096 routed rows (32 per expert) and one projection. `benchmark_grouped_mm.py` found the raw `grouped_mm` backward unavailable in that run, so its fwd+bwd row is estimated from the forward ratio and no fwd+bwd figure was measured. The ratio grows with the expert count, since more launches are saved. The loop is paced by its launches, and the end-to-end gain is smaller.

**End to end** the launch saving matters most at small batch and narrows as per-expert GEMMs grow (the Qwen3-30B `ep2` row below).

### Why grouped GEMM also saves memory

The memory savings come from a different mechanism than the launch savings. In the loop, a MoE layer runs `E × P` matmuls, where `P` is the number of projections per expert ([Supported models](#supported-models)). Each matmul creates an autograd node that holds onto its saved input slice and weight from the forward to the backward.

With grouped GEMM, those `E × P` nodes become `P`, so there are fewer saved-tensor buffers and less allocator fragmentation. On Qwen3.6, that is 512 nodes becoming 2. The buffers hold about the same bytes either way, and the memory effect was not measured.

## Grouped vs the loop path

Grouped GEMM is faster in all the measured cells below, although it has a smaller advantage when there are few local experts per rank and the per-expert M is larger.

Grouped GEMM fuses launches over a rank's `num_experts / ep_size` local experts, so that number matters most. It saves the most at low EP, where a rank has many local experts, and less at high EP, because in the loop cuBLAS picks a kernel for each expert's actual `M`.

Per expert, `M = ep_size × tokens_per_rank × top_k / num_experts`. Tokens are pooled across the dispatch group, so the per-rank rows `tokens_per_rank × top_k` don't change with EP, and M grows with `ep_size`. `grouped_mm` uses a single tile for all groups, chosen from the mean number of rows and the output width ([Tile selection](#tile-selection)), so it helps most at low M, and the advantage fades as M increases.

The table compares grouped GEMM with the loop on gpt-oss-20b (32 experts, top-4, 8,192-token rows, 8× B300, FA4 and gradient checkpointing on). Qwen3-30B-A3B is also included, for a high number of local experts (128 experts, 64 local per rank at `ep2`), on 2× B300 at the same row length, with gradient checkpointing on.

The gpt-oss-20b `ep8` row (median of 2) and the Qwen3.5 row each come from a separate run set.

All rows were run on the Blackwell image.

For Qwen3-30B-A3B, grouped GEMM achieved 15,587 against 3,798 tok/s/GPU at b1 and 18,710 against 7,646 at b4.

| Model | EP | local experts/rank | b1 | b2 | b4 |
|---|----|:------------------:|:---:|:---:|:---:|
| gpt-oss-20b | `ep2` | 16 | grouped +78% | — | +41% |
| gpt-oss-20b | `ep8` | 4 | grouped +34% | +34% | +31% |
| Qwen3-30B | `ep2` | 64 | grouped +310% | — | +145% |
| Qwen3.5-35B | `ep2` | 128 | — | — | grouped +137% |

Keep grouped GEMM on. The loop is never faster at these shapes. The gap is smallest at high EP with bigger batches (+31% at `ep8` b4). See [GPU Training Theory → Why a small M is slow](../reference/gpu-training-theory.md#why-a-small-m-is-slow) for the roofline reasoning.

The rosters with 288 experts (GLM-5.3-Flash and Step-3.7-Flash, both top-8) are in between the measured rows, where grouped GEMM is faster. At `ep8` a rank holds 36 local experts, so a batch of 8,192 tokens per rank has an M of 1,820 per expert, and 32k tokens per rank gets an M of 7,282. At `ep16` a rank holds 18 local experts, and a batch of 8,192 tokens per rank (the cross-node ceiling) gets an M of 3,641.

Nemotron 3.5 Super (512 experts, top-22) at `ep8` holds 64 local experts, so a batch of 8,192 tokens per rank gets an M of 2,816, and 32k tokens per rank gets an M of 11,264.

All of these numbers are derived from the table, not measured.

Nemotron's gateless experts use two grouped calls per layer, and on a single layer of the release, at 8,192 tokens, the backward pass takes 14 ms with grouped GEMM, compared to 2.0 s with the loop.

Diagnose a slow step with power, utilization and the SM clock together. `utilization.gpu` is the share of time during which "one or more kernels was executing", so a kernel waiting on memory or on another GPU counts as busy.

On one B300, a loop over 128 experts reaches 59% utilization at 34% of the 1,100 W board power limit, while memory- and compute-bound loops reach 100% at 80 to 99% of it. Only the compute-bound loop runs its SM clock below the 2,032 MHz maximum, held down by the power limit. On a whole step these readings rule out an overhead-bound step and a waiting rank, but they do not tell you whether the step is compute- or memory-bound ([GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)). A/B one config flip over 10 steady-state steps and sample `nvidia-smi --query-gpu=power.draw,power.limit,utilization.gpu,clocks.current.sm,clocks_event_reasons.sw_power_cap --format=csv -l 1`.

## Backward of a duplicate-index gather

Around the kernel are the token permutation and, for expert-bias models (GptOss), the per-expert bias broadcast. Both gather rows by an index with heavy duplication, since every token of an expert shares its id. The forward gather (`x[idx]` / `x.index_select(0, idx)`) is cheap, but the backward is slow.

PyTorch's default backward for a duplicate-valued gather is `index_add_`, whose bf16 kernel has no native atomic add and emulates one with a CAS loop that serializes under the duplicate-row contention. On a profiled gpt-oss-20b EP step that atomic scatter took about 20% of all GPU time and lengthened the DeepEP combine wait.

Never let a duplicate-valued gather fall back to the default `index_add_` backward in a training forward. Both gathers go through custom autograd Functions that keep the gather forward and replace the backward: `MoEGatherPermute` and `MoEExpertBiasGather` (`halo/kernels/moe_permute.py`).

`MoEExpertBiasGather` is the bias gather in the grouped path of `EPGptOssMoELayer`. It computes `grad_bias` as a single GEMM, `onehot(eids)ᵀ @ grad_out`, accumulating in fp32 on the tensor cores for a bf16 bias. That avoids atomics and is more accurate than the bf16 atomic add.

On that gpt-oss-20b EP step, the atomic-free path is about 5× faster than the default backward, and board power goes from about 34% to about 56% of the limit. Plain FSDP with grouped GEMM is about 1.65× faster. The loss curve is identical.

### The atomic-free gather-reduce permute

For high-top_k MoE, the token permute and unpermute (`MoEGatherPermute`, `MoEWeightedUnpermute`, `halo/kernels/moe_permute.py`) matter more than the bias gather. On Qwen3.6 (top-8, 256 experts, 32 experts local to each rank at `ep8`), the scatter-back `index_add_` is responsible for about 32% of the step, at 4.3 ms per call.

Both directions use a precomputed `inv_map`, which turns the scatter into a gather and a reduction, and that is how the permute avoids atomics. The `inv_map` is a sentinel-padded `[recv_N, top_k]` table of the sorted positions that feed each received token. On CUDA it is written by the routing sort's placement kernel, and off CUDA by `build_inv_map`.

The permute matches `index_add_` to rounding, not bit for bit, because the kernels accumulate in fp32 and the unpermute does not round each weighted row to bf16. The forward and backward were checked against a float64 `index_add_`.

All of the grouped-GEMM paths in Halo use this permute, regardless of `top_k` or `ep_size`. It is compiled during the EP warm-up, along with the kernels for the routing sort.

This gather-reduce does a single memory-bandwidth pass, while an `index_add_` in bf16 is still a CAS-loop atomic, even if a received token only goes to a few local rows, as is the case for gpt-oss top-4 at `ep8`.

On packed chat data, this atomic costs about 1.5 ms per call for gpt-oss-20b at `ep8`, or 108 ms of a 1.24 s step. It costs 161 ms of a 1.57 s step for gpt-oss-120b.

The data here is BFD-packed `HuggingFaceH4/ultrachat_200k` at 16k tokens per GPU per step, with gradient checkpointing enabled, on 8× B300.

On that data, gpt-oss-20b `ep8` reaches 16,574 tok/s/GPU at 4,096 tokens, batch 4, and 16,618 at 16,384, batch 1, against 13,050 and 13,138 with `index_add_` (+27%). gpt-oss-120b `ep8` reaches 12,832 against 10,301 (+25%).

These numbers include the copy-free DeepEP padding ([DeepEP](../infrastructure/deepep.md#hidden-padding-hidden--256)), which is worth about 2 points on gpt-oss-20b `ep8`. The permute alone is worth 24% there.

The per-expert loop (`use_grouped_gemm: false`) does not use this permute. It uses `index_select` to get the tokens for each expert and a bf16 atomic `index_add_` to scatter the weighted outputs back. This doesn't sync the host at `ep_size > 1` either, since the loop sizes the slot read for each expert from the dispatch's receive count.

Both reductions are a single Triton kernel (`halo/kernels/moe_permute.py`) that walks `inv_map` per output row and accumulates in fp32, so there is no `[recv_N, top_k, H]` transient or padded copy.

When you use the grouped path, the routing-weight multiply is folded into the unpermute (`MoEWeightedUnpermute`). Its backward writes the expert-output gradient and the routing-weight gradient in one pass. If the routing weights don't need a gradient, the expert outputs are not saved, because only the routing-weight gradient reads them.

The packed GLU kernel (`GluCombine.packed` in `halo/kernels/fused_glu.py`) reads the fused `[gate | up]` GLU output in place and writes a single `[..., 2M]` gradient in its backward.

The numbers below are an A/B comparison of `index_add_` with the atomic-free permute in its padded-gather form, the `halo_padded_gather` baseline below. They are from the same session and are only meaningful relative to each other. The model is Qwen3.6-35B-A3B at `ep8`.

For tuned absolute numbers, see [Throughput Benchmarks](throughput-benchmarks.md#ep-scaling-seq-4096).

| Qwen3.6-35b `ep8` | `index_add_` | atomic-free (padded gather) | win |
|---|---|---|---|
| seq 4096  | 2,736 tok/s/GPU | 3,231 | +18% |
| seq 16384 | 2,465 tok/s/GPU | 4,056 | +65% |

The advantage increases with the sequence length, since the contention on the atomic increases with the size of the receive buffers.

The fused kernels run in 2.19, 3.42 and 10.87 ms at 2k, 8k and 32k tokens, respectively, compared to 2.41, 4.95 and 16.51 ms for that padded-gather permute. They also use less peak transient memory, 3.7 GiB against 6.5 GiB at 32k.

The padded-gather permute runs a separate routing-weight multiply, and a padded `[N, top_k, H]` gather-sum, in each direction. It uses the same sort.

Both ran the forward and backward pass on the Gemma 4 26B-A4B expert block (hidden 2816, intermediate 704, 128 experts, top-8) on one B300, using the Blackwell image (`tests/gpu/profiling/benchmark_moe_block.py`, rows `halo` and `halo_padded_gather`).

End to end, Gemma 4 26B-A4B full SFT at 2,048 tokens is 1.24× faster with these kernels, the fused GLU, torch's fused RMSNorm on four families and AdamWBF16's folded gradient clip together. The run went from 8,984 to 11,152 cluster tok/s, and most of the gain comes from the optimizer. It used 2× B300 at `ep2`, and peak memory was unchanged. At 4,096 tokens gpt-oss-20b is 1.25× faster, Qwen3-30B-A3B is 1.12× faster and GLM-4.7-Flash is 1.09× faster.

## Throughput tuning beyond the kernel

The grouped GEMM is one part of an EP step, beside the all-to-all dispatch and combine, the permute, attention and the optimizer. The general sequence and batch playbook is in [Throughput Benchmarks](throughput-benchmarks.md#maximizing-throughput-with-sequence-length-and-batch). The kernel-side levers below were measured on 8× B300 (compute capability 10.3, PyTorch 2.11+cu130, FA4, bf16):

1. If your model fits under FSDP2, you will get more tokens/s per GPU with FSDP2, because it has no all-to-all, but at a high memory cost. Use EP only if you run out of memory with FSDP ([Maximizing achieved TFLOPS](throughput-benchmarks.md#maximizing-achieved-tflops)).
2. Use the smallest EP degree that fits the experts. Fewer ranks means more local experts per grouped launch and less waiting at the combine ([the split](throughput-benchmarks.md#where-the-ep-steps-time-goes)).
3. Turn GC off when the batch fits. At equal batch that runs 1.29× faster (gpt-oss-20b `ep8` b4, [the feature A/B](throughput-benchmarks.md#where-the-ep-steps-time-goes)), but the largest batch that fits with GC on can beat the largest that fits without it ([GPU Training Theory → Gradient checkpointing](../reference/gpu-training-theory.md#gradient-checkpointing)).
4. The grouped path always uses the atomic-free expert permute, which gains 18% (4k rows) to 65% (16k rows) on Qwen3.6 `ep8` and 24% on gpt-oss-20b `ep8`.
5. Leave `lowp_precision` off for throughput. Halo's fp8 and fp4 paths are for QAT ([Low-Precision Kernels](low-precision-moe-kernels.md)).

There is little left to hide by overlapping compute with communication, as dispatch is 9–13% of the EP phases. `HALO_EP_SHARED_OVERLAP=1` opts in to one narrow form of this, which runs the shared-expert FFN on a side stream during the dispatch all-to-all, on the families that have a shared expert ([DeepEP](../infrastructure/deepep.md)). The larger term at `ep8` is the wait for the busiest rank, which routing balance acts on and overlap does not.

## Low precision

This page covers the bf16 path, the MoE production default. The fp8 and fp4 paths, and how they measure against bf16, are on [Low-Precision Kernels](low-precision-moe-kernels.md). `expert_gemm()` (`halo/kernels/expert_gemm.py`, called by the EP layer's `_grouped_mm` in `moe_layer/compute.py`) dispatches on the quantization format, and `lowp=None` or a `bf16` spec takes this bf16 path.

## Requirements and compatibility

Grouped GEMM requires SM90+ (Hopper H100/H200, Blackwell B200/B300) and the pinned PyTorch 2.11.x. DeepEP is only needed for EP token distribution, not for standalone grouped GEMM at `ep_size=1`. Grouped GEMM works with EP, ETP, TP, CP, PP, gradient checkpointing and FSDP2.

### Blackwell (SM100+) backward fix

There is a bug in the backward of `F.grouped_mm` on Blackwell (B200, B300). It rejects zero-stride gradients, which you get from a `.sum()` (or any other scalar reduction) that broadcasts back through `grouped_mm`, with `"Invalid strides/sizes, got [0, 0, 0]"`. It also rejects int64 offsets, which you get from `torch.cumsum` on int32 inputs. The error for that is `"Offsets have to be int32"`.

`grouped_mm()` in `halo/kernels/grouped_mm.py`, the bf16 primitive that `expert_gemm()` uses for the bf16 path of every EP MoE layer, handles both. It materializes zero-stride gradients and casts offsets to int32. The overhead over the native op is under 3%, and the backward on `.sum()`-style losses is 200–240× faster than the Python loop fallback.

A zero-row gradient has `[0, 0]` strides, and `.contiguous()` doesn't change them when `M == 0`, but the kernel still checks them. So for `M == 0`, the gradient takes a fresh `torch.empty`. This happens with EP whenever a rank is routed zero tokens.

### Tile selection

On compute capability 9.x and 10.x, torch's bf16 grouped GEMM dispatches to a CUTLASS kernel that depends on the operand layout (`<pytorch>/aten/src/ATen/native/cuda/GroupMM.cu`). The forward, input gradient and weight gradient each have their own kernel, and each kernel has a small and a large tile.

The small tile is used if either the number of rows per group or the output width is 128 or less. Otherwise the large tile is used.

On SM10x, the small tile is 1-SM 128×256 and the large tile is 2-SM 256×256. On SM90, the small tile is a ping-pong 64×128 and the large tile is a cooperative 128×256.

The forward and the input gradient each take the rows per group as the number of received rows divided by the number of local experts. That is the average, not the number for any one expert. It changes with every receive. Under EP it depends on the routing, and at `ep_size` 1 it depends on the number of tokens in the micro-batch.

The weight gradient is ragged along its contraction, so its tile follows the shape of the weight alone.

Any other dtype or architecture results in a per-group matmul loop that reads the offsets back to the host. CUDA loads a kernel the first time you launch it, so before the first dispatch, the expert FFN is run on both sides of the switch in the EP warm-up ([Expert Parallelism](../parallelism/expert-parallelism.md#kernels)).

### Detection and disabling

At model load the EP MoE layer enables grouped GEMM when `use_grouped_gemm` is on and `supports_grouped_mm()` (`halo/hardware.py`) holds, that is when CUDA is available and the compute capability is 9.0 or above. A run asking for grouped GEMM on pre-SM90 hardware gets the loop path. A failing capability read raises, because the answer picks the expert weight layout, which every rank must share.

## Supported models

Every EP MoE family ([roster](../parallelism/expert-parallelism.md#supported-models)) uses grouped GEMM, and
the number of calls depends on the weight layout it stores. A family that keeps the fused `gate_up_proj` pair
takes 2 calls, gate_up and down. Three families store the two halves separately, so they take 3 calls (gate,
up and down). Qwen3 MoE splits its pre-fused tensors at init, GPT-OSS de-interleaves its interleaved tensors,
and Bailing/Ling stacks its per-expert modules. Nemotron-H experts have no gate and use 2 calls, up and down.

The GLU activation and multiply run as a single fused Triton kernel wherever the family's activation allows
it ([GLM-4 → Fused SwiGLU](../models/glm4.md#fused-swiglu) lists which family gets which). GPT-OSS's clamped
SwiGLU has its own kernel (`GluCombine.gptoss`, `halo/kernels/fused_glu.py`).

> [!NOTE]
> **Expert Tensor Parallelism**
>
> When `expert_tp_size > 1`, every family with a gate runs grouped GEMM on the 3-call separate-projection path, over its slice of each local expert. The halves are stored apart as `gate_proj`/`up_proj` before the intermediate dim is sharded (a fused `gate_up_proj` is split, GptOss's interleaved pair de-interleaved), and `down_proj` is sharded on its input dim. Nemotron-H keeps its 2 calls over the same slices.

## Standalone grouped GEMM mode

`--use_grouped_gemm` runs EP layers with `ep_size=1` (all experts local, DeepEP dispatch/combine are no-ops), so you get the grouped GEMM benefit on SM90+ without multi-GPU EP:

```bash
# Multi-GPU FSDP, no EP distribution (--nproc_per_node=1 for a single GPU)
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml \
    --expert_parallel_size=1 --use_grouped_gemm=true --fp32_non_ep_params=false
```

The EP layer keeps the same packed-3D layout as at `ep_size > 1`, so checkpoints stay shape-compatible across `ep_size`.

This mode requires `torchrun`, because the EP layers need the mixin-managed FSDP2 path. Under any `accelerate launch`, a MoE whose family has an EP layer class is rejected at load if you set `use_grouped_gemm: true`. Either launch with torchrun or set `use_grouped_gemm: false`. If you choose the latter, there is no EP layer to run [low precision](low-precision-moe-kernels.md#usage) on the experts, so a low-precision run there sets `lowp_apply_moe_experts: false`.

Liger's fused MoE kernel never runs the routed experts. Its `LigerExperts` swap is inert under the EP layer (including `ep1`), because the EP layer replaces the module the swap targets, and it is kept off wherever no EP layer is installed ([Liger Kernels](liger-kernels.md#routed-experts)). The non-expert Liger kernels (RMSNorm, RoPE, CrossEntropy/FusedLinearCE) still apply, and a family whose Halo spec also names the dense and shared-expert MLPs keeps its fused GLU ([Liger Kernels](liger-kernels.md#ep--cp--tp--pp-behavior)).

## Weight layout

All EP MoE layers store their expert weights in matmul convention, i.e. in `[E, K, N]` shape, so you can do `A @ B[group]` on them directly without transposing at runtime.

The weight conversion that happens at initialization depends on the model family:

- **Qwen3**: The experts come pre-fused as `gate_up_proj [E, 2M, H]`, which is split into gate and up and then transposed to `[E, H, M]`. `down_proj [E, H, M]` is transposed to `[E, M, H]`. `EPQwen3MoELayer` raises an error at construction if the experts container is not pre-fused.
- **Fused-GLU families** (all but Qwen3, Bailing, GptOss and Nemotron-H): Weights are in `F.linear` convention and are transposed in `_init_fused_glu_params`. Here `gate_up_proj` becomes `[E, H, 2M]` and `down_proj` becomes `[E, M, H]`.
- **Nemotron-H**: `up_proj` and `down_proj` are also transposed the same way, but at the latent width L instead of the hidden width H: `[E, L, M]` and `[E, M, L]`.
- **GptOss**: Weights are already in matmul convention. The interleaved `gate_up_proj [E, H, 2M]` (`[g0,u0,g1,u1,…]`) is de-interleaved at initialization into `gate_proj_gmm` and `up_proj_gmm [E, H, M]` (even and odd columns), avoiding stride-2 slicing on the `grouped_mm` output.

On save, each family's `ExpertLayout` reverses the conversion, so the checkpoints stay compatible with the original architecture and with non-EP inference ([Checkpoints](../reference/checkpoints.md)).

## Running benchmarks

```bash
# Isolated kernel: Qwen3-30B-A3B dims
python tests/gpu/profiling/benchmark_grouped_mm.py \
    --num_experts 128 --hidden 2048 --intermediate 768 --total_tokens 4096

# End-to-end with grouped GEMM (default on SM90+)
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_sft_ep.py --model qwen3-30b-a3b --ep 2 --seq 16384

# End-to-end loop baseline
torchrun --nproc_per_node=2 \
    tests/gpu/profiling/benchmark_sft_ep.py --model qwen3-30b-a3b --ep 2 --seq 16384 \
    --no_grouped_gemm
```

## Related pages

- [Expert Parallelism](../parallelism/expert-parallelism.md): EP architecture and configuration
- [Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md): ETP sharding
- [torch.compile](torch-compile.md): compile on EP MoE, measured against the fused kernels
