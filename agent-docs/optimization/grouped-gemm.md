# Grouped GEMM for MoE Expert Compute

Grouped GEMM (`torch.nn.functional.grouped_mm`) batches a rank's per-expert matmuls into one kernel launch, which removes the per-expert launch overhead of MoE layers. It runs on SM90+ (Hopper, Blackwell) with the pinned PyTorch 2.11.x and is on by default; `use_grouped_gemm: false` runs the per-expert loop.

The MoE expert step sorts tokens by expert into contiguous per-expert blocks, builds an int32 cumulative-offset tensor, runs one `F.grouped_mm` over all groups, then scatters outputs back and applies routing weights. The sort (`sort_routing_by_expert` in `halo/kernels/moe_route_sort.py`, called from `_sort_tokens_for_grouped_mm` in `halo/distributed/expert_parallel/moe_layer/compute.py`) drops the `-1` padding of a DeepEP dispatch, the expert IDs outside `[0, experts_per_rank)`. An unfiltered padding ID misaligns the groups and produces NaN. At `ep_size == 1` nothing is dispatched and nothing padded, so an ID outside that range is an error and raises a device-side assert of its own ([Troubleshooting](../reference/troubleshooting.md#symptom--cause--fix)). Under `lowp_backend: native` it raises a plain `RuntimeError`, since the padded sort counts the IDs on the host first.

On CUDA the sort is a counting sort in three Triton launches: a per-block histogram, a scan over the blocks that also writes the group offsets, and a placement that also builds the permute's `inv_map`. Unpadded, its outputs are sized by the sum of the dispatch's host-side receive counts at `ep_size > 1`, and by every slot at `ep_size == 1`, where every ID is local. So the sort never syncs the host and copies nothing to the device; a per-sort copy would take a pinned host block each time.

The sort runs no chain of small aten ops between the dispatch and the first grouped GEMM ([DeepEP](../infrastructure/deepep.md#how-the-toolkit-drives-it)), and it compiles no kernel per size, where the torch construction's argsort picks its kernels by the slot count. Off CUDA the sort is the torch construction: a stable argsort and a `scatter_add_` histogram. The two give the same integers in the same order, gate-weight gradient included (`tests/cpu/kernels/test_moe_route_sort.py`).

Under native DeepGEMM compute (`lowp_backend: native`) the sort pads each expert's group to whole 128-row segments (`pad_align`), each padding row holding token -1, weight 0 and expert -1, which the permute gathers as zeros (`take_padded_rows`, a copy off the receive's own row stride), the unpermute never reads and an expert bias meets as zero: the counting sort places the padded groups itself, sized by the receive counts (at `ep_size == 1`, by one readback of the ids' histogram, `local_expert_counts`), and refuses counts that would end a group past the rows they sized. The padding rows stay in every activation the expert FFN saves for the backward, up to 127 rows per local expert that holds a slot; the peaks on the [kernels page](low-precision-moe-kernels.md#deepgemm-the-native-fp8fp4-path) were measured on the dense layout. The layer hands the native GEMMs the groups' layout with the sort (`seed_aligned_layout`), so they read no group end back. Outputs and token, router and expert-weight gradients match the unpadded layout bit for bit at `ep_size == 1` without expert-LoRA dropout, whose mask is drawn over the padded rows too (`tests/gpu/parallelism/ep/test_deepgemm_padded_groups.py`).

## Performance

Every figure on this page is from Halo 1.1.0 or earlier, except the 1.2.0 rows that open this section and Nemotron-H's backward below.

**Routing sort (1.2.0).** The counting sort against the torch construction, which runs about 31 small aten ops per MoE layer pass. On 8× B300 at the [1.2.0 comparison's shapes](throughput-benchmarks.md#120-against-110), three rounds, peaks equal, step-1 loss bitwise: gpt-oss-20b `ep8 × cp2` **+10.6%**, Qwen3.5-35B-A3B `ep8` +9.0%, gpt-oss-20b `ep2` +6.8%, `ep8 × tp2` +5.7%, `ep8` +2.2%.

**Row counts off a multiple of 8 (1.2.0).** A plain bf16 GEMM runs [4 to 9 times slower](../reference/gpu-training-theory.md#multiples-of-8) when `K` or `N` is off a multiple of 8 and is not slowed by its row count; expert row counts off one cost grouped GEMM at most 1.23×, on GLM-5.3-Flash's 4096-wide `gate_up` product.

**Receive counts (1.2.0).** Expert compute sized from DeepEP's host-side receive counts, with no device read-back, on the same shapes: gpt-oss-20b `ep4 × etp2` +6.6%, Qwen3.5-35B-A3B `ep8` +2.4%, every other row within 0.5%.

**Isolated kernel.** The forward runs about 10.2× faster than the per-expert loop: 0.11 ms against 1.12 ms, 117.42 against 11.51 achieved TFLOPS. It ran on one B300 (compute capability 10.3, PyTorch 2.11) on the Blackwell image, at Qwen3-30B-A3B's dimensions (hidden 2048, `moe_intermediate` 768) with 128 experts, 4,096 routed rows (32 per expert) and one projection, median over 50 iterations. In that run `benchmark_grouped_mm.py` found the raw `grouped_mm` backward unavailable and estimated its fwd+bwd row from the forward ratio, so no fwd+bwd figure was measured. The ratio grows with the expert count, since more launches are saved. The loop is paced by its launches, and end to end the gain is smaller.

**End to end** the launch saving matters most at small batch and narrows as per-expert GEMMs grow (the Qwen3-30B `ep2` row below).

### Why grouped GEMM also saves memory

The launch saving and the memory saving come from different mechanisms. A MoE layer runs `E × P` matmuls in the loop, with `P` the projections per expert ([Supported models](#supported-models)). Each matmul creates an autograd node that keeps its saved input slice and weight alive from the forward to the backward.

Grouped GEMM collapses those to `P` nodes (Qwen3.6: 512 nodes become 2), so it leaves fewer saved-tensor buffers and less allocator fragmentation. The bytes those buffers hold are about the same either way, and the memory effect was not measured.

## Grouped vs the loop path

Grouped GEMM is faster in every measured cell below. Two things narrow its lead.

**Few local experts per rank.** Grouped GEMM fuses launches across a rank's `num_experts / ep_size` local experts, so this count matters most, and low EP, with many local experts, saves the most. High EP saves less, since in the loop cuBLAS picks a kernel for each expert's actual `M`.

**Larger per-expert M.** Per-expert `M = ep_size × tokens_per_rank × top_k / num_experts`: tokens pool across the dispatch group, so per-rank rows `tokens_per_rank × top_k` do not depend on EP and M grows with `ep_size`. `grouped_mm` runs one tile for all groups, picked from their mean rows and the output width ([Tile selection](#tile-selection)), so its edge is largest at small M and erodes as M grows.

The table compares grouped GEMM with the loop on gpt-oss-20b (32 experts, top-4) at 8,192-token rows on 8× B300, FA4, gradient checkpointing on. Qwen3-30B-A3B (128 experts, 64 local per rank at `ep2`) on 2× B300 at the same row length, gradient checkpointing on, is the high-local-count anchor: 15,587 against 3,798 tok/s/GPU at b1, 18,710 against 7,646 at b4. All rows ran on the Blackwell image; the gpt-oss-20b `ep8` row (median of 2) and the Qwen3.5 row each come from a separate run set.

| Model | EP | local experts/rank | b1 | b2 | b4 |
|---|----|:------------------:|:---:|:---:|:---:|
| gpt-oss-20b | `ep2` | 16 | grouped +78% | — | +41% |
| gpt-oss-20b | `ep8` | 4 | grouped +34% | +34% | +31% |
| Qwen3-30B | `ep2` | 64 | grouped +310% | — | +145% |
| Qwen3.5-35B | `ep2` | 128 | — | — | grouped +137% |

Keep grouped GEMM on. At these shapes the loop is never faster, and the gap is smallest at high EP with large batches (+31% at `ep8` b4). The roofline reasoning is in [GPU Training Theory → Why a small M is slow](../reference/gpu-training-theory.md#why-a-small-m-is-slow).

The 288-expert rosters (GLM-5.3-Flash and Step-3.7-Flash, top-8) fall between the measured anchors, where grouped GEMM is faster. At `ep8` a rank holds 36 local experts at a per-expert M of 1,820 for 8,192 tokens per rank and 7,282 for 32k. At `ep16` it holds 18 at 3,641 for 8,192 tokens per rank, the cross-node ceiling. These are derived from the table, not measured. Nemotron 3.5 Super (512 experts, top-22) at `ep8` holds 64 local experts at a per-expert M of 2,816 for 8,192 tokens and 11,264 for 32k, derived the same way. Its gateless experts take two grouped calls per layer. On one layer of the release at 8,192 tokens, its backward takes 14 ms grouped against 2.0 s for the loop.

Diagnose a slow step with power, utilization and the SM clock together. `utilization.gpu` is the share of time during which "one or more kernels was executing", so a kernel waiting on memory or on another GPU counts as busy.

On one B300 a loop over 128 experts reads 59% utilization at 34% of the 1,100 W board power limit, and memory- and compute-bound loops read 100% at 80 to 99% of it; only the compute-bound loop runs its SM clock below the 2,032 MHz maximum, held down by the power limit. On a whole step these readings rule out an overhead-bound step and a waiting rank, and they do not separate a compute-bound step from a memory-bound one ([GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)). A/B one config flip over 10 steady-state steps and sample `nvidia-smi --query-gpu=power.draw,power.limit,utilization.gpu,clocks.current.sm,clocks_event_reasons.sw_power_cap --format=csv -l 1`.

## The duplicate-index gather trap

Around the kernel sit the token permutation and, for expert-bias models (GptOss), the per-expert bias broadcast. Both gather rows by an index with heavy duplication (every token of an expert shares its id). The forward gather (`x[idx]` / `x.index_select(0, idx)`) is cheap, and the backward is slow.

PyTorch's default backward for a duplicate-valued gather is `index_add_`, whose bf16 kernel has no native atomic add and emulates one with a CAS loop that serializes under the duplicate-row contention. On a profiled gpt-oss-20b EP step that atomic scatter took about 20% of all GPU time and lengthened the DeepEP combine wait.

Never let a duplicate-valued gather fall back to the default `index_add_` backward in a training forward. Both gathers route through custom autograd Functions that keep the gather forward and replace the backward: `MoEGatherPermute` and `MoEExpertBiasGather` (`halo/kernels/moe_permute.py`).

The bias gather, `MoEExpertBiasGather` in `EPGptOssMoELayer`'s grouped path, computes `grad_bias` as one GEMM, `onehot(eids)ᵀ @ grad_out`, accumulated in fp32 on the tensor cores for a bf16 bias. It takes no atomic and is more accurate than the bf16 atomic add.

On that gpt-oss-20b EP step the atomic-free path runs about 5× faster than the default backward, and board power rises from about 34% to about 56% of the limit. Plain FSDP with grouped GEMM runs about 1.65× faster. The loss curve is identical.

### The atomic-free gather-reduce permute

The token permute/unpermute (`MoEGatherPermute`, `MoEWeightedUnpermute`, `halo/kernels/moe_permute.py`) is the larger lever for high-top_k MoE. On Qwen3.6 (top-8, 256 experts, 32 local per rank at `ep8`) the scatter-back `index_add_` takes about 32% of the step, 4.3 ms per call.

The permute expresses both directions with no atomics through a precomputed `inv_map`, which turns the scatter into a gather and a reduction. `inv_map` is a sentinel-padded `[recv_N, top_k]` table of the sorted positions feeding each received token, written by the routing sort's placement kernel on CUDA and by `build_inv_map` off CUDA. It matches `index_add_` to rounding, not bit for bit: the kernels accumulate in fp32, and the unpermute skips the bf16 rounding of each weighted row. Forward and backward were checked against a float64 `index_add_`.

It runs on every grouped-GEMM path, whatever `top_k` and `ep_size`, and the EP warm-up compiles it with the routing sort's kernels. Even where a received token lands on few local rows (gpt-oss top-4 at `ep8`), a bf16 `index_add_` is a CAS-loop atomic. On packed chat data it costs about 1.5 ms per call on gpt-oss-20b `ep8`: 108 ms of a 1.24 s step, and 161 ms of gpt-oss-120b's 1.57 s. That data is BFD-packed `HuggingFaceH4/ultrachat_200k` at 16k tokens per GPU per step, gradient checkpointing on, 8× B300. The gather-reduce makes one memory-bandwidth pass.

On that data gpt-oss-20b `ep8` runs 16,574 tok/s/GPU at s4096 b4 and 16,618 at s16384 b1, against 13,050 and 13,138 with `index_add_` (+27%). gpt-oss-120b `ep8` runs 12,832 against 10,301 (+25%). Those figures include the copy-free DeepEP padding ([DeepEP](../infrastructure/deepep.md#hidden-padding-hidden--256)), about 2 points at gpt-oss-20b `ep8`, where the permute alone gains 24%.

The per-expert loop (`use_grouped_gemm: false`) does not use it: it gathers each expert's tokens with `index_select` and scatters the weighted outputs back with a bf16 atomic `index_add_`. At `ep_size > 1` it sizes each expert's slot read off the dispatch's receive count, so it does not sync the host either.

Both reductions run as one Triton kernel (`halo/kernels/moe_permute.py`) that walks `inv_map` per output row and accumulates in fp32, so no `[recv_N, top_k, H]` transient or padded copy exists. The grouped path folds the routing-weight multiply into the unpermute (`MoEWeightedUnpermute`), and its backward writes the expert-output gradient and the routing-weight gradient in one pass. Routing weights that need no gradient leave the expert outputs unsaved, since only the routing-weight gradient reads them. The fused `[gate | up]` GLU output is read in place by the packed GLU kernel (`GluCombine.packed` in `halo/kernels/fused_glu.py`), whose backward writes one `[..., 2M]` gradient.

The Qwen3.6 table is a same-session A/B of `index_add_` against the atomic-free permute in its padded-gather form (the `halo_padded_gather` baseline below), on Qwen3.6-35B-A3B at `ep8`; compare within it only. Tuned absolute figures are in [Throughput Benchmarks](throughput-benchmarks.md#ep-scaling-seq-4096).

| Qwen3.6-35b `ep8` | `index_add_` | atomic-free (padded gather) | win |
|---|---|---|---|
| seq 4096  | 2,736 tok/s/GPU | 3,231 | +18% |
| seq 16384 | 2,465 tok/s/GPU | 4,056 | +65% |

The win grows with sequence length, since larger receive buffers mean more contention on the atomic.

The fused kernels take 2.19 / 3.42 / 10.87 ms at 2k / 8k / 32k tokens against 2.41 / 4.95 / 16.51 ms for that padded-gather permute, and 3.7 against 6.5 GiB of peak transient memory at 32k. The padded-gather form runs a separate routing-weight multiply and a padded `[N, top_k, H]` gather-sum each way, with the same sort. Both ran forward and backward on the Gemma 4 26B-A4B expert block (hidden 2816, intermediate 704, 128 experts, top-8) on one B300, Blackwell image (`tests/gpu/profiling/benchmark_moe_block.py`, rows `halo` and `halo_padded_gather`).

End to end, these kernels together with the fused GLU, torch's fused RMSNorm on four families and AdamWBF16's folded gradient clip run Gemma 4 26B-A4B full SFT at 2,048 tokens at 11,152 cluster tok/s against 8,984 without them, 1.24× faster, most of it from the optimizer. That ran on 2× B300 at `ep2` with peak memory unchanged. At 4,096 tokens gpt-oss-20b gains 1.25×, Qwen3-30B-A3B 1.12× and GLM-4.7-Flash 1.09×.

## Throughput tuning beyond the kernel

The grouped GEMM is one part of an EP step, beside the all-to-all dispatch and combine, the permute, attention and the optimizer. The general sequence and batch playbook is in [Throughput Benchmarks](throughput-benchmarks.md#maximizing-throughput-sequence--batch). The kernel-side levers below were measured on 8× B300 (compute capability 10.3, PyTorch 2.11+cu130, FA4, bf16):

1. **Pick parallelism by fit.** If it fits FSDP2, FSDP has no all-to-all and runs more tokens/s per GPU, at a high memory cost; use EP only when FSDP OOMs ([Maximizing achieved TFLOPS](throughput-benchmarks.md#maximizing-achieved-tflops)).
2. **Smallest EP degree that fits the experts.** Fewer ranks give more local experts per grouped launch and less wait at the combine ([the split](throughput-benchmarks.md#where-the-ep-steps-time-goes)).
3. **GC off when the batch fits.** At equal batch it runs 1.29× faster (gpt-oss-20b `ep8` b4, [the feature A/B](throughput-benchmarks.md#where-the-ep-steps-time-goes)); the largest batch that fits with GC on can beat the largest that fits without it ([GPU Training Theory → Gradient checkpointing](../reference/gpu-training-theory.md#gradient-checkpointing)).
4. **Atomic-free expert permute.** It is always on in the grouped path: +18% (4k rows) to +65% (16k rows) on Qwen3.6 `ep8`, +24% on gpt-oss-20b `ep8`.
5. **Leave `lowp_precision` off for throughput**; Halo's fp8/fp4 paths are for QAT. See [Low-Precision Kernels](low-precision-moe-kernels.md).

Overlapping compute with communication has little left to hide, since dispatch is 9–13% of the EP phases. `HALO_EP_SHARED_OVERLAP=1` opts in to one narrow form: it runs the shared-expert FFN on a side stream during the dispatch all-to-all, on the families that have a shared expert ([DeepEP](../infrastructure/deepep.md)). The larger term at `ep8` is the wait for the busiest rank, which routing balance acts on and overlap does not.

## Low precision

This page covers the bf16 path, the MoE production default. The fp8 and fp4 paths, and how they measure against bf16, are on [Low-Precision Kernels](low-precision-moe-kernels.md). `expert_gemm()` (`halo/kernels/expert_gemm.py`, called by the EP layer's `_grouped_mm` in `moe_layer/compute.py`) dispatches on the quantization format, and `lowp=None` or a `bf16` spec takes this bf16 path.

## Requirements and compatibility

SM90+ (Hopper H100/H200, Blackwell B200/B300) and the pinned PyTorch 2.11.x. DeepEP is required only for EP token distribution, not for standalone grouped GEMM at `ep_size=1`. It composes with EP, ETP, TP, CP, PP, gradient checkpointing and FSDP2.

### Blackwell (SM100+) backward fix

`F.grouped_mm` has a backward bug on Blackwell (B200, B300): zero-stride gradients (from `.sum()` or any scalar reduction broadcasting back through `grouped_mm`) are rejected with `"Invalid strides/sizes, got [0, 0, 0]"`, and `torch.cumsum` upcasts int32 offsets to int64, rejected with `"Offsets have to be int32"`.

The bf16 primitive `grouped_mm()` in `halo/kernels/grouped_mm.py`, where `expert_gemm()` sends every EP MoE layer's bf16 path, materializes zero-stride grads and auto-casts offsets to int32. Overhead vs native is <3%; backward on `.sum()`-style losses runs 200–240× faster than the Python loop fallback.

A zero-row gradient takes a fresh `torch.empty` instead of `.contiguous()`: at `M == 0` the copy is a no-op that keeps the `[0, 0]` strides the kernel still validates. EP reaches it whenever a rank is routed zero tokens.

### Tile selection

On compute capability 9.x and 10.x, torch's bf16 grouped GEMM runs a CUTLASS kernel per operand layout at one of two tiles (`<pytorch>/aten/src/ATen/native/cuda/GroupMM.cu`); the forward, the input gradient and the weight gradient each have their own kernel. It takes the small tile where the rows per group or the output width is 128 or fewer, and the large one past both. On SM10x those are a 1-SM 128×256 tile and a 2-SM 256×256 one, on SM90 a ping-pong 64×128 and a cooperative 128×256.

For the forward and the input gradient the rows per group are the received rows over the local expert count (their mean, not any one expert's), which change with every receive: under EP with the routing, at `ep_size` 1 with the micro-batch's token count. The weight gradient is ragged along its contraction, so its tile follows the weight's shape alone. Other dtypes and other architectures take a per-group matmul loop that reads the offsets back to the host. CUDA loads a kernel on its first launch, so the EP warm-up runs the expert FFN on both sides of the switch before the first dispatch ([Expert Parallelism](../parallelism/expert-parallelism.md#kernels)).

### Detection and disabling

At model load the EP MoE layer enables grouped GEMM when `use_grouped_gemm` is on and `supports_grouped_mm()` (`halo/hardware.py`) holds: CUDA is available and the compute capability is 9.0 or above. A run asking for grouped GEMM on pre-SM90 hardware gets the loop path. A failing capability read raises, because the answer picks the expert weight layout, which every rank must share.

## Supported models

Every EP MoE family ([roster](../parallelism/expert-parallelism.md#supported-models)) uses grouped GEMM, and
the call count follows the stored weight layout. A family keeping the fused `gate_up_proj` pair runs 2 calls
(gate_up + down). Three store the halves apart and run 3 (gate + up + down): Qwen3 MoE splits its pre-fused
tensors at init, GPT-OSS de-interleaves its interleaved pair, and Bailing/Ling stacks its per-expert modules.
Nemotron-H's experts have no gate and run 2 (up + down).

The GLU activation and multiply run as one fused Triton kernel wherever the family's activation allows
([GLM-4 → Fused SwiGLU](../models/glm4.md#fused-swiglu) lists who gets which); GPT-OSS's clamped SwiGLU
has its own kernel (`GluCombine.gptoss`, `halo/kernels/fused_glu.py`).

> [!NOTE]
> **Expert Tensor Parallelism**
>
> When `expert_tp_size > 1`, every family with a gate runs grouped GEMM on the 3-call separate-projection path, over its slice of each local expert: the halves are stored apart as `gate_proj`/`up_proj` before the intermediate dim is sharded (a fused `gate_up_proj` is split, GptOss's interleaved pair de-interleaved), and `down_proj` is sharded on its input dim. Nemotron-H keeps its 2 calls over the same slices.

## Standalone grouped GEMM mode

`--use_grouped_gemm` applies EP layers with `ep_size=1` (all experts local, DeepEP dispatch/combine no-op), giving the grouped GEMM benefit on SM90+ without multi-GPU EP:

```bash
# Multi-GPU FSDP, no EP distribution (--nproc_per_node=1 for a single GPU)
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml \
    --expert_parallel_size=1 --use_grouped_gemm=true --fp32_non_ep_params=false
```

The EP layer keeps the packed-3D layout used at `ep_size > 1`, so checkpoints stay shape-compatible across `ep_size`. Requires `torchrun`: a MoE whose family has an EP layer class, with `use_grouped_gemm: true` under any `accelerate launch`, is rejected at load, because the EP layers need the mixin-managed FSDP2 path. Launch with torchrun or set `use_grouped_gemm: false`, which leaves no EP layer to run [low precision](low-precision-moe-kernels.md#usage) on the experts, so a low-precision run there sets `lowp_apply_moe_experts: false`.

Liger's fused MoE kernel never runs the routed experts: its `LigerExperts` swap is inert under the EP layer (`ep1` included), which replaces the very module the swap targets, and is kept off wherever no EP layer is installed ([Liger Kernels](liger-kernels.md#routed-experts)). Non-expert Liger kernels (RMSNorm, RoPE, CrossEntropy/FusedLinearCE) still apply, and a family whose toolkit spec also names the dense and shared-expert MLPs keeps its fused GLU: [Liger Kernels](liger-kernels.md#ep--cp--tp--pp-behavior).

## Weight layout

All EP MoE layers store expert weights in matmul convention `[E, K, N]` (so `A @ B[group]` works directly, no runtime transpose). Per-family init conversions:

- **Qwen3**: pre-fused `gate_up_proj [E, 2M, H]` chunked to gate/up and transposed to `[E, H, M]`; `down_proj [E, H, M]` to `[E, M, H]` (`EPQwen3MoELayer` raises at construction if the experts container is not pre-fused).
- **Fused-GLU families** (everything but Qwen3, Bailing, GptOss and Nemotron-H): transposed from `F.linear` convention in `_init_fused_glu_params`, `gate_up_proj` to `[E, H, 2M]` and `down_proj` to `[E, M, H]`.
- **Nemotron-H**: `up_proj` and `down_proj` transposed the same way, at the latent's width L in place of the hidden's: `[E, L, M]` and `[E, M, L]`.
- **GptOss**: matmul convention natively; the interleaved `gate_up_proj [E, H, 2M]` (`[g0,u0,g1,u1,…]`) is de-interleaved at init into `gate_proj_gmm`/`up_proj_gmm [E, H, M]` (even/odd cols), avoiding stride-2 slicing on `grouped_mm` output.

Each family's `ExpertLayout` reverses its conversion on save, so checkpoints stay compatible with the original architecture and non-EP inference. See [Checkpoints](../reference/checkpoints.md).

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
