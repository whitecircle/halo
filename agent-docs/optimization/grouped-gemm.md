# Grouped GEMM for MoE Expert Compute

Grouped GEMM (`torch.nn.functional.grouped_mm`) batches a rank's per-expert matmuls into one kernel launch, eliminating per-expert dispatch overhead in MoE layers. Available on SM90+ (Hopper, Blackwell) with the pinned PyTorch 2.11.x. Enabled by default (`use_grouped_gemm: true`).

The MoE expert step sorts tokens by expert (contiguous per-expert blocks), builds an int32 cumulative-offset tensor, runs one `F.grouped_mm` over all groups, then scatters outputs back and applies routing weights. The sort (`sort_routing_by_expert`, `halo/kernels/moe_route_sort.py`, called from `_sort_tokens_for_grouped_mm` in `halo/distributed/expert_parallel/moe_layer/compute.py`) drops `-1` padding from DeepEP dispatch (expert IDs outside `[0, experts_per_rank)`); an unfiltered padding ID misaligns the groups and produces NaN. At `ep_size == 1` nothing is dispatched and nothing padded, so an ID outside that range is an error and raises a device-side assert of its own ([Troubleshooting](../reference/troubleshooting.md#symptom--cause--fix)). On CUDA it is a counting sort in three Triton launches (a per-block histogram, a scan over the blocks that also writes the group offsets, a placement that also builds the permute's `inv_map`), its outputs sized by the sum of the dispatch's host-side receive counts at `ep_size > 1` and by every slot at `ep_size == 1`, where every id is local: the sort never syncs the host, copies nothing to the device (a per-sort copy would take a pinned host block each time), runs no chain of small aten ops between the dispatch and the first grouped GEMM ([DeepEP](../infrastructure/deepep.md#how-the-toolkit-drives-it)) and compiles no kernel per size, where the torch construction's argsort picks its kernels by the slot count. Off CUDA it is the torch construction: a stable argsort and a `scatter_add_` histogram. The two give the same integers in the same order, gate-weight gradient included (`tests/cpu/kernels/test_moe_route_sort.py`). Under native DeepGEMM compute (`lowp_backend: native`) the sort pads each expert's group to whole 128-row segments (`pad_align`), each padding row holding token -1, weight 0 and expert -1, which the permute gathers as zeros (`take_padded_rows`, a copy off the receive's own row stride), the unpermute never reads and an expert bias meets as zero: the counting sort places the padded groups itself, sized by the receive counts (at `ep_size == 1`, by one readback of the ids' histogram, `local_expert_counts`), and refuses counts that would end a group past the rows they sized. The layer hands the native GEMMs the groups' layout with the sort (`seed_aligned_layout`), so they read no group end back. Outputs and token, router and expert-weight gradients match the unpadded layout bit for bit at `ep_size == 1` without expert-LoRA dropout, whose mask is drawn over the padded rows too (`tests/gpu/parallelism/ep/test_deepgemm_padded_groups.py`).

## Performance

Every figure on this page is from Halo 1.1.0 or earlier, except the 1.2.0 rows that open this section and Nemotron-H's backward below.

**Routing sort (1.2.0).** The counting sort against the torch construction, which runs about 31 small aten ops per MoE layer pass. On 8× B300 at the [1.2.0 comparison's shapes](throughput-benchmarks.md#120-against-110), three rounds, peaks equal, step-1 loss bitwise: gpt-oss-20b `ep8 × cp2` **+10.6%**, Qwen3.5-35B-A3B `ep8` +9.0%, gpt-oss-20b `ep2` +6.8%, `ep8 × tp2` +5.7%, `ep8` +2.2%.

**Row counts off a multiple of 8 (1.2.0).** A plain bf16 GEMM runs [4 to 9 times slower](../reference/gpu-training-theory.md#multiples-of-8) when `K` or `N` is off a multiple of 8 and is not slowed by its row count; expert row counts off one cost grouped GEMM at most 1.23×, on GLM-5.3-Flash's 4096-wide `gate_up` product.

**Receive counts (1.2.0).** Expert compute sized from DeepEP's host-side receive counts, with no device read-back, on the same shapes: gpt-oss-20b `ep4 × etp2` +6.6%, Qwen3.5-35B-A3B `ep8` +2.4%, every other row within 0.5%.

**Isolated kernel** — 1× B300 (compute capability 10.3, PyTorch 2.11), Blackwell image, Qwen3-30B-A3B dims (hidden 2048, moe_intermediate 768), 128 experts, 4,096 routed rows (32 per expert), one projection, median over 50 iters: the forward runs **≈10.2×** the per-expert loop, 1.12 ms → 0.11 ms (achieved TFLOPS 11.51 → 117.42). `benchmark_grouped_mm.py` reports the raw `grouped_mm` backward as unavailable and estimates its fwd+bwd row from the forward ratio, so there is no measured fwd+bwd figure. The ratio scales with expert count (more launches saved). The loop is overhead-bound (paced by its launches); end-to-end the gain is far smaller.

**End-to-end** the launch saving is worth most at small batch and narrows as per-expert GEMMs grow (the Qwen3-30B `ep2` row below).

### Why grouped GEMM also saves memory

The launch saving (one kernel vs many) and the memory saving come from different mechanisms. A real MoE layer runs `E × P` matmuls in the loop (`P=2` for fused gate_up families, `P=3` for separate-projection families — see [Supported models](#supported-models)), each creating an autograd node that pins its saved forward activations (input slice + weight) alive across forward→backward.

Grouped collapses those to `P` nodes (Qwen3.6: 256×2=512 → 2), so far fewer saved-tensor buffers and less allocator fragmentation. The bytes those buffers hold are about the same either way, and the memory effect was not measured.

## Grouped vs the loop path

`use_grouped_gemm: false` runs the per-expert loop. Grouped wins every measured cell below; what narrows its lead:

**Few local experts per rank (primary lever).** Grouped's advantage is fusing launches across a rank's `num_experts / ep_size` local experts. Many (low EP) → large saving. Few (high EP) → a smaller one, since in the loop cuBLAS picks a kernel for each expert's actual per-expert `M`.

Per-expert `M = ep_size × tokens_per_rank × top_k / num_experts`: tokens pool across the dispatch group, so per-rank rows `tokens_per_rank × top_k` are EP-invariant and M grows with `ep_size`. M modulates the trend: `grouped_mm` runs one tile for all groups, picked from their mean rows and the output width ([Tile selection](#tile-selection)), so its edge is largest at small M and erodes as M grows.

gpt-oss-20b (32 experts, top-4, seq 8192, 8× B300, FA4, GC on), grouped vs loop, plus Qwen3-30B-A3B (128 experts, `ep2` → 64 local/rank; 2× B300, seq 8192, GC on: 15,587 vs 3,798 tok/s/GPU at b1, 18,710 vs 7,646 at b4) as the high-local-count anchor. Measured on the Blackwell image; the gpt-oss-20b `ep8` row (median of 2) and the Qwen3.5 row each come from a separate run set:

| Model | EP | local experts/rank | b1 | b2 | b4 |
|---|----|:------------------:|:---:|:---:|:---:|
| gpt-oss-20b | `ep2` | 16 | grouped +78% | — | +41% |
| gpt-oss-20b | `ep8` | 4 | grouped +34% | +34% | +31% |
| Qwen3-30B | `ep2` | 64 | grouped +310% | — | +145% |
| Qwen3.5-35B | `ep2` | 128 | — | — | grouped +137% |

Local-expert *count* is the primary lever; batch (per-expert M) shrinks the margin. **Rule: keep grouped (the default); at these shapes the loop is never faster, and the gap is smallest at high EP with large batches (+31% at `ep8` b4).** The roofline reasoning is in [GPU Training Theory → Why a small M is slow](../reference/gpu-training-theory.md#why-a-small-m-is-slow).

The 288-expert rosters (GLM-5.3-Flash, Step-3.7-Flash; top-8) sit inside the grouped-wins regime too, between the measured anchors: `ep8` holds 36 local experts at per-expert M = 1,820 (8192 tokens/rank) to 7,282 (32k), `ep16` 18 at 3,641 (8192 — the cross-node ceiling). Derived from the table, not measured. Nemotron 3.5 Super (512 experts, top-22, `ep8`) holds 64 local experts at per-expert M = 2,816 (8192) to 11,264 (32k), derived the same way, and its gateless experts take two grouped calls per layer instead of three; measured at 8192 tokens on one layer of the release, its backward takes 14 ms grouped against 2.0 s for the loop.

**Diagnose with power, utilization and the SM clock together.** `utilization.gpu` is the share of time during which "one or more kernels was executing", so a kernel waiting on memory or on another GPU counts as busy. On one B300 a loop over 128 experts reads 59% utilization at 34% of the 1,100 W board power limit, and memory- and compute-bound loops read 100% at 80 to 99% of it; only the compute-bound loop runs its SM clock below the 2,032 MHz maximum, held down by the power limit. On a whole step these readings rule out an overhead-bound step and a waiting rank, and they do not separate a compute-bound step from a memory-bound one ([GPU Training Theory → Power and utilization](../reference/gpu-training-theory.md#power-and-utilization)). A/B one config flip over 10 steady-state steps and sample `nvidia-smi --query-gpu=power.draw,power.limit,utilization.gpu,clocks.current.sm,clocks_event_reasons.sw_power_cap --format=csv -l 1`.

## The duplicate-index gather trap

Around the kernel sit the token permutation and, for expert-bias models (GptOss), the per-expert bias broadcast. Both gather rows by an index with heavy duplication (every token of an expert shares its id). The forward gather (`x[idx]` / `x.index_select(0, idx)`) is cheap; the trap is the backward.

PyTorch's default backward for a duplicate-valued gather is `index_add_`, whose bf16 kernel has no native atomic add and emulates one with a CAS loop that serializes under the duplicate-row contention. On a profiled gpt-oss-20b EP step that atomic scatter took ≈20% of all GPU time and inflated the DeepEP combine wait.

**Rule: never let a duplicate-valued gather fall back to the default `index_add_` backward in a training forward.** Both gathers route through custom autograd Functions that keep the gather forward and replace the backward: `MoEGatherPermute` and `MoEExpertBiasGather` (`halo/kernels/moe_permute.py`).

The bias gather (`MoEExpertBiasGather`, applied in `EPGptOssMoELayer`'s grouped path) computes `grad_bias` as one GEMM (`onehot(eids)ᵀ @ grad_out`, accumulated in fp32, on the tensor cores for a bf16 bias): atomic-free and more accurate than the bf16 atomic add.

On that gpt-oss-20b EP step the atomic-free path runs ≈5× faster than the default backward (board power ~34% → ~56% of limit), and plain FSDP grouped ~1.65× faster; the loss curve is identical.

### The atomic-free gather-reduce permute

The token permute/unpermute (`MoEGatherPermute`, `MoEWeightedUnpermute`, `halo/kernels/moe_permute.py`) is the larger lever for high-top_k MoE. Qwen3.6 (top-8, 256 experts, 32 local/rank at `ep8`) measures the scatter-back `index_add_` at ~32% of the step, 4.3 ms per call.

The permute expresses both directions with no atomics via a precomputed `inv_map` (`[recv_N, top_k]` of sorted positions feeding each recv token, sentinel-padded, written by the routing sort's placement kernel on CUDA and by `build_inv_map` off CUDA), turning the scatter into gather + reduction. It matches `index_add_` to rounding, not bit for bit: the kernels accumulate in fp32, and the unpermute skips the bf16 rounding of each weighted row (checked fwd+bwd against a float64 `index_add_`).

It runs on every grouped-GEMM path, whatever `top_k` and `ep_size` (`_sort_tokens_for_grouped_mm`; the EP warm-up compiles it with the routing sort's kernels). Even where a received token lands on few local rows (gpt-oss top-4 at `ep8`), a bf16 `index_add_` is a CAS-loop atomic. On packed chat data (BFD-packed `HuggingFaceH4/ultrachat_200k`, 16k tokens/GPU/step, GC on, 8× B300) it costs ~1.5 ms per call on gpt-oss-20b `ep8`: 108 ms of a 1.24 s step, and 161 ms of gpt-oss-120b's 1.57 s. The gather-reduce makes one memory-bandwidth pass. On that data gpt-oss-20b `ep8` runs 16,574 tok/s/GPU at s4096 b4 and 16,618 at s16384 b1, against 13,050 and 13,138 with `index_add_` (+27%); gpt-oss-120b `ep8` runs 12,832 against 10,301 (+25%). Those figures include the copy-free DeepEP padding ([DeepEP](../infrastructure/deepep.md#hidden-padding-hidden--256)), about 2 points at gpt-oss-20b `ep8`; the permute alone is +24% there.

The per-expert loop (`use_grouped_gemm: false`) does not use it: it gathers each expert's tokens with `index_select` and scatters the weighted outputs back with a bf16 atomic `index_add_`. At `ep_size > 1` it sizes each expert's slot read off the dispatch's receive count, so it does not sync the host either.

Both reductions run as one Triton kernel (`halo/kernels/moe_permute.py`) that walks `inv_map` per output row and accumulates in fp32, so no `[recv_N, top_k, H]` transient or padded copy exists. The grouped path folds the routing-weight multiply into the unpermute (`MoEWeightedUnpermute`), and its backward writes the expert-output gradient and the routing-weight gradient in one pass. Routing weights that need no gradient leave the expert outputs unsaved, since only the routing-weight gradient reads them. The fused `[gate | up]` GLU output is read in place by the packed GLU kernel (`GluCombine.packed` in `halo/kernels/fused_glu.py`), whose backward writes one `[..., 2M]` gradient.

The Qwen3.6 table is a same-session A/B of `index_add_` against the atomic-free permute in its padded-gather form (the `halo_padded_gather` baseline below), on Qwen3.6-35B-A3B at `ep8`; compare within it only (tuned absolute figures: [Throughput Benchmarks](throughput-benchmarks.md#ep-scaling-seq-4096)).

| Qwen3.6-35b `ep8` | `index_add_` | atomic-free (padded gather) | win |
|---|---|---|---|
| seq 4096  | 2,736 tok/s/GPU | 3,231 | +18% |
| seq 16384 | 2,465 tok/s/GPU | 4,056 | +65% |

The win grows with sequence length (larger recv buffers → worse contention).

The fused kernels against that padded-gather permute (a separate routing-weight multiply, a padded `[N, top_k, H]` gather-sum each way, the same sort), on the Gemma 4 26B-A4B expert block (hidden 2816, intermediate 704, 128 experts, top-8), fwd+bwd on one B300 (Blackwell image): 2.19 / 3.42 / 10.87 ms at 2k / 8k / 32k tokens, against 2.41 / 4.95 / 16.51 ms, and peak transient memory of 3.7 against 6.5 GiB at 32k (`tests/gpu/profiling/benchmark_moe_block.py`, rows `halo` and `halo_padded_gather`).

End to end, these kernels together with the fused GLU, torch's fused RMSNorm on four families and AdamWBF16's folded gradient clip run Gemma 4 26B-A4B full SFT at 2,048 tokens at 11,152 cluster tok/s against 8,984 without them (1.24×, most of it from the optimizer; 2× B300, `ep2`, peak memory unchanged); at 4,096 tokens gpt-oss-20b gains 1.25×, Qwen3-30B-A3B 1.12×, GLM-4.7-Flash 1.09×.

## Throughput tuning beyond the kernel

The grouped GEMM is one part of an EP step (also: all-to-all dispatch/combine, permute, attention, optimizer). The general sequence/batch playbook is in [Throughput Benchmarks](throughput-benchmarks.md#maximizing-throughput-sequence--batch); the kernel-side levers, measured on 8× B300 (compute capability 10.3, PyTorch 2.11+cu130, FA4, bf16):

1. **Pick parallelism by fit.** If it fits FSDP2, FSDP has no all-to-all and runs more tokens/s per GPU, at a high memory cost; use EP only when FSDP OOMs ([Maximizing achieved TFLOPS](throughput-benchmarks.md#maximizing-achieved-tflops)).
2. **Smallest EP degree that fits the experts.** Fewer ranks = more local experts per grouped launch and less wait at the combine ([the split](throughput-benchmarks.md#where-the-ep-steps-time-goes)).
3. **GC off when the batch fits.** At equal batch it runs 1.29× faster (gpt-oss-20b `ep8` b4, [the feature A/B](throughput-benchmarks.md#where-the-ep-steps-time-goes)); the largest batch that fits with GC on can beat the largest that fits without it ([GPU Training Theory → Gradient checkpointing](../reference/gpu-training-theory.md#gradient-checkpointing)).
4. **Atomic-free expert permute** (above) — always on the grouped path; +18% (seq 4k) to +65% (seq 16k) on qwen3.6 `ep8`, +24% on gpt-oss-20b `ep8`.
5. **Leave `lowp_precision` off for throughput**; Halo's fp8/fp4 paths are for QAT. See [Low-Precision Kernels](low-precision-moe-kernels.md).

Compute–comm overlap has little left to hide, since dispatch is 9–13% of the EP phases. One narrow form ships opt-in: `HALO_EP_SHARED_OVERLAP=1` runs the shared-expert FFN on a side stream concurrent with the dispatch all-to-all, on the families that have one (see [DeepEP](../infrastructure/deepep.md)). The larger term at `ep8` is the wait for the busiest rank, which routing balance acts on and overlap does not.

## Low precision

This is the bf16 path, the MoE production default. Halo's simulated fp8/fp4 path measured slower than bf16, and the DeepGEMM adapter (`lowp_backend: native`) has not beaten it on a whole step; see [Low-Precision Kernels](low-precision-moe-kernels.md). The quantization-format dispatch is `expert_gemm()` (`halo/kernels/expert_gemm.py`, called by the EP layer's `_grouped_mm` in `moe_layer/compute.py`): `lowp=None` or a `bf16` spec is this bf16 path.

## Requirements and compatibility

SM90+ (Hopper H100/H200, Blackwell B200/B300) and the pinned PyTorch 2.11.x. DeepEP is required only for EP token distribution, not for standalone grouped GEMM at `ep_size=1`. Every parallelism mode composes — EP, ETP, TP, CP, PP, gradient checkpointing and FSDP2.

### Blackwell (SM100+) backward fix

`F.grouped_mm` has a backward bug on Blackwell (B200, B300): zero-stride gradients (from `.sum()` or any scalar reduction broadcasting back through `grouped_mm`) are rejected with `"Invalid strides/sizes, got [0, 0, 0]"`, and `torch.cumsum` upcasts int32 offsets to int64, rejected with `"Offsets have to be int32"`.

The bf16 primitive `grouped_mm()` in `halo/kernels/grouped_mm.py`, where `expert_gemm()` sends every EP MoE layer's bf16 path, materializes zero-stride grads and auto-casts offsets to int32. Overhead vs native is <3%; backward on `.sum()`-style losses runs 200–240× faster than the Python loop fallback.

An empty group takes a fresh `torch.empty` instead of `.contiguous()`: at `M == 0` the copy is a no-op that keeps the `[0, 0]` strides the kernel still validates, reachable under EP whenever a rank routes zero tokens.

### Tile selection

On compute capability 9.x and 10.x, torch's bf16 grouped GEMM runs a CUTLASS kernel per operand layout (the forward, the input gradient and the weight gradient each have their own) at one of two tiles (`aten/src/ATen/native/cuda/GroupMM.cu`): the small one where the rows per group or the output width is 128 or fewer, the large one past both (on SM10x a 1-SM 128×256 tile and a 2-SM 256×256 one, on SM90 a ping-pong 64×128 and a cooperative 128×256). For the forward and the input gradient the rows per group are the received rows over the local expert count (their mean, not any one expert's), which change with every receive: under EP with the routing, at `ep_size` 1 with the micro-batch's token count. The weight gradient is ragged along its contraction, so its tile follows the weight's shape alone. Other dtypes and other architectures take a per-group matmul loop that reads the offsets back to the host. CUDA loads a kernel on its first launch, so the EP warm-up runs the expert FFN on both sides of the switch before the first dispatch ([Expert Parallelism](../parallelism/expert-parallelism.md#kernels)).

### Detection and disabling

At model load the EP MoE layer enables grouped GEMM when `use_grouped_gemm` is `True` (default) and `supports_grouped_mm()` (`halo/hardware.py`) holds — CUDA is available and compute capability is ≥ 9.0. That predicate is the single authority; a test asking for grouped GEMM on pre-SM90 hardware still gets the loop path. A failing capability read raises rather than answering: the answer picks the expert weight layout, which every rank must share. Opt out with `use_grouped_gemm: false` in the YAML config.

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

The EP layer keeps the packed-3D layout used at `ep_size > 1`, so checkpoints stay shape-compatible across `ep_size`. Requires `torchrun`: a MoE whose family has an EP layer class, with `use_grouped_gemm: true` under any `accelerate launch`, is rejected at load (the EP layers need the mixin-managed FSDP2 path) — launch with torchrun or set `use_grouped_gemm: false`.

Liger's fused MoE kernel never runs the routed experts: its `LigerExperts` swap is inert under the EP layer (`ep1` included), which replaces the very module the swap targets, and is kept off wherever no EP layer is installed ([Liger Kernels](liger-kernels.md#routed-experts)). Non-expert Liger kernels (RMSNorm, RoPE, CrossEntropy/FusedLinearCE) still apply, and a family whose toolkit spec also names the dense and shared-expert MLPs keeps its fused GLU: [Liger Kernels](liger-kernels.md#ep--cp--tp--pp-behavior).

## Weight layout

All EP MoE layers store expert weights in matmul convention `[E, K, N]` (so `A @ B[group]` works directly, no runtime transpose). Per-family init conversions:

- **Qwen3**: pre-fused `gate_up_proj [E, 2M, H]` chunked to gate/up and transposed to `[E, H, M]`; `down_proj [E, H, M]` → `[E, M, H]` (`EPQwen3MoELayer` raises at construction if the experts container is not pre-fused).
- **Fused-GLU families** (everything but Qwen3, Bailing, GptOss and Nemotron-H): transpose from `F.linear` convention (`gate_up_proj → [E, H, 2M]`, `down_proj → [E, M, H]`) in `_init_fused_glu_params`.
- **Nemotron-H**: `up_proj` and `down_proj` transposed the same way, at the latent's width rather than the hidden's (`up_proj → [E, L, M]`, `down_proj → [E, M, L]`).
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

- [Expert Parallelism](../parallelism/expert-parallelism.md) — EP architecture and configuration
- [Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md) — ETP sharding
- [torch.compile](torch-compile.md) — compile on EP MoE, measured against the fused kernels
